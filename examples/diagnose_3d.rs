//! What a case's 3D model does at rest, or in its tide, with pieces of its
//! scheme switched: the largest speed and where, step by step, what bounds
//! the step, and the state for `scripts/mode3d_dump.py`.
//!
//! ```text
//! cargo run --release --no-default-features --features parallel,simd --example diagnose_3d -- \
//!     cases/tidal_channel/three_d.toml steps=200
//! ```
//!
//! The model is the one `dgcom run` steps (`CaseFile::with_model_3d`), on the
//! case's mesh, bed, σ-levels and Courant numbers, so the case's keys are
//! set as there, with `--set key=value`. A few elements reproduce a local
//! growth in seconds:
//!
//! ```text
//! diagnose_3d <case> --set mesh.patch.element=11048 --set mesh.patch.radius_km=2 \
//!     --set 'mesh.patch.faces="wall"' --set three_d.equal_heights=true
//! ```
//!
//! By default (`forcing=none`) walls stand all round and nothing forces the
//! water, at rest in the case's reference stratification
//! (`CaseFile::rest_model_3d`; `three_d.profile`, or the mean of the parent's
//! columns): any current is the scheme's error, and one that grows its
//! instability. `forcing=case` steps the case's own run from its start,
//! without its outputs or its restart.
//!
//! Options:
//!
//! - `steps=N` (200), `every=N` (a line every N steps; 24 lines by default);
//! - `perturb=A`: a deterministic random T perturbation of up to ±A/2 °C at
//!   every point of a column at least 0.1 m deep, so that modes with
//!   e-foldings of hours show within a run rather than after round-off has
//!   grown for a day;
//! - `dump=PREFIX`: the state at the start, `gap=N` steps (an eighth of the
//!   run) before the end and at the end, for `scripts/mode3d_dump.py`;
//! - `seed=PREFIX:AMP`: add the perturbation an earlier `dump=PREFIX` ended
//!   with, scaled to a largest speed of AMP m/s;
//! - `export=PATH`: the domain as a test fixture
//!   (`mesh::patch_fixture_text`).
//!
//! `switch=a,b,…` changes pieces of the scheme no case file does:
//!
//! - `constant`: constant mixing (1e-3 m²/s, no diffusion) for the closure;
//! - `nolimiter`: no tracer limiter;
//! - `noref`: no reference profile (the pressure gradient of the full
//!   density); `balanced`: the start as the balanced reference instead;
//! - `vcentred`, `vakima`, `vtvd`, `vupwind`, `vhermite`: the vertical
//!   advection of the tracers; `tcentred`, `tnone`: the turbulence's;
//! - `explicit`: the vertical advection explicit throughout;
//! - `visc_step`: the horizontal viscosity once per step (as ROMS);
//! - `nohead`, `nothin`, `noroutes`, `noshoreroutes`: the scheme at equal
//!   heights less the mass flux's head, the thin column's interfaces at equal
//!   heights, the pairs' routes, or the routes on the shore elements' own
//!   interfaces;
//! - `still`: no current at the start of `forcing=case`.
//!
//! With `DG_PROFILE=1` in the environment the kernels' timers are listed at
//! the end.

use std::error::Error;
use std::path::Path;
use std::time::Instant;

use dgcom::boundary::SWEBoundaryCondition2D;
use dgcom::case::{CaseError, CaseModel3D, Domain, ThreeDSection};
use dgcom::mesh::patch_fixture_text;
use dgcom::physics::{ConstantMixing, Hydrostatic3D, LinearEOS, VerticalMixing};
use dgcom::simulation::Simulation3D;
use dgcom::solver::TracerLimiter3DConfig;
use dgcom::solver::rhs::{PressureGradientForm, VerticalAdvection};
use dgcom::solver::state::Solution3D;
use dgcom::types::ElementIndex;

#[path = "common/arguments.rs"]
mod arguments;
#[path = "common/case_arguments.rs"]
mod case_arguments;

type Mixing = Box<dyn VerticalMixing + Send + Sync>;

/// The switches `switch=` knows, as the module docs list them.
const SWITCHES: [&str; 17] = [
    "constant",
    "nolimiter",
    "noref",
    "balanced",
    "vcentred",
    "vakima",
    "vtvd",
    "vupwind",
    "vhermite",
    "tcentred",
    "tnone",
    "explicit",
    "visc_step",
    "nohead",
    "nothin",
    "noroutes",
    "noshoreroutes",
];

struct Options {
    steps: usize,
    every: usize,
    perturb: Option<f64>,
    dump: Option<String>,
    gap: usize,
    seed: Option<(String, f64)>,
    export: Option<String>,
    switches: Vec<String>,
}

impl Options {
    fn has(&self, switch: &str) -> bool {
        self.switches.iter().any(|s| s == switch)
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let (case, args) = case_arguments::read()?;
    let forced = match args.get("forcing").map_or("none", String::as_str) {
        "none" => false,
        "case" => true,
        other => return Err(format!("forcing={other}: none or case").into()),
    };
    let steps: usize = args.value("steps", 200)?;
    let opts = Options {
        steps,
        every: args.value("every", (steps / 24).max(1))?.max(1),
        perturb: args.optional("perturb")?,
        dump: args.get("dump").cloned(),
        gap: args.value("gap", steps / 8)?,
        seed: match args.get("seed") {
            Some(seed) => {
                let (prefix, amp) = seed.rsplit_once(':').ok_or("seed=PREFIX:AMP")?;
                Some((prefix.to_string(), amp.parse()?))
            }
            None => None,
        },
        export: args.get("export").cloned(),
        switches: args
            .get("switch")
            .map_or(Vec::new(), |s| s.split(',').map(str::to_string).collect()),
    };
    args.refuse_unread()?;
    if let Some(unknown) = opts
        .switches
        .iter()
        .find(|s| !SWITCHES.contains(&s.as_str()) && !(forced && *s == "still"))
    {
        return Err(format!("switch={unknown}: one of {}", SWITCHES.join(", ")).into());
    }
    let section = case
        .case
        .three_d
        .clone()
        .ok_or("the case has no [three_d]")?;

    let domain = case.build_domain()?;
    for note in &domain.notes {
        println!("  {note}");
    }
    if let Some(path) = &opts.export {
        let text = patch_fixture_text(
            &format!("the domain of {}", case.case.run.name),
            &domain.mesh,
            &domain.bathymetry,
        );
        std::fs::write(path, text)?;
        println!("  the domain as a fixture → {path}");
    }
    let mixing: Mixing = if opts.has("constant") {
        Box::new(ConstantMixing::new(1e-3, 0.0))
    } else {
        Box::new(section.gls_mixing())
    };
    if forced {
        case.with_model_3d(&domain, mixing, |model| {
            diagnose(&domain, &section, model, &opts).map_err(|e| CaseError::Run(e.to_string()))
        })?;
    } else {
        diagnose(
            &domain,
            &section,
            case.rest_model_3d(&domain, mixing)?,
            &opts,
        )?;
    }
    if dgcom::profiling::enabled() {
        print!("{}", dgcom::profiling::report());
    }
    Ok(())
}

/// `physics` with the switches of `opts`; `start` is the model's.
fn switched<BC: Clone + SWEBoundaryCondition2D>(
    mut physics: Hydrostatic3D<LinearEOS, Mixing, BC>,
    start: &Solution3D,
    opts: &Options,
) -> Hydrostatic3D<LinearEOS, Mixing, BC> {
    for switch in &opts.switches {
        physics = match switch.as_str() {
            "nolimiter" => physics.with_tracer_limiter(TracerLimiter3DConfig::none()),
            "noref" => physics.without_reference_profile(),
            "balanced" => physics
                .without_reference_profile()
                .with_balanced_reference(start),
            "vcentred" => physics.with_vertical_advection(VerticalAdvection::Centred),
            "vakima" => physics.with_vertical_advection(VerticalAdvection::Akima),
            "vtvd" => physics.with_vertical_advection(VerticalAdvection::Tvd),
            "vupwind" => physics.with_vertical_advection(VerticalAdvection::Upwind),
            "vhermite" => physics.with_vertical_advection(VerticalAdvection::HermiteMean),
            "tcentred" => physics.with_turbulence_advection(Some(VerticalAdvection::Centred)),
            "tnone" => physics.with_turbulence_advection(None),
            "explicit" => {
                physics.implicit_vertical_advection = None;
                physics
            }
            "visc_step" => physics.with_viscosity_once_per_step(),
            "nohead" => physics.with_mass_flux_head(false),
            "nothin" => physics.with_thin_interfaces_at_heights(false),
            "noshoreroutes" => physics.with_shore_routes(false),
            "noroutes" => physics
                .with_pressure_gradient(PressureGradientForm::default())
                .with_net_vertical_flux(false),
            // (the mixing's and the start's)
            _ => physics,
        };
    }
    physics
}

fn diagnose<BC: Clone + SWEBoundaryCondition2D>(
    domain: &Domain,
    section: &ThreeDSection,
    model: CaseModel3D<Mixing, BC>,
    opts: &Options,
) -> Result<(), Box<dyn Error>> {
    let CaseModel3D {
        physics,
        integrator,
        start: mut state,
        notes,
        ..
    } = model;
    for note in &notes {
        println!("  {note}");
    }
    if opts.has("still") {
        state.u.fill(0.0);
        state.v.fill(0.0);
    }
    let physics = switched(physics, &state, opts);
    let d_sigma = physics.sigma.d_sigma().to_vec();
    let place = Place(domain);

    report_steps(&physics, section, &state);
    // The momentum tendency of the start
    let mut rhs = state.clone();
    physics.compute_momentum_rhs_into(&state, 0.0, &mut rhs);
    let (largest, at) = fastest(&rhs);
    println!(
        "  the start's momentum tendency (pressure, Coriolis, viscosity): largest {largest:.2e} \
         m/s² at {}",
        place.of(&state, at)
    );

    let start = state.clone();
    if let Some(prefix) = &opts.dump {
        write_geometry(prefix, domain, &physics.sigma, &state)?;
        write_dump(&format!("{prefix}.init.bin"), &state)?;
    }
    if let Some((prefix, amp)) = &opts.seed {
        seed(&mut state, prefix, *amp)?;
    }
    if let Some(amp) = opts.perturb {
        perturb(&mut state, domain, amp);
    }
    physics.update_density(&mut state);

    println!(
        "\n{:>6} {:>9} {:>7} {:>10} {:>10} {:>10} {:>10} {:>10}  where the fastest is",
        "step", "hour", "dt (s)", "|u| (m/s)", "energy", "|dT| (°C)", "|dS|", "|dη| (m)"
    );
    let mut wall = Vec::with_capacity(opts.steps);
    let (mut n, mut last, mut clock) = (0, 0.0, Instant::now());
    let mut failure = None;
    let mut sim = Simulation3D::new(physics, integrator)
        .with_cfl(section.cfl())
        .with_dt_max(section.dt_max_s)
        .with_max_steps(opts.steps);
    let result = sim.run_with_callback(&mut state, 0.0, f64::MAX, |s, t| {
        // (the first call is the start's)
        if n > 0 {
            wall.push(clock.elapsed().as_secs_f64());
        }
        if n % opts.every == 0 || n == opts.steps {
            let d = Departure::of(domain, &d_sigma, s, &start);
            let (speed, at) = fastest(s);
            println!(
                "{n:>6} {:>9.4} {:>7.2} {speed:>10.2e} {:>10.3e} {:>10.2e} {:>10.2e} {:>10.2e}  {}",
                t / 3600.0,
                t - last,
                d.energy,
                d.temp,
                d.salt,
                d.eta,
                place.of(s, at)
            );
        }
        if let Some(prefix) = &opts.dump
            && n + opts.gap == opts.steps
            && failure.is_none()
        {
            failure = write_dump(&format!("{prefix}.prev.bin"), s).err();
        }
        (n, last, clock) = (n + 1, t, Instant::now());
    });
    if let Some(e) = failure {
        return Err(e.into());
    }
    if let Some(prefix) = &opts.dump {
        write_dump(&format!("{prefix}.end.bin"), &state)?;
        println!("  the states → {prefix}.*.bin (scripts/mode3d_dump.py {prefix})");
    }
    println!("\nThe fastest elements at the end:");
    let (nn, nl) = (state.n_nodes, state.n_levels);
    let mut elements: Vec<(f64, usize)> = (0..state.n_elements)
        .map(|k| {
            (k * nn * nl..(k + 1) * nn * nl)
                .map(|i| (state.u[i].hypot(state.v[i]), i))
                .fold((0.0, k * nn * nl), |a, b| if b.0 > a.0 { b } else { a })
        })
        .collect();
    elements.sort_by(|a, b| b.0.total_cmp(&a.0));
    for &(speed, at) in elements.iter().take(10) {
        println!("  {speed:.2e} m/s at {}", place.of(&state, at));
    }
    if !wall.is_empty() {
        wall.sort_by(f64::total_cmp);
        let median = wall[wall.len() / 2];
        println!(
            "\n{} steps, {:.2} h; {:.1} ms a step (median), {} barotropic substeps in the last; \
             {:.0} s of wall time per model hour",
            result.n_steps,
            result.final_time / 3600.0,
            1e3 * median,
            sim.integrator().last_substeps(),
            median * 3600.0 * wall.len() as f64 / result.final_time,
        );
    }
    match result.error {
        // (the steps asked for were taken)
        Some(error) if result.n_steps < opts.steps => Err(error.into()),
        _ => Ok(()),
    }
}

/// What bounds the 3D step at `state`, and how the elements' own steps are
/// spread.
fn report_steps<BC: Clone + SWEBoundaryCondition2D>(
    physics: &Hydrostatic3D<LinearEOS, Mixing, BC>,
    section: &ThreeDSection,
    state: &Solution3D,
) {
    let (cfl, scheme) = (section.cfl(), section.ssp_scheme());
    let limits = physics.time_step_limits(state, cfl, scheme);
    println!("  the step's bounds at the start, at CFL {cfl:.2}:");
    for (name, limit) in [
        ("advection and internal waves", limits.advection),
        ("vertical advection", limits.vertical),
        ("the reference along sloping levels", limits.sloping_levels),
        ("horizontal viscosity", limits.viscosity),
    ] {
        if limit.dt.is_finite() {
            println!("    {name}: {:.2} s (element {})", limit.dt, limit.element);
        }
    }
    let mut own = vec![0.0; state.n_elements];
    physics.element_steps_into(state, cfl, scheme, &mut own);
    own.retain(|dt| dt.is_finite());
    own.sort_by(f64::total_cmp);
    let Some(&least) = own.first() else { return };
    let below = |factor: f64| own.partition_point(|&dt| dt < factor * least);
    println!(
        "    the elements' own steps: {least:.2} s at the least, {:.2} s in the median, {} of {} \
         within 2× of the least; every element at its own would save up to {:.1}×",
        own[own.len() / 2],
        below(2.0),
        own.len(),
        own.len() as f64 / own.iter().map(|dt| least / dt).sum::<f64>()
    );
}

/// The largest speed of the layers and its index (a NaN's, if there is one).
fn fastest(state: &Solution3D) -> (f64, usize) {
    let mut best = (0.0, 0);
    for (i, (u, v)) in state.u.iter().zip(&state.v).enumerate() {
        let speed = u.hypot(*v);
        if speed.is_nan() {
            return (speed, i);
        }
        if speed > best.0 {
            best = (speed, i);
        }
    }
    best
}

/// Where a layer value of a state on a domain lies.
struct Place<'a>(&'a Domain);

impl Place<'_> {
    /// The element, node and level of the layer value `at`, its position and
    /// the depths of the element's nodes.
    fn of(&self, state: &Solution3D, at: usize) -> String {
        let (domain, nn) = (self.0, state.n_nodes);
        let (column, level) = (at / state.n_levels, at % state.n_levels);
        let (k, node) = (column / nn, column % nn);
        let [x, y] = domain.mesh.reference_to_physical(
            ElementIndex::new(k),
            domain.ops.nodes_r[node],
            domain.ops.nodes_s[node],
        );
        let depths: Vec<f64> = (k * nn..(k + 1) * nn)
            .map(|i| (10.0 * (state.eta.data[i] - domain.bathymetry.data[i])).round() / 10.0)
            .collect();
        format!(
            "element {k} node {node} level {level} ({:.2}, {:.2}) km, depths {depths:?}",
            x / 1e3,
            y / 1e3
        )
    }
}

/// How far a state has gone from the start.
struct Departure {
    /// Kinetic energy per unit density, ½ Σ m H_z |u|² (m⁵/s²)
    energy: f64,
    /// Largest change of T (°C), S and η (m) in the wet columns
    temp: f64,
    salt: f64,
    eta: f64,
}

impl Departure {
    fn of(domain: &Domain, d_sigma: &[f64], s: &Solution3D, start: &Solution3D) -> Self {
        let (nn, nl) = (s.n_nodes, s.n_levels);
        let mut out = Self {
            energy: 0.0,
            temp: 0.0,
            salt: 0.0,
            eta: 0.0,
        };
        for column in 0..s.n_elements * nn {
            let depth = s.eta.data[column] - domain.bathymetry.data[column];
            out.eta = out
                .eta
                .max((s.eta.data[column] - start.eta.data[column]).abs());
            if depth <= 0.0 {
                continue;
            }
            let mass = domain.geom.node_mass(column / nn, column % nn);
            for (l, ds) in d_sigma.iter().enumerate() {
                let i = column * nl + l;
                out.energy += 0.5 * mass * ds * depth * (s.u[i].powi(2) + s.v[i].powi(2));
                out.temp = out.temp.max((s.temp[i] - start.temp[i]).abs());
                out.salt = out.salt.max((s.salt[i] - start.salt[i]).abs());
            }
        }
        out
    }
}

/// Add a deterministic random temperature of up to ±`amp`/2 °C at every point
/// of a column at least 0.1 m deep.
fn perturb(state: &mut Solution3D, domain: &Domain, amp: f64) {
    let nl = state.n_levels;
    let mut seed = 0x2545_f491_4f6c_dd1d_u64;
    for (i, t) in state.temp.iter_mut().enumerate() {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        if state.eta.data[i / nl] - domain.bathymetry.data[i / nl] > 0.1 {
            *t += amp * ((seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5);
        }
    }
    println!("  T perturbed by up to ±{:.1e} °C", 0.5 * amp);
}

/// Add the perturbation an earlier `dump=prefix` ended with, scaled to a
/// largest speed of `amp` m/s.
fn seed(state: &mut Solution3D, prefix: &str, amp: f64) -> Result<(), Box<dyn Error>> {
    let from = read_dump(&format!("{prefix}.init.bin"), state)?;
    let to = read_dump(&format!("{prefix}.end.bin"), state)?;
    let speed = (0..state.u.len())
        .map(|i| (to.u[i] - from.u[i]).hypot(to.v[i] - from.v[i]))
        .fold(0.0, f64::max);
    let scale = amp / speed;
    let mut to = to;
    let mut from = from;
    for ((x, b), a) in fields_mut(state)
        .into_iter()
        .zip(fields_mut(&mut to))
        .zip(fields_mut(&mut from))
    {
        for ((x, b), a) in x.iter_mut().zip(b).zip(a) {
            *x += scale * (*b - *a);
        }
    }
    println!("  seeded with {prefix}'s perturbation at {amp:.1e} m/s (scaled by {scale:.3e})");
    Ok(())
}

/// The fields of a dump, in its order (the density is the last).
fn fields_mut(s: &mut Solution3D) -> [&mut [f64]; 8] {
    [
        &mut s.eta.data,
        &mut s.ubar.data,
        &mut s.vbar.data,
        &mut s.u,
        &mut s.v,
        &mut s.temp,
        &mut s.salt,
        &mut s.rho,
    ]
}

/// The domain and σ-grid for `scripts/mode3d_dump.py`: elements, nodes and
/// levels as u64; x, y, bed and mass weight per node, σ and Δσ per level as
/// f64, little-endian.
fn write_geometry(
    prefix: &str,
    domain: &Domain,
    sigma: &dgcom::vertical::SigmaGrid,
    state: &Solution3D,
) -> std::io::Result<()> {
    if let Some(parent) = Path::new(prefix).parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut bytes = header(state);
    let mut push = |x: f64| bytes.extend_from_slice(&x.to_le_bytes());
    let points = domain.node_positions();
    points.iter().for_each(|p| push(p[0]));
    points.iter().for_each(|p| push(p[1]));
    domain.bathymetry.data.iter().for_each(|&b| push(b));
    let nn = state.n_nodes;
    (0..points.len()).for_each(|i| push(domain.geom.node_mass(i / nn, i % nn)));
    sigma.sigma_rho().iter().for_each(|&s| push(s));
    sigma.d_sigma().iter().for_each(|&s| push(s));
    std::fs::write(format!("{prefix}.geom.bin"), bytes)
}

fn header(state: &Solution3D) -> Vec<u8> {
    [state.n_elements, state.n_nodes, state.n_levels]
        .iter()
        .flat_map(|&n| (n as u64).to_le_bytes())
        .collect()
}

/// `state`'s fields after the header, as f64.
fn write_dump(path: &str, state: &Solution3D) -> std::io::Result<()> {
    let mut bytes = header(state);
    for field in fields_mut(&mut state.clone()) {
        bytes.extend(field.iter().flat_map(|x| x.to_le_bytes()));
    }
    std::fs::write(path, bytes)
}

/// [`write_dump`]'s state, of a domain like `like`'s.
fn read_dump(path: &str, like: &Solution3D) -> Result<Solution3D, Box<dyn Error>> {
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let mut out = like.clone();
    let expected = header(like);
    let n: usize = fields_mut(&mut out).iter().map(|f| f.len()).sum();
    if bytes.len() != expected.len() + 8 * n || bytes[..expected.len()] != expected[..] {
        return Err(format!("{path} is of another domain").into());
    }
    let mut words = bytes[expected.len()..].as_chunks::<8>().0.iter();
    for field in fields_mut(&mut out) {
        for (x, word) in field.iter_mut().zip(&mut words) {
            *x = f64::from_le_bytes(*word);
        }
    }
    Ok(out)
}
