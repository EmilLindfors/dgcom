//! Cost of a case's spectral waves (`[waves]`) on their own mesh, what they
//! come to under a steady wind, and that sea against another run's.
//!
//! ```text
//! cargo run --release --no-default-features --features parallel,simd --example profile_waves -- \
//!     <case.toml> [--set waves.implicit=true]... steps=20
//! ```
//!
//! The model is the one `dgcom run` couples (`CaseFile::wave_model`: the
//! case's spectrum, sources, integration, substeps and Courant number), over
//! still water, starting everywhere from the case's sea (the parent's mean
//! along the open boundary with `[waves.spectra]`) and holding it at the open
//! boundary, under a uniform wind.
//!
//! - `steps=N` (20): the steps timed, whole and by parts;
//! - `wind=U` (10 m/s) and `from=D` (270°, the bearing it comes from);
//! - `hours=H`: run on to H model hours, the last step landing on it;
//! - `nodes=FILE`: write the sea at every node there;
//! - `reference=FILE`: compare it, node by node, with an earlier run's
//!   `nodes=` file (another integration, step or limiter on the same mesh).
//!
//! The coupling to the case's circulation is built and its exchange timed
//! where the waves have a mesh of their own.

use std::error::Error;
use std::fmt::Write as _;
use std::time::Instant;

use dgcom::case::Domain;
use dgcom::solver::{SWESolution2D, SWEState2D};
use dgcom::types::ElementIndex;
use dgcom::waves::{
    StokesDriftField, WaveCoupling2D, WaveModel2D, WaveParameters, WaveSolution, WaveWorkspace,
    Wind, group_velocity, wavenumber,
};

#[path = "common/arguments.rs"]
mod arguments;
#[path = "common/case_arguments.rs"]
mod case_arguments;

fn main() -> Result<(), Box<dyn Error>> {
    let (case, args) = case_arguments::read()?;
    let steps: usize = args.value("steps", 20)?;
    let speed: f64 = args.value("wind", 10.0)?;
    let from: f64 = args.value("from", 270.0)?;
    let end = 3600.0 * args.value("hours", 0.0)?;
    let (nodes, reference) = (args.get("nodes").cloned(), args.get("reference").cloned());
    args.refuse_unread()?;
    if steps == 0 {
        return Err("steps=0: at least one".into());
    }

    let domain = case.build_domain()?;
    let waves = case.wave_model(&domain)?;
    let (cfl, start) = (waves.cfl, waves.start);
    let mut model = waves.model.with_boundary_spectrum(&start).with_wind(Wind {
        u10: speed,
        // Travelling to, counter-clockwise from the mesh's x
        direction: (270.0 - from).to_radians(),
    });
    let (ne, np, nc) = (
        model.mesh.n_elements,
        model.n_points(),
        model.grid.n_components(),
    );
    println!(
        "{ne} elements (P{}), {np} nodes × {nc} components = {:.1} M unknowns",
        model.ops.order,
        (np * nc) as f64 / 1e6
    );
    let dt = model.compute_dt(cfl);
    report_step(&model, cfl, dt);

    let mut n = model.uniform_state(&start);
    let mut ws = WaveWorkspace::default();
    let mut t = 0.0;
    for _ in 0..2 {
        model.step(&mut n, dt, &mut ws);
        t += dt;
    }
    let (mut whole, mut sources) = (Vec::new(), Vec::new());
    for _ in 0..steps {
        let clock = Instant::now();
        model.step(&mut n, dt, &mut ws);
        whole.push(clock.elapsed().as_secs_f64());
        t += dt;
        let mut scratch = n.clone();
        let clock = Instant::now();
        model.apply_sources(&mut scratch, dt);
        sources.push(clock.elapsed().as_secs_f64());
    }
    // The parts of a step that run node by node, each alone (with its own
    // transposes to node-major and back)
    let timed = |f: &mut dyn FnMut(&mut WaveSolution)| {
        let times = (0..steps)
            .map(|_| {
                let mut scratch = n.clone();
                let clock = Instant::now();
                f(&mut scratch);
                clock.elapsed().as_secs_f64()
            })
            .collect();
        1e3 * median(times)
    };
    let refraction = timed(&mut |s| model.apply_implicit_refraction(s, 0.5 * dt));
    let shift = timed(&mut |s| model.apply_implicit_frequency_shift(s, 0.5 * dt));
    let quadruplets = model.sources.quadruplets.take();
    let without_dia = timed(&mut |s| model.apply_sources(s, dt));
    model.sources.quadruplets = quadruplets;
    let (whole, sources) = (1e3 * median(whole), 1e3 * median(sources));
    println!(
        "  {whole:.1} ms a step: propagation {:.1} ms, sources {sources:.1} ms ({:.1} ms of it the \
         DIA); {:.0} ns per component and node",
        whole - sources,
        sources - without_dia,
        1e6 * whole / (np * nc) as f64,
    );
    println!(
        "  alone: a half-step of implicit refraction {refraction:.1} ms, of frequency shifting \
         {shift:.1} ms"
    );
    println!("  {:.0} s of wall time per model hour", 3.6 * whole / dt);
    if end > t {
        let clock = Instant::now();
        while t < end {
            let last = end - t <= dt;
            model.step(&mut n, dt.min(end - t), &mut ws);
            t = if last { end } else { t + dt };
        }
        println!(
            "  on in {:.0} s of wall time",
            clock.elapsed().as_secs_f64()
        );
    }

    let sea = model.parameters(&n);
    println!(
        "after {t:.0} s: H_s ≤ {:.2} m, total action {:.3e}",
        sea.iter().map(|p| p.hs).fold(0.0, f64::max),
        model.total_action(&n)
    );
    report_depth_limit(&model, &sea);
    if let Some(path) = &nodes {
        std::fs::write(path, nodes_text(&model, &sea, t))?;
        println!("  the sea at the nodes → {path}");
    }
    if let Some(path) = &reference {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        compare(&model, &sea, path, &read_nodes(&text)?)?;
    }
    if !std::sync::Arc::ptr_eq(&model.mesh, &domain.mesh) {
        report_exchange(&mut model, &n, &domain, whole);
    }
    if dgcom::profiling::enabled() {
        print!("{}", dgcom::profiling::report());
    }
    Ok(())
}

fn median(mut times: Vec<f64>) -> f64 {
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

/// The step, the part of it the geographic propagation alone allows, and
/// what local time stepping could save.
fn report_step(model: &WaveModel2D, cfl: f64, dt: f64) {
    let (nn, sigma) = (model.ops.n_nodes, model.grid.sigma[0]);
    let g = model.sources.g;
    let own: Vec<f64> = (0..model.mesh.n_elements)
        .map(|k| {
            let speed = model.depth()[k * nn..(k + 1) * nn]
                .iter()
                .map(|&d| group_velocity(sigma, wavenumber(sigma, d, g), d))
                .fold(0.0, f64::max);
            cfl * model.geom.element_size(k) / ((2 * model.ops.order + 1) as f64 * speed)
        })
        .collect();
    let least = own.iter().copied().fold(f64::INFINITY, f64::min);
    println!(
        "  step {dt:.3} s at CFL {cfl}; of each of its propagation substeps the elements' own \
         bounds are {least:.3}–{:.1} s, each at its own would save up to {:.1}×",
        own.iter().copied().fold(0.0, f64::max),
        own.len() as f64 / own.iter().map(|dt| least / dt).sum::<f64>()
    );
}

/// The nodes whose sea stands at breaking's `H_rms = γ d`, by depth.
fn report_depth_limit(model: &WaveModel2D, sea: &[WaveParameters]) {
    let Some((_, gamma)) = model.sources.breaking else {
        return;
    };
    let mut line = format!(
        "  at breaking's H_rms = γd ({}):",
        if model.sources.depth_limit {
            "the depth limit"
        } else {
            "or above, no limit"
        }
    );
    for (name, depths) in BANDS {
        let (mut at, mut all) = (0, 0);
        for (w, d) in sea.iter().zip(model.depth()) {
            if depths.contains(d) {
                all += 1;
                at += usize::from(w.hs / 2f64.sqrt() >= (1.0 - 1e-6) * gamma * d);
            }
        }
        let _ = write!(line, " {name} {at} of {all};");
    }
    println!("{}", line.trim_end_matches(';'));
}

/// Bands of depth (m) the nodes are reported in.
const BANDS: [(&str, std::ops::Range<f64>); 6] = [
    ("< 1 m", 0.0..1.0),
    ("1–3 m", 1.0..3.0),
    ("3–10 m", 3.0..10.0),
    ("10–30 m", 10.0..30.0),
    ("30–100 m", 30.0..100.0),
    ("> 100 m", 100.0..f64::INFINITY),
];

/// The sea at a node: position (m), depth (m), H_s (m), T_m01 (s) and mean
/// direction (degrees, travelling to, counter-clockwise from the mesh's x).
struct Node {
    position: [f64; 2],
    depth: f64,
    hs: f64,
    tm01: f64,
    direction: f64,
}

fn nodes(model: &WaveModel2D, sea: &[WaveParameters]) -> Vec<Node> {
    let ops = &model.ops;
    sea.iter()
        .enumerate()
        .map(|(p, w)| {
            let (k, i) = (p / ops.n_nodes, p % ops.n_nodes);
            Node {
                position: model.mesh.reference_to_physical(
                    ElementIndex::new(k),
                    ops.nodes_r[i],
                    ops.nodes_s[i],
                ),
                depth: model.depth()[p],
                hs: w.hs,
                tm01: w.tm01,
                direction: w.direction.to_degrees(),
            }
        })
        .collect()
}

fn nodes_text(model: &WaveModel2D, sea: &[WaveParameters], t: f64) -> String {
    let mut text = format!(
        "# The waves at every node after {t:.1} s\n# x (m), y (m), depth (m), H_s (m), T_m01 (s), \
         mean direction (deg, travelling to, counter-clockwise from x)\n"
    );
    for n in nodes(model, sea) {
        let [x, y] = n.position;
        let _ = writeln!(
            text,
            "{x:.3} {y:.3} {:.4} {:.6} {:.5} {:.4}",
            n.depth, n.hs, n.tm01, n.direction
        );
    }
    text
}

fn read_nodes(text: &str) -> Result<Vec<Node>, String> {
    text.lines()
        .filter(|line| !line.starts_with('#') && !line.trim().is_empty())
        .map(|line| {
            let v: Vec<f64> = line
                .split_whitespace()
                .map(|x| x.parse().map_err(|e| format!("{line}: {e}")))
                .collect::<Result<_, _>>()?;
            // (a seventh column, the spread, in files older than this tool)
            let [x, y, depth, hs, tm01, direction] = v
                .first_chunk::<6>()
                .copied()
                .ok_or_else(|| format!("{line}: six numbers"))?;
            Ok(Node {
                position: [x, y],
                depth,
                hs,
                tm01,
                direction,
            })
        })
        .collect()
}

/// This sea against `there`'s at the nodes with one worth comparing, by
/// depth.
fn compare(
    model: &WaveModel2D,
    sea: &[WaveParameters],
    path: &str,
    there: &[Node],
) -> Result<(), String> {
    const HS_MIN: f64 = 0.1;
    let here = nodes(model, sea);
    let same = |(a, b): (&Node, &Node)| {
        (a.position[0] - b.position[0]).hypot(a.position[1] - b.position[1]) < 0.01
    };
    if here.len() != there.len() || !here.iter().zip(there).all(same) {
        return Err(format!("{path} is of another mesh"));
    }
    let pairs: Vec<(&Node, &Node)> = here
        .iter()
        .zip(there)
        .filter(|(_, r)| r.hs >= HS_MIN)
        .collect();
    println!(
        "\nagainst {path} ({} of {} nodes with H_s ≥ {HS_MIN} m there):",
        pairs.len(),
        here.len()
    );
    let summary = |label: &str, pairs: &[(&Node, &Node)]| {
        if pairs.is_empty() {
            return;
        }
        let mean = |f: &dyn Fn(&Node, &Node) -> f64| {
            pairs.iter().map(|(a, b)| f(a, b)).sum::<f64>() / pairs.len() as f64
        };
        let relative = |a: &Node, b: &Node| a.hs / b.hs - 1.0;
        let share =
            |bound: f64| 100.0 * mean(&|a, b| f64::from(u8::from(relative(a, b).abs() > bound)));
        println!(
            "  {label:>8} {:>6} nodes: ΔH_s bias {:+.4} m, RMS {:.4} m ({:.2} %), off by > 2 / 5 / \
             10 %: {:.2} / {:.2} / {:.2} % of them",
            pairs.len(),
            mean(&|a, b| a.hs - b.hs),
            mean(&|a, b| (a.hs - b.hs).powi(2)).sqrt(),
            100.0 * mean(&|a, b| relative(a, b).powi(2)).sqrt(),
            share(0.02),
            share(0.05),
            share(0.10)
        );
    };
    summary("all", &pairs);
    for (name, depths) in BANDS {
        let band: Vec<_> = pairs
            .iter()
            .copied()
            .filter(|(_, r)| depths.contains(&r.depth))
            .collect();
        summary(name, &band);
    }
    let line = |label: &str, key: &dyn Fn(&Node, &Node) -> f64| {
        let Some((a, b)) = pairs
            .iter()
            .max_by(|p, q| key(p.0, p.1).total_cmp(&key(q.0, q.1)))
        else {
            return;
        };
        println!(
            "  {label}: H_s {:.3} m here, {:.3} m there ({:+.1} %), at ({:.1}, {:.1}) km, {:.1} m \
             deep",
            a.hs,
            b.hs,
            100.0 * (a.hs / b.hs - 1.0),
            b.position[0] / 1e3,
            b.position[1] / 1e3,
            b.depth
        );
    };
    line("the highest here", &|a, _| a.hs);
    line("the highest there", &|_, b| b.hs);
    line("the furthest off", &|a, b| (a.hs - b.hs).abs());
    line("... of itself", &|a, b| (a.hs / b.hs - 1.0).abs());
    // Periods and directions where the sea is more than a ripple
    let seas: Vec<_> = pairs.iter().filter(|(_, r)| r.hs >= 0.5).collect();
    if !seas.is_empty() {
        let rms = |f: &dyn Fn(&Node, &Node) -> f64| {
            (seas.iter().map(|(a, b)| f(a, b).powi(2)).sum::<f64>() / seas.len() as f64).sqrt()
        };
        println!(
            "  where H_s ≥ 0.5 m ({} nodes): T_m01 RMS {:.2} %, mean direction RMS {:.2}°",
            seas.len(),
            100.0 * rms(&|a, b| a.tm01 / b.tm01 - 1.0),
            rms(&|a, b| (a.direction - b.direction + 180.0).rem_euclid(360.0) - 180.0)
        );
    }
    Ok(())
}

/// The coupling to the circulation's mesh, at rest: how the meshes cover
/// each other, and what an exchange costs beside a step of `step` ms.
fn report_exchange(model: &mut WaveModel2D, n: &WaveSolution, domain: &Domain, step: f64) {
    let clock = Instant::now();
    let coupling = WaveCoupling2D::new(
        model,
        domain.mesh.clone(),
        domain.ops.clone(),
        domain.geom.clone(),
    );
    let build = 1e3 * clock.elapsed().as_secs_f64();
    let (to_waves, to_circulation) = (coupling.to_waves(), coupling.to_circulation());
    println!(
        "\nthe coupling to the run's mesh ({} elements, P{}), built in {build:.0} ms: wave nodes \
         outside it {} of {} (up to {:.0} m), its nodes outside the waves' {} of {} (up to {:.0} m)",
        domain.mesh.n_elements,
        domain.ops.order,
        to_waves.n_outside(),
        to_waves.n_target_points(),
        to_waves.largest_gap(),
        to_circulation.n_outside(),
        to_circulation.n_target_points(),
        to_circulation.largest_gap()
    );
    let nn = domain.ops.n_nodes;
    let mut q = SWESolution2D::new(domain.mesh.n_elements, nn);
    for k in ElementIndex::iter(domain.mesh.n_elements) {
        for i in 0..nn {
            let h = (-domain.bathymetry.get(k, i)).max(0.0);
            q.set_state(k, i, SWEState2D::new(h, 0.0, 0.0));
        }
    }
    let time = |f: &mut dyn FnMut()| {
        let times = (0..5)
            .map(|_| {
                let clock = Instant::now();
                f();
                clock.elapsed().as_secs_f64()
            })
            .collect();
        1e3 * median(times)
    };
    let to_model = time(&mut || coupling.update_waves(model, &q, &domain.bathymetry));
    let model = &*model;
    let mut exchange = to_model;
    let mut line = format!("level and currents to the waves {to_model:.0} ms");
    let parts: [(&str, &dyn Fn()); 5] = [
        ("force", &|| {
            std::hint::black_box(coupling.force(model, n));
        }),
        ("bed stress", &|| {
            std::hint::black_box(coupling.bed_wave_stress(model, n, 1e-3));
        }),
        ("roughness", &|| {
            std::hint::black_box(coupling.surface_roughness(model, n, 0.6));
        }),
        ("Stokes drift", &|| {
            std::hint::black_box(coupling.stokes_drift(model, n));
        }),
        ("(Stokes drift on the waves' own mesh)", &|| {
            std::hint::black_box(StokesDriftField::new(model, n));
        }),
    ];
    for (i, (name, f)) in parts.iter().enumerate() {
        let ms = time(&mut || f());
        // (the last is within the one before)
        if i < 4 {
            exchange += ms;
        }
        let _ = write!(line, ", {name} {ms:.0} ms");
    }
    println!(
        "  an exchange {exchange:.0} ms ({:.1} wave steps): {line}",
        exchange / step
    );
}
