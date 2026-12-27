//! The shore elements' scheme on a real shore, as device runs (`dgcom-gpu
//! shore`; not in `all`: it takes minutes).
//!
//! `phase0`, `momentum3d` and `step3d` hold the shore schemes' kernels to
//! the CPU's bits on the gates' beach, and `judges` holds rest and the
//! tracers there over forty steps. What the bed-alone subcells
//! (`ShoreScheme::ShallowLines`, the default, and `FirstOrder`) were built
//! for is a steep shore element of a bed that is not smoothed (TODO P1.3,
//! `docs/stratified-rest-over-steep-beds.md`, "The shore elements'
//! barotropic exchange"): nodes from 71 m of water to land inside one
//! element, where the subcells with the state's limited slopes grew a mode
//! at rest with an e-folding of 2.1 h under HLL. These are dgcom's gates of it
//! on their fixtures, cut-outs of the Frøya coastline mesh on its bed
//! (`tests/data/`, `dgcom::mesh::parse_patch_fixture`), as device runs with
//! the CPU's kernels beside them:
//!
//! - **a steep shore element at rest**
//!   (`a_steep_shore_element_holds_at_rest_with_every_shore_scheme`:
//!   the 52 elements around the mesh's element 2926, 30 s steps): with the
//!   default scheme the pseudo-energy of a random departure falls from 2 h to
//!   8 h and on to 16 h and rises over no step. With the stratification's
//!   depth-mean force over the columns' own depths, not the flux's adjoint
//!   (the mutant), it falls too, to 0.2990 of its start at 16 h for 0.2986:
//!   rest does not tell the two apart here, the samples' agreement with the
//!   CPU's kernels does (what rest does tell apart, `heights` shows);
//! - **two shore elements side by side at rest**
//!   (`two_shore_elements_side_by_side_hold_at_rest_at_equal_heights`: the
//!   12 elements around 9092, 18 s steps): the scheme at equal heights
//!   with the default scheme, what a bed that is not smoothed takes, falls
//!   from 24 h to 48 h and rises over no step;
//! - **a 2 m seiche** (`a_strong_seiche_keeps_the_routed_elements_tracers_in_range`:
//!   the 2926 patch, 5 s steps for 5 min, the scheme at equal heights, the
//!   runs' limiter and implicit vertical split): T and S stay near the range
//!   of their start in the patch and in the elements whose pairs the routes
//!   take, the volume, the heat and the salt are kept; without the routes on
//!   the shore elements' own interfaces (the mutant) the patch leaves its
//!   range.
//!
//! As in `heights`, the closure is GLS at its floor with the gates'
//! viscosity as its background where dgcom's gates have constant mixing
//! (the device runs GLS alone), and the integrator is the case runner's
//! (SSP-RK(4,3) in both modes; dgcom's first and third gate take SSP-RK3),
//! so the samples are these runs' own, each beside the CPU's kernels on the
//! same model. A departure is random in every unknown of the columns that
//! are not thin (`heights::seeded`), where dgcom's gates take it through
//! the pseudo-energy's coordinates.
//!
//! Measured 2026-12-11 with `FirstOrder` (RTX 4060, `--no-fmad`):
//! `notes/gpu.md`, "The first-order shore flux on the device".

use std::error::Error;
use std::sync::Arc;

use dgcom::Reflective2D;
use dgcom::equations::ShallowWater2D;
use dgcom::mesh::parse_patch_fixture;
use dgcom::operators::{DGOperators2D, GeometricFactors2D};
use dgcom::physics::{
    BottomDrag3D, Hydrostatic3D, ImplicitVerticalAdvection, LinearEOS, PhysicsBuilder, ShoreScheme,
};
use dgcom::solver::rhs::ShorePairing;
use dgcom::solver::state::Solution3D;
use dgcom::solver::{
    StandardLimiter2D, TracerLimiter3DConfig, TracerLimiterType3D, TracerReferenceProfile,
    WetDryConfig,
};
use dgcom::source::CoriolisSource2D;
use dgcom::types::ElementIndex;
use dgcom::vertical::{SigmaGrid, SongHaidvogelStretching};

use crate::heights::{
    AGREEMENT, History, NO_FORCING, Schedule, agreement, mixing_at_its_floor, on_cpu, on_device,
    seeded, steps_on_cpu, steps_on_device,
};
use crate::judges::Tally;
use crate::step3d::Physics;
use crate::swe2d::{Gpu, ORDER};
use crate::transport3d::{G, LEVELS, RHO0};

/// The cut-outs: the 52 elements within 1500 m of the coastline mesh's
/// element 2926 (its element 17 has nodes from 71 m of water to land), and
/// the 12 within 350 m of 9092 (two shore elements side by side, 0 to
/// 104 m of water inside one), both on the bed that is not smoothed.
const PATCH_2926: &str = include_str!("../../tests/data/froya_shore_patch_2926.txt");
const PATCH_9092: &str = include_str!("../../tests/data/froya_shore_patch_9092.txt");

/// dgcom's gates' steps and samples (the steep shore element's with a
/// third at 16 h: a departure random in every unknown holds less of a
/// growing mode than the gate's, and shows it later).
const STEEP: Schedule = Schedule {
    dt: 30.0,
    hours: &[2.0, 8.0, 16.0],
};
const SIDE_BY_SIDE: Schedule = Schedule {
    dt: 18.0,
    hours: &[24.0, 48.0],
};
/// The largest rise of the pseudo-energy over a step, of itself (dgcom's
/// gates ask 1e-9).
const RISE_BAR: f64 = 1e-9;
/// The seiche: its tilt from end to end (m), its step (s) and its steps
/// (5 min).
const TILT: f64 = 2.0;
const SEICHE_DT: f64 = 5.0;
const SEICHE_STEPS: usize = 60;
/// How far outside the start's ranges T (°C) and S may get in the seiche,
/// and how far the patch must get without the shore routes (dgcom's
/// gate's bars).
const RANGE_BAR: [f64; 2] = [0.15, 0.07];
const CONTROL_RANGE: f64 = 0.5;
/// The volume's, the heat's and the salt's relative change over the seiche
/// (dgcom's gate's bar).
const TOTALS_BAR: f64 = 1e-11;
/// The seiche's excursions on the device against the CPU's kernels', of
/// the excursion, in a build with multiply–add contraction (`agreement`):
/// sixty steps' round-off (measured 2026-12-11: 1.1e-11; a limited layer
/// that a threshold decides otherwise would show here).
const SEICHE_AGREEMENT: f64 = 1e-8;

/// What a patch's model takes (dgcom's `PatchOptions`).
#[derive(Clone, Copy)]
struct Scheme {
    /// The stratification's depth-mean force in a shore element is the
    /// adjoint of the default scheme's flux (`Hydrostatic3D::shore_pairing`
    /// as `ShoreScheme::ShallowLines` sets it), not over the columns' own
    /// depths
    adjoint_force: bool,
    /// `Hydrostatic3D::with_equal_heights` ...
    equal_heights: bool,
    /// ... with the routes on the shore elements' own interfaces
    /// (`with_shore_routes`)
    shore_routes: bool,
    /// As a run: the tracer limiter (horizontal Kuzmin about the
    /// reference) and the vertical advection's implicit split
    as_a_run: bool,
}

/// dgcom's `patch_physics` with the device's closure: a patch fixture at
/// rest under Frøya's summer pycnocline (T 4 °C warmer
/// and S 1.5 fresher above ≈ 15 m, 0.002 °C/m below) as its reference, 20
/// stretched levels, a log-layer bottom drag, Smagorinsky 0.1; the physics
/// and its water at rest.
fn patch(text: &str, scheme: Scheme) -> (Physics, Solution3D) {
    let (mesh, bathymetry) = parse_patch_fixture(text).expect("the patch fixture");
    let ops = Arc::new(DGOperators2D::new(ORDER));
    assert_eq!(bathymetry.n_nodes, ops.n_nodes, "the fixtures are P2");
    let (mesh, bathymetry) = (Arc::new(mesh), Arc::new(bathymetry));
    let geom = Arc::new(GeometricFactors2D::compute(&mesh, &ops));
    let coriolis = CoriolisSource2D::f_plane(1.31e-4);
    let swe = PhysicsBuilder::swe_2d(
        mesh.clone(),
        ops.clone(),
        geom.clone(),
        ShallowWater2D::new(G),
        Reflective2D::new(),
    )
    .with_bathymetry(bathymetry.clone())
    .with_limiter(StandardLimiter2D::Positivity(WetDryConfig::DEFAULT_H_DRY))
    .with_wet_dry(WetDryConfig::default())
    .with_source(coriolis)
    .build();
    let sigma = SigmaGrid::new(LEVELS, SongHaidvogelStretching::new(5.0, 0.4, 10.0));
    let eos = LinearEOS::default();
    let mut physics = Hydrostatic3D::new(
        mesh.clone(),
        ops.clone(),
        geom,
        Arc::new(sigma.clone()),
        bathymetry.clone(),
        Arc::new(coriolis),
        eos,
        mixing_at_its_floor(),
        swe,
        NO_FORCING,
        G,
        RHO0,
    )
    .with_bottom_drag(BottomDrag3D::log_layer(0.003))
    .with_smagorinsky_viscosity(0.1)
    .with_shore_scheme(ShoreScheme::ShallowLines);
    if !scheme.adjoint_force {
        physics.shore_pairing = ShorePairing::ColumnTransports;
    }
    // The pycnocline, sampled every 5 cm over the bed's heights
    let pycnocline = move |z: f64| {
        let step = 0.5 * (1.0 + ((z + 15.0) / 4.0).tanh());
        (
            eos.t0 + 4.0 * step + 0.002 * z.min(0.0),
            eos.s0 - 1.5 * step,
        )
    };
    let (deepest, highest) = bathymetry
        .data
        .iter()
        .fold((0.0_f64, 0.0_f64), |(lo, hi), &b| (lo.min(b), hi.max(b)));
    let (bottom, top) = (deepest - 1.0, highest + 1.0);
    let n = ((top - bottom) / 0.05).ceil() as usize + 1;
    let reference = Arc::new(TracerReferenceProfile::from_fn(bottom, top, n, pycnocline));
    let mut state = Solution3D::new(mesh.n_elements, ops.n_nodes, LEVELS);
    for idx in 0..mesh.n_elements * ops.n_nodes {
        let b = bathymetry.data[idx];
        let eta = b.max(0.0);
        state.eta.data[idx] = eta;
        for (l, &s) in sigma.sigma_rho().iter().enumerate() {
            (state.temp[idx * LEVELS + l], state.salt[idx * LEVELS + l]) =
                reference.at(eta + s * (eta - b));
        }
    }
    physics.update_density(&mut state);
    let physics = if scheme.as_a_run {
        physics.with_tracer_limiter(
            TracerLimiter3DConfig {
                limiter_type: TracerLimiterType3D::HorizontalKuzmin { relaxation: 1.0 },
                ..TracerLimiter3DConfig::default()
            }
            .with_reference_profile(reference.clone()),
        )
    } else {
        physics
    };
    let physics = if scheme.equal_heights {
        physics
            .with_equal_heights(true)
            .with_shore_routes(scheme.shore_routes)
    } else {
        physics
    };
    let physics = physics.with_reference_profile(reference);
    let physics = if scheme.as_a_run {
        physics.with_implicit_vertical_advection(ImplicitVerticalAdvection::default())
    } else {
        physics
    };
    (physics, state)
}

/// How many elements of `rest` have a thin column, and how many are on the
/// 2D kernel's subcells without one.
fn shore_elements(physics: &Physics, rest: &Solution3D) -> (usize, usize) {
    let (nn, bed) = (rest.n_nodes, &physics.bathymetry.data);
    let (thin, subcells) = (physics.min_column_depth, physics.subcell_depth());
    let mut counts = (0, 0);
    for k in 0..rest.n_elements {
        let shallowest = (0..nn)
            .map(|i| rest.eta.data[k * nn + i] - bed[k * nn + i])
            .fold(f64::INFINITY, f64::min);
        if shallowest < thin {
            counts.0 += 1;
        } else if shallowest < subcells {
            counts.1 += 1;
        }
    }
    counts
}

/// A patch at rest from a seeded departure, on the CPU's kernels and on
/// the device; the two histories, printed.
fn at_rest(
    gpu: &Arc<Gpu>,
    text: &str,
    scheme: Scheme,
    schedule: Schedule,
    what: &str,
) -> Result<(History, History), Box<dyn Error>> {
    let (physics, rest) = patch(text, scheme);
    let (thin, between) = shore_elements(&physics, &rest);
    println!(
        "{what}: {} P{ORDER} elements × {LEVELS} levels ({thin} with a thin column, {between} \
         on the subcells without one), a departure of 1e-6 in every unknown, {} steps of {} s",
        rest.n_elements,
        schedule.steps(),
        schedule.dt
    );
    let start = seeded(&physics, &rest);
    let cpu = on_cpu(&physics, &rest, &start, schedule);
    let device = on_device(gpu, &physics, &rest, &start, schedule)?;
    println!(
        "  the CPU's kernels: {} ({:.1} ms a step)",
        cpu.line(),
        cpu.ms
    );
    Ok((cpu, device))
}

/// The largest of `a` and `b`, not a number if either is.
fn worst(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

/// What a seiche does to the tracers (dgcom's `patch_seiche`): how far T
/// and S lie outside the ranges of their start, over every step.
struct Excursions<'a> {
    physics: &'a Physics,
    /// The start's ranges of T and S in the columns that are not thin
    ranges: [(f64, f64); 2],
    /// The start's volume, heat and salt
    start: [f64; 3],
    /// The furthest outside so far (°C, psu): the patch's, ...
    patch: [f64; 2],
    /// ... and the elements' off the subcells (every column deeper than
    /// twice the thin depth: the ones whose pairs the routes take)
    routed: [f64; 2],
    /// The largest depth-mean speed so far in water deeper than 10 m (m/s)
    current: f64,
    /// The volume's, the heat's and the salt's relative change, now
    totals: [f64; 3],
}

impl<'a> Excursions<'a> {
    fn new(physics: &'a Physics, start: &Solution3D) -> Self {
        let mut excursions = Self {
            physics,
            ranges: [(0.0, 0.0); 2],
            start: [0.0; 3],
            patch: [0.0; 2],
            routed: [0.0; 2],
            current: 0.0,
            totals: [0.0; 3],
        };
        excursions.ranges = [
            excursions.range(start, &start.temp),
            excursions.range(start, &start.salt),
        ];
        excursions.start = excursions.inventories(start);
        excursions
    }

    fn depth(&self, state: &Solution3D, idx: usize) -> f64 {
        state.eta.data[idx] - self.physics.bathymetry.data[idx]
    }

    /// The range of `field` in the columns of `state` that are not thin.
    fn range(&self, state: &Solution3D, field: &[f64]) -> (f64, f64) {
        let nl = state.n_levels;
        (0..state.n_elements * state.n_nodes)
            .filter(|&idx| self.depth(state, idx) >= self.physics.min_column_depth)
            .flat_map(|idx| &field[idx * nl..(idx + 1) * nl])
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &c| {
                (lo.min(c), hi.max(c))
            })
    }

    /// The volume, the heat and the salt of `state`.
    fn inventories(&self, state: &Solution3D) -> [f64; 3] {
        let (nn, nl) = (state.n_nodes, state.n_levels);
        let d_sigma = self.physics.sigma.d_sigma();
        let mut totals = [0.0; 3];
        for idx in 0..state.n_elements * nn {
            let volume = self.physics.geom.node_mass(idx / nn, idx % nn) * self.depth(state, idx);
            let mean =
                |field: &[f64]| -> f64 { (0..nl).map(|l| d_sigma[l] * field[idx * nl + l]).sum() };
            totals[0] += volume;
            totals[1] += volume * mean(&state.temp);
            totals[2] += volume * mean(&state.salt);
        }
        totals
    }

    fn step(&mut self, state: &Solution3D) {
        let (nn, nl) = (state.n_nodes, state.n_levels);
        let fields = [&state.temp, &state.salt];
        for (c, field) in fields.into_iter().enumerate() {
            let (lo0, hi0) = self.ranges[c];
            let (lo, hi) = self.range(state, field);
            self.patch[c] = worst(self.patch[c], (lo0 - lo).max(hi - hi0).max(0.0));
        }
        let thin = self.physics.min_column_depth;
        for k in 0..state.n_elements {
            if (0..nn).any(|i| self.depth(state, k * nn + i) <= 2.0 * thin) {
                continue;
            }
            for (c, field) in fields.into_iter().enumerate() {
                let (lo0, hi0) = self.ranges[c];
                for &value in &field[k * nn * nl..(k + 1) * nn * nl] {
                    self.routed[c] = worst(self.routed[c], (lo0 - value).max(value - hi0));
                }
            }
        }
        for idx in 0..state.n_elements * nn {
            if self.depth(state, idx) > 10.0 {
                let speed = state.ubar.data[idx].hypot(state.vbar.data[idx]);
                self.current = worst(self.current, speed);
            }
        }
        let now = self.inventories(state);
        for (change, (now, start)) in self.totals.iter_mut().zip(now.iter().zip(&self.start)) {
            *change = now / start - 1.0;
        }
    }

    fn report(&self, ms: f64) -> Seiche {
        Seiche {
            patch: self.patch,
            routed: self.routed,
            current: self.current,
            totals: self.totals,
            ms,
        }
    }
}

/// What a seiche's run measured ([`Excursions`]), and the wall time of a
/// step (ms).
struct Seiche {
    patch: [f64; 2],
    routed: [f64; 2],
    current: f64,
    totals: [f64; 3],
    ms: f64,
}

impl Seiche {
    fn line(&self) -> String {
        format!(
            "T {:.3e} °C and S {:.3e} outside the start's ranges in the patch, {:.3e} and \
             {:.3e} in the routed elements; depth-mean currents to {:.2} m/s; the volume, the \
             heat and the salt changed by {:.1e}, {:.1e} and {:.1e} of themselves",
            self.patch[0],
            self.patch[1],
            self.routed[0],
            self.routed[1],
            self.current,
            self.totals[0],
            self.totals[1],
            self.totals[2]
        )
    }

    fn in_range(&self) -> bool {
        (0..2).all(|c| self.patch[c] < RANGE_BAR[c] && self.routed[c] < RANGE_BAR[c])
    }

    fn keeps_its_totals(&self) -> bool {
        self.totals.iter().all(|t| t.abs() < TOTALS_BAR)
    }

    /// How far these excursions are from `other`'s, of an excursion.
    fn apart(&self, other: &Self) -> f64 {
        self.patch
            .iter()
            .chain(&self.routed)
            .zip(other.patch.iter().chain(&other.routed))
            .map(|(a, b)| (a / b - 1.0).abs())
            .fold(0.0_f64, |m, x| if x.is_nan() { x } else { m.max(x) })
    }
}

/// The seiche's start (dgcom's `patch_seiche`): the free surface half a
/// cosine across the patch in `x`, [`TILT`] from end to end, over water at
/// rest in the reference at its levels' heights (the stratification is
/// level and the tilt is the whole departure).
fn tilted(physics: &Physics, rest: &Solution3D) -> Solution3D {
    let (nn, nl) = (rest.n_nodes, rest.n_levels);
    let n2 = rest.n_elements * nn;
    let reference = physics
        .reference_profile()
        .expect("the fixture's reference");
    let x_of = |idx: usize| {
        let (r, s) = (physics.ops.nodes_r[idx % nn], physics.ops.nodes_s[idx % nn]);
        physics
            .mesh
            .reference_to_physical(ElementIndex::new(idx / nn), r, s)[0]
    };
    let (x_min, x_max) = (0..n2).fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), idx| {
        (lo.min(x_of(idx)), hi.max(x_of(idx)))
    });
    let mut state = rest.clone();
    for idx in 0..n2 {
        let across = (x_of(idx) - x_min) / (x_max - x_min);
        let level = 0.5 * TILT * (std::f64::consts::PI * across).cos();
        let bed = physics.bathymetry.data[idx];
        let eta = bed.max(level);
        state.eta.data[idx] = eta;
        for (l, &s) in physics.sigma.sigma_rho().iter().enumerate() {
            (state.temp[idx * nl + l], state.salt[idx * nl + l]) =
                reference.at(eta + s * (eta - bed));
        }
    }
    physics.update_density(&mut state);
    state
}

/// The seiche of a patch's model, on the CPU's kernels and on the device.
fn seiche(gpu: &Arc<Gpu>, scheme: Scheme) -> Result<(Seiche, Seiche), Box<dyn Error>> {
    let (physics, rest) = patch(PATCH_2926, scheme);
    let start = tilted(&physics, &rest);
    let mut excursions = Excursions::new(&physics, &start);
    let ms = steps_on_cpu(&physics, &start, SEICHE_DT, SEICHE_STEPS, |state| {
        excursions.step(state)
    });
    let cpu = excursions.report(ms);
    let mut excursions = Excursions::new(&physics, &start);
    let ms = steps_on_device(gpu, &physics, &start, SEICHE_DT, SEICHE_STEPS, |state| {
        excursions.step(state)
    })?;
    Ok((cpu, excursions.report(ms)))
}

/// The shore patches at rest and under a seiche, on the device and on the
/// CPU's kernels.
pub fn run(gpu: &Arc<Gpu>) -> Result<(), Box<dyn Error>> {
    println!("== The shore elements' scheme on a real shore, as device runs (TODO P1.3) ==");
    let mut tally = Tally::default();
    let agree = |tally: &mut Tally, device: &History, cpu: &History| {
        let apart = device.apart(cpu);
        let (bar, words) = agreement(AGREEMENT);
        tally.judge(
            "the device's samples are the CPU's kernels'",
            &format!("apart by {apart:.1e} of a sample at the most; {words}"),
            apart <= bar,
        );
    };

    // A steep shore element at rest
    let default = Scheme {
        adjoint_force: true,
        equal_heights: false,
        shore_routes: false,
        as_a_run: false,
    };
    let (cpu, device) = at_rest(
        gpu,
        PATCH_2926,
        default,
        STEEP,
        "a steep shore element at rest",
    )?;
    tally.judge(
        "beside a steep shore element at rest the pseudo-energy falls on the device",
        &format!(
            "{} ({:.1} ms a step); it must fall from sample to sample and rise over no step \
             by more than {RISE_BAR:.0e}",
            device.line(),
            device.ms
        ),
        device.falls() && device.rise <= RISE_BAR,
    );
    agree(&mut tally, &device, &cpu);
    let (_, columns) = at_rest(
        gpu,
        PATCH_2926,
        Scheme {
            adjoint_force: false,
            ..default
        },
        STEEP,
        "... with the force over the columns' own depths",
    )?;
    tally.mutant(
        "the stratification's depth-mean force over the columns' own depths, not the adjoint of \
         the shore elements' flux",
        &format!(
            "{}, apart from the CPU's kernels with the adjoint by {:.1e} of a sample",
            columns.line(),
            columns.apart(&cpu)
        ),
        columns.apart(&cpu).is_nan() || columns.apart(&cpu) > 10.0 * AGREEMENT,
    );

    // Two shore elements side by side at rest, at equal heights
    let scheme = Scheme {
        adjoint_force: true,
        equal_heights: true,
        shore_routes: true,
        as_a_run: false,
    };
    let (cpu, device) = at_rest(
        gpu,
        PATCH_9092,
        scheme,
        SIDE_BY_SIDE,
        "two shore elements side by side at rest, the scheme at equal heights",
    )?;
    tally.judge(
        "at equal heights the pseudo-energy falls on the device",
        &format!(
            "{} ({:.1} ms a step); it must fall from sample to sample and rise over no step \
             by more than {RISE_BAR:.0e}",
            device.line(),
            device.ms
        ),
        device.falls() && device.rise <= RISE_BAR,
    );
    agree(&mut tally, &device, &cpu);

    // The seiche
    println!(
        "a {TILT} m seiche over the steep shore element's patch, the scheme at equal heights, \
         the runs' limiter and implicit vertical split: {SEICHE_STEPS} steps of {SEICHE_DT} s"
    );
    let as_a_run = Scheme {
        as_a_run: true,
        ..scheme
    };
    let (cpu, device) = seiche(gpu, as_a_run)?;
    println!(
        "  the CPU's kernels: {} ({:.1} ms a step)",
        cpu.line(),
        cpu.ms
    );
    tally.judge(
        "the seiche is strong",
        &format!(
            "depth-mean currents to {:.2} m/s in water deeper than 10 m; over 0.5",
            device.current
        ),
        device.current > 0.5,
    );
    tally.judge(
        "T and S stay near the ranges of their start on the device",
        &format!(
            "{} ({:.1} ms a step); under {} °C and {}",
            device.line(),
            device.ms,
            RANGE_BAR[0],
            RANGE_BAR[1]
        ),
        device.in_range(),
    );
    tally.judge(
        "the volume, the heat and the salt are kept on the device",
        &format!("under {TOTALS_BAR:.0e} of themselves"),
        device.keeps_its_totals(),
    );
    let apart = device.apart(&cpu);
    let (bar, words) = agreement(SEICHE_AGREEMENT);
    tally.judge(
        "the device's excursions are the CPU's kernels'",
        &format!("apart by {apart:.1e} of an excursion at the most; {words}"),
        apart <= bar,
    );
    let (_, device) = seiche(
        gpu,
        Scheme {
            shore_routes: false,
            ..as_a_run
        },
    )?;
    tally.mutant(
        "the shore elements' own interfaces along the σ-levels, not along their routes",
        &device.line(),
        device.patch[0].is_nan() || device.patch[0] > CONTROL_RANGE,
    );
    tally.verdict("the device's runs on the shore patches")
}
