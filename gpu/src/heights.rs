//! The scheme at equal heights over days, as device runs (`dgcom-gpu
//! heights`; not in `all`: it takes minutes).
//!
//! `step3d` holds the scheme's kernels to the CPU's bits over four steps
//! and `judges` holds rest and the tracers over forty. What the scheme was
//! built for shows over days (TODO P1.3): the routes' slow mode over a
//! cliff, which the mass flux's head cures. dgcom's gate of it is
//! `the_mass_fluxs_head_holds_the_routes_at_rest_over_a_cliff`; this is
//! that gate's fixture on the device as a run takes it, the CPU's kernels
//! beside it:
//!
//! - the channel of eight 1 km elements between walls whose bed falls from
//!   300 to 15 m inside the fourth, a density linear in height
//!   (N = 0.03 s⁻¹) as the reference, the pairs at equal heights with or
//!   without the mass flux's head;
//! - the closure is GLS at its floor with the gate's viscosity (1e-3 m²/s)
//!   as its background, where the CPU's gate has constant mixing (the
//!   device runs GLS alone), and the integrator is the case runner's
//!   (SSP-RK(4,3) in both modes, where the gate has SSP-RK3) at the gate's
//!   36 s;
//! - the departure from rest is random in every unknown (1e-6 at most, the
//!   gate's `DGRS_SEED_STATE=1`), less what changes the volume, the heat or
//!   the salt;
//! - the measure is the gate's pseudo-energy (the kinetic, free-surface
//!   and available potential energy of the departure; dgcom's
//!   `EnergyCoordinates`, a test's) after every step.
//!
//! Judged on the device: with the head the pseudo-energy falls from sample
//! to sample and rises over no step by more than [`RISE_BAR`] of itself;
//! without it (the mutant) it does not fall from sample to sample, or
//! rises over single steps by more than [`CONTROL_RISE`]; and the device's
//! samples are the CPU's kernels' ([`agreement`]: bit for bit, or within
//! [`AGREEMENT`] in a build with multiply–add contraction).
//!
//! Measured 2026-12-10 (RTX 4060, `--no-fmad`): with the head 0.5073,
//! 0.4054, 0.3432, 0.2987 and 0.2645 of its start at 12, 24, 36, 48 and
//! 60 h, no step rising, the device's samples the CPU's kernels' to the
//! last digit; without it 0.5288, 0.4630, 0.5247, 0.9780 and 3.0349, single
//! steps rising by up to 4.4e-3 of the pseudo-energy. (The CPU's gate, with
//! SSP-RK3 and constant mixing, turns around a day later: 0.2399 at 48 h
//! and 0.2674 at 60 h.)

use std::error::Error;
use std::sync::Arc;
use std::time::Instant;

use dgcom::Reflective2D;
use dgcom::equations::ShallowWater2D;
use dgcom::mesh::{Bathymetry2D, Mesh2D};
use dgcom::operators::{DGOperators2D, GeometricFactors2D};
use dgcom::physics::vertical_mixing::Forcing;
use dgcom::physics::{GlsMixing, Hydrostatic3D, LinearEOS, PhysicsBuilder};
use dgcom::simulation::RunModel3D;
use dgcom::solver::rhs::PressureGradientForm;
use dgcom::solver::state::Solution3D;
use dgcom::solver::{StandardLimiter2D, TracerReferenceProfile, WetDryConfig};
use dgcom::source::CoriolisSource2D;
use dgcom::vertical::{SigmaGrid, SongHaidvogelStretching};

use crate::gate::{self, Bar};
use crate::hooks::State3D;
use crate::judges::Tally;
use crate::model3d::{Model3D, Work3D};
use crate::step3d::{Physics, Run};
use crate::swe2d::{Gpu, ORDER};
use crate::transport3d::{G, LEVELS, RHO0};

/// A run's step (s) and the hours its pseudo-energy is sampled at.
#[derive(Clone, Copy)]
pub(crate) struct Schedule {
    pub(crate) dt: f64,
    pub(crate) hours: &'static [f64],
}

impl Schedule {
    pub(crate) fn steps(&self) -> usize {
        (self.hours[self.hours.len() - 1] * 3600.0 / self.dt).round() as usize
    }

    fn samples(&self, step: usize) -> bool {
        self.hours
            .iter()
            .any(|h| (h * 3600.0 / self.dt).round() as usize == step)
    }
}

/// The gate's step and its samples: to 60 h, where dgcom's gate takes its
/// control since the stage thirds sum to one (without the head the
/// pseudo-energy turns around between 48 and 60 h there).
const CLIFF: Schedule = Schedule {
    dt: 36.0,
    hours: &[12.0, 24.0, 36.0, 48.0, 60.0],
};
/// The largest rise of the pseudo-energy over a step, of itself, with the
/// head (dgcom's gate asks 1e-6 and measures none above 1e-7).
const RISE_BAR: f64 = 1e-6;
/// ... and the least the run without the head must reach (dgcom's gate
/// asks 1e-4 and measures 1.6e-3).
const CONTROL_RISE: f64 = 1e-4;
/// The device's samples against the CPU's kernels', of the sample, in a
/// build with multiply–add contraction ([`agreement`]): the round-off of
/// thousands of steps on a departure of 1e-6 that decays (measured
/// 2026-12-11: 2.6e-7 over the cliff's 6,000 steps, 5.0e-7 and 1.2e-6 over
/// the shore patches' 1,920 and 9,600, `shore.rs`).
pub(crate) const AGREEMENT: f64 = 1e-5;

/// The bar on how far the device's samples may be from the CPU's kernels',
/// and its words (the gates' rule, `gate.rs`): none in a build without
/// multiply–add contraction, whose kernels repeat the CPU's bits step by
/// step; `tolerance` of a sample otherwise.
pub(crate) fn agreement(tolerance: f64) -> (f64, String) {
    gate::set(Bar::within(tolerance));
    if gate::exact() {
        (0.0, "bit for bit".into())
    } else {
        (tolerance, format!("within {tolerance:.0e}"))
    }
}

/// No stress at the surface or the bed, no heat: the fixtures at rest.
pub(crate) const NO_FORCING: Forcing = Forcing {
    surface_stress: [0.0, 0.0],
    bottom_stress: [0.0, 0.0],
    surface_heat_flux: 0.0,
};

/// No turbulence of the closure's own: GLS at its floor, with dgcom's
/// gates' constant viscosity (1e-3 m²/s, no diffusivity) as its background.
pub(crate) fn mixing_at_its_floor() -> GlsMixing {
    GlsMixing::k_epsilon()
        .with_background(1e-3, 0.0)
        .with_minimum(1e-30, 1e-30)
}

/// dgcom's `linear_cliff_with_routes` with the device's closure: the
/// physics and its water at rest in the reference.
fn cliff(head: bool) -> (Physics, Solution3D) {
    let mesh = Arc::new(Mesh2D::uniform_rectangle(0.0, 8000.0, 0.0, 1000.0, 8, 1));
    let ops = Arc::new(DGOperators2D::new(ORDER));
    let geom = Arc::new(GeometricFactors2D::compute(&mesh, &ops));
    // dgcom's `step_bed(x, 3, -300.0, -15.0)`
    let bed = |x: f64, _: f64| {
        let t = (x / 1000.0 - 3.0).clamp(0.0, 1.0);
        -15.0 - 285.0 * 0.5 * (1.0 - (8.0 * (t - 0.5)).tanh())
    };
    let bathymetry = Arc::new(Bathymetry2D::from_function(&mesh, &ops, &geom, bed));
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
    .with_source(CoriolisSource2D::f_plane(1.2e-4))
    .build();
    let sigma = SigmaGrid::new(LEVELS, SongHaidvogelStretching::new(5.0, 0.4, 10.0));
    let eos = LinearEOS::default();
    let physics = Hydrostatic3D::new(
        mesh.clone(),
        ops.clone(),
        geom,
        Arc::new(sigma.clone()),
        bathymetry.clone(),
        Arc::new(CoriolisSource2D::f_plane(1.2e-4)),
        eos,
        mixing_at_its_floor(),
        swe,
        NO_FORCING,
        G,
        RHO0,
    );
    // T of the density ρ₀ (1 − N² z / g) under the linear equation of
    // state, sampled every 5 cm over the bed's heights
    let temp = move |z: f64| eos.t0 + 0.03 * 0.03 / G * z / eos.alpha;
    let deepest = bathymetry.data.iter().copied().fold(0.0, f64::min);
    let (bottom, top) = (deepest - 1.0, 1.0);
    let n = ((top - bottom) / 0.05).ceil() as usize + 1;
    let reference = Arc::new(TracerReferenceProfile::from_fn(bottom, top, n, |z| {
        (temp(z), eos.s0)
    }));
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
    let physics = physics
        .with_reference_profile(reference)
        .with_pressure_gradient(PressureGradientForm::EqualHeights)
        .with_mass_flux_head(head);
    (physics, state)
}

/// The pseudo-energy of a departure from the state at rest in the
/// reference stratification (J): dgcom's `EnergyCoordinates` (its gates'),
/// the squares summed. Per node of mass `m` and depth `D` and layer of
/// thickness `H`: the shear `½ ρ₀ m H |u − ū|²`, the depth mean
/// `½ ρ₀ m D |ū|²`, the free surface `½ ρ₀ g m δη²` and the density
/// anomaly about the reference at the layer's own height,
/// `ρ′ = ρ_T δT + ρ_S δS + Γ (1 + σ) δη` (the layer rises by `(1 + σ) δη`
/// through the reference), `½ g m H ρ′² / Γ`, with `Γ = −∂ρ̄/∂z` over the
/// layer. Thin columns are left out.
pub(crate) struct PseudoEnergy {
    /// `ρ₀ m` per node (0 in a thin column)
    inertia: Vec<f64>,
    depth: Vec<f64>,
    /// `g m H / Γ` per node and layer
    density: Vec<f64>,
    gamma: Vec<f64>,
    partials: [f64; 2],
    d_sigma: Vec<f64>,
    /// `1 + σ` at the layer centres
    lift: Vec<f64>,
}

impl PseudoEnergy {
    pub(crate) fn new(physics: &Physics, rest: &Solution3D) -> Self {
        let (nn, nl) = (rest.n_nodes, rest.n_levels);
        let n2 = rest.n_elements * nn;
        let sigma = &physics.sigma;
        let eos = physics.eos;
        let partials = [-eos.rho0 * eos.alpha, eos.rho0 * eos.beta];
        let reference = physics
            .reference_profile()
            .expect("the fixture's reference");
        let mut energy = Self {
            inertia: vec![0.0; n2],
            depth: vec![0.0; n2],
            density: vec![0.0; n2 * nl],
            gamma: vec![0.0; n2 * nl],
            partials,
            d_sigma: sigma.d_sigma().to_vec(),
            lift: sigma.sigma_rho().iter().map(|s| 1.0 + s).collect(),
        };
        for idx in 0..n2 {
            let eta = rest.eta.data[idx];
            let depth = eta - physics.bathymetry.data[idx];
            if depth < physics.min_column_depth {
                continue;
            }
            let mass = physics.geom.node_mass(idx / nn, idx % nn);
            energy.inertia[idx] = RHO0 * mass;
            energy.depth[idx] = depth;
            for l in 0..nl {
                let h = depth * sigma.d_sigma()[l];
                let (below, above) = (
                    eta + sigma.sigma_w()[l] * depth,
                    eta + sigma.sigma_w()[l + 1] * depth,
                );
                let (lo, hi) = (reference.at(below), reference.at(above));
                let gamma = -(partials[0] * (hi.0 - lo.0) + partials[1] * (hi.1 - lo.1)) / h;
                energy.gamma[idx * nl + l] = gamma;
                if gamma > 1e-12 {
                    energy.density[idx * nl + l] = G * mass * h / gamma;
                }
            }
        }
        energy
    }

    /// The pseudo-energy of `state`'s departure from `rest`.
    fn of(&self, rest: &Solution3D, state: &Solution3D) -> f64 {
        let nl = self.d_sigma.len();
        let mut twice = 0.0;
        for idx in 0..self.inertia.len() {
            let (inertia, depth) = (self.inertia[idx], self.depth[idx]);
            if inertia == 0.0 {
                continue;
            }
            let column = idx * nl..(idx + 1) * nl;
            for (now, was) in [(&state.u, &rest.u), (&state.v, &rest.v)] {
                let departure = |l: usize| now[idx * nl + l] - was[idx * nl + l];
                let mean: f64 = (0..nl).map(|l| self.d_sigma[l] * departure(l)).sum();
                for l in 0..nl {
                    let shear = departure(l) - mean;
                    twice += inertia * depth * self.d_sigma[l] * shear * shear;
                }
            }
            let eta = state.eta.data[idx] - rest.eta.data[idx];
            for (l, i) in column.enumerate() {
                let anomaly = self.partials[0] * (state.temp[i] - rest.temp[i])
                    + self.partials[1] * (state.salt[i] - rest.salt[i])
                    + self.gamma[i] * self.lift[l] * eta;
                twice += self.density[i] * anomaly * anomaly;
            }
            let (ubar, vbar) = (
                state.ubar.data[idx] - rest.ubar.data[idx],
                state.vbar.data[idx] - rest.vbar.data[idx],
            );
            twice += inertia * (G * eta * eta + depth * (ubar * ubar + vbar * vbar));
        }
        0.5 * twice
    }
}

/// `rest` with a random departure in every unknown, 1e-6 in the state's
/// units at the most (dgcom's gate with `DGRS_SEED_STATE=1`: its random
/// stream, field by field; ū and v̄ the layers' depth means, a state the
/// mode splitter takes as it is), less what changes the volume, the heat or
/// the salt (dgcom's `conserve_totals`: such a departure ends in another
/// state at rest). The thin columns keep the state at rest: the
/// pseudo-energy does not weigh them, and a free surface under a dry
/// node's bed is no state.
pub(crate) fn seeded(physics: &Physics, rest: &Solution3D) -> Solution3D {
    let (nn, nl) = (rest.n_nodes, rest.n_levels);
    let n2 = rest.n_elements * nn;
    let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
    let mut random = |n: usize| -> Vec<f64> {
        (0..n)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
            })
            .collect()
    };
    let (mut u, mut v) = (random(n2 * nl), random(n2 * nl));
    let (mut temp, mut salt) = (random(n2 * nl), random(n2 * nl));
    let mut eta = random(n2);
    let depth = |idx: usize| rest.eta.data[idx] - physics.bathymetry.data[idx];
    for idx in (0..n2).filter(|&idx| depth(idx) < physics.min_column_depth) {
        for field in [&mut u, &mut v, &mut temp, &mut salt] {
            field[idx * nl..(idx + 1) * nl].fill(0.0);
        }
        eta[idx] = 0.0;
    }
    let d_sigma = physics.sigma.d_sigma();
    let mean = |field: &[f64], idx: usize| -> f64 {
        (0..nl).map(|l| d_sigma[l] * field[idx * nl + l]).sum()
    };
    let (ubar, vbar): (Vec<f64>, Vec<f64>) =
        (0..n2).map(|idx| (mean(&u, idx), mean(&v, idx))).unzip();
    // No volume, no heat, no salt: Σ m Δσ (D δC + C δη)
    let mass = |idx: usize| physics.geom.node_mass(idx / nn, idx % nn);
    let deep: Vec<usize> = (0..n2)
        .filter(|&idx| depth(idx) >= physics.min_column_depth)
        .collect();
    let area: f64 = deep.iter().map(|&idx| mass(idx)).sum();
    let volume: f64 = deep.iter().map(|&idx| mass(idx) * depth(idx)).sum();
    let level = deep.iter().map(|&idx| mass(idx) * eta[idx]).sum::<f64>() / area;
    deep.iter().for_each(|&idx| eta[idx] -= level);
    for (departure, tracer) in [(&mut temp, &rest.temp), (&mut salt, &rest.salt)] {
        let total: f64 = deep
            .iter()
            .map(|&idx| {
                (0..nl)
                    .map(|l| {
                        let c = idx * nl + l;
                        mass(idx) * d_sigma[l] * (depth(idx) * departure[c] + tracer[c] * eta[idx])
                    })
                    .sum::<f64>()
            })
            .sum();
        let shift = total / volume;
        for &idx in &deep {
            departure[idx * nl..(idx + 1) * nl]
                .iter_mut()
                .for_each(|c| *c -= shift);
        }
    }
    let largest = [&u, &v, &temp, &salt, &eta, &ubar, &vbar]
        .into_iter()
        .flatten()
        .fold(0.0_f64, |m, x| m.max(x.abs()));
    let scale = 1e-6 / largest;
    let mut state = rest.clone();
    let add = |field: &mut [f64], departure: &[f64]| {
        for (value, d) in field.iter_mut().zip(departure) {
            *value += scale * d;
        }
    };
    add(&mut state.u, &u);
    add(&mut state.v, &v);
    add(&mut state.temp, &temp);
    add(&mut state.salt, &salt);
    add(&mut state.eta.data, &eta);
    add(&mut state.ubar.data, &ubar);
    add(&mut state.vbar.data, &vbar);
    state
}

/// A run's pseudo-energy: of its start after each of its schedule's hours,
/// its largest rise over a step (of itself), and the wall time of a step
/// (ms).
pub(crate) struct History {
    schedule: Schedule,
    pub(crate) samples: Vec<f64>,
    pub(crate) rise: f64,
    pub(crate) ms: f64,
}

impl History {
    pub(crate) fn falls(&self) -> bool {
        self.samples.iter().all(|s| s.is_finite())
            && self.samples[0] < 1.0
            && self.samples.windows(2).all(|pair| pair[1] < pair[0])
    }

    pub(crate) fn line(&self) -> String {
        let samples: Vec<String> = self.samples.iter().map(|s| format!("{s:.4}")).collect();
        format!(
            "{} of its start at {:?} h, the largest rise over a step {:.1e} of itself",
            samples.join(", "),
            self.schedule.hours,
            self.rise
        )
    }

    /// How far these samples are from `other`'s, of a sample (not a number
    /// if either's are, or if their counts differ).
    pub(crate) fn apart(&self, other: &Self) -> f64 {
        if self.samples.len() != other.samples.len() {
            return f64::NAN;
        }
        self.samples
            .iter()
            .zip(&other.samples)
            .map(|(a, b)| (a / b - 1.0).abs())
            .fold(0.0_f64, |m, x| if x.is_nan() { x } else { m.max(x) })
    }
}

/// Follows a run's pseudo-energy step by step.
struct Follow<'a> {
    energy: &'a PseudoEnergy,
    rest: &'a Solution3D,
    initial: f64,
    last: f64,
    steps: usize,
    history: History,
}

impl<'a> Follow<'a> {
    fn new(
        energy: &'a PseudoEnergy,
        rest: &'a Solution3D,
        start: &Solution3D,
        schedule: Schedule,
    ) -> Self {
        let initial = energy.of(rest, start);
        Self {
            energy,
            rest,
            initial,
            last: initial,
            steps: 0,
            history: History {
                schedule,
                samples: Vec::with_capacity(schedule.hours.len()),
                rise: 0.0,
                ms: 0.0,
            },
        }
    }

    fn step(&mut self, state: &Solution3D) {
        let now = self.energy.of(self.rest, state);
        let rise = now / self.last - 1.0;
        // (a run that is not a number shows in its samples)
        if rise > self.history.rise {
            self.history.rise = rise;
        }
        self.last = now;
        self.steps += 1;
        if self.history.schedule.samples(self.steps) {
            self.history.samples.push(now / self.initial);
        }
    }
}

/// `steps` steps of `dt` from `start` on the CPU's kernels with the case
/// runner's integrator, `each` state after its step; the wall time of a
/// step (ms).
pub(crate) fn steps_on_cpu(
    physics: &Physics,
    start: &Solution3D,
    dt: f64,
    steps: usize,
    mut each: impl FnMut(&Solution3D),
) -> f64 {
    let mut state = start.clone();
    let mut integrator = Run::CASE_RUNNER.integrator();
    let clock = Instant::now();
    for n in 0..steps {
        physics.update_density(&mut state);
        integrator.step(&mut state, physics, dt, n as f64 * dt);
        physics.post_process(&mut state);
        each(&state);
    }
    clock.elapsed().as_secs_f64() * 1e3 / steps as f64
}

/// [`steps_on_cpu`] on the device, as a run takes its steps
/// (`judges::run_3d`).
pub(crate) fn steps_on_device(
    gpu: &Arc<Gpu>,
    physics: &Physics,
    start: &Solution3D,
    dt: f64,
    steps: usize,
    mut each: impl FnMut(&Solution3D),
) -> Result<f64, Box<dyn Error>> {
    let mut host = start.clone();
    physics.update_density(&mut host);
    let mut model = Model3D::new(gpu, physics)?;
    model.start_from(&host);
    let mut state = State3D::upload(gpu, &host)?;
    let mut integrator = Run::CASE_RUNNER.integrator().on::<Work3D>();
    let clock = Instant::now();
    for n in 0..steps {
        model.update_density(&mut state);
        integrator.step(&mut state, &model, dt, n as f64 * dt);
        let work = integrator.work_mut().expect("a step made the work");
        RunModel3D::post_process(&model, &mut state, work);
        state.download_into(gpu, &mut host)?;
        each(&host);
    }
    Ok(clock.elapsed().as_secs_f64() * 1e3 / steps as f64)
}

/// The pseudo-energy of the run from `start` on the CPU's kernels.
pub(crate) fn on_cpu(
    physics: &Physics,
    rest: &Solution3D,
    start: &Solution3D,
    schedule: Schedule,
) -> History {
    let energy = PseudoEnergy::new(physics, rest);
    let mut follow = Follow::new(&energy, rest, start, schedule);
    let ms = steps_on_cpu(physics, start, schedule.dt, schedule.steps(), |state| {
        follow.step(state)
    });
    follow.history.ms = ms;
    follow.history
}

/// ... and on the device.
pub(crate) fn on_device(
    gpu: &Arc<Gpu>,
    physics: &Physics,
    rest: &Solution3D,
    start: &Solution3D,
    schedule: Schedule,
) -> Result<History, Box<dyn Error>> {
    let energy = PseudoEnergy::new(physics, rest);
    let mut follow = Follow::new(&energy, rest, start, schedule);
    let ms = steps_on_device(
        gpu,
        physics,
        start,
        schedule.dt,
        schedule.steps(),
        |state| follow.step(state),
    )?;
    follow.history.ms = ms;
    Ok(follow.history)
}

/// The cliff at rest with the routes, with and without the mass flux's
/// head, on the device and on the CPU's kernels.
pub fn run(gpu: &Arc<Gpu>) -> Result<(), Box<dyn Error>> {
    println!("== The scheme at equal heights over days, as device runs (TODO P1.3) ==");
    let mut tally = Tally::default();
    println!(
        "the routes at rest over a cliff: 8 P{ORDER} elements × {LEVELS} levels, the bed from \
         300 to 15 m inside one, N = 0.03 s⁻¹, a departure of 1e-6 in every unknown, {} steps \
         of {} s",
        CLIFF.steps(),
        CLIFF.dt
    );
    let (physics, rest) = cliff(true);
    let start = seeded(&physics, &rest);
    let cpu = on_cpu(&physics, &rest, &start, CLIFF);
    let device = on_device(gpu, &physics, &rest, &start, CLIFF)?;
    println!(
        "  the CPU's kernels: {} ({:.1} ms a step)",
        cpu.line(),
        cpu.ms
    );
    tally.judge(
        "with the mass flux's head the pseudo-energy falls on the device",
        &format!(
            "{} ({:.1} ms a step); it must fall from sample to sample and rise over no step \
             by more than {RISE_BAR:.0e}",
            device.line(),
            device.ms
        ),
        device.falls() && device.rise < RISE_BAR,
    );
    let apart = device.apart(&cpu);
    let (bar, words) = agreement(AGREEMENT);
    tally.judge(
        "the device's samples are the CPU's kernels'",
        &format!("apart by {apart:.1e} of a sample at the most; {words}"),
        apart <= bar,
    );
    let (physics, rest) = cliff(false);
    let start = seeded(&physics, &rest);
    let cpu = on_cpu(&physics, &rest, &start, CLIFF);
    let device = on_device(gpu, &physics, &rest, &start, CLIFF)?;
    println!("  without the head, the CPU's kernels: {}", cpu.line());
    tally.mutant(
        "the mass flux without its head",
        &device.line(),
        !device.falls() || device.rise.is_nan() || device.rise > CONTROL_RISE,
    );
    tally.verdict("the device's long runs at equal heights")
}
