//! Running a case: the 2D production path of `examples/froya_real_data.rs`
//! (`Simulation` + SSP-RK(4,3) or SSP-RK3, optionally multirate, +
//! `SWEPhysics2D`) with its wet/dry defaults: the positivity limiter, the
//! `WetDry` scheme and point-implicit bed friction. A nested boundary's
//! relaxation band is a source term after the Coriolis force, as there.

use std::fs::{self, File};

use crate::analysis::{
    AnalysisError, DailySkill, GaugeComparison, HarmonicAnalysis, SkillScore, TimeSeries,
};
use crate::waves::{CoupledWaves2D, SeaStateFields, SeaStateFrames};

mod farm;
mod mesh;
mod restart;
mod score;
mod three_d;
mod waves;

pub use farm::{FarmReport, FarmRun};
pub use mesh::MeshReport;
pub use score::ScoreReport;
use std::io::{BufWriter, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use super::domain::Domain;
use super::schema::{BoundaryVelocity, ComputeDevice, Friction, SideTag};
use super::{CaseError, CaseFile, StationGauge, TrackReport};
use crate::boundary::{
    CharacteristicOBC, ExternalStateProvider, HarmonicTide, InverseBarometer,
    MultiBoundaryCondition2D, ParentTimeSeries, Reflective2D, SWEBoundaryCondition2D, StillWater,
    TidalConstituent,
};
use crate::equations::ShallowWater2D;
use crate::io::{Restart2D, SnapshotWriter, read_timeseries_file, write_vtk_swe};
use crate::physics::{
    GlsMixing, Hydrostatic3D, LinearEOS, PhysicsBuilder, SWEPhysics2D, SWEPhysics2DBuilder,
};
use crate::simulation::{Simulation, SimulationResult};
use crate::solver::state::Solution3D;
use crate::solver::{
    SWEPointSample, SWESolution2D, SWEState2D, StandardLimiter2D, WetDryConfig, total_mass_2d,
};
use crate::source::{
    CageDrag2D, ChezyFriction2D, GriddedAtmosphere2D, HorizontalViscosity2D, ManningFriction2D,
};
use crate::tides::{canonical_name, constituent_period};
use crate::time::{
    ModeSplitIntegrator, Multirate, SlowForcingRecord, StandardIntegrator, TimeIntegrator,
};
use crate::types::ElementIndex;

/// Depth below which the velocity is reported as 0 (m).
const H_VELOCITY: f64 = WetDryConfig::DEFAULT_H_DRY;

/// Where a run is, at each output.
#[derive(Clone, Copy, Debug)]
pub struct Progress {
    /// Model time (s)
    pub time_s: f64,
    /// End of the run (s)
    pub end_s: f64,
    /// Lowest and highest surface elevation (m) over the nodes at least
    /// [`Self::DEPTH`] deep (over the wet nodes where none is)
    pub eta_range: (f64, f64),
    /// Largest depth-averaged speed (m/s) over the same nodes
    pub max_speed: f64,
    /// Largest depth-averaged speed (m/s) over the wet nodes shallower than
    /// [`Self::DEPTH`]
    pub max_film_speed: f64,
    /// Largest significant wave height (m), with `[waves]`
    pub max_hs: Option<f64>,
    /// In a 3D run, the range of temperature and salinity in the columns
    /// at least the thin depth deep and in the thinner ones, dry nodes
    /// included: the thin ones' lies within what the others have had
    pub tracers: Option<crate::physics::TracerRanges>,
}

impl Progress {
    /// Depth (m) from which a node counts in [`Self::eta_range`] and
    /// [`Self::max_speed`]. Shallower water is a film on a beach or a drying
    /// flat, whose level is its bed's and says nothing of the tide (1–50 mm
    /// of water on land at +3 to +4 m through an ebb, on Chiloé), and whose
    /// speed is a film's (`notes/case-files.md`, P8.13).
    pub const DEPTH: f64 = 1.0;

    /// The progress at `time_s` of a run to `end_s`, of the nodes'
    /// `(depth, surface elevation, speed)` (m, m, m/s).
    fn of(nodes: impl Iterator<Item = (f64, f64, f64)>, time_s: f64, end_s: f64) -> Self {
        // Lowest and highest surface and largest speed: [deeper, films]
        let mut seen = [(f64::INFINITY, f64::NEG_INFINITY, 0.0_f64); 2];
        for (h, eta, speed) in nodes {
            if h > H_VELOCITY {
                let s = &mut seen[usize::from(h < Self::DEPTH)];
                *s = (s.0.min(eta), s.1.max(eta), s.2.max(speed));
            }
        }
        let [deeper, films] = seen;
        // No node that deep (a flume, a flat): the wet nodes
        let of = if deeper.0 <= deeper.1 { deeper } else { films };
        Self {
            time_s,
            end_s,
            eta_range: (of.0, of.1),
            max_speed: of.2,
            max_film_speed: films.2,
            max_hs: None,
            tracers: None,
        }
    }
}

/// The lowest and highest water a run reached at its outputs
/// ([`Progress::eta_range`]), against the levels its bed was made for
/// ([`Domain::water_levels`]). The tide at the boundary does not say how far
/// a basin amplifies it, nor how high a surge stands on it; the run does.
struct WaterReached {
    /// The levels a treatment of the bed used, if one did
    levels: Option<[f64; 2]>,
    /// Depth of a thin column on the treated bed (m)
    thin: f64,
    lowest: f64,
    highest: f64,
}

impl WaterReached {
    fn new(case: &super::Case, domain: &Domain) -> Self {
        let (b, three_d) = (&case.bathymetry, case.three_d.as_ref());
        let used = !b.uses_water_levels(three_d.is_some()).is_empty();
        Self {
            levels: domain.water_levels.filter(|_| used),
            thin: b
                .slopes_3d_for(three_d.is_some())
                .unwrap_or_default()
                .thin_depth(three_d),
            lowest: f64::INFINITY,
            highest: f64::NEG_INFINITY,
        }
    }

    /// Take the water of an output.
    fn see(&mut self, progress: &Progress) {
        let (lowest, highest) = progress.eta_range;
        self.lowest = self.lowest.min(lowest);
        self.highest = self.highest.max(highest);
    }

    /// The warning of a run whose water went beyond the levels by more than
    /// a thin column: a shore raised to the highest water is then a resolved
    /// column beside its cliff, which `raise_cliff_shores` is there to
    /// prevent, and ponds form below the lowest.
    fn warning(&self) -> Option<String> {
        let [low, high] = self.levels?;
        let beyond = self.highest > high + self.thin || self.lowest < low - self.thin;
        beyond.then(|| {
            format!(
                "warning: the water ranged from {:+.2} to {:+.2} m at the outputs (where it is \
                 at least {} m deep), beyond the {low:+} to {high:+} m the bed is made for by \
                 more than a thin column ({} m): shores raised to its highest water flood, or \
                 ponds form below its lowest; set bathymetry.water_levels_m to the levels the \
                 sea inside reaches",
                self.lowest,
                self.highest,
                Progress::DEPTH,
                self.thin
            )
        })
    }
}

/// What a station records at one time: the surface at its `level` point, the
/// depth-mean current and the water depth at its `current` point
/// ([`super::StationProbe`]).
#[derive(Clone, Copy, Debug, PartialEq)]
struct StationSample {
    eta: f64,
    u: f64,
    v: f64,
    depth: f64,
}

impl StationSample {
    /// The surface of `level`, the rest of `current`.
    fn of(level: &SWEPointSample, current: &SWEPointSample) -> Self {
        Self {
            eta: level.eta,
            u: current.u,
            v: current.v,
            depth: current.h,
        }
    }

    /// `self` and `other` mixed linearly, `w` of the way to `other`.
    fn mix(&self, other: &Self, w: f64) -> Self {
        let mix = |x: f64, y: f64| x + w * (y - x);
        Self {
            eta: mix(self.eta, other.eta),
            u: mix(self.u, other.u),
            v: mix(self.v, other.v),
            depth: mix(self.depth, other.depth),
        }
    }
}

/// What a station recorded.
#[derive(Clone, Debug, Default)]
pub struct StationSeries {
    /// The station's name
    pub name: String,
    /// Output times (s)
    pub time_s: Vec<f64>,
    /// Surface elevation (m), at the station's `level` point
    /// ([`super::StationProbe`])
    pub eta_m: Vec<f64>,
    /// Depth-averaged velocity along x (m/s), at its `current` point
    pub u_m_s: Vec<f64>,
    /// Depth-averaged velocity along y (m/s), at its `current` point
    pub v_m_s: Vec<f64>,
    /// Water depth (m), at its `current` point
    pub depth_m: Vec<f64>,
    /// With `[waves]`, the sea state at the station at the same times
    /// (empty without waves): the significant wave height (m), the peak
    /// period (s) and the mean direction the waves come from (degrees
    /// clockwise from north; from the mesh's y axis on an unplaced mesh)
    pub hs_m: Vec<f64>,
    /// The peak period (s), 0 without waves there
    pub tp_s: Vec<f64>,
    /// The mean direction the waves come from (degrees clockwise from north),
    /// NaN without waves there
    pub wave_from_deg: Vec<f64>,
    /// Its surface against its tide gauge after the spin-up, if it has one
    pub gauge: Option<GaugeComparison>,
}

/// A device backend for a case's 2D run (`[compute] device`, P2.7,
/// `notes/gpu.md`): `gpu/` implements it for CUDA (`dgcom-gpu`); dgcom itself
/// computes on the CPU. dgcom describes the physics as data
/// ([`crate::physics::SWEDeviceForm2D`]) and the backend steps it with
/// dgcom's own `Simulation`.
pub trait CaseDevice {
    /// Step `form` on CUDA device `ordinal` from `q` over `run.span`, as
    /// `Simulation::run_with_callback` with `run`'s stepper, CFL, interval,
    /// largest step and stop flag, calling `callback` with the state on the
    /// host at the start, every interval and the end; `q` is left with the
    /// state at the end.
    fn run_2d(
        &self,
        ordinal: usize,
        form: &crate::physics::SWEDeviceForm2D<'_>,
        q: &mut SWESolution2D,
        run: &DeviceRun<'_>,
        callback: &mut dyn FnMut(&SWESolution2D, f64),
    ) -> Result<DeviceRunReport, String>;

    /// Step the case's 3D `physics` on CUDA device `ordinal` from `state`
    /// over `run.span` with `integrator` (configured, and resumed if the run
    /// is), as `Simulation3D::run_with_context_callback` with `run`'s CFL
    /// number, largest step and landing interval, calling `callback` at the
    /// start and after every step with the state on the host as it asks for
    /// it ([`StateView3D`]: the depth means, or the whole state with the
    /// device's `w` and eddy coefficients) and the integrator's slow-forcing
    /// record for a restart; `state` is left with the whole state at the
    /// end.
    fn run_3d(
        &self,
        ordinal: usize,
        physics: &Hydrostatic3D<LinearEOS, GlsMixing, MultiBoundaryCondition2D<'_>>,
        integrator: ModeSplitIntegrator,
        state: &mut Solution3D,
        run: &DeviceRun3D,
        callback: &mut DeviceCallback3D<'_>,
    ) -> Result<DeviceRunReport3D, String>;
}

/// A 3D device run's callback: the state on the host as it asks for it, its
/// time, and the integrator's slow-forcing record for a restart.
pub type DeviceCallback3D<'a> =
    dyn FnMut(&mut dyn StateView3D, f64, &dyn Fn() -> SlowForcingRecord) + 'a;

/// The state a 3D run's callback reads, at the call's time: the surface and
/// depth means at every call (the stations), the whole state where it asks
/// (the outputs). A device run (P2.7) copies each to the host the first
/// time a call asks for it: the depth means are ≈ 1/20 of a 20-level state.
/// On the CPU both are the state itself.
pub trait StateView3D {
    /// The state with η, ū and v̄ of the call's time; its other fields may
    /// be older.
    fn depth_means(&mut self) -> &Solution3D;

    /// The whole state of the call's time.
    fn full(&mut self) -> &Solution3D;
}

impl StateView3D for &Solution3D {
    fn depth_means(&mut self) -> &Solution3D {
        self
    }

    fn full(&mut self) -> &Solution3D {
        self
    }
}

/// The settings of a 3D run on a device, as the CPU's `Simulation3D` takes
/// them.
pub struct DeviceRun3D {
    /// The 3D CFL number
    pub cfl: f64,
    /// Upper bound of the 3D step (s)
    pub dt_max: f64,
    /// The steps land on every multiple of this time (s)
    pub landing_interval: f64,
    /// Start and end (s)
    pub span: (f64, f64),
}

/// What a 3D run on a device reports.
pub struct DeviceRunReport3D {
    /// The `Simulation3D`'s result
    pub result: SimulationResult,
    /// Barotropic substeps in the last step
    pub last_substeps: usize,
    /// The 2D module's negative-depth clips
    pub negative_depth_clips: usize,
    /// The work counts of the local time stepping of the barotropic pass
    /// and of the 3D stages, if they ran on it
    pub barotropic: Option<crate::time::MultirateStats>,
    pub baroclinic: Option<crate::time::MultirateStats>,
    /// The device, for the run's notes
    pub device: String,
}

/// The settings of a run on a device, as the CPU's `Simulation` takes them.
pub struct DeviceRun<'a> {
    /// The time stepper
    pub integrator: StandardIntegrator,
    /// Local time stepping's levels below the coarsest (`Multirate` on the
    /// stepper), 0 for global steps
    pub levels: usize,
    /// CFL number
    pub cfl: f64,
    /// Interval of the callbacks (s)
    pub interval: f64,
    /// Upper bound of the time step (s)
    pub dt_max: Option<f64>,
    /// Set to stop the run at its next step
    pub stop: &'a Arc<AtomicBool>,
    /// Start and end (s)
    pub span: (f64, f64),
}

/// What a run on a device reports.
pub struct DeviceRunReport {
    /// The `Simulation`'s result
    pub result: SimulationResult,
    /// Elements emptied because their mean depth went negative
    /// (`SWEPhysics2D::negative_depth_clips`)
    pub negative_depth_clips: usize,
    /// The device, for the run's notes
    pub device: String,
}

/// The outcome of a run.
#[derive(Clone, Debug)]
pub struct RunReport {
    /// Model time reached (s)
    pub final_time_s: f64,
    /// Time steps taken
    pub n_steps: usize,
    /// Smallest and largest time step (s)
    pub dt_range_s: (f64, f64),
    /// Wall-clock time (s)
    pub wall_time_s: f64,
    /// Water volume at the start and the end (m³)
    pub volume_m3: (f64, f64),
    /// The stations' records
    pub stations: Vec<StationSeries>,
    /// The case's particles, tracked in the run's snapshots; `None` without
    /// `[particles]`, or if they could not be (`notes` says why:
    /// [`CaseFile::track`] tracks them again)
    pub particles: Option<TrackReport>,
    /// What the run set up and did beyond the domain's notes, line by line
    /// (a 3D run's start and open faces)
    pub notes: Vec<String>,
}

impl CaseFile {
    /// Run the case, writing its output and reporting `progress` at every
    /// output time.
    pub fn run(&self, progress: &mut dyn FnMut(&Progress)) -> Result<RunReport, CaseError> {
        self.run_on(&self.build_domain()?, progress)
    }

    /// Run the case on `domain`, built by [`Self::build_domain`].
    pub fn run_on(
        &self,
        domain: &Domain,
        progress: &mut dyn FnMut(&Progress),
    ) -> Result<RunReport, CaseError> {
        self.run_on_with(domain, None, progress)
    }

    /// [`Self::run_on`], stepping the 2D run on `device` if the case asks
    /// for one (`[compute] device`): refused without a device, and for
    /// what a device does not run yet (3D, waves, and the physics
    /// `SWEPhysics2D::device_form` names).
    pub fn run_on_with(
        &self,
        domain: &Domain,
        device: Option<&dyn CaseDevice>,
        progress: &mut dyn FnMut(&Progress),
    ) -> Result<RunReport, CaseError> {
        let on = self.case.compute.device;
        let device = match (on, device) {
            (ComputeDevice::Cpu, _) => None,
            (ComputeDevice::Cuda(ordinal), Some(device)) => Some((ordinal, device)),
            (ComputeDevice::Cuda(_), None) => {
                return Err(CaseError::Invalid(format!(
                    "compute.device = \"{on}\": this build of dgcom computes on the CPU \
                     only; run the case with gpu/'s dgcom-gpu, or with --set \
                     compute.device=cpu"
                )));
            }
        };
        let mut report = if self.case.three_d.is_some() {
            self.run_3d(domain, device, progress)?
        } else {
            self.run_2d(domain, device, progress)?
        };
        if self.case.particles.is_some() {
            // The run is done and written: what fails here costs only itself
            match self.track() {
                Ok(particles) => report.particles = Some(particles),
                Err(e) => report.notes.push(format!(
                    "the particles were not tracked ({e}); `dgcom track` tracks them in the \
                     run's snapshots"
                )),
            }
        }
        Ok(report)
    }

    /// Run the 2D case on `domain`, on `device` (its ordinal and backend) if
    /// given.
    fn run_2d(
        &self,
        domain: &Domain,
        device: Option<(usize, &dyn CaseDevice)>,
        progress: &mut dyn FnMut(&Progress),
    ) -> Result<RunReport, CaseError> {
        let on = self.case.compute.device;
        let refuse = |what: &str| {
            Err(CaseError::Invalid(format!(
                "compute.device = \"{on}\" does not run {what} yet; run the case with \
                 --set compute.device=cpu"
            )))
        };
        if device.is_some() && self.case.waves.is_some() {
            return refuse("waves");
        }
        let case = &self.case;
        let clock = case.clock()?;
        let t_end = 3600.0 * case.run.duration_hours;
        // The run lands on the finest of the field, region and station
        // intervals
        let interval = 60.0 * case.output.landing_interval();

        let opens = self.open_boundaries(domain, clock.as_ref())?;
        let wall = Reflective2D::new();
        let physics = self.physics(domain, boundary_conditions(&wall, &opens));
        if device.is_some()
            && let Err(what) = physics.device_form()
        {
            return refuse(&what);
        }
        let mut notes = Vec::new();
        // A resumed run: the restart's state, time and records. A patch
        // started from the whole run's restart takes its elements' state at
        // its time, with outputs of its own
        let mut seeded = None;
        let resumed = match self.resume_path() {
            Some(path) => {
                let restart = Restart2D::read(&path)
                    .map_err(|e| CaseError::Io(format!("{}: {e}", path.display())))?;
                match domain.patch.as_ref() {
                    Some(patch) if patch.is_whole(restart.state.n_elements) => {
                        self.check_seed(&path, &restart.driver, restart.state.n_nodes, domain)?;
                        notes.push(restart::seed_note(&path, restart.time, &restart.driver));
                        let q = patch.seed_2d(&restart.state, &domain.bathymetry);
                        seeded = Some((q, restart.time));
                        None
                    }
                    _ => {
                        physics.check_restart(&restart).map_err(|e| {
                            CaseError::Invalid(format!(
                                "cannot resume from {}: {e}",
                                path.display()
                            ))
                        })?;
                        self.check_resumed(&path, &restart.driver)?;
                        let resumed = restart::Resumed {
                            path,
                            time: restart.time,
                            driver: restart.driver,
                        };
                        notes.push(resumed.note());
                        Some((restart.state, resumed))
                    }
                }
            }
            None => None,
        };
        let (mut q, resumed, t_start) = match (resumed, seeded) {
            (Some((state, resumed)), _) => {
                let t = resumed.time;
                (state, Some(resumed), t)
            }
            (None, Some((state, t))) => (state, None, t),
            (None, None) => match &domain.run_start {
                Some(start) => (run_state(start, domain, 0.0), None, 0.0),
                None => (still_water(case, domain), None, 0.0),
            },
        };
        if t_start >= t_end - 1e-6 {
            return Err(CaseError::Invalid(format!(
                "the restart is at {:.2} h, at or past the run's end ({} h)",
                t_start / 3600.0,
                case.run.duration_hours
            )));
        }
        // The callbacks fall on the restart's time plus multiples of the
        // interval, and the outputs on multiples of theirs
        let n = t_start / interval;
        if (n - n.round()).abs() > 1e-6 {
            return Err(CaseError::Invalid(format!(
                "the restart is at {t_start} s, not a multiple of this run's {} min output \
                 interval",
                interval / 60.0
            )));
        }
        let fingerprint = physics.domain_fingerprint();
        let mut waves = match (&case.waves, &domain.waves) {
            (Some(spec), Some(w)) => Some(self.coupled_waves(spec, w, &physics, &mut notes)?),
            _ => None,
        };
        // The waves' sea state at the outputs, between the exchanges
        let sea = waves
            .as_ref()
            .map(|_| std::cell::RefCell::new(SeaStateFrames::default()));

        let surface: &[&str] = if waves.is_some() {
            &SeaStateFields::NAMES
        } else {
            &[]
        };
        let mut output = Output::create(
            self,
            domain,
            clock.as_ref(),
            None,
            surface,
            resumed.as_ref(),
        )?;
        let volume = |q: &SWESolution2D| volume(domain, q);
        let volume_start = match &resumed {
            Some(r) => restart::counters(&r.driver)?.1,
            None => volume(&q),
        };

        let stop = Arc::new(AtomicBool::new(false));
        let mut failure = None;
        let mut restarts = restart::RestartSchedule::new(self, t_start);
        // A resumed run's first callback is at the restart's time, which the
        // stopped run wrote out: only the files that start with this run
        // take it
        let mut at_restart = resumed.is_some();
        let mut reached = WaterReached::new(case, domain);
        let mut callback = |q: &SWESolution2D, t: f64| {
            if failure.is_some() {
                return;
            }
            let mut frames = sea.as_ref().map(|s| s.borrow_mut());
            let fields = frames.as_mut().map_or(Vec::new(), |f| f.at(t));
            if std::mem::take(&mut at_restart) {
                if let Err(e) = output.write_at_restart(t, q, &fields) {
                    failure = Some(e);
                    stop.store(true, Ordering::Relaxed);
                }
                return;
            }
            let mut written = output.write(t, q, false, &fields);
            if let (Ok(_), Some(restarts)) = (&written, restarts.as_mut().filter(|r| r.due(t))) {
                let restart = Restart2D {
                    time: t,
                    domain: fingerprint,
                    state: q.clone(),
                    driver: output.driver_data(self, volume_start),
                };
                if let Err(e) = restarts.write(t, |path| restart.write(path)) {
                    written = Err(e);
                }
            }
            match written {
                Ok(false) => {}
                Ok(true) => {
                    let now = Progress {
                        max_hs: max_hs(&fields),
                        ..summarize(domain, q, t, t_end)
                    };
                    reached.see(&now);
                    progress(&now);
                }
                Err(e) => {
                    failure = Some(e);
                    stop.store(true, Ordering::Relaxed);
                }
            }
        };
        let numerics = &case.numerics;
        let cfl = numerics.cfl_at(case.mesh.order);
        let stepper = numerics.integrator.standard();
        // The waves against a parent wave model's own H_s at its points
        let points = match (&domain.waves, waves.is_some()) {
            (Some(w), true) => w.parent_points.as_ref().map(|parent| {
                let (points, line) = waves::WavePoints::new(parent, w, wave_east(domain));
                notes.push(line);
                std::cell::RefCell::new(points)
            }),
            _ => None,
        };
        let exchange = match (&case.waves, waves.as_mut(), sea.as_ref()) {
            (Some(spec), Some(waves), Some(sea)) => Some(WaveExchange {
                waves,
                every: 60.0 * spec.exchange_minutes,
                sea,
                points: points.as_ref(),
            }),
            _ => None,
        };
        let (result, clips) = match (device, numerics.local_time_stepping_levels) {
            (Some((ordinal, device)), _) => {
                let form = physics.device_form().map_err(CaseError::Invalid)?;
                let run = DeviceRun {
                    integrator: stepper,
                    levels: numerics.local_time_stepping_levels,
                    cfl,
                    interval,
                    dt_max: numerics.dt_max_s,
                    stop: &stop,
                    span: (t_start, t_end),
                };
                let report = device
                    .run_2d(ordinal, &form, &mut q, &run, &mut callback)
                    .map_err(|e| CaseError::Run(format!("on {on}: {e}")))?;
                notes.push(format!("computed on {on}, {}", report.device));
                (report.result, report.negative_depth_clips)
            }
            (None, 0) => drive(
                Simulation::new(physics, stepper),
                cfl,
                interval,
                numerics.dt_max_s,
                &stop,
                &mut q,
                (t_start, t_end),
                exchange,
                callback,
            ),
            (None, levels) => drive(
                Simulation::new(physics, Multirate::with_base(stepper, levels)),
                cfl,
                interval,
                numerics.dt_max_s,
                &stop,
                &mut q,
                (t_start, t_end),
                exchange,
                callback,
            ),
        };
        if let Some(e) = failure {
            return Err(e);
        }
        if !result.success {
            return Err(CaseError::Run(format!(
                "the run stopped at {:.1} h: {}",
                result.final_time / 3600.0,
                result.error.as_deref().unwrap_or("unknown error")
            )));
        }
        // The last output, unless the run ended on an output time
        if output.last_time < result.final_time - 1e-6 * interval {
            let mut frames = sea.as_ref().map(|s| s.borrow_mut());
            let fields = frames
                .as_mut()
                .map_or(Vec::new(), |f| f.at(result.final_time));
            output.write(result.final_time, &q, true, &fields)?;
        }
        if let Some(stats) = &result.local_time_stepping {
            notes.push(stats.describe(domain.mesh.n_elements));
        }
        notes.push(format!("{clips} negative-depth clips"));
        notes.extend(reached.warning());
        if let Some(waves) = &waves {
            let stats = waves.stats();
            notes.push(format!(
                "waves: {} exchanges, {} wave steps (mean {:.2} s); stepping {:.1} s, exchanges \
                 {:.1} s of the {:.1} s wall time",
                stats.exchanges,
                stats.wave_steps,
                result.final_time / stats.wave_steps.max(1) as f64,
                stats.stepping_time,
                stats.exchange_time,
                result.wall_time
            ));
        }
        if let Some(points) = &points {
            let points = points.borrow();
            points.write(&self.output_dir().join("wave_points.csv"))?;
            notes.extend(points.summary(3600.0 * case.spinup_hours()));
        }
        notes.extend(restarts.map(|r| r.note()));
        let mut stations = output.finish();
        if let Some(clock) = &clock {
            score_gauges(
                &domain.tide_constituents,
                domain.stations.iter().map(|s| s.gauge.as_ref()),
                &mut stations,
                clock,
                3600.0 * case.spinup_hours(),
            );
            if stations.iter().any(|s| s.gauge.is_some()) {
                write_gauge_scores(&self.output_dir(), &stations)?;
            }
        }
        Ok(RunReport {
            final_time_s: result.final_time,
            n_steps: result.n_steps,
            dt_range_s: (result.dt_min, result.dt_max),
            wall_time_s: result.wall_time,
            volume_m3: (volume_start, volume(&q)),
            stations,
            particles: None,
            notes,
        })
    }

    /// The 2D physics of the case on `domain` with boundary conditions `bc`.
    fn physics<BC: SWEBoundaryCondition2D>(&self, domain: &Domain, bc: BC) -> SWEPhysics2D<BC> {
        let p = &self.case.physics;
        let mut builder = self.swe_builder(domain, bc);
        // The farm's cages on the depth mean (a 3D run's take the layers)
        if let Some(drag) = cage_drag(domain) {
            builder = builder.with_cage_drag(drag);
        }
        match p.friction {
            Some(Friction::Manning(n)) => {
                builder = builder.with_implicit_friction(ManningFriction2D::new(p.gravity, n));
            }
            Some(Friction::DragCoefficient(c_d)) => {
                builder = builder.with_implicit_friction(ChezyFriction2D::new(c_d));
            }
            None => {}
        }
        builder.build()
    }

    /// The case's open boundaries, one characteristic condition per tag.
    pub(super) fn open_boundaries(
        &self,
        domain: &Domain,
        clock: Option<&crate::time::ModelClock>,
    ) -> Result<OpenBoundaries, CaseError> {
        let case = &self.case;
        // Open boundaries: one characteristic condition per tag
        let weather_level = domain
            .atmosphere
            .as_ref()
            .filter(|_| case.atmosphere.as_ref().is_some_and(|a| a.pressure));
        // A patch nested in the whole run: its state at every open face
        let nest = case.run_nesting();
        if let Some(parent) = &domain.run_parent
            && nest.as_ref().is_some_and(|n| n.tags.is_none())
        {
            return Ok(domain
                .open_tags
                .iter()
                .map(|&tag| {
                    let bc = open_boundary(parent.clone(), BoundaryVelocity::AtRest, None);
                    (tag, bc)
                })
                .collect());
        }
        // Those with faces on the mesh: all of them, but on a patch
        case.boundaries
            .iter()
            .filter(|b| domain.open_tags.contains(&b.tag))
            .map(|b| -> Result<_, CaseError> {
                // The weather's inverse-barometer level, the fraction this
                // boundary adds
                let level = weather_level.map(|a| (a, b.inverse_barometer_fraction()));
                let bc: Box<dyn SWEBoundaryCondition2D> = match (&b.still, &b.tide, &b.atlas) {
                    // Nested in a dgcom run: its state there, which carries
                    // its own response to the weather
                    _ if b.run.is_some() => {
                        let parent = domain.run_parent.as_ref().expect("read with the domain");
                        open_boundary(parent.clone(), b.velocity, level)
                    }
                    _ if b.nesting.is_some() => {
                        let parent = domain
                            .parents
                            .iter()
                            .find_map(|(tag, parent)| (*tag == b.tag).then_some(parent))
                            .expect("read with the domain");
                        open_boundary(parent.clone(), b.velocity, level)
                    }
                    _ if b.series.is_some() => {
                        let spec = b.series.as_ref().expect("matched");
                        let path = self.resolve(&spec.file);
                        let series = read_timeseries_file(&path, clock)
                            .map_err(|e| CaseError::Invalid(format!("{}: {e}", path.display())))?;
                        let parent =
                            ParentTimeSeries::new(series).with_ramp_up(3600.0 * spec.ramp_hours);
                        open_boundary(parent, b.velocity, level)
                    }
                    (Some(still), _, _) => {
                        open_boundary(StillWater::at(still.eta_m), b.velocity, level)
                    }
                    (None, Some(tide), _) => {
                        let constituents = tide
                            .constituents
                            .iter()
                            .map(|c| {
                                let name = canonical_name(&c.name).expect("validated");
                                let period = constituent_period(name).expect("validated");
                                // η = A cos(ωt − G)
                                TidalConstituent::new(
                                    name,
                                    c.amplitude_m,
                                    period,
                                    -c.phase_deg.to_radians(),
                                )
                            })
                            .collect();
                        let mut harmonic = HarmonicTide::new(constituents)
                            .with_mean_elevation(tide.mean_m)
                            .with_ramp_up(3600.0 * tide.ramp_hours);
                        if let Some(clock) = clock {
                            harmonic = harmonic.with_nodal_corrections(clock);
                        }
                        open_boundary(harmonic, b.velocity, level)
                    }
                    (None, None, Some(spec)) => {
                        let atlas = domain
                            .atlases
                            .iter()
                            .find_map(|(tag, atlas)| (*tag == b.tag).then_some(atlas))
                            .expect("read with the domain");
                        let clock = clock.expect("validated: an atlas needs a start");
                        let projection = domain.projection.as_ref().expect("validated: placed");
                        let mut tides = atlas
                            .boundary_tides(
                                &domain.mesh,
                                &domain.ops,
                                projection,
                                b.tag.boundary_tag(),
                                clock,
                                spec.coverage_m,
                            )
                            .map_err(|e| {
                                CaseError::Invalid(format!("{}: {e}", spec.file.display()))
                            })?
                            .with_ramp_up(3600.0 * spec.ramp_hours);
                        if let Some(ratio) = spec.transport_scaling {
                            tides = tides.with_transport_scaling(ratio);
                        }
                        open_boundary(tides, b.velocity, level)
                    }
                    (None, None, None) => unreachable!("validated"),
                };
                Ok((b.tag, bc))
            })
            .collect()
    }

    /// The 2D module of the case on `domain` with boundary conditions `bc`,
    /// without its bed friction: the 2D run adds it, and a 3D run's bottom
    /// drag replaces it.
    pub(super) fn swe_builder<BC: SWEBoundaryCondition2D>(
        &self,
        domain: &Domain,
        bc: BC,
    ) -> SWEPhysics2DBuilder<BC> {
        let p = &self.case.physics;
        let mut builder = PhysicsBuilder::swe_2d(
            domain.mesh.clone(),
            domain.ops.clone(),
            domain.geom.clone(),
            ShallowWater2D::new(p.gravity),
            bc,
        )
        .with_bathymetry(domain.bathymetry.clone());
        if p.wetting_drying {
            builder = builder
                .with_limiter(StandardLimiter2D::Positivity(WetDryConfig::DEFAULT_H_DRY))
                .with_wet_dry(WetDryConfig::default());
        }
        if let Some(coriolis) = self.case.coriolis_source() {
            builder = builder.with_source(coriolis);
        }
        // The nesting's relaxation bands
        for (tag, parent) in &domain.parents {
            let spec = self
                .case
                .boundaries
                .iter()
                .find(|b| b.tag == *tag)
                .and_then(|b| b.nesting.as_ref())
                .expect("a parent per nested boundary");
            if spec.band_km > 0.0 {
                builder = builder.with_source(parent.relaxation(60.0 * spec.band_minutes));
            }
        }
        // Nested in a dgcom run (a patch in its whole run, `[boundary.run]`):
        // its band
        if let (Some(parent), Some(nest)) = (&domain.run_parent, self.case.run_nesting())
            && nest.band_km > 0.0
        {
            builder = builder.with_source(parent.relaxation(60.0 * nest.band_minutes));
        }
        // The weather: wind stress and pressure gradient
        if let Some(atmosphere) = &domain.atmosphere {
            builder = builder.with_source(atmosphere.clone());
        }
        if p.viscosity_m2_s > 0.0 || p.smagorinsky > 0.0 {
            builder = builder.with_viscosity(
                HorizontalViscosity2D::smagorinsky(p.smagorinsky).with_background(p.viscosity_m2_s),
            );
        }
        builder
    }
}

/// Run `sim` over `(t_start, t_end)`, calling `callback` every `interval`
/// (and at the start and the end).
#[allow(clippy::too_many_arguments)]
fn drive<BC, I>(
    sim: Simulation<SWESolution2D, SWEPhysics2D<BC>, I>,
    cfl: f64,
    interval: f64,
    dt_max: Option<f64>,
    stop: &Arc<AtomicBool>,
    q: &mut SWESolution2D,
    (t_start, t_end): (f64, f64),
    exchange: Option<WaveExchange<'_, '_>>,
    callback: impl FnMut(&SWESolution2D, f64),
) -> (SimulationResult, usize)
where
    BC: SWEBoundaryCondition2D,
    I: TimeIntegrator<SWESolution2D>,
{
    let mut sim = sim
        .with_cfl(cfl)
        .with_callback_interval(interval)
        .with_stop(stop.clone());
    if let Some(dt) = dt_max {
        sim = sim.with_dt_max(dt);
    }
    let result = match exchange {
        None => sim.run_with_callback(q, t_start, t_end, callback),
        // The waves exchange with the run every interval, their sea state
        // kept at the interval's ends
        Some(WaveExchange {
            waves,
            every,
            sea,
            points,
        }) => sim.run_with_exchange(
            q,
            t_start,
            t_end,
            every,
            |physics, q, t, t_next| {
                let record = |waves: &CoupledWaves2D, t: f64| {
                    sea.borrow_mut().push(waves, t);
                    if let Some(points) = points {
                        points.borrow_mut().record(waves, t);
                    }
                };
                if sea.borrow().is_empty() {
                    record(waves, t);
                }
                waves.exchange(physics, q, t, t_next);
                record(waves, t_next);
            },
            callback,
        ),
    };
    (result, sim.physics().negative_depth_clips())
}

/// The coupled waves, their exchange interval (s), their sea states and the
/// parent's points they are compared at.
struct WaveExchange<'a, 'p> {
    waves: &'a mut CoupledWaves2D,
    every: f64,
    sea: &'a std::cell::RefCell<SeaStateFrames>,
    points: Option<&'a std::cell::RefCell<waves::WavePoints<'p>>>,
}

/// Geographic east in `domain`'s mesh axes (rad from the x axis): at the
/// projection's centre, the x axis on an unplaced mesh.
fn wave_east(domain: &Domain) -> f64 {
    domain.projection.as_ref().map_or(0.0, |p| {
        let (ex, ey) = crate::io::east_axis(p, p.ref_lat(), p.ref_lon());
        ey.atan2(ex)
    })
}

/// The largest H_s of a frame's sea-state fields (the first,
/// `SeaStateFields::NAMES`), if it has them.
fn max_hs(fields: &[&[f32]]) -> Option<f64> {
    fields
        .first()
        .map(|hs| hs.iter().fold(0.0_f64, |m, &h| m.max(f64::from(h))))
}

/// The open boundaries of a case, one characteristic condition per tag.
pub(super) type OpenBoundaries = Vec<(SideTag, Box<dyn SWEBoundaryCondition2D>)>;

/// The farm's cages' drag on `domain`'s mesh, if any drag: none without a
/// farm or with `drag_share = 0`.
pub(super) fn cage_drag(domain: &Domain) -> Option<CageDrag2D> {
    if !domain.cages.iter().any(|c| c.drag_per_length > 0.0) {
        return None;
    }
    let drag = CageDrag2D::new(&domain.mesh, &domain.ops, &domain.cages);
    (!drag.is_empty()).then_some(drag)
}

/// The walls and the open boundaries `opens`, by tag.
pub(super) fn boundary_conditions<'a>(
    wall: &'a Reflective2D,
    opens: &'a [(SideTag, Box<dyn SWEBoundaryCondition2D>)],
) -> MultiBoundaryCondition2D<'a> {
    let mut bc = MultiBoundaryCondition2D::new(wall);
    for (tag, open) in opens {
        bc = match tag {
            SideTag::Open => bc.with_open(open.as_ref()),
            SideTag::Tidal => bc.with_tidal(open.as_ref()),
            SideTag::River => bc.with_river(open.as_ref()),
            SideTag::Wall => unreachable!("validated"),
        };
    }
    bc
}

/// Each station with a gauge against it and its parent model there (`gauges`,
/// one per station), from `spinup` (s) on, on the gauge's Unix time axis; its
/// record fitted with the constituents the boundaries carry
/// (`Domain::tide_constituents`).
fn score_gauges<'a>(
    carried: &[&'static str],
    gauges: impl IntoIterator<Item = Option<&'a StationGauge>>,
    stations: &mut [StationSeries],
    clock: &crate::time::ModelClock,
    spinup: f64,
) {
    let candidates = HarmonicAnalysis::station_candidates(carried);
    for (series, gauge) in stations.iter_mut().zip(gauges) {
        let Some(gauge) = gauge else {
            continue;
        };
        let first = series.time_s.partition_point(|&t| t < spinup - 1e-6);
        let times: Vec<f64> = series.time_s[first..]
            .iter()
            .map(|&t| clock.unix(t))
            .collect();
        let model = TimeSeries::new(&times, &series.eta_m[first..]);
        series.gauge = Some(GaugeComparison::compute(
            &model,
            &gauge.record,
            &candidates,
            &gauge.parents,
        ));
    }
}

/// The name of a run's own surface in the score files, beside its parent's
/// ([`crate::analysis::ParentSurface::name`]).
const RUN: &str = "run";

/// `gauge_skill.csv` (each gauged station's surface and its parent model's
/// against the observations, the run's against the gauge's tidal prediction
/// and against the parent), `gauge_constituents.csv` (its reference
/// constants against the gauge's) and `gauge_daily.csv` (each day's skill
/// against the observations over its hours 3–24, `DailySkill`: the run's
/// days, and all those of the parent's record) in `dir`.
fn write_gauge_scores(dir: &std::path::Path, stations: &[StationSeries]) -> Result<(), CaseError> {
    use std::fmt::Write as _;
    let mut skill = String::from(
        "station,series,reference,samples,rmse_m,centred_rmse_m,bias_m,correlation,std_series_m,std_reference_m\n",
    );
    let mut constants = String::from(
        "station,constituent,model_amplitude_m,model_lag_deg,inferred,gauge_amplitude_m,gauge_lag_deg,amplitude_ratio,lag_difference_deg,abs_dz_m\n",
    );
    let mut daily = String::from("station,series,day,samples,centred_rmse_m,bias_m\n");
    for s in stations {
        let Some(g) = &s.gauge else { continue };
        let mut write_days = |series: &str, days: &[DailySkill]| {
            for d in days {
                let day = crate::time::ModelClock::new(d.day_unix).format(0.0);
                let _ = writeln!(
                    daily,
                    "{},{series},{},{},{},{}",
                    s.name,
                    &day[..10],
                    d.n,
                    d.centred_rmse,
                    d.bias
                );
            }
        };
        let mut write_skill =
            |series: &str, reference: &str, score: &Result<SkillScore, AnalysisError>| {
                if let Ok(v) = score {
                    let _ = writeln!(
                        skill,
                        "{},{series},{reference},{},{},{},{},{},{},{}",
                        s.name,
                        v.n,
                        v.rmse,
                        v.centred_rmse,
                        v.bias,
                        v.correlation,
                        v.std.0,
                        v.std.1
                    );
                }
            };
        write_skill(RUN, "observations", &g.vs_observations);
        write_skill(RUN, "tidal_prediction", &g.vs_prediction);
        write_days(RUN, &g.daily);
        for p in &g.parents {
            let parent = p.surface.name();
            write_skill(parent, "observations", &p.vs_observations);
            write_skill(RUN, parent, &p.model_vs_parent);
            write_days(parent, &p.daily);
        }
        let Ok(model) = &g.model_fit else { continue };
        for c in &g.constituents {
            let inferred = model.get(c.name).is_some_and(|m| m.inferred);
            let _ = writeln!(
                constants,
                "{},{},{},{},{inferred},{},{},{},{},{}",
                s.name,
                c.name,
                c.model_amplitude,
                c.model_phase.to_degrees(),
                c.obs_amplitude,
                c.obs_phase.to_degrees(),
                c.amplitude_ratio,
                c.phase_error_degrees(),
                c.complex_difference()
            );
        }
    }
    for (name, text) in [
        ("gauge_skill.csv", skill),
        ("gauge_constituents.csv", constants),
        ("gauge_daily.csv", daily),
    ] {
        let path = dir.join(name);
        fs::write(&path, text).map_err(|e| CaseError::Io(format!("{}: {e}", path.display())))?;
    }
    Ok(())
}

/// A characteristic open boundary on `provider`'s external state, with
/// `velocity` for level-only data, raised by the given fraction of the
/// weather's inverse-barometer level (`InverseBarometer`).
fn open_boundary<P: ExternalStateProvider + 'static>(
    provider: P,
    velocity: BoundaryVelocity,
    level: Option<(&GriddedAtmosphere2D, f64)>,
) -> Box<dyn SWEBoundaryCondition2D> {
    match level {
        Some((atmosphere, fraction)) if fraction > 0.0 => {
            let raised = InverseBarometer::new(provider, atmosphere.clone()).with_factor(fraction);
            Box::new(with_velocity(CharacteristicOBC::new(raised), velocity))
        }
        _ => Box::new(with_velocity(CharacteristicOBC::new(provider), velocity)),
    }
}

/// `obc` with the external velocity `velocity` for level-only data.
fn with_velocity<P: ExternalStateProvider>(
    obc: CharacteristicOBC<P>,
    velocity: BoundaryVelocity,
) -> CharacteristicOBC<P> {
    match velocity {
        BoundaryVelocity::AtRest => obc,
        BoundaryVelocity::IncomingWave => obc.with_incoming_wave(),
    }
}

/// Water volume ∫ h dA (m³).
fn volume(domain: &Domain, q: &SWESolution2D) -> f64 {
    total_mass_2d(q, &domain.ops, &domain.geom)
}

fn summarize(domain: &Domain, q: &SWESolution2D, t: f64, t_end: f64) -> Progress {
    let nn = domain.ops.n_nodes;
    let nodes = ElementIndex::iter(domain.mesh.n_elements)
        .flat_map(|k| (0..nn).map(move |i| (k, i)))
        .map(|(k, i)| {
            let s = q.get_state(k, i);
            let eta = s.h + domain.bathymetry.get(k, i);
            // A dry node's speed is not read
            (s.h, eta, s.hu.hypot(s.hv) / s.h.max(H_VELOCITY))
        });
    Progress::of(nodes, t, t_end)
}

/// A case snapshot's header metadata: the run and the build that made it,
/// and what the viewer draws over the fields: the stations where they are
/// sampled, the rivers where their water enters, the mesh's projection (for
/// the land around it) and the farm's cages, in `froya_real_data`'s and
/// `farm_3d`'s keys.
fn snapshot_metadata(name: &str, domain: &Domain) -> Vec<(&'static str, String)> {
    let mut metadata = vec![
        ("title", name.to_string()),
        ("source", "dgcom".to_string()),
        ("case", name.to_string()),
        ("build", crate::provenance::describe()),
    ];
    for s in &domain.stations {
        let [x, y] = s.level.position();
        metadata.push(("station", format!("{},{x:.1},{y:.1}", s.name)));
    }
    // Where each river's water enters, the centre of its element, the largest
    // river first (the viewer's number keys reach the first nine places)
    if let Some(rivers) = &domain.rivers {
        let mut order: Vec<usize> = (0..rivers.len()).collect();
        order.sort_by(|&a, &b| {
            rivers
                .discharge(b, 0.0)
                .total_cmp(&rivers.discharge(a, 0.0))
        });
        for i in order {
            let corners = domain.mesh.element_vertices(rivers.element(i));
            let x = corners.iter().map(|c| c[0]).sum::<f64>() / 4.0;
            let y = corners.iter().map(|c| c[1]).sum::<f64>() / 4.0;
            metadata.push((
                "river",
                format!("river {},{x:.1},{y:.1}", rivers.river(i).name),
            ));
        }
    }
    if let Some(projection) = &domain.projection {
        metadata.push((
            "projection",
            format!("local,{},{}", projection.ref_lat(), projection.ref_lon()),
        ));
    }
    for cage in &domain.cages {
        if let Some(([x, y], radius)) = cage.footprint.circle() {
            metadata.push((
                "cage",
                format!(
                    "{x},{y},{radius},{},{}",
                    cage.net_depth, cage.drag_per_length
                ),
            ));
        }
    }
    metadata
}

/// `station_points.csv`: where each station samples the model, its surface
/// (`level`) and its current, depth and sea state (`current`): the point,
/// its distance from the station's position and the depth of the bed there
/// below mean sea level (`domain`'s `StationProbe`s). A station's current is
/// comparable between runs whose `current` rows agree.
fn write_station_points(path: &std::path::Path, domain: &Domain) -> Result<(), CaseError> {
    use crate::io::CoordinateProjection;
    let mut text = String::from("station,sample,x_m,y_m,lon,lat,offset_m,bed_depth_m\n");
    for s in &domain.stations {
        for (sample, probe, offset) in [
            ("level", &s.level, s.level_offset_m),
            ("current", &s.current, s.current_offset_m),
        ] {
            let [x, y] = probe.position();
            let (lat, lon) = domain
                .projection
                .as_ref()
                .map_or((f64::NAN, f64::NAN), |p| p.xy_to_geo(x, y));
            let depth = -probe.evaluate(domain.bathymetry.element(probe.element()));
            text += &format!(
                "{},{sample},{x:.2},{y:.2},{lon:.6},{lat:.6},{offset:.2},{depth:.3}\n",
                s.name
            );
        }
    }
    fs::write(path, text).map_err(|e| CaseError::Io(format!("{}: {e}", path.display())))
}

/// The sea state at `probe` from the `surface` fields
/// (`SeaStateFields::NAMES`: H_s, T_p, the direction's x and y, …): H_s, T_p
/// and the direction the waves come from (degrees clockwise from north, with
/// geographic east at `east` rad from the mesh's x axis; NaN without waves).
fn sea_state_at(probe: &crate::solver::Probe2D, surface: &[&[f32]], east: f64) -> [f64; 3] {
    let nn = probe.weights().len();
    let start = probe.element().as_usize() * nn;
    let at = |field: &[f32]| -> f64 {
        probe
            .weights()
            .iter()
            .zip(&field[start..start + nn])
            .map(|(w, &v)| w * f64::from(v))
            .sum()
    };
    let (hs, tp) = (at(surface[0]), at(surface[1]));
    let (dx, dy) = (at(surface[2]), at(surface[3]));
    // Travelling to `to` (rad from the mesh's x axis) is coming from the
    // bearing 270° − (to − east)
    let from = if dx.hypot(dy) > 1e-12 {
        (270.0 - (dy.atan2(dx) - east).to_degrees()).rem_euclid(360.0)
    } else {
        f64::NAN
    };
    [hs, tp, from]
}

/// The parent run's depth-mean state at `t` on `domain`
/// (`boundary.run.start = "run"`): its level and current where the bed is
/// under its level, dry land at rest elsewhere.
fn run_state(start: &crate::boundary::RunParent, domain: &Domain, t: f64) -> SWESolution2D {
    let (ne, nn) = (domain.mesh.n_elements, domain.ops.n_nodes);
    let mut q = SWESolution2D::new(ne, nn);
    for k in ElementIndex::iter(ne) {
        for i in 0..nn {
            let bed = domain.bathymetry.get(k, i);
            let state = match start.state_at(k.as_usize() * nn + i, t, bed) {
                Some((eta, (u, v))) if eta > bed => {
                    let h = eta - bed;
                    SWEState2D::new(h, h * u, h * v)
                }
                _ => SWEState2D::zero(),
            };
            q.set_state(k, i, state);
        }
    }
    q
}

/// Still water at the case's initial level on `domain`.
fn still_water(case: &super::Case, domain: &Domain) -> SWESolution2D {
    let eta0 = case.initial.eta_m;
    let mut q = SWESolution2D::new(domain.mesh.n_elements, domain.ops.n_nodes);
    for k in ElementIndex::iter(domain.mesh.n_elements) {
        for i in 0..domain.ops.n_nodes {
            let h = (eta0 - domain.bathymetry.get(k, i)).max(0.0);
            q.set_state(k, i, SWEState2D::new(h, 0.0, 0.0));
        }
    }
    q
}

/// The run's writers.
struct Output<'a> {
    domain: &'a Domain,
    name: String,
    dir: Option<std::path::PathBuf>,
    snapshot: Option<SnapshotWriter>,
    /// A resumed run's snapshot file is the stopped run's, continued
    snapshot_continued: bool,
    /// `[[output.region]]`: each region's writer, the time between its
    /// frames (s), and whether its file is the stopped run's, continued
    regions: Vec<(crate::io::RegionSnapshotWriter, f64, bool)>,
    vtk_frames: Option<usize>,
    #[cfg(feature = "netcdf")]
    netcdf: Option<crate::io::NetCDFWriter>,
    stations: Vec<StationSeries>,
    csv: Option<BufWriter<File>>,
    /// With waves: geographic east in the mesh axes (rad from the x axis),
    /// for the stations' wave directions
    wave_east: Option<f64>,
    last_time: f64,
    /// Time between field outputs and between station records (s)
    field_every: f64,
    station_every: f64,
}

impl<'a> Output<'a> {
    /// The writers of `file`'s run on `domain`; with `sigma`, of a 3D run
    /// (its snapshots 3D); `resumed`, continuing the outputs of the run that
    /// wrote that restart.
    fn create(
        file: &CaseFile,
        domain: &'a Domain,
        clock: Option<&crate::time::ModelClock>,
        sigma: Option<&crate::vertical::SigmaGrid>,
        surface: &[&str],
        resumed: Option<&restart::Resumed>,
    ) -> Result<Self, CaseError> {
        let case = &file.case;
        let io = |what: &str, e: &dyn std::fmt::Display| CaseError::Io(format!("{what}: {e}"));
        let mut stations: Vec<StationSeries> = domain
            .stations
            .iter()
            .map(|s| StationSeries {
                name: s.name.clone(),
                ..Default::default()
            })
            .collect();
        let vtk_done = match resumed {
            Some(r) => {
                restart::restore_stations(&mut stations, &r.driver)?;
                restart::counters(&r.driver)?.0
            }
            None => 0,
        };
        let dir = file.output_dir();
        fs::create_dir_all(&dir).map_err(|e| io(&dir.display().to_string(), &e))?;
        let resolved = dir.join("case.resolved.toml");
        let header = format!("# {}\n", crate::provenance::describe());
        fs::write(&resolved, header + &case.resolved().to_toml())
            .map_err(|e| io(&resolved.display().to_string(), &e))?;
        let name = case.run.name.clone();
        let mut snapshot_continued = false;
        let snapshot = if case.output.snapshot {
            let path = dir.join(format!("{name}.dgsnap"));
            let metadata = snapshot_metadata(&name, domain);
            let metadata: Vec<(&str, &str)> =
                metadata.iter().map(|(k, v)| (*k, v.as_str())).collect();
            // A resumed run continues the file, without the frames the
            // stopped run wrote after its restart
            let continued = resumed.filter(|_| path.exists());
            snapshot_continued = continued.is_some();
            let writer = match (continued, sigma) {
                (Some(r), _) => SnapshotWriter::append(&path, r.time, H_VELOCITY),
                (None, Some(sigma)) => SnapshotWriter::create_3d(
                    &path,
                    &domain.mesh,
                    &domain.ops,
                    &domain.bathymetry.data,
                    sigma,
                    clock,
                    &metadata,
                ),
                (None, None) => SnapshotWriter::create_with(
                    &path,
                    &domain.mesh,
                    &domain.ops,
                    &domain.bathymetry.data,
                    clock,
                    &metadata,
                    H_VELOCITY,
                    crate::io::SnapshotLayout {
                        surface,
                        levels: None,
                    },
                ),
            };
            Some(writer.map_err(|e| io(&path.display().to_string(), &e))?)
        } else {
            None
        };
        let mut regions = Vec::new();
        for region in &case.output.regions {
            let projection = domain.projection.as_ref().expect("validated: placed");
            let [west, south, east, north] = region.bbox;
            let inside = |k: ElementIndex| {
                use crate::io::CoordinateProjection;
                let [x, y] = domain.mesh.reference_to_physical(k, 0.0, 0.0);
                let (lat, lon) = projection.xy_to_geo(x, y);
                (west..=east).contains(&lon) && (south..=north).contains(&lat)
            };
            let path = dir.join(format!("{name}_{}.dgsnap", region.name));
            let metadata = snapshot_metadata(&name, domain);
            let metadata: Vec<(&str, &str)> =
                metadata.iter().map(|(k, v)| (*k, v.as_str())).collect();
            let h_min = if sigma.is_some() { 0.0 } else { H_VELOCITY };
            let continued = resumed.filter(|_| path.exists());
            let writer = match continued {
                Some(r) => {
                    let elements = ElementIndex::iter(domain.mesh.n_elements)
                        .filter(|&k| inside(k))
                        .map(|k| k.as_usize())
                        .collect();
                    crate::io::RegionSnapshotWriter::append(
                        &path,
                        r.time,
                        h_min,
                        elements,
                        &domain.ops,
                    )
                    .map(Some)
                }
                None => crate::io::RegionSnapshotWriter::create(
                    &path,
                    &domain.mesh,
                    &domain.ops,
                    &domain.bathymetry.data,
                    sigma,
                    clock,
                    &metadata,
                    h_min,
                    inside,
                ),
            }
            .map_err(|e| io(&path.display().to_string(), &e))?
            .ok_or_else(|| {
                CaseError::Invalid(format!(
                    "output.region {:?}: no element's centre lies in its bbox {:?}",
                    region.name, region.bbox
                ))
            })?;
            regions.push((writer, 60.0 * region.interval_minutes, continued.is_some()));
        }
        let vtk_frames = if case.output.vtk {
            let vtk = dir.join("vtk");
            fs::create_dir_all(&vtk).map_err(|e| io(&vtk.display().to_string(), &e))?;
            Some(vtk_done)
        } else {
            None
        };
        #[cfg(feature = "netcdf")]
        let netcdf = if case.output.netcdf {
            use crate::io::{
                CoordinateProjection, NetCDFMeshInfo, NetCDFWriter, NetCDFWriterConfig,
            };
            // A resumed run's in a file of its own
            let path = dir.join(match resumed {
                Some(r) => format!("{name}_from_{:.2}h.nc", r.time / 3600.0),
                None => format!("{name}.nc"),
            });
            let positions = domain.node_positions();
            let (x, y): (Vec<f64>, Vec<f64>) = positions.iter().map(|&[x, y]| (x, y)).unzip();
            let mut mesh_info = NetCDFMeshInfo::from_xy(x, y);
            if let Some(projection) = &domain.projection {
                let (lat, lon) = positions
                    .iter()
                    .map(|&[x, y]| projection.xy_to_geo(x, y))
                    .unzip();
                mesh_info = mesh_info.with_latlon(lat, lon);
            }
            let mut config = NetCDFWriterConfig::new(path.display().to_string())
                .with_title(name.clone())
                .with_source(crate::provenance::describe())
                .with_velocity(true);
            if let Some(clock) = clock {
                config = config.with_clock(*clock);
            }
            Some(
                NetCDFWriter::create(config, &mesh_info)
                    .map_err(|e| io(&path.display().to_string(), &e))?,
            )
        } else {
            None
        };
        let csv = if stations.is_empty() {
            None
        } else {
            write_station_points(&dir.join("station_points.csv"), domain)?;
            let path = dir.join("stations.csv");
            let mut csv = BufWriter::new(
                File::create(&path).map_err(|e| io(&path.display().to_string(), &e))?,
            );
            let waves = if surface.is_empty() {
                ""
            } else {
                ",hs_m,tp_s,wave_from_deg"
            };
            writeln!(csv, "station,time_s,eta_m,u_m_s,v_m_s,depth_m{waves}")
                .map_err(|e| io("stations.csv", &e))?;
            // A resumed run's records so far, as they were written
            let n = stations.first().map_or(0, |s| s.time_s.len());
            for i in 0..n {
                for s in &stations {
                    let sea = [&s.hs_m, &s.tp_s, &s.wave_from_deg].map(|x| x.get(i));
                    let mut row = format!(
                        "{},{},{},{},{},{}",
                        s.name, s.time_s[i], s.eta_m[i], s.u_m_s[i], s.v_m_s[i], s.depth_m[i]
                    );
                    if let [Some(hs), Some(tp), Some(from)] = sea {
                        row += &format!(",{hs},{tp},{from}");
                    }
                    writeln!(csv, "{row}").map_err(|e| io("stations.csv", &e))?;
                }
            }
            Some(csv)
        };
        let wave_east = (!surface.is_empty()).then(|| wave_east(domain));
        Ok(Self {
            domain,
            name,
            dir: Some(dir),
            snapshot,
            snapshot_continued,
            regions,
            vtk_frames,
            #[cfg(feature = "netcdf")]
            netcdf,
            stations,
            csv,
            wave_east,
            last_time: resumed.map_or(f64::NEG_INFINITY, |r| r.time),
            field_every: 60.0 * case.output.interval_minutes,
            station_every: 60.0 * case.output.station_interval(),
        })
    }

    /// Record the stations at `t`, with the sea state of the `surface`
    /// fields (`SeaStateFields::NAMES`) if the run has waves.
    fn record_stations(
        &mut self,
        t: f64,
        q: &SWESolution2D,
        surface: &[&[f32]],
    ) -> Result<(), CaseError> {
        let domain = self.domain;
        let bed = Some(&*domain.bathymetry);
        let samples: Vec<StationSample> = domain
            .stations
            .iter()
            .map(|s| {
                StationSample::of(
                    &s.level.sample_swe(q, bed, H_VELOCITY),
                    &s.current.sample_swe(q, bed, H_VELOCITY),
                )
            })
            .collect();
        let sea: Option<Vec<[f64; 3]>> =
            self.wave_east.filter(|_| surface.len() >= 4).map(|east| {
                domain
                    .stations
                    .iter()
                    .map(|s| sea_state_at(&s.current, surface, east))
                    .collect()
            });
        self.record_samples(t, &samples, sea.as_deref())
    }

    /// Record the stations' `samples` (one per station) at `t`, with their
    /// sea states (H_s, T_p, from) if the run has waves.
    fn record_samples(
        &mut self,
        t: f64,
        samples: &[StationSample],
        sea: Option<&[[f64; 3]]>,
    ) -> Result<(), CaseError> {
        let io = |what: &str, e: &dyn std::fmt::Display| CaseError::Io(format!("{what}: {e}"));
        for (j, (s, series)) in samples.iter().zip(&mut self.stations).enumerate() {
            series.time_s.push(t);
            series.eta_m.push(s.eta);
            series.u_m_s.push(s.u);
            series.v_m_s.push(s.v);
            series.depth_m.push(s.depth);
            let waves = match sea.map(|sea| sea[j]) {
                Some([hs, tp, from]) => {
                    series.hs_m.push(hs);
                    series.tp_s.push(tp);
                    series.wave_from_deg.push(from);
                    format!(",{hs},{tp},{from}")
                }
                None => String::new(),
            };
            if let Some(csv) = &mut self.csv {
                writeln!(
                    csv,
                    "{},{t},{},{},{},{}{waves}",
                    series.name, s.eta, s.u, s.v, s.depth
                )
                .map_err(|e| io("stations.csv", &e))?;
            }
        }
        if let Some(csv) = &mut self.csv {
            csv.flush().map_err(|e| io("stations.csv", &e))?;
        }
        Ok(())
    }

    /// Record the stations at `t` if it is a station time, and the fields if
    /// it is a field time (both at the `last` output); whether the fields
    /// were written.
    fn write(
        &mut self,
        t: f64,
        q: &SWESolution2D,
        last: bool,
        surface: &[&[f32]],
    ) -> Result<bool, CaseError> {
        let on = |every: f64| {
            let n = t / every;
            last || (n - n.round()).abs() < 1e-6
        };
        self.last_time = t;
        if on(self.station_every) {
            self.record_stations(t, q, surface)?;
        }
        for (region, every, _) in &mut self.regions {
            if on(*every) {
                region
                    .write_state(t, q)
                    .map_err(|e| CaseError::Io(format!("region snapshot: {e}")))?;
            }
        }
        if !on(self.field_every) {
            return Ok(false);
        }
        self.write_fields(t, q, surface, true)?;
        Ok(true)
    }

    /// A resumed run's fields at the restart's time `t`, if it is a field
    /// time, into the files that start there: the NetCDF file and a new
    /// snapshot file (the stopped run's files have them).
    fn write_at_restart(
        &mut self,
        t: f64,
        q: &SWESolution2D,
        surface: &[&[f32]],
    ) -> Result<(), CaseError> {
        let n = t / self.field_every;
        if (n - n.round()).abs() < 1e-6 {
            self.write_fields(t, q, surface, false)?;
        }
        // A region's file that starts with the resumed run
        for (region, every, continued) in &mut self.regions {
            let n = t / *every;
            if !*continued && (n - n.round()).abs() < 1e-6 {
                region
                    .write_state(t, q)
                    .map_err(|e| CaseError::Io(format!("region snapshot: {e}")))?;
            }
        }
        Ok(())
    }

    /// The fields at `t`: to every writer, or (`all` false, at a resumed
    /// run's start) only to the files that start with the resumed run.
    fn write_fields(
        &mut self,
        t: f64,
        q: &SWESolution2D,
        surface: &[&[f32]],
        all: bool,
    ) -> Result<(), CaseError> {
        let io = |what: &str, e: &dyn std::fmt::Display| CaseError::Io(format!("{what}: {e}"));
        let domain = self.domain;
        if let Some(snapshot) = self
            .snapshot
            .as_mut()
            .filter(|_| all || !self.snapshot_continued)
        {
            snapshot
                .write_state(t, q, surface)
                .map_err(|e| io("snapshot", &e))?;
        }
        if let (Some(frame), Some(dir), true) = (&mut self.vtk_frames, &self.dir, all) {
            let path = dir
                .join("vtk")
                .join(format!("{}_{:04}.vtu", self.name, frame));
            write_vtk_swe(
                &path,
                &domain.mesh,
                &domain.ops,
                q,
                Some(&domain.bathymetry),
                t,
                H_VELOCITY,
            )
            .map_err(|e| io(&path.display().to_string(), &e))?;
            *frame += 1;
        }
        #[cfg(feature = "netcdf")]
        if let Some(netcdf) = &mut self.netcdf {
            let n = q.data[0].len();
            let (mut h, mut eta, mut u, mut v) = (
                Vec::with_capacity(n),
                Vec::with_capacity(n),
                Vec::with_capacity(n),
                Vec::with_capacity(n),
            );
            for k in ElementIndex::iter(domain.mesh.n_elements) {
                for i in 0..domain.ops.n_nodes {
                    let s = q.get_state(k, i);
                    let wet = s.h > H_VELOCITY;
                    h.push(s.h);
                    eta.push(s.h + domain.bathymetry.get(k, i));
                    u.push(if wet { s.hu / s.h } else { 0.0 });
                    v.push(if wet { s.hv / s.h } else { 0.0 });
                }
            }
            netcdf
                .write_timestep(t, &h, &eta, Some(&u), Some(&v))
                .map_err(|e| io("NetCDF", &e))?;
        }
        Ok(())
    }

    /// A 3D run's snapshot at `t`, if snapshots are written.
    fn write_snapshot_3d(
        &mut self,
        t: f64,
        state: &crate::solver::state::Solution3D,
    ) -> Result<(), CaseError> {
        self.last_time = t;
        if let Some(snapshot) = &mut self.snapshot {
            snapshot
                .write_solution_3d(t, state)
                .map_err(|e| CaseError::Io(format!("snapshot: {e}")))?;
        }
        Ok(())
    }

    /// A 3D run's regions at `t`: the frame of each whose time it is (all
    /// at the `last` step). At a resumed run's restart time (`at_restart`),
    /// which the stopped run wrote, only into the files that start with
    /// the resumed run.
    fn write_regions_3d(
        &mut self,
        t: f64,
        last: bool,
        at_restart: bool,
        view: &mut dyn StateView3D,
    ) -> Result<(), CaseError> {
        for (region, every, continued) in &mut self.regions {
            if at_restart && *continued {
                continue;
            }
            let n = t / *every;
            if last || (n - n.round()).abs() < 1e-6 {
                region
                    .write_solution_3d(t, view.full())
                    .map_err(|e| CaseError::Io(format!("region snapshot: {e}")))?;
            }
        }
        Ok(())
    }

    /// A restart's driver data: the case, the stations' records so far and
    /// the counters, with `volume_start` the run's volume at time 0.
    fn driver_data(&self, file: &CaseFile, volume_start: f64) -> crate::io::DriverData {
        restart::driver_data(
            file,
            &self.stations,
            self.vtk_frames.unwrap_or(0),
            volume_start,
        )
    }

    /// The stations' records; the writers flush every frame as it is written.
    fn finish(self) -> Vec<StationSeries> {
        self.stations
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Replay a 2D case from rest with the 3D model's shore treatment
    /// and log-layer drag varied independently. Hold the boundary forcing,
    /// bathymetry, time stepper and sampling fixed. DGRS_2D names the
    /// nested patch case and DGRS_3D supplies the vertical grid and drag.
    /// See notes/geometry-mesh.md for the experiment and sample windows.
    #[test]
    #[ignore = "P1.3: requires a 2D element patch and a 3D case"]
    fn probe_shore_patch() {
        use crate::physics::{BottomDrag3D, hydrostatic_3d::SUBCELL_DEPTH_RATIO};
        use crate::solver::SubcellReconstruction::{Bed, BedOnShallowLines};
        use crate::source::BottomFriction2D;
        use crate::vertical::{SigmaGrid, SongHaidvogelStretching};
        use std::{env::var, path::Path};

        // Identical C_d(h) to 3D. The only available velocity is the
        // depth mean, so this isolates the coefficient, without shear.
        struct Unsheared(BottomDrag3D, f64);
        impl BottomFriction2D for Unsheared {
            fn damping_rate(&self, _: usize, h: f64, speed: f64) -> f64 {
                self.0.rate(self.1 * h, speed) / h
            }
        }

        let read = |key| CaseFile::read(Path::new(&var(key).unwrap()), &[]).unwrap();
        let file = read("DGRS_2D");
        let d = read("DGRS_3D").case.three_d.unwrap();
        let sigma = SigmaGrid::new(
            d.levels,
            SongHaidvogelStretching::new(d.theta_s, d.theta_b, d.hc_m),
        );
        let drag = Arc::new(Unsheared(
            BottomDrag3D::log_layer(d.bottom_roughness_m),
            1.0 + sigma.sigma_rho()[0],
        ));
        let case = &file.case;
        assert!(case.physics.wetting_drying && case.three_d.is_none() && case.waves.is_none());
        let domain = file.build_domain().unwrap();
        assert!(
            domain.run_parent.is_some()
                && domain.run_start.is_none()
                && file.resume_path().is_none()
        );
        let patch = domain.patch.as_ref().unwrap();
        let element = case.mesh.patch.as_ref().unwrap().element.unwrap();
        let k = patch.element_of_whole(element).unwrap();
        let opens = file
            .open_boundaries(&domain, case.clock().unwrap().as_ref())
            .unwrap();
        let wall = Reflective2D::new();
        let n = &case.numerics;
        let interval = 60.0 * case.output.landing_interval();
        let levels = n.local_time_stepping_levels;
        let stepper = Multirate::with_base(n.integrator.standard(), levels);
        eprintln!(
            "{} elements, element {element} at {k}, z_b/h = {}",
            domain.mesh.n_elements, drag.1
        );
        println!("sample,shore,log,hours,node,h,u,v");
        for shore in [None, Some(Bed), Some(BedOnShallowLines)] {
            for log in [false, true] {
                let mut physics = file.physics(&domain, boundary_conditions(&wall, &opens));
                if log {
                    physics.friction = Some(drag.clone());
                }
                if let Some(scheme) = shore {
                    physics.subcell_depth = Some(d.thin_depth_m * SUBCELL_DEPTH_RATIO);
                    physics.subcell_reconstruction = scheme;
                }
                let mut q = still_water(case, &domain);
                let (result, clips) = drive(
                    Simulation::new(physics, stepper),
                    n.cfl_at(case.mesh.order),
                    interval,
                    n.dt_max_s,
                    &Arc::new(AtomicBool::new(false)),
                    &mut q,
                    (0.0, 3600.0 * case.run.duration_hours),
                    None,
                    |q, t| {
                        let frame = t / (60.0 * case.output.interval_minutes);
                        if (frame - frame.round()).abs() < 1e-6 {
                            for j in 0..domain.ops.n_nodes {
                                let i = k * domain.ops.n_nodes + j;
                                let h = q.data[0][i];
                                let (u, v) = crate::flux::node_velocity(
                                    h,
                                    q.data[1][i],
                                    q.data[2][i],
                                    H_VELOCITY,
                                );
                                println!("sample,{shore:?},{log},{},{j},{h},{u},{v}", t / 3600.0);
                            }
                        }
                    },
                );
                assert!(result.success, "{:?}", result.error);
                assert_eq!(clips, 0);
            }
        }
    }

    /// The progress line reads the water at least `Progress::DEPTH` deep: a
    /// film on a beach sets neither its range nor its largest speed, and is
    /// reported beside it. Where no node is that deep, the wet nodes.
    #[test]
    fn progress_is_of_the_deeper_water_and_names_the_films() {
        // (depth, surface, speed): the tide, a film high on a beach, a dry node
        let nodes = [
            (40.0, -0.2, 0.6),
            (1.0, 0.3, 0.1),
            (0.02, 3.5, 0.97),
            (0.999, -0.5, 0.2),
            (0.0, 9.0, 50.0),
        ];
        let p = Progress::of(nodes.into_iter(), 3600.0, 7200.0);
        assert_eq!((p.time_s, p.end_s), (3600.0, 7200.0));
        assert_eq!(p.eta_range, (-0.2, 0.3));
        assert_eq!((p.max_speed, p.max_film_speed), (0.6, 0.97));
        assert!(p.max_hs.is_none());

        // A flat: the films are the water
        let flat = Progress::of(nodes[2..].iter().copied(), 0.0, 1.0);
        assert_eq!(flat.eta_range, (-0.5, 3.5));
        assert_eq!((flat.max_speed, flat.max_film_speed), (0.97, 0.97));

        // Dry everywhere: an empty range, no speed
        let dry = Progress::of(nodes[4..].iter().copied(), 0.0, 1.0);
        assert!(dry.eta_range.0 > dry.eta_range.1);
        assert_eq!((dry.max_speed, dry.max_film_speed), (0.0, 0.0));
    }

    /// The water a run reaches is held against the levels its bed was made
    /// for, with a thin column to spare: a basin that amplifies the tide at
    /// its mouth is warned of, a run whose bed took no levels is not.
    #[test]
    fn water_beyond_the_beds_levels_is_warned_of() {
        let at = |lowest, highest| Progress {
            eta_range: (lowest, highest),
            ..Progress::of(std::iter::empty(), 0.0, 1.0)
        };
        let warned = |levels, ranges: &[(f64, f64)]| {
            let mut reached = WaterReached {
                levels,
                thin: 1.0,
                lowest: f64::INFINITY,
                highest: f64::NEG_INFINITY,
            };
            for &(lowest, highest) in ranges {
                reached.see(&at(lowest, highest));
            }
            reached.warning()
        };
        let levels = Some([-1.5, 2.0]);
        assert_eq!(warned(levels, &[]), None);
        assert_eq!(warned(levels, &[(-2.4, 0.0), (0.0, 2.9)]), None);
        let high = warned(levels, &[(-1.0, 1.0), (-0.5, 3.1), (-1.0, 0.0)]).unwrap();
        assert!(high.contains("from -1.00 to +3.10 m"), "{high}");
        assert!(
            high.contains("the -1.5 to +2 m the bed is made for"),
            "{high}"
        );
        assert!(warned(levels, &[(-2.6, 0.0)]).is_some());
        assert_eq!(warned(None, &[(-9.0, 9.0)]), None);
    }
}
