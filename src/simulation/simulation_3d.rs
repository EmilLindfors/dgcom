//! 3D Simulation Runner.
//!
//! Specialized runner for 3D hydrostatic simulations using mode splitting,
//! on the CPU ([`Hydrostatic3D`]) or on a device's model ([`RunModel3D`]:
//! `gpu/`'s CUDA model, P2.7).
//!
//! # Restarts
//!
//! A run can stop between two steps and resume bit for bit.
//! [`Simulation3D::restart`] (between runs) or [`RunContext3D::restart`] (from
//! a callback of [`Simulation3D::run_with_context_callback`], without changing
//! the steps the run takes) captures a [`Restart3D`], which
//! [`Restart3D::write`] saves. A new process builds the same physics,
//! [`Simulation3D::resume`]s from the file and runs on from
//! [`Restart3D::time`] with [`Restart3D::state`]. A restart taken in a
//! callback is at a callback time, so the resumed run's callbacks fall where
//! the uninterrupted run's do; its first callback repeats the restart's time.

use super::time_loop::{self, StepLength, TimeStepper};
use crate::boundary::SWEBoundaryCondition2D;
use crate::io::{DriverData, Restart3D, RestartError};
use crate::mesh::Mesh2D;
use crate::physics::eos::EquationOfState;
use crate::physics::hydrostatic_3d::Hydrostatic3D;
use crate::physics::traits::PhysicsModule; // For 2D trait bounds
use crate::physics::vertical_mixing::VerticalMixing;
use crate::simulation::{SimulationConfig, SimulationResult};
use crate::solver::state::Solution3D;
use crate::time::mode_split::{
    ModeSplitIntegrator, ModeSplitPhysics, SlowForcingRecord, SplitModel,
};
use crate::time::{RhsStencil, SspScheme};

/// A 3D model as [`Simulation3D`] runs it, on some backend: besides the
/// steps ([`SplitModel`], which the mode splitter takes), what the run does
/// around them. Every [`Hydrostatic3D`] on the CPU; a device's model (`gpu/`)
/// on its own state.
pub trait RunModel3D: SplitModel {
    /// Before the run, from its start state: the reference stratification,
    /// if the model takes it from the state
    /// ([`Hydrostatic3D::ensure_reference_profile`]).
    fn prepare(&mut self, state: &Self::State);

    /// The baroclinic step at Courant number `cfl` in `scheme`
    /// ([`Hydrostatic3D::compute_dt_ssp`]); `work` is the integrator's (a
    /// backend's buffers: [`ModeSplitIntegrator::work_for`]).
    fn compute_dt_ssp(
        &self,
        state: &Self::State,
        cfl: f64,
        scheme: SspScheme,
        work: &mut Self::Work,
    ) -> f64;

    /// Every element's own 3D step into `out`, for local time stepping, and
    /// the longest coarse step their slow forcing holds
    /// ([`Hydrostatic3D::element_steps_into`]); `work` as for
    /// [`Self::compute_dt_ssp`].
    fn element_steps_into(
        &self,
        state: &Self::State,
        cfl: f64,
        scheme: SspScheme,
        out: &mut [f64],
        work: &mut Self::Work,
    ) -> f64;

    /// What a 3D stage value reads, in turn
    /// ([`ModeSplitPhysics::stage_stencils`]).
    fn stencils(&self) -> Vec<RhsStencil>;

    /// The horizontal mesh.
    fn mesh(&self) -> &Mesh2D;

    /// The density of `state`'s T and S, before every step.
    fn update_density(&self, state: &mut Self::State);

    /// After every step ([`Hydrostatic3D::post_process`]): the tracer
    /// limiters, the density, the diagnostics; `work` is the integrator's
    /// (its buffers, for a backend that keeps its modules there).
    fn post_process(&self, state: &mut Self::State, work: &mut Self::Work);

    /// The prognostic field with values that are not finite in the fewest
    /// elements, if any ([`non_finite_field`]); after [`Self::post_process`],
    /// `work` as there.
    fn non_finite(&self, state: &Self::State, work: &mut Self::Work) -> Option<NonFinite>;
}

impl<EOS, MIX, BC> RunModel3D for Hydrostatic3D<EOS, MIX, BC>
where
    EOS: EquationOfState,
    MIX: VerticalMixing,
    crate::physics::SWEPhysics2D<BC>: PhysicsModule<crate::solver::SWESolution2D>,
    BC: Clone + Send + Sync + SWEBoundaryCondition2D,
{
    fn prepare(&mut self, state: &Solution3D) {
        self.ensure_reference_profile(state);
    }

    fn compute_dt_ssp(
        &self,
        state: &Solution3D,
        cfl: f64,
        scheme: SspScheme,
        _: &mut Self::Work,
    ) -> f64 {
        Hydrostatic3D::compute_dt_ssp(self, state, cfl, scheme)
    }

    fn element_steps_into(
        &self,
        state: &Solution3D,
        cfl: f64,
        scheme: SspScheme,
        out: &mut [f64],
        _: &mut Self::Work,
    ) -> f64 {
        Hydrostatic3D::element_steps_into(self, state, cfl, scheme, out)
    }

    fn stencils(&self) -> Vec<RhsStencil> {
        ModeSplitPhysics::stage_stencils(self)
    }

    fn mesh(&self) -> &Mesh2D {
        &self.mesh
    }

    fn update_density(&self, state: &mut Solution3D) {
        Hydrostatic3D::update_density(self, state);
    }

    fn post_process(&self, state: &mut Solution3D, _work: &mut Self::Work) {
        Hydrostatic3D::post_process(self, state);
    }

    fn non_finite(&self, state: &Solution3D, _work: &mut Self::Work) -> Option<NonFinite> {
        non_finite_field(state)
    }
}

/// High-level simulation runner for 3D models.
pub struct Simulation3D<M: RunModel3D> {
    physics: M,
    integrator: ModeSplitIntegrator<M::Work>,
    config: SimulationConfig,
    /// Every element's own 3D step, for local time stepping.
    element_dt: Vec<f64>,
}

impl<M: RunModel3D> Simulation3D<M> {
    /// Create a new 3D simulation.
    pub fn new(physics: M, integrator: ModeSplitIntegrator<M::Work>) -> Self {
        Self {
            physics,
            integrator,
            config: SimulationConfig::default(),
            element_dt: Vec::new(),
        }
    }

    /// Set the CFL number.
    pub fn with_cfl(mut self, cfl: f64) -> Self {
        self.config.cfl = cfl;
        self
    }

    /// Set the maximum time step.
    pub fn with_dt_max(mut self, dt_max: f64) -> Self {
        self.config.dt_max = Some(dt_max);
        self
    }

    /// Set the minimum time step.
    pub fn with_dt_min(mut self, dt_min: f64) -> Self {
        self.config.dt_min = Some(dt_min);
        self
    }

    /// Call back at `t_start + k·interval` exactly (the steps up to each
    /// callback are shortened evenly to land on it). Without an interval,
    /// after every step.
    pub fn with_callback_interval(mut self, interval: f64) -> Self {
        assert!(interval > 0.0, "callback interval must be positive");
        self.config.callback_interval = Some(interval);
        self
    }

    /// Land a step on every multiple of `interval` (s) of the model time
    /// (from `t = 0`, so a resumed run lands where the first did): the steps
    /// up to each one are shortened evenly, by at most one step's worth per
    /// interval, so the callback sees the state at those times exactly (two
    /// runs with different steps can then be compared there). The callback
    /// still sees every step, unless [`Self::with_callback_interval`] is set.
    pub fn with_landing_interval(mut self, interval: f64) -> Self {
        assert!(
            interval > 0.0,
            "landing interval must be positive, got {interval}"
        );
        self.config.landing_interval = Some(interval);
        self
    }

    /// Set the maximum number of steps.
    pub fn with_max_steps(mut self, max_steps: usize) -> Self {
        self.config.max_steps = Some(max_steps);
        self
    }

    /// End the run before the next step once `stop` is set (see
    /// [`SimulationConfig::stop`]).
    pub fn with_stop(mut self, stop: std::sync::Arc<std::sync::atomic::AtomicBool>) -> Self {
        self.config.stop = Some(stop);
        self
    }

    /// Enable verbose output.
    pub fn verbose(mut self) -> Self {
        self.config.verbose = true;
        self
    }

    /// The mode-split integrator (e.g. for
    /// [`ModeSplitIntegrator::last_substeps`]).
    pub fn integrator(&self) -> &ModeSplitIntegrator<M::Work> {
        &self.integrator
    }

    /// The physics (e.g. for
    /// [`Hydrostatic3D::take_implicit_advection_stats`] after a run).
    pub fn physics(&self) -> &M {
        &self.physics
    }

    /// Run the simulation.
    pub fn run(&mut self, state: &mut M::State, t_start: f64, t_end: f64) -> SimulationResult {
        self.run_with_callback(state, t_start, t_end, |_, _| {})
    }

    /// Run with callback.
    pub fn run_with_callback<F>(
        &mut self,
        state: &mut M::State,
        t_start: f64,
        t_end: f64,
        mut callback: F,
    ) -> SimulationResult
    where
        F: FnMut(&M::State, f64),
    {
        self.run_with_physics_callback(state, t_start, t_end, |s, t, _| callback(s, t))
    }

    /// [`Self::run_with_callback`] with the physics handed to the callback
    /// too (e.g. for [`Hydrostatic3D::time_step_limits`] or
    /// [`Hydrostatic3D::take_implicit_advection_stats`] during a run).
    pub fn run_with_physics_callback<F>(
        &mut self,
        state: &mut M::State,
        t_start: f64,
        t_end: f64,
        mut callback: F,
    ) -> SimulationResult
    where
        F: FnMut(&M::State, f64, &M),
    {
        self.run_with_context_callback(state, t_start, t_end, |s, t, context| {
            callback(s, t, context.physics)
        })
    }

    /// [`Self::run_with_physics_callback`] with a [`RunContext3D`], which can
    /// also take a restart of the run at the callback's time
    /// ([`RunContext3D::restart`]).
    pub fn run_with_context_callback<F>(
        &mut self,
        state: &mut M::State,
        t_start: f64,
        t_end: f64,
        mut callback: F,
    ) -> SimulationResult
    where
        F: FnMut(&M::State, f64, &RunContext3D<'_, M>),
    {
        // The initial stratification's mean profile as the reference,
        // unless the physics has its own or opted out
        self.physics.prepare(state);
        let config = self.config.clone();
        if config.verbose {
            println!("Starting 3D simulation...");
        }
        time_loop::run(self, &config, state, t_start, t_end, |state, t, sim| {
            callback(state, t, &sim.context())
        })
    }

    fn context(&self) -> RunContext3D<'_, M> {
        RunContext3D {
            physics: &self.physics,
            integrator: &self.integrator,
        }
    }
}

impl<M: RunModel3D> TimeStepper for Simulation3D<M> {
    type State = M::State;

    fn step_length(
        &mut self,
        state: &mut M::State,
        config: &SimulationConfig,
        left: f64,
    ) -> StepLength {
        // The 3D CFL. With local time stepping, the coarse step of the
        // levels, fitted to the time to land on: equal steps to it, each
        // with the levels of its own length
        let scheme = self.integrator.baroclinic_scheme();
        let levels = self.integrator.baroclinic_levels();
        let (stable, dt) = crate::profiling::scope("step: compute_dt", || {
            let work = self.integrator.work_for(&self.physics, state);
            if levels == 0 {
                let dt = self.physics.compute_dt_ssp(state, config.cfl, scheme, work);
                return (dt, dt);
            }
            self.element_dt.resize(self.physics.mesh().n_elements, 0.0);
            // At most the step the slow forcing holds from one to the next
            let slow_forcing = self.physics.element_steps_into(
                state,
                config.cfl,
                scheme,
                &mut self.element_dt,
                work,
            );
            let cap = config
                .dt_max
                .map_or(slow_forcing, |cap| cap.min(slow_forcing));
            let stencils = self.physics.stencils();
            let fitted = self.integrator.assign_baroclinic_levels(
                &self.element_dt,
                self.physics.mesh(),
                &stencils,
                Some(cap),
                Some(left),
            );
            let stable = self.integrator.stable_baroclinic_step();
            (stable.unwrap_or(fitted), fitted)
        });
        // Equal steps to a time the run was asked to land on; to the end of
        // a run without one, whole steps and a last short one
        let dt = config.capped(dt);
        let lands = config.callback_interval.is_some() || config.landing_interval.is_some();
        StepLength {
            stable: config.capped(stable),
            step: if lands {
                SimulationConfig::equal_step(dt, left)
            } else {
                dt
            },
        }
    }

    fn step(&mut self, state: &mut M::State, t: f64, dt: f64) {
        // Update density based on current T, S before computing forces
        self.physics.update_density(state);

        // One barotropic pass and one 3D SSP step
        crate::profiling::scope("step: mode split", || {
            self.integrator.step(state, &self.physics, dt, t)
        });
        let work = self
            .integrator
            .work_mut()
            .expect("the integrator's buffers after a step");
        crate::profiling::scope("step: post_process", || {
            self.physics.post_process(state, work)
        });
    }

    fn blown_up(&mut self, state: &mut M::State, t: f64) -> Option<String> {
        let work = self
            .integrator
            .work_mut()
            .expect("the integrator's buffers after a step");
        let bad = crate::profiling::scope("step: non-finite check", || {
            self.physics.non_finite(state, work)
        })?;
        // Where: the elements it has reached, and the first of them
        let mesh = self.physics.mesh();
        let corners = mesh.element_vertices(crate::types::ElementIndex::new(bad.first));
        let [x, y] = corners
            .iter()
            .fold([0.0, 0.0], |c, v| [c[0] + 0.25 * v[0], c[1] + 0.25 * v[1]]);
        Some(format!(
            "{} is not finite at t = {t:.1} s in {} of {} elements, the first element {} at ({x:.0}, {y:.0}) m: the state has blown up",
            bad.field, bad.elements, mesh.n_elements, bad.first
        ))
    }
}

impl<EOS, MIX, BC> Simulation3D<Hydrostatic3D<EOS, MIX, BC>>
where
    EOS: EquationOfState,
    MIX: VerticalMixing,
    crate::physics::SWEPhysics2D<BC>: PhysicsModule<crate::solver::SWESolution2D>,
    BC: Clone + Send + Sync + SWEBoundaryCondition2D,
{
    /// The run's state between steps, at time `t`, to save with
    /// [`Restart3D::write`] (see the [module docs](self)).
    pub fn restart(&self, state: &Solution3D, t: f64) -> Restart3D {
        restart_of(
            &self.physics,
            self.integrator.slow_forcing_record(),
            state,
            t,
        )
    }

    /// Continue the run `restart` holds: check that it is of this domain
    /// (mesh, bed, σ-grid), and take its slow-forcing history and vertical
    /// reference. Then run from [`Restart3D::time`] with [`Restart3D::state`].
    /// The physics must be built as the restarted run's was: its forcing,
    /// boundaries and options are not in the file.
    pub fn resume(&mut self, restart: &Restart3D) -> Result<(), RestartError> {
        resume_into(&mut self.physics, &mut self.integrator, restart)
    }
}

/// [`Simulation3D::resume`] on its parts: the physics and the integrator
/// (which a device run then takes).
pub fn resume_into<EOS, MIX, BC, W>(
    physics: &mut Hydrostatic3D<EOS, MIX, BC>,
    integrator: &mut ModeSplitIntegrator<W>,
    restart: &Restart3D,
) -> Result<(), RestartError>
where
    EOS: EquationOfState,
    MIX: VerticalMixing,
    crate::physics::SWEPhysics2D<BC>: PhysicsModule<crate::solver::SWESolution2D>,
    BC: Clone + Send + Sync + SWEBoundaryCondition2D,
    W: crate::time::SplitWork,
{
    let s = &restart.state;
    let expected = (
        physics.mesh.n_elements,
        physics.ops.n_nodes,
        physics.sigma.n_levels(),
    );
    if (s.n_elements, s.n_nodes, s.n_levels) != expected {
        return Err(RestartError::Domain(format!(
            "{} elements × {} nodes × {} levels, this run has {} × {} × {}",
            s.n_elements, s.n_nodes, s.n_levels, expected.0, expected.1, expected.2
        )));
    }
    let domain = physics.domain_fingerprint();
    if restart.domain != domain {
        return Err(RestartError::Domain(format!(
            "its mesh, bed or σ-grid differ (fingerprint {:016x}, this run {domain:016x})",
            restart.domain
        )));
    }
    physics.set_reference_profile(restart.reference_profile.clone());
    // (the climbs' rates of the step's bound are the restart's state's)
    physics.forget_net_vertical_rates();
    integrator.restore_slow_forcing(restart.slow_forcing.clone());
    Ok(())
}

/// A prognostic field with values that are not finite, and where.
#[derive(Clone, Debug)]
pub struct NonFinite {
    /// The field's name
    pub field: &'static str,
    /// The first element with one
    pub first: usize,
    /// Elements with one
    pub elements: usize,
}

/// The prognostic fields [`non_finite_field`] checks, in its order: bit `f`
/// of an element's mask ([`non_finite_of_masks`]) is field `f`'s.
pub const NON_FINITE_FIELDS: [&str; 5] = ["η", "u", "v", "T", "S"];

/// The prognostic field (η, u, v, T, S) with values that are not finite in
/// the fewest elements, the nearest to where the blow-up began (a value that
/// every element uses, as the barotropic step, spreads it everywhere in a
/// step), if any.
pub fn non_finite_field(state: &Solution3D) -> Option<NonFinite> {
    let layer = state.n_nodes * state.n_levels;
    let fields: [(&[f64], usize); 5] = [
        (&state.eta.data, state.n_nodes),
        (&state.u, layer),
        (&state.v, layer),
        (&state.temp, layer),
        (&state.salt, layer),
    ];
    // Every step scans these: in parallel
    let all_finite = |values: &[f64]| {
        let finite = |chunk: &[f64]| chunk.iter().all(|x| x.is_finite());
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            values.par_chunks(1 << 16).all(finite)
        }
        #[cfg(not(feature = "parallel"))]
        finite(values)
    };
    if fields.iter().all(|(values, _)| all_finite(values)) {
        return None;
    }
    // A blow-up: where, element by element
    let masks: Vec<u32> = (0..state.n_elements)
        .map(|k| {
            fields
                .iter()
                .enumerate()
                .filter(|(_, (values, per))| {
                    !values[k * per..(k + 1) * per].iter().all(|x| x.is_finite())
                })
                .fold(0, |mask, (f, _)| mask | 1 << f)
        })
        .collect();
    non_finite_of_masks(&masks)
}

/// [`non_finite_field`] from every element's mask of the fields
/// ([`NON_FINITE_FIELDS`]) with a value that is not finite there: the field
/// in the fewest elements (the first of the fields so tied), with its first
/// element. A device's check (`gpu/`) gives the masks.
pub fn non_finite_of_masks(masks: &[u32]) -> Option<NonFinite> {
    NON_FINITE_FIELDS
        .iter()
        .enumerate()
        .filter_map(|(f, &field)| {
            let mut bad = masks
                .iter()
                .enumerate()
                .filter(|(_, mask)| *mask & 1 << f != 0);
            let (first, _) = bad.next()?;
            Some(NonFinite {
                field,
                first,
                elements: 1 + bad.count(),
            })
        })
        .min_by_key(|bad| bad.elements)
}

/// What a callback of [`Simulation3D::run_with_context_callback`] sees
/// besides the state: the physics, and the run between steps for a restart.
pub struct RunContext3D<'a, M: RunModel3D> {
    /// The run's physics.
    pub physics: &'a M,
    integrator: &'a ModeSplitIntegrator<M::Work>,
}

impl<M: RunModel3D> RunContext3D<'_, M> {
    /// The mode-split integrator (e.g. for
    /// [`ModeSplitIntegrator::last_substeps`]).
    pub fn integrator(&self) -> &ModeSplitIntegrator<M::Work> {
        self.integrator
    }
}

impl<EOS, MIX, BC> RunContext3D<'_, Hydrostatic3D<EOS, MIX, BC>>
where
    EOS: EquationOfState,
    MIX: VerticalMixing,
    crate::physics::SWEPhysics2D<BC>: PhysicsModule<crate::solver::SWESolution2D>,
    BC: Clone + Send + Sync + SWEBoundaryCondition2D,
{
    /// The run at the callback, `state` at time `t` (the callback's
    /// arguments), to save with [`Restart3D::write`] and continue with
    /// [`Simulation3D::resume`].
    pub fn restart(&self, state: &Solution3D, t: f64) -> Restart3D {
        restart_of(
            self.physics,
            self.integrator.slow_forcing_record(),
            state,
            t,
        )
    }
}

/// The restart of a run of `physics` at `state` and time `t`, with the
/// integrator's slow forcing `slow_forcing`
/// ([`ModeSplitIntegrator::slow_forcing_record`]): what
/// [`Simulation3D::restart`] captures, for a device run too.
pub fn restart_of<EOS, MIX, BC>(
    physics: &Hydrostatic3D<EOS, MIX, BC>,
    slow_forcing: SlowForcingRecord,
    state: &Solution3D,
    t: f64,
) -> Restart3D
where
    EOS: EquationOfState,
    MIX: VerticalMixing,
    crate::physics::SWEPhysics2D<BC>: PhysicsModule<crate::solver::SWESolution2D>,
    BC: Clone + Send + Sync + SWEBoundaryCondition2D,
{
    Restart3D {
        time: t,
        domain: physics.domain_fingerprint(),
        state: state.clone(),
        slow_forcing,
        reference_profile: physics.reference_profile().cloned(),
        driver: DriverData::default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boundary::{
        BCContext2D, BoundaryState, CharacteristicOBC, ExternalState, HarmonicTide, Reflective2D,
        SWEBoundaryCondition2D,
    };
    use crate::equations::ShallowWater2D;
    use crate::mesh::data::BoundaryTag;
    use crate::mesh::data::{Bathymetry2D, BedKeeps, ElementSlopeBound};
    use crate::mesh::{Footprint, Mesh2D, Mesh2DBuilder};
    use crate::operators::{DGOperators2D, GeometricFactors2D};
    use crate::physics::air_sea::{FRESH_WATER_DENSITY, SEAWATER_HEAT_CAPACITY};
    use crate::physics::vertical_mixing::{ConstantMixing, Forcing};
    use crate::physics::{
        AnalyticSurfaceStress, BottomDrag3D, Hydrostatic3D, ImplicitVerticalAdvection, JerlovWater,
        LinearEOS, PhysicsBuilder, SWEPhysics2D, SeaSurface, ShoreScheme, SurfaceFluxFields,
        SurfaceFluxes3D,
    };
    use crate::simulation::Simulation;
    use crate::solver::rhs::{VerticalAdvection, w_cell_thicknesses};
    use crate::solver::state::{SWE_VAR_H, SWE_VAR_HU, SWE_VAR_HV};
    use crate::solver::{DGSolution2D, SWEFormulation2D, SWESolution2D, SWEState2D};
    use crate::solver::{TracerLimiter3DConfig, TracerLimiterType3D, TracerReferenceProfile};
    use crate::source::{
        CageDrag2D, CageNode, CoriolisSource2D, NetBuild, NetCage, River, RiverProfile,
        RiverSeries, RiverSources, SourceContext2D, SourceTerm2D, net_reach,
    };
    use crate::time::{ModeSplitIntegrator, SSPRK3, SspScheme};
    use crate::types::ElementIndex;
    use crate::vertical::{SigmaGrid, UniformStretching};
    use std::sync::Arc;

    const G: f64 = 9.81;
    const RHO0: f64 = 1025.0;

    type Physics = Hydrostatic3D<LinearEOS, ConstantMixing, Reflective2D>;

    /// The largest value, or NaN if any is NaN (`f64::max` drops NaN, which
    /// would let a blown-up run pass).
    fn max_or_nan(values: impl IntoIterator<Item = f64>) -> f64 {
        values
            .into_iter()
            .fold(0.0, |m, x| if x.is_nan() || x > m { x } else { m })
    }

    fn no_stress() -> Forcing {
        Forcing {
            surface_stress: [0.0, 0.0],
            bottom_stress: [0.0, 0.0],
            surface_heat_flux: 0.0,
        }
    }

    /// Three uniform σ-levels, Coriolis `f`, constant viscosity.
    fn hydrostatic(
        mesh: &Arc<Mesh2D>,
        ops: &Arc<DGOperators2D>,
        geom: &Arc<GeometricFactors2D>,
        bathymetry: &Arc<Bathymetry2D>,
        swe: SWEPhysics2D<Reflective2D>,
        forcing: Forcing,
        viscosity: f64,
        f: f64,
    ) -> Physics {
        Hydrostatic3D::new(
            mesh.clone(),
            ops.clone(),
            geom.clone(),
            Arc::new(SigmaGrid::new(3, UniformStretching)),
            bathymetry.clone(),
            Arc::new(CoriolisSource2D::f_plane(f)),
            // T/S-dependent: uniform tracers stay uniform under the tide
            // (P4.2), so they feed no baroclinic PGF into G. Before, T and S
            // drifted with η and damped a seiche by 0.6 % per period.
            LinearEOS::default(),
            ConstantMixing::new(viscosity, viscosity),
            swe,
            forcing,
            G,
            RHO0,
        )
    }

    /// Closed basin `L × width`, 10 m deep, one element across, with the
    /// fundamental seiche `η = A cos(πx/L)` at rest. Period `T = 2L/√(gH)`.
    struct Seiche {
        mesh: Arc<Mesh2D>,
        ops: Arc<DGOperators2D>,
        geom: Arc<GeometricFactors2D>,
        bathymetry: Arc<Bathymetry2D>,
        length: f64,
        width: f64,
        depth: f64,
        amplitude: f64,
    }

    impl Seiche {
        fn new(nx: usize, order: usize, width: f64) -> Self {
            let length = 1000.0;
            let depth = 10.0;
            let mesh = Arc::new(Mesh2D::uniform_rectangle(0.0, length, 0.0, width, nx, 1));
            let ops = Arc::new(DGOperators2D::new(order));
            let geom = Arc::new(GeometricFactors2D::compute(&mesh, &ops));
            let bathymetry = Arc::new(Bathymetry2D::constant(mesh.n_elements, ops.n_nodes, -depth));
            Self {
                mesh,
                ops,
                geom,
                bathymetry,
                length,
                width,
                depth,
                amplitude: 0.01,
            }
        }

        fn period(&self) -> f64 {
            2.0 * self.length / (G * self.depth).sqrt()
        }

        fn swe(&self) -> SWEPhysics2D<Reflective2D> {
            self.swe_with(SWEFormulation2D::default())
        }

        fn swe_with(&self, formulation: SWEFormulation2D) -> SWEPhysics2D<Reflective2D> {
            PhysicsBuilder::swe_2d(
                self.mesh.clone(),
                self.ops.clone(),
                self.geom.clone(),
                ShallowWater2D::new(G),
                Reflective2D::default(),
            )
            .with_bathymetry(self.bathymetry.clone())
            .with_formulation(formulation)
            .build()
        }

        fn hydrostatic(&self) -> Physics {
            self.hydrostatic_forced(no_stress(), 1e-4)
        }

        fn hydrostatic_forced(&self, forcing: Forcing, viscosity: f64) -> Physics {
            hydrostatic(
                &self.mesh,
                &self.ops,
                &self.geom,
                &self.bathymetry,
                self.swe(),
                forcing,
                viscosity,
                0.0,
            )
        }

        /// Initial elevation at every node, `[k * n_nodes + i]`.
        fn eta0(&self) -> Vec<f64> {
            let mut eta = Vec::with_capacity(self.mesh.n_elements * self.ops.n_nodes);
            for k in 0..self.mesh.n_elements {
                for i in 0..self.ops.n_nodes {
                    let [x, _] = self.mesh.reference_to_physical(
                        ElementIndex::new(k),
                        self.ops.nodes_r[i],
                        self.ops.nodes_s[i],
                    );
                    eta.push(self.amplitude * (std::f64::consts::PI * x / self.length).cos());
                }
            }
            eta
        }

        fn state_3d(&self, physics: &Physics) -> Solution3D {
            let mut state = Solution3D::new(self.mesh.n_elements, self.ops.n_nodes, 3);
            state.eta.data = self.eta0();
            // Reference T and S, so rho = rho0 and the baroclinic PGF is zero. At
            // T = S = 0 the linear EOS gives 0.975 rho0, and the "baroclinic" PGF
            // returns 2.5 % of the surface gradient through the frozen G.
            let eos = LinearEOS::default();
            state.temp.fill(eos.t0);
            state.salt.fill(eos.s0);
            physics.update_density(&mut state);
            state
        }

        fn state_2d(&self) -> SWESolution2D {
            let mut q = SWESolution2D::new(self.mesh.n_elements, self.ops.n_nodes);
            for (h, eta) in q.data[SWE_VAR_H].iter_mut().zip(self.eta0()) {
                *h = self.depth + eta;
            }
            q
        }

        /// `∫ ½gη² + ½(hu² + hv²)/h dA`.
        fn energy(&self, eta: &[f64], hu: &[f64], hv: &[f64]) -> f64 {
            let mut density = DGSolution2D::new(self.mesh.n_elements, self.ops.n_nodes);
            for (idx, e) in density.data.iter_mut().enumerate() {
                let h = self.depth + eta[idx];
                *e = 0.5 * G * eta[idx] * eta[idx] + 0.5 * (hu[idx].powi(2) + hv[idx].powi(2)) / h;
            }
            density.integrate(&self.ops, &self.geom)
        }

        fn energy_3d(&self, s: &Solution3D) -> f64 {
            let h = |i: usize| self.depth + s.eta.data[i];
            let n = s.eta.data.len();
            let hu: Vec<f64> = (0..n).map(|i| h(i) * s.ubar.data[i]).collect();
            let hv: Vec<f64> = (0..n).map(|i| h(i) * s.vbar.data[i]).collect();
            self.energy(&s.eta.data, &hu, &hv)
        }

        fn energy_2d(&self, q: &SWESolution2D) -> f64 {
            let eta: Vec<f64> = q.data[SWE_VAR_H].iter().map(|h| h - self.depth).collect();
            self.energy(&eta, &q.data[SWE_VAR_HU], &q.data[SWE_VAR_HV])
        }
    }

    /// `G` from the momentum advection that `post_process` kept for it (the
    /// end state's layer transports, which `Ω` takes) is `G` from scratch,
    /// to the bit; and when the state changes in between, it is taken anew.
    #[test]
    fn slow_forcing_from_the_kept_advection_is_the_slow_forcing_from_scratch() {
        use crate::time::ModeSplitPhysics;
        let seiche = Seiche::new(4, 2, 250.0);
        let physics = seiche.hydrostatic();
        let mut state = seiche.state_3d(&physics);
        let nl = state.n_levels;
        for (idx, (u, v)) in state
            .u
            .chunks_exact_mut(nl)
            .zip(state.v.chunks_exact_mut(nl))
            .enumerate()
        {
            for l in 0..nl {
                u[l] = 0.05 * (l as f64 + 1.0) * (0.7 * idx as f64).sin();
                v[l] = 0.02 * (2.0 - l as f64) * (0.3 * idx as f64).cos();
            }
            state.ubar.data[idx] = u.iter().sum::<f64>() / nl as f64;
            state.vbar.data[idx] = v.iter().sum::<f64>() / nl as f64;
        }
        let forcing = |physics: &Physics, state: &Solution3D| {
            let mut rhs = Solution3D::new(state.n_elements, state.n_nodes, nl);
            physics.momentum_rhs_into(state, 0.0, &mut rhs);
            let mut g = SWESolution2D::new(state.n_elements, state.n_nodes);
            physics.slow_forcing_into(state, &rhs, 0.0, 1.0, &mut g);
            g.data
                .iter()
                .flatten()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        };
        physics.post_process(&mut state);
        let kept = forcing(&physics, &state);
        assert_eq!(kept, forcing(&seiche.hydrostatic(), &state));
        // One node's velocity changes after the advection was kept
        state.u[5 * nl + 1] += 0.01;
        let changed = forcing(&physics, &state);
        assert_ne!(changed, kept, "the change reaches G");
        assert_eq!(changed, forcing(&seiche.hydrostatic(), &state));
    }

    #[test]
    fn seiche_period_matches_analytic() {
        // Regression (TODO P0.6): a barotropic seiche in a closed basin must
        // oscillate at the analytic period T = 2L/√(gH). If the mode-split G-term
        // double-counted the barotropic pressure gradient (−g∇η present in both
        // the 2D ½gh² flux and the depth-averaged 3D PGF), the effective gravity
        // would roughly double and the period would collapse by ~1/√2 (or the run
        // would go unstable). With the baroclinic-only PGF the period is correct.
        let seiche = Seiche::new(10, 1, 100.0);
        let t_analytic = seiche.period();
        let physics = seiche.hydrostatic();
        let mut state = seiche.state_3d(&physics);
        // Node 0 of element 0 sits on the left wall (x = 0).
        let idx = 0;

        // The 3D dt estimate assumes a 2 m/s internal wave (TODO P4.5); dt_max
        // sets the step here.
        let mut sim = Simulation3D::new(physics, ModeSplitIntegrator::new())
            .with_cfl(10.0)
            .with_dt_max(4.0) // resolve the ~200 s period with many samples
            .with_max_steps(200);

        let mut samples: Vec<(f64, f64)> = Vec::new();
        // Run just over half a period so we capture the downward zero crossing (T/4).
        let result = sim.run_with_callback(&mut state, 0.0, 0.6 * t_analytic, |s, t| {
            samples.push((t, s.eta.data[idx]));
        });
        assert!(result.success, "seiche run failed: {:?}", result.error);

        // The left-wall elevation follows A cos(2π t / T); the first downward zero
        // crossing is at t = T/4. Find it and linearly interpolate the time.
        let t_cross = samples
            .windows(2)
            .find(|w| w[0].1 >= 0.0 && w[1].1 < 0.0)
            .map(|w| w[0].0 + (w[1].0 - w[0].0) * w[0].1 / (w[0].1 - w[1].1))
            .expect("no downward zero crossing observed within 0.6 T");
        let period_measured = 4.0 * t_cross;
        let rel_err = (period_measured - t_analytic).abs() / t_analytic;
        assert!(
            rel_err < 0.02,
            "seiche period {period_measured:.1}s vs analytic {t_analytic:.1}s (rel err {rel_err:.3}); \
             barotropic PGF double-counted?"
        );
    }

    /// TODO P4.1 gate: the mode splitter must not damp resolved barotropic
    /// motion. Before the one-pass rewrite, SSP-RK3 around a Forward Euler
    /// subcycle lost about 23 % of a seiche's amplitude per period.
    ///
    /// 10 periods at 50 baroclinic steps per period (n_bt = 23), against the
    /// pure 2D model on the same mesh, which isolates the damping of the
    /// splitting from the (identical) DG dissipation. The filter predicts
    /// ≈ 0.035 % of the amplitude per period here (see `BarotropicFilter`),
    /// and that is what is measured. Total volume is conserved to round-off
    /// (≈ 1e-12 relative).
    #[test]
    fn seiche_amplitude_is_kept_by_the_mode_split() {
        seiche_amplitude_is_kept_with(ModeSplitIntegrator::new(), 20, 5e-4);
    }

    /// The same with SSP-RK(4,3) substeps at twice SSP-RK3's barotropic
    /// CFL (as wet/dry runs take them, where the positivity bound doubles
    /// with the SSP coefficient): half the substeps (n_bt = 12).
    ///
    /// Measured 2026-10-15: 0.054 % per period. At SSP-RK3's CFL (n_bt =
    /// 23) SSP-RK(4,3) loses the same 0.035 % as SSP-RK3, so the rest is the
    /// filter's own damping with fewer substeps, not the scheme's.
    #[test]
    fn seiche_amplitude_is_kept_with_an_ssp_rk43_pass() {
        let integrator = ModeSplitIntegrator::new()
            .with_barotropic_scheme(SspScheme::Rk43)
            .with_barotropic_cfl(2.0 * ModeSplitIntegrator::DEFAULT_BAROTROPIC_CFL);
        seiche_amplitude_is_kept_with(integrator, 10, 7e-4);
    }

    /// The seiche with SSP-RK(4,3) 3D stages (the 3D step here is
    /// `dt_max`, the same as SSP-RK3's).
    #[test]
    fn seiche_amplitude_is_kept_with_ssp_rk43_stages() {
        let integrator = ModeSplitIntegrator::new().with_baroclinic_scheme(SspScheme::Rk43);
        seiche_amplitude_is_kept_with(integrator, 20, 5e-4);
    }

    /// The seiche of [`seiche_amplitude_is_kept_by_the_mode_split`] with
    /// `integrator`, at least `min_substeps` barotropic substeps per step,
    /// losing less than `max_loss` of its amplitude per period more than 2D.
    fn seiche_amplitude_is_kept_with(
        integrator: ModeSplitIntegrator,
        min_substeps: usize,
        max_loss: f64,
    ) {
        // A narrow basin: the cross-basin CFL makes the barotropic step small,
        // so a few elements give a realistic n_bt cheaply.
        let seiche = Seiche::new(10, 2, 10.0);
        let period = seiche.period();
        let periods = 10.0;
        let t_end = periods * period;
        let dt = period / 50.0;

        // Pure 2D reference
        let mut q = seiche.state_2d();
        let e0_2d = seiche.energy_2d(&q);
        let reference = Simulation::new(seiche.swe(), SSPRK3).with_cfl(0.5);
        let result = reference.run(&mut q, 0.0, t_end);
        assert!(result.success, "2D reference failed: {:?}", result.error);
        let decay_2d = (seiche.energy_2d(&q) / e0_2d).sqrt();

        // Mode split
        let physics = seiche.hydrostatic();
        let mut state = seiche.state_3d(&physics);
        let e0 = seiche.energy_3d(&state);
        let volume0 = state.eta.integrate(&seiche.ops, &seiche.geom);
        let mut sim = Simulation3D::new(physics, integrator)
            .with_cfl(10.0)
            .with_dt_max(dt);
        let result = sim.run(&mut state, 0.0, t_end);
        assert!(result.success, "mode-split run failed: {:?}", result.error);

        // Substeps of a full-length step (the last step of the run is shortened)
        let mut probe = state.clone();
        sim.run(&mut probe, t_end, t_end + dt);
        let n_bt = sim.integrator().last_substeps();
        assert!(
            n_bt >= min_substeps,
            "test regime: expected ≥ {min_substeps} substeps, got {n_bt}"
        );

        let decay_split = (seiche.energy_3d(&state) / e0).sqrt();
        let loss_per_period = 1.0 - (decay_split / decay_2d).powf(1.0 / periods);
        assert!(
            loss_per_period.abs() < max_loss,
            "mode split loses {:.4} % of the amplitude per period more than 2D \
             (2D keeps {decay_2d:.6}, split {decay_split:.6} after {periods} periods, n_bt = {n_bt})",
            100.0 * loss_per_period
        );

        let volume = state.eta.integrate(&seiche.ops, &seiche.geom);
        let area = seiche.length * seiche.width;
        assert!(
            (volume - volume0).abs() / (seiche.depth * area) < 1e-11,
            "volume drift {:.3e} m³",
            volume - volume0
        );
    }

    /// TODO P4.1 gate: without vertical shear or stratification the mode-split
    /// model is the 2D model. A nonlinear seiche (η/H = 0.05) must match the
    /// pure 2D run over two periods: G must not count the mean-flow advection
    /// a second time.
    #[test]
    fn unsheared_flow_matches_the_2d_model() {
        let mut seiche = Seiche::new(10, 2, 10.0);
        seiche.amplitude = 0.5;
        let period = seiche.period();
        let t_end = 2.0 * period;
        let dt = period / 50.0;

        let mut q = seiche.state_2d();
        let result = Simulation::new(seiche.swe(), SSPRK3)
            .with_cfl(0.5)
            .run(&mut q, 0.0, t_end);
        assert!(result.success, "2D reference failed: {:?}", result.error);

        let physics = seiche.hydrostatic();
        let mut state = seiche.state_3d(&physics);
        let mut sim = Simulation3D::new(physics, ModeSplitIntegrator::new())
            .with_cfl(10.0)
            .with_dt_max(dt);
        let result = sim.run(&mut state, 0.0, t_end);
        assert!(result.success, "mode-split run failed: {:?}", result.error);

        let max_diff = q.data[SWE_VAR_H]
            .iter()
            .zip(&state.eta.data)
            .map(|(h, eta)| (h - seiche.depth - eta).abs())
            .fold(0.0_f64, f64::max);
        // 1.8e-3 of the amplitude at 50 steps per period, falling with dt (the
        // filter acting on the harmonics of the steepening wave); PR 1's G,
        // which counted the mean-flow advection twice: 0.14.
        assert!(
            max_diff < 4e-3 * seiche.amplitude,
            "η differs from the 2D model by {max_diff:.3e} m ({:.2e} of the amplitude)",
            max_diff / seiche.amplitude
        );
    }

    use crate::solver::SubcellReconstruction;

    /// Power per unit density in the fully submerged, unstratified channel.
    /// At each subcell interface subtract the entropy-conserving flux on the
    /// two hydrostatically reconstructed depths. Its pressure exchanges
    /// g Δη {hu}·m between potential and kinetic energy. Its mass carries
    /// the average velocity. Only the two residuals change the total energy.
    /// DG inside every element leaves just the face and wall losses.
    fn shoal_power(
        mesh: &Mesh2D,
        ops: &DGOperators2D,
        geom: &GeometricFactors2D,
        bed: &Bathymetry2D,
        state: &Solution3D,
        acceleration: f64,
        scheme: SubcellReconstruction,
    ) -> [f64; 6] {
        use crate::solver::rhs::{
            SWE2DRhsConfig, SWESide2D, compute_rhs_swe_2d, hydrostatic_hll_with, subcells::*,
        };
        let eq = ShallowWater2D::new(G);
        let wall = Reflective2D::default();
        let h_min = eq.h_min.meters();
        let (nn, n1) = (ops.n_nodes, ops.n_1d);
        let (eta, u, v) = (&state.eta.data, &state.ubar.data, &state.vbar.data);
        let mut q = SWESolution2D::new(mesh.n_elements, nn);
        let mut forcing = 0.0;
        let mut energy = 0.0;
        for i in 0..eta.len() {
            let h = eta[i] - bed.data[i];
            let area = geom.node_mass(i / nn, i % nn);
            energy += 0.5 * area * (G * eta[i].powi(2) + h * (u[i].powi(2) + v[i].powi(2)));
            forcing += area * acceleration * h * u[i];
            q.data[0][i] = h;
            q.data[1][i] = h * u[i];
            q.data[2][i] = h * v[i];
        }
        let power = |depth| {
            let config = SWE2DRhsConfig::new(&eq, &wall)
                .with_formulation(SWEFormulation2D::WetDry)
                .with_bathymetry(bed)
                .with_subcell_depth(depth)
                .with_subcell_reconstruction(scheme);
            let r = compute_rhs_swe_2d(&q, mesh, ops, geom, &config, 0.0);
            (0..eta.len())
                .map(|i| {
                    geom.node_mass(i / nn, i % nn)
                        * ((G * eta[i] - 0.5 * (u[i] * u[i] + v[i] * v[i])) * r.data[0][i]
                            + u[i] * r.data[1][i]
                            + v[i] * r.data[2][i])
                })
                .sum::<f64>()
        };
        let faces = power(0.0);
        let mut depths = vec![[0.0; 2]; subcell_interfaces(n1)];
        let (mut exchange, mut mass, mut momentum) = (0.0, 0.0, 0.0);
        for k in 0..mesh.n_elements {
            if !on_subcells(q.data[0][k * nn..(k + 1) * nn].iter().copied(), 2.0) {
                continue;
            }
            interface_depths(mesh, ops, geom, k, eta, &bed.data, h_min, &mut depths);
            // The fixture is an affine rectangle.
            let (r, s) = geom.element_geometry(k).metric.contravariant();
            for (dir, m) in [r, s].into_iter().enumerate() {
                for (line, &w) in ops.weights_1d.iter().enumerate() {
                    if scheme == SubcellReconstruction::BedOnShallowLines
                        && (0..n1).all(|a| q.data[0][k * nn + line_node(n1, dir, line, a)] >= 2.0)
                    {
                        continue;
                    }
                    for a in 0..n1 - 1 {
                        let [ha, hb] = depths[subcell_slot(n1, dir, line, a)];
                        let [i, j] = [a, a + 1].map(|b| k * nn + line_node(n1, dir, line, b));
                        let side = |i: usize, h| SWESide2D {
                            h,
                            u: u[i],
                            v: v[i],
                            b: 0.0,
                        };
                        let (f, _) = hydrostatic_hll_with(
                            &side(i, ha),
                            &side(j, hb),
                            None,
                            true,
                            (0.0, 0.0),
                            m,
                            G,
                            h_min,
                        );
                        let central =
                            0.5 * ((ha * u[i] + hb * u[j]) * m.0 + (ha * v[i] + hb * v[j]) * m.1);
                        let p = 0.5 * G * ha * hb;
                        exchange += w * G * (hb - ha) * central;
                        mass += w * G * (hb - ha) * (f.h - central);
                        momentum += w
                            * ((u[j] - u[i]) * (f.hu - 0.5 * (u[i] + u[j]) * f.h - p * m.0)
                                + (v[j] - v[i]) * (f.hv - 0.5 * (v[i] + v[j]) * f.h - p * m.1));
                    }
                }
            }
        }
        let check = power(2.0) - faces - mass - momentum;
        assert!(check.abs() < 1e-6, "unaccounted power {check}");
        [energy, forcing, faces, exchange, mass, momentum]
    }

    /// The channel of [`shoal_tide`]: its mesh, operators, geometry and
    /// bed, and the 2D module with the tide's forcing.
    struct ShoalChannel {
        mesh: Arc<Mesh2D>,
        ops: Arc<DGOperators2D>,
        geom: Arc<GeometricFactors2D>,
        bed: Arc<Bathymetry2D>,
        swe: SWEPhysics2D<Reflective2D>,
        /// The western trace of x = 0, through the crest: its nodes, each
        /// with its weight of the face's GLL rule
        section: Vec<(usize, f64)>,
    }

    /// A reversing uniform pressure gradient in a periodic channel. On a
    /// flat bed it would drive 0.25 sin(ωt) m/s. A Gaussian shoal puts four
    /// of the twelve P2 elements on the 3D subcells.
    fn shoal_channel(crest_depth: f64, period: f64, refinement: usize) -> ShoalChannel {
        struct Tide(f64);
        impl SourceTerm2D for Tide {
            fn evaluate(&self, ctx: &SourceContext2D) -> SWEState2D {
                let acceleration = 0.25 * self.0 * (self.0 * ctx.time).cos();
                SWEState2D::new(0.0, ctx.state.h * acceleration, 0.0)
            }

            fn name(&self) -> &'static str {
                "tide"
            }
        }

        let dx = 750.0;
        let mesh = Arc::new(Mesh2D::channel_periodic_x(
            -3.0 * dx,
            3.0 * dx,
            -dx,
            dx,
            6 * refinement,
            2 * refinement,
        ));
        let ops = Arc::new(DGOperators2D::new(2));
        let geom = Arc::new(GeometricFactors2D::compute(&mesh, &ops));
        let bed = Arc::new(Bathymetry2D::from_function(&mesh, &ops, &geom, |x, y| {
            -40.0 + (40.0 - crest_depth) * (-(x * x + y * y) / (0.55 * dx).powi(2)).exp()
        }));
        let omega = std::f64::consts::TAU / period;
        let swe = PhysicsBuilder::swe_2d(
            mesh.clone(),
            ops.clone(),
            geom.clone(),
            ShallowWater2D::new(G),
            Reflective2D::default(),
        )
        .with_bathymetry(bed.clone())
        .with_formulation(SWEFormulation2D::WetDry)
        .with_wet_dry_correction(true)
        .with_source(Tide(omega))
        .build();
        let mut section = Vec::new();
        for k in 0..mesh.n_elements {
            let el = ElementIndex::new(k);
            if mesh.reference_to_physical(el, 1.0, 0.0)[0].abs() < 1e-8 {
                for (&w, &i) in ops.weights_1d.iter().zip(&ops.face_nodes[1]) {
                    section.push((k * ops.n_nodes + i, 0.5 * dx * w / refinement as f64));
                }
            }
        }
        assert_eq!(section.len(), 2 * ops.n_1d * refinement);
        ShoalChannel {
            mesh,
            ops,
            geom,
            bed,
            swe,
            section,
        }
    }

    /// [`shoal_channel`]'s tide. No stratification, drag or shear, so both
    /// models should carry the same tide. Sample ∫hu dy on the western
    /// (x < 0) trace of x = 0, through the crest, using the face GLL rule.
    /// None runs the 2D reference.
    fn shoal_tide(
        crest_depth: f64,
        period: f64,
        refinement: usize,
        scheme: Option<SubcellReconstruction>,
    ) -> [f64; 8] {
        let ShoalChannel {
            mesh,
            ops,
            geom,
            bed,
            swe,
            section,
        } = shoal_channel(crest_depth, period, refinement);
        let omega = std::f64::consts::TAU / period;
        let mut series = [0.0; 8];
        let interval = period / series.len() as f64;
        let Some(scheme) = scheme else {
            let sim = Simulation::new(swe, SSPRK3).with_cfl(0.5);
            let mut q = SWESolution2D::new(mesh.n_elements, ops.n_nodes);
            for (h, &b) in q.data[SWE_VAR_H].iter_mut().zip(&bed.data) {
                *h = (-b).max(0.0);
            }
            for (j, sample) in series.iter_mut().enumerate() {
                let t0 = j as f64 * interval;
                let result = sim.run(&mut q, t0, t0 + interval);
                assert!(result.success, "2D: {:?}", result.error);
                *sample = section
                    .iter()
                    .map(|&(i, w)| w * q.data[SWE_VAR_HU][i])
                    .sum();
            }
            return series;
        };
        let mut physics = hydrostatic(&mesh, &ops, &geom, &bed, swe, no_stress(), 0.0, 0.0)
            .with_min_column_depth(1.0)
            .with_shore_scheme(ShoreScheme::FirstOrder)
            .with_equal_heights(true);
        physics.swe_physics.subcell_reconstruction = scheme;
        let mut state = Solution3D::new(mesh.n_elements, ops.n_nodes, 3);
        for (eta, &b) in state.eta.data.iter_mut().zip(&bed.data) {
            *eta = b.max(0.0);
        }
        state.temp.fill(LinearEOS::default().t0);
        state.salt.fill(LinearEOS::default().s0);
        physics.update_density(&mut state);
        let mut sim = Simulation3D::new(physics, ModeSplitIntegrator::new()).with_dt_max(10.0);
        // Trapezoidal integral of the first quarter's semi-discrete
        // power, at the actual 3D step times. A repeated endpoint at a
        // sample time has zero weight.
        let audit = period > 3600.0 && crest_depth > 0.0;
        let mut work = [0.0; 6];
        let mut last = [0.0; 6];
        let mut previous = 0.0;
        for (j, sample) in series.iter_mut().enumerate() {
            let t0 = j as f64 * interval;
            let result = sim.run_with_callback(&mut state, t0, t0 + interval, |state, time| {
                if audit && j < 2 {
                    let p = shoal_power(
                        &mesh,
                        &ops,
                        &geom,
                        &bed,
                        state,
                        0.25 * omega * (omega * time).cos(),
                        scheme,
                    );
                    for i in 1..6 {
                        work[i] += 0.5 * (p[i] + last[i]) * (time - previous);
                    }
                    work[0] = p[0];
                    previous = time;
                    last = p;
                }
            });
            assert!(result.success, "3D: {:?}", result.error);
            *sample = section
                .iter()
                .map(|&(i, w)| w * (state.eta.data[i] - bed.data[i]) * state.ubar.data[i])
                .sum();
        }
        if audit {
            let [energy, input, faces, exchange, mass, momentum] = work;
            println!(
                "{scheme:?}, crest {crest_depth} m at ¼ cycle: E={energy:.1}, input={input:.1}, faces={faces:.1}, pressure exchange={exchange:.1}, mass jump={mass:.1}, momentum jump={momentum:.1}"
            );
            assert!((energy - input - faces - mass - momentum).abs() < 1e-4 * input);
        }
        series
    }

    fn shoal_error(model: [f64; 8], reference: [f64; 8]) -> (f64, f64) {
        let rms = |series: [f64; 8]| (series.iter().map(|q| q * q).sum::<f64>() / 8.0).sqrt();
        let ratio = rms(model) / rms(reference);
        let error = rms(std::array::from_fn(|i| model[i] - reference[i])) / rms(reference);
        println!(
            "reference {reference:.1?}, model {model:.1?} m³/s, RMS ratio {ratio:.4}, relative error {error:.4}"
        );
        (ratio, error)
    }

    /// What [`stratified_shoal_tide`] measures.
    #[derive(Clone, Copy, Debug)]
    struct StratifiedTide {
        /// ∫hu dy through the crest at the eighths of the period (m³/s)
        transport: [f64; 8],
        /// The furthest T went outside the start's range in a column that
        /// is not thin, over every step (°C)
        out_of_range: f64,
        /// The largest layer speed at the eighths (m/s)
        speed: f64,
        /// The smallest and the mean step taken (s)
        steps: (f64, f64),
    }

    /// [`shoal_tide`]'s 3D run under the summer pycnocline
    /// ([`summer_pycnocline`]: 4 °C and 1.5 psu across 15 m of depth, the
    /// channel 40 m deep), as the runs take a bed that is not smoothed: 20
    /// stretched levels, the pycnocline as the reference, the first-order
    /// shore flux with every piece at equal heights, the runs' tracer
    /// limiter and SSP-RK(4,3) stages, a thin depth of 1 m. With `lines`
    /// the shore flux is on the lines with a shallow node alone
    /// (`ShoreScheme::ShallowLines`). The four elements round the
    /// crest have one corner of `crest_depth` and their other nodes from 23
    /// to 40 m: σ-levels across the pycnocline inside one element (from 5 m
    /// on the mesh refined three times, `refinement`). The run stops after
    /// `eighths` of the period (8: the whole of it).
    fn stratified_shoal_tide(
        crest_depth: f64,
        period: f64,
        refinement: usize,
        lines: bool,
        eighths: usize,
    ) -> StratifiedTide {
        use crate::vertical::SongHaidvogelStretching;
        let ShoalChannel {
            mesh,
            ops,
            geom,
            bed,
            swe,
            section,
        } = shoal_channel(crest_depth, period, refinement);
        let sigma = SigmaGrid::new(20, SongHaidvogelStretching::new(5.0, 0.4, 10.0));
        let eos = LinearEOS::default();
        let reference = Arc::new(sampled_reference(&bed, |z| summer_pycnocline(&eos, z)));
        let physics: Physics = Hydrostatic3D::new(
            mesh.clone(),
            ops.clone(),
            geom.clone(),
            Arc::new(sigma.clone()),
            bed.clone(),
            Arc::new(CoriolisSource2D::f_plane(0.0)),
            eos,
            ConstantMixing::new(1e-3, 0.0),
            swe,
            no_stress(),
            G,
            RHO0,
        )
        .with_min_column_depth(1.0)
        .with_shore_scheme(if lines {
            ShoreScheme::ShallowLines
        } else {
            ShoreScheme::FirstOrder
        })
        .with_tracer_limiter(production_limiter(reference.clone()))
        .with_equal_heights(true)
        .with_reference_profile(reference.clone());
        assert_eq!(physics.shallow_lines(), lines);
        let (nn, nl) = (ops.n_nodes, sigma.n_levels());
        let mut state = Solution3D::new(mesh.n_elements, nn, nl);
        for idx in 0..mesh.n_elements * nn {
            let b = bed.data[idx];
            let eta = b.max(0.0);
            state.eta.data[idx] = eta;
            for (l, &s) in sigma.sigma_rho().iter().enumerate() {
                (state.temp[idx * nl + l], state.salt[idx * nl + l]) =
                    reference.at(eta + s * (eta - b));
            }
        }
        physics.update_density(&mut state);
        if lines {
            let (elements, on_pairs) = lines_on_pairs(&physics, &state);
            assert_eq!(
                (elements, on_pairs),
                (4, 16),
                "test regime: the lines of the elements round the crest that keep the flux \
                 differencing"
            );
        }
        let thin = physics.min_column_depth;
        let wet = |state: &Solution3D, idx: usize| state.eta.data[idx] - bed.data[idx] >= thin;
        let (mut coldest, mut warmest) = (f64::INFINITY, f64::NEG_INFINITY);
        for idx in (0..mesh.n_elements * nn).filter(|&idx| wet(&state, idx)) {
            for &t in &state.temp[idx * nl..(idx + 1) * nl] {
                (coldest, warmest) = (coldest.min(t), warmest.max(t));
            }
        }
        let integrator = ModeSplitIntegrator::new().with_baroclinic_scheme(SspScheme::Rk43);
        let mut sim = Simulation3D::new(physics, integrator).with_dt_max(10.0);
        let mut measured = StratifiedTide {
            transport: [0.0; 8],
            out_of_range: 0.0,
            speed: 0.0,
            steps: (f64::INFINITY, 0.0),
        };
        let interval = period / 8.0;
        let (mut n_steps, mut last) = (0_usize, 0.0);
        for j in 0..eighths {
            let t0 = j as f64 * interval;
            let result = sim.run_with_callback(&mut state, t0, t0 + interval, |state, time| {
                if time > last {
                    measured.steps.0 = measured.steps.0.min(time - last);
                    n_steps += 1;
                }
                last = time;
                for idx in (0..mesh.n_elements * nn).filter(|&idx| wet(state, idx)) {
                    for &t in &state.temp[idx * nl..(idx + 1) * nl] {
                        let beyond = (t - warmest).max(coldest - t);
                        measured.out_of_range = measured.out_of_range.max(beyond);
                    }
                }
            });
            assert!(result.success, "3D, lines {lines}: {:?}", result.error);
            measured.transport[j] = section
                .iter()
                .map(|&(i, w)| w * (state.eta.data[i] - bed.data[i]) * state.ubar.data[i])
                .sum();
            // (worst cell of the sample, the cells more than 0.01 °C out)
            let (mut worst, mut out) = ((0.0_f64, 0, 0), 0_usize);
            for idx in (0..mesh.n_elements * nn).filter(|&idx| wet(&state, idx)) {
                for p in idx * nl..(idx + 1) * nl {
                    let t = state.temp[p];
                    assert!(t.is_finite(), "T at {idx} after {:.0} s", t0 + interval);
                    let beyond = (t - warmest).max(coldest - t);
                    measured.speed = measured.speed.max(state.u[p].hypot(state.v[p]));
                    out += usize::from(beyond > 0.01);
                    if beyond > worst.0 {
                        worst = (beyond, idx, p - idx * nl);
                    }
                }
            }
            if env_or("DGRS_WHERE", 0.0) != 0.0 {
                let (beyond, idx, l) = worst;
                let (k, i) = (idx / nn, idx % nn);
                let [x, y] = mesh.reference_to_physical(
                    ElementIndex::new(k),
                    ops.nodes_r[i],
                    ops.nodes_s[i],
                );
                let depths: Vec<f64> = (k * nn..(k + 1) * nn)
                    .map(|n| state.eta.data[n] - bed.data[n])
                    .collect();
                println!(
                    "    {:.3} of the period: {out} cells more than 0.01 °C out; the worst by \
                     {beyond:.3} °C: T {:.3} (start {coldest:.3} to {warmest:.3}; its start \
                     {:.3}) at element {k} node {i} level {l} of {nl}, ({x:.0}, {y:.0}) m, \
                     {:.2} m deep; its element's depths {depths:.1?}",
                    (j + 1) as f64 / 8.0,
                    state.temp[idx * nl + l],
                    reference
                        .at(state.eta.data[idx] + sigma.sigma_rho()[l] * depths[i])
                        .0,
                    depths[i],
                );
            }
        }
        measured.steps.1 = eighths as f64 * interval / n_steps as f64;
        println!(
            "stratified, crest {crest_depth} m, refined {refinement}, lines {lines}: T outside \
             its range by {:.2e} °C, largest layer speed {:.3} m/s, steps of {:.2} s at least \
             and {:.2} s in the mean; transport {:.1?} m³/s",
            measured.out_of_range,
            measured.speed,
            measured.steps.0,
            measured.steps.1,
            measured.transport
        );
        measured
    }

    /// At 1.5 m the crest is between the thin depth and twice it, at
    /// 0.5 m it is thin. With full HLL momentum damping the 1.5 m case
    /// carried 71% of the 2D RMS and missed the signed series by 68%.
    #[test]
    fn tidal_transport_across_a_shoal() {
        for depth in [0.5, 1.5] {
            let reference = shoal_tide(depth, 3600.0, 1, None);
            for scheme in [
                SubcellReconstruction::Bed,
                SubcellReconstruction::BedOnShallowLines,
            ] {
                let (ratio, error) =
                    shoal_error(shoal_tide(depth, 3600.0, 1, Some(scheme)), reference);
                assert!(
                    (ratio - 1.0).abs() < 0.05,
                    "crest {depth} m: RMS ratio {ratio}"
                );
                let limit = if scheme == SubcellReconstruction::BedOnShallowLines {
                    0.03
                } else {
                    0.25
                };
                assert!(
                    error < limit,
                    "{scheme:?}, crest {depth} m: relative error {error}"
                );
            }
        }
    }

    /// The same over the tide's own 12.42 h, where the shoal itself is what
    /// the mesh does not resolve: against the 2D model on the mesh refined
    /// three times, the lines with a shallow node alone are no further off
    /// than the 2D model on their own mesh, and nearer than the whole
    /// elements on the subcells.
    #[test]
    #[ignore = "P1.3 diagnostic: slow tide and an exposed crest"]
    fn probe_shoal_transport() {
        use SubcellReconstruction::{Bed, BedOnShallowLines};
        let period = 44712.0;
        for depth in [-1.0, 0.5, 1.5] {
            let fine = shoal_tide(depth, period, 3, None);
            let error = |scheme| shoal_error(shoal_tide(depth, period, 1, scheme), fine).1;
            let [mesh, whole, lines] = [None, Some(Bed), Some(BedOnShallowLines)].map(error);
            println!(
                "crest {depth} m: 2D on the same mesh {mesh:.3}, 3D with the whole elements on \
                 the subcells {whole:.3}, with the lines {lines:.3}"
            );
            assert!(lines < mesh + 0.03, "crest {depth} m");
            assert!(lines < whole, "crest {depth} m");
        }
    }

    /// The tide past a crest a metre above the water: its four elements
    /// have a dry corner, and every line of theirs was on the subcells (the
    /// 2D model's too until 2026-12-23: 45 % off the answer of the mesh
    /// refined three times over the hour, and a fifth of the 12.42 h tide).
    /// With the lines with a shallow node alone, the four lines of each
    /// element that do not pass through the corner keep the flux
    /// differencing beside it. Measured against the refined 2D model over
    /// the hour: 22 % off in 3D with the whole elements on the subcells
    /// (75 % until the pairs of nodes chose the damping, 2026-12-27: the
    /// dry corner had put the surface waves' on every interface), 1.8 %
    /// with the lines, and 2.1 % in 2D.
    #[test]
    fn tidal_transport_past_an_exposed_crest() {
        use SubcellReconstruction::{Bed, BedOnShallowLines};
        let fine = shoal_tide(-1.0, 3600.0, 3, None);
        let (_, same_mesh) = shoal_error(shoal_tide(-1.0, 3600.0, 1, None), fine);
        let (_, whole) = shoal_error(shoal_tide(-1.0, 3600.0, 1, Some(Bed)), fine);
        let (ratio, lines) =
            shoal_error(shoal_tide(-1.0, 3600.0, 1, Some(BedOnShallowLines)), fine);
        assert!(
            whole > 0.1,
            "test regime: the subcells no longer choke the tide past the crest ({whole})"
        );
        assert!(same_mesh < 0.05, "2D: relative error {same_mesh}");
        assert!(
            lines < 0.05 && (ratio - 1.0).abs() < 0.05,
            "relative error {lines}, RMS ratio {ratio}"
        );
    }

    /// The stratified tide across a shoal ([`stratified_shoal_tide`]: a
    /// summer pycnocline, the scheme at equal heights, a crest between the
    /// thin depth and twice it) carries what the 2D model carries on the
    /// same mesh over the hour, with the lines with a shallow node alone
    /// (`ShoreScheme::ShallowLines`): the force's adjoint of the
    /// pairs' water through the cuts, and the step's bound with their
    /// couplings, in a run. Measured: 1.9 % off (20 % with the whole
    /// elements on the subcells, `probe_stratified_shoal`); T leaves its
    /// start's range by 7e-4 °C at any step.
    #[test]
    fn a_stratified_tide_across_a_shoal_keeps_its_transport_on_the_shallow_lines() {
        let reference = shoal_tide(1.5, 3600.0, 1, None);
        let lines = stratified_shoal_tide(1.5, 3600.0, 1, true, 8);
        let (ratio, error) = shoal_error(lines.transport, reference);
        assert!(
            error < 0.04 && (ratio - 1.0).abs() < 0.04,
            "relative error {error}, RMS ratio {ratio}"
        );
        assert!(
            lines.out_of_range < 2e-3,
            "T left its range by {:.2e} °C",
            lines.out_of_range
        );
        assert!(lines.steps.0 > 5.0, "steps of {:.2} s", lines.steps.0);
    }

    /// The 12.42 h tide's first flood over the same shoal keeps T in its
    /// start's range. The lines that keep the flux differencing move most of
    /// their water between the 38.6 m column and the crest, 1.5 m deep, along
    /// the shore routes: out of interior cells, in hops into other levels.
    /// With the centred value on those hops (until 2026-12-24) the cells
    /// near the 38.6 m column's bed fell 0.100 °C below the coldest water of
    /// the start, and by 0.021 °C with the hops of the whole elements' pairs
    /// still centred (until 2026-12-25);
    /// [`crate::solver::rhs::transport_3d::hop_value`] limits them all now,
    /// and 0.002 °C is left at any step.
    #[test]
    fn the_first_flood_over_a_shoal_keeps_the_stratifications_range() {
        let flood = stratified_shoal_tide(1.5, 44_712.0, 1, true, 2);
        assert!(
            flood.transport[1] > 10_000.0,
            "test regime: {:.0} m³/s at the flood's peak",
            flood.transport[1]
        );
        assert!(
            flood.out_of_range < 5e-3,
            "T left its range by {:.2e} °C",
            flood.out_of_range
        );
    }

    /// Probe (P1.3): [`stratified_shoal_tide`] over `DGRS_PERIOD` (3600 s)
    /// with the whole shore elements on the subcells and with the lines
    /// with a shallow node alone, against the 2D model on the same mesh and
    /// on one refined three times, and against the unstratified 3D run.
    /// `DGRS_REFINE` (1) refines the 3D runs' mesh, `DGRS_CREST` takes one
    /// crest depth (else 0.5 and 1.5 m; −1: a metre above the water),
    /// `DGRS_WHERE=1` prints where T is furthest outside its start's range
    /// at each eighth of the period.
    #[test]
    #[ignore = "P1.3 probe: the stratified tide across a shoal"]
    fn probe_stratified_shoal() {
        let period = env_or("DGRS_PERIOD", 3600.0);
        let refinement = env_or("DGRS_REFINE", 1.0) as usize;
        let crest = env_or("DGRS_CREST", f64::NAN);
        let depths = if crest.is_nan() {
            vec![0.5, 1.5]
        } else {
            vec![crest]
        };
        for depth in depths {
            let coarse = shoal_tide(depth, period, 1, None);
            let fine = shoal_tide(depth, period, 3, None);
            for lines in [false, true] {
                let scheme = if lines {
                    SubcellReconstruction::BedOnShallowLines
                } else {
                    SubcellReconstruction::Bed
                };
                let mixed = shoal_tide(depth, period, refinement, Some(scheme));
                let tide = stratified_shoal_tide(depth, period, refinement, lines, 8);
                println!("crest {depth} m, lines {lines}, stratified against the same mesh's 2D:");
                shoal_error(tide.transport, coarse);
                println!("  ... against the refined 2D:");
                shoal_error(tide.transport, fine);
                println!("  ... against the unstratified 3D run:");
                shoal_error(tide.transport, mixed);
            }
        }
    }

    /// TODO P4.1 gate: the wind stress reaches the depth mean. In a closed
    /// basin the steady surface slope is `∂η/∂x = τ/(ρ₀ g D)`. Starting from
    /// rest, the basin seiches about the setup, so η is averaged over whole
    /// seiche periods (every basin mode's period divides the fundamental one).
    /// Before, the 3D stress never reached the barotropic mode: no setup.
    #[test]
    fn wind_setup_balances_the_surface_stress() {
        let mut seiche = Seiche::new(10, 2, 10.0);
        seiche.amplitude = 0.0;
        let period = seiche.period();
        let tau = 0.02;
        let forcing = Forcing {
            surface_stress: [tau, 0.0],
            ..no_stress()
        };
        // Viscous enough that the wind-driven shear, and with it the momentum
        // dispersion −∇·⟨u′u′⟩ at the end walls, stays small
        let physics = seiche.hydrostatic_forced(forcing, 0.05);
        let mut state = seiche.state_3d(&physics);

        let dt = period / 50.0;
        let (t_avg0, t_avg1) = (2.0 * period, 6.0 * period);
        let mut eta_sum = vec![0.0; state.eta.data.len()];
        let mut weight = 0.0;
        let mut sim = Simulation3D::new(physics, ModeSplitIntegrator::new())
            .with_cfl(10.0)
            .with_dt_max(dt);
        let result = sim.run_with_callback(&mut state, 0.0, t_avg1, |s, t| {
            if t > t_avg0 + 0.5 * dt {
                for (sum, eta) in eta_sum.iter_mut().zip(&s.eta.data) {
                    *sum += eta;
                }
                weight += 1.0;
            }
        });
        assert!(result.success, "wind run failed: {:?}", result.error);

        // Least-squares slope of the mean η against x
        let xs: Vec<f64> = (0..seiche.mesh.n_elements)
            .flat_map(|k| {
                let mesh = &seiche.mesh;
                let ops = &seiche.ops;
                (0..ops.n_nodes).map(move |i| {
                    mesh.reference_to_physical(ElementIndex::new(k), ops.nodes_r[i], ops.nodes_s[i])
                        [0]
                })
            })
            .collect();
        let n = xs.len() as f64;
        let x_mean = xs.iter().sum::<f64>() / n;
        let eta_mean: Vec<f64> = eta_sum.iter().map(|e| e / weight).collect();
        let e_mean = eta_mean.iter().sum::<f64>() / n;
        let slope = xs
            .iter()
            .zip(&eta_mean)
            .map(|(x, e)| (x - x_mean) * (e - e_mean))
            .sum::<f64>()
            / xs.iter().map(|x| (x - x_mean).powi(2)).sum::<f64>();

        let expected = tau / (RHO0 * G * seiche.depth);
        // Measured 1.0001 × the expected slope; 0 without the stress in G
        assert!(
            (slope - expected).abs() < 5e-3 * expected,
            "wind setup slope {slope:.4e} vs τ/(ρ₀gD) = {expected:.4e}"
        );
    }

    /// TODO P4.1 gate: wind over a rotating, horizontally uniform ocean. The
    /// depth-integrated transport obeys `dU/dt = fV + τ/ρ₀`, `dV/dt = −fU`:
    /// from rest `U = (τ/ρ₀f) sin ft`, `V = −(τ/ρ₀f)(1 − cos ft)`, whose
    /// average is the Ekman transport `τ/(ρ₀f)` to the right of the wind. The
    /// 2D module carries the Coriolis force of the mean flow and G the stress;
    /// before, the stress never reached the depth mean.
    #[test]
    fn wind_drives_the_ekman_inertial_transport() {
        let (f, tau, depth) = (1.2e-4, 0.1, 50.0);
        let mesh = Arc::new(
            Mesh2DBuilder::new(0.0, 40e3, 0.0, 40e3)
                .with_resolution(4, 4)
                .fully_periodic()
                .build(),
        );
        let ops = Arc::new(DGOperators2D::new(1));
        let geom = Arc::new(GeometricFactors2D::compute(&mesh, &ops));
        let bathymetry = Arc::new(Bathymetry2D::constant(mesh.n_elements, ops.n_nodes, -depth));
        let swe = PhysicsBuilder::swe_2d(
            mesh.clone(),
            ops.clone(),
            geom.clone(),
            ShallowWater2D::new(G),
            Reflective2D::default(),
        )
        .with_bathymetry(bathymetry.clone())
        .with_source(CoriolisSource2D::f_plane(f))
        .build();
        let forcing = Forcing {
            surface_stress: [tau, 0.0],
            ..no_stress()
        };
        let physics = hydrostatic(&mesh, &ops, &geom, &bathymetry, swe, forcing, 0.01, f);
        let mut state = Solution3D::new(mesh.n_elements, ops.n_nodes, 3);
        physics.update_density(&mut state);

        let inertial = 2.0 * std::f64::consts::PI / f;
        let scale = tau / (RHO0 * f);
        let mut max_err: f64 = 0.0;
        let mut sim = Simulation3D::new(physics, ModeSplitIntegrator::new().with_min_substeps(20))
            .with_cfl(10.0)
            .with_dt_max(600.0);
        let result = sim.run_with_callback(&mut state, 0.0, 1.5 * inertial, |s, t| {
            let (u, v) = ((f * t).sin(), -(1.0 - (f * t).cos()));
            for idx in 0..s.eta.data.len() {
                let d = depth + s.eta.data[idx];
                max_err = max_err
                    .max((d * s.ubar.data[idx] / scale - u).abs())
                    .max((d * s.vbar.data[idx] / scale - v).abs());
            }
        });
        assert!(result.success, "Ekman run failed: {:?}", result.error);
        // Measured 3.9e-4; 2.0 without the stress in G
        assert!(
            max_err < 1e-3,
            "transport off the inertial-Ekman solution by {max_err:.2e} of τ/(ρ₀f)"
        );
    }

    /// TODO P4.1 gate (PR 3): the barotropic transport of each step (DU_avg2)
    /// is exactly the transport that moved the free surface,
    /// `η̄ − ηⁿ = −Δt ∇·DU_avg2` at every node, for the wet/dry and the
    /// entropy-stable form (nonlinear seiche, walls), with SSP-RK3 and
    /// SSP-RK(4,3) substeps (whose stage weights DU_avg2 takes).
    #[test]
    fn barotropic_transport_moves_the_free_surface() {
        let cases = [SWEFormulation2D::WetDry, SWEFormulation2D::EntropyStable]
            .into_iter()
            .flat_map(|f| [SspScheme::Rk3, SspScheme::Rk43].map(|s| (f, s)));
        for (formulation, scheme) in cases {
            let mut seiche = Seiche::new(10, 2, 10.0);
            seiche.amplitude = 0.5;
            let physics = hydrostatic(
                &seiche.mesh,
                &seiche.ops,
                &seiche.geom,
                &seiche.bathymetry,
                seiche.swe_with(formulation),
                no_stress(),
                1e-4,
                0.0,
            );
            let mut state = seiche.state_3d(&physics);
            let mut integrator = ModeSplitIntegrator::new().with_barotropic_scheme(scheme);
            let dt = seiche.period() / 50.0;
            let mut div = DGSolution2D::new(seiche.mesh.n_elements, seiche.ops.n_nodes);

            for n in 0..10 {
                let eta0 = state.eta.data.clone();
                integrator.step(&mut state, &physics, dt, n as f64 * dt);
                let transport = integrator.barotropic_transport().expect("after a step");
                transport.divergence_into(
                    &seiche.ops,
                    &seiche.geom,
                    physics.metric_form(),
                    &mut div,
                );

                let (mut change, mut residual) = (0.0_f64, 0.0_f64);
                for ((eta, eta0), d) in state.eta.data.iter().zip(&eta0).zip(&div.data) {
                    change = change.max((eta - eta0).abs());
                    residual = residual.max((eta - eta0 + dt * d).abs());
                }
                assert!(
                    residual < 1e-11 * change,
                    "{formulation:?}, {scheme:?}, step {n}: η̄ − ηⁿ + Δt∇·DU_avg2 = \
                     {residual:.2e} (η change {change:.2e})"
                );
            }
        }
    }

    /// The barotropic pass on local time steps
    /// (`ModeSplitIntegrator::with_barotropic_levels`) at one level (a uniform
    /// mesh: every element has the same step) is the global pass bit for
    /// bit, with both substep schemes.
    #[test]
    fn one_barotropic_level_is_the_global_pass_bit_for_bit() {
        for scheme in [SspScheme::Rk3, SspScheme::Rk43] {
            let mut seiche = Seiche::new(10, 2, 10.0);
            seiche.amplitude = 0.5;
            let physics = seiche.hydrostatic();
            let dt = seiche.period() / 50.0;
            let run = |integrator: &mut ModeSplitIntegrator| {
                let mut state = seiche.state_3d(&physics);
                for n in 0..5 {
                    integrator.step(&mut state, &physics, dt, n as f64 * dt);
                }
                state
            };
            let mut global = ModeSplitIntegrator::new().with_barotropic_scheme(scheme);
            let mut local = ModeSplitIntegrator::new()
                .with_barotropic_scheme(scheme)
                .with_barotropic_levels(3);
            let (a, b) = (run(&mut global), run(&mut local));
            let stats = local
                .barotropic_multirate_stats()
                .expect("local time steps");
            assert_eq!(stats.finest_level, 0, "{scheme:?}: test regime");
            let bits = |x: &[f64]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            for (name, x, y) in [
                ("eta", &a.eta.data, &b.eta.data),
                ("ubar", &a.ubar.data, &b.ubar.data),
                ("u", &a.u, &b.u),
                ("temp", &a.temp, &b.temp),
            ] {
                assert_eq!(bits(x), bits(y), "{scheme:?}: {name}");
            }
        }
    }

    /// On a mesh graded 16:1 the barotropic pass takes local time steps on
    /// several levels, and its DU_avg2 is still exactly the transport that
    /// moved the free surface (`η̄ − ηⁿ = −Δt ∇·DU_avg2` at every node), the
    /// volume is conserved, and the seiche is the global pass's to the
    /// accuracy of the filter on the coarse substeps and of the multirate
    /// scheme.
    #[test]
    fn barotropic_transport_moves_the_free_surface_on_local_time_steps() {
        let cases = [SWEFormulation2D::WetDry, SWEFormulation2D::EntropyStable]
            .into_iter()
            .flat_map(|f| [SspScheme::Rk3, SspScheme::Rk43].map(|s| (f, s)));
        for (formulation, scheme) in cases {
            // Wide enough that the elements' lengths set their steps
            let mut seiche = Seiche::new(16, 2, 200.0);
            seiche.amplitude = 0.5;
            // Element lengths from 1 to 16 (geometric)
            let (n, length) = (16, seiche.length);
            let ratio = 16.0_f64.powf(1.0 / (n - 1) as f64);
            let mut mesh = (*seiche.mesh).clone();
            for v in &mut mesh.vertices {
                let i = v[0] / length * n as f64;
                v[0] = length * (ratio.powf(i) - 1.0) / (ratio.powi(n) - 1.0);
            }
            seiche.mesh = Arc::new(mesh);
            seiche.geom = Arc::new(GeometricFactors2D::compute(&seiche.mesh, &seiche.ops));
            let physics = hydrostatic(
                &seiche.mesh,
                &seiche.ops,
                &seiche.geom,
                &seiche.bathymetry,
                seiche.swe_with(formulation),
                no_stress(),
                1e-4,
                0.0,
            );
            let dt = seiche.period() / 20.0;
            let mut div = DGSolution2D::new(seiche.mesh.n_elements, seiche.ops.n_nodes);
            let volume = |eta: &[f64]| {
                let mut field = DGSolution2D::new(seiche.mesh.n_elements, seiche.ops.n_nodes);
                field.data.copy_from_slice(eta);
                field.integrate(&seiche.ops, &seiche.geom)
            };
            let mut global = ModeSplitIntegrator::new().with_barotropic_scheme(scheme);
            let mut local = ModeSplitIntegrator::new()
                .with_barotropic_scheme(scheme)
                .with_barotropic_levels(4);
            let mut reference = seiche.state_3d(&physics);
            let mut state = seiche.state_3d(&physics);
            let volume0 = volume(&state.eta.data);
            // The round-off scale of the volume (∫η is near zero)
            let scale = volume(&state.eta.data.iter().map(|e| e.abs()).collect::<Vec<_>>());
            for n in 0..10 {
                let eta0 = state.eta.data.clone();
                local.step(&mut state, &physics, dt, n as f64 * dt);
                global.step(&mut reference, &physics, dt, n as f64 * dt);
                let transport = local.barotropic_transport().expect("after a step");
                transport.divergence_into(
                    &seiche.ops,
                    &seiche.geom,
                    physics.metric_form(),
                    &mut div,
                );
                let (mut change, mut residual) = (0.0_f64, 0.0_f64);
                for ((eta, eta0), d) in state.eta.data.iter().zip(&eta0).zip(&div.data) {
                    change = change.max((eta - eta0).abs());
                    residual = residual.max((eta - eta0 + dt * d).abs());
                }
                let case = format!("{formulation:?}, {scheme:?}, step {n}");
                assert!(
                    residual < 1e-11 * change,
                    "{case}: η̄ − ηⁿ + Δt∇·DU_avg2 = {residual:.2e} (η change {change:.2e})"
                );
                let lost = (volume(&state.eta.data) - volume0).abs() / scale;
                assert!(lost < 1e-12, "{case}: volume changed by {lost:.2e}");
                // Both sides of every interior face moved the same water
                // (the 3D layer fluxes take it from both)
                let nfn = seiche.ops.n_face_nodes;
                let at = |k: usize, f: usize, i: usize| transport.face[(k * 4 + f) * nfn + i];
                let (mut mismatch, mut largest) = (0.0_f64, 0.0_f64);
                for k in 0..seiche.mesh.n_elements {
                    for f in 0..4 {
                        let Some(nb) = seiche.mesh.neighbor(ElementIndex::new(k), f) else {
                            continue;
                        };
                        for i in 0..nfn {
                            let (a, b) = (at(k, f, i), at(nb.element, nb.face, nfn - 1 - i));
                            mismatch = mismatch.max((a + b).abs());
                            largest = largest.max(a.abs());
                        }
                    }
                }
                assert!(
                    mismatch < 1e-12 * largest,
                    "{case}: face fluxes differ across a face by {mismatch:.2e} ({largest:.2e})"
                );
            }
            let stats = local
                .barotropic_multirate_stats()
                .expect("local time steps");
            assert!(stats.finest_level >= 2, "{scheme:?}: {stats:?}");
            assert!(stats.speedup() > 1.5, "{scheme:?}: {stats:?}");
            let largest = |x: &[f64]| x.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            let difference: Vec<f64> = state
                .eta
                .data
                .iter()
                .zip(&reference.eta.data)
                .map(|(a, b)| a - b)
                .collect();
            let relative = largest(&difference) / largest(&reference.eta.data);
            // 2.0e-3 after half a period (the global pass with twice its
            // substeps moves 3.5e-5). About half is the filter on 6 coarse
            // substeps against 47 (amplitude lost per step at ωΔt = 0.31:
            // 1.4e-4 against 3.2e-5; for a tide ω²-times smaller), the rest
            // the multirate scheme's error across levels (`time::multirate`)
            assert!(
                relative < 3e-3,
                "{formulation:?}, {scheme:?}: η off the global pass by {relative:.2e}"
            );
        }
    }

    /// A closed channel over a bed rising from 12 m to 4 m, a 0.5 m seiche
    /// (so the layers thin and thicken by up to an eighth), sheared columns,
    /// and the T/S-dependent linear EOS.
    struct SlopingTide {
        mesh: Arc<Mesh2D>,
        ops: Arc<DGOperators2D>,
        geom: Arc<GeometricFactors2D>,
        bathymetry: Arc<Bathymetry2D>,
        sigma: SigmaGrid,
        length: f64,
        /// The coordinate the tide runs along (0: x, 1: y).
        axis: usize,
    }

    impl SlopingTide {
        fn new() -> Self {
            let length = 1000.0;
            let mesh = Arc::new(Mesh2D::uniform_rectangle(0.0, length, 0.0, 100.0, 8, 2));
            let ops = Arc::new(DGOperators2D::new(2));
            let geom = Arc::new(GeometricFactors2D::compute(&mesh, &ops));
            let bathymetry = Arc::new(Bathymetry2D::from_function(&mesh, &ops, &geom, |x, y| {
                -12.0 + 8.0 * x / length + 0.5 * (std::f64::consts::PI * y / 100.0).cos()
            }));
            Self {
                mesh,
                ops,
                geom,
                bathymetry,
                sigma: SigmaGrid::new(3, UniformStretching),
                length,
                axis: 0,
            }
        }

        /// A 200 m × 1 km channel, periodic in x, with the tide across it
        /// (along y) over a bed sloping in y alone: every field is uniform in
        /// x.
        fn across_channel() -> Self {
            let length = 1000.0;
            let mesh = Arc::new(Mesh2D::channel_periodic_x(0.0, 200.0, 0.0, length, 2, 8));
            let ops = Arc::new(DGOperators2D::new(2));
            let geom = Arc::new(GeometricFactors2D::compute(&mesh, &ops));
            let bathymetry = Arc::new(Bathymetry2D::from_function(&mesh, &ops, &geom, |_, y| {
                -12.0 + 8.0 * y / length
            }));
            Self {
                mesh,
                ops,
                geom,
                bathymetry,
                sigma: SigmaGrid::new(3, UniformStretching),
                length,
                axis: 1,
            }
        }

        fn physics(&self) -> Physics {
            self.physics_with(ConstantMixing::new(1e-3, 1e-4))
        }

        fn physics_with(&self, mixing: ConstantMixing) -> Physics {
            let swe = PhysicsBuilder::swe_2d(
                self.mesh.clone(),
                self.ops.clone(),
                self.geom.clone(),
                ShallowWater2D::new(G),
                Reflective2D::default(),
            )
            .with_bathymetry(self.bathymetry.clone())
            .with_formulation(SWEFormulation2D::EntropyStable)
            .build();
            Hydrostatic3D::new(
                self.mesh.clone(),
                self.ops.clone(),
                self.geom.clone(),
                Arc::new(self.sigma.clone()),
                self.bathymetry.clone(),
                Arc::new(CoriolisSource2D::f_plane(0.0)),
                LinearEOS::default(),
                mixing,
                swe,
                no_stress(),
                G,
                RHO0,
            )
        }

        /// `η = 0.5 cos(πx/L)` (x along the tide), zero-mean shear
        /// `u = 0.1(σ + ½)` in x, and the tracers from `tracer(x, σ)`.
        fn state(&self, physics: &Physics, tracer: impl Fn(f64, f64) -> (f64, f64)) -> Solution3D {
            let (nn, nl) = (self.ops.n_nodes, self.sigma.n_levels());
            let mut state = Solution3D::new(self.mesh.n_elements, nn, nl);
            for k in 0..self.mesh.n_elements {
                for i in 0..nn {
                    let x = self.mesh.reference_to_physical(
                        ElementIndex::new(k),
                        self.ops.nodes_r[i],
                        self.ops.nodes_s[i],
                    )[self.axis];
                    let idx = k * nn + i;
                    state.eta.data[idx] = 0.5 * (std::f64::consts::PI * x / self.length).cos();
                    for (l, &s) in self.sigma.sigma_rho().iter().enumerate() {
                        state.u[idx * nl + l] = 0.1 * (s + 0.5);
                        (state.temp[idx * nl + l], state.salt[idx * nl + l]) = tracer(x, s);
                    }
                }
            }
            physics.update_density(&mut state);
            state
        }

        /// `∫ Σ_l H_z C dA` of a tracer.
        fn inventory(&self, state: &Solution3D, tracer: &[f64]) -> f64 {
            let (nn, nl) = (self.ops.n_nodes, self.sigma.n_levels());
            let mut column = DGSolution2D::new(self.mesh.n_elements, nn);
            for (idx, c) in column.data.iter_mut().enumerate() {
                let depth = state.eta.data[idx] - self.bathymetry.data[idx];
                *c = (0..nl)
                    .map(|l| depth * self.sigma.d_sigma()[l] * tracer[idx * nl + l])
                    .sum();
            }
            column.integrate(&self.ops, &self.geom)
        }

        /// `∫ (η − B) dA`.
        fn volume(&self, state: &Solution3D) -> f64 {
            let nl = self.sigma.n_levels();
            self.inventory(state, &vec![1.0; state.n_elements * state.n_nodes * nl])
        }

        /// [`Self::physics`] with `rivers`.
        fn physics_with_rivers(&self, rivers: Vec<River>) -> Physics {
            let sources =
                RiverSources::new(rivers, &self.mesh, &self.geom, &self.bathymetry, 0.0, &[])
                    .unwrap();
            self.physics().with_rivers(sources)
        }

        /// Seconds per step of [`Self::run`].
        fn dt(&self) -> f64 {
            2.0 * self.length / (G * 8.0).sqrt() / 40.0
        }

        /// One seiche period at 40 steps per period, calling `check` after
        /// every step.
        fn run(
            &self,
            physics: &Physics,
            state: &mut Solution3D,
            check: impl FnMut(&Solution3D, &Physics),
        ) {
            self.run_with(SspScheme::Rk3, 40, physics, state, check);
        }

        /// One seiche period in `steps` steps of 3D stages of `scheme`,
        /// calling `check` after every step.
        fn run_with(
            &self,
            scheme: SspScheme,
            steps: usize,
            physics: &Physics,
            state: &mut Solution3D,
            mut check: impl FnMut(&Solution3D, &Physics),
        ) {
            let period = 2.0 * self.length / (G * 8.0).sqrt();
            let dt = period / steps as f64;
            let mut integrator = ModeSplitIntegrator::new().with_baroclinic_scheme(scheme);
            for n in 0..steps {
                physics.update_density(state);
                integrator.step(state, physics, dt, n as f64 * dt);
                physics.post_process(state);
                assert!(
                    max_or_nan(state.u.iter().chain(&state.temp).copied()).is_finite(),
                    "step {n}: the run blew up"
                );
                check(state, physics);
            }
        }
    }

    /// TODO P4.2/P4.6 gate: uniform T and S stay uniform under a large tide
    /// over a sloping bed. Before, the tracers were stepped as
    /// concentrations with an inventory tendency, and Ω closed at the surface
    /// with the 3D velocities' own ∂η/∂t instead of the barotropic pass's: a
    /// 1 m tide over 20 m pumped salinity by about ±1.7 psu, and through a
    /// T/S-dependent EOS fed a spurious baroclinic pressure gradient into G.
    #[test]
    fn uniform_tracers_stay_uniform_under_a_tide_over_a_sloping_bed() {
        let case = SlopingTide::new();
        let physics = case.physics();
        let eos = LinearEOS::default();
        let mut state = case.state(&physics, |_, _| (eos.t0 + 2.3, eos.s0 - 0.9));
        let (mut drift, mut residual, mut omega_scale) = (0.0_f64, 0.0_f64, 0.0_f64);
        case.run(&physics, &mut state, |s, p| {
            for t in &s.temp {
                drift = drift.max((t - (eos.t0 + 2.3)).abs());
            }
            for salt in &s.salt {
                drift = drift.max((salt - (eos.s0 - 0.9)).abs());
            }
            residual = residual.max(p.last_surface_residual());
            omega_scale = omega_scale.max(s.w.iter().fold(0.0, |m, w| m.max(w.abs())));
        });
        // Measured 9.3e-13 after one period; before, 12.8 (psu and °C)
        assert!(
            drift < 1e-11 * eos.s0,
            "uniform tracers drifted by {drift:.3e} under the tide"
        );
        // Measured 3.0e-15 against Ω of 6.8e-3 m/s
        // The barotropic pass's nodal identity closes Ω at the surface
        assert!(omega_scale > 1e-5, "test regime: Ω {omega_scale:.2e}");
        assert!(
            residual < 1e-10 * omega_scale,
            "Ω surface residual {residual:.2e} (Ω scale {omega_scale:.2e})"
        );
    }

    /// TODO P1.3 gate: with the layers on a bed of their own the depth-mean
    /// flow is still the model's on its own bed, where neither shear nor
    /// stratification hands it anything
    /// ([`crate::time::mode_split`], "Two beds"). The 0.5 m seiche, its
    /// layers over the slope from 12 to 4 m and its depth mean over one 0.5
    /// to 2 times as deep from node to node, in water off the reference
    /// density (so a pressure gradient `−g(ρ − ρ₀)/ρ₀ ∇η` that reaches the
    /// pass through `G`): on one level with bottom drag, on three without, and
    /// on one level among nets that lift in the flow's current and end above
    /// both beds.
    /// The level and the transport are those of the model with everything on
    /// the flow's bed to round-off; with everything on the layers' bed they
    /// are not.
    ///
    /// Measured (2026-12-25): 4.1e-14 and 6.1e-14 of the largest, against
    /// 0.18 and 0.72 on the layers' bed; with the exchange or the pass's
    /// drag unscaled ([`crate::time::TwoBeds`]) 0.05–0.07 and 0.10–0.11.
    /// Among the nets (2026-12-27) 3.4e-14 and 1.0e-13, and 0.022 and 0.036
    /// with the nets tilted by the layers' speed.
    #[test]
    fn a_flow_over_its_own_bed_is_the_model_on_that_bed() {
        let eos = LinearEOS::default();
        for (levels, drag, nets) in [(1, Some(0.02), false), (3, None, false), (1, None, true)] {
            let model = |bed: Option<Arc<Bathymetry2D>>| {
                let mut case = SlopingTide::new();
                case.sigma = SigmaGrid::new(levels, UniformStretching);
                case.bathymetry = bed.unwrap_or(case.bathymetry);
                let physics = case.physics();
                let physics = match drag {
                    Some(cd) => physics.with_bottom_drag(BottomDrag3D::quadratic(cd)),
                    None => physics,
                };
                let physics = if nets {
                    // (whichever of the two beds: a cage is of the mesh alone)
                    let whole = [[-1.0, -1.0], [1001.0, -1.0], [1001.0, 101.0], [-1.0, 101.0]];
                    let net = NetCage {
                        give: 10.0,
                        ..NetCage::new(Footprint::Polygon(whole.to_vec()), 1.0, 0.05)
                    };
                    let cages = CageDrag2D::new(&physics.mesh, &physics.ops, &[net]);
                    physics.with_cage_drag(cages)
                } else {
                    physics
                };
                (case, physics)
            };
            // The level and the transport after the period
            let run = |case: &SlopingTide, physics: &Physics| {
                let mut state = case.state(physics, |_, _| (eos.t0 + 9.0, eos.s0 - 9.0));
                state.u.fill(0.0);
                case.run(physics, &mut state, |_, _| {});
                let depth = state.eta.data.iter().zip(&physics.bathymetry.data);
                let transport = depth.zip(&state.ubar.data).map(|((e, b), u)| (e - b) * u);
                (state.eta.data.clone(), transport.collect::<Vec<f64>>())
            };
            let (case, layers) = model(None);
            let (_, mut two) = model(None);
            let (least, most) = roughen_flow_bed(&mut two, 0.7, None);
            assert!(least < 0.55 && most > 1.9, "test regime: {least} to {most}");
            let (rough_case, flow) = model(two.swe_physics.bathymetry.clone());

            let expected = run(&rough_case, &flow);
            let off = |(eta, transport): &(Vec<f64>, Vec<f64>)| {
                [(eta, &expected.0), (transport, &expected.1)].map(|(a, b)| {
                    let difference = max_or_nan(a.iter().zip(b).map(|(x, y)| (x - y).abs()));
                    difference / max_or_nan(b.iter().map(|x| x.abs()))
                })
            };
            let [d_eta, d_transport] = off(&run(&case, &two));
            let [c_eta, c_transport] = off(&run(&case, &layers));
            println!(
                "{levels} levels, nets {nets}: η off by {d_eta:.1e}, transport by {d_transport:.1e}; \
                 on the layers' bed {c_eta:.2}, {c_transport:.2}"
            );
            assert!(
                d_eta < 1e-10 && d_transport < 1e-10,
                "{levels} levels, nets {nets}: η off by {d_eta:.2e}, transport by {d_transport:.2e}"
            );
            assert!(c_eta > 0.05 && c_transport > 0.05, "the beds are alike");
        }
    }

    /// TODO P1.3 gate: layers and depth mean over two beds carry the same
    /// water. The stratified beach (−4 to +2 m, wind) with bottom drag, its
    /// depth mean over a bed 0.4 to 2.7 times as deep from node to node below
    /// the shores that the two share ([`Bathymetry2D::share_shores`], 1 m
    /// deep), on global and on local time steps: uniform tracers stay uniform
    /// and stratified ones keep their inventories, as over one bed, and no
    /// depth is clipped. Measured (2026-12-25): constant to 6.0e-13, the
    /// inventories to 1.6e-14.
    #[test]
    fn beach_tracers_are_constant_and_conserved_over_two_beds() {
        let beach = || {
            let (physics, state, _) = beach_3d(0.3);
            let mut physics = physics.with_bottom_drag(BottomDrag3D::log_layer(0.005));
            let (least, most) = roughen_flow_bed(&mut physics, 1.0, Some(1.0));
            assert!(least < 0.5 && most > 2.0, "test regime: {least} to {most}");
            (physics, state)
        };
        type Check<'a> = &'a mut dyn FnMut(&Solution3D);
        let global = |physics: &Physics, state: &mut Solution3D, check: Check| {
            run_beach(physics, state, 200, check);
        };
        let local = |physics: &Physics, state: &mut Solution3D, check: Check| {
            run_beach_local(physics, state, &beach_levels(physics), 100, check);
        };
        type Run<'a> = &'a dyn Fn(&Physics, &mut Solution3D, Check);
        for (steps, run) in [("global", &global as Run), ("local", &local as Run)] {
            let (physics, mut state) = beach();
            state.temp.fill(12.3);
            state.salt.fill(33.1);
            let (mut drift, mut moved) = (0.0_f64, 0.0_f64);
            run(&physics, &mut state, &mut |s| {
                let off = |field: &[f64], c: f64| max_or_nan(field.iter().map(|x| (x - c).abs()));
                drift = max_or_nan([drift, off(&s.temp, 12.3), off(&s.salt, 33.1)]);
                moved = max_or_nan(s.ubar.data.iter().map(|u| u.abs()).chain([moved]));
            });
            assert!(moved > 0.05, "test regime: ū {moved:.3} m/s");
            assert_eq!(physics.swe_physics.negative_depth_clips(), 0, "{steps}");

            let (physics, mut state) = beach();
            let inventories = |s: &Solution3D| {
                let one = vec![1.0; s.temp.len()];
                [&one, &s.temp, &s.salt].map(|field| beach_inventory(&physics, s, field))
            };
            let start = inventories(&state);
            let mut lost = 0.0_f64;
            run(&physics, &mut state, &mut |s| {
                let now = inventories(s);
                let off = now.iter().zip(&start).map(|(a, b)| (a / b - 1.0).abs());
                lost = max_or_nan(off.chain([lost]));
            });
            println!("{steps} steps: constant to {drift:.1e}, inventories to {lost:.1e}");
            assert!(
                drift < 5e-8,
                "{steps}: uniform tracers drifted by {drift:.2e}"
            );
            assert!(lost < 5e-11, "{steps}: inventories drifted by {lost:.2e}");
        }
    }

    /// TODO P4.2/P4.6 gate: the tracer inventories `∫ Σ H_z C dA` are
    /// conserved to round-off in a closed basin, with horizontal and vertical
    /// gradients, the tide, the sheared flow, the baroclinic flow they drive
    /// and implicit vertical diffusion.
    #[test]
    fn tracer_inventories_are_conserved_under_a_tide() {
        let case = SlopingTide::new();
        let physics = case.physics();
        let mut state = case.state(&physics, |x, s| {
            (
                10.0 + 3.0 * x / case.length - 2.0 * s,
                33.0 + x / case.length + s,
            )
        });
        let t0 = case.inventory(&state, &state.temp);
        let s0 = case.inventory(&state, &state.salt);
        let mut max_err = 0.0_f64;
        case.run(&physics, &mut state, |s, _| {
            max_err = max_err
                .max((case.inventory(s, &s.temp) - t0).abs() / t0)
                .max((case.inventory(s, &s.salt) - s0).abs() / s0);
        });
        // Measured 3.1e-15; before, 1.1e-2 within one period
        assert!(
            max_err < 1e-12,
            "tracer inventory drifted by {max_err:.3e} (relative)"
        );
    }

    /// TODO P1.3 gate: what a curved reference profile keeps
    /// (`Hydrostatic3D::with_reference_profile`), under the 0.5 m seiche
    /// over the bed rising from 12 to 4 m with sheared columns, a
    /// thermocline at 5 m (6 °C across ≈ 3 m) and a linear salinity, on 3, 6
    /// and 12 levels:
    ///
    /// - uniform tracers stay uniform, whatever the reference (they hold no
    ///   share of its stratification);
    /// - the water's volume is conserved to round-off;
    /// - the tracers at rest in the reference keep their inventories to
    ///   round-off: the reference's advection by the pressure gradient's
    ///   adjoint is not in flux form, but what it makes in an element is
    ///   taken back within the element. (Without that the basin's mean
    ///   temperature changed by 4.5e-3, 9.3e-4 and 2.6e-4 °C over the period,
    ///   the trapezoid rule's error of the thermocline's gradient.)
    #[test]
    fn a_curved_reference_keeps_constancy_and_the_tracers_inventories() {
        let eos = LinearEOS::default();
        let profile = |z: f64| (eos.t0 + 3.0 * ((z + 5.0) / 1.5).tanh(), eos.s0 + 0.05 * z);
        let reference = Arc::new(TracerReferenceProfile::from_smooth_fn(
            -14.0, 2.0, 1601, profile,
        ));
        for levels in [3, 6, 12] {
            let mut case = SlopingTide::new();
            case.sigma = SigmaGrid::new(levels, UniformStretching);
            let physics = case.physics().with_reference_profile(reference.clone());

            // Uniform tracers under the curved reference
            let mut state = case.state(&physics, |_, _| (eos.t0 + 2.3, eos.s0 - 0.9));
            let mut drift = 0.0_f64;
            case.run(&physics, &mut state, |s, _| {
                for (t, salt) in s.temp.iter().zip(&s.salt) {
                    drift = drift
                        .max((t - (eos.t0 + 2.3)).abs())
                        .max((salt - (eos.s0 - 0.9)).abs());
                }
            });
            assert!(
                drift < 1e-11 * eos.s0,
                "{levels} levels: uniform tracers drifted by {drift:.3e}"
            );

            // At rest in the reference, but for the seiche and the shear
            let mut state = case.state(&physics, |_, _| (0.0, 0.0));
            let (nn, nl) = (case.ops.n_nodes, levels);
            for idx in 0..case.mesh.n_elements * nn {
                let eta = state.eta.data[idx];
                let depth = eta - case.bathymetry.data[idx];
                for (l, &sigma) in case.sigma.sigma_rho().iter().enumerate() {
                    (state.temp[idx * nl + l], state.salt[idx * nl + l]) =
                        reference.at(eta + sigma * depth);
                }
            }
            physics.update_density(&mut state);
            let volume = case.volume(&state);
            let (t0, s0) = (
                case.inventory(&state, &state.temp),
                case.inventory(&state, &state.salt),
            );
            let (mut volume_error, mut salt_error, mut temp_error) = (0.0_f64, 0.0_f64, 0.0_f64);
            let mut moved = 0.0_f64;
            let rest = state.temp.clone();
            case.run(&physics, &mut state, |s, _| {
                volume_error = volume_error.max((case.volume(s) - volume).abs() / volume);
                salt_error = salt_error.max((case.inventory(s, &s.salt) - s0).abs() / s0);
                temp_error = temp_error.max((case.inventory(s, &s.temp) - t0).abs() / t0);
                for (t, r) in s.temp.iter().zip(&rest) {
                    moved = moved.max((t - r).abs());
                }
            });
            println!(
                "{levels} levels: volume {volume_error:.1e}, S inventory {salt_error:.1e}, \
                 T inventory {temp_error:.1e} (T moved by up to {moved:.2} °C at a node)"
            );
            assert!(moved > 0.3, "test regime: T moved by {moved:.2e} °C");
            assert!(
                volume_error < 1e-13,
                "{levels} levels: volume {volume_error:.2e}"
            );
            // Measured ≤ 2.1e-14
            assert!(
                salt_error < 1e-12 && temp_error < 1e-12,
                "{levels} levels: the inventories drifted by {temp_error:.2e} (T) and \
                 {salt_error:.2e} (S)"
            );
        }
    }

    /// TODO P4.5 gate: the 3D stages on SSP-RK(4,3)
    /// (`ModeSplitIntegrator::with_baroclinic_scheme`), at half SSP-RK3's
    /// steps per period (twice the step, as `cfl_3d` doubles with it): uniform
    /// T and S stay uniform under the tide over the sloping bed, stratified
    /// ones keep their inventories, Ω closes at the surface, and the depth
    /// mean of `u` is the barotropic `ū` after every step.
    #[test]
    fn ssp_rk43_stages_keep_constancy_and_conservation_under_a_tide() {
        let case = SlopingTide::new();
        let eos = LinearEOS::default();
        let physics = case.physics();
        let mut state = case.state(&physics, |_, _| (eos.t0 + 2.3, eos.s0 - 0.9));
        let (mut drift, mut residual, mut mean) = (0.0_f64, 0.0_f64, 0.0_f64);
        case.run_with(SspScheme::Rk43, 20, &physics, &mut state, |s, p| {
            drift = max_or_nan(
                s.temp
                    .iter()
                    .map(|t| (t - (eos.t0 + 2.3)).abs())
                    .chain(s.salt.iter().map(|x| (x - (eos.s0 - 0.9)).abs()))
                    .chain([drift]),
            );
            residual = residual.max(p.last_surface_residual());
            let nl = s.n_levels;
            for idx in 0..s.eta.data.len() {
                let column = &s.u[idx * nl..(idx + 1) * nl];
                mean = mean.max((case.sigma.depth_average(column) - s.ubar.data[idx]).abs());
            }
        });
        // The bound of the SSP-RK3 gate (measured 9.3e-13 there)
        assert!(
            drift < 1e-11 * eos.s0,
            "uniform tracers drifted by {drift:.3e} under the tide"
        );
        assert!(residual < 1e-12, "Ω surface residual {residual:.2e}");
        assert!(mean < 1e-12, "the depth mean of u left ū by {mean:.2e}");

        let physics = case.physics();
        let mut state = case.state(&physics, |x, s| {
            (
                10.0 + 3.0 * x / case.length - 2.0 * s,
                33.0 + x / case.length + s,
            )
        });
        let (t0, s0) = (
            case.inventory(&state, &state.temp),
            case.inventory(&state, &state.salt),
        );
        let mut max_err = 0.0_f64;
        case.run_with(SspScheme::Rk43, 20, &physics, &mut state, |s, _| {
            max_err = max_or_nan([
                max_err,
                (case.inventory(s, &s.temp) - t0).abs() / t0,
                (case.inventory(s, &s.salt) - s0).abs() / s0,
            ]);
        });
        assert!(
            max_err < 1e-12,
            "tracer inventory drifted by {max_err:.3e} (relative)"
        );
    }

    /// TODO P4.5 gate: [`layer_momentum_anomalies_are_conserved_across_a_tide`]
    /// with SSP-RK(4,3) 3D stages at twice the step.
    #[test]
    fn ssp_rk43_stages_conserve_the_layer_momentum_anomalies() {
        let case = SlopingTide::across_channel();
        let physics = case.physics_with(ConstantMixing::new(0.0, 0.0));
        let eos = LinearEOS::default();
        let mut state = case.state(&physics, |_, _| (eos.t0, eos.s0));
        let (nn, nl) = (case.ops.n_nodes, case.sigma.n_levels());
        let anomalies = |s: &Solution3D| -> Vec<f64> {
            let mut column = DGSolution2D::new(case.mesh.n_elements, nn);
            (0..nl)
                .map(|l| {
                    let ds = case.sigma.d_sigma()[l];
                    for (idx, c) in column.data.iter_mut().enumerate() {
                        let depth = s.eta.data[idx] - case.bathymetry.data[idx];
                        *c = depth * ds * (s.u[idx * nl + l] - s.ubar.data[idx]);
                    }
                    column.integrate(&case.ops, &case.geom)
                })
                .collect()
        };
        let initial = anomalies(&state);
        let scale = 8.0 / nl as f64 * 0.1 * 200.0 * case.length;
        let mut max_err = 0.0_f64;
        case.run_with(SspScheme::Rk43, 20, &physics, &mut state, |s, _| {
            for (a, b) in anomalies(s).iter().zip(&initial) {
                max_err = max_err.max((a - b).abs() / scale);
            }
        });
        assert!(
            max_err < 1e-12,
            "layer momentum anomaly drifted by {max_err:.3e} of the layer transport"
        );
    }

    /// The vertical advection all but entirely implicit (explicit outflow
    /// Courant number below 1e-3): the gates of the implicit relaxation run
    /// it on every column with vertical flow.
    fn all_implicit() -> ImplicitVerticalAdvection {
        ImplicitVerticalAdvection::new(0.0, 1e-3)
    }

    /// TODO P1.3 gate: with the vertical advection implicit
    /// (`Hydrostatic3D::with_implicit_vertical_advection`), uniform T and S
    /// stay uniform under the tide over a sloping bed, and stratified
    /// tracers keep their inventories: every stage's thickness carries the
    /// implicit flux's divergence, which the relaxation hands back.
    #[test]
    fn implicit_vertical_advection_keeps_constancy_and_conservation() {
        let case = SlopingTide::new();
        let eos = LinearEOS::default();
        let physics = case
            .physics()
            .with_implicit_vertical_advection(all_implicit());
        let mut state = case.state(&physics, |_, _| (eos.t0 + 2.3, eos.s0 - 0.9));
        let mut drift = 0.0_f64;
        case.run(&physics, &mut state, |s, _| {
            drift = max_or_nan(
                s.temp
                    .iter()
                    .map(|t| (t - (eos.t0 + 2.3)).abs())
                    .chain(s.salt.iter().map(|x| (x - (eos.s0 - 0.9)).abs()))
                    .chain([drift]),
            );
        });
        let stats = physics.take_implicit_advection_stats();
        let columns = case.mesh.n_elements * case.ops.n_nodes;
        assert!(
            stats.columns > columns / 2,
            "test regime: {} of {columns} columns implicit",
            stats.columns
        );
        // Measured 8.5e-13 (9.3e-13 explicit)
        assert!(
            drift < 1e-11 * eos.s0,
            "uniform tracers drifted by {drift:.3e} under the tide"
        );

        let physics = case
            .physics()
            .with_implicit_vertical_advection(all_implicit());
        let mut state = case.state(&physics, |x, s| {
            (
                10.0 + 3.0 * x / case.length - 2.0 * s,
                33.0 + x / case.length + s,
            )
        });
        let (t0, s0) = (
            case.inventory(&state, &state.temp),
            case.inventory(&state, &state.salt),
        );
        let mut max_err = 0.0_f64;
        case.run(&physics, &mut state, |s, _| {
            max_err = max_or_nan([
                max_err,
                (case.inventory(s, &s.temp) - t0).abs() / t0,
                (case.inventory(s, &s.salt) - s0).abs() / s0,
            ]);
        });
        // Measured 3.1e-15
        assert!(
            max_err < 1e-12,
            "tracer inventory drifted by {max_err:.3e} (relative)"
        );
    }

    /// A periodic channel along x, 2 km × 200 m, with a Gaussian ridge
    /// (bed −10 m, 2 m over the crest), a transport of 3 m²/s across it with
    /// 1 m/s of shear from the bed to the surface (sheared layer transports
    /// over a slope cross the σ-surfaces), linearly stratified (0.3 °C/m),
    /// on `levels` uniform σ-levels.
    fn ridge_flow(
        levels: usize,
        implicit: Option<ImplicitVerticalAdvection>,
    ) -> (Physics, Solution3D) {
        let q = 3.0;
        let length = 2000.0;
        let mesh = Arc::new(Mesh2D::channel_periodic_x(0.0, length, 0.0, 200.0, 10, 1));
        let ops = Arc::new(DGOperators2D::new(2));
        let geom = Arc::new(GeometricFactors2D::compute(&mesh, &ops));
        let bathymetry = Arc::new(Bathymetry2D::from_function(&mesh, &ops, &geom, |x, _| {
            -10.0 + 8.0 * (-((x - 0.5 * length) / 200.0).powi(2)).exp()
        }));
        let swe = PhysicsBuilder::swe_2d(
            mesh.clone(),
            ops.clone(),
            geom.clone(),
            ShallowWater2D::new(G),
            Reflective2D::default(),
        )
        .with_bathymetry(bathymetry.clone())
        .with_formulation(SWEFormulation2D::EntropyStable)
        .build();
        let sigma = SigmaGrid::new(levels, UniformStretching);
        let mut physics = Hydrostatic3D::new(
            mesh.clone(),
            ops.clone(),
            geom.clone(),
            Arc::new(sigma.clone()),
            bathymetry.clone(),
            Arc::new(CoriolisSource2D::f_plane(0.0)),
            LinearEOS::default(),
            ConstantMixing::new(1e-4, 1e-5),
            swe,
            no_stress(),
            G,
            RHO0,
        );
        if let Some(split) = implicit {
            physics = physics.with_implicit_vertical_advection(split);
        }
        let (nn, nl) = (ops.n_nodes, levels);
        let mut state = Solution3D::new(mesh.n_elements, nn, nl);
        let eos = LinearEOS::default();
        for idx in 0..mesh.n_elements * nn {
            let depth = -bathymetry.data[idx];
            state.ubar.data[idx] = q / depth;
            for (l, &s) in sigma.sigma_rho().iter().enumerate() {
                state.u[idx * nl + l] = q / depth + 1.0 * (s + 0.5);
                state.temp[idx * nl + l] = eos.t0 - 0.3 * s * depth;
                state.salt[idx * nl + l] = eos.s0;
            }
        }
        physics.update_density(&mut state);
        (physics, state)
    }

    /// TODO P1.3 gate: sheared flow over a ridge at a step where the
    /// explicit vertical advection's Courant number reaches 3.5: it blows up
    /// within 20 steps (the explicit schemes hold to ≈ 1–1.7), while with the
    /// implicit part the run stays stable for the hour, keeps the temperature
    /// within the explicit run's range at a quarter of the step, and keeps
    /// its inventory.
    #[test]
    fn implicit_vertical_advection_holds_beyond_the_explicit_courant_limit() {
        // One hour
        let run = |implicit: Option<ImplicitVerticalAdvection>, dt: f64| {
            let steps = (3600.0 / dt) as usize;
            let (physics, mut state) = ridge_flow(40, implicit);
            let t0 = ridge_inventory(&physics, &state);
            let (lo, hi) = (
                state.temp.iter().copied().fold(f64::MAX, f64::min),
                state.temp.iter().copied().fold(f64::MIN, f64::max),
            );
            let mut integrator = ModeSplitIntegrator::new();
            let (mut courant, mut overshoot) = (0.0_f64, 0.0_f64);
            for n in 0..steps {
                physics.update_density(&mut state);
                integrator.step(&mut state, &physics, dt, n as f64 * dt);
                physics.post_process(&mut state);
                let largest = max_or_nan(state.u.iter().chain(&state.temp).map(|x| x.abs()));
                if !largest.is_finite() || largest > 1e3 {
                    return Err(n);
                }
                courant = courant.max(physics.take_implicit_advection_stats().largest_courant);
                for &t in &state.temp {
                    overshoot = overshoot.max(lo - t).max(t - hi);
                }
            }
            let drift = (ridge_inventory(&physics, &state) - t0).abs() / t0;
            Ok((courant, overshoot, drift))
        };
        let explicit = run(None, 32.0);
        assert!(
            matches!(explicit, Err(n) if n < 40),
            "test regime: the explicit run should blow up ({explicit:?})"
        );
        let (courant, overshoot, drift) = run(Some(ImplicitVerticalAdvection::default()), 32.0)
            .expect("the implicit run blew up");
        assert!(courant > 3.0, "test regime: Courant number {courant:.2}");
        // The explicit schemes over- and undershoot at a stable step too:
        // measured 1.9e-2 °C at 32 s with the implicit part, 0.11 °C
        // explicit at 8 s (Courant number 0.9)
        let (_, explicit_overshoot, _) = run(None, 8.0).expect("the explicit run at 8 s blew up");
        assert!(
            overshoot <= explicit_overshoot,
            "temperature left its range by {overshoot:.3e} (explicit at 8 s: {explicit_overshoot:.3e})"
        );
        // Measured 5.7e-15, at a Courant number of 3.7
        assert!(
            drift < 1e-12,
            "temperature inventory drifted by {drift:.3e}"
        );
    }

    /// `∫ Σ_l H_z T dA` on [`ridge_flow`]'s channel.
    fn ridge_inventory(physics: &Physics, state: &Solution3D) -> f64 {
        let nl = state.n_levels;
        let mut column = DGSolution2D::new(state.n_elements, state.n_nodes);
        for (idx, c) in column.data.iter_mut().enumerate() {
            let depth = state.eta.data[idx] - physics.bathymetry.data[idx];
            *c = (0..nl)
                .map(|l| depth * physics.sigma.d_sigma()[l] * state.temp[idx * nl + l])
                .sum();
        }
        column.integrate(&physics.ops, &physics.geom)
    }

    /// Below the split's lower Courant number the run is the explicit one,
    /// bit for bit (the tide's vertical Courant number here is ≈ 0.03).
    #[test]
    fn slow_vertical_flow_stays_explicit_bit_for_bit() {
        let case = SlopingTide::new();
        let explicit = case.physics();
        let implicit = case
            .physics()
            .with_implicit_vertical_advection(ImplicitVerticalAdvection::default());
        let tracers = |x: f64, s: f64| (10.0 + 3.0 * x / case.length - 2.0 * s, 33.0 + s);
        let mut a = case.state(&explicit, tracers);
        let mut b = case.state(&implicit, tracers);
        case.run(&explicit, &mut a, |_, _| {});
        case.run(&implicit, &mut b, |_, _| {});
        let stats = implicit.take_implicit_advection_stats();
        assert_eq!(
            stats.columns, 0,
            "largest Courant {}",
            stats.largest_courant
        );
        assert!(
            stats.largest_courant > 1e-3,
            "test regime: no vertical flow"
        );
        for (x, y) in [
            (&a.u, &b.u),
            (&a.v, &b.v),
            (&a.temp, &b.temp),
            (&a.salt, &b.salt),
        ] {
            assert!(x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits()));
        }
        assert_eq!(a.eta.data, b.eta.data);
    }

    /// `∫ Σ_j H_w φ_j dA` of a field `field` at the w-points, over the
    /// w-cells (dry columns hold none).
    fn w_inventory(physics: &Physics, state: &Solution3D, field: &[f64]) -> f64 {
        let nw = state.n_levels + 1;
        let mut d_sigma_w = vec![0.0; nw];
        w_cell_thicknesses(physics.sigma.d_sigma(), &mut d_sigma_w);
        let mut column = DGSolution2D::new(state.n_elements, state.n_nodes);
        for (idx, c) in column.data.iter_mut().enumerate() {
            let depth = state.eta.data[idx] - physics.bathymetry.data[idx];
            *c = (0..nw)
                .map(|j| depth * d_sigma_w[j] * field[idx * nw + j])
                .sum();
        }
        column.integrate(&physics.ops, &physics.geom)
    }

    /// `f(x, j)` at every w-point `j` of every column, with `x` the node's
    /// coordinate along `axis`.
    fn w_point_field(
        physics: &Physics,
        n_levels: usize,
        axis: usize,
        f: impl Fn(f64, usize) -> f64,
    ) -> Vec<f64> {
        let nn = physics.ops.n_nodes;
        let mut field = Vec::with_capacity(physics.mesh.n_elements * nn * (n_levels + 1));
        for k in 0..physics.mesh.n_elements {
            for i in 0..nn {
                let x = physics.mesh.reference_to_physical(
                    ElementIndex::new(k),
                    physics.ops.nodes_r[i],
                    physics.ops.nodes_s[i],
                )[axis];
                field.extend((0..=n_levels).map(|j| f(x, j)));
            }
        }
        field
    }

    /// TODO P4.4 gate: the turbulence at the w-points is advected with the
    /// water of the layers (over the w-cells, `apply_w_point_transport_3d`):
    /// under the tide over the sloping bed a uniform `k` stays uniform, with
    /// and without a river, and a varying `ψ` keeps its inventory while it
    /// moves. The constant mixing leaves the turbulence fields alone, so they
    /// are passive here.
    ///
    /// The bed and surface w-points hold a closure's boundary values, which
    /// are not their half-layers' means: here 50 times the interior's `k`.
    /// They must not leak into the interior (regression: they were advected
    /// through the end layers' centres, and the surface's wall length cut
    /// the top viscosity to the background where Ω pointed down).
    #[test]
    fn turbulence_is_advected_with_constancy_and_conservation() {
        let case = SlopingTide::new();
        let eos = LinearEOS::default();
        let (k0, nl) = (3.1e-4, case.sigma.n_levels());
        let rivers = [None].into_iter().chain(river_profiles().map(Some));
        for profile in rivers {
            let with_river = profile.is_some();
            let physics = match profile {
                Some(profile) => case.physics_with_rivers(vec![river(eos.t0, eos.s0, profile)]),
                None => case.physics(),
            };
            let mut state = case.state(&physics, |_, _| (eos.t0, eos.s0));
            state.tke = w_point_field(&physics, nl, case.axis, |_, j| {
                if j == 0 || j == nl { 50.0 * k0 } else { k0 }
            });
            state.gls = w_point_field(&physics, nl, case.axis, |x, j| {
                1e-6 * (2.0 + (std::f64::consts::PI * x / case.length).sin() + j as f64)
            });
            let initial_gls = state.gls.clone();
            let psi0 = w_inventory(&physics, &state, &state.gls);
            let (mut drift, mut psi_error) = (0.0_f64, 0.0_f64);
            case.run(&physics, &mut state, |s, p| {
                let interior = s.tke.chunks_exact(nl + 1).flat_map(|c| &c[1..nl]);
                drift = max_or_nan(interior.map(|k| (k - k0).abs()).chain([drift]));
                psi_error =
                    max_or_nan([psi_error, (w_inventory(p, s, &s.gls) - psi0).abs() / psi0]);
            });
            // Measured 7.9e-18 (8.2e-18 with the river). With Ω through the
            // layer centres taken from the w-points above instead of their
            // mean, 1.6e-4; with the end w-points advected at their own
            // values, 2.1e-3; without the river's own-value source, 6e-5
            assert!(
                drift < 1e-13 * k0,
                "uniform k drifted by {drift:.3e} (river: {with_river})"
            );
            let moved = max_or_nan(
                state
                    .gls
                    .iter()
                    .zip(&initial_gls)
                    .map(|(a, b)| (a - b).abs()),
            );
            assert!(
                moved > 0.05 * 1e-6,
                "test regime: ψ moved only {moved:.3e} (river: {with_river})"
            );
            if !with_river {
                // Measured 3.4e-15
                assert!(
                    psi_error < 1e-12,
                    "ψ inventory drifted by {psi_error:.3e} (relative)"
                );
            }
        }
    }

    /// TODO P1.3 gate: [`turbulence_is_advected_with_constancy_and_conservation`]
    /// with the vertical advection implicit: the w-cells' share of `Ω_i`,
    /// the end w-points taken at their neighbours' values.
    #[test]
    fn implicit_turbulence_advection_keeps_constancy_and_conservation() {
        let case = SlopingTide::new();
        let eos = LinearEOS::default();
        let (k0, nl) = (3.1e-4, case.sigma.n_levels());
        let physics = case
            .physics()
            .with_implicit_vertical_advection(all_implicit());
        let mut state = case.state(&physics, |_, _| (eos.t0, eos.s0));
        state.tke = w_point_field(&physics, nl, case.axis, |_, j| {
            if j == 0 || j == nl { 50.0 * k0 } else { k0 }
        });
        state.gls = w_point_field(&physics, nl, case.axis, |x, j| {
            1e-6 * (2.0 + (std::f64::consts::PI * x / case.length).sin() + j as f64)
        });
        let psi0 = w_inventory(&physics, &state, &state.gls);
        let (mut drift, mut psi_error) = (0.0_f64, 0.0_f64);
        case.run(&physics, &mut state, |s, p| {
            let interior = s.tke.chunks_exact(nl + 1).flat_map(|c| &c[1..nl]);
            drift = max_or_nan(interior.map(|k| (k - k0).abs()).chain([drift]));
            psi_error = max_or_nan([psi_error, (w_inventory(p, s, &s.gls) - psi0).abs() / psi0]);
        });
        assert!(physics.take_implicit_advection_stats().columns > 0);
        // Measured 8.1e-18
        assert!(drift < 1e-13 * k0, "uniform k drifted by {drift:.3e}");
        // Measured 3.0e-15
        assert!(
            psi_error < 1e-12,
            "ψ inventory drifted by {psi_error:.3e} (relative)"
        );
    }

    /// A river into the middle of [`SlopingTide`]'s basin, 20 m³/s: over
    /// the period it raises the basin by ≈ 4.5 cm and its own element by far
    /// more each step.
    fn river(temperature: f64, salinity: f64, profile: RiverProfile) -> River {
        River::new("river", [437.5, 25.0], 20.0)
            .with_temperature(RiverSeries::constant(temperature))
            .with_salinity(RiverSeries::constant(salinity))
            .with_profile(profile)
    }

    /// The river gates' profiles: the top 40 % of the column (levels
    /// weighted 0, 1/6, 5/6, the same at every node), and NorKyst's tapered
    /// top 3 m, whose weights differ from node to node of the river's
    /// element over the sloping bed (7.6–9.6 m deep).
    fn river_profiles() -> [RiverProfile; 2] {
        [
            RiverProfile::TopFraction(0.4),
            RiverProfile::TaperedTopMetres(3.0),
        ]
    }

    /// TODO P1.6/P5.1 gate: a river of the ambient water keeps uniform
    /// tracers uniform, under the tide over a sloping bed. The river's volume
    /// enters the barotropic pass, `DU_avg2`'s free-surface rate and the
    /// layers' Ω consistently, so Ω still closes at the surface; the basin's
    /// volume grows by exactly `Q·t`.
    #[test]
    fn a_river_of_the_ambient_water_keeps_the_tracers_uniform() {
        for profile in river_profiles() {
            let case = SlopingTide::new();
            let eos = LinearEOS::default();
            let (t_river, s_river) = (eos.t0 + 2.3, eos.s0 - 0.9);
            let physics = case.physics_with_rivers(vec![river(t_river, s_river, profile.clone())]);
            let mut state = case.state(&physics, |_, _| (t_river, s_river));
            let volume0 = case.volume(&state);
            let (mut drift, mut residual, mut omega_scale) = (0.0_f64, 0.0_f64, 0.0_f64);
            let (mut volume_error, mut step) = (0.0_f64, 0);
            case.run(&physics, &mut state, |s, p| {
                step += 1;
                for t in &s.temp {
                    drift = drift.max((t - t_river).abs());
                }
                for salt in &s.salt {
                    drift = drift.max((salt - s_river).abs());
                }
                residual = residual.max(p.last_surface_residual());
                omega_scale = omega_scale.max(s.w.iter().fold(0.0, |m, w| m.max(w.abs())));
                let expected = volume0 + 20.0 * step as f64 * case.dt();
                volume_error = volume_error.max((case.volume(s) - expected).abs() / volume0);
            });
            let rise = (case.volume(&state) - volume0) / (case.length * 100.0);
            assert!(
                rise > 0.04,
                "test regime: the river raised η by {rise:.3} m"
            );
            // Measured 8.9e-13
            assert!(
                drift < 1e-11 * eos.s0,
                "{profile:?}: uniform tracers drifted by {drift:.3e} with the river"
            );
            assert!(omega_scale > 1e-5, "test regime: Ω {omega_scale:.2e}");
            // Measured 3.5e-18 against Ω of 6.8e-3 m/s
            assert!(
                residual < 1e-10 * omega_scale,
                "Ω surface residual {residual:.2e} (Ω scale {omega_scale:.2e})"
            );
            // Measured 2.0e-14
            assert!(
                volume_error < 1e-13,
                "the volume differs from V₀ + Q·t by {volume_error:.2e} (relative)"
            );
        }
    }

    /// TODO P1.6/P5.1 gate: fresh, warm river water adds exactly `Q·C·t` to
    /// the tracer inventories, with gradients, the tide and vertical
    /// diffusion, and stays near the surface it entered at.
    #[test]
    fn river_water_adds_exactly_its_tracer_inventory() {
        for profile in river_profiles() {
            let case = SlopingTide::new();
            let (t_river, s_river) = (18.0, 0.0);
            // The fresh front of the plume is a discontinuity: unlimited P2
            // overshoots it (0.27 psu above the initial maximum within the
            // period, where the tide alone gives 0.05)
            let physics = case
                .physics_with_rivers(vec![river(t_river, s_river, profile.clone())])
                .with_tracer_limiter(TracerLimiter3DConfig {
                    limiter_type: TracerLimiterType3D::HorizontalKuzmin { relaxation: 1.0 },
                    ..TracerLimiter3DConfig::default()
                });
            let mut state = case.state(&physics, |x, s| {
                (
                    10.0 + 3.0 * x / case.length - 2.0 * s,
                    33.0 + x / case.length + s,
                )
            });
            let t0 = case.inventory(&state, &state.temp);
            let s0 = case.inventory(&state, &state.salt);
            let salt_max = state.salt.iter().copied().fold(0.0, f64::max);
            let (mut max_err, mut step, mut salt_range) = (0.0_f64, 0, (f64::INFINITY, 0.0_f64));
            case.run(&physics, &mut state, |s, _| {
                step += 1;
                let volume = 20.0 * step as f64 * case.dt();
                max_err = max_err
                    .max((case.inventory(s, &s.temp) - t0 - volume * t_river).abs() / t0)
                    .max((case.inventory(s, &s.salt) - s0 - volume * s_river).abs() / s0);
                for &salt in &s.salt {
                    salt_range = (salt_range.0.min(salt), salt_range.1.max(salt));
                }
            });
            // Measured 3.5e-15
            assert!(
                max_err < 1e-12,
                "{profile:?}: tracer inventory differs from the river input by {max_err:.3e} (relative)"
            );
            // The fresh water dilutes, it does not overshoot
            assert!(
                salt_range.0 >= -1e-9 && salt_range.1 <= salt_max + 1e-9,
                "salinity left [0, {salt_max}]: {salt_range:?}"
            );
            // Fresher at the top of the river's element than at the bottom
            let nl = case.sigma.n_levels();
            let k = physics.rivers.as_ref().unwrap().element(0).as_usize();
            let column = |i: usize| &state.salt[(k * case.ops.n_nodes + i) * nl..][..nl];
            let (top, bottom): (f64, f64) = (0..case.ops.n_nodes)
                .map(|i| (column(i)[nl - 1], column(i)[0]))
                .fold((0.0, 0.0), |(a, b), (t, bt)| (a + t, b + bt));
            assert!(
                top < bottom - 0.1 * case.ops.n_nodes as f64,
                "river element: top salinity {top:.3} against bottom {bottom:.3} (summed over nodes)"
            );
        }
    }

    /// TODO P4.2 gate: the layer momentum moves with the layer transports. A
    /// tide sloshes across a channel over a bed sloping across it, carrying a
    /// sheared along-channel flow `u = 0.1(σ + ½)`; everything is uniform
    /// along the channel. Without Coriolis, baroclinic pressure or viscosity,
    /// the layers then exchange no volume (`Ω = 0`: each layer's transport
    /// divergence is its share of `∂η/∂t`), and the along-channel momentum of
    /// a layer changes only by the cross-channel advection, which conserves
    /// it, and by its share `Δσ_l` of the depth-mean change. So each layer's
    /// anomaly `∫ H_z,l (u_l − ū) dA` is conserved.
    ///
    /// The old velocity form `∂u/∂t = −∇·(u u)` moved `H_z u` by
    /// `−Δσ_l D u ∂v/∂y` more than the flux form `−∂(H_z v u)/∂y`: the anomaly
    /// drifted by 7.4e-3 of the layer transport within the period.
    #[test]
    fn layer_momentum_anomalies_are_conserved_across_a_tide() {
        let case = SlopingTide::across_channel();
        let physics = case.physics_with(ConstantMixing::new(0.0, 0.0));
        let eos = LinearEOS::default();
        let mut state = case.state(&physics, |_, _| (eos.t0, eos.s0));
        let (nn, nl) = (case.ops.n_nodes, case.sigma.n_levels());
        let anomalies = |s: &Solution3D| -> Vec<f64> {
            let mut column = DGSolution2D::new(case.mesh.n_elements, nn);
            (0..nl)
                .map(|l| {
                    let ds = case.sigma.d_sigma()[l];
                    for (idx, c) in column.data.iter_mut().enumerate() {
                        let depth = s.eta.data[idx] - case.bathymetry.data[idx];
                        *c = depth * ds * (s.u[idx * nl + l] - s.ubar.data[idx]);
                    }
                    column.integrate(&case.ops, &case.geom)
                })
                .collect()
        };
        let initial = anomalies(&state);
        // The layer's transport over the channel (mean depth 8 m, u′ ≈ 0.1)
        let scale = 8.0 / nl as f64 * 0.1 * 200.0 * case.length;
        let (mut max_err, mut max_v) = (0.0_f64, 0.0_f64);
        case.run(&physics, &mut state, |s, p| {
            for (a, b) in anomalies(s).iter().zip(&initial) {
                max_err = max_err.max((a - b).abs() / scale);
            }
            max_v = max_v.max(s.v.iter().fold(0.0, |m, v| m.max(v.abs())));
            let omega = s.w.iter().fold(0.0_f64, |m, w| m.max(w.abs()));
            assert!(omega < 1e-12, "the layers exchanged volume: Ω {omega:.2e}");
            assert!(p.last_surface_residual() < 1e-12);
        });
        assert!(max_v > 1e-2, "test regime: no tide ({max_v:.2e} m/s)");
        // Measured 9.6e-16; before, 7.4e-3
        assert!(
            max_err < 1e-12,
            "layer momentum anomaly drifted by {max_err:.3e} of the layer transport"
        );
    }

    /// TODO P4.3/P4.6 gate: a stratified fjord at rest stays at rest in the
    /// whole mode-split model. The bed drops from 10 to 150 m within ≈ 400 m,
    /// and the stratification is linear in z (temperature, T/S-dependent EOS,
    /// no vertical tracer diffusion). The PGF is exact for it, so the only
    /// currents are round-off.
    #[test]
    fn stratified_fjord_at_rest_stays_at_rest() {
        let length = 1000.0;
        let mesh = Arc::new(Mesh2D::uniform_rectangle(0.0, length, 0.0, 100.0, 8, 1));
        let ops = Arc::new(DGOperators2D::new(2));
        let geom = Arc::new(GeometricFactors2D::compute(&mesh, &ops));
        let bathymetry = Arc::new(Bathymetry2D::from_function(&mesh, &ops, &geom, |x, _| {
            -(80.0 - 70.0 * ((x - 500.0) / 150.0).tanh())
        }));
        let sigma = SigmaGrid::new(10, UniformStretching);
        let swe = PhysicsBuilder::swe_2d(
            mesh.clone(),
            ops.clone(),
            geom.clone(),
            ShallowWater2D::new(G),
            Reflective2D::default(),
        )
        .with_bathymetry(bathymetry.clone())
        .with_formulation(SWEFormulation2D::EntropyStable)
        .build();
        let physics = Hydrostatic3D::new(
            mesh.clone(),
            ops.clone(),
            geom.clone(),
            Arc::new(sigma.clone()),
            bathymetry.clone(),
            Arc::new(CoriolisSource2D::f_plane(1.2e-4)),
            LinearEOS::default(),
            ConstantMixing::new(1e-3, 0.0),
            swe,
            no_stress(),
            G,
            RHO0,
        );
        let (nn, nl) = (ops.n_nodes, sigma.n_levels());
        let mut state = Solution3D::new(mesh.n_elements, nn, nl);
        let eos = LinearEOS::default();
        for idx in 0..mesh.n_elements * nn {
            let depth = -bathymetry.data[idx];
            for (l, &s) in sigma.sigma_rho().iter().enumerate() {
                // 6 °C warmer at the surface than at 150 m: N² ≈ 7e-5 s⁻²
                state.temp[idx * nl + l] = eos.t0 + 0.04 * (s * depth + 75.0);
                state.salt[idx * nl + l] = eos.s0;
            }
        }
        physics.update_density(&mut state);

        let mut integrator = ModeSplitIntegrator::new();
        let dt = 60.0;
        for n in 0..60 {
            physics.update_density(&mut state);
            integrator.step(&mut state, &physics, dt, n as f64 * dt);
            physics.post_process(&mut state);
        }
        let max_speed = max_or_nan(state.u.iter().zip(&state.v).map(|(u, v)| u.hypot(*v)));
        // Measured 2.8e-11 m/s after 1 h: round-off forcing (≈ 1e-14 m/s²)
        // accumulating. The σ form started at 1.9e-4 m/s² and blew up (NaN)
        // within 16 steps.
        assert!(
            max_speed < 1e-9,
            "a fjord at rest spun up {max_speed:.3e} m/s in 1 h"
        );
    }

    /// A 3D beach: the bed rises from −4 m to +2 m along 1 km, water sloshing
    /// up it with `amplitude`, `WetDry` 2D module, T/S-dependent EOS,
    /// stratified linearly in z. With `amplitude > 0` a 0.05 Pa wind and
    /// vertical tracer diffusion; at rest neither (diffusion bends the
    /// profile at the bed and surface differently in columns of different
    /// depth, which drives a real boundary flow on a slope: Phillips 1970,
    /// Wunsch 1970; 1.9e-4 m/s here within 1000 s).
    fn beach_3d(amplitude: f64) -> (Physics, Solution3D, Arc<Bathymetry2D>) {
        beach_3d_with_source(amplitude, None)
    }

    /// [`beach_3d`] with `source` in its 2D module.
    fn beach_3d_with_source(
        amplitude: f64,
        source: Option<Arc<dyn SourceTerm2D>>,
    ) -> (Physics, Solution3D, Arc<Bathymetry2D>) {
        let length = 1000.0;
        let mesh = Arc::new(Mesh2D::uniform_rectangle(0.0, length, 0.0, 100.0, 10, 1));
        let ops = Arc::new(DGOperators2D::new(2));
        let geom = Arc::new(GeometricFactors2D::compute(&mesh, &ops));
        let bathymetry = Arc::new(Bathymetry2D::from_function(&mesh, &ops, &geom, |x, _| {
            -4.0 + 6.0 * x / length
        }));
        let swe = PhysicsBuilder::swe_2d(
            mesh.clone(),
            ops.clone(),
            geom.clone(),
            ShallowWater2D::new(G),
            Reflective2D::default(),
        )
        .with_bathymetry(bathymetry.clone())
        .with_formulation(SWEFormulation2D::WetDry)
        .with_wet_dry_correction(true);
        let swe = match source {
            Some(source) => swe.with_source_arc(source),
            None => swe,
        }
        .build();
        let sigma = SigmaGrid::new(4, UniformStretching);
        let physics = Hydrostatic3D::new(
            mesh.clone(),
            ops.clone(),
            geom.clone(),
            Arc::new(sigma.clone()),
            bathymetry.clone(),
            Arc::new(CoriolisSource2D::f_plane(1.2e-4)),
            LinearEOS::default(),
            ConstantMixing::new(1e-3, if amplitude > 0.0 { 1e-4 } else { 0.0 }),
            swe,
            Forcing {
                surface_stress: [if amplitude > 0.0 { 0.05 } else { 0.0 }, 0.0],
                ..no_stress()
            },
            G,
            RHO0,
        );
        let (nn, nl) = (ops.n_nodes, sigma.n_levels());
        let mut state = Solution3D::new(mesh.n_elements, nn, nl);
        let eos = LinearEOS::default();
        for k in 0..mesh.n_elements {
            for i in 0..nn {
                let el = ElementIndex::new(k);
                let [x, _] = mesh.reference_to_physical(el, ops.nodes_r[i], ops.nodes_s[i]);
                let idx = k * nn + i;
                let b = bathymetry.data[idx];
                let eta = (amplitude * (std::f64::consts::PI * x / length).cos()).max(b);
                state.eta.data[idx] = eta;
                for (l, &s) in sigma.sigma_rho().iter().enumerate() {
                    // Linear in z (isopycnals level at rest): 0.5 °C/m
                    let z = eta + s * (eta - b);
                    state.temp[idx * nl + l] = eos.t0 + 0.5 * (z + 2.0);
                    state.salt[idx * nl + l] = eos.s0;
                }
            }
        }
        physics.update_density(&mut state);
        (physics, state, bathymetry)
    }

    type RestartPhysics = Hydrostatic3D<LinearEOS, crate::physics::GlsMixing, Reflective2D>;

    /// A run that carries every kind of state from step to step: a stratified
    /// beach (bed −12 → +2 m) sloshing up and down its shore through the
    /// `WetDry` 2D module, with wind, GLS k-ε turbulence (`k`, `ψ`), log-layer
    /// drag, implicit vertical advection, and the stratification at rest as
    /// the reference profile (cubic between its samples). `bed_shift` moves
    /// the bed (m).
    fn restart_case(bed_shift: f64) -> (RestartPhysics, Solution3D) {
        let mesh = Mesh2D::uniform_rectangle(0.0, 1000.0, 0.0, 200.0, 10, 2);
        restart_case_on(mesh, bed_shift)
    }

    /// [`restart_case`] on `mesh`, a rectangle 1000 m long.
    fn restart_case_on(mesh: Mesh2D, bed_shift: f64) -> (RestartPhysics, Solution3D) {
        use crate::physics::GlsMixing;
        let length = 1000.0;
        let mesh = Arc::new(mesh);
        let ops = Arc::new(DGOperators2D::new(2));
        let geom = Arc::new(GeometricFactors2D::compute(&mesh, &ops));
        let bathymetry = Arc::new(Bathymetry2D::from_function(&mesh, &ops, &geom, |x, y| {
            -12.0 + 14.0 * x / length + 0.5 * (y / 200.0) + bed_shift
        }));
        let swe = PhysicsBuilder::swe_2d(
            mesh.clone(),
            ops.clone(),
            geom.clone(),
            ShallowWater2D::new(G),
            Reflective2D::default(),
        )
        .with_bathymetry(bathymetry.clone())
        .with_formulation(SWEFormulation2D::WetDry)
        .with_wet_dry_correction(true)
        .build();
        let sigma = SigmaGrid::new(6, UniformStretching);
        let (nn, nl) = (ops.n_nodes, sigma.n_levels());
        let eos = LinearEOS::default();
        let mut state = Solution3D::new(mesh.n_elements, nn, nl);
        for k in 0..mesh.n_elements {
            for i in 0..nn {
                let el = ElementIndex::new(k);
                let [x, _] = mesh.reference_to_physical(el, ops.nodes_r[i], ops.nodes_s[i]);
                let idx = k * nn + i;
                let b = bathymetry.data[idx];
                let eta = (0.4 * (std::f64::consts::PI * x / length).cos()).max(b);
                state.eta.data[idx] = eta;
                for (l, &s) in sigma.sigma_rho().iter().enumerate() {
                    let z = eta + s * (eta - b);
                    state.temp[idx * nl + l] = eos.t0 + 4.0 * (0.4 * (z + 4.0)).tanh();
                    state.salt[idx * nl + l] = eos.s0 - 0.05 * z;
                }
            }
        }
        let physics = Hydrostatic3D::new(
            mesh.clone(),
            ops.clone(),
            geom.clone(),
            Arc::new(sigma),
            bathymetry,
            Arc::new(CoriolisSource2D::f_plane(1.2e-4)),
            eos,
            GlsMixing::k_epsilon().with_roughness(0.02, 0.005),
            swe,
            Forcing {
                surface_stress: [0.1, 0.03],
                ..no_stress()
            },
            G,
            RHO0,
        )
        .with_bottom_drag(BottomDrag3D::log_layer(0.005))
        .with_implicit_vertical_advection(all_implicit())
        .with_reference_profile(TracerReferenceProfile::from_smooth_fn(
            -15.0,
            3.0,
            181,
            move |z| (eos.t0 + 4.0 * (0.4 * (z + 4.0)).tanh(), eos.s0 - 0.05 * z),
        ));
        physics.update_density(&mut state);
        (physics, state)
    }

    fn assert_bitwise_equal(a: &Solution3D, b: &Solution3D) {
        let fields = |s: &Solution3D| {
            [
                s.eta.data.clone(),
                s.ubar.data.clone(),
                s.vbar.data.clone(),
                s.u.clone(),
                s.v.clone(),
                s.w.clone(),
                s.temp.clone(),
                s.salt.clone(),
                s.rho.clone(),
                s.eddy_viscosity.clone(),
                s.eddy_diffusivity.clone(),
                s.tke.clone(),
                s.gls.clone(),
            ]
        };
        let names = [
            "eta",
            "ubar",
            "vbar",
            "u",
            "v",
            "w",
            "temp",
            "salt",
            "rho",
            "eddy_viscosity",
            "eddy_diffusivity",
            "tke",
            "gls",
        ];
        for ((name, x), y) in names.iter().zip(fields(a)).zip(fields(b)) {
            assert_eq!(x.len(), y.len(), "{name}: sizes differ");
            let differ = x
                .iter()
                .zip(&y)
                .filter(|(p, q)| p.to_bits() != q.to_bits())
                .count();
            assert_eq!(differ, 0, "{name}: {differ} of {} values differ", x.len());
        }
    }

    /// A run on local time steps of the 3D stages starts a prognostic closure
    /// from rest. The closure allocates its turbulence at its first call, the
    /// end of a substep: with two levels that is inside the first step, after
    /// the stages' buffers were sized without it, and the next stage's
    /// turbulence advection indexed an empty tendency (the Chiloé tide under
    /// `three_d.levels_lts`; a run from a restart, which holds the
    /// turbulence, did not see it).
    #[test]
    fn local_time_steps_start_a_prognostic_closure_from_rest() {
        let (physics, mut state) = restart_case(0.0);
        assert!(state.tke.is_empty(), "the run starts without turbulence");
        // The deep half of the beach on half the step of the shore's, from
        // the first step on
        let element_dt: Vec<f64> = (0..physics.mesh.n_elements)
            .map(|k| if k % 10 < 5 { 5.0 } else { 10.0 })
            .collect();
        let mut integrator = ModeSplitIntegrator::new()
            .with_baroclinic_scheme(SspScheme::Rk43)
            .with_baroclinic_levels(3);
        let stencils = physics.stage_stencils();
        let mut t = 0.0;
        for _ in 0..6 {
            physics.update_density(&mut state);
            let dt = integrator.assign_baroclinic_levels(
                &element_dt,
                &physics.mesh,
                &stencils,
                None,
                None,
            );
            assert_eq!(dt, 10.0);
            integrator.step(&mut state, &physics, dt, t);
            physics.post_process(&mut state);
            t += dt;
        }
        let stats = integrator
            .baroclinic_multirate_stats()
            .expect("local time steps were taken");
        assert_eq!(stats.finest_level, 1, "{stats:?}");
        let n_w = state.n_elements * state.n_nodes * (state.n_levels + 1);
        assert_eq!((state.tke.len(), state.gls.len()), (n_w, n_w));
        // (The advection may leave a value below zero at a shore, which the
        // closure takes as no turbulence at its next call)
        assert!(state.tke.iter().chain(&state.gls).all(|x| x.is_finite()));
        let k_max = max_or_nan(state.tke.iter().copied());
        assert!(k_max > 1e-3, "the wind made no turbulence: k ≤ {k_max:e}");
        let speed = max_or_nan(state.u.iter().chain(&state.v).map(|x| x.abs()));
        assert!(speed.is_finite() && speed < 5.0, "{speed:e} m/s");
    }

    /// TODO P5.3 gate: a 3D run restarted halfway, from a file, in a new
    /// simulation, ends bit for bit where the uninterrupted run does
    /// (`restart_case`: wetting and drying, GLS, implicit vertical advection, a
    /// reference profile). The same state without `Simulation3D::resume` (a
    /// fresh AB3 history of the slow forcing) ends elsewhere, so the gate
    /// sees what the file adds to the state.
    #[test]
    fn a_restarted_run_ends_bit_for_bit_where_the_uninterrupted_run_does() {
        let t_end = 900.0;
        let (physics, mut uninterrupted) = restart_case(0.0);
        let mut sim = Simulation3D::new(physics, ModeSplitIntegrator::new()).with_cfl(0.5);
        let mut checkpoint = None;
        let mut steps_before = 0;
        let result = sim.run_with_context_callback(&mut uninterrupted, 0.0, t_end, |s, t, run| {
            if checkpoint.is_none() {
                if t >= 400.0 {
                    checkpoint = Some(run.restart(s, t));
                } else {
                    steps_before += 1;
                }
            }
        });
        assert!(result.success, "{:?}", result.error);
        let checkpoint = checkpoint.expect("the run passed 400 s");
        assert_eq!(checkpoint.slow_forcing.g.len(), 3, "a full AB3 history");
        assert!(
            !checkpoint.state.tke.is_empty(),
            "the turbulence is carried"
        );
        assert!(
            (0..uninterrupted.eta.data.len())
                .any(|idx| uninterrupted.eta.data[idx] <= sim.physics().bathymetry.data[idx]),
            "the beach has dry nodes"
        );

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("beach.restart");
        checkpoint.write(&path).unwrap();
        let restart = Restart3D::read(&path).unwrap();

        let (physics, _) = restart_case(0.0);
        let mut resumed_sim = Simulation3D::new(physics, ModeSplitIntegrator::new()).with_cfl(0.5);
        resumed_sim.resume(&restart).unwrap();
        let mut resumed = restart.state.clone();
        let resumed_result = resumed_sim.run(&mut resumed, restart.time, t_end);
        assert!(resumed_result.success, "{:?}", resumed_result.error);
        // Callbacks before the checkpoint: the initial one and one per step
        // but the last, which the checkpoint's callback follows
        assert_eq!(steps_before + resumed_result.n_steps, result.n_steps);
        assert_bitwise_equal(&uninterrupted, &resumed);

        let (physics, _) = restart_case(0.0);
        let mut fresh_sim = Simulation3D::new(physics, ModeSplitIntegrator::new()).with_cfl(0.5);
        let mut fresh = restart.state.clone();
        fresh_sim.run(&mut fresh, restart.time, t_end);
        let largest_difference = max_or_nan(
            fresh
                .temp
                .iter()
                .zip(&uninterrupted.temp)
                .chain(fresh.u.iter().zip(&uninterrupted.u))
                .map(|(a, b)| (a - b).abs()),
        );
        assert!(
            largest_difference > 1e-12,
            "without the restart's history and reference the run ends within {largest_difference:.1e}"
        );
    }

    /// `with_landing_interval`: the steps land on every multiple of the
    /// interval, from a start between multiples and to an end between them,
    /// with no step longer than the step bound and none shorter than half of
    /// the steps around it (the steps up to a landing are equal).
    #[test]
    fn steps_land_on_every_multiple_of_the_landing_interval() {
        let (physics, mut state) = restart_case(0.0);
        let interval = 60.0;
        let (t_start, t_end) = (35.0, 400.0);
        let mut sim = Simulation3D::new(physics, ModeSplitIntegrator::new())
            .with_cfl(0.5)
            .with_dt_max(25.0)
            .with_landing_interval(interval);
        let mut times = vec![];
        let result = sim.run_with_callback(&mut state, t_start, t_end, |_, t| times.push(t));
        assert!(result.success, "{:?}", result.error);
        assert_eq!(times.first(), Some(&t_start));
        assert_eq!(times.last(), Some(&t_end));
        for k in 1..=6 {
            let target = k as f64 * interval;
            assert!(
                times.contains(&target),
                "no step landed on {target} s: {times:?}"
            );
        }
        let steps: Vec<f64> = times.windows(2).map(|w| w[1] - w[0]).collect();
        assert!(
            steps
                .iter()
                .all(|&dt| dt > 0.0 && dt <= 25.0 * (1.0 + 1e-9))
        );
        // Within an interval the steps are equal (the bound changes slowly)
        for w in steps.windows(2) {
            assert!(w[1] > 0.4 * w[0], "a sliver step: {steps:?}");
        }
    }

    /// `with_callback_interval`: the callback sees `t_start + k·interval`
    /// exactly. Until 2026-12-24 it saw the first step past each interval
    /// since the last callback, and the delays added up. The steps shortened
    /// to land are not in the reported range.
    #[test]
    fn callbacks_land_on_the_interval_without_drift() {
        let (physics, mut state) = restart_case(0.0);
        let (t_start, interval) = (35.0, 4.0);
        let mut sim = Simulation3D::new(physics, ModeSplitIntegrator::new())
            .with_cfl(0.5)
            .with_dt_max(1.5)
            .with_callback_interval(interval);
        let mut times = vec![];
        let result = sim.run_with_callback(&mut state, t_start, 61.0, |_, t| times.push(t));
        assert!(result.success, "{:?}", result.error);
        assert_eq!(result.final_time, 61.0);
        let expected: Vec<f64> = (0..=6).map(|k| t_start + k as f64 * interval).collect();
        assert_eq!(times, expected);
        // Three equal steps of 1.33 s to each callback, under a cap of 1.5 s
        // that is below every step the CFL allows
        assert_eq!((result.dt_min, result.dt_max), (1.5, 1.5));
        assert_eq!(result.n_steps, 6 * 3 + 2);
    }

    /// On local time steps a run's coarse step is the cap where the cap is
    /// what binds, and the time to a landing over the fewest such steps, on
    /// the levels of that step. (A power of two times the smallest element
    /// step, cut at the landing, takes four steps to the first landing here
    /// for three, with every element that could step at the cap at two
    /// thirds of it.) The steps after the first follow the shore's elements
    /// as they flood.
    #[test]
    fn local_time_steps_take_the_cap_and_equal_steps_to_a_landing() {
        // The beach on columns of elements 250 m wide offshore to 20 m at
        // the shore, so that their steps differ by several times
        let xs = [
            0.0, 250.0, 500.0, 650.0, 750.0, 820.0, 870.0, 910.0, 940.0, 960.0, 980.0, 1e3,
        ];
        let nx = xs.len() - 1;
        let vertices = [0.0, 200.0]
            .iter()
            .flat_map(|&y| xs.iter().map(move |&x| [x, y]))
            .collect();
        let elements = (0..nx)
            .map(|i| [i, i + 1, i + 1 + nx + 1, i + nx + 1])
            .collect();
        let mesh = Mesh2D::from_quads(vertices, elements, &[], |_| BoundaryTag::Wall).unwrap();
        let (physics, mut state) = restart_case_on(mesh, 0.0);
        let scheme = SspScheme::Rk43;
        let cfl = 0.5;
        let mut element_dt = vec![0.0; physics.mesh.n_elements];
        physics.element_steps_into(&state, cfl, scheme, &mut element_dt);
        let finite = || element_dt.iter().copied().filter(|dt| dt.is_finite());
        let smallest = finite().fold(f64::INFINITY, f64::min);
        let largest = finite().fold(0.0, f64::max);
        // A cap between two and four of the smallest step, below the
        // largest, and a landing two and a half caps away
        let cap = 3.0 * smallest;
        assert!(largest > cap, "steps of {smallest} to {largest} s");
        let interval = 2.5 * cap;

        let integrator = ModeSplitIntegrator::new()
            .with_baroclinic_scheme(scheme)
            .with_baroclinic_levels(3);
        let mut sim = Simulation3D::new(physics, integrator)
            .with_cfl(cfl)
            .with_dt_max(cap)
            .with_landing_interval(interval);
        let mut times = vec![];
        let result = sim.run_with_callback(&mut state, 0.0, 2.0 * interval, |_, t| times.push(t));
        assert!(result.success, "{:?}", result.error);
        for landing in [interval, 2.0 * interval] {
            assert!(
                times.contains(&landing),
                "no step landed on {landing} s: {times:?}"
            );
        }
        // The first step: a third of the way, where 2 × the smallest step
        // would take four
        assert_eq!(times[1], interval / 3.0, "{times:?}");
        for w in times.windows(2) {
            assert!(
                w[1] - w[0] <= cap * (1.0 + 1e-9),
                "a step over the cap: {times:?}"
            );
        }
        // The smallest element stepped at a quarter of the coarse step (5/6
        // of a cap: 0.625 of its own step), not at half of it
        let stats = sim.integrator().baroclinic_multirate_stats().unwrap();
        assert!(stats.finest_level >= 2, "{stats:?}");
    }

    /// A resumed run takes its first step under the stopped run's bounds
    /// with the routes' climbs in the tracers' vertical scheme
    /// (`Hydrostatic3D::with_net_vertical_flux`). The restart holds `w`,
    /// which is `Ω`'s bound, and not the climbs' rates of the last
    /// `post_process`: the step's bound takes them from the state where the
    /// model keeps none. A stream of 20 m²/s over a bed that falls 1 in 100
    /// under N = 0.03 s⁻¹, routed: the vertical bound and every element's
    /// step of the resumed model are the stopped one's to the bit.
    ///
    /// Before 2026-12-10 the resumed model had no vertical bound here
    /// (405.1 s in the stopped one), and in the 2 m seiche of the 2926 patch
    /// a run resumed at one minute stepped at 21.80 s where the stopped run
    /// took 2.70 s (the review of that day).
    #[test]
    fn a_resumed_run_keeps_the_climbs_in_its_first_steps_bound() {
        use crate::solver::rhs::PressureGradientForm;
        let linear = |z: f64| RHO0 * (1.0 - 0.03 * 0.03 / G * z);
        let (slope, transport) = (0.01, 20.0);
        let build = || {
            let mesh = Mesh2D::uniform_rectangle(0.0, 8000.0, 0.0, 1000.0, 8, 1);
            let (physics, state) = basin_physics(mesh, |x, _| -(20.0 + slope * x), None, linear);
            (
                physics
                    .with_pressure_gradient(PressureGradientForm::EqualHeights)
                    .with_net_vertical_flux(true),
                state,
            )
        };
        let (running, mut state) = build();
        let nl = state.n_levels;
        for idx in 0..state.n_elements * state.n_nodes {
            let depth = state.eta.data[idx] - running.bathymetry.data[idx];
            state.ubar.data[idx] = transport / depth;
            state.u[idx * nl..(idx + 1) * nl].fill(transport / depth);
        }
        running.post_process(&mut state);
        let ne = state.n_elements;
        let bounds = |physics: &Physics, state: &Solution3D| {
            let mut steps = vec![0.0; ne];
            physics.element_steps_into(state, 2.0, SspScheme::Rk3, &mut steps);
            let limits = physics.time_step_limits(state, 2.0, SspScheme::Rk3);
            (limits.vertical.dt, steps)
        };
        let sim = Simulation3D::new(running, ModeSplitIntegrator::new());
        let restart = sim.restart(&state, 3600.0);
        let (vertical, steps) = bounds(sim.physics(), &state);
        assert!(
            vertical < 1e4,
            "the climbs do not bound the stream's step: {vertical:.3e} s"
        );

        let (fresh, _) = build();
        let mut resumed = Simulation3D::new(fresh, ModeSplitIntegrator::new());
        resumed.resume(&restart).expect("resumes");
        let (resumed_vertical, resumed_steps) = bounds(resumed.physics(), &restart.state);
        assert_eq!(
            resumed_vertical.to_bits(),
            vertical.to_bits(),
            "the vertical bound: {resumed_vertical:.6e} s resumed, {vertical:.6e} s stopped"
        );
        assert!(
            steps
                .iter()
                .zip(&resumed_steps)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "the elements' steps: {resumed_steps:?} resumed, {steps:?} stopped"
        );
    }

    /// TODO P5.3 gate: a restart does not continue on another bed or another
    /// σ-grid.
    #[test]
    fn a_restart_is_refused_on_another_domain() {
        let (physics, state) = restart_case(0.0);
        let restart = Simulation3D::new(physics, ModeSplitIntegrator::new()).restart(&state, 0.0);
        let (deeper, _) = restart_case(-0.01);
        let error = Simulation3D::new(deeper, ModeSplitIntegrator::new())
            .resume(&restart)
            .err();
        assert!(
            matches!(error, Some(RestartError::Domain(_))),
            "resumed on a deeper bed"
        );

        // Nor with the depth-mean flow on another bed than the layers'
        let two_beds = || {
            let (mut physics, state) = restart_case(0.0);
            let mut own = (*physics.bathymetry).clone();
            own.data[0] -= 1.0;
            physics.swe_physics.bathymetry = Some(Arc::new(own));
            (
                Simulation3D::new(physics, ModeSplitIntegrator::new()),
                state,
            )
        };
        let error = two_beds().0.resume(&restart).err();
        assert!(
            matches!(error, Some(RestartError::Domain(_))),
            "resumed with a second bed"
        );
        let (sim, state) = two_beds();
        assert!(two_beds().0.resume(&sim.restart(&state, 0.0)).is_ok());
    }

    /// Runs `steps` mode-split steps of 10 s on `state`, asserting every
    /// step stays finite, calling `check` after each.
    fn run_beach(
        physics: &Physics,
        state: &mut Solution3D,
        steps: usize,
        check: impl FnMut(&Solution3D),
    ) {
        run_beach_with(SspScheme::Rk3, 10.0, physics, state, steps, check);
    }

    /// [`run_beach`] with 3D stages of `scheme` and steps of `dt`.
    fn run_beach_with(
        scheme: SspScheme,
        dt: f64,
        physics: &Physics,
        state: &mut Solution3D,
        steps: usize,
        mut check: impl FnMut(&Solution3D),
    ) {
        let mut integrator = ModeSplitIntegrator::new().with_baroclinic_scheme(scheme);
        for n in 0..steps {
            physics.update_density(state);
            integrator.step(state, physics, dt, n as f64 * dt);
            physics.post_process(state);
            assert!(
                max_or_nan(state.u.iter().chain(&state.temp).map(|x| x.abs())).is_finite(),
                "step {n}: the run blew up"
            );
            check(state);
        }
    }

    /// [`run_beach_with`] on local time steps: SSP-RK(4,3) 3D stages, the
    /// levels from the element steps `element_dt` (fixed, so the levels
    /// are), every coarse step as long as they allow. The work counts.
    fn run_beach_local(
        physics: &Physics,
        state: &mut Solution3D,
        element_dt: &[f64],
        steps: usize,
        mut check: impl FnMut(&Solution3D),
    ) -> crate::time::MultirateStats {
        let mut integrator = ModeSplitIntegrator::new()
            .with_baroclinic_scheme(SspScheme::Rk43)
            .with_baroclinic_levels(3);
        let stencils = physics.stage_stencils();
        let mut t = 0.0;
        for n in 0..steps {
            physics.update_density(state);
            let dt = integrator.assign_baroclinic_levels(
                element_dt,
                &physics.mesh,
                &stencils,
                None,
                None,
            );
            integrator.step(state, physics, dt, t);
            physics.post_process(state);
            t += dt;
            assert!(
                max_or_nan(state.u.iter().chain(&state.temp).map(|x| x.abs())).is_finite(),
                "step {n}: the run blew up"
            );
            check(state);
        }
        integrator
            .baroclinic_multirate_stats()
            .expect("local time steps were taken")
    }

    /// The beach's element steps for [`run_beach_local`]: 20 s offshore,
    /// 10 s over the middle of the slope, 5 s at the shore (three levels,
    /// coarse steps of 20 s, as
    /// [`beach_tracers_are_constant_and_conserved_with_ssp_rk43_stages`]
    /// takes globally).
    fn beach_levels(physics: &Physics) -> Vec<f64> {
        (0..physics.mesh.n_elements)
            .map(|k| {
                let x = physics.mesh.element_vertices(ElementIndex::new(k))[0][0];
                if x < 500.0 {
                    20.0
                } else if x < 800.0 {
                    10.0
                } else {
                    5.0
                }
            })
            .collect()
    }

    /// TODO P4.5 gate: local time stepping of the 3D stages on the beach
    /// (three levels, wetting and drying, wind, stratification). Uniform T
    /// and S stay uniform, stratified tracers keep their inventories, as
    /// with global steps, and no depth is clipped: every element's layers
    /// carry the water its free surface moves at its own stage times, and a
    /// face's flux is the same from both sides.
    #[test]
    fn beach_tracers_are_constant_and_conserved_with_local_time_steps() {
        let (physics, mut state, _) = beach_3d(0.3);
        let element_dt = beach_levels(&physics);
        state.temp.fill(12.3);
        state.salt.fill(33.1);
        let mut drift = 0.0_f64;
        let stats = run_beach_local(&physics, &mut state, &element_dt, 100, |s| {
            drift = max_or_nan(
                s.temp
                    .iter()
                    .map(|t| (t - 12.3).abs())
                    .chain(s.salt.iter().map(|x| (x - 33.1).abs()))
                    .chain([drift]),
            );
        });
        assert_eq!(stats.finest_level, 2, "test regime: three levels");
        assert!(stats.speedup() > 1.0, "no work saved: {stats:?}");
        assert!(drift < 5e-8, "uniform tracers drifted by {drift:.3e}");
        assert_eq!(physics.swe_physics.negative_depth_clips(), 0);

        let (physics, mut state, _) = beach_3d(0.3);
        let (t0, s0) = (
            beach_inventory(&physics, &state, &state.temp),
            beach_inventory(&physics, &state, &state.salt),
        );
        let mut max_err = 0.0_f64;
        run_beach_local(&physics, &mut state, &element_dt, 100, |s| {
            max_err = max_or_nan([
                max_err,
                (beach_inventory(&physics, s, &s.temp) - t0).abs() / t0,
                (beach_inventory(&physics, s, &s.salt) - s0).abs() / s0,
            ]);
        });
        assert!(max_err < 5e-11, "inventories drifted by {max_err:.3e}");
    }

    /// TODO P4.5 gate: local time steps of the 3D stages agree with global
    /// steps at the finest one (5 s) on the beach after 2000 s, as closely
    /// as global steps at the coarsest (20 s) do, and one level is the
    /// global step bit for bit. The velocities are compared as transports
    /// `h u`: the largest difference is in the 4 cm film at the waterline,
    /// whose own velocity at a given moment moves with any step. Measured
    /// (relative to the largest value; local, then 20 s): η 2.6e-3 and
    /// 2.6e-3, `h u` 7.0e-2 and 7.0e-2, T 3.7e-4 and 3.6e-3.
    #[test]
    fn local_time_steps_of_the_3d_stages_match_global_steps() {
        let (physics, mut local, bathymetry) = beach_3d(0.3);
        let element_dt = beach_levels(&physics);
        run_beach_local(&physics, &mut local, &element_dt, 100, |_| {});
        let (physics, mut global, _) = beach_3d(0.3);
        run_beach_with(SspScheme::Rk43, 5.0, &physics, &mut global, 400, |_| {});
        let difference = |a: &[f64], b: &[f64]| {
            let scale = max_or_nan(b.iter().map(|x| x.abs()));
            max_or_nan(a.iter().zip(b).map(|(x, y)| (x - y).abs())) / scale
        };
        let transport = |s: &Solution3D| -> Vec<f64> {
            let depth = |i: usize| s.eta.data[i / s.n_levels] - bathymetry.data[i / s.n_levels];
            s.u.iter().enumerate().map(|(i, u)| depth(i) * u).collect()
        };
        let (d_eta, d_u, d_t) = (
            difference(&local.eta.data, &global.eta.data),
            difference(&transport(&local), &transport(&global)),
            difference(&local.temp, &global.temp),
        );
        println!("local against global: η {d_eta:.3e}, hu {d_u:.3e}, T {d_t:.3e} (relative)");
        let (physics, mut coarse, _) = beach_3d(0.3);
        run_beach_with(SspScheme::Rk43, 20.0, &physics, &mut coarse, 100, |_| {});
        let (c_eta, c_u, c_t) = (
            difference(&coarse.eta.data, &global.eta.data),
            difference(&transport(&coarse), &transport(&global)),
            difference(&coarse.temp, &global.temp),
        );
        println!("global 20 s against 5 s: η {c_eta:.3e}, hu {c_u:.3e}, T {c_t:.3e} (relative)");
        assert!(
            d_eta < 1e-2 && d_u < 1e-1 && d_t < 1e-1,
            "η {d_eta:.3e}, hu {d_u:.3e}, T {d_t:.3e}"
        );
        assert!(
            d_eta < 1.1 * c_eta && d_u < 1.1 * c_u && d_t < 1.1 * c_t,
            "local steps are further off than global ones of 20 s"
        );

        // One level (every element at the coarse step): the global step
        let (physics, mut one, _) = beach_3d(0.3);
        let coarse = vec![20.0; physics.mesh.n_elements];
        run_beach_local(&physics, &mut one, &coarse, 50, |_| {});
        let (physics, mut global, _) = beach_3d(0.3);
        run_beach_with(SspScheme::Rk43, 20.0, &physics, &mut global, 50, |_| {});
        for (a, b) in [
            (&one.u, &global.u),
            (&one.temp, &global.temp),
            (&one.eta.data, &global.eta.data),
        ] {
            let same = a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
            assert!(same, "one level differs from the global step");
        }
    }

    /// `∫ Σ_l H_z C dA` of a tracer on the beach (dry columns hold none).
    fn beach_inventory(physics: &Physics, state: &Solution3D, tracer: &[f64]) -> f64 {
        let nl = state.n_levels;
        let mut column = DGSolution2D::new(state.n_elements, state.n_nodes);
        for (idx, c) in column.data.iter_mut().enumerate() {
            let depth = state.eta.data[idx] - physics.bathymetry.data[idx];
            *c = (0..nl)
                .map(|l| depth * physics.sigma.d_sigma()[l] * tracer[idx * nl + l])
                .sum();
        }
        column.integrate(&physics.ops, &physics.geom)
    }

    /// TODO P4.5 gate: 3D wetting and drying. Water sloshes up and down a
    /// beach (bed from −4 m to +2 m, 0.3 m amplitude, wind, stratified) for
    /// ≈ 4 periods through the `WetDry` 2D module. Before, the first dry node
    /// gave NaN in the first step (vertical diffusion over a zero-thickness
    /// column); then, once that was masked, films at the 2D velocity cap
    /// (20 m/s) blew up the 3D momentum advection within 44 steps. Now: no
    /// clips, and the temperature stays inside its initial range: exactly in
    /// water shallower than 1 m, elsewhere to 8e-3 °C. The layer means may
    /// leave it: the water at the bed is 0.26 °C colder than the bed layer's
    /// mean, and rising, it cools the layer (1.0e-3 °C below the initial
    /// range with Akima and limited Akima, 1.6e-3 °C with TVD; 5.2e-3 °C
    /// with limited Akima since the horizontal advection is in split form,
    /// against 1.3e-3 °C in the conservative form,
    /// 2026-10-01). Upwind freezes the bed layer at the wall and stays
    /// inside.
    #[test]
    fn a_beach_wets_and_dries_in_3d() {
        let (physics, mut state, _) = beach_3d(0.3);
        let (t_min, t_max) = (
            state.temp.iter().copied().fold(f64::MAX, f64::min),
            state.temp.iter().copied().fold(f64::MIN, f64::max),
        );
        let mut thin_seen = 0;
        run_beach(&physics, &mut state, 200, |s| {
            for (idx, column) in s.temp.chunks_exact(s.n_levels).enumerate() {
                // Measured 5.2e-3 °C below, in the bed layer of the deepest
                // column (see above)
                let depth = s.eta.data[idx] - physics.bathymetry.data[idx];
                let slack = if depth < 1.0 { 1e-9 } else { 8e-3 };
                for (l, &t) in column.iter().enumerate() {
                    assert!(
                        t >= t_min - slack && t <= t_max + slack,
                        "temperature {t} left [{t_min}, {t_max}] in layer {l} of {depth:.3} m of water"
                    );
                }
            }
            thin_seen += (0..s.eta.data.len())
                .filter(|&idx| {
                    let d = s.eta.data[idx] - physics.bathymetry.data[idx];
                    d > 0.0 && d < physics.min_column_depth
                })
                .count();
        });
        assert!(thin_seen > 0, "test regime: no thin wet column");
        assert_eq!(physics.swe_physics.negative_depth_clips(), 0);
    }

    /// TODO P4.5 gate: on the beach, uniform T and S stay uniform (constancy
    /// in the shoreline elements, whose nodal residual moves its tracers
    /// with its water and whose film cells are merged with their
    /// neighbours) and stratified tracers keep their inventories.
    /// The turbulence at the w-points, advected over the w-cells, too.
    #[test]
    fn beach_tracers_are_constant_and_conserved() {
        let (physics, mut state, _) = beach_3d(0.3);
        let nl = state.n_levels;
        state.temp.fill(12.3);
        state.salt.fill(33.1);
        state.tke = w_point_field(&physics, nl, 0, |_, _| 12.3);
        state.gls = w_point_field(&physics, nl, 0, |x, j| 1.0 + x / 1000.0 + 0.1 * j as f64);
        let mut drift = 0.0_f64;
        run_beach(&physics, &mut state, 200, |s| {
            // The interior w-points: the bed and surface ones are advected
            // at their neighbours' values (a closure's boundary values;
            // `Hydrostatic3D::with_turbulence_advection`), so their own
            // round-off is not kept constant (5.3e-8 here)
            let tke = s.tke.chunks_exact(nl + 1).flat_map(|c| &c[1..nl]);
            drift = max_or_nan(
                s.temp
                    .iter()
                    .chain(tke)
                    .map(|t| (t - 12.3).abs())
                    .chain(s.salt.iter().map(|x| (x - 33.1).abs()))
                    .chain([drift]),
            );
        });
        // Measured 4.7e-9 (4e-10 of the values; k at the interior w-points
        // 1.7e-9): the 2D pass balances nearly
        // dry elements to round-off of the domain's η change, which their
        // tiny volumes amplify. Wet elements hold to ≈ 1e-13 (the P4.2 gate).
        assert!(drift < 5e-8, "uniform tracers drifted by {drift:.3e}");

        let (physics, mut state, _) = beach_3d(0.3);
        state.tke = w_point_field(&physics, nl, 0, |_, _| 1e-6);
        state.gls = w_point_field(&physics, nl, 0, |x, j| 1.0 + x / 1000.0 + 0.1 * j as f64);
        let (t0, s0, psi0) = (
            beach_inventory(&physics, &state, &state.temp),
            beach_inventory(&physics, &state, &state.salt),
            w_inventory(&physics, &state, &state.gls),
        );
        let (mut max_err, mut psi_err) = (0.0_f64, 0.0_f64);
        run_beach(&physics, &mut state, 200, |s| {
            max_err = max_or_nan([
                max_err,
                (beach_inventory(&physics, s, &s.temp) - t0).abs() / t0,
                (beach_inventory(&physics, s, &s.salt) - s0).abs() / s0,
            ]);
            psi_err = max_or_nan([
                psi_err,
                (w_inventory(&physics, s, &s.gls) - psi0).abs() / psi0,
            ]);
        });
        // Measured 2.3e-11: elements too dry to define a concentration keep
        // their last one (3e-15 without wetting and drying, the P4.2 gate)
        assert!(max_err < 5e-11, "inventories drifted by {max_err:.3e}");
        // Measured 7.9e-11, the same mechanism: ψ rises towards the shore,
        // and nodes that dry and rewet keep their last value (2.4e-13 with
        // only the vertical profile)
        assert!(psi_err < 2e-10, "ψ inventory drifted by {psi_err:.3e}");
    }

    /// TODO P4.5 gate: [`beach_tracers_are_constant_and_conserved`] with
    /// SSP-RK(4,3) 3D stages at twice the step: constancy in the shoreline
    /// elements and the inventories, with wetting and drying, 0 clips.
    #[test]
    fn beach_tracers_are_constant_and_conserved_with_ssp_rk43_stages() {
        let (physics, mut state, _) = beach_3d(0.3);
        state.temp.fill(12.3);
        state.salt.fill(33.1);
        let mut drift = 0.0_f64;
        run_beach_with(SspScheme::Rk43, 20.0, &physics, &mut state, 100, |s| {
            drift = max_or_nan(
                s.temp
                    .iter()
                    .map(|t| (t - 12.3).abs())
                    .chain(s.salt.iter().map(|x| (x - 33.1).abs()))
                    .chain([drift]),
            );
        });
        assert!(drift < 5e-8, "uniform tracers drifted by {drift:.3e}");
        assert_eq!(physics.swe_physics.negative_depth_clips(), 0);

        let (physics, mut state, _) = beach_3d(0.3);
        let (t0, s0) = (
            beach_inventory(&physics, &state, &state.temp),
            beach_inventory(&physics, &state, &state.salt),
        );
        let mut max_err = 0.0_f64;
        run_beach_with(SspScheme::Rk43, 20.0, &physics, &mut state, 100, |s| {
            max_err = max_or_nan([
                max_err,
                (beach_inventory(&physics, s, &s.temp) - t0).abs() / t0,
                (beach_inventory(&physics, s, &s.salt) - s0).abs() / s0,
            ]);
        });
        assert!(max_err < 5e-11, "inventories drifted by {max_err:.3e}");
    }

    /// TODO P1.3 gate: [`beach_tracers_are_constant_and_conserved`] with the
    /// vertical advection implicit, through the shoreline elements.
    #[test]
    fn beach_tracers_are_constant_and_conserved_with_implicit_vertical_advection() {
        let (physics, mut state, _) = beach_3d(0.3);
        let physics = physics.with_implicit_vertical_advection(all_implicit());
        let nl = state.n_levels;
        state.temp.fill(12.3);
        state.salt.fill(33.1);
        state.tke = w_point_field(&physics, nl, 0, |_, _| 12.3);
        state.gls = w_point_field(&physics, nl, 0, |x, j| 1.0 + x / 1000.0 + 0.1 * j as f64);
        let mut drift = 0.0_f64;
        run_beach(&physics, &mut state, 200, |s| {
            let tke = s.tke.chunks_exact(nl + 1).flat_map(|c| &c[1..nl]);
            drift = max_or_nan(
                s.temp
                    .iter()
                    .chain(tke)
                    .map(|t| (t - 12.3).abs())
                    .chain(s.salt.iter().map(|x| (x - 33.1).abs()))
                    .chain([drift]),
            );
        });
        assert!(physics.take_implicit_advection_stats().columns > 0);
        // Measured 4.7e-9 explicit (see above)
        assert!(drift < 5e-8, "uniform tracers drifted by {drift:.3e}");
        assert_eq!(physics.swe_physics.negative_depth_clips(), 0);

        let (physics, mut state, _) = beach_3d(0.3);
        let physics = physics.with_implicit_vertical_advection(all_implicit());
        state.tke = w_point_field(&physics, nl, 0, |_, _| 1e-6);
        state.gls = w_point_field(&physics, nl, 0, |x, j| 1.0 + x / 1000.0 + 0.1 * j as f64);
        let (t0, s0, psi0) = (
            beach_inventory(&physics, &state, &state.temp),
            beach_inventory(&physics, &state, &state.salt),
            w_inventory(&physics, &state, &state.gls),
        );
        let (mut max_err, mut psi_err) = (0.0_f64, 0.0_f64);
        let (t_min, t_max) = (
            state.temp.iter().copied().fold(f64::MAX, f64::min),
            state.temp.iter().copied().fold(f64::MIN, f64::max),
        );
        let mut overshoot = 0.0_f64;
        run_beach(&physics, &mut state, 200, |s| {
            max_err = max_or_nan([
                max_err,
                (beach_inventory(&physics, s, &s.temp) - t0).abs() / t0,
                (beach_inventory(&physics, s, &s.salt) - s0).abs() / s0,
            ]);
            psi_err = max_or_nan([
                psi_err,
                (w_inventory(&physics, s, &s.gls) - psi0).abs() / psi0,
            ]);
            for &t in &s.temp {
                overshoot = max_or_nan([overshoot, t_min - t, t - t_max]);
            }
        });
        // Explicit: 2.3e-11 and 7.9e-11 (see above)
        assert!(max_err < 5e-11, "inventories drifted by {max_err:.3e}");
        assert!(psi_err < 2e-10, "ψ inventory drifted by {psi_err:.3e}");
        // Upwind in the vertical: within the initial range (explicit limited
        // Akima leaves it by 5.2e-3 °C, see `a_beach_wets_and_dries_in_3d`)
        assert!(
            overshoot < 8e-3,
            "temperature left its range by {overshoot:.3e}"
        );
    }

    /// A mass source of the 2D module that no flux carries, as the nesting
    /// band's (`NestingRelaxation2D`): `η` relaxes towards `level` at rate
    /// `rate` (1/s) at the wet nodes (deeper than 5 cm) beyond `x_from`.
    struct LevelRelaxation {
        level: f64,
        rate: f64,
        x_from: f64,
    }

    impl SourceTerm2D for LevelRelaxation {
        fn evaluate(&self, ctx: &SourceContext2D) -> SWEState2D {
            if ctx.position.0 < self.x_from || ctx.state.h < 0.05 {
                return SWEState2D::zero();
            }
            let dh = (self.level - ctx.bathymetry).max(0.0) - ctx.state.h;
            SWEState2D::new(self.rate * dh, 0.0, 0.0)
        }

        fn name(&self) -> &'static str {
            "level_relaxation"
        }

        fn changes_mass(&self) -> bool {
            true
        }
    }

    /// The beach of [`beach_3d`] with its shoreward 60 % relaxing towards
    /// +0.2 m over 10 min.
    fn relaxed_beach() -> (Physics, Solution3D, Arc<Bathymetry2D>) {
        let source = LevelRelaxation {
            level: 0.2,
            rate: 1.0 / 600.0,
            x_from: 400.0,
        };
        beach_3d_with_source(0.3, Some(Arc::new(source)))
    }

    /// TODO P1.3 gate (Mausund, 2026-10-10): the 2D module's mass sources
    /// that no flux carries (the nesting band's relaxation of `η`) reach the
    /// layers as volume sources of the water's own tracers. Before, the
    /// layers thickened with `η` but their inventories did not follow: at
    /// Mausund a uniform 10 °C fell to 8.5 °C within an hour, fastest in
    /// 5 cm puddles inside the band; with NorKyst's stratification 11.6 →
    /// 3.1 °C in thin columns at the shore. Here uniform T and S stay
    /// uniform, and a stratified T stays within its initial range in water
    /// shallower than 1 m (as in [`a_beach_wets_and_dries_in_3d`]).
    #[test]
    fn a_relaxed_level_keeps_the_tracers_constant_and_bounded() {
        let (physics, mut state, _) = relaxed_beach();
        let nl = state.n_levels;
        state.temp.fill(12.3);
        state.salt.fill(33.1);
        state.tke = w_point_field(&physics, nl, 0, |_, _| 12.3);
        state.gls = w_point_field(&physics, nl, 0, |_, _| 1.0);
        let mut drift = 0.0_f64;
        run_beach(&physics, &mut state, 200, |s| {
            let tke = s.tke.chunks_exact(nl + 1).flat_map(|c| &c[1..nl]);
            drift = max_or_nan(
                s.temp
                    .iter()
                    .chain(tke)
                    .map(|t| (t - 12.3).abs())
                    .chain(s.salt.iter().map(|x| (x - 33.1).abs()))
                    .chain([drift]),
            );
        });
        // Measured 3.2e-12; 44.6 without the volume sources, 1.1e-4 with
        // them but the relaxed elements carried as element means, 1.6e-5
        // with inventories counting `layer_thickness_of`'s floor as water
        assert!(drift < 5e-10, "uniform tracers drifted by {drift:.3e}");
        assert_eq!(physics.swe_physics.negative_depth_clips(), 0);

        let (physics, mut state, _) = relaxed_beach();
        let (t_min, t_max) = (
            state.temp.iter().copied().fold(f64::MAX, f64::min),
            state.temp.iter().copied().fold(f64::MIN, f64::max),
        );
        let mut outside = 0.0_f64;
        run_beach(&physics, &mut state, 200, |s| {
            for (idx, column) in s.temp.chunks_exact(s.n_levels).enumerate() {
                let depth = s.eta.data[idx] - physics.bathymetry.data[idx];
                if depth > 0.0 && depth < 1.0 {
                    for &t in column {
                        outside = max_or_nan([outside, t_min - t, t - t_max]);
                    }
                }
            }
        });
        // Measured: never outside; before, 6.6 °C (films draining at the
        // shore)
        assert!(
            outside < 1e-9,
            "temperature left its range by {outside:.3e}"
        );
    }

    /// Regression (Mausund, `cfl_3d=3`, 2026-10-10): a 3D tide whose state
    /// blew up stepped NaN on to `t_end` and reported success (the step's
    /// bound skips NaN, so the steps went on). It now stops with a failure
    /// at the first non-finite state. Here one NaN in the beach's T.
    #[test]
    fn a_blown_up_3d_run_fails() {
        let (physics, mut state, _) = beach_3d(0.3);
        state.temp[0] = f64::NAN;
        let mut sim = Simulation3D::new(physics, ModeSplitIntegrator::new()).with_cfl(0.5);
        let result = sim.run(&mut state, 0.0, 3600.0);
        assert!(!result.success, "a blown-up run reported success");
        assert_eq!(result.n_steps, 1, "it should stop after the first step");
        assert!(
            result
                .error
                .as_deref()
                .is_some_and(|e| e.contains("blown up")),
            "{:?}",
            result.error
        );
    }

    /// The blow-up check names the field with non-finite values in the
    /// fewest elements (the earlier field of a tie), its first element and
    /// their number, from the state as from a device's masks.
    #[test]
    fn the_non_finite_field_is_the_one_in_the_fewest_elements() {
        let (_, mut state, _) = beach_3d(0.3);
        assert!(non_finite_field(&state).is_none());
        let layer = state.n_nodes * state.n_levels;
        // T in elements 3, 5 and 9; S in 7 and 2; v in 4 and 8 (S's tie);
        // u's infinity in 6, 1 and 0
        for k in [3, 5, 9] {
            state.temp[k * layer + 2] = f64::NAN;
        }
        for k in [7, 2] {
            state.salt[k * layer] = f64::NAN;
        }
        for k in [8, 4] {
            state.v[k * layer + layer - 1] = f64::NAN;
        }
        for k in [6, 1, 0] {
            state.u[k * layer] = f64::INFINITY;
        }
        let bad = non_finite_field(&state).expect("non-finite values");
        assert_eq!((bad.field, bad.first, bad.elements), ("v", 4, 2));
        // η's one element beats them all
        state.eta.data[5 * state.n_nodes + 1] = f64::NEG_INFINITY;
        let bad = non_finite_field(&state).expect("non-finite values");
        assert_eq!((bad.field, bad.first, bad.elements), ("η", 5, 1));
        // The masks alone give the same
        let mut masks = vec![0u32; state.n_elements];
        masks[5] = 1;
        for k in [6, 1, 0] {
            masks[k] |= 2;
        }
        for k in [8, 4] {
            masks[k] |= 4;
        }
        for k in [3, 5, 9] {
            masks[k] |= 8;
        }
        for k in [7, 2] {
            masks[k] |= 16;
        }
        let bad = non_finite_of_masks(&masks).expect("non-finite values");
        assert_eq!((bad.field, bad.first, bad.elements), ("η", 5, 1));
        masks[5] &= !1;
        let bad = non_finite_of_masks(&masks).expect("non-finite values");
        assert_eq!((bad.field, bad.first, bad.elements), ("v", 4, 2));
        assert!(non_finite_of_masks(&vec![0; state.n_elements]).is_none());
    }

    /// TODO P4.5 gate: a stratified lake at rest with dry land stays at
    /// rest: the thin columns at the shoreline exert no baroclinic pressure.
    #[test]
    fn stratified_lake_with_dry_land_stays_at_rest() {
        let (physics, mut state, _) = beach_3d(0.0);
        let mut max_speed = 0.0_f64;
        run_beach(&physics, &mut state, 100, |s| {
            max_speed = max_or_nan(
                s.u.iter()
                    .zip(&s.v)
                    .map(|(u, v)| u.hypot(*v))
                    .chain([max_speed]),
            );
        });
        // Measured 1.3e-13 m/s
        assert!(max_speed < 1e-10, "the lake spun up {max_speed:.3e} m/s");
    }

    /// Regression (Frøya, 2026-10-03): a stratified basin with a steep shore
    /// (the bed from −100 m to +2 m over 1 km, five P2 elements, so the
    /// shoreline element spans tens of metres of water), `WetDry`, linear in
    /// z (0.02 °C/m, no diffusion), stirred only by a 1 cm seiche that wets
    /// and dries the shore. The shoreline elements are carried as element
    /// balances (the 2D pass keeps only those there), and their tracers
    /// were the element's mean per level at every node: across the shoreline
    /// element a σ-level spans tens of metres of depth, and the flattened
    /// stratification drove a baroclinic flow (on the Frøya bed, 0.1–1 m/s
    /// at rest). Now each node keeps its departure from the mean, and the
    /// temperature at every node stays its initial profile's at the node's
    /// height to within the seiche's heave of the σ-levels.
    ///
    /// The reference stratification is the state's own (the model's
    /// default). Where the water is stratified more than the reference
    /// (1.25 times, twice), or there is none, the tracers cross the subcell
    /// interfaces nearer the donor's value
    /// ([`crate::solver::rhs::transport_3d::supported_interface_value`]),
    /// which mixes along the σ-levels, at most as much as upwind.
    #[test]
    fn a_steep_stratified_shore_keeps_its_stratification() {
        // Measured 5.2e-4 °C about its own reference or a stronger one
        // (largest speed 2.9e-3 m/s; 4.8e-4 before the shore elements moved
        // their layers on the subcells); with the element means alone 0.12 °C
        // (1.8e-2 m/s)
        for (reference, tolerance) in [
            (Some(1.0), 1e-3),
            (Some(1.5), 1e-3),
            // Measured 3.0e-3, 7.5e-3 and 7.8e-3 °C
            (Some(0.8), 4e-3),
            (Some(0.5), 1e-2),
            (None, 1e-2),
        ] {
            let deviation = steep_shore_drift(reference);
            println!("reference {reference:?}: {deviation:.2e} °C");
            assert!(
                deviation < tolerance,
                "about {reference:?} of its stratification: it moved by {deviation:.3e} °C at a \
                 node's height"
            );
        }
    }

    /// The largest departure (°C) of the stratification of
    /// [`a_steep_stratified_shore_keeps_its_stratification`] from its
    /// initial profile, about a reference of `reference` times its strength
    /// (or none).
    fn steep_shore_drift(reference: Option<f64>) -> f64 {
        let length = 1000.0;
        let mesh = Arc::new(Mesh2D::uniform_rectangle(0.0, length, 0.0, 200.0, 5, 1));
        let ops = Arc::new(DGOperators2D::new(2));
        let geom = Arc::new(GeometricFactors2D::compute(&mesh, &ops));
        let bathymetry = Arc::new(Bathymetry2D::from_function(&mesh, &ops, &geom, |x, _| {
            -100.0 + 102.0 * x / length
        }));
        let swe = PhysicsBuilder::swe_2d(
            mesh.clone(),
            ops.clone(),
            geom.clone(),
            ShallowWater2D::new(G),
            Reflective2D::default(),
        )
        .with_bathymetry(bathymetry.clone())
        .with_formulation(SWEFormulation2D::WetDry)
        .with_wet_dry_correction(true)
        .build();
        let sigma = SigmaGrid::new(10, UniformStretching);
        let physics = Hydrostatic3D::new(
            mesh.clone(),
            ops.clone(),
            geom.clone(),
            Arc::new(sigma.clone()),
            bathymetry.clone(),
            Arc::new(CoriolisSource2D::f_plane(0.0)),
            LinearEOS::default(),
            ConstantMixing::new(1e-3, 0.0),
            swe,
            no_stress(),
            G,
            RHO0,
        );
        let (nn, nl) = (ops.n_nodes, sigma.n_levels());
        let eos = LinearEOS::default();
        let profile = |z: f64| eos.t0 + 0.02 * (z + 50.0);
        let physics = match reference {
            Some(strength) => physics.with_reference_profile(
                TracerReferenceProfile::from_smooth_fn(-100.0, 1.0, 400, |z| {
                    (eos.t0 + strength * (profile(z) - eos.t0), eos.s0)
                }),
            ),
            None => physics,
        };
        let mut state = Solution3D::new(mesh.n_elements, nn, nl);
        for k in 0..mesh.n_elements {
            for i in 0..nn {
                let el = ElementIndex::new(k);
                let [x, _] = mesh.reference_to_physical(el, ops.nodes_r[i], ops.nodes_s[i]);
                let idx = k * nn + i;
                let b = bathymetry.data[idx];
                let eta = (0.01 * (std::f64::consts::PI * x / length).cos()).max(b);
                state.eta.data[idx] = eta;
                for (l, &s) in sigma.sigma_rho().iter().enumerate() {
                    state.temp[idx * nl + l] = profile(eta + s * (eta - b));
                    state.salt[idx * nl + l] = eos.s0;
                }
            }
        }
        physics.update_density(&mut state);
        let (mut deviation, mut shoreline) = (0.0_f64, 0_usize);
        run_beach(&physics, &mut state, 100, |s| {
            for idx in 0..s.eta.data.len() {
                let depth = s.eta.data[idx] - bathymetry.data[idx];
                if depth < physics.min_column_depth {
                    continue;
                }
                if depth < 10.0 {
                    shoreline += 1;
                }
                for (l, &sig) in sigma.sigma_rho().iter().enumerate() {
                    let z = s.eta.data[idx] + sig * depth;
                    deviation = max_or_nan([deviation, (s.temp[idx * nl + l] - profile(z)).abs()]);
                }
            }
        });
        assert!(shoreline > 0, "test regime: no shallow water at the shore");
        deviation
    }

    /// Regression (Frøya, TODO P4.5, 2026-11-27): a column that has just
    /// stopped being thin, in an element with deep nodes under a fast sheared
    /// current, does not run away. Frøya's 46 h event on 3 levels at a 240 s
    /// cap blew up, on the CPU and the GPU alike, in element 6656: its node
    /// at 1.0 m had just left the thin depth, at the depth mean (0.05 m/s),
    /// beside nodes 16 m deep at 1.6 m/s. With no thin column left the
    /// element moved its layers by the DG volume terms, whose fluxes at the
    /// shallow node are the deep nodes', many times its layers' volume, and
    /// its top layer reached −12.5 m/s within the first stage of a 60 s
    /// substep (0.93 of the element's bound).
    ///
    /// Here a doubly periodic patch of 250 m P2 elements on 20 levels
    /// stretched to the surface, as Frøya's: a channel 30 m deep beside a
    /// plateau at the thin depth (1 m), along a direction of slope 2 across
    /// the elements, so that the banks' elements hold both. A current along
    /// the banks, 1.6 m/s in the channel (sheared, the top layer at about
    /// 1.5 times the depth mean) and 0.05 m/s on the plateau, has no
    /// divergence. The plateau starts thin (0.9995 m) and floods as the
    /// channel's level is raised. 40 steps of 0.93 of the bound of the state
    /// they start from (20.7 s at first, 4 to 8 s at the end).
    ///
    /// Measured with `ShoreScheme::ShallowLines`: the largest speed 3.00
    /// from 2.40 m/s, after the first step, and falling (at such steps the
    /// run is at 0.8 m/s after an hour and a half). With the subcells at the
    /// thin depth, as before `Hydrostatic3D::SUBCELL_DEPTH_RATIO`,
    /// 3.6·10¹⁷ m/s at the eighth step of 20.7 s and not finite at the
    /// ninth.
    #[test]
    fn a_column_just_out_of_thin_water_beside_a_deep_current_holds() {
        use crate::vertical::SongHaidvogelStretching;
        let (n, width) = (8, 250.0);
        let period = n as f64 * width;
        let mesh = Arc::new(Mesh2D::uniform_periodic(0.0, period, 0.0, period, n, n));
        let ops = Arc::new(DGOperators2D::new(2));
        let geom = Arc::new(GeometricFactors2D::compute(&mesh, &ops));
        // 0 in the channel, 1 on the plateau: banks 250 m wide across
        // s = (y − 2x) mod period = period/4 and 3·period/4
        let slope = 2.0;
        let plateau = |x: f64, y: f64| {
            let s = (y - slope * x).rem_euclid(period);
            let ramp = |centre: f64| ((s - centre) / width + 0.5).clamp(0.0, 1.0);
            ramp(0.25 * period) - ramp(0.75 * period)
        };
        let (deep, thin) = (30.0, 1.0);
        let bathymetry = Arc::new(Bathymetry2D::from_function(&mesh, &ops, &geom, |x, y| {
            -deep + (deep - thin) * plateau(x, y)
        }));
        // The channel's level raised towards +0.1 m over 10 min, which
        // floods the plateau across the banks
        struct ChannelRise;
        impl SourceTerm2D for ChannelRise {
            fn evaluate(&self, ctx: &SourceContext2D) -> SWEState2D {
                if ctx.bathymetry > -10.0 {
                    return SWEState2D::zero();
                }
                let level = 0.1 - ctx.bathymetry - ctx.state.h;
                SWEState2D::new(level / 600.0, 0.0, 0.0)
            }

            fn name(&self) -> &'static str {
                "channel_rise"
            }

            fn changes_mass(&self) -> bool {
                true
            }
        }
        let swe = PhysicsBuilder::swe_2d(
            mesh.clone(),
            ops.clone(),
            geom.clone(),
            ShallowWater2D::new(G),
            Reflective2D::default(),
        )
        .with_bathymetry(bathymetry.clone())
        .with_formulation(SWEFormulation2D::WetDry)
        .with_wet_dry_correction(true)
        .with_source_arc(Arc::new(ChannelRise))
        .build();
        let sigma = SigmaGrid::new(20, SongHaidvogelStretching::new(5.0, 0.4, 10.0));
        let physics = Hydrostatic3D::new(
            mesh.clone(),
            ops.clone(),
            geom.clone(),
            Arc::new(sigma.clone()),
            bathymetry.clone(),
            Arc::new(CoriolisSource2D::f_plane(0.0)),
            LinearEOS::default(),
            ConstantMixing::new(1e-3, 0.0),
            swe,
            no_stress(),
            G,
            RHO0,
        )
        .with_min_column_depth(thin);
        let (nn, nl) = (ops.n_nodes, sigma.n_levels());
        let eos = LinearEOS::default();
        let mut state = Solution3D::new(mesh.n_elements, nn, nl);
        let along = [1.0, slope].map(|c| c / (1.0 + slope * slope).sqrt());
        let mut banks = 0;
        for k in 0..mesh.n_elements {
            let mut depths = [f64::INFINITY, 0.0];
            for i in 0..nn {
                let el = ElementIndex::new(k);
                let [x, y] = mesh.reference_to_physical(el, ops.nodes_r[i], ops.nodes_s[i]);
                let idx = k * nn + i;
                let on_plateau = plateau(x, y);
                let speed = 1.6 + (0.05 - 1.6) * on_plateau;
                state.eta.data[idx] = -0.0005;
                state.ubar.data[idx] = speed * along[0];
                state.vbar.data[idx] = speed * along[1];
                for (l, &s) in sigma.sigma_rho().iter().enumerate() {
                    // Faster at the top, about the depth mean (Σ Δσ (σ + ½)
                    // = 0); none on the plateau
                    let profile = 1.0 + (1.0 - on_plateau) * (s + 0.5);
                    let at = idx * nl + l;
                    state.u[at] = speed * profile * along[0];
                    state.v[at] = speed * profile * along[1];
                    state.temp[at] = eos.t0;
                    state.salt[at] = eos.s0;
                }
                let depth = -bathymetry.data[idx];
                depths = [depths[0].min(depth), depths[1].max(depth)];
            }
            banks += usize::from(depths[0] <= thin && depths[1] > 20.0);
        }
        assert!(banks >= 8, "test regime: {banks} elements hold both depths");
        physics.update_density(&mut state);
        let speeds = |s: &Solution3D| max_or_nan(s.u.iter().zip(&s.v).map(|(u, v)| u.hypot(*v)));
        let start = speeds(&state);
        let (mut fastest, mut lengths) = (start, Vec::new());
        for _ in 0..40 {
            let dt = 0.93 * physics.compute_dt_ssp(&state, 4.0, SspScheme::Rk43);
            run_beach_with(SspScheme::Rk43, dt, &physics, &mut state, 1, |s| {
                fastest = max_or_nan([fastest, speeds(s)]);
            });
            lengths.push(dt);
        }
        println!(
            "banks: {banks} elements, steps of {:.1} to {:.1} s, the largest speed {fastest:.3} \
             from {start:.3} m/s",
            lengths[0], lengths[39]
        );
        assert!(
            fastest < 1.4 * start,
            "a layer beside the banks ran to {fastest:.3e} m/s from {start:.3} m/s"
        );
    }

    /// A stratified x–z channel at rest: 8 P2 elements of 1 km, walls, 20
    /// surface-stretched levels, no tracer diffusion, the bed `bed(x)` (dry
    /// where it is above 0). `rho(z)` sets T, and is the PGF's reference
    /// profile, so the initial state feels no force. With a `bound`, the bed is
    /// first smoothed to it over the columns that are not thin (the 3D
    /// model's default thin depth). Steps of 36 s; the largest layer
    /// speed at each of `hours` (increasing).
    fn channel_at_rest(
        bed: impl Fn(f64) -> f64,
        bound: Option<ElementSlopeBound>,
        rho: impl Fn(f64) -> f64 + Copy,
        hours: &[f64],
    ) -> Vec<f64> {
        let (nx, dx) = (8, 1000.0);
        let mesh = Mesh2D::uniform_rectangle(0.0, nx as f64 * dx, 0.0, dx, nx, 1);
        basin_at_rest(mesh, |x, _| bed(x), bound, rho, hours, 36.0).0
    }

    /// [`channel_at_rest`] on any `mesh` (walls) with the bed `bed(x, y)`
    /// and steps of `dt`: the largest layer speed at each of `hours`, and
    /// its element at the last.
    fn basin_at_rest(
        mesh: Mesh2D,
        bed: impl Fn(f64, f64) -> f64,
        bound: Option<ElementSlopeBound>,
        rho: impl Fn(f64) -> f64 + Copy,
        hours: &[f64],
        dt: f64,
    ) -> (Vec<f64>, usize) {
        basin_at_rest_with(SspScheme::Rk3, mesh, bed, bound, rho, hours, dt)
    }

    /// [`basin_at_rest`] with the 3D stages of `scheme`.
    fn basin_at_rest_with(
        scheme: SspScheme,
        mesh: Mesh2D,
        bed: impl Fn(f64, f64) -> f64,
        bound: Option<ElementSlopeBound>,
        rho: impl Fn(f64) -> f64 + Copy,
        hours: &[f64],
        dt: f64,
    ) -> (Vec<f64>, usize) {
        let (physics, mut state) = basin_physics(mesh, bed, bound, rho);
        let nn = state.n_nodes;
        let mut integrator = ModeSplitIntegrator::new().with_baroclinic_scheme(scheme);
        let mut n = 0;
        let mut speeds = Vec::with_capacity(hours.len());
        for &until in hours {
            while (n as f64) < (until * 3600.0 / dt).round() {
                physics.update_density(&mut state);
                integrator.step(&mut state, &physics, dt, n as f64 * dt);
                physics.post_process(&mut state);
                n += 1;
            }
            let speed = max_or_nan(state.u.iter().zip(&state.v).map(|(u, v)| u.hypot(*v)));
            println!("at rest: largest speed {speed:.2e} m/s after {until} h");
            speeds.push(speed);
        }
        let nl = state.n_levels;
        let at = state
            .u
            .iter()
            .zip(&state.v)
            .map(|(u, v)| u.hypot(*v))
            .enumerate()
            .fold(
                (0.0_f64, 0),
                |m, (i, s)| if s > m.0 { (s, i / nl / nn) } else { m },
            )
            .1;
        (speeds, at)
    }

    /// The physics and the state at rest of [`basin_at_rest`].
    fn basin_physics(
        mesh: Mesh2D,
        bed: impl Fn(f64, f64) -> f64,
        bound: Option<ElementSlopeBound>,
        rho: impl Fn(f64) -> f64 + Copy,
    ) -> (Physics, Solution3D) {
        use crate::vertical::SongHaidvogelStretching;
        let mesh = Arc::new(mesh);
        let ops = Arc::new(DGOperators2D::new(2));
        let geom = Arc::new(GeometricFactors2D::compute(&mesh, &ops));
        let mut bathymetry = Bathymetry2D::from_function(&mesh, &ops, &geom, bed);
        if let Some(bound) = bound {
            let thin = Physics::DEFAULT_MIN_COLUMN_DEPTH;
            let report =
                bathymetry.smooth_element_slopes(&mesh, &ops, &geom, bound, thin, BedKeeps::Volume);
            println!("channel bed smoothed: {report:?}");
        }
        let bathymetry = Arc::new(bathymetry);
        let shore = bathymetry.data.iter().any(|&b| b >= 0.0);
        let swe = PhysicsBuilder::swe_2d(
            mesh.clone(),
            ops.clone(),
            geom.clone(),
            ShallowWater2D::new(G),
            Reflective2D::default(),
        )
        .with_bathymetry(bathymetry.clone())
        .with_formulation(SWEFormulation2D::WetDry)
        .with_wet_dry_correction(shore)
        .with_source(CoriolisSource2D::f_plane(1.2e-4))
        .build();
        let sigma = SigmaGrid::new(20, SongHaidvogelStretching::new(5.0, 0.4, 10.0));
        let eos = LinearEOS::default();
        let physics = Hydrostatic3D::new(
            mesh.clone(),
            ops.clone(),
            geom,
            Arc::new(sigma.clone()),
            bathymetry.clone(),
            Arc::new(CoriolisSource2D::f_plane(1.2e-4)),
            eos,
            ConstantMixing::new(1e-3, 0.0),
            swe,
            no_stress(),
            G,
            RHO0,
        )
        // Probes (P1.3), as `terrace_patch_physics`'s
        .with_min_column_depth(env_or("DGRS_THIN", Physics::DEFAULT_MIN_COLUMN_DEPTH));
        let physics = probed_shore_flux(physics);
        // T of the density ρ(z) under the linear equation of state, as the
        // reference stratification, and the state at rest in it
        let temp = |z: f64| eos.t0 - (rho(z) / eos.rho0 - 1.0) / eos.alpha;
        let reference = Arc::new(sampled_reference(&bathymetry, |z| (temp(z), eos.s0)));
        let (nn, nl) = (ops.n_nodes, sigma.n_levels());
        let mut state = Solution3D::new(mesh.n_elements, nn, nl);
        for idx in 0..mesh.n_elements * nn {
            let b = bathymetry.data[idx];
            // Probes (P1.3): DGRS_LIFT is the level of the water at rest (m)
            let eta = b.max(env_or("DGRS_LIFT", 0.0));
            state.eta.data[idx] = eta;
            for (l, &s) in sigma.sigma_rho().iter().enumerate() {
                (state.temp[idx * nl + l], state.salt[idx * nl + l]) =
                    reference.at(eta + s * (eta - b));
            }
        }
        physics.update_density(&mut state);
        let physics = physics.with_reference_profile(reference);
        // Probes (TODO P1.3): DGRS_VADV picks the vertical tracer scheme
        let physics = match std::env::var("DGRS_VADV").as_deref() {
            Ok("centred") => physics.with_vertical_advection(VerticalAdvection::Centred),
            Ok("akima") => physics.with_vertical_advection(VerticalAdvection::Akima),
            Ok("hermite") => physics.with_vertical_advection(VerticalAdvection::HermiteMean),
            Ok("upwind") => physics.with_vertical_advection(VerticalAdvection::Upwind),
            Ok("tvd") => physics.with_vertical_advection(VerticalAdvection::Tvd),
            _ => physics,
        };
        (physics, state)
    }

    /// `profile(z) = (T, S)` as a reference stratification over the heights
    /// of the bed `bathymetry`: linear between samples every 5 cm (as a
    /// run's mean profile is between its metres; the fixtures start in the
    /// reference itself, so its distance from `profile`, ≈ 1e-4 of the
    /// profile's range, is no departure from rest).
    /// Probe (TODO P1.3): `DGRS_ROUTES` gives a gate's physics, which has
    /// no reference of its own, the reference `profile` (`(T, S)` at a
    /// height): `0` with the σ-pairs (the control), `1` with the pairs at
    /// equal heights (the routes), `3` with the routes' climbs in the
    /// vertical scheme besides. Unset, the physics as the gate has it.
    macro_rules! probed_routes {
        ($physics:expr, $profile:expr) => {{
            use crate::solver::rhs::PressureGradientForm;
            let physics = $physics;
            match std::env::var("DGRS_ROUTES")
                .ok()
                .and_then(|v| v.parse::<u8>().ok())
            {
                None => physics,
                Some(routes) => {
                    let reference = Arc::new(sampled_reference(&physics.bathymetry, $profile));
                    let form = if routes != 0 {
                        PressureGradientForm::EqualHeights
                    } else {
                        PressureGradientForm::SigmaPairs
                    };
                    physics
                        .with_reference_profile(reference)
                        .with_pressure_gradient(form)
                        .with_net_vertical_flux(routes == 3)
                }
            }
        }};
    }

    fn sampled_reference(
        bathymetry: &Bathymetry2D,
        profile: impl Fn(f64) -> (f64, f64),
    ) -> TracerReferenceProfile {
        let deepest = bathymetry.data.iter().copied().fold(0.0, f64::min);
        let highest = bathymetry.data.iter().copied().fold(0.0, f64::max);
        let (bottom, top) = (deepest - 1.0, highest + 1.0);
        let n = ((top - bottom) / 0.05).ceil() as usize + 1;
        TracerReferenceProfile::from_fn(bottom, top, n, profile)
    }

    /// [`channel_at_rest`] with a cliff: the bed falls from 15 to 300 m inside
    /// element 3 (a `tanh` step), so every σ-level of that element spans most
    /// of the water column, and its pairs of nodes straddle whatever the
    /// density does in between. The largest layer speed after `hours`.
    fn cliff_at_rest(rho: impl Fn(f64) -> f64 + Copy, hours: f64) -> f64 {
        channel_at_rest(|x| step_bed(x, 3, -300.0, -15.0), None, rho, &[hours])[0]
    }

    /// Probe (TODO P1.3): the pycnocline at rest around land inside one
    /// element of a 6 × 6 basin of 200 m P2 elements, smoothed like Frøya
    /// (`ElementSlopeBound::for_pycnocline(19)` between columns that are not
    /// thin), constant mixing, no limiter: an islet, a spit ending in the
    /// element, a spit between deep and shallow water (the coastline mesh's
    /// element 8722 grew with e-folding ≈ 40 min), a land corner. The
    /// largest speed at 6 and 12 h and the e-folding between.
    #[test]
    #[ignore = "probe: shore elements in 2D"]
    fn probe_shore_elements_2d() {
        let pycnocline = |z: f64| RHO0 + 1.0 - ((z + 15.0) / 4.0).tanh() - 4e-4 * z;
        let bound = Some(ElementSlopeBound::for_pycnocline(19.0));
        let ridge = |x: f64, y: f64| {
            (-((x - 500.0) / 40.0).powi(2)).exp() * 0.5 * (1.0 - ((y - 500.0) / 40.0).tanh())
        };
        let shallow_east = |x: f64| -30.0 + 27.0 * 0.5 * (1.0 + ((x - 500.0) / 40.0).tanh());
        type Bed<'a> = &'a dyn Fn(f64, f64) -> f64;
        let cases: [(&str, Bed); 4] = [
            ("islet", &|x, y| {
                -30.0 + 32.0 * (-((x - 500.0).powi(2) + (y - 500.0).powi(2)) / 2500.0).exp()
            }),
            ("spit", &|x, y| -30.0 + 32.0 * ridge(x, y)),
            ("spit, shallow east", &|x, y| {
                let base = shallow_east(x);
                base + (2.0 - base) * ridge(x, y)
            }),
            ("corner", &|x, y| {
                let land = 0.25
                    * (1.0 - ((x - 500.0) / 60.0).tanh())
                    * (1.0 - ((y - 500.0) / 60.0).tanh());
                -30.0 + 32.0 * land
            }),
        ];
        let only = std::env::var("DGRS_PROBE").unwrap_or_default();
        for (name, bed) in cases {
            if !only.is_empty() && !only.split(',').any(|o| name.starts_with(o)) {
                continue;
            }
            let mut mesh = Mesh2D::uniform_rectangle(0.0, 1200.0, 0.0, 1200.0, 6, 6);
            // DGRS_DISTORT=a: interior vertices moved by up to a (m), general
            // quadrilaterals as on the coastline mesh
            if let Some(a) = std::env::var("DGRS_DISTORT")
                .ok()
                .and_then(|a| a.parse::<f64>().ok())
            {
                let tau = std::f64::consts::TAU;
                for v in &mut mesh.vertices {
                    let [x, y] = *v;
                    let bump = (tau * x / 1200.0).sin() * (tau * y / 1200.0).sin();
                    let wiggle = (3.0 * tau * x / 1200.0).sin() * (2.0 * tau * y / 1200.0).cos();
                    *v = [x + a * bump, y + a * (0.7 * wiggle - 0.5 * bump)];
                }
            }
            let (speeds, at) = basin_at_rest(mesh, bed, bound, pycnocline, &[6.0, 12.0], 30.0);
            let efold = 6.0 / (speeds[1] / speeds[0]).ln();
            println!(
                "PROBE {name}: {:.2e} → {:.2e} m/s (6 → 12 h), e-folding {efold:.1} h, element {at}",
                speeds[0], speeds[1]
            );
        }
    }

    /// Calibration probe for the straddle bound: steps inside one element
    /// with straddle numbers S (pycnocline band 11–19 m) under the pycnocline
    /// of [`a_pycnocline_over_a_cliff_stays_at_rest`]; the largest speed at
    /// 12 and 48 h and the e-folding between.
    #[test]
    #[ignore = "probe: calibration of the straddle bound"]
    fn probe_straddle_steps() {
        let pycnocline = |z: f64| RHO0 + 1.0 - ((z + 15.0) / 4.0).tanh() - 4e-4 * z;
        let (top, bottom) = (11.0_f64, 19.0_f64);
        let straddle = |s: f64, d: f64| {
            if d <= top {
                0.0
            } else {
                (bottom / s.max(0.0)).min(1.0) * (d - s.max(0.0)) / (bottom - top)
            }
        };
        // (shallow elevation, deep elevation)
        let cases = [
            (-15.0, -19.0),
            (-15.0, -23.0),
            (-15.0, -27.0),
            (-15.0, -31.0),
            (-15.0, -39.0),
            (-60.0, -80.0),
            (-60.0, -100.0),
            (-60.0, -140.0),
            (-5.0, -13.0),
            (-5.0, -17.0),
            (-5.0, -21.0),
            (5.0, -12.0),
            (5.0, -16.0),
            (5.0, -20.0),
            (5.0, -27.0),
        ];
        // DGRS_STRADDLE="shallow:deep,…" (elevations) and DGRS_STRADDLE_HOURS
        // override the cases and the last hour
        let custom: Vec<(f64, f64)> = std::env::var("DGRS_STRADDLE")
            .unwrap_or_default()
            .split(',')
            .filter_map(|c| {
                let (s, d) = c.split_once(':')?;
                Some((s.parse().ok()?, d.parse().ok()?))
            })
            .collect();
        let last: f64 = std::env::var("DGRS_STRADDLE_HOURS")
            .ok()
            .and_then(|h| h.parse().ok())
            .unwrap_or(48.0);
        let cases = if custom.is_empty() {
            cases.to_vec()
        } else {
            custom
        };
        for (shallow, deep) in cases {
            let speeds = channel_at_rest(
                |x| step_bed(x, 3, deep, shallow),
                None,
                pycnocline,
                &[12.0, last],
            );
            let efold = (last - 12.0) / (speeds[1] / speeds[0]).ln();
            println!(
                "PROBE {:5.1} → {:6.1} m: S {:.2}, {:.2e} → {:.2e} m/s, e-folding {:.1} h",
                -shallow,
                -deep,
                straddle(-shallow, -deep),
                speeds[0],
                speeds[1],
                efold
            );
        }
    }

    /// A bed (elevation) of `left` left of element `k` of 1 km and `right`
    /// right of it, joined by a `tanh` step inside that element.
    fn step_bed(x: f64, k: usize, left: f64, right: f64) -> f64 {
        let t = (x / 1000.0 - k as f64).clamp(0.0, 1.0);
        right + (left - right) * 0.5 * (1.0 - (8.0 * (t - 0.5)).tanh())
    }

    /// The cliff with N² constant (0.01 kg/m⁴): round-off stays round-off.
    /// The split-form advection conserves the tracer variance besides the
    /// energy, and for a linear profile energy plus a multiple of the
    /// variance has its minimum at rest (TODO P1.3).
    #[test]
    fn constant_stratification_over_a_cliff_stays_at_rest() {
        let speed = cliff_at_rest(|z| RHO0 - 0.01 * z, 6.0);
        // Measured 1.8e-11 m/s
        assert!(speed < 1e-9, "the cliff spun up {speed:.3e} m/s");
    }

    /// TODO P1.3 gate: the cliff under a pycnocline (2 kg/m³ across ≈ 8 m at
    /// 15 m depth, 4e-4 kg/m⁴ above and below), the bed not smoothed. Where
    /// a σ-level crosses the pycnocline between two nodes of one element,
    /// the pair's chord is far steeper than the stratification at either
    /// node. The σ-pairs scheme of the full density has no conserved
    /// functional with its minimum at rest there, and round-off grew with an
    /// e-folding of 47 min (2.3e-8 m/s after 6 h when the gate was written;
    /// on the Frøya bed ≈ 15 min). About the reference profile the scheme
    /// conserves a pseudo-energy to first order
    /// (`Hydrostatic3D::with_reference_profile`): measured 1.4e-12 m/s.
    #[test]
    fn a_pycnocline_over_a_cliff_stays_at_rest() {
        let speed = cliff_at_rest(|z| RHO0 + 1.0 - ((z + 15.0) / 4.0).tanh() - 4e-4 * z, 6.0);
        assert!(speed < 1e-9, "the cliff spun up {speed:.3e} m/s");
    }

    /// TODO P1.3 gate: the pycnocline over beds that are not smoothed, each
    /// step inside one 1 km element, for two days: the 15 → 300 m cliff,
    /// 0.5 m of water beside 150 m, land beside 300 m of water (a shore
    /// element with dry nodes), and 15 → 60 m (a third of the cliff, which
    /// the σ-pairs scheme of the full density grew with an e-folding of
    /// 1.8 h; the cliff and the shallows it blew up within 48 h). Round-off
    /// stays round-off: measured ≤ 9.3e-12 m/s at 48 h.
    #[test]
    fn a_pycnocline_over_unsmoothed_steps_stays_at_rest_for_two_days() {
        let pycnocline = |z: f64| RHO0 + 1.0 - ((z + 15.0) / 4.0).tanh() - 4e-4 * z;
        for (name, left, right) in [
            ("cliff", -300.0, -15.0),
            ("shallows", -150.0, -0.5),
            ("shore", -300.0, 5.0),
            ("step", -60.0, -15.0),
        ] {
            let speed =
                channel_at_rest(|x| step_bed(x, 3, left, right), None, pycnocline, &[48.0])[0];
            println!("unsmoothed {name}: {speed:.2e} m/s after 48 h");
            assert!(
                speed < 1e-9,
                "the unsmoothed {name} spun up {speed:.3e} m/s"
            );
        }
    }

    /// TODO P1.3 gate: the step the model picks holds the reference over
    /// the unsmoothed cliff. About a reference the scheme carries in full
    /// the frequency `N |∇_σ z|` of a stratification displaced along a
    /// sloping level (the chords of the full-density scheme carried less of
    /// it): the 15 → 300 m cliff holds SSP-RK3 at steps of 36 and 60 s and
    /// blows up at 72 s, where the full-density scheme ran at 180 s (and
    /// grew its round-off). [`Hydrostatic3D::compute_dt_ssp`] bounds it
    /// ([`TimeStepLimits::sloping_levels`]) at
    /// [`Hydrostatic3D::SLOPING_LEVEL_MARGIN`] of the scheme's reach along
    /// the imaginary axis over the cliff element's measured frequency,
    /// whatever the Courant number, where advection and the internal waves
    /// allow 111 s at Courant number 1 (161 s with the WKB speed of before
    /// 2026-11-30); the local steps take it
    /// too. No such bound without a reference. At the model's step the rest
    /// state holds with either scheme (2 h here).
    #[test]
    fn the_models_step_holds_the_reference_over_a_cliff() {
        let pycnocline = |z: f64| RHO0 + 1.0 - ((z + 15.0) / 4.0).tanh() - 4e-4 * z;
        let mesh = || Mesh2D::uniform_rectangle(0.0, 8000.0, 0.0, 1000.0, 8, 1);
        let bed = |x: f64, _| step_bed(x, 3, -300.0, -15.0);
        let (physics, rest) = basin_physics(mesh(), bed, None, pycnocline);
        let mut bounds = [0.0; 2];
        for (scheme, bound_dt) in [SspScheme::Rk3, SspScheme::Rk43]
            .into_iter()
            .zip(&mut bounds)
        {
            let limits = physics.time_step_limits(&rest, 1.0, scheme);
            let bound = limits.sloping_levels;
            assert_eq!(bound.element, 3, "the cliff's element binds");
            assert!(limits.advection.dt > 100.0, "{:?}", limits.advection);
            let dt = physics.compute_dt_ssp(&rest, 1.0, scheme);
            assert_eq!(dt, bound.dt, "the model's step is the bound");
            let mut steps = vec![0.0; rest.n_elements];
            physics.element_steps_into(&rest, 1.0, scheme, &mut steps);
            assert_eq!(steps[3], bound.dt, "the cliff's own step");
            assert!(steps[0] > 100.0, "the flat bed's step {} s", steps[0]);

            let speed = basin_at_rest_with(scheme, mesh(), bed, None, pycnocline, &[2.0], dt).0[0];
            println!("{scheme:?}: {speed:.3e} m/s after 2 h at the model's {dt:.2} s");
            assert!(
                speed < 1e-9,
                "{scheme:?}: the cliff spun up {speed:.3e} m/s at {dt} s"
            );
            *bound_dt = bound.dt;
        }
        // SSP-RK3 below the 60 s that hold and well above the 27.4 s of
        // `ω Δt ≤ 1` with the pairs' bound; SSP-RK(4,3) by its longer reach
        let [rk3, rk43] = bounds;
        assert!((40.0..60.0).contains(&rk3), "SSP-RK3's bound {rk3} s");
        let reach = SspScheme::Rk43.imaginary_axis_limit() / SspScheme::Rk3.imaginary_axis_limit();
        assert!(
            (rk43 / rk3 - reach).abs() < 1e-12,
            "{rk43} s against {rk3} s"
        );

        let plain = physics.without_reference_profile();
        let limits = plain.time_step_limits(&rest, 1.0, SspScheme::Rk3);
        assert_eq!(limits.sloping_levels.dt, f64::INFINITY);
        assert!(plain.compute_dt(&rest, 1.0) > 100.0);
    }

    /// TODO P1.3 gate: with the pairs at equal heights the step's bound on
    /// the sloping levels is the routes' own frequency
    /// (`ReferenceFields::route_frequency`), not the direct pairs'. Over the
    /// 15 → 300 m cliff the routes' frequency is 0.068 of the pairs' (the
    /// hops are a layer apart at most where a direct pair's ends are 285 m
    /// apart): the sloping levels allow SSP-RK3 664 s where the direct pairs
    /// allow 45 s, so advection and the internal waves set the model's step
    /// (111 s), and the rest state holds at it with either scheme (6 h
    /// here; `probe_sloping_level_step` holds it to 2.5 times the direct
    /// pairs' reach, 134 s, where the direct pairs give NaN at 1.3 times).
    #[test]
    fn the_models_step_with_the_routes_is_advections_and_holds_the_reference_over_a_cliff() {
        use crate::solver::rhs::PressureGradientForm;
        let pycnocline = |z: f64| RHO0 + 1.0 - ((z + 15.0) / 4.0).tanh() - 4e-4 * z;
        let mesh = || Mesh2D::uniform_rectangle(0.0, 8000.0, 0.0, 1000.0, 8, 1);
        let bed = |x: f64, _| step_bed(x, 3, -300.0, -15.0);
        let (pairs, rest) = basin_physics(mesh(), bed, None, pycnocline);
        let routes = basin_physics(mesh(), bed, None, pycnocline)
            .0
            .with_pressure_gradient(PressureGradientForm::EqualHeights)
            .with_mass_flux_head(true);
        let frequencies = routes.sloping_frequencies(&rest)[3];
        let (pair, route) = (
            frequencies.pairs.expect("the cliff's element"),
            frequencies.routes.expect("the cliff's element"),
        );
        println!("the cliff's element: {frequencies:?}");
        assert!(
            route < 0.1 * pair && route > 0.03 * pair,
            "the routes' frequency {route:.4e} 1/s, the direct pairs' {pair:.4e}"
        );
        for scheme in [SspScheme::Rk3, SspScheme::Rk43] {
            let direct = pairs.time_step_limits(&rest, 1.0, scheme).sloping_levels.dt;
            let limits = routes.time_step_limits(&rest, 1.0, scheme);
            let dt = routes.compute_dt_ssp(&rest, 1.0, scheme);
            println!(
                "{scheme:?}: the sloping levels allow {:.2} s with the routes ({direct:.2} s \
                 with the direct pairs), the model's step {dt:.2} s",
                limits.sloping_levels.dt
            );
            // The bound is the routes' frequency: SLOPING_LEVEL_MARGIN of
            // the scheme's reach over it
            let reach = Physics::SLOPING_LEVEL_MARGIN * scheme.imaginary_axis_limit();
            assert!(
                (limits.sloping_levels.dt * route / reach - 1.0).abs() < 1e-12,
                "{:?} against the routes' {route:.4e} 1/s",
                limits.sloping_levels
            );
            assert!(limits.sloping_levels.dt > 10.0 * direct);
            assert!(
                dt == limits.advection.dt && dt > 100.0 && dt < limits.sloping_levels.dt,
                "the model's step {dt} s is not advection's: {limits:?}"
            );
            let mut state = rest.clone();
            let mut integrator = ModeSplitIntegrator::new().with_baroclinic_scheme(scheme);
            for n in 0..(6.0 * 3600.0 / dt).round() as usize {
                routes.update_density(&mut state);
                integrator.step(&mut state, &routes, dt, n as f64 * dt);
                routes.post_process(&mut state);
            }
            let speed = max_or_nan(state.u.iter().zip(&state.v).map(|(u, v)| u.hypot(*v)));
            println!("{scheme:?}: {speed:.3e} m/s after 6 h at the model's {dt:.2} s");
            assert!(
                speed < 1e-9,
                "{scheme:?}: the cliff spun up {speed:.3e} m/s at {dt} s with the routes"
            );
        }
    }

    /// TODO P1.3 gate (from the review of 2026-11-21): a state that is the
    /// reference plus a uniform offset is at rest too. The trapezoid rule's
    /// force of a uniform anomaly is zero, and it is no displacement of the
    /// stratification ([`ReferenceFields::set_displacements`] measures the
    /// displacement with the stratification's residual about each column's
    /// line in `z`). With the displacement as the plain projection of the
    /// anomaly on the stratification, 0.5 °C off the reference drove
    /// 0.21 m/s within 15 min over the unsmoothed 15 → 300 m cliff and
    /// 3.7e-2 m/s within the hour on the terrace of the smoothed Frøya bed.
    /// An hour over the cliff (measured 1.2e-12 m/s) and half an hour on the
    /// terrace (1.5e-12 m/s).
    ///
    /// An offset linear in `z` (3 °C over the cliff's 300 m) is no
    /// displacement either, but its force is not exactly zero: the
    /// pressure's mean over a column is the anomaly's first moment by the
    /// midpoint rule (the partner of the layers' rise with the free
    /// surface), second order for such an anomaly, a depth-mean force that
    /// is a gradient. Measured 1.2e-4 m/s after the hour, the adjustment of
    /// the free surface to it.
    #[test]
    fn an_offset_from_the_reference_stays_at_rest() {
        let pycnocline = |z: f64| RHO0 + 1.0 - ((z + 15.0) / 4.0).tanh() - 4e-4 * z;
        type Offset = fn(f64) -> f64;
        let offsets: [(&str, Offset, f64); 2] = [
            ("uniform", |_| -0.5, 1e-9),
            ("linear in z", |z| 0.5 + 0.01 * z, 1e-3),
        ];
        let run = |physics: &Physics, mut state: Solution3D, offset: Offset, dt: f64, steps| {
            let (nl, sigma) = (state.n_levels, physics.sigma.clone());
            for idx in 0..state.n_elements * state.n_nodes {
                let eta = state.eta.data[idx];
                let depth = eta - physics.bathymetry.data[idx];
                for (l, &s) in sigma.sigma_rho().iter().enumerate() {
                    state.temp[idx * nl + l] += offset(eta + s * depth);
                }
            }
            let mut integrator = ModeSplitIntegrator::new();
            for n in 0..steps {
                physics.update_density(&mut state);
                integrator.step(&mut state, physics, dt, n as f64 * dt);
                physics.post_process(&mut state);
            }
            max_or_nan(state.u.iter().zip(&state.v).map(|(u, v)| u.hypot(*v)))
        };
        for (name, offset, bound) in offsets {
            let mesh = Mesh2D::uniform_rectangle(0.0, 8000.0, 0.0, 1000.0, 8, 1);
            let bed = |x: f64, _| step_bed(x, 3, -300.0, -15.0);
            let (physics, state) = basin_physics(mesh, bed, None, pycnocline);
            let speed = run(&physics, state, offset, 36.0, 100);
            println!("the cliff, {name} offset: {speed:.2e} m/s after 1 h");
            assert!(speed < bound, "the cliff, {name} offset: {speed:.3e} m/s");
        }
        let (physics, state) = terrace_patch_physics(None);
        let speed = run(&physics, state, offsets[0].1, 5.0, 360);
        println!("the terrace, uniform offset: {speed:.2e} m/s after 0.5 h");
        assert!(speed < 1e-9, "the terrace, uniform offset: {speed:.3e} m/s");
    }

    /// Probe (TODO P1.3): a seiche over the unsmoothed 15 → 300 m cliff, the
    /// flow the gates at rest do not have. The free surface starts tilted by
    /// `DGRS_TILT` (0.2 m end to end, a cosine), the tracers at rest in the
    /// reference at their levels; steps of `DGRS_DT` (20 s) to the hours
    /// `DGRS_HOURS` ("1,3,6,12"). Prints the largest layer speed, the largest
    /// departure of T from the reference at the node's height, and the
    /// change of the heat content.
    #[test]
    #[ignore = "probe: a seiche over the unsmoothed cliff"]
    fn probe_seiche_over_a_cliff() {
        let pycnocline = |z: f64| RHO0 + 1.0 - ((z + 15.0) / 4.0).tanh() - 4e-4 * z;
        let mesh = Mesh2D::uniform_rectangle(0.0, 8000.0, 0.0, 1000.0, 8, 1);
        let bed = |x: f64, _| step_bed(x, 3, -300.0, -15.0);
        let (physics, mut state) = basin_physics(mesh, bed, None, pycnocline);
        let reference = physics.reference_profile().expect("a reference").clone();
        let (nn, nl) = (state.n_nodes, state.n_levels);
        let tilt = env_or("DGRS_TILT", 0.2);
        let sigma = physics.sigma.clone();
        for k in 0..state.n_elements {
            for i in 0..nn {
                let (r, s) = (physics.ops.nodes_r[i], physics.ops.nodes_s[i]);
                let [x, _] = physics
                    .mesh
                    .reference_to_physical(ElementIndex::new(k), r, s);
                let idx = k * nn + i;
                let eta = 0.5 * tilt * (std::f64::consts::PI * x / 8000.0).cos();
                state.eta.data[idx] = eta;
                let depth = eta - physics.bathymetry.data[idx];
                for (l, &s) in sigma.sigma_rho().iter().enumerate() {
                    (state.temp[idx * nl + l], state.salt[idx * nl + l]) =
                        reference.at(eta + s * depth);
                }
            }
        }
        physics.update_density(&mut state);
        let heat = |state: &Solution3D| -> f64 {
            (0..state.n_elements * nn)
                .map(|idx| {
                    let depth = state.eta.data[idx] - physics.bathymetry.data[idx];
                    let mass = physics.geom.node_mass(idx / nn, idx % nn);
                    (0..nl)
                        .map(|l| mass * depth * sigma.d_sigma()[l] * state.temp[idx * nl + l])
                        .sum::<f64>()
                })
                .sum()
        };
        let initial = heat(&state);
        let dt = env_or("DGRS_DT", 20.0);
        let hours: Vec<f64> = std::env::var("DGRS_HOURS")
            .unwrap_or_else(|_| "1,3,6,12".into())
            .split(',')
            .filter_map(|h| h.parse().ok())
            .collect();
        let mut integrator = ModeSplitIntegrator::new();
        let mut n = 0;
        for until in hours {
            while (n as f64) < (until * 3600.0 / dt).round() {
                physics.update_density(&mut state);
                integrator.step(&mut state, &physics, dt, n as f64 * dt);
                physics.post_process(&mut state);
                n += 1;
            }
            let speed = max_or_nan(state.u.iter().zip(&state.v).map(|(u, v)| u.hypot(*v)));
            let departure = max_or_nan((0..state.n_elements * nn * nl).map(|c| {
                let idx = c / nl;
                let eta = state.eta.data[idx];
                let z = eta + sigma.sigma_rho()[c % nl] * (eta - physics.bathymetry.data[idx]);
                (state.temp[c] - reference.at(z).0).abs()
            }));
            println!(
                "seiche over the cliff, {until} h: largest speed {speed:.3e} m/s, |T − T̄(z)| \
                 {departure:.3e} °C, heat {:+.2e} of itself",
                heat(&state) / initial - 1.0
            );
        }
    }

    /// Probe (TODO P1.3): the bounds on the step over the unsmoothed steps
    /// and on the terrace fixture, at Courant number 1.
    #[test]
    #[ignore = "probe: the step's bounds on the P1.3 fixtures"]
    fn probe_step_bounds() {
        let pycnocline = |z: f64| RHO0 + 1.0 - ((z + 15.0) / 4.0).tanh() - 4e-4 * z;
        for (name, left, right) in [
            ("cliff", -300.0, -15.0),
            ("shallows", -150.0, -0.5),
            ("shore", -300.0, 5.0),
            ("step", -60.0, -15.0),
        ] {
            let mesh = Mesh2D::uniform_rectangle(0.0, 8000.0, 0.0, 1000.0, 8, 1);
            let bed = |x: f64, _| step_bed(x, 3, left, right);
            let (physics, rest) = basin_physics(mesh, bed, None, pycnocline);
            for scheme in [SspScheme::Rk3, SspScheme::Rk43] {
                let limits = physics.time_step_limits(&rest, 1.0, scheme);
                println!("{name}, {scheme:?}: {limits:?}");
            }
        }
        let (physics, rest) = terrace_patch_physics(None);
        for scheme in [SspScheme::Rk3, SspScheme::Rk43] {
            let limits = physics.time_step_limits(&rest, 1.0, scheme);
            println!("terrace, {scheme:?}: {limits:?}");
        }
        // What the bounds cost beside a step, where no element's frequency
        // is measured (Courant number 1) and where every steep one's is
        // (a Courant number that lets the sloping levels set the step)
        for cfl in [1.0, 40.0] {
            let calls = 200;
            let start = std::time::Instant::now();
            let mut dt = 0.0;
            for _ in 0..calls {
                dt = std::hint::black_box(physics.compute_dt_ssp(&rest, cfl, SspScheme::Rk43));
            }
            let bounds = start.elapsed().as_secs_f64() / calls as f64;
            let mut state = rest.clone();
            let mut integrator = ModeSplitIntegrator::new().with_baroclinic_scheme(SspScheme::Rk43);
            let steps = 20;
            let start = std::time::Instant::now();
            for n in 0..steps {
                physics.update_density(&mut state);
                integrator.step(&mut state, &physics, 5.0, n as f64 * 5.0);
                physics.post_process(&mut state);
            }
            let step = start.elapsed().as_secs_f64() / steps as f64;
            println!(
                "terrace, Courant number {cfl}: the bounds take {:.1} µs ({dt:.2} s), a step \
                 {:.1} µs: {:.2} %",
                1e6 * bounds,
                1e6 * step,
                100.0 * bounds / step
            );
        }
    }

    /// Probe (TODO P1.3): where the rest state over the 15 → 300 m cliff
    /// stops holding, as a share of the scheme's reach along the imaginary
    /// axis over the cliff element's measured frequency (the model takes
    /// [`Hydrostatic3D::SLOPING_LEVEL_MARGIN`] of it).
    #[test]
    #[ignore = "probe: the largest step that holds the reference over the cliff"]
    fn probe_sloping_level_step() {
        let pycnocline = |z: f64| RHO0 + 1.0 - ((z + 15.0) / 4.0).tanh() - 4e-4 * z;
        let mesh = || Mesh2D::uniform_rectangle(0.0, 8000.0, 0.0, 1000.0, 8, 1);
        // DGRS_SLICE=left:right: another step inside the element (m);
        // DGRS_SHARES: the shares of the reach to run
        let spec = std::env::var("DGRS_SLICE").unwrap_or_else(|_| "-300:-15".into());
        let (left, right) = spec.split_once(':').expect("DGRS_SLICE left:right");
        let (left, right): (f64, f64) = (left.parse().unwrap(), right.parse().unwrap());
        let bed = move |x: f64, _| step_bed(x, 3, left, right);
        let hours: f64 = env_or("DGRS_HOURS", 6.0);
        let shares: Vec<f64> = std::env::var("DGRS_SHARES")
            .unwrap_or_else(|_| "0.85,0.95,1.0,1.05,1.15,1.3".into())
            .split(',')
            .filter_map(|s| s.parse().ok())
            .collect();
        {
            let (physics, rest) = basin_physics(mesh(), bed, None, pycnocline);
            for (k, f) in physics.sloping_frequencies(&rest).iter().enumerate() {
                println!("element {k}: {f:?}");
            }
        }
        for scheme in [SspScheme::Rk3, SspScheme::Rk43] {
            let (physics, rest) = basin_physics(mesh(), bed, None, pycnocline);
            let limits = physics.time_step_limits(&rest, 1.0, scheme);
            let reach = limits.sloping_levels.dt / Physics::SLOPING_LEVEL_MARGIN;
            println!(
                "{scheme:?}: the model's step {:.2} s, the scheme's reach {reach:.2} s \
                 (frequency {:.4e} 1/s); {limits:?}",
                limits.sloping_levels.dt,
                scheme.imaginary_axis_limit() / reach
            );
            for &share in &shares {
                let dt = share * reach;
                let run = std::panic::catch_unwind(|| {
                    basin_at_rest_with(scheme, mesh(), bed, None, pycnocline, &[hours], dt).0[0]
                });
                match run {
                    Ok(speed) => println!(
                        "{scheme:?}, {share} of the reach ({dt:.2} s): {speed:.3e} m/s at {hours} h"
                    ),
                    Err(_) => println!("{scheme:?}, {share} of the reach ({dt:.2} s): stopped"),
                }
            }
        }
    }

    /// TODO P1.3 gate, the property the gates above stand on: the
    /// pseudo-energy of a departure from rest in the reference stratification
    /// (kinetic energy, the free surface's, and `½ g ρ′²/Γ`;
    /// [`EnergyCoordinates`]) does not grow, over the unsmoothed 15 → 300 m
    /// cliff. A random departure of every field (1e-6 in the state's units
    /// at most), an hour of 36 s steps: the pseudo-energy after every step
    /// is at most the one before (but for the splitting's round-off-sized
    /// exchanges), and it only falls, by the vertical viscosity and the
    /// barotropic fluxes' dissipation. The σ-pairs scheme of the full density
    /// multiplied this norm by up to 4.6 over the hour (a pair of modes with
    /// an e-folding of 47 min).
    #[test]
    fn the_pseudo_energy_of_a_departure_from_rest_does_not_grow_over_a_cliff() {
        let pycnocline = |z: f64| RHO0 + 1.0 - ((z + 15.0) / 4.0).tanh() - 4e-4 * z;
        let mesh = Mesh2D::uniform_rectangle(0.0, 8000.0, 0.0, 1000.0, 8, 1);
        let bed = |x: f64, _| step_bed(x, 3, -300.0, -15.0);
        let (physics, rest) = basin_physics(mesh, bed, None, pycnocline);
        let tenths: Vec<f64> = (1..=10).map(|n| 0.1 * n as f64).collect();
        let (history, largest_rise) = pseudo_energy_history(&physics, &rest, 36.0, &tenths);
        let last = *history.last().expect("ten samples");
        assert!(
            last < 1.0,
            "the pseudo-energy rose to {last:.6} of its start over the hour"
        );
        assert!(
            largest_rise < 1e-6,
            "the pseudo-energy rose by {largest_rise:.2e} of itself over a step"
        );
    }

    /// Put the depth-mean flow of `physics` on a bed of its own: the layers'
    /// depth times `exp(rough·r)`, `r` from −1 to 1 at random (from the
    /// node's position, so alike at coincident nodes), with the layers'
    /// shores to a depth of `floor` if given
    /// ([`Bathymetry2D::share_shores`]). The range of the depths' ratio.
    fn roughen_flow_bed(physics: &mut Physics, rough: f64, floor: Option<f64>) -> (f64, f64) {
        let (mesh, ops, geom) = (&physics.mesh, &physics.ops, &physics.geom);
        let mut own = (*physics.bathymetry).clone();
        for (idx, b) in own.data.iter_mut().enumerate() {
            let (k, i) = (idx / ops.n_nodes, idx % ops.n_nodes);
            let at =
                mesh.reference_to_physical(ElementIndex::new(k), ops.nodes_r[i], ops.nodes_s[i]);
            let [x, y] = at.map(|x| (8.0 * x).round() as i64);
            let random = (x * 7919 + y * 104_729).rem_euclid(97) as f64 / 48.0 - 1.0;
            if *b < 0.0 {
                *b *= (rough * random).exp();
            }
        }
        own.compute_gradients(ops, geom);
        if let Some(floor) = floor {
            own.share_shores(mesh, ops, geom, &physics.bathymetry, floor);
        }
        let ratios = own.data.iter().zip(&physics.bathymetry.data);
        let range = ratios
            .filter(|(_, layers)| **layers < 0.0)
            .map(|(own, layers)| own / layers)
            .fold((f64::INFINITY, 0.0_f64), |(lo, hi), r| {
                (lo.min(r), hi.max(r))
            });
        physics.swe_physics.bathymetry = Some(Arc::new(own));
        range
    }

    /// TODO P1.3 gate: two beds have one energy ([`crate::time::mode_split`],
    /// "Two beds"). Water at rest under a pycnocline at 15 m, its layers over
    /// a gentle bed (60 ± 20 m) and its depth mean over one 0.37 to 2.7 times
    /// as deep from node to node, disturbed at random: the pseudo-energy
    /// falls with every step, as over one bed.
    ///
    /// Measured (2026-12-25): 0.483 of the start after an hour, over one bed
    /// and over two, and no step rises. With the exchange unscaled
    /// (`TwoBeds::exchange` 1) 56 of the 360 steps rise, by up to 6.3e-4,
    /// and from the third hour on it grows.
    #[test]
    fn a_pycnocline_at_rest_settles_over_two_beds() {
        let pycnocline = |z: f64| RHO0 + 1.0 - ((z + 15.0) / 4.0).tanh() - 4e-4 * z;
        let (nx, ny, dx) = (8, 4, 200.0);
        let length = nx as f64 * dx;
        let mesh = Mesh2D::uniform_rectangle(0.0, length, 0.0, ny as f64 * dx, nx, ny);
        let bed = |x: f64, _: f64| -60.0 + 20.0 * (std::f64::consts::TAU * x / length).cos();
        let (mut physics, rest) = basin_physics(mesh, bed, None, pycnocline);
        let hours = [0.1, 0.25, 0.5, 1.0];
        let (one, _) = pseudo_energy_history(&physics, &rest, 10.0, &hours);
        let (least, most) = roughen_flow_bed(&mut physics, 1.0, None);
        assert!(least < 0.4 && most > 2.6, "test regime: {least} to {most}");
        let (history, rise) = pseudo_energy_history(&physics, &rest, 10.0, &hours);
        println!("one bed {one:.3?}, two {history:.3?}, largest rise {rise:.1e}");
        assert!(
            rise < 1e-7,
            "the pseudo-energy rose by {rise:.2e} of itself"
        );
        assert!(
            history.windows(2).all(|pair| pair[1] < pair[0]),
            "the pseudo-energy does not fall: {history:?}"
        );
    }

    /// The 15 → 300 m cliff inside one element of the channel under a
    /// constant buoyancy frequency of 0.03 s⁻¹, with the pairs at equal
    /// heights (the routes), with the mass flux's head or without.
    fn linear_cliff_with_routes(head: bool) -> (Physics, Solution3D) {
        use crate::solver::rhs::PressureGradientForm;
        let linear = |z: f64| RHO0 * (1.0 - 0.03 * 0.03 / G * z);
        let mesh = Mesh2D::uniform_rectangle(0.0, 8000.0, 0.0, 1000.0, 8, 1);
        let bed = |x: f64, _| step_bed(x, 3, -300.0, -15.0);
        let (physics, rest) = basin_physics(mesh, bed, None, linear);
        let physics = physics
            .with_pressure_gradient(PressureGradientForm::EqualHeights)
            .with_mass_flux_head(head);
        (physics, rest)
    }

    /// TODO P1.3 gate (the review of 2026-12-09): the step's vertical bound
    /// takes the routes' climbs where the tracers' vertical scheme carries
    /// them (`Hydrostatic3D::with_net_vertical_flux`). A current of one
    /// speed over the depth, its transport `Dū` the same along a channel
    /// whose bed falls from 20 to 100 m over 8 km, follows the σ-levels: `Ω`
    /// is zero to round-off and bounds no step. With the pairs at equal
    /// heights the water hops at one height and climbs back to its level,
    /// and crosses the σ-surfaces at `ū |σ| ∂D/∂x`: with the climbs in the
    /// vertical scheme the bound is `Δσ D / (ū |σ| ∂D/∂x)` at the least over
    /// the layers, to the routes' discretisation (asserted: within 0.5 to
    /// 1.5 of it; measured in the test's output), and without them it stays
    /// `Ω`'s (asserted: over a day, which is the mutant too: the bound that
    /// leaves the climbs out).
    #[test]
    fn the_steps_vertical_bound_takes_the_routes_climbs() {
        use crate::solver::rhs::PressureGradientForm;
        let linear = |z: f64| RHO0 * (1.0 - 0.03 * 0.03 / G * z);
        let (slope, transport) = (0.01, 20.0);
        let limits = |net: bool| {
            let mesh = Mesh2D::uniform_rectangle(0.0, 8000.0, 0.0, 1000.0, 8, 1);
            let (physics, mut state) =
                basin_physics(mesh, |x, _| -(20.0 + slope * x), None, linear);
            let physics = physics
                .with_pressure_gradient(PressureGradientForm::EqualHeights)
                .with_net_vertical_flux(net);
            let nl = state.n_levels;
            for idx in 0..state.n_elements * state.n_nodes {
                let depth = state.eta.data[idx] - physics.bathymetry.data[idx];
                state.ubar.data[idx] = transport / depth;
                state.u[idx * nl..(idx + 1) * nl].fill(transport / depth);
            }
            physics.post_process(&mut state);
            let limits = physics.time_step_limits(&state, 2.0, SspScheme::Rk3);
            // The bound of water that follows the levels, at the layers'
            // centres
            let expected = state
                .eta
                .data
                .iter()
                .zip(&physics.bathymetry.data)
                .flat_map(|(eta, bed)| {
                    let depth = eta - bed;
                    let sigma = &physics.sigma;
                    sigma
                        .sigma_rho()
                        .iter()
                        .zip(sigma.d_sigma())
                        .map(move |(s, ds)| ds * depth / (transport / depth * s.abs() * slope))
                })
                .fold(f64::INFINITY, f64::min);
            (limits.vertical, expected)
        };
        let (with_climbs, expected) = limits(true);
        let (omega_alone, _) = limits(false);
        println!(
            "the vertical bound: {:.2} s with the climbs (element {}; {expected:.2} s for water along the levels), {:.3e} s of Ω alone",
            with_climbs.dt, with_climbs.element, omega_alone.dt
        );
        assert!(
            omega_alone.dt > 86400.0,
            "test regime: Ω bounds the step of a current along the levels, {omega_alone:?}"
        );
        assert!(
            (0.5..1.5).contains(&(with_climbs.dt / expected)),
            "the vertical bound with the climbs is {:.2} s for the {expected:.2} s of water along the levels",
            with_climbs.dt
        );
    }

    /// TODO P1.3 gate (the second review, 2026-12-10): the step's vertical
    /// bound leaves out the climbs of an element that the stages put on the
    /// 2D kernel's subcells, where no scheme carries them. The transports
    /// that the bound is taken from know such an element by its thin columns
    /// alone, and the stages by a column under twice the thin depth
    /// (`Hydrostatic3D::subcell_depth`): in the 2 m seiche over the 2926
    /// patch that is not smoothed, one minute in, an element whose
    /// shallowest column is 0.149 m deep (thin depth 0.1 m) bound the step
    /// at 2.70 s, where the tightest element whose climbs are advected
    /// allows 3.89 s. Asserted on that state, against the same model
    /// without the climbs in the vertical scheme: every element on the
    /// subcells has the step it has without them, to the bit (the mutant:
    /// the bound as it was); there is such an element with no thin column;
    /// and off the subcells the climbs still bound some element.
    ///
    /// That is the scheme without the routes on the shore elements' own
    /// interfaces (`Hydrostatic3D::with_shore_routes` off). With them an
    /// element on the subcells has climbs that the tracers' vertical scheme
    /// carries, its interfaces', and the bound counts those (2026-12-10):
    /// on the same state they bound elements with a thin column and
    /// elements with none (their fluxes the central ones of the columns'
    /// transports: the bound's transports hold no pass), and off the
    /// subcells every element has the step it has without the shore
    /// routes, to the bit.
    #[test]
    fn the_steps_vertical_bound_leaves_out_the_elements_on_the_subcells() {
        use crate::solver::rhs::subcells::on_subcells;
        let options = || PatchOptions {
            shore: ShoreScheme::FirstOrder,
            equal_heights: true,
            ..PatchOptions::default()
        };
        let (routed, rest) = patch_physics(shore_patch(), None, options());
        let (physics, _) = patch_physics(shore_patch(), None, options());
        let physics = physics.with_shore_routes(false);
        let (control, _) = patch_physics(shore_patch(), None, options());
        let control = control.with_net_vertical_flux(false);
        let (ne, nn, nl) = (rest.n_elements, rest.n_nodes, rest.n_levels);

        // The 2 m seiche's start (`patch_seiche`)
        let reference = physics.reference_profile().cloned().expect("a reference");
        let x_of = |idx: usize| {
            let (r, s) = (physics.ops.nodes_r[idx % nn], physics.ops.nodes_s[idx % nn]);
            physics
                .mesh
                .reference_to_physical(ElementIndex::new(idx / nn), r, s)[0]
        };
        let (x_min, x_max) = (0..ne * nn)
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), idx| {
                (lo.min(x_of(idx)), hi.max(x_of(idx)))
            });
        let mut state = rest.clone();
        for idx in 0..ne * nn {
            let level = (std::f64::consts::PI * (x_of(idx) - x_min) / (x_max - x_min)).cos();
            let bed = physics.bathymetry.data[idx];
            let eta = bed.max(level);
            state.eta.data[idx] = eta;
            for (l, &s) in physics.sigma.sigma_rho().iter().enumerate() {
                (state.temp[idx * nl + l], state.salt[idx * nl + l]) =
                    reference.at(eta + s * (eta - bed));
            }
        }
        physics.update_density(&mut state);
        physics.post_process(&mut state);
        let mut integrator = ModeSplitIntegrator::new();
        let dt = 5.0;
        for n in 0..12 {
            physics.update_density(&mut state);
            integrator.step(&mut state, &physics, dt, n as f64 * dt);
            physics.post_process(&mut state);
        }
        let mut other = state.clone();
        control.post_process(&mut other);

        let (mut with_climbs, mut without) = (vec![0.0; ne], vec![0.0; ne]);
        physics.element_steps_into(&state, 2.0, SspScheme::Rk3, &mut with_climbs);
        control.element_steps_into(&other, 2.0, SspScheme::Rk3, &mut without);
        let depth = |idx: usize| state.eta.data[idx] - physics.bathymetry.data[idx];
        let (thin, subcell_depth) = (physics.min_column_depth, physics.subcell_depth());
        let (mut between, mut bound_off) = (0, 0);
        for k in 0..ne {
            let depths = (0..nn).map(|i| depth(k * nn + i));
            let shallowest = depths.clone().fold(f64::INFINITY, f64::min);
            if on_subcells(depths, subcell_depth) {
                between += usize::from(shallowest >= thin);
                assert_eq!(
                    with_climbs[k].to_bits(),
                    without[k].to_bits(),
                    "element {k} is on the subcells (shallowest column {shallowest:.3} m) and \
                     the climbs bound its step: {:.3} s for {:.3} s",
                    with_climbs[k],
                    without[k]
                );
            } else if with_climbs[k] < without[k] {
                bound_off += 1;
            }
        }
        let limits = physics.time_step_limits(&state, 2.0, SspScheme::Rk3);
        let e = limits.vertical.element;
        println!(
            "one minute of the 2 m seiche: the vertical bound {:.3} s (element {e}), advection {:.3} s; \
             {between} elements on the subcells without a thin column, {bound_off} off them bound by the climbs",
            limits.vertical.dt, limits.advection.dt
        );
        assert!(
            between > 0,
            "test regime: no element has its shallowest column between {thin} and {subcell_depth} m"
        );
        assert!(
            bound_off > 0,
            "the climbs bound no element off the subcells"
        );
        assert!(
            !on_subcells((0..nn).map(|i| depth(e * nn + i)), subcell_depth)
                && limits.vertical.dt < limits.advection.dt,
            "the vertical bound {:?} is not an element's off the subcells under advection's {:?}",
            limits.vertical,
            limits.advection
        );

        // With the shore routes: the elements on the subcells are bound by
        // their own interfaces' climbs
        let mut third = state.clone();
        routed.post_process(&mut third);
        let mut with_shore_routes = vec![0.0; ne];
        routed.element_steps_into(&third, 2.0, SspScheme::Rk3, &mut with_shore_routes);
        let (mut bound_thin, mut bound_between) = (0, 0);
        for k in 0..ne {
            let depths = (0..nn).map(|i| depth(k * nn + i));
            let shallowest = depths.clone().fold(f64::INFINITY, f64::min);
            if on_subcells(depths, subcell_depth) {
                assert!(
                    with_shore_routes[k] <= without[k],
                    "element {k}: {:.3} s with the shore routes' climbs, {:.3} s without",
                    with_shore_routes[k],
                    without[k]
                );
                if with_shore_routes[k] < without[k] {
                    if shallowest >= thin {
                        bound_between += 1;
                    } else {
                        bound_thin += 1;
                    }
                }
            } else {
                assert_eq!(
                    with_shore_routes[k].to_bits(),
                    with_climbs[k].to_bits(),
                    "element {k} is off the subcells"
                );
            }
        }
        let limits = routed.time_step_limits(&third, 2.0, SspScheme::Rk3);
        println!(
            "with the shore routes: the vertical bound {:.3} s (element {}); the climbs bound \
             {bound_thin} elements with a thin column and {bound_between} on the subcells without one",
            limits.vertical.dt, limits.vertical.element
        );
        assert!(
            bound_thin > 0 && bound_between > 0,
            "the shore routes' climbs bound {bound_thin} elements with a thin column and \
             {bound_between} without one"
        );
    }

    /// TODO P1.3 gate (2026-12-09): the implicit vertical advection
    /// (`Hydrostatic3D::with_implicit_vertical_advection`) takes the routes'
    /// climbs where the tracers' vertical scheme carries them
    /// (`Hydrostatic3D::with_net_vertical_flux`): it splits the tracers'
    /// volume, `Ω` with the climbs, beside `Ω`. A current of one speed over
    /// the depth (1.2 m/s at the most) crosses a cliff from 100 to 15 m
    /// inside one element of a walled channel, its transport falling to
    /// zero at the walls. It follows the σ-levels: `Ω` is small (an outflow
    /// Courant number of 0.06 in 60 s steps) and the climbs are the water
    /// through the σ-surfaces (0.81). Over ten minutes of such steps:
    ///
    /// - the split has an implicit part where the climbs call for one (15
    ///   columns at the most), and none with the climbs at their central
    ///   values, where it is `Ω`'s alone (the mutant: a split of `Ω` alone
    ///   with the climbs in the scheme);
    /// - the salt, uniform at the start, stays uniform (measured 6e-14),
    ///   and the volume, the heat and the salt keep their inventories
    ///   (1e-14): the explicit and the implicit part carry the one volume
    ///   between them (the mutant: the tracers relaxed with `Ω`'s implicit
    ///   part).
    ///
    /// T's range is not this gate's: without a limiter the current leaves
    /// it by 0.53 °C here, explicit or not (the Courant number is within
    /// the explicit scheme's reach, so the outcome is the same).
    #[test]
    fn the_implicit_vertical_advection_takes_the_routes_climbs() {
        let linear = |z: f64| RHO0 * (1.0 - 0.03 * 0.03 / G * z);
        let (shallow, deep) = (env_or("DGRS_SHALLOW", 15.0), env_or("DGRS_DEEP", 100.0));
        let (transport, length) = (env_or("DGRS_TRANSPORT", 20.0), 8000.0);
        let dt = env_or("DGRS_DT", 60.0);
        let minutes = env_or("DGRS_MINUTES", 10.0);
        let run = |net: bool, implicit: bool| {
            let mesh = Mesh2D::uniform_rectangle(0.0, length, 0.0, 1000.0, 8, 1);
            let (physics, mut state) =
                basin_physics(mesh, |x, _| step_bed(x, 3, -deep, -shallow), None, linear);
            let physics = physics.with_equal_heights(true).with_net_vertical_flux(net);
            let physics = if implicit {
                physics.with_implicit_vertical_advection(Default::default())
            } else {
                physics
            };
            let (nn, nl) = (state.n_nodes, state.n_levels);
            for idx in 0..state.n_elements * nn {
                let (r, s) = (physics.ops.nodes_r[idx % nn], physics.ops.nodes_s[idx % nn]);
                let x = physics
                    .mesh
                    .reference_to_physical(ElementIndex::new(idx / nn), r, s)[0];
                let depth = state.eta.data[idx] - physics.bathymetry.data[idx];
                let speed = transport * (std::f64::consts::PI * x / length).sin().powi(2) / depth;
                state.ubar.data[idx] = speed;
                state.u[idx * nl..(idx + 1) * nl].fill(speed);
            }
            physics.post_process(&mut state);
            let limits = physics.time_step_limits(&state, 2.0, SspScheme::Rk3);
            let reports = patch_seiche(&physics, &state, 0.0, dt, &[minutes], SspScheme::Rk3, 1.0);
            let stats = physics.take_implicit_advection_stats();
            (reports, stats, limits)
        };
        let (reports, stats, limits) = run(true, true);
        let (_, central, _) = run(false, true);
        let report = &reports[0];
        println!(
            "the level current in steps of {dt} s (bounds: vertical with the climbs {:.1} s, advection {:.1} s): \
             implicit in {} columns at the most (Courant number {:.2}; {} and {:.2} with the climbs central), \
             T {:.2e} °C and S {:.2e} outside, totals {:.1e} {:.1e} {:.1e}, current {:.3} m/s",
            limits.vertical.dt,
            limits.advection.dt,
            stats.columns,
            stats.largest_courant,
            central.columns,
            central.largest_courant,
            report.most_outside[0],
            report.most_outside[1],
            report.totals[0],
            report.totals[1],
            report.totals[2],
            report.current,
        );
        if std::env::var("DGRS_EXPLICIT").is_ok() {
            let (explicit, _, _) = run(true, false);
            println!(
                "explicit: T {:.2e} °C and S {:.2e} outside, totals {:.1e} {:.1e} {:.1e}",
                explicit[0].most_outside[0],
                explicit[0].most_outside[1],
                explicit[0].totals[0],
                explicit[0].totals[1],
                explicit[0].totals[2],
            );
        }
        let split = crate::physics::implicit_advection::ImplicitVerticalAdvection::default();
        assert!(
            central.largest_courant < 0.5 * split.courant_min
                && stats.largest_courant > 1.5 * split.courant_min,
            "test regime: outflow Courant numbers of {:.2} for Ω alone and {:.2} with the climbs \
             about the split's {:.2}",
            central.largest_courant,
            stats.largest_courant,
            split.courant_min
        );
        assert!(
            central.columns == 0 && stats.columns >= 10,
            "the split leaves the climbs out: {} columns for {} of Ω alone",
            stats.columns,
            central.columns
        );
        assert!(
            report.most_outside[1] < 1e-10,
            "the uniform salt is {:.2e} outside its value",
            report.most_outside[1]
        );
        assert!(
            report.totals.iter().all(|t| t.abs() < 1e-11),
            "the inventories changed: {:?}",
            report.totals
        );
    }

    /// TODO P1.3 gate, the routes' slow mode over a cliff. With the pairs at
    /// equal heights the rest state grew there: the layers carry shares of
    /// the dissipative part of the 2D mass flux at the element faces, whose
    /// work against the stratification's depth-mean pressure has no sign
    /// (`crate::solver::rhs::MassFluxHead`; the hour map's leading pair is
    /// 1.0796 under this stratification, 1.0172 under the summer
    /// pycnocline). With the mass flux's head the faces' rate is a square:
    /// the pseudo-energy of a random departure (1e-6) falls from sample to
    /// sample through 48 h of 36 s steps and rises over no step (measured
    /// 2026-12-10: 0.3041, 0.2502, 0.2237 and 0.2065 of its start at 12, 24,
    /// 36 and 48 h, no step above 1e-7; 0.3090, 0.2552, 0.2284 and 0.2111
    /// since 2026-12-23). The control is the same run without the head: it
    /// keeps more at every sample (0.3111, 0.2581, 0.2320, 0.2151).
    ///
    /// With HLL at the element faces the control turned around between 48
    /// and 60 h (0.2399, 0.2674; 1.25 at 96 h) and rose by up to 1.6e-3 of
    /// itself over a step. Since the faces no longer damp the shear at the
    /// surface waves' speed it falls through 192 h (0.1547), rising by no
    /// more than 1.6e-5 over a step: the mode took both.
    #[test]
    fn the_mass_fluxs_head_holds_the_routes_at_rest_over_a_cliff() {
        let hours = [12.0, 24.0, 36.0, 48.0];
        let (physics, rest) = linear_cliff_with_routes(true);
        let (history, rise) = pseudo_energy_history(&physics, &rest, 36.0, &hours);
        assert!(
            history.windows(2).all(|pair| pair[1] < pair[0]) && history[3] < 0.22,
            "with the head the pseudo-energy does not fall as measured: {history:?}"
        );
        assert!(
            rise < 1e-6,
            "with the head the pseudo-energy rose by {rise:.2e} of itself over a step"
        );
        let (physics, rest) = linear_cliff_with_routes(false);
        let (control, _) = pseudo_energy_history(&physics, &rest, 36.0, &hours);
        assert!(
            control[3] > 1.01 * history[3],
            "without the head the pseudo-energy falls as with it: {control:?} for {history:?}"
        );
    }

    /// The slice of 0.5 m columns beside 150 m of water (the step inside
    /// one 1 km element of the channel) under the summer pycnocline, at a
    /// thin depth of 1 m with the first-order shore flux: five of its eight
    /// elements have a thin column. `at_heights`:
    /// `Hydrostatic3D::with_thin_interfaces_at_heights`.
    fn thin_slice(at_heights: bool) -> (Physics, Solution3D) {
        let pycnocline = |z: f64| RHO0 + 1.0 - ((z + 15.0) / 4.0).tanh() - 4e-4 * z;
        let mesh = Mesh2D::uniform_rectangle(0.0, 8000.0, 0.0, 1000.0, 8, 1);
        let bed = |x: f64, _| step_bed(x, 3, -150.0, -0.5);
        let (physics, rest) = basin_physics(mesh, bed, None, pycnocline);
        let physics = physics
            .with_min_column_depth(1.0)
            .with_shore_scheme(ShoreScheme::FirstOrder)
            .with_thin_interfaces_at_heights(at_heights);
        (physics, rest)
    }

    /// TODO P1.3 gate, the interface to a thin column that holds water
    /// beside a deep one. Level by level, every layer of the 75 m column
    /// beside the 0.5 m ones passes its share of the 2D flux into the thin
    /// column's level of the same number and takes that level's water back:
    /// bed water into half a metre and surface water into the bed layer,
    /// with no force to answer what that does to the stratification. The
    /// rest state then grows slowly (the pseudo-energy of a 1e-6 departure
    /// turns around after 250 h and is 0.80 of its start at 1000 h). With the
    /// exchange at the thin column's heights
    /// (`Hydrostatic3D::with_thin_interfaces_at_heights`) the deep column's
    /// water below the interface's open height does not move, and the thin
    /// columns keep the water they had: after 6 h of 36 s steps their
    /// largest δT is 3.9e-11 °C (measured 2026-12-07; the control, level by
    /// level, 5.8e-7), the pseudo-energy falls and rises over no step.
    /// `a_thin_column_beside_a_deep_one_holds_at_rest_for_a_thousand_hours`
    /// is the long horizon.
    #[test]
    fn a_thin_column_beside_a_deep_one_keeps_its_water_at_rest() {
        let hours = [2.0, 4.0, 6.0];
        let run = |at_heights: bool| {
            let (physics, rest) = thin_slice(at_heights);
            pseudo_energy_history_with(&physics, &rest, 36.0, &hours, SspScheme::Rk3)
        };
        let (history, rise, thin) = run(true);
        assert!(
            thin.iter().all(|&t| t < 1e-9),
            "the thin columns' water changed: δT {thin:?} °C"
        );
        assert!(
            history.windows(2).all(|pair| pair[1] < pair[0]) && rise < 1e-6,
            "the pseudo-energy does not fall: {history:?}, largest rise {rise:.2e}"
        );
        let (_, _, thin) = run(false);
        assert!(
            thin[2] > 1e-7,
            "the control's thin columns keep their water: δT {thin:?} °C"
        );
    }

    /// The long horizon of
    /// [`a_thin_column_beside_a_deep_one_keeps_its_water_at_rest`]: the
    /// pseudo-energy falls through 1000 h and rises over no step, and the
    /// thin columns' water stays what it was (measured 2026-12-07: 0.2074,
    /// 0.1666, 0.1486 and 0.1390 of its start at 96, 300, 600 and 1000 h,
    /// no step of the 100,000 above 1e-7, δT 6.2e-10 °C; seeded in every
    /// unknown, `DGRS_SEED_STATE=1`, 0.4874, 0.3985, 0.3601 and 0.3387 and
    /// the seed's own 9.3e-7 °C in the thin columns). Level by level it was
    /// 0.80 at 1000 h and rising by 3.6e-5 a step.
    #[test]
    #[ignore = "long: 1000 h of 36 s steps, half an hour in an optimised build"]
    fn a_thin_column_beside_a_deep_one_holds_at_rest_for_a_thousand_hours() {
        let hours = [96.0, 300.0, 600.0, 1000.0];
        let (physics, rest) = thin_slice(true);
        let (history, rise, thin) =
            pseudo_energy_history_with(&physics, &rest, 36.0, &hours, SspScheme::Rk3);
        assert!(
            history.windows(2).all(|pair| pair[1] < pair[0]) && history[3] < 0.35,
            "the pseudo-energy does not fall as measured: {history:?}"
        );
        assert!(
            rise < 1e-6,
            "the pseudo-energy rose by {rise:.2e} of itself over a step"
        );
        assert!(
            thin[3] < 1.01 * thin[0] + 1e-9,
            "the thin columns' water changed: δT {thin:?} °C"
        );
    }

    /// The pseudo-energy ([`EnergyCoordinates`]) of a random departure from
    /// `rest` in `physics`' reference stratification (every field, 1e-6 in
    /// the state's units at most, each part of the pseudo-energy with its
    /// share), in steps of `dt`: its fraction of the start after each of
    /// `hours` (increasing; printed), and its largest relative rise over a
    /// step.
    fn pseudo_energy_history(
        physics: &Physics,
        rest: &Solution3D,
        dt: f64,
        hours: &[f64],
    ) -> (Vec<f64>, f64) {
        let (history, rise, _) =
            pseudo_energy_history_with(physics, rest, dt, hours, SspScheme::Rk3);
        (history, rise)
    }

    /// How many elements of `rest` have a thin column, and how many are on
    /// the 2D kernel's subcells without one (a column between the thin
    /// depth and the subcell depth, `Hydrostatic3D::subcell_depth`).
    fn shore_elements(physics: &Physics, rest: &Solution3D) -> (usize, usize) {
        use crate::solver::rhs::subcells::on_subcells;
        let (nn, bed) = (rest.n_nodes, &physics.bathymetry.data);
        let (thin, subcell_depth) = (physics.min_column_depth, physics.subcell_depth());
        let mut counts = (0, 0);
        for k in 0..rest.n_elements {
            let depth = |i: usize| rest.eta.data[k * nn + i] - bed[k * nn + i];
            if (0..nn).any(|i| depth(i) < thin) {
                counts.0 += 1;
            } else if on_subcells((0..nn).map(depth), subcell_depth) {
                counts.1 += 1;
            }
        }
        counts
    }

    /// The lines of `rest`'s shore elements that keep the 2D kernel's flux
    /// differencing under `ShoreScheme::ShallowLines`
    /// (`subcells::deep_lines`), and how many elements have one.
    fn lines_on_pairs(physics: &Physics, rest: &Solution3D) -> (usize, u32) {
        use crate::solver::rhs::subcells::{deep_lines, on_subcells};
        let (nn, bed) = (rest.n_nodes, &physics.bathymetry.data);
        let subcell_depth = physics.subcell_depth();
        assert!(physics.shallow_lines(), "the model keeps shallow lines");
        let mut counts = (0, 0);
        for k in 0..rest.n_elements {
            let depth = |i: usize| rest.eta.data[k * nn + i] - bed[k * nn + i];
            if !on_subcells((0..nn).map(depth), subcell_depth) {
                continue;
            }
            let lines = deep_lines(physics.ops.n_1d, depth, subcell_depth).count_ones();
            counts.0 += usize::from(lines > 0);
            counts.1 += lines;
        }
        counts
    }

    /// [`pseudo_energy_history`] with the 3D stages of `scheme`, and with
    /// it the largest departure of T in the thin columns after each of
    /// `hours` (°C; the pseudo-energy does not weigh them).
    /// `DGRS_TRACE=hour:steps` prints the pseudo-energy's parts after each of
    /// `steps` steps from `hour` on.
    fn pseudo_energy_history_with(
        physics: &Physics,
        rest: &Solution3D,
        dt: f64,
        hours: &[f64],
        scheme: SspScheme,
    ) -> (Vec<f64>, f64, Vec<f64>) {
        let (thin, between) = shore_elements(physics, rest);
        println!(
            "{} elements: {thin} with a thin column, {between} on the subcells without one",
            rest.n_elements
        );
        if physics.shallow_lines() {
            let (elements, lines) = lines_on_pairs(physics, rest);
            println!("  {lines} lines of {elements} shore elements keep the flux differencing");
        }
        let reference = physics
            .reference_profile()
            .expect("the fixture's reference");
        let coords = EnergyCoordinates::new(physics, rest, reference);
        let mut x0 = Vec::new();
        pack(rest, &mut x0);
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let random: Vec<f64> = (0..x0.len())
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
            })
            .collect();
        // DGRS_SEED_STATE=1: the departure in the state's own coordinates,
        // the thin columns' unknowns included (which the pseudo-energy does
        // not weigh), with ū, v̄ the layers' depth means (a state the mode
        // splitter takes as it is)
        let mut departure = if env_or("DGRS_SEED_STATE", 0.0) != 0.0 {
            let mut departure = random;
            let (nl, n2) = (rest.n_levels, rest.n_elements * rest.n_nodes);
            let field = n2 * nl;
            let d_sigma = physics.sigma.d_sigma();
            for f in 0..2 {
                for idx in 0..n2 {
                    let column = &departure[f * field + idx * nl..][..nl];
                    let mean: f64 = column.iter().zip(d_sigma).map(|(u, d)| u * d).sum();
                    departure[4 * field + (f + 1) * n2 + idx] = mean;
                }
            }
            departure
        } else {
            coords.departure_of(&coords.energy_of(&coords.departure_of(&random)))
        };
        // No change of the volume, the heat or the salt: such a departure
        // ends in another state at rest, not in this one
        conserve_totals(physics, rest, &mut departure);
        let largest = departure.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let start: Vec<f64> = x0
            .iter()
            .zip(&departure)
            .map(|(a, b)| a + 1e-6 / largest * b)
            .collect();
        let mut state = rest.clone();
        unpack(&start, &mut state);
        let mut x = Vec::new();
        let mut energy = |state: &Solution3D| {
            pack(state, &mut x);
            let departure: Vec<f64> = x.iter().zip(&x0).map(|(a, b)| a - b).collect();
            0.5 * coords
                .energy_of(&departure)
                .iter()
                .map(|y| y * y)
                .sum::<f64>()
        };
        let initial = energy(&state);
        let mut integrator = ModeSplitIntegrator::new().with_baroclinic_scheme(scheme);
        let (mut last, mut largest_rise, mut n) = (initial, 0.0_f64, 0);
        // The step of the largest rise, and how many steps rose by 1e-7
        let (mut rise_at, mut rises) = (0_usize, 0_usize);
        let mut history = Vec::with_capacity(hours.len());
        let mut thin_history = Vec::with_capacity(hours.len());
        let trace = std::env::var("DGRS_TRACE")
            .ok()
            .and_then(|spec| {
                let (from, steps) = spec.split_once(':')?;
                let first = (from.parse::<f64>().ok()? * 3600.0 / dt).round() as usize;
                Some(first..first + steps.parse::<usize>().ok()?)
            })
            .unwrap_or(0..0);
        // DGRS_PROJECT_EVERY=s: every s seconds, the departure through the
        // pseudo-energy coordinates and the totals' deflation, as the
        // spectrum's map takes it at the start of every horizon (the thin
        // columns' departure is then zero)
        let project_every = (env_or("DGRS_PROJECT_EVERY", 0.0) / dt).round() as usize;
        let mut packed = Vec::new();
        // DGRS_PARTS=1: besides the pseudo-energy's parts, the pseudo-energy
        // of the departure less what changes the volume, the heat or the
        // salt (`conserve_totals`: round-off moves the three totals, and a
        // state with other totals is at rest elsewhere), after every step
        let parts = env_or("DGRS_PARTS", 0.0) != 0.0;
        let without_totals = |packed: &[f64]| {
            let mut kept: Vec<f64> = packed.iter().zip(&x0).map(|(a, b)| a - b).collect();
            conserve_totals(physics, rest, &mut kept);
            let energy = 0.5 * coords.energy_of(&kept).iter().map(|y| y * y).sum::<f64>();
            (energy, kept)
        };
        let (mut kept_last, mut kept_rise, mut kept_rise_at, mut kept_rises) =
            (initial, 0.0_f64, 0_usize, 0_usize);
        for &until in hours {
            while (n as f64) < (until * 3600.0 / dt).round() {
                if project_every > 0 && n > 0 && n % project_every == 0 {
                    pack(&state, &mut packed);
                    let raw: Vec<f64> = packed.iter().zip(&x0).map(|(a, b)| a - b).collect();
                    let mut departure = coords.departure_of(&coords.energy_of(&raw));
                    conserve_totals(physics, rest, &mut departure);
                    let projected: Vec<f64> =
                        x0.iter().zip(&departure).map(|(a, b)| a + b).collect();
                    unpack(&projected, &mut state);
                    // and from a fresh integrator, as each map is taken
                    // (DGRS_PROJECT_KEEP=1 keeps the integrator's history)
                    if env_or("DGRS_PROJECT_KEEP", 0.0) == 0.0 {
                        integrator = ModeSplitIntegrator::new().with_baroclinic_scheme(scheme);
                    }
                }
                physics.update_density(&mut state);
                integrator.step(&mut state, physics, dt, n as f64 * dt);
                physics.post_process(&mut state);
                n += 1;
                let now = energy(&state);
                let rise = now / last - 1.0;
                if rise > largest_rise {
                    (largest_rise, rise_at) = (rise, n);
                }
                rises += usize::from(rise > 1e-7);
                last = now;
                if parts {
                    pack(&state, &mut packed);
                    let (kept, _) = without_totals(&packed);
                    let rise = kept / kept_last - 1.0;
                    if rise > kept_rise {
                        (kept_rise, kept_rise_at) = (rise, n);
                    }
                    kept_rises += usize::from(rise > 1e-7);
                    kept_last = kept;
                }
                if trace.contains(&n) {
                    pack(&state, &mut packed);
                    let raw: Vec<f64> = packed.iter().zip(&x0).map(|(a, b)| a - b).collect();
                    let y = coords.energy_of(&raw);
                    let n2 = rest.n_elements * rest.n_nodes;
                    let field = n2 * rest.n_levels;
                    let part = |range: std::ops::Range<usize>| {
                        0.5 * y[range].iter().map(|y| y * y).sum::<f64>() / initial
                    };
                    println!(
                        "trace {n}: shear {:.6e}, density {:.6e}, surface {:.6e}, barotropic \
                         {:.6e}, sum {:.9e}",
                        part(0..2 * field),
                        part(2 * field..4 * field),
                        part(4 * field..4 * field + n2),
                        part(4 * field + n2..y.len()),
                        now / initial
                    );
                }
            }
            // The largest departure of T in the thin columns and in the
            // others, and the largest speed in the others
            let (ne, nn, nl) = (rest.n_elements, rest.n_nodes, rest.n_levels);
            let (mut thin_t, mut deep_t, mut speed) = (0.0_f64, 0.0_f64, 0.0_f64);
            for idx in 0..ne * nn {
                let depth = rest.eta.data[idx] - physics.bathymetry.data[idx];
                for l in 0..nl {
                    let i = idx * nl + l;
                    let delta_t = (state.temp[i] - rest.temp[i]).abs();
                    if depth < physics.min_column_depth {
                        thin_t = thin_t.max(delta_t);
                    } else {
                        deep_t = deep_t.max(delta_t);
                        speed = speed.max(state.u[i].hypot(state.v[i]));
                    }
                }
            }
            println!(
                "pseudo-energy after {until:.1} h: {:.6} of the start; |δT| thin {thin_t:.2e}, \
                 others {deep_t:.2e}; speed {speed:.2e} m/s",
                last / initial
            );
            // DGRS_PARTS=1: the pseudo-energy's parts, and the density's by
            // element and by level (of the start's pseudo-energy)
            if parts {
                pack(&state, &mut packed);
                let raw: Vec<f64> = packed.iter().zip(&x0).map(|(a, b)| a - b).collect();
                // What the totals' deflation took out: a uniform η, T and S
                let (_, kept) = without_totals(&packed);
                let first = (0..ne * nn)
                    .find(|&idx| {
                        rest.eta.data[idx] - physics.bathymetry.data[idx]
                            >= physics.min_column_depth
                    })
                    .expect("a column that is not thin");
                let field = ne * nn * nl;
                let taken = [
                    4 * field + first,
                    2 * field + first * nl,
                    3 * field + first * nl,
                ]
                .map(|at| raw[at] - kept[at]);
                println!(
                    "  less the totals' drift: {:.6} of the start (the volume's δη {:.3e} m, \
                     the heat's δT {:.3e} °C, the salt's δS {:.3e})",
                    kept_last / initial,
                    taken[0],
                    taken[1],
                    taken[2]
                );
                let y = coords.energy_of(&raw);
                let n2 = ne * nn;
                let field = n2 * nl;
                let part = |range: std::ops::Range<usize>| {
                    0.5 * y[range].iter().map(|y| y * y).sum::<f64>() / initial
                };
                println!(
                    "  parts: shear {:.3e}, density {:.6}, surface {:.3e}, barotropic {:.3e}",
                    part(0..2 * field),
                    part(2 * field..4 * field),
                    part(4 * field..4 * field + n2),
                    part(4 * field + n2..y.len()),
                );
                let (mut by_element, mut by_level) = (vec![0.0; ne], vec![0.0; nl]);
                for idx in 0..n2 {
                    for l in 0..nl {
                        let e = 0.5 * y[2 * field + idx * nl + l].powi(2) / initial;
                        by_element[idx / nn] += e;
                        by_level[l] += e;
                    }
                }
                let mut order: Vec<usize> = (0..ne).collect();
                order.sort_by(|&a, &b| by_element[b].total_cmp(&by_element[a]));
                let show = |x: &[f64]| x.iter().map(|x| format!("{x:.4}")).collect::<Vec<_>>();
                println!(
                    "  density by element: {}",
                    order
                        .iter()
                        .take(12)
                        .map(|&e| format!("e{e} {:.4}", by_element[e]))
                        .collect::<Vec<_>>()
                        .join(", ")
                );
                println!(
                    "  density by level (bed first): {}",
                    show(&by_level).join(" ")
                );
                // The departures themselves: the largest and the mass-free
                // mean of δT, δS, δη among the columns that are not thin
                let (mut most, mut sum, mut count) = ([0.0_f64; 3], [0.0_f64; 3], 0.0);
                for idx in 0..n2 {
                    if rest.eta.data[idx] - physics.bathymetry.data[idx] < physics.min_column_depth
                    {
                        continue;
                    }
                    let eta = raw[4 * field + idx];
                    most[2] = most[2].max(eta.abs());
                    sum[2] += eta * nl as f64;
                    for l in 0..nl {
                        for (f, at) in [(0, 2 * field), (1, 3 * field)] {
                            let d = raw[at + idx * nl + l];
                            most[f] = most[f].max(d.abs());
                            sum[f] += d;
                        }
                        count += 1.0;
                    }
                }
                println!(
                    "  largest |δT| {:.3e}, |δS| {:.3e}, |δη| {:.3e}; means {:.3e}, {:.3e}, {:.3e}",
                    most[0],
                    most[1],
                    most[2],
                    sum[0] / count,
                    sum[1] / count,
                    sum[2] / count
                );
            }
            history.push(last / initial);
            thin_history.push(thin_t);
        }
        println!(
            "largest rise over a step: {largest_rise:.2e} (step {rise_at}, {:.2} h; {rises} of \
             {n} steps rose by more than 1e-7)",
            rise_at as f64 * dt / 3600.0
        );
        if parts {
            println!(
                "less the totals' drift, the largest rise over a step: {kept_rise:.2e} (step \
                 {kept_rise_at}, {:.2} h; {kept_rises} of {n} steps rose by more than 1e-7)",
                kept_rise_at as f64 * dt / 3600.0
            );
        }
        (history, largest_rise, thin_history)
    }

    /// Probe (TODO P1.3): [`pseudo_energy_history`] on the terrace fixture
    /// (or, with `DGRS_SLICE` = "left:right" bed elevations, on the step
    /// inside one 1 km element of the channel), in steps of `DGRS_DT` (5 s;
    /// 36 s on a slice) to the hours `DGRS_HOURS` ("1,2,4,8,12,24").
    /// `DGRS_SEED_STATE=1` seeds every unknown, the thin columns' included
    /// (the pseudo-energy does not weigh them; the largest δT in the thin
    /// columns and in the others is printed with it), `DGRS_PROJECT_EVERY=s`
    /// takes the departure through the spectrum's coordinates every `s`
    /// seconds (with a fresh integrator unless `DGRS_PROJECT_KEEP=1`), as
    /// the spectrum's map does at every horizon.
    #[test]
    #[ignore = "probe: the pseudo-energy of a departure from rest over hours"]
    fn probe_pseudo_energy() {
        let hours: Vec<f64> = std::env::var("DGRS_HOURS")
            .unwrap_or_else(|_| "1,2,4,8,12,24".into())
            .split(',')
            .filter_map(|h| h.parse().ok())
            .collect();
        // DGRS_LINEAR=N: a constant buoyancy frequency N (s⁻¹) in place of
        // the pycnocline
        let linear = env_or("DGRS_LINEAR", 0.0);
        let pycnocline = move |z: f64| {
            if linear > 0.0 {
                return RHO0 * (1.0 - linear * linear / G * z);
            }
            RHO0 + 1.0 - ((z + 15.0) / 4.0).tanh() - 4e-4 * z
        };
        let (physics, rest, dt) = match std::env::var("DGRS_SLICE") {
            Ok(spec) => {
                let (left, right) = spec.split_once(':').expect("DGRS_SLICE left:right");
                let (left, right): (f64, f64) = (left.parse().unwrap(), right.parse().unwrap());
                let mesh = Mesh2D::uniform_rectangle(0.0, 8000.0, 0.0, 1000.0, 8, 1);
                let bed = move |x: f64, _| step_bed(x, 3, left, right);
                let (physics, rest) = basin_physics(mesh, bed, None, pycnocline);
                (physics, rest, env_or("DGRS_DT", 36.0))
            }
            Err(_) => {
                let (physics, rest) = terrace_patch_physics(None);
                (physics, rest, env_or("DGRS_DT", 5.0))
            }
        };
        let scheme = match env_or("DGRS_RK", 3.0) as usize {
            43 => SspScheme::Rk43,
            _ => SspScheme::Rk3,
        };
        pseudo_energy_history_with(&physics, &rest, dt, &hours, scheme);
    }

    /// The pycnocline over the 15 → 300 m cliff, over 0.5 m of water beside
    /// 150 m, and over land beside 300 m of water, each inside one element,
    /// with the bed smoothed to [`ElementSlopeBound::for_pycnocline`] (the
    /// pycnocline's bottom ≈ 19 m) between the columns that are not thin:
    /// round-off stays round-off for a day (TODO P1.3). The shore needs no
    /// smoothing: its element moves the layers on the 2D kernel's subcells,
    /// and the land node exchanges no baroclinic transport.
    #[test]
    fn a_pycnocline_over_a_smoothed_cliff_stays_at_rest() {
        let pycnocline = |z: f64| RHO0 + 1.0 - ((z + 15.0) / 4.0).tanh() - 4e-4 * z;
        let bound = Some(ElementSlopeBound::for_pycnocline(19.0));
        for (name, left, right) in [
            ("cliff", -300.0, -15.0),
            ("shallows", -150.0, -0.5),
            ("shore", -300.0, 5.0),
        ] {
            let speed =
                channel_at_rest(|x| step_bed(x, 3, left, right), bound, pycnocline, &[24.0])[0];
            println!("smoothed {name}: {speed:.2e} m/s after 24 h");
            assert!(speed < 1e-9, "the smoothed {name} spun up {speed:.3e} m/s");
        }
    }

    /// The 22 elements of the Frøya coastline mesh within 400 m of its
    /// element 11048 (`tests/data/froya_terrace_patch.txt`, a patch
    /// fixture as `examples/diagnose_3d.rs export=` writes them):
    /// terraces the per-element smoothing made (22.6, 30.6, 41 m) beside a
    /// shore element with one dry node, walls around. The mesh, and the bed
    /// with its gradient per element node.
    fn terrace_patch() -> (Mesh2D, Bathymetry2D) {
        // DGRS_FIXTURE: another exported patch, for the probes
        let owned = std::env::var("DGRS_FIXTURE")
            .ok()
            .map(|path| std::fs::read_to_string(path).expect("DGRS_FIXTURE"));
        patch_fixture(
            owned
                .as_deref()
                .unwrap_or(include_str!("../../tests/data/froya_terrace_patch.txt")),
        )
    }

    /// The 52 elements of the Frøya coastline mesh within 1500 m of its
    /// element 2926 on the bed that is not smoothed
    /// (`tests/data/froya_shore_patch_2926.txt`),
    /// walls around: steep shore elements, among them its element 17 with
    /// nodes from 71 m of water to land, where the full mesh grew at rest
    /// (TODO P1.3; `notes/geometry-mesh.md`, "The shore elements'
    /// barotropic exchange").
    fn shore_patch() -> (Mesh2D, Bathymetry2D) {
        patch_fixture(include_str!("../../tests/data/froya_shore_patch_2926.txt"))
    }

    /// The 12 elements of the Frøya coastline mesh within 350 m of its
    /// element 9092 on the bed that is not smoothed
    /// (`tests/data/froya_shore_patch_9092.txt`),
    /// walls around: seven shore elements, 0 to 104 m of water inside one,
    /// among them two side by side (its elements 2 and 6, the mesh's 9092
    /// and 9097) where the full mesh grew at rest from 43 h with the mass
    /// flux's head at their common face (TODO P1.3; `notes/geometry-mesh.md`,
    /// "The head between two shore elements").
    fn shore_patch_9092() -> (Mesh2D, Bathymetry2D) {
        patch_fixture(include_str!("../../tests/data/froya_shore_patch_9092.txt"))
    }

    /// The mesh and the bed (with its gradient per element node, P2) of a
    /// patch fixture's text (`crate::mesh::parse_patch_fixture`).
    fn patch_fixture(text: &str) -> (Mesh2D, Bathymetry2D) {
        crate::mesh::parse_patch_fixture(text).expect("the patch fixture")
    }

    /// Frøya's summer pycnocline: T 4 °C warmer
    /// and S 1.5 psu fresher above ≈ 15 m, 0.002 °C/m below.
    fn summer_pycnocline(eos: &LinearEOS, z: f64) -> (f64, f64) {
        let step = 0.5 * (1.0 + ((z + 15.0) / 4.0).tanh());
        (
            eos.t0 + 4.0 * step + 0.002 * z.min(0.0),
            eos.s0 - 1.5 * step,
        )
    }

    /// An experiment's setting from the environment (TODO P1.3 probes).
    fn env_or(key: &str, default: f64) -> f64 {
        std::env::var(key)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    }

    /// The probes' switches on the shore elements' barotropic exchange
    /// (P1.3), from the environment. `DGRS_SHORE`: 0 is
    /// `ShoreScheme::State`, 1 `ShoreScheme::FirstOrder`, 2 its subcells
    /// alone (the force still the adjoint of the columns' central flux), 3
    /// its force alone, 4 `ShoreScheme::ShallowLines`. The others take the 2D wet/dry kernel and the force
    /// apart, to see which piece a mode needs:
    /// - `DGRS_SUBCELL_DISSIPATION`, `DGRS_FACE_DISSIPATION` (1): the share
    ///   kept of the dissipative part of the 2D mass flux on the subcell
    ///   interfaces and at the faces; `DGRS_MOMENTUM_DISSIPATION` (1): of
    ///   the subcell interfaces' momentum flux;
    /// - `DGRS_VELOCITY_SLOPES=0`: the subcells do not reconstruct the
    ///   velocity; `DGRS_MASS_SLOPES=0`, `DGRS_MOMENTUM_SLOPES=0`: the
    ///   subcell interfaces' mass flux, or their momentum flux, with the
    ///   nodes' velocities; `DGRS_SURFACE_SLOPES=0`: the subcells do not
    ///   reconstruct the free surface (the depth's slope is the bed's);
    /// - `DGRS_CENTRAL_SHARES=1`: the layers take their shares of the
    ///   central flux of the column transports, not of the pass's flux;
    /// - `DGRS_FORCE`: bit 0 no depth-mean force along a shore element's
    ///   interfaces (step 5), bit 1 no pressure face terms of a shore
    ///   element, bit 2 those without their depth mean, bit 3 (8) no
    ///   advection of the reference by the tangent anywhere (the tracers by
    ///   the conservative scheme alone).
    /// - `DGRS_SHARE`: how the pairs and the subcell interfaces take the
    ///   tangent's share (`baroclinic::PROBE_SHARE`), `DGRS_SHARE_V` the
    ///   σ-surfaces (`PROBE_SHARE_VERTICAL`); `DGRS_FORCE` bit 4 (16): no
    ///   take-back of step 3;
    /// - `DGRS_HEAD=1`: the mass flux's head
    ///   (`Hydrostatic3D::with_mass_flux_head`); `DGRS_FORCE` bit 6 (64)
    ///   leaves the faces without it, bit 5 (32) the faces between two
    ///   shore elements, bit 7 (128) the shore elements' own interfaces
    ///   (128: the scheme until 2026-12-10; 160: its first cure);
    /// - `DGRS_THIN_HEIGHTS=1`: a thin column's interfaces at equal heights
    ///   (`Hydrostatic3D::with_thin_interfaces_at_heights`);
    /// - `DGRS_NET=1`: the routes' climbs in the tracers' vertical scheme
    ///   (`Hydrostatic3D::with_net_vertical_flux`);
    /// - `DGRS_SHORE_ROUTES=1`: the routes on a shore element's own
    ///   interfaces (`Hydrostatic3D::with_shore_routes`);
    /// - `DGRS_IMPLICIT=1`: the adaptive implicit vertical advection of the
    ///   runs (`Hydrostatic3D::with_implicit_vertical_advection`).
    fn probed_shore_flux(physics: Physics) -> Physics {
        use crate::solver::SubcellReconstruction;
        use crate::solver::rhs::probe_2d;
        use crate::solver::rhs::transport_3d::PROBE_CENTRAL_SHARES;
        use std::sync::atomic::Ordering::Relaxed;
        // (the kernels' statics are the process's: written only for a
        // variable that is set, so the gates that share this fixture, run
        // side by side without one, never touch them)
        let asked = |key: &str| std::env::var(key).ok().and_then(|v| v.parse::<f64>().ok());
        for (key, share) in [
            ("DGRS_SUBCELL_DISSIPATION", &probe_2d::SUBCELL_DISSIPATION),
            ("DGRS_FACE_DISSIPATION", &probe_2d::FACE_DISSIPATION),
            (
                "DGRS_MOMENTUM_DISSIPATION",
                &probe_2d::SUBCELL_MOMENTUM_DISSIPATION,
            ),
        ] {
            if let Some(value) = asked(key) {
                share.store(value.to_bits(), Relaxed);
            }
        }
        for (key, switch) in [
            ("DGRS_VELOCITY_SLOPES", &probe_2d::VELOCITY_SLOPES),
            ("DGRS_MASS_SLOPES", &probe_2d::MASS_VELOCITY_SLOPES),
            ("DGRS_MOMENTUM_SLOPES", &probe_2d::MOMENTUM_VELOCITY_SLOPES),
            ("DGRS_SURFACE_SLOPES", &probe_2d::SURFACE_SLOPES),
            ("DGRS_CENTRAL_SHARES", &PROBE_CENTRAL_SHARES),
        ] {
            if let Some(value) = asked(key) {
                switch.store(value != 0.0, Relaxed);
            }
        }
        if let Some(bits) = asked("DGRS_FORCE") {
            crate::solver::rhs::baroclinic::PROBE_FORCE.store(bits as u8, Relaxed);
        }
        if let Some(share) = asked("DGRS_SHARE") {
            crate::solver::rhs::baroclinic::PROBE_SHARE.store(share as u8, Relaxed);
        }
        if let Some(share) = asked("DGRS_SHARE_V") {
            crate::solver::rhs::baroclinic::PROBE_SHARE_VERTICAL.store(share as u8, Relaxed);
        }
        // DGRS_HEIGHTS=1: pairs at equal heights (the routes)
        let physics = if asked("DGRS_HEIGHTS").is_some_and(|h| h != 0.0) {
            physics.with_pressure_gradient(crate::solver::rhs::PressureGradientForm::EqualHeights)
        } else {
            physics
        };
        // DGRS_HEAD=1: the 2D mass flux dissipates the whole depth-mean
        // pressure's jump
        let physics = if asked("DGRS_HEAD").is_some_and(|h| h != 0.0) {
            physics.with_mass_flux_head(true)
        } else {
            physics
        };
        // DGRS_THIN_HEIGHTS=1: a thin column's interfaces at equal heights
        let physics = if asked("DGRS_THIN_HEIGHTS").is_some_and(|h| h != 0.0) {
            physics.with_thin_interfaces_at_heights(true)
        } else {
            physics
        };
        // DGRS_NET=1: the routes' climbs join Ω in the tracers' vertical
        // scheme
        let physics = if asked("DGRS_NET").is_some_and(|h| h != 0.0) {
            physics.with_net_vertical_flux(true)
        } else {
            physics
        };
        // DGRS_SHORE_ROUTES=1: the routes on a shore element's own
        // interfaces
        let physics = if asked("DGRS_SHORE_ROUTES").is_some_and(|h| h != 0.0) {
            physics.with_shore_routes(true)
        } else {
            physics
        };
        // DGRS_IMPLICIT=1: the vertical advection beyond an explicit Courant
        // number implicitly, as the runs take it
        let physics = if asked("DGRS_IMPLICIT").is_some_and(|h| h != 0.0) {
            physics.with_implicit_vertical_advection(Default::default())
        } else {
            physics
        };
        // (left as the caller set it without DGRS_SHORE)
        let Some(shore) = std::env::var("DGRS_SHORE")
            .ok()
            .and_then(|v| v.parse::<u8>().ok())
        else {
            return physics;
        };
        let mut physics = physics.with_shore_scheme(match shore {
            0 => ShoreScheme::State,
            4 => ShoreScheme::ShallowLines,
            _ => ShoreScheme::FirstOrder,
        });
        match shore {
            2 => physics.shore_pairing = Default::default(),
            3 => physics.swe_physics.subcell_reconstruction = SubcellReconstruction::State,
            _ => {}
        }
        physics
    }

    /// What [`patch_physics`] is set up with besides the fixture's defaults.
    #[derive(Clone, Copy, Debug)]
    struct PatchOptions {
        /// The polynomial order: 2 (the fixtures'), or 1 (their beds at the
        /// elements' corners)
        order: usize,
        /// The thin depth (m)
        thin: f64,
        /// `Hydrostatic3D::with_shore_scheme`
        shore: ShoreScheme,
        /// The level of the water at rest (m): above 0, land nodes under it
        /// are shallow columns
        lift: f64,
        /// `Hydrostatic3D::with_equal_heights`: the routes with their
        /// climbs in the vertical scheme, the mass flux's head and a thin
        /// column's interfaces at equal heights
        equal_heights: bool,
        /// The runs' tracer limiter ([`production_limiter`])
        limiter: bool,
        /// The pycnocline's bottom (m) the bed is smoothed for
        /// (`ElementSlopeBound::for_pycnocline`): the control whose levels
        /// do not cross the pycnocline
        smoothed_for: Option<f64>,
    }

    impl Default for PatchOptions {
        fn default() -> Self {
            Self {
                order: 2,
                thin: Physics::DEFAULT_MIN_COLUMN_DEPTH,
                shore: ShoreScheme::default(),
                lift: 0.0,
                equal_heights: false,
                limiter: false,
                smoothed_for: None,
            }
        }
    }

    /// [`terrace_patch`] with the probes' settings from the environment:
    /// `DGRS_ORDER` (2), `DGRS_THIN` (0.1 m), `DGRS_SHORE` and the other
    /// switches of [`probed_shore_flux`].
    fn terrace_patch_physics(scheme: Option<VerticalAdvection>) -> (Physics, Solution3D) {
        let options = PatchOptions {
            order: env_or("DGRS_ORDER", 2.0) as usize,
            thin: env_or("DGRS_THIN", Physics::DEFAULT_MIN_COLUMN_DEPTH),
            ..PatchOptions::default()
        };
        patch_physics(terrace_patch(), scheme, options)
    }

    /// A patch fixture at rest under [`summer_pycnocline`] as
    /// `examples/diagnose_3d.rs` sets a case up with its `constant` and
    /// `nolimiter` switches (20 stretched levels, P2, constant mixing,
    /// no limiter, the pycnocline as the reference stratification), with the
    /// vertical tracer scheme `scheme` (the default if none): the physics and
    /// the state at rest.
    fn patch_physics(
        (mesh, mut bathymetry): (Mesh2D, Bathymetry2D),
        scheme: Option<VerticalAdvection>,
        options: PatchOptions,
    ) -> (Physics, Solution3D) {
        use crate::solver::{StandardLimiter2D, WetDryConfig};
        use crate::vertical::SongHaidvogelStretching;
        let mesh = Arc::new(mesh);
        let ops = Arc::new(DGOperators2D::new(options.order));
        let geom = Arc::new(GeometricFactors2D::compute(&mesh, &ops));
        assert_eq!(bathymetry.n_nodes, 9, "the fixtures are P2");
        bathymetry.n_elements = mesh.n_elements;
        if options.order == 1 {
            // The bed at the elements' corners
            let mut corners = Bathymetry2D::constant(mesh.n_elements, 4, 0.0);
            for k in 0..mesh.n_elements {
                for (j, i) in [0, 2, 6, 8].into_iter().enumerate() {
                    corners.data[k * 4 + j] = bathymetry.data[k * 9 + i];
                }
            }
            corners.compute_gradients(&ops, &geom);
            bathymetry = corners;
        }
        assert_eq!(bathymetry.n_nodes, ops.n_nodes, "the fixture's order");
        // Probes (P1.3): DGRS_SMOOTH is the pycnocline's bottom (m) the bed
        // is smoothed for (`ElementSlopeBound::for_pycnocline`): the control
        // whose levels do not cross the pycnocline
        let smooth = env_or("DGRS_SMOOTH", options.smoothed_for.unwrap_or(0.0));
        if smooth > 0.0 {
            let bound = ElementSlopeBound::for_pycnocline(smooth);
            let report = bathymetry.smooth_element_slopes(
                &mesh,
                &ops,
                &geom,
                bound,
                options.thin,
                BedKeeps::Volume,
            );
            println!("patch bed smoothed: {report:?}");
        }
        let bathymetry = Arc::new(bathymetry);
        // Probes (P1.3): DGRS_F is the Coriolis parameter
        let f = CoriolisSource2D::f_plane(env_or("DGRS_F", 1.31e-4));
        let swe = PhysicsBuilder::swe_2d(
            mesh.clone(),
            ops.clone(),
            geom.clone(),
            ShallowWater2D::new(G),
            Reflective2D::default(),
        )
        .with_bathymetry(bathymetry.clone())
        .with_limiter(StandardLimiter2D::Positivity(WetDryConfig::DEFAULT_H_DRY))
        .with_wet_dry(WetDryConfig::default())
        .with_source(f)
        .build();
        let sigma = SigmaGrid::new(20, SongHaidvogelStretching::new(5.0, 0.4, 10.0));
        let eos = LinearEOS::default();
        let physics = Hydrostatic3D::new(
            mesh.clone(),
            ops.clone(),
            geom,
            Arc::new(sigma.clone()),
            bathymetry.clone(),
            Arc::new(f),
            eos,
            // Probes (TODO P1.3): DGRS_KV, DGRS_KT, DGRS_SMAG vary the
            // dissipation for the spectrum probe
            ConstantMixing::new(env_or("DGRS_KV", 1e-3), env_or("DGRS_KT", 0.0)),
            swe,
            no_stress(),
            G,
            RHO0,
        )
        .with_bottom_drag(BottomDrag3D::log_layer(0.003))
        .with_smagorinsky_viscosity(env_or("DGRS_SMAG", 0.1))
        .with_min_column_depth(options.thin)
        .with_shore_scheme(options.shore);
        let physics = probed_shore_flux(physics);
        let reference = Arc::new(sampled_reference(&bathymetry, |z| {
            summer_pycnocline(&eos, z)
        }));
        let (nn, nl) = (ops.n_nodes, sigma.n_levels());
        let mut state = Solution3D::new(mesh.n_elements, nn, nl);
        for idx in 0..mesh.n_elements * nn {
            let b = bathymetry.data[idx];
            // Probes (P1.3): DGRS_LIFT is the level of the water at rest (m)
            let eta = b.max(env_or("DGRS_LIFT", options.lift));
            state.eta.data[idx] = eta;
            for (l, &s) in sigma.sigma_rho().iter().enumerate() {
                (state.temp[idx * nl + l], state.salt[idx * nl + l]) =
                    reference.at(eta + s * (eta - b));
            }
        }
        physics.update_density(&mut state);
        // Probes (P1.3): DGRS_LIMITER=1 is the runs' tracer limiter
        // (horizontal Kuzmin about the reference), DGRS_LIMITER=2 the
        // same with its columns the layers' means
        let limiter = env_or("DGRS_LIMITER", f64::from(u8::from(options.limiter)));
        let physics = if limiter != 0.0 {
            physics
                .with_tracer_limiter(production_limiter(reference.clone()))
                .with_limiter_at_heights(limiter != 2.0)
        } else {
            physics
        };
        let physics = if options.equal_heights {
            physics.with_equal_heights(true)
        } else {
            physics
        };
        // (`DGRS_NOREF`: none, the σ-pairs of the full density; a probe)
        let mut physics = if env_or("DGRS_NOREF", 0.0) != 0.0 {
            physics
        } else {
            physics.with_reference_profile(reference)
        };
        // (`DGRS_PASSIVE`: T and S move no water, a density of ρ₀ everywhere;
        // the reference's tracers are still advected by the tangent, with no
        // stratification to take back with; a probe)
        if env_or("DGRS_PASSIVE", 0.0) != 0.0 {
            physics.eos = LinearEOS {
                alpha: 0.0,
                beta: 0.0,
                ..physics.eos
            };
            physics.update_density(&mut state);
        }
        let physics = match scheme {
            Some(scheme) => physics.with_vertical_advection(scheme),
            None => physics,
        };
        (physics, state)
    }

    /// The tracer limiter of the case runner's 3D runs: horizontal Kuzmin
    /// about the reference stratification.
    fn production_limiter(reference: Arc<TracerReferenceProfile>) -> TracerLimiter3DConfig {
        use crate::solver::TracerLimiterType3D;
        TracerLimiter3DConfig {
            limiter_type: TracerLimiterType3D::HorizontalKuzmin { relaxation: 1.0 },
            ..TracerLimiter3DConfig::default()
        }
        .with_reference_profile(reference)
    }

    /// [`terrace_patch_physics`] with the vertical tracer scheme `scheme`
    /// (the default if none), from a temperature perturbation of 1e-6 °C at
    /// every wet point, in steps of `dt`: the largest layer speed after each
    /// of `hours`.
    fn terrace_patch_run(scheme: Option<VerticalAdvection>, hours: &[f64], dt: f64) -> Vec<f64> {
        let (physics, mut state) = terrace_patch_physics(scheme);
        let rest = state.clone();
        let (nl, bathymetry) = (state.n_levels, physics.bathymetry.clone());
        // A deterministic perturbation of 1e-6 °C at every wet point
        let mut seed = 0x2545_f491_4f6c_dd1d_u64;
        for (idx, t) in state.temp.iter_mut().enumerate() {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            if state.eta.data[idx / nl] - bathymetry.data[idx / nl] > 0.1 {
                *t += 1e-6 * ((seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5);
            }
        }
        let mut integrator = ModeSplitIntegrator::new();
        let mut n = 0;
        let mut speeds = Vec::with_capacity(hours.len());
        for &until in hours {
            while (n as f64) < (until * 3600.0 / dt).round() {
                physics.update_density(&mut state);
                integrator.step(&mut state, &physics, dt, n as f64 * dt);
                physics.post_process(&mut state);
                n += 1;
            }
            let speed = max_or_nan(state.u.iter().zip(&state.v).map(|(u, v)| u.hypot(*v)));
            let anomaly = max_or_nan(
                state
                    .temp
                    .iter()
                    .zip(&rest.temp)
                    .map(|(a, b)| (a - b).abs()),
            );
            println!("terrace patch: {speed:.2e} m/s, |δT| {anomaly:.2e} °C after {until} h");
            speeds.push(speed);
        }
        speeds
    }

    /// What [`patch_seiche`] measures at one of its times.
    #[derive(Clone, Copy, Debug)]
    struct SeicheReport {
        #[allow(dead_code)]
        minutes: f64,
        /// The largest depth-mean speed in water deeper than 10 m (m/s)
        current: f64,
        /// The largest layer speed (m/s)
        #[allow(dead_code)]
        speed: f64,
        /// How far T and S lie outside the initial state's ranges (°C, psu)
        outside: [f64; 2],
        /// … in the elements off the 2D kernel's subcells alone (every
        /// column deeper than twice the thin depth: the ones whose pairs
        /// the routes take)
        #[allow(dead_code)]
        outside_off_subcells: [f64; 2],
        /// The furthest outside over every step so far: the patch's …
        most_outside: [f64; 2],
        /// … and the elements' off the subcells
        most_outside_off_subcells: [f64; 2],
        /// The volume's, the heat's and the salt's relative change
        totals: [f64; 3],
        /// The pseudo-energy of the departure from rest over its start
        energy: f64,
        /// Its largest rise over one step so far, relative
        rise: f64,
    }

    /// A seiche in the fixture of `physics` (walls around), from `rest`: the
    /// free surface starts as half a cosine across the patch in `x`, `tilt`
    /// (m) from end to end, over water at rest in the reference at its
    /// levels' heights (so the stratification is level and the tilt is the
    /// whole departure). `fraction` of the reference's stratification: 1
    /// the reference, 0 its surface T and S everywhere (a mixed state under
    /// a stratified reference: what a tracer's constancy has to survive), in
    /// between `T̄(0) + b (T̄(z) − T̄(0))`. Steps of `dt` to each of
    /// `minutes`.
    fn patch_seiche(
        physics: &Physics,
        rest: &Solution3D,
        tilt: f64,
        dt: f64,
        minutes: &[f64],
        scheme: SspScheme,
        fraction: f64,
    ) -> Vec<SeicheReport> {
        patch_seiche_stepped(physics, rest, tilt, &|_| dt, minutes, scheme, fraction)
    }

    /// [`patch_seiche`] in steps of `step(state)`, each from the state it
    /// starts at (the last one before each of `minutes` cut to end there).
    fn patch_seiche_stepped(
        physics: &Physics,
        rest: &Solution3D,
        tilt: f64,
        step: &dyn Fn(&Solution3D) -> f64,
        minutes: &[f64],
        scheme: SspScheme,
        fraction: f64,
    ) -> Vec<SeicheReport> {
        // (the fixture's, also where the model has none: `DGRS_NOREF`)
        let reference = physics.reference_profile().cloned().unwrap_or_else(|| {
            Arc::new(sampled_reference(&physics.bathymetry, |z| {
                summer_pycnocline(&physics.eos, z)
            }))
        });
        let (nn, nl) = (rest.n_nodes, rest.n_levels);
        let sigma = physics.sigma.clone();
        let x_of = |idx: usize| {
            let (r, s) = (physics.ops.nodes_r[idx % nn], physics.ops.nodes_s[idx % nn]);
            physics
                .mesh
                .reference_to_physical(ElementIndex::new(idx / nn), r, s)[0]
        };
        let n2 = rest.n_elements * nn;
        let (x_min, x_max) = (0..n2).fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), idx| {
            (lo.min(x_of(idx)), hi.max(x_of(idx)))
        });
        let mut state = rest.clone();
        let depth =
            |state: &Solution3D, idx: usize| state.eta.data[idx] - physics.bathymetry.data[idx];
        for idx in 0..n2 {
            let level =
                0.5 * tilt * (std::f64::consts::PI * (x_of(idx) - x_min) / (x_max - x_min)).cos();
            let eta = physics.bathymetry.data[idx].max(level);
            state.eta.data[idx] = eta;
            let (t0, s0) = reference.at(0.0);
            for (l, &s) in sigma.sigma_rho().iter().enumerate() {
                let (t, s) = reference.at(eta + s * depth(&state, idx));
                (state.temp[idx * nl + l], state.salt[idx * nl + l]) = if fraction == 1.0 {
                    (t, s)
                } else {
                    (t0 + fraction * (t - t0), s0 + fraction * (s - s0))
                };
            }
        }
        physics.update_density(&mut state);
        let thin = physics.min_column_depth;
        let wet = |state: &Solution3D, idx: usize| depth(state, idx) >= thin;
        // (`DGRS_TWIN=ε`: a twin from T and S perturbed by up to ε at the wet
        // nodes, stepped alongside; how far apart the two get)
        let twin_size = env_or("DGRS_TWIN", 0.0);
        let mut twin = (twin_size > 0.0).then(|| {
            let mut twin = state.clone();
            let mut seed = 0x51f1_5eed_c0ff_ee11_u64;
            let mut random = || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
            };
            for idx in (0..n2).filter(|&idx| wet(&state, idx)) {
                for l in 0..nl {
                    twin.temp[idx * nl + l] += 2.0 * twin_size * random();
                    twin.salt[idx * nl + l] += 2.0 * twin_size * random();
                }
            }
            physics.update_density(&mut twin);
            twin
        });
        let mut twin_integrator = ModeSplitIntegrator::new().with_baroclinic_scheme(scheme);
        let range = |state: &Solution3D, field: &[f64]| {
            (0..n2).filter(|&idx| wet(state, idx)).fold(
                (f64::INFINITY, f64::NEG_INFINITY),
                |(lo, hi), idx| {
                    field[idx * nl..(idx + 1) * nl]
                        .iter()
                        .fold((lo, hi), |(lo, hi), &c| (lo.min(c), hi.max(c)))
                },
            )
        };
        let total = |state: &Solution3D, field: Option<&[f64]>| -> f64 {
            (0..n2)
                .map(|idx| {
                    let mass = physics.geom.node_mass(idx / nn, idx % nn);
                    let column: f64 = match field {
                        Some(field) => (0..nl)
                            .map(|l| sigma.d_sigma()[l] * field[idx * nl + l])
                            .sum(),
                        None => 1.0,
                    };
                    mass * depth(state, idx) * column
                })
                .sum()
        };
        let totals = |state: &Solution3D| {
            [
                total(state, None),
                total(state, Some(&state.temp)),
                total(state, Some(&state.salt)),
            ]
        };
        let coords = EnergyCoordinates::new(physics, rest, &reference);
        let mut x0 = Vec::new();
        pack(rest, &mut x0);
        let mut x = Vec::new();
        let mut energy = |state: &Solution3D| {
            pack(state, &mut x);
            let departure: Vec<f64> = x.iter().zip(&x0).map(|(a, b)| a - b).collect();
            0.5 * coords
                .energy_of(&departure)
                .iter()
                .map(|y| y * y)
                .sum::<f64>()
        };
        let (t_range, s_range) = (range(&state, &state.temp), range(&state, &state.salt));
        let start = totals(&state);
        let initial = energy(&state);
        let mut integrator = ModeSplitIntegrator::new().with_baroclinic_scheme(scheme);
        let (mut last, mut rise, mut t) = (initial, 0.0_f64, 0.0_f64);
        let mut reports = Vec::with_capacity(minutes.len());
        let outside =
            |(lo, hi): (f64, f64), (lo0, hi0): (f64, f64)| (lo0 - lo).max(hi - hi0).max(0.0);
        let outside_now = |state: &Solution3D| {
            [
                outside(range(state, &state.temp), t_range),
                outside(range(state, &state.salt), s_range),
            ]
        };
        // How far out the elements off the subcells are, and which
        let off_subcells = |state: &Solution3D| {
            let mut off = [(0.0_f64, 0usize); 2];
            let deep = |e: usize| (0..nn).all(|j| depth(state, e * nn + j) > 2.0 * thin);
            for e in (0..n2 / nn).filter(|&e| deep(e)) {
                for p in e * nn * nl..(e + 1) * nn * nl {
                    let (t, s) = (state.temp[p], state.salt[p]);
                    let out = [
                        (t_range.0 - t).max(t - t_range.1),
                        (s_range.0 - s).max(s - s_range.1),
                    ];
                    for c in 0..2 {
                        if out[c] > off[c].0 {
                            off[c] = (out[c], e);
                        }
                    }
                }
            }
            off
        };
        // The furthest out over every step so far
        let (mut most, mut most_off) = ([0.0_f64; 2], [(0.0_f64, 0usize); 2]);
        for &until in minutes {
            let end = until * 60.0;
            while end - t > 1e-9 * end {
                let dt = step(&state).min(end - t);
                if let Some(twin) = twin.as_mut() {
                    physics.update_density(twin);
                    twin_integrator.step(twin, physics, dt, t);
                    physics.post_process(twin);
                }
                physics.update_density(&mut state);
                integrator.step(&mut state, physics, dt, t);
                physics.post_process(&mut state);
                t += dt;
                let now = energy(&state);
                rise = rise.max(now / last - 1.0);
                last = now;
                let (out, off) = (outside_now(&state), off_subcells(&state));
                for c in 0..2 {
                    most[c] = max_or_nan([most[c], out[c]]);
                    if off[c].0 > most_off[c].0 {
                        most_off[c] = off[c];
                    }
                }
            }
            let current = max_or_nan(
                (0..n2)
                    .filter(|&idx| depth(&state, idx) > 10.0)
                    .map(|idx| state.ubar.data[idx].hypot(state.vbar.data[idx])),
            );
            let speed = max_or_nan(state.u.iter().zip(&state.v).map(|(u, v)| u.hypot(*v)));
            let now = totals(&state);
            let off = off_subcells(&state);
            let report = SeicheReport {
                minutes: until,
                current,
                speed,
                outside: outside_now(&state),
                outside_off_subcells: [off[0].0, off[1].0],
                most_outside: most,
                most_outside_off_subcells: [most_off[0].0, most_off[1].0],
                totals: [0, 1, 2].map(|j| now[j] / start[j] - 1.0),
                energy: last / initial,
                rise,
            };
            if let Some(twin) = twin.as_ref() {
                let apart = |a: &[f64], b: &[f64]| {
                    max_or_nan(
                        (0..n2)
                            .filter(|&idx| wet(&state, idx))
                            .flat_map(|idx| idx * nl..(idx + 1) * nl)
                            .map(|p| (a[p] - b[p]).abs()),
                    )
                };
                println!(
                    "twin, {until:5.1} min: T {:.2e}, S {:.2e} apart (started {twin_size:.0e})",
                    apart(&twin.temp, &state.temp),
                    apart(&twin.salt, &state.salt)
                );
            }
            // DGRS_DUMP: where T and S lie furthest outside their start's
            // ranges
            if env_or("DGRS_DUMP", 0.0) != 0.0 {
                let depths = |e: usize| {
                    (0..nn)
                        .map(|j| format!("{:.1}", depth(&state, e * nn + j)))
                        .collect::<Vec<_>>()
                        .join(" ")
                };
                {
                    let mut worst = (0.0_f64, 0usize);
                    for idx in (0..n2).filter(|&idx| wet(&state, idx)) {
                        for l in 0..nl {
                            let s = state.salt[idx * nl + l];
                            let out = (s_range.0 - s).max(s - s_range.1);
                            if out > worst.0 {
                                worst = (out, idx * nl + l);
                            }
                        }
                    }
                    let (idx, l) = (worst.1 / nl, worst.1 % nl);
                    let e = idx / nn;
                    let z = state.eta.data[idx] + sigma.sigma_rho()[l] * depth(&state, idx);
                    println!(
                        "  furthest out: S {:.4} (range {:.4}..{:.4}; the reference there {:.4}) \
                         in element {e} node {} level {l} at z {z:.1}, column {:.1} m deep, \
                         speed there {:.3} m/s; the element's depths {}; thin columns in it: {}; \
                         the level's S in the element {}; the column's S {}",
                        state.salt[worst.1],
                        s_range.0,
                        s_range.1,
                        reference.at(z).1,
                        idx % nn,
                        depth(&state, idx),
                        state.u[worst.1].hypot(state.v[worst.1]),
                        depths(e),
                        (0..nn).filter(|&j| !wet(&state, e * nn + j)).count(),
                        (0..nn)
                            .map(|j| format!("{:.4}", state.salt[(e * nn + j) * nl + l]))
                            .collect::<Vec<_>>()
                            .join(" "),
                        (0..nl)
                            .map(|m| format!("{:.4}", state.salt[idx * nl + m]))
                            .collect::<Vec<_>>()
                            .join(" "),
                    );
                }
                let mut worst = (0.0_f64, 0usize);
                for idx in (0..n2).filter(|&idx| wet(&state, idx)) {
                    for l in 0..nl {
                        let t = state.temp[idx * nl + l];
                        let out = (t_range.0 - t).max(t - t_range.1);
                        if out > worst.0 {
                            worst = (out, idx * nl + l);
                        }
                    }
                }
                let (idx, l) = (worst.1 / nl, worst.1 % nl);
                let e = idx / nn;
                let z = state.eta.data[idx] + sigma.sigma_rho()[l] * depth(&state, idx);
                println!(
                    "  furthest out: T {:.3} (range {:.3}..{:.3}; the reference there {:.3}) in \
                     element {e} node {} level {l} at z {z:.1}, column {:.1} m deep, speed there \
                     {:.3} m/s; the element's depths {}; thin columns in it: {}",
                    state.temp[worst.1],
                    t_range.0,
                    t_range.1,
                    reference.at(z).0,
                    idx % nn,
                    depth(&state, idx),
                    state.u[worst.1].hypot(state.v[worst.1]),
                    depths(e),
                    (0..nn).filter(|&j| !wet(&state, e * nn + j)).count()
                );
                // … and where the layers run fastest
                let fastest = (0..n2)
                    .filter(|&idx| wet(&state, idx))
                    .flat_map(|idx| idx * nl..(idx + 1) * nl)
                    .max_by(|&a, &b| {
                        let speed = |p: usize| state.u[p].hypot(state.v[p]);
                        speed(a).total_cmp(&speed(b))
                    })
                    .unwrap_or(0);
                let (idx, l) = (fastest / nl, fastest % nl);
                let e = idx / nn;
                println!(
                    "  fastest layer: {:.3} m/s in element {e} node {} level {l}, column {:.1} m \
                     deep; the element's depths {}; thin columns in it: {}",
                    state.u[fastest].hypot(state.v[fastest]),
                    idx % nn,
                    depth(&state, idx),
                    depths(e),
                    (0..nn).filter(|&j| !wet(&state, e * nn + j)).count()
                );
                // … and how far out the elements off the 2D kernel's
                // subcells are
                println!(
                    "  off the subcells: T {:.2e} °C (element {}) and S {:.2e} (element {}) outside",
                    off[0].0, off[0].1, off[1].0, off[1].1
                );
                println!(
                    "  the most so far: T {:.2e} °C and S {:.2e}; off the subcells T {:.2e} °C (element {}) and S {:.2e} (element {})",
                    most[0], most[1], most_off[0].0, most_off[0].1, most_off[1].0, most_off[1].1
                );
                let limits = physics.time_step_limits(&state, 2.0, scheme);
                println!(
                    "  the step's bounds: advection {:.2} s (element {}), vertical {:.2} s (element {}), sloping levels {:.2} s",
                    limits.advection.dt,
                    limits.advection.element,
                    limits.vertical.dt,
                    limits.vertical.element,
                    limits.sloping_levels.dt
                );
                if physics.implicit_vertical_advection.is_some() {
                    let stats = physics.take_implicit_advection_stats();
                    println!(
                        "  implicit vertical advection: {} columns at the most, largest outflow Courant number {:.2}",
                        stats.columns, stats.largest_courant
                    );
                }
            }
            println!(
                "seiche, {until:5.1} min: current {current:.3} m/s, layer speed {speed:.3} m/s, \
                 T {:.2e} °C and S {:.2e} outside their start's ranges, volume {:+.1e}, heat \
                 {:+.1e}, salt {:+.1e}, energy {:.4} of its start (largest rise over a step {:.1e})",
                report.outside[0],
                report.outside[1],
                report.totals[0],
                report.totals[1],
                report.totals[2],
                report.energy,
                report.rise
            );
            reports.push(report);
        }
        reports
    }

    /// Probe (P1.3): [`patch_seiche`] on the terrace fixture (`DGRS_FIXTURE`
    /// for another), a tilt of `DGRS_TILT` (0.5 m), steps of `DGRS_DT` (5 s)
    /// to the minutes `DGRS_MINUTES` ("5,10,20,30,45,60"), with the probes'
    /// switches (`probed_shore_flux`); `DGRS_FRACTION` of the reference's
    /// stratification (1; 0: one T and S everywhere; `DGRS_DUMP=1` says
    /// where T is furthest out).
    #[test]
    #[ignore = "probe: a seiche in the patch fixture"]
    fn probe_patch_seiche() {
        let minutes: Vec<f64> = std::env::var("DGRS_MINUTES")
            .unwrap_or_else(|_| "5,10,20,30,45,60".into())
            .split(',')
            .filter_map(|m| m.parse().ok())
            .collect();
        let (physics, rest) = terrace_patch_physics(None);
        let scheme = match env_or("DGRS_RK", 3.0) as usize {
            43 => SspScheme::Rk43,
            _ => SspScheme::Rk3,
        };
        patch_seiche(
            &physics,
            &rest,
            env_or("DGRS_TILT", 0.5),
            env_or("DGRS_DT", 5.0),
            &minutes,
            scheme,
            env_or("DGRS_FRACTION", 1.0),
        );
    }

    /// The vertical tracer scheme of `DGRS_VADV` (centred, akima, hermite,
    /// upwind, tvd), if any (the probes').
    fn probed_vertical_advection() -> Option<VerticalAdvection> {
        match std::env::var("DGRS_VADV").as_deref() {
            Ok("centred") => Some(VerticalAdvection::Centred),
            Ok("akima") => Some(VerticalAdvection::Akima),
            Ok("hermite") => Some(VerticalAdvection::HermiteMean),
            Ok("upwind") => Some(VerticalAdvection::Upwind),
            Ok("tvd") => Some(VerticalAdvection::Tvd),
            _ => None,
        }
    }

    /// Probe (TODO P1.3): [`terrace_patch_run`] with the scheme from
    /// `DGRS_VADV` (as [`probe_terrace_spectrum`]), the weight `DGRS_WEIGHT`,
    /// to the hours `DGRS_HOURS` ("1,2,4,6,8").
    #[test]
    #[ignore = "probe: the terrace fixture at rest over hours"]
    fn probe_terrace_run() {
        set_curvature_weight();
        let hours: Vec<f64> = std::env::var("DGRS_HOURS")
            .unwrap_or_else(|_| "1,2,4,6,8".into())
            .split(',')
            .map(|h| h.parse().expect("DGRS_HOURS"))
            .collect();
        terrace_patch_run(probed_vertical_advection(), &hours, env_or("DGRS_DT", 5.0));
    }

    /// TODO P1.3 gate: the first three hours of the terrace fixture, seeded
    /// (the gate of 2026-10-04, when the vertical scheme about the rest state
    /// took out the 36-min mode of the smoothed Frøya coastline mesh): the
    /// largest speed at 3 h is below twice the one at 1 h. About the
    /// reference profile: measured 4.7e-7 → 3.7e-7 m/s (the seed's own
    /// internal waves). The twelve hours are the gate below.
    #[test]
    fn a_terrace_beside_a_shore_element_stays_at_rest_about_its_reference() {
        let speeds = terrace_patch_run(None, &[1.0, 3.0], 5.0);
        assert!(
            speeds[1] < 2.0 * speeds[0],
            "about its reference the terrace grew: {speeds:?}"
        );
    }

    /// TODO P1.3 gate: a terrace of the smoothed Frøya coastline bed (22.6 m
    /// beside 30.6 and 41 m, where the bed levels cross the pycnocline's
    /// lower flank) beside a shore element with a dry node, at rest in the
    /// summer pycnocline, seeded with 1e-6 °C: over 12 h nothing grows.
    ///
    /// About its reference stratification the scheme conserves a
    /// pseudo-energy to first order (`Hydrostatic3D::with_reference_profile`,
    /// `docs/stratified-rest-over-steep-beds.md`): measured 3.7e-7 m/s at 3 h
    /// and 4.6e-7 m/s at 12 h, the seed's own internal waves. Before, the
    /// σ-pairs scheme grew an oscillatory mode here with an e-folding of
    /// ≈ 2 h (4.2e-7 m/s at 3 h, 1.3e-5 m/s at 12 h), and with the vertical
    /// scheme taken about no reference a real one of 33 min.
    #[test]
    fn a_terrace_beside_a_shore_element_stays_at_rest_for_twelve_hours() {
        let speeds = terrace_patch_run(None, &[3.0, 12.0], 5.0);
        assert!(
            speeds[1] < 2.0 * speeds[0],
            "about its reference the terrace grew: {speeds:?}"
        );
    }

    /// TODO P1.3 gate: a steep shore element of the Frøya coastline bed
    /// that is not smoothed holds at rest about the reference
    /// ([`shore_patch`]: element 2926's patch, its element 17 with nodes
    /// from 71 m of water to land) with
    /// `ShoreScheme::FirstOrder`. The pseudo-energy of a
    /// random departure (1e-6 in every field, the volume, the heat and the
    /// salt kept) falls from 2 h to 8 h and never rises over a step, in 30 s
    /// steps: measured 0.3217 of its start at 2 h, 0.2421 at 8 h (0.204 at
    /// 96 h in 5 s steps).
    ///
    /// So it does with `ShoreScheme::ShallowLines`, the default (0.3212,
    /// 0.2416),
    /// and `ShoreScheme::State`, the default until 2026-12-27
    /// (0.3260 at 2 h, 0.2508 at 8 h, 0.2146 at 36 h). With HLL at the
    /// element faces, which damped the depth-mean flow's shear at the speed
    /// of the surface waves until 2026-12-23, the same departure grew with
    /// the last (0.3254, 2.50, and 1.1e12 at 36 h), a real eigenvalue 1.272
    /// of the 1800 s map, in the depth-mean flow through element 17 and the
    /// bed layer of its 18 and 24 m nodes. Its mass flux is still not the
    /// adjoint of its pressure force about rest
    /// (`docs/stratified-rest-over-steep-beds.md`, "The shore elements'
    /// barotropic exchange"), so nothing but this run says that it holds.
    #[test]
    fn a_steep_shore_element_holds_at_rest_with_every_shore_scheme() {
        let hours = [2.0, 8.0];
        for shore in [
            ShoreScheme::ShallowLines,
            ShoreScheme::FirstOrder,
            ShoreScheme::State,
        ] {
            let options = PatchOptions {
                shore,
                ..PatchOptions::default()
            };
            let (physics, rest) = patch_physics(shore_patch(), None, options);
            let (history, rise) = pseudo_energy_history(&physics, &rest, 30.0, &hours);
            println!("{shore:?}: {history:?} of the start, rising by {rise:.1e} at the most");
            assert!(
                history[1] < 0.8 * history[0] && rise <= 1e-9,
                "{shore:?}: the pseudo-energy went {history:?} of its start, rising by \
                 {rise:.2e} over a step"
            );
        }
    }

    /// [`a_steep_shore_element_holds_at_rest_with_every_shore_scheme`]
    /// at the tidal runs' thin depth of 1 m (more of the shore elements'
    /// nodes are thin there) with the 3D stages of SSP-RK(4,3), and at P1
    /// (the bed at the elements' corners; no mode grows there with the
    /// default either): the pseudo-energy falls from 2 h to 6 h and never
    /// rises over a step. Measured 0.3232 → 0.2578 and 0.3481 → 0.2861.
    #[test]
    fn the_first_order_shore_flux_holds_at_a_thin_depth_of_one_metre_and_at_p1() {
        let hours = [2.0, 6.0];
        for (options, scheme) in [
            (
                PatchOptions {
                    thin: 1.0,
                    shore: ShoreScheme::FirstOrder,
                    ..PatchOptions::default()
                },
                SspScheme::Rk43,
            ),
            (
                PatchOptions {
                    order: 1,
                    shore: ShoreScheme::FirstOrder,
                    ..PatchOptions::default()
                },
                SspScheme::Rk3,
            ),
        ] {
            let (physics, rest) = patch_physics(shore_patch(), None, options);
            let (history, rise, _) =
                pseudo_energy_history_with(&physics, &rest, 30.0, &hours, scheme);
            assert!(
                history[1] < history[0] && rise <= 1e-9,
                "{options:?}, {scheme:?}: the pseudo-energy went {history:?} of its start, \
                 rising by {rise:.2e} over a step"
            );
        }
    }

    /// TODO P1.3 gate: two steep shore elements side by side hold at rest
    /// with the scheme at equal heights and the runs' SSP-RK(4,3) stages
    /// ([`shore_patch_9092`]: its elements 2 and 6, the mesh's 9092 and
    /// 9097, share a face with 77, 88 and 32 m of water and have land
    /// nodes). The pseudo-energy of a random departure falls at every step
    /// of 48 h in 18 s steps (the runs' step there is 18.35 s): measured
    /// 0.1968 of its start at 24 h and 0.1783 at 48 h (0.1590 at 192 h).
    ///
    /// What it guards is where the mass flux's head is taken
    /// (`MassFluxHead`, "Where the head is taken"): at the faces and on the
    /// shore elements' own interfaces. With the head at the faces alone,
    /// the scheme until 2026-12-10, the same departure went 0.2342 at 24 h,
    /// 0.4029 at 36 h, 1.480 at 48 h and 46.3 at 72 h (`probe_pseudo_energy`
    /// with `DGRS_FORCE=128 DGRS_RK=43` on this fixture), and the full
    /// coastline mesh grew at these two elements from 43 h. With SSP-RK3
    /// stages in 18 s steps that scheme did not grow by 192 h, so this gate
    /// takes SSP-RK(4,3). Without a head between two shore elements either
    /// (`DGRS_FORCE=160`) it was 0.1981 and 0.1815, rising at 2 steps in 3
    /// from 72 h on: the steps that rise are what tells that from the
    /// scheme within this gate's horizon. The controls are probes and not
    /// run here: where the head is taken is no switch of the model.
    #[test]
    fn two_shore_elements_side_by_side_hold_at_rest_at_equal_heights() {
        let options = PatchOptions {
            shore: ShoreScheme::FirstOrder,
            equal_heights: true,
            ..PatchOptions::default()
        };
        let (physics, rest) = patch_physics(shore_patch_9092(), None, options);
        let (history, rise, _) =
            pseudo_energy_history_with(&physics, &rest, 18.0, &[24.0, 48.0], SspScheme::Rk43);
        assert!(
            history[1] < history[0] && history[1] < 0.25 && rise <= 1e-9,
            "the pseudo-energy went {history:?} of its start, rising by {rise:.2e} over a step \
             (with the head at the faces alone it was 0.234 and 1.48)"
        );
    }

    /// The two steep shore fixtures hold at rest with the first-order
    /// shore flux on the lines with a shallow node alone
    /// (`ShoreScheme::ShallowLines`) and the scheme at equal heights:
    /// their shore elements have land nodes, and the lines beside those
    /// keep the 2D kernel's flux differencing (48 lines of 17 elements round
    /// 2926 at a thin depth of 1 m, 24 lines of 7 round 9092), with the
    /// force's adjoint of the pairs' water and the bound's couplings. The
    /// pseudo-energy of a random departure falls at every step with the 3D
    /// stages of SSP-RK(4,3). Measured round 2926: 0.3435 of its start at
    /// 2 h and 0.2739 at 8 h (0.2240 at 96 h, at half the step 0.2242);
    /// round 9092: 0.1967 at 24 h and 0.1774 at 48 h (0.1536 at 192 h, at
    /// half the step 0.1538). Without the lines 0.3437, 0.2742 and 0.1968,
    /// 0.1776: they change the decay by a part in a thousand.
    #[test]
    fn the_steep_shore_fixtures_hold_at_rest_on_the_shallow_lines() {
        for (fixture, thin, dt, hours, lines) in [
            (shore_patch(), 1.0, 30.0, [2.0, 6.0], (17, 48)),
            (
                shore_patch_9092(),
                PatchOptions::default().thin,
                18.0,
                [24.0, 48.0],
                (7, 24),
            ),
        ] {
            let options = PatchOptions {
                thin,
                shore: ShoreScheme::ShallowLines,
                equal_heights: true,
                ..PatchOptions::default()
            };
            let (physics, rest) = patch_physics(fixture, None, options);
            assert_eq!(lines_on_pairs(&physics, &rest), lines, "test regime");
            let (history, rise, _) =
                pseudo_energy_history_with(&physics, &rest, dt, &hours, SspScheme::Rk43);
            assert!(
                history[1] < history[0] && rise <= 1e-9,
                "thin depth {thin} m: the pseudo-energy went {history:?} of its start, rising \
                 by {rise:.2e} over a step"
            );
        }
    }

    /// TODO P1.3 gate (the review of 2026-12-25): what
    /// `[bathymetry.slopes_3d] layers_only` makes of a steep shore settles.
    /// The layers of [`shore_patch`] lie on its bed smoothed for the
    /// pycnocline, its depth mean on the bed as it is, with the layers'
    /// shores and 3.43 m of water elsewhere (two thin depths of 1 m under
    /// the low water): 0.10 to 2.80 times as deep. The shore elements'
    /// interfaces carry the depth mean alone, on every line
    /// ([`ShoreScheme::FirstOrder`]) or on those with a shallow node
    /// ([`ShoreScheme::ShallowLines`], 55 lines on the pairs). The
    /// pseudo-energy falls with every step.
    ///
    /// Measured (2026-12-25): 0.3429 of the start at 2 h on both, over one
    /// bed (the layers') 0.3429 and 0.3428. This does not tell the force
    /// that is the adjoint of the pass from one that reads its shores on the
    /// layers' bed: that settles alike over 6 h (0.2737 and 0.2744, on one
    /// bed 0.2736 and 0.2734). The identity's gate in
    /// `solver::rhs::baroclinic` does.
    #[test]
    fn a_steep_shore_settles_with_its_flow_on_the_bed_that_is_not_smoothed() {
        for shore in [ShoreScheme::FirstOrder, ShoreScheme::ShallowLines] {
            let options = PatchOptions {
                thin: 1.0,
                shore,
                smoothed_for: Some(19.0),
                ..PatchOptions::default()
            };
            let (mut physics, rest) = patch_physics(shore_patch(), None, options);
            let mut own = shore_patch().1;
            own.n_elements = physics.mesh.n_elements;
            let (mesh, ops, geom) = (&physics.mesh, &physics.ops, &physics.geom);
            own.compute_gradients(ops, geom);
            own.share_shores(mesh, ops, geom, &physics.bathymetry, 3.43);
            let (least, most) = own
                .data
                .iter()
                .zip(&physics.bathymetry.data)
                .filter(|(_, layers)| **layers < 0.0)
                .map(|(own, layers)| own / layers)
                .fold((f64::INFINITY, 0.0_f64), |(lo, hi), r| {
                    (lo.min(r), hi.max(r))
                });
            assert!(least < 0.2 && most > 2.5, "test regime: {least} to {most}");
            physics.swe_physics.bathymetry = Some(Arc::new(own));
            let (history, rise, _) =
                pseudo_energy_history_with(&physics, &rest, 30.0, &[0.5, 1.0], SspScheme::Rk43);
            assert!(
                history[1] < history[0] && history[0] < 0.5 && rise <= 1e-9,
                "{shore:?}: the pseudo-energy went {history:?} of its start, rising by \
                 {rise:.2e} over a step"
            );
        }
    }

    /// Where the mass flux's head is on a shore element's own interfaces
    /// (`MassFluxHead::subcell`): after a step from a seeded departure on
    /// [`shore_patch_9092`], a fully wet element has none, an interface
    /// with a thin column has none, and the shore elements have one between
    /// their columns that are not thin.
    #[test]
    fn the_shore_elements_interfaces_carry_the_mass_fluxs_head() {
        use crate::solver::rhs::subcells::{line_node, subcell_interfaces, subcell_slot};
        let options = PatchOptions {
            shore: ShoreScheme::FirstOrder,
            equal_heights: true,
            ..PatchOptions::default()
        };
        let (physics, rest) = patch_physics(shore_patch_9092(), None, options);
        let mut state = rest.clone();
        // Warmer water in every other column: pressure differences on every
        // interface between two columns of water
        let (nn, nl) = (state.n_nodes, state.n_levels);
        for idx in (0..state.n_elements * nn).step_by(2) {
            for t in &mut state.temp[idx * nl..(idx + 1) * nl] {
                *t += 1e-3;
            }
        }
        let mut integrator = ModeSplitIntegrator::new();
        physics.update_density(&mut state);
        integrator.step(&mut state, &physics, 1.0, 0.0);
        let head = physics
            .swe_physics
            .mass_flux_head
            .as_deref()
            .expect("the scheme has the head");
        let n1 = physics.ops.n_1d;
        let thin = physics.min_column_depth;
        let bed = &physics.bathymetry.data;
        let depth = |k: usize, i: usize| rest.eta.data[k * nn + i] - bed[k * nn + i];
        let (mut shore_elements, mut headed) = (0, 0);
        for k in 0..rest.n_elements {
            let shore = (0..nn).any(|i| depth(k, i) < thin);
            shore_elements += usize::from(shore);
            if !shore {
                for slot in 0..subcell_interfaces(n1) {
                    assert_eq!(
                        head.subcell(k, slot),
                        0.0,
                        "fully wet element {k}, slot {slot}"
                    );
                }
                continue;
            }
            for dir in 0..2 {
                for line in 0..n1 {
                    for a in 0..n1 - 1 {
                        let (i, j) = (line_node(n1, dir, line, a), line_node(n1, dir, line, a + 1));
                        let value = head.subcell(k, subcell_slot(n1, dir, line, a));
                        if depth(k, i) < thin || depth(k, j) < thin {
                            assert_eq!(value, 0.0, "element {k}: a thin column at {i} or {j}");
                        } else {
                            assert!(value != 0.0, "element {k}: no head between {i} and {j}");
                            headed += 1;
                        }
                    }
                }
            }
        }
        assert!(
            shore_elements == 7 && headed > 0,
            "{shore_elements} shore elements, {headed} interfaces with a head"
        );
    }

    /// The first-order shore flux where an element's shallowest column lies
    /// between the thin depth and twice it. Such an element is on the 2D
    /// kernel's subcells (`Hydrostatic3D::SUBCELL_DEPTH_RATIO`) and moves
    /// its layers through their interfaces, with no thin column in it.
    /// The force must then go along the subcell interfaces there and not
    /// the pairs, which have no
    /// transport to be the adjoint of (`subcells::on_subcells`; with the
    /// switch or without since 2026-11-29).
    ///
    /// [`shore_patch`] has such elements at most thin depths but not at
    /// 0.1 m and 1 m, which is how the independent review found this
    /// (2026-11-29): at 0.5 m two elements share a 0.89 m node, at 2 m there
    /// are nine. The pseudo-energy of a random departure, in 30 s steps:
    /// at 0.5 m 0.2486 of its start at 8 h and 0.2213 at 24 h, at 2 m 0.3314
    /// at 2 h and 0.2606 at 8 h, never rising over a step. With the pairs'
    /// force in those elements (the switch as it first was) it went 0.277 →
    /// 4.10 at 0.5 m, and to 51.8 at 2 h and NaN by 16 h at 2 m.
    ///
    /// The horizons are that failure's. From a thin depth of 1.2 m the
    /// fixture also has a slow mode (a 1.1 m column between deep ones is
    /// then thin: a real eigenvalue 1.0196 of the 1800 s map), which 8 h at
    /// 2 m do not see and which is open (`notes/geometry-mesh.md`, "48 h is
    /// too short for a slow mode").
    #[test]
    fn the_first_order_shore_flux_holds_an_element_between_the_thin_depth_and_twice_it() {
        for (thin, hours) in [(0.5, [8.0, 24.0]), (2.0, [2.0, 8.0])] {
            let options = PatchOptions {
                thin,
                shore: ShoreScheme::FirstOrder,
                ..PatchOptions::default()
            };
            let (physics, rest) = patch_physics(shore_patch(), None, options);
            // The fixture has such an element at this thin depth
            let (_, between) = shore_elements(&physics, &rest);
            assert!(
                between > 0,
                "thin depth {thin} m: no element between it and twice it"
            );
            let (history, rise) = pseudo_energy_history(&physics, &rest, 30.0, &hours);
            println!(
                "thin depth {thin} m: {between} elements between it and twice it, the \
                 pseudo-energy {history:?} of its start"
            );
            assert!(
                history[1] < history[0] && rise <= 1e-9,
                "thin depth {thin} m ({between} elements between it and twice it): the \
                 pseudo-energy went {history:?} of its start, rising by {rise:.2e} over a step"
            );
        }
    }

    /// TODO P1.3 gate: flow over the steep shore elements of [`shore_patch`]
    /// with `ShoreScheme::FirstOrder` and `ShallowLines`. A seiche (the free
    /// surface tilted by 0.5 m across the patch, the stratification level)
    /// runs for 20 min in 5 s steps: about four periods, the depth-mean
    /// current in water deeper than 10 m 0.19 m/s at 2 min, 0.10 at 5 min and
    /// 0.07 at 10 min (the layers' 0.5 m/s), at a thin depth of 0.1 m with
    /// SSP-RK3 and of 1 m with SSP-RK(4,3).
    ///
    /// - The volume, the heat and the salt hold to round-off: 1e-11 (measured
    ///   1e-13 over the 240 steps).
    /// - The pseudo-energy of the departure from rest never rises over a
    ///   step, by more than 1e-6 (measured: not at all), and is below 5 % of
    ///   its start at the end (measured 3.2 and 3.4 %): the Riemann fluxes
    ///   and the bottom drag take it. The lines keep twice the current at
    ///   20 min (0.050 m/s against 0.024) and 8.2 % of the energy; below 12 %
    ///   asserted.
    /// - The current is that of the test: at least 0.15 m/s at 2 min.
    ///
    /// The control is `ShoreScheme::State` (the subcells' limited slopes): its
    /// pseudo-energy rises over single steps, by 2.3e-3 within 5 min (6.5e-3
    /// within 10), the work of the free surface on the flow that also grows
    /// the fixture at rest.
    ///
    /// **Not kept: the tracers' range** (its own gate, ignored while it is
    /// open: [`a_seiche_over_a_steep_shore_keeps_its_tracers_in_range`]). A
    /// mutant this gate does not catch: without the depth-mean force along
    /// the subcell interfaces (step 5) the seiche is the same to four
    /// digits; that force's gate is the exchange's identity in
    /// `solver::rhs::baroclinic`.
    #[test]
    fn a_seiche_over_a_steep_shore_keeps_its_inventories_and_its_energy_falls() {
        let minutes = [2.0, 5.0, 20.0];
        for (thin, scheme, shore, left) in [
            (0.1, SspScheme::Rk3, ShoreScheme::FirstOrder, 0.05),
            (1.0, SspScheme::Rk43, ShoreScheme::FirstOrder, 0.05),
            (1.0, SspScheme::Rk43, ShoreScheme::ShallowLines, 0.12),
        ] {
            let options = PatchOptions {
                thin,
                shore,
                ..PatchOptions::default()
            };
            let (physics, rest) = patch_physics(shore_patch(), None, options);
            let reports = patch_seiche(&physics, &rest, 0.5, 5.0, &minutes, scheme, 1.0);
            let last = reports[2];
            assert!(
                reports[0].current >= 0.15,
                "thin {thin} m: no flow to speak of, {:?}",
                reports[0]
            );
            assert!(
                last.totals.iter().all(|t| t.abs() < 1e-11),
                "thin {thin} m: the volume, the heat or the salt changed: {last:?}"
            );
            assert!(
                last.rise <= 1e-6 && last.energy < left,
                "thin {thin} m: the pseudo-energy rose over a step or stayed: {last:?}"
            );
        }
        // The control: the subcells' limited slopes
        let options = PatchOptions {
            shore: ShoreScheme::State,
            ..PatchOptions::default()
        };
        let (physics, rest) = patch_physics(shore_patch(), None, options);
        let reports = patch_seiche(
            &physics,
            &rest,
            0.5,
            5.0,
            &minutes[..2],
            SspScheme::Rk3,
            1.0,
        );
        assert!(
            reports[1].rise > 1e-3,
            "the control's pseudo-energy no longer rises over a step: {:?}",
            reports[1]
        );
    }

    /// TODO P1.3 gate: the seiche of
    /// [`a_seiche_over_a_steep_shore_keeps_its_inventories_and_its_energy_falls`]
    /// on the bed that is not smoothed, with the scheme at equal heights
    /// ([`Hydrostatic3D::with_equal_heights`]) and the first-order shore
    /// flux, keeps T and S in the range of their start as well as the
    /// control does and better: the same seiche over the same bed smoothed
    /// for the pycnocline ([`ElementSlopeBound::for_pycnocline`], 19 m),
    /// whose levels do not cross it, with today's σ-pairs.
    ///
    /// The thresholds are the control's, not round-off. No scheme without a
    /// limiter keeps the range here: the layers' fluxes take central values
    /// (an upwind value along a level moved a steep shore's stratification
    /// by 8e-3 °C at rest), and a central scheme is not monotone. The
    /// control, whose levels lie along the stratification, leaves the range
    /// by 3.81e-2 °C and 1.46e-2 in S after 5 min and by 2.35e-2 °C and
    /// 8.73e-3 after 20 min. Measured 2026-12-10, with the routes on the
    /// shore elements' own interfaces ([`Hydrostatic3D::with_shore_routes`];
    /// 5 and 20 min; HLL at the element faces):
    ///
    /// - without a limiter, the scheme 4.02e-5 and 4.25e-5 °C, 4.2e-6 and
    ///   6.0e-7 in S: a thousandth of the control's. Asserted: under a
    ///   hundredth of the control's, run beside it.
    /// - with the runs' limiter (its columns at equal heights) 4.04e-5 and
    ///   4.28e-5 °C, 1.3e-6 and 8.5e-7 in S; the control with today's
    ///   limiter 6.79e-5 and 1.03e-4 °C, 2.74e-6 and 2.00e-6 in S.
    ///   Asserted: 1e-4 °C and 1e-4 in S. (1e-5 in S until 2026-12-23. With
    ///   the shear at the faces carried by the water the seiche keeps twice
    ///   the current at 20 min, and S is 5.6e-6 and 3.0e-5 outside at 5 and
    ///   20 min, 8.6e-5 at the most over 80 min; the control 1.4e-2.)
    ///
    /// Without the shore routes (the scheme of 2026-12-07, the mutant here)
    /// it was 4.74e-3 and 3.13e-3 °C, 1.04e-3 and 8.13e-4 in S without a
    /// limiter, an eighth of the control's, and with the limiter 8.62e-5
    /// and 4.24e-5 °C, 5.21e-5 and 3.78e-5 in S, the salt 19 times the
    /// control's: the value furthest out was the bed layer of a 71 m column
    /// in a shore element, joined along its level to the beds of the
    /// shallow columns beside it. Asserted: over a twentieth of the
    /// control's without a limiter.
    ///
    /// Before the routes (σ-pairs on this bed) it was 0.17 to 0.20 °C and
    /// 0.06 in S, and 0.33 °C with the limiter
    /// (`notes/geometry-mesh.md`, "The tangent's share").
    #[test]
    fn a_seiche_over_a_steep_shore_keeps_its_tracers_in_range() {
        let seiche = |options: PatchOptions, shore_routes: bool| {
            let (physics, rest) = patch_physics(shore_patch(), None, options);
            let physics = if shore_routes {
                physics
            } else {
                physics.with_shore_routes(false)
            };
            patch_seiche(&physics, &rest, 0.5, 5.0, &[5.0, 20.0], SspScheme::Rk3, 1.0)
        };
        let at_heights = PatchOptions {
            shore: ShoreScheme::FirstOrder,
            equal_heights: true,
            ..PatchOptions::default()
        };
        let routes = seiche(at_heights, true);
        let control = seiche(
            PatchOptions {
                shore: ShoreScheme::State,
                smoothed_for: Some(19.0),
                ..PatchOptions::default()
            },
            true,
        );
        let mutant = seiche(at_heights, false);
        for ((routes, control), mutant) in routes.iter().zip(&control).zip(&mutant) {
            println!(
                "without a limiter: {:?}, the control {:?}; without the shore routes {:?}",
                routes.outside, control.outside, mutant.outside
            );
            for f in 0..2 {
                assert!(
                    routes.outside[f] < 0.01 * control.outside[f],
                    "T or S further outside the start's range than a hundredth of the smoothed \
                     control's: {routes:?}, the control {control:?}"
                );
                assert!(
                    mutant.outside[f] > 0.05 * control.outside[f],
                    "without the shore routes T or S stay within a twentieth of the smoothed \
                     control's: {mutant:?}, the control {control:?}"
                );
            }
        }
        let limited = seiche(
            PatchOptions {
                limiter: true,
                ..at_heights
            },
            true,
        );
        for report in &limited {
            println!("with the limiter at equal heights: {:?}", report.outside);
            assert!(
                report.outside[0] < 1e-4 && report.outside[1] < 1e-4,
                "T or S outside the start's range with the limiter: {report:?}"
            );
        }
    }

    /// TODO P1.3 gate (the review of 2026-12-09): under a seiche of 2 m over
    /// the bed that is not smoothed (depth-mean currents of 0.78 m/s, layers
    /// at 2.2 m/s) the elements whose pairs the routes take keep T and S
    /// near the range of their start, with the scheme at equal heights and
    /// the runs' limiter. Measured over every step of the first 5 min (5 s
    /// steps): 1.8e-15 °C and 3.4e-3 in S at the most, the whole patch
    /// 1.1e-4 °C. Until the hops across more than a level kept only the
    /// jump the reference supports (`transport_3d::PAIR_REACH`, 2026-12-25)
    /// it was 6.8e-2 °C and 3.0e-2; until the advection held the cells below
    /// the beds beside them (`rhs::hold_lone_extrema`, the same day) 9.4e-2
    /// and 3.9e-2 (the bed that is smoothed, with σ-pairs: 0.17 °C and
    /// 6.3e-2 within 10 min). Asserted: 1e-3 °C and 7e-3.
    ///
    /// The control is the same scheme with the routes' climbs at the central
    /// value of their two cells beside `Ω` at the vertical scheme's
    /// ([`Hydrostatic3D::with_net_vertical_flux`] off, the scheme until the
    /// review): 1.7e-2 °C and 1.3e-2 (0.22 and 0.16 until the hops kept
    /// the supported jump alone). Asserted: over 5e-3 °C and 7e-3. The shore
    /// routes are not taken then, whatever
    /// [`Hydrostatic3D::with_shore_routes`] says (asserted: the same run
    /// to the bit). Their climbs at central values, explicit beside a split
    /// of `Ω` alone, are in no bound: taken, the routed elements were 26 °C
    /// out within 5 min and the patch 1e4 °C (the review of 2026-12-10).
    ///
    /// The shore elements (2026-12-10). Without the routes on their own
    /// interfaces ([`Hydrostatic3D::with_shore_routes`] off, the scheme
    /// until then) the patch as a whole was further out, 1.3 °C and 0.49:
    /// a shore element's 63 m column beside its dry node, its levels
    /// joined along σ to its neighbours' of 6 to 9 m. With them the patch
    /// is where its routed elements are. Asserted: the patch under 1e-3 °C
    /// and 7e-3, and over 0.5 °C without the shore routes.
    ///
    /// The runs take the vertical advection's implicit split
    /// ([`Hydrostatic3D::with_implicit_vertical_advection`]), and so does
    /// this gate: the shore routes' climbs pass the thin layers of shallow
    /// columns, at Courant numbers over one in these steps (explicit, the
    /// run is not a number by the fifth minute; the step's vertical bound
    /// counts them, `the_steps_vertical_bound_leaves_out_the_elements_on_the_subcells`).
    #[test]
    fn a_strong_seiche_keeps_the_routed_elements_tracers_in_range() {
        let seiche = |net: bool, shore_routes: bool| {
            let options = PatchOptions {
                shore: ShoreScheme::FirstOrder,
                equal_heights: true,
                limiter: true,
                ..PatchOptions::default()
            };
            let (physics, rest) = patch_physics(shore_patch(), None, options);
            let physics = physics
                .with_net_vertical_flux(net)
                .with_shore_routes(shore_routes)
                .with_implicit_vertical_advection(Default::default());
            patch_seiche(&physics, &rest, 2.0, 5.0, &[2.0, 5.0], SspScheme::Rk3, 1.0)
        };
        let reports = seiche(true, true);
        assert!(
            reports[0].current > 0.5,
            "test regime: the seiche is weak, {:?}",
            reports[0]
        );
        for report in &reports {
            println!(
                "the routed elements so far: {:?} (the patch {:?})",
                report.most_outside_off_subcells, report.most_outside
            );
            assert!(
                report.totals.iter().all(|t| t.abs() < 1e-11),
                "the volume, the heat or the salt changed: {report:?}"
            );
        }
        let [t, s] = reports[1].most_outside_off_subcells;
        assert!(
            t < 1e-3 && s < 7e-3,
            "T or S of the routed elements outside the start's range: {:?}",
            reports[1]
        );
        let [t, s] = reports[1].most_outside;
        assert!(
            t < 1e-3 && s < 7e-3,
            "T or S of the patch outside the start's range: {:?}",
            reports[1]
        );
        let control = seiche(false, true);
        println!(
            "the control (central climbs) so far: {:?}",
            control[1].most_outside_off_subcells
        );
        let [t, s] = control[1].most_outside_off_subcells;
        assert!(
            t > 5e-3 && s > 7e-3,
            "the control: the climbs at central values keep the range ({:?})",
            control[1]
        );
        let bits = |reports: &[SeicheReport]| -> Vec<u64> {
            reports
                .iter()
                .flat_map(|r| {
                    r.most_outside
                        .into_iter()
                        .chain(r.most_outside_off_subcells)
                })
                .map(f64::to_bits)
                .collect()
        };
        assert_eq!(
            bits(&control),
            bits(&seiche(false, false)),
            "the shore routes are taken with their climbs at central values"
        );
        let control = seiche(true, false);
        println!(
            "the control (no shore routes) so far: the patch {:?}, the routed elements {:?}",
            control[1].most_outside, control[1].most_outside_off_subcells
        );
        assert!(
            control[1].most_outside[0] > 0.5 && control[1].most_outside_off_subcells[0] < 0.15,
            "the control: the shore elements keep the range without their routes ({:?})",
            control[1]
        );
    }

    /// TODO P1.3 gate (2026-12-10): the step's vertical bound holds a run
    /// with explicit vertical advection over the shore routes' climbs
    /// ([`Hydrostatic3D::with_shore_routes`]). The 2 m seiche of
    /// [`a_strong_seiche_keeps_the_routed_elements_tracers_in_range`] with
    /// the runs' limiter and no implicit split, each step the model's own
    /// ([`Hydrostatic3D::compute_dt_ssp`], 5 s at the most). A shore
    /// element's deep column sends its water up through the thin layers at
    /// its top to the shallow column beside it: the bound falls to 0.49 s
    /// (154 steps in the 5 min) where the pairs' climbs alone allow 2.6 s
    /// (0.27 s, 272 steps and 2.4 s until a route was bounded by the
    /// surface of the column it climbs, `crate::solver::rhs::routes`).
    /// Measured over every step of the first 5 min: the patch 9.4e-2 °C
    /// and 3.9e-2 in S outside its start's ranges, what it is with the
    /// implicit split. Asserted: under 0.15 °C and 7e-2, the inventories
    /// to round-off.
    ///
    /// The mutant is the bound as it was, of the same model without the
    /// shore routes (an element on the subcells counting for nothing): in
    /// its steps (63, of 2.6 s and more) T is 2.2e3 °C out at 5 min and
    /// 1.3e4 °C at the most within them (asserted: over 1 °C).
    #[test]
    fn a_strong_seiche_in_explicit_steps_holds_at_the_steps_bound_with_the_shore_routes() {
        use std::cell::Cell;
        let model = |shore_routes: bool| {
            let options = PatchOptions {
                shore: ShoreScheme::FirstOrder,
                equal_heights: true,
                limiter: true,
                ..PatchOptions::default()
            };
            let (physics, rest) = patch_physics(shore_patch(), None, options);
            (physics.with_shore_routes(shore_routes), rest)
        };
        let seiche = |bound_with_shore_routes: bool| {
            let (physics, rest) = model(true);
            let (pairs, _) = model(false);
            let (shortest, steps) = (Cell::new(f64::INFINITY), Cell::new(0_usize));
            let step = |state: &Solution3D| {
                let dt = if bound_with_shore_routes {
                    physics.compute_dt_ssp(state, 2.0, SspScheme::Rk3)
                } else {
                    // (its rates are of the state it was last asked about)
                    pairs.forget_net_vertical_rates();
                    pairs.compute_dt_ssp(state, 2.0, SspScheme::Rk3)
                }
                .min(5.0);
                shortest.set(shortest.get().min(dt));
                steps.set(steps.get() + 1);
                dt
            };
            let reports = patch_seiche_stepped(
                &physics,
                &rest,
                2.0,
                &step,
                &[2.0, 5.0],
                SspScheme::Rk3,
                1.0,
            );
            println!(
                "the bound {} the shore routes: {} steps, the shortest {:.3} s; the patch so far {:?}",
                if bound_with_shore_routes {
                    "with"
                } else {
                    "without"
                },
                steps.get(),
                shortest.get(),
                reports[1].most_outside
            );
            (reports, shortest.get())
        };
        let (reports, shortest) = seiche(true);
        assert!(
            reports[0].current > 0.5,
            "test regime: the seiche is weak, {:?}",
            reports[0]
        );
        for report in &reports {
            assert!(
                report.totals.iter().all(|t| t.abs() < 1e-11),
                "the volume, the heat or the salt changed: {report:?}"
            );
        }
        let [t, s] = reports[1].most_outside;
        assert!(
            t < 0.15 && s < 0.07,
            "T or S of the patch outside the start's range in steps of the bound: {:?}",
            reports[1]
        );
        let (mutant, shortest_pairs) = seiche(false);
        assert!(
            shortest < shortest_pairs,
            "test regime: the shore routes' climbs do not shorten the step ({shortest} s for \
             {shortest_pairs} s)"
        );
        // (not a number: further out than any)
        let out = mutant[1].most_outside[0];
        assert!(
            out.is_nan() || out > 1.0,
            "the mutant: steps of the bound without the shore elements' climbs keep the range \
             ({:?})",
            mutant[1]
        );
    }

    /// A resumed run's first bound with the shore routes
    /// ([`a_resumed_run_keeps_the_climbs_in_its_first_steps_bound`], which
    /// has no shore element; the review of 2026-12-10). 160 s into the 2 m
    /// seiche of the 2926 patch with the scheme at equal heights (1 s
    /// steps), the vertical bound is a shore element's (1.68 s, element 16,
    /// a dry node beside columns of 0.9 to 14 m; 13.4 s without the shore
    /// routes, asserted: more than twice it): the bound and every element's
    /// step of a model that forgot its rates (a resume) and takes them from
    /// the state are the stopped model's to the bit.
    ///
    /// (Until a route was bounded by the surface of the column it climbs,
    /// `crate::solver::rhs::routes`, the gate took the state after one
    /// minute, where element 33 bound at 2.65 s through such climbs; with
    /// the rule that instant's bound is 3.84 s, of an element off the
    /// subcells.)
    #[test]
    fn a_resumed_runs_first_bound_counts_the_shore_routes_climbs() {
        use crate::solver::rhs::subcells::on_subcells;
        let options = PatchOptions {
            shore: ShoreScheme::FirstOrder,
            equal_heights: true,
            limiter: true,
            ..PatchOptions::default()
        };
        let (physics, rest) = patch_physics(shore_patch(), None, options);
        let (ne, nn, nl) = (rest.n_elements, rest.n_nodes, rest.n_levels);
        let reference = physics.reference_profile().cloned().expect("a reference");
        let x_of = |idx: usize| {
            let (r, s) = (physics.ops.nodes_r[idx % nn], physics.ops.nodes_s[idx % nn]);
            physics
                .mesh
                .reference_to_physical(ElementIndex::new(idx / nn), r, s)[0]
        };
        let (x_min, x_max) = (0..ne * nn)
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), idx| {
                (lo.min(x_of(idx)), hi.max(x_of(idx)))
            });
        let mut state = rest.clone();
        for idx in 0..ne * nn {
            let level = (std::f64::consts::PI * (x_of(idx) - x_min) / (x_max - x_min)).cos();
            let bed = physics.bathymetry.data[idx];
            let eta = bed.max(level);
            state.eta.data[idx] = eta;
            for (l, &s) in physics.sigma.sigma_rho().iter().enumerate() {
                (state.temp[idx * nl + l], state.salt[idx * nl + l]) =
                    reference.at(eta + s * (eta - bed));
            }
        }
        physics.update_density(&mut state);
        physics.post_process(&mut state);
        let mut integrator = ModeSplitIntegrator::new();
        let dt = 1.0;
        for n in 0..160 {
            physics.update_density(&mut state);
            integrator.step(&mut state, &physics, dt, n as f64 * dt);
            physics.post_process(&mut state);
        }
        let bounds = |physics: &Physics| {
            let mut steps = vec![0.0; ne];
            physics.element_steps_into(&state, 2.0, SspScheme::Rk3, &mut steps);
            let limits = physics.time_step_limits(&state, 2.0, SspScheme::Rk3);
            (limits.vertical, steps)
        };
        let (kept, kept_steps) = bounds(&physics);
        let depth = |idx: usize| state.eta.data[idx] - physics.bathymetry.data[idx];
        let e = kept.element;
        println!("the vertical bound: {:.6} s, element {e}", kept.dt);
        assert!(
            on_subcells((0..nn).map(|i| depth(e * nn + i)), physics.subcell_depth()),
            "test regime: the vertical bound ({:.3} s) is element {e}'s, which is not on the \
             subcells",
            kept.dt
        );
        // ... and it is the shore routes' climbs that set it
        let (pairs, _) = patch_physics(shore_patch(), None, options);
        let pairs = pairs.with_shore_routes(false);
        pairs.forget_net_vertical_rates();
        let without = pairs.time_step_limits(&state, 2.0, SspScheme::Rk3).vertical;
        println!(
            "without the shore routes: {:.6} s, element {}",
            without.dt, without.element
        );
        assert!(
            kept.dt < 0.5 * without.dt,
            "test regime: the shore routes' climbs do not set the vertical bound ({:.3} s for \
             {:.3} s without them)",
            kept.dt,
            without.dt
        );
        physics.forget_net_vertical_rates();
        let (taken, taken_steps) = bounds(&physics);
        assert_eq!(
            (kept.dt.to_bits(), kept.element),
            (taken.dt.to_bits(), taken.element),
            "the vertical bound {:.6} s kept, {:.6} s taken from the state",
            kept.dt,
            taken.dt
        );
        let differing = kept_steps
            .iter()
            .zip(&taken_steps)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(differing, 0, "elements' steps differ after a resume");
    }

    /// TODO P1.3 gate (2026-12-09): the routes' climbs are in the implicit
    /// vertical advection's split
    /// (`Hydrostatic3D::with_implicit_vertical_advection` with
    /// `with_net_vertical_flux`). The 2 m seiche of
    /// [`a_strong_seiche_keeps_the_routed_elements_tracers_in_range`],
    /// without a limiter, in steps of 20 s or the step's own bounds but the
    /// vertical one, whichever is shorter (5.3 s at the shortest, up to 42
    /// times the vertical bound with the climbs, 0.2 s): with the implicit
    /// vertical advection the routed elements' T stays within 0.004 °C of
    /// the range of its start for 10 min, which is the scheme's own value
    /// without a limiter (0.003 °C in steps of 10 s, 0.002 in 5). Asserted:
    /// under 0.1 °C, and the inventories to round-off.
    ///
    /// Until 2026-12-27 every step was 20 s, three times and more the
    /// horizontal bound while the water runs back up the shore: what left
    /// the range then was the horizontal advection's (0.29 °C, and 3.2 with
    /// the shore's faster currents since the damping by pairs of nodes).
    ///
    /// The control is the same run in explicit steps (asserted: over
    /// 10 °C). A split of `Ω` alone, the scheme until 2026-12-09, was the
    /// mutant: 49 °C, the climbs explicit at their own Courant number.
    #[test]
    fn a_strong_seiche_in_long_steps_holds_with_the_climbs_in_the_implicit_split() {
        let seiche = |implicit: bool| {
            let options = PatchOptions {
                shore: ShoreScheme::FirstOrder,
                equal_heights: true,
                ..PatchOptions::default()
            };
            let (physics, rest) = patch_physics(shore_patch(), None, options);
            let physics = if implicit {
                physics.with_implicit_vertical_advection(Default::default())
            } else {
                physics
            };
            let step = |state: &Solution3D| {
                let limits = physics.time_step_limits(state, 2.0, SspScheme::Rk3);
                limits.step(false, SspScheme::Rk3).min(20.0)
            };
            let reports =
                patch_seiche_stepped(&physics, &rest, 2.0, &step, &[10.0], SspScheme::Rk3, 1.0);
            (reports, physics.take_implicit_advection_stats())
        };
        let (reports, stats) = seiche(true);
        let report = &reports[0];
        println!(
            "implicit in {} columns at the most (outflow Courant number {:.2}): the routed elements {:?}, the patch {:?}",
            stats.columns,
            stats.largest_courant,
            report.most_outside_off_subcells,
            report.most_outside
        );
        assert!(
            stats.columns > 0,
            "test regime: nothing was implicit, {stats:?}"
        );
        assert!(
            report.totals.iter().all(|t| t.abs() < 1e-11),
            "the volume, the heat or the salt changed: {report:?}"
        );
        assert!(
            report.most_outside_off_subcells[0] < 0.1,
            "T of the routed elements outside the start's range: {report:?}"
        );
        let (control, _) = seiche(false);
        println!(
            "the control (explicit steps): {:?}",
            control[0].most_outside_off_subcells
        );
        // (not a number, if it has blown up, is the control's outcome too)
        let outside = control[0].most_outside_off_subcells[0];
        assert!(
            outside.is_nan() || outside >= 10.0,
            "the control: explicit steps past the vertical bound hold ({:?})",
            control[0]
        );
    }

    /// A mixed water column under a stratified reference keeps its one T
    /// and S in the seiche over the steep shore of [`shore_patch`] (the
    /// free surface tilted by 0.5 m, 20 min in steps of 1 s): to 1e-9 of
    /// their values (measured 2026-11-29: 6e-13 °C and 1.7e-11 at 2.5 s
    /// steps). The anomaly of such water about the reference is the
    /// reference negated, whose σ-form error drives layer speeds of 0.5 to
    /// 1 m/s over the straddles: the steps are short for that (at 2.5 s the
    /// run, with or without the reference's advection, loses its constancy
    /// from 30 min and blows up by 45).
    ///
    /// With the linear share of the tangent (`θ = r`, the scheme until
    /// 2026-11-29) T left its value from round-off with an e-folding of
    /// 28 s: 6e-4 °C at 15 min and 8.5 °C at 20 (at 2.5 s steps; the same at
    /// 1 s), S by 3 within 15 min; a twin started 1e-9 apart was 3e-4 apart
    /// in S at 10 min. The share's own gate is
    /// `the_tangents_share_is_flat_at_a_mixed_tracer_and_at_the_reference`.
    #[test]
    fn a_mixed_column_stays_mixed_in_a_seiche_over_a_steep_shore() {
        let (physics, rest) = patch_physics(shore_patch(), None, PatchOptions::default());
        let reports = patch_seiche(
            &physics,
            &rest,
            0.5,
            1.0,
            &[10.0, 20.0],
            SspScheme::Rk3,
            0.0,
        );
        assert!(
            reports[0].speed > 0.3,
            "test regime: the layers barely move, {:?}",
            reports[0]
        );
        for report in &reports {
            assert!(
                report.outside[0] < 1e-9 && report.outside[1] < 1e-9,
                "T or S left their one value: {report:?}"
            );
            assert!(
                report.totals.iter().all(|t| t.abs() < 1e-11),
                "the volume, the heat or the salt changed: {report:?}"
            );
        }
    }

    /// Probe: a hash of the fixture's state (`DGRS_FIXTURE` for another
    /// patch) after `DGRS_STEPS` (200) steps of `DGRS_DT` (5 s) from a
    /// tilted free surface (`DGRS_TILT`, 0.3 m), with the 3D stages of
    /// `DGRS_RK`, and of the 2D module's RHS of that state: two builds give
    /// the same bits or they do not.
    #[test]
    #[ignore = "probe: the bits of the fixture's state after steps"]
    fn probe_state_bits() {
        use crate::physics::PhysicsModule;
        let (physics, mut state) = terrace_patch_physics(None);
        let (nn, nl) = (state.n_nodes, state.n_levels);
        let reference = physics.reference_profile().expect("a reference").clone();
        let sigma = physics.sigma.clone();
        let tilt = std::env::var("DGRS_TILT")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(0.3);
        for idx in 0..state.n_elements * nn {
            let (r, s) = (physics.ops.nodes_r[idx % nn], physics.ops.nodes_s[idx % nn]);
            let [x, _] = physics
                .mesh
                .reference_to_physical(ElementIndex::new(idx / nn), r, s);
            let eta = physics.bathymetry.data[idx].max(tilt * (x / 1500.0).sin());
            state.eta.data[idx] = eta;
            let depth = eta - physics.bathymetry.data[idx];
            for (l, &s) in sigma.sigma_rho().iter().enumerate() {
                (state.temp[idx * nl + l], state.salt[idx * nl + l]) =
                    reference.at(eta + s * depth);
            }
        }
        let hash = |values: &[f64]| {
            values.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, v| {
                (h ^ v.to_bits()).wrapping_mul(0x0000_0100_0000_01b3)
            })
        };
        let number = |key: &str, default: f64| {
            std::env::var(key)
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
                .unwrap_or(default)
        };
        let scheme = match number("DGRS_RK", 3.0) as usize {
            43 => SspScheme::Rk43,
            _ => SspScheme::Rk3,
        };
        let mut integrator = ModeSplitIntegrator::new().with_baroclinic_scheme(scheme);
        let dt = number("DGRS_DT", 5.0);
        let steps = number("DGRS_STEPS", 200.0) as usize;
        // DGRS_STEP=1: the step the model would take of this state, and
        // what bounds it, at a Courant number of 1 and at the runs' (2 with
        // SSP-RK3, 4 with SSP-RK(4,3))
        if number("DGRS_STEP", 0.0) != 0.0 {
            for (scheme, cfl) in [
                (SspScheme::Rk3, 1.0),
                (SspScheme::Rk43, 1.0),
                (SspScheme::Rk3, 2.0),
                (SspScheme::Rk43, 4.0),
            ] {
                let limits = physics.time_step_limits(&state, cfl, scheme);
                println!(
                    "{scheme:?}, Courant number {cfl}: the model's step {:.2} s; advection \
                     {:.2} s (element {}), the sloping levels {:.2} s (element {})",
                    physics.compute_dt_ssp(&state, cfl, scheme),
                    limits.advection.dt,
                    limits.advection.element,
                    limits.sloping_levels.dt,
                    limits.sloping_levels.element
                );
            }
        }
        // How much of the fixture the routes have work in: the levels of
        // the pairs of every element without a thin column whose two ends
        // lie further apart in height than the thinner of their two layers
        // (the routes' price is paid on every pair and level)
        let (mut steep, mut pairs, mut routed_elements) = (0_usize, 0_usize, 0_usize);
        for k in 0..state.n_elements {
            let depth = |i: usize| state.eta.data[k * nn + i] - physics.bathymetry.data[k * nn + i];
            if (0..nn).any(|i| depth(i) < physics.min_column_depth) {
                continue;
            }
            routed_elements += 1;
            for i in 0..nn {
                for j in physics.ops.line_nodes(i).filter(|&j| j > i) {
                    let d_eta = state.eta.data[k * nn + j] - state.eta.data[k * nn + i];
                    let (d_i, d_j) = (depth(i), depth(j));
                    for (&s, &ds) in sigma.sigma_rho().iter().zip(sigma.d_sigma()) {
                        pairs += 1;
                        if (d_eta + s * (d_j - d_i)).abs() > ds * d_i.min(d_j) {
                            steep += 1;
                        }
                    }
                }
            }
        }
        println!(
            "pair-levels more than a layer apart in height: {steep} of {pairs} ({:.1} %), \
             in {routed_elements} of {} elements without a thin column",
            100.0 * steep as f64 / pairs.max(1) as f64,
            state.n_elements
        );
        let start = std::time::Instant::now();
        for n in 0..steps {
            physics.update_density(&mut state);
            integrator.step(&mut state, &physics, dt, n as f64 * dt);
            physics.post_process(&mut state);
        }
        println!(
            "{:.3} ms per step",
            1e3 * start.elapsed().as_secs_f64() / steps as f64
        );
        let mut x = Vec::new();
        pack(&state, &mut x);
        println!("state bits {:016x}", hash(&x));
        let mut q = SWESolution2D::new(state.n_elements, nn);
        crate::time::to_transport(&state, &physics.bathymetry, &mut q);
        let rhs = physics.swe_physics.compute_rhs(&q, 0.0);
        println!(
            "2D RHS bits {:016x} {:016x} {:016x}",
            hash(&rhs.data[0]),
            hash(&rhs.data[1]),
            hash(&rhs.data[2])
        );
    }

    /// The state's u, v, T, S, η, ū and v̄ as one vector, or back.
    fn pack(state: &Solution3D, out: &mut Vec<f64>) {
        out.clear();
        for field in [&state.u, &state.v, &state.temp, &state.salt] {
            out.extend_from_slice(field);
        }
        for field in [&state.eta.data, &state.ubar.data, &state.vbar.data] {
            out.extend_from_slice(field);
        }
    }

    fn unpack(x: &[f64], state: &mut Solution3D) {
        let mut rest = x;
        for field in [
            &mut state.u,
            &mut state.v,
            &mut state.temp,
            &mut state.salt,
            &mut state.eta.data,
            &mut state.ubar.data,
            &mut state.vbar.data,
        ] {
            let (head, tail) = rest.split_at(field.len());
            field.copy_from_slice(head);
            rest = tail;
        }
    }

    /// Take out of the departure `dx` from `rest` (the layout of [`pack`])
    /// what changes the volume, the heat or the salt: a uniform `η` and
    /// uniform `T` and `S` over the columns that are not thin. The step map
    /// keeps the three totals, so the departures that change none of them
    /// are an invariant subspace of it.
    fn conserve_totals(physics: &Physics, rest: &Solution3D, dx: &mut [f64]) {
        let (ne, nn, nl) = (rest.n_elements, rest.n_nodes, rest.n_levels);
        let field = ne * nn * nl;
        let d_sigma = physics.sigma.d_sigma();
        let mass = |idx: usize| physics.geom.node_mass(idx / nn, idx % nn);
        let depth = |idx: usize| rest.eta.data[idx] - physics.bathymetry.data[idx];
        let deep: Vec<usize> = (0..ne * nn)
            .filter(|&idx| depth(idx) >= physics.min_column_depth)
            .collect();
        let area: f64 = deep.iter().map(|&idx| mass(idx)).sum();
        let volume: f64 = deep.iter().map(|&idx| mass(idx) * depth(idx)).sum();
        // No volume
        let eta = &mut dx[4 * field..4 * field + ne * nn];
        let mean = deep.iter().map(|&idx| mass(idx) * eta[idx]).sum::<f64>() / area;
        deep.iter().for_each(|&idx| eta[idx] -= mean);
        // No heat, no salt: Σ m Δσ (D δC + C δη)
        for (t, tracer) in [&rest.temp, &rest.salt].into_iter().enumerate() {
            let total: f64 = deep
                .iter()
                .map(|&idx| {
                    let eta = dx[4 * field + idx];
                    (0..nl)
                        .map(|l| {
                            let c = idx * nl + l;
                            let change = depth(idx) * dx[(2 + t) * field + c] + tracer[c] * eta;
                            mass(idx) * d_sigma[l] * change
                        })
                        .sum::<f64>()
                })
                .sum();
            let shift = total / volume;
            for &idx in &deep {
                dx[(2 + t) * field + idx * nl..][..nl]
                    .iter_mut()
                    .for_each(|c| *c -= shift);
            }
        }
    }

    /// Probe (TODO P1.3): the leading eigenvalues of the linearised step map
    /// about rest on the terrace fixture, by Arnoldi on finite differences
    /// of `DGRS_SPECTRUM_SECONDS` (1800 s) of `DGRS_DT` (5 s) steps,
    /// `DGRS_KRYLOV` (30) vectors. The vertical tracer scheme from
    /// `DGRS_VADV` (centred, akima, hermite, upwind, tvd; default
    /// LimitedAkima), `hermite` with Akima's curvature correction at the
    /// weight `DGRS_WEIGHT` (½), about the rest state with `DGRS_VREF=1`,
    /// another exported patch from `DGRS_FIXTURE`, the dissipation from
    /// `DGRS_KV`, `DGRS_KT`, `DGRS_SMAG`. Prints the growth rates
    /// (e-folding), frequencies and relative residuals of the Ritz values,
    /// and where the leading modes live. Upwind-type schemes are only
    /// positively homogeneous about rest (`|Ω|`), so their Ritz values are
    /// those of one linearisation, along the Krylov directions.
    ///
    /// Trust only Ritz values with a small residual: the weakly damped
    /// internal waves crowd the unit circle over short horizons. At 600 s
    /// and 24 vectors (the first settings) the residuals were 0.2–0.4 and
    /// the leading modes were missed (centred "8.8 h", where it has a 2 h
    /// pair); from 1800 s the rates agree across horizons and with time
    /// integration (`probe_terrace_run`). With a thin column that holds
    /// water the map is not linear either (the donor's value beside it, the
    /// limiters at their kinks: `DGRS_ODD=n` prints the odd part along the
    /// first `n` Krylov vectors, 0.3–1 % on the 2926 fixture at thin depths
    /// of 1 and 1.5 m), and a Ritz value of 1.02 there was not a run's
    /// growth: judge such a fixture by seeded runs (`probe_pseudo_energy`,
    /// `DGRS_SEED_STATE`). `DGRS_DUMP=n` prints the leading vector at the
    /// nodes of its `n` strongest elements, `DGRS_DUMP_NODE=e:n` every level
    /// of one node's column.
    #[test]
    #[ignore = "probe: the spectrum of the terrace fixture at rest"]
    fn probe_terrace_spectrum() {
        let scheme = probed_vertical_advection();
        set_curvature_weight();
        let (physics, rest) = terrace_patch_physics(scheme);
        let (thin, between) = shore_elements(&physics, &rest);
        println!(
            "{} elements: {thin} with a thin column, {between} on the subcells without one",
            rest.n_elements
        );
        print_spectrum(&physics, &rest, &format!("terrace {scheme:?}"));
    }

    /// DGRS_WEIGHT: the weight of Akima's curvature correction in the
    /// `hermite` scheme (0 centred, ½ the Hermite mean, 1 Akima).
    fn set_curvature_weight() -> f64 {
        let weight = env_or("DGRS_WEIGHT", 0.5);
        crate::solver::rhs::transport_3d::CURVATURE_WEIGHT
            .store(weight.to_bits(), std::sync::atomic::Ordering::Relaxed);
        weight
    }

    /// Probe (TODO P1.3): [`probe_terrace_spectrum`] on a channel of
    /// `DGRS_SLICE_DX` (200 m) P2 elements, `DGRS_SLICE_NX` (8) long and
    /// `DGRS_SLICE_NY` (1) wide (walls), with a `tanh` step inside element 3
    /// from `DGRS_SLICE` = "left:right" bed elevations ("-30.6:-22.6"),
    /// under the summer pycnocline's density in T alone, steps of `DGRS_DT`
    /// (5 s).
    #[test]
    #[ignore = "probe: the spectrum of a slice at rest"]
    fn probe_slice_spectrum() {
        set_curvature_weight();
        let spec = std::env::var("DGRS_SLICE").unwrap_or_else(|_| "-30.6:-22.6".into());
        let (left, right) = spec.split_once(':').expect("DGRS_SLICE left:right");
        let (left, right): (f64, f64) = (left.parse().unwrap(), right.parse().unwrap());
        let dx = env_or("DGRS_SLICE_DX", 200.0);
        let nx = env_or("DGRS_SLICE_NX", 8.0) as usize;
        // DGRS_SLICE_NY: rows of elements (1: a slice; more: a basin)
        let ny = env_or("DGRS_SLICE_NY", 1.0) as usize;
        let mesh = Mesh2D::uniform_rectangle(0.0, nx as f64 * dx, 0.0, ny as f64 * dx, nx, ny);
        let eos = LinearEOS::default();
        // DGRS_LINEAR=N: a constant buoyancy frequency N (s⁻¹) in place of
        // the summer pycnocline
        let linear = env_or("DGRS_LINEAR", 0.0);
        let pycnocline = |z: f64| {
            if linear > 0.0 {
                return eos.rho0 * (1.0 - linear * linear / G * z);
            }
            let (t, s) = summer_pycnocline(&eos, z);
            eos.rho0 * (1.0 - eos.alpha * (t - eos.t0) + eos.beta * (s - eos.s0))
        };
        let step = |x: f64| {
            let t = (x / dx - 3.0).clamp(0.0, 1.0);
            right + (left - right) * 0.5 * (1.0 - (8.0 * (t - 0.5)).tanh())
        };
        let (physics, rest) = basin_physics(mesh, |x, _| step(x), None, pycnocline);
        print_spectrum(&physics, &rest, &format!("slice {left}:{right} dx {dx}"));
    }

    /// Pseudo-energy coordinates of a departure from the state at rest in a
    /// reference stratification (the layout of [`pack`]): the shear times
    /// `√(ρ₀ m H)`, the depth-mean velocity times `√(ρ₀ m D)`, the free
    /// surface times `√(ρ₀ g m)`, and in the temperature's place the density
    /// anomaly about the reference at the layer's own height,
    /// `ρ′ = ρ_T δT + ρ_S δS + Γ (1 + σ) δη` (the layer rises by
    /// `(1 + σ) δη` through the reference, which is fixed in `z`), times
    /// `√(g m H/Γ)`, with `m` the node's mass, `H` the layer's thickness and
    /// `Γ = −∂ρ̄/∂z` the reference's gradient over the layer. The squared norm is twice the pseudo-energy
    /// (kinetic, free-surface and available potential energy, J). The part of
    /// `(δT, δS)` that is not a displacement of the reference (it changes no
    /// density to first order and is not changed by the flow) is left out, as
    /// are thin columns.
    struct EnergyCoordinates {
        nl: usize,
        velocity: Vec<f64>,
        barotropic: Vec<f64>,
        surface: Vec<f64>,
        density: Vec<f64>,
        gradient: [Vec<f64>; 2],
        gamma: Vec<f64>,
        partials: [f64; 2],
        root_d_sigma: Vec<f64>,
        /// `1 + σ` at the layer centres: a layer's rise per unit of `η`
        lift: Vec<f64>,
    }

    impl EnergyCoordinates {
        fn new(physics: &Physics, rest: &Solution3D, reference: &TracerReferenceProfile) -> Self {
            let (nn, nl) = (rest.n_nodes, rest.n_levels);
            let n2 = rest.n_elements * nn;
            let sigma = &physics.sigma;
            let eos = physics.eos;
            let partials = [-eos.rho0 * eos.alpha, eos.rho0 * eos.beta];
            let mut coords = Self {
                nl,
                velocity: vec![0.0; n2 * nl],
                barotropic: vec![0.0; n2],
                surface: vec![0.0; n2],
                density: vec![0.0; n2 * nl],
                gradient: [vec![0.0; n2 * nl], vec![0.0; n2 * nl]],
                gamma: vec![0.0; n2 * nl],
                partials,
                root_d_sigma: sigma.d_sigma().iter().map(|d| d.sqrt()).collect(),
                lift: sigma.sigma_rho().iter().map(|s| 1.0 + s).collect(),
            };
            for idx in 0..n2 {
                let eta = rest.eta.data[idx];
                let depth = eta - physics.bathymetry.data[idx];
                if depth < physics.min_column_depth {
                    continue;
                }
                let mass = physics.geom.node_mass(idx / nn, idx % nn);
                // ½ U²/D, over the depth-mean flow's own bed if it has one
                let own = physics
                    .barotropic_bathymetry()
                    .map_or(depth, |bed| eta - bed.data[idx]);
                coords.barotropic[idx] = depth * (RHO0 * mass / own).sqrt();
                coords.surface[idx] = (RHO0 * G * mass).sqrt();
                for l in 0..nl {
                    let h = depth * sigma.d_sigma()[l];
                    coords.velocity[idx * nl + l] = (RHO0 * mass * h).sqrt();
                    let (below, above) = (
                        eta + sigma.sigma_w()[l] * depth,
                        eta + sigma.sigma_w()[l + 1] * depth,
                    );
                    let (lo, hi) = (reference.at(below), reference.at(above));
                    let (gt, gs) = ((hi.0 - lo.0) / h, (hi.1 - lo.1) / h);
                    let gamma = -(partials[0] * gt + partials[1] * gs);
                    coords.gradient[0][idx * nl + l] = gt;
                    coords.gradient[1][idx * nl + l] = gs;
                    coords.gamma[idx * nl + l] = gamma;
                    if gamma > 1e-12 {
                        coords.density[idx * nl + l] = (G * mass * h / gamma).sqrt();
                    }
                }
            }
            coords
        }

        /// The departure `dx` (state units) in energy coordinates.
        fn energy_of(&self, dx: &[f64]) -> Vec<f64> {
            let nl = self.nl;
            let field = self.velocity.len();
            let n2 = self.barotropic.len();
            let mut y = vec![0.0; dx.len()];
            for idx in 0..n2 {
                for f in 0..2 {
                    let column = &dx[f * field + idx * nl..f * field + (idx + 1) * nl];
                    let mean: f64 = column
                        .iter()
                        .zip(&self.root_d_sigma)
                        .map(|(u, r)| u * r * r)
                        .sum();
                    for l in 0..nl {
                        y[f * field + idx * nl + l] =
                            self.velocity[idx * nl + l] * (column[l] - mean);
                    }
                }
                // The anomaly about the reference at the layer's own height,
                // which rises by (1 + σ) δη
                let eta = dx[4 * field + idx];
                for l in 0..nl {
                    let i = idx * nl + l;
                    let anomaly = self.partials[0] * dx[2 * field + i]
                        + self.partials[1] * dx[3 * field + i]
                        + self.gamma[i] * self.lift[l] * eta;
                    y[2 * field + i] = self.density[i] * anomaly;
                }
                y[4 * field + idx] = self.surface[idx] * dx[4 * field + idx];
                y[4 * field + n2 + idx] = self.barotropic[idx] * dx[4 * field + n2 + idx];
                y[4 * field + 2 * n2 + idx] = self.barotropic[idx] * dx[4 * field + 2 * n2 + idx];
            }
            y
        }

        /// The departure (state units) of the energy coordinates `y`.
        fn departure_of(&self, y: &[f64]) -> Vec<f64> {
            let nl = self.nl;
            let field = self.velocity.len();
            let n2 = self.barotropic.len();
            let mut dx = vec![0.0; y.len()];
            let over = |a: f64, b: f64| if b > 0.0 { a / b } else { 0.0 };
            for idx in 0..n2 {
                for f in 0..2 {
                    let bar = over(y[4 * field + (f + 1) * n2 + idx], self.barotropic[idx]);
                    dx[4 * field + (f + 1) * n2 + idx] = bar;
                    let mut mean = 0.0;
                    for l in 0..nl {
                        let i = idx * nl + l;
                        let shear = over(y[f * field + i], self.velocity[i]);
                        dx[f * field + i] = shear;
                        mean += self.root_d_sigma[l] * self.root_d_sigma[l] * shear;
                    }
                    if self.barotropic[idx] > 0.0 {
                        for l in 0..nl {
                            dx[f * field + idx * nl + l] += bar - mean;
                        }
                    }
                }
                let eta = over(y[4 * field + idx], self.surface[idx]);
                dx[4 * field + idx] = eta;
                for l in 0..nl {
                    let i = idx * nl + l;
                    if self.density[i] == 0.0 {
                        continue;
                    }
                    // The displacement of the reference with this anomaly,
                    // at the layer's risen height
                    let displacement =
                        y[2 * field + i] / self.density[i] / self.gamma[i] - self.lift[l] * eta;
                    dx[2 * field + i] = -self.gradient[0][i] * displacement;
                    dx[3 * field + i] = -self.gradient[1][i] * displacement;
                }
            }
            dx
        }
    }

    /// The leading eigenvalues of the step map about `rest` (see
    /// [`probe_terrace_spectrum`]) and where the leading modes live. With
    /// `DGRS_ENERGY=1` and a `reference`, in pseudo-energy coordinates
    /// ([`EnergyCoordinates`]): the Ritz values then lie in the map's
    /// numerical range in that norm, and the largest singular value of the
    /// Arnoldi matrix is the largest growth of the pseudo-energy's root over
    /// the horizon among the Krylov vectors. Steps of `DGRS_DT` (5 s; 0 for
    /// the model's own at Courant number 1) with the 3D stages of `DGRS_RK`
    /// (3, or 43 for SSP-RK(4,3)).
    fn print_spectrum(physics: &Physics, rest: &Solution3D, label: &str) {
        let weight = env_or("DGRS_WEIGHT", 0.5);
        let horizon = env_or("DGRS_SPECTRUM_SECONDS", 1800.0);
        let m = env_or("DGRS_KRYLOV", 30.0) as usize;
        let scheme = match env_or("DGRS_RK", 3.0) as usize {
            3 => SspScheme::Rk3,
            43 => SspScheme::Rk43,
            other => panic!("DGRS_RK is 3 or 43, not {other}"),
        };
        let mut dt = env_or("DGRS_DT", 5.0);
        if dt == 0.0 {
            dt = physics.compute_dt_ssp(rest, 1.0, scheme);
            let limits = physics.last_time_step_limits().expect("limits");
            println!("{label}: the model's step {dt:.3} s with {scheme:?} ({limits:?})");
            // The sloping levels' frequencies: the largest of each, and
            // the routes' against the direct pairs' bound and frequency
            let frequencies = physics.sloping_frequencies(rest);
            let largest = |f: &dyn Fn(&crate::physics::SlopingFrequencies) -> f64| {
                frequencies
                    .iter()
                    .enumerate()
                    .map(|(k, s)| (f(s), k))
                    .fold((0.0_f64, 0), |a, b| if b.0 > a.0 { b } else { a })
            };
            let measured = frequencies.iter().filter(|s| s.routes.is_some()).count();
            println!(
                "{label}: {measured} of {} elements off the subcells; largest bound {:?}, \
                 pairs {:?}, routes {:?}; routes over the bound {:?}, over the pairs {:?}",
                frequencies.len(),
                largest(&|s| s.bound),
                largest(&|s| s.pairs.unwrap_or(0.0)),
                largest(&|s| s.routes.unwrap_or(0.0)),
                largest(&|s| s.routes.unwrap_or(0.0) / s.bound.max(1e-300)),
                largest(&|s| s.routes.unwrap_or(0.0) / s.pairs.unwrap_or(0.0).max(1e-300)),
            );
        }
        let steps = (horizon / dt).round() as usize;
        // The step map over the horizon, from a fresh integrator each time
        let advance = |x: &[f64]| -> Vec<f64> {
            let mut state = rest.clone();
            unpack(x, &mut state);
            let mut integrator = ModeSplitIntegrator::new().with_baroclinic_scheme(scheme);
            for n in 0..steps {
                physics.update_density(&mut state);
                integrator.step(&mut state, physics, dt, n as f64 * dt);
                physics.post_process(&mut state);
            }
            let mut out = Vec::new();
            pack(&state, &mut out);
            out
        };
        let mut x0 = Vec::new();
        pack(rest, &mut x0);
        let base = advance(&x0);
        let n = x0.len();
        // Perturbations of 1e-6 in the norm's units (velocities in m/s,
        // tracers in °C or psu, η in m): far above round-off, far below
        // nonlinearity
        let epsilon = 1e-6;
        let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
        let coords = physics
            .reference_profile()
            .filter(|_| env_or("DGRS_ENERGY", 1.0) != 0.0)
            .map(|reference| EnergyCoordinates::new(physics, rest, reference));
        // The conserved totals (volume, heat, salt) each have a neutral
        // direction: a departure that changes one ends in another state at
        // rest, an eigenvalue of exactly 1 that Arnoldi approaches slowly
        // and from both sides (its tracers settle over days). With
        // `DGRS_DEFLATE` (on by default) the map is taken on the departures
        // that change none of them, an invariant subspace: a uniform η and
        // uniform T and S over the columns that are not thin are taken out
        // of every departure before it is advanced.
        let deflate = env_or("DGRS_DEFLATE", 1.0) != 0.0;
        let conserve_totals = |dx: &mut [f64]| conserve_totals(physics, rest, dx);
        let (ne, nn, nl) = (rest.n_elements, rest.n_nodes, rest.n_levels);
        let field = ne * nn * nl;
        let apply = |v: &[f64]| -> Vec<f64> {
            // In energy coordinates the departure is scaled so that its
            // largest component is `epsilon` in the state's units
            let (mut dx, scale) = match &coords {
                Some(coords) => {
                    let mut dx = coords.departure_of(v);
                    if deflate {
                        conserve_totals(&mut dx);
                    }
                    let largest = dx.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
                    (dx, epsilon / largest)
                }
                None => (v.to_vec(), epsilon),
            };
            if deflate && coords.is_none() {
                conserve_totals(&mut dx);
            }
            let x: Vec<f64> = x0.iter().zip(&dx).map(|(a, b)| a + scale * b).collect();
            let out: Vec<f64> = advance(&x)
                .iter()
                .zip(&base)
                .map(|(a, b)| (a - b) / scale)
                .collect();
            match &coords {
                Some(coords) => coords.energy_of(&out),
                None => out,
            }
        };
        // Arnoldi with full re-orthogonalisation, from a deterministic start
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut start: Vec<f64> = (0..n)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
            })
            .collect();
        if let Some(coords) = &coords {
            start = coords.energy_of(&coords.departure_of(&start));
        }
        let s = norm(&start);
        start.iter_mut().for_each(|x| *x /= s);
        let mut basis = vec![start];
        let mut h = vec![vec![0.0; m]; m + 1];
        let mut size = m;
        for j in 0..m {
            let mut w = apply(&basis[j]);
            for _ in 0..2 {
                for (i, q) in basis.iter().enumerate() {
                    let dot: f64 = w.iter().zip(q).map(|(a, b)| a * b).sum();
                    h[i][j] += dot;
                    w.iter_mut().zip(q).for_each(|(a, b)| *a -= dot * b);
                }
            }
            let beta = norm(&w);
            h[j + 1][j] = beta;
            if beta < 1e-12 {
                size = j + 1;
                break;
            }
            w.iter_mut().for_each(|x| *x /= beta);
            basis.push(w);
        }
        // DGRS_ODD=n: how far the map is from linear along the first n
        // Krylov vectors, ‖M(v) + M(−v)‖/‖M(v)‖ (zero for a linear map; a
        // limiter or a donor's value at its kink at rest makes it only
        // positively homogeneous)
        for (j, v) in basis
            .iter()
            .take(env_or("DGRS_ODD", 0.0) as usize)
            .enumerate()
        {
            let minus: Vec<f64> = v.iter().map(|x| -x).collect();
            let (plus, back) = (apply(v), apply(&minus));
            let odd = norm(
                &plus
                    .iter()
                    .zip(&back)
                    .map(|(a, b)| a + b)
                    .collect::<Vec<_>>(),
            );
            println!(
                "  Krylov vector {j}: ‖M(v) + M(−v)‖/‖M(v)‖ = {:.3e}",
                odd / norm(&plus)
            );
        }
        let hessenberg = faer::Mat::<f64>::from_fn(size, size, |i, j| h[i][j]);
        // The largest growth of the norm over the horizon among the Krylov
        // vectors: the largest singular value of the (size + 1) × size
        // Arnoldi matrix
        let rows = (size + 1).min(m + 1);
        let gram = faer::Mat::<f64>::from_fn(size, size, |i, j| {
            (0..rows).map(|r| h[r][i] * h[r][j]).sum::<f64>()
        });
        let largest_growth = gram
            .eigen()
            .expect("Gram eigendecomposition")
            .S()
            .column_vector()
            .iter()
            .fold(0.0_f64, |m, e| m.max(e.re))
            .sqrt();
        let eigen = hessenberg.eigen().expect("Hessenberg eigendecomposition");
        let values = eigen.S().column_vector();
        let vectors = eigen.U();
        let mut order: Vec<usize> = (0..size).collect();
        order.sort_by(|&a, &b| {
            (values[b].re.hypot(values[b].im)).total_cmp(&values[a].re.hypot(values[a].im))
        });
        println!(
            "SPECTRUM {label} weight {weight} KV {} KT {} \
             SMAG {}: {size} Ritz values of the {horizon} s map ({n} unknowns)",
            env_or("DGRS_KV", 1e-3),
            env_or("DGRS_KT", 0.0),
            env_or("DGRS_SMAG", 0.1)
        );
        println!(
            "  {} coordinates{}: the largest growth of the norm over the horizon among the \
             Krylov vectors is {largest_growth:.6}",
            if coords.is_some() {
                "pseudo-energy"
            } else {
                "state"
            },
            if deflate {
                ", the departures that keep the volume, the heat and the salt"
            } else {
                ""
            }
        );
        let bathymetry = physics.bathymetry.clone();
        for (rank, &k) in order.iter().take(10).enumerate() {
            let mu = values[k];
            let modulus = mu.re.hypot(mu.im);
            let rate = modulus.ln() / horizon;
            let efold = if rate > 0.0 {
                1.0 / rate / 60.0
            } else {
                f64::INFINITY
            };
            // Ritz residual ‖M x − μ x‖ = h_{m+1,m} |y_m| (unit y)
            let y = vectors.col(k);
            let y_norm = (0..size)
                .map(|i| y[i].re * y[i].re + y[i].im * y[i].im)
                .sum::<f64>()
                .sqrt();
            let residual = if size == m {
                h[m][m - 1] * y[m - 1].re.hypot(y[m - 1].im) / y_norm / modulus
            } else {
                0.0
            };
            println!(
                "  |μ| {modulus:.6}: growth {rate:+.3e} /s (e-folding {efold:.1} min), \
                 frequency {:.3e} rad/s, relative residual {residual:.1e}",
                mu.im.atan2(mu.re) / horizon
            );
            if rank >= 3 || mu.im < 0.0 {
                continue;
            }
            // Where the Ritz vector lives: |x|² by (element, level), split
            // into velocity, tracers and the barotropic fields
            let mut x = vec![(0.0, 0.0); n];
            for (j, q) in basis.iter().take(size).enumerate() {
                let (yr, yi) = (y[j].re, y[j].im);
                for (xi, &qi) in x.iter_mut().zip(q) {
                    xi.0 += yr * qi;
                    xi.1 += yi * qi;
                }
            }
            let power = |i: usize| x[i].0 * x[i].0 + x[i].1 * x[i].1;
            let mut velocity = vec![0.0; ne * nl];
            let mut tracer = vec![0.0; ne * nl];
            let mut barotropic = 0.0;
            for i in 0..n {
                if i < 4 * field {
                    let (f, r) = (i / field, i % field);
                    let (e, l) = (r / (nn * nl), r % nl);
                    if f < 2 {
                        velocity[e * nl + l] += power(i);
                    } else {
                        tracer[e * nl + l] += power(i);
                    }
                } else {
                    barotropic += power(i);
                }
            }
            let (sv, st): (f64, f64) = (velocity.iter().sum(), tracer.iter().sum());
            let total = sv + st + barotropic;
            println!(
                "    velocity {:.3}, tracers {:.3}, barotropic {:.3} of |x|²",
                sv / total,
                st / total,
                barotropic / total
            );
            // The barotropic part by field (η, ū, v̄) and element
            let per = ne * nn;
            let mut fields = [0.0; 3];
            let mut by_element = vec![[0.0; 3]; ne];
            for i in 4 * field..n {
                let (f, r) = ((i - 4 * field) / per, (i - 4 * field) % per);
                fields[f] += power(i);
                by_element[r / nn][f] += power(i);
            }
            let rows: Vec<String> = by_element
                .iter()
                .enumerate()
                .filter(|(_, p)| p.iter().sum::<f64>() > 0.02 * barotropic)
                .map(|(e, p)| {
                    format!(
                        "e{e} {:.2}/{:.2}/{:.2}",
                        p[0] / barotropic,
                        p[1] / barotropic,
                        p[2] / barotropic
                    )
                })
                .collect();
            println!(
                "    barotropic: η {:.3}, ū {:.3}, v̄ {:.3}; by element (η/ū/v̄): {}",
                fields[0] / barotropic,
                fields[1] / barotropic,
                fields[2] / barotropic,
                rows.join(", ")
            );
            for (name, part, sum) in [("velocity", &velocity, sv), ("tracers", &tracer, st)] {
                let mut top: Vec<(f64, usize)> =
                    part.iter().enumerate().map(|(i, &p)| (p, i)).collect();
                top.sort_by(|a, b| b.0.total_cmp(&a.0));
                let mut by_level = vec![0.0; nl];
                for (i, &p) in part.iter().enumerate() {
                    by_level[i % nl] += p / sum;
                }
                let line: Vec<String> = top
                    .iter()
                    .take(5)
                    .map(|&(p, i)| {
                        let (e, l) = (i / nl, i % nl);
                        let depths = (0..nn)
                            .map(|j| rest.eta.data[e * nn + j] - bathymetry.data[e * nn + j]);
                        let (lo, hi) = depths.fold((f64::INFINITY, 0.0_f64), |(lo, hi), d| {
                            (lo.min(d), hi.max(d))
                        });
                        format!("e{e} l{l} {:.2} ({lo:.1}–{hi:.1} m)", p / sum)
                    })
                    .collect();
                let levels: Vec<String> = by_level.iter().map(|p| format!("{p:.2}")).collect();
                println!("    {name}: {}", line.join(", "));
                println!("    {name} by level (bed first): {}", levels.join(" "));
            }
            // DGRS_DUMP=n: the leading mode at the nodes of its n strongest
            // elements, in the state's units (the real part): depth, η, ū,
            // v̄, then the shear and δT of the four layers above the bed
            let dump = env_or("DGRS_DUMP", 0.0) as usize;
            if dump == 0 || rank != 0 {
                continue;
            }
            let real: Vec<f64> = x.iter().map(|c| c.0).collect();
            let d = match &coords {
                Some(coords) => coords.departure_of(&real),
                None => real,
            };
            let mut strongest: Vec<(f64, usize)> = (0..ne)
                .map(|e| {
                    let layers: f64 = (0..nl)
                        .map(|l| velocity[e * nl + l] + tracer[e * nl + l])
                        .sum();
                    (layers + by_element[e].iter().sum::<f64>(), e)
                })
                .collect();
            strongest.sort_by(|a, b| b.0.total_cmp(&a.0));
            // DGRS_DUMP_NODE=e:n: every level of that node's column (bed
            // first): z, the shear, δT, δS
            if let Ok(spec) = std::env::var("DGRS_DUMP_NODE") {
                let (e, j) = spec.split_once(':').expect("DGRS_DUMP_NODE e:n");
                let idx = e.parse::<usize>().unwrap() * nn + j.parse::<usize>().unwrap();
                let depth = rest.eta.data[idx] - bathymetry.data[idx];
                let (ubar, vbar) = (d[4 * field + per + idx], d[4 * field + 2 * per + idx]);
                println!("    node {spec}, {depth:.1} m: ū ({ubar:+.2e},{vbar:+.2e})");
                for l in 0..nl {
                    let i = idx * nl + l;
                    let z = rest.eta.data[idx] + physics.sigma.sigma_rho()[l] * depth;
                    println!(
                        "      l{l:2} z {z:7.2}: ({:+.2e},{:+.2e}) δT {:+.2e} δS {:+.2e} T {:.4}",
                        d[i] - ubar,
                        d[field + i] - vbar,
                        d[2 * field + i],
                        d[3 * field + i],
                        rest.temp[i]
                    );
                }
            }
            for &(power, e) in strongest.iter().take(dump) {
                let faces: Vec<String> = (0..4)
                    .map(|f| match physics.mesh.neighbor(ElementIndex::new(e), f) {
                        Some(nb) => format!("e{}", nb.element),
                        None => "wall".into(),
                    })
                    .collect();
                println!(
                    "    element {e} ({:.3} of |x|²), across its faces: {}",
                    power / total,
                    faces.join(" ")
                );
                for j in 0..nn {
                    let idx = e * nn + j;
                    let depth = rest.eta.data[idx] - bathymetry.data[idx];
                    let (eta, ubar, vbar) = (
                        d[4 * field + idx],
                        d[4 * field + per + idx],
                        d[4 * field + 2 * per + idx],
                    );
                    let layers: Vec<String> = (0..4.min(nl))
                        .map(|l| {
                            let i = idx * nl + l;
                            format!(
                                "({:+.1e},{:+.1e}) {:+.1e}/{:+.1e}",
                                d[i] - ubar,
                                d[field + i] - vbar,
                                d[2 * field + i],
                                d[3 * field + i]
                            )
                        })
                        .collect();
                    println!(
                        "      n{j} D {depth:6.1}: η {eta:+.1e} ū ({ubar:+.1e},{vbar:+.1e}) | {}",
                        layers.join(" | ")
                    );
                }
            }
        }
    }

    /// Regression (TODO P1.3): the 3D horizontal viscosity of the shear on
    /// the terrace fixture, as a matrix (`DGRS_NU`, 10 m²/s; 4 levels; at
    /// rest), has no eigenvalue with a positive real part. With the interior
    /// flux at its walls (before) it had one of +1.1e-2 /s at a coastline
    /// corner, and `nu=10` on the Frøya patch blew up with an e-folding of
    /// 1.5 min at any time step. `DGRS_VISC_LIFT` and `DGRS_VISC_FLAT` vary
    /// the water (see below) for probing.
    #[test]
    fn shear_viscosity_is_dissipative_on_the_coastline_fixture() {
        use crate::solver::rhs::{
            Boundaries3D, HorizontalViscosity3D, ViscosityScratch3D, apply_horizontal_viscosity_3d,
        };
        let nu: f64 = std::env::var("DGRS_NU")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(10.0);
        let (mesh, mut bathymetry) = terrace_patch();
        let ops = DGOperators2D::new(2);
        let geom = GeometricFactors2D::compute(&mesh, &ops);
        bathymetry.n_elements = mesh.n_elements;
        let nl = 4;
        let sigma = SigmaGrid::new(nl, UniformStretching);
        let nn = ops.n_nodes;
        let mut state = Solution3D::new(mesh.n_elements, nn, nl);
        // DGRS_VISC_LIFT=m raises the water by m (no thin columns for m > 0.1),
        // DGRS_VISC_FLAT=d makes the bed flat at depth d
        let env = |key: &str| std::env::var(key).ok().and_then(|v| v.parse::<f64>().ok());
        if let Some(depth) = env("DGRS_VISC_FLAT") {
            bathymetry.data.fill(-depth);
        }
        let lift = env("DGRS_VISC_LIFT").unwrap_or(0.0);
        for (eta, &b) in state.eta.data.iter_mut().zip(&bathymetry.data) {
            *eta = b.max(0.0) + lift;
        }
        let thin = Physics::DEFAULT_MIN_COLUMN_DEPTH;
        let wet: Vec<usize> = (0..mesh.n_elements * nn)
            .filter(|&idx| state.eta.data[idx] - bathymetry.data[idx] >= thin)
            .collect();
        // Unknowns: u then v of every wet node and level
        let unknowns: Vec<(usize, usize, usize)> = (0..2)
            .flat_map(|c| {
                wet.iter()
                    .flat_map(move |&idx| (0..nl).map(move |l| (c, idx, l)))
            })
            .collect();
        let n = unknowns.len();
        let boundaries = Boundaries3D::default();
        let mut scratch = ViscosityScratch3D::new(mesh.n_elements, &ops);
        let mut matrix = faer::Mat::<f64>::zeros(n, n);
        let (mut rhs_u, mut rhs_v) = (vec![0.0; state.u.len()], vec![0.0; state.u.len()]);
        for (j, &(c, idx, l)) in unknowns.iter().enumerate() {
            state.u.fill(0.0);
            state.v.fill(0.0);
            if c == 0 {
                state.u[idx * nl + l] = 1.0;
            } else {
                state.v[idx * nl + l] = 1.0;
            }
            rhs_u.fill(0.0);
            rhs_v.fill(0.0);
            apply_horizontal_viscosity_3d(
                &mut rhs_u,
                &mut rhs_v,
                &state,
                HorizontalViscosity3D::constant(nu),
                &mesh,
                &ops,
                &geom,
                &bathymetry,
                &sigma,
                &boundaries,
                thin,
                &mut scratch,
                mesh.n_elements.into(),
            );
            for (i, &(ci, idx_i, li)) in unknowns.iter().enumerate() {
                let r = if ci == 0 { &rhs_u } else { &rhs_v };
                matrix[(i, j)] = r[idx_i * nl + li];
            }
        }
        let eigen = matrix.eigen().expect("eigendecomposition");
        let values = eigen.S().column_vector();
        let (mut best, mut at) = (f64::NEG_INFINITY, 0);
        for i in 0..n {
            if values[i].re > best {
                best = values[i].re;
                at = i;
            }
        }
        println!(
            "VISCOSITY ν = {nu}: {n} unknowns, largest real part {best:.3e} /s (e-folding {:.1} min), imaginary {:.3e}",
            1.0 / best / 60.0,
            values[at].im
        );
        // Where its eigenvector lives
        let vector = eigen.U().col(at);
        let mut weights: Vec<(f64, usize)> = (0..n)
            .map(|i| (vector[i].re.hypot(vector[i].im), i))
            .collect();
        weights.sort_by(|a, b| b.0.total_cmp(&a.0));
        for &(w, i) in weights.iter().take(3) {
            let (c, idx, l) = unknowns[i];
            let k = idx / nn;
            let depths: Vec<f64> = (0..nn)
                .map(|m| {
                    ((state.eta.data[k * nn + m] - bathymetry.data[k * nn + m]) * 10.0).round()
                        / 10.0
                })
                .collect();
            println!(
                "  {w:.3} at element {k} node {} level {l} ({}); affine {}; depths {depths:?}",
                idx % nn,
                if c == 0 { "u" } else { "v" },
                geom.element_is_affine(k)
            );
        }
        // The operator's scale: ν/Δx² over ≈ 50 m nodes
        let scale = nu / 50.0_f64.powi(2);
        assert!(
            best < 1e-10 * scale,
            "an eigenvalue with real part {best:.3e} /s (scale {scale:.1e})"
        );
    }

    /// `Simulation3D` takes a stratified initial state's mean profile as the
    /// reference stratification (TODO P1.3), and only then: an unmixed
    /// state, a reference of the caller's, or `without_reference_profile`
    /// keep theirs.
    #[test]
    fn simulation_takes_a_stratified_initial_states_mean_profile_as_the_reference() {
        let mesh = Arc::new(Mesh2D::uniform_rectangle(0.0, 300.0, 0.0, 100.0, 3, 1));
        let ops = Arc::new(DGOperators2D::new(1));
        let geom = Arc::new(GeometricFactors2D::compute(&mesh, &ops));
        let bathymetry = Arc::new(Bathymetry2D::constant(mesh.n_elements, ops.n_nodes, -20.0));
        let physics = || {
            let swe = PhysicsBuilder::swe_2d(
                mesh.clone(),
                ops.clone(),
                geom.clone(),
                ShallowWater2D::new(G),
                Reflective2D::default(),
            )
            .with_bathymetry(bathymetry.clone())
            .build();
            hydrostatic(&mesh, &ops, &geom, &bathymetry, swe, no_stress(), 1e-3, 0.0)
        };
        let nl = 3;
        let uniform = {
            let mut state = Solution3D::new(mesh.n_elements, ops.n_nodes, nl);
            state.eta.data.fill(0.0);
            state.temp.fill(10.0);
            state.salt.fill(35.0);
            state
        };
        let mut stratified = uniform.clone();
        for column in stratified.temp.chunks_exact_mut(nl) {
            column.copy_from_slice(&[8.0, 9.0, 12.0]);
        }
        let reference_after = |physics: Physics, state: &Solution3D| {
            let mut simulation = Simulation3D::new(physics, ModeSplitIntegrator::new());
            let mut state = state.clone();
            simulation.run(&mut state, 0.0, 1.0);
            simulation.physics.reference_profile().cloned()
        };
        assert!(reference_after(physics(), &uniform).is_none(), "unmixed");
        // Every column is the same: their mean is each one's profile, linear
        // between the layer centres (20 m in three layers; on the mean's
        // 1 m grid, which has the kink at the middle centre)
        let taken = reference_after(physics(), &stratified).expect("stratified");
        for (z, t) in [(-50.0 / 3.0, 8.0), (-10.0, 9.0), (-10.0 / 3.0, 12.0)] {
            assert!(
                (taken.temperature(z) - t).abs() < 1e-12,
                "the mean profile at {z:.2} m: {} for {t}",
                taken.temperature(z)
            );
            assert_eq!(taken.salinity(z), 35.0);
        }
        assert!(
            reference_after(physics().without_reference_profile(), &stratified).is_none(),
            "opted out"
        );
        let own = TracerReferenceProfile::new(vec![-20.0, 0.0], vec![7.0, 7.5], vec![34.0, 34.0]);
        let kept = reference_after(physics().with_reference_profile(own.clone()), &stratified)
            .expect("the caller's");
        assert_eq!(*kept, own, "the caller's reference is kept");
    }

    /// A stratified seamount at rest (Beckmann & Haidvogel 1993; TODO P4.6):
    /// `H = 400 m · (1 − 0.9 e^{−r²/L²})`, `L` = 4 km, in a doubly periodic
    /// 24 km square (6 × 6 P2), 10 stretched levels, f-plane, density
    /// `rho(z)` through T, the PGF in `form`; no tracer diffusion (it would
    /// drive a real boundary flow on the slope), 1e-4 m²/s vertical
    /// viscosity.
    fn seamount(
        form: crate::solver::rhs::PressureGradientForm,
        rho: impl Fn(f64) -> f64,
    ) -> (Physics, Solution3D) {
        use crate::vertical::SongHaidvogelStretching;
        let mesh = Arc::new(
            Mesh2DBuilder::new(-12e3, 12e3, -12e3, 12e3)
                .with_resolution(6, 6)
                .fully_periodic()
                .build(),
        );
        let ops = Arc::new(DGOperators2D::new(2));
        let geom = Arc::new(GeometricFactors2D::compute(&mesh, &ops));
        let bathymetry = Arc::new(Bathymetry2D::from_function(&mesh, &ops, &geom, |x, y| {
            -400.0 * (1.0 - 0.9 * (-(x * x + y * y) / 4e3_f64.powi(2)).exp())
        }));
        let f = 1.2e-4;
        let swe = PhysicsBuilder::swe_2d(
            mesh.clone(),
            ops.clone(),
            geom.clone(),
            ShallowWater2D::new(G),
            Reflective2D::default(),
        )
        .with_bathymetry(bathymetry.clone())
        .with_formulation(SWEFormulation2D::EntropyStable)
        .with_source(CoriolisSource2D::f_plane(f))
        .build();
        let sigma = SigmaGrid::new(10, SongHaidvogelStretching::new(5.0, 0.4, 20.0));
        let physics = Hydrostatic3D::new(
            mesh.clone(),
            ops.clone(),
            geom,
            Arc::new(sigma.clone()),
            bathymetry.clone(),
            Arc::new(CoriolisSource2D::f_plane(f)),
            LinearEOS::default(),
            ConstantMixing::new(1e-4, 0.0),
            swe,
            no_stress(),
            G,
            RHO0,
        )
        .with_pressure_gradient(form);
        let (nn, nl) = (ops.n_nodes, sigma.n_levels());
        let mut state = Solution3D::new(mesh.n_elements, nn, nl);
        let eos = LinearEOS::default();
        for idx in 0..mesh.n_elements * nn {
            let depth = -bathymetry.data[idx];
            for (l, &s) in sigma.sigma_rho().iter().enumerate() {
                state.temp[idx * nl + l] = eos.t0 + (1.0 - rho(s * depth) / eos.rho0) / eos.alpha;
                state.salt[idx * nl + l] = eos.s0;
            }
        }
        let physics = if form == crate::solver::rhs::PressureGradientForm::SigmaPairs {
            probed_routes!(physics, |z| (
                eos.t0 + (1.0 - rho(z) / eos.rho0) / eos.alpha,
                eos.s0
            ))
        } else {
            physics
        };
        physics.update_density(&mut state);
        (physics, state)
    }

    /// The pairs at equal heights are about a reference: without one the
    /// model runs the σ-pairs, bit for bit
    /// (`Hydrostatic3D::pressure_gradient_in_use`; the routed force alone,
    /// with the tracers along the σ-levels, would be the adjoint of
    /// nothing). A pycnocline over the seamount, which the σ-pairs without
    /// a reference set in motion; with a reference the two forms differ.
    #[test]
    fn the_pairs_at_equal_heights_without_a_reference_are_the_sigma_pairs() {
        use crate::solver::rhs::PressureGradientForm;
        let pycnocline = |z: f64| RHO0 - 1.5 + 1.5 * (-(z + 30.0) / 10.0).tanh();
        let eos = LinearEOS::default();
        let run = |form: PressureGradientForm, reference: bool| {
            let (physics, mut state) = seamount(PressureGradientForm::SigmaPairs, pycnocline);
            let physics = physics.with_pressure_gradient(form);
            let physics = if reference {
                let profile = sampled_reference(&physics.bathymetry, |z| {
                    (
                        eos.t0 + (1.0 - pycnocline(z) / eos.rho0) / eos.alpha,
                        eos.s0,
                    )
                });
                physics.with_reference_profile(Arc::new(profile))
            } else {
                assert!(physics.reference_profile().is_none());
                physics
            };
            // Off the rest state, so that the reference's scheme moves too
            for (i, t) in state.temp.iter_mut().enumerate() {
                *t += 0.05 * (0.37 * i as f64).sin();
            }
            let mut integrator = ModeSplitIntegrator::new();
            for n in 0..5 {
                physics.update_density(&mut state);
                integrator.step(&mut state, &physics, 100.0, n as f64 * 100.0);
                physics.post_process(&mut state);
            }
            (physics.pressure_gradient_in_use(), state)
        };
        let (pairs_form, pairs) = run(PressureGradientForm::SigmaPairs, false);
        let (routes_form, routes) = run(PressureGradientForm::EqualHeights, false);
        assert_eq!(pairs_form, PressureGradientForm::SigmaPairs);
        assert_eq!(routes_form, PressureGradientForm::SigmaPairs);
        assert!(max_or_nan(pairs.u.iter().map(|u| u.abs())) > 1e-6);
        assert_bitwise_equal(&pairs, &routes);

        let (_, pairs) = run(PressureGradientForm::SigmaPairs, true);
        let (routes_form, routes) = run(PressureGradientForm::EqualHeights, true);
        assert_eq!(routes_form, PressureGradientForm::EqualHeights);
        let apart = max_or_nan(pairs.u.iter().zip(&routes.u).map(|(a, b)| (a - b).abs()));
        assert!(
            apart > 1e-9,
            "with a reference the routes are not the σ-pairs: {apart:.2e} m/s apart"
        );
    }

    /// TODO P4.5 gate: the 3D stage operations on an element list give the
    /// listed elements, bit for bit, what the whole-mesh ones give them, and
    /// leave the others alone: the stage RHS (PGF, Coriolis, BR1 viscosity
    /// with Smagorinsky, the layer transports and the advection) and the
    /// stage hook (the Kuzmin limiter over the vertex patches, the
    /// density), over a seamount in a flow that varies everywhere. Local
    /// time stepping evaluates them on such lists.
    #[test]
    fn stage_operations_on_an_element_list_match_the_whole_mesh() {
        use crate::solver::Blocks;
        use crate::solver::rhs::{BarotropicFlux, PressureGradientForm};
        use crate::time::{StageElements, StageTime};
        let (physics, mut state) = seamount(PressureGradientForm::SigmaPairs, |z| {
            RHO0 - 3.0 * (1.0 + z / 400.0)
        });
        let physics = physics
            .with_horizontal_viscosity(0.5)
            .with_smagorinsky_viscosity(0.1)
            .with_tracer_limiter(TracerLimiter3DConfig {
                limiter_type: TracerLimiterType3D::HorizontalKuzmin { relaxation: 1.0 },
                ..TracerLimiter3DConfig::default()
            });
        let (ne, nn, nl) = (state.n_elements, state.n_nodes, state.n_levels);
        // A flow and a free surface that vary at every node, and noisy T
        let wave = |i: usize, a: f64| (0.37 * i as f64 + a).sin();
        for (i, (u, v)) in state.u.iter_mut().zip(&mut state.v).enumerate() {
            (*u, *v) = (0.2 * wave(i, 0.0), 0.15 * wave(i, 1.3));
        }
        for (i, t) in state.temp.iter_mut().enumerate() {
            *t += 0.3 * wave(i, 2.1);
        }
        for (i, eta) in state.eta.data.iter_mut().enumerate() {
            *eta = 0.1 * wave(i, 0.7);
        }
        for idx in 0..ne * nn {
            let column = &state.u[idx * nl..(idx + 1) * nl];
            state.ubar.data[idx] = physics.sigma.depth_average(column);
            let column = &state.v[idx * nl..(idx + 1) * nl];
            state.vbar.data[idx] = physics.sigma.depth_average(column);
        }
        physics.update_density(&mut state);
        // A barotropic side of arbitrary values (the property needs none)
        let nfn = physics.ops.n_face_nodes;
        let hu: Vec<f64> = (0..ne * nn).map(|i| 3.0 * wave(i, 0.2)).collect();
        let hv: Vec<f64> = (0..ne * nn).map(|i| 2.0 * wave(i, 0.4)).collect();
        let face: Vec<f64> = (0..ne * 4 * nfn).map(|i| wave(i, 0.9)).collect();
        let n_sub = crate::solver::rhs::subcells::subcell_interfaces(physics.ops.n_1d);
        let subcell = vec![f64::NAN; ne * n_sub];
        let eta_rate = vec![1e-5; ne * nn];
        let euler_dt = vec![150.0; ne];
        let pooled = vec![false; ne];
        let barotropic = BarotropicFlux {
            dt: 300.0,
            euler_dt: &euler_dt,
            hu: &hu,
            hv: &hv,
            face: &face,
            subcell: &subcell,
            eta_rate: &eta_rate,
            rivers: None,
            pooled: &pooled,
        };
        let rhs = |elements: Blocks| {
            let mut out = Solution3D::new(ne, nn, nl);
            out.u.fill(f64::NAN);
            out.v.fill(f64::NAN);
            out.temp.fill(f64::NAN);
            out.salt.fill(f64::NAN);
            let on = StageElements {
                elements,
                time: StageTime::Uniform(0.0),
            };
            physics.stage_momentum_rhs_into(&state, on, &mut out);
            physics.transport_rhs_into(&state, on, barotropic, &mut out);
            out
        };
        let whole = rhs(Blocks::All(ne));
        // Every third element and a block of neighbours: lists with and
        // without listed neighbours
        let list: Vec<u32> = (0..ne as u32)
            .filter(|k| k % 3 == 0 || (14..20).contains(k))
            .collect();
        let listed = |k: usize| list.binary_search(&(k as u32)).is_ok();
        let part = rhs(Blocks::list(ne, &list));
        let block = nn * nl;
        for (name, a, b) in [
            ("u", &whole.u, &part.u),
            ("v", &whole.v, &part.v),
            ("T", &whole.temp, &part.temp),
            ("S", &whole.salt, &part.salt),
        ] {
            for k in 0..ne {
                let rows = k * block..(k + 1) * block;
                let (a, b) = (&a[rows.clone()], &b[rows]);
                if listed(k) {
                    let same = a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
                    assert!(same, "{name} of listed element {k} differs");
                } else {
                    assert!(
                        b.iter().all(|x| x.is_nan()),
                        "{name} of element {k} written"
                    );
                }
            }
        }

        // The stage hook: limited and given their density
        let (mut all, mut some) = (state.clone(), state.clone());
        physics.post_stage(&mut all, Blocks::All(ne));
        physics.post_stage(&mut some, Blocks::list(ne, &list));
        let changed = state
            .temp
            .iter()
            .zip(&all.temp)
            .filter(|(x, y)| x != y)
            .count();
        assert!(changed > 0, "test regime: the limiter changed nothing");
        for (name, a, b, before) in [
            ("T", &all.temp, &some.temp, &state.temp),
            ("ρ", &all.rho, &some.rho, &state.rho),
        ] {
            for k in 0..ne {
                let rows = k * block..(k + 1) * block;
                let expected = if listed(k) {
                    &a[rows.clone()]
                } else {
                    &before[rows.clone()]
                };
                let same = expected
                    .iter()
                    .zip(&b[rows])
                    .all(|(x, y)| x.to_bits() == y.to_bits());
                assert!(same, "{name} of element {k} (listed: {})", listed(k));
            }
        }
    }

    /// The stratified seamount with a free-surface bump, viscosity and the
    /// Kuzmin limiter, `steps` steps: on local time steps with `element_dt`
    /// (fixed), or global steps of `dt`.
    fn seamount_bump(element_dt: Option<&[f64]>, dt: f64, steps: usize) -> Solution3D {
        use crate::solver::rhs::PressureGradientForm;
        let (physics, mut state) = seamount(PressureGradientForm::SigmaPairs, |z| {
            RHO0 - 3.0 * (1.0 + z / 400.0)
        });
        let physics = physics
            .with_horizontal_viscosity(0.5)
            .with_smagorinsky_viscosity(0.1)
            .with_tracer_limiter(TracerLimiter3DConfig {
                limiter_type: TracerLimiterType3D::HorizontalKuzmin { relaxation: 1.0 },
                ..TracerLimiter3DConfig::default()
            });
        let nn = state.n_nodes;
        for k in 0..state.n_elements {
            for i in 0..nn {
                let [x, y] = physics.mesh.reference_to_physical(
                    ElementIndex::new(k),
                    physics.ops.nodes_r[i],
                    physics.ops.nodes_s[i],
                );
                state.eta.data[k * nn + i] =
                    0.2 * (-((x - 3e3).powi(2) + y * y) / 3e3_f64.powi(2)).exp();
            }
        }
        let mut integrator = ModeSplitIntegrator::new().with_baroclinic_scheme(SspScheme::Rk43);
        if element_dt.is_some() {
            integrator = integrator.with_baroclinic_levels(3);
        }
        let stencils = physics.stage_stencils();
        let mut t = 0.0;
        for n in 0..steps {
            physics.update_density(&mut state);
            let dt = match element_dt {
                Some(element_dt) => integrator.assign_baroclinic_levels(
                    element_dt,
                    &physics.mesh,
                    &stencils,
                    None,
                    None,
                ),
                None => dt,
            };
            integrator.step(&mut state, &physics, dt, t);
            physics.post_process(&mut state);
            t += dt;
            let speed = max_or_nan(state.u.iter().map(|x| x.abs()));
            assert!(speed.is_finite() && speed < 10.0, "step {n}: {speed:e} m/s");
        }
        state
    }

    /// TODO P4.5 gate: local time steps of the 3D stages on a 2D mesh with
    /// every stage kernel's neighbourhood (BR1 viscosity, the Kuzmin
    /// limiter's vertex patches, the σ-pairs PGF): a free-surface bump on
    /// the stratified seamount, three levels around it, against global
    /// steps at the finest step and at the coarse one.
    #[test]
    fn local_time_steps_of_the_3d_stages_on_a_seamount() {
        let (physics, _) = seamount(crate::solver::rhs::PressureGradientForm::SigmaPairs, |z| {
            RHO0 - 3.0 * (1.0 + z / 400.0)
        });
        let element_dt: Vec<f64> = (0..physics.mesh.n_elements)
            .map(|k| {
                let vertices = physics.mesh.element_vertices(ElementIndex::new(k));
                let x = vertices.iter().map(|v| v[0]).sum::<f64>() / 4.0;
                let y = vertices.iter().map(|v| v[1]).sum::<f64>() / 4.0;
                match x.hypot(y) {
                    r if r < 5e3 => 25.0,
                    r if r < 9e3 => 50.0,
                    _ => 100.0,
                }
            })
            .collect();
        let local = seamount_bump(Some(&element_dt), 0.0, 36);
        let fine = seamount_bump(None, 25.0, 144);
        let coarse = seamount_bump(None, 100.0, 36);
        let difference = |a: &[f64], b: &[f64]| {
            let scale = max_or_nan(b.iter().map(|x| x.abs()));
            max_or_nan(a.iter().zip(b).map(|(x, y)| (x - y).abs())) / scale
        };
        let (d_eta, d_u) = (
            difference(&local.eta.data, &fine.eta.data),
            difference(&local.u, &fine.u),
        );
        let (c_eta, c_u) = (
            difference(&coarse.eta.data, &fine.eta.data),
            difference(&coarse.u, &fine.u),
        );
        println!(
            "local against fine: η {d_eta:.3e}, u {d_u:.3e}; coarse against fine: η {c_eta:.3e}, u {c_u:.3e}"
        );
        assert!(d_eta < 2.0 * c_eta.max(1e-6) && d_u < 2.0 * c_u.max(1e-6));
    }

    /// Largest layer speed of `seamount(form, linear N²)` after 36 h, with
    /// `limiter` on the tracers.
    fn seamount_spin_up(
        form: crate::solver::rhs::PressureGradientForm,
        limiter: TracerLimiter3DConfig,
    ) -> f64 {
        // 3 kg/m³ from the surface to 400 m: N² ≈ 7e-5 s⁻²
        let (physics, mut state) = seamount(form, |z| RHO0 - 3.0 * (1.0 + z / 400.0));
        let physics = physics.with_tracer_limiter(limiter);
        let mut integrator = ModeSplitIntegrator::new();
        let dt = 300.0;
        for n in 0..432 {
            physics.update_density(&mut state);
            integrator.step(&mut state, &physics, dt, n as f64 * dt);
            physics.post_process(&mut state);
        }
        let speed = max_or_nan(state.u.iter().zip(&state.v).map(|(u, v)| u.hypot(*v)));
        println!("the seamount at rest ({form:?}): {speed:.3e} m/s after 36 h");
        speed
    }

    /// TODO P4.6 gate (regression): a stratified fluid at rest over a steep
    /// seamount (`r_x0` 0.5) stays at rest with the σ-pairs PGF and the
    /// split-form tracer advection, the pair consistent in energy (see
    /// [`crate::solver::rhs::baroclinic`]). With constant `N²` both PGF forms
    /// are exact at rest, so whatever moves is round-off: with the
    /// constant-depth form it grows tenfold every few hours (with the
    /// conservative tracer advection too, which was the model before), an
    /// instability of the rest state that no viscosity tried removed.
    #[test]
    fn a_stratified_seamount_at_rest_stays_at_rest() {
        use crate::solver::rhs::PressureGradientForm;
        // Measured 7.4e-11 m/s
        let speed = seamount_spin_up(
            PressureGradientForm::SigmaPairs,
            TracerLimiter3DConfig::none(),
        );
        assert!(speed < 1e-9, "the seamount spun up {speed:.3e} m/s in 36 h");
        // Measured 8.6e-8 m/s, 40-fold in the last 12 h
        let unstable = seamount_spin_up(
            PressureGradientForm::ConstantDepth,
            TracerLimiter3DConfig::none(),
        );
        assert!(
            unstable > 1e-8,
            "test regime: the constant-depth form did not grow ({unstable:.3e} m/s)"
        );
    }

    /// TODO P4.6 gate (regression): the horizontal Kuzmin tracer limiter
    /// keeps the stratified seamount at rest. It bounded each node by the
    /// neighbours' means on its σ-layer and scaled the layer's whole
    /// deviation from its mean: a smooth stratification along a sloping
    /// layer looked like a front (extremal over the seamount's top), and a
    /// round-off clip flattened the layer's stratification. The seamount at
    /// rest reached 0.15 m/s within 15 min and NaN at 2 h. Now the bounds are
    /// taken at each node's height and only the departure from the element's
    /// own column is scaled ([`crate::solver::apply_tracer_limiters_3d`]).
    #[test]
    fn a_stratified_seamount_at_rest_stays_at_rest_under_the_kuzmin_limiter() {
        use crate::solver::rhs::PressureGradientForm;
        let limiter = TracerLimiter3DConfig {
            limiter_type: TracerLimiterType3D::HorizontalKuzmin { relaxation: 1.0 },
            ..TracerLimiter3DConfig::default()
        };
        // Measured 7.9e-11 m/s (7.2e-11 without the limiter)
        let speed = seamount_spin_up(PressureGradientForm::SigmaPairs, limiter);
        assert!(
            speed < 1e-9,
            "the seamount spun up {speed:.3e} m/s in 36 h under the limiter"
        );
    }

    /// TODO P4.6 gate: a pycnocline at rest over the seamount is left alone by
    /// the horizontal Kuzmin limiter with the pycnocline as its reference
    /// profile. Without it the limiter clips the pycnocline where the σ-layers
    /// cross it steeply (the layer means of a curved `T(z)` are not its values
    /// at their mean heights).
    #[test]
    fn the_kuzmin_limiter_leaves_a_pycnocline_at_rest_with_its_reference_profile() {
        use crate::solver::TracerReferenceProfile;
        use crate::solver::rhs::PressureGradientForm;
        let pycnocline = |z: f64| RHO0 - 1.5 + 1.5 * (-(z + 30.0) / 10.0).tanh();
        let eos = LinearEOS::default();
        let temperature = |z: f64| eos.t0 + (1.0 - pycnocline(z) / eos.rho0) / eos.alpha;
        let limiter = TracerLimiter3DConfig {
            limiter_type: TracerLimiterType3D::HorizontalKuzmin { relaxation: 1.0 },
            ..TracerLimiter3DConfig::default()
        };
        let largest_change = |limiter: TracerLimiter3DConfig| {
            let (physics, mut state) = seamount(PressureGradientForm::SigmaPairs, pycnocline);
            let before = state.temp.clone();
            let all = crate::solver::Blocks::All(state.n_elements);
            physics
                .with_tracer_limiter(limiter)
                .apply_tracer_limiters(&mut state, all);
            max_or_nan(before.iter().zip(&state.temp).map(|(a, b)| (a - b).abs()))
        };
        // Every 5 cm: the profile's interpolation error is ≈ 2e-5 °C
        let reference =
            TracerReferenceProfile::from_fn(-400.0, 0.0, 8001, |z| (temperature(z), eos.s0));
        let with_reference = largest_change(limiter.clone().with_reference_profile(reference));
        let without = largest_change(limiter);
        // Measured: 1.8 °C without the reference, 1.5e-5 °C with it (T spans 17 °C)
        println!("clipped {without:.3e} °C without the reference, {with_reference:.3e} with it");
        assert!(
            with_reference < 1e-4,
            "the limiter changed the pycnocline at rest by {with_reference:.3e} °C"
        );
        assert!(
            without > 0.1,
            "test regime: without the reference the limiter clipped only {without:.3e} °C"
        );
    }

    /// TODO P4.6 gate: with the initial state as its balanced reference
    /// ([`Hydrostatic3D::with_balanced_reference`]), the σ-pairs model exerts
    /// the constant-depth form's force on a fluid at rest in that state
    /// (a pycnocline over the seamount, which the σ form gets badly wrong),
    /// through the whole momentum tendency.
    #[test]
    fn a_balanced_reference_gives_the_constant_depth_force_at_rest() {
        use crate::solver::rhs::PressureGradientForm;
        // 3 kg/m³ across 10 m at 30 m
        let pycnocline = |z: f64| RHO0 - 1.5 + 1.5 * (-(z + 30.0) / 10.0).tanh();
        let tendency = |physics: &Physics, state: &Solution3D| {
            let mut rhs = state.clone();
            physics.compute_momentum_rhs_into(state, 0.0, &mut rhs);
            (rhs.u, rhs.v)
        };
        let (depth, state) = seamount(PressureGradientForm::ConstantDepth, pycnocline);
        let (sigma, _) = seamount(PressureGradientForm::SigmaPairs, pycnocline);
        let balanced = seamount(PressureGradientForm::SigmaPairs, pycnocline)
            .0
            .with_balanced_reference(&state);
        let (depth_u, depth_v) = tendency(&depth, &state);
        let largest = |(u, v): (Vec<f64>, Vec<f64>)| {
            max_or_nan((0..u.len()).map(|i| (u[i] - depth_u[i]).hypot(v[i] - depth_v[i])))
        };
        let reference = max_or_nan(depth_u.iter().zip(&depth_v).map(|(u, v)| u.hypot(*v)));
        // Measured: constant depth 8.8e-6 m/s², σ-pairs off by 2.8e-4,
        // balanced off by 5.9e-21
        let balanced_error = largest(tendency(&balanced, &state));
        let sigma_error = largest(tendency(&sigma, &state));
        println!(
            "constant depth {reference:.3e}, σ-pairs off by {sigma_error:.3e}, \
             balanced off by {balanced_error:.3e} m/s²"
        );
        assert!(
            balanced_error < 1e-15 + 1e-9 * reference,
            "balanced σ-pairs differ from the constant-depth force by {balanced_error:.3e} m/s²"
        );
        assert!(
            sigma_error > 10.0 * reference,
            "test regime: σ-pairs alone are not worse ({sigma_error:.3e} against {reference:.3e})"
        );
    }

    /// A flat, doubly periodic ocean `depth` deep, 40 km square (4 × 4 P1),
    /// without rotation, on `n_levels` uniform σ-levels, with the reference
    /// T and S (no baroclinic pressure) at rest, and its 2D module (no
    /// friction of its own).
    fn flat_periodic_3d(
        depth: f64,
        n_levels: usize,
        forcing: Forcing,
        viscosity: f64,
    ) -> (Physics, Solution3D) {
        flat_periodic_3d_on(40e3, 1, depth, n_levels, forcing, viscosity)
    }

    /// [`flat_periodic_3d`], `side` long and wide in elements of `order`.
    fn flat_periodic_3d_on(
        side: f64,
        order: usize,
        depth: f64,
        n_levels: usize,
        forcing: Forcing,
        viscosity: f64,
    ) -> (Physics, Solution3D) {
        let mesh = Arc::new(
            Mesh2DBuilder::new(0.0, side, 0.0, side)
                .with_resolution(4, 4)
                .fully_periodic()
                .build(),
        );
        let ops = Arc::new(DGOperators2D::new(order));
        let geom = Arc::new(GeometricFactors2D::compute(&mesh, &ops));
        let bathymetry = Arc::new(Bathymetry2D::constant(mesh.n_elements, ops.n_nodes, -depth));
        let swe = PhysicsBuilder::swe_2d(
            mesh.clone(),
            ops.clone(),
            geom.clone(),
            ShallowWater2D::new(G),
            Reflective2D::default(),
        )
        .with_bathymetry(bathymetry.clone())
        .build();
        let physics = Hydrostatic3D::new(
            mesh.clone(),
            ops.clone(),
            geom,
            Arc::new(SigmaGrid::new(n_levels, UniformStretching)),
            bathymetry,
            Arc::new(CoriolisSource2D::f_plane(0.0)),
            LinearEOS::default(),
            ConstantMixing::new(viscosity, viscosity),
            swe,
            forcing,
            G,
            RHO0,
        );
        let mut state = Solution3D::new(mesh.n_elements, ops.n_nodes, n_levels);
        let eos = LinearEOS::default();
        state.temp.fill(eos.t0);
        state.salt.fill(eos.s0);
        physics.update_density(&mut state);
        (physics, state)
    }

    /// P4.5 gate (2026-12-26): the depth-mean flow on coarse steps many
    /// times the elements' own. Water without stratification, 10 m deep in
    /// 100 m P2 elements, its layers at up to 1 m/s along x, and a grid-scale
    /// `v(x)` of 1 cm/s, each layer's its own: the layers carry it along, so
    /// neither they nor their mean can grow. On 5 s steps of the elements
    /// and a coarse step of the slow forcing's bound
    /// ([`TimeStepLimits::slow_forcing`]) they do not. Twice it is too long
    /// for two opposed layers, and with all of the layers' upwinding in `G`
    /// ([`relieve_mean_flow_damping`]) so is half of it.
    /// Frøya's 60 m elements beside a steep shore took 200 s, and blew up.
    ///
    /// The same with the mean flow on a bed of its own
    /// ([`crate::time::TwoBeds`]), a quarter as deep as the layers' and four
    /// times, where the bound is a quarter as long. With all of the mean
    /// flow's upwinding taken back a current over a layer at rest passes
    /// 20 cm/s there on steps of 2, 6 and 20 s alike
    /// ([`relieve_mean_flow_damping`], "Over two beds").
    ///
    /// [`TimeStepLimits::slow_forcing`]: crate::physics::TimeStepLimits::slow_forcing
    /// [`relieve_mean_flow_damping`]: crate::solver::rhs::relieve_mean_flow_damping
    #[test]
    fn a_sheared_mean_flow_holds_on_the_slow_forcings_longest_step() {
        let (n_levels, amplitude) = (10, 0.01);
        // The layers' speeds along x from σ, and the grid-scale v(x)
        let sheared = |profile: fn(f64) -> f64, exchange: f64| {
            let (mut physics, mut state) =
                flat_periodic_3d_on(400.0, 2, 10.0, n_levels, no_stress(), 0.0);
            let nn = state.n_nodes;
            if exchange != 1.0 {
                let own = Bathymetry2D::constant(state.n_elements, nn, -10.0 * exchange);
                physics.swe_physics.bathymetry = Some(Arc::new(own));
            }
            for idx in 0..state.eta.data.len() {
                // The node's place along x, the same in every row
                let i = 3 * (idx / nn % 4) + idx % 3;
                let columns = idx * n_levels..(idx + 1) * n_levels;
                for (l, j) in columns.clone().enumerate() {
                    state.u[j] = profile((l as f64 + 0.5) / n_levels as f64 - 1.0);
                    state.v[j] = amplitude * (2.4 * i as f64 + 1.1 * l as f64).sin();
                }
                let mean = |u: &[f64]| u.iter().sum::<f64>() / n_levels as f64;
                state.ubar.data[idx] = mean(&state.u[columns.clone()]);
                state.vbar.data[idx] = mean(&state.v[columns]);
            }
            physics.update_density(&mut state);
            physics.post_process(&mut state);
            (physics, state)
        };
        let scheme = SspScheme::Rk43;
        // The largest |v̄| over the last ten of `steps` coarse steps of
        // `factor` times the bound, and the bound
        let run = |profile: fn(f64) -> f64, exchange: f64, factor: f64, steps: usize| {
            let (physics, mut state) = sheared(profile, exchange);
            let mut own = vec![0.0; physics.mesh.n_elements];
            let bound = physics.element_steps_into(&state, 4.0, scheme, &mut own);
            let limits = physics.time_step_limits(&state, 4.0, scheme);
            assert_eq!(limits.slow_forcing.dt, bound);
            // The elements' own steps, one of them with nothing to bound it
            own.fill(5.0);
            own[0] = 1e3;
            let dt = factor * bound;
            let mut integrator = ModeSplitIntegrator::new()
                .with_baroclinic_scheme(scheme)
                .with_baroclinic_levels(5);
            let stencils = ModeSplitPhysics::stage_stencils(&physics);
            let mut largest = 0.0_f64;
            for step in 0..steps {
                physics.update_density(&mut state);
                let coarse = integrator.assign_baroclinic_levels(
                    &own,
                    &physics.mesh,
                    &stencils,
                    Some(dt),
                    None,
                );
                assert_eq!(coarse, dt);
                integrator.step(&mut state, &physics, dt, step as f64 * dt);
                physics.post_process(&mut state);
                let v = max_or_nan(state.vbar.data.iter().map(|v| v.abs()));
                assert!(v.is_finite(), "blown up at step {step}");
                if v > 20.0 * amplitude {
                    return (v, bound);
                }
                if step + 10 >= steps {
                    largest = largest.max(v);
                }
            }
            (largest, bound)
        };
        let opposed = |s: f64| if s < -0.5 { -0.5 } else { 0.5 };
        for (name, profile) in [
            ("two opposed layers", opposed as fn(f64) -> f64),
            ("a linear shear about rest", |s| s + 0.5),
            ("a linear shear on a current", |s| 1.0 + 0.5 * s),
            ("a current over a layer at rest", |s| {
                if s < -0.9 { 0.0 } else { 0.5 }
            }),
        ] {
            for exchange in [1.0, 0.25, 4.0] {
                // (steps a quarter as long: more of them)
                let steps = if exchange > 1.0 { 80 } else { 40 };
                let (v, bound) = run(profile, exchange, 1.0, steps);
                println!("{name}, {exchange}: {v:.2e} m/s on steps of {bound:.1} s");
                assert!(
                    v < amplitude,
                    "{name}, the flow {exchange} times as deep: the mean flow at {v:.1e} m/s \
                     on steps of {bound:.0} s"
                );
            }
        }
        let (v, bound) = run(opposed, 1.0, 2.0, 40);
        assert!(
            v > 10.0 * amplitude,
            "test regime: two opposed layers hold {v:.1e} m/s on twice {bound:.0} s"
        );
        let (_, deeper) = run(opposed, 4.0, 1.0, 1);
        assert!((deeper / bound - 0.25).abs() < 1e-12);

        // The runner's step where nothing else bounds it, global and local
        for levels in [0, 5] {
            let (physics, mut state) = sheared(opposed, 1.0);
            let integrator = ModeSplitIntegrator::new()
                .with_baroclinic_scheme(scheme)
                .with_baroclinic_levels(levels);
            let mut sim = Simulation3D::new(physics, integrator).with_cfl(400.0);
            let config = sim.config.clone();
            let dt = sim.step_length(&mut state, &config, 1e6).stable;
            assert!(
                (dt / bound - 1.0).abs() < 1e-12,
                "{levels} levels: the runner takes {dt:.1} s for {bound:.1}"
            );
        }
    }

    /// TODO P4.4 gate: wind against quadratic bottom drag over a flat,
    /// periodic, non-rotating ocean. The steady state passes the wind stress
    /// through the column unchanged: a linear profile of shear `τ/(ρ₀ν)`,
    /// and a bottom layer with `C_d u_b² = τ/ρ₀`. The depth mean gets there
    /// only if the pass (`−r·ū`) and `G` (`−r·(u_b − ū)`) together apply the
    /// drag of the bottom layer, not of the depth mean.
    #[test]
    fn wind_against_bottom_drag_reaches_the_quadratic_balance() {
        let (depth, tau, cd, nu, n_levels) = (10.0, 0.1, 2.5e-3, 0.01, 10);
        let forcing = Forcing {
            surface_stress: [tau, 0.0],
            ..no_stress()
        };
        let (physics, mut state) = flat_periodic_3d(depth, n_levels, forcing, nu);
        let physics = physics.with_bottom_drag(BottomDrag3D::quadratic(cd));
        // The depth mean relaxes at 2C_d u_b/D ≈ 1e-4 /s: 40 e-foldings
        let mut sim = Simulation3D::new(physics, ModeSplitIntegrator::new())
            .with_cfl(10.0)
            .with_dt_max(600.0);
        let result = sim.run(&mut state, 0.0, 4e5);
        assert!(result.success, "drag run failed: {:?}", result.error);

        let u_b = (tau / (RHO0 * cd)).sqrt();
        let step = tau / (RHO0 * nu) * depth / n_levels as f64;
        let (mut bottom_err, mut shear_err, mut v_max) = (0.0_f64, 0.0_f64, 0.0_f64);
        for col in 0..state.eta.data.len() {
            let u = &state.u[col * n_levels..(col + 1) * n_levels];
            let v = &state.v[col * n_levels..(col + 1) * n_levels];
            bottom_err = max_or_nan([bottom_err, (u[0] - u_b).abs() / u_b]);
            for pair in u.windows(2) {
                shear_err = max_or_nan([shear_err, (pair[1] - pair[0] - step).abs() / step]);
            }
            v_max = max_or_nan(v.iter().map(|v| v.abs()).chain([v_max]));
        }
        // Measured 1.2e-13 and 2.1e-13. With the pass's −r·ū alone (no shear
        // part in G) the bottom layer settles 9.4 % off, the shear 16 %.
        assert!(
            bottom_err < 1e-10,
            "bottom-layer velocity off C_d u_b² = τ/ρ₀ by {bottom_err:.3e} of u_b = {u_b:.4}"
        );
        assert!(
            shear_err < 1e-10,
            "layer shear off τ/(ρ₀ν) by {shear_err:.3e}"
        );
        assert!(v_max < 1e-12, "cross-wind flow {v_max:.3e} m/s");
    }

    /// TODO P4.5 gate: the baroclinic step follows the internal-wave speed
    /// of the stratification, not a fixed 2 m/s. Linear stratification at
    /// rest, `N = 0.02 s⁻¹` over 100 m on 10 levels: the step is
    /// `cfl·h/c₁/(N+1)²` with the column's bound on `c₁`
    /// ([`crate::physics::first_mode_speed_bound`]), 2.6 % above `N D/π`
    /// here. Unstratified water at rest takes the floor
    /// `MIN_INTERNAL_WAVE_SPEED`; vertical advection (`|Ω|Δt/H_z ≤ 1`) and
    /// Coriolis (`|f|Δt ≤ 1`) bound it where they are tighter.
    #[test]
    fn the_3d_step_follows_the_internal_wave_speed() {
        let (depth, n_levels, n_buoyancy, cfl) = (100.0, 10, 0.02, 1.0);
        let (mut physics, mut state) = flat_periodic_3d(depth, n_levels, no_stress(), 0.0);
        // P1 on 10 km squares: h = √J = 5 km, (N+1)² = 4
        let h = 5_000.0;
        let advective = |c: f64| cfl * h / c / 4.0;

        let rest = state.clone();
        let floor = Physics::MIN_INTERNAL_WAVE_SPEED;
        let dt = physics.compute_dt(&rest, cfl);
        assert!(
            (dt / advective(floor) - 1.0).abs() < 1e-12,
            "{dt} s at rest"
        );

        let eos = LinearEOS::default();
        let gradient = n_buoyancy * n_buoyancy / (G * eos.alpha);
        let sigma_rho = physics.sigma.sigma_rho().to_vec();
        for column in state.temp.chunks_exact_mut(n_levels) {
            for (t, s) in column.iter_mut().zip(&sigma_rho) {
                *t = eos.t0 + gradient * s * depth;
            }
        }
        physics.update_density(&mut state);
        let c1 = crate::physics::first_mode_speed_bound(
            &state.rho[..n_levels],
            physics.sigma.d_sigma(),
            depth,
            G,
            eos.rho0,
        );
        let continuous = n_buoyancy * depth / std::f64::consts::PI;
        assert!(
            (1.0..1.03).contains(&(c1 / continuous)),
            "c₁ {c1:.4} m/s against N D/π = {continuous:.4}"
        );
        let dt = physics.compute_dt(&state, cfl);
        // The old bound with 2 m/s: 625 s
        assert!(
            (dt / advective(c1) - 1.0).abs() < 1e-12,
            "{dt} s against {} s for c₁ = {c1:.4} m/s",
            advective(c1)
        );

        // Ω = 0.01 m/s through 10 m layers: 1000 s
        let mut rising = state.clone();
        rising.w.fill(0.01);
        assert!((physics.compute_dt(&rising, cfl) - 1000.0).abs() < 1e-9);

        // f = 1e-3 s⁻¹: 1000 s
        physics.coriolis = Arc::new(CoriolisSource2D::f_plane(1e-3));
        assert!((physics.compute_dt(&state, cfl) - 1000.0).abs() < 1e-9);
    }

    /// The first-mode internal-wave speed of a layered column, exactly: the
    /// root of the largest eigenvalue of `K_ab = √(J_a J_b) G(ζ_a, ζ_b)`,
    /// with the density jumps `J` at the layers' interfaces as point masses
    /// (see [`crate::physics::first_mode_speed_bound`]).
    fn layered_first_mode_speed(rho: &[f64], d_sigma: &[f64], depth: f64) -> f64 {
        let n = d_sigma.len() - 1;
        let (mut zeta, mut jump, mut z) = (vec![0.0; n], vec![0.0; n], 0.0);
        for l in 1..=n {
            z += d_sigma[l - 1] * depth;
            zeta[l - 1] = z;
            jump[l - 1] = (G / RHO0 * (rho[l - 1] - rho[l])).max(0.0);
        }
        let k = faer::Mat::<f64>::from_fn(n, n, |a, b| {
            let (low, high) = (zeta[a].min(zeta[b]), zeta[a].max(zeta[b]));
            (jump[a] * jump[b]).sqrt() * low * (depth - high) / depth
        });
        let eigen = k.eigen().expect("the mode problem's eigenvalues");
        let largest = eigen
            .S()
            .column_vector()
            .iter()
            .fold(0.0_f64, |m, e| m.max(e.re));
        largest.sqrt()
    }

    /// TODO P4.5 gate (2026-11-30): the 3D step's bound on the first-mode
    /// internal-wave speed is above the exact speed of the layered column
    /// and close to it. One interface: exact, `c₁² = g′ ζ (D − ζ)/D`. A
    /// constant `N` on 10 to 40 levels: 2.0–2.6 % above. The runs' summer
    /// pycnocline (4 °C and 1.5 psu over ≈ 8 m at 15 m) over 10 to 300 m on
    /// their 20 stretched levels: 0.2–1.5 % above, where the WKB estimate
    /// `(1/π) ∫ N dz` the bound took before was 0.49–0.70 of it (0.49 at
    /// 69 m). Unstable water: none.
    #[test]
    fn the_first_mode_speed_bound_is_above_the_exact_speed_and_close() {
        use crate::physics::first_mode_speed_bound as bound;
        use crate::vertical::{SongHaidvogelStretching, UniformStretching};
        // One interface, between layers 6 and 7 of 10 uniform ones over 50 m
        let grid = SigmaGrid::new(10, UniformStretching);
        let d_sigma = grid.d_sigma();
        let rho: Vec<f64> = (0..10)
            .map(|l| RHO0 + if l < 7 { 2.0 } else { 0.0 })
            .collect();
        let (depth, zeta) = (50.0, 35.0);
        let two_layers = (G / RHO0 * 2.0 * zeta * (depth - zeta) / depth).sqrt();
        let c1 = bound(&rho, d_sigma, depth, G, RHO0);
        assert!(
            (c1 / two_layers - 1.0).abs() < 1e-12,
            "{c1} m/s against {two_layers}"
        );
        // A constant N
        for n in [10, 20, 40] {
            let grid = SigmaGrid::new(n, UniformStretching);
            let rho: Vec<f64> = grid
                .sigma_rho()
                .iter()
                .map(|s| RHO0 * (1.0 - 0.02_f64.powi(2) / G * s * 100.0))
                .collect();
            let (c1, exact) = (
                bound(&rho, grid.d_sigma(), 100.0, G, RHO0),
                layered_first_mode_speed(&rho, grid.d_sigma(), 100.0),
            );
            println!("N 0.02 s⁻¹, {n} levels: {c1:.4} m/s against {exact:.4}");
            assert!(
                (1.0..1.03).contains(&(c1 / exact)),
                "{n} levels: {c1} against {exact}"
            );
        }
        // The summer pycnocline
        let eos = LinearEOS::default();
        let grid = SigmaGrid::new(20, SongHaidvogelStretching::new(5.0, 0.4, 10.0));
        for depth in [10.0, 20.0, 30.0, 50.0, 69.0, 100.0, 150.0, 300.0] {
            let rho: Vec<f64> = grid
                .sigma_rho()
                .iter()
                .map(|s| {
                    let (t, salt) = summer_pycnocline(&eos, s * depth);
                    eos.rho0 * (1.0 - eos.alpha * (t - eos.t0) + eos.beta * (salt - eos.s0))
                })
                .collect();
            let (c1, exact) = (
                bound(&rho, grid.d_sigma(), depth, G, eos.rho0),
                layered_first_mode_speed(&rho, grid.d_sigma(), depth),
            );
            let wkb: f64 = (1..20)
                .map(|l| {
                    let dz = (grid.sigma_rho()[l] - grid.sigma_rho()[l - 1]) * depth;
                    (G / eos.rho0 * (rho[l - 1] - rho[l]) * dz).max(0.0).sqrt()
                })
                .sum::<f64>()
                / std::f64::consts::PI;
            println!(
                "summer pycnocline over {depth} m: {c1:.4} m/s against {exact:.4} (WKB {wkb:.4})"
            );
            assert!(
                (1.0..1.03).contains(&(c1 / exact)),
                "{depth} m: {c1} against {exact}"
            );
        }
        // Unstable water has no internal waves
        let rho: Vec<f64> = (0..10).map(|l| RHO0 + 0.1 * l as f64).collect();
        assert_eq!(bound(&rho, d_sigma, 50.0, G, RHO0), 0.0);
    }

    /// TODO P4.5 and P1.3 gate (2026-11-30): at rest the model's own step
    /// holds the runs' summer pycnocline over a flat bed, with SSP-RK(4,3)
    /// at the runs' Courant number 4: a channel of 60 m P2 elements over
    /// 69 m. The step is set by the internal waves there, and the scheme
    /// holds them up to 42 s and not at 44 s (a frequency of 0.050 s⁻¹,
    /// 3.6 `c₁/h`; the same limit on a 6 × 6 basin). With the WKB speed
    /// (0.208 m/s against 0.421) the bound took 64.3 s and the rest state
    /// blew up within the hour; so did the smoothed Frøya coastline mesh at
    /// rest wherever a shore element's bound did not hold the step (its
    /// element 2364: 47 s against a limit of 29.5 s,
    /// `notes/3d-numerics.md`). The gate's teeth: 46 s grows.
    #[test]
    fn the_models_step_holds_internal_waves_at_rest() {
        let eos = LinearEOS::default();
        let pycnocline = move |z: f64| {
            let (t, s) = summer_pycnocline(&eos, z);
            eos.rho0 * (1.0 - eos.alpha * (t - eos.t0) + eos.beta * (s - eos.s0))
        };
        let mesh = || Mesh2D::uniform_rectangle(0.0, 480.0, 0.0, 60.0, 8, 1);
        let bed = |_: f64, _: f64| -69.0;
        let (physics, rest) = basin_physics(mesh(), bed, None, pycnocline);
        let scheme = SspScheme::Rk43;
        let limits = physics.time_step_limits(&rest, 4.0, scheme);
        let dt = physics.compute_dt_ssp(&rest, 4.0, scheme);
        println!("the model's step {dt:.2} s ({limits:?})");
        assert_eq!(dt, limits.advection.dt, "the internal waves set the step");
        assert!(dt < 0.8 * 42.0, "the model's step {dt} s");
        // Two hours from rest seeded with up to ±5e-7 °C, the largest speed
        let seeded_run = |dt: f64| {
            let mut state = rest.clone();
            let mut seed = 0x2545_f491_4f6c_dd1d_u64;
            for t in state.temp.iter_mut() {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                *t += 1e-6 * ((seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5);
            }
            let mut integrator = ModeSplitIntegrator::new().with_baroclinic_scheme(scheme);
            for n in 0..(7200.0 / dt).round() as usize {
                physics.update_density(&mut state);
                integrator.step(&mut state, &physics, dt, n as f64 * dt);
                physics.post_process(&mut state);
            }
            max_or_nan(state.u.iter().zip(&state.v).map(|(u, v)| u.hypot(*v)))
        };
        let (hold, grow) = (seeded_run(dt), seeded_run(46.0));
        println!("2 h seeded: {hold:.2e} m/s at {dt:.2} s, {grow:.2e} m/s at 46 s");
        assert!(hold < 1e-6, "{hold:.3e} m/s at the model's {dt} s");
        assert!(
            grow.is_nan() || grow >= 1e-3,
            "46 s should grow: {grow:.3e} m/s"
        );
    }

    /// Node positions of `physics`' mesh, `[element][node]`.
    fn node_positions(physics: &Physics) -> Vec<[f64; 2]> {
        let (mesh, ops) = (&physics.mesh, &physics.ops);
        ElementIndex::iter(mesh.n_elements)
            .flat_map(|k| {
                (0..ops.n_nodes)
                    .map(move |i| mesh.reference_to_physical(k, ops.nodes_r[i], ops.nodes_s[i]))
            })
            .collect()
    }

    /// Gate: a surface stress that varies from column to column
    /// ([`Hydrostatic3D::with_surface_stress`]) reaches each column, in `G`
    /// and in the column's own flux. The wind-against-drag balance of
    /// `wind_against_bottom_drag_reaches_the_quadratic_balance` under
    /// `τ_x = τ₀(1 + ½ sin 2πy/L)` along a periodic ocean: the flow stays
    /// along x and uniform in x, so every column settles at its own
    /// `C_d u_b² = τ(y)/ρ₀` and shear `τ(y)/(ρ₀ν)`, with no pressure gradient.
    /// Before, the 3D model had one stress for the whole domain.
    #[test]
    fn a_varying_wind_reaches_each_columns_drag_balance() {
        let (depth, tau0, cd, nu, n_levels) = (10.0, 0.1, 2.5e-3, 0.01, 10);
        let length = 40e3;
        let tau =
            move |y: f64| tau0 * (1.0 + 0.5 * (2.0 * std::f64::consts::PI * y / length).sin());
        let (physics, mut state) = flat_periodic_3d(depth, n_levels, no_stress(), nu);
        let stress =
            AnalyticSurfaceStress::new(&physics.mesh, &physics.ops, move |_, y, _| [tau(y), 0.0]);
        let positions = node_positions(&physics);
        let physics = physics
            .with_surface_stress(stress)
            .with_bottom_drag(BottomDrag3D::quadratic(cd));
        let mut sim = Simulation3D::new(physics, ModeSplitIntegrator::new())
            .with_cfl(10.0)
            .with_dt_max(600.0);
        // The weakest column relaxes at 2C_d u_b/D ≈ 7e-5 /s: 42 e-foldings
        let result = sim.run(&mut state, 0.0, 6e5);
        assert!(result.success, "drag run failed: {:?}", result.error);

        let (mut bottom_err, mut shear_err, mut v_max) = (0.0_f64, 0.0_f64, 0.0_f64);
        let (mut u_b_min, mut u_b_max) = (f64::INFINITY, 0.0_f64);
        for (col, &[_, y]) in positions.iter().enumerate() {
            let u = &state.u[col * n_levels..(col + 1) * n_levels];
            let v = &state.v[col * n_levels..(col + 1) * n_levels];
            let u_b = (tau(y) / (RHO0 * cd)).sqrt();
            let step = tau(y) / (RHO0 * nu) * depth / n_levels as f64;
            (u_b_min, u_b_max) = (u_b_min.min(u_b), u_b_max.max(u_b));
            bottom_err = max_or_nan([bottom_err, (u[0] - u_b).abs() / u_b]);
            for pair in u.windows(2) {
                shear_err = max_or_nan([shear_err, (pair[1] - pair[0] - step).abs() / step]);
            }
            v_max = max_or_nan(v.iter().map(|v| v.abs()).chain([v_max]));
        }
        assert!(
            u_b_max > 1.5 * u_b_min,
            "the columns' balances should differ"
        );
        let eta_range = max_or_nan(state.eta.data.iter().map(|e| e.abs()));
        // Measured 1.1e-13 and 1.9e-13 (1.3e-10 and 2.4e-10 at 4e5 s, still
        // spinning up)
        assert!(
            bottom_err < 1e-10,
            "bottom-layer velocity off the column's C_d u_b² = τ/ρ₀ by {bottom_err:.3e}"
        );
        assert!(
            shear_err < 1e-10,
            "layer shear off the column's τ/(ρ₀ν) by {shear_err:.3e}"
        );
        assert!(v_max < 1e-12, "cross-wind flow {v_max:.3e} m/s");
        assert!(eta_range < 1e-12, "the surface tilted by {eta_range:.3e} m");
    }

    /// Gate: the surface stress field is evaluated at the times the mode
    /// splitter needs. A uniform `τ = τ₀ sin ωt` over a flat, periodic ocean
    /// accelerates the depth-integrated transport to
    /// `Dū = τ₀(1 − cos ωt)/(ρ₀ω)`; `G` takes it at `tⁿ` and extrapolates to
    /// the step average, which converges at second order (the AB3 starting
    /// steps). Evaluated at the end of the step instead, it would be first
    /// order.
    #[test]
    fn a_time_varying_surface_stress_reaches_the_depth_mean_at_second_order() {
        let (depth, tau0, n_levels) = (10.0, 0.1, 3);
        let period = 86_400.0;
        let omega = 2.0 * std::f64::consts::PI / period;
        let t_end = 0.4 * period;
        let exact = tau0 * (1.0 - (omega * t_end).cos()) / (RHO0 * omega);

        let mut errors = Vec::new();
        for steps in [20, 40, 80] {
            let (physics, mut state) = flat_periodic_3d(depth, n_levels, no_stress(), 0.01);
            let stress = AnalyticSurfaceStress::new(&physics.mesh, &physics.ops, move |_, _, t| {
                [tau0 * (omega * t).sin(), 0.0]
            });
            let physics = physics.with_surface_stress(stress);
            let dt = t_end / steps as f64;
            let mut integrator = ModeSplitIntegrator::new();
            for n in 0..steps {
                integrator.step(&mut state, &physics, dt, n as f64 * dt);
            }
            let err =
                max_or_nan((0..state.eta.data.len()).map(|idx| {
                    ((depth + state.eta.data[idx]) * state.ubar.data[idx] - exact).abs()
                }));
            errors.push(err / exact);
        }
        // Measured 4.1e-3, 1.1e-3, 2.7e-4 of the exact transport (rates 1.94,
        // 1.98); with the stress taken 864 s late in G (a step of the 40-step
        // run) the error stalls at 1.4e-2 to 1.8e-2
        for pair in errors.windows(2) {
            let rate = (pair[0] / pair[1]).log2();
            assert!(rate > 1.8, "transport errors {errors:?}: rate {rate:.2}");
        }
        assert!(errors[2] < 1e-3, "transport errors {errors:?}");
    }

    /// Newtonian cooling of each column's surface toward `t_star` (W m⁻² K⁻¹
    /// times the difference), a shortwave ramping up as `q_sw·t/t_ramp`, and
    /// a constant E − P.
    struct NewtonianFluxes {
        lambda: f64,
        t_star: f64,
        q_sw: f64,
        t_ramp: f64,
        e_minus_p: f64,
    }

    impl SurfaceFluxes3D for NewtonianFluxes {
        fn surface_fluxes_into(
            &self,
            t: f64,
            surface: SeaSurface<'_>,
            fluxes: SurfaceFluxFields<'_>,
            _elements: crate::solver::Blocks<'_>,
        ) {
            for (q, &sst) in fluxes.nonsolar.iter_mut().zip(surface.temperature) {
                *q = -self.lambda * (sst - self.t_star);
            }
            fluxes.shortwave.fill(self.q_sw * t / self.t_ramp);
            fluxes.freshwater.fill(self.e_minus_p);
        }
    }

    /// Gate: the per-column surface fluxes ([`Hydrostatic3D::with_surface_fluxes`])
    /// over a stratified, still ocean without mixing, where each layer's
    /// temperature follows a closed recursion. The non-solar flux is the
    /// Newtonian cooling of the column's own surface layer at the start of
    /// the step (forward Euler on the top layer, which alone feels it); the
    /// shortwave, ramping linearly in time, is taken at the middle of the
    /// step, so every layer gains exactly `∫Q dt` times the light it absorbs
    /// (`I(d_top) − I(d_bot)`, the bottom layer all that reaches it); E − P
    /// raises the surface salinity by `Δt S F/(ρ_fw Δz)` per step. Before,
    /// the 3D model had one domain-wide heat flux and no shortwave or salt
    /// flux.
    #[test]
    fn surface_fluxes_heat_each_column_from_its_own_surface() {
        let (depth, n_levels, dt, steps) = (20.0, 10, 600.0, 36);
        let t_end = dt * steps as f64;
        let fluxes = NewtonianFluxes {
            lambda: 40.0,
            t_star: 18.0,
            q_sw: 600.0,
            t_ramp: t_end,
            e_minus_p: 5e-5,
        };
        let water = JerlovWater::III;
        let (mut physics, mut state) = flat_periodic_3d(depth, n_levels, no_stress(), 0.0);
        // Density without temperature or salinity: no pressure gradient
        // between the columns, so the ocean stays still
        physics.eos.alpha = 0.0;
        physics.eos.beta = 0.0;
        let physics = physics
            .with_surface_fluxes(NewtonianFluxes { ..fluxes })
            .with_shortwave_absorption(water);
        // 0.3 °C per layer, warmest at the surface; the columns differ by up
        // to 1 °C so that each reads its own surface
        let n_columns = state.eta.data.len();
        let base = |col: usize| 10.0 + (col % 7) as f64 / 6.0;
        for col in 0..n_columns {
            for l in 0..n_levels {
                state.temp[col * n_levels + l] = base(col) + 0.3 * l as f64;
            }
        }
        let s0 = state.salt[0];
        let mut integrator = ModeSplitIntegrator::new();
        for n in 0..steps {
            integrator.step(&mut state, &physics, dt, n as f64 * dt);
        }

        let dz = depth / n_levels as f64;
        let capacity = RHO0 * SEAWATER_HEAT_CAPACITY * dz;
        // The shortwave's time integral, and the light each layer absorbs
        let energy = fluxes.q_sw * t_end / 2.0;
        let light = |l: usize| {
            let top = water.transmitted(depth - (l + 1) as f64 * dz);
            let bottom = if l == 0 {
                0.0
            } else {
                water.transmitted(depth - l as f64 * dz)
            };
            top - bottom
        };
        let (mut t_err, mut s_err) = (0.0_f64, 0.0_f64);
        for col in 0..n_columns {
            let column = &state.temp[col * n_levels..(col + 1) * n_levels];
            for (l, &t) in column.iter().enumerate().take(n_levels - 1) {
                let expected = base(col) + 0.3 * l as f64 + energy * light(l) / capacity;
                t_err = max_or_nan([t_err, (t - expected).abs()]);
            }
            let top = n_levels - 1;
            let mut expected = base(col) + 0.3 * top as f64;
            for n in 0..steps {
                let q_sw = fluxes.q_sw * (n as f64 + 0.5) * dt / t_end;
                let q_ns = -fluxes.lambda * (expected - fluxes.t_star);
                expected += dt * (q_ns + q_sw * light(top)) / capacity;
            }
            t_err = max_or_nan([t_err, (column[top] - expected).abs()]);

            let salt = &state.salt[col * n_levels..(col + 1) * n_levels];
            let rate = 1.0 + dt * fluxes.e_minus_p / (FRESH_WATER_DENSITY * dz);
            let expected = s0 * rate.powi(steps);
            s_err = max_or_nan([s_err, (salt[top] - expected).abs()]);
            s_err = max_or_nan(salt[..top].iter().map(|s| (s - s0).abs()).chain([s_err]));
        }
        // The top layer's cooling and warming, for scale
        let warmed = state.temp[n_levels - 1] - (base(0) + 0.3 * (n_levels - 1) as f64);
        assert!(
            warmed.abs() > 0.1,
            "the surface changed by {warmed} °C only"
        );
        assert!(
            t_err < 1e-12,
            "temperature off its recursion by {t_err:.3e} °C"
        );
        assert!(s_err < 1e-12, "salinity off its recursion by {s_err:.3e}");
        let flow = max_or_nan(state.u.iter().chain(&state.v).map(|u| u.abs()));
        assert!(flow < 1e-12, "the still ocean moved: {flow:.3e} m/s");
    }

    /// TODO P4.4 gate: without vertical shear the 3D bottom drag is the 2D
    /// quadratic friction `C_d|ū|ū/h`. A uniform flow over a flat, periodic
    /// ocean on one σ-level decays as `u₀/(1 + C_d u₀ t/D)`; the mode split
    /// (rate frozen over each step) converges to it at first order in Δt.
    #[test]
    fn unsheared_bottom_drag_decays_like_the_2d_quadratic_friction() {
        let (depth, cd, u0, t_end) = (10.0, 2.5e-3, 1.0, 8000.0);
        let exact = u0 / (1.0 + cd * u0 * t_end / depth);

        let mut errors = Vec::new();
        for dt in [400.0, 200.0, 100.0] {
            let (physics, mut state) = flat_periodic_3d(depth, 1, no_stress(), 0.0);
            let physics = physics.with_bottom_drag(BottomDrag3D::quadratic(cd));
            state.u.fill(u0);
            state.ubar.data.fill(u0);
            let mut integrator = ModeSplitIntegrator::new();
            let steps = (t_end / dt).round() as usize;
            for n in 0..steps {
                integrator.step(&mut state, &physics, dt, n as f64 * dt);
            }
            let err = max_or_nan(state.ubar.data.iter().map(|u| (u - exact).abs()));
            let spread = max_or_nan(state.u.iter().map(|u| (u - state.ubar.data[0]).abs()));
            assert!(
                spread < 1e-14,
                "dt {dt}: the uniform flow lost uniformity by {spread:.3e}"
            );
            errors.push(err);
        }

        // The 2D model with the same C_d (Chézy), implicit friction
        let (physics, _) = flat_periodic_3d(depth, 1, no_stress(), 0.0);
        let swe = PhysicsBuilder::swe_2d(
            physics.mesh.clone(),
            physics.ops.clone(),
            physics.geom.clone(),
            ShallowWater2D::new(G),
            Reflective2D::default(),
        )
        .with_bathymetry(physics.bathymetry.clone())
        .with_implicit_friction(crate::source::ChezyFriction2D::new(cd))
        .build();
        let mut q = SWESolution2D::new(physics.mesh.n_elements, physics.ops.n_nodes);
        q.data[SWE_VAR_H].fill(depth);
        q.data[SWE_VAR_HU].fill(depth * u0);
        let result = Simulation::new(swe, SSPRK3)
            .with_cfl(0.5)
            .run(&mut q, 0.0, t_end);
        assert!(result.success, "2D reference failed: {:?}", result.error);
        let err_2d = max_or_nan(
            q.data[SWE_VAR_HU]
                .iter()
                .map(|hu| (hu / depth - exact).abs()),
        );

        // Measured 4.8e-3, 2.4e-3, 1.2e-3 at Δt = 400, 200, 100 s (rates
        // 1.01, 1.01); the 2D model at CFL 0.5: 2.1e-3
        assert!(err_2d < 1e-2 * exact, "2D reference off by {err_2d:.3e}");
        for pair in errors.windows(2) {
            let rate = (pair[0] / pair[1]).log2();
            assert!(
                (0.9..1.3).contains(&rate),
                "convergence rate {rate:.2} (errors {errors:?})"
            );
        }
        assert!(errors[2] < 1e-2 * exact, "error {:.3e}", errors[2]);
    }

    /// TODO P4.4 gate: the beach of the P4.5 gates with log-layer drag. Its
    /// thin bottom layers put `C_d` at its upper bound (0.1), so in the
    /// shallows `r·Δt/D` is far beyond an explicit drag's limit (≈ 2); the
    /// implicit drag keeps the run finite, without clips, and takes energy
    /// out of the slosh.
    #[test]
    fn a_beach_wets_and_dries_with_log_layer_drag() {
        let speed = |s: &Solution3D| max_or_nan(s.ubar.data.iter().map(|u| u.abs()));
        let (physics, mut state, _) = beach_3d(0.3);
        let mut free = 0.0_f64;
        run_beach(&physics, &mut state, 200, |s| free = free.max(speed(s)));

        let (physics, mut state, _) = beach_3d(0.3);
        let physics = physics.with_bottom_drag(BottomDrag3D::log_layer(0.005));
        let mut dragged = 0.0_f64;
        run_beach(&physics, &mut state, 200, |s| {
            dragged = dragged.max(speed(s))
        });
        assert_eq!(physics.swe_physics.negative_depth_clips(), 0);
        // Measured 1.29 m/s free, 0.65 m/s with drag (3.15 and 0.72 with
        // `ShoreScheme::State`)
        assert!(dragged < 0.6 * free, "drag {dragged} vs free {free}");
    }

    /// A cage over the whole of `physics`' periodic 40 km square, net depth
    /// `net_depth` (m) and `½C_d a = c` (1/m): every node at φ = 1.
    fn domain_wide_cage(physics: &Physics, net_depth: f64, c: f64) -> CageDrag2D {
        let footprint = Footprint::Polygon(vec![
            [-1.0, -1.0],
            [40e3 + 1.0, -1.0],
            [40e3 + 1.0, 40e3 + 1.0],
            [-1.0, 40e3 + 1.0],
        ]);
        let cage = NetCage::new(footprint, net_depth, 2.0 * c);
        CageDrag2D::new(&physics.mesh, &physics.ops, &[cage])
    }

    /// TODO F.1 gate (3D form): without vertical shear the 3D cage drag is
    /// the 2D cage drag `½C_d a |ū| ū min(d, D)/D`. A net deeper than the
    /// column reaches every layer at the same rate, so a uniform flow over a
    /// flat, periodic ocean stays uniform and decays as `u₀/(1 + c u₀ t)`,
    /// `c = ½C_d a`; with the rates frozen over each step the mode split
    /// converges to it at first order in Δt.
    #[test]
    fn unsheared_cage_drag_decays_like_the_2d_cage_drag() {
        let (depth, c, u0, t_end) = (10.0, 1e-3, 1.0, 2000.0);
        let exact = u0 / (1.0 + c * u0 * t_end);

        let mut errors = Vec::new();
        for dt in [100.0, 50.0, 25.0] {
            let (physics, mut state) = flat_periodic_3d(depth, 3, no_stress(), 0.01);
            let cages = domain_wide_cage(&physics, 1.5 * depth, c);
            let physics = physics.with_cage_drag(cages);
            state.u.fill(u0);
            state.ubar.data.fill(u0);
            let mut integrator = ModeSplitIntegrator::new();
            let steps = (t_end / dt).round() as usize;
            for n in 0..steps {
                integrator.step(&mut state, &physics, dt, n as f64 * dt);
            }
            let err = max_or_nan(state.ubar.data.iter().map(|u| (u - exact).abs()));
            let spread = max_or_nan(state.u.iter().map(|u| (u - state.ubar.data[0]).abs()));
            assert!(
                spread < 1e-14,
                "dt {dt}: the uniform flow lost uniformity by {spread:.3e}"
            );
            errors.push(err);
        }
        // Measured 4.8e-3, 2.4e-3, 1.2e-3 at Δt = 100, 50, 25 s (rates 1.01,
        // 1.01), uniform to 2e-16
        for pair in errors.windows(2) {
            let rate = (pair[0] / pair[1]).log2();
            assert!(
                (0.9..1.3).contains(&rate),
                "convergence rate {rate:.2} (errors {errors:?})"
            );
        }
        assert!(errors[2] < 1e-2 * exact, "error {:.3e}", errors[2]);
    }

    /// The layer rates of local, overlapping cages and a net's band (its
    /// drag across the net too): every node's column mean `Σ_l Δσ_l λ_l` in
    /// a uniform flow is the 2D cage drag's damping rate at that node
    /// (independent code, `CageDrag2D::damping_rate`), and nodes away from
    /// the cages get none.
    #[test]
    fn local_cages_give_each_column_the_2d_damping_rate() {
        let (depth, n_levels, speed) = (10.0, 5, 0.3);
        let (physics, mut state) = flat_periodic_3d(depth, n_levels, no_stress(), 0.0);
        let cages = CageDrag2D::new(
            &physics.mesh,
            &physics.ops,
            &[
                NetCage::circular([15e3, 15e3], 6e3, NetBuild::stiff(4.0, 0.25)),
                NetCage::circular(
                    [20e3, 18e3],
                    5e3,
                    NetBuild {
                        cone: 2.0,
                        sinker: 5.0,
                        ..NetBuild::stiff(7.0, 0.35)
                    },
                ),
                NetCage::circular_wall([12e3, 21e3], 5e3, NetBuild::stiff(6.0, 0.25), 2e3),
            ],
        );
        assert!(cages.nodes().iter().any(|e| e.normal != [0.0; 2]));
        // The second net is lifted off the lowest layers it reaches at rest
        let reach = |e: &CageNode| net_reach(e.give, speed * speed);
        assert!(cages.nodes().iter().any(|e| reach(e) < 0.8));
        let reference = cages.clone();
        let physics = physics.with_cage_drag(cages);
        let (ux, uy) = (0.6 * speed, -0.8 * speed);
        state.u.fill(ux);
        state.v.fill(uy);
        state.ubar.data.fill(ux);
        state.vbar.data.fill(uy);

        let mut rate = vec![f64::NAN; state.u.len()];
        assert!(crate::time::ModeSplitPhysics::layer_drag_into(
            &physics, &state, 0.0, &mut rate
        ));
        let d_sigma = physics.sigma.d_sigma();
        let (mut caged, mut worst) = (0, 0.0_f64);
        for (node, rates) in rate.chunks_exact(n_levels).enumerate() {
            let column: f64 = rates.iter().zip(d_sigma).map(|(r, ds)| r * ds).sum();
            let entries: Vec<_> = reference
                .nodes()
                .iter()
                .filter(|e| e.node == node)
                .copied()
                .collect();
            let expect = CageDrag2D::damping_rate(&entries, depth, [ux, uy], speed);
            if !entries.is_empty() {
                caged += 1;
            }
            worst = max_or_nan([worst, (column - expect).abs()]);
        }
        let largest = reference
            .nodes()
            .iter()
            .map(|e| e.coefficient + e.tangential + e.normal[0].hypot(e.normal[1]))
            .fold(0.0, f64::max)
            * speed;
        assert!(
            caged > 0 && caged < state.eta.data.len(),
            "{caged} caged nodes"
        );
        assert!(
            worst <= 1e-14 * largest,
            "column rate off the 2D damping rate by {worst:.3e} (largest {largest:.3e})"
        );
    }

    /// TODO F.1 gate (3D form): the net slows only the layers it reaches.
    /// Inviscid uniform flow under a net down to 6.25 m of a 10 m column on
    /// four layers: the top two layers lie inside it, the second from the
    /// bed half, the bed layer not at all. Each layer decays on its own,
    /// `u_l = u₀/(1 + c χ_l u₀ t)` with `χ_l = (0, ½, 1, 1)`, and the bed
    /// layer keeps `u₀`. The depth mean gets there only if the pass (`−Λ̄ū`)
    /// and `G` (`−D Σ Δσ_l λ_l (u_l − ū)`) together apply the drag of the
    /// layers, not of the mean.
    #[test]
    fn cage_drag_slows_only_the_layers_inside_the_net() {
        let (depth, c, u0, t_end, n_levels) = (10.0, 1e-3, 1.0, 2000.0, 4);
        let fraction = [0.0, 0.5, 1.0, 1.0];
        let exact: Vec<f64> = fraction
            .iter()
            .map(|chi| u0 / (1.0 + c * chi * u0 * t_end))
            .collect();

        let mut errors = Vec::new();
        for dt in [100.0, 50.0, 25.0] {
            let (physics, mut state) = flat_periodic_3d(depth, n_levels, no_stress(), 0.0);
            let cages = domain_wide_cage(&physics, 6.25, c);
            let physics = physics.with_cage_drag(cages);
            state.u.fill(u0);
            state.ubar.data.fill(u0);
            let mut integrator = ModeSplitIntegrator::new();
            let steps = (t_end / dt).round() as usize;
            for n in 0..steps {
                integrator.step(&mut state, &physics, dt, n as f64 * dt);
            }
            let err = max_or_nan(
                state
                    .u
                    .chunks_exact(n_levels)
                    .flat_map(|column| column.iter().zip(&exact).map(|(u, e)| (u - e).abs())),
            );
            let mean_err = max_or_nan(
                state
                    .ubar
                    .data
                    .iter()
                    .zip(state.u.chunks_exact(n_levels))
                    .map(|(ubar, column)| {
                        (ubar - column.iter().sum::<f64>() / n_levels as f64).abs()
                    }),
            );
            assert!(
                mean_err < 1e-14,
                "dt {dt}: ū is not the mean of the layers ({mean_err:.3e})"
            );
            errors.push(err);
        }
        // Measured 3.3e-2, 1.6e-2, 8.2e-3 (rates 1.01, 1.01), most of it in
        // the bed layer, which the splitting error reaches through the reset
        // of the depth mean. Without G's shear part the error stalls at
        // 7.4e-2 (the layers inside the net decay too slowly, the bed layer
        // loses 7 %).
        for pair in errors.windows(2) {
            let rate = (pair[0] / pair[1]).log2();
            assert!(
                (0.9..1.3).contains(&rate),
                "convergence rate {rate:.2} (errors {errors:?})"
            );
        }
        assert!(errors[2] < 1e-2, "errors {errors:?}");
    }

    /// TODO F.1 gate (3D form): a strong drag at long steps. The pass and
    /// the vertical solve take the drag implicitly, but `G`'s shear part is
    /// explicit, so at `λΔt ≫ 1` it overshoots: up to `c u₀ Δt = 5` the flow
    /// decays without reversing, at 10–30 it reverses by < 1 % of `u₀` (the
    /// flow the drag has stopped), and it never grows.
    #[test]
    fn a_strong_cage_drag_is_stable_at_long_steps() {
        let (depth, c, u0, n_levels) = (10.0, 1e-2, 1.0, 4);
        for dt in [100.0, 500.0, 1000.0, 3000.0] {
            let (physics, mut state) = flat_periodic_3d(depth, n_levels, no_stress(), 0.01);
            let cages = domain_wide_cage(&physics, 6.25, c);
            let physics = physics.with_cage_drag(cages);
            state.u.fill(u0);
            state.ubar.data.fill(u0);
            let mut integrator = ModeSplitIntegrator::new();
            let (mut lowest, mut highest) = (f64::INFINITY, f64::NEG_INFINITY);
            for n in 0..20 {
                integrator.step(&mut state, &physics, dt, n as f64 * dt);
                for &u in &state.u {
                    lowest = lowest.min(u);
                    highest = highest.max(u);
                }
            }
            // Measured [0.067, 0.72], [0.015, 0.12], [−0.0059, −0.0030],
            // [−0.0083, −0.0020] over steps 1–20 at Δt = 100, 500, 1000, 3000 s
            assert!(
                highest.is_finite() && highest < u0,
                "dt {dt}: the flow grew to {highest}"
            );
            let floor = if c * u0 * dt <= 5.0 { 0.0 } else { -1e-2 * u0 };
            assert!(lowest >= floor, "dt {dt}: the flow reversed to {lowest}");
        }
    }

    /// TODO F.1 gate (3D form): wind against net cages over a flat, periodic,
    /// non-rotating ocean without bottom drag. The net reaches the top half
    /// of the column; below it nothing removes momentum, so in the steady
    /// state no stress crosses the net bottom, the water below moves with the
    /// net bottom's speed, and the nets take the whole wind stress,
    /// `Σ_l H_l λ_l u_l = τ/ρ₀`.
    #[test]
    fn wind_against_cages_reaches_the_column_balance() {
        let (depth, tau, c, nu, n_levels) = (10.0, 0.1, 1e-3, 0.01, 10);
        let forcing = Forcing {
            surface_stress: [tau, 0.0],
            ..no_stress()
        };
        let (physics, mut state) = flat_periodic_3d(depth, n_levels, forcing, nu);
        let cages = domain_wide_cage(&physics, 0.5 * depth, c);
        let physics = physics.with_cage_drag(cages);
        let mut sim = Simulation3D::new(physics, ModeSplitIntegrator::new())
            .with_cfl(10.0)
            .with_dt_max(600.0);
        let result = sim.run(&mut state, 0.0, 4e5);
        assert!(result.success, "cage run failed: {:?}", result.error);

        let dz = depth / n_levels as f64;
        let (mut balance_err, mut below_spread, mut v_max) = (0.0_f64, 0.0_f64, 0.0_f64);
        for col in 0..state.eta.data.len() {
            let u = &state.u[col * n_levels..(col + 1) * n_levels];
            let v = &state.v[col * n_levels..(col + 1) * n_levels];
            let drag: f64 = u[n_levels / 2..].iter().map(|u| dz * c * u.abs() * u).sum();
            balance_err = max_or_nan([balance_err, (drag - tau / RHO0).abs() / (tau / RHO0)]);
            let below = &u[..n_levels / 2];
            below_spread = max_or_nan(
                below
                    .iter()
                    .map(|x| (x - below[0]).abs())
                    .chain([below_spread]),
            );
            v_max = max_or_nan(v.iter().map(|v| v.abs()).chain([v_max]));
        }
        // Measured 8.7e-14 and 7.8e-16. With the pass's −Λ̄ū alone (no shear
        // part in G) the balance is 2.7 % off and the water below the net is
        // still sheared (2.5e-4 m/s).
        assert!(
            balance_err < 1e-10,
            "the nets' drag is off τ/ρ₀ by {balance_err:.3e}"
        );
        assert!(
            below_spread < 1e-12,
            "the water below the net is sheared by {below_spread:.3e} m/s"
        );
        assert!(v_max < 1e-12, "cross-wind flow {v_max:.3e} m/s");
    }

    /// Uniform far field `(η = 0, ū = 0, v̄)` for a characteristic OBC.
    #[derive(Clone, Copy, Debug)]
    struct UniformFarField(f64);

    impl crate::boundary::ExternalStateProvider for UniformFarField {
        fn external_state(&self, _ctx: &crate::boundary::BCContext2D) -> ExternalState {
            ExternalState::new(0.0, 0.0, self.0)
        }
    }

    type OpenPhysics = Hydrostatic3D<LinearEOS, ConstantMixing, CharacteristicOBC<UniformFarField>>;

    /// TODO P4.2 gate: open boundaries pass a sheared flow through. A
    /// channel, periodic in x and open at y = 0 and y = 40 km, carries the
    /// steady wind-against-drag flow of
    /// `wind_against_bottom_drag_reaches_the_quadratic_balance` (along y,
    /// linear shear, `C_d v_b² = τ/ρ₀`), with a characteristic OBC whose far
    /// field is that flow's depth mean. The flow must stay exactly as it is:
    /// every layer leaves through one open end and enters through the other
    /// with its own velocity. Treating the open faces as walls for the 3D
    /// kernels (the behaviour before) gives the layers a depth-uniform share
    /// of the boundary flux and reflects their momentum there.
    #[test]
    fn a_sheared_flow_passes_through_open_boundaries() {
        let (depth, tau, cd, nu, n_levels) = (10.0, 0.1, 2.5e-3, 0.01, 10);
        let v_b = (tau / (RHO0 * cd)).sqrt();
        let step = tau / (RHO0 * nu) * depth / n_levels as f64;
        let profile: Vec<f64> = (0..n_levels).map(|l| v_b + l as f64 * step).collect();
        let v_mean = profile.iter().sum::<f64>() / n_levels as f64;

        let run = |walls: &[BoundaryTag]| -> (f64, f64) {
            let mut mesh = Mesh2D::channel_periodic_x(0.0, 40e3, 0.0, 40e3, 4, 4);
            for edge in &mut mesh.edges {
                if edge.right.is_none() {
                    edge.boundary_tag = Some(BoundaryTag::Open);
                }
            }
            let mesh = Arc::new(mesh);
            let ops = Arc::new(DGOperators2D::new(1));
            let geom = Arc::new(GeometricFactors2D::compute(&mesh, &ops));
            let bathymetry = Arc::new(Bathymetry2D::constant(mesh.n_elements, ops.n_nodes, -depth));
            let swe = PhysicsBuilder::swe_2d(
                mesh.clone(),
                ops.clone(),
                geom.clone(),
                ShallowWater2D::new(G),
                CharacteristicOBC::new(UniformFarField(v_mean)),
            )
            .with_bathymetry(bathymetry.clone())
            .build();
            let physics: OpenPhysics = Hydrostatic3D::new(
                mesh.clone(),
                ops.clone(),
                geom,
                Arc::new(SigmaGrid::new(n_levels, UniformStretching)),
                bathymetry,
                Arc::new(CoriolisSource2D::f_plane(0.0)),
                LinearEOS::default(),
                ConstantMixing::new(nu, nu),
                swe,
                Forcing {
                    surface_stress: [0.0, tau],
                    ..no_stress()
                },
                G,
                RHO0,
            )
            .with_bottom_drag(BottomDrag3D::quadratic(cd))
            .with_wall_tags(walls.iter().copied());

            let mut state = Solution3D::new(mesh.n_elements, ops.n_nodes, n_levels);
            let eos = LinearEOS::default();
            state.temp.fill(eos.t0);
            state.salt.fill(eos.s0);
            for column in state.v.chunks_exact_mut(n_levels) {
                column.copy_from_slice(&profile);
            }
            state.vbar.data.fill(v_mean);
            physics.update_density(&mut state);

            let mut sim = Simulation3D::new(physics, ModeSplitIntegrator::new())
                .with_cfl(10.0)
                .with_dt_max(600.0);
            let result = sim.run(&mut state, 0.0, 86400.0);
            assert!(
                result.success,
                "open-channel run failed: {:?}",
                result.error
            );
            let velocity_err = max_or_nan(
                state
                    .v
                    .chunks_exact(n_levels)
                    .flat_map(|col| col.iter().zip(&profile).map(|(v, p)| (v - p).abs()))
                    .chain(state.u.iter().map(|u| u.abs())),
            );
            let eta = max_or_nan(state.eta.data.iter().map(|e| e.abs()));
            (velocity_err / v_mean, eta)
        };

        let (err, eta) = run(&[BoundaryTag::Wall]);
        let (closed_err, _) = run(&[BoundaryTag::Wall, BoundaryTag::Open]);
        // Measured 5.7e-14 of v̄ and 3.6e-15 m; with the open faces as walls
        // the flow is 2.6e-4 of v̄ off after a day (1.9e-2 with the old
        // velocity-form advection, which also mirrored the velocity there)
        assert!(err < 1e-10, "the flow changed by {err:.3e} of v̄ in a day");
        assert!(eta < 1e-10, "η moved by {eta:.3e} m");
        assert!(
            closed_err > 1e-4,
            "test regime: walls changed it by only {closed_err:.3e}"
        );
    }

    /// A characteristic OBC on faces tagged [`BoundaryTag::Open`], walls
    /// elsewhere.
    #[derive(Clone, Debug)]
    struct OpenOrWall<P>(CharacteristicOBC<P>);

    impl<P: crate::boundary::ExternalStateProvider> SWEBoundaryCondition2D for OpenOrWall<P> {
        fn ghost_state(&self, ctx: &BCContext2D) -> SWEState2D {
            match ctx.boundary_tag {
                Some(BoundaryTag::Open) => self.0.ghost_state(ctx),
                _ => Reflective2D::default().ghost_state(ctx),
            }
        }

        fn boundary_state(&self, ctx: &BCContext2D) -> BoundaryState {
            match ctx.boundary_tag {
                Some(BoundaryTag::Open) => self.0.boundary_state(ctx),
                _ => Reflective2D::default().boundary_state(ctx),
            }
        }

        fn name(&self) -> &'static str {
            "open_or_wall"
        }

        fn is_wall(&self, tag: Option<BoundaryTag>) -> Option<bool> {
            Some(tag != Some(BoundaryTag::Open))
        }
    }

    /// TODO P4.2 gate: a tide enters the 3D model through an open boundary as
    /// it enters the 2D model. A 30 km channel shoaling from 20 to 10 m, open
    /// at its west end to an M2 tide (characteristic OBC, 3 h ramp), walls
    /// elsewhere, run for a day: without stresses or density differences the
    /// flow has no shear, and the mode-split η must follow the 2D model's.
    #[test]
    fn a_tide_enters_through_an_open_boundary_as_in_the_2d_model() {
        let (length, amplitude) = (30e3, 0.5);
        let mesh = Arc::new(Mesh2D::uniform_rectangle_with_sides(
            0.0,
            length,
            0.0,
            3e3,
            10,
            1,
            [
                BoundaryTag::Wall,
                BoundaryTag::Wall,
                BoundaryTag::Wall,
                BoundaryTag::Open,
            ],
        ));
        let ops = Arc::new(DGOperators2D::new(2));
        let geom = Arc::new(GeometricFactors2D::compute(&mesh, &ops));
        let bathymetry = Arc::new(Bathymetry2D::from_function(&mesh, &ops, &geom, |x, _| {
            -20.0 + 10.0 * x / length
        }));
        let swe = || {
            let tide = OpenOrWall(CharacteristicOBC::new(
                HarmonicTide::m2(amplitude, 0.0).with_ramp_up(3.0 * 3600.0),
            ));
            PhysicsBuilder::swe_2d(
                mesh.clone(),
                ops.clone(),
                geom.clone(),
                ShallowWater2D::new(G),
                tide,
            )
            .with_bathymetry(bathymetry.clone())
            .with_formulation(SWEFormulation2D::EntropyStable)
            .build()
        };
        let t_end = 86400.0;

        let mut q = SWESolution2D::new(mesh.n_elements, ops.n_nodes);
        for (h, b) in q.data[SWE_VAR_H].iter_mut().zip(&bathymetry.data) {
            *h = -b;
        }
        let result = Simulation::new(swe(), SSPRK3)
            .with_cfl(0.5)
            .run(&mut q, 0.0, t_end);
        assert!(result.success, "2D reference failed: {:?}", result.error);

        let physics = Hydrostatic3D::new(
            mesh.clone(),
            ops.clone(),
            geom.clone(),
            Arc::new(SigmaGrid::new(4, UniformStretching)),
            bathymetry.clone(),
            Arc::new(CoriolisSource2D::f_plane(0.0)),
            LinearEOS::default(),
            ConstantMixing::new(1e-3, 1e-3),
            swe(),
            no_stress(),
            G,
            RHO0,
        );
        let mut state = Solution3D::new(mesh.n_elements, ops.n_nodes, 4);
        let eos = LinearEOS::default();
        state.temp.fill(eos.t0);
        state.salt.fill(eos.s0);
        physics.update_density(&mut state);
        let mut sim = Simulation3D::new(physics, ModeSplitIntegrator::new())
            .with_cfl(10.0)
            .with_dt_max(300.0);
        let result = sim.run(&mut state, 0.0, t_end);
        assert!(result.success, "mode-split run failed: {:?}", result.error);

        let max_diff = max_or_nan(
            q.data[SWE_VAR_H]
                .iter()
                .zip(&bathymetry.data)
                .zip(&state.eta.data)
                .map(|((h, b), eta)| (h + b - eta).abs()),
        );
        let max_eta = max_or_nan(state.eta.data.iter().map(|e| e.abs()));
        assert!(
            max_eta > 0.3 * amplitude,
            "test regime: no tide in the channel"
        );
        // Measured 3.9e-6 m (|η| up to 0.38 m)
        assert!(
            max_diff < 1e-4 * amplitude,
            "η differs from the 2D model by {max_diff:.3e} m"
        );
    }

    /// A parent exchange flow for the 3D nesting: out at the surface, in at
    /// the bed (`u = −0.2 (σ + ½)` m/s, no depth mean), temperature
    /// `T₀ + ΔT (σ + ½)`.
    struct ExchangeParent {
        delta_t: f64,
    }

    impl crate::boundary::ParentColumns3D for ExchangeParent {
        fn supplies(&self) -> crate::boundary::Supplied {
            crate::boundary::Supplied {
                velocity: true,
                tracers: true,
            }
        }

        fn column(
            &self,
            _ctx: &crate::boundary::ColumnContext3D,
            sigma: &SigmaGrid,
            out: crate::boundary::ParentColumn<'_>,
        ) -> bool {
            let eos = LinearEOS::default();
            for (l, &s) in sigma.sigma_rho().iter().enumerate() {
                out.u[l] = -0.2 * (s + 0.5);
                out.v[l] = 0.0;
                out.temp[l] = eos.t0 + self.delta_t * (s + 0.5);
                out.salt[l] = eos.s0;
            }
            true
        }
    }

    fn exchange(delta_t: f64) -> Option<Arc<dyn crate::boundary::ParentColumns3D>> {
        Some(Arc::new(ExchangeParent { delta_t }))
    }

    type NestedPhysics =
        Hydrostatic3D<LinearEOS, ConstantMixing, OpenOrWall<crate::boundary::StillWater>>;

    /// An 8 km × 1 km channel, 10 m deep, open at its west end to still
    /// water, with five levels, nested (or not) in the parent `parent` gives
    /// for its mesh and operators, over a 2 km band with 1 h time scales,
    /// run for 12 h from rest at `T₀`. Returns the physics, the state and the
    /// x of every node.
    fn run_nested_channel(
        parent: impl FnOnce(
            &Mesh2D,
            &DGOperators2D,
        ) -> Option<Arc<dyn crate::boundary::ParentColumns3D>>,
    ) -> (NestedPhysics, Solution3D, Vec<f64>) {
        use crate::boundary::{Nesting3D, NestingBand3D, StillWater};
        let mesh = Arc::new(Mesh2D::uniform_rectangle_with_sides(
            0.0,
            8e3,
            0.0,
            1e3,
            8,
            1,
            [
                BoundaryTag::Wall,
                BoundaryTag::Wall,
                BoundaryTag::Wall,
                BoundaryTag::Open,
            ],
        ));
        let ops = Arc::new(DGOperators2D::new(2));
        let geom = Arc::new(GeometricFactors2D::compute(&mesh, &ops));
        let bathymetry = Arc::new(Bathymetry2D::constant(mesh.n_elements, ops.n_nodes, -10.0));
        let n_levels = 5;
        let swe = PhysicsBuilder::swe_2d(
            mesh.clone(),
            ops.clone(),
            geom.clone(),
            ShallowWater2D::new(G),
            OpenOrWall(CharacteristicOBC::new(StillWater::default())),
        )
        .with_bathymetry(bathymetry.clone())
        .build();
        let mut physics = Hydrostatic3D::new(
            mesh.clone(),
            ops.clone(),
            geom,
            Arc::new(SigmaGrid::new(n_levels, UniformStretching)),
            bathymetry,
            Arc::new(CoriolisSource2D::f_plane(0.0)),
            LinearEOS::default(),
            ConstantMixing::new(1e-4, 1e-5),
            swe,
            no_stress(),
            G,
            RHO0,
        );
        if let Some(parent) = parent(&mesh, &ops) {
            let band = NestingBand3D {
                width: 2e3,
                velocity_timescale: Some(3600.0),
                tracer_timescale: Some(3600.0),
                ..NestingBand3D::default()
            };
            let nesting =
                Nesting3D::new(parent, &mesh, &ops, n_levels, &[BoundaryTag::Open], &band)
                    .expect("an open boundary to nest");
            physics = physics.with_nesting(nesting);
        }
        let eos = LinearEOS::default();
        let mut state = Solution3D::new(mesh.n_elements, ops.n_nodes, n_levels);
        state.temp.fill(eos.t0);
        state.salt.fill(eos.s0);
        let x: Vec<f64> = (0..mesh.n_elements * ops.n_nodes)
            .map(|flat| {
                let (k, i) = (flat / ops.n_nodes, flat % ops.n_nodes);
                mesh.reference_to_physical(ElementIndex::new(k), ops.nodes_r[i], ops.nodes_s[i])[0]
            })
            .collect();
        let dt = 120.0;
        let mut integrator = ModeSplitIntegrator::new();
        for n in 0..360 {
            physics.update_density(&mut state);
            integrator.step(&mut state, &physics, dt, n as f64 * dt);
            physics.post_process(&mut state);
            assert!(
                max_or_nan(state.u.iter().chain(&state.temp).copied()).is_finite(),
                "step {n}: the run blew up"
            );
        }
        assert_eq!(physics.swe_physics.negative_depth_clips(), 0);
        (physics, state, x)
    }

    /// TODO P4.2 gate: 3D nesting with the parent's own water keeps uniform
    /// tracers uniform. The parent's exchange flow shears the boundary
    /// fluxes and relaxes the band's shear; its tracer is the interior's, so
    /// neither the inflow nor the relaxation may change it.
    #[test]
    fn nesting_in_the_same_water_keeps_tracers_uniform() {
        let (_, state, _) = run_nested_channel(|_, _| exchange(0.0));
        let eos = LinearEOS::default();
        let drift = max_or_nan(state.temp.iter().map(|t| (t - eos.t0).abs()));
        let shear = max_or_nan(
            state
                .u
                .chunks_exact(state.n_levels)
                .zip(&state.ubar.data)
                .flat_map(|(column, ubar)| column.iter().map(move |u| (u - ubar).abs())),
        );
        // Measured 3.8e-12 °C under a 0.10 m/s exchange shear
        assert!(
            shear > 1e-2,
            "test regime: no exchange flow ({shear:.2e} m/s)"
        );
        assert!(drift < 1e-10, "uniform temperature drifted by {drift:.3e}");
    }

    /// TODO P4.2 gate: the band takes on the parent's stratification and
    /// shear. An exchange flow of warm surface water out and cold bottom
    /// water in (ΔT = 4 °C) is nested at the west end of a channel at rest;
    /// after 12 h (12 relaxation times) the boundary columns hold the
    /// parent's profiles. Without nesting nothing happens.
    #[test]
    fn nesting_imposes_the_parent_profiles_at_the_boundary() {
        let delta_t = 4.0;
        let (physics, state, x) = run_nested_channel(|_, _| exchange(delta_t));
        let sigma = physics.sigma.clone();
        let eos = LinearEOS::default();
        let nl = state.n_levels;
        let (mut t_err, mut u_err) = (0.0_f64, 0.0_f64);
        for (flat, &x) in x.iter().enumerate() {
            let column = flat * nl..(flat + 1) * nl;
            let ubar = state.ubar.data[flat];
            for (l, &s) in sigma.sigma_rho().iter().enumerate() {
                let t = state.temp[column.start + l];
                if x == 0.0 {
                    t_err = t_err.max((t - (eos.t0 + delta_t * (s + 0.5))).abs() / delta_t);
                    let shear = state.u[column.start + l] - ubar;
                    u_err = u_err.max((shear + 0.2 * (s + 0.5)).abs() / 0.08);
                }
            }
        }
        // Measured 2.3e-2 of ΔT and 5.2e-2 of the shear amplitude: the
        // gravity current the stratification drives pulls against the
        // relaxation
        assert!(
            t_err < 0.05,
            "boundary temperature off the parent's by {t_err:.3} of ΔT"
        );
        assert!(
            u_err < 0.1,
            "boundary shear off the parent's by {u_err:.3} of its amplitude"
        );

        let (_, still, _) = run_nested_channel(|_, _| None);
        let moved = max_or_nan(
            still
                .temp
                .iter()
                .map(|t| (t - eos.t0).abs())
                .chain(still.u.iter().map(|u| u.abs())),
        );
        // Measured 5.7e-12: round-off
        assert!(
            moved < 1e-10,
            "without nesting the channel moved: {moved:.3e}"
        );
    }

    /// TODO P4.2 gate: a parent read from gridded profiles nests like the
    /// analytic one. The exchange flow of
    /// `nesting_imposes_the_parent_profiles_at_the_boundary`, written as an
    /// [`crate::io::OceanModelReader`] on z-levels every 2 m around the
    /// channel and sampled by [`crate::boundary::OceanModelColumns`]
    /// (horizontal stencils, time, depths of the child layers), drives the
    /// same run. The profiles are linear in depth, so the z-levels hold them
    /// exactly; what differs is that the reader's profile follows depth
    /// below the surface and the analytic one σ, by a relative `η/D`.
    #[test]
    fn a_parent_read_on_z_levels_nests_like_the_analytic_profiles() {
        use crate::boundary::{OceanColumnsOptions, OceanModelColumns};
        use crate::io::{
            CoordinateProjection, FieldSeries, GeoGrid, LocalProjection, OceanModelReader,
            ProfileLevels, ProfileSeries,
        };
        use crate::time::ModelClock;
        let delta_t = 4.0;
        let t0 = 1_706_594_400.0;
        let eos = LinearEOS::default();
        let reader_parent = |mesh: &Mesh2D, ops: &DGOperators2D| {
            let projection = LocalProjection::new(63.5, 8.5);
            let (lat0, lon0) = projection.xy_to_geo(-2000.0, -2000.0);
            let (lat1, lon1) = projection.xy_to_geo(10_000.0, 3000.0);
            let axis = |a: f64, b: f64| (0..7).map(|i| a + (b - a) * i as f64 / 6.0).collect();
            let grid = GeoGrid::regular(axis(lon0, lon1), axis(lat0, lat1)).unwrap();
            let m = grid.len();
            let levels: Vec<f64> = (0..7).map(|i| 2.0 * i as f64).collect();
            let profiles = |f: &dyn Fn(f64) -> f64| {
                let data = (0..2 * m)
                    .flat_map(|_| levels.iter().map(|&d| f(d) as f32))
                    .collect();
                ProfileSeries::new(m, ProfileLevels::Depth(levels.clone()), data)
            };
            let reader = OceanModelReader::new(grid, vec![t0, t0 + 13.0 * 3600.0])
                .unwrap()
                .with_ssh(FieldSeries::new(m, vec![0.0; 2 * m]))
                .with_profiles(
                    Some((profiles(&|d| -0.2 * (0.5 - d / 10.0)), profiles(&|_| 0.0))),
                    Some(profiles(&|d| eos.t0 + delta_t * (0.5 - d / 10.0))),
                    Some(profiles(&|_| eos.s0)),
                );
            let parent: Arc<dyn crate::boundary::ParentColumns3D> =
                Arc::new(OceanModelColumns::new(
                    Arc::new(reader),
                    mesh,
                    ops,
                    projection,
                    ModelClock::new(t0),
                    OceanColumnsOptions::default(),
                ));
            Some(parent)
        };
        let (_, read, _) = run_nested_channel(reader_parent);
        let (_, analytic, _) = run_nested_channel(|_, _| exchange(delta_t));
        let t_diff = max_or_nan(
            read.temp
                .iter()
                .zip(&analytic.temp)
                .map(|(a, b)| (a - b).abs() / delta_t),
        );
        let u_diff = max_or_nan(
            read.u
                .iter()
                .zip(&analytic.u)
                .map(|(a, b)| (a - b).abs() / 0.08),
        );
        // Measured 1.9e-5 of ΔT and 3.7e-5 of the shear, with |η| up to
        // 6.5e-4 m: the relative η/D
        assert!(t_diff < 2e-4, "T differs by {t_diff:.3e} of ΔT");
        assert!(
            u_diff < 2e-4,
            "u differs by {u_diff:.3e} of the shear amplitude"
        );
    }

    /// A mode-1 internal-wave pulse in the middle of a 20 km channel, 20 m
    /// deep, linearly stratified (N = 0.05 s⁻¹, `c₁ = NH/π` ≈ 0.32 m/s), 1 km
    /// wide and 0.8 m high, with the ends `ends`: walls, or open to still
    /// water through a characteristic OBC, relaxed over `sponge` (if any) to
    /// the stratification at rest ([`crate::boundary::ReferenceColumns`]).
    /// P1 on 500 m, six levels, no tracer diffusion. Returns the largest
    /// temperature anomaly `|T − T_bg(z)|` (°C) over the middle four levels
    /// after every hour.
    fn internal_wave_pulse(
        ends: BoundaryTag,
        hours: usize,
        sponge: Option<crate::boundary::NestingBand3D>,
    ) -> Vec<f64> {
        use crate::boundary::{Nesting3D, ReferenceColumns, StillWater};
        let (length, depth, width, height) = (20e3, 20.0, 1e3, 0.8);
        let mesh = Arc::new(Mesh2D::uniform_rectangle_with_sides(
            0.0,
            length,
            0.0,
            1e3,
            40,
            1,
            [BoundaryTag::Wall, ends, BoundaryTag::Wall, ends],
        ));
        let ops = Arc::new(DGOperators2D::new(1));
        let geom = Arc::new(GeometricFactors2D::compute(&mesh, &ops));
        let bathymetry = Arc::new(Bathymetry2D::constant(mesh.n_elements, ops.n_nodes, -depth));
        let sigma = SigmaGrid::new(6, UniformStretching);
        let swe = PhysicsBuilder::swe_2d(
            mesh.clone(),
            ops.clone(),
            geom.clone(),
            ShallowWater2D::new(G),
            OpenOrWall(CharacteristicOBC::new(StillWater::default())),
        )
        .with_bathymetry(bathymetry.clone())
        .build();
        let mut physics = Hydrostatic3D::new(
            mesh.clone(),
            ops.clone(),
            geom,
            Arc::new(sigma.clone()),
            bathymetry.clone(),
            Arc::new(CoriolisSource2D::f_plane(0.0)),
            LinearEOS::default(),
            ConstantMixing::new(1e-4, 0.0),
            swe,
            no_stress(),
            G,
            RHO0,
        );
        let eos = LinearEOS::default();
        // N² = gα dT/dz
        let gradient = 0.05_f64.powi(2) / (G * eos.alpha);
        let background = |z: f64| eos.t0 + gradient * (z + 0.5 * depth);
        let (nn, nl) = (ops.n_nodes, sigma.n_levels());
        let mut state = Solution3D::new(mesh.n_elements, nn, nl);
        state.salt.fill(eos.s0);
        for column in state.temp.chunks_exact_mut(nl) {
            for (t, &s) in column.iter_mut().zip(sigma.sigma_rho()) {
                *t = background(s * depth);
            }
        }
        if let Some(band) = sponge {
            let rest = Arc::new(ReferenceColumns::from_state(&state));
            let nesting = Nesting3D::new(rest, &mesh, &ops, nl, &[ends], &band)
                .expect("open ends to relax at");
            physics = physics.with_nesting(nesting);
        }
        for idx in 0..mesh.n_elements * nn {
            let (k, i) = (idx / nn, idx % nn);
            let [x, _] =
                mesh.reference_to_physical(ElementIndex::new(k), ops.nodes_r[i], ops.nodes_s[i]);
            let pulse = height * (-((x - 0.5 * length) / width).powi(2)).exp();
            for (l, &s) in sigma.sigma_rho().iter().enumerate() {
                let displacement = pulse * (std::f64::consts::PI * s).sin().abs();
                state.temp[idx * nl + l] = background(s * depth - displacement);
            }
        }
        physics.update_density(&mut state);
        let sigma_rho = sigma.sigma_rho();
        let anomaly = |s: &Solution3D| {
            max_or_nan((0..s.eta.data.len()).flat_map(|idx| {
                let (eta, d) = (s.eta.data[idx], s.eta.data[idx] - bathymetry.data[idx]);
                (1..5).map(move |l| {
                    let z = eta + sigma_rho[l] * d;
                    (s.temp[idx * nl + l] - background(z)).abs()
                })
            }))
        };
        let dt = 240.0;
        let steps_per_hour = (3600.0 / dt) as usize;
        let mut integrator = ModeSplitIntegrator::new();
        let mut history = vec![anomaly(&state)];
        for n in 0..hours * steps_per_hour {
            physics.update_density(&mut state);
            integrator.step(&mut state, &physics, dt, n as f64 * dt);
            physics.post_process(&mut state);
            if (n + 1) % steps_per_hour == 0 {
                history.push(anomaly(&state));
            }
        }
        history
    }

    /// TODO P4.2 gate: an internal wave leaves through a relaxed open
    /// boundary. A mode-1 pulse splits into two, each half the initial
    /// amplitude, which reach the open ends after ≈ 9 h. A 4 km band relaxing
    /// to the stratification at rest (30 min on the boundary) lets them out:
    /// what remains in the channel at 16 h is 4.5 % of the outgoing pulse.
    /// With walls the pulses come back.
    ///
    /// With first-order upwind vertical advection (before P4.5's Akima) 36 %
    /// remained, but most of it was not reflection: the scheme's mixing left
    /// an anomaly of 0.2 °C along the pulses' path in the middle of the
    /// channel from hour 4 on, before anything could return from the ends
    /// (0.02 °C with Akima).
    ///
    /// Without the band the open faces extrapolate, and that is unstable for
    /// stratified flow: a pulse like this (P2, 50 m, N = 0.02 s⁻¹) drove an
    /// exchange flow at the boundary that displaced its isopycnals without
    /// bound (the anomaly grew from 0.24 to 6 °C and |u| to 0.26 m/s within
    /// 8 h). Boundary values of the state at rest without a band are stable
    /// but reflect the pulse completely.
    #[test]
    fn an_internal_wave_leaves_through_a_relaxed_open_boundary() {
        use crate::boundary::NestingBand3D;
        let band = NestingBand3D {
            width: 4e3,
            velocity_timescale: Some(1800.0),
            tracer_timescale: Some(1800.0),
            ..NestingBand3D::default()
        };
        let open = internal_wave_pulse(BoundaryTag::Open, 16, Some(band));
        let (initial, split, outgoing, reflected) = (open[0], open[1], open[6], open[16]);
        assert!(
            (split / initial - 0.5).abs() < 0.05,
            "test regime: the pulse should split into halves ({split:.4} of {initial:.4})"
        );
        // Measured 4.5 %. 2 km bands: 4.9 % (30 min), 12 % (1 h); 4 km at
        // 1 h 4.4 %, at 2 h 14 %; 6 km at 1 h 2.5 %; 1 km at 30 min 18 %
        let reflection = reflected / outgoing;
        assert!(
            reflection < 0.08,
            "{:.1} % of the pulse reflected at the relaxed open ends",
            100.0 * reflection
        );
        // The P1 channel damps the 1 km pulse: 0.86 of it is back at 16 h
        let walls = internal_wave_pulse(BoundaryTag::Wall, 16, None);
        assert!(
            walls[16] / walls[6] > 0.7,
            "test regime: walls should reflect the pulse ({:.4} of {:.4})",
            walls[16],
            walls[6]
        );
    }

    /// Mode-1 internal seiche in a closed basin `L` = 5 km long, `H` = 20 m
    /// deep, linearly stratified with N = 0.05 s⁻¹: isopycnals displaced by
    /// `a cos(πx/L) sin(π(z + H)/H)` (a = 0.5 m) at rest. P2 on 500 m,
    /// `levels` uniform levels, 480 s steps (65 per period), `f = 0`, no
    /// mixing.
    ///
    /// The hydrostatic mode-1 speed under a free surface solves
    /// `tan(NH/c₁) = N c₁/g` (`w'' + (N/c)² w = 0`, `w(−H) = 0`,
    /// `w' = (g/c²) w` at the surface): `c₁` = 0.318 m/s, 0.05 % below the
    /// rigid lid's `NH/π`, and the period `T = 2L/c₁` = 8.7 h.
    ///
    /// Runs 1.1 T and returns the measured period over `T` and the amplitude
    /// lost in that period, from the displacement's projection on the
    /// vertical mode at the wall column `x = 0`: the period from its zero
    /// crossings at T/4 and 3T/4, the loss from its crest at T.
    fn internal_seiche(levels: usize, scheme: crate::solver::rhs::VerticalAdvection) -> (f64, f64) {
        internal_seiche_on(SigmaGrid::new(levels, UniformStretching), scheme)
    }

    /// [`internal_seiche`] on the levels `sigma`.
    fn internal_seiche_on(
        sigma: SigmaGrid,
        scheme: crate::solver::rhs::VerticalAdvection,
    ) -> (f64, f64) {
        let (length, depth, amplitude, n_buoyancy) = (5e3, 20.0, 0.5, 0.05);
        let mut c1 = n_buoyancy * depth / std::f64::consts::PI;
        for _ in 0..20 {
            c1 = n_buoyancy * depth / (std::f64::consts::PI + (n_buoyancy * c1 / G).atan());
        }
        let period = 2.0 * length / c1;
        let mesh = Arc::new(Mesh2D::uniform_rectangle(0.0, length, 0.0, 500.0, 10, 1));
        let ops = Arc::new(DGOperators2D::new(2));
        let geom = Arc::new(GeometricFactors2D::compute(&mesh, &ops));
        let bathymetry = Arc::new(Bathymetry2D::constant(mesh.n_elements, ops.n_nodes, -depth));
        let swe = PhysicsBuilder::swe_2d(
            mesh.clone(),
            ops.clone(),
            geom.clone(),
            ShallowWater2D::new(G),
            Reflective2D::default(),
        )
        .with_bathymetry(bathymetry.clone())
        .build();
        let physics = Hydrostatic3D::new(
            mesh.clone(),
            ops.clone(),
            geom,
            Arc::new(sigma.clone()),
            bathymetry,
            Arc::new(CoriolisSource2D::f_plane(0.0)),
            LinearEOS::default(),
            ConstantMixing::new(0.0, 0.0),
            swe,
            no_stress(),
            G,
            RHO0,
        )
        .with_vertical_advection(scheme);
        let eos = LinearEOS::default();
        // N² = gα dT/dz
        let gradient = n_buoyancy.powi(2) / (G * eos.alpha);
        let background = |z: f64| eos.t0 + gradient * (z + 0.5 * depth);
        let physics = probed_routes!(physics, |z| (background(z), eos.s0));
        let (nn, nl) = (ops.n_nodes, sigma.n_levels());
        let sigma_rho = sigma.sigma_rho();
        let shape: Vec<f64> = sigma_rho
            .iter()
            .map(|s| (std::f64::consts::PI * (s + 1.0)).sin())
            .collect();
        let mut state = Solution3D::new(mesh.n_elements, nn, nl);
        state.salt.fill(eos.s0);
        for idx in 0..mesh.n_elements * nn {
            let (k, i) = (idx / nn, idx % nn);
            let [x, _] =
                mesh.reference_to_physical(ElementIndex::new(k), ops.nodes_r[i], ops.nodes_s[i]);
            let crest = amplitude * (std::f64::consts::PI * x / length).cos();
            for (l, &s) in sigma_rho.iter().enumerate() {
                state.temp[idx * nl + l] = background(s * depth - crest * shape[l]);
            }
        }
        // Node 0 of element 0 is the corner (0, 0)
        let d_sigma = sigma.d_sigma();
        let norm: f64 = shape.iter().zip(d_sigma).map(|(m, ds)| m * m * ds).sum();
        let mode = |s: &Solution3D| {
            let (eta, d) = (s.eta.data[0], s.eta.data[0] + depth);
            (0..nl)
                .map(|l| {
                    let anomaly = s.temp[l] - background(eta + sigma_rho[l] * d);
                    -anomaly / gradient * shape[l] * d_sigma[l]
                })
                .sum::<f64>()
                / norm
        };
        let dt = 480.0;
        let mut integrator = ModeSplitIntegrator::new();
        let mut history = vec![(0.0, mode(&state))];
        for n in 0..(1.1 * period / dt).round() as usize {
            physics.update_density(&mut state);
            integrator.step(&mut state, &physics, dt, n as f64 * dt);
            physics.post_process(&mut state);
            history.push(((n + 1) as f64 * dt, mode(&state)));
        }
        let crossings: Vec<f64> = history
            .windows(2)
            .filter(|w| (w[0].1 >= 0.0) != (w[1].1 >= 0.0))
            .map(|w| w[0].0 + (w[1].0 - w[0].0) * w[0].1 / (w[0].1 - w[1].1))
            .collect();
        assert_eq!(
            crossings.len(),
            2,
            "test regime: zero crossings {crossings:?}"
        );
        // The crest, from the parabola through the highest sample after the
        // trough and its neighbours
        let highest = (history.len() / 2..history.len() - 1)
            .max_by(|&a, &b| history[a].1.total_cmp(&history[b].1))
            .expect("samples");
        let [y0, y1, y2] = [highest - 1, highest, highest + 1].map(|n| history[n].1);
        let crest = y1 - (y2 - y0).powi(2) / (8.0 * (y2 - 2.0 * y1 + y0));
        let measured = 2.0 * (crossings[1] - crossings[0]);
        (measured / period, 1.0 - crest / history[0].1)
    }

    /// TODO P4.6 gate: the mode-1 internal-wave speed. The internal seiche
    /// ([`internal_seiche`]) oscillates at the free-surface hydrostatic
    /// period `2L/c₁`: +0.04 % on 20 levels, +0.37 % on 10 (−0.04 % on 40,
    /// −0.06 % on 80). The differences fall 3.9× and 4.4× per halving of the
    /// spacing, second order, down to a floor that is the wave's own
    /// nonlinearity (a/H = 0.025): on 80 levels −0.056 % at a = 0.5 m,
    /// −0.011 % at 0.25 m, +0.004 % at 0.05 m. Smaller steps add a small
    /// splitting error at any amplitude (−0.04 % at 60 s steps, 524 per
    /// period), and 20 elements instead of 10 change it by < 0.01 %. The
    /// seiche loses 0.13 % of its amplitude per period.
    ///
    /// The free surface matters at stronger stratification: at N = 0.1 and
    /// 0.2 s⁻¹ the rigid lid's `NH/π` is 0.21 % and 0.83 % too fast, and the
    /// model's period converges to 0.19 % and 0.7–0.8 % above `2πL/(NH)`.
    /// P1 on the same mesh is 0.5 % slow and loses 1.3 % per period.
    #[test]
    fn a_mode_1_internal_seiche_has_the_internal_wave_speed() {
        use crate::solver::rhs::VerticalAdvection::Akima;
        let (fine, loss) = internal_seiche(20, Akima);
        println!(
            "the internal seiche on 20 levels: its period {:+.4} % off 2L/c₁, {:.4} % of its \
             amplitude lost per period",
            100.0 * (fine - 1.0),
            100.0 * loss
        );
        assert!(
            (fine - 1.0).abs() < 1.5e-3,
            "the internal seiche's period is {:+.3} % off 2L/c₁",
            100.0 * (fine - 1.0)
        );
        assert!(
            (0.0..5e-3).contains(&loss),
            "the internal seiche loses {:.3} % of its amplitude per period",
            100.0 * loss
        );
        let (coarse, _) = internal_seiche(10, Akima);
        println!(
            "the internal seiche on 10 levels: its period {:+.4} % off",
            100.0 * (coarse - 1.0)
        );
        assert!(
            coarse - 1.0 > 3.0 * (fine - 1.0).abs(),
            "period error {:+.3} % on 10 levels, {:+.3} % on 20: not second order",
            100.0 * (coarse - 1.0),
            100.0 * (fine - 1.0)
        );
    }

    /// TODO P4.5 gate: the Akima vertical advection neither slows nor damps
    /// internal waves as first-order upwind does. On 10 levels the internal
    /// seiche is 1.06 % slow with upwind (0.40 % on 20 levels, 0.15 % on 40:
    /// about first order in the spacing) and loses 1.2 % of its amplitude
    /// per period; with Akima 0.37 % and 0.14 %.
    #[test]
    fn akima_vertical_advection_keeps_internal_waves() {
        use crate::solver::rhs::VerticalAdvection::{Akima, Upwind};
        let (akima, akima_loss) = internal_seiche(10, Akima);
        let (upwind, upwind_loss) = internal_seiche(10, Upwind);
        assert!(
            upwind - 1.0 > 2.0 * (akima - 1.0).abs(),
            "period error: upwind {:+.3} %, Akima {:+.3} %",
            100.0 * (upwind - 1.0),
            100.0 * (akima - 1.0)
        );
        assert!(
            upwind_loss > 5.0 * akima_loss.abs(),
            "amplitude loss per period: upwind {:.3} %, Akima {:.3} %",
            100.0 * upwind_loss,
            100.0 * akima_loss
        );
    }

    /// TODO P4.5 gate: the reference potential energy measures mixing
    /// exactly. A stratified basin at rest with only a constant vertical
    /// diffusivity κ has no motion and stays sorted, so RPE = PE, and with
    /// no flux through the bed or the surface the implicit diffusion step
    /// changes it by
    ///
    /// ```text
    /// ΔRPE = g κ A Δt (ρ_bed − ρ_surface)ⁿ⁺¹,
    /// ```
    ///
    /// the conversion of internal energy into potential energy of
    /// Winters et al. (1995) for the discrete column: the layer fluxes
    /// `κ(ρ_{l+1} − ρ_l)/(z_{l+1} − z_l)` times the heights they cross sum
    /// to the end layers' difference. Holds to 4.2e-11 of each step's change
    /// over 30 steps.
    #[test]
    fn vertical_diffusion_raises_the_reference_potential_energy_at_its_exact_rate() {
        use crate::solver::PotentialEnergy3D;
        let (length, width, depth, levels) = (2e3, 1e3, 20.0, 10);
        let (kappa, dt) = (1e-2, 60.0);
        let mesh = Arc::new(Mesh2D::uniform_rectangle(0.0, length, 0.0, width, 2, 1));
        let ops = Arc::new(DGOperators2D::new(1));
        let geom = Arc::new(GeometricFactors2D::compute(&mesh, &ops));
        let bathymetry = Arc::new(Bathymetry2D::constant(mesh.n_elements, ops.n_nodes, -depth));
        let sigma = SigmaGrid::new(levels, UniformStretching);
        let swe = PhysicsBuilder::swe_2d(
            mesh.clone(),
            ops.clone(),
            geom.clone(),
            ShallowWater2D::new(G),
            Reflective2D::default(),
        )
        .with_bathymetry(bathymetry.clone())
        .build();
        let physics = Hydrostatic3D::new(
            mesh.clone(),
            ops.clone(),
            geom.clone(),
            Arc::new(sigma.clone()),
            bathymetry.clone(),
            Arc::new(CoriolisSource2D::f_plane(0.0)),
            LinearEOS::default(),
            ConstantMixing::new(0.0, kappa),
            swe,
            no_stress(),
            G,
            RHO0,
        );
        let eos = LinearEOS::default();
        let mut state = Solution3D::new(mesh.n_elements, ops.n_nodes, levels);
        state.salt.fill(eos.s0);
        // Warm at the surface: a tanh thermocline, so the profile diffuses
        for column in state.temp.chunks_mut(levels) {
            for (l, t) in column.iter_mut().enumerate() {
                let z = depth * (sigma.sigma_rho()[l] + 0.5);
                *t = eos.t0 + 3.0 * (z / 3.0).tanh();
            }
        }
        physics.update_density(&mut state);
        let mut energy = PotentialEnergy3D::new(&ops, &geom, &bathymetry, G, RHO0);
        let mut before = energy.compute(&state, &sigma);
        let mut integrator = ModeSplitIntegrator::new();
        let mut worst: f64 = 0.0;
        for n in 0..30 {
            integrator.step(&mut state, &physics, dt, n as f64 * dt);
            physics.update_density(&mut state);
            let after = energy.compute(&state, &sigma);
            let (bed, surface) = (state.rho[0], state.rho[levels - 1]);
            let expected = G * kappa * length * width * dt * (bed - surface);
            let change = after.reference - before.reference;
            worst = worst.max((change - expected).abs() / expected);
            assert!(
                after.available().abs() < 1e-9 * expected,
                "the column at rest left its sorted state: APE {:.3e} J",
                after.available()
            );
            before = after;
        }
        assert!(
            worst < 1e-9,
            "the reference potential energy changed by {worst:.3e} of the diffusion's rate"
        );
    }

    /// What [`lock_exchange`] measures.
    struct LockExchange {
        /// The Froude numbers `U/√(g′H)` of the dense and the light front
        /// over the window (after the collapse of the lock).
        froude: [f64; 2],
        /// How far T left its initial range over the run (°C).
        t_excess: f64,
        /// The spurious mixing: the growth of the reference potential energy
        /// per area over the window (W/m²; there is no diffusivity of T).
        mixing: f64,
        /// The largest horizontal viscosity of each element at the end
        /// (m²/s).
        largest_viscosity: Vec<f64>,
    }

    /// The lock exchange (Ilıcak et al. 2012, scaled): an 8 km channel,
    /// 20 m deep, 5 °C colder left of the middle, at rest (`g′ = gαΔT` =
    /// 8.3e-3 m/s², `√(g′H)` = 0.41 m/s), with the horizontal Kuzmin tracer
    /// limiter, vertical viscosity 1e-4 m²/s and `f = 0`. At `order` on `n_x`
    /// elements along the channel and `levels` levels, with bottom `drag`,
    /// horizontal `viscosity` of the shear, the tracers' `vertical_advection` and steps
    /// of `dt` (s), measured over the times `window` (s; see
    /// [`LockExchange`]).
    ///
    /// The fronts are where the bed (surface) layer's dense (light) water
    /// ends: the middle plus its length there, from its fraction integrated
    /// along the channel.
    fn lock_exchange(
        order: usize,
        n_x: usize,
        levels: usize,
        drag: Option<BottomDrag3D>,
        viscosity: crate::solver::rhs::HorizontalViscosity3D,
        vertical_advection: crate::solver::rhs::VerticalAdvection,
        dt: f64,
        window: [f64; 2],
    ) -> LockExchange {
        use crate::solver::rhs::{ViscosityScratch3D, largest_horizontal_viscosity_3d};

        let (length, width, depth, delta_t) = (8e3, 500.0, 20.0, 5.0);
        let mesh = Arc::new(Mesh2D::uniform_rectangle(0.0, length, 0.0, width, n_x, 1));
        let ops = Arc::new(DGOperators2D::new(order));
        let geom = Arc::new(GeometricFactors2D::compute(&mesh, &ops));
        let bathymetry = Arc::new(Bathymetry2D::constant(mesh.n_elements, ops.n_nodes, -depth));
        let sigma = SigmaGrid::new(levels, UniformStretching);
        let swe = PhysicsBuilder::swe_2d(
            mesh.clone(),
            ops.clone(),
            geom.clone(),
            ShallowWater2D::new(G),
            Reflective2D::default(),
        )
        .with_bathymetry(bathymetry.clone())
        .build();
        let physics = Hydrostatic3D::new(
            mesh.clone(),
            ops.clone(),
            geom.clone(),
            Arc::new(sigma.clone()),
            bathymetry,
            Arc::new(CoriolisSource2D::f_plane(0.0)),
            LinearEOS::default(),
            ConstantMixing::new(1e-4, 0.0),
            swe,
            no_stress(),
            G,
            RHO0,
        )
        .with_horizontal_viscosity(viscosity.background)
        .with_smagorinsky_viscosity(viscosity.smagorinsky)
        .with_vertical_advection(vertical_advection)
        .with_tracer_limiter(TracerLimiter3DConfig {
            limiter_type: TracerLimiterType3D::HorizontalKuzmin { relaxation: 1.0 },
            ..TracerLimiter3DConfig::default()
        });
        let eos = LinearEOS::default();
        let physics = if let Some(drag) = drag {
            physics.with_bottom_drag(drag)
        } else {
            physics
        };
        let physics = probed_routes!(physics, |_| (eos.t0, eos.s0));
        let speed_scale = (G * eos.alpha * delta_t * depth).sqrt();
        let (nn, nl) = (ops.n_nodes, sigma.n_levels());
        let x_of = |idx: usize| {
            let (k, i) = (idx / nn, idx % nn);
            mesh.reference_to_physical(ElementIndex::new(k), ops.nodes_r[i], ops.nodes_s[i])[0]
        };
        let (cold, warm) = (eos.t0 - 0.5 * delta_t, eos.t0 + 0.5 * delta_t);
        let mut state = Solution3D::new(mesh.n_elements, nn, nl);
        state.salt.fill(eos.s0);
        for idx in 0..mesh.n_elements * nn {
            let t = if x_of(idx) < 0.5 * length { cold } else { warm };
            state.temp[idx * nl..(idx + 1) * nl].fill(t);
        }
        // Element k lies right of the middle if its centre does
        let right = |k: usize| x_of(k * nn) + x_of(k * nn + nn - 1) > length;
        let fronts = |s: &Solution3D| {
            let dense = |t: f64| ((warm - t) / delta_t).clamp(0.0, 1.0);
            let mut bed = DGSolution2D::new(mesh.n_elements, nn);
            let mut surface = DGSolution2D::new(mesh.n_elements, nn);
            for idx in 0..mesh.n_elements * nn {
                if right(idx / nn) {
                    bed.data[idx] = dense(s.temp[idx * nl]);
                } else {
                    surface.data[idx] = 1.0 - dense(s.temp[idx * nl + nl - 1]);
                }
            }
            [
                0.5 * length + bed.integrate(&ops, &geom) / width,
                0.5 * length - surface.integrate(&ops, &geom) / width,
            ]
        };

        let mut energy =
            crate::solver::PotentialEnergy3D::new(&ops, &geom, &physics.bathymetry, G, RHO0);
        let mut integrator = ModeSplitIntegrator::new();
        let (mut positions, mut references) = (Vec::new(), Vec::new());
        let initial_heat = beach_inventory(&physics, &state, &state.temp);
        let mut t_excess = 0.0;
        let [first, last] = window.map(|t| (t / dt).round() as usize);
        for n in 0..last {
            physics.update_density(&mut state);
            integrator.step(&mut state, &physics, dt, n as f64 * dt);
            physics.post_process(&mut state);
            let excess = max_or_nan(
                state
                    .temp
                    .iter()
                    .map(|&t| (t - eos.t0).abs() - 0.5 * delta_t),
            );
            t_excess = max_or_nan([t_excess, excess]);
            if n + 1 == first || n + 1 == last {
                positions.push(fronts(&state));
                physics.update_density(&mut state);
                references.push(energy.compute(&state, &sigma).reference);
            }
        }
        let heat = beach_inventory(&physics, &state, &state.temp);
        let drift = heat / initial_heat - 1.0;
        assert!(drift.abs() < 1e-10, "relative heat drift {drift:.3e}");
        // The largest horizontal viscosity of each element at the end
        let mut largest_viscosity = vec![0.0; mesh.n_elements];
        largest_horizontal_viscosity_3d(
            &mut largest_viscosity,
            &state,
            viscosity,
            &mesh,
            &ops,
            &geom,
            &physics.bathymetry,
            &sigma,
            &physics.boundaries,
            physics.min_column_depth,
            &mut ViscosityScratch3D::new(mesh.n_elements, &ops),
        );
        let span = (last - first) as f64 * dt;
        let froude = [0, 1].map(|f| (positions[1][f] - positions[0][f]).abs() / span / speed_scale);
        let mixing = (references[1] - references[0]) / span / (length * width);
        LockExchange {
            froude,
            t_excess,
            mixing,
            largest_viscosity,
        }
    }

    /// TODO P4.6 gate: the lock exchange ([`lock_exchange`]) at P1 on
    /// 250 m, ten levels, 30 s steps, without horizontal viscosity, fronts
    /// over hours 1–3.
    ///
    /// The dense water runs right along the bed and the light water left
    /// along the surface, at the Froude numbers 0.481 and 0.480 (0.488 with
    /// the conservative momentum advection; 0.483 before the
    /// limiter's bounds were taken at constant height; then 0.475 at 125 m
    /// on 20 levels, 0.473 at 62 m), a little below Benjamin's (1968) ½ for an
    /// energy-conserving current, as dissipative currents in the laboratory
    /// and in hydrostatic models are. At the middle the two layers move at
    /// ±0.20 m/s, Benjamin's ½√(g′H). The interface between them thickens
    /// to ≈ 8 m (where the shear's Richardson number reaches ≈ ¼), so the
    /// exchange transport is only 0.40 of `(H/2)·½√(g′H)`. The limiter keeps
    /// T inside its initial range.
    #[test]
    fn a_lock_exchange_runs_at_the_gravity_current_speed() {
        use crate::solver::rhs::VerticalAdvection::Akima;
        let LockExchange {
            froude: [dense, light],
            t_excess,
            ..
        } = lock_exchange(
            1,
            32,
            10,
            None,
            Default::default(),
            Akima,
            30.0,
            [3600.0, 10800.0],
        );
        println!(
            "the lock exchange: the fronts run at Fr = {dense:.4} (dense) and {light:.4} \
             (light), T left its range by {t_excess:.3e} °C"
        );
        assert!(
            t_excess < 1e-9,
            "T left its initial range by {t_excess:.3e} °C"
        );
        // Measured 0.481 and 0.480
        for (front, froude) in [("dense", dense), ("light", light)] {
            assert!(
                (0.44..0.5).contains(&froude),
                "the {front} front runs at Fr = {froude:.4}"
            );
        }
        assert!(
            (dense - light).abs() < 0.01,
            "the fronts run at Fr = {dense:.4} and {light:.4}"
        );
    }

    /// With drag the cold nose runs above warmer water at the bed. The
    /// rising water took too little heat out of the bed layer, leaving it
    /// 0.47 °C above the warm reservoir. The nose reaches past the three
    /// layers used to extrapolate the bed gradient on twenty levels and
    /// past eight pairs on the finer grids.
    #[test]
    fn a_lock_exchange_with_bottom_drag_stays_in_range() {
        for levels in [10, 20, 48] {
            let result = lock_exchange(
                1,
                32,
                levels,
                Some(BottomDrag3D::log_layer(0.003)),
                Default::default(),
                Default::default(),
                30.0,
                [3600.0, 10800.0],
            );
            assert!(
                result.t_excess < 1e-9,
                "{levels} levels: T left its range by {:.3e} °C",
                result.t_excess
            );
        }
    }

    /// TODO P4.5 gate: the lock exchange ([`lock_exchange`]) at P2 with
    /// horizontal viscosity. On 250 m, ten levels, 40 s
    /// steps, ν = 10 m²/s and TVD vertical advection the fronts run at
    /// Fr = 0.496 (dense) and 0.494 (light) over hours 1–2 (0.500 and 0.495
    /// with the conservative momentum advection; P1 without viscosity 0.481),
    /// and T stays in its range to 5e-12 °C. Before hour 1 the fronts are
    /// still accelerating (0.48 over 0.5–1.5 h). The spurious mixing is
    /// 2.7e-4 W/m², a third of the inviscid run's
    /// ([`spurious_mixing_is_set_by_the_grid_reynolds_number`]).
    ///
    /// With the conservative momentum advection P2 needed it: the
    /// interface's shear instability grows
    /// at the grid scale, fastest in a hydrostatic model (its growth rate
    /// rises with the wavenumber, `≈ kΔU/2`), and its aliasing fed it: NaN
    /// after ≈ 1500 s without viscosity, at 10 and 2 s steps
    /// alike; at ν = 5 the mid-depth interface at an element vertex grew
    /// from 0.3 to 4.6 m/s within 450 s (≈ 6e-3 s⁻¹, as `kΔU/2` at the node
    /// spacing) after an hour. The smallest ν that held shrank with the
    /// spacing: between 5 and 10 m²/s at 500 m, 5 and 7 at 250 m, 2.5 and 5
    /// at 125 m, at most 2.5 at 62 m (fronts 0.491 and 0.490). In grid
    /// Reynolds numbers `ΔU·Δx/ν` (ΔU = 0.4 m/s, Δx = element size / N) the
    /// bound was 7–10 at 250 m and below, 10–20 at 500 m. The split form
    /// needs none ([`a_p2_lock_exchange_runs_without_horizontal_viscosity`]).
    ///
    /// With unlimited Akima vertical advection the same runs pass, but at
    /// 125 m and ν = 10 the bed layers undershoot by 0.23 °C next to the
    /// sharp interface, in their element means. TVD and the default limited
    /// Akima keep it to 4e-12 °C ([`a_sharp_lock_exchange_interface_stays_in_range`]).
    #[test]
    fn a_p2_lock_exchange_runs_with_horizontal_viscosity() {
        use crate::solver::rhs::{HorizontalViscosity3D, VerticalAdvection::Tvd};
        let LockExchange {
            froude: [dense, light],
            t_excess,
            mixing,
            ..
        } = lock_exchange(
            2,
            32,
            10,
            None,
            HorizontalViscosity3D::constant(10.0),
            Tvd,
            40.0,
            [3600.0, 7200.0],
        );
        assert!(
            t_excess < 1e-9,
            "T left its initial range by {t_excess:.3e} °C"
        );
        // Measured 0.496 and 0.494
        for (front, froude) in [("dense", dense), ("light", light)] {
            assert!(
                (0.46..0.52).contains(&froude),
                "the {front} front runs at Fr = {froude:.4}"
            );
        }
        assert!(
            (dense - light).abs() < 0.01,
            "the fronts run at Fr = {dense:.4} and {light:.4}"
        );
        // Measured 2.7e-4 W/m² (no viscosity: 8.4e-4)
        assert!(mixing < 4e-4, "the spurious mixing is {mixing:.3e} W/m²");
    }

    /// TODO P4.5 gate: Smagorinsky's viscosity holds the P2 lock exchange
    /// ([`lock_exchange`]) without a constant one, and only where the flow
    /// needs it. On 250 m, ten levels, 40 s steps, `C_s` = 0.7 and the
    /// default (limited Akima) vertical advection the fronts run at
    /// Fr = 0.501 (dense) and 0.499 (light) over hours 1–2, T stays in its
    /// range to 2e-12 °C, and after 2 h ν reaches 19 m²/s at the fronts' heads
    /// and ≈ 5 m²/s along the interface between them, while the water at
    /// rest beyond the fronts gets ≤ 0.1 m²/s (the median element 0.3 m²/s).
    ///
    /// With the conservative momentum advection (Fr 0.504 and 0.501 here)
    /// `C_s` = 0.5 was the least that held it (0.4: NaN within 2 h; on
    /// 125 m 0.4 sufficed, the strain at the node spacing growing as the
    /// spacing shrinks). In the default split form any `C_s` holds, down to
    /// none: 0.2 gives Fr 0.487 and 0.484, none 0.463
    /// ([`a_p2_lock_exchange_runs_without_horizontal_viscosity`]).
    #[test]
    fn a_p2_lock_exchange_runs_with_smagorinsky_viscosity() {
        use crate::solver::rhs::{HorizontalViscosity3D, VerticalAdvection};
        let LockExchange {
            froude: [dense, light],
            t_excess,
            largest_viscosity,
            ..
        } = lock_exchange(
            2,
            32,
            10,
            None,
            HorizontalViscosity3D::smagorinsky(0.7),
            VerticalAdvection::default(),
            40.0,
            [3600.0, 7200.0],
        );
        assert!(
            t_excess < 1e-9,
            "T left its initial range by {t_excess:.3e} °C"
        );
        // Measured 0.501 and 0.499
        for (front, froude) in [("dense", dense), ("light", light)] {
            assert!(
                (0.46..0.52).contains(&froude),
                "the {front} front runs at Fr = {froude:.4}"
            );
        }
        assert!(
            (dense - light).abs() < 0.01,
            "the fronts run at Fr = {dense:.4} and {light:.4}"
        );
        // Measured 18.7 at the heads, ≤ 0.08 within 2 km of the ends
        let n = largest_viscosity.len();
        let largest = max_or_nan(largest_viscosity.iter().copied());
        let beyond = max_or_nan(
            largest_viscosity[..n / 4]
                .iter()
                .chain(&largest_viscosity[3 * n / 4..])
                .copied(),
        );
        assert!(largest > 10.0, "ν reaches only {largest:.3} m²/s");
        assert!(
            beyond < 0.5,
            "ν reaches {beyond:.3} m²/s in the water beyond the fronts"
        );
    }

    /// TODO P4.5 gate: the vertical advection keeps a sharp interface's
    /// layer means in range. The P2 lock exchange ([`lock_exchange`]) on
    /// 125 m, ten levels, ν = 10 m²/s, 40 s steps, over 3 h: with Akima the
    /// bed layers undershoot by 0.23 °C next to the interface, in their
    /// element means (one layer of an element at 7.27 °C in a 7.5–12.5 °C
    /// range), which the horizontal Kuzmin limiter cannot change: it bounds
    /// the nodes around those means. Akima under a TVD limiter (the default,
    /// `LimitedAkima`) keeps T in range to 5e-12 °C (TVD: the same), with the
    /// fronts at Fr 0.501 and 0.501 (Akima: 0.502 and 0.500).
    ///
    /// Akima's undershoot comes and goes with the interface: with ν = 15 it
    /// is 0.016 °C after 2 h, with ν = 5–10 on 125–250 m ≤ 2e-8 °C at 2 h.
    #[test]
    fn a_sharp_lock_exchange_interface_stays_in_range() {
        use crate::solver::rhs::{HorizontalViscosity3D, VerticalAdvection};
        let LockExchange {
            froude: [dense, light],
            t_excess,
            ..
        } = lock_exchange(
            2,
            64,
            10,
            None,
            HorizontalViscosity3D::constant(10.0),
            VerticalAdvection::default(),
            40.0,
            [3600.0, 10800.0],
        );
        println!(
            "the sharp lock exchange: the fronts run at Fr = {dense:.4} (dense) and \
             {light:.4} (light), T left its range by {t_excess:.3e} °C"
        );
        assert!(
            t_excess < 1e-9,
            "T left its initial range by {t_excess:.3e} °C"
        );
        // Measured 0.501 and 0.501
        for (front, froude) in [("dense", dense), ("light", light)] {
            assert!(
                (0.46..0.52).contains(&froude),
                "the {front} front runs at Fr = {froude:.4}"
            );
        }
    }

    /// TODO P4.5 gate: in split form the momentum advection holds the P2
    /// lock exchange ([`lock_exchange`]) without any horizontal viscosity.
    /// On 250 m, ten levels, 40 s steps and the default vertical advection
    /// the fronts run at Fr = 0.463 and 0.462 over hours 1–2, and T stays in
    /// its range to 2e-12 °C. In the conservative form the same run is NaN
    /// within 2 h: the volume term's aliasing makes kinetic energy
    /// (`split_momentum_advection_only_dissipates_kinetic_energy`) and feeds
    /// the interface's grid-scale shear instability (Gassner, Winters &
    /// Kopriva 2016 for split forms in under-resolved DG flows).
    ///
    /// Held, in split form, over hours 1–3: 125 m (Fr 0.467, 0.434) and
    /// 62 m (0.479, 0.447, 20 s steps), 500 m (0.462, 0.460), P3 on 250 m
    /// (0.447, 0.429, 20 s), 20 levels (0.467, 0.460), 10 s steps (0.459,
    /// 0.454). The fronts
    /// run slower than with viscosity (0.496 at ν = 10): an interface left to
    /// the grid mixes more. Its spurious mixing, the growth of the reference
    /// potential energy (there is no diffusivity of T), is 8.4e-4 W/m² here,
    /// 3.1× that at ν = 10 (2.7e-4,
    /// [`a_p2_lock_exchange_runs_with_horizontal_viscosity`]), and grows
    /// as the mesh is refined ([`spurious_mixing_is_set_by_the_grid_reynolds_number`]),
    /// and on the finer meshes the two fronts drift apart. Viscosity is then
    /// a choice of physics, not a condition of stability.
    #[test]
    fn a_p2_lock_exchange_runs_without_horizontal_viscosity() {
        use crate::solver::rhs::VerticalAdvection;
        let LockExchange {
            froude: [dense, light],
            t_excess,
            mixing,
            ..
        } = lock_exchange(
            2,
            32,
            10,
            None,
            Default::default(),
            VerticalAdvection::default(),
            40.0,
            [3600.0, 7200.0],
        );
        assert!(
            t_excess < 1e-9,
            "T left its initial range by {t_excess:.3e} °C"
        );
        // Measured 0.463 and 0.462
        for (front, froude) in [("dense", dense), ("light", light)] {
            assert!(
                (0.42..0.5).contains(&froude),
                "the {front} front runs at Fr = {froude:.4}"
            );
        }
        assert!(
            (dense - light).abs() < 0.01,
            "the fronts run at Fr = {dense:.4} and {light:.4}"
        );
        // Measured 8.4e-4 W/m²
        assert!(
            (6e-4..1.2e-3).contains(&mixing),
            "the spurious mixing is {mixing:.3e} W/m²"
        );
    }

    /// TODO P4.5 gate: the spurious mixing of the lock exchange
    /// ([`lock_exchange`]) is set by the grid Reynolds number
    /// `Re_Δ = ΔU·Δx/ν` (ΔU = 0.4 m/s, Δx the node spacing), as Ilıcak et al.
    /// (2012) found for z-, σ- and isopycnal models. P2 on 250 m with
    /// ν = 5 m²/s and on 125 m with ν = 2.5 (both `Re_Δ` = 10), ten levels,
    /// 40 s steps: the reference potential energy grows by 3.818e-4 and
    /// 3.812e-4 W/m² over hours 1–2 (0.2 % apart). There is no diffusivity
    /// of T, so all of it is the advection's.
    ///
    /// Measured over hours 1–3 (W/m²; 10 levels unless noted):
    ///
    /// | P2 elements | ν = 0 | `Re_Δ` = 10 | ν = 10 | ν = 10, 20 levels | `C_s` 0.2 | `C_s` 0.5 |
    /// |---|---|---|---|---|---|---|
    /// | 500 m | 1.07e-3 | 5.7e-4 | 5.7e-4 | | 8.9e-4 | 6.1e-4 |
    /// | 250 m | 1.38e-3 | 5.1e-4 | 3.3e-4 | | 7.9e-4 | 4.0e-4 |
    /// | 125 m | 1.68e-3 | 5.1e-4 | 2.3e-4 | 1.45e-4 | 6.6e-4 | 3.2e-4 |
    /// | 62 m | 1.69e-3 | 5.4e-4 | 2.0e-4 | 7.9e-5 | 5.9e-4 | 2.8e-4 |
    ///
    /// (62 m at 20 s steps; with explicit viscosity 40 s is past its
    /// stability limit there.)
    ///
    /// Without viscosity the mixing grows as the mesh is refined, levelling
    /// off at 125–62 m (the interface is left to the grid at any
    /// resolution; 20 levels change nothing, 1.67e-3 at 125 m); at a fixed
    /// `Re_Δ` it stays; at a fixed ν
    /// it converges, towards zero once the levels are refined too (the
    /// 10-level runs level off at 2e-4). On 250 m it falls monotonically with
    /// ν: 9.7e-4, 7.0e-4, 5.1e-4, 3.3e-4, 2.2e-4 at ν = 1, 2.5, 5, 10, 20.
    /// Smagorinsky's ν follows the strain, so its mixing falls with the
    /// spacing at a fixed `C_s`; at 0.5 it is within 1.2–1.4× of ν = 10. P1
    /// without viscosity mixes 6.0e-4 (its own dissipation).
    #[test]
    fn spurious_mixing_is_set_by_the_grid_reynolds_number() {
        use crate::solver::rhs::{HorizontalViscosity3D, VerticalAdvection};
        let [coarse, fine] = [(32, 5.0), (64, 2.5)].map(|(n_x, nu)| {
            lock_exchange(
                2,
                n_x,
                10,
                None,
                HorizontalViscosity3D::constant(nu),
                VerticalAdvection::default(),
                40.0,
                [3600.0, 7200.0],
            )
            .mixing
        });
        assert!(
            (fine / coarse - 1.0).abs() < 0.05,
            "at Re_Δ = 10 the spurious mixing is {coarse:.4e} W/m² on 250 m and {fine:.4e} on 125 m"
        );
        // Measured 3.82e-4: less than half the inviscid run's (8.4e-4)
        assert!(
            coarse < 4.5e-4,
            "the spurious mixing at Re_Δ = 10 is {coarse:.4e} W/m²"
        );
    }

    /// TODO P4.5 gate: the horizontal viscosity of the 3D shear in the mode
    /// split. A shear `u = p(σ)·cos(ky)` along a doubly periodic box (P3,
    /// flat, no vertical mixing, no rotation, uniform T/S) is divergence-free
    /// in every layer, so nothing but the viscosity acts on it: it decays as
    /// `e^(−νk²t)` with its profile, and the depth mean stays at rest (the
    /// column sum of the viscosity is zero, so `G` is).
    #[test]
    fn a_shear_mode_decays_at_the_viscous_rate_and_leaves_the_depth_mean() {
        let (length, depth, nu, levels) = (10e3, 20.0, 50.0, 6);
        let mesh = Arc::new(Mesh2D::uniform_periodic(0.0, length, 0.0, length, 2, 8));
        let ops = Arc::new(DGOperators2D::new(3));
        let geom = Arc::new(GeometricFactors2D::compute(&mesh, &ops));
        let bathymetry = Arc::new(Bathymetry2D::constant(mesh.n_elements, ops.n_nodes, -depth));
        let sigma = SigmaGrid::new(levels, UniformStretching);
        let swe = PhysicsBuilder::swe_2d(
            mesh.clone(),
            ops.clone(),
            geom.clone(),
            ShallowWater2D::new(G),
            Reflective2D::default(),
        )
        .with_bathymetry(bathymetry.clone())
        .build();
        let physics = Hydrostatic3D::new(
            mesh.clone(),
            ops.clone(),
            geom,
            Arc::new(sigma.clone()),
            bathymetry,
            Arc::new(CoriolisSource2D::f_plane(0.0)),
            LinearEOS::default(),
            ConstantMixing::new(0.0, 0.0),
            swe,
            no_stress(),
            G,
            RHO0,
        )
        .with_horizontal_viscosity(nu);
        let k = 2.0 * std::f64::consts::PI / length;
        // A profile with zero depth mean
        let profile: Vec<f64> = sigma
            .sigma_rho()
            .iter()
            .map(|s| 0.1 * (2.0 * s + 1.0))
            .collect();
        let (nn, nl) = (ops.n_nodes, levels);
        let eos = LinearEOS::default();
        let mut state = Solution3D::new(mesh.n_elements, nn, nl);
        state.temp.fill(eos.t0);
        state.salt.fill(eos.s0);
        let shape: Vec<f64> = (0..mesh.n_elements * nn)
            .map(|idx| {
                let (e, i) = (idx / nn, idx % nn);
                let [_, y] = mesh.reference_to_physical(
                    ElementIndex::new(e),
                    ops.nodes_r[i],
                    ops.nodes_s[i],
                );
                (k * y).cos()
            })
            .collect();
        for (idx, c) in shape.iter().enumerate() {
            for (l, p) in profile.iter().enumerate() {
                state.u[idx * nl + l] = p * c;
            }
        }
        physics.update_density(&mut state);
        let ops_mass = |idx: usize| physics.geom.node_mass(idx / nn, idx % nn);

        // e-folding 5.1e4 s; the viscous step limit is ≈ 870 s
        let (dt, n_steps) = (500.0, 40);
        let mut integrator = ModeSplitIntegrator::new();
        for n in 0..n_steps {
            integrator.step(&mut state, &physics, dt, n as f64 * dt);
            physics.post_process(&mut state);
        }
        let decay = (-nu * k * k * dt * n_steps as f64).exp();
        // The mode's amplitude, by mass-weighted projection, and the rest
        let (mut projected, mut norm, mut rest) = (0.0, 0.0, 0.0_f64);
        for (idx, c) in shape.iter().enumerate() {
            let mass = ops_mass(idx);
            for (l, p) in profile.iter().enumerate() {
                projected += mass * state.u[idx * nl + l] * p * c;
                norm += mass * (p * c).powi(2);
            }
        }
        let amplitude = projected / norm;
        for (idx, c) in shape.iter().enumerate() {
            for (l, p) in profile.iter().enumerate() {
                rest = max_or_nan([rest, (state.u[idx * nl + l] - amplitude * p * c).abs()]);
            }
        }
        let mean = max_or_nan(
            state
                .ubar
                .data
                .iter()
                .chain(&state.vbar.data)
                .chain(&state.eta.data)
                .chain(&state.v)
                .map(|x| x.abs()),
        );
        // Measured: the amplitude 1.1e-6 off, the rest 5.5e-5 m/s (the
        // nodal cos(ky) is not exactly the discrete mode), the mean 1.7e-12
        assert!(
            (amplitude / decay - 1.0).abs() < 1e-5,
            "the shear decayed to {amplitude:.6} of its amplitude, not {decay:.6}"
        );
        assert!(
            rest < 1e-3 * decay,
            "the shear left its profile by {rest:.3e} m/s"
        );
        assert!(mean < 1e-11, "the depth mean (or v, η) moved by {mean:.3e}");
    }

    /// TODO P4.5 gate: Smagorinsky's viscosity of the shear reaches the
    /// depth mean through `G`, and the momentum is conserved. A shear
    /// `u = p(σ)·cos(ky)` along a doubly periodic box (as in the shear-mode
    /// gate) whose profile is lopsided (`Σ_l Δσ_l |p_l| p_l ≠ 0`): `ν_l`
    /// follows `|p_l|`, so the column sum of the layers' stresses,
    /// `∂_y(D Σ_l Δσ_l ν_l ∂_y u′_l)`, is not zero, and the depth mean, at
    /// rest at first, moves. Its integral `∫ D ū`, the total momentum, stays
    /// zero, and `ū` stays the layers' depth mean. The step bound follows ν:
    /// at rest it is the advective one, and where the viscous one is the
    /// tighter it falls as `1/C_s²`.
    #[test]
    fn smagorinsky_shear_stress_reaches_the_depth_mean_and_conserves_momentum() {
        let (length, depth, levels) = (10e3, 20.0, 6);
        let mesh = Arc::new(Mesh2D::uniform_periodic(0.0, length, 0.0, length, 2, 8));
        let ops = Arc::new(DGOperators2D::new(3));
        let geom = Arc::new(GeometricFactors2D::compute(&mesh, &ops));
        let bathymetry = Arc::new(Bathymetry2D::constant(mesh.n_elements, ops.n_nodes, -depth));
        let sigma = SigmaGrid::new(levels, UniformStretching);
        let swe = PhysicsBuilder::swe_2d(
            mesh.clone(),
            ops.clone(),
            geom.clone(),
            ShallowWater2D::new(G),
            Reflective2D::default(),
        )
        .with_bathymetry(bathymetry.clone())
        .build();
        let mut physics = Hydrostatic3D::new(
            mesh.clone(),
            ops.clone(),
            geom.clone(),
            Arc::new(sigma.clone()),
            bathymetry,
            Arc::new(CoriolisSource2D::f_plane(0.0)),
            LinearEOS::default(),
            ConstantMixing::new(0.0, 0.0),
            swe,
            no_stress(),
            G,
            RHO0,
        )
        .with_smagorinsky_viscosity(0.5);
        let k = 2.0 * std::f64::consts::PI / length;
        // p = 0.1·((2σ + 1)² − ⅓): zero depth mean, lopsided
        let raw: Vec<f64> = sigma
            .sigma_rho()
            .iter()
            .map(|s| (2.0 * s + 1.0).powi(2))
            .collect();
        let offset = sigma.depth_average(&raw);
        let profile: Vec<f64> = raw.iter().map(|r| 0.1 * (r - offset)).collect();
        let (nn, nl) = (ops.n_nodes, levels);
        let eos = LinearEOS::default();
        let mut state = Solution3D::new(mesh.n_elements, nn, nl);
        state.temp.fill(eos.t0);
        state.salt.fill(eos.s0);
        for idx in 0..mesh.n_elements * nn {
            let (e, i) = (idx / nn, idx % nn);
            let [_, y] =
                mesh.reference_to_physical(ElementIndex::new(e), ops.nodes_r[i], ops.nodes_s[i]);
            for (l, p) in profile.iter().enumerate() {
                state.u[idx * nl + l] = p * (k * y).cos();
            }
        }
        physics.update_density(&mut state);
        let momentum = |s: &Solution3D| {
            let mut column = DGSolution2D::new(mesh.n_elements, nn);
            for (idx, c) in column.data.iter_mut().enumerate() {
                *c = (s.eta.data[idx] + depth) * s.ubar.data[idx];
            }
            column.integrate(&ops, &geom)
        };

        // The step bound follows Smagorinsky's ν: none at rest, ∝ 1/C_s²
        // where the viscous bound is the tighter one
        let mut rest = state.clone();
        rest.u.fill(0.0);
        let advective = physics.compute_dt(&rest, 1.0);
        let viscous = |physics: &mut Physics, cs: f64| {
            physics.horizontal_viscosity.smagorinsky = cs;
            physics.compute_dt(&state, 1.0)
        };
        let (fifty, hundred) = (viscous(&mut physics, 50.0), viscous(&mut physics, 100.0));
        assert!(fifty < 0.1 * advective, "{fifty} s against {advective} s");
        assert!(
            (fifty / hundred - 4.0).abs() < 1e-10,
            "the bound fell by {} from C_s 50 to 100",
            fifty / hundred
        );
        physics.horizontal_viscosity.smagorinsky = 0.5;

        // ν ≤ 9 m²/s (C_s Δ = 0.5·833 m, |S| ≤ 5e-5 s⁻¹)
        let dt = 500.0;
        let mut integrator = ModeSplitIntegrator::new();
        for n in 0..40 {
            integrator.step(&mut state, &physics, dt, n as f64 * dt);
            physics.post_process(&mut state);
        }
        let moved = max_or_nan(state.ubar.data.iter().map(|u| u.abs()));
        // The momentum that moved, `∫ D|ū|`, and what is left of it in total
        let mut speed = DGSolution2D::new(mesh.n_elements, nn);
        for (idx, s) in speed.data.iter_mut().enumerate() {
            *s = (state.eta.data[idx] + depth) * state.ubar.data[idx].abs();
        }
        let (total, moved_momentum) = (momentum(&state), speed.integrate(&ops, &geom));
        let consistency = max_or_nan((0..mesh.n_elements * nn).map(|idx| {
            (sigma.depth_average(&state.u[idx * nl..(idx + 1) * nl]) - state.ubar.data[idx]).abs()
        }));
        // Measured: ū up to 1.1e-4 m/s; the total 9e-10 of the moved
        // momentum, growing with it step by step (round-off of the BR1
        // sums, ≈ 7e-12 of ∫|G| per step); consistency 3e-18
        assert!(
            moved > 1e-5,
            "test regime: the depth mean moved by {moved:.3e}"
        );
        assert!(
            total.abs() < 1e-8 * moved_momentum,
            "the momentum changed by {:.3e} of what moved",
            total / moved_momentum
        );
        assert!(
            consistency < 1e-12,
            "ū left the layers' depth mean by {consistency:.3e}"
        );
    }

    /// TODO P4.5 gate: the parallel 3D kernels give the serial result bit for
    /// bit. A stratified basin over a sloping bed with every 3D term on
    /// (Coriolis, wind, log-layer bottom drag, GLS k-ε mixing,
    /// Smagorinsky viscosity of the shear, Akima momentum advection, the
    /// horizontal Kuzmin limiter), stepped on one thread and on four: every
    /// field of the state is identical. The kernels write disjoint element
    /// blocks and reduce only with exact operations
    /// (`solver::core::blocks`), so the thread count cannot change the
    /// result.
    #[cfg(feature = "parallel")]
    #[test]
    fn the_3d_step_does_not_depend_on_the_thread_count() {
        use crate::physics::GlsMixing;
        use crate::solver::rhs::VerticalAdvection;

        use crate::vertical::SongHaidvogelStretching;

        let run = || {
            let (length, width) = (6e3, 3e3);
            let mesh = Arc::new(Mesh2D::uniform_rectangle(0.0, length, 0.0, width, 6, 3));
            let ops = Arc::new(DGOperators2D::new(2));
            let geom = Arc::new(GeometricFactors2D::compute(&mesh, &ops));
            let bathymetry = Arc::new(Bathymetry2D::from_function(&mesh, &ops, &geom, |x, y| {
                -(15.0 + 60.0 * x / length + 10.0 * y / width)
            }));
            let sigma = SigmaGrid::new(8, SongHaidvogelStretching::new(3.0, 0.4, 10.0));
            let swe = PhysicsBuilder::swe_2d(
                mesh.clone(),
                ops.clone(),
                geom.clone(),
                ShallowWater2D::new(G),
                Reflective2D::default(),
            )
            .with_bathymetry(bathymetry.clone())
            .with_formulation(SWEFormulation2D::EntropyStable)
            .with_source(CoriolisSource2D::f_plane(1.2e-4))
            .build();
            let forcing = Forcing {
                surface_stress: [0.2, -0.1],
                bottom_stress: [0.0, 0.0],
                surface_heat_flux: 0.0,
            };
            let physics = Hydrostatic3D::new(
                mesh.clone(),
                ops.clone(),
                geom.clone(),
                Arc::new(sigma.clone()),
                bathymetry.clone(),
                Arc::new(CoriolisSource2D::f_plane(1.2e-4)),
                LinearEOS::default(),
                GlsMixing::k_epsilon().with_roughness(0.02, 0.005),
                swe,
                forcing,
                G,
                RHO0,
            )
            .with_bottom_drag(BottomDrag3D::log_layer(0.005))
            .with_smagorinsky_viscosity(0.5)
            .with_momentum_vertical_advection(VerticalAdvection::Akima)
            .with_tracer_limiter(TracerLimiter3DConfig {
                limiter_type: TracerLimiterType3D::HorizontalKuzmin { relaxation: 1.0 },
                ..TracerLimiter3DConfig::default()
            });
            let (nn, nl) = (ops.n_nodes, sigma.n_levels());
            let eos = LinearEOS::default();
            let mut state = Solution3D::new(mesh.n_elements, nn, nl);
            for idx in 0..mesh.n_elements * nn {
                let (k, i) = (idx / nn, idx % nn);
                let [x, _] = mesh.reference_to_physical(
                    ElementIndex::new(k),
                    ops.nodes_r[i],
                    ops.nodes_s[i],
                );
                let depth = -bathymetry.data[idx];
                state.eta.data[idx] = 0.05 * (x / length - 0.5);
                for (l, &s) in sigma.sigma_rho().iter().enumerate() {
                    let z = s * depth;
                    // A pycnocline that tilts along the basin: a front
                    state.temp[idx * nl + l] =
                        eos.t0 + 3.0 * ((z + 10.0 + 5.0 * x / length) / 4.0).tanh();
                    state.salt[idx * nl + l] = eos.s0;
                }
            }
            let mut integrator = ModeSplitIntegrator::new();
            let dt = 30.0;
            for n in 0..8 {
                physics.update_density(&mut state);
                integrator.step(&mut state, &physics, dt, n as f64 * dt);
                physics.post_process(&mut state);
            }
            state
        };
        let on = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("a thread pool")
                .install(run)
        };
        let (serial, parallel) = (on(1), on(4));
        let speed = max_or_nan(serial.u.iter().zip(&serial.v).map(|(u, v)| u.hypot(*v)));
        assert!(
            speed > 1e-3,
            "the flow is too weak to test: {speed:.3e} m/s"
        );
        for (name, a, b) in [
            ("u", &serial.u, &parallel.u),
            ("v", &serial.v, &parallel.v),
            ("w", &serial.w, &parallel.w),
            ("T", &serial.temp, &parallel.temp),
            ("S", &serial.salt, &parallel.salt),
            ("rho", &serial.rho, &parallel.rho),
            ("Av", &serial.eddy_viscosity, &parallel.eddy_viscosity),
            ("k", &serial.tke, &parallel.tke),
            ("psi", &serial.gls, &parallel.gls),
            ("eta", &serial.eta.data, &parallel.eta.data),
            ("ubar", &serial.ubar.data, &parallel.ubar.data),
            ("vbar", &serial.vbar.data, &parallel.vbar.data),
        ] {
            let differing = a
                .iter()
                .zip(b)
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count();
            assert_eq!(differing, 0, "{name} differs at {differing} values");
        }
    }

    /// TODO P4.4 gate: a current carries turbulence downstream. A patch of
    /// `k` (Gaussian along a channel, 300 m wide, `l` = 1 m, k-ε) in a
    /// uniform 0.5 m/s current through a periodic channel 10 m deep, with no
    /// shear, drag or stratification: nothing produces turbulence, the
    /// patch decays (to half its peak in 30 min) and is carried by the
    /// current. Its centroid moves `U·t` = 900 m in 30 min; kept in its
    /// columns (`with_turbulence_advection(None)`, as GOTM) it stays put.
    #[test]
    fn a_current_carries_turbulence_downstream() {
        use crate::physics::GlsMixing;
        use crate::physics::vertical_mixing::VerticalMixing;
        use crate::solver::rhs::VerticalAdvection;

        let (length, width, depth, speed) = (4e3, 200.0, 10.0, 0.5);
        let (x0, spread, peak, scale_length) = (1e3, 300.0, 1e-5, 1.0);
        let run = |advection: Option<VerticalAdvection>| {
            let mesh = Arc::new(Mesh2D::channel_periodic_x(0.0, length, 0.0, width, 40, 1));
            let ops = Arc::new(DGOperators2D::new(2));
            let geom = Arc::new(GeometricFactors2D::compute(&mesh, &ops));
            let bathymetry = Arc::new(Bathymetry2D::constant(mesh.n_elements, ops.n_nodes, -depth));
            let sigma = SigmaGrid::new(10, UniformStretching);
            let swe = PhysicsBuilder::swe_2d(
                mesh.clone(),
                ops.clone(),
                geom.clone(),
                ShallowWater2D::new(G),
                Reflective2D::default(),
            )
            .with_bathymetry(bathymetry.clone())
            .build();
            let gls = GlsMixing::k_epsilon().with_background(0.0, 0.0);
            let cm0 = gls.cm0();
            let physics = Hydrostatic3D::new(
                mesh.clone(),
                ops.clone(),
                geom.clone(),
                Arc::new(sigma.clone()),
                bathymetry,
                Arc::new(CoriolisSource2D::f_plane(0.0)),
                LinearEOS::default(),
                gls,
                swe,
                no_stress(),
                G,
                RHO0,
            )
            .with_turbulence_advection(advection);
            let (nn, nl) = (ops.n_nodes, sigma.n_levels());
            let nw = nl + 1;
            let eos = LinearEOS::default();
            let mut state = Solution3D::new(mesh.n_elements, nn, nl);
            state.temp.fill(eos.t0);
            state.salt.fill(eos.s0);
            state.u.fill(speed);
            state.ubar.data.fill(speed);
            let [k_min, psi_min] = gls.initial_turbulence().expect("prognostic");
            state.tke = vec![k_min; mesh.n_elements * nn * nw];
            state.gls = vec![psi_min; mesh.n_elements * nn * nw];
            let mut xs = Vec::with_capacity(mesh.n_elements * nn);
            for k in 0..mesh.n_elements {
                for i in 0..nn {
                    let [x, _] = mesh.reference_to_physical(
                        ElementIndex::new(k),
                        ops.nodes_r[i],
                        ops.nodes_s[i],
                    );
                    xs.push(x);
                    let idx = k * nn + i;
                    let k_patch = k_min + peak * (-((x - x0) / spread).powi(2)).exp();
                    let eps = cm0.powi(3) * k_patch.powf(1.5) / scale_length;
                    for j in 1..nl {
                        state.tke[idx * nw + j] = k_patch;
                        state.gls[idx * nw + j] = gls.psi(k_patch, eps);
                    }
                }
            }
            physics.update_density(&mut state);
            let mut integrator = ModeSplitIntegrator::new();
            let dt = 20.0;
            for n in 0..90 {
                integrator.step(&mut state, &physics, dt, n as f64 * dt);
                physics.post_process(&mut state);
            }
            // The excess k's centroid and peak at mid-depth
            let mid = nl / 2;
            let (mut moment, mut mass, mut top) = (0.0, 0.0, 0.0_f64);
            for k in 0..mesh.n_elements {
                for i in 0..nn {
                    let idx = k * nn + i;
                    let excess = state.tke[idx * nw + mid] - k_min;
                    let weight = geom.node_mass(k, i) * excess;
                    moment += weight * xs[idx];
                    mass += weight;
                    top = top.max(excess);
                }
            }
            let speed_error = max_or_nan(state.u.iter().map(|u| (u - speed).abs()));
            (moment / mass, top / peak, speed_error)
        };
        let travel = speed * 90.0 * 20.0;
        let (advected, decay, speed_error) = run(Some(VerticalAdvection::LimitedAkima));
        let (local, local_decay, _) = run(None);
        // The current is untouched: no shear, no drag
        assert!(
            speed_error < 1e-10,
            "the current changed by {speed_error:.3e} m/s"
        );
        // Measured 0.52 of the peak left, both runs
        assert!(
            (0.3..0.8).contains(&decay) && (0.3..0.8).contains(&local_decay),
            "test regime: the patch kept {decay:.3} / {local_decay:.3} of its peak"
        );
        // Measured: 900.01 m (U·t = 900 m); in place, 1.3e-9 m
        assert!(
            (advected - x0 - travel).abs() < 0.01 * travel,
            "the patch moved {:.2} m, the current {travel:.0} m",
            advected - x0
        );
        assert!(
            (local - x0).abs() < 1e-6 * travel,
            "a column-local patch moved {:.3e} m",
            local - x0
        );
    }

    /// The sea outside the fjord: uniform temperature and salinity, no
    /// velocity of its own (the open faces keep the interior's exchange
    /// flow; only the tracers are relaxed).
    struct Sea {
        temp: f64,
        salt: f64,
    }

    impl crate::boundary::ParentColumns3D for Sea {
        fn supplies(&self) -> crate::boundary::Supplied {
            crate::boundary::Supplied {
                velocity: false,
                tracers: true,
            }
        }

        fn column(
            &self,
            _ctx: &crate::boundary::ColumnContext3D,
            _sigma: &SigmaGrid,
            out: crate::boundary::ParentColumn<'_>,
        ) -> bool {
            out.temp.fill(self.temp);
            out.salt.fill(self.salt);
            true
        }
    }

    /// Exchange through a cross-section: the volume flux out of (seaward,
    /// `u > 0`) and into the fjord (m³/s), and their salt fluxes (psu·m³/s).
    #[derive(Clone, Copy, Debug, Default)]
    struct Exchange {
        out: f64,
        into: f64,
        salt_out: f64,
        salt_in: f64,
    }

    impl Exchange {
        fn add(&mut self, other: &Exchange, weight: f64) {
            self.out += weight * other.out;
            self.into += weight * other.into;
            self.salt_out += weight * other.salt_out;
            self.salt_in += weight * other.salt_in;
        }
    }

    /// TODO P4.6 gate: a river drives an estuarine circulation in a fjord.
    ///
    /// An idealised fjord, 10 km long, 500 m wide and 10 m deep, with walls
    /// at the head and sides, opens at x = 12 km to a sea of S = 30 through a
    /// characteristic OBC (still water); the last 2 km are a band relaxing
    /// the tracers to the sea's (30 min on the boundary; the velocity is not
    /// relaxed, so the exchange flow leaves and enters freely). A river of
    /// 200 m³/s of fresh water enters at the head over the top 30 % of the
    /// column. P2 on 500 m elements, 10 levels, constant mixing
    /// (ν = 1e-3, κ = 1e-4 m²/s), log-layer bottom drag, ν_h = 20 m²/s,
    /// horizontal Kuzmin tracer limiter, 240 s steps (the fields are those
    /// of 40 s steps to 0.02 psu), 24 h from a fjord full of sea water.
    ///
    /// The brackish water flows out on top and entrains salt water from
    /// below, which a compensating inflow at depth replaces: the classical
    /// two-layer estuarine circulation. Knudsen's relations, with the storage
    /// of the water landward of a section (the fjord is still freshening),
    ///
    /// ```text
    ///     dV/dt = Q_r − (Q_out − Q_in),    dM/dt = −(Q_out S_out − Q_in S_in),
    /// ```
    ///
    /// hold at three sections over hours 12–24 (`V`, `M` the volume and salt
    /// landward of the section). The section fluxes are `H_z u` and
    /// `H_z u S` averaged over the nodes on both sides of the element face at
    /// the section, not the DG face fluxes the model moves its
    /// water and salt with: the volume closes to 3–6e-5 of the river's, the
    /// salt to 1–3 % of the outgoing salt flux, largest where the gradients
    /// are sharpest (near the head). One side's nodes alone see the face's
    /// velocity jump: 1e-4 in the conservative momentum form, 5e-4 in the
    /// split form.
    ///
    /// Run on to 48 h, the exchange at the sections grows to Q_in = 76, 127,
    /// 176 m³/s (2.5, 5, 7.5 km) against Knudsen's steady-state 86, 142, 198
    /// from the section salinities: the difference is the salt the fjord is
    /// still losing.
    ///
    /// With the conservative momentum advection and ν_h = 5 m²/s the surface
    /// outflow at the face of the river's element accelerated from 0.5 to
    /// 9 m/s within 20 min after 1.5 h, at any step (40–240 s), as in the
    /// lock exchange. In the default split form it runs with ν_h = 5, 1 and
    /// none, with the same exchange (Q_in at 2.5 km 70.8, 71.0, 71.1 m³/s
    /// against 70.5 at 20 m²/s); only the volume budget at the sections, with
    /// sharper face jumps, misses 2–3e-4.
    #[test]
    fn a_river_drives_an_estuarine_circulation_in_a_fjord() {
        use crate::boundary::{Nesting3D, NestingBand3D, StillWater};
        let (length, band, width, depth) = (12e3, 2e3, 500.0, 10.0);
        let (n_levels, nx) = (10, 24);
        let (discharge, s_sea) = (200.0, 30.0);
        let mesh = Arc::new(Mesh2D::uniform_rectangle_with_sides(
            0.0,
            length,
            0.0,
            width,
            nx,
            1,
            [
                BoundaryTag::Wall,
                BoundaryTag::Open,
                BoundaryTag::Wall,
                BoundaryTag::Wall,
            ],
        ));
        let ops = Arc::new(DGOperators2D::new(2));
        let geom = Arc::new(GeometricFactors2D::compute(&mesh, &ops));
        let bathymetry = Arc::new(Bathymetry2D::constant(mesh.n_elements, ops.n_nodes, -depth));
        let sigma = SigmaGrid::new(n_levels, UniformStretching);
        let swe = PhysicsBuilder::swe_2d(
            mesh.clone(),
            ops.clone(),
            geom.clone(),
            ShallowWater2D::new(G),
            OpenOrWall(CharacteristicOBC::new(StillWater::default())),
        )
        .with_bathymetry(bathymetry.clone())
        .build();
        let eos = LinearEOS::default();
        let river = River::new("head", [0.5 * length / nx as f64, 0.5 * width], discharge)
            .with_temperature(RiverSeries::constant(eos.t0))
            .with_profile(RiverProfile::TopFraction(0.3));
        let rivers = RiverSources::new(vec![river], &mesh, &geom, &bathymetry, 0.0, &[]).unwrap();
        let sea = Arc::new(Sea {
            temp: eos.t0,
            salt: s_sea,
        });
        let relaxation = NestingBand3D {
            width: band,
            tracer_timescale: Some(1800.0),
            ..NestingBand3D::default()
        };
        let nesting = Nesting3D::new(
            sea,
            &mesh,
            &ops,
            n_levels,
            &[BoundaryTag::Open],
            &relaxation,
        )
        .unwrap();
        let physics = Hydrostatic3D::new(
            mesh.clone(),
            ops.clone(),
            geom.clone(),
            Arc::new(sigma.clone()),
            bathymetry.clone(),
            Arc::new(CoriolisSource2D::f_plane(0.0)),
            eos,
            ConstantMixing::new(1e-3, 1e-4),
            swe,
            no_stress(),
            G,
            RHO0,
        )
        .with_rivers(rivers)
        .with_nesting(nesting)
        .with_horizontal_viscosity(20.0)
        .with_bottom_drag(BottomDrag3D::log_layer(0.005))
        .with_tracer_limiter(TracerLimiter3DConfig {
            limiter_type: TracerLimiterType3D::HorizontalKuzmin { relaxation: 1.0 },
            ..TracerLimiter3DConfig::default()
        });

        let physics = probed_routes!(physics, |_| (eos.t0, s_sea));
        let (nn, nl) = (ops.n_nodes, n_levels);
        let mut state = Solution3D::new(mesh.n_elements, nn, nl);
        state.temp.fill(eos.t0);
        state.salt.fill(s_sea);
        physics.update_density(&mut state);

        let position = |idx: usize| {
            let (k, i) = (idx / nn, idx % nn);
            mesh.reference_to_physical(ElementIndex::new(k), ops.nodes_r[i], ops.nodes_s[i])
        };
        let x_of = |idx: usize| position(idx)[0];
        // The node at x on the centre line (the flow is uniform across)
        let node_at = |x: f64| {
            (0..mesh.n_elements * nn)
                .find(|&idx| {
                    let [px, py] = position(idx);
                    (px - x).abs() < 1e-6 && (py - 0.5 * width).abs() < 1e-6
                })
                .expect("a node at x")
        };
        // The nodes at x on both sides of the element face there: the
        // model's flux through the face is their central average (plus the
        // 2D flux's jump term), not either side's
        let sides_at = |x: f64| {
            let mut found = (0..mesh.n_elements * nn).filter(|&idx| {
                let [px, py] = position(idx);
                (px - x).abs() < 1e-6 && (py - 0.5 * width).abs() < 1e-6
            });
            let a = found.next().expect("a node at x");
            [a, found.next().expect("a face at x")]
        };
        let exchange = |s: &Solution3D, x: f64| {
            let pair = sides_at(x);
            let mut e = Exchange::default();
            for (l, &ds) in sigma.d_sigma().iter().enumerate() {
                let q = pair
                    .iter()
                    .map(|&idx| {
                        0.5 * width
                            * (s.eta.data[idx] - bathymetry.data[idx])
                            * ds
                            * s.u[idx * nl + l]
                    })
                    .sum::<f64>();
                let salt = pair
                    .iter()
                    .map(|&idx| 0.5 * s.salt[idx * nl + l])
                    .sum::<f64>();
                if q > 0.0 {
                    e.out += q;
                    e.salt_out += q * salt;
                } else {
                    e.into -= q;
                    e.salt_in -= q * salt;
                }
            }
            e
        };
        // Volume and salt landward of x (whole elements)
        let landward = |s: &Solution3D, x: f64| {
            let (mut volume, mut salt) = (0.0, 0.0);
            for k in (0..mesh.n_elements).filter(|&k| x_of(k * nn + nn / 2) < x) {
                for i in 0..nn {
                    let idx = k * nn + i;
                    let d = s.eta.data[idx] - bathymetry.data[idx];
                    for (l, &ds) in sigma.d_sigma().iter().enumerate() {
                        let h = geom.node_mass(k, i) * d * ds;
                        volume += h;
                        salt += h * s.salt[idx * nl + l];
                    }
                }
            }
            (volume, salt)
        };

        let sections = [2.5e3, 5e3, 7.5e3];
        let dt = 240.0;
        let steps_per_hour = (3600.0 / dt) as usize;
        let (window_start, n_end) = (12 * steps_per_hour, 24 * steps_per_hour);
        let mut start = [(0.0, 0.0); 3];
        // ∫ over the window of the section fluxes (trapezoidal in the steps)
        let mut flux = [Exchange::default(); 3];
        let (mut salt_low, mut salt_high) = (f64::INFINITY, f64::NEG_INFINITY);
        let mut integrator = ModeSplitIntegrator::new();
        for n in 0..n_end {
            if n == window_start {
                for ((s, f), &x) in start.iter_mut().zip(&mut flux).zip(&sections) {
                    *s = landward(&state, x);
                    f.add(&exchange(&state, x), 0.5 * dt);
                }
            }
            physics.update_density(&mut state);
            integrator.step(&mut state, &physics, dt, n as f64 * dt);
            physics.post_process(&mut state);
            assert!(
                max_or_nan(state.u.iter().chain(&state.salt).copied()).is_finite(),
                "step {n}: the run blew up"
            );
            for &s in &state.salt {
                (salt_low, salt_high) = (salt_low.min(s), salt_high.max(s));
            }
            if n >= window_start {
                let weight = if n + 1 == n_end { 0.5 * dt } else { dt };
                for (f, &x) in flux.iter_mut().zip(&sections) {
                    f.add(&exchange(&state, x), weight);
                }
            }
        }
        assert_eq!(physics.swe_physics.negative_depth_clips(), 0);
        println!(
            "the estuary's salinity: [{salt_low:.4}, {s_sea} {:+.2e}]",
            salt_high - s_sea
        );
        // Measured [0.65, 30 + 1.1e-11]
        assert!(
            salt_low >= -1e-9 && salt_high <= s_sea + 1e-9,
            "salinity left [0, {s_sea}]: [{salt_low}, {salt_high}]"
        );

        // Two layers: brackish water flowing out over salt water flowing in,
        // at every section; fresher towards the head at the surface
        let surface = |x: f64| state.salt[node_at(x) * nl + nl - 1];
        for &x in &sections {
            let idx = node_at(x);
            let (u, s) = (&state.u[idx * nl..][..nl], &state.salt[idx * nl..][..nl]);
            println!(
                "x = {x}: u {:+.4} m/s at the surface and {:+.4} at the bed, S {:.3} and {:.3}",
                u[nl - 1],
                u[0],
                s[nl - 1],
                s[0]
            );
            assert!(
                u[nl - 1] > 0.1 && u[0] < -0.02,
                "x = {x}: no exchange flow, u = {u:?}"
            );
            assert!(
                s[0] - s[nl - 1] > 10.0,
                "x = {x}: not stratified, S = {s:?}"
            );
        }
        for x in (0..10).map(|j| j as f64 * 1e3) {
            assert!(
                surface(x) < surface(x + 1e3),
                "surface salinity does not rise seaward at {x} m: {} → {}",
                surface(x),
                surface(x + 1e3)
            );
        }

        let window = (n_end - window_start) as f64 * dt;
        let mut outflows = Vec::new();
        for (j, &x) in sections.iter().enumerate() {
            let (v1, m1) = landward(&state, x);
            let (v0, m0) = start[j];
            let f = &flux[j];
            println!(
                "x = {x}: inflow {:.2} and outflow {:.2} m³/s (the river's {discharge})",
                f.into / window,
                f.out / window
            );
            // The compensating inflow: entrainment
            assert!(
                f.into > 0.25 * discharge * window,
                "x = {x}: inflow {:.1} m³/s against the river's {discharge}",
                f.into / window
            );
            outflows.push(f.out);
            // Measured 6.0e-5, 3.8e-5, 3.0e-5 (one side's nodes: 5.1e-4 in
            // split form, 9.9e-5 in conservative form)
            let volume = ((v1 - v0) - (discharge * window - (f.out - f.into))).abs();
            assert!(
                volume < 1e-4 * discharge * window,
                "x = {x}: the volume budget misses {:.2e} of the river's",
                volume / (discharge * window)
            );
            // Measured 2.6e-2, 1.3e-2, 8.8e-3 (with storage dM of 0.90, 0.96,
            // 0.98 of the net salt flux)
            let salt = ((m1 - m0) + (f.salt_out - f.salt_in)).abs();
            assert!(
                salt < 0.05 * f.salt_out,
                "x = {x}: the salt budget misses {:.2e} of the outgoing salt flux",
                salt / f.salt_out
            );
        }
        // The outflow grows seaward with the salt water it entrains
        assert!(
            outflows.windows(2).all(|w| w[0] < w[1]),
            "outflow does not grow seaward: {outflows:?}"
        );
    }
}
