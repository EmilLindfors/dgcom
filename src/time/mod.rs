//! Time integration methods.
//!
//! # Integrator Traits
//!
//! The [`TimeIntegrator`] trait provides a generic interface for time integrators.
//! This enables composable integrators and runtime selection:
//!
//! - [`SSPRK3`]: Strong Stability Preserving RK3 (optimal for hyperbolic systems)
//! - [`SSPRK43`]: four-stage SSP-RK3 with SSP coefficient 2: 1.5× less work
//!   where a positivity bound sets the step (wet/dry runs)
//! - [`ForwardEuler`]: Simple 1st order (for testing)
//! - [`StandardIntegrator`]: Enum for zero-cost dispatch
//! - [`MultirateSSPRK3`], [`MultirateSSPRK43`]: local time stepping, every
//!   element at its own power-of-two fraction of the time step (conservative,
//!   SSP)
//!
//! The [`Integrable`] trait marks solution types that can be time-stepped.

mod clock;
pub mod integrator;
pub mod mode_split;
pub mod multirate;

pub use clock::ModelClock;
pub use integrator::{
    BoxedIntegratorInfo, ForwardEuler, Integrable, IntegratorInfo, ONE_THIRD, SSPRK3, SSPRK43,
    ShuOsherStage, SspScheme, StageWorkspace, StandardIntegrator, TWO_THIRDS, TimeIntegrator,
    create_integrator_info,
};
pub use mode_split::{
    BarotropicFilter, BarotropicPhysics, BarotropicTransport, Columns, Combination, CpuWork,
    DragKinds, LocalPass, MIN_BAROTROPIC_SUBSTEPS, ModeSplitIntegrator, ModeSplitPhysics, PassDrag,
    PassInputs, PassWork, RkStage, Slot, SlowForcingRecord, SplitMethod, SplitModel, SplitPass,
    SplitWork, StageElements, StageRhs, StageSlots, StageStash, StageTime, StepDrag, TwoBeds,
    barotropic_node_rates, barotropic_pass, barotropic_pass_local, barotropic_rates,
    barotropic_stages, column_drag_rates, filtered_state, pooled_element, pooled_elements,
    shu_osher, step_average_weights, to_transport,
};
pub use multirate::{
    ElementStage, LocalTimeStepping, Multirate, MultiratePass, MultirateSSPRK3, MultirateSSPRK43,
    MultirateStats, MultirateStepper, NodeLines, RhsStencil, StagePlan, assign_levels,
    element_stage,
};
