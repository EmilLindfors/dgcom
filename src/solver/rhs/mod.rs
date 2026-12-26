//! Right-hand side computation for DG discretizations.
//!
//! Computes the semi-discrete RHS for various equation systems:
//! - Scalar advection (1D and 2D)
//! - Shallow water equations (1D and 2D)
//! - Tracer transport (2D)

mod advection_2d;
pub mod baroclinic;
mod diffusion_2d;
pub mod routes;
mod scalar_1d;
pub mod subcells;
mod swe_1d;
mod swe_2d;
mod swe_2d_split_form;
#[cfg(test)]
pub(crate) use swe_2d_split_form::probe as probe_2d;
pub use swe_2d_split_form::{
    SHALLOW_LINE_DEPTH_FACTOR, SWESide2D, SubcellReconstruction, closed_share, hydrostatic_hll,
    hydrostatic_hll_with, hydrostatic_hllc, reconstruct_subcell, reconstruct_subcell_bed,
};
mod lone_cells;
pub use lone_cells::{
    CellRates, LoneExchange, growth_of_extremum, hold_lone_extrema, lone_exchange, stands_alone,
};
mod mass_flux_head;
pub use mass_flux_head::MassFluxHead;
mod swe_2d_viscosity;

// 1D scalar
#[cfg(feature = "parallel")]
pub use scalar_1d::compute_rhs_parallel;
pub use scalar_1d::{BoundaryCondition, compute_rhs};

// 1D SWE
pub use swe_1d::{SWEFluxType, SWERhsConfig, compute_dt_swe, compute_rhs_swe};

// 2D advection
pub use advection_2d::{
    AdvectionBoundaryCondition2D, AdvectionFluxType, ConstantBC2D, DirichletBC2D, PeriodicBC2D,
    compute_dt_advection_2d, compute_rhs_advection_2d,
};

// 2D SWE
pub use swe_2d::{
    ElementMassFluxes, ElementRhsMassThen, ElementRhsThen, LINEAR_CFL_SAFETY,
    POSITIVITY_RELAXATION_SAFETY, PositivityBound, SUBCELL_CAP_DEPTH_FACTOR, SWE2DRhsConfig,
    SWEFormulation2D, compute_dt_swe_2d, compute_dt_viscosity, compute_rhs_swe_2d,
    compute_rhs_swe_2d_face_mass_into, compute_rhs_swe_2d_into,
    compute_rhs_swe_2d_mass_fluxes_into, compute_rhs_swe_2d_subset_mass_fluxes_then,
    compute_rhs_swe_2d_subset_then, compute_rhs_swe_2d_where_into, dt_from_reference_rate,
    element_dt_swe_2d, element_dt_viscous_swe_2d, face_mass_len, linear_cfl_subcells_swe_2d,
    linear_cfl_swe_2d, min_element_dt_swe_2d, node_reference_rate, positivity_cfl_swe_2d,
    subcell_mass_len, viscous_dt, viscous_metric,
};
#[cfg(feature = "parallel")]
pub use swe_2d::{
    compute_dt_swe_2d_parallel, compute_rhs_swe_2d_parallel,
    compute_rhs_swe_2d_parallel_face_mass_into, compute_rhs_swe_2d_parallel_into,
    compute_rhs_swe_2d_parallel_mass_fluxes_into,
};
pub use swe_2d_viscosity::largest_viscosity_swe_2d;

// 3D Baroclinic
pub use baroclinic::{
    BalancedReference, PressureGradientForm, ReferenceFields, ShorePairing,
    add_reference_advection, compute_pressure_gradient,
};

pub mod coriolis_3d;
pub use coriolis_3d::apply_coriolis_3d;

pub mod boundary_3d;
pub use boundary_3d::{Boundaries3D, Exterior3D, ExteriorField, FaceExterior};

pub mod advection_3d;
pub use advection_3d::{
    DeviceTracerBC3D, ExtrapolationTracerBC3D, FixedTracerBC3D, TracerBCContext3D,
    TracerBoundaryCondition3D, UpwindTracerBC3D,
};

pub mod merged_cells;
pub mod transport_3d;
pub use merged_cells::{
    CellWater, ElementGroups, MergedCells, MergedTables, StepWater, face_volume_rate, find_element,
};
pub use transport_3d::{
    AdvectedTracer, BarotropicFlux, ColumnCells, ColumnScratch, EndLayerShed, LayerTransport,
    LayerUpwinding, MEAN_FLOW_DAMPING_LIMIT, MetricForm, MomentumAdvectionForm, UNBOUNDED,
    VerticalAdvection, advective_divergence_element, apply_momentum_transport_3d,
    apply_tracer_transport_3d, apply_w_point_transport_3d, column_vertical_flux, from_inventory,
    inverse_pair_sums, inverse_pair_sums_of, layer_upwinding, relieve_mean_flow_damping,
    shear_shares, subcell_divergence_element, subcell_layer_fluxes, to_inventory,
    transport_divergence_element, w_cell_thicknesses,
};

pub mod viscosity_3d;
pub use viscosity_3d::{
    HorizontalViscosity3D, ViscosityScratch3D, apply_horizontal_viscosity_3d,
    largest_horizontal_viscosity_3d,
};

pub mod rhs_3d;
pub use rhs_3d::{Rhs3DConfig, compute_momentum_rhs_3d, compute_transport_rhs_3d};
