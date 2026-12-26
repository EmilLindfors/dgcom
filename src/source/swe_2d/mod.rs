//! 2D shallow water source terms.
//!
//! Physical forces acting on 2D shallow water flow:
//! - Coriolis effect from Earth's rotation
//! - Bottom friction (Manning, Chezy)
//! - Drag of fish-farm net cages
//! - Wind stress at the surface
//! - Atmospheric pressure gradients
//! - Wind and pressure from a weather model's grid
//! - The waves' radiation stress
//!
//! The bed slope is not one of them: it is part of the DG operator.

mod atmospheric;
mod cage;
mod coriolis;
mod friction;
mod gridded_atmosphere;
pub mod viscosity;
mod waves;
mod wind;

pub use atmospheric::{AtmosphericPressure2D, P_STANDARD, RHO_WATER_PRESSURE};
pub use cage::{CageDrag2D, CageNode, NetBuild, NetCage, loland_drag_coefficient, net_reach};
pub use coriolis::{CoriolisSource2D, coriolis_beta, coriolis_parameter};
pub use friction::{
    BottomFriction2D, ChezyFriction2D, DeviceFriction2D, ManningFriction2D,
    SpatiallyVaryingManning2D,
};
pub use gridded_atmosphere::{
    AtmosphereConstants, AtmosphereSnapshot, GriddedAtmosphere2D, GriddedSurfaceFluxes,
    GriddedWindStress, add_snapshot, atmosphere_source, inverse_barometer_level,
};
pub use viscosity::HorizontalViscosity2D;
pub use waves::{WaveCurrentFriction2D, WaveForce2D};
pub use wind::{DragCoefficient, RHO_AIR, RHO_WATER, WindStress2D};
