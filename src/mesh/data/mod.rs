//! Mesh-associated data structures.
//!
//! This module contains data that lives on meshes:
//! - [`Bathymetry1D`], [`Bathymetry2D`]: Bottom topography
//! - [`BedKeeps`], [`conveyance_depth`]: what a coarse bed keeps of its data,
//!   their volume or their conveyance
//! - `tide_change`: the error a change of the bed makes in a tide, and the bed
//!   within a slope bound that makes it least
//! - [`BoundaryTag`]: Boundary condition labels

mod bathymetry;
mod bathymetry_2d;
mod boundary_tags;
mod conveyance;
mod tide_change;

pub use bathymetry::{Bathymetry1D, profiles as bathymetry_profiles};
pub use bathymetry_2d::{
    Bathymetry2D, CliffShores, ElementSlopeBound, ElementSlopeSmoothing, Rx0, Rx0Smoothing,
    SharedShores, TidalPonds, WallLandLowering, profiles as bathymetry_profiles_2d,
};
pub use boundary_tags::BoundaryTag;
pub use conveyance::{BedKeeps, ConveyanceRestored, LOG_DEPTH_FLOOR, conveyance_depth};
