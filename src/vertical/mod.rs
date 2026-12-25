//! Vertical coordinate systems for 3D ocean modeling.
//!
//! This module provides terrain-following (sigma) coordinates for ROMS-style
//! hybrid discretization: DG horizontal + finite-difference vertical.
//!
//! # Performance
//!
//! This module is designed for high performance:
//! - Uses `faer::Col` for SIMD-friendly contiguous memory layout
//! - Provides batch operations to avoid per-element allocations
//! - All coordinate transforms are `#[inline]` for zero-cost abstraction
//!
//! # Sigma Coordinates
//!
//! Sigma coordinates follow the terrain, mapping the water column to a
//! fixed computational domain [-1, 0] regardless of local depth:
//!
//! - σ = -1 at bottom (z = -H)
//! - σ = 0 at surface (z = η)
//!
//! The physical depth is: `z = η + (η + H) × σ`
//!
//! # Stretching Functions
//!
//! Different stretching functions control vertical resolution distribution:
//!
//! - [`UniformStretching`]: Equal spacing (for testing)
//! - [`ROMSVstretching4`]: ROMS's, refined at the surface and the bed (a
//!   case file's 3D runs)
//! - [`SongHaidvogelStretching`]: refined at the surface, coarse at the bed
//!
//! # Example
//!
//! ```
//! use dgcom::vertical::{ROMSVstretching4, SigmaGrid};
//!
//! // Create a 35-level grid refined at the surface and the bed
//! let grid = SigmaGrid::new(35, ROMSVstretching4::default());
//!
//! // Convert sigma to physical depth
//! let eta = 0.5;    // Surface elevation (m)
//! let h = 200.0;    // Water depth (m)
//!
//! // Get depth at first (bottom) level center
//! let z_bottom = grid.sigma_to_z(grid.sigma_at_level(0), eta, h);
//!
//! // Get all level depths (returns faer::Col<f64>)
//! let z_levels = grid.z_at_levels(eta, h);
//!
//! // Get layer thicknesses
//! let dz = grid.layer_thicknesses(eta, h);
//! ```
//!
//! # Batch Operations for 3D Simulations
//!
//! For 3D simulations, use batch operations to avoid allocations in hot paths:
//!
//! ```
//! use dgcom::vertical::{SigmaGrid, UniformStretching};
//!
//! let grid = SigmaGrid::new(35, UniformStretching);
//!
//! // Pre-allocate buffers (do this once, outside the hot loop)
//! let mut z_buffer = vec![0.0; grid.n_levels()];
//!
//! // In the hot loop, reuse buffers - no allocation!
//! let eta = 0.5;
//! let h = 200.0;
//! grid.z_at_levels_into(eta, h, &mut z_buffer);
//!
//! // For multiple water columns at once (SIMD-friendly via LLVM auto-vectorization)
//! let n_columns = 1000;
//! let eta_all: Vec<f64> = vec![0.5; n_columns];
//! let h_all: Vec<f64> = vec![200.0; n_columns];
//! let mut z_out = vec![0.0; n_columns];
//!
//! grid.z_at_level_batch(10, &eta_all, &h_all, &mut z_out);
//! ```
//!
//! # Deep fjords
//!
//! Levels refined at both ends hold the brackish layer at the surface and
//! the boundary layer at the bed. Twenty of them do what forty of a grid
//! refined at the surface alone do (`notes/3d-numerics.md`, "The σ-grid at
//! the bed"); the default is a case file's grid.
//!
//! ```
//! use dgcom::vertical::{ROMSVstretching4, SigmaGrid};
//!
//! let fjord_grid = SigmaGrid::new(40, ROMSVstretching4::default());
//!
//! // A 500 m deep fjord with the tide at +0.3 m
//! let z = fjord_grid.z_at_levels(0.3, 500.0);
//! assert!(z[0] < -490.0);   // Bottom level near the bed
//! assert!(z[39] > -2.0);    // Top level near the surface
//! ```

mod mean_profile;
mod sigma;
mod stretching;

pub use mean_profile::{MeanProfile, mean_profile_at};
pub use sigma::{SigmaGrid, depth_average};
pub use stretching::{ROMSVstretching4, SongHaidvogelStretching, Stretching, UniformStretching};
