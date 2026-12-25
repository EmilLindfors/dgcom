//! Numerical flux functions.
//!
//! Provides numerical fluxes for DG discretizations:
//! - Scalar fluxes: upwind, Lax-Friedrichs
//! - 1D shallow water fluxes: Roe, HLL/HLLC
//! - 2D shallow water fluxes at a face: HLL and HLLC, in face-aligned components
//! - Entropy-conservative/-stable two-point fluxes for the split-form 2D SWE
//!   DGSEM with bathymetry (Wintermeyer et al. 2017)

mod hll;
mod roe;
mod swe_2d;
mod swe_2d_entropy;
mod upwind;

pub use hll::{hll_flux_jump_swe, hll_flux_swe, hll_flux_swe_normal, hllc_flux_swe};
pub use roe::{roe_flux_jump_swe, roe_flux_swe, roe_flux_swe_normal};
pub(crate) use swe_2d::{
    HllSide, hll_flux_face_aligned_headed, hllc_flux_face_aligned_headed, rotate_from_normal,
};
pub use swe_2d_entropy::{
    SWENodeState2D, entropy_stable_dissipation_2d, node_velocity, swe_entropy_2d,
    swe_entropy_variables_2d, wintermeyer_bed_interface_term_2d, wintermeyer_flux_2d,
};
pub use upwind::{lax_friedrichs_flux, upwind_flux};
