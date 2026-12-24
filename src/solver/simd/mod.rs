//! Kernels of the collocated form (`SWEFormulation2D::Standard`), scalar and
//! SIMD. The split forms' are `solver::rhs::swe_2d_split_form_batch`'s.

mod kernels;

pub use kernels::{apply_diff_matrix_scalar, apply_lift_scalar, coriolis_source_scalar};

#[cfg(feature = "simd")]
pub use kernels::{apply_diff_matrix, apply_lift, coriolis_source};
