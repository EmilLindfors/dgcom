//! Mesh I/O functionality.
//!
//! This module provides reading and writing of mesh files:
//! - [`read_gmsh_mesh`], [`parse_gmsh_mesh`], [`write_gmsh_mesh`]: Gmsh MSH 4.1 and 2.2
//! - [`parse_patch_fixture`], [`patch_fixture_text`]: a patch of a mesh with
//!   its bed as text, the fixtures of the 3D gates

mod gmsh;
mod patch;

pub use gmsh::{GmshError, parse_gmsh_mesh, read_gmsh_mesh, write_gmsh_mesh};
pub use patch::{PatchFixtureError, parse_patch_fixture, patch_fixture_text};
