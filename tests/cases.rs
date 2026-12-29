//! The tests that run case files (`dgcom::case`), as one program:
//! `cargo test --test cases`, or one file of them with
//! `cargo test --test cases case_patch_test::`. `tests/suite.rs` says why.

mod case_farm_test;
mod case_models_test;
mod case_particles_test;
mod case_patch_test;
mod case_test;
mod nest_in_run_test;
