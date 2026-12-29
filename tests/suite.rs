//! The integration tests as one program: `cargo test --test suite`, or one
//! file of them with `cargo test --test suite convergence_test::`.
//!
//! Cargo makes a program of every file in `tests/` unless told not to
//! (`autotests = false` in `Cargo.toml`), and each of them compiled the
//! kernels it uses anew: a file of 60 lines took a minute at the `ci` profile.
//! A new test file is a `mod` line here or in `tests/cases.rs`, whose tests
//! run case files. `allocation_test` is a program of its own, for its global
//! allocator.

mod cage_drag_test;
mod convergence_test;
mod conveyance_test;
mod curvilinear_2d_test;
mod curvilinear_3d_test;
mod gmsh_mesh_test;
mod harmonic_analysis_test;
mod linear_stability_test;
mod local_time_stepping_test;
mod nesting_test;
mod open_boundary_flather_test;
mod particle_connectivity_test;
mod particle_depth_drift_test;
mod particle_diffusivity_test;
mod particle_tracking_3d_test;
mod particle_tracking_test;
mod river_test;
mod shoal_stream_test;
mod sill_fjord_test;
mod station_currents_test;
mod swe_2d_test;
mod tidal_flat_test;
mod tide_gauge_validation_test;
mod validation_2d;
mod viscosity_test;
mod wave_coupling_test;
mod wave_model_test;
mod wet_dry_2d_test;
mod wet_dry_test;

/// A test file that no program names would never be compiled.
#[test]
fn every_test_file_is_in_a_program() {
    let tests = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    let programs = ["suite", "cases", "allocation_test"];
    let named: Vec<String> = programs
        .iter()
        .flat_map(|program| {
            let source = std::fs::read_to_string(tests.join(format!("{program}.rs"))).unwrap();
            let modules = source
                .lines()
                .filter_map(|line| line.strip_prefix("mod ")?.strip_suffix(';'));
            modules.map(str::to_owned).collect::<Vec<_>>()
        })
        .chain(programs.map(str::to_owned))
        .collect();
    for entry in std::fs::read_dir(&tests).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|extension| extension == "rs") {
            let name = path.file_stem().unwrap().to_str().unwrap();
            assert!(
                named.iter().any(|module| module == name),
                "tests/{name}.rs is in no test program: add `mod {name};` to tests/suite.rs"
            );
        }
    }
}
