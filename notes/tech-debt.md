# Tech debt and structure (P6)

## Priority 6: Tech Debt and Structure (`review-2026-09-25.md` §6.2)

- [x] **The per-type SSP-RK3 steppers are deleted (2026-12-24)**, with the last code that ran on them. `src/time/ssp_rk3{,_2d,_swe,_swe_2d}.rs` held four copies of one scheme, two of them with their own limiter and wet/dry dispatch (`SWETimeConfig`, `SWE2DTimeConfig`, `SWELimiterType`, `run_*_simulation`). Tests, `advection_1d` and `tide_gauge_validation` step with `SSPRK3` (`TimeIntegrator::step`), and so do four tests that had written the stages out by hand. `profile_cpu`, `quick_profile` and `high_res_benchmark` are one example on the runs' path, `profile_2d` (P2.6 has its figures).
- [x] **The 2D depth-averaged tracer path is deleted (2026-10-15)**, ≈ 5.6k lines: `TracerSolution2D`/`TracerState`/`ConservativeTracerState`, its RHS (`solver/rhs/tracer_2d.rs`), limiters (`solver/limiters/tracer_2d.rs`), fluxes (`flux/tracer_2d.rs`), sources (`source/tracer/`: the 2D baroclinic source, surface heat flux, `RiverTracerSource`, relaxation), the three `coupled_swe_tracer` steppers and `CoupledState2D`, `write_vtk_coupled`, the EOS's `density_from_tracers`, the whole-mesh `compute_br1_diffusion_rhs_2d`, `examples/norwegian_fjord.rs` and `tests/tracer_2d_test.rs`. It had no `Simulation` route (only the legacy stepper ran it), and T/S belong to the 3D model; depth-averaged baroclinic forcing is weak physics for fjords. This closed three open items that patched it: the limiter's element means without J (P1.3), the BR1 diffusion's whole-mesh arrays (P1.1) and porting `CoupledState2D` to `Integrable` (here). `TracerBounds` moved to the 3D limiter, `KuzminParameter2D` to the SWE limiters. A passive tracer for dissolved substances in 2D farm runs, if one is needed, is to be built on `Simulation` (fused stages, LTS) with the element kernels.
- [x] **One time loop (2026-12-24)**: "One time loop" below.
- [ ] Collapse the three limiter enums (the flux ones went with `Standard`, 2026-12-24).
- [ ] Prune ~200 root re-exports to a `prelude`; export `Simulation3D`.
- [ ] Error handling:
  - `SimulationResult` → `Result<SimulationStats, SimulationError>`;
  - reachable panics (`timeseries_reader.rs:198`, `geotiff.rs:239-245`);
  - library `eprintln!` in `tide_gauge.rs`.
- [ ] Feature-gate `tiff`/`shapefile`/`geo` behind `geodata`.
- [x] **`solver/simd/` is retired with the `Standard` formulation (2026-12-24)**: "One 2D discretization" below.
- [ ] faer 0.23's own pulp paths (everything except matmul) stop at AVX2 on stable; its matmul already uses AVX-512 through `private-gemm-x86`. faer 0.24's `nightly` feature is now just `pulp/x86-v4` and builds on stable. It only matters for setup-time solves (harmonic analysis, bathymetry fits, the test spectra), so upgrade when convenient, not for speed.
- [x] ~~`cargo clippy` reports 103 warnings (2026-10-07, Rust 1.98) and CI runs it without `-D warnings`.~~ Done 2026-10-09 (branch `chore/clippy-pass`): none in any feature set (none, `parallel`, `simd`, `parallel,simd`, default with NetCDF; `--all-targets`, 157 warnings and one error before). `needless_range_loop` and `too_many_arguments` are allowed crate-wide in `Cargo.toml` `[lints.clippy]` (the 79 per-site allows removed). CI runs `--all-targets -- -D warnings`. Two lessons from `cargo clippy --fix`: it sees one feature set, so it removed an import that other feature sets needed and left a `#[cfg]` hanging on the next item (`examples/high_res_benchmark.rs`); and it rewrote five `for v in &mut x { *v = c }` loops as `&mut x.fill(c);`. Check every feature set after it.
- [x] ~~Build the `netcdf` feature in CI.~~ Done 2026-12-28: "NetCDF in CI" below.
- [ ] Characteristic-based limiting for the 2D SWE system (1D version exists but is dead code; was P2.4). Likely subsumed by P1.2.
- [x] ~~Consolidate the root markdown files into `docs/`.~~ Done 2026-10-10: `OUTLINE.md` → `docs/architecture.md`, `ACCURACY.md` → `docs/accuracy.md`, `REVIEW.md` → `notes/review-2026-09-25.md`; the outdated ones deleted (see CHANGELOG). Decide crate vs repo name; `dg-core`/`roms-rs` workspace split.
- Name settled 2026-11-07: **DGCOM**, the Discontinuous Galerkin Coastal Ocean Model. The crate `dg-rs` became `dgcom`. The repo `roms-rs` is renamed to match; GitHub redirects the old URLs.
  - Why not "roms-rs" (or "RUOMS"): either reads as a Rust port of ROMS, which this is not. ROMS uses finite differences on a structured grid; this model uses DG on unstructured meshes and follows ROMS only in its 3D recipe.
  - DGCOM has the same shape as FVCOM (method + ocean model), so modellers read it at once.
  - Checked candidates: DGOM is taken by an existing DG ocean model repo (`zhoubing34/DGOM`); the crate `strom` is taken; DGCOM was free on crates.io and on GitHub.
  - Unchanged on purpose: the binary magic numbers (`DGRST2D`, `DGSNAP`, `DGPART`), so old restarts and snapshots still load; the conda environment `roms-rs` in the setup docs; the viewer package `dg-viz`.

## One 2D discretization (P6, 2026-12-24)

`Standard` was the collocated DG form: `D_r(J∇r·F) + D_s(J∇s·F)` of the nodal fluxes, a choice of Roe, HLL or Rusanov between elements, the bed's slope as a source term. Every case and the 3D model ran `WetDry`; `Standard` stayed as the builder's default for a flat bed without wetting and drying, and the 2D gates ran on it.

- **Why it went.** With a bed it was not balanced beyond degree p/2 (2.5 m²/s² at rest on the smooth P2 bed of `docs/accuracy.md`), so it came with hydrostatic reconstruction, `linearize` and cell averages; a shoreline lake settled into a spurious circulation; and nothing bounds its entropy. Its kernels were a second copy of every loop of the split form, with a metric form of its own in the 3D layers.
- **One default, `WetDry`.** In a fully wet element it is flux differencing as `EntropyStable` is, with the positive HLLC flux at the faces, and it is what every run takes. A default that depends on the bed or on the wet/dry switch means a test and a run can differ without either saying so.
- **Rotation has one door**, `CoriolisSource2D`. `ShallowWater2D` held `f0` and `beta` too, which only `compute_rhs_swe_2d` read behind `with_coriolis(true)`: an equation with rotation given to `PhysicsBuilder::swe_2d` ran without it.
- **What the gates became.** The flux functions' tests hold `hydrostatic_hll` and `hydrostatic_hllc` (consistency, conservation, upwinding, the mirror); the comparison of fluxes on a smooth wave compares the formulations.

## One time loop (P6, 2026-12-24)

`Simulation` and `Simulation3D` each had a loop of their own: when to stop, where to land, when to call back, what to report. They had drifted apart in four places, and each difference was a defect of one of them:

| | `Simulation` | `Simulation3D` | Now |
|---|---|---|---|
| Callback interval | exact, `t_start + k·interval` | the first step past the interval since the last call, so it drifted | exact |
| Reported step range | the bounds' | the shortened steps too | the bounds' |
| A step of zero or NaN | zero ran for ever; NaN took `dt_max` | the run fails | the run fails |
| Landing on multiples of model time | no | `with_landing_interval` | in the loop |

`src/simulation/time_loop.rs` holds the loop, and a `TimeStepper` is one model's step: its length towards the next landing, the step, and what is wrong with the state after it. `gpu/`'s models go through the same two runners, so they take the loop with no change of their own.

**Runs keep their bits.** The tidal channel by the commit before both P6 changes and by the one after, 2D and 3D, on global steps (6 h) and on three levels of local time steps (6 h and 4 h, the 3D cap at 700 s): the snapshots are the same bytes after the header's build line. The 3D run on levels reports its step as 700 s, the cap, where it reported the 600 s it was cut to.

**Left different on purpose:** how the steps to a landing are cut. A 3D run and a 2D run on local time steps take equal steps to it; a 2D run on global steps takes whole ones and a short last one. Equal steps there would change every 2D run's bits and save no step.

## Unknown command-line options (P6)

- [x] **Examples refuse options they do not read (2026-10-29).** On 2026-10-25 a `froya_real_data` binary built before `site=`/`nu=` existed ran a farm sweep as plain tides: its parser looked up the keys it knew in a `HashMap` and never looked at the rest. `examples/common/arguments.rs` (`Arguments`) records every key a parser asks for, given or not, and `refuse_unread` errors on the others once the parser is done ("unknown or unused option(s): spinup_hous ..."). `froya_real_data` (with `FarmOptions::parse`), `farm_3d` and `local_time_stepping_farm` use it. The farm's keys count as read only when `site=` is given, so `farm_control=0.1` without a site is refused. Bare words are kept as flags (`wind`), so a misspelt bare flag is refused too; `farm_3d` and `local_time_stepping_farm` dropped them before. Every top-level key in the command lines recorded in `notes/`, `docs/` and `scripts/` parses (the `around=`, `dump=`, `perturb=`, `export=` there are `debug_3d=` fields). Still to port: `wave_growth`, `norkyst_boundary_tides`, `tide_gauge_fit` and `common/dap.rs`'s users (TODO P6).

## Norway out of the core: presets and station lists (2026-11-10, issue #219)

The first two parts of issue #219 (part of #221, the coast-agnostic core). No numerics changed.

- **Presets deleted:** `CoriolisSource2D::norwegian_coast`/`norwegian_coast_beta`, `ShallowWater2D::norwegian_coast`, `WindStress2D::norwegian_winter_storm`/`norwegian_summer`, `AtmosphericPressure2D::norwegian_winter_storm`/`severe_storm`, `SillOverflow2D::norwegian_sill`, `SillWithFriction::norwegian_fjord`, `StraitFriction2D::norwegian_strait` and `TracerBounds::norwegian_coast`. Only the two benches called one (`norwegian_coast`, now `f_plane(1.2e-4)`, the same number); the rest had their own unit tests as their only callers.
- **Named by what they are:** `CoriolisSource2D::f_plane_at_latitude(φ)` (new, beside `beta_plane_at_latitude`; the issue assumed an `at_latitude` that did not exist), `TidalPotential::cartesian(constituents, lon°, lat°)` (was `norwegian_coast`, fixed at 5°E 60°N) and `HarmonicAnalysis::monthly()` (was `norwegian_coast`: M2, S2, N2, K1, O1 with P1 inferred, which is what a month resolves anywhere).
- **Station lists are files:** `analysis::tide_gauge::norwegian_stations` (ten gauges at two-decimal positions: Heimsjø and Bodø ≈ 0.5 km off, Bergen 0.9 km) and `analysis::adcp::norwegian_stations` (four invented "example" moorings) are gone. `io::read_tide_gauge_stations` reads a CSV by its header (`name`, `lat`, `lon`, optional `code`); `scripts/norkyst_tide_gauges.csv` (Kartverket's 17 gauges) is the Norwegian list and is read by a test. This closes P3.1's "fix the approximate `norwegian_stations` positions". The file stays under `scripts/` because three scripts read it there and `data/` is git-ignored.
- **Docs:** the README and `CLAUDE.md` present Norway as the first validation.

**Done 2026-12-24: the bed's levels are the case's own tide (P8.12, the rest of #219).** Three keys held Mausund's tide as the default of every case: `[bathymetry.slopes_3d] pond_low_water_m` −1.43 and `high_water_m` 2, and `[bathymetry] wall_low_water_m` −2.
- **One key in their place:** `[bathymetry] water_levels_m = [lowest, highest]`, read by `lower_wall_land`, `raise_cliffs` and `fill_ponds`. Left out, it is the tide at the open boundaries: ± the sum of the amplitudes (`TidalAtlas::largest_amplitude_sum`, `Tide::amplitude_sum` about its `mean_m`), of the largest over the `[[boundary]]` entries, rounded up to the centimetre. The atlases are taken as the run forces with them, a parent's (`boundary.nesting.atlas`) too, corrections and gauge included. All the case's boundaries count in a patch, those it cuts away too, so its bed stays the whole run's.
- **Without such a tide it is an error** that names the key and the treatments that need it (`still`, `series`, `[boundary.run]`, a nest without an atlas). A child run nested in a run states its parent's levels.
- **The boundary's tide is not the inner sea's.** Chiloé's basin turns a 2 m range at its mouth into 7 m. So a finished run is warned when its water, where it is at least 1 m deep, went more than a thin column beyond the levels at its outputs (`WaterReached`, `src/case/run.rs`): this covers a basin's amplification, a surge and a parent's ζ, which no atlas gives. Levels given narrower than the boundary's tide are warned of before the run, as `default_3d_bed_tide_warning` did for the defaults, and so is a raster's `land_elevation_m` no higher than the highest water.
- **The shipped cases keep their bits:** the eleven Frøya and Bodø cases with a 3D bed state `[-1.43, 2.0]`, the levels their runs were made with. Bodø's are Mausund's too (its chart datum is −1.69 m), which its case files now say. `cases/chiloe/tide_3d.toml` states ±4 m, so its bed changes (a cost case, no result hangs on it; not run here).
- **Left as defaults:** `free_depth_m` 19 and `cliff_depth_m` 20 are the scheme's calibration under a pycnocline between 11 and 19 m (`ElementSlopeBound`), not a coast's tide. The run's note says what 19 m stands for. They go, or are recalibrated, with P1.3's unsmoothed bed; `land_elevation_m` 5 is checked against the highest water instead.
- **Old outputs:** every `case.resolved.toml` before this holds `wall_low_water_m`, which this build does not read. `dgcom score` and `dgcom farm` compared such cases as written already. A restart was refused outright, so it is compared as written too: the removed keys are named, and `restart.changes=["bathymetry.wall_low_water_m"]` (or `["bathymetry"]`) lets them go; the restart's hash of the mesh and bed still guards a resumed run.
- Gates: `the_beds_water_levels_are_the_cases_own_tide`, `a_bed_treated_between_water_levels_needs_them_or_a_tide`, `water_beyond_the_beds_levels_is_warned_of`, `a_restart_of_a_case_with_keys_since_removed_is_compared_as_written`, `a_3d_run_on_a_raster_bed_takes_the_3d_bed_by_default`.

**Noticed:** `SillOverflow2D`, `SillWithFriction`, `SillDetector`, `StraitFriction2D` and `TidalPotential` have no caller in the case layer, the simulation runners, the examples, tests or benches (`TODO.md` P6). The module docs of `source/swe_2d/{coriolis,tidal,wind}.rs`, `source/boundary/{sill,strait}.rs` and `equations/shallow_water_2d.rs` still carry "Norwegian coast context" paragraphs as worked numbers; they are examples, left in place.

**Done 2026-11-16: the code without callers is deleted** (2,201 lines). `LandMask2D` and `LandMaskStatistics` (`mesh/data/land_mask.rs`; the coastline meshes are water only, and `BedRaster` keeps its own private mask); `SillOverflow2D`, `SillWithFriction`, `SillDetector` (`source/boundary/sill.rs`, with `gentle_sill`, `steep_sill`); `StraitFriction2D`, `rectangular_strait`, `tapered_strait`, `bathymetry_based_width` (`source/boundary/strait.rs`, with `narrow_sound`) and `ManningFriction2D::fjord`, whose only caller was a strait test; `TidalPotential` and `TidalPotentialConstituent` (`source/swe_2d/tidal.rs`); `TidalConstituent::with_nodal_correction` and `tides::correct_amplitude_phase`, which froze `f` and `u` into a constituent (the `tides` docs now point at `NodalDrift`). None had a caller in the library, the examples, tests, benches, `viz/` or `gpu/` (`cargo check --all-targets`). A case that needs the equilibrium tide in a large domain, or a sill's hydraulic control, builds them on `SourceTerm2D` with a case and a gate.

**Review follow-up (2026-11-12, PR #232).**
- `examples/tide_gauge_validation.rs` reads its gauges' positions from `scripts/norkyst_tide_gauges.csv`, so the reader has a caller outside its tests; its root re-export is gone (`dgcom::io::read_tide_gauge_stations`). The example's tidal constants stay in the example: they are illustrative, not Kartverket's.
- The reader refuses rows whose field count differs from the header's (an unquoted comma in a name used to shift the columns), empty names, longitudes outside ±180 and non-numbers (reported as such, not as out of range), and skips a UTF-8 byte-order mark.
- `TidalPotential::cartesian` converts with `x * PI / 180`, as the deleted preset did, not `to_radians`, which can differ in the last bit.
- The `CoriolisSource2D` doctest asserts its source terms (the comment still had the 1.2e-4 preset's numbers).

## One program of the test files (P6, 2026-12-29)

CI's `test` job built for 10 of its 16.5 min on PR #343, with the dependencies cached. Cargo made a program of each of the 36 files in `tests/`, and each compiled anew the kernels it takes from the crate (they are generic or inlined): `wet_dry_test.rs` has 62 lines, `allocation_test.rs` 118, and the second took 57 s and 1.5 GB by itself. `cargo nextest run` also built the 31 examples, which clippy's `--all-targets` compiles anyway.

- **Now three programs:** `tests/suite.rs`, `tests/cases.rs` (the tests that run case files) and `allocation_test` (its global allocator). The files stayed where they were, as modules. The `test` job takes `--tests`, which leaves the examples out.
- **The build, by CI's flags on a 4-core container with the dependencies built:** 14 min 42 s → 6 min 40 s. Of the core time before, the 36 programs had 1304 s, the unit tests 528, the examples 443 and the library 164; now the programs have 354.
- **What is left is the crate's own unit tests**, one program of about 1600 tests: 400 s and 9 GB of memory. The suite takes 4 GB beside it; 3.4 GB of 15 stayed free.
- **A test's name has its file in it** (`convergence_test::test_convergence_p3`): `.config/nextest.toml` lists the slow gates so. `cargo test --test suite convergence_test::` runs one file.
- **What it costs:** running one file after an edit of the crate's kernels waits for the whole suite's build, 216 s against 107 for `convergence_test` alone (`ci` profile, incremental, four cores; a first build 247 s against 138). After an edit of a test it is 7 s against 5. Every file together was 36 such programs.
- `every_test_file_is_in_a_program` fails for a file in `tests/` that no program names; Cargo would skip it without a word.

**The build script compiled the crate anew when nothing had changed** (found while timing this: the same command twice built for 400 s twice). `build.rs` stamps the commit into the crate and watched git's index, which `git status` rewrites, an editor's too; and `packed-refs`, which a fresh clone or a worktree may not have where it looked: a watched file that is not there counts as changed in every build. It watches HEAD, its log, its ref and `packed-refs` where they are, if they are, and asks git without taking the index's lock. On a small crate with the same script, 18 steps (repeats, `git status`, staging, commits, an amend, packed refs, a checkout, a worktree): the old one compiled at every step, the new one only after a commit, a checkout or an edit, with the right stamp each time.

## NetCDF in CI (P6, 2026-12-28)

CI built the crate without NetCDF, which the default features have, so 29 tests ran only where someone ran `cargo test` at home: 22 unit tests of the readers and the writer (`io::netcdf_read`, `netcdf_io`, `river_forcing`, `wave_spectra`) and 7 of `tests/case_test.rs` (the nested channel, the bed blended to the parent's, the weather, a river in 3D). What seven examples do with NorKyst's and MET's files was compiled nowhere. PR #342 showed the other side of it: the author's clippy, with NetCDF, passed what CI's refused.

- **The job** (`netcdf` in `.github/workflows/ci.yml`): Ubuntu's own HDF5 and netCDF packages, clippy on the default features with every example, the unit tests of `io`, `case` and `boundary`, and `case_test`. Its steps took 16 min from nothing on a 4-core container (clippy 1.7, the unit tests 12.2, `case_test` 2.4), nearly all of it building: the tests themselves run in 35 s. With the dependencies built, as CI's cache has them, the two test programs build in 4 min.
- **What it leaves out:** the rest of the suite, which has nothing behind the feature and runs in the `test` job. A test behind `cfg(feature = "netcdf")` elsewhere would not run: put it in one of those modules or extend the job.
- **Ubuntu is pinned to 24.04** (HDF5 1.10.10, netCDF 4.9.2, what the tests have been run with). `ubuntu-latest` is 26.04 by now, with HDF5 1.14.6 and netCDF 4.9.3: the build scripts seem to take both (read, not tried).
- **`netcdf/static` was the plan** (~5.5 min to build both libraries from source); the packages install in seconds.

## Out of TODO.md (2026-11-15)

The triage of 2026-11-15 (`notes/overview.md`) kept in `TODO.md` what is on the path to farm-site currents with a measured error on any coast, and the known defects of the runs made at farm depths. The lines below left it, verbatim. A folded line is part of a line there now (its context). A parked line comes back when a run, a measurement or a user asks for it. A dropped line is not to be done, for the reason after it. New opportunities in this area go under Parked.

### Folded

- **P6** `LandMask2D` has no users left (only `lib.rs`/`mesh` re-export it; the coastline meshes are water only): delete the type, or give it a caller (`notes/inputs-forcing.md` 2026-11-05). *(Folded 2026-11-15 into `TODO.md`'s P6 the code without callers.)*
- **P6** Move `profile_cpu`, `quick_profile` and `high_res_benchmark` off `ssp_rk3_swe_2d`/`SWE2DTimeConfig` onto `Simulation` + `SWEPhysics2D` (precondition for the next item). *(Folded 2026-11-15 into `TODO.md`'s P6 the legacy 2D paths.)* *(Done 2026-12-24.)*
- **P6** Delete the legacy integrators (`ssp_rk3*.rs`, `burn_ssp_rk3.rs`; the `coupled_swe_tracer` ones went with the 2D tracers, 2026-10-15); one time loop with `Simulation3D::run_with_callback` folded in, landing callbacks exactly (they drift today: 300 s asked, 316 s apart; `Simulation3D::with_landing_interval` lands steps on an interval since 2026-10-19, `froya_real_data` on its snapshot times). *(Folded 2026-11-15 into `TODO.md`'s P6 the legacy 2D paths.)* *(Done 2026-12-24.)*
- **P6** `SillOverflow2D`/`SillWithFriction`/`SillDetector`, `StraitFriction2D` and `TidalPotential` have no caller outside their own tests (≈ 1,800 lines with their presets `gentle_sill`, `steep_sill`, `narrow_sound`, `ManningFriction2D::fjord`): delete them, or gate each on a case that needs it (`notes/tech-debt.md`). *(Folded 2026-11-15 into `TODO.md`'s P6 the code without callers.)*
- **P6** Retire the mostly dead `solver/simd/` with the `Standard` kernel (P1.2). *(Folded 2026-11-15 into `TODO.md`'s P6 the legacy 2D paths.)* *(Done 2026-12-24.)*
- **P6** `TidalConstituent::with_nodal_correction` and `tides::correct_amplitude_phase` bake a correction held constant into a constituent (tests and the `tides` docs only): delete them, or build on `NodalDrift`, so no forcing path freezes `f`, `u` again (P1.5, 2026-10-28). *(Folded 2026-11-15 into `TODO.md`'s P6 the code without callers.)*

### Parked

- **P6** `MetricForm::Conservative` has no run since `Standard` went (2026-12-24): only gates of `baroclinic.rs`, `tests/curvilinear_3d_test.rs` and `gpu/` take it on general quadrilaterals. Delete the enum with the device's cases. The conservative operator itself stays: it is the averaged one on parallelograms, and cheaper (`MetricForm::averaged_on`).
- **P6** `tests/allocation_test.rs`, `simulation_steps_do_not_allocate_state_sized_buffers`, depends on the machine's load (2026-12-10, found on PR #317's branch, whose change is in 3D code the test does not run). In the full PR tier beside an 8-thread run and a device build it failed twice with the same numbers (`Standard`: the 20-step run 1,105,580 B where it is 940,208 B alone, so 18,265 B a warm step for 1,728 B: 165 kB more, the size of a thread's workspace first used in the longer of the two runs), and it passed alone six times of six, under `cargo test` and under nextest. Warm the pool on every thread before counting (a `rayon::broadcast` of one step's work), or count on a pool of one thread.
- **P6** `GriddedAtmosphere2D::split_for_3d` and its other configuration panic once the atmosphere is cloned (`inner_mut`); a case's domain has to split it before anything else holds it. Keep the switches (wind, pressure) per handle instead of in the shared `Inner`, so one sampled weather serves the 2D module, the columns, the waves and the boundary's level without an order to build them in.
- **P6** Consider `--features netcdf/static` as the documented alternative to conda on Windows: it builds HDF5 and netCDF-C from source with CMake (verified on Windows 2026-09-25, ~5.5 min cold, cached afterwards).
- **P6** Collapse duplicate config types: the three limiter enums, `HorizontalViscosity2D`/`3D` (differ only by `h_min`).
- **P6** Error handling: `SimulationResult` → `Result<SimulationStats, SimulationError>`; reachable panics (`timeseries_reader.rs:198`, `geotiff.rs:239-245`); library `eprintln!` in `tide_gauge.rs`.
- **P6** Prune ~200 root re-exports to a `prelude`; export `Simulation3D`.
- **P6** Feature-gate `tiff`/`shapefile`/`geo` behind `geodata`.
- **P6** The other examples still ignore options they do not read: `wave_growth` (its `fetch` reads keys during the run), `norkyst_boundary_tides`, `tide_gauge_fit` and `common/dap.rs`'s `arguments()` (whose users also drop bare flags). Move them onto `common/arguments.rs` (`Arguments::refuse_unread` after the last read). Its unit tests run only with `cargo test --example <name>`, not in CI.
- **P6** Decide whether to split the DG core from the ocean model into a workspace (the name is settled: `dgcom`, 2026-11-07).
- **P6** `Hydrostatic3D`'s configuration is 20 public fields and 23 consuming `with_*` builders, so it can change between steps while caches assume it fixed (the kept advection of `G` since 2026-10-16, keyed on the state only): make it private once built, or invalidate the caches on change.
- **P6** One test-support constructor for a distorted quadrilateral mesh: eight test modules have their own `distorted_mesh` (`operators/geometric.rs`, `bathymetry_2d.rs`, `point_locator.rs`, `particles/walk.rs`, `solver/probe.rs`, `tests/cage_drag_test.rs`, `tests/curvilinear_3d_test.rs`, `tests/particle_tracking_test.rs`), and `transport_3d.rs`'s kernel gate a ninth inline.
- **P6** The coastline-day bench as a script (`scripts/`): alternating A/B pairs from the 6 h restart with `DG_PROFILE=1`, and the byte comparison of two runs' restart files for bit-for-bit claims; each perf pass rebuilds it in a scratchpad.

### Dropped

- **P6** Characteristic-based limiting for 2D SWE (likely subsumed by P1.2). *(Dropped 2026-11-15: subsumed by P1.2.)*
- **P6** Low priority: faer 0.23 → 0.24 (setup-time solves only). *(Dropped 2026-11-15: low priority, as the line says.)*
