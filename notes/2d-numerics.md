# 2D numerics: RHS kernel, well-balanced/positivity DGSEM, gating tests (P1.1, P1.2, P1.7)

## Priority 1: A Correct 2D Barotropic Tide Model (`review-2026-09-25.md` §1, §4, §7 Phase A)

### P1.1 Non-allocating RHS and one kernel — DONE for the `Simulation` path
- [x] `compute_rhs_into(&self, state, t, out: &mut S)` plus a workspace-owning integrator. Today the production stepper allocates ~33 full-field arrays per step (`review-2026-09-25.md` §5.3).
  - Done: `PhysicsModule::compute_rhs_into`, `TimeIntegrator::step_with_workspace` + `StageWorkspace` (the only method an integrator implements), buffer-reusing `clone_from` for the SoA solutions. A warm `Simulation` step allocates 0 B (`tests/allocation_test.rs`; was 1.3 MB per step at 24² P3).
- [x] Unify the serial (`swe_2d.rs:318-563`) and parallel (`:775-1110`) RHS into one per-element kernel. `iter` vs `par_iter` should be the only difference.
  - Done: `SWE2DRhsKernel`; bitwise serial = parallel; per-thread cached, padded scratch. Parallel RHS 1.2–1.7× faster with `_into` (false sharing between cached workspaces cost ~25 % until padded).
- [x] Route the `Simulation`/`SWEPhysics2D` path through the parallel kernel (`builder.rs:99`).
- [ ] Remaining allocations: the limiters allocate the cell-average and vertex-bound `Vec`s every stage (P2.3); (the 2D tracer's whole-mesh BR1 diffusion went with the 2D tracers, 2026-10-15); the legacy `ssp_rk3_swe_2d` stepper used by the examples still clones stages (P6: move the examples to `Simulation`); `DGSolution1D`/`DGSolution2D`/`Solution3D` use the allocating default `clone_from`, and `Simulation3D`/mode splitting do not use the stage workspace (P4.1).
- [ ] Use the new split to specialise hot paths without duplicating them again: e.g. a `const N` (order) generic kernel for the fixed-size matrix products, and skipping the `reference_to_physical` + `SourceContext2D` build for sources that need neither (P2.2).

### P1.2 Well-balanced, entropy-stable, positivity-preserving DGSEM
- [x] Flux-differencing volume term with the Wintermeyer et al. (2017) two-point flux and the g·hᵢ(DB)ᵢ term. It is exactly well-balanced for any nodal B (including face-discontinuous B), conservative, and fixes GLL aliasing.
  - Done ([PR #5](https://github.com/EmilLindfors/roms-rs/pull/5)): opt-in via `SWEFormulation2D::EntropyStable` (`EntropyConservative` for verification). Exact mass conservation, entropy conserved/dissipated to round-off, P2/P3 convergence 3.06/4.00 on a nonlinear manufactured solution with bathymetry.
  - Follow-up done: `examples/froya_real_data.rs` uses nodal B and `WetDry`.
- [x] Wet/dry and positivity: Zhang–Shu towards h ≥ 0 (not h_min), Kurganov–Petrova velocity desingularization below `h_dry` (1 mm). Done for the collocated (`Standard`) formulation (`solver/algorithms/wetting_drying.rs`, `limiters/swe_2d.rs`). Gates in `tests/wet_dry_2d_test.rs`: Ritter dry dam break (L1 1.5 %, first order), Thacker's paraboloid (L1 7.4 % after one period, was 9.2 %), shoreline lake at rest (|u| < 0.06 m/s where h > 1 cm, was up to the 20 m/s cap). All conserve mass to round-off with h ≥ 0.
- [x] **Shoreline well-balancing and wet/dry for the split form: `SWEFormulation2D::WetDry`.** HLL on Audusse-reconstructed states at faces, flux differencing in wet elements, and subcell finite volumes with the same flux in partially dry elements.
  - A shoreline lake at rest is kept to round-off (P1–P4, smooth/rough beds; the P1.7 gate `lake_at_rest_with_shoreline_is_exact` passes).
  - Fully wet it keeps N+1 (P2 3.06, P3 4.02) and dissipates energy.
  - `Standard` is still not balanced in partially dry elements: on a 2 % beach it settles into a stationary circulation of ≈ 5 cm/s where h > 1 cm, and 1–4 m/s in the film.
- [x] **`WetDry` accuracy on moving shorelines.** Every element the shoreline crosses uses subcell FV, which was first order: 4.8 % on Thacker (P2, 40²) against 1.3 % for `Standard`.
  - Done: a second-order subcell reconstruction of h, η, u, v. It uses a monotonized-central limiter on the non-uniform GLL subcells, end-subcell slopes from the adjacent element, and the Audusse second-order bed term.
    - It stays well-balanced at shorelines and keeps h ≥ 0 at faces.
    - With subcells forced everywhere it converges at second order (P1–P3 ≈ 1.9).
    - Thacker at 40²: P1 3.2 %, P2 1.2 %, P3 0.9 %, P4 0.7 %, against `Standard` 10 / 1.3 / 1.8 / 2.3 %.
  - Also fixed: HLL returns zero, pressure included, when both reconstructed depths are below `h_min`; the hydrostatic correction now supplies all of ½g h².
  - [ ] End subcells on physical boundaries (no neighbour element) stay first order. Take the outer slope neighbour from the boundary condition (mirror the interior node for walls). (Note 2026-09-28: a mirrored node makes h, η and the tangential velocity even across the wall, so the MC limiter gives them zero slope and only the normal velocity gains a slope; η stays first order, and with Coriolis ∂η/∂n = −f u_t/g ≠ 0 at a wall. One-sided slopes (node 0 to node 1, bounded because the subcell face lies between them) would be second order but break the balance argument at a dry end node, whose face depth must stay zero: use them only where the end node and its neighbour are wet.)
  - [ ] `outer_nodes` scales the neighbour's node distance by the affine element heights normal to the face. Revisit with per-node isoparametric factors (P1.3).
  - [ ] Any node below `h_dry` switches the whole element to subcells. Convex DG/FV blending (Hennemann–Gassner) could keep DG in the wet part, but it needs a DG part that is balanced with dry nodes present. Lower priority now that the subcells are second order.
  - [x] `WetDry` is now the default for wet/dry runs in `SWEPhysics2DBuilder`. `Standard` stays available via `with_formulation`, and `SWE2DRhsConfig` still defaults to it.
  - [ ] Retire the `Standard` wet/dry path (hydrostatic reconstruction + `BathymetrySource2D` in partially dry elements) together with the cell-average workarounds (below), once the legacy `ssp_rk3_swe_2d` users (Frøya, P6) are on `Simulation`.
- [ ] Guide the choice of `h_dry`. It should be about 1e-4 of the characteristic depth: the 1 mm default suits field scale, but it dominates the error of the 0.1 m Thacker case (7.4 % vs 4.5 %). Consider deriving it from the bathymetry range, or making it relative.
- [ ] The Chen–Noelle (2017) reconstruction instead of Audusse. It is more accurate for bed steps larger than the depth (thin films on steep subcell beds, e.g. fjord walls); it changes only B* and h* (`b* = min(max B, min η)`, `h* = min(η − b*, h)`).
- [ ] Dry fronts lag: in the Ritter test the h = 1 mm front is at 71.5 m instead of 79.8 m (P2, 1 m elements; the same on `main`). It moves only to 73 m at 0.5 m resolution, or 75 m with h_dry = 1e-5. The thin-layer relaxation plays no role. Suspects: strict Kuzmin at the front, and zeroing the momentum of elements with mean < h_dry. Revisit with η-based limiting.
- [ ] Positivity alone does not control a dry front: without a slope limiter, P1/P2 dam breaks shed a thin film that runs ahead at the 20 m/s velocity cap. Partially dry cells need limiting (next item).
- [ ] Limit η (and velocities or characteristic variables), not h, with a troubled-cell indicator (TVB-M/KXRCF). Limit h only in partially dry cells (Vater et al. 2019).
  - Today, strict Kuzmin on h with cell-average B collapses sloping elements to P0 on every flood/ebb half-cycle.
- [x] The positivity CFL is enforced: `PhysicsModule::max_cfl`, applied by `Simulation`; `SWEPhysics2D` reports `positivity_cfl_swe_2d(N)` when it has wetting/drying. Roe with wetting/drying prints a warning at build time.
- [x] Negative-mean elements are counted, not hidden: the positivity limiters and wet/dry correction return the count; `SWEPhysics2D::negative_depth_clips`.
- [x] Point-implicit friction in every RK stage (`TimeIntegrator::step_with_relaxation`, `BottomFriction2D`, `SWEPhysics2DBuilder::with_implicit_friction`). It keeps friction balances exact for any dt, is L-stable, and is first order in the friction term (13–32 % above the exact decay at dt·Λ ≈ 3; explicit flips the sign there).
  - [x] `SpatiallyVaryingManning2D` did not implement `BottomFriction2D`: the rate needs the node position. Done 2026-09-28: it holds g·n² per node (`new` from n(x, y) at the nodes, `from_nodal` from values), `damping_rate` takes the node index, and the damping checks the field against the mesh. Its explicit source goes through `add_element` only (`evaluate` has no node index and panics).
    - [ ] A roughness map from data (sediment type or a calibrated n per region, e.g. lower n over deep rock, higher over tidal flats), projected onto the nodes like the bed (`Bathymetry2D::project`). Frøya runs n = 0.025 everywhere, and friction is one of the phase suspects at Mausund (P3.1).
  - [ ] A second-order IMEX treatment (e.g. an SSP IMEX-RK) if the friction term's first-order error matters in shallow tidal flats.
- [x] The dt-dependent wet/dry momentum damping is gone. It is replaced by the point-implicit thin-layer relaxation r(h) = (h_dry/h − 1)²/τ, which is zero at h ≥ h_dry.
- [x] HLL is the default flux for wet/dry runs in `SWEPhysics2DBuilder`. `SWE2DRhsConfig::new` still defaults to Roe (low-level API).
- [ ] Retire the cell-average/`linearize` workarounds: `WetDry` now covers wet/dry with nodal B.
- [x] `SWEPhysics2DBuilder` footgun (found 2026-09-30): `with_bathymetry` without wet/dry defaults to `Standard`, which gets the bed-slope force only from an explicit `BathymetrySource2D`. Without it a sloping bed pushes nothing: a lake at rest over a linear 20→10 m slope reaches η = +10 m at the shallow end within an hour (P2, 30 km channel). Default to `EntropyStable` when a bed is set and no source carries the slope, or refuse to build.
  - Done 2026-09-30: both. Without wet/dry, a bed that is not flat now defaults to `EntropyStable` unless a source carries the slope; an explicit `Standard` over such a bed without `BathymetrySource2D` panics at `build`. The channel stays at rest to round-off (`a_sloping_bed_is_balanced_by_default`). No example changes (the only affected one, `minimal_3d`, has a flat bed). One test relied on the trap: `several_levels_conserve_mass` (LTS) got its third level from the spurious flow; with the slope applied (either formulation) it has two.
  - [ ] The low-level `SWE2DRhsConfig::new` still defaults to `Standard` with no check; a `with_bathymetry` there could warn the same way.
- [x] Move `examples/froya_real_data.rs` off the legacy `SWE2DTimeConfig` (`H_MIN` = 5 m, land as a 5 m film, cell-averaged B). It now uses `Simulation` + `WetDry` (nodal B) + `with_wet_dry` + `with_implicit_friction` on a water-only mesh, with all four sides open.
- [x] `SWEPhysics2D::post_process` built a `LimiterContext2D` every stage, whose `new` computed `mesh.h_min()` serially (a sqrt per edge). No limiter read it: the field is gone (2026-09-26).

### P1.7 Gating tests (write first; most fail today)
- [x] Lake-at-rest with steep nodal B (e.g. 30→400 m), p = 1–4, serial and parallel: residual < 1e-10. Done 2026-09-28 (`tests/swe_2d_test.rs::test_lake_at_rest`: a slope from 30 to 400 m plus bumps, walls; `EntropyStable` and `WetDry` ≤ 1e-11 m²/s², serial = parallel bitwise; `Standard` with reconstruction 2.5–115 as the negative control).
- [x] Lake-at-rest with face-discontinuous B, and with wet/dry shorelines.
  - Face-discontinuous B: split forms, `test_lake_at_rest_any_nodal_bathymetry` (cell-averaged and rough beds, P1–P4).
  - Shorelines: `WetDry`, `test_wet_dry_lake_at_rest_with_shorelines` (RHS) and `tests/wet_dry_2d_test.rs::lake_at_rest_with_shoreline_is_exact` (100 s runs). `Standard` is bounded by `…_stays_near_rest`.
- [x] Mass conservation with discontinuous B and slope-correlated flow: split forms `test_mass_conservation`, `WetDry` with dry regions `test_wet_dry_mass_conservation_with_dry_regions`; `Standard` covered by the P0.13 tests.
- [x] Thacker parabolic bowl (dynamic wet/dry), planar SWASHES case: `thacker_planar_oscillation_converges_{standard,wet_dry}`. Both converge at ≈ 2nd order. Also the Ritter dry dam break, for both formulations.
- [x] Outgoing-pulse reflection < 1 %; delivered tidal amplitude: `tests/open_boundary_flather_test.rs` for all three fluxes and both split forms, plus oblique incidence and elevation-only forcing (P1.4).
- [ ] Nonlinear SWE convergence with bathymetry on curved meshes. Assert N+1: current thresholds 1.5/2.5 are below it (`tests/convergence_test.rs`).
- [x] Fix vacuous tests (2026-09-28):
  - `test_geostrophic_balance` passed with Coriolis removed: it put a linear η on a periodic mesh, whose 0.1 m seam swamped the 1e-3 Coriolis term. Now a periodic geostrophic jet (an exact nonlinear steady state): residual 3e-6 against the Coriolis term 6e-3, converging at 2.9 (P3); 6 h drift 1.1e-4 of the jet speed. Both checks have a no-Coriolis negative control (residual = the Coriolis term, drift 5e-2).
  - `tests/swe_2d_test.rs::test_lake_at_rest` used a flat bottom: now the steep-bed gate above.
  - The well-balanced tests use only linear B at p ≥ 2: they test the collocated `Standard` form, which is balanced only for such beds. Arbitrary nodal beds are covered for the split forms (`test_lake_at_rest_any_nodal_bathymetry`, the steep-bed gate), with `Standard` as the negative control.
  - "Multi-day stability" ran 316 s: renamed `test_long_run_mass_conservation`. A real one is `test_multi_day_tidal_run`: 3 days of M2 through an open boundary into a shoaling basin with Coriolis and implicit friction on `Simulation`; the last two cycles repeat to 5e-7 m (volume) and 1.4e-6 m (head η), and the head amplitude is the forcing's to 0.4 %. 13 s in debug.
  - `test_parallel_matches_serial` excluded bathymetry, boundaries and limiters: bathymetry and walls were already in (cases 2–3), limiters and wet/dry have their own (`test_parallel_limiters_match_serial`, `test_parallel_correction_matches_serial`); an open tidal boundary with all three formulations is added.
  - Also found: `test_standing_wave_period` timed the peaks of η at one node, 0.9 % off, under a 5 % tolerance, and skipped the check when it found fewer than two peaks. It now times the zero crossings of the cos(kx) mode amplitude: 3e-5, asserted to 1e-4.
  - [ ] `tests/swe_2d_test.rs` has three overlapping long-run conservation tests on the legacy stepper (`test_long_term_stability`, `test_long_time_conservation`, `test_long_run_mass_conservation`); merge them into one on `Simulation` when the examples and tests move off the legacy steppers (P6).

### Horizontal viscosity at the shoreline (found and fixed 2026-10-25)

The F.1 ν sweep at Kattholmen (`froya_real_data site=data/sites/14042.txt nu=10`, `notes/farm.md`) put water on land: within 2 h, η = +4.7 m on films of 2–20 cm at (−4.8, −0.9) km, running at 0.2–0.5 m/s. Element 8373 there is a cliff shore whose nodes span −0.55 to +4.64 m; at ν = 0.1 its land nodes stay dry and still (the wet node 0.02 m/s against 0.61 at ν = 10). At 5 h a 1.47 m/s current stood in 3 m of water 120 m from the farm's centre.

Cause: the BR1 viscous term (`solver/rhs/swe_2d_viscosity.rs`) ran in the shoreline (subcell) elements. Dry nodes entered the gradient with u = 0 and carried no stress (νh = 0), but the divergence at a dry node differentiates its wet neighbours' stress, so dry nodes got momentum, and the subcell update moved water with it.

Fix: viscosity on the water only. An element with a node shallower than the subcell depth (`WetDry`) or at or below `HorizontalViscosity2D::h_min` gets no viscous term; a face from a wet element toward it copies the wet side's velocity in the gradient (zero gradient) and passes no viscous flux, the pair that keeps BR1 dissipative (`diffusion_2d::br1_diffusion_element`, `R = I`), and conserves momentum. The BR1 helpers take a `coupled` neighbour predicate; the 3D viscosity (thin columns at rest, `viscosity_3d.rs`) passes `|_| true`. Gate `viscosity_keeps_off_the_shore` (a beach at ν = 10: no change in shoreline or dry elements, dissipative, no mass); it fails on the old kernel. The earlier Kattholmen run (ν = 1, 2026-10-24) used the old kernel; the sweep reruns it.

The shoreline elements now have no lateral momentum diffusion at all: their first-order subcells dissipate more than any ν in use.

Still open at large ν (the sweep, 2026-10-25): element 1183, 250 m north-west of the Kattholmen farm, has nodes from a −0.89 m bed to −19 m. Its shallow node is 0.29 m deep and still at 18 h. At 31 h it is 1.2 cm deep, above the 1 mm subcell depth, so the element is in the viscous domain, and that node is at the 20 m/s cap, its neighbours at 0.2–0.8 m/s. At ν = 1 the same element is still (≤ 0.014 m/s at 31 h), and the cages do not change it at ν = 10. Suspects: the velocity form's 1/h, which amplifies the viscous momentum at a 1 cm node, and the element moving in and out of the viscous domain as the node crosses the threshold between stages or LTS levels. Fix candidates: a viscous depth threshold scaled with ν (e.g. `h_min` ≈ ν Δt / Δx, or a fixed 0.1 m), or νh tapered to zero over a depth band instead of switched off. Not urgent at the chosen ν (0.1 m²/s), where the element is calm.

### Walled wet nodes keep their velocity (found 2026-10-11; the wall fixed 2026-10-15)

On the Frøya coastline day in 3D (`froya_real_data mesh=data/froya_coast.msh … tide3d=1 slopes3d=on cfl_3d=1`), element 7790 held a depth-mean ū of 3.3–3.8 m/s (4.2 m/s at the surface) from 5 to 10 h, through the whole ebb. It set the 3D step, at ≈ 1850 s wall per model hour against ≈ 820 without it.
- **Where.** Node P at (−1.395, −9.278) km, bed −25.5 m, is the middle node of the edge shared by elements 7790 and 7791.
  - The edge's corners are land (+2.72, +4.76 m).
  - The two centres are a 0.44 m sill (7790) and land (+2.79 m, 7791).
  - Below η ≈ −0.44 m, P is a one-node pond, connected to the sound only diagonally.
- **What happens.** P's two copies split by ≈ 0.6 m in η (7790's at +0.24, 7791's at −0.37, while the sound is at −0.88).
  - The velocity points almost exactly along the edge (5.6° off), into the dry corner.
  - η at P stays put for 5 h, so no water moves.
  - The jet dies at 10–11 h, when the flood reconnects P.
- **It is the 2D kernel's, not the 3D coupling.** The 2D model alone on the same bed (`slopes3d=on debug_3d=thin=1`, so the same 1 m smoothing threshold) has ū 1.94 m/s at P at 5 h. That run was stopped there (`output/froya_day/2d_thin1`).
  - The original 2D day (thin depth 0.1 m) has no jet. Its smoothing deepened the 7790 sill from 0.44 to 17.6 m, so P stayed connected.
- **Mechanism (suspected).** At a wet node beside a higher dry node, `hydrostatic_hll` makes h* = 0 on the wet side. The interface then carries only the pressure correction ½g h², whatever the node's velocity, so a walled node's velocity is never reflected or stopped; only bottom friction acts on it.
  - At 25 m depth, friction balances 3.7 m/s with a forcing of only ≈ 1.4e-3 m/s².
  - Two candidate sources of that forcing are still to be identified: an imbalance of the walled interfaces' metrics on a non-affine element, and the copies' η jump through the face.
- **Most ponds stay still.** Of the 23 ponds deeper than 5 m at η = −0.6 m, only P (and, more weakly, a 2.2 m pond at (−2.15, 6.61) km with 1.15 m/s, and one at (1.35, −0.89) km with 0.6 m/s) carries a current.
- **Fixed (2026-10-15): a wall where no water passes** (`wall_ram_pressure` in `solver/rhs/swe_2d_split_form.rs`, scalar and SIMD). The suspected mechanism was right: where both reconstructed depths are dry, Audusse's flux gives a wet side `½g h²` whatever its velocity.
  - Gate `a_walled_pond_stops_its_current` (`tests/wet_dry_2d_test.rs`): one 25 m node walled in by +2 m land, 1 m/s, no friction. Before, a pond at an element's centre or at a mid-edge node kept exactly 1.000 m/s for 600 s (a vertex pond already stopped); now all three are at round-off.
  - Brufau, Vázquez-Cendón & García-Navarro (2002): such an interface is a solid wall, and the HLL flux against the mirror state adds `h uₙ(2uₙ + c)` to the normal momentum flux (`uₙ` towards the wall). The sign matters per side: both fluxes are along m, so the wall lies along +m from side a and −m from side b; with one sign the two walls of a subcell cancelled and a vertex pond accelerated to 11 m/s.
  - The full mirror cost Thacker accuracy (WetDry P2 L1 depth error 5.67 % / 1.75 % at 16² / 32² before, 6.01 % / 1.98 % with it). Two restrictions take it back to 5.68 % / 1.71 %, with the ponds still stopped:
    - only against the flow (`uₙ > 0`): flow away from the wall would get the mirror's rarefaction `½g h² + c h uₙ`, holding a receding shoreline back (alone: 5.89 % / 1.98 %);
    - only a sill the flow cannot climb, weighted `w = max(0, 1 − (uₙ²/2g)/δ)` with `δ = B_face − η` the sill above the water: an advancing front lies within the velocity head of its dry neighbour (Thacker: 2.5 cm), a pond metres below its walls. It also keeps the flux continuous where `h*` crosses `h_min`.
  - Lake at rest, the dam break and the shoreline lake are unchanged; SIMD and scalar bit for bit (`test_batched_kernels_are_bit_for_bit`, whose rough shoreline has wet nodes moving against dry ones).
  - **Frøya, 2D on the 3D bed** (`slopes3d=on cliffs3d=off debug_3d=thin=1`, as `output/froya_day/2d_thin1`; `output/froya_day/2d_thin1_wall`): P carries 0.38 m/s at 5–7 h against 1.94 m/s at 5 h; the fastest current over 3 m deep is a real one (0.66 m/s at 37 m). The coastline at rest stays at 2.3e-11 m/s.
- **Still open: ponds that hold a current the wall does not stop.**
  - **P's copies stay apart.** In 7790 P stands at η = +0.16…+0.18 m (rising), in 7791 at −0.43, with the sound at −0.8. Its 0.38 m/s is almost normal to the shared face (−0.37 m/s into 7790): a steady exchange in which the copies' HLL jump term (−½λ[[h]], 0.6 m) balances the advective flux. 7790's copy lies 0.62 m above its interior sill node (bed −0.44 m, h 0.00–0.01), which should drain it within minutes and does not. Log the face and subcell mass fluxes at P from a snapshot state.
  - **A 2.2 m pond at (−2.153, 6.606) km** (elements 7586/9322, a mid-edge node, its copies within 1 cm) keeps 1.23 m/s at 5–7 h, unchanged by the wall: it flows south over a sill only 6 cm under its water (node 8 of 7586, bed −0.44 m), so it is not walled. A pond at (1.347, −0.887) km (8309–8312) went from 0.35 to 0.68 m/s. Whether these drain a perched flat for hours (physical) or circulate (not) is still to be seen.
  - The bed side (`notes/geometry-mesh.md` "Tidal ponds"): since 2026-10-15 `ponds3d` fills the ponds of up to one element's nodes over the tidal range, P and the 2.2 m pond among them. A 0.2 m film on +0.27 m land at (13.228, −4.318) km still runs at 0.8 m/s at the same η from 5 to 8 h: the kernel's part is open (TODO P1.2).
- **Tools.** The temporary snapshot tools `examples/tmp_snap_elem.rs` (one element over time, and the fastest deep nodes) and `examples/tmp_snap_ponds.rs` (ponds at a level, with their speeds) are uncommitted in the working tree.


### The velocity's jump (found and fixed on the shore elements 2026-12-23; F.5, P1.3)

HLL damps every jump of the state at the speed of the surface waves. For a stream of Froude number `Fr = |uₙ|/c`, `c = √(gh)`, its momentum flux holds `−½ h (c + uₙ²/c) Δuₙ` and `−½ h c Δu_t`: a viscosity of `½ c Δx` on the jumps of the velocity, 10³ m²/s at 30 m over 100 m. A slow stream over an uneven bed has such jumps wherever the mesh does not resolve the bed, and no surface wave is part of them. This is the known failure of Godunov-type schemes at low Mach (here Froude) number, and its known cure is to take the wave speed out of the velocity's dissipation alone (Rieper 2011, doi:10.1016/j.jcp.2011.03.025; for layered shallow water Couderc, Duran & Vila 2017, doi:10.1016/j.jcp.2017.04.018). On first-order subcells (`SubcellReconstruction::Bed`, the 3D model's first-order shore flux) the jumps are the nodes' differences, the largest there are: that is what stops the Frøya day run's stream over the skerries (`notes/geometry-mesh.md`, "What the saved fields say"). Neither the stratification nor the 3D step is needed to see it.

**The fixture** (`tests/shoal_stream_test.rs`): a periodic sea of 12 × 6 km, 40 m deep, 24 shoals of 350 m rising to −0.7 m (or to islands of +1 m), an M2 surface slope, Manning 0.025, P2 elements of 750 m. Transport / speed over the shoals' elements, m/s, means over the second hour from rest:

| | tops −0.7 m | tops +1 m |
|---|---|---|
| resolved (188 m elements, HLL) | 0.128 / 0.187 | 0.124 / 0.179 |
| 2D: DGSEM wherever there is water, HLL | 0.112 / 0.140 | 0.077 / 0.082 |
| limited-slope subcells under 2 m, HLL | 0.076 / 0.061 | 0.053 / 0.042 |
| first-order subcells under 2 m, HLL (before) | 0.058 / 0.035 | 0.036 / 0.022 |
| **first-order subcells, the new flux between them** | **0.101 / 0.116** | **0.088 / 0.104** |
| ... and at the faces around those elements | 0.109 / 0.124 | 0.102 / 0.120 |
| ... and at every face | 0.117 / 0.140 | 0.108 / 0.129 |

Over 1.5 M2 periods both fluxes converge to one transport on resolved shoals (0.194 and 0.196 m/s at 188 m), so the difference is dissipation and not another equation.

In the whole 3D step (uniform water, six levels, thin depth 1 m; `a_3d_stream_over_shoals_keeps_its_speed_with_the_first_order_shore_flux`) the first-order shore flux goes from 0.057 / 0.034 and 0.039 / 0.023 m/s to **0.097 / 0.111 and 0.093 / 0.109**. The default subcells carry 0.074 / 0.060 and 0.056 / 0.045, less than the first-order ones now.

**The flux** (`flux::low_froude_flux_face_aligned`, `hydrostatic_low_froude`): `F_h` is HLL's mass flux to the bit (the positivity bound and the 3D head with it), the momentum is `F_h u↑ + p̂ − ¼ γ h₋ |Δuₙ| Δuₙ`, with `p̂` HLL's weighted pressure and `γ = −4 s_l s_r/(s_r − s_l)²`. The layers of the 3D model carry their momentum the same way (`F_l u↑`).
- It is HLL in supercritical flow and beside a dry side, and keeps lake at rest.
- It lowers the energy for Froude numbers up to one (derivation in the function's docs; gate `the_low_froude_flux_dissipates_energy`).
- About rest only `−½ g c Δη²` is left, so the first-order subcells' exchange stays skew (`test_bed_subcells_exchange_is_skew_about_rest`).
- The term in `|Δuₙ| Δuₙ` is for two columns that run at each other. The mass flux between them is zero, and without the term a pair of node copies in a walled pond kept 0.28 m/s for ever.

**Where it is used: between the first-order subcells, and nowhere else.** Each wider use was tried and failed a gate:
- *At every face* the DGSEM loses half an order at odd N: P3 momentum 3.22 and 3.56 on squares (8 → 16 → 32) against HLL's 4.31 and 4.67, 3.24 and 3.29 on distorted elements against 3.73 and 3.82, with 2.8–6.5 times its error at 32. The linear CFL limit falls too: P2 under SSP-RK(4,3) from 1.36 to 1.02 as stepped, a third more 2D work.
- *On the limited-slope subcells* (`State`, the default) the exchange is not skew about rest, and HLL's damping is what holds a stratified shore: the terrace fixture grew from 1.1e-6 to 4.2e-4 m/s between 1 and 3 h. (In 2D alone they converge at second order: 1.48, 1.99, 2.06 at P2 from 8 to 64 elements on a distorted mesh.)
- *At the faces around the first-order elements* it holds a further 8–15 % of the transport, but gives a deep element beside a steep shore the lower CFL limit, and needs the neighbour's kind at every face. Parked.

**Also tried, on the first-order subcells:**
- Limiting HLL's jump by the reconstruction's (`θ`, the parked "Second-order subcells with a skew exchange"): 0.079 → 0.09–0.10 in the long run, where the new flux gives 0.146.
- The contact wave alone (HLLC's upwind shear): 0.106.
- Dissipating the jump of the transport for that of the velocity: nothing.
- A floor of `ε c` on the normal damping at every face: `ε` = 0.05 wins back 8–9 % of the CFL limit and costs a fifth of the shoals' speed.

**Cost:** Thacker's depth error 10.7 / 2.81 % at 16² / 32² for HLL's 10.4 / 2.75. None in the time step (the subcells' linear limits run from HLL's to 11 % above them: `tests/linear_stability_test.rs` checks both). Runs without the first-order shore flux keep their bits.

### Mixed polynomial order (#231): the measurement says no (2026-11-12)

The first step of #231: uniform P1–P4 at about equal unknowns on the Mausund sub-domain and on Chiloé, at the gauges and by wall time (24 threads, commit `eb3cf06`, 8 local-time-stepping levels, SSP-RK(4,3)). The scripts and logs are in the git-ignored `output/p231/` (`run.sh`, `score.py`, `dry.py`, `mausund.toml`, `walls.txt`).

- **Meshes.** `scripts/gmsh_coastline_mesh.py` with the coastal and offshore sizes scaled together. Chiloé: `coast=333 far=2667`, the case's `500/4000`, `667/5333`, `800/6400`, all `dist=15000 min_water=1500 min_land=1500`. Mausund: `133/1000`, the shipped `200/1500`, `267/2000`, `300/2250`, `350/2600`, `dist=6000`; the 133 m mesh with `min_water=min_land=400` as the 200 m one, the coarser ones with the default 2 × `coast` (at 400 they do not mesh: "edges from different curves share nodes"), so their sounds differ a little. The element count goes as size^−1.3, not ^−2 (the coast sets it), so the unknowns are only roughly equal. `coast=833` (Chiloé) and `coast=333` (Mausund) left 24 and 3 non-convex quads whatever `smooth=` and `recombine_quality=`.
- **Mausund sub-domain** (`output/p231/mausund.toml`: the atlas tide with the gauge correction and `transport_scaling = 3`, 49.68 h from 2025-06-15, centred RMSE at the gauge against its tidal prediction after the ramp; the last column is the RMS difference of η at the station from P4 on the 200 m mesh over 12.42–49.68 h):

  | run | nodes | wall (s) | steps | RMSE | against P4, 200 m |
  |---|---|---|---|---|---|
  | 200 m, P1 | 11,124 | 109 | 2,399 | 7.9 cm | 3.8 cm, +7.6 min |
  | 200 m, P2 | 25,191 | 293 | 6,177 | 5.2 cm | 1.0 cm, +1.0 min |
  | 200 m, P3 | 44,784 | 721 | 9,926 | 5.0 cm | 0.8 cm, +0.8 min |
  | 200 m, P4 | 70,000 | 1,439 | 14,982 | 4.7 cm | – |
  | 133 m, P1 | 19,484 | 212 | 2,409 | 7.7 cm | 3.3 cm, +7.0 min |
  | 267 m, P3 | 22,304 | 416 | 9,775 | 5.3 cm | 1.1 cm, +1.1 min |
  | 300 m, P4 | 28,100 | 731 | 16,335 | 5.3 cm | 1.2 cm, +1.6 min |
  | 350 m, P4 | 19,750 | 543 | 15,612 | 9.0 cm | 5.2 cm, +10.1 min |

- **Chiloé** (`cases/chiloe/case.toml`, 24.84 h, scored over 12.42–24.84 h: centred RMSE at SHOA's gauges and the shift that fits best; the last column is the RMS difference of η from P3 on the 500 m mesh at Puerto Montt / Ancud / Melinka):

  | run | nodes | wall (s) | Puerto Montt | Ancud | Melinka | against P3, 500 m |
  |---|---|---|---|---|---|---|
  | 333 m, P1 | 678,700 | 1,051 | 29.5 cm, +33 min | 5.1 cm | 8.0 cm | 25.0 / 6.5 / 7.3 cm |
  | 500 m, P1 (`opt_p1`, 2026-11-11) | ≈ 379,000 | – | 41.3 cm, +50 min | 6.7 cm | 9.9 cm | – |
  | 500 m, P2 (the case) | 852,165 | 1,581 | 19.4 cm, +13 min | 3.9 cm | 5.9 cm | 3.0 / 2.5 / 1.2 cm |
  | 667 m, P3 | 998,288 | 2,307 | 19.6 cm, +11 min | 3.5 cm | 6.1 cm | 1.6 / 1.7 / 1.0 cm |
  | 800 m, P4 | 1,203,275 | 3,766 | 18.9 cm, +11 min | 4.1 cm | 6.4 cm | 1.2 / 2.6 / 0.7 cm |
  | 500 m, P3 (reference) | 1,514,832 | 3,530 | 18.5 cm, +9 min | 3.9 cm | 6.5 cm | – |

  The 667 m and 800 m runs needed `boundary.atlas.max_closed = 0.08`: 11 of 203 and 9 of 173 open faces lie outside the atlas, over the 5 % limit the 500 m mesh stays under. By length (since 2026-11-14) all three meshes leave 1.2–1.3 % uncovered and need no override (`notes/case-files.md`, "`max_closed` by length").
- **Elements that hold a dry node in some frame after 3 h** (depth ≤ 1 mm at a node, 10 min frames; permanently part-dry shore elements count): Chiloé 17.6 % at P1 on 333 m, 22.1 % at P2 on 500 m, 26.5 % at P3 on 667 m, 28.9 % at P4 on 800 m, holding 1.7, 2.4, 3.1 and 3.7 % of the area. Mausund 38 % (P1, 133 m), 48 % (P2, 200 m), 51 % (P3, 267 m), 54 % (P4, 300 m), holding 18, 23, 29 and 39 % of the area.
- **Read.**
  - P2 is converged for the tide at the gauges. On Chiloé it is within 1–3 cm of P3 on the same mesh, and no run of P2 or above moves a gauge score by more than 1 cm: what is left (Puerto Montt's 19 cm, its range 12 % over) is the bed and the basin, not the order (`notes/case-files.md`, Chiloé). At Mausund P2 to P4 on one mesh is 5.2 to 4.7 cm for 5 × the wall time.
  - At about equal unknowns P3 and P4 buy nothing and cost 1.4–2.5 × P2 (Mausund 416 and 731 s against 293; Chiloé 2,307 and 3,766 s against 1,581, with 1.2 and 1.4 × the unknowns). The step falls with the order (Chiloé's coarse step 84 s at P2 on 500 m, 54 s at P3 on 667 m, 58 s at P4 on 800 m) and the work per node grows.
  - P1 does not get there by refining: at 0.8 of P2's unknowns Chiloé is 10 cm worse and 20 min later at Puerto Montt, and Mausund's 133 m mesh scores as its 200 m one (7.7 against 7.9 cm, 7 min late on both). P1's error there is not the element size.
  - So the premise of #231 does not hold on these two domains: there is no accuracy for a higher deep order to buy, and by the issue's own rule the fixed-stride refactor is not worth it. What was not measured is the other direction, P1 at the shore under P2 in deep water. It could save at most the shore elements' share of the work (22 % of Chiloé's elements), and P1's lag would have to come from the deep water for it to keep P2's scores; the 133 m Mausund run, 38 % shore elements, says it does not.
  - Not judged: currents. Each run's station is the nearest node of an element at least 3 m deep, which moves with the mesh and the order (Melinka's station depth 4.4–14.5 m over the runs), so the stations' currents differ by as much as the current itself (2–6 cm/s) and say nothing about the order. Since 2026-11-14 a station's current is sampled where the bed is 3 m deep, which agrees across these five runs to 30 m at Melinka and 100 m at Ancud (`notes/case-files.md`, "a station's current at a point that does not move with the mesh"); the currents have not been compared again.

## Out of TODO.md (2026-11-15)

The triage of 2026-11-15 (`notes/overview.md`) kept in `TODO.md` what is on the path to farm-site currents with a measured error on any coast, and the known defects of the runs made at farm depths. The lines below left it, verbatim. A folded line is part of a line there now (its context). A parked line comes back when a run, a measurement or a user asks for it. A dropped line is not to be done, for the reason after it. New opportunities in this area go under Parked.

### Folded

- **P1.7** Nonlinear SWE convergence with bathymetry on curved meshes, asserting N+1 in `tests/convergence_test.rs` (thresholds 1.5/2.5 today). *(Folded 2026-11-15 into `TODO.md`'s P1.7 convergence on curved and jittered meshes.)*
- **P1.2** Retire the `Standard` wet/dry path and the cell-average/`linearize` workarounds once the legacy `ssp_rk3_swe_2d` users are on `Simulation` (P6). *(Folded 2026-11-15 into `TODO.md`'s P6 the legacy 2D paths.)*
- **P1.2** Water that flows steadily without draining, in 2D on the Frøya coastline bed (`slopes3d=on debug_3d=thin=1`): before `ponds3d`, node P at (−1.395, −9.278) km kept its two copies 0.6 m apart in η (7790 at +0.18 m, perched 0.62 m above a dry interior sill it should drain over; 7791 at −0.43) with 0.38 m/s across their face, and a 2.2 m pond at (−2.153, 6.606) km held 1.23 m/s over a 6 cm sill for hours; both are filled now, but a 0.2 m film on +0.27 m land at (13.228, −4.318) km still runs at 0.8 m/s from 5 to 8 h at the same η. Log the face and subcell mass fluxes there (`notes/2d-numerics.md`). *(Folded 2026-11-15 into `TODO.md`'s P1.2 films on land that do not drain.)*
- **P1.2** `SWE2DRhsConfig::new` defaults to `Standard` unchecked: warn on an unbalanced sloping bed in `with_bathymetry`, as the builder does. *(Folded 2026-11-15 into `TODO.md`'s P6 the legacy 2D paths.)*
- **P1.7** Merge the three legacy long-run conservation tests in `tests/swe_2d_test.rs` into one on `Simulation` when tests move off the legacy steppers. *(Folded 2026-11-15 into `TODO.md`'s P6 the legacy 2D paths.)*
- **P1.2** Viscosity on 1 cm films at large ν: at ν = 10 a Kattholmen shoreline element (1183) with a 1.2 cm node above the 1 mm subcell depth runs at 0.2–0.8 m/s and its film node at the 20 m/s cap (still at ν ≤ 1). Scale the viscous depth threshold with ν, or taper νh over a depth band. *(Folded 2026-11-15 into `TODO.md`'s P1.2 films on land that do not drain.)*

### Parked

- **P1.2** Limit η (and velocities or characteristic variables), not h, with a troubled-cell indicator (TVB-M/KXRCF); limit h only in partially dry cells (Vater et al. 2019). Strict Kuzmin on h collapses sloping elements to P0 every half-cycle.
- **P1.1** Remaining stage allocations: a buffer-reusing `clone_from` for `DGSolution1D`/`DGSolution2D`/`Solution3D`; limiter `Vec`s (P2.3); `Simulation3D` off the stage workspace (P4.1).
- **P1.2** End subcells on physical boundaries stay first order: the outer slope neighbour from the BC, or one-sided slopes where both nodes are wet.
- **P1.2** Dry fronts lag (Ritter 1 mm front at 71.5 m against 79.8 m): suspects strict Kuzmin at the front and zeroed momentum below h_dry; revisit with η-based limiting.
- **P1.2** A roughness map from data (sediment type or calibrated n per region), projected like `Bathymetry2D::project` (Frøya uses n = 0.025 everywhere; a Mausund phase suspect).
- **P1.2** Guidance for `h_dry` (≈ 1e-4 of the characteristic depth), derived from the bathymetry or relative (1 mm dominates the 0.1 m Thacker error, 7.4 % against 4.5 %).
- **P1.2** Chen–Noelle (2017) reconstruction instead of Audusse, for bed steps larger than the depth.
- **P1.2** `outer_nodes` scales by affine element heights: per-node isoparametric factors (P1.3).
- **P1.1** Specialise hot paths through the kernel split: a `const N` kernel for fixed-size products; skip `reference_to_physical` + `SourceContext2D` for sources that need neither (P2.2).
- **P1.2** Lower priority: convex DG/FV blending (Hennemann–Gassner) so one node below `h_dry` doesn't switch a whole element to subcells.

- **P1.2** The low-Froude flux at the faces around the first-order shore elements (2026-12-23, "The velocity's jump"): transport 0.109 / 0.102 against 0.101 / 0.088 m/s on the shoal fixture. Needs `on_subcells` of both sides at each face (scalar, batch and GPU) and the lower linear CFL limit in the elements beside them.
- **P1.1** `EntropyStable`'s Lax–Friedrichs dissipation (`flux::entropy_stable_dissipation_2d`) damps the velocity's jumps at `|uₙ| + c` as HLL does (2026-12-23, "The velocity's jump"): a matrix dissipation (Roe's in entropy variables) would damp the shear at `|uₙ|` and keep the normal velocity's damping, which the order at odd N needs. The same holds for HLL at the faces of `WetDry`: HLLC's contact wave is the part that costs no stability; measure it on the shoal fixture (0.112 of 0.128 m/s today) and on the P3 convergence gate.
- **P1.2** The limited-slope subcells (`SubcellReconstruction::State`) carry 0.076 of the resolved 0.128 m/s over the shoal fixture when they reach to 2 m, less than the first-order ones with the new flux (0.101). In 2D they reach only to `h_dry`, so it does not show; a 3D run on a smoothed bed with the default takes them under 2 m. Whether the first-order subcells should be the 3D default is P1.3's last step.

### Dropped

- **P1.2** Only if friction's first-order error matters on flats: second-order IMEX for point-implicit friction (13–32 % above exact decay at dt·Λ ≈ 3). *(Dropped 2026-11-15: only if, as the line says.)*
