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
- [x] Thacker parabolic bowl (dynamic wet/dry), planar SWASHES case: `thacker_planar_oscillation_converges` (one for `Standard` too until 2026-12-24). Both converge at ≈ 2nd order. Also the Ritter dry dam break, for both formulations.
- [x] Outgoing-pulse reflection < 1 %; delivered tidal amplitude: `tests/open_boundary_flather_test.rs` for all three fluxes and both split forms, plus oblique incidence and elevation-only forcing (P1.4).
- [x] Nonlinear SWE convergence with bathymetry on curved meshes, asserting N+1 (2026-12-24): `test_convergence_swe_2d_split_forms` and `_split_form_distorted_mesh`, P1 to P3, depth and momentum, both split forms, N + 0.75 or better. On jittered meshes the order is N: "Order N on a generated mesh" below.
- [x] Fix vacuous tests (2026-09-28):
  - `test_geostrophic_balance` passed with Coriolis removed: it put a linear η on a periodic mesh, whose 0.1 m seam swamped the 1e-3 Coriolis term. Now a periodic geostrophic jet (an exact nonlinear steady state): residual 3e-6 against the Coriolis term 6e-3, converging at 2.9 (P3); 6 h drift 1.1e-4 of the jet speed. Both checks have a no-Coriolis negative control (residual = the Coriolis term, drift 5e-2).
  - `tests/swe_2d_test.rs::test_lake_at_rest` used a flat bottom: now the steep-bed gate above.
  - The well-balanced tests use only linear B at p ≥ 2: they test the collocated `Standard` form, which is balanced only for such beds. Arbitrary nodal beds are covered for the split forms (`test_lake_at_rest_any_nodal_bathymetry`, the steep-bed gate), with `Standard` as the negative control.
  - "Multi-day stability" ran 316 s: renamed `test_long_run_mass_conservation`. A real one is `test_multi_day_tidal_run`: 3 days of M2 through an open boundary into a shoaling basin with Coriolis and implicit friction on `Simulation`; the last two cycles repeat to 5e-7 m (volume) and 1.4e-6 m (head η), and the head amplitude is the forcing's to 0.4 %. 13 s in debug.
  - `test_parallel_matches_serial` excluded bathymetry, boundaries and limiters: bathymetry and walls were already in (cases 2–3), limiters and wet/dry have their own (`test_parallel_limiters_match_serial`, `test_parallel_correction_matches_serial`); an open tidal boundary with all three formulations is added.
  - Also found: `test_standing_wave_period` timed the peaks of η at one node, 0.9 % off, under a 5 % tolerance, and skipped the check when it found fewer than two peaks. It now times the zero crossings of the cos(kx) mode amplitude: 3e-5, asserted to 1e-4.
  - [x] The three overlapping long-run conservation tests of `tests/swe_2d_test.rs` are one on `Simulation` with wetting and drying (2026-12-24): `a_long_run_conserves_mass_and_momentum`, P1 and P2, 316 s, to 1e-11 of the mass and of both components of the momentum of a current across the grid.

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
- **Ponds that hold a current the wall does not stop** (explained 2026-12-25: "A covered sill is a wall too" and "Films that do not run off, and nodes that do not flood" below).
  - **P's copies stay apart** (most likely "A pit on an element's face" below, 2026-12-26). In 7790 P stands at η = +0.16…+0.18 m (rising), in 7791 at −0.43, with the sound at −0.8. Its 0.38 m/s is almost normal to the shared face (−0.37 m/s into 7790): a steady exchange in which the copies' HLL jump term (−½λ[[h]], 0.6 m) balances the advective flux. 7790's copy lies 0.62 m above its interior sill node (bed −0.44 m, h 0.00–0.01), which should drain it within minutes and does not. Log the face and subcell mass fluxes at P from a snapshot state.
  - **A 2.2 m pond at (−2.153, 6.606) km** (elements 7586/9322, a mid-edge node, its copies within 1 cm) keeps 1.23 m/s at 5–7 h, unchanged by the wall: it flows south over a sill only 6 cm under its water (node 8 of 7586, bed −0.44 m), so it is not walled. A pond at (1.347, −0.887) km (8309–8312) went from 0.35 to 0.68 m/s. Whether these drain a perched flat for hours (physical) or circulate (not) is still to be seen.
  - The bed side (`notes/geometry-mesh.md` "Tidal ponds"): since 2026-10-15 `ponds3d` fills the ponds of up to one element's nodes over the tidal range, P and the 2.2 m pond among them. A 0.2 m film on +0.27 m land at (13.228, −4.318) km still runs at 0.8 m/s at the same η from 5 to 8 h: the kernel's part is open (TODO P1.2).
- **Tools.** The temporary snapshot tools `examples/tmp_snap_elem.rs` (one element over time, and the fastest deep nodes) and `examples/tmp_snap_ponds.rs` (ponds at a level, with their speeds) are uncommitted in the working tree.


### The shear at the element faces (found and fixed 2026-12-23; P1.2, F.5)

HLL knows two waves, the surface waves, and damps every jump at their speed. For the tangential velocity at a face that is `−½ √(gh) h Δu_t`, a viscosity of `½ √(gh) Δx` (10³ m²/s at 30 m over 100 m) on a shear that no surface wave is part of. A slow stream over a bed the mesh does not resolve has such jumps at most faces. The faces between the elements of `WetDry` now take HLLC (`hydrostatic_hllc`, `flux::hllc_flux_face_aligned_headed`; Toro 2009 §10.4): `F_hut = F_h u_t↑`. The mass flux and the normal momentum are HLL's to the bit, so positivity, lake at rest and the 3D head are as they were, and the shear's energy rate is `−½ |F_h| Δu_t² ≤ 0`.

**The fixture** (`tests/shoal_stream_test.rs`): a periodic sea of 12 × 6 km, 40 m deep, 24 shoals of 350 m, an M2 surface slope, friction, P2 elements of 750 m. Transport / speed over the shoals' elements, m/s, over the second hour from rest:

| | tops −0.7 m, HLL → HLLC | tops +1 m, HLL → HLLC |
|---|---|---|
| resolved (188 m) | 0.128 / 0.187 → 0.128 / 0.188 | 0.124 / 0.179 → 0.123 / 0.170 |
| 2D | 0.112 / 0.140 → **0.120 / 0.149** | 0.077 / 0.082 → **0.096 / 0.091** |
| 3D, default subcells | 0.074 / 0.060 → **0.092 / 0.062** | 0.056 / 0.045 → **0.084 / 0.052** |
| 3D, first-order shore flux | 0.057 / 0.034 → **0.083 / 0.031** | 0.039 / 0.023 → **0.074 / 0.025** |

The transport gains everywhere; the speed over the shoals themselves hardly does (that loss is the subcells': #324's lines).

**At rest.** The 2926 shore patch with the default 3D subcells, which grew with an e-folding of 2.1 h, falls at every step: 0.251, 0.221 and 0.215 of its start at 8, 24 and 36 h, where HLL at the faces gives 2.5, 1.4e7 and 1.1e12 (at a thin depth of 1 m 0.249, 0.219, 0.212). The cliff slice without the mass flux's head, which turned round at 48–60 h, falls through 192 h (0.155; rises over a step of up to 1.6e-5). The patch around 9092 with the default subcells falls to 0.183 at 24 h and rises over no step (HLL: 0.208, rises of up to 1.2e-4). So the growth took HLL's damping of the depth-mean shear as well as what those sections found. The likely route (not shown): the damping keeps a flow along the depth contours from staying in balance, and the surface jumps this leaves at the faces are what does the unsigned work on the stratification. Nothing here proves that the default holds on another shore.

**Where not.** *On the subcells HLL stays.* With the shear carried by the water on the limited-slope subcells and HLL at the faces the same patch grew to 1.4e10 at 8 h, and the forced-subcell convergence gates fail. On the first-order ones it changes little.

**What it costs.** P2 and P3 convergence as before (2.86–2.96 and 3.91–4.02 between 8 and 16 elements for HLL's 2.95–3.06 and 3.89–4.02); no gate of the linear step limits moved. In the 0.5 m seiche over the 2926 patch, with the routes and the limiter, the salt leaves its start's range by 3.0e-5 at 20 min for 8.2e-7 and by 8.6e-5 at the most over 80 min for 2.9e-5: the current at 20 min is twice HLL's. The gate's bar went from 1e-5 to 1e-4 (the smoothed bed's control is at 1.4e-2).

**Tried on the way, and dropped.** The normal velocity's jump has the same excess (the low-Mach failure of Godunov-type schemes; Rieper 2011, doi:10.1016/j.jcp.2011.03.025; Couderc, Duran & Vila 2017, doi:10.1016/j.jcp.2017.04.018).
- *A low-Froude flux at every face* (the normal jump damped at `|uₙ| + ½|Δuₙ|` too): P3 loses half an order (momentum 3.2–3.6 on squares for HLL's 4.3–4.7), P2's step limit a quarter, and a stratified terrace grew.
- *The same between the first-order subcells alone* (PR #326's first commit): 3D transport 0.057 → 0.097 and 0.039 → 0.093. PR #322 had found and cured the same thing before it (its damping scaled by the Froude number, HLL kept in elements with a dry node), and PR #324's shallow lines go much further. (Taken up beside the lines on 2026-12-27: `notes/geometry-mesh.md`, "What the shallow lines still cost".) A 12.42 h tide in #324's channel, eight samples of the transport through the crest, the error relative to 2D refined 3× (6× for the island):

| 3D scheme | crest 0.5 m deep | 1.5 m deep | island of 1 m |
|---|---:|---:|---:|
| #322 | 84 % | 84 % | 97 % |
| low-Froude between all first-order subcells | 75 % | 75 % | 64 % |
| #324, shallow lines | 7.9 % | 9.7 % | 27 % |
| ... and low-Froude on those lines | 8.1 % | 9.4 % | 29 % |
| ... and HLLC at the faces | **5.6 %** | **7.7 %** | 27 % |

  On #324's lines the subcells' flux no longer matters, so it was taken out again. #322's rule for elements with a dry node was set against 2D on the same mesh, which is itself 93 % off at the island (next).

**The 2D model past an island.** In the same channel the plain 2D model carried 0.17 of the resolved tide past the island: one dry node put all six GLL lines of a P2 element on subcells. Done the same day, next section.

### Flux differencing beside dry nodes (done 2026-12-23; P1.2)

#324's rule in 2D, and the default there: `SubcellReconstruction::StateOnShallowLines`. In an element with a shallow node, the GLL lines through a shallow node take the subcell finite volumes (with the state's limited slopes, as before) and every other line keeps the split form's flux differencing. Every 2D run with wetting and drying changes. The 3D model keeps its own default (`State` on every line, or `with_shallow_lines`): its layer forces are matched to those.

**How deep is shallow.** One threshold decides both which elements have subcells and which of their lines: `SHALLOW_LINE_DEPTH_FACTOR` = 50 dry depths, 5 cm by default (`SWE2DRhsConfig::subcells`; `subcell_depth` overrides it). At the dry depth itself, films of millimetres sit on lines with deep water and run away. A rough coast that floods and dries (12 × 6 km closed basin, a random bed of 15 m mean depth, 40–50 % of the elements with a shore, rocked ±1.5 m every 3 h for 6 h, Manning 0.025, P2 at 750 m, dry depth 1 mm; `a_drying_coast_keeps_its_films_slow_and_under_the_tide`):

| lines on subcells | largest speed, > 0.5 m of water | in films |
|---|---:|---:|
| all (before) | 1.83 m/s | – |
| with a node under 5 cm (now) | 1.86 | 0.59 |
| with a node under 1 mm | 9.8 | 20 (the cap) |

5, 10 and 50 cm give the same speeds over six coasts. Per coast, before → now: 1.83 → 1.86, 1.75 → 2.16, 1.17 → 1.99, 2.64 → 2.95, 0.93 → 0.90, 3.62 → 3.46: no spikes, but on three of the six the largest speed rises. On a seventh, 1.60 → 1.53 at 750 m where 188 m elements give 2.0–2.5. No negative depth and no clip anywhere, mass to 1e-14. The factor is half `SUBCELL_CAP_DEPTH_FACTOR`, so the step already allows for subcells before a node gets there; elements with both kinds of line are stable at the tabulated subcell limits (P1–P4, squares to 10:1, `lines_of_both_kinds_are_stable_at_the_subcell_limit`).

**What it gains.**

| | subcells on every line | on the shallow lines |
|---|---:|---:|
| channel past a 1 m island, 1 h tide, error against the mesh refined 3× | 45 % | **2.1 %** |
| ... 12.42 h tide, against 8× | 92 % | **33 %** |
| sea of islands with friction, 750 m, transport / speed over the islands, m/s (resolved 0.123 / 0.170) | 0.096 / 0.091 | **0.112 / 0.136** |
| ... 375 m | 0.114 / 0.136 | **0.123 / 0.173** |
| ... 750 m, tops under the surface | 0.120 / 0.149 | the same |
| transport of a rough coast, error against 188 m elements: 750 m | 26–28 % | **14–17 %** |
| ... 375 m | 16–19 % | **5–9 %** |
| Thacker P2, L1 of the depth, 16² / 32² | 5.7 / 1.7 % | 5.2 / 1.8 % |

At 750 m the sea of islands does as well as 375 m elements did before, and at 375 m it is resolved. (The rough coast's two figures are against the 188 m run of either scheme, which differ by 3.5 %; dry depth 1 cm.)

**Where it does not gain.** The channel's 12.42 h tide has no friction, and refined 2× and 3× the lines are further off than the whole elements were. Error against 8× (the lines' run):

| refined | every line | shallow lines |
|---|---:|---:|
| 1× | 92 % | 33 % |
| 2× | 23 % | 27 % |
| 3× | 12 % | 27 % |
| 4× | 6.0 % | 6.3 % |
| 6× | 4.8 % | 6.1 % |

Both go to the same answer. At 2× and 3× the error comes late in the tide (RMS transport 1.01 and 1.08 of the answer's, 0.80 and 0.90 before); over the first half the two are alike (7.7 and 5.7 % at 3×). With friction (the sea of islands, the rough coasts) nothing like it shows, but no real coast has been run: the first scored 2D run of Frøya says whether it matters.

**In the code.** The SIMD batch evaluates both kinds of line and selects per lane, bit for bit the scalar kernel (`test_batched_kernels_are_bit_for_bit`), so #324's 3D switch no longer drops to the scalar kernel. Rest with a dry vertex on distorted quads, P1–P4: `shallow_lines_balance_beside_a_dry_vertex`. The GPU's kernels took the rule already (`subcell_terms`' `line_depth`); its gates hold on the CPU (`notes/gpu.md`, "Every gate without a card").

**What comes with it.** Horizontal viscosity stops at the subcell depth, so a 2D run with `ν > 0` now leaves out the elements with a node under 5 cm, where it left out those under 1 mm. That should cover the 1.2 cm film node of Kattholmen that ran at the 20 m/s cap at ν = 10 (`TODO.md` P1.2, films on land); not rerun.

**What it costs.** The batched RHS on 9,216 elements of which 46 % have a shallow node (one thread, release, two runs): P2 683 → 759 and 632 → 662 ns an element, P3 1,081 → 1,223 and 1,001 → 1,131; four threads P2 212 → 231, P3 290 → 309. A batch whose lanes differ on a line evaluates that line both ways.

### Films above the tide (found and fixed 2026-12-24; P1.2)

The Chiloé run held 1–50 mm of water on 500–1100 nodes with beds of +1 to +4 m, 1–2 m above its highest tide, through the ebb. The rough drying coast of `tests/shoal_stream_test.rs` does the same without any data: within 6 h a node at +2.83 m held 3 cm, 1.24 m above the highest level any deep water had reached, and the water beside it had never passed +0.98 m.

**The cause.** The subcells reconstructed `η` at a dry node, where `η` is the bed. Beside lower water the limited slope then takes the bound of a face value, the neighbour's level: the dry subcell's bed sloped down to exactly the water beside it, however high the node. At rest that is balanced (the sill is at the level); any ripple or onshore flow passes the sill, and the water that got in is booked at the node's own height. It ran out again at a film's pace, `h √(gh)`: hours on a 750 m element.

**The fix.** A dry node's subcell is flat at its own bed (`reconstruct_subcell`), as the bed-only reconstruction had it already. A node floods once the water beside it reaches its bed. It changes every 2D run with wetting and drying, and the barotropic pass of 3D runs with the default subcells (`State`). `a_dry_node_above_the_water_beside_it_stays_dry` and the coast's gate hold it.

**Measured** on 12 random coasts (steep, 15 m of relief about −15 m, and low, 5 m about −4 m; 750 m P2, rocked ±1.5 m every 3 h for 6 h), nodes that held over 5 mm more than 5 cm above the highest deep water:

| | steep, six coasts | low, six coasts |
|---|---|---|
| before | 3, 9, 4, 8, 7, 8 | 5, 10, 4, 7, 9, 7 |
| now | 0, 1, 0, 1, 0, 1 | 0 on all |

The three that are left hold 0.36–0.45 m, the top of a surge and no film. The highest level and the largest speed of the deep water stay within 0.02 m and 0.05 m/s, but for coast 1, which goes from 1.86 to 2.00 m/s; the films there run at 0.89 m/s for 0.59. The tide does not notice: the water that crosses the middle of the basin is 7.99 → 8.04, 5.54 → 5.60 and 2.43 → 2.42 % off a 250 m mesh on three steep coasts and 24.8 → 24.5 % on a low one, and the wet area changes by 0.1 to 0.4 %.

What it costs is the second order at the shoreline: Thacker P2, L1 of the depth, 5.20 → 5.37 % at 16² and 1.78 → 1.81 % at 32²; Ritter's dam break 1.524 → 1.520 %.

On a uniform beach (−4 to +2 m over 1 km, a 0.3 m seiche, 4000 s, Manning 0.025) neither rule is closer to 320 elements: the depth at the shore is off by 24.5 → 24.3 % on 10 elements, 8.2 → 8.2 % on 20 and 2.5 → 2.4 % on 40, and the same at −2 to +1 m. The film at the waterline is not the same film, though: `local_time_steps_of_the_3d_stages_match_global_steps` compared its velocity between step lengths, as a share of a largest speed that had halved, and went from 0.092 to 0.212 against its bar of 0.1. Global steps of 20 s against 5 s gave the same figures, so it was the step length and not the local steps. The gate now compares transports, 0.046 → 0.070 under the same bar, and holds the local steps to what global ones at the coarse length give.

**Tried and dropped:** flat also at a *wet* node whose bed is above a neighbour's water, which would keep a film that is running off from taking water back. It removes no more films, and Thacker goes to 8.7 and 2.7 %.

**Not the cause.** Ponds and slow draining: two coasts (steep at 750 m, and 4 m of relief about −3 m at 375 m) filled to +1.5 m and drained to −1.5 m over 3 h, every node's level compared with its spill level to the sea over the graph of the nodes. No water stood in ponds more than 0.3 m above the sea. On the steep coast every film had run off 1.5 h later, on the other all but 63 m³ of 3,400 m³ after 3 h. A pump: with the rocking stopped after 3 h the films fall below 2 cm/s within 9 h, and the kinetic energy to a hundredth in 12 h.

**Left of P1.2's films:** nothing known ("The shores in 3D", below). The 0.2 m film on +0.27 m land at (13.228, −4.318) km did not come back on the scored day's bed (0.1 m/s at 5–8 h, 2026-12-25), and two others did ("Films that do not run off, and nodes that do not flood"). The centimetre film at the speed cap at ν = 10 should be gone since viscosity stops at 5 cm (above; not rerun).

### A covered sill is a wall too (found and fixed 2026-12-25; P1.2)

The scored 2D day of 2026-06-12 on the Frøya coastline reached 8 m/s and threw water onto land at +4.7 m, at one node: element 9646's, bed −5.83 m, between land at +1.41 m and a sill at −0.76 m. While the sill was dry the node was still. The rising tide covered it at 14.97 h, and the node went from 0.15 to 0.67 m/s in 4 minutes, 3.1 in 16 and 8 in an hour, with a hole of 0.3 m in the surface. Global steps do the same.

**The cause.** At a bed step the hydrostatic reconstruction passes the `h*` of water above it, with the column's velocity `u`, and gives `½g(h² − h*²)` for the rest whatever `u` is. Where the subcell is open behind, `h u` comes in and `h* u` goes out, the level rises before the step and stops the flow. Between two higher subcells `h* u` is all that comes in, so no level answers to the column's velocity: it keeps what it has and gathers what the surface's slope gives it. The wall's ram pressure of 2026-10-15 acted at dry steps only. A 25 m pit in still water 5 cm deep kept 0.97 of its 1 m/s for ten minutes at an element's centre, and 0.28 at a mid-edge node.

**The fix.** A subcell meets the share `κ = β_l β_r` of a wall's ram pressure `h uₙ(2uₙ + c)` at the end it flows to, `β` the share of its column that the bed beyond that end closes, less the flow's velocity head (`closed_share`; scalar, SIMD, the GPU's kernel, the 3D barotropic pass with either reconstruction). On a smooth bed `β` is `O(Δx²)` and the term `O(Δx³)`; on a slope one end is open and it is zero. The bed-only subcells' energy budget about rest closes to seven digits with it (`test_bed_subcells_exchange_is_skew_about_rest`).

| | before | now |
|---|---|---|
| 25 m pit, 1 m/s, its rim 5 cm under water: at an element's centre / a mid-edge node (m/s) | 0.97 / 0.28 after 600 s | 0.094 / 8e-4 after 60 s |
| element 9646 on a 1.5 km patch, 15–17 h: the patch's largest speed | 7–10 | 0.23–0.31 |
| a patch about 63.8734°N 8.6059°E (a pit of 17 m), 11–13 h | 1.1–2.0 | 0.31–0.37 |
| a patch about 63.7798°N 8.8932°E, 7–8 h | 1.5–1.75 | 0.20–0.22 |

(The patches with the next section's fix too.)

Away from those nodes the currents of the first patch move by less than 1.3 cm/s in the first four hours, and the largest real speeds are the same.

**Tried and dropped:** the wall at every covered step, one end enough (`β²`, less ten velocity heads). It stops the pits as well, but takes 24–31 % off the 3D stream over the shoals of `tests/shoal_stream_test.rs`, which is a slope and no pit. With both ends the 2D stream keeps its four digits; the 3D one its transport within 0.8 % (0.0974 → 0.0972 m/s with the default flux, 0.1101 → 0.1092 with the first-order shore flux) and its speed over the shoals within 3 %. Without the velocity head Thacker's bowl costs 6.2 % for 5.4 at 16²: the films at its edge take the bowl's own curvature for sills.

**This was the 2.2 m pond too**, most likely: "over a sill only 6 cm under its water … so it is not walled", 1.23 m/s for hours (above). `ponds3d` has filled it since; not rerun.

### A pit on an element's face (found and fixed 2026-12-26; P1.2)

Bodø's scored day with its bed on the tide's datum (`bathymetry.water_levels_m = [-1.69, 2.0]`) had 1.6 m/s for hours at every low water where the run without had 0.45: two nodes of one shore element (141 × 91 m, P2, at 67.1019°N 13.8467°E), one 17 m deep on the face to the next element, land at +2 m beyond it there, and a sill 1.2 m under water inside its own element. The surface stood 0.4 m higher at the one node than around it. On the bed 1.7 m higher the sill stood dry, a wall since October.

**The cause.** The wall of a covered sill ("A covered sill is a wall too") asks for higher bed at both ends of a subcell. At an element's end node it took the end on the face for open, for there is the node's copy in the next element. But that copy has its own wall behind it. The two are one column between two walls, neither element's line sees both, and the water runs round between the copies: in through the face at one end of it, out at the other, held by the jump of the surface there. **This was pond P in October too**, most likely ("a steady exchange in which the copies' jump term balances the advective flux", above); `ponds3d` has filled it since, and it is not rerun.

**The fix.** For an end node `closed_share` takes the next element's first node past the face as the bed at that end (`ends`, which the subcells' slopes have already; scalar, SIMD, the GPU's kernel). A physical boundary's face stays open to this term. The energy budget about rest closes to seven digits with the face nodes' walls in it, and misses by 2·10⁻⁴ at P1 without (`test_bed_subcells_exchange_is_skew_about_rest`).

| | before | now |
|---|---|---|
| that corner of the coast on 3 × 3 elements in a closed basin, from the eddy it had (`a_pit_on_an_element_face_holds_no_eddy`) | 1.79 m/s after 10 min, 1.76 after 40 | 0.018, 0.009 |
| a 2 km patch of the run about it, 12–13 h: the largest speed | 1.70–1.33 | 0.26–0.29, the sound's own |
| a 4 km patch without such a jet, an hour: the largest change of a current | | 0.7 cm/s, 90 % of the nodes under 0.8 mm/s |
| the whole day, 11,156 elements: the largest speed in water over 0.1 m deep, hourly frames | 1.3–1.7 at hours 2–5, 12 and 13 (stopped at 14) | 0.21–0.55 over the 24 h |
| ... at every node over 5 m deep, hours 1–14: the current's change, median and 99th percentile, the largest of the hours | | 3e-6 m/s, 4.7 mm/s |

Thacker (P2 at 32² and 64²: 5.88 and 2.14 % with the shore elements all on the subcells, 5.13 and 1.94 with the shallow lines) and Ritter (1.527 %) keep their digits, and so does the 2D stream over the shoals of `tests/shoal_stream_test.rs`. The 3D one's transport goes from 0.0972 to 0.0968 m/s with the default flux and from 0.1092 to 0.1086 with the first-order shore flux; with the wall of 25 December its speed over the shoals is 4–5 % under what it was before both.

**Order.** The bed past the face is a node's, not a reconstructed face's, so on a slope that step is `O(Δx)`, the term `O(Δx²)`, the subcells' own order (inside an element `O(Δx³)`). With the bed's own slope taken off first it is `O(Δx³)` there too: the jet goes just as well, and the second patch moves no less. The simple form stays.

**HLL at the faces for HLLC** (its damping of the shear between the copies) stops this eddy too, and takes the sound's largest current from 0.29 to 0.21 m/s with it: no.

### Films that do not run off, and nodes that do not flood (found and fixed 2026-12-25; P1.2)

With the pits still, the fastest water on the second patch was a film: 0.24 m on a shelf at −0.28 m, 0.8 m above the sea, at 0.9 m/s and the same level from 11 to 14 h. The next node of the shelf has the same bed and held 1 mm.

**The cause.** The subcells limit `η` and `h` apart, and the bed at a face is what is left, `η − h`. A film's edge lies below the film and above the sea, so `η` slopes there: the film's face bed falls by as much as the surface does, the next node's rises to the film's surface, and the interface closes on level ground. That was known for a next node that is dry (no slope of `η` there), but the rule ended at the dry threshold of 1 mm: below it the node floods, above it the interface closes. So the node stands at 1 mm and the film stays.

**The same on the flood.** Where the bed rises steeply to a node and gently to a dry one beyond it, `h` has a slope that takes all of the middle node's depth away at the face between the two: the interface is closed whatever the level. Element 48 of the patch about 63.7798°N 8.8932°E has a node at +0.14 m that stood dry with the tide at +0.82 beside it, behind 1.7 m and then 16 m of water; one at the edge of the first patch stood dry 0.57 m under it.

**The fix.** The bed at a face lies between the beds of the two nodes beside it, give or take half the shallower one's depth, and where that lowers it the depth follows the surface, `h = η − B`, up to the node's own (`reconstruct_subcell`; 2D runs, 3D runs with the default subcells, the GPU). It takes the place of the rule for dry neighbours. A dry node stays flat at its own bed, which is what keeps films from climbing ("Films above the tide").

- *A level shelf of two to four nodes between land and lower water* (50 m between nodes, 0.25 m of water on it but for its last node, Manning 0.025), the share of the film left, the shelf's first node on an element face / inside an element:

  | | after 20 min | after 1 h |
  |---|---|---|
  | two nodes, before | 95 / 99 % | 88 / 96 % |
  | now | 9 / 16 | 2 / 5 |
  | the same bed on elements a quarter and an eighth the length | 7–8 | 3 |
  | three nodes, before | 30 / 99 | 30 / 98 |
  | now | 22 / 22 | 11 / 8 |
  | refined | 14–16 | 6–7 |
  | four nodes, before | 100 / 35 | 99 / 34 |
  | now | 24 / 28 | 10 / 12 |
  | refined | 22–23 | 9–10 |

  The films that stood ran at up to 2.3 m/s. The two-node shelf is the gate, `a_film_runs_off_a_shelf`. Without friction the two-node film gets off in the old kernel too (1.2 mm after ten minutes).
- *A dry node 0.66 m below the sea* behind a node 1.7 m deep and one of 16 m floods to the sea's level (`a_dry_node_below_the_sea_floods_over_a_steep_bed`); it stayed dry.
- *Frøya's whole mesh*, the scored 2D day: nodes standing dry (under 1 cm) more than 0.1 m below the wet water beside them in their element were 55, 69 and 62 at 6, 7 and 8 h, about high water, 34–42 of them by more than 0.3 m and the worst by 0.80, and 16 at low water; now 0 at each.
- *The shelf cut out of the run* (15 elements, its state at 13 h, Manning 0.025): 95 % of 9,790 m³ left after an hour before, 54 % now; with 0.25 m at rest at the start 70 and 28 %. What is left runs off at the pace of friction (0.05–0.1 m deep, 0.1 m/s).
- *The patch* loses the film but keeps 0.1 m on the shelf, because its nesting band draws it to the whole run's snapshots, which have the film. A patch cannot show a film gone that its parent has. Nor may its cut lie at the shore: at a face that was cut through a node the parent has dry, the water that now floods the node ran out into the parent's state at 1.2 m/s.
- *Thacker* P2, L1 of the depth: 5.37 % at 16² and 1.79 % at 32² (5.37 and 1.81 before both fixes); Ritter's dam break 1.527 % (1.520).
- **Strictly between the beds** is as good on all of these, but moves the currents at 20 m deep nodes beside the shore by up to 0.16 m/s: at the lowest node of a line the depth has no slope, the bed takes the surface's, and a strict bound cuts part of the slope's pull there. With half the shallower depth the deep nodes of the patch are the same within 2 mm/s.

**This was pond P too** (above), most likely: "perched 0.62 m above a dry interior sill it should drain over", whose node held 0.00–0.01 m.

**The bed alone bounded**, without the depth that follows, opens nothing on the flood and makes the node before it run: the bed's slope to the dry node pulls at water that cannot pass (1.2 m/s at element 48, where the old kernel had none).

**Not the cause:** the positivity step, which scales a whole element to its mean and could lift sea water onto a shore element's film each time a node dips below zero. Taking the deficit from the wet nodes by their depth instead gave the patch bit for bit the same: no node of that shelf dips.

### The scored day on the new shores (2026-12-25; P1.2)

`cases/froya/scored_2026-06-12.toml`, 24 h, the kernel before "A covered sill is a wall too" against today's. The fastest node of the run was at 7.97 m/s, a pit at 16 h; now 1.46, and no node passes 1.5 m/s in any hourly frame. No node stands dry below the water beside it at high water (55–69). Mausund scores the same (centred 4.24 cm against the observations, r 0.9983), and so do the M2 currents against NorKyst at 2,441 points (median 0.97, RMS difference 6.1 cm/s): the defects were local. In NorKyst's 3–30 m of water the median rises from 0.79 to 0.83. The day on the chart's datum is in `notes/inputs-forcing.md`.

The new kernel costs nothing one can measure: half an hour of that day on four threads, alternating, 39.8, 38.9 and 36.5 s before against 40.0, 36.3 and 36.9 s now.

### The shores in 3D (2026-12-25; P1.2, closed)

The barotropic pass of a 3D run takes the same subcells, so the defects of the last three sections could be there too. Three 1.5 km patches of the scored day about their places, in 3D (20 levels, about 190 P2 elements, nested in NorKyst, no wind and no heat flux; 5–7 minutes on one core for 14–17 model hours), the kernel before and after:

| | before | now |
|---|---|---|
| the shelf at −0.28 m about 63.8734°N 8.6059°E, from 12 to 14 h | 0.32 m at 0.74 m/s, not falling | 0.08 → 0.03 m at under 0.07 m/s |
| water above its spill level on that patch at 14 h | 18,190 m³ | 5,793 m³ |
| nodes dry more than 0.1 m below the water beside them at 6–8 h, patches 9646 and 63.7798°N | 1 and 1 (by 0.65–0.82 and 0.47–0.69 m) | 0 and 0 |
| the 17 m pit there, 11–13 h (2D: 2.0 m/s) | ≤ 0.12 m/s | the same |
| element 9646's pit, 13–17 h (2D: 7–10 m/s) | 0.00 m/s | 0.00 |

So the films were a defect of the 3D runs as well, and are cured; the pits were the 2D runs' alone. The slow forcing does not take the sill's force back: `slow_forcing_into` subtracts the mean flow's advection and Coriolis from the layers', and the pass keeps its pressure and its walls.

**The 1 m shore element that set the 3D step** (element 7507 at (4.2, −13.5) km, 3.1 m/s, 0.24 s, October) was an element of an earlier mesh and bed: today's has nothing between +0.2 m and −20 m there. The 72 h runs since had their step from advection in 14–22 m of water (12 s), and the patches' smallest element step is 104 s. Nothing is left to look for until a run reports a shore element that holds its step.

### Order N on a generated mesh (found 2026-12-24; P1.7)

The convergence gates distorted their meshes by a smooth field, whose elements become parallelograms under refinement. A Gmsh mesh is a new mesh at every resolution, as distorted at each. With every vertex moved at random by up to 0.15 of an element's side, afresh on each mesh, the 2D solution converges at order N, not N + 1 (`test_convergence_on_jittered_elements`; L2 errors, orders 4 → 8 → 16 → 32 elements a side):

| | squares | smooth distortion | jittered |
|---|---|---|---|
| advection P1 | 1.36, 1.62, 1.83 | 1.27, 1.55, 1.78 | 1.17, 1.20, **1.08** |
| advection P2 | 2.54, 2.94, 3.06 | 2.31, 2.87, 3.00 | 2.35, 2.28, **2.07** |
| `EntropyStable` P2, depth | 2.74, 3.06, 2.99 | 2.65, 2.95, 2.95 | 2.77, 2.94, **2.75** |
| ... momentum | 3.73, 3.48, 3.25 | 3.35, 3.24, 2.53 | 3.45, 2.96, **2.32** |
| `WetDry` P2, depth | 2.71, 2.96, – | 2.66, 2.86, 2.99 | 2.79, 2.85, **2.71** |
| ... momentum | 3.53, 3.65, – | 3.22, 3.41, 3.10 | 3.30, 3.03, **2.50** |

**The cause is the GLL quadrature.** The advection is the plain conservative form, with each node's own metric, so it is not the split forms' averaged metric. On a general quadrilateral `J∇r` is linear along a line: the volume integrand `J∇r · F ∂φ` has degree 2N along its derivative and the mass `J u φ` 2N + 1, and N + 1 GLL points are exact to 2N − 1. On a parallelogram the volume term is exact along its derivative, and on a smooth distortion the metric's slope is O(Δx) smaller. A prototype (nodal advection in numpy, the same jitter, 4 to 64 elements a side) confirms it, orders from 16 → 32 and 32 → 64:

| | P1 | P2 |
|---|---|---|
| GLL collocation (ours) | 1.12, 1.01 | 1.90, 1.86 |
| volume and faces exact, GLL-lumped mass | 1.48, 1.13 | 2.20, 1.73 |
| volume, faces and mass exact | 2.00, 2.00 | 2.95, 2.99 |

So the volume term alone is not enough; the lumped mass loses the order as well.

**What it means for the runs.** On P2 with 16 elements to a wavelength the exact scheme's error is a fifth of ours in the advection prototype. The split forms' depth error on the jittered mesh is only 1.2–1.5 times the squares' at 16 and 32 elements, their momentum error 1.8–3.5 times. At 8 elements to a wavelength the jittered and the square meshes are closer still (depth 1.16 times), and a coast's features are resolved with fewer. No coast run has been checked for it. A claim of third order at P2 on a Gmsh mesh would be wrong: a study that generates a new mesh at each resolution should expect N, one that splits a mesh's elements N + 1, since a split quadrilateral's parts approach parallelograms. Parked below.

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
- **P1.7** Merge the three legacy long-run conservation tests in `tests/swe_2d_test.rs` into one on `Simulation` when tests move off the legacy steppers. *(Folded 2026-11-15 into `TODO.md`'s P6 the legacy 2D paths.)* *(Done 2026-12-24.)*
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
- **P1.2** `EntropyStable`'s Lax–Friedrichs dissipation (`flux::entropy_stable_dissipation_2d`) damps the shear at `|uₙ| + √(gh)`, as HLL did at the faces of `WetDry` (2026-12-23, "The shear at the element faces"). `u_t D_h − ½ |F_h| Δu_t` for its tangential part would carry it with the water and stay entropy stable. No run takes this formulation where it wets and dries, so nothing measured waits on it.
- **P1.2** The normal velocity's jump at the faces: HLL's damping of it costs a further 8–10 % of the transport on the shoal fixture, but P3's order needs some of it (2026-12-23, same section). A damping scaled by how well the element resolves the jump, not by the Froude number alone, is untried.
- **P1.2** Lower priority: convex DG/FV blending (Hennemann–Gassner) so one shallow node doesn't switch a whole line to subcells (a whole element until 2026-12-23, "Flux differencing beside dry nodes").
- **P1.7** Order N + 1 on generated meshes (2026-12-24, "Order N on a generated mesh"). Exact mass and volume integrals would give up the diagonal mass, the positivity bound and the split form's entropy balance; N + 1 Gauss points keep a diagonal mass and are exact for both terms, but have no nodes on the faces, which the GLL subcells, the lines' cuts and the 3D interfaces are built on. Only if a run is shown to be limited by it.
- **P1.2** The late error of the transport past the frictionless island with the shallow lines at 2× and 3× refinement (27 % off for the whole elements' 12–23 %, 2026-12-23, "Flux differencing beside dry nodes"): where the two schemes part, from the second half of the 12.42 h tide on (`shoal_tide(-1.0, 44712.0, 2, None)`, `State` for the other).

### Dropped

- **P1.2** Only if friction's first-order error matters on flats: second-order IMEX for point-implicit friction (13–32 % above exact decay at dt·Λ ≈ 3). *(Dropped 2026-11-15: only if, as the line says.)*
