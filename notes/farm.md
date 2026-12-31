# Salmon-farm application target, cage drag and pen scale (F.1, F.5)

## Application target: currents around a salmon farm

Goal (added 2026-09-26): resolve currents at a farm site (cages ≈ 40–60 m across, nets 20–40 m deep) inside a NorKyst-driven coastal domain, and track sea-lice larvae, feed and faeces from the cages. A 3D visualisation (Bevy, separate crate) reads the model output; it is not part of `dg-rs`.

This section only orders the existing items for that goal and adds the two farm-specific ones (F.1, F.2). Everything else lives in its own priority section.

**Stage A: 2D farm-scale currents.** Depth-averaged, so it answers tidal exposure and the wake of the farm, not the surface layer.
1. P1.3 geometry (blocker): coastline-fitted meshes with elements of tens of metres at the farm and kilometres offshore. General quadrilaterals are supported in 2D since 2026-09-26, and all-quad Gmsh meshes (MSH 4.1/2.2) load since 2026-09-26 (see `docs/gmsh-meshes.md`). A coastline-fitted Frøya mesh is built from the topobathy model since 2026-09-27 (`scripts/gmsh_coastline_mesh.py`, `froya_real_data mesh=`); since 2026-09-28 without the degenerate quads that set its time step (1.84× faster), it costs ≈ 4× the 500 m grid per model hour, mostly in the local time stepping's stage dependency (see P1.3). Triangles or quad-dominant meshes and CSR are still open.
2. P1.6 shoreline cliffs and bathymetry: done at 50 m (2026-09-26: `BedRaster`, `Bathymetry2D::project`, Kartverket's topobathy model, `raise_isolated_wet_nodes`). Farm-scale meshes (tens of metres) need the service's 1 m level, which has depths only inside surveyed projects: merge it over the 50 m model where it has data (see P1.6).
3. ~~F.1 cage drag (2D form)~~ done 2026-09-26 (`CageDrag2D`, `with_cage_drag`).
4. ~~P2.5 local time stepping~~ done 2026-09-27 (`MultirateSSPRK3`: 2.4–2.8× on a 20 m farm mesh; with horizontal viscosity since 2026-09-28; see P2.5 for the follow-ups).
5. ~~P1.5 nesting of NorKyst ū, v̄, η and the P1.6 atmospheric forcing reader~~ done 2026-09-27 (`OceanModelState` with transport scaling, relaxation band and bed blending; `AtmosphereReader` + `GriddedAtmosphere2D`; gauge-corrected tides with NorKyst's residual, `with_tidal_correction`; see P1.5 for the follow-ups).
6. ~~P3.1 current validation~~ tooling done 2026-09-27: station series of η, ū, v̄ sampled at the station by evaluating the DG polynomial there (`PointLocator2D`, `Probe2D`; F.2 reuses them), tidal-ellipse fit and complex difference (`fit_tidal_ellipses`), ADCP comparison paired by time. Still to do: real current data (farm-site surveys, see P3.1).
7. ~~F.2 particle tracking in 2D~~ done 2026-09-28 (`particles::ParticleTracker2D`: RK4 on the DG velocity, random walk, walls, open exits, stranding; online or between snapshots; see F.2 for the follow-ups).
8. ~~Minor: `SpatiallyVaryingManning2D` as `BottomFriction2D` (P1.2); the vacuous tests in P1.7~~ done 2026-09-28.

**Stage B: 3D.** Lice larvae live in the upper few metres and respond to salinity, so dispersion needs the stratified surface layer.
- P4.2 (tracer constancy and 3D open boundaries: done 2026-09-30; momentum in inventory form: done 2026-09-30; 3D nesting with the NorKyst/ROMS 3D reader: done 2026-09-30; not yet run on real NorKyst output), P4.3 (balanced PGF: done 2026-09-30; vertical grid), P4.4 (GLS: done 2026-10-01, with `k`, `ψ` advected since 2026-10-01; quadratic bottom drag: done 2026-09-30), P4.5 (3D wet/dry: done 2026-09-30; vertical advection order: done 2026-09-30; 3D horizontal viscosity: done 2026-10-01, with Smagorinsky and limited Akima at fronts: done 2026-10-01; parallel, non-allocating 3D kernels: done 2026-10-01; split-form momentum advection: done 2026-10-02, P2 no longer needs viscosity to be stable), rivers (P1.6 volume sources: done 2026-10-01, `source::river`; the NVE/ROMS river-file reader is open, P5.1), then P4.6 validation (the idealised fjord estuary: done 2026-10-01; the stratified seamount: done 2026-10-01, it found the rest state unstable over slopes, fixed by the σ-pairs PGF with split-form tracer advection).
- General quadrilaterals in 3D (P1.3): done 2026-10-03, so the coastline-fitted meshes run in 3D. A 3D run on the Frøya coastline mesh is next (P1.3).
- ~~F.1 cage drag (3D form)~~ done 2026-10-01 (`Hydrostatic3D::with_cage_drag`); ~~F.2 in 3D~~ done 2026-10-01 (`ParticleTracker3D`: σ-levels, Visser's walk, sinking and settling); ~~lice larvae behaviour~~ done 2026-10-01 (`SalmonLice`: light-seeking, salinity avoidance, degree-days). All together in `examples/farm_3d.rs`.

Not needed for this goal: P0.11/P2.7 (GPU, MPI), P3.2, P5.2–P5.4, most of P6 and P7. Until Stage B is validated, the particle tracker and the visualisation can be developed against NorKyst-800 3D fields.

### F.1 Cage drag
- [x] Momentum sink from the net as a porous region: S = −½·C_d·a·|u|u per unit volume, with a (net area per volume) and C_d from the net solidity (Løland 1991; review in Klebert et al. 2013, Ocean Eng. 58). Fouling raises the solidity, so it is a per-cage parameter (`NetCage`, `NetCage::circular` with Løland's C_d and a = 4/(πR)).
  - [x] 2D (2026-09-26, `source/swe_2d/cage.rs`): integrated over the net depth only, Λ = ½C_d a |u| min(d_net, h)/h, over the cage footprint.
  - [x] 3D (2026-10-01, `physics::cage_drag`, `Hydrostatic3D::with_cage_drag`): per σ-layer, weighted by the layer's share above the net bottom; linearised like the 3D bottom drag (`−Λ̄ū` point-implicit in the barotropic pass, the shear part in `G`, `−λ_l u_l` implicit in the vertical solve). Gates in `simulation_3d.rs`: unsheared flow decays as the 2D drag (first order), only the layers inside the net slow down, wind against nets reaches `Σ H_l λ_l u_l = τ/ρ₀` to 8.7e-14.
    - [ ] `G`'s shear part `−D Σ Δσ_l λ_l (u_l − ū)` is explicit (AB3-extrapolated with the rest of `G`): at `λΔt ≥ 10` it overshoots and reverses the stopped flow by < 1 % of `u₀` (`a_strong_cage_drag_is_stable_at_long_steps`; none up to 5). Harmless at farm steps (`λ ≈ 0.005–0.02 /s` at 0.5–1 m/s, Δt ≲ 60 s), but a coarse 3D run with long baroclinic steps through a farm should keep `λΔt` below ≈ 5. The bottom drag's shear part has the same structure. Measured 2026-10-01: not the AB3 extrapolation (with `G` frozen at `tⁿ` the numbers are identical; the first step, AB1, already overshoots). It is the split itself: the pass damps the whole `ū` at `Λ̄` while the drag acts only on the netted layers. Any implicit rate `Λ_imp ≥ 0` in the pass, with `G` taking `D Σ Δσ_l λ_l u_l − Λ_imp ū` at `tⁿ`, keeps the steady balance exact; the drag-weighted mean `Λ_imp = Σ a_l λ_l (u_l·D̃)/|D̃|²`, `a_l = Δσ_l λ_l/(1 + Δtλ_l)`, `D̃ = Σ a_l u_l`, makes one pass equal the vertical solve's backward-Euler mean when nothing else acts, but the pass's per-stage implicit damping compounds to ≈ `e^{−ΛΔt}`, not `1/(1 + ΛΔt)`, so the match needs `G` and the rate chosen against that (and `dt` in `G`, which `slow_forcing_into` does not get). Not worth it at farm steps.
    - [ ] Wake turbulence: the nets produce TKE (`P = Σ λ_l |u_l|²` per unit mass, as in canopy models; Beudin et al. 2017 for vegetation in ROMS/COAWST) that GLS does not see; the wake's mixing below the cages comes only from the shear the drag makes. Since 2026-10-01 `k` and `ψ` are advected (P4.4), so net-made TKE would be carried into the wake: add it as a source of the `k` equation (and `ψ`'s, with Beudin's `c_ψ4`) per caged layer.
    - [x] A 3D farm run: `examples/farm_3d.rs` (2026-10-01), two cages in a stratified, periodic tidal channel, 3D against 2D with and without cages, the profile behind a cage, the drag force, and particles (larvae, faeces, feed) from the cages. At 3 h (≈ 0.34 m/s):
      - The depth-mean wake is the same in 3D and 2D (10.0 % deficit 50 m behind the cage in both; 5.1 against 4.4 % at 400 m), but in 3D it is a 20 % deficit over the net's 20 m, unchanged 100 m behind, with 4–12 % more current underneath.
      - The drag on the farm is 90 kN in 3D against 72 kN in 2D: the current is surface-intensified (0.37 m/s in the top layers, 0.34 depth mean) and the nets hang in the fast part. A depth-averaged model underestimates cage loads by ≈ 20 % here.
      - Feed (10 cm/s) lands ≈ 110 m down-current, faeces (3 cm/s) ≈ 290 m.
      - Larvae released over the top 5 m stay there (passive, `lice=passive`: 10/50/90 % at 0.5/2.3/4.2 m after 1 h; swimming, the default `lice=ladim` since 2026-10-01: 0.0/0.6/2.4 m, all swimming up in the 03:00 UTC June light): with no wind and a 2 °C thermocline at 10 m, GLS leaves K ≈ 1e-6 m²/s above it (1e-4 at 15 m, 2–3e-2 in the bottom boundary layer). Real sites need the wind (and the surface-wave TKE item in P4.4) before larval depth statistics mean anything. Since 2026-10-01 `farm_3d wind= waves= closure=` has both: generic GLS under 0.1 Pa gives K ≈ 2e-3 m²/s at 1 m (log-layer surface) or 1e-2 (breaking waves, z₀ₛ = 1 m), and the larvae spread to 0.4/2.7/6.1 m or 0.8/3.4/7.2 m; real sites still need the wind and `H_s` from forcing files (P4.4).
      - With `k`, `ψ` advected (P4.4, 2026-10-01) the farm is unchanged to the reported digits: wake 10.02 % at 50 m and 5.03 % at 400 m, drag 89.9 kN. At 0.34 m/s the channel's turbulence is made and dissipated where it is; advection should matter at fronts, sills and in wind-mixed layers carried into still water, not here.
      - The real fjord site with a tide through an open boundary: done in 2D 2026-10-24 (Kattholmen, below). The 2D and 3D undisturbed currents differ (0.31 against 0.34 m/s) because Chézy on ū is not the 3D log-layer drag on the bottom layer (the P4.4 friction-consistency item).
    - [ ] The splitter's layer-drag buffer is dense (`[element][node][level]`, `ModeSplitIntegrator` `layer_drag_rate`) and `Hydrostatic3D::layer_drag_into` zeroes all of it every step, though only the cage nodes are ever nonzero. Cheap next to a 3D step; a sparse form over `CageDrag2D::nodes` (rates per caged column) would also let the vertical solve skip the lookup.
  - [x] Cages are comparable to or smaller than an element: each node is weighted by the area of its GLL subcell inside the footprint over w·J (adaptive bisection on the signed distance), so Σ wJφ is the footprint area on any quadrilateral.
- [x] Point-implicit with the bottom friction (`ImplicitDamping2D::cages`, `SWEPhysics2DBuilder::with_cage_drag`).
- [x] Gate tests (`tests/cage_drag_test.rs`):
  - Porous band across a periodic channel driven by a body force: momentum-flux and pressure loss across the band = drag − forcing (1e-3); total drag = total forcing (1e-4).
  - Mass conserved; lake at rest over a rough bed with cages exact (1e-10).
  - Magnitude: domain-wide cage against a body force reaches the analytic u² = 2Gh/(C_d a min(d, h)) (1e-6); decay of uniform flow converges at first order.
- [x] A farm-wake case at a real site (2026-10-24): Kattholmen (site 14042) in the Mausund box, `froya_real_data … site=data/sites/14042.txt` (the command is in the example's docs; the analysis is `examples/common/farm_site.rs`, the maps `scripts/farm_wake_map.py`).
  - Setup: 2D, nested in NorKyst with the atlas tides, on the 3D-smoothed bed (`slopes3d=on debug_3d=thin=1`, which the island-lee validation needs), P2, LTS 8, ν = 1 m²/s, 31 h from 2025-06-15 00 UTC with a 3 h ramp. The site's 8 cages (`CageGrid::RING_160M`: 2 × 4, radius 25.5 m, nets 20 m, solidity 0.25) as `CageDrag2D`, against the same tide without them. 275 elements of 11–29 m edges within 170 m of the farm's centre.
  - Cost: 5385 s wall without the cages, 5155 s with them (≈ 170 s per model hour; the machine was shared with builds and tests part of the time). Particle tracking took 84 s of it.
  - Results over the last 2 M2 periods (6.16–31 h):
    - The farm lies in slack water: 0.039 m/s mean at its centre, largest 0.10. NorKyst has 0.21–0.25 m/s M2 here (the island lee, P3.1), so every number below scales with a current that may be 2–5× too weak. The principal axis is 121°/301°, with 0.015 m/s RMS across it. The residual is 0.017 m/s toward 146°: the farm is on the edge of an eddy south of a 0.10–0.15 m/s westward residual stream 300–600 m to the north.
    - The cages slow the farm by 9 %: speeds at the cage centres are 0.89–0.94 of those without cages (farm mean 0.041 against 0.045 m/s).
    - Drag on the farm: mean 5.8 kN, largest 15.5 kN at 0.086 m/s. That is 1.9 kN per cage; scaled by u² to 0.34 m/s it is ≈ 30 kN per cage, close to `farm_3d`'s 36 kN in 2D.
    - The wake is short. Along the current through the centre the deficit is 5–8 % inside the farm (the farm's edge is 136–144 m from the centre), 2.2 % (toward 138°) and 0.6 % (toward 289°) at 200 m, i.e. 60 m beyond the edge, and about 1 % or less from 300 m on. Samples with ≥ 0.02 m/s at the centre: 97 toward 138°, 31 toward 289°.
    - Wake area over 5 / 10 / 20 %: 12.7 / 2.6 / 0.2 ha toward 138° and 8.6 / 2.2 / 0.2 ha toward 289° (the frame itself is 6.6 ha).
    - Residual: at the centre 0.0165 m/s toward 146° without the cages, 0.0154 m/s toward 144° with them. The cages change it by 1.9 mm/s on average within 250 m and 0.7 mm/s within 1 km. The largest change, 4.7 mm/s, is 130 m north-north-east of the centre, where the cages push the eddy north-east. That is a 10–20 % change of a 2–4 cm/s residual near the farm, and nothing beyond 1 km.
    - Particles: the depth drift's effect on connectivity is in `notes/particles.md` (F.2, the depth drift).
  - Caveats:
    - The two southern cages stand on a 9–10 m bed (the others on 20–42 m), so their 20 m nets act over the whole column. Check the bed at the frame and the cage layout before trusting their share.
    - ν = 1 m²/s sets these numbers (the ν sweep, below): at that ν the farm's current is half of what it is at 0.1.
    - 2D: `farm_3d`'s 3D drag was ≈ 20 % above 2D in a surface-intensified current, and the wake sits in the net's 20 m.
  - ν, chosen 2026-10-25: `cs=0.1 nu=0.1` (Smagorinsky's C_s = 0.1, as the 3D default, over a 0.1 m²/s background). The same case at ν = 10, 1, 0.1 and C_s 0.1 + ν 0.1, after the shoreline viscosity fix (PR #173), four runs at once on 6 threads each (3.3–4.2 h per run):

    | | ν = 10 | ν = 1 | ν = 0.1 | C_s 0.1 + ν 0.1 |
    |---|---|---|---|---|
    | current at the centre without cages, mean / largest (m/s) | 0.013 / 0.025 | 0.039 / 0.099 | 0.083 / 0.322 | 0.087 / 0.260 |
    | M2 major axis at the NorKyst point (NorKyst 0.246 m/s) | 0.037 | 0.075 | 0.12–0.13 | 0.083–0.087 |
    | farm's mean speed, cages / open (m/s) | 0.017 / 0.017 | 0.041 / 0.045 | 0.076 / 0.095 | 0.070 / 0.093 |
    | drag on the farm, mean / largest (kN) | 1.0 / 2.4 | 5.9 / 15.4 | 24.0 / 83.3 | 18.6 / 66.6 |
    | wake area over 5 %, each way (ha) | 3.3 / 0.2 | 13.0 / 9.0 | 196 / 249 † | 181 / 240 † |
    | residual change within 250 m, mean / largest (mm/s) | 0.1 / 1.2 | 1.9 / 4.7 | 17 / 35 † | 13 / 30 † |
    | RMS of u_cages − u_open at 26 h, within 0.5 km / at 1–2 km (m/s) | 0.0001 / 0.0001 | 0.004 / 0.0005 | 0.117 / 0.105 | 0.095 / 0.106 |
    | particles, depth walk K = 0.1: own cage / another / within 1 km at 31 h (%) | 31 / 77 / 93 | 8.4 / 56 / 18 | 11 / 57 / 11 | 14 / 61 / 8.5 |

    - ν ≥ 1 sets the farm's current. From ν = 10 to 1 to 0.1 the mean current at the farm goes 0.013 → 0.039 → 0.083 m/s; the island lee's eddies, which carry the flow past the farm, are damped. At ν = 1 the farm-scale Péclet number is UL/ν ≈ 0.04 · 100 / 1 ≈ 4, so viscosity, not the cages, shapes the wake; at 0.1 it is ≈ 80. The physical estimates are lower still: Elder's depth-mean 0.07 u* h ≈ 0.004–0.01 m²/s (u* = 0.002–0.005 m/s, h = 30 m), Okubo's (1971) diffusivity at 100 m, 0.0103 L^1.15 cm²/s ≈ 0.04 m²/s.
    - The new kernel leaves ν = 1 where it was: drag 5.9 against 5.8 kN, the wake and the connectivity within 0.5 points of the 2026-10-24 run (results above).
    - † Below ν = 1 the paired runs decorrelate. The cages' disturbance grows through the eddying lee until the two runs no longer share their eddies: the RMS velocity difference reaches 70–110 % of the RMS speed within 2 km by 26–31 h (at ν = 1 3–4 % within 500 m, nothing beyond 2 km). So at ν = 0.1 the wake table (−105 % "deficit" 100 m up-current), the wake areas and the residual change measure the eddies' divergence, not the farm. The drag and the speeds at the cage centres are local, and stand: the cages slow the farm by 20–25 %, against 9 % at ν = 1. The control run below measures the floor (2026-10-27).
    - Smagorinsky's part adds little at the farm (`(0.1 · Δ)²|S|` ≈ 1e-3 m²/s on 10 m node spacing) and more on the coarse offshore elements; it is chosen for consistency with the 3D path's horizontal viscosity, not for a measured difference at the farm.
    - The NorKyst point's M2 phase is 60–90° off at every ν, so ν is not the whole island-lee question (P3.1). Its 1-day fits have R² 0.52–0.79 at ν ≤ 0.1, where the eddies are.
    - ν = 10 is also suspect locally: element 1183, a shoreline element 250 m north-west of the farm's centre (nodes from 1 cm on a −0.89 m bed to 18 m), runs at 0.2–0.8 m/s from 6 h, and its film node reaches the 20 m/s cap at 31 h (still at ν ≤ 1; P1.2 in `notes/2d-numerics.md`).
  - The wake's noise floor, 2026-10-27 (`farm_control=F`, PR #175): a third run with the cages at F times their drag; its departure from the open run is the floor, reported beside every wake and residual number. The solver is deterministic (the open runs' VTUs are byte-identical at 6, 12 and 24 threads), so the runs differ only through the drag. The wake's deficit is now that of the summed speeds, `1 − Σ|u_cages|/Σ|u_open|` (it was the mean of the per-sample ratios, which slack-water samples blew up to the −105 %). Kattholmen at `cs=0.1 nu=0.1`, 31 h, the analysis over 6–31 h; the 1 % and the first 10 % control ran as cages of `solidity=0.0105` and `0.06` (C_d 1.0 and 10.2 % of 0.25's), on the old (mean-of-ratios) report:

    | | 1 % (solidity 0.0105) | 10 % (solidity 0.06) | 10 % (`farm_control=0.1`) | cages |
    |---|---|---|---|---|
    | hour when RMS u − u_open reaches 0.01 m/s at 0.5–1 km | ≈ 26 | ≈ 13 | — | ≈ 8 |
    | RMS u − u_open over RMS speed at 26 h, < 0.5 km / 0.5–1 km | 0.07 / 0.09 | 0.61 / 0.94 | — | 0.59 / 0.96 |
    | farm's mean speed over the open run's (0.093 m/s) | 1.00 | 0.97 | 1.03 | 0.75 |
    | cage centres' mean speed over the open run's | 0.98–1.01 | 0.86–1.05 | 0.91–1.12 | 0.62–0.83 |
    | wake area over 5 %, each way (ha) | 12 / 37 | 99 / 169 | 95 / 139 | 181 / 240 |
    | residual change within 250 m, mean / largest (mm/s) | 1.4 / 4.5 | 11.1 / 23.9 | 6.3 / 16.1 | 13.3 / 29.7 |

    - A smaller disturbance diverges later, not less. Every run's departure grows at the same rate (e-folding 3–6 h, from the hours at which the rings pass 0.01 m/s) to the same level: by 26 h the 10 % control departs from the open run as far as the cages (0.6 within 500 m, 0.9–1.0 at 0.5–1 km), while the 1 % control is still 7× below at 31 h. So the floor's size depends on F through the time it takes to diverge, and F = 0.01 understates it over a 31 h window. 0.1 diverges by 27–30 h (the new departure table, within 500 m: 0.03 at 12 h, 0.28 at 21 h, 0.70–0.90 at 27–30 h, the cages' 0.11 at 6 h, 0.23 at 12 h, 0.70–0.83 from 21 h).
    - The two 10 % controls are two realisations of the noise,: farm speed 0.97 against 1.03, wake 99 / 169 against 95 / 139 ha, residual change 11 against 6 mm/s. So one control gives the floor to 10–20 % for the areas and to a factor 2 for the residual change; several (different F or start times) would give its spread.
    - Above the floor, `farm_control=0.1` (ratio of sums): the farm's slowdown (25 % against ±3 %), the cage centres (0.62–0.83 against 0.91–1.12), and the wake toward 275° (westward) from 400 m up-current to 200 m down: 13–28 % against −5 to +5 %. Within it: the wake toward 126° (3–10 % at 0–200 m against the control's 2.5–11 %), everything beyond 300 m both ways (the control has −28 % at 300 m toward 275°), and the residual change (13 against 6–11 mm/s within 250 m). The wake areas are 1.7–1.9× the control's, so about half of the cages' area is noise.
    - The cages' effect is clean only before the runs diverge: within 500 m the departure is 0.11 at 6 h with 0.01 beyond, where the control's is 0.02. A wake that is not a floor-limited difference needs the paired comparison over the first hours after the cages appear, at several phases of the tide (branch runs from the open run's state; TODO F.1, a 2D restart).
  - The wake before the runs diverge, 2026-10-28 (branch runs on the 2D restarts of P5.3, same PR): an 18 h open run at `cs=0.1 nu=0.1` (41.5 min on 24 threads) kept a restart every 3 h (`restart_hours=3 restart_keep=1`). Five branches resumed it at t0 = 6, 9, 12, 15 and 18 h with `site=data/sites/14042.txt farm_control=0.1 spinup_hours=t0 hours=t0+6`, so each branch's open, 10 % control and caged runs start from the same state and the report covers [t0, t0 + 6 h] (37 samples, 0.48 M2 periods; the departure table is hourly for records ≤ 12 h). The five ran at once on 4 threads each, 15 runs in 2.8 h (3190–3360 s per 6 model hours). The script is `output/f1_branch/branches.ps1`.
    - Determinism: resumes are byte-identical at 4 and 24 threads and on repeat. A branch's open run is not the 18 h open run, though (0.05–0.1 % of the RMS velocity 1 h after the restart, 0.4–0.5 % after 6 h): the nodal factors of the NorKyst tidal correction are taken at half the run (P1.5), and a branch ends earlier. With the open run's `hours=18` a resume from 15 h matches it byte for byte at 16–18 h. The three runs of a branch share `hours=`, so the paired comparison is clean. (Fixed 2026-10-28: the nodal factors are now those of each time, so a branch to any end reproduces the open run; `notes/boundaries-nesting.md` P1.5.)

    | t0 (h) | 6 | 9 | 12 | 15 | 18 |
    |---|---|---|---|---|---|
    | current at the centre, open run, mean / largest (m/s) | 0.073 / 0.23 | 0.148 / 0.26 | 0.150 / 0.26 | 0.086 / 0.21 | 0.068 / 0.12 |
    | farm's mean speed over the open run's: cages / control | 0.84 / 0.98 | 0.73 / 0.96 | 0.72 / 0.95 | 0.76 / 0.96 | 0.77 / 0.97 |
    | cage centres over the open run: cages / control | 0.77–0.88 / 0.97–0.99 | 0.64–0.89 / 0.94–0.98 | 0.63–0.99 / 0.92–1.00 | 0.50–0.94 / 0.90–0.99 | 0.64–1.00 / 0.92–1.00 |
    | drag, mean / largest (kN) | 22.7 / 52.9 | 29.9 / 65.4 | 25.7 / 68.9 | 18.8 / 100.4 | 20.3 / 39.9 |
    | departure < 500 m at t0 + 1 h, cages / control | 0.19 / 0.026 | 0.015 / 0.002 | 0.15 / 0.023 | 0.067 / 0.010 | 0.056 / 0.008 |
    | departure < 500 m at t0 + 6 h, cages / control | 0.18 / 0.026 | 0.34 / 0.058 | 0.10 / 0.034 | 0.25 / 0.038 | 0.23 / 0.030 |
    | departure beyond 500 m at t0 + 6 h, cages / control | 0.13 / 0.069 | 0.10 / 0.022 | 0.094 / 0.021 | 0.13 / 0.022 | 0.14 / 0.012 |
    | westward ray (samples): deficit at 50 / 100 / 150 / 200 / 300 m (%) | 268° (6): 13 / 29 / 15 / −3 / −3 | 282° (24): 29 / 34 / 26 / 9 / −1 | 282° (22): 26 / 26 / 19 / 7 / −1 | 258° (4): 0 / −9 / 4 / −3 / −2 | 246° (6): 13 / 19 / −7 / −3 / 3 |
    | the control's there (%) | ≤ 1 | 4 / 6 / 5 / 3 / 0 | 3 / 4 / 4 / 2 / 0 | ≤ 1 | 2 / 4 / 1 / −1 / 0 |
    | eastward ray (samples): deficit at −100 / 50 / 100 / 150 / 200 m (%) | 140° (28): 0 / 2 / 8 / 8 / 3 | 172° (13): 12 / 3 / 5 / 6 / 3 | 112° (15): 34 / 5 / 5 / 24 / 11 | 109° (33): 19 / −1 / −9 / 1 / −4 | 118° (31): 10 / −6 / −7 / 0 / 2 |
    | the control's there (%) | ≤ 1 | 2 / 0 / 1 / 1 / 0 | 16 / 9 / 6 / 6 / −1 | 4 / 1 / 0 / 3 / 0 | 2 / 0 / 0 / 2 / 2 |
    | wake area over 5 / 10 / 20 %, westward (ha) | 102 / 60 / 27 | 127 / 76 / 33 | 83 / 49 / 22 | 9.5 / 4.0 / 1.1 | 139 / 71 / 29 |
    | the control's (ha) | 16 / 3.7 / 1.1 | 17.5 / 4.9 / 1.1 | 12 / 3.0 / 0.8 | 0.3 / 0.1 / 0 | 9.3 / 2.6 / 0.5 |
    | wake area over 5 / 10 / 20 %, eastward (ha) | 66 / 38 / 18 | 13 / 6.2 / 1.6 | 112 / 75 / 40 | 70 / 38 / 17 | 55 / 26 / 8.8 |
    | the control's (ha) | 9.5 / 2.6 / 0.3 | 0.2 / 0 / 0 | 33 / 14.5 / 3.7 | 11 / 4.1 / 1.0 | 4.8 / 1.7 / 0.2 |
    | 6 h mean current's change within 250 m, mean / largest (mm/s): cages / control | 7.8 / 20 · 1.1 / 2.4 | 23.5 / 56 · 3.5 / 8.8 | 15.7 / 38 · 2.4 / 6.6 | 9.1 / 30 · 1.4 / 5.3 | 15.5 / 43 · 2.2 / 5.5 |

    - Within 6 h of the cages appearing, the farm's response is close to linear in the drag: the 10 % control departs 0.13–0.19 as far as the cages within 500 m in most hours (0.09–0.33 in all 30), and its change of the 6 h mean current is 0.14–0.15 of theirs in every branch. So this window's differences are the farm's, not the lee's divergence; on the 31 h run the control reached the cages' level by 26 h (above). Beyond 500 m the window is not clean everywhere: the control has single hours at 0.04–0.07 (b6 at 11–12 h, b9 at 12 h, where it exceeds the cages' 0.041), the far eddies' noise.
    - The cages slow the farm by 16–28 % (0.72–0.84; the control 2–5 %, about a tenth), most in the stronger half-tides (9 and 12 h, 0.15 m/s mean at the centre). The cage centres are 0.50–1.00 of the open speeds.
    - The westward wake (246–282°) is the robust one. Along the ray through the centre (the farm's edge 112–117 m down-current) it is 13–34 % at 50–100 m in the four branches with westward samples (b15 had 4, and no wake), 15–26 % at 150 m in three of them. In the two with 22–24 westward samples (9 and 12 h) it is 7–9 % at 200 m, gone by 300 m, and a 7–9 % speed-up at 400 m (the flow closing round the farm); the two agree within 3–8 points. Its 5 / 10 / 20 % areas are 83–139 / 49–76 / 22–33 ha, 6–15× the control's over 5 % and 15–58× over 10–20 %.
    - Eastward (109–172°) the ray through the centre shows less: −9 to +11 % at 50–200 m (b12's 24 % at 150 m beside a 6 % control), with the deficit in the farm's up-current half (−100 m: 0–34 %). The area is there (55–112 ha over 5 % in four branches, 3–12× the control's; 33 ha for the control at 12 h), so the eastward wake leaves the ray; the maps (`farm_wake.csv`) would show where. The 31 h run found the eastward ray within the floor, consistent with this.
    - The 6 h mean current changes by 8–24 mm/s within 250 m (largest 20–56) and 3–7 mm/s within 1 km, against 1–3.5 for the control. Over 0.48 M2 periods that is the half-tide's mean, not a residual.
    - Across the tide: the same phase one M2 apart (6 and 18 h) gives the same picture to a factor ≈ 2 (slowdown 0.84 / 0.77, westward areas 102 / 139 ha, the mean-current change 7.8 / 15.5 mm/s), the diurnal inequality and the lee's eddies differing between them. The stronger half-tides (9 and 12 h) agree with each other more closely (slowdown 0.73 / 0.72, westward deficit 26–34 % at 50–100 m).
    - So at Kattholmen in 2D, `cs=0.1 nu=0.1`: the cages cut the farm's current by about a fifth to a quarter and leave a westward wake of 15–35 % reaching 100–200 m beyond the farm's edge, with 10 % areas of about 50–75 ha. Past ≈ 300 m the wake is within a few percent. That holds for 6 h after the cages appear. Over longer runs the comparison is limited by the divergence (the 2026-10-27 floor), not by the farm.
  - The case in 3D, 2026-11-05 (`froya_real_data levels=20 tide3d=1 site=…`, branch `feat/f1-kattholmen-3d`): the cages drag on the layers their nets reach (`Hydrostatic3D::with_cage_drag`), the wake and the residual are the depth mean's, the drag on the farm is the layers' `ρ₀ ∫ Σ_l H_l λ_l |u_l| u_l dA`, and the report adds each layer's mean speed at the cage centres with and without the cages. `nu=` and `cs=` set the 3D tide's viscosity too (the depth mean's and the shear's).
    - Open run: 12 h from 2025-06-15 00 UTC as the 2D branches' (`cs=0.1 nu=0.1`, 3 h ramp, NorKyst 3D nesting, 20 levels), restarts every 3 h in `output/kattholmen_3d/open`. The quick branch: from its 9 h restart, without and with the cages over 9–11 h (13 samples, no control), on 24 threads, `output/kattholmen_3d/quick.ps1` (the 6 h branches with a control, `branches.ps1`, take ≈ 6 h wall on 12 threads each and were stopped twice: a memory reap of the suspended runs and a lack of time).
    - Cost: 745 s per model hour on 24 threads per run (2285 steps of 3.15 s, set by advection and internal waves in the 9–29 m farm elements), 25 min per run.
    - The farm lies in much weaker water in 3D: 0.037 m/s mean at its centre against the 2D branch's 0.148 over 9–15 h. That is the 3D island lee (P3.1), not the cages.
    - The slowdown is the 2D one: cage centres 0.71–1.00 of the open run (2D b9 0.64–0.89), the farm 0.78 (2D 0.73). In depth it is nearly uniform: 0.82 inside the nets (layers 0.78–0.87, least at 5–9 m), 0.86 below them. The first 3D branches (whose samples were not on common times, so they had no wake) gave the same over 6 h: 0.72–0.88 at the cage centres, 0.76 inside, 0.86–0.91 below.
    - Drag on the farm: 10.5 kN mean, 29.9 kN largest at 9.00 h, when the cages first meet the open run's flow (2D b9 29.9 / 65.4 kN in a current 4× stronger at the centre; the nets' layers at the cage centres carry 0.06–0.08 m/s). The first 6 h branches: 10.4 and 6.6 kN mean.
    - Wake, along the current through the centre: toward 223° (10 samples, the farm's edge 149 m down-current) 11 / 25 / 11 % at 0 / 50 / 100 m, −3 to 7 % at 150–200 m, ≤ 1 % from 300 m; toward 123° (3 samples) 9 / 6 / 11 / 8 % at 0–150 m, 2 % at 200 m. Areas over 5 / 10 / 20 %: 17.4 / 9.6 / 5.1 ha toward 223°, 5.7 / 4.1 / 1.7 ha toward 123° (the frame is 6.6 ha); 2D b9 had 127 / 76 / 33 ha westward over 6 h. So in 3D, in a current a quarter as strong and over a third of the time, the wake hardly leaves the frame: the deficit is inside the farm and to 50 m beyond its edge.
    - Departure from the open run at 10.17 h: 0.044 within 500 m, 0.007 beyond (2D b9 at t0 + 1 h: 0.015 / 0.002 for the control). The far field has not diverged within 2 h, so the wake is the farm's, though without a control.
    - Residual over the 2 h (a half-tide's mean, not a residual): 0.027 m/s toward 208° at the centre without the cages, 0.023 toward 210° with them; changed by 7.3 mm/s on average within 250 m (largest 19.6 at (+40, −160) m) and 1.5 mm/s within 1 km.
    - Open: the 6 h branches with the 10 % control (the floor, and the wake beyond the frame), 3D particles from the cages (the larvae's surface layer), and a farm current near NorKyst's before any of it is a forecast (P3.1).
- [ ] Follow-ups:
  - The rear net sees the cage-mean velocity; Løland's velocity reduction behind a panel (r = 1 − 0.46 C_d) is left to the resolved flow. Compare the wake with a farm survey or published flume data before trusting the default a = 4/(πR).
  - Angle dependence (C_d(θ)) and the lift term: irrelevant for a circular cage averaged over its perimeter, not for square cages in oblique flow.
  - Net deformation in strong currents (the net lifts and its projected depth shrinks, reducing d_net) is not modelled.
  - ~~A cage-layout reader (positions, radii, net depths per site), e.g. from the Fiskeridirektoratet site register, for real farms.~~ Done 2026-10-03 (`io::farm_site`, `scripts/fiskeridir_site.sh <site nr>`).
    - Sources:
      - The register (pub-aqua API, `sites?nr=`) has the site's position, capacity and species.
      - The NYTEK installation certificate (Fiskeridirektoratet's `NYTEK_FEATURE_API_OGC` feature service: layer 8 the boundary polygon, layer 7 the mooring lines) has the frame's corners and the mooring lines to the anchors. Fiskeridirektoratet does not quality-control NYTEK's coordinates.
      - Neither has the cages. `FarmSite::cage_layout` puts one cage per frame cell of about `spacing` m (bilinear in a four-cornered frame, the bounding rectangle along the longest edge otherwise), unless the file has `cage lon lat [radius net_depth]` lines.
    - Kattholmen (14042, 7800 t, about 600 m east of the Mausund gauge, NYTEK certificate 2022-12-15 by Åkerblå): a 180 × 365 m frame, so 2 × 4 cages ≈ 91 m apart at 90 m spacing.
    - [x] The cage count and size are guessed from the frame. Check them against an aerial photo, or ask the operator, before trusting a site's numbers. A `totalelements` field exists in NYTEK's polygon layer but is empty for Kattholmen.
      - **Checked 2026-11-15 against an aerial photo: the layout holds.** Esri's World Imagery at about 1 m per pixel (Norge i bilder's WMS refuses an unregistered IP) shows 2 × 4 round cages, rings about 52 m across (the 25.5 m radius of a 160 m ring), centres 88 m apart east–west and 90 m north–south, the feed raft to the south-west where the certificate puts its mooring. The frame's cell centres that `cage_layout` uses fall within about 3 m of the cages in the photo. The net depth (20 m) cannot be seen from above.
      - **The bed under the frame is wrong by 10–35 m.** Fiskeridirektoratet's report register (`api.fiskeridir.no/envreportreg-public`, `/api/v2/report/search?siteNumber=14042`) holds the site's MOM-B survey of 2026-04-21 (report 22108): 14 stations under and beside the frame, each with its position and measured depth. They read 24–65 m (28 m under the south-east cage, 35 m under the south-west one, 55–65 m along the west side), where the 50 m topobathy gives 8.5–45 m below mean sea level even with the chart-datum offset (`notes/inputs-forcing.md`, P1.6), 10–35 m shallower at every station. The topobathy has no survey here (the nearest chart soundings are 340–460 m away), so its sea part is interpolated across the sound. The two southern cages do not stand on a 9–10 m bed under 20 m nets: the bed there is 28–35 m.
      - **What it moves:** every Kattholmen result in these notes (the 2D and 3D wakes, the farm's 0.08–0.09 m/s mean current, the drag) is on a bed half to a third as deep as the real one under the farm, and the island lee item (P3.1) compared our 22 m with NorKyst's 49 m at a point where the measured bed is nearer NorKyst's. The register holds such surveys for every Norwegian farm site (MOM-B: 10–20+ stations with depths, by `siteNumber`), a measured bed at the places this model is for (TODO P1.6). Since 2026-11-16 `[bathymetry.raster.soundings]` takes them into the bed: at Kattholmen's 14 stations the mesh's bed is then within 2.0 m RMS (27–64.5 m deep under the frame, against 8.7–45 m), `notes/inputs-forcing.md`, "Into the bed"; the results above wait on the rerun.
      - The site's other reports: a MOM-C (report 23183, PDF only) and a sediment-contaminant survey of the neighbouring site Kattholmen II (30437, report 22334, 57 pages, PDF only); no current survey.
    - [ ] Only the frame geometry: the feed raft (`mooring … raft`) and the mooring lines are read but not modelled (drag on the raft and the lines is small next to the nets).
  - [ ] Farm runs need a spun-up tide and horizontal viscosity (found with `viz/`, 2026-09-27/28). In the fjord-farm scenario the fastest water was a jet through the cages. Drag minus no-drag at the west cage centre, 50 model minutes, P2, `examples/local_time_stepping_farm.rs` setup:
    - Abrupt start, inviscid (the example as it is): the tide switched on at full amplitude from rest sends a ≈ 110–130 mm/s surge past the farm at t ≈ 5–10 min. The drag opposes it (−5.5 mm/s at 10 min), and the deficit then *stays*: −6.9 mm/s at 50 min and −6.7 at 2 h, while the tidal current there is 2–5 mm/s (the fjord is short and closed, so the tide is nearly standing). Local and global stepping agree to 0.01 mm/s, so the scheme is not at fault.
    - The persistence comes from the model, not the ocean: without horizontal viscosity nothing removes a 50–100 m eddy but bottom friction (≈ 1e-7 /s at 90 m) and weak upwind dissipation (the largest anomaly within 300 m: 9.0 → 7.3 mm/s over 2 h). With ν = 1 m²/s (`with_viscosity`, global stepping) it decays with e-folding ≈ 1000 s ≈ L²/ν: −3.5 → −1.5 → −1.1 mm/s at 10/20/30 min (largest 4.5 → 1.9 → 1.3), and the background flow is unchanged (no-drag velocities equal to 0.01 mm/s).
    - With a 1 h ramp (`HarmonicTide::with_ramp_up`) there is no surge: flood peaks at 19 mm/s at the farm and the drag takes 0.35–0.65 mm/s (3–4 %) off it. Still inviscid, that deficit then does not decay after the flow reverses (−0.67 mm/s at 2 h).
    - Done 2026-09-28: the tide ramps up over 1 h in `examples/local_time_stepping_farm.rs` (`ramp=`) and in the viewer (`--ramp`). At 15 min, local stepping still does 2.60× less RHS work, and local and global agree to 1.6e-6 m/s.
    - To do: run farm cases with viscosity (affordable under LTS since 2026-09-28: `local_time_stepping_farm nu=1`, 2.1× the inviscid LTS cost), and choose ν (constant 1–10 m²/s or Smagorinsky with a background: at these shears Smagorinsky alone gives ν ≈ (0.1·20 m)²·|S| ≈ 5e-4 m²/s, i.e. nothing; the combination is `HorizontalViscosity2D::smagorinsky(cs).with_background(nu)` since 2026-10-02, P2.5). The real-site case (Kattholmen, 2026-10-24, below) ran with ν = 1 m²/s; the sweep there (2026-10-25) chose `cs=0.1 nu=0.1`, because ν ≥ 1 sets the farm's current.

### The farm's report from finished runs (F.1, 2026-12-24)

`dgcom farm <case.toml>` (`CaseFile::farm_report`, `[farm.report]`) reports on a farm from the snapshots of finished runs, 2D or 3D, in seconds: the current at the farm's centre (mean, largest, residual, principal axis), the drag on it, and against `open` (the case run with `farm.drag_share = 0`) the wake along the current and over the area, the layers at the cages' centres, the residual's change and the runs' departure from each other, with `control`'s numbers (a tenth of the drag) beside them as the noise floor. The analysis is `analysis::farm_wake` (`FarmGrid`, `FarmRecord`, `FarmCurrent`, `FarmTide`, `FarmWake`), the force `physics::cage_drag::force_on_cages`. It replaced `froya_real_data site=` with its `farm_*` options and `examples/common/farm_site.rs`, which ran the three runs in one process and sampled them as they went.

- **The runs are any runs.** Made whenever, on the CPU or a device, resumed or not; they are compared on the frames they have in common. A branch is a run with `--resume <open run's restart>` and `restart.changes=["farm"]`, and since a resume is bit for bit the open run itself is the branch's open run: five branches cost five caged runs, not five pairs. A pen box nested in a farm-scale run is compared the same way, each box in its own parent; what else than the farm differs between two runs' cases is printed as a note. Another mesh, bed or σ-grid is refused, and so is a site file that has changed since the run.
- **Frames 10 minutes apart** follow the tide and the drag. An `[[output.region]]` around the farm gives them for a few MB, where the whole state's would be hundreds (`cases/froya/kattholmen_farm.toml` has one; `farm.report.region` reads it).
- **Checked against the old report** on the same files, a 10 km channel with six cages, in 2D (6 cages, 5.3 h) and in 3D (8 levels, 3 h): with the old plain mean of the samples every number agrees to the printed digits (the currents, the drag, both directions' deficits at 15 distances with the control's, the areas, the residual's changes and their places, each layer's speed).
- **Three definitions changed:**
  - The means are over exactly the window, the record linear between frames, where the old report took the plain mean of the samples, which counts the window's both ends in full: half a sample too much at each end, up to 0.7 % of the tide's amplitude over one M2 period of 10-minute samples.
  - The speed within the nets' depth and below it is weighted by the layers' thickness there. The old report took the plain mean of the layers whose centre was above the nets' bottom, so the thin surface layers of a stretched grid counted most: 0.854 of the open run's speed became 0.86 in the 3D channel.
  - The departure is over the open run's RMS current of the window, not of the frame, for at slack water it jumped with nothing happening (0.35 at slack between 0.08 and 0.09 before and after it in the channel). So the departures here are not those of the tables above.
- **Gates:** `tests/case_farm_test.rs`: three cages across a tidal channel. The force is ½ρC_d a V|u|u by hand to 1.7 % at a tenth of the drag, where the farm barely changes its own current; the deficit 200 m behind the farm is 10.2 % against 1.1 % for the control and 1.9 % ahead of it; the region's file gives the same record as the whole state's; a branch from the open run's restart at 1 h; the 3D layers; the refusals. The unit tests (`analysis::farm_wake`) find a known wake in both directions of a rotating tide and leave no tide in a mean over whole periods.
- **Kattholmen's three runs of today's numerics (2026-12-26)**, `cases/froya/kattholmen_farm.toml` on one CPU core each, 17 h (hours 4.58 to 17, one M2 period), on two beds that hold the farm's own depths alike: the raster kriged to the farms' depths alone at 800 m, as shipped a day before, and to the sea chart too at 250 m (`notes/inputs-forcing.md`, "The sea chart's contours"). The first bed's runs are over hours 4.08 to 16.5.

  | | farms' depths, 800 m | the chart too, 250 m |
  |---|---|---|
  | current at the centre, mean / largest (m/s): open | 0.129 / 0.326 | 0.044 / 0.085 |
  | ... a tenth of the drag | 0.126 / 0.323 | 0.067 / 0.125 |
  | ... with the cages | 0.083 / 0.246 | 0.051 / 0.144 |
  | speed at the cages' centres over the open run's: cages, control | 0.60, 0.90 | 0.89, 1.21 |
  | drag on the farm, mean / largest (kN) | 41.9 / 143 | 21.4 / 57 |
  | deficit 100–200 m down-current: cages, control (%) | 36–46, 2–6 | 18–19, −13 to 6 |
  | area over 5 % deficit, main direction: cages, control (ha) | 264, 159 | 276, 263 |
  | within 500 m of the centre, apart from the open run at 6–6.5 h: cages, control | 0.25, 0.06 | 0.95, 0.59 |

  - **The bed decides the current.** With the cages' own depths within 4 m of each other (25 to 64 m), the farm has a third of the current on the second bed, and the box does not: the mean speed over the water 1–2 km off is 0.15 m/s on both, with the same pattern (r = 0.82), and within 500 m of the farm the two patterns share little (r = 0.36, 17 points). The farm lies in the lee between streams, so what the bed does to their edges is all of its current.
  - **On the second bed one tide does not show a wake.** A tenth of the drag parts from the open run nearly as far as all of it from 6 h on, and slower water behind the farm covers as much. What is left above the control is the cages' own water (0.89 against 1.21 of the open speed) and the 100–200 m behind them.
  - **So neither run's current or drag is Kattholmen's** until one is measured there (P3.1), and a wake in a current this weak needs several tides or several controls (Parked, F.1).

### The farm's structure: the nets' shape and the moorings (F.1, 2026-12-03)

Asked 2026-12-03: "the point is to create real simulations that can be used in production", so the nets' deformation goes on the list (it was parked as "net deformation in strong currents"), and the farm needs its moorings, which Fiskeridirektoratet has for every site.

**The nets' shape.** The run's drag kept each net's still shape until 2026-12-26 ("The nets' drag in a current" below).
- **Measured on Kattholmen:** the nets were hung in the run's own currents (`scripts/blender/net_motion.py`; method, check and figures in `notes/viz.md`, "The nets in the run's currents"). That model is a cable net under Løland's panels, with a 60 kg/m sinker tube and a 300 kg weight, which are typical figures.
  - Pens 1 and 3 keep 0.65 and 0.69 of their volume on the ebb's peak (0.64 and 0.58 m/s mean over the net).
  - There they take 0.68 and 0.70 of the still shape's drag (135 kN against 198, 126 against 181).
  - The farm's impulse over the 12.5 h is 0.82 of the still shape's.
- **Corrected 2026-12-26:** this still shape has the cone and the sinker tube, which the run's drag left out (854–875 m² of drag area against 1,244). Against what the run took, pens 1 and 3 are at about 0.97 and 0.99 at the ebb's peak and the farm's impulse over the window at about 1.17: the run dragged about right at the peak and too little the rest of the time. The first reading here, that it slowed the shore branch with drag the nets do not take, was wrong.
- The pen figures (inflow, flushing in `NetExchange`) count a volume that is not there on the ebb.
- **Uniform current, one pen:** volume kept 0.98, 0.95, 0.89, 0.80, 0.70 and 0.52 at 0.1–0.5 and 0.7 m/s.
- **Caveat:** the currents were made with the still shape's drag, so a coupled run would push more water through the western pens and deform them a little more.

**The moorings in NYTEK.** Fiskeridirektoratet's NYTEK feature service carries the installation certificates' geometry (`scripts/fiskeridir_site.sh`). Its layers are 7 (lines) and 8 (areas); layer 6, the anchor points, is empty for Kattholmen. Surveyed 2026-12-03:
- 1,090 sites have lines.
- **637 sites, current format:** every line, a median of 33 per site (p10 17, p90 46, at most 63). Each line has its top (where it leaves the frame or raft), its bottom end, the bottom's depth (0–1,243 m, median 47), what it ends in (`ANCHOR` 13,119 lines, `BOLT` 7,673), its id in the certificate, the unit it holds (`PRODUCTION_UNIT`, `RAFT`) and the unit's system (`FRAME_MOORING` 80 %, `CATENARY` 12 %, `OTHER`, `TAUT_MOORING`, `SINGLE_POINT_MOORING`, `DYNAMIC_POSITIONING`).
- **453 sites, older format:** only the main lines' two ends, each listed twice. Kattholmen's 2022 certificate is one: 4 farm lines and 1 raft line.
- **Certificates:** one per site, all `ISSUED`.
- **Areas:** an older certificate has one area, the frame. A current one has an area per unit.
  - 626 sites have one production unit and 8 have two (Grøttingsøy, 12435).
  - 285 rafts have their own area, and NYTEK may list a raft's area first. The script took the first area, so for such a site its `boundary` was the raft's 50 m pad. Fixed 2026-12-03 (below).
- **Near Kattholmen:** 32 of the 57 sites with lines in the Frøya box have every line. The nearest is Grøttingsøy (12435, 5 km west, certificate 2026-11-16): 40 farm lines on a frame of 609 × 202 m, 6 × 2 cells of 101 m by where the lines leave it (read as 7 × 2 of about 90 m until 2026-12-26), and 8 raft lines. Two sites 2 km west of Kattholmen have 10 each (25315, 26835).

**Read since 2026-12-03:**
- `io::Mooring` carries `depth`, `end` (`MooringEnd::{Anchor, Bolt}`), `id` and `system` (`MooringSystem`), as `key=value` after the kind in the site file's `mooring` line.
- `fiskeridir_site.sh` writes them. It takes the production unit nearest the register position as the frame, and keeps the lines of that frame and of its raft (a raft's line goes with the frame nearest the raft's area).
- `scripts/blender/site_terrain.py` passes them into `site.json`.

**The plan (TODO F.1, the two lines):**
1. **The net in the run.** Done 2026-12-26 with a closed form instead of a cable net per cage (next section).
2. **The moorings.** Done 2026-12-26 for current ("The farm on its moorings" below), offline in `dgcom farm`. Waves on the structure would come from the spectral wave model (parked).

### The nets' drag in a current (F.1, done 2026-12-26)

The run's cage drag (`source/swe_2d/cage.rs`, 2D, 3D and GPU) now has the net's cone and lets the current lift the net. The question was whether a drag factor by speed is enough, for a cable net solved in every cage is far dearer. It is.

**What the cable net says** (`scripts/blender/net_motion.py`'s relaxed net in a uniform current; R 25.5 m, wall 20 m, cone 12 m, solidity 0.25, tube 60 kg/m and 300 kg under the cone). Drag over ½ρU², in m²:

| current (m/s) | still | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 1.0 |
|---|---|---|---|---|---|---|---|---|---|---|
| wall | 854 | 846 | 831 | 796 | 734 | 657 | 582 | 518 | 465 | 383 |
| cone | 357 | 357 | 328 | 303 | 281 | 267 | 254 | 241 | 227 | 205 |
| tube | 32 | 33 | 33 | 33 | 33 | 32 | 32 | 32 | 31 | 31 |
| all | 1,244 | 1,235 | 1,192 | 1,131 | 1,048 | 957 | 868 | 790 | 723 | 620 |
| volume kept | 1 | 0.98 | 0.95 | 0.89 | 0.80 | 0.70 | 0.60 | 0.52 | 0.46 | 0.35 |
| the run until now, over the net's | | 0.69 | 0.71 | 0.75 | 0.81 | 0.88 | 0.98 | 1.07 | 1.17 | 1.37 |
| the run now, over the net's | | 0.98 | 1.00 | 1.01 | 1.01 | 1.00 | 1.01 | 1.02 | 1.03 | 1.05 |

- **The drag per metre of depth does not change.** It is 86 m² per 2 m at every speed, down to where the net hangs: what changes is how deep it reaches (33 m still, 16 m at 0.7 m/s, 12 m at 1.0). Løland's force per area falls with the cosine of the net's tilt just as the area per metre of depth grows with it.
- **The formula.** A panel hinged at the collar with the sinker at its foot: `cos θ = √(2/(1 + √(1 + Λ²)))`, `Λ = 1.5 F₀/W`, `F₀` the still net's drag with its cone and `W` what holds it down (the derivation is in `cage.rs`). At high speed the drag grows with U and not U². The 1.5 is the one fitted number (a stiff panel would have 1): from eleven builds of the cable net (sinkers of 20, 40, 60 and 100 kg/m; solidity 0.15 and 0.4; walls of 10 and 35 m; cones of 2 and 20 m; a 90 m pen), where the formula is within 3.9 % RMS and 10 % at most to 1 m/s, the mean 0.8 % low.
- **In other currents** (the formula column by column, as the solver takes it, over the cable net's drag, at 0.1–0.6 and at 1.0 m/s; the shear is linear, over the still net's 26 m):

  | current | 0.1–0.6 m/s | 1.0 m/s |
  |---|---|---|
  | uniform | 0.99–1.01 | 1.05 |
  | turning by 60° with depth | 1.00–1.02 | 1.05 |
  | a fifth slower behind the front | 0.99–1.03 | 1.08 |
  | from 1.4 of the mean at the surface to 0.6 | 1.05–1.07 | 1.15 |
  | the same, a fifth slower behind the front | 1.06–1.08 | 1.18 |
  | from 1.8 of the mean to 0.2 | 1.10–1.11 | 1.20 |
  | from 0.6 of the mean at the surface to 1.4 | 0.91–0.99 | 0.85 |

  The 5–7 % at low speed with shear is the cone, a funnel in the net and a wall half as deep in the formula.
- **What it rests on.** The cable net has Løland's drag and no measured force to compare with: SINTEF's papers on full-scale nets were not to be had from here. Of the volume kept, the abstract of Gansel et al. (2018, [Aquacult. Eng.](https://doi.org/10.1016/j.aquaeng.2018.02.001)) gives 0.86 at 0.2 m/s and 0.33 at 1.0 for a towed 12 m × 6 m cage of its own weighting. A builder's or an operator's figure for the weight matters most: 20 kg/m for 100 changes the drag at 0.5 m/s by 30 %.
- **In a case:** `[farm] cone_depth_m` (default 12) and `sinker_kg_per_m` (default 60, with the weight under the cone in it; `inf` for a net that keeps its shape). Both are typical figures, not Kattholmen's. `dgcom farm` prints how much of its still depth each net reaches, on average and at the least, and `farm_cages.csv` has it. The volume kept is that share or up to 0.09 less.
- **What changes in runs:** every run with cages. Below 0.2 m/s their drag is 40 % larger than before, at 0.6 m/s as before, at 1 m/s a quarter smaller. The report refuses a run with cages made before (its farm lacks the two keys); a run without them stays good as `farm.report.open`.
- **Gates:** `cage.rs` (the formula against the table within 6 %, the moments, the cone), `tests/cage_drag_test.rs` (the ring and the footprint take the same total, still and lifted), `simulation_3d.rs` (2D's rate is 3D's column by column), `cage_drag.rs` (the layers under a lifted net are free), `tests/case_farm_test.rs`, and on the device `forcing3d`, `vertical3d` (with a mutant whose nets keep their shape) and `step3d`.

### The farm on its moorings (F.1, done 2026-12-26)

`[farm.moorings]` in a case makes `dgcom farm` hold the farm on its anchor lines in the finished run's current: for every frame, the tension of each line, of the frame's ropes and of the bridles, and how far each cage gives. `analysis::FarmMoorings` builds the network, `analysis::CableNet` finds its equilibrium.

**Offline and one way.** The farm gives by metres in the tides of the sites here, less than the model's elements at a farm (20 m), so the current does not feel it, and a run need not be made again to try another rope.

**The network** (typical practice for a frame-moored farm):
- a plate at each knot of the frame, 8 m down, under a buoy of 15 kN, moved to where the certificate's lines leave it (within 0.3 of a cell); a line that leaves the frame between two knots has a plate of its own on the rope there, with bridles to that cell's cage;
- frame ropes between the plates;
- each cage's collar on bridles from its cell's four plates, two from each; the collar is a rigid ring that moves and does not turn;
- the anchor lines from the certificate's tops to its bottoms at its depths: 27.5 m of chain at the bottom, rope above, on the run's own bed (shifted to the certificate's depth at the anchor, and never above the straight line to the frame);
- on each collar the net's drag, from the run's own current and the lifted nets (`FarmRecord::cage_force`).

**What the certificate does not say** is the case's: strengths, stiffnesses, weights, and the pretension (20 kN at the top in still water). Each line is made as long as gives it its tension between the certificate's two points. The tensions of the lines, the frame's ropes and the bridles are found together: every plate and cage in balance where the certificate has it, each line between half and twice the pretension and as near to it as that allows (bounded least squares, `still_tensions`). The same pretension in every line would pull a farm with uneven lines off its place, with some of them slack.

**The solver.** The network's potential energy is convex (tension-only elements, linear floats, a stiff bed), so its equilibrium is one, whatever the start. Newton's method with each line's inner points eliminated (a block tridiagonal solve per line) onto the joints. Grøttingsøy: 40 lines, 33 joints, about 0.2 ms a step and 20–100 steps a frame. Two things the sites below asked for:
- the line search goes on past Newton's whole step where the net is softer than the 5 N/m that holds its points: a long rope swung round crept there by 0.3 % a step and gave up after 500;
- an element takes its stiffness up over a stretch of 10⁻⁵ about none. With a jump there Newton stepped back and forth over it at a line all but slack, 6 N out of balance for good. A taut line pulls as before.

**Checks.**
- A hanging line against Irvine's elastic catenary, at second order in the element's length; a chain partly on the bed against Jonkman's (2007).
- One moored cage (4 plates, 8 anchor lines, 4 frame ropes, 8 bridles) against MoorPy at three loads (`scripts/moorpy_farm.py`): every tension within 8 N + 0.02 %, the collar within 1 mm.
- A farm of 6 cages in currents from four directions: the anchors' pull is the water's within 5 N of 195 kN, and the farm comes back.
- `tests/case_farm_test.rs`: three cages in a tidal channel through `dgcom farm`; the lines' difference up- and down-current is the run's drag, the farm gives more the harder it is pulled.

**How much the guesses matter** (Grøttingsøy, a uniform current with every net in it, eight directions; most loaded line and farthest cage):

| | 0.2 m/s: kN | m | 0.4 m/s: kN | m |
|---|---|---|---|---|
| default | 55 | 4.1 | 221 | 21 |
| pretension 5 kN | 59 | 7.1 | 247 | 25 |
| pretension 40 kN | 73 | 2.9 | 199 | 16 |
| every rope half as stiff | 54 | 6.6 | 214 | 37 |
| every rope twice as stiff | 57 | 2.6 | 222 | 12 |
| no chain | 53 | 4.2 | 205 | 22 |
| chain twice as heavy | 55 | 4.1 | 223 | 21 |
| frame 5 m deep | 52 | 3.2 | 221 | 20 |
| frame 12 m deep | 60 | 5.6 | 214 | 24 |
| one bridle a corner | 55 | 4.8 | 209 | 24 |

The buoys' lift (7.5 to 30 kN) changes nothing. So in a strong current the tensions follow from the drag and the certificate's geometry, within about 12 %; how far the farm gives follows from the ropes' stiffness, and in a weak current the tension from the pretension. The drag itself (the nets' solidity and weights, no shielding in this table) matters more.

**The first real current** (2026-12-26): Grøttingsøy (12435, 12 cages, 40 farm lines) in the 5 km patch of the scored Frøya day around it, 12 June 2026, 2D on the CPU with the farm soundings, 11 minutes for 24 h beside other work. `cases/froya/scored_2026-06-12.toml` with `mesh.patch.center={lat=63.8795,lon=8.5425}`, `mesh.patch.radius_km=5`, `boundary.0.nesting.atlas_coverage_m=30000`, `bathymetry.raster.soundings`, viscosity 0.1 and Smagorinsky 0.1, frames every 10 minutes, `farm.site` from `scripts/fiskeridir_site.sh 12435`. The mesh is the coastline mesh's, 256–427 m elements at the farm, so this shows the tool at work and is no figure for the site.
- Over the last M2 period (11.6–24 h): 0.11 m/s mean at the farm's centre, 0.21 at most; 117 kN mean on the farm, 314 at most.
- The lines have 15–22 kN in still water. The most loaded, 7b toward the north-east, takes 44 kN at the peak (0.09 of the assumed 500 kN) and 27 on average, the next four 36–39 kN, toward the south-east.
- The frame's ropes have up to 51 kN in still water, for each end's lines pull along the frame, and up to 94 kN in the current (0.13 of their strength); the bridles up to 32 kN.
- A cage moves by at most 6.7 m, the farm by 3.5 m on average then.
- The report reads the run and solves its 145 frames in a second.

**Any site?** (2026-12-26, a scratch tool over all of NYTEK, 55 kN on every cage from eight directions, 90 m cells.) Of 647 sites with farm lines in the current format, 111 have an area without four corners, 8 have two farms, 54 another mooring than a frame and 50 fewer lines than they count: `dgcom farm` refuses those. Of the other 423, 386 (91 %) hold in every direction:
- in still water a farm's least pulled line has 12 kN in the median and its most pulled one 22 (one farm in ten: under 6, over 26), and 98 of 100 farms lie within 1 m of the certificate's place;
- under the load the most loaded line takes 123 kN in the median, over 177 at one farm in ten and 384 at the most; the cage that moves farthest moves 19 m in the median;
- 28 have a line under 5 kN in still water, 12 of them an all but slack one (under 1), where a plate has nothing to pull against.

The other 37 are refused, naming why: a line that leaves something beside the frame (14), a side of the frame without a line (9), a cell smaller than the 160 m ring (6), nothing against a pull one way (5), a line shorter than the 27.5 m of chain (2), lines that turn the farm (1). Most look like an area drawn round more than the frame, or lines filed under another unit: the site's own drawing settles them.

`scripts/fiskeridir_site.sh` puts three slips of the certificates right, with a comment in the file: tops and bottoms swapped (54 sites; Kattholmen's raft line is one), the feed barge's lines filed under the farm (68 sites: they leave something over 30 m beside the frame) and fewer lines than counted (`missing_lines N`, 50 sites).

**A site survey's currents** (2026-12-26). `farm.moorings.design_currents = [{ toward_deg = 45.0, speed_m_s = 0.85 }, …]` holds the farm in each of them besides the run's: one current over the whole farm and all depths, on the case's own bed, no cage in another's lee, still water. The force on a cage is the run's own (`force_on_cages`), so the nets' lift is in it. `dgcom farm` prints a line per current and writes `farm_mooring_design.csv`. These are the 10- and 50-year currents a certificate is made for (NS 9415), without the waves that go with them there. The run's own pattern scaled up was the other way: it would keep the lee between the cages, but its pattern belongs to the tide's directions, not to the survey's.

Grøttingsøy at 0.5 m/s from four sides (a round figure, not its survey's): 1465 kN on the 12 cages (no lee), against 314 at the peak of the run's day.

| toward | most loaded line, kN (of its breaking load) | frame ropes, kN | bridles, kN | a cage moves, m |
|---|---|---|---|---|
| 45° | 18b, 158 (0.32) | 124 | 124 | 11 |
| 135° | 3b, 209 (0.42) | 321 | 148 | 24 |
| 225° | 4, 206 (0.41) | 124 | 104 | 13 |
| 315° | 13a, 222 (0.44) | 304 | 116 | 27 |

Along the frame (135° and 315°) the force reaches the end lines through the frame's own ropes, so these take 2.5 times as much as across it.

**An older certificate will not do.** It has the main lines alone (Kattholmen's four): held by those the farm would drift 160 m in 0.2 m/s. `dgcom farm` refuses lines without a depth; a site's own drawing, written into the site file with `depth=`, does.

**Not in it:**
- waves, which set the largest load at an exposed site; it is no mooring analysis;
- the raft and its lines, and the drag on the ropes (1–2 % of the nets');
- a collar's turning and bending; friction on the bed (the anchors take all of a line's pull).

### The frame's cells (F.1, 2026-12-26)

The number of cells was the frame's length over 90 m, rounded. The anchor lines leave the frame at the corners of its cells, so a certificate that has them all shows the cells. `FarmSite::frame_cells` now takes, for each side, the division into cells of 0.6 to 1.6 × `cage_spacing_m` with every line's top within 0.15 of a cell of a corner, the one nearest `cage_spacing_m` if several fit; without inner tops, or if none fits, it is as before.

All of NYTEK (1,387 areas, 28,133 lines, 2026-12-26), the 527 sites with a single frame of four corners:
- 219 get another count than by 90 m. Of the 459 with inner tops the cells are square within a quarter at 381 by the lines, at 334 by 90 m.
- A cell's side is 65, 80, 90, 100 and 110 m at the 5th, 25th, 50th, 75th and 95th percentile.
- 179 sides fit no count (lines from the middle of a cell, or uneven cells) and keep the 90 m guess.
- Below 0.6 of the spacing a count fits by chance: a frame of 7 cells with a line also from the middle of a cell became 12.

Kattholmen's certificate has the corners' lines only, and keeps its 2 × 4 cells (checked against the aerial photo).

## Pen scale: the water in and around one pen (F.5)

Asked for 2026-11-30: the flow in 3D in a pen at a real site, the fish's immediate environment, to carry dissolved oxygen and the like later. Built 2026-11-30 (PR #309, branch `claude/salmon-pen-flow-viz-s6k3jt`): `cases/froya/kattholmen_pen_3d.toml`, `dgcom::analysis::NetExchange` with `examples/pen_exchange.rs`, and the viewer's pen panel (`viz/src/pen.rs`, E; `notes/viz.md`). The device runs the case only without the 2D module's viscosity (`--set physics.viscosity_m2_s=0`; `notes/gpu.md`, Parked). The first version's browser page (`viz/pen/index.html`, three.js, fed by `examples/pen_fields.rs`) is gone: the Bevy viewer is the one viewer (asked 2026-11-30).

- **The site.** Kattholmen (14042, Mausund): the NYTEK frame's 2 × 4 cells of 90 m, a 160 m ring pen in each (R 25.5 m, nets 20 m, solidity 0.25); the north-west pen resolved (8.67803 E, 63.87221 N). Kattholmen island lies 100 m west of the frame.
- **The bed.** Kartverket's 50 m topobathy, `sea_datum_m = 1.434`, kriged to the 34 MOM-B stations of the three farms within the box's raster (`farm_survey_depths.py … 5014`; Kattholmen's 14 from report 22108, 2026-04-21: 24–65 m, the raster 11–46 m): the stations' residual +9.2 m (quartiles −5.4, +20.9) → +0.3 m (−0.9, +1.8); the pen's centre 63.7 m deep. The 3D smoothing (`slopes_3d` defaults, Mausund's) changed 511 nodes by up to 11 m (148 elements over r_x0 0.15).
- **The forcing: a NorKyst cell's series (`[boundary.series]`, new).** The 1.2 km box lies inside one NorKyst-800 cell, so nesting in NorKyst's fields gives a uniform state anyway; the case takes the nearest wet cell's (Y 645, X 1175; 0.26 km NW of the frame's centre, h 48.9 m) hourly ζ less its mean and depth-mean current (`scripts/norkyst_point_series.py`, v3 best estimate, z-levels to the cell's depth). 2025-08-22..26: 0.219 m/s mean, 0.489 at most, nearly rectilinear along 147° (σ 0.24 along, 0.03 across), ζ ±1.1 m. T 13.3–13.5 °C, S 33.55–33.59 over 0–25 m (the profile's points; held below 25 m, NorKyst's last level in the cell). The pen's current at the farm is NorKyst's at 800 m, not a measured one: P3.1 (the island lee's M2 0.56–0.61 of NorKyst under 50 m, `notes/validation.md`) says the farm-scale model makes less of it; a measured record (ADCP depth means) drives the same boundary.
- **The net (`[farm] net_band_m`, new).** At 4.5 m quads the footprint form slows all of the pen's water alike; the drag belongs on the net. The band (3 m, `a = 1/δ`) carries Løland's coefficient at each node's angle to the net, `λ = ½aφ(0.04|u| + c|u·n̂|)` with n̂ the radial direction at the node (`CageNode::normal`, `NetCage::with_normal_drag`; `c = 0.375` at S_n 0.25: `0.04a` 0.0133 and `ca` 0.125 1/m): the panels the flow crosses drag with the normal coefficient, the sides with the tangential 0.04, and a uniform current meets the angle-resolved total `½U²Rd(2π·0.04 + 4c)`, 1.055× the footprint form's (gate `a_net_band_drags_with_lolands_total_over_the_ring`: the band's area exact on 4–20 m P1–P3 meshes; the node sum of |cos θ| within 2e-6 of the integral at pen scale, 2e-3 on 10 m P2, 4 % with a 30 m band on 20 m P1). The branch's first version (58c561b) took the ring's mean `C̄ = 0.04 + 2c/π` (0.279) at every node: the front and rear panels at 0.67× the normal coefficient, the sides at 7× the tangential. The angle is a scalar rate still (the drag along u, Løland's lift left out), so the mode split's implicit drag is unchanged; footprints keep their bits (their normal part is zero, added after the speed term), the GPU's `layer_rates` takes the normals (`vertical3d` bit for bit with a band in the fixture, its mutant "the net band's drag across its net left out" caught).
- **The mesh and the cost.** `gmsh_coastline_mesh.py … pen=` (new: a second, finer refinement inside the farm's): 3712 quads, 4.5 m at the pen (P2 nodes 2.2 m apart), 10 m over the farm, 25 m at the coast, 50 m far; 16 σ-levels (hc 5 m), 1.10 → 0.53 M points. On 4 cores: the first mesh (1.6 km box, 3.5/9 m, 7642 quads) took 48 min per model hour; local 3D steps (3 levels) and 4 barotropic levels cut it 18 % only, for the barotropic substeps dominate (516k element updates per model second: 2–4 m quads in 60 m water, `c = 25 m/s`); the lean mesh 241 s per 0.25 h on 4 cores (16 min per model hour alone, 20–21 with other work beside it), so 13.5 h is ≈ 4 h on 4 cores; stopped at 2.5 h for the GPU. The barotropic pass: 252k element updates per model second, 2.15× the 117k of every element at its own step; the 3D stages' element steps 4.5 s at the pen to a 19.7 s median.
- **The exchange (`analysis::NetExchange`).** Per frame, on the net's cylinder (128 panels around, 1 m down): the inflow `Q_in = ∫ max(0, −u·n) dA`, the flushing time `πR²d/Q_in`, the mean speed inside the net and in the ring 1.5–2.5 R (a 2 m grid, every metre down to the net's depth), and both as profiles to 1.5 d. Gates: a uniform current's inflow is `U·2R·d` (to 1e-3, the panels' midpoint rule), a sheared one is linear between the layer centres, the bed cuts the net and the profiles. `examples/pen_exchange.rs` prints it per frame and sums a window (`from_h`, `to_h`); with `open=` (the case with `farm.drag_share = 0`) the same water without the farm, so the pen's own reduction: the parked line "the open water against the pen" done, as a run beside it from the start rather than from a restart. The first version's `pen_fields` (a 3 m/1.5 m box grid) gave the same inflow and flushing time at 2 h on its run (162 m³/s, 4.2 min).

- **First 2.3 h (the 4-core run, the rising flood to its peak at 08:00 UTC, NorKyst's 0.26 m/s).** At the pen's centre the depth-mean current reached 0.13 m/s heading SE at 2 h (half of NorKyst's cell: the island and the farm's other pens). Through the net, `pen_fields`: inflow 5 → 162 m³/s from 0.17 to 1.83 h, the flushing time 150 → 4.2 min; |u| at most 0.66 m/s in the box; the water inside the net at 0.88–0.95 of the ring around it while the flow builds (0.149 against 0.164 m/s at 1.67 h), slower inside from the surface to the net's bottom and alike below it (the viewer's profile); at 2.33 h, as the flow turns, inside 0.180 against 0.157 around, where the ring takes in the neighbouring pens' wake. The 2.5 h frame was the last before the run was stopped (inflow 111 m³/s) and is not judged.

- **The whole tide on the RTX 3090 (2026-11-30, `output/pen/` on the laptop and the server; not tracked).** Four runs of the case: with the cages (the first, isotropic band and the angle-resolved one) and without them (`farm.drag_share = 0`), on the device at ν = 0 (≈ 5 min per model hour each with three on the card, against ≈ 20 min on 12 of the laptop's threads), and the case as written (ν 0.05, angle-resolved) and its open run on the laptop's CPU (12 threads each). `pen_exchange` over the windows all of them cover:
  - **The flood and high water (1–6.5 h).** Inflow 90 m³/s on average (35–160), the flushing time 8.1 min at the median (4.4 at the fastest, 15–23 min at slack); the water inside the net at 0.88 of the ring around and 0.93 of the same water without the farm.
  - **The angle (isotropic → angle-resolved band, ν = 0).** 1–6.5 h: inflow 87.2 → 90.5 m³/s, the median flushing time 9.1 → 8.1 min, inside over the same water without the farm 0.92 → 0.93; 6.5–9 h: 0.66 → 0.64, inside over around 0.75 → 0.69. A few per cent in the means: the panels the flow crosses drag more, the sides less, and the pen's total is the same.
  - **ν (0.05 on the CPU against 0 on the GPU, angle-resolved, 1–6 h).** Inflow 90.2 against 91.7 m³/s, inside 0.092 against 0.093 m/s, the median flushing 7.4 against 7.9 min (the backends' numerics differ too). The reduction against the open run, a ratio of small speeds, 0.85 against 0.92.
  - **The ebb's jet is the box's.** From 7 h (the ebb, NorKyst's 0.37–0.49 m/s towards 300°) a jet of 1.0–1.8 m/s runs along Kattholmen island's east shore from the south boundary past the pen's west side (the pen's ring at 0.38–0.46 m/s, inside 0.26–0.34), its head 0.2–0.3 m over the shallow south-west corner of the box, the level across the box spreading to 0.34 m at 9 h; with and without the cages, at ν 0 and 0.05 alike (1.18 and 1.15 m/s at 7.5 h). The series pushes NorKyst's current in through the faces just upstream of the island, 300–600 m from it, where the sea would part around the island well upstream: that water can only squeeze between the island and the farm. A 3.6 km box (`kattholmen_pen_3600.msh`, 7432 quads, the farm and pen refined alike) is worse: by 2.5 h its level spans 1.1 m and the sounds between the outer islands carry 3.6 m/s (stopped). A uniform series suits a box without islands near its faces; here the ebb half (≈ 7–13 h) is not to be judged, and the box needs a parent that resolves the islands (`TODO.md` F.5, first; below, "A realistic current through the pens"). *(2026-12-02: on the lidar's coast the parent itself carries an ebb branch of up to 1 m/s along this shore past the pen, "The headland in the finer model" below. The series' jet was in the right place, if faster: 1.77 m/s at most along the shore, against 1.0–1.3 in the box nested in that parent.)*
  - The video `output/pen/video/kattholmen_pen_flood.mp4` (07:00–13:00 UTC, the angle-resolved run at ν = 0, the pen panel at the bottom right): `scripts/pen_video.sh`.

- **Tracers leave their range in the bed layer on the island's flank.** From 0.8 h, the bottom σ-layer of 55–58 m columns on Kattholmen island's steep north flank (≈ (−190, 150) m, 130 m west of the pen) undershoots T (13.216 °C at 1.5 h against the start's 13.30 minimum, 276 of 534k points below 13.29) and overshoots S (33.610 against 33.590); by 2.5 h the run's range is T 13.20–13.50 °C and S 33.54–33.61 against the start's 13.30–13.47 and 33.55–33.59, both ways. Not in the pen. It looks like P1.3's bed layer over steep slopes (the straddle; `notes/geometry-mesh.md`); an oxygen tracer will need the same monotonicity, so check it there first. Still after main's P1.3 work of 2026-11-30 (#310, #311): T 13.19–13.49 °C by 2 h in the open run as in the caged one, so not the cages.

### A realistic current through the pens (F.5 in `TODO.md`, first since 2026-11-30)

The user put it first on 2026-11-30, on "The ebb's jet is the box's" (above): until the pen box takes a current that has parted around the islands, nothing at pen scale is to be trusted on the ebb, and the flood's figures carry the same doubt in milder form. The choices, as seen that day:

- **What does not fix it.** A wider box under the same uniform series (3.6 km: worse, the outer sounds take 3.6 m/s and the level spans 1.1 m by 2.5 h); nesting in NorKyst's fields (800 m cells do not resolve Kattholmen island, ≈ 300 m across, so its current runs through the island as the series does); a wider or slower relaxation band (it pulls the flow toward the same uniform state); the level alone at the faces with the current left to the box (NorKyst's level difference across 1.2 km is a few mm and not accurate enough to drive the flow).
- **Route 1, with what exists: the pen box as a patch of a whole run.** Mesh the Mausund box (`kattholmen_farm.toml`'s bbox 8.45,63.78,8.90,63.95, nested in NorKyst with the tide corrected at Mausund) with the farm's and the pen's refinement and Kattholmen island kept (`min_island`: a first try at the Mausund bbox with `farm=`/`pen=` gave 3,265 quads, 32 m at the shortest, the small islands dropped; the settings that keep them and the refinement are part of the task). Run it in 3D once over the window (the pen's few hundred 4.5 m quads on their own local steps; on the GPU at ν = 0 until the 2D viscosity's device form), then the pen box is its `[mesh.patch]` (`whole_run=`, `docs/patches.md`), bit for bit with the whole run inside the cut, and every pen experiment after it (oxygen, the net's shape, the drag) costs a patch.
- **Route 2, the general one: nesting in a run on another mesh.** `RunParent` (`ParentSeries2D`, the band's `ParentColumns3D`) reads a whole run's snapshot at the child's own node indices, so a patch only. With the parent's probes (`Probe2D` on its mesh: element and weights) in place of node indices, any child mesh nests in any dgcom run, as ROMS nests offline: one farm-scale run (the existing 2D Kattholmen case for the depth mean, a 3D one for the columns) drives every pen box on its own mesh and refinement.
- **Judged** by the ebb's jet gone (the level across the box within a few cm, the current at the box's faces as the parent's), the pen box against its parent where they overlap, and the pen's current against NorKyst's and against a measured record when P3.1 finds one (an ADCP at Kattholmen or a site like it). The parent's own currents carry P3.1's open question: in the island lee the farm-scale model makes 0.56–0.61 of NorKyst's M2 current, and nothing measured says which is right.

### The pen box nested in a farm-scale run: route 2 (2026-11-30, branch `claude/pen-box-nested-in-a-run`)

Route 2 of the section above, built 2026-11-30 and run to 2026-12-01. How to use it: `docs/nesting-in-a-run.md`. Outputs (not tracked): `output/nest/` (logs, scripts, the "before" gates and timing in `output/nest/before/`).

**Outcome (2026-12-01).** The pen box nested in the Mausund box's 3D run follows its parent over the tide: on the ebb the level's spread across the box is 9.6 cm for the parent's 9.0 (one NorKyst cell's series at every face: 26.4 for 6.8), the island's east shore is still as in the parent (0.09 m/s at the shore point; the series 1.25) and the largest speed along it the parent's (0.93 for 0.94 m/s; the series 1.77). The pen's inflow is 131 m³/s on the flood and 94–105 on the ebb, where the series gave 90 and 251. It took the parent's raster as the box's bed: on its own 50 m file the box kept a shore current of 0.9–1.3 m/s. `cases/froya/kattholmen_pen_3d.toml` is the nested box since then (the series-driven form is in git before 2026-12-01 and in `[boundary.series]`, which stays). Not checked by anything measured: the parents' current at the farm (P3.1).

- **What was built.**
  - `boundary::RunParent` is one type for a run nested in a dgcom run: on a cut-out of the run's own mesh (`mesh.patch.whole_run`) it reads the run's nodes, as before; on another mesh (`[boundary.run]`, new) it maps each node through longitude and latitude (each run's projection; the snapshot carries its own, `SnapshotHeader::projection`), evaluates the run's DG polynomial there, maps the frames' times through UTC (each run's clock), and takes a 3D run's u, v, T and S at the child's own layer depths. It is a `ParentSeries2D` (a series per sampled node), so the open faces and the 2D band have their device form with no new kernel; the 3D band's columns are evaluated on the host.
  - `boundary.run.start = "run"` starts the child from the parent's state (`RunParent::whole`: every node at the start time; in 3D the columns, their depth mean moved to the 2D ū, v̄).
  - `[[output.region]]` writes the elements in a box to a snapshot file of their own at an interval of their own (`io::RegionSnapshotWriter`); a child nests in it as in the whole run's file.
  - `scripts/gmsh_coastline_mesh.py keep=lon,lat` keeps the coast as it is around a point (land narrower than `min_land`, islands smaller than `min_island`, at `keep_size`), for the parent's mesh.
  - `examples/nest_check.rs`: a box against its parent, frame by frame.
- **Verified: the velocities need no rotation.** Both meshes are on a `LocalProjection`, `x = (λ − λ₀)·m_λ`, `y = (φ − φ₀)·m_φ` with constant factors: x is east and y north at every point, and `east_axis` returns `(1, −0)` exactly for either, so the turn between the two meshes' axes is the identity (the code skips it then). The x-scales differ by `cos 63.871° / cos 63.865°` − 1 = −2.1e-4 between the pen's projection and the Mausund box's; the east and north components are carried over as they are (0.1 mm/s of 0.5 m/s).
- **Decided, where the two runs do not overlap** (`docs/nesting-in-a-run.md` has the table; gate `a_node_outside_its_parents_water_takes_the_nearest_water`):
  - a child node outside the parent's mesh takes the nearest point of it (`PointLocator2D::nearest`); beyond `max_gap_km` (default 1) the case is refused;
  - in a parent element with a dry node (under 5 cm in that frame) the child node takes that element's nearest wet node, not the polynomial (which runs from the water's level to the bed's); in a dry element the level of the nearest sampled node with water, at rest, and no columns;
  - water below the parent's bed and a child column deeper than the parent's take the parent's bottom layer, held (the parent's bed is the child's raster here, so no `DeepReference` as for NorKyst's 800 m bed); the depth mean is the 2D module's, the band takes the shear and the tracers.
- **The same-mesh path keeps its bits.** `tests/case_patch_test.rs` prints a hash of every nested patch's station records: `a6a65f48ebc67fc4` (2D), `9a42d0e7a3e2891e` (seeded from the 1 h restart), `3efe1b36d5f68338` (3D), the same on main (9956378) and on the branch.
- **The gates** (`tests/nest_in_run_test.rs`; the fixture's meshes from `scripts/gmsh_fixtures.py nest`): a 2400 × 1200 m channel with an island taking 43 % of its width, 4 m deep, a current of 0.25 m/s reversing every 15 minutes, 80 m quads; a 700 m box in the island's lee on 35 m quads about another origin, started 20 minutes later, its west side through the island. Judged from minute 15:

  | | nested in the run (2-minute frames) | the run's record at the box's centre, at every face |
  |---|---|---|
  | speed in the north passage (the channel's 0.536 m/s) | 0.051 m/s off | 0.343 |
  | speed in the south passage (0.471) | 0.034 | 0.313 |
  | speed in the lee (0.110) | 0.004 | 0.065 |
  | the level's spread across the box (87.3 mm) | 74.8 mm, at most 14.3 off | 33.6 mm, 56.1 off |

  The bars: 15 % of the passages' speed, a fifth of the lee's, a quarter of the spread for the nested box; the series must be more than half off. What is left under the nesting is the island's tips on 35 m quads against 80 m ones (a P3 channel does not close it: 0.036 and 0.101 m/s); with 1-minute frames 0.048 and 0.033. Mutants, each failing: positions not mapped through the projections (0.338, 0.278 m/s off), the frames held (0.164, 0.149), the parent's clock ignored (0.849, 0.826; also caught by the note of the clock's shift). Started from the run's state the box is 0.039 m/s off over minutes 2–12, against 0.258 from rest under a 6-minute ramp. Nested in the channel's region file the box ends on the same bits. The 3D gate: 72 band columns of a 10-level box over a 30 m bed against a 6-level, 20 m parent's profile at their layer depths, 1.3e-6 apart; the box's head 0.9 mm and 0.3 mm/s off the parent's.
- **The parent's mesh.** `data/mausund_kattholmen.msh` (the 2D farm case's) has open water where the island's tip is: Kattholmen "island" is the north-east tip of a 3 km island, 150–300 m wide there, which `min_land = 400` removes. `data/mausund_kattholmen_island.msh` (`keep=8.6790,63.8710 keep_radius=1300 keep_size=40 keep_min_land=50 keep_min_water=50 keep_min_island=2000 farm_size=20 farm_radius=220`): 8,135 quads (7,936 with a node under water), the tip, the islets around the farm (19 islands in the box against 9), 40 m quads within 1.3 km of the farm, 20 m over it; shortest edge 8 m, 1 % under 12 m.
- **The parent's bed** takes the pen box's datum and soundings (and since 2026-12-01 the box takes the parent's raster file, below): `sea_datum_m = 1.434` and `data/kattholmen_soundings.csv` (the 34 stations; on Frøya's raster their residual +9.3 m → +0.1 m, as the pen's own raster's +9.2 → +0.3). At the pen box's face nodes the parent's still-water depth over the box's is 0.56–2.64, median 1.00: the two meshes' 3D smoothing and sampling of the same raster.

- **The parents' runs** (2025-08-23 18:00 to 2025-08-24 20:00 UTC, 26 h, 12 h before the box; nested in NorKyst v3 with the tide corrected at Mausund; the pen's region written every 2 minutes).
  - 2D (`kattholmen_parent.toml`; CPU, 16 threads beside other jobs): 8,580 steps in 3,781 s, 145 s per model hour; the snapshot 670 MB (0.86 MB a frame); 0.1 GB of memory. Mausund's level against its tidal prediction: centred RMSE 2.6 cm.
  - 3D (`kattholmen_parent_3d.toml`; the laptop's RTX 4060 at zero 2D viscosity, which the device has no form of): 3,094 steps in 3,146 s, 121 s per model hour, alone on the card (the run without the farm, sharing the card with the nested box: 6,005 s); the whole state hourly 518 MB, the pen's region (1,838 elements of 7,936; 4.4 MB a frame against the whole state's 19.1 MB) 3.46 GB; 0.5 GB of host memory.
- **The depth-mean current at the stations** (m/s; flood 07:00–12:30 UTC, ebb 13:00–19:00; mean speed, largest, and the mean vector's heading):

  | | flood | ebb |
  |---|---|---|
  | NorKyst's cell (`kattholmen_norkyst_series.txt`, hourly) | 0.165, 0.260 | 0.300, 0.489, towards 300° |
  | at that cell's point (187 m W, 174 m N of the farm's centre): 2D parent | 0.106, 0.265 | 0.223, 0.425, 110° |
  | … 3D parent | 0.092, 0.143 | 0.162, 0.223, 116° |
  | the farm's centre: 2D parent | 0.103, 0.270 | 0.418, 1.073, 26° |
  | … 3D parent | 0.086, 0.282 | 0.332, 0.583, 30° |
  | … 3D parent without the farm | 0.089, 0.280 | 0.292, 0.580, 36° |
  | the north-west pen's centre: 2D parent | 0.086, 0.202 | 0.174, 0.290 |
  | … 3D parent | 0.078, 0.114 | 0.075, 0.136 |

  The island-resolving parents do not have NorKyst's ebb at all at the farm: where NorKyst's cell runs 0.3–0.49 m/s towards 300°, the ebb comes up from the south along the island's south-east shore, leaves it at the corner 120 m south-west of the frame and crosses the farm towards 26–36° (0.33 m/s on average in 3D, 0.58 at most; in 2D 0.42 and 1.07), with a lee north-west of the tip where the water goes east (the NorKyst point). At the farm's centre the 3D parent's current is 0.16 m/s in the top 12 m (the nets) and 0.52–0.55 m/s at 38–51 m: it passes under the nets. Which is right is P3.1's question; nothing measured says.
- **The cost of the nesting** (the pen box from rest for 0.25 h, 12 threads, each binary warmed up, three alternating rounds; the stepping time): the series-driven box on main's binary 151.8, 151.3, 148.4 s; on the branch's 149.7, 156.0, 152.8 s; nested in the 3D parent's region (from rest under the 1 h ramp, so the same state) 154.8, 158.7, 151.0 s. Per model hour 611 s (series) against 619 s (nested), +1.3 %; 24 steps against 25, so +5.5 % a step; 0.7 GB of memory either way. Two GPU runs were on the card beside them.
- **Before: the series-driven box against the parents** (`nest_check`, the existing GPU runs at ν = 0, `output/pen/gpu/angle`, which end at 9.67 h; nodes at least 5 m deep). Against the 3D parent over the ebb's 7–9.67 h: the level's spread across the box 26.4 cm at most where the parent's own is 6.8 cm; η 19 cm RMS off (the series' level is another datum and phase); the largest speed 1.77 m/s on the island's east shore, where the parent has 0.04; at the shore point 130 m west of the farm's centre 1.25 m/s against the parent's 0.05; the south face's current 0.49 against 0.36 m/s (0.43 RMS apart); ū 0.44 m/s RMS apart over the box.
- **The quick test: the 3D box nested in the 2D parent** (CPU, ν = 0.05, started from the parent's state at 12:30 UTC for 3 h, the ebb's 6.5–9.5 h; 1,550 steps in 3,744 s on 12 threads beside other jobs). The level's spread across the box 11.7 cm at most against the parent's 12.8 (1.8 cm apart at most; the series' box: 26 cm for 9); the south face 0.42 against 0.50 m/s. But the box sends the ebb along the island's shore (0.70 m/s at the shore point for the parent's 0.09) and the parent through the farm (0.59 at the farm's centre for the box's 0.06): the two largest speeds are equal (1.12 and 1.14 m/s), in other places. A 2D parent is no judge of that (above).
- **The first full run, the box on its own raster** (both on the RTX 4060 at ν = 0, the box from the parent's state at 06:00 UTC for 13.5 h, with the farm; `output/nest/pen_nested_3d_own_raster`; made before the review's fix of the columns over partly dry parent elements, which a 1 h rerun at peak ebb moves by 0.04 m/s RMS and 3.6 % of the pen's inflow, the size of the flow's own variability, below). The box's bed was its own 50 m file (`kattholmen_topobathy_50m.tif`), the parent's Frøya's (`froya_topobathy.tif`): the same model on another pixel grid, with the same datum and soundings. Against its parent (`nest_check`), the series-driven box beside it over the hours it has:

  | | flood, 1–6.5 h | ebb, 7–9.67 h | ebb, 7–13 h |
  |---|---|---|---|
  | level spread across the box, at most (the parent's then) | 3.1 cm (1.9); series 3.6 | 8.6 cm (9.0); series 26.4 (6.8) | 17.0 cm (7.8) in one frame, else within 2.5 cm |
  | ū over the box, RMS apart | 0.045 m/s; series 0.098 | 0.278; series 0.444 | 0.300 |
  | the largest speed (the parent's there) | 0.49 (0.47) | 1.08 (0.17); series 1.77 (0.04) | 1.29 at 10.0 h (0.11) |
  | the shore point, largest (the parent's) | 0.14 (0.09); series 0.16 | 0.76 (0.05); series 1.25 | 0.76 (0.06) |
  | the farm's centre, largest (the parent's) | 0.20 (0.28) | 0.27 (0.53) | 0.27 (0.58) |
  | the south face's middle, at most apart | 0.047 m/s; series 0.224 | 0.043; series 0.485 | 0.054 |

  - **What the nesting cured already.** The level across the box was the parent's (the ebb's spread 8.6 cm for the parent's 9.0, where the series gave 26 for 7), the currents at the faces the parent's (the south face, where the ebb enters, within 0.05 m/s; the series 0.49 off), the flood agreed over the whole box, and the series' jet from the box's south-west corner (1.6–1.8 m/s) was gone.
  - **What it did not.** On the ebb the box still ran 0.9–1.3 m/s along the island's east shore past the pen's west side (the shore point 0.3–0.76 m/s), where its parent has still water (0.01–0.06) and sends that water across the farm (0.2–0.58 at the farm's centre, the box's 0.04–0.23): nearly uniform over the 64 m column (1.2 m/s at the surface, 0.88 at 55 m, at 15:30 UTC), with a counter-current over the farm, no head of its own (the spreads agreed) and the parent's inflow and outflow. The two models routed the same ebb differently inside the box.
  - **What it was: the raster.** Three 1.5 h runs from the parent's state at 14:00 UTC (`output/nest/variants`, judged over 14:30–15:30): the case as it was; its bed from the parent's raster; and the parent's velocity scaled to its transport (`transport_scaling = 3`).

    | | own raster | the parent's raster | own raster, scaled |
    |---|---|---|---|
    | the shore point, largest (the parent's 0.053) | 0.306 m/s | 0.124 | 0.463 |
    | the farm's centre, largest (the parent's 0.525) | 0.123 | 0.503 | 0.142 |
    | ū over the box, RMS apart | 0.284 | 0.162 | 0.289 |
    | the south face's middle, at most apart | 0.044 | 0.050 | 0.010 |
    | the pen's inflow, flushing time | 323 m³/s, 2.0 min | 181 m³/s, 3.9 min | 331 m³/s, 2.0 min |

    On the parent's raster the box's land is the parent's (13 of the mesh's 3,706 elements have no node under water and go; 1,297 nodes lie outside the parent's mesh against 1,396) and the headland 120 m south-west of the frame, where the ebb leaves the shore, lies where the parent has it: on the box's own file it lay 50–70 m to the west, a pixel, with a straight shore north of it that the ebb followed. Not the cages (the series-driven runs had the shore current with and without them), not the transport at the faces (scaling mends the south face's current, 0.044 → 0.010 m/s apart, and leaves the pattern), not the resolution. A rock 170 m south of the frame (0.7 m deep in the own-raster box, 2.2 m in the parent) and a south face 20–30 % shallower than the parent's went with the own raster too. **A nested box takes its parent's bed inputs, the raster file included**: the case does since 2026-12-01.
- **The check: the box on the parent's raster** (`cases/froya/kattholmen_pen_3d.toml` as shipped; both runs side by side on the RTX 4060 at ν = 0, with the farm in the parent with the farm and without it in the parent without it; `output/nest/pen_nested_3d`, `…_open`; 4,842 and 4,868 steps in 8,567 and 8,660 s, 10.6 min per model hour each with two on the card, 0.5 GB of host memory; alone on the card the box's first model hour takes 219 s for 218 steps, `output/nest/run_cost_gpu.sh`, 1.0 s a step, so about 6 min per model hour over the tide's 359 steps an hour; `output/nest/final_numbers.sh` prints the tables). Against the parent, nodes at least 5 m deep in both:

  | with the farm | flood, 1–6.5 h | ebb, 7–9.67 h | ebb, 7–13 h |
  |---|---|---|---|
  | level spread across the box, at most (the parent's then) | 2.7 cm (2.0); series 3.6 | 9.6 cm (9.0); series 26.4 (6.8) | 9.6 cm (9.0) |
  | … the two spreads apart, at most | 1.2 cm; series 2.2 | 1.6 cm; series 20.1 | 1.8 cm |
  | η, RMS apart | 0.28 cm | 0.37 cm | 0.59 cm |
  | ū over the box, RMS apart | 0.037 m/s; series 0.098 | 0.138; series 0.444 | 0.148 |
  | … farther than 260 m (400 m) from the farm's centre | 0.034 (0.031) | series 0.382 | 0.101 (0.088) |
  | the largest speed east of the island (the parent's) | 0.42 (0.43) | 0.93 (0.94); series 1.77 | 0.93 (0.95) |
  | the shore point, largest (the parent's) | 0.10 (0.09) | 0.09 (0.05); series 1.25 | 0.09 (0.06) |
  | the farm's centre, largest (the parent's) | 0.24 (0.28) | 0.56 (0.53) | 0.65 (0.58) |
  | the south face's middle, at most apart | 0.039 m/s; series 0.224 | 0.049; series 0.485 | 0.063 |
  | the north face's middle, at most apart | 0.038; series 0.193 | 0.175; series 0.531 | 0.200 |

  - **The ebb's jet is gone and the box follows its parent.** The level's spread across the box is within 1.8 cm of the parent's over the whole tide; the island's east shore is as still as in the parent (0.09 m/s at most at the shore point, where the series gave 1.0–1.25); the largest speed east of the island is the parent's (0.93 against 0.95 m/s); the ebb crosses the farm (0.65 m/s at most at its centre for the parent's 0.58). Without the farm the same: the spread 10.8 cm for the parent's 9.7 (2.3 cm apart at most), the shore point 0.09 (0.06), the strip 0.98 (0.97), ū 0.159 m/s RMS apart over the ebb; the series-driven box without the farm had 32.9 cm for the parent's 8.3 and 1.79 m/s. *(2026-12-02: "the ebb crosses the farm" and "the shore as still as in the parent" are the 50 m raster's coast. On the lidar's coast the parent's ebb follows the island's shore and the box follows that, "The headland in the finer model" below.)*
  - **What is left.** The box's largest speed on the ebb, 1.0–1.25 m/s, is over the rock 170 m south of the frame (74 m west, 307 m south of the farm's centre) in every frame from 8.5 to 11.5 h, where the parent's 40 m quads have 0.3–0.4: the box resolves it. Over the ebb the two part by 0.15 m/s RMS over the box and 0.09–0.10 away from the farm; two box runs that differ by a few mm/s at the faces part by 0.03–0.04 within an hour (below), so part of that is the eddies' own. The north face's middle is up to 0.2 m/s off on the ebb (RMS 0.10): the outflow's stream sits a little differently.
- **The pen's water under the 3D parent** (`pen_exchange`, the north-west pen, the run without the farm beside it; the series-driven runs of the same build of the net; all at ν = 0 on the GPU):

  | | flood, 1–6.5 h | ebb, 7–9.67 h | ebb, 7–13 h |
  |---|---|---|---|
  | inflow, mean | 131 m³/s; series 90 | 105; series 251 | 94 |
  | flushing time, median (fastest) | 5.8 min (2.9); series 8.1 (4.4) | 6.6 (3.8); series 2.8 (1.6) | 7.1 (3.8) |
  | speed inside the net | 0.139 m/s; series 0.093 | 0.115; series 0.242 | 0.101 |
  | inside over the ring around | 0.89; series 0.88 | 0.74; series 0.69 | 0.71 |
  | inside over the same water without the farm | 0.89; series 0.93 | 0.77; series 0.61 | 0.93 |

  The series overstated the ebb's flushing of the pen 2.4 times (251 m³/s for 105: the jet ran past the pen's west side) and understated the flood's by a third (90 for 131). Under the parent the pen is flushed in 6–7 minutes at the median on both tides, 3–4 at the fastest, and its inflow is larger on the flood (131 m³/s) than on the ebb (94), when the stream that crosses the farm passes south-east of this pen. On the box's own raster the ebb's figures were 343 m³/s and 2.0 min: the shore current's. These stand on the parents' current at the farm, which nothing measured checks (P3.1). *(2026-12-02: on the lidar's coast the nested box gives 350 m³/s and 2.0 min on the ebb, the shore current's; "The headland in the finer model" below.)*
- **How the box starts.** From the parent's state (`start = "run"`) the box agrees with it from the first frame (0–20 min: ū 0.02–0.03 m/s RMS, η 0.4 cm); the gate's fixture gives 0.039 m/s over minutes 2–12 against 0.258 from rest under a ramp. A box can then start at any hour of the parent (the quick test and the variants start at 12:30 and 14:00 UTC). The box's own structures take an hour or two to grow from the parent's state (the shore current is 0.4–0.45 m/s an hour after a start at 14:00 from still water there).
- **Whole snapshots or the box's part.** A region's file (`[[output.region]]`): 4.4 MB a frame for the pen box and 150 m around it against 19.1 MB for the parent's whole 3D state, 3.5 GB for 26 h at 2 minutes against 15 GB; the box nested in the region's file ends on the bits of the whole file's (gate). Writing only the band's points would be smaller still (the band is 2,196 of the box's 33,354 nodes) but could not start the box.
- **How often.** At peak ebb, against the run on 2-minute frames (the 2D parent's file thinned, `snapshot_thin`; an hour from 14:00 UTC): the faces' current is 1–7 mm/s off with 4-minute frames, 3–8 mm/s with 10, 4–5 cm/s with 30 and 8–12 cm/s with 60. Ten minutes would do for this tide. Inside the box the runs part by 0.033–0.039 m/s RMS (0.08–0.11 at the pen) whatever the interval: two runs that differ by a few mm/s at the faces decorrelate in the eddies within the hour, which bounds what "the box follows its parent" can mean point by point.
- **Transport scaling.** With `transport_scaling = 3` (the same hour, the 2D parent) the south face's current moves from 0.067 to 0.021 m/s off the parent's (the box is shallower there, so the parent's velocity is scaled up: 0.439 for 0.393 m/s), the north face's 0.10 to 0.09, the level's spread 11.7 to 12.0 cm (the parent's 12.2), and the interior by no more than the frames' study's noise (0.057 m/s RMS). Under the 3D parent (the variants above) the same: the south face 0.044 → 0.010 m/s apart, the pattern unchanged. On the parent's raster the faces' depths still differ (the parent's over the box's 0.64–2.63 at the faces' nodes, median 1.00: two meshes' sampling and 3D smoothing of one raster), and the south face's current is 0.04–0.06 m/s under the parent's; the scaling would mend that. Left off by default: a question for the user (below).
- **Tracers.** Started from the parent's columns the box holds a real stratification (11.85–13.47 °C, S 33.55–33.85, where the series-driven box had the cell's 13.30–13.47 °C), and the reference is the parent's mean profile there. Over the run T reaches 10.72–14.02 °C and S 33.45–34.04 (without the farm 11.01–14.82 °C, S 33.32–34.00; on the box's own raster 10.51–14.05 °C): P1.3's defect in the bed layer over the island's flank, larger here because there is more to get wrong (the series-driven run: 13.21–13.50 °C). An oxygen tracer nested this way needs it cured first.

### The headland in the finer model (F.5 (1), 2026-12-02)

`TODO.md` F.5 (1): a pixel of the 50 m raster at the headland 120 m south-west of the frame decided whether the ebb crosses the farm (the parent's raster) or follows the island's shore (the box's own file). Which is the coast's?

- **What there is to look with.** Kartverket's 1 m level of the topobathy service is lidar land over a flat 0 sea (`data/kattholmen_topobathy_2m.tif`, 3 × 3 km at 2 m; within 1 km of the farm 16.3 % land, 0.05 % of pixels below 0, all shallower than 0.75 m: intertidal lidar, not a survey). Depths finer than the 50 m model are restricted in Norway (released area by area, or on application), so the sea stays the 50 m model's. The chart's own data are public (`scripts/kartverket_chart.sh`, WFS `wfs.dybdedata`): its coast, its 10/20/50/100 m contours, 61 shoals and 19 soundings within a kilometre. A finer bed at the farm would need an operator's survey of the site (Parked).
- **The answer: neither pixel, and no headland.** `scripts/shore_check.py` (the shores within a kilometre of the farm against the lidar's): the chart's coast follows the lidar. The island's east shore bends from north-east to north over 250 m between (−260, −280) and (−150, −20) m from the farm's centre, with the chart's 20 m contour 20–40 m off it all the way; at the parent mesh's headland (−113, −123) the chart has more than 20 m of water. The parent's mesh puts its coast there 60–65 m east of the lidar's (its raster's pixels above 0 reach about 45 m east of it there, the mesher's simplification at 40 m the rest); the box's own file's 0 m line lies within 10–20 m of the lidar's along that shore, and its mesh (pixels above 0, straight north at x = −158 m) 20 m west of the lidar's bulge at y = 0..60 m. The parent's mesh's coast within a kilometre of the farm is 17 m from the lidar's at the median (90 %: 42 m, at most 71 m), the box's within its 600 m 11 m (20 m, 28 m).
- **Built: the coast and the land from a finer model, the sea from the raster.** `[bathymetry.raster.fine_land] file = …` (`BedRaster::with_fine_land`): inside the fine model's extent its land is the land and its 0 m line the coast; its water takes the raster's sea bed, run on under the raster's land by filling those pixels harmonically from the sea pixels around (so the water the parent had as land is as deep as the sea beside it, not a ramp up to a land pixel's height); its own depths are not used (restricted where finer than 50 m, and in an unstated datum), and where it has no data the raster's elevation stays (a fine file's gap does not flood the land). The projection onto the nodes samples at the fine model's pixel size over the elements it covers only (`Bathymetry2D::project` takes the resolution per element). `scripts/gmsh_coastline_mesh.py fine_land=` takes the mesh's coast from the same file. Gates: `a_fine_land_model_moves_the_coast_where_it_reaches`, `fine_water_without_coarse_sea_stays_land`, `fine_pixels_without_data_keep_the_coarse_elevation`, `a_fine_land_model_moves_the_coast_and_the_bay_stays_at_rest`.
- **The meshes.** The box (`data/kattholmen_pen_fine.msh`, the pen box's command with `dem=data/froya_topobathy.tif fine_land=data/kattholmen_topobathy_2m.tif`): 3,849 quads (3,847 with water) against 3,706; its coast 2 m from the lidar's at the median (90 %: 6 m, at most 18 m). Kattholmen's north-west islets (40 m wide) go under `min_land = 50` and stay as lidar rocks in the bed. The parent (`data/mausund_kattholmen_fine.msh`, the parent's command with `fine_land=` and `algorithm=6`): 8,678 quads against 8,135, shortest edge 8 m, median 40 m; its coast within the 1.5 km of the fine file 4 m from the lidar's (90 %: 12 m, at most 20 m); 16 islands in the box against 19 (the same islets). Gmsh's default quad algorithm folded one subdivided triangle 10 km west of the farm on this geometry (74,000 m² of overlap; the coast's resampled nodes all move along the ring when any part of it changes), whatever the smoothing, recombination or sizes; Frontal-Delaunay (`algorithm=6`) meshes it cleanly.
- **The bed it gives.** The fine land's water on the 50 m raster's land: 15,206 pixels of 2 m (6.1 ha); its land on the raster's water 72,974 (29 ha, the rocks and the shore's fringe). The island's east flank is now a wall: 30–50 m deep within 20 m of the lidar's coast, where the chart's 50 m contour lies 40–60 m out (the run-on carries the nearest sea pixels' depth to the coast; the chart's 10 and 20 m contours lie within 10–30 m of it, which 10–20 m node spacing cannot hold anyway). The 3D smoothing (`slopes_3d`, r_x0 ≤ 0.15) moved 791 nodes by up to 41 m in the box (the shipped box: 555 by up to 14 m) and raised 33 cliff-shore nodes by up to 3 m.
- **The box on the lidar coast in the old parent (run A).** The shipped box and the box on the lidar coast (its mesh and `fine_land`), both nested in the shipped 3D parent (the 50 m raster's coast, with the headland), 14:00–15:30 UTC on 2025-08-24 on the GPU (frames every 5 min, `output/shore/run_box_a.sh`, `compare_a.sh`; 19 and 20 min). Over 14:15–15:30, against the parent:

  | | shipped box | box on the lidar coast | parent |
  |---|---|---|---|
  | largest speed 105 m west of the farm's centre (the flank) | 0.14 m/s | 0.86 | 0.08 |
  | largest speed at the farm's centre | 0.53 m/s | 0.20 | 0.54 |
  | the pen's inflow, mean | 174 m³/s | 284 | |
  | its flushing, median | 4.0 min | 2.2 | |
  | level spread across the box, largest | 8.0 cm | 14.3 | 8.3 / 6.9 |
  | ū against the parent's, RMS (farther than 260 m from the farm) | 0.11 m/s | 0.11 | |

  On the lidar coast the ebb's west branch follows the island's shore north to the pen (0.5–0.8 m/s along it at 15:15, `output/shore/speed_a_1515.png`) where the shipped box and the parent turn it north-east at the old headland into the main channel across the farm. So the coast, not a pixel's chance, routes the ebb along the shore. But this box takes its faces from a parent that crosses the farm, and the two disagree (the box's level spread twice the parent's): the answer is the parent on the same coast (run B below).
- **The parent on the lidar coast (run B).** The Mausund box's 3D run on `data/mausund_kattholmen_fine.msh` with `fine_land` (8,573 elements against 7,936 kept; the 26 h window on the GPU in 52.5 min, as the old one; `output/shore/run_parent_b.sh`, `compare_b.sh`). The Mausund gauge is as before (RMSE 2.8 cm against 3.1, correlation 0.9995 both). The flood barely changes around the farm (ū RMS 0.07 m/s apart); the ebb does:

  | ebb, 13:00–19:00 UTC | new parent (lidar coast) | old parent |
  |---|---|---|
  | the flank, 105 m west of the farm's centre: largest speed | 0.97 m/s | 0.08 |
  | the pen (north-west): mean speed, largest; mean vector | 0.33, 0.69 m/s; 0.32 towards 20° | 0.08, 0.14; 0.06 towards 86° |
  | the farm's centre: mean speed, largest; mean vector | 0.11, 0.32 m/s; 0.04 towards 324° | 0.33, 0.58; 0.31 towards 30° |
  | NorKyst's cell's centre: mean speed; mean vector | 0.08 m/s; 0.06 towards 91° | 0.16; 0.16 towards 116° |

  The ebb splits around the farm (`output/shore/speed_parents_1630.png`): a west branch of 0.8–1.0 m/s along the island's shore past the pen, the main stream east of the farm, and the farm's centre in the slow water between them. The old parent's one stream across the farm ("0.33 m/s towards 30°", F.5 (2)) was the 50 m raster's headland. So the answer to F.5 (1) is the shore: the ebb follows the island and passes the north-west pen.
- **The pen box on the lidar coast, nested in it (run B).** The box on the lidar coast nested in the new parent, and the pair again without the farm (`farm.drag_share = 0`, `output/shore/run_open_b.sh`), the box's whole tide (06:00–19:30 UTC) on the GPU (190 and 121 min, sharing the card). The parent's run repeated by accident (a queued script of the first launch) reproduced it to the last digit (the gauge's RMSE 0.02788904166237927 both times, 3,379 steps). Against its parent, beside the shipped box against its own:

  | | box on the lidar coast (its parent) | shipped box (its parent) |
  |---|---|---|
  | flood, 1–6.5 h: ū RMS apart | 0.031 m/s | 0.037 |
  | ebb, 7–13 h: ū RMS apart | 0.157 m/s | 0.148 |
  | ebb: ū RMS apart farther than 260 m from the farm's centre | 0.112 m/s | 0.101 |
  | ebb: the flank's largest speed | 1.02 m/s (1.00) | 0.11 (0.08) |
  | ebb: the pen's largest speed | 0.72 m/s (0.69) | 0.21 (0.14) |
  | ebb: the farm's centre, largest speed | 0.24 m/s (0.32) | 0.65 (0.58) |
  | ebb: the level's spread across the box, largest | 18.0 cm (10.9) | 9.6 (9.0) |
  | the pen's inflow, flood and ebb | 94 and 350 m³/s | 131 and 95 |
  | its flushing, median, flood and ebb | 7.0 and 2.0 min | 5.8 and 7.1 |
  | inside over the same water without the farm, flood and ebb | 0.82 and 0.71 | 0.89 and 0.93 |

  The box follows its parent through the split (`output/shore/speed_boxes_1630.png`): the west branch passes the pen at 0.7 m/s, and without the farm it runs straight past it at about 0.9. The pen is now in the ebb's stream, flushed in 2 minutes and slowed to 0.71 of the same water without the cages, where on the 50 m coast it sat beside the stream. The level's spread is set by single nodes at the island's new steep shore: at the ebb's peak (15:50) the lowest level, −0.74 m, is at a node 37 m deep at the lidar coast beside the jet, while the 1st and 99th percentiles of the box's levels span 5.5 cm (the shipped box's 3.1); the run-on bed's wall at the coast (`notes/inputs-forcing.md`, P1.6, the chart's depths near a shore).

### The pen's current in time (2026-12-03, found with the nets' film)

Found because the nets in the site's film (`notes/viz.md`, "The current averaged in time") pumped in and out several times a second. The runs' `pen` station (the depth mean at the north-west pen, every 5 minutes), against its own hour's mean (a 1 h running mean):

| run (all on the GPU at ν = 0) | window | mean speed | RMS about the hour's mean | change per 5 min, RMS |
|---|---|---|---|---|
| `output/shore/runs/pen_3d_fine` (lidar coast, farm) | 6.5–9.5 h | 0.37 m/s | 0.114 m/s | 0.123 m/s |
| the same | 8–11.5 h | 0.46 | 0.154 | 0.150 |
| `pen_3d_fine_open` (no farm) | 6.5–9.5 h | 0.42 | 0.157 | 0.144 |
| the same | 8–11.5 h | 0.55 | 0.166 | 0.161 |
| `output/nest/pen_nested_3d` (the 50 m raster's coast, farm) | 8–11.5 h | 0.08 | 0.059 | 0.041 |

- On the ebb the speed at the pen goes 0.18 → 0.55 m/s within 10 minutes (9.5–9.67 h), then 0.76 and back to 0.38 within the next 10 (9.67–9.83 h). In `pen_3d_fine`'s 13.5 h, 48 % of u's variance about a cubic trend is at periods under 30 minutes (35 % at 15–30 min, 13 % under 15), and the 10-minute snapshots alias it.
- Without the farm it is as large, so it is the shore branch's own eddies (the ebb along the island at 0.5–1 m/s, "The headland in the finer model"), not the cages' wake.
- All these runs are at ν = 0: the device has no form of the 2D module's viscosity, and the case says 0.05 (`notes/gpu.md`, Parked). Without viscosity nothing but bottom friction and the upwind fluxes removes a 50–100 m eddy ("Farm runs need a spun-up tide and horizontal viscosity", above).
- What it changes: the instantaneous figures at the pen (F.1's drag ratios at "the ebb's peak", the volumes kept, the pen's largest speeds) sit on these swings. Whether they are the water's needs the CPU run at the case's ν beside it, and a record at 1–5 minute sampling (`TODO.md` F.5).

### What a mesh costs at a farm (F.5, 2026-12-29)

**The finding.** On the scored cases' mesh (elements of about 300–500 m round the farms) a farm's mean speed is 17–49 % off, either way, for the mesh alone. Elements of 100 m round the farms halve that: 10–24 % off (RMS over the four) for 35 %, by how far they reach and by the cut-out ("How far round a farm", below). The hourly current is not settled on any mesh tried. In 3D the same mesh does as much ("The same in 3D", below).

**The test.** 2D, 12 June 2026, hours 2–12 of 03–15 UTC, frames of 10 minutes. Four of Frøya's farms stand within 2.6 km of one point (63.7955°N 8.5552°E). The coast mesh's elements within 4.2 km of it, each split into 4, 16 (`A0`, `A1`, `A2`; median size 310, 160, 80 m; the same shores), at orders 2 and 3, all nested in the same run on 190 m elements 8 km round (frames of 10 minutes), so the mesh is all they differ in. And the whole coast meshed anew with 100 m elements within 2.7 km of the point (`G100`), as a cut-out of 8 km in the 190 m run of the whole coast. Mean speed over the farm's footprint (within 150 m of its surveys' middle), cm/s:

| | elements | 12380 | 12385 | 28636 | 33737 | wall time (4 cores where not said) |
|---|---|---|---|---|---|---|
| 310 m (the cases' mesh) | 370 | 5.7 | 11.9 | 17.8 | 7.6 | 74 s on one core |
| 310 m, order 3 | 371 | 5.5 | 7.5 | 16.9 | 7.9 | 131 s on one core |
| 160 m | 1,432 | 10.2 | 7.0 | 14.6 | 7.2 | 300 s on one core |
| 160 m, order 3 | 1,431 | 13.5 | 7.1 | 18.0 | 12.8 | 750 s on one core |
| 80 m | 5,524 | 10.8 | 7.4 | 17.6 | 12.6 | 501 s |
| 80 m, 1 % more friction | 5,524 | 11.0 | 7.4 | 17.8 | 12.4 | 494 s |
| 80 m, order 3 | 5,524 | 11.1 | 8.9 | 21.4 | 11.5 | 1,225 s |
| **100 m at the farms, the coast's mesh beyond** | 4,490 (8 km) | 11.5 | 10.1 | 20.6 | 12.7 | 316 s |
| **... within 700 m of each of the 43** | 1,539 | 8.9 | 7.4 | 17.5 | 10.6 | 146 s on 3 |

- **The mean speed settles**, to 12–25 % between the three best resolved (160 m at order 3, 80 m at both orders). The coast mesh refined for 2.7 km round is within 13 % of the finest run at each farm in its 8 km cut-out, but 13–22 % slow cut to the circle. The one refined for 700 m round every farm, in the circle, is 20, 17, 18 and 8 % slow at the four (18, 0, 1 and 16 % against 80 m at order 2).
- **At one point it does not.** Within 100 m of a farm's middle the mean speed runs from 5.5 to 18 cm/s (33737, 80 m). A farm is scored over its footprint since (`scripts/run_against_finer.py`), and a current meter's record (P3.1) will need its position to tens of metres.
- **The hourly vectors do not settle.** Over the footprint they are 0.3–1.5 of the farm's mean speed from the finest run's on the other meshes, the 80 m one's 0.4–0.5 at three farms and 1.3 at the fourth. Expected: eddies no mesh can place. Tested with 1 % more friction on the 80 m mesh: that moves them by 0.38 and 0.17 at 12380 and 28636 but by 0.05 at 12385 and 33737. So at two farms part of it is the flow's own sensitivity, and at the other two it is the mesh's (or the bed's on it) and may still settle on a finer one. 40 m was not run (1.5 h on 4 cores).
- **Part of it is the bed.** Against the depths surveyed at the four farms the bed is 6–15 m off (RMS) on the 310 m elements, 4–9 on 160 m and 2–7 there at order 3.
- **Order 3 on the coarse mesh is no cure.** At 1.8 times the time it leaves the speeds where they were at three of the four.
- **The judge until now was not settled at the farms.** `run_against_finer.py`'s 190 m run is itself 0.80 of the same mesh at order 3 there (12 farms, one point each, 7 hours; r of ln speed 0.68). The farms' figures of `notes/geometry-mesh.md` and `notes/inputs-forcing.md` against it say how beds compare on one mesh, not how far a farm's current is off.

**What it costs on the whole coast** (`gmsh_coastline_mesh.py farm=data/froya_farm_soundings.csv farm_size=100 farm_radius=700`, `farm=` takes several points or a soundings file since): all 43 farms, 22,700 elements for 12,504, 2.3 times the element evaluations and 2.1 times the wall time (0.1 h of the scored day, one core each). The run's bed is then 2.7 m from the 1,697 depths surveyed at the farms in the median, for 6.2. The four farms alone cost 31 % more.

**What it does not say.** One tide, one coast, 2D, no viscosity, four farms. The circle's surroundings are the 190 m run's in all but `G100`. Whether the current is right is P3.1's.

### How far round a farm the mesh has to be fine (F.5, 2026-12-29)

**The finding.** 700 m does most of it, and 1.5 km probably a little more: with 700 m the mean speeds are some 15 % lower than with it (12 farms, standard error 7 %), for about half the work. Four farms do not decide it, since the same mesh moves by as much from one cut-out to another.

**The test.** 2D, the four farms and hours of "What a mesh costs at a farm". `gmsh_coastline_mesh.py farm=data/froya_farm_soundings.csv farm_size=100` with `farm_radius` 700, 1000 and 1500, and that section's mesh with 100 m for 2.7 km round the four. Each cut to the circle of 4.2 km in the 190 m run, and three of them to 8 km in the whole coast's. Mean speed within 150 m over the finest run's (80 m at order 3), RMS of the ratio less 1 over the four, and its mean:

| 100 m elements reach | whole coast: elements | work in 2D | circle of 4.2 km: 12380, 12385, 28636, 33737 | RMS off, mean | 8 km cut-out | RMS off, mean |
|---|---|---|---|---|---|---|
| none (the cases' mesh) | 12,158 | 1 | 0.52, 1.36, 0.84, 0.66 | 35 %, 0.84 | 0.55, 1.34, 0.75, 0.66 | 35 %, 0.83 |
| 0.7 km | 22,204 | 2.3 | 0.80, 0.85, 0.82, 0.93 | 16 %, 0.85 | 0.69, 0.77, 0.85, 0.77 | 24 %, 0.77 |
| ... meshed again | | | 0.75, 0.80, 0.83, 0.93 | 18 %, 0.83 | | |
| 1.0 km | 27,610 | 3.0 | 1.19, 1.09, 0.81, 0.77 | 18 %, 0.96 | | |
| 1.5 km | 37,036 | 4.3 | 0.97, 1.02, 0.79, 0.80 | 15 %, 0.89 | 0.93, 0.91, 0.84, 0.92 | 11 %, 0.90 |
| 2.7 km round the four alone | 14,589 | | 0.79, 0.88, 0.85, 0.83 | 17 %, 0.84 | 1.05, 1.14, 0.96, 1.11 | 10 %, 1.07 |

- **What can be told apart:** the cases' mesh from all the others. 80 m at order 2 is itself 13 % off order 3 by the same measure, and one mesh in the two cut-outs differs by 4 to 8 points, so 10 and 18 % are not two results.
- **The "within 13 %" of the 2.7 km mesh was its cut-out's**, not its radius': cut to the circle it is as far off as the others. What the current is outside the circle decides as much as the mesh inside it.
- **Over the 12 farms within 6 km in the 8 km cut-out**, against 1.5 km there: 0.7 km gives 0.85 of the mean speed (geometric mean, standard error 0.07; slower at 9 of 12), the cases' mesh 0.72 (0.11; 10 of 12). Coarse water between the farms slows them, it seems. There is no finer run of those 12 to say which is right.
- The bed at the surveyed depths is 2.0–2.1 m off in the median with any of the three, so a wider reach gains nothing there.
- Hour by hour none is better than another (0.35–1.3 of the mean speed off).

**What follows.** The mesh with 700 m stays the one to run in 3D (2.4 to 2.8 times today's work). In 2D a whole day on both costs 2 and 4 core-hours, and all 43 farms can settle the 15 %.

### Viscosity does not settle the hourly current (F.5, 2026-12-31)

**The question.** The 2D cases have no horizontal viscosity (`viscosity_m2_s = 0`, `smagorinsky = 0`), and the current at a farm does not settle hour by hour on any mesh. Is it eddies that no mesh can place, and would a viscosity make two meshes agree?

**The answer: no viscosity worth having does.** The four farms' circle of "What a mesh costs at a farm" on 160 and 80 m elements at order 2, hours 2–12. Velocity over the farm's 150 m, hourly means, RMS distance of the 160 m run from the 80 m one with the same viscosity, over the 80 m one's mean speed (cm/s in brackets), and the 80 m run's mean speed over that without viscosity:

| | 12380 | 12385 | 28636 | 33737 | mean speed at 80 m, of none's | 80 m, 4 cores |
|---|---|---|---|---|---|---|
| none | 0.72 (7.7) | 0.55 (4.1) | 0.32 (5.7) | 0.90 (11.8) | 1 | 501 s |
| Smagorinsky 0.1 | 0.71 (6.9) | 0.55 (3.9) | 0.40 (6.4) | 0.72 (9.0) | 0.90, 0.94, 0.89, 0.96 | 998 s |
| Smagorinsky 0.2 | 0.61 (7.3) | 0.45 (2.9) | 0.36 (5.4) | 0.56 (6.4) | 1.12, 0.87, 0.83, 0.88 | 1,619 s on 2 |
| 1 m²/s | 0.44 (3.6) | 0.35 (2.0) | 0.19 (2.7) | 0.66 (6.9) | 0.76, 0.75, 0.82, 0.80 | 1,547 s on 2 |

- **Smagorinsky at 0.1 does nothing for it.** Where the shear is strong (its 90 % point, 4–5e-3 1/s) it is 0.3 m²/s on the 160 m elements and 0.08 on the 80 m ones, at 0.2 four times that. It falls with the mesh, so the two meshes do not even have the same viscosity.
- **1 m²/s halves the distance, and takes a fifth of the current.** So about half of the disagreement is small-scale motion that a viscosity can take out, the rest is the mesh's or the bed's. At 33737 the 160 m mesh carries 0.52–0.63 of the 80 m one's speed with any viscosity: there it is the mesh.
- **None is nearer the finest run** (80 m at order 3, no viscosity): 0.51 of its mean speed off without, 0.53, 0.55 and 0.49 with (mean of the four farms), and slower at most of them.
- 1 m²/s is much for eddies of 100 m: Okubo's (1971) diffusivity at that scale, `0.0103 l^1.15` in cm and s, is 0.04 m²/s. The Kattholmen sweep (2026-10-25) found too that 1 m²/s and more sets the farm's current.
- A viscosity costs 1.6 (160 m) to 2 times (80 m) the time.

**What does settle.** The speed's distribution as well as its mean. Over the farm's 150 m and the ten hours, RMS over the four farms from the finest run (nine 2D runs of the sections above):

| | mean | median | 90 % | 99 % |
|---|---|---|---|---|
| the cases' mesh, two cut-outs | 35, 35 % | 31, 32 % | 35, 37 % | 41, 43 % |
| 100 m at the farms (0.7, 1.5, 2.7 km; five runs) | 10–23 % | 13–25 % | 12–22 % | 7–26 % |
| 160 m at order 3, 80 m at order 2 | 18, 13 % | 34, 16 % | 13, 15 % | 19, 17 % |

The mean velocity, the net drift of those hours, does not at 12380: 0.13 to 0.87 of its mean speed off, 0.02 to 0.43 at the others on these refined meshes.

**What follows.** The cases stay without viscosity. A run can give a farm its mean and its strong currents (10–25 % by the mesh), not the current at a given hour (a third to all of the mean speed). A score against a current meter (P3.1) should take the speeds' distribution before the hours.

### The same in 3D (F.5, 2026-12-29)

**The finding.** The mesh refined at every farm does in 3D what it does in 2D: a farm's mean speed at 5 m is within 12 % of a finer 3D run's, for 12–62 % on the cases' mesh, and its hourly current 0.3 to 0.7 times as far off. The slope bound's bed is not cured by it.

**The test.** The circle of 4.2 km about the four farms again, nested in the same 2D run (10-minute frames), 12 h from 03 UTC, with 20 levels at equal heights (`slopes_3d = false`) in the layered water of `notes/geometry-mesh.md`, "The three beds on a cut-out". Hours 2–12, within 150 m of the farms' middles, all frames. The reference is the circle on 160 m elements at order 3, not 80 m: 80 m would have taken over two hours here. In 2D that reference is itself 11–22 % from the finest run.

| mean speed at 5 m, cm/s (depth mean) | elements | 12380 | 12385 | 28636 | 33737 | wall time, 12 h |
|---|---|---|---|---|---|---|
| 310 m (the cases' mesh) | 370 | 11.7 (6.1) | 17.0 (10.8) | 22.6 (18.5) | 10.9 (6.9) | 541 s on one core |
| 160 m | 1,432 | 9.3 (5.5) | 10.5 (8.8) | 20.3 (16.3) | 13.7 (7.3) | 1,156 s on 3 |
| **100 m within 700 m of every farm** | 1,539 | 10.2 (6.4) | 9.4 (7.5) | 20.8 (18.3) | 15.1 (8.9) | 1,252 s on 3 |
| ... on one bed with the slope bound | 1,539 | 12.6 (10.8) | 11.7 (8.2) | 22.3 (16.5) | 18.8 (15.9) | 2,063 s on one core |
| 160 m, order 3 | 1,431 | 9.1 (5.8) | 10.5 (9.1) | 20.1 (16.3) | 17.0 (9.3) | 3,050 s on 4 |

| off the last row, share of its mean speed: velocity at 5 m (depth mean), hour by hour | 12380 | 12385 | 28636 | 33737 |
|---|---|---|---|---|
| 310 m | 0.94 (1.02) | 1.94 (1.53) | 0.36 (0.36) | 0.66 (0.55) |
| 160 m | 0.56 (0.53) | 0.28 (0.27) | 0.29 (0.26) | 0.41 (0.44) |
| **refined at the farms** | 0.42 (0.30) | 0.52 (0.47) | 0.23 (0.26) | 0.47 (0.35) |
| ... with the slope bound | 1.06 (1.40) | 0.79 (0.93) | 0.55 (0.61) | 0.56 (1.20) |

- **The depth mean gains less than the current at 5 m:** 4–18 % off on the refined mesh for 5–26 % on the cases'. At 15 m only 33737 gains (2 % off for 36): 12385 is 24 % slow for 21, 28636 15 % fast for 14, 12380 9 % fast for 3.
- **It is the farms' depth first.** The cases' mesh has 12385 in 20.7 m of water and 33737 in 33.4; the refined one in 27.3 and 43.8, the reference in 27.2 and 42.3.
- **Smaller elements do not cure the slope bound.** With it 12380 and 33737 lie in 41 and 35 m for 51 and 44, and their depth-mean speeds are 1.9 and 1.7 times the reference's. The surveyed depths there are 7.0 m off in the median, 2.7 without it.
- **Hour by hour 3D is a little closer to its finer run than 2D to the same mesh's** (hourly means of the depth mean, refined mesh against 160 m at order 3: 0.38, 0.52, 0.26, 0.34 in 3D, 0.68, 0.63, 0.33, 0.52 in 2D). Whether the 80 m mesh's eddies come in 3D too is not known: in 2D the swing within the hour goes from 0.17–0.32 of the mean speed at 160 m to 0.20–0.53 at 80 m (order 3), and in 3D only the 160 m was run (0.15–0.28).
- **3D's depth mean is not 2D's.** At 12380 it is half of it (5.8 for 13.5 cm/s at 160 m, order 3), at the others from 27 % less to 28 % more. Layered water and the log layer's drag for Manning's; not taken apart.

**What it costs.** The whole coast at equal heights, 12 model minutes from the same start: 22,220 elements for 12,182, 2.8 times the element evaluations of the 3D stages and 2.4 times those of the barotropic pass per model second (272 s on three cores for 276 s on one). In 2D it was 2.1 times the time. The first minutes have the shortest steps, so a day's ratio may differ.

**What it does not say.** One tide, water at rest in flat layers at the start, four farms, and a reference that is only 160 m at order 3 (Parked). Whether the current is right is P3.1's.

### F.5 Out of TODO.md (parked, 2026-11-30)

- **F.1** (2026-12-03) `FarmSite` holds one frame: 8 of the 1,088 NYTEK sites with areas have two production units (Grøttingsøy, 12435), and `fiskeridir_site.sh` keeps the one nearest the register position with its lines. Read each unit as its own frame, and the rafts' areas (285 sites) as where the barge is, in place of the point on its first line.
- **F.5** (2026-12-02) The rocks 300–350 m south of the farm's centre (about 8.6778° E, 63.8679° N: lidar islets of a few hundred m² inside the chart's coast and its 10 m contour) sit at the apex where the parent's ebb splits around the farm on the lidar coast. Both meshes drop them (`min_island = 2000` m², `keep_min_island = 2000`), so they stand in the bed only as a 1–10 m shoal at 25–40 m node spacing. A mesh that keeps them (a smaller `keep_min_island` near the farm) would say whether they set where the split lies.
- **F.5** (2026-12-02) Since the pen box takes its parent's raster and the lidar's coast, its own 50 m file (`data/kattholmen_topobathy_50m.tif`) serves only the soundings command's report (`stations.csv`'s raster column; `soundings.csv` holds the depths as sounded): give that command the parent's raster and drop the file from the pen box's inputs.
- **F.5** (2026-12-01) `transport_scaling` on by default for a box nested in a run? Off, the south face's current is 0.04–0.06 m/s under the parent's where the box's bed is shallower or deeper than the parent's at the face (the depth ratio 0.64–2.63 at the faces' nodes on one raster, from two meshes' sampling and the 3D smoothing); on (`transport_scaling = 3`), 0.010 m/s ("Transport scaling" above), with the interior unchanged within the runs' own noise. The user's call: it changes what every nested box takes.
- **F.5** (2026-12-01) The band's columns of a box on another σ-grid are evaluated on the host and uploaded (`gpu/`, as a patch's): a device form (`ParentColumns3D` with the vertical weights on the card) when a nested 3D box's host share shows in a profile. Not measured alone: two boxes shared the card (10.6 min per model hour each).
- **F.5** (2026-12-01) A region's frames make the steps land on them (`OutputSection::landing_interval`): the Kattholmen parent's 2-minute region costs it steps (not measured against a run without the region). Frames interpolated between two steps, as the stations' records are, would lift it; 10-minute frames would do for this tide ("How often").
- **F.5** (2026-12-01) `RunParent` holds every frame's band values in memory (406 frames × 2,196 nodes × 16 levels × 4 fields here, 0.5 GB of host memory in all): a window of frames read as the run advances, for long nested runs.
- **F.5** (2026-12-01) `RunParent`'s dry fill searches the nearest wet slot per dry node-frame (38,635 of 891,576 here), and `examples/nest_check.rs` rebuilds the placement for every window it is asked for (about a minute a call on the pen box): keep the placement, and a per-frame nearest-wet table.
- **F.5** (2026-12-01) `RegionSnapshotWriter::append` (a resumed run) checks the file's node count against the region's, not its elements: a resumed case whose region's box moved to as many elements would append to the old file. `RESUME_MAY_CHANGE` lets `output.region` change.
- **F.5** (2026-12-01) A 2D run's last whole-state frame is not written when the run's end is not a multiple of `interval_minutes` (seen in the gate: 18 frames, not 19); the 3D runner writes it. `src/case/run.rs`, `Output::write`.
- **F.5** (2026-12-01) `tests/case_patch_test.rs` prints the nested patches' record hashes and does not assert them (they depend on the build's float contraction); the claim that the same-mesh path kept its bits rests on comparing the prints of main and the branch on this machine, and on the GPU patch gate.
- **F.5** (2026-12-01) The viewer draws the other run's mesh (`--mesh-of`) and not its field: the parent's speed under the box's, or the difference, would show where a box parts from its parent (`examples/nest_check.rs` has the numbers, `output/nest/speed_maps.py` the plots).
- **F.5** (2026-12-01) A `[mesh.patch]` that cuts away part of an `[[output.region]]`'s box is refused with the region's error (no element in it) rather than writing the part that is left.
- **F.5** Dissolved oxygen in the pen: a passive tracer in `Solution3D` beside T and S (the transport, the Kuzmin limiter and the boundary relaxation are T's and S's), with the fish's consumption as a sink inside each net (biomass from the site's capacity and stocking, a respiration rate of temperature and fish size from the literature), re-aeration at the surface (a piston velocity of the wind), and the open water's profile at the boundary (NorKyst has no O2: a profile from a cruise or a sensor). The flushing times here say how far the pen draws down at slack. Needs the tracers' monotonicity on steep flanks first (above).
- **F.5** A realistic pen, not a cylinder (asked 2026-11-30; the geometry modelled in Blender by the user). The viewer (`viz/src/cages.rs`) draws cylinders; Bevy loads glTF scenes, so a `pen.glb` (metres, origin at the pen's centre on the waterline, glTF's Y up, as Blender's exporter writes it) could replace them, one copy per cage (the browser page that took it is gone). For the flow, what matters of the shape is the net's radius with depth `r(z)`: a cylinder to the sinker tube (≈ 15 m) and a cone to the centre weight (≈ 25–30 m), whose sloping panels the current crosses at an angle. The drag today is one footprint per cage with a per-layer fraction (`net_fraction`), so a radius varying with depth needs the node's coefficient per layer (`CageNode` × level, in `cage_rates` and the GPU's `vertical.rs`); `r(z)` itself can be read off the Blender mesh (the net's vertices binned by depth) into the site file's `cage` line or a `[farm] net_profile`. The collar (two 0.4–0.5 m HDPE pipes), handrail and bird-net poles barely drag; a lice skirt (a tarpaulin to 5–10 m) or a closed pen would, much more than netting.
- **F.5** The fish: their drag and the mixing of a school (measured currents inside stocked pens are slower than in empty ones; the review in Klebert et al. 2013), the circular swimming that sets the pen's own rotation, and the net's bottom panel (left out in both drag forms).
- **F.5** Faster pen runs: the barotropic substeps set the cost (small quads in deep water). A 2D-only pass with the pen's quads on its own level (`barotropic_levels` up to 16 helps only to the stage spreading's 1.5×) or the GPU (`dgcom-gpu run`; the series boundary has the device form).

## Out of TODO.md (2026-11-15)

The triage of 2026-11-15 (`notes/overview.md`) kept in `TODO.md` what is on the path to farm-site currents with a measured error on any coast, and the known defects of the runs made at farm depths. The lines below left it, verbatim. A folded line is part of a line there now (its context). A parked line comes back when a run, a measurement or a user asks for it. A dropped line is not to be done, for the reason after it. New opportunities in this area go under Parked.

### Parked

- **F.5** (2026-12-29, "What a mesh costs at a farm") The four farms on 40 m elements, order 2 (24,400 elements, about 1.5 h on 4 cores): does 33737's and 12385's hourly current settle? And the same with the case's bed taken from the 80 m mesh's nodes, which tells the bed's part from the flow's.
- **F.5** (2026-12-29, "The same in 3D") The four farms in 3D on 80 m elements (`farmA`'s third mesh; 2.4 h for 12 h on 4 cores): is 160 m at order 3 a fair reference, and do the 2D model's swings within the hour (0.2–0.5 of the mean speed at 80 m) come in 3D? The refined mesh's score rests on it.
- **F.1** (2026-12-25, not tried; since 2026-12-26 `analysis::CableNet` solves the moorings' network by its own iteration, "The farm on its moorings", so for those this would be a second opinion on the answer and its uniqueness, and the nets are what is left) The still shape of nets and moorings as a convex problem: threads that only pull, `|x_i − x_j| ≤ l_ij`, under given weights and drag, minimise a linear energy, a second-order cone program with one answer and the tensions as its multipliers. The drag's dependence on the shape is an outer loop, and the sinker tube, which also pushes and bends, a rigid ring. It would replace the dynamic relaxation of `scripts/blender/net_motion.py` where only the equilibrium is wanted, the frame on its certificate's lines included (`TODO.md` F.1).
- **F.1** One command for a farm's runs (`dgcom farm --run`, or a case's `[[variant]]` list): the open, control and caged runs are three commands today, each building the same mesh, bed and nesting columns. Branches from one open run (`--resume`) share the spin-up but not the set-up.
- **F.1** A list of controls in `[farm.report]` (`control` takes one run today), whose spread is the floor of the next line.
- **F.1** A spread for the wake's floor: two 10 % controls (`farm_control=0.1`, `solidity=0.06`) differ by 10–20 % in wake area and 2× in residual change, so test the cage effect against several controls (different F or start times), not one, in runs longer than ≈ 6 h (within 6 h of a branch the 10 % control responds linearly, 0.13–0.19 of the cages).
- **F.1** Kattholmen in 3D, the 6 h branches with the 10 % control (`output/kattholmen_3d/branches.ps1`, ≈ 6 h wall on 12 threads each): only a 2 h branch without a control has run (cages 0.82 inside the nets, wake inside the frame; `notes/farm.md`).
- **F.1** Rerun Kattholmen when the island lee is settled (P3.1): at ν = 0.1 (with or without Smagorinsky) the farm's current is 0.08–0.09 m/s mean, 0.26–0.32 at most (0.04 at ν = 1), and the NorKyst point's M2 0.08–0.13 m/s against NorKyst's 0.25, 60–90° off in phase at every ν.
- **F.1** Net-made wake TKE (`P = Σ λ_l |u_l|²`) as a source in GLS's `k` and `ψ` per caged layer (Beudin et al. 2017, `c_ψ4`).
- **F.1** Compare the cage wake with a farm survey or flume data before trusting the default a = 4/(πR) (Løland's r = 1 − 0.46 C_d is left to the resolved flow).
- **F.1** Angle dependence C_d(θ) and the lift term, for square cages in oblique flow.
- **F.1** The sinker tube's drag (32 m² of a pen's 1,244) and the cone's own funnel are not in the cage drag; with them the formula would be 3–5 % larger at low speed and right in sheared currents (`cage.rs`, `NetBuild`).
- **F.1 / P1.3** (2026-12-27) A farm's loads from a 3D run on two beds (`[bathymetry.slopes_3d] layers_only`). Its snapshots hold the layers' currents, κ = D/D′ times the flow's (D deep on the flow's bed, D′ on the layers'), and a load goes as the square: in a small channel, a farm over 33 m with its layers on 43 m, the mean drag in `dgcom farm` is 0.61 of the run's on one bed. On the nested Frøya box, where the flow's bed is 30–150 m deep, κ² is off by more than a fifth over 52 % of the area (10, 50 and 90 %: 0.66, 1.02, 2.50). So `dgcom farm` refuses `[farm.moorings]` there and its report says whose currents it reads. With the flow's bed (or κ) in the snapshot file the loads are right, `ρ D Σ λ(u/κ) u/κ`; the drag inside the run is on the flow's own speed already (`Hydrostatic3D::cage_rates_into`). The same bed in the file is what "Read the layers' water on the flow's bed" (`notes/geometry-mesh.md`, Parked) needs.
- **F.1** Waves on the moorings: the largest load of an exposed site is the waves', and `FarmMoorings` has the current alone. The spectral wave model gives H_s and T_p at the farm; the simplest addition is a quasi-static amplitude per line from the collars' motion, the honest one a time-domain model of the network.
- **F.1** The feed raft on its own lines (`mooring … raft` in the site file) and the drag on the ropes: 1–2 % of the nets' for the ropes; the raft hangs beside the frame and does not load it.
- **F.1** The viewer and Blender could move the frame and cages by `farm_mooring_series.csv` and colour the lines by their tension.
- **F.5** `NetExchange` counts the still cylinder's inflow and volume; at 0.5 m/s a pen keeps 0.70 of it. `net_reach_in` at the pen's centre gives the share it reaches.

### Dropped

- **F.1** 3D particles from the cages in `froya_real_data` (`particles=` is the 2D tide's only): larvae in the surface layer at a real site (`ParticleTracker3D`, as in `farm_3d`). *(Dropped 2026-11-15: `froya_real_data` retires; particles go into case files (F.2).)*
- **F.1** Let a stopped farm branch continue: `farm_runs` (`froya_real_data`) gives the open, control and caged sub-runs one `resume=` and starts the comparison window at the restart's time, so their own `restart_hours=` files (`<output>/no_cages/froya.restart`, …) cannot continue them; resume each sub-run from its own file and keep the window from the branch's start (a 3D branch is ≈ 6 h of wall time, lost whole in a reboot or a memory reap, 2026-11-04). *(Dropped 2026-11-15: `froya_real_data`'s restarts retire with it; case runs resume bit for bit (2026-11-08).)*
- **F.1** Low priority: a sparse layer-drag buffer over `CageDrag2D::nodes` (`ModeSplitIntegrator` `layer_drag_rate` is dense and zeroed every step by `Hydrostatic3D::layer_drag_into`). *(Dropped 2026-11-15: low priority, as the line says.)*
- **F.1** Low priority: drag on the feed raft and mooring lines (read by `io::farm_site`, not modelled). *(Dropped 2026-11-15: low priority, as the line says.)*
- **F.1** Not worth it at farm steps: make the explicit `G` shear part of the 3D cage (and bottom) drag consistent with the implicit pass; at λΔt ≥ 10 it reverses stopped flow by < 1 % (keep λΔt ≲ 5). *(Dropped 2026-11-15: as the line says.)*
