# Architecture

A DG (Discontinuous Galerkin) solver for coastal ocean modeling, validated first
on the Norwegian coast (Frøya, Bodø): a
2D barotropic SWE model (well-balanced split-form DGSEM with wetting and
drying, characteristic open boundaries, NorKyst nesting, local time stepping),
a ROMS-style 3D layer (2D DG horizontal × finite-difference vertical, sigma
coordinates, mode splitting), a spectral wave model and Lagrangian particle
tracking, aimed at currents, waves and sea-lice dispersion around salmon farms.

This document describes what exists and how it fits together. Open work is in
`TODO.md`, with its context in `notes/`; verified accuracy is in
`docs/accuracy.md`. The 2026-09-25 review that set the current direction is
`notes/review-2026-09-25.md`.

## Design Philosophy

**Evolve, don't over-engineer.** Start concrete, abstract when patterns emerge.

| Principle | Approach |
|-----------|----------|
| Single crate (for now) | 19 modules, ~127k lines; the crate is `dgcom` (2026-11-07); splitting the DG core from the ocean model into a workspace is the likely end state (TODO P6) |
| Concrete first | `Mesh1D`, `Mesh2D`; generic traits (`Integrable`, `SourceTerm2D`) added once 2+ implementations existed |
| faer for LA | Dense element-local operators; QR/SVD available for least-squares (harmonic analysis) |
| f64 everywhere | Coastal stability requires double precision |
| Norwegian coast first | Fjords, tides, wetting/drying, tuned on Frøya and Bodø; any coastal domain from a case file next (TODO P8) |

## Module Structure (current)

```
src/
├── lib.rs            # Public API, re-exports (oversized — TODO P6)
├── types/            # Newtypes: indices, bounds, physical (Depth, Sigma), sides
├── math.rs           # exp, ln, pow, hypot in plain IEEE arithmetic (fdlibm's):
│                     # the same bits on every platform and in the GPU kernels;
│                     # the 3D column physics (GLS, drags, shortwave) uses them
│
│  # ---- DG core (dimension/equation-agnostic) ----
├── polynomial/       # Legendre P_n, GLL nodes/weights (1D + tensor-product 2D)
├── basis/            # Vandermonde matrices, nodal<->modal (1D + 2D)
├── operators/        # Dr/Ds, mass, LIFT, GeometricFactors2D (per-node
│                     # isoparametric), MeshTransfer2D between meshes
├── mesh/
│   ├── core/         # Mesh1D, Mesh2D (quads), Mesh2DBuilder, PointLocator2D
│   ├── data/         # Bathymetry and what it keeps of its data (volume or
│   │                 # conveyance; the bed on which a tide changes least),
│   │                 # land mask, boundary tags
│   ├── io/           # Gmsh MSH 4.1 (ASCII/binary) + 2.2 reader, 2.2 writer
│   └── traits/       # Mesh traits, Point
├── flux/             # Upwind, Lax-Friedrichs, 1D Roe/HLL; 2D SWE HLL and HLLC;
│                     # entropy-conservative/-stable SWE fluxes (Wintermeyer)
│
│  # ---- Equations & physics ----
├── equations/        # ConservationLaw trait; advection 1D/2D, SWE 1D/2D, UNESCO EOS
├── source/           # SourceTerm1D/2D traits; Coriolis, friction, wind, tidal
│                     # potential, viscosity, bathymetry, sponge; net-cage drag
│                     # (point-implicit); gridded weather-model wind + pressure
│                     # (split for 3D: wind to the columns); rivers as volume
│                     # sources (2D source term; 3D via the mode splitter, with
│                     # a vertical profile and the river water's T/S)
├── boundary/         # CharacteristicOBC + external-state providers (still
│                     # water, harmonic tide, tidal atlas, NorKyst nesting with
│                     # relaxation band, inverse barometer), reflective,
│                     # clamped tidal, discharge, multi-BC dispatch
│
│  # ---- Solver ----
├── solver/
│   ├── state/        # DGSolution1D/2D, SWESolution2D (SoA), Solution3D
│   ├── core/         # Solution containers; element-block loops of the 3D
│   │                 # kernels (blocks.rs: parallel with `parallel`, bit-
│   │                 # identical to serial; thread-local scratch pool)
│   ├── rhs/          # RHS kernels: scalar/SWE 1D/2D (well-balanced
│   │                 # split form), diffusion (BR1), 3D advection,
│   │                 # 3D layer transports (Ω and inventory-form tracers,
│   │                 # corrected to the barotropic DU_avg2; vertical
│   │                 # advection upwind/centred/Akima/TVD/limited Akima,
│   │                 # end layers bounded by their extrapolated gradient),
│   │                 # (split-form horizontal tracer and momentum
│   │                 # advection, MomentumAdvectionForm; the cells below
│   │                 # the beds beside them held to their stencil's
│   │                 # range: lone_cells.rs), baroclinic
│   │                 # PGF (σ-pairs or constant depth, balanced reference),
│   │                 # 3D horizontal viscosity of the shear
│   │                 # (BR1 per layer, constant + Smagorinsky),
│   │                 # 3D RHS assembly (momentum / transport parts)
│   ├── limiters/     # Zhang-Shu positivity, Kuzmin/TVB slope limiters (SWE, 3D tracers)
│   ├── algorithms/   # Wetting/drying, tridiagonal (Thomas) solve
│   ├── simd/         # fearless_simd kernels of the Standard formulation
│   ├── diagnostics/  # Runtime diagnostics (2D conservation); 3D potential
│   │                 # and reference potential energy (PotentialEnergy3D:
│   │                 # spurious mixing, Ilıcak et al. 2012)
│   ├── probe.rs      # Probe2D: the DG solution at a point (stations)
│   └── water_column.rs # WaterColumn: a 3D run at a point, from its water alone
├── time/             # Integrable + TimeIntegrator traits, generic SSPRK3, SSPRK43,
│                     # multirate (local time stepping, Multirate<B>),
│                     # mode_split (barotropic subcycling, on the layers' bed
│                     # or on one of its own)
│
│  # ---- 3D vertical layer ----
├── vertical/         # SigmaGrid, ROMS Vstretching=4 (the cases' grid) / Song-Haidvogel
├── physics/          # PhysicsModule trait, SWEPhysics2D(+builder),
│                     # Hydrostatic3D, vertical mixing (GLS k-ε/k-ω/generic
│                     # with wave breaking and Charnock roughness, its k, ψ
│                     # advected over the w-cells,
│                     # Pacanowski–Philander)/diffusion/velocity,
│                     # quadratic bottom drag (constant or log-layer C_d),
│                     # net-cage drag per layer (cage_drag),
│                     # per-column surface stress (SurfaceStress3D) and
│                     # heat/freshwater fluxes (SurfaceFluxes3D; COARE 3.5
│                     # bulk formulae and Jerlov absorption in air_sea), EOS
│
│  # ---- Application layer ----
├── tides/            # Tidal astronomy: Doodson/Schureman V₀, nodal f and u;
│                     # admittance inference of minor constituents
├── simulation/       # Simulation (2D) and Simulation3D on one time loop
│                     # (time_loop.rs: landing, callbacks, stopping)
├── waves/            # Spectral wind waves (F.4): action balance per (σ, θ)
│                     # component on the DG mesh (WaveModel2D: DG propagation,
│                     # refraction, current frequency shift), dispersion,
│                     # SpectralGrid (JONSWAP, H_s/T_p/direction, Stokes drift,
│                     # radiation stress), sources (Komen wind/whitecapping,
│                     # DIA quadruplets, bed friction, breaking, tail, limiter),
│                     # StokesDriftField for the particles
├── particles/        # Lagrangian tracking: RK4 on the DG velocity, random
│                     # walk, face-by-face walk with wall reflection, exits;
│                     # 3D: σ-levels, Visser's vertical walk, sinking/settling;
│                     # behaviour (swimming salmon-lice larvae, clear-sky light);
│                     # the waves' Stokes drift added to any flow (stokes.rs);
│                     # a finished run's snapshots as the flow (velocity_snapshot.rs);
│                     # site-to-site connectivity: exposure in contact zones,
│                     # matrix per release group, spread across seeds
│                     # (connectivity.rs)
├── case/             # Case files (TOML/JSON, strict serde schema) built into
│                     # a 2D run; cli.rs is `dgcom` (src/bin/dgcom.rs; gpu/'s
│                     # dgcom-gpu with CUDA for `[compute] device`, P2.7)
├── io/               # NetCDF output; parent-ocean and weather-model readers
│                     # on lon/lat grids (GeoGrid, FieldSeries); VTK, GeoTIFF
│                     # bathymetry, GSHHS coastline, projections, observations;
│                     # snapshot files for replay; 2D and 3D restart files (restart.rs)
└── analysis/         # Harmonic (tidal) analysis, tidal current ellipses,
                      # skill metrics, tide gauge (and a nested run's parent
                      # there), ADCP, stability monitoring, a fish farm's
                      # current, drag and wake (farm_wake.rs) and its moorings
                      # (farm_moorings.rs, on a network of cables, cable_net.rs)
```

Layering intent (dependencies point up this list): `types` → DG core →
equations/physics → solver → simulation/io/analysis. The io/boundary modules
are the adapter edge; the DG core must stay free of I/O and feature flags
(`netcdf`, `parallel`, `simd` gate adapters and kernels, not math).

## Status by Layer

Summary as of 2026-10-10; the details and open items are in `notes/` and `TODO.md`.

| Layer | State |
|-------|-------|
| 1D/2D DG core | Solid operators/fluxes/SSP-RK3: verified convergence (P1–P5 1D, P1–P3 2D), machine-precision conservation. Open: nonlinear convergence with bathymetry on curved meshes (P1.7) |
| Well-balancing, wet/dry | Split forms (`SWEFormulation2D::EntropyStable`, and `WetDry` with second-order shoreline subcells on the GLL lines that have a shallow node, the wet/dry default) are well-balanced for any nodal bathymetry with exact mass conservation; lake at rest over the real Frøya bed holds to 1.5e-10 m/s. Open: η-based limiting, dry-front lag (P1.2) |
| Geometry | General straight-sided quadrilaterals in 2D and 3D (per-node isoparametric factors, free-stream preserving and well-balanced); all-quad Gmsh MSH 4.1/2.2 meshes, a coastline-fitted Frøya mesh (`docs/gmsh-meshes.md`). Open: triangles, curved faces, CSR; the stratified rest state over unsmoothed cliffs holds on the fixtures about a reference profile, the full-mesh check is open (P1.3) |
| Time integration | Generic `SSPRK3`/`SSPRK43` over `Integrable`, fused per-element stages, local time stepping (`MultirateSSPRK3`) |
| Mode splitting | One filtered barotropic pass per step, second-order slow coupling, and the DU_avg2 transport for 3D continuity (P4.1). Open: a `rufrc`-style G, the forward-backward fast mode |
| 3D physics | Sigma grid, tridiagonal and implicit diffusion solid; mode splitting gated (P4.1); tracers constancy-preserving and conservative in inventory form, with layer fluxes and Ω consistent with the barotropic transport (P4.2); PGF from pairwise pressure differences, σ-pairs (consistent in energy with the split-form tracer advection, so a stratified fluid at rest over a seamount stays at rest) or at constant depth, both exact for constant N² at rest on any slope, the σ form's error at rest taken back by a balanced reference state, face jumps lifted (P4.3, P4.6); about a reference stratification (`Hydrostatic3D::with_reference_profile`, a stratified run's default) the force is the anomaly's and the tracers' advection of the reference its adjoint, so that their exchange of pseudo-energy about rest is exact with the layers' central fluxes over any bed (the fixtures hold at rest over unsmoothed cliffs and shores), with the step bounded by `N |∇_σ z|` (P1.3, `docs/stratified-rest-over-steep-beds.md`); with `Hydrostatic3D::with_first_order_shore_flux` (off by default) the barotropic pass moves the elements with a thin column on subcells that are first order in the departure from rest, whose exchange with the free surface is skew about rest, and the stratification's depth-mean force is that flux's adjoint, which holds a steep shore element of the Frøya coastline that grew at rest otherwise (P1.3); with `Hydrostatic3D::with_equal_heights` (off by default; the device runs it and the shore flux too, to the CPU's bits: `notes/gpu.md`) the pairs' fluxes are taken at equal heights for a bed that is not smoothed: routes of hops and climbs in the force, the reference's advection and the tracers' transport, between an element's nodes and on a shore element's own subcell interfaces, the 2D face flux dissipating the jump of the whole depth-mean pressure, a thin column's interfaces and the tracer limiter's columns at equal heights (P1.3, `docs/stratified-rest-over-steep-beds.md`, "Pairs at equal heights"); a horizontal Kuzmin tracer limiter that leaves a stratified fluid at rest over slopes (bounds at each node's height from a 3D vertex patch, the departure from the element's own column scaled, an optional reference profile for curved stratification; P4.6); 3D wetting and drying (thin columns, whose tracers stay within the range of the water that reaches them: the donor's value on a subcell interface beside a thin column, a film cell that loses more than its water in a stage carried with its neighbours, an element's nodal residual moving its tracer with its water; `solver::rhs::merged_cells`, P4.5); quadratic bottom drag, implicit in the pass and the vertical solve (P4.4); net-cage drag on the layers a net reaches, treated like the bottom drag (F.1); open boundaries with the interior's layer profile and extrapolated 3D velocity (P4.2); Akima/TVD vertical advection, split-form (kinetic-energy preserving) momentum advection that holds a sharp interface without viscosity, and horizontal viscosity of the shear, whose spurious mixing (the reference potential energy's growth) is set by the grid Reynolds number (P4.5); GLS turbulence per column, gated by Kato–Phillips entrainment and the open-channel log layer, with Craig & Banner wave breaking gated by the shear-free layer, and advected by the 3D flow over the w-cells, constancy-preserving (P4.4); a surface stress per column (`SurfaceStress3D`: gridded weather-model wind, analytic fields); surface heat and freshwater fluxes per column (`SurfaceFluxes3D`: the COARE 3.5 bulk formulae on a weather model's fields, the shortwave absorbed with depth by a Jerlov water type, conservative to round-off; P4.4); rivers as volume sources with their own T/S, constancy-preserving (P1.6/P5.1), gated by an estuarine circulation in an idealised fjord (P4.6). Open: the 3D items of P4.2–P4.6 |
| Boundaries/nesting | One characteristic OBC (`CharacteristicOBC` + external-state providers), NorKyst boundary tides from a harmonic atlas corrected to the gauges, `ModelClock`; 2D and 3D NorKyst nesting with a relaxation band; gridded MET Nordic/MEPS wind and pressure. Open: a real NorKyst 3D nested run (P1.5) |
| Waves | Spectral action balance on the DG mesh (F.4): DIA, implicit refraction and frequency shifting, a depth limit, MET Norway boundary spectra, coupled to the currents on a mesh of its own (radiation stress or dissipation force, Stokes drift, bed stress, GLS roughness) |
| Particles | 2D and 3D tracking on the DG velocity, random walks, salmon-lice behaviour, site-to-site connectivity (F.2); in case files at a depth or with the depth mean, from the run's snapshots (`[particles]`, `dgcom track`) |
| Fish farms | Net-cage drag in 2D and on the 3D layers the nets reach, over a cage's footprint or on a band astride its net, which the current lifts (`[farm]`); the current at the farm, the drag on it and its wake against a run without the cages, with a control's noise floor, from the runs' snapshots (`[farm.report]`, `dgcom farm`; F.1); the tension of its anchor lines and how far it gives in that current, static and without waves (`[farm.moorings]`) |
| Validation | Mausund gauge, 15 days on the coastline mesh: RSS 3.37 cm over the main constituents (NorKyst 14 cm). Open: M2 gain, weak overtides, a month-long run, observed currents, the ROMS cost benchmark (P3) |
| Performance | SoA + rayon, local time stepping, SSP-RK(4,3), the split form batched across elements with fearless_simd. The speed claim against ROMS is unproven (P3.2); the cost levers are in P2 |
| GPU | Starting (P2.7, `notes/gpu.md`): CUDA first, kernels in Rust with NVIDIA's cuda-oxide over pointwise physics shared with the CPU kernels; the Burn prototype is deleted |

## What NOT to Do

1. **Don't break convergence or conservation** — any spatial/temporal change
   must keep the convergence and conservation tests passing.
2. **Don't allocate in the RHS** — and don't add new APIs shaped
   `fn rhs(&state) -> State`; use write-into signatures.
3. **Don't copy the pointwise physics** — the split form's fluxes and
   reconstruction are written once, generic over `types::Lane`: the scalar
   kernel and the GPU kernels (P2.7, `notes/gpu.md`) instantiate them with
   `f64`, the SIMD batch with `f64x8`. A kernel for a new target keeps its
   own loops and reads, and calls these.
4. **Don't add another hand-rolled integrator or run loop** — implement
   `Integrable` and use `SSPRK3`/`Simulation`.
5. **Don't preserve backwards compatibility** — pre-1.0, no external
   consumers: rename/delete cleanly and fix call sites in the same change.

## Testing Strategy

Four tiers, mandatory for new discretizations in 2D and 3D (the 3D gates
are listed in `notes/3d-validation.md`):

1. **Unit**: operator exactness on polynomials, flux consistency.
2. **Convergence**: observed order ≥ N+1 on smooth solutions, multiple
   resolutions (`tests/convergence_test.rs`).
3. **Conservation**: mass/momentum to machine precision on periodic domains,
   including long-time (50+ period) runs.
4. **Physics regression**: lake-at-rest (must use non-trivial bathymetry),
   dam-break vs exact Riemann, dynamic wet/dry (Ritter dry dam break and
   Thacker bowl in `tests/wet_dry_2d_test.rs`),
   stratified lake-at-rest and seamount for the 3D PGF
   (`src/solver/rhs/baroclinic.rs`, `src/simulation/simulation_3d.rs`).
