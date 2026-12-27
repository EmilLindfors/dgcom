# Accuracy Verification

This document records the verified numerical accuracy of the DG solver.

## Convergence Rates

The DG method achieves (N+1) order accuracy for polynomial order N with smooth solutions.

### Advection Equation: `du/dt + a*du/dx = 0`

Test configuration:
- Domain: [0, 2]
- Initial condition: `sin(πx)`
- Boundary: Dirichlet inflow (exact solution)
- Time integration: SSP-RK3 with time-aware BC evaluation

| Order | Expected | Observed | Test Parameters |
|-------|----------|----------|-----------------|
| P1    | 2.0      | 1.99     | n=[10,20,40,80], t=0.5, CFL=0.3 |
| P3    | 4.0      | 4.00     | n=[5,10,20,40], t=0.5, CFL=0.3 |
| P5    | 6.0      | 5.89     | n=[3,6,12,24], t=0.1, CFL=0.05 |

### Detailed Results

**P1 (2nd order)**
```
n= 10: error=1.22e-1
n= 20: error=3.39e-2, ratio=3.59, order=1.84
n= 40: error=8.76e-3, ratio=3.87, order=1.95
n= 80: error=2.21e-3, ratio=3.97, order=1.99
```

**P3 (4th order)**
```
n=  5: error=2.35e-3
n= 10: error=1.58e-4, ratio=14.82, order=3.89
n= 20: error=9.70e-6, ratio=16.32, order=4.03
n= 40: error=6.08e-7, ratio=15.96, order=4.00
```

**P5 (6th order)**
```
n=  3: error=1.32e-4
n=  6: error=2.79e-6, ratio=47.15, order=5.56
n= 12: error=3.86e-8, ratio=72.28, order=6.18
n= 24: error=6.52e-10, ratio=59.18, order=5.89
```

## Operator Accuracy

### Differentiation Matrix
- Exactly differentiates polynomials up to degree N
- Verified for orders 1-5

### Quadrature (Gauss-Lobatto)
- Exact for polynomials up to degree 2N-1
- Verified for orders 1-10

### Vandermonde Matrix
- Condition number acceptable for orders ≤ 10
- Nodal-modal roundtrip error < 1e-12

## Known Limitations

### Time Integration
- SSP-RK3 and SSP-RK(4,3) are 3rd order in time (`integrator::tests::test_ssp_schemes_converge_at_third_order`); multirate (local time stepping) is 2nd order across level interfaces, measured 2.4–2.8 against the global solution
- The stage combinations keep a conserved total: their weights sum to one exactly since 2026-12-10 (`integrator::tests::test_ssp_combinations_keep_a_conserved_total`: 0 over 200,000 steps of two exchanging boxes; −1.05e-11 of the total with `fl(⅓)` beside `fl(⅔)`, the weights before)
- For high spatial orders (P5+), temporal error can dominate on fine meshes
- Mitigation: Use smaller CFL or shorter integration times for P5+ tests

### Boundary Conditions
- Time-dependent BCs keep the order only at the stages' own times, which `TimeIntegrator::step` passes to the RHS; an RHS that evaluates them at the step's start degrades convergence to ~1st order

## Running Convergence Tests

```bash
# Run all convergence tests with output
cargo test --test convergence_test -- --nocapture

# Run specific order test
cargo test test_convergence_p3 -- --nocapture
```

## Example Accuracy

Running the advection example (`cargo run --example advection_1d`):

| Configuration | Final L2 Error | Final L∞ Error |
|--------------|----------------|----------------|
| P3, 20 elem, t=1.0 | 9.88e-6 | 2.72e-5 |

---

## 2D Advection Equation

Test configuration:
- Domain: [0, 1] × [0, 1] (periodic)
- Velocity: (1, 1) (diagonal advection)
- Initial condition: `sin(2πx) * sin(2πy)`
- Time integration: SSP-RK3
- Mesh: uniform quadrilaterals

### Convergence Rates

| Order | Expected | Observed | Test Parameters |
|-------|----------|----------|-----------------|
| P2    | 3.0      | 2.98     | n=[4,8,16,32]×[4,8,16,32], t=0.1, CFL=0.3 |
| P3    | 4.0      | 4.00     | n=[4,8,16,32]×[4,8,16,32], t=0.1, CFL=0.3 |

### Detailed Results

**P2 (3rd order)**
```
4×4:   error=6.45e-3
8×8:   error=8.88e-4, ratio=7.27, order=2.86
16×16: error=1.14e-4, ratio=7.79, order=2.96
32×32: error=1.44e-5, ratio=7.92, order=2.98
```

**P3 (4th order)**
```
4×4:   error=5.43e-4
8×8:   error=3.53e-5, ratio=15.4, order=3.94
16×16: error=2.21e-6, ratio=16.0, order=4.00
32×32: error=1.38e-7, ratio=16.0, order=4.00
```

---

## 2D Shallow Water Equations

### Well-Balanced Property (Lake-at-Rest)

Test configuration:
- Domain: [0, 10] × [0, 10]
- Initial condition: h = 5.0, u = v = 0
- Boundary: Reflective
- Bathymetry: flat (B = 0)

| Order | Max RHS Residual | Mass Conservation |
|-------|------------------|-------------------|
| P2    | < 1e-10          | exact (periodic)  |
| P3    | < 1e-10          | exact (periodic)  |

The lake-at-rest state is preserved to machine precision.

### Conservation Properties

For periodic domains without source terms:

| Property | Conservation Error |
|----------|-------------------|
| Mass (h) | < 1e-11 (relative) |
| X-momentum (hu) | < 1e-10 |
| Y-momentum (hv) | < 1e-10 |

### Well-Balancing with Variable Bathymetry

Periodic 20 km domain (12×12), B = −200 + 150·sin(2πx/L)·cos(2πy/L) m, η = 0.3 m.
Beds: smooth nodal (degree ≥ p), cell-averaged (jumps at every face), and
rough (smooth + ±15 m per-node noise). Also on a walled 8×5 domain.

| Formulation | Bathymetry | Max \|d(hu)/dt\| at lake-at-rest (m²/s²) |
|-------------|------------|--------------------------------------|
| Split form (every formulation) | smooth / cell-averaged / rough, P1–P4 | ≤ 4e-12 |

A collocated form with the slope as a source term is balanced only for beds of
degree ≤ p/2 (2.5 m²/s² on the smooth bed at P2); it was deleted 2026-12-24.

Mass conservation (slope-correlated flow, all beds): relative d(mass)/dt
≤ 6e-20.

### Entropy-Stable Split Form (Wintermeyer et al. 2017)

`SWEFormulation2D::EntropyStable` / `EntropyConservative` (flux differencing
with the Wintermeyer two-point flux, collocated bed source, interface bed term
½g h⁻[[B]]). Discrete entropy rate ∫ w·dq/dt on periodic and walled domains:

| Formulation | Relative entropy rate |
|-------------|-----------------------|
| EntropyConservative | ≤ 3e-14 (round-off) |
| EntropyStable | < 0 whenever (η, u, v) jump across faces |

Nonlinear manufactured solution over variable bathymetry on [0, √2]²
(H = 7 + cos(2π√2 x)·sin(2π√2 y)·cos(2πt), b = 2 + ½ sin(√2πx) + ½ sin(√2πy),
(u, v) = (½, 3/2)), t = 0.1, L2 error in h:

| Order | 4×4 | 8×8 | 16×16 | Observed order |
|-------|-----|-----|-------|----------------|
| P2 | 2.64e-1 | 3.94e-2 | 4.74e-3 | 3.06 |
| P3 | 3.98e-2 | 3.17e-3 | 1.98e-4 | 4.00 |

### General (Non-Parallelogram) Quadrilaterals

Coastline-fitted meshes consist of general quadrilaterals, whose bilinear map
has a Jacobian that varies over the element. `GeometricFactors2D` stores the
metric at every node, and the 2D kernels use the conservative (divergence)
form, the curvilinear split form of Wintermeyer et al. (2017), and subcell
interface metrics that telescope the flux-differencing term. Test meshes: the
vertices of a periodic mesh moved by a smooth periodic field (bilinear term
≈ 10 % of the element size; `tests/curvilinear_2d_test.rs`,
`tests/convergence_test.rs`).

| Property (distorted periodic mesh, P1–P4) | Result |
|-------------------------------------------|--------|
| Discrete metric identities D_r(J r_x) + D_s(J s_x) = 0 | < 1e-13 (P1–P5) |
| Uniform flow (free stream), all formulations incl. forced subcells | < 1e-12 of g h²/Δx |
| Lake at rest, rough face-discontinuous bed, split forms and subcells | < 1e-11 of the bed forcing |
| Lake at rest across shorelines (`WetDry`) | < 1e-11 of the bed forcing |
| Mass rate, all formulations; momentum rate on a flat bed | < 1e-12 relative |
| Entropy rate, `EntropyConservative` / `EntropyStable` | < 1e-11 relative / ≤ 0 |
| Viscous momentum | < 1e-11 relative |

Convergence on the distorted meshes (8 → 16 elements per side):

| Case | Observed order |
|------|----------------|
| 2D advection P2 / P3 | 2.80 / 3.88 |
| SWE manufactured, `EntropyStable` P1 / P2 / P3, depth (momentum) | 2.24 / 2.95 / 3.88 (1.92 / 3.24 / 3.78) |
| SWE manufactured, `WetDry` fully wet P1 / P2 / P3, depth (momentum) | 2.19 / 2.86 / 3.91 (2.09 / 3.41 / 3.93) |
| SWE manufactured, `WetDry` subcells forced P1 / P2 / P3 | 1.92 / 1.74 / 1.86 (P2 16 → 32: 1.91; uniform mesh 1.90) |

Those meshes are distorted by a smooth field, so their elements approach
parallelograms under refinement. **A mesh generator's do not, and there the
order is N, not N + 1** (advection has reached it at these resolutions, the
split forms are falling towards it): each vertex moved at random by up to 0.15 of an
element's side, afresh on every mesh (`test_convergence_on_jittered_elements`,
`notes/2d-numerics.md` "Order N on a generated mesh"):

| Jittered elements | Observed orders, 4 → 8 → 16 → 32 |
|------|----------------|
| 2D advection P1 | 1.17, 1.20, 1.08 |
| 2D advection P2 | 2.35, 2.28, 2.07 |
| SWE manufactured, `WetDry` P1, depth (momentum) | 2.50, 2.01, 1.84 (1.96, 1.70, 1.71) |
| SWE manufactured, `WetDry` P2, depth (momentum) | 2.79, 2.85, 2.71 (3.30, 3.03, 2.50) |

At 32 elements a side `EntropyStable`'s P2 error is 1.5 times the squares' in
depth and 3.5 times in momentum.

#### 3D on general quadrilaterals

`tests/curvilinear_3d_test.rs`, on meshes distorted by a smooth field plus a
checkerboard jitter of 0.1 element (every element a general quadrilateral,
and not asymptotically parallelograms: the jitter scales with the element).
The 3D divergences take the 2D module's metric form (`MetricForm::Averaged`);
the pressure gradient its adjoint. The conservative form is tested beside it.

| Property | Result |
|----------|--------|
| Constant N² at rest over a seamount, both PGF forms and metrics, P1–P4 | ≤ 7.8e-15 m/s² |
| Tilted η (full PGF = −g∇η); linear ρ(x, y) over a flat bed | 9.7e-16 m/s² each (of 1e-3, 1e-4) |
| Net PGF force over level σ-surfaces, rough ρ (periodic) | ≤ 5.3e-17 of Σ\|F\| |
| Stratified seamount at rest, 36 h, Kuzmin limiter (6 × 6 P2, 10 levels) | 3.6e-11 m/s (rectangles: 7.9e-11) |
| A pycnocline at rest about its reference profile over steps of the bed that are not smoothed, each inside one 1 km element, 48 h (15 → 300 m, 0.5 m beside 150 m, land beside 300 m, 15 → 60 m) | ≤ 1e-11 m/s (`docs/stratified-rest-over-steep-beds.md`) |
| The pseudo-energy's exchange about a reference: the force's work against the available potential energy's rate, any transports, distorted elements, a shore element | 1e-11 of its terms |
| The pseudo-energy of a random departure from rest over the 15 → 300 m cliff | falls at every step (96 h) |
| The 2D wet/dry subcells that reconstruct the bed alone, about lake at rest with shorelines: the rate of `½ Σ wJ (h|u|² + g δη²)` against minus the leading jump terms (P1 to P3, smooth and rough beds, including fully wet subcell elements) | 7 digits (the control with limited slopes differs from that sum by 0.13 to 3.0 %) |
| [Tidal channel](../notes/geometry-mesh.md#tidal-transport-across-a-shoal), P2, 0.5 and 1.5 m over the shoal, 3D with both shore switches against 2D | 97.5–97.7 % of 2D's RMS transport at a 1 h period, 56.9–62.1 % at 12.42 h with an early reversal |
| [The same channel](../notes/geometry-mesh.md#under-stratification-and-beside-dry-nodes) with `ShoreScheme::ShallowLines` (2026-12-18, the default since 2026-12-27; CPU): the signed transport over 12.42 h against the mesh refined three times | 7.9 % and 9.7 % off the refined 2D run (83.6 % with the whole elements on the subcells); 5.6 % and 7.7 % since the element faces take HLLC (2026-12-23; the rest of this row and the row above are from before it); under a summer pycnocline, 1.5 m crest, 14 to 21 % off the refined stratified runs (63 to 67 %); past an island 16.6 % (97.8 %; the 2D model on the same mesh 94.1 %, and 33 % since it keeps the flux differencing beside dry nodes too, 2026-12-23). Under the pycnocline T leaves its start's range by at most 0.06 °C (0.52 °C on the mesh refined twice until 2026-12-24, when every hop of the shore routes into another level was limited) |
| A steep shore element of the Frøya coastline bed that is not smoothed (the 2926 patch) with `ShoreScheme::FirstOrder`: the pseudo-energy of a random departure | falls at every step (96 h in 5 s steps and 600 h in 60 s steps, at a thin depth of 0.1 m and of 1 m); with `ShoreScheme::State` it grew, e-folding 2.1 h, until the element faces stopped damping the shear at the surface waves' speed (2026-12-23): it falls at every step for 36 h, to 0.215 |
| The 1800 s map of that patch with the switch, 150 vectors, thin depths of 0.1, 0.3, 0.5, 0.7 and 1 m: the leading Ritz value (HLL at the element faces, before 2026-12-23) | 0.99992 to 0.99993 (1.27204 without the switch) |
| The same from a thin depth of 1.2 m (a 1.1 m column between 19 to 44 m ones is thin) | **open**: a real eigenvalue 1.0194 to 1.0197 at 1.2, 1.5 and 2 m, 1.0332 at 3 m (e-folding 26 h; the pseudo-energy of a random departure does not follow it: flat at 250 to 300 h). With `with_thin_interfaces_at_heights` (2026-12-07, off by default) the pseudo-energy falls at every step for 300 h at thin depths of 1 and 1.5 m (to 0.185 and 0.195 of its start) |
| A slice of thin 0.5 m columns beside 150 m at a thin depth of 1 m: the pseudo-energy | **open**: falls to 0.188 of its start at 192 h, then grows (0.80 at 1000 h, e-folding about 300 h); without the switch 62 at 1000 h. With `with_thin_interfaces_at_heights` (2026-12-07, off by default) it falls at every step through 1000 h (0.139 of its start; 0.339 seeded in every unknown) |
| A 0.5 m seiche in that patch, 0.19 m/s over its straddles, 20 min: volume, heat and salt; the pseudo-energy | 1e-13; falls at every step (T leaves its start's range by 0.20 °C in elements without a thin column, with the switch or without; with `with_equal_heights`, 2026-12-07 and off by default, by 4.7e-3 °C without a limiter and 8.6e-5 °C with it, where the same seiche over the bed smoothed for the pycnocline gives 3.8e-2 and 1.0e-4; those are samples at 5 and 20 min: over every step of the 20 min, 2026-12-09, 7.2e-3 and 1.3e-4 °C for the smoothed bed's 4.9e-2 and 3.0e-2) |
| A 2 m seiche in that patch, not smoothed (currents of 0.78 m/s, layers at 2.2 m/s), `with_equal_heights` and the limiter: T and S of the elements whose pairs the routes take, the furthest outside over every step of 20 min | 9.5e-2 °C and 4.0e-2 (6.8e-2 and 3.0e-2 over the first 5 min since `hold_lone_extrema`, 2026-12-25; the rest of this row is from before it) (2026-12-09; 1.0 °C and 0.42 with the routes' climbs at central values; the smoothed bed's elements off its subcells 0.17 °C and 6.3e-2). The whole patch: 9.5e-2 °C and 4.0e-2 with the routes on the shore elements' own interfaces and the implicit vertical split (2026-12-10; before, a shore element 1.3 °C outside; the smoothed bed's patch 0.31 °C; to three digits 9.45e-2 °C and 3.91e-2 since a route is bounded by the surface of the column it climbs, the same day, `routes::route_of`, and 9.44e-2 and 3.91e-2 before it) |
| A uniform tracer under the stratified reference in that seiche (0.5 to 1.4 m/s of layer flow, 1 s steps) | constant to 1.4e-11 for 90 min (since 2026-11-29; before, from round-off to 0.6 °C in 20 min) |
| Half the reference's stratification in that seiche | leaves its range by 1.4 to 5 °C within two hours (2 to 4 °C with the runs' limiter): the σ form's error of an anomaly that is not the reference. With `with_equal_heights` (2026-12-07, off by default): 1.9e-3 to 5.6e-3 °C over two hours without a limiter, 1.9e-5 to 4.4e-5 with it. With the routes on the shore elements' own interfaces (2026-12-10) 3.2e-5 °C over every step of four hours with the limiter (before, one bed cell of a shore element 1.2e-2 to 5.3e-2 °C by two to four hours). **Open**: a routed element's salt, 1.3e-3 out of range by four hours (`notes/geometry-mesh.md`, Parked) |
| Uniform water under the stratified reference at rest on that patch, not smoothed: the largest layer speed within two hours | 0.063 m/s with `with_equal_heights` (1.39 before; 0.31 on the smoothed bed) |
| The pairs at equal heights (`PressureGradientForm::EqualHeights`): the pseudo-energy's exchange, every case of the gate above | 1e-11 of its terms |
| A shore route's bed cell and the interior cell above it draining into a different level, both flow directions | A receiver anomaly changes the donor's inventory rate by less than 1e−13 for uniform background. At fixed vertical resolution on a smooth slope, the bottom route's flux for C = x converges to its midpoint value at order 1.95–2.00 (`a_shore_routes_flux_converges_quadratically_on_a_smooth_slope`). |
| ... the force at rest of water that is not the reference over a ridge of slope 0.16, per doubling of the levels (8 → 64) | falls 4.2, 3.6 and 4.0 times (the σ-pairs' does not fall) |
| ... the frequency along the routes that the step takes, against the operator assembled from the kernels | 0.9907 to 1.0000 of it |
| ... the step's vertical bound with the routes' climbs (`with_net_vertical_flux`), a current along the levels of a 1 % slope | 405 s for the 448 s of `Δσ D/(ū\|σ\|∂D/∂x)`; `Ω` alone bounds nothing there |
| ... the implicit vertical advection's split of `Ω` with the climbs, a 1.2 m/s current over a cliff in 60 s steps (outflow Courant number 0.81; `Ω`'s 0.06) | implicit in 15 columns (none for `Ω` alone); a uniform salt to 6e-14, volume, heat and salt to 1e-14 |
| ... the 2 m seiche without a limiter in steps of 20 s or the step's bounds but the vertical one (5.3 s at the shortest; up to 42 times the vertical bound), the routed elements' T furthest outside over every step of 10 min (`a_strong_seiche_in_long_steps_holds_with_the_climbs_in_the_implicit_split`) | 0.004 °C with the tracers' volume split implicitly, 0.003 °C in 10 s steps (explicit steps: blown up; a split of `Ω` alone: 49 °C on 2026-12-09) |
| ... over the 15 → 300 m cliff with the mass flux's head: the hour map's leading value at 100 vectors; the pseudo-energy of a random departure | 0.99918 (1.01720 without the head); falls for 1300 h, and at every step for 1400 h less the round-off drift of volume, heat and salt |
| ... two steep shore elements side by side, not smoothed (the 12 elements around the Frøya coastline mesh's element 9092, `with_equal_heights`, SSP-RK(4,3) in 18 s steps): the pseudo-energy of a random departure (`two_shore_elements_side_by_side_hold_at_rest_at_equal_heights`) | 0.197 of its start at 24 h and 0.178 at 48 h, falling at every step (0.159 at 192 h); with the mass flux's head at the faces alone, the scheme until 2026-12-10: 0.234 and 1.48 |
| A state 0.5 °C off its reference everywhere, at rest over the 15 → 300 m cliff, 1 h | 1.2e-12 m/s |
| Tracer inventories and volume under a 0.5 m seiche with a 6 °C thermocline in the reference | 2.2e-14 / 1.9e-14 relative |
| Uniform T, S under a 0.5 m seiche over a sloping bed | 7.0e-13; Ω surface residual 3.5e-18 of Ω 7.3e-3 m/s |
| Tracer inventories and volume, same run with gradients and the limiter | 2.9e-15 / 1.3e-14 relative |
| A stratified current over a 25 m hole at one node of an element, and at two side by side, on a sloping bed, 3 h: T and S beyond the start's range; heat (`a_current_over_a_hole_makes_no_water_colder_than_there_is`) | 4e-15 °C and 3e-14 (6.5e-2 °C and 3.9e-2 before `hold_lone_extrema`, 2026-12-25); 6e-14 relative |
| Momentum, flat periodic bed, shear + viscosity | 5.1e-14 of the transport |
| The slow forcing's cut of the layers' upwinding on long steps: the momentum it makes, P1 to P3, quadrilaterals of any shape over an uneven bed (`the_relieved_upwinding_of_the_mean_flow_conserves_dissipates_and_fits_the_step`) | 1e-12 of its size; what is left damps the mean flow |
| A grid-scale mean flow in sheared layers, P2, on coarse steps of the slow forcing's bound and 5 s steps of the elements (four profiles, 40 steps; `a_sheared_mean_flow_holds_on_the_slow_forcings_longest_step`) | falls (blows up on 1.4–2.7 times the bound, by profile) |

Convergence (4 → 32 elements per side, 10 → 80 levels for the PGF):

| Case | Observed orders |
|------|-----------------|
| Tracer advection by a uniform flow, P2 (L2) | 2.85, 2.89 |
| σ-pairs PGF, chain rule (`Conservative`), P2 / P3 (max) | 1.65, 1.91, 1.92 / 2.86, 2.98, 2.84 |
| σ-pairs PGF, averaged metric, P2 / P3 (max) | 1.48, 1.68, 1.08 / 2.38, 2.10, 2.11 |
| σ-pairs PGF, element means, either metric, P2 / P3 | 2.15, 3.22, 2.86 / 2.23, 2.83, 2.92 |

The averaged metric loses one order pointwise on these meshes. Its extra
error is aliasing of the metric times the pressure, with zero mean on every
element: the resolved force (the element means) is the chain rule's.

### Coriolis Verification

f-plane with f = 1.2×10⁻⁴ s⁻¹:
- Source term correctly deflects x-momentum to negative v
- d(hv)/dt = -f × h × u verified to < 1e-8 error

---

## 2D Operator Accuracy

### Differentiation Matrices (Dr, Ds)
- Exactly differentiate polynomials up to degree N
- Verified for orders 1-5
- Tensor-product structure: Dr = I ⊗ Dr_1d, Ds = Ds_1d ⊗ I

### 2D Quadrature (Tensor-Product GLL)
- Weight sum = 4 (reference element area)
- Exact for polynomials up to degree 2N-1 in each direction
- Verified for orders 1-5

### 2D Vandermonde Matrix
- Condition number acceptable for orders ≤ 5
- Nodal-modal roundtrip error < 1e-12
- Gradient matrices Vr, Vs computed analytically

### Geometric Factors
- Jacobian determinant positive for all valid meshes
- Surface Jacobians and normals consistent with element orientation
- Verified on uniform, stretched, and channel meshes

---

## Running 2D Tests

```bash
# Run 2D convergence tests
cargo test --test convergence_test test_convergence_2d -- --nocapture

# Run 2D SWE tests
cargo test --test swe_2d_test -- --nocapture

# Split-form (entropy-stable) SWE convergence with bathymetry
cargo test --test convergence_test split_form -- --nocapture

# Run all 2D-related tests
cargo test 2d -- --nocapture
```
