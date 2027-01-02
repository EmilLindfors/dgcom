# A stratified rest state over steep beds in the 3D model

Literature and analysis for TODO P1.3's open blocker: a stratified fluid at
rest does not stay at rest where σ-levels cross the pycnocline inside an
element (cliffs, steep shores). The experiments and their numbers are in
`notes/geometry-mesh.md` (P1.3); this note collects what the literature says, why each cure
tried so far fails, and what a research-grade cure would have to do.
Written 2026-10-04.

## The problem in one paragraph

The 3D PGF is a sum over node pairs (σ-pairs, `solver::rhs::baroclinic`).
It is the exact discrete adjoint of the split-form tracer advection, so the
semi-discrete scheme conserves `KE + Σ gρz H_z` exactly. With the reference
profile subtracted, the force at rest is round-off. Yet round-off grows:
e-folding 15–17 min on the Frøya bed and ≈ 38–45 min in the x–z slice of
`a_pycnocline_over_a_cliff_stays_at_rest` (15 → 300 m inside one 1 km P2
element). A linear profile is stable.

## What the literature says

**The symptom is known, and it is an instability, not only an error.**

- Beckmann & Haidvogel (1993, JPO 23, doi:10.1175/1520-0485(1993)023<1736:NSOFAA>2.0.CO;2) found σ-models unstable over a wider range of parameters once forced. Their z-interpolated "corrected gradient" had far smaller errors but "a much more restrictive range of stable behavior". The constant-depth form here behaves the same way: 1e-2 m/s at 2 h, then NaN.
- Zängl (2012, MWR 140, doi:10.1175/MWR-D-12-00049.1) shows terrain-following PGFs are "prone to numerical instability if the height difference between adjacent grid points is much larger than the vertical layer spacing". That is the slice exactly: the mid levels sit at 2–3 m in the 15 m column and 40–130 m in the 300 m one.
- Haney (1991, JPO 21) states the consistency condition (rx1): a level at one point must lie between the neighbouring levels at the adjacent point. Mellor, Oey & Ezer (1998, JAOT 15) find the errors decay in prognostic runs with zero diffusivity. That held for their finite-difference schemes, and the slices here show it does not hold for an energy-exact non-dissipative one.
- Lemarié et al. (2012, Ocean Modelling 42, doi:10.1016/j.ocemod.2011.11.007) describe the feedback in which mixing along σ turns PGF-driven flow into real horizontal density gradients.

**Exact energy is not enough; a Casimir is needed.**

- Shepherd (1993, Atmosphere-Ocean 31, doi:10.1080/07055900.1993.9649460): "energy conservation alone is insufficient". Rest is stable when energy plus Casimirs (the pseudo-energy) has a minimum there. The non-kinetic part is the available potential energy.
- Holliday & McIntyre (1981, JFM 107, doi:10.1017/S0022112081001742) give the exact APE density. Its small-amplitude form, `½ g ρ′²/|∂_z ρ_r|`, has a weight `1/N²` that blows up in weakly stratified water.
- Ricardo, Duru & Lee (2024, SISC 46, doi:10.1137/24M1638938) report the same failure in thermal shallow water. Energy-bounded schemes "tend to exhibit numerical instability over relatively short time frames". Their cure is to also conserve, or upwind-dissipate, the buoyancy variance (a Casimir).
- Bell, Peixoto & Thuburn (2017, QJRMS 143, doi:10.1002/qj.2950) found energy- and enstrophy-conserving Boussinesq schemes linearly unstable. They prove the fixed versions stable by showing the linearised matrix is Hermitian under a positive weighting. That is the analysis tool for this problem.
- Tadmor (1987, 2003): for a scalar with convex entropy `C`, the entropy-conservative two-point flux is unique. With `C′(ρ) = −g Z_r(ρ)` (the APE Casimir) it is exactly the prototype's pair density `ρ*`. Upwind fluxes are entropy-stable for every convex `C` at once.

**What operational and DG models do.**

- NorKyst-800 (Albretsen et al. 2011, Fisken og Havet 2/2011): bed smoothed to rx0 ≈ 0.34 with a Haney number ≈ 6. They use θs = 8 and Tcline = 10 m, keeping levels near the surface "so less smoothing is necessary", and quote Shchepetkin: Haney < 3 is safe, > 8–10 is "insane".
- Norkyst v3 (Christensen et al. 2026, GMD 19, doi:10.5194/gmd-19-2785-2026): Laplacian smoothing and a 10 m minimum depth. "Volume-conserving smoothing methods … made it more difficult to control pressure gradient errors."
- Thetis (Kärnä et al. 2018, GMD 11, doi:10.5194/gmd-11-4359-2018): a DG σ-like model. A Lax–Friedrichs velocity penalty "is required to stabilize the internal pressure gradient", the baroclinic head is P2, and there is no 3D wetting and drying.
- SCHISM LSC² (Zhang et al. 2015, 2016, Ocean Modelling 85/102): per-node local σ grids with shaved cells, a z-based baroclinic gradient (cubic spline, constant extrapolation at the bed), and no bed smoothing. That claim comes from the SCHISM docs, not checked in the papers.
- Multi-envelope coordinates (Bruciaferri, Shapiro & Wobus 2018, Ocean Dynamics 68; Bruciaferri et al. 2024, JAMES 16; Wise et al. 2022, Ocean Modelling 170): levels follow smoothed "virtual bottoms", and the bed itself is not smoothed.
- ROMS wetting and drying (Warner et al. 2013, C&G 58): fluxes into dry cells are blocked, and the baroclinic PGF is masked on the same faces (`umask_wet` in `prsgrd3*.h`). The mass flux and the force are switched off together.

## Analysis: why each cure tried fails

**1. With pairs by level index, a stable rest state forces the pair density's stiffness.** Linearise about rest. The perturbation transport `δQ` advects the background, and the force responds to `δρ` through the pair's density `ρ̂`. The energy identity pairs the force with the advection for any symmetric `ρ̂`. A positive quadratic pseudo-energy `KE + ½ Σ m_i w_i δρ_i²` is then conserved only if each node's weight times the pair's background advection matches the pair's `∂ρ̂/∂ρ_i`. The vertical pairs of a resolved column pin `w_i` to `g/G_i`, the APE weight (`G = |∂_z ρ_r|`). For a straddling pair this forces `∂ρ̂/∂ρ_i ≈ (ρ_i − ρ̂)/(G_i Δz) ≈ chord/(2 G_i)`, which is what `ρ*` does.

Making the flux entropy-stable instead of entropy-conservative does not avoid this. At rest `Q = 0`, a flux continuous in `Q` must equal `ρ*` for both flow directions, so its linearisation about rest is `ρ*`'s. Only a flux discontinuous in `Q` (upwind) escapes, and at the PGF it acts as Coulomb friction of magnitude `g Δρ Δz/(2ρ₀Δx)`, ≈ 3e-3 m/s² on the slice's cliff.

The stiffness is large in the slice. For each σ-level, the ratio of the pair's chord to the stratification at the two nodes (`z` at the 15 m and 300 m columns):

| level | z (15 m) | z (300 m) | chord/G shallow | chord/G deep |
|---|---|---|---|---|
| 0 (bed) | −13.4 | −268 | 0.03 | 14.5 |
| 4 | −5.3 | −105 | 2.5 | 51 |
| 9 | −1.7 | −34 | 37 | 131 |
| 12 | −0.84 | −16.9 | 72 | 0.4 |
| 16 | −0.26 | −5.2 | 3.0 | 0.4 |
| 19 (top) | −0.03 | −0.56 | 1.1 | 0.9 |

Half the levels have a ratio above 10 at one node. The regularised reference (a floor on `G`) caps the ratio by making the Casimir inexact where the real water is weaker stratified than the floor. That is why 0.05 kg/m⁴ brought back the old growth at element 335.

**2. Diffusion of the anomaly about the reference can feed the APE.** A tracer tendency `T` changes the pseudo-energy at the rate `g Σ m (ρ′/G) T`. For `T = κ L ρ′` with `L` a conservative Laplacian this is not sign-definite when `G` differs across a pair. With two nodes at `G` = 0.25 and 4e-4 kg/m⁴, `sym(G⁻¹L)` has eigenvalues −3020 and +516. Hence "slows the growth, does not stop it". Diffusing the displacement `Z_r(ρ) − z` instead is provably dissipative, conservative and zero at rest, but it carries the same `1/G` weight and so the same stiffness.

**3. Stretching cannot remove the straddles at a shore.** Every level of a column shallower than the pycnocline pairs with levels of a deeper neighbour in the same element, under any σ-like map with the same level count per column. ROMS-style `hc` hybrids (unused in `SigmaGrid` today) and multi-envelope levels reduce the interior straddles only. Only pairing by depth (z-levels, shaved cells, LSC²) avoids them. Under mode splitting that cannot block the deep layers' flow toward the shallow node either: the layer transports must sum to the 2D pair flux, which knows no cliff.

**4. Shoreline elements leak through the wet–dry pairs.** See the experiments below. A dry node holds no volume, so the wet node's split-form exchange with it ends up in the wet column's own Ω. Its pressure work is exact only for linear profiles, and no PGF term on the horizontal pair can be its partner. ROMS's cure is to block the flux and the force together, which here would reach into the 2D `WetDry` mass flux as well.

## Experiments, 2026-10-04

The pair density (`exp/pair-density-wet-dry`, `DGRS_EC=1`) at time steps small enough for its stiffness, with GLS on the Frøya 1 km grid (20 levels):

- `thin=2`, 8 s step, GLS and the limiter: 3.4e-3 m/s at 0.26 h, 0.32 m/s at 0.5 h.
- The same without the limiter: 0.07 m/s at 0.38 h, 0.70 m/s at 0.63 h.
- Both grow in shoreline elements with dry nodes beside 80–135 m ones (553, 393: depths 3.8, 2.5, 0.2, 16.7, 0.5, 0.0, 80, 135, 82 m). The step was not the problem: constant mixing at 36 s held 6 h before the same elements grew.
- Even at the start, the limiter changes the rest state's force from 1e-9 to 3e-6 m/s².
- `thin=0.1`, 4 s step, GLS and the limiter: 4.2e-3 m/s at 0.19 h, 0.16 m/s at 0.31 h, again in a shoreline element with dry nodes (77: depths 0.0, 0.2, 0.0, 3.3, 0.0, 0.0, 13.4, 43, 1.3 m).
- So with GLS the pair density makes the shorelines far worse than the unchanged scheme, which reaches 6e-4 m/s at 0.7 h and grows first at a fully wet cliff (element 335). It cures fully wet cliffs, but not the bed Frøya has.

A pressure-work partner for wet–dry pairs (`DGRS_DRYBANK=1`: the σ-pairs difference with the wet column's density, matching the wet-side rule) makes the cliff-to-land slice worse. The e-folding drops from ≈ 5.8 h to ≈ 3.1 h (7.4e-11 → 1.7e-9 m/s over 6–24 h against 1.8e-10 → 5.8e-8).

## What a research-grade cure needs

Three independent pieces, none sufficient alone:

1. **A stability proof tool.** Linearise the slice's step map about rest (finite differences, ≈ 6000 unknowns) and take its spectrum, as Bell, Peixoto & Thuburn do. This gives every unstable mode, its growth and its location, and the stiffness (largest frequency) of a candidate, in seconds instead of 6 h runs.
2. **Wet–dry pairs consistent in 2D and 3D.** Block the wet node's exchange with a dry node in the layer continuity, the tracer advection and the PGF together (ROMS `umask_wet`). The 2D `WetDry` mass flux must block the same pairs, or the 3D layers cannot sum to it. This is the blocker on Frøya, at any time step.
3. **The pair density with its stiff part implicit.** The stiff coupling is local to one element and one level (the pair term of the force and of the advection): for P2, 9 nodes × (u, v, ρ) per element and level. That makes a linearly implicit (Rosenbrock/W-method or IMEX) stage solve of a 27 × 27 system per element-level feasible. It needs a reference profile, though, so it does not carry over to evolving stratifications (rivers, nesting, GLS mixing layers) without updating the Casimir.

The alternatives that avoid the problem do so by geometry: z-pairs or shaved cells as in SCHISM's LSC², or envelopes. They are a larger change here because the 2D/3D mode splitting pairs layer transports with the barotropic pair flux.

## Follow-up 2026-10-04: wetting and drying made consistent, and smoothing

Piece 2 is done, and it did not need the 2D kernel to change. Its wet/dry subcells already block a dry bank: Audusse et al.'s hydrostatic reconstruction gives `h* = 0` there. The 3D layers of those elements ignored that and moved their volume with the DG pairs. Now:

- The 2D kernel reports the mass flux through every subcell interface, and the mode splitter averages it like the face fluxes.
- Elements that took the subcells throughout the pass move their layers through the same interfaces (`Δσ_l F̄` plus the central baroclinic part between columns that are not thin), so the layers sum to the 2D update node by node.
- The pressure gradient's volume term in such an element is the subcell interfaces' central difference, the adjoint of that divergence.
- A thin column exchanges no baroclinic transport across faces either.
- 2D takes its subcells in exactly the elements where 3D has a thin column.

Which form the advection takes on the subcell interfaces matters. Upwind moved a steep shore's linear stratification by 8e-3 °C, the diapycnal mixing of diffusion along steep σ-levels (Marchesiello et al. 2009). Central keeps it to 5e-4 °C and is the PGF's energy partner.

With the shores consistent, the bed smoothing needs no shore rule. Pairs of columns that are not thin are bounded per element (r_x0 ≤ 0.2 below 1.5 × the pycnocline's bottom), volume-preserving, and the coastline does not move. Slices hold for a day at ≈ 2e-10 m/s: the 15 → 300 m cliff, 0.5 m beside 150 m, and land beside 300 m. Before, land beside 300 m reached 1.3e-3 m/s in 48 h unsmoothed.

Frøya at rest (20 levels, GLS and the limiter): on the 1 km grid, constant mixing without the limiter holds 5.8e-10 m/s for 24 h. With GLS and the limiter the speed creeps up, to 1.1e-3 m/s at 8 h and 1.1e-2 at 24 h, at the bed of shallow elements: mixing at the slopes, as the control shows. The coastline mesh with GLS: about 1e-3 m/s per hour for 1.5 h, then 8e-3 m/s at 2 h in a shore element at a wetting front. Before, it reached 0.16 m/s within 15 min.

The smoothing is still heavy on the coastline mesh: 23k of ≈ 50k nodes change, by up to 210 m. The ratio bound chains outward from every steep coast element, about a kilometre at 200 m elements. Pieces 1 and 3 (a spectrum harness, and an implicit pair density) remain the route to a lighter bound.

### Follow-up: baroclinic exchange inside shore elements

Longer runs on the coastline mesh (constant mixing, no limiter) showed a slower instability. Shore element 8722 grew with an e-folding of 38 min from 3.7 h on. It holds 28.5 and 16.6 m columns beside 2.9 and 0.3 m ones across a line of dry nodes. The baroclinic exchange through its subcells was energy-exact, yet it grew; the Casimir argument above has no reason to hold on this stencil either. A smaller thin depth or free depth, or upwind tracers, did not stop it. Shore elements now carry only their layers' share of the barotropic flux and feel no pressure gradient within themselves, which is the ROMS wet–dry mask in DG form. With that, a patch around the element holds 9e-10 m/s for 8.8 h. Their faces still couple them fully to wet neighbours.

## The 36-min mode: the vertical reconstruction of the background (2026-10-04)

After the r_x0 0.15 smoothing, the coastline mesh still grew from ≈ 4.5 h on, with an e-folding of ≈ 36 min, in the bed layers of near-shore terraces (TODO P1.3). Every earlier fix moved this mode without removing it. It is not the straddle mechanism above. It comes from how the vertical tracer advection reconstructs the *background* stratification at the σ-surfaces.

### Harness

(This document's commands ran `examples/froya_real_data.rs`, retired on 2026-12-25: `examples/diagnose_3d.rs` now has its `debug_3d=` switches, on any case, and `notes/case-files.md`, "The example retired", says what each of its options became.) `froya_real_data … debug_3d=…,dump=PREFIX` writes the state at rest, `gap=` steps before the end, and at the end (`PREFIX.{init,prev,end}.bin`, with `PREFIX.geom.bin`). `seed=PREFIX:AMP` starts a run from rest plus the grown mode, scaled to a largest speed of AMP. On the 95-element patch `around=11048:1500` a seeded test takes 39 s of wall time for 2 model hours. It shows the e-folding from the first step, instead of after 4.5 h of round-off. `deep=` sets the gradient below the pycnocline and `vadv=` the vertical tracer scheme. `scripts/mode3d_dump.py PREFIX` reads the dumps.

### The mode

- It is real: dumps an hour apart correlate to 0.997 in u, v, T and S, with a growth of 5.7× per hour (e-folding 34.5 min) and no oscillation. Neither the time step (half the step: 34.6 min) nor the stratification below the pycnocline (0.001, 0.002 or 0.004 °C/m: 34.4–34.8 min) changes the rate. It is a property of the semi-discrete scheme and of the pycnocline.
- It sits at one vertex on a terrace edge (30.6 m beside 22.6–23.3 m, r_x0 0.14) shared by shore element 91, which has one dry node and so is a subcell element, and its wet neighbours 90 and 92. The three elements' velocities at the vertex differ in direction: the mode is at the grid scale.
- It is largest in the bed layers 0–2 (z −27 to −13 m). In the 23 m columns these cross the pycnocline's lower flank (11–19 m). δρ alternates in sign from level to level from the bed up to ≈ −8 m.

### What sets it: the background's surface values

Seeded with the mode, 2 model hours, constant mixing and no limiter:

| vertical tracer scheme | e-folding | KE after 2 h (from 1.5e-9) |
|---|---|---|
| upwind | 26–36 min | 7.6e-6 |
| TVD | 29 min | 4.0e-6 |
| LimitedAkima (the default) | 34.6 min | 1.5e-6 |
| Akima | ≈ 50 min | 1.4e-7 |
| Hermite mean (the PGF's energy partner) | ≈ 75 min (transient, see the spectrum below) | 3.0e-8 |
| centred | decays, then ≥ 10 h | 5.0e-9 |
| LimitedAkima, TVD or upwind, about the rest state (`vref`) | as centred | 5.0e-9 |

From round-off, centred and the Hermite mean show no exponential mode in 8.8 h on the patch (1e-9 m/s, the noise floor), where LimitedAkima reaches 3.5e-6 m/s. The Hermite mean's growth when seeded is transient: the seed is LimitedAkima's mode, not its own, and its spectrum (below) has nothing faster than centred's.

**Why.** At rest `Ω̄ = 0`. To first order a scheme then acts only through the surface value `C̄*` it gives the *background* at each σ-surface, multiplied by the perturbation's `δΩ`. How the perturbation itself is reconstructed is second order. Centred takes the arithmetic mean of the two layers. Upwind takes the upwind layer's value, which is the mean plus `½|δΩ|ΔC̄`: it mixes the background stratification at a rate set by the perturbation's own vertical flow. The mixing makes a density anomaly, its pressure gradient drives flow, and that flow's `|Ω|` mixes more. In the continuum the mixing does not depend on the flow it causes, so this feedback has no physical counterpart. TVD and LimitedAkima clip where the profile curves, at the pycnocline's foot, and so act partly the same way. Akima is linear and non-dissipative, but it moves the surface value off the mean by a curvature term, `h(d_{l−1} − d_l)/6` on uniform levels, and grows as an oscillatory pair.

**Energy is not the edge, and there is no band (corrected 2026-10-10).** The exact vertical partner of the PGF's Hermite pressure integral is the Hermite mean, `½(C_{l−1} + C_l) + h(d_{l−1} − d_l)/12`: the mean of the pressure integral's cubic between the two layer centres. On uniform levels it is centred plus half of Akima's curvature correction. A first sweep of that correction's weight `c` (0 centred, ½ the Hermite mean, 1 Akima) seemed to show a stable band from 0 to 0.75. Its Ritz values were not converged (see the spectrum below). Converged, every `c` grows on the fixture, through two branches that cross near c ≈ 0.3:

| c | −1 | −0.5 | −0.25 | 0 | 0.25 | 0.5 | 0.75 | 1 | 1.5 |
|---|---|---|---|---|---|---|---|---|---|
| e-folding (min) | 45 | 60 | 78 | 116 | 158 | 91 | 65 | 52 | 39 |
| type | pair | pair | pair | pair | pair | real | real | real | real |

The real branch (bed levels 0–2 of the terrace element and the shore element beside it) is this section's mechanism, fed by the curvature term. The oscillatory branch (levels 2–4 of the terrace element and its deeper neighbour, period ≈ 3 h at c = 0) is damped as c rises but is there at every c tried. A flat column with the same levels, pycnocline, pressure integral and surface values (`scripts/column_modes.py`) is neutral for every c in [−1, 1.5]: its internal modes stay real and distinct, so the modal energy is a conserved norm at every c. A fully wet slice with the same terrace inside one element is stable at c = 0 and 1. So the weighted norm the earlier note asked for exists wherever the scheme acts alone. The growth needs the terrace beside a shore element, and its mechanism is open (TODO P1.3). Upwind and the limiters fail differently, through `|δΩ|`.

**Reconstruction about a reference: `Hydrostatic3D::with_vertical_reference`.** It stores T and S per node and level, at rest (`with_vertical_reference(state)`) or from a z-profile sampled at the levels (`with_vertical_reference_profile`). At every σ-surface the scheme's value is corrected by the share `ψ` of the reference's own departure from the centred value: `C_s = V(C)_s − ψ[V(C_ref)_s − ½(C_ref,l−1 + C_ref,l)]`, with `ψ = clamp(ΔC/ΔC_ref, 0, 1)`. The correction moves the value towards the column's centred one, never past it.
- **At rest** `ψ = 1`, so the background's flux is centred to first order.
- **Constancy:** a uniform tracer has `ψ = 0`, so it stays uniform whatever the reference. The first prototype (`centred(C_ref) + V(C − C_ref)`) did not keep it: in a mixed column under a stratified reference, upwind restratified it by `½|Ω|ΔC_ref`, ≈ 0.1 °C/h at tidal Ω.
- **Weakened stratification:** a column stratified like the reference at a fraction of its strength (`C = a + bC_ref`, 0 < b ≤ 1) stays exactly centred.
- **Fronts:** jumps beyond the reference's keep the limiter.
- **Moving references:** `set_vertical_reference` refreshes it, and `with_vertical_reference_timescale(τ)` relaxes it towards the state at every step of `Simulation3D`.

On the patch, upwind, TVD, Akima and LimitedAkima about the rest state all give centred's numbers, which removes the 36-min mode but not the slower oscillatory one (≈ 2 h, below). The gates are `a_terrace_beside_a_shore_element_stays_at_rest_about_its_reference` and the transport unit tests (centred at the reference, constancy, the scaled stratification, a bounded front).

### The spectrum

`probe_terrace_spectrum` (ignored test) runs Arnoldi on finite differences of the step map, about rest on a 22-element fixture: the elements within 400 m of 11048, which hold the mode on their own (`tests/data/froya_terrace_patch.txt`, 16k unknowns). It reports the leading Ritz values with their relative residuals and where the leading modes live. For upwind and the limited schemes the map is only positively homogeneous (`|Ω|`), so their values describe one linearisation and are indicative.

The first table here used a 600 s map and 24 vectors. Its residuals (printed since 2026-10-10) were 0.2–0.4: over 10 min the weakly damped internal waves crowd the unit circle, and the leading modes were missed. That table gave centred 8.8 h, the Hermite mean 7.2 h, and LimitedAkima about the rest state 8.8 h. From an 1800 s map the rates agree across horizons (600 s with 60 vectors, 1800 s, 3600 s) and with time integration of the seeded fixture. The defaults are now 1800 s and 30 vectors:

| vertical tracer scheme | leading growth (e-folding) |
|---|---|
| LimitedAkima | 33 min (real; on the 19 m free-depth fixture) |
| Akima weight 1 (`hermite`, `DGRS_WEIGHT=1`) | 52 min (real) |
| Hermite mean | 91 min (real), then real modes at 100 and 137 min |
| centred | 116 min (pair, period 3.2 h) |
| LimitedAkima about the rest state | 115 min (pair, as centred); 142 min on the 19 m free-depth fixture |

The integrated fixture agrees: about the reference it holds at the seed's transient (≈ 4e-7 m/s) for ≈ 5 h, then grows to 1.3e-5 m/s at 12 h. The gate `a_terrace_beside_a_shore_element_stays_at_rest_about_its_reference` ends at 3 h. Its 12 h companion is an ignored known failure. The same vertex grows on the 95-element patch of the coastline mesh when seeded (`froya_real_data … debug_3d=…,perturb=1e-6`), so it is not the fixture's walls. From round-off a 2 h mode needs a day to show, which is why the 8.8 h round-off runs saw nothing.

### Two mechanisms, not one

The unsmoothed 15 → 300 m cliff (`a_pycnocline_over_a_cliff_stays_at_rest`, 6 h) barely depends on the vertical scheme: 2.9e-8 m/s with LimitedAkima, 2.7e-8 with centred or `vref`, 2.8e-8 with Akima, 3.3e-8 with the Hermite mean, 4.0e-8 with TVD and 4.7e-8 with upwind. That is the straddle mechanism of the analysis above, which the per-element smoothing bounds. The 36-min mode of the smoothed coastline mesh is the vertical one. The 2D shore probes (islet, spit, corner) stay at round-off with every scheme (1e-11 m/s, e-folding ≥ 7 h at noise level). What makes the terrace vertex beside a subcell element the place where it grows is still open.

### The r_x0 0.2 failure was the same mode

The bound was tightened from 0.2 to 0.15 because element 12097 of the coastline mesh grew at 0.2. On the patch `around=12097:1500 slopes3d=0.2` (constant mixing, no limiter), the default grows from ≈ 5 h with an e-folding of 41 min, to 5.2e-5 m/s at 12.6 h. The mode has the same shape: shore element 103 (22.9 m beside 33.7 m, one dry node) and its neighbours 104 (12097) and 102, with dumps correlating to 0.9996. With `vref` the patch holds 7.6e-10 m/s for 12.6 h. With the reconstruction about a reference, the smoothing could be lighter.

### The full coastline mesh

With `vref` (r_x0 0.15, constant mixing, no limiter), the whole mesh stays at round-off (≤ 3e-9 m/s, in deep water) until ≈ 7 h. Without it the 36-min mode grows from ≈ 4.5 h, to 1.4e-6 m/s at 8.2 h. After 7 h a much slower growth appears: 3.3e-8 m/s at 8.6 h, oscillating (velocities an hour apart correlate 0.24), with density growing ×1.2 per hour. It sits in element 9381, which is fully wet but has 28.5 m beside 2.6 m inside it. The free-depth rule leaves that pair unsmoothed, because the deeper column is not below 28.5 m. It is probably the straddle mechanism, and it is open.

### The bound with the reference, and a trade-off

On the full mesh with the reference (constant mixing, no limiter, 8.6 h):
- **r_x0 0.15**: 3.3e-8 m/s, at element 9381.
- **r_x0 0.2**: 1.9e-8 m/s, at fully wet element 11163 (35–53 m, exactly at the bound, e-folding ≈ 55 min from 6.8 h) and at exempted shore elements.

On the patch `around=11163:1500 slopes3d=0.2` the default holds 8.6e-10 m/s for 9.1 h, but the reference grows with e-folding ≈ 59 min. So the vertical scheme's dissipation cuts both ways. LimitedAkima feeds the terrace mode beside shore elements and damps the straddle mode of fully wet elements at the bound; centred-type advection of the background does the opposite. At r_x0 0.15 the reference was strictly better. A lighter bound needs a cure for the straddle mode itself (the pair density with its stiff part implicit, piece 3 above, or a bound on the Haney number).

The 9381 patch (`around=9381:1500`, r_x0 0.15, the free-depth exemption: 28.5 m beside 2.6 m in one fully wet element) grows with e-folding ≈ 43 min from ≈ 7 h, with or without the reference, and saturates near 4e-2 m/s at 20 h: the straddle mechanism. The 1D calibration slices let shallow-to-28 m steps go unsmoothed. In 2D they do not hold. With `free_depth=19` (the pycnocline's bottom) the patch holds below 9e-10 m/s for 20.6 h, with or without the reference, at the cost of 32.1k smoothed nodes of the coastline mesh instead of 26.2k. On the full mesh with the reference (constant mixing, no limiter), `free_depth=19` holds ≤ 3.7e-9 m/s through 10 h and 8.4e-9 m/s at 11.7 h. The only rise is a faint one at a 19 m column beside 0.2–8.6 m ones, now at the new free depth. That is the best rest state of the coastline mesh so far. With GLS and the limiter it ends at 2.8e-3 m/s after 8.6 h, against 2.6e-2 m/s with the 28.5 m free depth, and it levels off (2.0e-3 m/s at 4 h, 2.7e-3 at 8.2 h). What is left is spread over the bed layers of shallow elements: the GLS creep at slopes, with no exponential growth.

The 2D tide on the Mausund sub-domain with the 3D bed (hours 24–72):

| bed | centred RMSE vs prediction / observations | M2 phase |
|---|---|---|
| unsmoothed | 4.1 / 6.3 cm | −8.7° |
| free depth 28.5 m | 2.5 / 4.4 cm | −12.3° |
| free depth 19 m | 3.1 / 4.5 cm | −13.9° |

The time series improve and the 2-day M2 phase worsens. At NorKyst's point near Mausund the M2 current rises towards NorKyst's (0.014 → 0.067 → 0.102 m/s, against 0.246): the smoothing opens part of the island lee.

### With GLS and the limiter

On the full coastline mesh with the reference (r_x0 0.15, 8.6 h), the largest speed is 1.9e-3 m/s at 3–4 h. Before the reference, this setup reached 8e-3 m/s at 2 h. It then grows slowly (e-folding ≈ 2.5 h) to 2.6e-2 m/s, at elements with 27–28.5 m beside 2–9 m: the shallow-deep pairs the free depth exempts.


On the 11048 patch from rest, 8.8 h:
- **Default**: 2.2e-2 m/s, in elements 90–92 (the mode).
- **`vref`**: 1.4e-3 m/s, still rising slowly and close to linearly, in shallow shore elements 13 and 63 (5–28 m). That is the GLS creep at the slopes.
- **Centred**: 1.5e-3 m/s, in the same elements as `vref`.

## The cure: a reference stratification, advected by the pressure gradient's adjoint (2026-11-20, 2026-11-21)

The mechanism that made a stratified rest state grow over steep beds is
removed by construction, and the fixtures hold at rest on beds that are not
smoothed. `Hydrostatic3D::with_reference_profile` takes a horizontally
uniform `T̄(z)`, `S̄(z)`; the baroclinic pressure gradient is that of the
density anomaly about it, and the tracers' advection moves the reference by
the vertical velocity that is that force's exact adjoint. For the scheme
linearised about rest in the reference, with the layers' central fluxes, the
force's work and the rate of the available potential energy `½ g ρ′²/Γ` then
cancel exactly for transports without a depth mean, and for those with one
up to the difference between the reference's gradient over a layer and at
its centre, with the stratification's own weights at every node; and every
element keeps its tracer inventories. That is a proof for this
exchange, not for the whole model: what it leaves out is under "Where the
proof stops", and the evidence for the rest is the step maps and the long
runs under "Measurements". The price is
in the time step: the scheme carries in full the frequency `N |∇_σ z|` of a
stratification displaced along a sloping level, and the step must resolve it
(a bound of `compute_dt` now; it binds on the exaggerated cliff slice, not on
the fixture cut from the Frøya bed). Code: `solver::rhs::baroclinic` ("About
a reference"), `ReferenceFields`, `add_reference_advection`. This section is
the derivation, the routes that were ruled out on the way, and the
measurements.

### The layers as a graph

Write `a = (i, l)` for node `i` of an element on level `l`, `m_a = w_i J_i`
for its horizontal mass, `H_a = D_i Δσ_l` for its layer thickness and
`z_a = η_i + σ_l D_i` for its height. The layers move their volume along the
edges of a graph, each with a volume flux `F_ab = −F_ba` (m³/s) from `a` to
`b`:

- **pairs**: two nodes `i ≠ j` of an element on one level, with
  `Φ_ij = m_i Dx_ij·Q_i − m_j Dx_ji·Q_j`, where `Q = H u` (corrected to the
  barotropic transport) and `Dx_ij` are the element's derivative coefficients
  with the pair's metric (on a parallelogram `Φ_ij = 2 m_i Dx_ij·{{Q}}_ij`,
  the split form's two-point flux; nonzero only for nodes on one GLL line);
- **σ-surfaces**: between the layers `l − 1` and `l` of a column, `m Ω`;
- **faces**: between the two sides of an element face, the layer's face flux;
- **subcell interfaces**: in a shore element (one with a thin column), the
  layer's share of the barotropic flux.

The layer continuity is `m_a ∂H_a/∂t = −Σ_b F_ab`, and the conservative tracer
advection, in advective form,

```text
    m_a H_a ∂C_a/∂t = −Σ_b F_ab (Ĉ_ab − C_a),
```

with the edge value `Ĉ_ab = ½(C_a + C_b)` on pairs and subcell interfaces
(the split form), the vertical scheme's surface value on σ-surfaces (the mean
of the two layers for the reference's share, since 2026-10-04), and the
upwind value on faces.

### Why the σ-pairs scheme is not stable: the chord

At rest in a profile `C̄(z)` the two sides of a face are at one height (the
bed is continuous), so a perturbation's flux `δF` advects the background only
along pairs and σ-surfaces:

```text
    m_a H_a ∂δC_a/∂t = −½ Σ_b δF_ab [C̄(z_b) − C̄(z_a)].          (chord)
```

The σ-pairs pressure gradient, summed against the transports and by parts
with the continuity (the pressure differences of the pairs and faces become
those across the σ-surfaces, and with the trapezoid rule
`p_l − p_{l+1} = ½(ρ′_l + ρ′_{l+1})(z_{l+1} − z_l)`), does the work

```text
    −(ρ₀/g) Σ_a m_a Q_a·F_a = Σ_edges F_ab ½(ρ′_a + ρ′_b)(z_b − z_a) =: b(F, ρ′)   (work)
```

over the pairs and the σ-surfaces. So the force responds to `ρ′_a` through
the *height* differences `z_b − z_a` of the node's edges, and the advection
makes `ρ′_a` from the *density* differences `ρ̄_b − ρ̄_a` along the same edges.
The operator `(δu, δρ) ↦ (−(g/ρ₀) B δρ, −A δu)` is skew-adjoint in a norm
`½ρ₀ Σ m H |δu|² + ½ Σ s_a δρ_a²` only if `s_a (ρ̄_b − ρ̄_a) = −g m_a H_a (z_b − z_a)`
for *every* edge of `a` at once: the chords of all the node's edges must have
one slope. That holds for a profile linear in `z` (the variance argument of
2026-10-03) and fails wherever an edge straddles the pycnocline. Without it
the spectrum of `A B` is not real and non-negative, and pairs of complex
eigenvalues appear: the modes of the cliff and of the terrace.

### The scheme

Five changes, all on exactly the edges the force acts along: the pairs of an
element without a thin column that moves its layers by the pairs, the subcell
interfaces between two columns that are not thin in an element with a thin
one (step 5), and the σ-surfaces of the columns that are not thin.

1. **The force is the anomaly's, and linear.** `ρ′_a = ρ_a − ρ̄(z_a)` with
   `ρ̄(z) = ρ(T̄(z), S̄(z))` at the node's own height at the stage's `η`, and
   the trapezoid rule for its pressure (the monotone cubic's harmonic-mean
   slopes are not linear in the density, so that force has no adjoint). At
   rest in the reference the force is zero, over any bed.
2. **The reference is advected by the tangent.** To the conservative
   advection the kernel adds, per edge and at both its ends,

   ```text
       ½ F_ab θ_ab [(C̄_b − C̄_a) − γ_a (z_b − z_a)] / m_a,
       γ_a = [C̄(z_{a+½}) − C̄(z_{a−½})] / H_a,
   ```

   `γ_a` the reference's mean gradient over the layer of `a` (between the
   σ-surfaces that bound it, so a column's gradients add up to the
   reference's change over it whatever its levels resolve),
   `θ_ab = s(r_ab)` the share of the reference's jump that the tracer's own
   jump along the edge holds: `r = clamp(ΔC_ab/ΔC̄_ab, 0, 1)` and the smooth
   step `s(r) = r²(3 − 2r)`, flat at `r = 0` and `r = 1` (until 2026-11-29
   `θ = r`; "The tangent's share" below), and none where `|ΔC̄_ab|` is under
   a millionth of the reference's range (its flat tails).
3. **The element's displacement.** The two ends' terms of an edge do not
   cancel: they add up to `F_ab τ_ab`,
   `τ_ab = (C̄_b − C̄_a) − ½(γ_a + γ_b)(z_b − z_a)`, the trapezoid rule's error
   of the reference's gradient along the edge. With `R = Σ F_ab τ_ab` over
   the element's edges, every layer of the element gets `−H Γ g R/N`: the
   element's stratification displaced at the rate `R/N`, in the shape of
   `g`, the stratification's residual about its own column's line in `z`
   (`Γ` less its least-squares line over the column's layers, weighted by
   their thickness), with `N = Σ m H Γ g` (`= Σ m H g²`;
   `Γ = −(ρ_T γ^T + ρ_S γ^S)`, its negative parts counted as zero). And the
   force leaves out, along every edge of the element, the trapezoid rule's
   error of the anomaly of the element's displacement `κ = Σ m H g ρ′/N`:

   ```text
       ½(ρ′_a + ρ′_b)(z_b − z_a) − κ [(ρ̄_b − ρ̄_a) + ½(Γ_a + Γ_b)(z_b − z_a)].
   ```

   `κ` is the regression of the anomaly on the stratification within the
   columns: a stratification displaced as a whole has its displacement
   (`ρ′ = κΓ` gives `κ`), and an anomaly that is uniform or linear in `z` in
   each column has none, so the force of such an anomaly is the trapezoid
   rule's, as without step 3. Where the levels see no residual in the
   stratification (one or two levels, or a reference quadratic in `z` over
   the element) they cannot tell a displacement from an offset: there `g = 1`
   (a uniform displacement, the element's mean anomaly as its `κ`), so that
   the inventories are kept in every case.
4. **The pressure's mean over a column is the anomaly's first moment about
   the bed.** Transports with a depth mean move the free surface, and a
   layer's centre rises through the reference (which is fixed in `z`) by
   `(1 + σ) ∂η/∂t`: the anomaly gets `Γ (1 + σ) ∂η/∂t` besides the
   advection's. Its partner in the force's work is the pressure's mean over
   the column, times the column's `∂η/∂t` (the proof below). So every
   column's pressure is shifted, by the same amount at every level, to

   ```text
       Σ_l Δσ_l p_l = Σ_l Δσ_l ρ′_l (z_l − B),
   ```

   the mean of the exact pressure of layers of uniform `ρ′` (the layer
   centres are the midpoints of their σ-surfaces, in every stretching of the
   crate). The trapezoid rule's own mean differs from it on stretched levels
   and by step 3's term. Only the depth-mean force changes, by a term of the
   size of the rule's error; a uniform anomaly still exerts none.
5. **An element with a thin column** (a shore element) moves its layers
   through the GLL subcell interfaces of the 2D wet/dry kernel. Between two
   columns that are not thin each layer carries (`subcell_layer_fluxes`,
   since 2026-12-25)
   `q_l = ½ m·(c_a Q′_a,l + c_b Q′_b,l) + Δσ_l F̄`, `Q′_l = Q_l − Δσ_l Q̄`:
   the central average of the columns' shear and its share of the barotropic
   flux, with `m` the interface's metric and `c` one, but
   `2 D_other / D_own` in a column more than twice as deep as the other. That
   flux moves the
   stratification along the element's sloping levels like any other. So such
   an interface is an edge of the graph:
   the reference is advected by the tangent along it (step 2, and step 3 for
   the element), and the force gets the adjoint of that. With `w`
   the line's quadrature weight and `⟨Δp⟩ = Σ_l Δσ_l Δp_l`, `∂p/∂x` at each
   of its nodes gets
   `½ w m [c (Δp_l − ⟨Δp⟩) + ⟨Δp⟩] / m_node`: the pair's own `Δp_l` where
   `c` is one. (From 2026-10-04 to 2026-12-25 the layers carried the shares
   `Δσ_l F̄` alone and the force was `⟨Δp⟩` at every level: the exchange had
   grown at rest with an e-folding of 38 min, "Follow-up: baroclinic exchange
   inside shore elements" above, before the reference took the vertical
   advection's error out. Without it a sheared current ended at the first
   subcell of a shore element as at a wall: `notes/3d-numerics.md`, "The wall
   inside a shore element".) An interface with a thin column on
   one side stays outside (the wet/dry front; the 2D kernel's hydrostatic
   reconstruction decides its flux). The flux written here is the central
   one of the two columns' transports, `½ m·(Q̄_a + Q̄_b)`; the 2D kernel's
   own is not that, and with
   `ShoreScheme::FirstOrder` the force is the adjoint of
   the flux that kernel then carries, `½ m·(h*_a ū_a + h*_b ū_b)` with its
   depths at the interface: `h*/D` times the term above at each node ("The
   shore elements' barotropic exchange" below).

In a fluid at rest in the reference `θ = 1`, the chord of (chord) cancels, and
what is left of the advection is

```text
    H_a ∂δC_a/∂t = −γ^C_a (H w)_a − H_a Γ_a R^C/N,
    (H w)_a = (1/m_a) Σ_b ½ δF_ab (z_b − z_a).
```

`w` is the rate at which the layer's water rises relative to its node,
`u·∇_σ z + Ω`: the horizontal part is the split-form derivative of the level's
height along the flow, the vertical part `Ω` averaged to the layer centre with
the trapezoid rule's weights, `½(Ω_{l−½} Δz_{l−½} + Ω_{l+½} Δz_{l+½})/H`. It
is defined by the force: `Σ_a m_a ρ′_a (H w)_a` is the sum (work), term by
term. Step 3 reads the same way: the force integrates the part `κΓ` of the
anomaly along each edge exactly, as `−κ(ρ̄_b − ρ̄_a)`, instead of by the
trapezoid rule. A stratification displaced as a whole within an element then
exerts no force within it but a depth-mean one (step 4's moment is the
midpoint rule's), where the trapezoid rule alone leaves the σ form's error
of the displaced profile at every straddle: the well-known limit of
subtracting a reference profile, that the error comes back once the
isopycnals move, is gone for the element's displacement.

What counts as a displacement decides what step 3 costs. Its first version
took `κ` as the plain projection of the anomaly on the stratification
(`Σ m H ρ′/Σ m H Γ`, a uniform displacement, taken back in proportion to
`H Γ`). Then any anomaly with a mean has a `κ`, and the force gets `κ` times
the trapezoid error of the reference along every edge, which at a straddle
is the tangent's overshoot: the independent review of 2026-11-21 found that
a state 0.5 °C off the reference everywhere, which is at rest, spun up to
0.21 m/s within 15 minutes over the unsmoothed cliff, and to 3.7e-2 m/s
within the hour on the terrace of the smoothed bed, where the scheme before
felt nothing. With the residual `g`, a uniform offset is exactly at rest
again (gate `an_offset_from_the_reference_stays_at_rest`, 1.2e-12 m/s), and
a general anomaly's `κ` is bounded by its correlation with the
stratification within the columns: the term is then of the size of the σ
form's own error of that anomaly at a straddle, not seventeen times it (the
review's second pass measured it at 0.05 to 0.9 of the force without it, for
a layer 0.5 °C warmer above 15 m and for a stratification displaced by 1 m
in half the basin; a stratification displaced everywhere by 1 m over the
cliff feels a tenth of the trapezoid rule's force).

The residual has a price of its own. Its weights `Γ g/N` sum to one with
both signs, so the take-back adds tracer in some layers of the element and
removes it in others, and it does not shrink with the error it returns: for
a smooth reference (an exponential over 100 to 2000 m) in a steep element
the review measured the largest take-back at a quarter of the reference's
advection while the element's error fell from 1e-4 to 4e-7 of it. It is
exchanged without loss with the force's term, it leaves a uniform tracer and
an unstratified layer alone, and under a thermocline it is of the size of
the error (0.35 for an error of 0.1 to 0.46). It is the tangents' own order:
replacing a chord by a tangent moves `½ F Γ′ Δz²` between the two ends of
every edge. But a new extremum can come of it, which the conservative
scheme's did not, and where the residual falls under its floor the take-back
changes to the uniform one at once.

### The statement and its proof

**Assumptions.** The reference is statically stable: with `ρ_T`, `ρ_S` the
equation of state's partials at the reference at node `a` (the code's density
depends on `T` and `S` alone), `Γ_a = −(ρ_T γ^T_a + ρ_S γ^S_a) ≥ 0`. The
equation of state is linear in `T` and `S`. The bed is continuous across
element faces. The state is at rest in the reference (`u = 0`, `η` flat,
`T = T̄(z_a)`, `S = S̄(z_a)` at every node). The force is the σ-pairs form.

**Claim.** For the semi-discrete scheme linearised about that state, between
walls, with any layer transports (with a depth mean or without; the free
surface follows them by the layers' continuity, and the layer fluxes are
their central ones),

```text
    ρ₀ Σ_a m_a H_a δu_a·(∂δu_a/∂t)_force + g Σ_{Γ_a > 0} m_a H_a (ρ′_a/Γ_a) ∂ρ′_a/∂t = 0,
    ρ′_a = ρ_T δT_a + ρ_S δS_a + Γ_a (1 + σ_a) δη_a :
```

the baroclinic force's work and the rate of the available potential energy
`½ g ρ′²/Γ` cancel, for the anomaly about the reference at the layer's own
height. Where `Γ_a = 0` the anomaly does not change. With the 2D module's own
exchange between the depth-mean flow and `½ρ₀ g η²`, and the viscosities'
dissipation `D`, the pseudo-energy

```text
    ½ρ₀ Σ_a m_a H_a |δu_a|² + ½ρ₀ g Σ_i m_i δη_i² + ½ g Σ_{Γ_a > 0} m_a H_a ρ′_a²/Γ_a
```

changes at `−D ≤ 0` less what the 2D module's Riemann fluxes dissipate. And
every element's inventories of `T` and `S` change only through its faces.

**Proof.** (i) From the scheme,
`m_a H_a ∂δρ_a/∂t = Γ_a [m_a (H w)_a − m_a H_a g_a R/N]`, with
`R = Σ_edges δF_ab τ_ab` and `τ_ab = (ρ̄_b − ρ̄_a) + ½(Γ_a + Γ_b)(z_b − z_a)`
the density's: `δρ` is the same combination of `δT` and `δS` that `Γ` is of
their gradients, and `ρ̄`'s chords of theirs. (ii) The momentum advection is
quadratic in the perturbation, Coriolis does no work node by node, the bottom
drag is quadratic and Smagorinsky's viscosity vanishes with the strain; the
force's work, by (work) with step 3's term, is
`ρ₀ Σ m_a H_a δu_a·∂δu_a/∂t = −g [b(δF, δρ) − κ R] − D`. (iii) The potential
energy's rate is `g Σ_a (δρ_a/Γ_a) m_a H_a ∂δρ_a/∂t = g Σ_a m_a δρ_a (H w)_a − g (Σ_a m_a H_a g_a δρ_a/N) R = g [b(δF, δρ) − κ R]`:
each edge gives `½ F_ab (z_b − z_a)` to `m_a (H w)_a` and
`½ F_ba (z_a − z_b)`, the same number, to `m_b (H w)_b`, and the second sum is
`κ` by its definition. The two rates cancel. (iv) The inventory: the edges'
terms add up to `R` in the element, and step 3 takes `Σ m H Γ g R/N = R` back.
(v) A depth mean. The sum (work) is by parts with the layers' continuity,
`Σ_b F_ab = −m_a (Δσ ∂η/∂t + Ω_{a+½} − Ω_{a−½})`: the pressure differences
along the horizontal edges become `Σ_a p_a Σ_b F_ab`, whose `Ω` part is the
vertical edges' share of `(H w)` (and of `R`, for step 3's term in the
pressure), and whose `∂η/∂t` part is `−Σ_i m_i ∂η_i/∂t Σ_l Δσ_l p_l`. The
anomaly's rate has `Γ (1 + σ) ∂η/∂t` more, which gives the potential energy
`g Σ_i m_i ∂η_i/∂t Σ_l Δσ_l ρ′_l (z_l − B_i)`. Step 4 makes the two equal,
column by column. (vi) A subcell interface carries `F_l = Δσ_l w ½ m·(Q̄_a +
Q̄_b)`, `Q̄` the columns' transports; `Σ_l F_l Δp_l` is the work of step 5's
force on them. (With the first-order shore flux it carries
`Δσ_l w ½ m·(h*_a ū_a + h*_b ū_b)` and the force has `h*/D` at each node:
the same sum.) ∎

The quantity is positive definite on the dynamic variables, with the weights
of the available potential energy of Holliday & McIntyre (1981); the operator
is skew-adjoint in that norm, the route of Bell, Peixoto & Thuburn (2017).
It holds for any mesh, bed, level distribution and reference, in particular
at straddles: `Γ_a` is the node's own stratification, whatever its
neighbours'. No weight is singular: the fastest mode is an internal wave's,
`ω² ≤ (g/ρ₀) max Γ · ‖w‖²`, and the displacement's rate `R/N` is of the size
of `w` itself (at a straddle `τ` is the reference's range and `N` the columns'
area times that range). But `w` has the level's slope in it, and that sets a
frequency of its own: see "The frequency along sloping levels, and the time
step".

The whole exchange is checked to round-off, with the actual kernels, by the
gate `the_reference_advection_and_the_pressure_gradient_exchange_pseudo_energy_exactly`:
random transports, without a depth mean and with one, and random anomalies,
the tracers at rest in a thermocline, on parallelograms and distorted
elements in both metric forms, on stretched levels, over a 5 → 125 m cliff,
across faces, with a shore element with dry nodes. The rate of the potential
energy (from the conservative tracer kernel about the reference plus
`add_reference_advection`, and the layers' rise with the free surface) and
the force's work agree to 1e-11 of their terms, and the inventory's rate is
round-off. Without step 4 the two differ by 8 % of the work for transports
with a depth mean on those levels (3 % on uniform levels: step 3's term), and
without step 5 by another 4 %. One term of the gate is the proof's and not
the model's, the layers' rise in part (v): see "Where the proof stops". In
time the exchange is checked
by `the_pseudo_energy_of_a_departure_from_rest_does_not_grow_over_a_cliff`
and by the spectrum probes in pseudo-energy coordinates (below).

### Conservation: what an edge cannot do, and the element can

*With single-valued fluxes between cells paired by level index, exact
conservation of a curved reference, the skew structure and bounded weights
exclude each other.* Let an edge treat its two ends with tangent increments
`t_ab` at `a` and `t_ba` at `b`. The tracer the edge creates is
`F_ab [ (C̄_b − C̄_a) − ½(t_ab − t_ba) ]`, zero only if the two tangents average
to the chord. The skew structure needs `t_ab = γ_a κ_ab` with `κ_ab` the
weight of `ρ′_a` in the force's term of that edge (`κ_ab + κ_ba = z_b − z_a`
for a consistent force). Both hold only for
`κ_ab = (z_b − z_a)(Ḡ_ab − γ_b)/(γ_a − γ_b)`, with `Ḡ_ab` the chord's slope:
between 0 and `z_b − z_a` where the chord's slope lies between the two ends'
gradients (a resolved profile), and unbounded where it does not (both ends in
weakly stratified water, the pycnocline between). That is the linearisation
of Tadmor's entropy-conservative pair density with the Casimir's weights, and
its stiffness (`chord/Γ` up to 100) is the result of 2026-10-04 again, from
the other side.

The way out is that conservation is needed per element, not per edge, and
every edge the force acts along lies within one element. The edges' errors
`F_ab τ_ab` are collected over the element and taken back as one more
vertical velocity in the shape of the stratification's residual (step 3),
which has a bounded adjoint in the force. Without step 3 the scheme of steps 1 and 2 is stable
too (it was the first prototype), but its tracer inventories drift at the
trapezoid rule's error: under a 0.5 m seiche over a 12 → 4 m slope with a
6 °C thermocline (`SlopingTide`), the basin's mean temperature changed by
4.5e-3, 9.3e-4 and 2.6e-4 °C over one period on 3, 6 and 12 levels (second
order in the layers' thickness), most of it secular. With step 3 the
inventories of `T` and `S` hold to 2e-14 on the same runs
(`a_curved_reference_keeps_constancy_and_the_tracers_inventories`).

### The frequency along sloping levels, and the time step

The exchange between the two energies has a frequency. In the pseudo-energy's
coordinates, `r = ρ′ √(g m H/Γ)` and `v = u √(ρ₀ m H)`, the pairs' part of the
operator linearised about rest is `[[0, −Bᵀ], [B, 0]]` on each level of an
element, with

```text
    B[i; i]  =  ½ N_i Σ_j (z_j − z_i) D_ij              (½ N ∇_σ z at the node)
    B[i; j]  = −½ N_i (z_j − z_i) √(m_j D_j / m_i D_i) D_ji
```

(`N² = (g/ρ₀) Γ`, `D_ij` the pair's derivative coefficients, `D_i` the depth).
Its eigenvalues are `±i` times the singular values of `B`: frequencies
`N |∇_σ z|`, the buoyancy frequency times the slope of the level. Step 3
adds a term of rank one per element to `B` (the element's error `R`, taken
back in the shape of `Γ g`); the bound below is for the pairs' `B`, and its
gate measures it against the operator with step 3 in it: under a thermocline
the bound holds with it, under a smooth reference the frequency can be a few
per cent above the bound (0.97 in the review's second pass). The frequency
the step is taken with has step 3's term in it.

That frequency is the hydrostatic equations' own: water that moves along a
surface of slope `s` through a stratification `N` oscillates at `N s` (the
frequency of the internal waves whose rays run along the slope). Where the
levels resolve the stratification they cross, the scheme of the full density
carried it too. Where a level crosses the pycnocline between two nodes it did
not: the chord gave it `(g/ρ₀) Δρ̄/Δz` in place of `N²` (the reference's change
over the level's whole rise: across the 15 → 300 m cliff 1.06 kg/m³ over
142.5 m against 0.25 kg/m⁴ at the node, 34 times less), and no conserved
quantity. The tangent takes the node's own `N²` for the whole
rise, which is what the node's water does to first order, and what the
adjoint needs.

An explicit step must resolve the frequency. The stages carry it on the
imaginary axis, and reach along it to `ω Δt = √3` (SSP-RK3) or
`√(√160 − 8) ≈ 2.156` (SSP-RK(4,3), whose stability polynomial is
`1 + z + z²/2 + z³/6 + z⁴/48`; `SspScheme::imaginary_axis_limit`).
`Hydrostatic3D::compute_dt_ssp` bounds the step with a reference only
(`TimeStepLimits::sloping_levels`; the local steps take it per element), in
two parts:

- **A bound on the frequency in every element**
  (`ReferenceFields::sloping_level_rate`): `√(‖B‖₁ ‖B‖∞)`, the row and column
  sums of `B`, where `z_j − z_i = (1 + σ)(η_j − η_i) − σ(B_j − B_i)` is
  bounded over the levels by each column's largest `N` and largest `N |σ|`.
  That is `O(nodes²)` per element and step, and the fields it reads are the
  first stage's. In a shore element the edges are step 5's subcell interfaces
  and the partner is the depth-mean velocity, `v̄ = ū √(ρ₀ m D)`:
  `B[a, l; a] = ¼ N_al √Δσ_l (z_b − z_a)_l w m/m_a` and the same times
  `√(m_a D_b/(m_b D_a))` for the other end, bounded in the same way. The gate
  `the_sloping_level_rate_bounds_the_pairs_frequency` assembles both `B`s
  from the kernels, column by column, on parallelograms and distorted
  elements in both metric forms over a 5 → 125 m cliff with a shore element:
  the bound is 1.07 to 1.54 times the largest singular value on the pairs
  and 2.1 to 3.1 times on the shore element's interfaces.
- **The frequency itself where the bound could set the step**
  (`ReferenceFields::sloping_level_frequency`): the largest singular value of
  the element's `B` with step 3's term in it, by power iteration on `BᵀB`,
  applied pair by pair (step 3's term in density: `−s n √(m D Δσ)/W` times
  `Σ h e` over the pairs, with `e = 2(ρ̄_j − ρ̄_i) + (Γ_i + Γ_j)(z_j − z_i)`,
  the transpose of the force's displacement term). The same gate holds it
  within 1 % of the kernels' operator (0.4 % at most, from below). An element
  is measured when its bound comes within a factor 1.5 of the step the other
  bounds allow.

The step keeps `ω Δt ≤ 0.85` of the scheme's reach with the measured
frequency (`Hydrostatic3D::SLOPING_LEVEL_MARGIN`): 1.47 for SSP-RK3, 1.83 for
SSP-RK(4,3). The margin is for what the element's operator does not count
(the splitting from the barotropic pass, the faces, a nonlinear equation of
state, the iteration's approach from below). On the 15 → 300 m cliff the rest
state holds for 6 h up to 1.15 times the reach with either scheme and is lost
at 1.3 times (`probe_sloping_level_step`): the model's step is a factor 1.35
to 1.5 below where it fails there.

In an element with a thin column the flow along the interfaces is the
barotropic pass's, not the stages', and where its limit lies has not been
derived or measured: the step keeps `ω Δt ≤ 1` there with the bound (2 to 3
times the frequency), whatever the scheme.

Until 2026-11-21 the rule was `ω Δt ≤ 1` with the bound everywhere: 2.1 to
3.2 times below the scheme's reach where the pairs set it, and it set the
production step (see `notes/geometry-mesh.md`, "The check on real data").

So the cure does need a shorter step, exactly where `N |∇_σ z| Δt` was above
the limit and the old scheme did not see it. The numbers are under
"Measurements": none on the fixture cut from the Frøya bed, a factor of 4 on
the cliff slice. What would give the step back is a force and an advection
that do not act along the levels at all (pairs by depth, below), not a
weight: scaling the pair's term of the force by a factor below one, with its
adjoint, keeps the skew structure but leaves a uniform anomaly `ρ′` with a
force `g ρ′ Δz/ρ₀` along every sloping level. The pairs' routes do give it
back (2026-12-07, off by default; "Pairs at equal heights" below): the
cliff slice steps at advection's 111 s with them.

### Where the proof stops

- **A state that is not the reference.** Only the share `θ` of the
  reference's stratification that the tracers hold along an edge is advected
  by the tangent; the rest of their jump is advected conservatively, as
  before. A column at a fraction `b` of the reference's strength takes
  `θ = s(b)` (exact for `θ = r`, which the share was until 2026-11-29); a
  mixed column gets nothing (constancy, gate
  `the_reference_advection_keeps_constancy_a_linear_reference_and_the_elements_inventories`);
  another shape of profile is in between, and has no proof. The reference is
  fixed in `z`: under a tide the levels move through it, and the anomaly is
  the physical one (differential stretching over a slope makes real
  gradients, which a reference that followed the σ-levels would hide). The
  force's displacement term is linear in the anomaly whatever its size: an
  anomaly that is uniform or linear in `z` in each column has none, and for
  another that is not a displacement (a river plume over a cliff) it is `κ`
  times the trapezoid error of the reference along the edge, with `κ` the
  anomaly's regression on the stratification within the columns: of the size
  of the σ form's own error of that anomaly at a straddle. Under flow with
  `0 < r < 1` at a straddle the tracer's own jump is advected at up to 1.5
  times the tangent's rate over the chord's (up to 34 on the cliff slice),
  and with no extra rate where `r` is 0 or 1 ("The tangent's share"). `θ ≤ 1`
  bounds the jump that is treated so, not its rate, and the step's bound has
  no velocity in it: by the same estimate as for `B`, the rate over the
  bound's `ω` is about `u N ρ₀/(2 g Δρ̄)`, 0.7 at 0.3 m/s on the cliff. No
  gate runs a tide over an unsmoothed straddle (a seiche since 2026-12-07,
  with the scheme at equal heights:
  `a_seiche_over_a_steep_shore_keeps_its_tracers_in_range`). And only the
  reference, with
  or without a uniform offset, is held at rest: another stratification that
  is at rest in the ocean (a layer 0.5 °C warmer above 15 m) reaches
  2.6e-2 m/s over the cliff and 1.2e-2 m/s on the smoothed terrace within
  the hour by the σ form's error of its anomaly, with step 3's term or
  without (the review's second pass).
  **Measured under flow (2026-11-29): a mixed tracer does not stay
  constant.** One T and S everywhere under the stratified reference, in a
  0.5 m seiche between the walls of the Frøya coastline's 2926 patch
  (`probe_patch_seiche` with `DGRS_FRACTION=0`): with the linear share T
  was constant to 1e-13 for five minutes, then left by 1e-11 °C at 8 min,
  6e-10 at 10 min, 4e-8 at 12 min, 3e-5 at 15 min and 0.6 °C at 20 min,
  an e-folding of 28 s, the same at 1 s steps as at 5 s, and with the
  first-order shore flux or without. It started in the bed layer of a
  13.6 m column of an element with no thin column that goes from 7 m to
  101 m of water. Without the tangent's advection of the reference it
  stayed constant. Cured by the share's form ("The tangent's share" below:
  6e-12 °C after 90 minutes, gate
  `a_mixed_column_stays_mixed_in_a_seiche_over_a_steep_shore`). What the
  same runs show besides, and what is not cured: such water is not at rest
  under the reference. Its anomaly is the reference negated, whose σ-form
  error drives layer speeds of 0.5 to 1.4 m/s over the patch's straddles
  (with or without the reference's advection; none without a reference,
  where its density is uniform). A stratification at half the reference's
  strength leaves its range by 1.4 to 5 °C within two hours whatever the
  share (2 to 4 °C with the runs' limiter, 2 to 9 °C with no reference at
  all). The reference cures the σ form for itself and its displacements;
  water that is neither, over a bed that is not smoothed, keeps the σ
  form's error of its anomaly (TODO P1.3). **The pairs at equal heights
  (2026-12-07, off by default) take that error out of the fully wet
  elements**: the section "Pairs at equal heights" below has the scheme,
  its argument and what it leaves.
- **The layers' rise at the centre.** Step 4 pairs the layers' rise with the
  reference's gradient over the layer, `Γ (1 + σ) ∂η/∂t`, as the tangent and
  the potential energy's weight take it. The model's reference is taken at
  the layer centre, and changes with the free surface at its gradient
  there. The two agree where a layer resolves the reference. Across a layer
  that does not, the exchange with a depth-mean flow misses by their
  difference: with the gate's random transports and anomalies over the
  5 → 125 m cliff under an 8 m thermocline, 3.0e-2, 1.4e-2, 7.6e-4 and
  4.5e-7 of the sum of the identity's terms' magnitudes on 6, 12, 24 and 48
  levels (of the work itself, which is their net: 10 %, 44 %, 1.6 % and
  1e-5). The steep fixtures, 20 levels in 300 m under an 8 m pycnocline, are
  on the unresolved side of that. And the
  pressure's mean being the midpoint rule's moment makes the force of an
  anomaly linear in `z` second order instead of zero: a depth-mean force
  that is a gradient (3 °C over the cliff's 300 m: 1.2e-4 m/s while the free
  surface adjusts, against 1e-7 without step 4). On the terrace fixture step
  4 changes nothing measurable (100 vectors: 0.99979 with it, 0.99980
  without).
- **The layer centres are the midpoints of their σ-surfaces** in every
  stretching of the crate, which step 4 uses (a uniform anomaly's pressure
  then has its moment as its mean). `SigmaGrid::from_levels` accepts others:
  there a uniform anomaly gets a depth-mean force of the centres' offset.
- **Layers without stratification.** Where `Γ = 0` the potential energy has
  no weight for an anomaly that the force still feels: the claim is for
  `ρ′ = 0` there. An element with no stratified layer at all takes no tracer
  back.
- **One or two levels, or no residual.** Step 3 then falls back on the
  uniform displacement, and a state offset from its reference is not held at
  rest where the tangents make an error (the review's first finding, in
  that corner).
- **The barotropic mode.** The exchange is exact for the central layer
  fluxes, whatever their depth mean (steps 4 and 5, with the limit above).
  The depth mean of the force reaches the 2D module as the slow forcing, and
  the layers carry their shares of the 2D mass flux. With
  `ShoreScheme::State` (the default until 2026-12-27) that flux is not the
  central one of step 5: on a shore element's subcell interfaces it is the
  2D kernel's Riemann flux of hydrostatically reconstructed, limited states,
  with a depth at the interface and not the two columns' mean transport.
  Worse, with the limited slopes that flux is not the adjoint of the 2D
  kernel's own pressure force, and the free surface that answers the
  stratification's depth-mean force does work on the flow: the growing mode
  of the Frøya coastline's element 2926 ("The shore elements' barotropic
  exchange" below, which has the cure and its statement). With the switch
  on, what is left without a partner there is the dissipative part of the
  mass flux moving the stratification against the anomaly's own pressure
  difference (bounded, not signed; the same at the faces, where it moves no
  reference along a level but lifts the layers; at the faces a square since
  2026-12-07 with `Hydrostatic3D::with_mass_flux_head`, off by default:
  over a cliff with the pairs at equal heights the rest state grew on it.
  On the subcell interfaces the same head was built, measured and taken
  out, and the term stays as it is here: "Pairs at equal heights" below),
  and:
  - an interface to a thin column, which the 2D kernel moves water through
    and the scheme leaves outside (no tangent, no force). With the switch
    on, this is where the rest state still grows, slowly, wherever a thin
    column holds water beside deep ones (measured 2026-11-29, below): the
    2926 fixture at thin depths of 1.2 m and above, where the 1.1 m column
    in the middle of an element of 19 to 44 m columns becomes thin, and the
    slice of 0.5 m columns beside 150 m at a thin depth of 1 m (closed
    2026-12-07 behind `Hydrostatic3D::with_thin_interfaces_at_heights`, off
    by default: the exchange at the thin column's heights, "Pairs at equal
    heights" below);
  - (closed 2026-11-29) an element whose shallowest column lies between
    the thin depth and twice it: since 2026-11-27 its layers move on the
    subcells (`Hydrostatic3D::SUBCELL_DEPTH_RATIO`), but the force took the
    pairs' volume term there, level by level, as for a fully wet element: a
    force with no transport to answer it. Now such an element is a shore
    element for the force and for the step's bound, with the switch or
    without (part 3 of the cure below). The 2926 fixture has no such
    element at a thin depth of 0.1 m or of 1 m (its two columns of 0.12 m,
    and its ten columns between 1 and 2 m, all lie in elements that also
    have a thin column). It has two at 0.5 m and nine at 2 m, and with
    parts 1 and 2 alone it grew at rest at every thin depth tried between
    0.5 and 3 m (the independent review's runs; here, with part 1 and the
    columns' force, the 1800 s map's leading eigenvalue at 1.5 m is 3.52).
    The default grew there too: at 2 m a converged pair at 2.84 per
    1800 s, at 0.5 m a pair at 1.10 besides its own mode.
- **A discontinuous bed.** Across a face whose two sides are at different
  heights the upwind face value advects the background at a rate set by
  `|F|`, and the force's face term has a `ρ′ Δz` part: neither is covered.
  Every bed pipeline of the crate gives a continuous bed.
- **An equation of state that is not linear in T and S.** `Γ` is taken with
  the partials at the reference, and the reference density's chords differ
  from the tracers' at the equation's curvature: the exchange is exact up to
  that.
- **Time.** The 3D stages are SSP-RK3 (dissipative on the imaginary axis
  below `|ω|Δt = √3`), the barotropic pass is filtered and its slow forcing
  extrapolated by AB3. No proof; the step maps below contract, at steps
  within the bound of the section above. Above it the rest state blows up
  within the hour (the cliff at 72 s). Over hundreds of hours the volume,
  the heat and the salt drift by the round-off of SSP-RK3's last
  combination, whose weights sum to `1 − 2⁻⁵⁴`; the pseudo-energy about a
  fixed rest state counts that as a departure and rises on it from about
  800 h on one slice ("Pairs at equal heights", "After hundreds of hours").
- **The implicit part of the vertical advection** (above an outflow Courant
  number of 0.4) is upwind in the full tracer, as before. It is zero at rest.
- **Limiters, mixing.** A limiter or a diffusion changes the tracers at rest
  only if it acts on the reference itself; give the limiter the same profile.
  Under flow over a straddle, and for water that is not the reference, a
  layer's mean in an element is no water's value at any height and the
  limiter itself takes the tracers out of range (1.6 to 5 °C on the 2926
  patch): `TracerLimiter3DConfig::with_columns_at_heights` (2026-12-07;
  "Pairs at equal heights"). It is on by default since 2026-12-25, for the
  σ-pairs too: about the layers' means the limiter cooled the bed corners of
  the nested Frøya run by 1 to 2.4 °C (`notes/3d-numerics.md`, "The limiter
  that cooled the bed").
  GLS mixing changes the stratification, and the state then drifts from the
  reference (see the first item).
- **An element switching between the pairs and the subcells** within a step
  (a column crossing the thin depth): the force decides by the stage's
  depths, the layers by the barotropic pass of the step. At rest they agree.

### Routes ruled out on the way

- **The pair density with its stiff part implicit** (piece 3 of 2026-10-04).
  The stiff couplings are not local to an element and level: the vertical
  pairs are stiff too where 20 levels in 300 m do not resolve an 8 m
  pycnocline (`chord/Γ` ≈ 100 between adjacent levels), and they couple every
  level of a column through `Ω`. The solve would be 9 nodes × levels ×
  (u, v, T, S) per element and stage, with the reference's inverse map in it.
  The tangent scheme is that scheme with the stiff remainder (the chord minus
  the tangent, and its partner in the force) left out of the edges and its
  total kept by the element.
- **A weaker force at straddles** (the conservative chords kept, the force
  made their adjoint with node weights `g/γ̂_a`, `γ̂_a` the steepest chord at
  the node). Skew and conservative, but the internal waves of every column
  beside a cliff slow by `√(Γ/γ̂)`, up to 7×: the physics pays, not a
  truncation error.
- **Pairs by depth** (z-pairs, shaved cells, LSC²). A pair at one height
  advects no background at all, so nothing needs repair. It replaces the
  layer graph (a pair's flux lands in another level of the neighbouring
  column, and a deep layer beside a shallow column has no partner), the mode
  splitter's shares and the 2D/3D identity with it. Not needed for rest; it
  would also remove the σ form's error of the anomalies that are not a
  displacement (Parked, P1.3). (2026-11-30, 2026-12-07: it need not replace
  the graph. A pair's flux taken by a route of hops at equal heights and
  climbs within the columns leaves every node's net volume, the shares and
  the identity as they are: "Pairs at equal heights" below.)
- **The redistribution with other weights.** Taking the element's error back
  in proportion to each tracer's own gradient makes the force's partner
  divide by `Γ` (stiff where `T` and `S` compensate in density). In
  proportion to `H Γ` for both tracers it is a uniform displacement, whose
  partner in the force is the plain projection of the anomaly on the
  stratification: bounded, but it gives every anomaly with a mean a force
  at straddles (the review's finding, under step 3). In proportion to
  `H Γ g` it is the scheme's.
- **The redistribution without its partner in the force.** The element's
  displacement then feels the trapezoid rule's force of its own anomaly,
  `κ τ` along every edge, which drives the fluxes that the redistribution
  answers with more of the same displacement: `∂²κ/∂t² = +κ |L τ|²/N` (`L`
  from the pressure differences along the edges to the fluxes they drive),
  growth at every straddle. Not run.
- **Cancelling the reference's advection where the force has no term** (the
  first prototype did, on shore elements' subcell interfaces). It gives up
  conservation to first order under a tide, and the 30-vector spectra were
  the same with and without (terrace 0.9977 against 0.9979, shore slice
  0.9974 against 0.9973). What those interfaces needed was the force's
  partner (step 5).
- **A weight below one on the pair's term of the force, with its adjoint in
  the advection**, to take the frequency `N |∇_σ z|` out of the levels that
  do not resolve the stratification they cross. It keeps the skew structure,
  but the pair's term and the pressure difference cancel for a uniform
  anomaly only at weight one: a uniform `ρ′` of 1 kg/m³ across a level that
  rises 142 m would get a force of `g ρ′ Δz/ρ₀` times the weight's defect,
  1 m/s in minutes. A window-mean gradient at the node (so that the tangent
  never exceeds the reference's range over the pair) makes the node's
  vertical advection of the reference too weak by the same factor instead.

### What the probes showed on the way to steps 4 and 5

Steps 1 to 3 were the scheme of the first day, with a proof for transports
without a depth mean. Its 30-vector spectra contracted (terrace 0.99795 for
the pseudo-energy norm over the half hour). More Krylov vectors did not: on
the terrace the leading Ritz value was 1.00099 at 60 vectors and 1.01272 at
100 (real, residual 5e-2), in the bed layers' tracers of the shore elements
and in the barotropic fields, and the pseudo-energy of a random departure,
0.1477 of its start after 96 h, was 0.1507 after 144 h. Three things were in
that, and the harness and the scheme have each changed for them.

- **The conserved totals have neutral directions.** A departure that changes
  the volume, the heat or the salt ends in another state at rest (a uniform
  `T` or `S` offset is one, with step 3 as it is now), an eigenvalue of
  exactly 1. Arnoldi approaches it slowly and from both sides,
  because its tracers settle over days: on the day map of the fully wet
  cliff slice the leading Ritz value was 1.040 (residual 2.8e-2), and its
  vector's barotropic part was 99.9 % a uniform `η` over all eight elements.
  The step map keeps the three totals, so the departures that change none of
  them are an invariant subspace. The probes now take the map on it (a
  uniform `η`, `T` and `S` are taken out of every departure before it is
  advanced; `DGRS_DEFLATE=0` for the whole space), and the same day map gives
  1.0009 for the norm and 0.9999 for the leading Ritz value (land beside
  300 m: 1.00004 and 0.9972).
- **The anomaly is about the reference at the layer's own height**, which
  rises with the free surface: `ρ′ = ρ_T δT + ρ_S δS + Γ (1 + σ) δη`. The
  probe's coordinates had the first two terms only (`EnergyCoordinates`).
- **The identity with a depth mean.** With the gate's transports left with
  their depth mean, and the layers' rise in the anomaly's rate, the
  potential energy's rate and the force's work differed by 8 % of the work
  (3 % on uniform levels), and by 4 % more with the shore element in the
  mesh. The two terms of the first are in the proof's part (v): the
  trapezoid pressure's mean over a column is not the anomaly's first moment
  on stretched levels, and step 3's term in the pressure has a mean with no
  partner. The second is the barotropic flux on a shore element's subcell
  interfaces, which moved the stratification along the levels with the
  chord and with no force answering. Steps 4 and 5 are the cures, and the
  identity is exact with them.

On the terrace, with the totals taken out, 100 vectors gave 1.00987 for the
norm and a leading Ritz value of 1.00613 (e-folding 82 h, tracers) before
steps 4 and 5, and give 1.00031 and 0.99979 with them. Step 5 is what did
it: without step 4 the same map gives 1.00032 and 0.99980.

### The independent review (2026-11-21)

A reviewer that had not seen the reasoning (a separate agent, with the diff
and this section only) re-derived the work identity with the faces, the
pairs' fluxes in both metric forms, step 2's two-end sum, step 3's adjoint
and the inventory, step 4's algebra, step 5's coefficient, sign and weights,
and `B` with both bounds, and found them right. It ran what the gates did not:

- **A state uniformly off the reference spun up** (0.5 °C: 0.21 m/s within
  15 min over the cliff, 3.7e-2 m/s within the hour on the terrace; the
  scheme before felt nothing). Step 3's displacement was the plain
  projection of the anomaly on the stratification, so a uniform anomaly had
  one, times the trapezoid error of the reference along the edges. Two
  things had hidden it: the fjord gate had been ported with a hand-built
  reference without displacements, and the probes' "conserved totals"
  removed exactly the uniform `T` and `S` departures as other states at
  rest, which in that scheme they were not. Cured: the residual `g` of step
  3; the fjord gate goes through the model's own path; the gate
  `an_offset_from_the_reference_stays_at_rest`.
- **The layers' rise at the layer centre** is not the proof's rate where a
  layer does not resolve the reference, and **step 5's flux** is the central
  one only in the gate: both are under "Where the proof stops" now, the
  first with its size by the number of levels in the exchange gate.
- **An automatic reference under a balanced reference state** changed the
  force that state was computed for: `ensure_reference_profile` takes none
  where a balanced reference is set.
- **No gate has flow over an unsmoothed straddle** with a state that has
  left the reference (`0 < θ < 1`): one probe since, the seiche under
  "Measurements"; the rest is the full-mesh check, and after it a tide on
  the unsmoothed bed before `slopes_3d` stops being the default.
- It also found the 3 h terrace gate deleted (restored, unchanged), no
  threshold loosened and no horizon shortened, and the write-up overstating
  ("stable by construction", "cancel exactly for any layer transports"):
  the claim is now stated for the exchange that is proved, with the central
  fluxes.

Its second pass, on the cure, confirmed the adjoint pair and the inventory
with the residual (5e-13 and 9e-17 of their scales), the offsets at rest on
the cliff, the 15 → 60 m step and the terrace (≤ 2.3e-12 m/s), and that the
term is now at most the size of the force without it. It found the
inventories lost on one and two levels and under the residual's floor (no
residual, no take-back, but an error to take back: cured by the uniform
displacement there, and gated on 1, 2 and 6 levels and for a nearly
quadratic reference), the take-back that does not shrink with its error and
the bound that a smooth reference can exceed by 3 % (both stated above, the
second in its gate), and three sentences still too strong, which are
corrected.

### The shore elements' barotropic exchange (2026-11-29)

The check on real data (`notes/geometry-mesh.md`) left one failure: on the
Frøya coastline bed that is not smoothed, element 2926 grew at rest from
11 h. Its fixture (`tests/data/froya_shore_patch_2926.txt`, 52 elements) has
a converged real eigenvalue of the 1800 s step map, 1.272056 (e-folding
2.1 h, residual 1.6e-11 at 100 vectors), the same at half the step: a nearly
uniform depth-mean flow through a shore element whose nodes go from 71 m of
water to land, with almost no `η`, and an anomaly in the bed layer of its
18 and 24 m nodes. "Where the proof stops" named two suspects for a shore
element: the Riemann flux's dissipation, which moves the stratification
with no partner, and an interface to a thin column. Neither is the cause.

**What the mode needs** was found with switches in the probes (the table is
in `notes/geometry-mesh.md`, "The shore elements' barotropic exchange";
largest growth of the norm / leading Ritz value at 30 vectors, 1.2746 /
1.2721 with none):

- not the step (the same at 2.5 s), Coriolis (1.3132 without) or pooled
  volume sources (none in the run); and it is a shore element's (the water
  raised by 4 m, so that no column is thin: 0.9986);
- not the dissipation of the 2D mass flux, on the subcell interfaces
  (1.2438 without) or at the faces (1.2685);
- not step 5's weights: with the force made the exact adjoint of the flux
  the reference is advected with, and the rest of the flux advecting the
  reference by the chord or not at all, 1.2861 and 1.2757; step 5 damps the
  mode (1.4486 without it);
- **the limited slopes of the 2D kernel's subcells.** With the nodes'
  velocities in the mass flux 1.0954; with the free surface not
  reconstructed 1.0963; with both 1.0061; and with subcells that are first
  order in the departure from rest, *and their momentum flux's dissipation
  switched off* so that nothing new damps the flow, 0.9992 (1.0886 without
  step 5).

**Since 2026-12-23** the element faces of the 2D kernel carry the shear with
the water where HLL damped it at the speed of the surface waves
(`hydrostatic_hllc`), and the departure falls here with the default subcells
too, for 36 h (0.215 of its start; 1.1e12 with HLL). The rest of this section
was measured with HLL at the faces. The pair it derives is still missing
with the limited slopes: that they hold is this patch's measurement, not a
property of the scheme (`notes/2d-numerics.md`, "The shear at the element
faces").

**The cause.** In a subcell element the 2D wet/dry kernel reconstructs the
depth, the free surface and the velocity in every subcell with limited
slopes and takes the hydrostatic HLL flux of the two face states at each
interface. For a small departure `(δη, u)` from lake at rest its mass flux
through the interface between the nodes `a` and `b` of a line is

```text
    F̂ = ½ h* m·(u⁻ + u⁺) − ½ |m| √(g h*) (η⁺ − η⁻),
```

with the *face* values of the velocity and the free surface (`m` the
interface's metric, `h*` the smaller of the two face depths). The force on
the nodes' transports comes from the same face states. Write the kernel
about rest as `∂η/∂t = −A ū`, `∂ū/∂t = −g P η + f`, with `A` the divergence
of the fluxes as a map from the nodes' velocities, `P` the pressure force
as a map from the nodes' free surfaces, and `W = diag(m D)`,
`M = diag(m)`. Then

```text
    d/dt [½ ūᵀW ū + ½ g ηᵀM η] = −g ηᵀ(M A + Pᵀ W) ū + ūᵀW f,
```

and the exchange is skew, up to the fluxes' jump terms, only if the mass
flux is the adjoint of the pressure force. With the limited slopes it is
not (measured: the gate below). Reading the kernel, three things stand in
the way: the face values of `η` and of `u` come from three-node stencils
through limiters that are at their kink at rest (`u = 0`, `η` flat), so
they are not linear in the nodes' values; the stencil of the flux's
velocity is not that of the force's free surface; and the bed at a face,
`η_face − h_face`, moves with the free surface where the limiters of `η`
and of `h` take different branches. Which of them matters most was not
separated beyond the switches above (the velocity in the mass flux, then
the free surface).

In a 2D run nothing drives that term: a flow without divergence leaves `η`
alone, and the gravity waves are damped by the jump terms. In a 3D run the
force `f` is the stratification's depth-mean one. The free surface answers
it within a barotropic time, so that the flow stays without divergence in
the kernel's own sense (`A ū ≈ 0`: the mode has almost no `η`), and the
pressure force of that free surface is of the size of `f`. Its work on the
flow, the term above, is then of the size of the force's own. So the
exchange between the stratification and the depth-mean flow, which the
scheme pairs, is undone by the 2D kernel's between the flow and the free
surface. That reading is an argument, not a proof; what is measured is that
the mode goes when the kernel's exchange is made skew with its momentum
jump term switched off, so that nothing new damps the flow (0.9992), and
comes back when step 5 is taken out as well (1.0886). In the kernel alone:
about lake at rest with shorelines, the energy `½ Σ m (h|u|² + g δη²)` of a
small departure changes by minus the Riemann fluxes' jump terms to seven
digits with subcells that reconstruct the bed alone. The original control
with limited slopes lost 0.2 to 2.7 % less energy. The test now includes
fully wet subcell elements and uses the jump terms derived below. The
limited slopes give a rate 0.13 to 3.0 % away from that sum
(`test_bed_subcells_exchange_is_skew_about_rest`, P1 to P3, smooth and
rough beds).

**The cure** has three parts. The first two are
`ShoreScheme::FirstOrder` (`Hydrostatic3D::with_shore_scheme`; a case
file's `[three_d] shore_scheme`), and of `ShoreScheme::ShallowLines`, the
default since 2026-12-27 ("The lines that keep the flux differencing"
below); the third is `ShoreScheme::State`'s too, the default before.

1. **Subcells that are first order in the departure from rest.** The
   barotropic pass of the 3D model moves the water of its subcell elements
   with `SubcellReconstruction::Bed` (`reconstruct_subcell_bed`): every
   subcell has its node's free surface and velocity, over a bed with the
   limited slope of the depths under the node's own level,
   `max(0, η_c − B)` at the three nodes. That is the first-order scheme of
   Audusse et al. (2004) on a piecewise linear bed. Lake at rest, the
   flooding of a dry node below the water beside it and the mass are kept
   as before (gate
   `test_bed_subcells_keep_lake_at_rest_mass_and_flood_dry_nodes`), and the
   mass flux is an HLL flux of one pair of states, so its positivity is
   that scheme's. About rest, let `Δ` be the difference from `a` to `b`
   and `χ = 1` if any node in the element is below `h_dry`, otherwise zero.

   ```text
       F̂ = ½ h* m·(u_a + u_b) − ½ |m| c Δη,                c = √(g h*),
       w J ∂(D u)_a/∂t = Σ over the two interfaces of a:  −½ g h* Δη m ± χ ½ |m| c h* Δu,
   ```

   Each interface has its own `h*`, `m` and differences (`+` towards
   `b`, `−` on the interface before `a`). The pressure term is
   what the fluxes' pressure parts, the hydrostatic corrections
   `½g(h² − h*²)` and the subcell's bed term add up to. Within a subcell
   the free surface is the node's, so the bed term is `½g(h_R² − h_L²)` of
   its two face depths and cancels the corrections' `½g h²`, whatever the
   face beds are. What is left at an interface is `¼g(h*_a² − h*_b²)`, and
   `h*_b − h*_a = Δη` where both sides are wet there. (Where every bed of
   a subcell's stencil lies under the node's level the face beds do not
   move with that level. Beside a bank, a neighbour whose bed is above it,
   the limited slope can, and a face bed with it; that changes `h*`, which
   only multiplies `Δη` and `u`: second order. The gate has such banks.)
   So the force on `D u` is the adjoint of the first part of the flux, and

   ```text
       d/dt ½ Σ m (D |u|² + g δη²) = −Σ_interfaces w |m| ½ c (g Δη² + χ h* |Δu|²),
   ```

   with the faces' and the walls' jump terms besides.

   **Momentum damping on a submerged shoal (2026-12-16).** Full HLL
   diffused momentum at the gravity wave speed even on submerged
   shoals where a standalone 2D run uses the DG volume term.
   On a bed-only subcell interface between two wet nodes (`χ = 0`),
   let `h_c` be the smaller of the two
   hydrostatically reconstructed depths. The HLL jump now takes

   ```text
       Δ(hu) − (1 − θ) h_c Δu,     θ = min(1, max(|u_a|, |u_b|) / √(g h_c)).
   ```

   Both velocity components use the same factor. Where either side is
   dry (`h_c ≤ h_min`) or either node is (`χ = 1`), take `θ = 1`. (Until
   2026-12-27 a dry node anywhere in the element did that to all of its
   interfaces.) The jump in depth keeps its full
   momentum contribution at constant velocity. The HLL mass flux, its
   pressure head and the one-sided fluxes all stay as before. On the
   submerged shoal both `θ h_c Δu` and the momentum of the excess depth
   are second order in a disturbance from rest. Their work drops out of the
   quadratic energy balance above. Element faces keep their full jump
   terms. The earlier measurements in this section used full HLL. The
   [channel comparison](../notes/geometry-mesh.md#tidal-transport-across-a-shoal)
   gives the results with the reduced damping and its limits.

   A 2D model run on its own keeps the limited slopes (`SubcellReconstruction::State`, the
   default of `SWEPhysics2D`).
2. **Step 5's force as that flux's adjoint.** The layers carry their shares
   `Δσ_l F̂` and the reference is advected by the tangent along the
   interface, as before. The depth-mean force is now the adjoint of
   `½ h* m·(u_a + u_b)`, each column's velocity with the interface's depth
   and not with its own (`ShorePairing::InterfaceDepths`,
   `subcells::interface_depths`): `∂p/∂x` at the nodes `a` and `b`, every
   level, gets `½ w m (Σ_l Δσ_l Δp_l) (h*/D_node) / m_node`. Across a
   71 m to 4 m interface that is a seventeenth of the force the deep column
   got before; the shallow column gets up to twice what it got (2.0 is the
   largest share on the fixture, by the review's count). The step's bound
   in a shore element takes the same weights
   (`SlopingElement::interface_shares`).
3. **The force follows the layers in every element on the subcells.** An
   element's layers move through its subcell interfaces wherever the barotropic pass moves it on the
   subcells: with a column shallower than twice the thin depth
   (`Hydrostatic3D::SUBCELL_DEPTH_RATIO`), thin or not. The force took its
   depth-mean term only in an element with a thin column. In one whose
   shallowest column lies between the thin depth and twice it, it took the
   pairs' volume term, level by level: a force with no transport to answer
   it. The force and the step's bound take the layers' criterion
   (`subcells::on_subcells`: the 2D kernel's test, a node shallower than
   its subcell depth, `Hydrostatic3D::subcell_depth`, at the state the
   force is taken of), with either pairing, on the CPU and on the device.
   The independent review found the gap with the switch on: the 2926
   fixture has no such element at the two thin depths in use, and with
   parts 1 and 2 alone it grew at rest at 0.5 m to 3 m (the table below).
   The default had the same gap and took the criterion too (2026-11-29):
   its bits change where an element's shallowest column lies between the
   thin depth and twice it, and nowhere else. The criterion's gate is the
   exchange identity with a pass that moves elements on the subcells with
   no thin column, under either pairing: it holds to 1e-11 of its terms,
   and with a thin column alone making a shore element it misses by 1e-2.
   What is left at the layers' side is the flags' source: the force reads
   the depths at the stage, the layers the pass's flags (an element the
   pass moved on the subcells throughout), which differ where a column
   crosses twice the thin depth within a step.

**The statement for a shore element.** With both, linearised about rest in
the reference, with `𝒫 = Σ_l Δσ_l Δp_l` the mean over the column of the
pair's pressure differences that step 5 takes (per `g`, the element's
displacement term in it), the pseudo-energy's rate from the subcell
interfaces between two columns that are not thin is

```text
    −Σ_interfaces w |m| ½ c ρ₀ [g Δη (Δη + 𝒫/ρ₀) + χ h* |Δū|²].
```

*Proof.* The free surface's energy changes at `ρ₀ g Σ F̂ Δη` (each interface
moves `w F̂` from `a` to `b`); the barotropic pressure's work on the flow is
`−ρ₀ g Σ F̂_c Δη` with `F̂_c = ½ h* m·(ū_a + ū_b)`, by part 1. The
velocity jump removes `ρ₀ χ ½ c h* |Δū|²` per unit of `w |m|`.
The layers' shares advect the reference by the tangent, so the
available potential energy changes at
`g Σ F̂ 𝒫` (part (vi) of the proof above, with the flux the layers carry),
and the depth-mean force's work is `−g Σ F̂_c 𝒫` by part 2. Besides the
velocity term this leaves
`(F̂ − F̂_c)(ρ₀ g Δη + g 𝒫)` per interface, with `F̂ − F̂_c = −½ |m| c Δη`. ∎

So the central exchange cancels exactly (gate
`the_reference_advection_and_the_pressure_gradient_exchange_pseudo_energy_exactly`,
its `paired` cases: the potential energy's rate and the force's work agree
to 1e-11 of their terms with the layers on shares of that flux).
The surface jump removes energy where
`Δη` and `Δη + 𝒫/ρ₀` have one sign. Where the anomaly's pressure difference
opposes the free surface's and is the larger of the two, the dissipative
mass flux moves the stratification against it and the term has the other
sign: at most `⅛ c g 𝒫²/ρ₀` per unit of `w |m|`. That is not a proof that
the pseudo-energy never rises. It would be one if the Riemann flux's jump
were that of the total pressure, `−½ |m| c (Δη + 𝒫/ρ₀)`, a square; that
needs the anomaly's pressure in the 2D kernel's mass flux (Parked, P1.3).
In a slow mode the free surface balances the force and the two nearly
cancel; in a gravity wave `Δη` is the larger. On the 2926 fixture at thin
depths up to 1 m nothing measured grows from it.

**What the statement leaves out, and what still grows.** The statement is
for the interfaces between two columns that are not thin. An interface to
a thin column is outside it: the 2D kernel moves water through, the layers
carry their shares and move the reference along their levels by the chord,
and there is no force. Where a thin column holds next to nothing (a
thin depth of 0.1 m) that is harmless. Where it holds water beside deep
columns the rest state still grows with the switch on, slowly:

- the 2926 fixture at thin depths of 1.2 m and above. Its element 48 has
  a 1.1 m column at its centre node between columns of 19 to 44 m. Up to a
  thin depth of 1 m that column is not thin and the 1800 s map has no
  eigenvalue above one (150 vectors). From 1.2 m it is thin and the map has
  a real one, 1.0194 to 1.0197 at 1.2, 1.5 and 2 m (an e-folding of 26 h;
  residual 1e-3 at 200 vectors; the same in 5 s and in 60 s steps), 85 %
  of its norm in that element, in the tracers of the bed layer. It needs
  the mass flux's dissipation on the subcell interfaces (1.0011 without,
  at 1.5 m and 100 vectors, residual 5e-2), and without step 5's force it
  is worse (1.0322);
- the slice of 0.5 m columns beside 150 m at a thin depth of 1 m: the
  pseudo-energy turns around after about 250 h and then grows with an
  e-folding of about 300 h (135 h without the switch). Without step 5's
  force it falls through 1000 h and never rises over a step; without the
  mass flux's dissipation on the subcell interfaces it is 0.1617 at 500 h
  and 0.1626 at 600 h, against 0.2215 and 0.2598.

Both need the dissipative mass flux on the subcell interfaces, the factor
of the term above that has no sign, so the total-pressure jump is the
first thing to try; that it cures either is not shown. (Tried 2026-12-07:
alone it makes the slice grow twenty times faster. Both are closed by the
exchange at the thin column's heights instead, and the total-pressure jump
was kept at the element faces only, and since 2026-12-10 is on those
interfaces too, between columns that are not thin: "Pairs at equal heights"
below, pieces 2 and 3.) Step 5's force
helps on the fixture and hurts on the slice. And one thing is not
understood: on the fixture at 1.5 and 2 m the pseudo-energy of a random
departure of the same size (1e-6) does not grow at the map's rate. At
1.5 m it is still falling at 300 h; at 2 m it falls for 250 h and then
rises by 4e-4 of its start in 50 h, where an e-folding of 26 h would have
multiplied the mode's share by 1e10. The map
about rest is only piecewise linear where a limiter sits at its kink, so
a Ritz pair can belong to one branch; whether that is the reason was not
looked into.

**The price with full HLL (before 2026-12-16).** In the subcell elements of a 3D run the depth-mean flow is
first order, and the Riemann flux's dissipation acts on the nodes' own
differences of `η` and `ū` (a numerical viscosity of `½ c Δx` between two
subcells). Those are the elements with a column thinner than twice the thin
depth: one band along the shore and the tidal flats. In the 2D model's
convergence case for wetting and drying (Thacker's planar oscillation, P2,
one period) the bed-only subcells give an L1 depth error of 10.4 % at 16²
and 2.75 % at 32² (rate 1.9), against 5.75 % and 1.75 % with the limited
slopes; with no reconstruction at all it was 22.6 % and 7.3 %, so the
bed's slope within the subcells is most of what the reconstruction gave
(gate `thacker_planar_oscillation_with_bed_only_subcells`). The price
reaches the deep water beside a steep shore: in the seiche below the
depth-mean current in water deeper than 10 m is 1.2 cm/s at 20 min with the
switch and 2.6 cm/s without. And two gates of the default fail with the
switch made the default (the review's run of the suite). In
`a_beach_wets_and_dries_with_log_layer_drag` the largest depth-mean speed
of the run without drag falls from 3.15 to 1.28 m/s, and the run with
drag (0.65 m/s) is no longer under half of it. And
`local_time_steps_of_the_3d_stages_match_global_steps` misses its
tolerance on the velocity (0.11, relative). On the fixtures the 3D model's
own step is not shorter (the 2926 fixture: 63.1 s, set by advection, with
and without, at thin depths of 0.1, 0.5, 1 and 2 m; where a shore
element's interfaces bound it the bound is longer: 57.7 → 72.4 s on the
terrace). It can be shorter elsewhere. An element on the subcells without
a thin column now takes the shore elements' rule for the sloping levels,
one over the bound, where it had the measured frequency's (the fixture at
a thin depth of 2 m with SSP-RK(4,3): that bound 101.2 → 88.5 s, element
9), and the review measured the model's step 41.53 → 39.46 s on a
distorted P2 basin with a 100 m column at its shore. A step costs the same
within the noise (`profile_3d`, 1024 elements without a thin column:
314.8 → 313.6 ms on one thread, 130.6 → 131.6 ms on four; the 2926 fixture
11.95 → 11.91 ms on one thread, 6.54 → 6.58 ms on four).
Whether the price shows at farm depths is the check of the 72 h nested run
with the switch on and off (`notes/geometry-mesh.md` has the commands).

**Measured** (the probes of "Measurements" below; largest growth of the
norm over the 1800 s horizon / leading Ritz value; "off" is the scheme of
2026-11-21):

| | off | on |
|---|---|---|
| 2926 fixture, 30 vectors | 1.274601 / 1.272052 | 0.998611 / 0.997729 |
| 2926 fixture, 100 vectors | 1.276699 / 1.272056 (residual 1.6e-11) | 0.999845 / 0.999745 |
| the same at a thin depth of 1 m, 30 and 100 vectors | 1.274558 / 1.271971 | 0.998542 / 0.997604; 0.999840 / 0.999736 |
| the same with SSP-RK(4,3), 30 and 100 vectors | | 0.998611 / 0.997729; 0.999846 / 0.999746 |
| the same map in 60 s steps, 150 vectors (30 for "off"), at thin depths of 0.1, 0.3, 0.5, 0.7 and 1 m | 1.274599 / 1.272035 at 0.1 m | 0.999988 / 0.999927, 0.999987 / 0.999926, 0.999988 / 0.999929, 0.999988 / 0.999927, 0.999986 / 0.999923 |
| the same at 1.2, 1.5, 2 and 3 m (a 1.1 m column between deep ones is thin) | part 1 with the columns' force, 1.5 m, 5 s steps, 100 vectors: 7.09 / 3.52 | **1.022250 / 1.019364, 1.022804 / 1.019665, 1.022360 / 1.019623, 1.040288 / 1.033150** (residuals 1e-3 to 5e-3); in 5 s steps 1.024831 / 1.019232 at 1.5 m (200 vectors) and 1.021681 / 1.019352 at 2 m (150) |
| terrace fixture, 100 vectors | 1.000348 / 0.999811 | 0.999675 / 0.999384 |
| pseudo-energy of a random departure on the 2926 fixture, of its start (5 s steps) | 0.365 at 1 h, 2.45 at 8 h, 112.6 at 12 h, 1.4e7 at 24 h | 0.364 at 1 h, 0.259 at 6 h, 0.235 at 12 h, 0.221 at 24 h, 0.211 at 48 h, 0.204 at 96 h; it falls at every one of 69,120 steps |
| the same at a thin depth of 1 m | 116.7 at 12 h, 1.4e7 at 24 h | 0.368, 0.258, 0.233, 0.218, 0.208 and 0.200 at 96 h; at every step |
| the same in 60 s steps over 600 h, at a thin depth of 0.1 m and of 1 m | | 0.2013 at 96 h, 0.1878 at 300 h, 0.1792 at 600 h; 0.1980, 0.1841, 0.1750; never rising over a step |
| the same at thin depths of 0.3, 0.5, 0.7, 1.5, 2 and 3 m, at 48 h (30 s steps) | parts 1 and 2 alone (the review's runs): 0.2100 at 0.3 m, 4.0e4 at 0.5 m, not finite within 16 h at 1.5 m and above | 0.2100, 0.2116, 0.2100, 0.2176, 0.2249 and 0.2407, never rising over a step |
| the same at 1.5 m and at 2 m over 300 h (60 s steps) | | 0.2066 at 250 h, 0.2064 at 300 h (rises by 1e-7 over a step); 0.2148 at 250 h, **0.2153 at 300 h** |
| the same on the terrace fixture, 96 h | 0.1464 | 0.1461 |
| the same on the slice of 0.5 m beside 150 m at a thin depth of 1 m (36 s steps) | 0.2144 at 96 h, **0.2413 at 192 h**, 0.40 at 300 h, 3.2 at 600 h, 62 at 1000 h | 0.2079 at 96 h, 0.1879 at 192 h, 0.1880 at 300 h, then **0.1990 at 400 h, 0.2598 at 600 h, 0.4189 at 800 h, 0.8027 at 1000 h** (rises by up to 3.6e-5 over a step) |
| that slice with the switch and one piece off, at 192, 300, 400 and 600 h | | no step 5: 0.1802, 0.1680, 0.1610, 0.1520 (0.1433 at 1000 h, never rising); no dissipation of the mass flux on the subcell interfaces: 0.1795, 0.1682, 0.1634, 0.1626; none at the faces: 0.1866, 0.1845, 0.1918, 0.2359; step 5's force the columns': 0.1888, 0.1920, 0.2084, 0.2944 |
| that slice's hour map at 100 vectors | 1.016865 / 1.002102 (residual 5.6e-2) | 1.017230 / 1.003940 (residual 6.6e-2) |
| land beside 300 m, hour map at 100 vectors; its pseudo-energy at 96 h | 1.002415 / 0.998064; 0.2061 | 1.002304 / 0.998094; 0.2070 |

The terrace's transient growth of the norm (3e-4 at 100 vectors, "in the
parts that have no partner" until now) was this exchange too.

Which of the parts does it on the 2926 fixture at the thin depths in use:
the subcells. With them and step 5's force still the columns' the map
gives 0.998598 / 0.997719 at 30 vectors and 0.999817 / 0.999724 at 100;
with the force alone and the limited slopes, 1.2821 / 1.2800. The force is
changed with the subcells because the statement above needs the flux and
its adjoint, not because this fixture tells them apart. The slice does
tell them apart: with the columns' force its pseudo-energy is 0.2944 at
600 h, with the adjoint 0.2598. And part 3 is what holds the fixture at
thin depths that leave it an element between the thin depth and twice it.

**Without step 5's force** (the first-order subcells and no depth-mean
force in a shore element at all, `DGRS_FORCE=1`; a probe, not an option):
the 2926 map gives 1.000486 / 1.000077 at 100 vectors and 1.000504 /
1.000082 at a thin depth of 1 m (0.999845 / 0.999745 and 0.999840 /
0.999736 with it; residuals 1e-2 to 3e-2), and 1.034896 / 1.032246 at
1.5 m (1.0159 with it, at 100 vectors); at 2 m the pseudo-energy is 215
times its start at 200 h. The slice is better without it (above). With
the limited slopes step 5 damped the mode (1.4486 without it), and with
the first-order subcells' momentum jump term off it is needed (1.0886
without). So the fixture wants the force and the slice does not: it stays,
as the identity has it, and the slice's growth is open.

**Under flow** (gate
`a_seiche_over_a_steep_shore_keeps_its_inventories_and_its_energy_falls`: the
2926 patch between its walls, the free surface tilted by 0.5 m, 20 min in
5 s steps; a depth-mean current of 0.19 m/s in water deeper than 10 m at
2 min, 0.10 at 5 min, 0.07 at 10 min): the volume, the heat and the salt
hold to 1e-13, and the pseudo-energy of the departure from rest falls at
every step, to 2.4 % of its start at 20 min (2.5 % at a thin depth of 1 m
with SSP-RK(4,3)). With the limited slopes it rises over single steps, by
2.3e-3 within 5 min and 6.5e-3 within 10. Two things the seiche shows that
this work does not cure:

- **The tracers leave their range.** T ends up to 0.20 °C above the
  warmest water of the start and S 0.06 outside its range (0.70 °C for a
  tilt of 1 m), with the switch or without. It is not at the shore
  elements: the values furthest out are in the bed layer of 3.8 to 13.6 m
  columns of elements without a thin column that also hold 50 to 100 m
  columns, where the central value between two nodes of one level joins
  water 4 °C apart. The fixture runs without the tracer limiter; with the
  runs' horizontal Kuzmin limiter about the reference it is 0.33 °C, then
  in a shore element, and the pseudo-energy rises over single steps (1e-2)
  with the switch or without. This is the item "A state that is not the
  reference" below, measured: a tide over the bed that is not smoothed is
  not held in range, and the bed smoothing stays the 3D default.
- **Step 5 is not seen by a seiche.** Without the depth-mean force along
  the interfaces the seiche is the same to four digits, and at rest the
  30-vector map of the 2926 fixture is 0.998664 / 0.997766 with the
  first-order subcells: their jump terms damp what the missing force would
  feed (with those jump terms off and no step 5, 1.0886 / 1.0565). The
  force's gate is the exchange's identity, taken under a free surface that
  is not level so that the two sides of an interface carry different
  depths (with the sides' depths swapped the force's work misses the
  potential energy's rate by 5e-4 of it; under a level surface the swap
  passed, which the review found). Its cases with a pass that moves
  elements on the subcells with no thin column are part 3's gate in the
  identity; part 3 also has one that runs: the fixture
  at thin depths of 0.5 m and 2 m
  (`the_first_order_shore_flux_holds_an_element_between_the_thin_depth_and_twice_it`,
  to 24 h and to 8 h). It fails with the pairs' force back in those
  elements (51.8 of the start at 2 h at 2 m) and passes with no depth-mean
  force at all (0.2611 at 8 h against 0.2606): it tests that the pairs'
  force is gone there, not the depth-mean term, and its horizon is too
  short for the slow mode at 2 m.
- **A mixed tracer does not stay constant**, with the switch or without:
  "A state that is not the reference" under "Where the proof stops" has
  the measurement. The tangent's advection of the reference is what does
  it, in elements this work does not touch.

#### The lines that keep the flux differencing (2026-12-18)

One shallow node puts every GLL line of its element on the first-order
subcells, though only the two lines through it need them. With
`ShoreScheme::ShallowLines` (the default since 2026-12-27;
`notes/geometry-mesh.md`, "Subcells on shallow lines") the 2D kernel keeps
its flux differencing on the lines whose nodes all reach the subcell
depth. Along such a line the pair of nodes `a < b` moves

```text
    2 w_a D_ab F#_ab,    F#_ab = ½ m_ab·(Q̄_a + Q̄_b),    m_ab = ½ (Ja_a + Ja_b)
```

from `a` to `b`, the mass part of the entropy-conserving two-point flux
(Wintermeyer et al. 2017) with each column's own depth. By summation by
parts that water passes every cut between adjacent nodes from `a` to
`b − 1`, and the cuts' divergence is the flux differencing's at every node
(Fisher & Carpenter 2013: the telescoped high-order flux). The layers take
their shares `Δσ_l` of each cut's flux, as on any subcell element, and
each cut advects the reference along its own tangent. So the reference's
advection needs no new term, and the pair's water works against the sum
of its cuts' mean pressure differences. With `𝒫_c = Σ_l Δσ_l Δp_l` of cut
`c` and `S_a = Σ_{c<a} 𝒫_c`, the adjoint is, at node `a` and every level,

```text
    ∂p/∂x:   w Σ_{b≠a} w_a D_ab m_ab (S_b − S_a) / m_node
```

with `w` the line's quadrature weight: the split form's derivative of the
line's cumulative mean pressure. There is no `h*/D` in it, because the pair
flux is central in the columns' transports. At P1 it is step 5's central
term. The lines through the shallow node keep the interfaces' form above.

In the step's bound a cut's flux is `Σ_a Φ_c[a] Q̄_a`, with `Φ_c[a]` the
signed sum of node `a`'s pairs across the cut, so each node of the line is
a column of the cut's row where an interface has its two sides
(`sloping_level_rate_of`). The gates are the exchange's identity (27 cases
with such lines, to 1e-11 of the terms; with the interfaces' force along
them it misses by 1.5e-2 to 2.8e-2) and the bound's (the shore element's
frequency is a third of it). The lines are kept beside a dry node too:
their nodes hold the subcell depth of water, and the 2D balance at rest is
the subcells' own (`shallow_lines_balance_beside_a_dry_vertex`).

### The tangent's share (2026-11-29)

Step 2 replaces the share `θ` of the reference's chord along an edge that
the tracer's own jump holds by the tangent. With `θ = r = clamp(ΔC/ΔC̄, 0,
1)`, the edge's terms at its ends were, for `0 < r < 1`,

```text
    −½ F ΔC + ½ F r e_a  =  −½ F ΔC (γ_a dz / ΔC̄),      e_a = ΔC̄ − γ_a dz,
```

at `a`, and the same with `γ_b` at `b`: the tracer's jump advected at the
tangent's rate over the chord's, a different gain at each end. Linearised
about a state with `0 ≤ r < 1` along the edge, under a given flow, the
edge's production of tracer variance (`Σ m H δC ∂δC/∂t`) gets

```text
    (½ F/ΔC̄) [ τ (δC_b² − δC_a²)  −  ε (δC_b − δC_a)² ],
    τ = ½(e_a + e_b),   ε = ½(e_a − e_b) = ½(γ_b − γ_a) dz,
```

and the second term has the sign of `−F ε/ΔC̄`, so it produces variance in
one direction of the flow at a rate `|F ε/ΔC̄|`: the two ends' tangents
over the chord, up to tens at a straddle. The conservative part is skew
and produces none. At rest the share does not enter (the flow is the
perturbation, the background has `r = 1`), so this is not in the proof; it
is the tracers' stability under flow. A uniform tracer under flow sits at
`r = 0` on every edge, and a round-off jump of the reference's sign starts
it: the mixed column of the 2926 patch left its value with an e-folding of
28 s in a 0.5 m seiche ("Where the proof stops").

**The share's form.** Any share that goes from 0 to 1 as `r` does has an
average slope of one, and a slope is the gain above. What can be chosen is
where the slope sits. `θ = s(r) = r²(3 − 2r)` puts none at `r = 0` (a
tracer mixed along the edge, or stratified the other way) and none at
`r = 1` (stratified like the reference, more, or offset from it), and
1.5 at `r = ½`. About those two states a perturbation is advected by the
conservative scheme alone, and the tangent's correction is a function of
the background. The price: a column stratified at a fraction `b` of the
reference takes `s(b)` of the tangent, not `b` (exact before). Tried as
well, by probe switches (`PROBE_SHARE`): `r²` (flat at 0, a slope of 2 at
1), one (constancy lost at once: 3.3 °C within 5 min), the share of each
end's own column in the vertical (the vertical difference over the levels
around the node, against the reference's: non-finite within 15 min, the
gain then being the edge's height over twice a layer's), and the edge's
ratio with one gradient at both ends (stable for T, not for S).

**The floor.** With `s(r)` alone the fixture's salinity still drifted
under flow: from a twin's 1e-9 to 1.3e-3 in 90 minutes. Its reference is a
`tanh` step, flat to 1e-8 above and below the pycnocline: there the chords
are tiny, a round-off perturbation is not small against them, `r` sits in
the middle where `s` has its slope, and a tail's tangent is many times its
chord. So an edge whose reference jump is under `CHORD_FLOOR` (a millionth)
of the reference's range takes no share (rising smoothly to all at twice
that). At rest those edges take the chord, not the tangent: the identity
misses by at most 3.2e-8 of its terms on the gate's cliff (exact without
the floor; the gate checks both). The rest spectra do not see it (below).

**Measured** (the 2926 patch, walls, a 0.5 m seiche; `probe_patch_seiche`,
`DGRS_TWIN` a twin started 1e-9 apart):

| | the linear share (before) | `s(r)` | `s(r)` and the floor (the scheme) |
|---|---|---|---|
| mixed water, 1 s steps: T, S off their value at 20 / 90 min | 8.6 °C, 1.2e-3 / 33 °C, 11 | 1.4e-12 °C, 1.9e-11 / 6.2e-12, 4.6e-8 | 1.4e-12, 3.8e-12 / 6.4e-12, 1.4e-11 |
| the same, the twin's distance in S at 10 / 30 / 90 min | 3.1e-4 / 1.9 / 11 | 1.9e-8 / 2.1e-7 / 1.3e-3 | 1.8e-9 / 4.3e-9 / 4.0e-9 |
| mixed water, 2.5 s steps, T off at 15 / 20 / 30 min | 6.1e-4 / 8.5 / 6.4 °C | 4.4e-13 / 5.9e-13 / 9.5e-9 | 4.4e-13 / 6.0e-13 / 1.8e-11 (no tangent at all: 4.4e-13 / 6.0e-13 / 1.4e-11) |
| the reference itself (first-order shore flux): T, S outside the range at 10 / 20 min; the pseudo-energy at 20 min | 0.20 / 0.16 °C, 0.06; 0.0237 | | 0.20 / 0.17 °C, 0.06; 0.0240 |
| 2926 fixture at rest, 100 vectors (first-order shore flux) | 0.999845 / 0.999745 | 0.999845 / 0.999745 | 0.999845 / 0.999745 |
| terrace fixture at rest, 100 vectors | 1.000348 / 0.999811 | 1.000350 / 0.999812 | 1.000348 / 0.999811 |

Left: a perturbation larger than the floor (a twin started 1e-6 apart) is
still amplified in S, to 7.4e-3 at 30 min, then decays (3.2e-3 at 90): the
tails' chords above the floor, in the middle of `s`. Not seen in T. And the
states that are not the reference keep the σ form's error of their anomaly
(above): that, not the share, is what still blocks dropping the bed's
smoothing for 3D.

### Pairs at equal heights (2026-11-30, 2026-12-07, 2026-12-09, 2026-12-10)

The reference cures the σ form for itself and its displacements. Other
water keeps the σ form's error of its anomaly, because the pairs along a
σ-level difference the stratification across all the height the level spans
in the element ("Where the proof stops", the first item): on the 2926
patch, not smoothed, uniform water under the stratified reference ran its
layers at 0.3 to 1.4 m/s from rest, and half the reference's stratification
left its range by 1.2 to 16 °C at rest. That is why the 3D bed is smoothed
(`[bathymetry.slopes_3d]`).

The scheme at equal heights takes the pairs' fluxes between nodes at nearly
one height instead. It has six pieces, each behind its own switch of
`Hydrostatic3D` and all of them behind `with_equal_heights` (a case file's
`[three_d] equal_heights`): the routes,
the mass flux's head, a thin column's interfaces at equal heights, the
limiter's columns at equal heights, the routes' climbs in the tracers'
vertical scheme and the routes on a shore element's own interfaces. All
are off by default but the limiter's, which is on whatever the pairs since
2026-12-25 and no longer of `with_equal_heights`; the GPU runs the six too (since 2026-12-10, each gated
bit for bit against the CPU: `notes/gpu.md`). A bed with
shores that is not smoothed needs the first-order shore flux of the section
above as well, which the GPU runs since 2026-12-11, to the CPU's bits too. The
pieces are meant together (the review at the end of this section has why).

**1. The routes** (`PressureGradientForm::EqualHeights`,
`src/solver/rhs/routes.rs`). The split form moves a layer's volume along the
pair `(a, l) → (b, l)` of an element's nodes on one level. A route takes the
same volume through edges that each join two heights at most a layer apart:
half of it climbs column `a` from level `l` to the height of `(b, l)` and
hops across there, from the two levels of `a` around that height (by their
linear weights); the other half hops across at the height of `(a, l)`, to
the two levels of `b` around it, and climbs column `b` to level `l`. A route
is taken only where the column it climbs holds water at the other end's
height, between its bed and its free surface; where one does not (the other
end lies below its bed, or above its surface) the other route takes all of
the flux. Where neither does, the two levels have no water at one height:
one lies over the other column's surface, and that column's level under the
first one's bed (a fall: a film on a beach over the next one down). The
flux then passes the nearest water there is, the lower column's top level,
by the route through the lower column. The faces and a shore element's
subcell interfaces keep their direct edges.

The surface bounds a route since 2026-12-10. Under level surfaces it never
binds, so the rest states of this section are what they were, to the bit.
Until then a height above a column's surface was taken at the column's top
level whether or not the other column held water at this one's heights.
Where the surface is steep (a bore, a front flooding a beach) every level
of the higher column above the lower one's surface then sent half its flux
through the lower column's top cell, which on a grid stretched to the
surface is millimetres thick, and the hops are explicit: on the wet/dry
beach of the device's judges that cell (4 mm of a 1.2 m column) passed 163
times its volume in a stage, and a uniform tracer left its value from
round-off within one step, by 1e-5 on one level of local 3D steps and by
1e19 on two (on global steps the same cell passed 22 volumes and the flood
was over before the round-off had grown; found by the device's judges,
`notes/gpu.md`, "The scheme at equal heights on the device"). Now the
higher column, which holds water at the lower one's heights, carries all
of it. The steepest climbs leave the vertical bound with it: the 2 m seiche
over the 2926 patch in explicit steps of the bound takes 154 steps for its
five minutes where it took 272 (the shortest 0.49 s for 0.27 s), and ends
at the same 9.4e-2 °C. A fall keeps the top level because nothing else is
as near: on its direct edge (tried first) the films of the 0.5 m seiche's
shore elements, each perched over the next, left their range by 5.6e-4 °C
where they leave it by 4.0e-5. What a fall lands in that one cell has no
bound of its own (`notes/geometry-mesh.md`, Parked: the hops' advective
bound).

The net volume of every node is the direct edge's. So the layers'
continuity, `Ω`, the mode splitter's shares and the identity between the
layers' fluxes and the 2D flux are what they were: a route changes where the
water passes on its way, and so what stratification it meets. Every edge of
a route, hop or climb, is then treated as the scheme treats an edge: the
tracers' conservative central value, the reference's tangent at both ends
with the share `θ`, the trapezoid of the anomaly in the force. The force of
a route telescopes through each column's own pressures to differences
between nodes at nearly one height,

```text
    Δp_l = s_a Σ_t w_t Δp^σ(a_t, b_l) + s_b Σ_t w_t Δp^σ(a_l, b_t),
```

(`s` the two routes' shares, `w_t` the bracket's weights, `Δp^σ` the
σ-pairs' difference): Stelling & van Kester's (1994) difference at constant
depth with piecewise-linear profiles, with its adjoint in the transport,
which theirs did not have. Without a reference there is nothing to route:
`EqualHeights` then runs the σ-pairs, bit for bit
(`the_pairs_at_equal_heights_without_a_reference_are_the_sigma_pairs`).

*The exchange is exact with the routes.* The statement above ("The
statement and its proof") is a sum over edges, and holds for each edge by
the pairing of its tangent with its trapezoid. The routes add edges and
change no edge's treatment, so the exchange between the pseudo-energy's
potential and kinetic parts is exact with them, whatever the bed:
`the_reference_advection_and_the_pressure_gradient_exchange_pseudo_energy_exactly`
runs every case in both forms and asks 1e-11 of the terms' magnitudes of
each (distorted elements, both metric forms, the depth-mean term, a shore
element).

*The force's accuracy.* Water at rest that is not the reference has no
force. The scheme makes one from two trapezoid rules on the anomaly `ρ′(z)`,
each erring by `Δz³ ρ′_zz / 12` over an interval `Δz` of height. In the
columns, between the layers' centres, both forms have the same error:
`g s h_z Δσ [ρ′_z] / (6 ρ₀)` over a bed of slope `s` (`h_z` the layer
thickness). Along the edges the direct pair's `Δz` is the level's rise
between its two nodes, `s Δx`: a force error of `g s³ Δx² ρ′_zz / (12 ρ₀)`,
which more levels do not reduce. A route's hops are a layer apart at most:
`g s h_z² ρ′_zz / (12 ρ₀)` at most, second order in the layer thickness
whatever the elements. Measured
(`the_routes_force_at_rest_converges_with_the_levels`: a ridge of slope 0.16
between 20 and 120 m of water, a thermocline as reference and an excess of
`2 e^{z/40}` °C in the water; the largest force, m/s²):

| | 8 levels | 16 | 32 | 64 |
|---|---|---|---|---|
| routes, 4 elements | 9.41e-6 | 2.24e-6 | 6.22e-7 | 1.57e-7 |
| σ-pairs, 4 elements | 1.35e-5 | 1.41e-5 | 1.44e-5 | 1.46e-5 |

The routes fall 4.2, 3.6 and 4.0 times per doubling of the levels; the
σ-pairs do not fall. With 16 levels on 2 / 4 / 8 / 16 elements the routes
give 1.08e-6 / 2.24e-6 / 6.41e-6 / 6.58e-6 and the σ-pairs 2.81e-5 /
1.41e-5 / 6.40e-6 / 6.58e-6: where the elements resolve the bed's rise
within a layer the two forms meet, at the columns' own error.

**2. The mass flux's head** (`Hydrostatic3D::with_mass_flux_head`,
`src/solver/rhs/mass_flux_head.rs`). With the routes alone the rest state
grew over an idealised cliff: the 15 → 300 m slice by 1.0172 per hour
(e-folding 58.6 h, a basin-scale internal wave of 87 min period fed at the
cliff), the 150 → 0.5 m slice by 1.0067. The exchange is exact there too,
so the source is outside the identity. One switch at a time (the step, the
vertical diffusion, the viscosity, Coriolis, step 3's take-back, the
vertical scheme, the share, the layers on shares of the central 2D flux)
left the growth as it was; without the dissipative part of the 2D kernel's
mass flux at the element faces it was gone (N = 0.03 s⁻¹: 1.0796 per hour
with it, 0.9982 without).

That part is the term this document had left "bounded, not signed". The 2D
kernel's face flux is the central one less `½ c δh*` (`c = √(g h*)`), and
the layers carry shares `Δσ_l` of all of it. The identity is linear in the
transport, so it gives the rate for a flux `F` that no velocity carries,
from column a to column b through a face node of weight `w`:

```text
    dE/dt = ρ₀ g w F (δη + π),      π = (1/ρ₀) Σ_l Δσ_l Δp_l ,
```

the free surface's potential energy and the work of lifting the stratified
columns; `π` is the depth mean of the baroclinic pressure differences the
force takes at that face node (per `g`), a head in metres of water. With
`F = −½ c δη` the rate is `−½ ρ₀ g w c δη (δη + π)`: no square, and of
either sign where the free surface answers the stratification's pressure,
as it does in an internal wave (`δη ≈ −π`). With σ-pairs no fixture grew on
it. With the routes the cliff's deep nodes feel the upper columns' pressure
through all the depth they route to those columns' heights, a depth-mean
force that the free surface answers at the element's faces in step with
`π`, and the cliff grew. (That reading of why the routes meet the term
where the σ-pairs did not is from the mode's shape, 53 % of its norm in the
cliff's element; the term itself, and that it is what feeds the mode, are
derived and measured.)

The cure makes the mass flux dissipate the jump of the whole depth-mean
pressure. The pressure gradient writes `π` at every interior face node at
the slow state of each step, a by-product of its face terms: the two sides
of a face are two columns at one place, and `π` is the jump of their
depth-mean pressures at equal heights. On a shore element's own subcell
interfaces between two columns that are not thin it writes the means of its
depth-mean term (the section above, step 5) the same way; how that came
about is below. The barotropic pass's face flux
takes `δh* + π` as the jump of its mass dissipation
(`hll_flux_face_aligned_headed`):

```text
    F̂_h = central − ½ c (δh* + π)    ⇒    dE/dt = −½ ρ₀ g w c (δη + π)² ≤ 0 .
```

The headed flux is kept between HLL's two one-sided fluxes (the left side's
water leaving at the right-going speed, the right side's at the left-going
one), which the flux without a head lies between and which is all that the
depths' positivity asks of it (Einfeldt et al. 1991): the same step keeps
the depths positive, and a dry side gives nothing. Where that bound cuts
the head, which about rest is where `|δh* + π|` exceeds the giving side's
depth at the face (a side nearly dry), a share `λ < 1` of it is left and
the rate is `−½ ρ₀ g w c (δη + λπ)(δη + π)`, at most
`⅛ ρ₀ g w c (1 − λ)² π²`. At rest in the reference `π = 0` and the flux is
the 2D kernel's. A 2D run has no head and takes the kernel it took; so does
a 3D run with the switch off.

Gate: `the_mass_fluxs_head_holds_the_routes_at_rest_over_a_cliff` (the
cliff under N = 0.03 s⁻¹, 48 h seeded: with the routes alone the
pseudo-energy turns, 0.2441 at 36 h and 0.2459 at 48 h, rising over 857 of
4800 steps; with the head 0.2271 and 0.2126 and no step rising). With the
stage thirds that sum to one (2026-12-10) the routes alone turn six hours
later, 0.2399 at 48 h and 0.2674 at 60 h (1.25 at 96 h), and the head's run
is at 0.2237 and 0.2065: the gate's control runs to 60 h.

*On a shore element's own interfaces too.* The same term is there, between
two columns of a shore element that are not thin (the section above:
`−½ w |m| c ρ₀ g Δη (Δη + 𝒫/ρ₀)`), and with the head from step 5's
depth-mean term, the same means over `ρ₀`, its rate is
`−½ w |m| c ρ₀ g (Δη + 𝒫/ρ₀)²` as at the faces. It took three tries to
keep it there.

*First (2026-12-07) it was built and taken out again*, on three
measurements. Without piece 3 it made the thin column's slice grow twenty
times faster (15.8 of its start at 1000 h against 0.80; the faces' head
alone 0.83): what grows there is fed through the thin column's interface,
which no head reaches. With piece 3 it was neutral at rest on the fixtures
of that day: the slice at 1000 h 0.13883 with it and 0.13884 without, the
2926 patch at 300 h 0.2100 and 0.2104 (thin depth 1 m), 0.2140 and 0.2147
(1.5 m). And under flow it moved water that is not the reference: the
pressure differences on those interfaces are taken along the levels between
columns of different depths, exact for the reference and no more, so for
other water the head holds the σ form's error as a head of water, and the
mass flux answers it ("Where this stops" has the numbers).

*Then, with the head at the faces alone, the real bed grew at rest*
(2026-12-10). The full coastline mesh that is not smoothed grew from 43 h
where two shore elements stand side by side (the mesh's elements 9092 and
9097: land nodes, 60 to 90 m columns, and a common face with 77, 88 and
32 m of water), and so did cut-outs of 104, 51, 28 and 12 elements around
them ("Two shore elements side by side" below has the numbers). With one
piece off at a time on the 104 elements only the head mattered: without it
nothing grew; without the routes (the head with σ-pairs) or without piece 3
it grew as before. Of the faces, only those between two shore elements
mattered: with no head there nothing grew, the same to three digits as with
no head at any face of a shore element; with none between a shore element
and a fully wet one, and the head kept between two shore elements, it grew
as before. The reading: the face's own term keeps its sign with the head,
so the growth is not that term; but the head at the common face of two
shore elements holds the surfaces of their columns apart by `−π` for as
long as their densities differ, and their own interfaces, which dissipated
the free surface's jump alone, had that `Δη` to work on with a rate that
has no sign.

It is the space scheme's growth and not the stages': on the 12 elements the
pseudo-energy rose 5.4 to 6.0 times in 12 h with SSP-RK(4,3) stages in 18 s
steps (the runs' scheme, and their step there), and 21 to 31 times in 12 h
in 9 s steps with either scheme, while SSP-RK3 stages in 18 s steps damped
it (nothing by 192 h). The fixtures' long runs and the first probes of the
cut-outs were on SSP-RK3, which is how the head at the faces alone had
passed them.

*A first cure, no head between two shore elements, left a slow rise.* The
fast growth was gone (the 12 elements 0.1815 of the start at 48 h for
1.480), but their pseudo-energy turned at 72 h and rose: 0.1787, 0.1851 and
0.2052 at 72, 96 and 120 h, 0.6268 at 192 h (SSP-RK3), two steps in three
rising, the largest `|δT|` from 4.6e-7 to 6.3e-6 °C at speeds of 2e-8 m/s:
an e-folding of about 55 h in the amplitude. It sat in the density's part
of two other shore elements (land nodes beside 52 to 105 m columns), was
the same with the first-order shore flux alone (σ-pairs: 0.6060 at 192 h),
at a thin depth of 1 m, with either stage scheme and at half the step, and
absent at P1 and on the 2926 patch. Its source is the term at the head of
this item: with the depth-mean force along the shore elements' interfaces
taken out (a probe; `𝒫` is that force's), the rise was gone (0.1570 at
120 h and 0.1565 at 144 h, falling). So the shore flux's scheme of
2026-11-29 already had it on this bed, at a rate no 48 h run shows.

*So the head is on those interfaces again, and at every face.* On the 12
elements the pseudo-energy then falls at every step for 192 h in 18 s
steps (0.178 of the start at 48 h and 0.159 at 192 h, the
largest `|δT|` 4.5e-7 °C, the seed's), with SSP-RK(4,3) and with SSP-RK3,
at a thin depth of 1 m and with the implicit vertical advection, and the
same to four digits with a head between two shore elements and without; at
P1 0.163 at 192 h. In 9 s steps it falls from each sample to the next for 288 h (0.163 at 192 h, 0.159 at 288 h), and single steps rise (113 of 115,200 by more than 1e-7 of the start with SSP-RK(4,3), 9 with SSP-RK3): the round-off drift of the totals (the mean level by -8.7e-9 m in 288 h), less which no step rises (0.149 at 288 h with either). The fixtures of 2026-12-07 are where
they were (the thin column's slice 0.1485 at 600 h for 0.1485; the 2926
patch at 96 h 0.2240 for 0.2243, thin depth 1 m). The rest state of the
real bed is a constraint, and the water of a shore element's bed cell that
is not the reference is an error with a known cure (pressure differences at
equal heights on those interfaces: the open item), so the head stays there
and that cell is the price: at half the reference's stratification it
leaves the range sooner and twice as fast ("Where this stops").

Gates: `the_head_is_taken_at_every_interior_face`,
`the_shore_elements_interfaces_carry_the_mass_fluxs_head` (which
interfaces: none in a fully wet element, none beside a thin column) and
`two_shore_elements_side_by_side_hold_at_rest_at_equal_heights` (the 12
elements, `tests/data/froya_shore_patch_9092.txt`, SSP-RK(4,3) in 18 s
steps, 48 h: falling at every step, 0.1968 and 0.1783 at 24 and 48 h; the
head at the faces alone 0.2342 and 1.480).

**3. A thin column's interfaces at equal heights**
(`Hydrostatic3D::with_thin_interfaces_at_heights`,
`LayerTransport::thin_at_heights`). The third item of the section above's
"what is left": through the subcell interface between a column `b` that is
not thin and a thin column `c`, every layer of both carried its share
`Δσ_l F̂` of the 2D flux, with the donor's value, no tangent and no force.
`c`'s level `l` then holds `b`'s water of level `l`: bed water of a 75 m
column in the bottom of a 0.5 m one, and on the way back surface water in
`b`'s bed layer. For the pseudo-energy (linearised, `c` not weighed):
flowing out, `b` is squeezed uniformly and its anomaly does the work
`w F̂ p̄′_b`; flowing in, the chord adds
`−g w |F̂| Σ_l Δσ_l ρ′_b,l (ρ̄_c,l − ρ̄_b,l)/Γ_b,l`, the lift of the anomaly
through the height between the two columns' levels. For a linear
stratification and `D_c ≪ D_b` the total is `w F̂` times the anomaly's
pressure at `b`'s *bed*, and nothing answers it. That is the slice of 0.5 m
columns beside 150 m at a thin depth of 1 m: 0.80 of its start at 1000 h
and rising (e-folding ≈ 300 h), with the thin columns' water drifting all
the way.

The interface is open above the higher of the two beds: over `c`'s whole
depth and the top `h*` of `b`. With the switch, `c`'s layers carry their
shares `Δσ_l` as before, and `b`'s layers carry the flux where they lie in
the open height, each its thickness within it over `h*`
(`open_height_share`). The layers still sum to the 2D flux node by node.
`Ω` in `b` follows from continuity: below the open height it is
`(1 + σ) F̂ w/m_b`, the rate at which the σ-surface itself moves through the
water as the column's depth changes, so the water of `b` below the open
height stays where it is. The tracers (the donor's value) and the momentum
(the mean) cross between the layers of the two columns that overlap in the
open height, in order from its bed up (`thin_interface_exchange`): a thin
column's cell is still a finite volume with the donor's value on every
flux, so the range argument of `transport_3d`'s module docs and the merged
cells stand as they were. What is left of the unsigned term is the
anomaly's pressure within the top `h*` of `b` (the share `h*/D_b` of the
bed's: 1/150 on the slice) and the reference's chord between the centres of
layers that overlap (less than a layer of `b` within `h*`).

(What the section above named as the first thing to try for this slice, the
total-pressure jump on the shore element's other interfaces, is piece 2's
head there, and a negative result: above.)

Gates: `a_thin_column_beside_a_deep_one_keeps_its_water_at_rest` (6 h: the
thin columns' largest `δT` 5.8e-7 °C before, 3.9e-11 with the switch) and
the ignored `a_thin_column_beside_a_deep_one_holds_at_rest_for_a_thousand_hours`.

**4. The limiter's columns at equal heights**
(`TracerLimiter3DConfig::with_columns_at_heights`). No scheme with central
values keeps a tracer's range under flow without a limiter, and the runs'
limiter (Kuzmin's, among an element's nodes on a level) bounds a node by
its layer's mean in the element and its neighbours'. Over a straddle a
layer's mean is no water's value at any height (level 7 of an element from
2 m to 80 m of water lies at 0.4 m in one corner and at 20 m in another):
the limiter moved mixed-layer nodes towards the mean of nodes in the
pycnocline, and it, not the advection, took mixed and half-stratified water
out of range on the 2926 patch (1.6 to 5 °C for water of one temperature,
which the scheme without a limiter keeps to 8e-12). With the switch a
node's bounds are what its element's columns hold at the node's own height:
each column's two cells around that height, their departures from the
reference interpolated linearly and kept between the two cells' own values.
The layer's inventory is kept by leaving part of the nodes' own departures
within their bounds, never by a shift of every node of the layer. A thin
node that lies below the beds of its element's other columns (water in a
hollow behind higher ground) has no column that counts at its height: it is
its own, and its value is its bound (before 2026-12-09 the weights' sum was
zero there, the layer's excess not a number, and the limiter then moved
every node by all its room; gate
`the_limiter_at_heights_keeps_the_heat_with_a_thin_column_below_the_other_beds`).
Only the
levels of an element that rise across it by more than the thinnest of their
layers are taken so (`STEEP_LEVEL`, the hydrostatic consistency number
above one, Haney 1991); the others keep the layers' means, so over a flat
bed the limiter is the one without the switch, bit for bit, where the
reference does not vary
(`the_limiter_at_heights_is_the_layers_limiter_over_a_flat_bed`). That
criterion is from a failure: with every level at equal heights a lock
exchange over a flat bed left its range by 1.4e-5 °C (6e-13 with the
layers' means) and an estuary's salinity by 2.1e-5, because the columns at
equal heights leave what the bounds cannot hold where the scheme put it and
the layers' means scale every node within them. Its price is on the levels
that keep the layers' means: water unlike the reference is limited there
through the reference's change over the level's rise, up to a layer of it
(uniform water in the 2926 patch's seiche: 4.1e-6 °C out of its range at
one and two hours, round-off with every level at equal heights).

On those levels the bounds are within the layers' own values too
(`HeightBracket::column_within`). The departures' two layer means alone let
a cell of 9.93 °C, 1.5 °C under its reference, bound a node half a layer
below it at 9.18 °C, water the basin does not hold. Now a node's value also
stays between the two layers' mean values, widened by as much as the
reference at the node lies outside *its* two layers' means. The two
intervals always meet, the reference at rest is within both, and the
layers' means still scale every node of the layer within them, so nothing
is left outside the bounds where the scheme put it. Without the switch the
limiter keeps the departures' bounds alone, on every level.

**5. The routes' climbs in the tracers' vertical scheme**
(`Hydrostatic3D::with_net_vertical_flux`,
`LayerTransport::net_vertical_flux`; 2026-12-09, from the review below).
Summed over an element's pairs and levels, the climbs of piece 1 are at each
node a volume `U_s` through every σ-surface `s` of its column (none through
the bed and the top), beside `Ω_s`, which the routes leave as it was: every
cell keeps the direct edge's volume. The water through σ-surface `s` of node
`i` is `Ω_s + U_s/m_i`.

The tracers took the two with two values: `Ω` with the vertical scheme's
value `V_s` (upwind of `Ω`, fourth-order Akima under a TVD limiter, centred
for the reference's share: "The 36-min mode: the vertical reconstruction of
the background"), the climbs with the central value
`C̄_s = ½(C_s + C_{s+1})` of their two cells:

```text
    F_s = Ω_s V_s + (U_s/m_i) C̄_s = (Ω_s + U_s/m_i) C̄_s + Ω_s (V_s − C̄_s).
```

Where water moves level over sloping σ-surfaces the two volumes are equal
and opposite: that is the case the routes are for, the direct edge taken
apart into a hop at one height and a climb that undoes what `Ω` does. The
first term, the net volume with the central value, is then small, and the
second is the whole of `Ω` times what the scheme's value differs from the
central one. A limiter bounds the flux it limits, and most of this one does
not happen: at a kink of the profile `V_s − C̄_s` is up to half the jump
between the two cells, with either sign, and `Ω` over a steep level is of
the size of the current times the level's slope. Under a seiche of 2 m over
the 2926 patch (depth-mean currents of 0.78 m/s, layers at 2.2 m/s) a cell
at the pycnocline's base in an element with columns of 6 to 59 m was 1.0 °C
and 0.42 in S outside the water's range within three minutes, with the
limiter at heights on and at steps of 1 to 10 s alike.

With the switch the vertical scheme is given the one volume and takes one
value for it, upwind of the sum:

```text
    F_s = (Ω_s + U_s/m_i) V_s[Ω + U/m].
```

- *Volume and constancy.* The climbs' volume is what it was, so a uniform
  tracer follows its layer's thickness as before.
- *Inventory.* One flux through every σ-surface, none through the bed and
  the top.
- *The rest state about the reference.* In a column at its reference `V_s`
  is the centred value whatever the volume, so the linearised scheme, the
  exchange identity and the reference's waves along the routes are those of
  the central climbs. With the centred vertical scheme the two are one
  scheme to round-off.

`the_climbs_through_the_vertical_scheme_carry_the_central_climbs_volume`
holds the three (the tendencies with the centred scheme agree to 1e-12 of
their scale, which is the sign and the scale of the climbs beside `Ω`).
What changes is the limited part: it acts on the water that crosses the
σ-surface, not on a volume that the climbs take back.

(Measured again on 2026-12-10 with the head on the shore elements' own
interfaces: every entry of the scheme's two columns as below to the digits
printed, but for the patch at a quarter of the stratification, 1.7e-2 /
6.2e-3 at 1 m and 0.175 / 6.7e-2 at 2 m.)

Measured on the 2926 patch (not smoothed, every other piece and the limiter
at heights on, 1 s steps; T in °C / S, the furthest outside the range of
their start over every step of the first 20 min; "routed" is the elements
off the 2D kernel's subcells, every column deeper than twice the thin depth,
whose pairs the routes take; the control is the bed smoothed for the
pycnocline with σ-pairs and the runs' limiter, as a run has it today):

| seiche, `f` | routed, climbs central | routed, climbs in the vertical scheme | the patch, climbs central | the patch, climbs in the vertical scheme | the control |
|---|---|---|---|---|---|
| 0.5 m, 1 | 6.3e-5 / 6.1e-3 | 6.3e-5 / 6.4e-6 | 1.1e-4 / 6.1e-3 | 1.1e-4 / 7.6e-5 | 3.1e-2 / 1.2e-2 |
| 1 m, 1 | 0.17 / 0.13 | 1.3e-4 / 8.4e-3 | 0.17 / 0.13 | 2.9e-2 / 2.1e-2 | 5.7e-2 / 2.2e-2 |
| 2 m, 1 | **1.00 / 0.42** | **9.5e-2 / 4.0e-2** | 1.36 / 0.52 | 1.30 / 0.49 | 0.31 / 0.12 |
| 0.5 m, 0.25 | 1.6e-5 / 1.1e-3 | 1.6e-5 / 7.6e-4 | 5.8e-5 / 2.5e-3 | 5.8e-5 / 2.5e-3 | 1.01 / 0.38 |
| 1 m, 0.25 | 7.1e-2 / 4.2e-2 | 3.1e-5 / 4.7e-3 | 7.1e-2 / 4.2e-2 | 1.6e-2 / 5.9e-3 | 1.03 / 0.39 |
| 2 m, 0.25 | 0.31 / 0.13 | 2.4e-2 / 1.2e-2 | 0.31 / 0.13 | 0.17 / 6.6e-2 | 1.08 / 0.41 |

The seiche of 1 m runs its depth-mean currents at 0.39 m/s and its layers at
1.1 m/s, the one of 2 m at 0.78 and 2.2 m/s. In the routed elements the
tracers are then closer to their range than the control's at every
amplitude (the control's elements off its subcells at 2 m: 0.17 °C and
6.3e-2), and with the central climbs they were not from 1 m on. The gate
`a_strong_seiche_keeps_the_routed_elements_tracers_in_range` holds the 2 m
row over its first five minutes at 5 s steps, with the central climbs as its
control (9.4e-2 °C and 3.9e-2 for 1.0 °C and 0.42).

The samples of the tables further down (at 5 and 20 min) miss what happens
between them, on every bed: the largest excursions above come in the third
minute of the strong seiches, and the control's between the fifth and the
tenth. The table of "Measured under flow" has both.

At rest the piece changes nothing that the runs resolve: the pseudo-energy
of the seeded rest states with it agrees with the central climbs' to four
digits or more (the cliff 0.191571 for 0.191589 at 200 h and 0.181278 for
0.181305 at 400 h, no step rising less the totals' drift with either; the
150 → 0.5 m slice 0.246286 for 0.246295 and 0.241528 for 0.241553; the thin
column's slice 0.178742, 0.158592 and 0.148502 at 200, 400 and 600 h with
both; the 2926 patch seeded in the columns that are not thin 0.243224,
0.232881 and 0.210374 at 24, 48 and 300 h for 0.243224, 0.232880 and
0.210372, seeded in every unknown 0.269626 at 300 h for 0.269613, no step
rising).

What the patch as a whole shows at 2 m, with the central climbs and without
(1.3 to 1.4 °C), is one shore element: a 63 m column beside a node that is
nearly dry, on the 2D kernel's subcells, whose own interfaces the routes
did not take before piece 6: with it the patch is at the routed elements'
9.5e-2 °C. The control has no such element in its way.

**6. The routes on a shore element's own interfaces**
(`Hydrostatic3D::with_shore_routes`, `LayerTransport::shore_routes`,
`ReferenceFields::shore_routes`; 2026-12-10). A shore element moves its
layers through the interfaces of its GLL subcells ("The shore elements'
barotropic exchange"): between two of its columns that are not thin, layer
`l` takes its level's share `q_l = Δσ_l F̄` of the barotropic pass's flux
`F̄` through the interface. Until this piece that water went along the
level, across whatever height the level spans between the two columns, and
the force, the head and the reference's advection there were taken along
the level too: the σ form's error for water that is not the reference, at
the one place the routes did not reach, and since the head of piece 2 was
on those interfaces handed to the mass flux as well.

The volume a cell gives and takes stays `q_l`, so the layers, `Ω` and the
2D update are what they were, to the bit. Its way changes. Each `q_l` goes
along the route of its level between the two columns (piece 1's
`route_from`, on the columns' heights and beds): hops between cells at most
a layer apart in height, with shares `s_h` that sum to one, and climbs
within the two columns that give every cell its direct edge's volume. On
that graph the three kernels are the pairs':

```text
    tracers     q_l C̄(direct edge)  →  q_l Σ_h s_h C*(hop h),   the climbs in the column's vertical volume
    force       𝒫 = Σ_l Δσ_l Σ_h s_h Δp(hop h)                  (its depth mean; the interface's head is 𝒫/ρ₀)
    reference   the tangent on each hop, over the height between its two cells; the climbs on Ω's edges
```

(`transport_3d::shore_route_correction` after the level kernel,
`baroclinic::subcell_interface_term` with the pairs' form, and the subcell
branch of `add_reference_advection`.) C* is the centred value with the
end-cell exception below ("A shore route leaving the bed or surface").
The momentum and the turbulence's
w-cells keep the direct edges, as with the pairs; an interface with a thin
column is piece 3's.

The exchange identity then holds on those edges as on a pair's: the
reference's advection against the force sums to zero to 1e-11 of its scale
in every case of
`the_reference_advection_and_the_pressure_gradient_exchange_pseudo_energy_exactly`,
where the routed transport against a force along the levels misses by
1.3e-3 to 6.3e-3 of it. And the head on a shore element's interface is the
depth mean of pressure differences at equal heights, as at a face: it
vanishes at rest in any water whose surfaces of equal density are level,
where the level's own vanished for the reference alone. The third item of
"What the argument covers" keeps its form.

Measured on the 2926 patch (`notes/geometry-mesh.md` has the tables; T
outside the range of its start, the furthest over every step, with the
limiter at heights; without this piece / with it):

| | the patch | the elements off the subcells |
|---|---|---|
| 0.5 m seiche, 20 min | 1.3e-4 / 6.3e-5 °C | 6.3e-5 °C with both |
| … at half the stratification, by 2, 3 and 4 h | 1.2e-2, 3.3e-2, 5.3e-2 / 3.2e-5 °C at each | 3.2e-5 °C with both |
| 1 m seiche, 20 min | 2.9e-2 / 1.3e-4 °C | 1.3e-4 °C with both |
| 2 m seiche, 20 min (the implicit vertical split) | 1.30 / 9.5e-2 °C | 9.5e-2 °C with both |

With the piece the patch's furthest value is a routed element's in every
run made: the shore elements no longer stand out. Without a limiter the
0.5 m seiche's samples at 5 and 20 min are 4.0e-5 and 4.3e-5 °C for
4.7e-3 and 3.1e-3, a thousandth of the smoothed control's. At rest the 12
elements around two shore elements side by side fall at every step, as
without it (0.178686 and 0.159487 of the start at 48 and 192 h for
0.178306 and 0.159032).

*The climbs' Courant numbers.* A shore element's 63 m column beside a
column of 6 m sends its water up through the thin layers at its top, and
what crosses a σ-surface there is the interface's flux over a cell one
layer thick: the horizontal Courant number over `Δσ`. That is what the
water does (it rises over the sill within one node's width), and the
σ-edges hid it by carrying the water through the bed's height. In the 2 m
seiche the largest outflow Courant number of a column is 120 in 20 s
steps, and the step's vertical bound falls to 0.49 s (131 and 0.27 s until
the surface bounded a route, piece 1). So the piece needs
what piece 5 gave the climbs, and is taken only with it
(`Hydrostatic3D::with_shore_routes` does nothing without
`with_net_vertical_flux`): at the central value of their two cells these
climbs are in no bound and in no split, and the seiche is 1e4 °C out of
range within five minutes. The implicit vertical advection splits them
(the runs' default), and the step's vertical bound counts them
(`LayerTransport::net_vertical_rates_into`: an element on the subcells,
its columns that are not thin). In a shore element that bound is a margin
and not a bound on every stage: it is taken at the step's first state, so
a column that wets within the step turns its interface's climbs on after
it, and its transports hold nothing of the exchange with a thin column
(rates up to eight times the bound's in single elements of the seiche
below, which holds; `notes/geometry-mesh.md`, "The review of the sixth
piece"). In explicit steps of 1 s the 2 m seiche
went 26 °C out of range in its sixth minute; in steps of the bound it
holds at the split's 9.4e-2 °C
(`a_strong_seiche_in_explicit_steps_holds_at_the_steps_bound_with_the_shore_routes`;
in the steps of the bound without those climbs, 1.3e4 °C).

**What the argument covers.** Linearised about rest in the reference and
continuous in time, the pseudo-energy's rate with the six pieces and the
first-order shore flux is the sum of:

- the layers' central fluxes against the force: zero, edge by edge, the
  routes' edges included (the identity);
- the part of the 2D mass flux that no velocity carries, at the faces:
  `−½ ρ₀ g w c (δη + π)²` per node, except where the positivity bound cuts
  the head (above);
- the same part on a shore element's own interfaces between two columns
  that are not thin: `−½ w |m| c ρ₀ g (Δη + 𝒫/ρ₀)²`, with the same
  exception (`𝒫` the depth mean of the pressure differences along the
  routes there, piece 6);
- a thin column's interface: the two bounded terms of piece 3, with no
  sign;
- the dissipation of the momentum's Riemann fluxes, of the upwind face
  values and of the mixing: signed.

So the rest state over a bed that is not smoothed is neutral or damped by
construction wherever the columns are not thin: in the fully wet elements,
at every face, and between a shore element's columns of water. What has no
sign is a thin column that holds water, bounded by the interface's depth
over the neighbour's, and the positivity bound's cut of a head. Time is not
covered: the barotropic pass and the 3D stages are split, the head is held
over the pass, and the proof is for neither. The runs below are what stands
for that.

Until 2026-12-10 the third item read "bounded, with no sign", without a
head there, and the conclusion was claimed for the fully wet elements and
every face. Term by term that was true, and the rest state grew all the
same (piece 2): a head that was right for its own face changed what the
term without a sign beside it had to work on. One term without a sign among
signed ones decides, so the claim now is for the places where every term
has one, and the thin columns' terms are the ones to watch in the checks on
the real mesh.

**The step.** Every edge of a route is an edge as the direct one is, so the
frequency of the reference's waves along the routes is the largest singular
value of the same kind of `B` as in "The frequency along sloping levels":
an edge from the cell `p` to the cell `q`, `z_q − z_p` apart, carrying the
share `s` of the level-`l` half flux `h`, adds
`n_c (z_q − z_p) s h √Δσ_l / √(m_c D_c Δσ_c)` at each end `c`
(`baroclinic::route_frequency_of`, by power iteration as for the pairs;
`the_route_frequency_is_the_routes_operators` holds it within 1 % of the
operator assembled from the kernels, 0.9907 to 1.0000 of it). A hop's
heights differ by less than a layer where the direct edge's differ by the
level's rise, but every level's climb displaces the cells it passes: in
gentle elements the routes' frequency is 0.95 to 1.21 of the pairs', in
steep ones under a thermocline 0.27 to 0.36, and on the 15 → 300 m cliff
0.068 (0.0022167 against 0.032380 1/s). `Hydrostatic3D::sloping_level_step`
takes it with `EqualHeights`, with the same margin.

| the model's step at rest | σ-pairs | the scheme at equal heights |
|---|---|---|
| 15 → 300 m cliff, SSP-RK3 | 45.47 s (sloping levels) | 111.23 s (advection and internal waves; the sloping levels allow 664.16 s) |
| ... SSP-RK(4,3) | 56.60 s (sloping levels) | 111.23 s (advection; the sloping levels allow 826.79 s) |
| 2926 patch, SSP-RK3 at the runs' Courant number 2 | 64.69 s (advection; sloping levels 81.31 s) | 64.69 s (advection; sloping levels 101.84 s) |
| ... SSP-RK(4,3) at the runs' Courant number 4 | 101.21 s (sloping levels) | 116.71 s (sloping levels; advection 129.37 s) |

The cliff holds at its 111.23 s for 6 h with both schemes (1.2e-12 and
9.3e-13 m/s; gate
`the_models_step_with_the_routes_is_advections_and_holds_the_reference_over_a_cliff`).
Beyond the model's step (`probe_sloping_level_step`, 6 h from round-off):
the rest state stays at 1.4e-12 m/s or less up to 469 s (SSP-RK3) and 584 s
(SSP-RK(4,3)), 0.6 of the routes' own reach, is at 1.9e-8 and 3.8e-9 m/s at
0.8 of it and is lost at the reach (3.6e-2 and 4.2e-2 m/s). Seeded, a flat
channel of 300 m, with no sloping level in it, turns between the same steps
(SSP-RK3; pseudo-energy at 6 h, cliff with the routes / flat channel:
0.397 / 0.521 at 469 s, 9.5 / 18 at 547 s, 1.3e9 / 2.3e9 at 625 s): beyond
the model's step the limit is the internal waves' of the flat water beside
the cliff, not the routes'.

*The climbs in the vertical bound* (2026-12-09). The climbs are water through
σ-surfaces that `Ω` does not count, and the vertical advection's bound,
`|Ω| Δt/H_z ≤ 1`, was `Ω`'s alone. With piece 5 it holds for the volume the
tracers' vertical scheme carries, `Ω` and the climbs together, beside `Ω`'s
own for the momentum (`LayerTransport::net_vertical_rates_into`, from the
last `post_process` as `Ω` is, or from the state itself where there has
been none: a first step, a resume). The gate
`the_steps_vertical_bound_takes_the_routes_climbs` has a current of one
speed over the depth along a channel that falls from 20 to 100 m over 8 km:
it follows the levels, `Ω` is zero to round-off and bounds nothing (4e17 s),
and the climbs bound the step at 405 s, 0.90 of `Δσ D/(ū |σ| ∂D/∂x)` at its
least over the layers' centres. At rest the bound is `Ω`'s, so no step of
the table above changes.

Under flow it can be the shortest bound. In the 2 m seiche over the 2926
patch (at 1, 2, 3, 5 and 10 min of a run in 5 s steps; SSP-RK3 at the runs'
Courant number 2):

| | 1 min | 2 min | 3 min | 5 min | 10 min |
|---|---|---|---|---|---|
| advection and internal waves | 21.8 s | 12.4 s | 10.2 s | 8.5 s | 36.1 s |
| vertical, `Ω` alone (the climbs central) | 44.6 s | 12.4 s | 17.0 s | 23.2 s | 19.5 s |
| vertical, `Ω` with the climbs | 3.9 s | 9.9 s | 16.5 s | 5.7 s | 19.5 s |

(The first entry read 2.7 s until 2026-12-10: the bound counted the climbs
of an element on the subcells, which no scheme carries; the second review,
1, below.)

(in the 1 m seiche 19.8, 16.9, 25.6, 19.4 and 67.9 s with the climbs for
170, 28.4, 32.9, 80.1 and 90.3 s of `Ω` alone, beside advection's 43.1,
17.9, 15.1, 18.8 and 61 s). It is the forward-Euler bound of an
upwind-limited flux, taken at its largest over the columns, and a run can
be over it for a while: the 2 m seiche in steps of 1, 2.5, 5 and 10 s, up
to 2.6 times the bound in its first minute, leaves the routed elements the
same excursions to three digits without a limiter (0.20, 0.59 and 0.12 °C
at 2, 3 and 5 min), and with the limiter at heights 7.3e-3 to 3.9e-3,
8.3e-2 and 3.1e-3 to 1.7e-3 °C, the smaller at the longer steps. In steps
of 20 s the run without a limiter loses them (2.5 °C at 5 min, 53 °C at
10), and in steps of 30 s it does not finish. That is the climbs' Courant
number and not advection's, whose bound those steps exceed as well: with
the climbs' excess advected implicitly (the next paragraph) the same runs
hold. With the limiter at heights every explicit run holds to 40 s (9.4e-2
to 7.3e-2 °C): the limiter hides what the bound is for.

*The climbs in the implicit split* (2026-12-09). The runs' adaptive
implicit vertical advection (`Hydrostatic3D::with_implicit_vertical_advection`,
`physics::implicit_advection`; every 3D case has it on) advects the
part of `Ω` beyond an outflow Courant number of 0.4 implicitly, first-order
upwind, after every stage, and the step's vertical bound is then not
applied. The climbs are no part of `Ω`: a split of `Ω` alone left them
explicit whatever their Courant number, beside an `Ω` that no longer
cancelled them. With piece 5 the volume the tracers' vertical scheme
carries, `Ω̃ = Ω + U/m`, is split by its own Courant numbers beside `Ω`
(`LayerTransport::fill_tracers_omega`): the stages advect the tracers with
`Ω̃_e` and the relaxation takes them with `Ω̃_i`
(`apply_implicit_vertical_fluxes`), the momentum and the turbulence with
`Ω`'s parts as before. The split's three properties hold as they stand:
the tracers' explicit continuity is the routes' hops and `δΩ̃_e`, which
with `δΩ̃_i` is the layer's own change of thickness, so a uniform tracer's
inventory after a stage is `C (H_z + βΔt δΩ̃_i)` and `x = C` solves the
relaxation; every flux leaves one cell for its neighbour; the matrix is an
M-matrix at any step.

Measured in the 2 m seiche without a limiter (the routed elements' T
furthest outside its start's range within 5 and 10 min, °C;
`output/p13_routes/implicit_gap/`):

| steps | explicit | implicit, `Ω` split alone (until 2026-12-09) | implicit, the tracers' volume split |
|---|---|---|---|
| 10 s | 0.62, 0.62 | 0.62, 0.62 | 0.62, 0.62 |
| 20 s | 2.5, 53 | 2.5, 49 | 0.62, 0.62 |
| 30 s | 1.3e3, blown up | 8.3e2, 4.8e4 | 0.57, 0.57 |
| 40 s | 7.7e4, blown up | 1.0e4, blown up | 5.6, 5.6 |

At 20 and 30 s the run is back at the scheme's own value without a limiter
(0.62 °C in short steps; at 20 s up to 97 of the patch's columns have an
implicit part); at 40 s, four times advection's bound, it is not.
With the limiter at heights 8.7e-2, 9.6e-2 and 4.8e-2 °C at 20, 30 and 40 s
(explicit: 9.3e-2, 7.4e-2 and 7.3e-2). Gates:
`a_strong_seiche_in_long_steps_holds_with_the_climbs_in_the_implicit_split`
(the 20 s row, since 2026-12-27 in the step's bounds but the vertical one:
0.004 °C, asserted under 0.1, where the explicit control is over 10) and
`the_implicit_vertical_advection_takes_the_routes_climbs` (a current of
1.2 m/s along the levels across a cliff, outflow Courant numbers of 0.81
with the climbs and 0.06 for `Ω`: implicit in 15 columns, in none with a
split of `Ω` alone; a uniform salt to 6e-14 and the inventories to 1e-14
through ten minutes of it). With every new switch off the implicit path
keeps its bits (four runs of `probe_state_bits` with the split on, the
build before the change against the one after).

The 20 s row in the other configurations the scheme has to hold in (the
routed elements' T furthest outside within 10 min, explicit / with the
split; `output/p13_routes/implicit_variants/`): at P1 246 / 2.3e-2 °C
without a limiter and 26 / 1.9e-3 with the limiter at heights; at a thin
depth of 1 m blown up / 0.62 and blown up / 8.0e-2; with SSP-RK(4,3), whose
stages bear the explicit step, 0.64 / 0.64 and 9.4e-2 / 9.4e-2; P1,
SSP-RK(4,3) and 1 m together 6.0e-2 / 6.0e-2 and 3.6e-2 / 3.6e-2. Volume,
heat and salt to 4e-14 in every run that stays finite.

**Measured at rest** (the slices of "Measurements": a step of the bed
inside one 1 km P2 element of an 8 km channel, 20 levels, the summer
pycnocline, not smoothed; hour map at 100 Krylov vectors, pseudo-energy of
a 1e-6 random departure in 36 s steps):

| | hour map: leading \|μ\| (largest growth of the norm) | pseudo-energy at 96 / 192 / 300 / 400 h |
|---|---|---|
| 15 → 300 m, σ-pairs | 0.999075 (0.999713) | 0.2035 / 0.1835 / 0.1747 / 0.1705 |
| 15 → 300 m, routes | **1.017198** (1.042543) | 0.2327 / 1.0996 / 71.27 / 4032.7 |
| 15 → 300 m, routes and head | 0.999181 (0.999769) | 0.2134 / 0.1925 / 0.1847 / 0.1813 |
| 150 → 0.5 m, σ-pairs | 0.999704 (1.002215) | 0.2479 / 0.2364 / 0.2325 / 0.2309 |
| 150 → 0.5 m, routes | **1.006713** (1.029922) | 0.2660 / 0.2782 / 0.4193 / 1.1268 |
| 150 → 0.5 m, routes and head | 0.999643 (1.002187) | 0.2586 / 0.2468 / 0.2424 / 0.2416 |

The thin column's interface (0.5 m columns beside 150 m, thin depth 1 m,
first-order shore flux; pseudo-energy at 96 / 300 / 600 / 1000 h, and the
steps of the 100,000 over which it rose by more than 1e-7 of itself):

| | seeded in the columns that are not thin | seeded in every unknown |
|---|---|---|
| σ-pairs, before | 0.2079 / 0.1880 / 0.2599 / **0.8030**; rising by up to 3.6e-5 | 0.4911 / 0.4023 / 0.3662 / 0.3574; the thin columns' `δT` 1.4e-3 °C and growing |
| σ-pairs, the thin column's interfaces at heights | 0.2074 / 0.1666 / 0.1486 / 0.1390; none | 0.4874 / 0.3985 / 0.3601 / 0.3387; none; `δT` 9.3e-7 °C, the seed's |
| every piece, SSP-RK3 (600 / 1000 h) | 0.1485 / 0.1388, and 0.1335 at 1400 h; one step of 140,000, by 1.7e-7 at 1240 h (none less the totals' drift, below) | 0.3601 / 0.3387; none |
| every piece, SSP-RK(4,3) (600 / 1000 h) | 0.1501 / 0.1404; none | 0.3601 / 0.3387; none |

The 2926 patch at rest with every piece, in 30 s steps, falls at every step
over 300 h at thin depths of 1 and 1.5 m with either seeding (to 0.2104 and
0.2147 of the start; 0.2696 and 0.3103 seeded in every unknown), and over
96 h at P1, with SSP-RK(4,3) and with both, at thin depths of 0.1 and 1 m
(to 0.224 to 0.251; 0.322 to 0.407 seeded in every unknown).

**Two shore elements side by side (2026-12-10).** The coastline mesh that
is not smoothed, at rest, seeded 1e-6 in T, every piece. Runs of
`froya_real_data` (SSP-RK(4,3) stages at the runs' Courant number), the
largest speed:

- *The full mesh with the head at the faces alone* (10.61 s steps, 48 h):
  at the seed's level in the walled corners to 43 h (1.2 to 1.7e-6 m/s),
  then at elements 9097 and 9092: 1.93e-6 m/s at 43.5 h, 3.11e-6 at 47.2 h,
  the largest `|δT|` from 1.5e-5 to 5.7e-5 °C over the last hour.
- *The 104 elements within 1.5 km of element 9092* (18.35 s steps), the
  head at the faces alone: 3.5e-7 m/s at 59 h, 1.1e-6 at 74 h, 5.0e-6 at
  97 h, 1.7e-5 at 112 h, 6.8e-5 at 135 h, at the 32 m column the two
  elements share. Without the head 2.0e-7 at 104 h and falling; without the
  routes 1.7e-5 at 112 h; without piece 3 as with it. With no head between
  two shore elements 1.7e-7 at 120 h (`|δT|` 3.5e-6 °C, rising: 1.5e-6 at
  74 h); with no head at any face of a shore element the same at every
  printed step; with none between a shore element and a fully wet one only,
  8.3e-6 at 120 h (`|δT|` 5.1e-4 °C). With the head at the faces and on the
  shore elements' interfaces, the scheme: 4.4e-7 m/s at 18 h, 1.7e-7 at 120 h and 1.2e-7 at 219 h, the kinetic energy falling at every printing from 2.6 h on (19 times less at 219 h than at 18 h), the largest `|T - T(0)|` between 1.2 and 1.6e-6 °C from 18 h on (1.58e-6 at 41 h, 1.49e-6 at 120 h, 1.23e-6 at 219 h).
- *Smaller cut-outs, at 120 h, the head at the faces alone / none between
  two shore elements:* 51 elements 5.4e-6 / 1.1e-7 m/s (`|δT|` 2.9e-4 /
  8.6e-7 °C), 28 elements 1.3e-5 / 1.2e-7 (7.1e-4 / 1.3e-6), 12 elements
  6.2e-6 / 9.2e-8 (3.6e-4 / 1.5e-6). The 12 elements with the scheme:
  3.7e-7 m/s at 18 h, 9.2e-8 at 120 h and 6.8e-8 at 219 h, the kinetic energy falling at every printing from 2.6 h on (33 times less at 219 h than at 18 h), the largest `|T - T(0)|` from 6.0e-7 °C at 25 h to 1.07e-6 at 219 h, ever more slowly (by 2e-9 over the last 8 h): the size of the seed, 1e-6, from which that difference is measured.

The 12 elements in the test harness (the pseudo-energy of a 1e-6 departure
in the columns that are not thin, of its start, at 24 / 48 / 72 / 96 h and,
where run, 192 h):

| stages, step | the head at the faces alone | ... and none between two shore elements | at the faces and on the shore elements' interfaces (the scheme) |
|---|---|---|---|
| SSP-RK(4,3), 18 s | 0.2342 / 1.480 / 46.34 / 1623 | 0.1981 / 0.1815 / 0.1787 / 0.1851 | 0.1968 / 0.1783 / 0.1712 / 0.1675 / 0.1590 |
| SSP-RK3, 18 s | 0.1987 / 0.1828 / 0.1805 / 0.1876 / 0.6378 | 0.1975 / 0.1813 / 0.1786 / 0.1846 / 0.6268 | 0.1963 / 0.1781 / 0.1710 / 0.1669 / 0.1574 |
| SSP-RK(4,3), 9 s | 1.205 / 983.2 / 6.84e5 / 8.90e6 | 0.2006 / 0.1829 / 0.1800 / 0.1867 | 0.1985 / 0.1790 / 0.1717 / 0.1684 / 0.1633 |
| SSP-RK3, 9 s | 0.8422 / 404.7 / 2.12e5 / 6.82e6 | 0.1997 / 0.1822 / 0.1792 / 0.1859 | 0.1980 / 0.1787 / 0.1715 / 0.1680 / 0.1617 |

The first column is a mode of the space scheme, which SSP-RK3's damping at
18 s hid. The second turns at 72 h and rises, with either scheme and step.
The third falls at every step in 18 s steps, and in 9 s steps less the
totals' round-off drift (piece 2).

**After hundreds of hours: the totals' round-off.** The pseudo-energy of
the 150 → 0.5 m slice with the routes and the head stops falling at about
800 h and rises slowly after: 0.2390 at 800 h, 0.2403 at 1000 h, 0.2506 at
1400 h, with single steps rising by up to 1.1e-5 of it. The same at 27 s
steps (0.2560 at 1400 h) and with SSP-RK(4,3) (0.2509), so it is not the
step. It is not a
mode either: it is the volume, the heat and the salt drifting by round-off,
which the pseudo-energy about a fixed rest state counts as a departure (a
uniform change of `η`, `T` and `S`). SSP-RK3's last combination is
`u·fl(1/3) + fl(2/3)·u₂`, and the two weights sum to `1 − 2⁻⁵⁴` in double
precision. A constant does not move under it (the rounding of the sum
absorbs the deficit). A state that varies from stage to stage does, by that
fraction of itself on average: 300 m of water by 1.6e-14 m per combination,
the salt of 35 by 1.9e-15 per step in exact arithmetic on the same numbers
(2.0e-15 per step measured on the slice). Every run has it, today's
σ-pairs and a flat channel included; it shows here because nothing else is
left after 800 h. Taking the departure less what changes the three totals
(`probe_pseudo_energy DGRS_PARTS=1`), at 400 / 800 / 1000 / 1400 h:

| | as it is | less the totals' drift |
|---|---|---|
| 15 → 300 m, routes and head | 0.1813 / 0.1733 / 0.1716 / 0.1707 | 0.1744 / 0.1622 / 0.1589 / 0.1542; no step rises |
| 15 → 300 m, σ-pairs | 0.1592 at 1400 h | 0.1444 at 1400 h; no step rises |
| 150 → 0.5 m, routes and head | 0.2416 / 0.2390 / 0.2403 / **0.2506** | 0.2453 / 0.2406 / 0.2396 / 0.2392; single steps rise by up to 1.6e-6 |
| 150 → 0.5 m, σ-pairs | 0.2202 at 1400 h (0.2140 at 3000 h) | 0.2265 at 1400 h; single steps rise by up to 7.8e-7 |

(The deflation is not orthogonal in the energy's norm, so the deflated
number can be the larger.) Taking the drift out of the run itself confirms
it: with the state put back on the start's totals every 10 h, the
pseudo-energy as it is falls throughout on both slices (150 → 0.5 m: 0.2449
/ 0.2401 / 0.2385 / 0.2359 at 400 / 800 / 1000 / 1400 h; the cliff 0.1743 /
0.1622 / 0.1589 / 0.1542). So "the pseudo-energy falls through 1000 h" is
met on the cliff and on the thin column's slice, and on the 150 → 0.5 m
slice at a thin depth of 0.1 m only less the totals' drift. A combination
without the deficit (`u + (u₂ − u)·fl(2/3)`) would remove it and change
every run's bits; it is parked in `notes/3d-numerics.md`.

**Measured under flow** (the 2926 patch, not smoothed, walls, a 0.5 m
seiche, first-order shore flux; `probe_patch_seiche`; `f` the fraction of
the reference's stratification in the water; T in °C / S outside the range
of their start at 5 and 20 min):

| | σ-pairs, before | the scheme at equal heights | the control: the bed smoothed for the pycnocline, σ-pairs |
|---|---|---|---|
| `f` = 1, no limiter | 9.2e-2, 0.17 °C | 4.7e-3, 3.1e-3 °C / 1.0e-3, 8.1e-4 | 3.8e-2, 2.4e-2 °C / 1.5e-2, 8.7e-3 |
| `f` = 1, the runs' limiter | 0.33, 7.0e-2 °C | 8.6e-5, 4.2e-5 °C / 5.2e-5, 3.8e-5 | 6.8e-5, 1.0e-4 °C / 2.7e-6, 2.0e-6 |
| `f` = 0.5, no limiter | 1.7, 1.4 °C | 5.6e-3, 2.5e-3 °C / 1.3e-3, 9.7e-4 | 8.1e-4, 0.23 °C / 3.0e-3, 9.4e-2 |
| `f` = 0.5, the runs' limiter | 2.0, 2.1 °C | 2.0e-5, 2.1e-5 °C / 1.7e-4, 3.6e-4 | 1.8e-2, 0.34 °C / 9.0e-3, 0.13 |
| `f` = 0, no limiter | | 3.7e-13, 1.4e-12 °C | |
| `f` = 0, the runs' limiter | 1.8, 4.9 °C | 1.7e-8, 7.1e-8 °C (4.1e-6 at 60 and 120 min) | 0.59, 0.74 °C |
| at rest, `f` = 0: largest layer speed | 0.31, 0.77 m/s | 0.007, 0.024 m/s | 0.14, 0.24 m/s |
| at rest, `f` = 0.5, no limiter | 1.2, 1.4 °C | 0, 0 °C (2.4e-4 at 120 min) | 2.4e-7, 0.20 °C |

The scheme's column is that of the five pieces (measured again on
2026-12-09: the four pieces' to the digits printed, but for the salt at
`f` = 0.5 with the limiter, 2.4e-4 at 20 min for 3.6e-4), and of the head
at the faces alone. With the head on the shore elements' own interfaces
(2026-12-10) the two samples are the same to the digits printed but for
`f` = 0.5: without a limiter the salt 1.3e-3 and 9.1e-4, with it 1.7e-4
and 2.6e-4; at rest without a limiter 3.2e-4 °C at 120 min for 2.4e-4; and
uniform water with the limiter 1.6e-8 and 1.9e-8 °C. What it changes is
after the first 20 minutes, in the next table.

Two samples miss what happens between them. The same runs with the furthest
outside the range over every step (2026-12-09, `SeicheReport::most_outside`;
T in °C / S, within the first 20 min and within two hours; the σ-pairs on
the same bed are the build of the day, which is the build before to the
bit):

| | σ-pairs, the same bed | the scheme at equal heights | the control: the bed smoothed for the pycnocline, σ-pairs |
|---|---|---|---|
| `f` = 1, no limiter | 0.32 / 0.12, the same | 7.2e-3 / 1.9e-3, the same | 4.9e-2 / 1.8e-2, the same |
| `f` = 1, the runs' limiter | 0.44 / 0.17, the same | 1.3e-4 / 6.8e-5, 1.3e-4 / 1.2e-4 | 3.0e-2 / 1.2e-2, 3.4e-2 / 1.3e-2 |
| `f` = 0.5, no limiter | 2.4 / 0.88, 21 / 5.1 | 5.6e-3 / 1.8e-3, 2.1e-2 / 9.7e-3 (5.6e-3 / 3.1e-3 until 2026-12-10) | 0.37 / 0.15, 1.6 / 0.64 |
| `f` = 0.5, the runs' limiter | 2.1 / 0.81, 4.0 / 1.5 | 6.3e-5 / 3.1e-4, 1.2e-2 / 5.1e-3 (6.4e-5 / 1.4e-3 until 2026-12-10) | 0.46 / 0.18, 0.47 / 0.18 |
| `f` = 0, no limiter | 1.4e-12, 8.4e-12 °C | 1.4e-12, 8.5e-12 °C | 1.4e-12, 8.5e-12 °C |
| `f` = 0, the runs' limiter | 4.9 / 1.8, 6.9 / 2.6 | 5.6e-6 / 4.2e-8, 5.8e-6 / 4.2e-8 | 0.74 / 0.28, 1.4 / 0.53 |

(The scheme's column is with the head on the shore elements' own
interfaces, measured on 2026-12-10, and without piece 6; its rows at the
reference's stratification are what they were. At half of it the two
hours' values were the price of that head: one bed cell of a shore
element. With piece 6 that cell stays in its range, 3.2e-5 °C within two
hours and within four, and the row with the limiter at the reference's
stratification is 6.3e-5 / 5.8e-6 within 20 min; the table of piece 6.)

So the control with its limiter, 6.8e-5 and 1.0e-4 °C at the two samples, is
3.0e-2 °C outside between them, and the scheme at equal heights is then the
closer of the two in every row, with a limiter by 39 times at the least. At
`f` = 0.5 a shore element's bed cell is what grew over the two hours (to
1.2e-2 °C and 5.1e-3 with the limiter: the elements off the subcells stay
at 3.2e-5 °C and 3.1e-4), until piece 6.

The gate `a_seiche_over_a_steep_shore_keeps_its_tracers_in_range` runs the
first two rows beside the control. Its thresholds are the control's and not
round-off: no scheme of central values without a limiter keeps the range
here, the control included, whose levels lie along the stratification. So
the gate asks of the scheme without a limiter a hundredth of the control's
(it gives a thousandth), and with the limiter 1e-4 °C and 1e-5 in S (it
gives 4.3e-5 and 1.3e-6, the control 1.0e-4 and 2.7e-6). Those are the
samples at 5 and 20 min. The scheme without piece 6 is the gate's mutant
(an eighth of the control's without a limiter; asserted over a
twentieth): its salt with the limiter was 19 times the control's, the bed
layer of a 71 m column in a shore element, joined along its level to the
beds of the shallow columns beside it.

Over a flat bed the routes cost nothing measurable in the flow they carry
(the existing gates with a reference and σ-pairs / with the routes): a lock
exchange's fronts at Fr 0.4811 and 0.4803 with both, T out of range by
6.1e-13 and 6.0e-13 °C; the internal seiche's period 0.1448 % off with
both, its loss per period 0.1317 % and 0.1334 %; the estuary's surface
current 0.1819 / 0.1981 / 0.2239 m/s with both; the seamount at rest for
36 h 2.0e-11 and 1.2e-11 m/s.

**A shore route into another level (2026-12-17; every cell's hops since
2026-12-24).** For a hop
carrying volume per time `Q > 0` from D to R, let `C*` be its tracer value.
Subtract `C_D` times the water equation from the inventory equation. The
hop's contribution to `V_D dC_D/dt` is `−Q (C* − C_D)`. With the centred
value a cold donor cools faster as the receiver gets warmer, even when
the inflows are all warmer than the donor. A smaller step retains this
term. If the hop crosses levels it also changes the inventory of the
donor's entire σ-layer, which its horizontal limiter must keep.

On a subcell interface, for a **hop into a different level**,
`transport_3d::hop_value` on both backends uses

```text
δ = C_R − C_D                       r = Cref_R − Cref_D
m = minmod(δ, r)                    C* = C_D + m/2
```

Here `minmod` keeps the smaller magnitude with the common sign, or zero
for opposite signs. Without a reference set `r = 0`. Use the actual hop
ends, including the bracket indices. The reference part stays centred
as in the vertical scheme and the rest travels at the donor value. Until
2026-12-24 only the hops out of a column's end cells took it. An interior
cell runs away too where most of its water crosses to a much shallower
column: 0.10 °C under its start's range in the stratified channel on the
shallow lines, 0.77 °C over it on the mesh refined twice
([measurements](../notes/geometry-mesh.md#every-hop-limited-done-2026-12-24-p13)).
Since 2026-12-25 the pairs of a whole element take it as well, on the hops
across more than one level (`transport_3d::PAIR_REACH`): on the measured bed
of Frøya the bed cells of elements that are wet everywhere ran away the same
way, to 6.48 °C in water of 7.4 and up. A pair whose level rises by less than
a layer keeps the central value and the split form's order.
The same flux leaves D and enters R. At fixed water flux the change from
centred contributes `−Q δ (δ − m)/2 ≤ 0` to the rate of the sum of
`V C²/2`. It vanishes for `C = a + b Cref`, `0 ≤ b ≤ 1`, preserving both
uniform water and the reference exchange with the pressure force. No
volume, climb, momentum flux or limiter bound changes.

This limits one contribution. Other fluxes can still introduce extrema,
and the step still needs a bound on the sum of outgoing hops. On a smooth
slope at fixed vertical resolution a neighbouring level takes an
`O(Δx)` share of a route. For a vertically uniform, horizontally linear
tracer the difference in the route's flux is then `O(Δx²)`, checked by
`a_shore_routes_flux_converges_quadratically_on_a_smooth_slope`. This
test does not establish a global order on an unresolved cliff. The
[Frøya replay and alternatives](../notes/geometry-mesh.md#tidal-transport-across-a-shoal)
measure the effect under flow.

**Where this stops.**

- *The shore elements' step, and their climbs.* Piece 6 took the routes
  to a shore element's own interfaces, the first item here until
  2026-12-10 (one bed cell at half the stratification 1.2e-2 to 7.2e-2 °C
  out by two to five hours; a 63 m column 1.3 °C out in a 2 m seiche: both
  gone, the table of piece 6). What it left is the step. A shore element
  keeps the bound's first rule, with the piece as without: on the
  coastline mesh that is not smoothed a shore element binds (one dry node
  beside 60 to 80 m columns), so that mesh steps at 10.61 s where
  advection and the internal waves would allow 23.71 s. The rule has room:
  the 12 elements around two shore elements hold at rest in steps of 36 s,
  twice what the rule gives them (18.35 s), with five pieces and with six,
  and are not numbers within 23 steps of 54 s with both. A measured
  frequency for the shore elements, as the pairs' elements have, is what
  would use it. And the shore elements' climbs are the strongest there
  are (piece 6): in explicit vertical advection they set the step (0.49 s
  in the 2 m seiche), with the implicit split they are the next item's
  mixing, and with local time stepping a shore element steps finer for
  them (an element's local step is four times its vertical bound with the
  split). A tide over the real bed is what will say how much.
- *The climbs' implicit part mixes.* Where water moves level over steep
  σ-surfaces at an outflow Courant number over 0.4, the part of the
  climbs' volume beyond it is advected first-order upwind and backward
  Euler ("The step"), while the hops it should cancel against stay
  explicit and central: level flow then diffuses the stratification with
  `κ ≈ |Ω̃_i| H_z / 2` in those columns, as any implicit part does where it
  acts, and it is not reconstructed about the reference. At rest nothing
  is implicit. On the 2926 patch in steps the runs take (10 s) the 2 m
  seiche's numbers with the split are the explicit ones to three digits.
  The coastline mesh has routed columns from 0.2 m, with layers of
  centimetres, and since piece 6 the shore elements' columns beside their
  deep ones, where a tide will put much of the climbs' volume in the
  implicit part: the day's tide of check (b) is where its mixing would
  show (the bed layer's T in the basin, against the same run with
  `debug_3d=…,explicit`).
- *The price.* A routed pair has four hop edges on a level where the σ-pair
  has one, in the force, in the reference's advection and in the tracers'
  transport. With every piece on a step costs 58 to 61 % more on the
  fixtures at one thread (`notes/geometry-mesh.md`, "The price": the 2926
  patch and `examples/profile_3d.rs`; 22 to 42 % on four threads; timed
  again on 2026-12-10 with the fifth piece and the interfaces' head,
  beside another run, 52 % and 26 to 41 %), and 22
  to 25 % more on the nested Frøya run on 24 threads (13 to 15 % per model
  hour, its step being longer), where the
  aim was 10 %. Where the sloping levels bound the step the routes give
  some of it back (the table above).
- *Water that is not the reference still has a force at rest*, the
  trapezoid error of its anomaly in the columns, which more levels reduce
  and the routes do not: uniform water under the reference runs its layers
  at 0.007 to 0.063 m/s over the patch's two hours (0.3 to 1.4 m/s before),
  in fully wet elements' bed layers.
- *The limiter's neighbours.* A node is bounded by the neighbouring
  elements' layer means around its height. Beside a shelf those are another
  water's: two of the four overshoots of
  `the_limiter_at_heights_gives_an_overshoot_to_no_node_at_another_height`
  stay whole for that reason.
- *Time*, as above, and the positivity bound's cut of the head beside a
  side that is nearly dry.
- *A tide over the real bed.* The fixtures are slices and two patches
  between walls. The full coastline mesh at rest, its day's tide and
  the 72 h nested run on the bed that is not smoothed are the checks of
  `notes/geometry-mesh.md`; `slopes_3d` stays the 3D default until they
  have passed. The first of them is what found the two shore elements, at
  43 h: the full mesh at rest with five pieces has since passed those hours with the largest speed in the walled corners (2026-12-10: to 47.75 h, 2.1e-6 m/s in a corner, the kinetic energy at its lowest and no shore element in the lead; with six pieces it was seen to 21 h, the five pieces' run to four digits, before both runs were stopped for the laptop's memory), and the 104 and the 12 elements around the two fall to 219 h with five pieces and the 12 to 192 h with six (above). The tide and the nest are to run on the GPU: the scheme is there since 2026-12-10, the first-order shore flux not yet (`notes/gpu.md`).

**The independent review (2026-12-09).** A fresh agent read the diff at
1969b6b and this section without the reasoning (its runs and temporary
tests: `output/p13_routes/review/`, not tracked). What it reran, it
confirmed: the bits with every switch off (16 configurations), the
inventories (3e-12 over 14,400 steps, the same with every setting of the
switches), the routes' node volumes, the antisymmetry of the route
correction and of the thin exchange, the head's antisymmetry, clamp and
positivity, and this section's numbers. It found:

1. *The routed elements out of range under stronger seiches* than the
   0.5 m this section had measured (0.78 °C at two minutes of the 2 m one).
   Piece 5 is the cure; the shore elements' share of it is in "Where this
   stops".
2. *The limiter at heights and a thin node below its element's other beds*
   (piece 4): the heat of the element was not kept. Fixed, with a gate.
3. *The climbs in no bound of the step.* They are in the vertical bound
   and in the implicit vertical advection's split now ("The step").
4. *`with_equal_heights(false)` was not neutral*: it took the routes from a
   model and left the other pieces. It now takes the five from a model
   whose pairs are routed and leaves any other as it is.
5. *The pieces one by one allow a combination worse than either scheme*:
   the routes with the limiter on the layers' means are 2.0 °C out of range
   within 20 min of a 2 m seiche at a quarter of the stratification. They
   are meant together, and `with_equal_heights` is how.

It also noted that a head that is not a number is dropped by the positivity
clamp rather than passed on, and that the head is written per element by
the pressure gradient and read from the left element's slot, which element
lists for the 3D stages would let lag a stage (they are not run on lists
today); both are Parked.

A second reviewing agent (2026-12-10, the diff from 1969b6b to 79ee51f:
the fifth piece and the fixes above) reran the fast gates and wrote tests of
its own (`output/p13_routes/review3/`, not tracked). It found the default
path unchanged by reading, the limiter's fix caught by its gate (the fix
reverted: the element's heat changed by 6.3e-3 of itself), and five things:

1. *The step's vertical bound counted climbs that no scheme carries.* The
   transports the bound is taken from know an element on the subcells by
   its thin columns alone; the stages put it there when a column is under
   twice the thin depth. In the first minute of the 2 m seiche an element
   whose shallowest column was 0.149 m deep (thin depth 0.1 m) bound the
   step at 2.70 s, where the tightest element whose climbs are advected
   allows 3.89 s. Speed, not safety. Fixed
   (`LayerTransport::net_vertical_rates_into` leaves out an element with a
   column under `Hydrostatic3D::subcell_depth`); gate
   `the_steps_vertical_bound_leaves_out_the_elements_on_the_subcells` (the
   bound as it was fails it at that element: 2.699 s for 34.100 s). The
   table of "The step" above has the corrected entry.
2. *A resumed run's first step was without the climbs' bound.* The rates
   were kept from the last `post_process` and a restart does not hold them:
   a run resumed at one minute of that seiche stepped at 21.80 s where the
   stopped run took 2.70 s (the elements' steps differed in 14 of 52
   elements; with the implicit vertical advection in 3). Fixed: where the
   model keeps no rates (before its first step, after a resume) the bound
   takes them from its own state (`Hydrostatic3D::net_vertical_rates_at`);
   gate `a_resumed_run_keeps_the_climbs_in_its_first_steps_bound` (the
   vertical bound and every element's step of the resumed model to the
   bit).
3. *The reference's advection on the vertical edges is not split as the
   tracers' volume is.* With the implicit vertical advection on, the
   correction about the reference (`add_reference_advection`) takes `Ω`'s
   explicit part and the whole of the climbs, where the tracers' explicit
   volume is `Ω` with the climbs less their own implicit part. With the two
   aligned (the reviewer's patch) the 2 m seiche in 20 s steps without a
   limiter has the routed elements at 0.639 °C and 0.297 for 0.624 and
   0.291 as it is, the patch's energy the same to five digits; with nothing
   implicit the two are the same to every digit. Left as it is; Parked.
4. *The bound's gate would have passed a climb one surface off* (it asks
   0.5 to 1.5 of the bound of water along the levels). The rates are now
   held to the volume the tracers' kernel carries, to 1e-12
   (`the_filled_tracers_volume_is_the_kernels_own`: a climb one surface off
   is 1.0945e-3 for 1.1000e-3 1/s there and fails; the older gate passes
   it).
5. *The tracers' filled volume on a list of elements* leaves the other
   elements' stale and marks all as filled. Nothing runs the 3D stages on a
   list today; Parked.

### Measurements

The probes run in pseudo-energy coordinates (`EnergyCoordinates`: the shear
times `√(ρ₀ m H)`, the depth mean times `√(ρ₀ m D)`, `η` times `√(ρ₀ g m)`,
the density anomaly about the reference at the layer's height times
`√(g m H/Γ)`; the squared norm is twice the pseudo-energy), on the departures
that keep the volume, the heat and the salt. Arnoldi's Ritz values then lie
in the step map's numerical range in that norm, whatever their residuals,
and the largest singular value of the Arnoldi matrix is the largest growth
of the norm over the horizon among the Krylov vectors. For a stable scheme
without tracer diffusion the Ritz values crowd the unit circle from inside
and do not converge one by one (the leading ones' residuals are 1e-2 to
1e-1), so three things are reported: that growth, the leading Ritz values at
30 and at 100 vectors, and the pseudo-energy of a random departure over days
(`probe_pseudo_energy`), which a growing mode of any shape would raise.

"Before" is the code of 2026-11-17 (σ-pairs of the full density with the
profile's force subtracted, LimitedAkima about the per-node vertical
reference); "after" this scheme, steps 1 to 5. Constant mixing
(ν 1e-3 m²/s), no tracer diffusion, no limiter. The terrace fixture is 22
elements of the smoothed Frøya bed around a terrace beside shore elements
with dry nodes, in 5 s steps; the slices are a step of the bed inside one
1 km P2 element of an 8 km channel, in 36 s steps, not smoothed.

**The spectrum of the step map** (largest growth of the norm over the
horizon / leading Ritz value):

| | before | after, 30 vectors | after, 100 vectors |
|---|---|---|---|
| terrace, 1800 s | a pair at 1.2974 (e-folding 115.2 min, ω 5.46e-4 rad/s, residual 8.7e-3), a second at 153 min | 0.99747 / 0.99531 | 1.00031 / 0.99979; then pairs at 0.9793 with the velocity and the anomaly in equal parts, at ω 1.12e-3 and 5.74e-4 rad/s: the second is the old mode's oscillation, decaying over a day |
| 15 → 300 m cliff, 3600 s | pairs with e-folding 46.9, 47.6, 48.5 min (residuals ≤ 2e-7); the norm grows 4.62× | 0.99819 / 0.99484 | 0.99972 / 0.99908 |
| land beside 300 m, 3600 s | on the day map, tracer modes at 2.24, 1.73, 1.37 (e-folding 30, 44, 76 h; residuals 3e-14, 2e-9, 4e-4) | 0.99948 / 0.98958 | 1.00242 / 0.99807 |
| 0.5 m beside 150 m, 3600 s | | 1.00054 / 0.99731 | 1.00195 / 0.99964 |
| 15 → 60 m, 3600 s | | 0.99881 / 0.99793 | 0.99974 / 0.99961 |

No Ritz value is above 1. The norm's growth over the horizon is above 1 by
3e-4 to 2.4e-3 on the terrace and beside shallow or dry columns at 100
vectors: transient, in the parts that have no partner (the 2D Riemann
flux's dissipation moves the stratification too, an interface to a thin
column, the splitting in time).

**At rest** (largest layer speed):

| | before | after |
|---|---|---|
| terrace, seeded with 1e-6 °C | 4.2e-7 m/s at 3 h, 1.3e-5 at 12 h | 4.7e-7 at 1 h, 3.75e-7 at 3 h, 4.6e-7 at 12 h |
| the cliff from round-off, 6 h | 6.6e-10 m/s (2.3e-8 when its gate was written) | 1.5e-12 |
| unsmoothed steps from round-off, 12 → 48 h | 15 → 300 m: 2.4e-6 → NaN; 0.5 → 150 m: 4.1e-8 → NaN; 15 → 60 m: 6.1e-11 → 5.0e-2 (e-folding 1.8 h); land → 300 m: 1.8e-12 → 2.6e-12 | at 48 h: 3.3e-12, 2.8e-12, 1.6e-12, 2.2e-12 |
| the cliff at the model's own step, 2 h | | 5.5e-13 (SSP-RK3, 45.3 s), 3.6e-13 (SSP-RK(4,3), 56.4 s); 1.7e-12 at the 27.4 s of the rule until 2026-11-21 |
| 0.5 °C off the reference everywhere, the cliff, 1 h | 0 (the force of a uniform anomaly) | 1.2e-12 (0.41 m/s with the displacement of step 3's first version) |
| the same on the terrace, 0.5 h | | 1.5e-12 (3.7e-2 m/s at 1 h with the first version) |

**Under flow** there is one run, not a gate: a seiche over the unsmoothed
cliff (`probe_seiche_over_a_cliff`: the free surface tilted by 0.2 m over the
8 km, 20 s steps). It stays bounded for the 12 h it ran: the largest layer
speed 7.4e-2 m/s at 1, 3 and 6 h and 4.1e-2 m/s at 12 h (the barotropic
seiche in 15 m of water, decaying), `T` off the reference at the node's
height by 0.28 to 0.63 °C, and the heat content kept to 1e-12.

**The pseudo-energy of a random departure** (every field, 1e-6 at most, the
totals kept; fraction of its start):

| hours | 1 | 6 | 24 | 48 | 96 | 144 |
|---|---|---|---|---|---|---|
| 15 → 300 m cliff | 0.525 | 0.399 | 0.286 | 0.237 | 0.203 | |
| land beside 300 m | 0.723 | 0.546 | 0.366 | 0.272 | 0.206 | |
| 0.5 m beside 150 m | 0.472 | 0.381 | 0.301 | 0.268 | 0.248 | |
| terrace | | 0.233 | 0.168 | 0.154 | 0.146 | 0.143 |

It falls at every step: 9600 of them on each slice, 103,680 on the terrace
(0.193 at 12 h). With steps 1 to 3 alone, the totals not kept and step 3's
first version, the terrace gave 0.229, 0.164, 0.151 and 0.1477 at 6, 24, 48
and 96 h, and 0.1507 at 144 h, with single steps rising by up to 1.4e-6 of
it.

**Conservation.** A 0.5 m seiche over a 12 → 4 m slope with a 6 °C
thermocline in the reference, one period, on 3, 6 and 12 levels
(`a_curved_reference_keeps_constancy_and_the_tracers_inventories`): the
volume to 1.9e-14, the inventories of `T` and `S` to 2.2e-14, a uniform
tracer uniform, while `T` moves by up to 2.6 °C at a node. With steps 1 and 2
alone the basin's mean `T` changed by 4.5e-3, 9.3e-4 and 2.6e-4 °C.

**The time step** (largest stable step: the hour's or two hours' map stays
finite; the model's bounds at Courant number 1):

| | before | after |
|---|---|---|
| terrace: largest stable step | 30 s (36 s blows up within the hour) | 30 s (36 s blows up) |
| terrace: the model's bounds | advection and internal waves 10.3 s | the same; sloping levels 57.7 s (a shore element's interfaces), not binding |
| 15 → 300 m cliff: largest stable step | 240 s (360 s blows up; its round-off grows at any step) | 60 s (72 s blows up) |
| 15 → 300 m cliff: the model's bounds | advection and internal waves 161.5 s | sloping levels 45.3 s with SSP-RK3, 56.4 s with SSP-RK(4,3) (measured frequency 3.25e-2 s⁻¹; 27.4 s by the rule until 2026-11-21) |
| 0.5 m beside 150 m: the model's bounds | 213.4 s | the same (sloping levels 330 s with SSP-RK3) |
| 15 → 60 m: the model's bounds | 264.1 s | the same (sloping levels 447 s with SSP-RK3) |
| land beside 300 m: the model's bounds | 161.5 s | the same (sloping levels 617 s, the shore element's interfaces) |

So the step the cure needs is the same on the fixture cut from the Frøya bed,
and four times shorter on the cliff slice, where a level rises 142 m between
two nodes 500 m apart through `N = 0.049 s⁻¹`. The model takes 45 s there by
its own bound with SSP-RK3 and 56 s with SSP-RK(4,3), about a third of what
it took before. At those steps the hour's map of the slice (`probe_slice_spectrum`
with `DGRS_DT=0`, pseudo-energy coordinates, the totals deflated) has no
Ritz value above 1: growth of the norm 0.99819 and leading value 0.99488 at
30 vectors, 0.99971 and 0.99907 at 100, with SSP-RK3 at 46.9 s; 0.99818 /
0.99492 and 0.99969 / 0.99907 with SSP-RK(4,3) at 58.4 s (at 36 s: the table
above). Whether the bound sets the step of a real run depends on its
steepest stratified element against its fastest current: the full-mesh run
prints both, and the binding element's shallowest column
(`notes/geometry-mesh.md`).

**The cost per step** (minima of alternating runs, 2026-11-21, 4 cores):

| | before | after |
|---|---|---|
| `profile_3d nx=64 ny=16 order=2 levels=20` (1024 elements, release), 1 thread | 369.2 ms | 394.4 ms (+6.8 %): the momentum stages 63.1 → 73.4, the tracer stages 76.6 → 90.1, `compute_dt` 9.5 → 14.9 (the reference's fields, which the first stage then finds filled), the barotropic pass and the rest within the noise |
| the same, 4 threads | 135.7 ms | 147.7 ms (+8.8 %) |
| terrace fixture (22 elements, 20 levels, test profile), 1 thread | 20.3 ms | 22.5 ms (+10.5 %) |

A series an hour earlier on the same machine gave +9.7 % and +3.4 % for the
benchmark on one and four threads: the cost is 7 to 10 % of a step, and the
machine's noise is a few per cent.

Measuring an element's frequency costs about an eighth of that element's
step (terrace fixture, test profile, one thread: the bounds take 0.56 ms of a
25 ms step with no element measured, 2.2 %, and 3.3 to 4.0 ms with nearly
every one measured, 13 to 16 %). Only the elements within a factor 1.5 of
setting the step are measured.
