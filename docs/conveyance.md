# A bed that keeps the tide

What a coarse mesh should keep of a bed it cannot hold: the mathematics behind
`[bathymetry] keeps = "conveyance"` (`src/mesh/data/conveyance.rs`,
`src/mesh/data/tide_change.rs`) and `[bathymetry.slopes_3d] layers_only = true`
("Two beds"), what they do to the tide over real skerries, and where they stop.
The log of the work, with the dead ends, is in `notes/geometry-mesh.md` ("The
bed's conveyance", "Two beds"). Written 2026-12-25.

## The problem in one paragraph

An element of 500–750 m on a skerry coast covers shoals and channels far finer
than its nodes. dgcom gives the nodes the data's *volume*, the mean depth
(`Bathymetry2D::project`), and a 3D run's bed is then smoothed for its
σ-levels, again at constant volume (`smooth_element_slopes`, on by default for
every 3D run on a raster). The tide does not follow the volume. Over rough
ground the mean depth carries more than the ground does, and every step of the
smoothing adds to it: on three 18 × 15 km boxes of the Frøya skerries the 3D
bed carries 1.3–1.8 times what the raster does at 500 m and 1.4–1.9 times at
750 m, and a tide run over it has 1.5–2.7 times the resolved transport.

Two results answer it, both exact, both from outside oceanography. One says
what a rough patch carries, the other what *any* change of a bed does to the
tide over it. The second also says how little even the best bed within a slope
bound can do, and that points to the larger step: a tide need not run on the
σ-levels' bed at all.

## What to switch on

All of it is off by default. For a 3D run on a raster of a skerry coast, on the
CPU:

```toml
[bathymetry.slopes_3d]
layers_only = true          # the tide on the bed as projected, the layers on the bounded one
free_depth_m = 10.0         # the top of the case's pycnocline (the default, 19, was one's bottom)

[three_d]
shallow_lines = true
```

The tide's shoals keep their water down to the lowest of `[bathymetry]
water_levels_m`, the case's own tide by default. A case whose boundaries have
neither a tide nor an atlas, such as a box nested in a run, has to state them.

On elements of 750 m add `[bathymetry] keeps = "conveyance"`, for the projection.
On the GPU, which has one bed, `keeps = "conveyance"` is what there is, at the
price of some volume. None of this has run a day of the real coast with its own
stratification and weather yet ("What it does not hold").

## What a rough patch carries

**A tide over unresolved relief is a current through a sheet.** Over a patch
short beside the tide's wavelength (hundreds of kilometres) the surface stores
next to nothing, so the transport `U = h u` has no divergence, and the linear
balance `∂U/∂t = −g h ∇η` leaves

```text
∇·(h ∇η) = 0:
```

electricity in a sheet whose conductivity is the depth `h(x, y)`. What a coarse
bed has to keep is the sheet's *effective* conductivity `H`, the constant depth
that lets the same transport through under the same slope of the surface. That
is what "conveyance" means here. (River hydraulics uses the word for `K` in
`Q = K √S`, which is friction's.)

**The mean depth is its upper bound.** `H` lies between the harmonic mean of
`h` (ridges across the flow) and the arithmetic mean (channels along it). A bed
that keeps the volume sits at the top of that range everywhere, so it carries
too much wherever it is rough, never too little.

**In two dimensions there is an exact answer.** Turn a transport without
divergence by 90° and it is the gradient of a potential, which obeys the same
equation over the bed `1/h`. So a bed `c²/h` conveys as `c²/H` (Keller 1964;
Dykhne 1971), and a bed whose `ln h` is scattered evenly about `ln c`, alike in
every direction, conveys exactly as `c`: its *geometric* mean, however rough it
is. The coast is such a sheet: the tide's flow is two-dimensional, and that is
what makes the theorem hold. In a three-dimensional medium there is none.

**With land and lopsided depths: Bruggeman's mean.** `conveyance_depth` is the
root `H` of

```text
⟨(h − H)/(h + H)⟩ = 0,   that is   ⟨tanh(½ ln(h/H))⟩ = 0
```

over the area (Bruggeman 1935, in two dimensions). It has the exact properties
above, needs no parameter, and takes land as it is: a share φ of islands leaves
`1 − 2φ` of the depth, and where land has half the area or more the water does
not connect and `H = 0` (½ is the percolation threshold of a sheet that is its
own dual).

## What a change of the bed does to a tide

Let `U = −h ∇φ` be the tide over the bed `h`, and `U' = −h' ∇φ'` the same tide
over another bed `h'`: the same water to move (`∇·U = ∇·U'`), the same open
sea (`φ = φ'` there), nothing through the coast. Then

```text
∫ |U' − U|²/h' + h' |∇φ' − ∇φ|²  =  ∫ h |∇φ|² (h'/h + h/h' − 2).
```

On the left is the error of the changed bed: its transports' and its surface
slopes', which are its currents'. On the right is nothing but the *old* flow and
the ratio of the two depths. So one solution over the bed as it is gives the
error of every other bed, exactly, however large the change, and says which node
causes how much of it.

The proof is one line. `U + h' ∇φ`, which is `(h' − h) ∇φ`, is also
`(U − U') + h' ∇(φ − φ')`, and the two parts are orthogonal in the norm
`∫ |·|²/h'`, because `U − U'` has no divergence and `φ − φ'` is zero at the open
sea. This is the hypercircle of Prager & Synge (1947), from the theory of
elasticity. It holds on the mesh as it does on paper: the unit test solves both
flows on a distorted mesh for depths changed up to threefold, and the two sides
agree to 1 part in 10⁶ (`the_error_of_a_changed_bed_is_known_from_the_flow_before`).

**The least change.** A slope bound says that an element's depths lie within a
ratio `R` of each other, or no deeper than a free depth `F`. Of all beds within
it, which one changes the tide least? The identity turns that into a problem in
the depths alone,

```text
min Σ_i c_i (h'_i/h_i + h_i/h'_i − 2)   with   max h' ≤ max(F, R min h') in every element,
```

`c_i` being node i's share of the tide's power `h |∇φ|²`. In `ln h'` the cost is
a hyperbolic cosine and the ratio a difference: a *convex* problem (geometric
programming) with one best bed. The choice of `F` is not convex; it is settled
in a few rounds, none of which ends on a worse bed (the convex–concave
procedure). The tide is three flows, each counted by the shares of its own
power: down a slope of the open sea along x, along y, and the filling of the
basin.

What it does with a trench or a shoal follows from `c_i`. Where the tide runs
hard the depths stay and the nodes around them give way; where there is no flow
to speak of, the bound may do what it likes.

## What dgcom does with it

| | `keeps = "volume"` (default) | `keeps = "conveyance"` |
|---|---|---|
| The raster on the elements | `Bathymetry2D::project`, the L2 projection | the same, then `restore_conveyance` |
| `slopes_3d`, `smooth_rx0` | pairs exchange volume until they are within the bound (Sikirić et al. 2009, "PlusMinus") | the bed within the bound on which a tide changes least |

`restore_conveyance` corrects the projected bed `p` node by node over the
node's cell, the area its quadrature weight stands for:

```text
H_i = M[h]^(1−ρ) (p_i min(1, M[h]/M[p]))^ρ,   ρ = 1 − var(ln h − ln p)/var(ln h)
```

with `M` Bruggeman's mean and ρ the share of the log-depth's variance that the
element's polynomials hold. Relief the element resolves is left to it, so a
fjord's cross-section is not counted as roughness a second time; relief it does
not hold enters through `M`. The correction is exact for a bed in Q_N and keeps
the projection's order N + 1 (`restoring_the_conveyance_keeps_the_projections_order`),
its continuity and the data's range.

The least change (`least_change`) works an element at a time, in plain
arithmetic in a fixed order, so a restart finds its bed again to the bit on any
machine. It stops when the bed is within the bound and its cost within 1 % of a
lower bound that its own multipliers give. On the nested Frøya box (10 800
elements) an interior-point solver written separately finds a cost of 0.4755
where the crate's bed has 0.4756, and the two beds agree to 1 % at 99.7 % of the
nodes. It makes the start of a run on that box 10 s longer on one thread, 3 s of
which every run with a slope bound pays for the report below. Both grow with the
mesh as a run does, so they stay a small share of it.

Whatever the switch, a run's log says what the slope bound did to its bed and to
a tide over it. Today's bed of that box: "their volume ×1.00, geometric mean
depth ×1.45, a tide's flow 47 % off (rms, energy-weighted)".

## Two beds

The identity is also a verdict on the slope bound: the best bed within it still
takes this coast's tide at rest 40 % off. The known ways around the bound change
the vertical grid: levels that end on the slope, or that follow a smoothed
envelope and vanish into the real bed below it (Dukhovskoy et al. 2009; Shapiro
et al. 2013). There is a smaller step, because the two parts of the model need
their beds for different things. The σ-levels need one without cliffs, for the
pressure gradient along them. The tide needs the one that is there, and it has no
levels: a split model steps it by itself, as the depth-mean flow.
`[bathymetry.slopes_3d] layers_only = true` gives each its own. The depth-mean
flow keeps the bed `B` as it was before the bound, and only the layers lie on the
bounded bed `B′`.

The two share the level `η` and the transport `U`. With the depths `D = η − B`
and `D′ = η − B′` and their ratio `κ = D/D′`, three rules make them one model
(`src/time/mode_split.rs`, "Two beds"; `TwoBeds`):

- **One volume.** Neither bed moves, so `∂η/∂t + ∇·U = 0` is the continuity over
  both. The layers carry the depth-mean flow's transport as they do over one bed,
  and keep a uniform tracer uniform (to 6·10⁻¹³) and the others' inventories (to
  2·10⁻¹⁴), over a drying beach and on local time steps too.
- **One energy.** The depth-mean flow has the speed `U/D` and the kinetic energy
  `U²/2D`; the layers' depth mean is `ū = U/D′`, κ times that speed. What the
  layers hand over is a force `F` per area: the pressure of their stratification,
  the dispersion of their shear. The flow takes `κF`. That does the work
  `(U/D)·κF = ū·F`, which is what the layers gave. `F` itself would do `1/κ` times
  it, and the rest is energy from nowhere: over a rough pair of beds a pycnocline
  at rest then grows waves, where with κ it settles as over one bed
  (`a_pycnocline_at_rest_settles_over_two_beds`). It is the right force besides:
  of water denser by ρ′ all through, the layers feel `−g D′(ρ′/ρ₀)∇η`, and κ
  times it is what the flow's own depth of that water feels. Where a shore shuts
  a part of a column to the flow, that part is the flow's, on its own bed, and the
  layers' force is the adjoint of the same. The shear that crosses there is the
  layers', over their depths, in the transport and the force alike
  (`solver::rhs::baroclinic`).
- **One drag, on the flow's own speed.** Without shear the depth-mean flow has the
  2D model's friction, `C_d |U/D| U/D`. The layers' rate `r = C_d|u_b|` is taken
  at `r′ = min(1, κ⁻³) r` and the depth mean's part of it at `max(κ, κ⁻²) r′`.
  Together they take `r′(|u_b|² + (max(1, κ⁻³) − 1)|ū|²)` out of a column: never
  less than nothing, whatever its shear.

Without a stratification and without shear the depth-mean flow is then the 2D
model's on `B`, whatever `B′` is: to 6·10⁻¹⁴ over a seiche's period on beds up to
twice as deep as each other, where the layers' bed alone is up to 18 % of the
level and 72 % of the transport off
(`a_flow_over_its_own_bed_is_the_model_on_that_bed`).

**Their shores are the same** (`Bathymetry2D::share_shores`): a column dry for one
has to be dry for the other. Both take the layers' shores, with the cliffs raised
to land and the ponds filled. Everywhere else the flow's bed is at least
`Slopes3D::flow_depth` deep, which leaves two thin depths of water at the lowest
of `[bathymetry] water_levels_m`: 3.43 m in the runs below, with thin columns of
1 m and water down to −1.43 m. Two thin depths further down the flow's shoals are
dry beneath layers that are not, and the tide stops there, so a run whose water
went more than a thin column beyond its levels says so at its end.

**What each bed keeps.** What should a 3D bed keep, its volume or its conveyance?
With two beds each keeps what it is for. The layers' bed holds the water that is
heated, salted and flushed, so its bound keeps the volume. The flow's bed carries
the tide, so `keeps = "conveyance"` acts on the projection it comes from. That is
worth setting where the elements are coarse: in the skerries the projection
carries ×1.16 of the raster at 750 m and ×1.09 at 500 m, where it changed next to
nothing on the nested box (both below).

**What it costs.** The layers' speeds are κ times the flow's: too slow over a
shoal the bound has sunk, too fast over a trench it has filled. On the nested box
below they are within a quarter of the flow's over 69 % of its area (92 % of what
is deeper than 100 m), but over ground shallower than 20 m, a fifth of the area,
their median is 0.2 to 0.5 of it. A station's level and depth mean are the flow's
own. Everything else that reads the layers (snapshots, particles, a farm's report,
a current scored at its record's depth, whose log gives κ there) reads their
speeds. So does a finer box nested in the run, unless its
`transport_scaling` is set; a patch of the run's own mesh, in 3D or in 2D, takes
the transport. And the layers' water, tracers and baroclinic flow stay on the
bounded bed. A run takes 4 % longer: the flow's bed is the steeper one, and the
depth-mean pass needs a fifth more element steps on it.

## Measurements

### The theorem in the solver

`tests/conveyance_test.rs` lets a pulse of slope run through a periodic sea over
an egg carton of depths, `ln h = ln 20 + 1.5 sin sin`: mean depth 26.25 m,
geometric mean 20 m.

| Bed | mean depth | carries as |
|---|---|---|
| resolved | 26.25 m | 20.00 m |
| smoothed for σ-levels, volume kept | 26.25 m | 24.47 m |
| smoothed for σ-levels, conveyance kept | 21.64 m | 19.94 m |
| elements three shoals wide, volume kept | 26.25 m | 26.25 m |
| elements three shoals wide, conveyance kept | 20.00 m | 20.00 m |

### The real coast: half a day nested in NorKyst

The Frøya box of `cases/froya/nested.toml` (59 × 45 km, 500 m elements, 2D,
nested in NorKyst-800 from 15 June 2025), 15 h on each bed against the same run
on 250 m elements: hours 3 to 15, more than 4.5 km from the open boundary. "Off"
is the rms error on 1.5 km blocks. The skerries are the three boxes of the next
sections. All tides of this document are from the code just before the shores
changed on 2026-12-25 (`CHANGELOG.md`: a sheared current passes an element with a
dry node, a covered sill is a wall, films run off, and the tracers' limits), which
moves every run near land.

| Bed | transports off | currents off | speed | skerries: transports | currents | stream north-east of Mausund | strait south of Frøya |
|---|---|---|---|---|---|---|---|
| projected, volume | 12 % | 24 % | ×0.97 | 23 % | 28 % | ×0.98 | ×0.88 |
| projected, conveyance | 13 % | 23 % | ×0.98 | 23 % | 26 % | ×0.97 | ×0.89 |
| the pixel at each node (`sampling = "point"`) | 13 % | 24 % | ×0.94 | 23 % | 27 % | ×0.93 | ×0.87 |
| 3D bed, volume (today's) | 30 % | 54 % | ×1.00 | 55 % | 64 % | **×1.48** | ×0.95 |
| 3D bed, conveyance | **24 %** | **50 %** | ×1.07 | **44 %** | **58 %** | **×1.18** | ×1.02 |
| two beds: the depth-mean flow's | **13 %** | **26 %** | ×0.96 | **24 %** | **31 %** | **×0.99** | ×0.91 |

The same half day in the 3D model, six layers of uniform water, against the same
2D run on 250 m elements:

| 3D model | Bed | transports off | currents off | speed | skerries: transports | currents | stream north-east of Mausund | strait south of Frøya |
|---|---|---|---|---|---|---|---|---|
| as it is by default | 3D bed, volume (today's) | 29 % | 53 % | ×0.90 | 53 % | 63 % | **×1.45** | ×0.86 |
| | 3D bed, conveyance | **24 %** | **49 %** | ×0.95 | **43 %** | **57 %** | **×1.10** | ×0.93 |
| | two beds, volume | **15 %** | **37 %** | ×0.75 | **29 %** | **43 %** | **×0.94** | ×0.89 |
| with `shallow_lines` | 3D bed, volume | 29 % | 51 % | ×0.96 | 52 % | 60 % | **×1.44** | ×0.91 |
| | 3D bed, conveyance | **23 %** | **47 %** | ×1.02 | **42 %** | **55 %** | **×1.15** | ×0.98 |
| | two beds, volume | **13 %** | **32 %** | ×0.80 | **25 %** | **37 %** | **×0.99** | ×0.90 |
| | projected, no slope bound (control) | 13 % | 24 % | ×0.90 | 22 % | 27 % | ×0.94 | ×0.82 |

- **With the conveyance kept the 3D bed's transports are a fifth less off** and
  its currents 7–10 %, in both models. The stream over the skerry field, which
  today's bed makes nearly half as strong again, is left 10–18 % too strong.
- **Two beds halve the transports' error**, over the whole box and in the
  skerries, and bring the stream within 6 % of the finer run's. The shores that the
  beds share cost the tide less than a point (the 2D row: 13.0 % for 12.3).
- **With `[three_d] shallow_lines` too, the 3D tide is as close as the 2D model's**
  on the same bed: 13.4 % for 13.0 over the box, 25 for 24 in the skerries, the
  stream ×0.99 for ×0.99. (Without the switch one shallow node puts its whole element
  on the pass's first-order subcells.) That is within a point of the same model
  without a slope bound, 3 in the skerries, with today's bed under the layers,
  volume and all.
- **The layers' currents gain less**, 53 to 37 % off (51 to 32 with the lines), and
  their speeds are low (×0.75, ×0.80): they are over the layers' depth. Over the
  flow's own they are 33 % off and ×0.86 (27 % and ×0.94, where the 2D model has 26 %
  and ×0.96), in the skerries 39 % and ×0.84 (33 % and ×0.94).
- **On the bed as projected the switch changes next to nothing** at 500 m here.
- **On one bed the slope bound stays the largest error**, in both models. The best
  bed within it is twice as far off as a bed without it, and the 3D model on a bed
  without it is as close as the 2D model (the control; uniform water needs no
  bound). The identity says as much before any run: the least change within the
  bound takes this box's tide at rest 40 % off, the volume's exchanges 47 %.

**Under a pycnocline.** The same half day in the 3D model over an idealised June
pycnocline (12 °C and 31.5 at the surface, 11.5 °C and 32 at 10 m, 9.5 °C and
33.3 at 19 m, 8 °C and 34.2 at 30 m; ten layers, otherwise the defaults), against
the same 2D run. That run has no pycnocline, and the pycnocline alone changes
either bed's transports by a quarter, so it judges less here:

| 3D bed | transports off | currents off | speed | skerries: transports | currents | stream north-east of Mausund | strait south of Frøya |
|---|---|---|---|---|---|---|---|
| volume (today's) | 31 % | 50 % | ×0.81 | 50 % | 59 % | **×1.30** | ×0.83 |
| conveyance | 29 % | 48 % | ×0.86 | **44 %** | **54 %** | **×1.02** | ×0.87 |
| two beds, volume | **27 %** | **45 %** | ×0.68 | **39 %** | **49 %** | ×0.86 | ×0.81 |

T starts between 7.3 and 12 °C, and nothing heats or cools the water, so whatever
leaves that range is the scheme's error. The rows of hours 3–8 are the same runs
and six more: with the bound's free depth at the pycnocline's top, and with
`shallow_lines`:

| 3D bed | `free_depth_m` | hours | T (°C) | water out by > 0.1 °C | elements ever out by > 0.3 °C | transports off | currents off |
|---|---|---|---|---|---|---|---|
| volume | 19 (default) | 3–15 | 6.93–12.57 | 0.14 % | 47 of 9848 | 31 % | 50 % |
| conveyance | 19 | 3–15 | 6.70–12.94 | 0.16 % | **89** of 9781 | 29 % | 48 % |
| two beds | 19 | 3–15 | 6.94–12.54 | 0.12 % | **28** of 9848 | **27 %** | **45 %** |
| volume | 19 | 3–8 | 7.15–12.52 | 0.06 % | 16 | 30 % | 45 % |
| conveyance | 19 | 3–8 | 6.70–12.83 | 0.07 % | **48** | 28 % | 42 % |
| two beds | 19 | 3–8 | 6.94–12.52 | 0.06 % | 19 | **24 %** | **39 %** |
| volume | 10 | 3–8 | 7.00–12.34 | 0.05 % | 6 | 31 % | 48 % |
| conveyance | 10 | 3–8 | 6.69–12.37 | 0.05 % | 9 | 29 % | 50 % |
| two beds | 10 | 3–8 | 6.99–12.40 | 0.05 % | **5** | **24 %** | **40 %** |
| volume, `shallow_lines` | 19 | 3–8 | 7.13–12.74 | 0.07 % | **49** | 31 % | 45 % |
| two beds, `shallow_lines` | 19 | 3–8 | 6.85–12.61 | 0.07 % | **38** | **23 %** | **37 %** |
| two beds, `shallow_lines` | 10 | 3–8 | 6.69–12.39 | 0.06 % | **6** | **23 %** | **37 %** |

- **Two beds are the closest here too, and the tracers do not pay for it.** The
  transports gain four points over the box and eleven in the skerries, the
  currents five and ten (ten and fifteen over the flow's own depth), and T leaves
  its range in fewer elements than on today's bed over the 12 h (over the first
  five the two are alike). The stream comes out at ×0.86, but the pycnocline takes
  about a tenth off it over every bed (×1.45 to 1.30, ×1.10 to 1.02, ×0.94 to
  0.86), and the reference has none.
- **With the conveyance kept on one bed the skerries and the stream keep their
  gain.** Over the whole box it shrinks to two points.
- **T leaves its range in twice as many elements on that bed.** Most of them
  are no deeper than `free_depth_m`, where the bound lets an element be as steep
  as it likes: the new bed has 1033 such elements steeper than the bound where
  today's has 568, and 61 of its 89 are among them (9 of today's 47). The
  default, 19 m, is the pycnocline's bottom, found with water at rest. Here the
  water is stratified from 10 m down, and it moves.
- **`free_depth_m` at the pycnocline's top closes that gap and, on one bed, gives
  the currents' gain away.** With 10 m no such element leaves the range by even
  0.1 °C, on any of the beds. But the bound then reaches the shoals too: in the 2D
  model over hours 3–15 the currents on the bed that keeps the conveyance go from
  50 to 59 % off (today's from 54 to 57 %) and its transports from 24 to 26 % (30
  to 31 %).
- **With two beds the tide does not notice it:** transports 23.7 % off for 23.5,
  currents 39.5 for 39.4, and 5 elements leave the range for 19. So the free depth
  can be chosen for the stratification alone.
- **`shallow_lines` helps the currents here too, and wants that free depth.** Over
  two beds they are 37 % off for 39, and the level 7 mm for 12; the transports stay.
  But with the free depth at 19 m T leaves its range in two to three times as many
  elements as without the lines, on either bed. About half of them are shore
  elements that the free depth exempts from the bound, and more water crosses those
  with the lines. At 10 m it is 6 elements, and the tide is the same.
- One spot stays at either free depth: the bed layer of a trench at the nesting
  band's inner edge cools to 6.7 °C (four elements).
- At rest under the same pycnocline all three hold over 6 h: no current above
  0.6 mm/s (two beds 0.34, as today's), and T within 0.008 °C.

At rest, against the raster itself (`∇·(h ∇η) = 0` on its 50 m pixels, over the
whole box, west–east and south–north; "×" is the transport along the raster's):

| Bed | whole box | stream | strait | north west | Froan | Mausund |
|---|---|---|---|---|---|---|
| projected, volume | ×1.01, 10 % | ×1.02, 8 % | ×0.99, 5 % | ×1.01, 6 % | ×1.10, 22 % | ×1.01, 5 % |
| projected, conveyance | ×1.01, 9 % | ×1.00, 8 % | ×0.97, 6 % | ×1.00, 4 % | ×1.08, 19 % | ×0.99, 4 % |
| 3D bed, volume | ×1.04, 20 % | ×1.08, 27 % | ×0.99, 22 % | ×1.08, 28 % | ×1.21, 41 % | ×1.06, 39 % |
| 3D bed, conveyance | ×1.01, 14 % | ×0.94, 18 % | ×0.89, 21 % | ×0.92, 18 % | ×1.01, 25 % | ×0.88, 31 % |
| (3D bed, exchanges of ln h) | ×0.99, 15 % | ×0.87, 22 % | ×0.66, 36 % | ×0.85, 25 % | ×0.97, 31 % | ×0.76, 36 % |

The last row is what the least change replaced: the volume's exchanges done in
`ln h`, which keep the geometric mean depth. That is right for relief alike in
every direction, and it starves a strait, whose conveyance is not its geometric
mean.

### Boxes of skerries, at rest

The crate's own beds of three 18 × 15 km boxes of skerries there (the north
west, Froan, Mausund; Kartverket's topobathy, 50 m), made periodic, against the
raster they were made from. Three boxes, two directions.

| Bed | 500 m: carries | off | volume | 750 m: carries | off | volume |
|---|---|---|---|---|---|---|
| projected, volume | ×1.09 (1.07–1.14) | 8 % | ×1.00 | ×1.16 (1.11–1.24) | 14 % | ×1.00 |
| projected, conveyance | ×1.01 (1.00–1.02) | 3 % | ×0.98 | ×1.00 (0.97–1.03) | 5 % | ×0.96 |
| the pixel at each node | ×1.04 (1.00–1.06) | 5 % | ×1.00 | ×1.05 (1.03–1.07) | 9 % | ×1.00 |
| 3D bed, volume (today's) | ×1.47 (1.34–1.78) | 44 % | ×1.00 | ×1.66 (1.44–1.94) | 59 % | ×1.00 |
| 3D bed, conveyance | ×0.96 (0.87–1.05) | 28 % | ×0.71 | ×0.97 (0.87–1.08) | 33 % | ×0.65 |

The 3D bed is `[bathymetry.slopes_3d]` at its defaults (r_x0 ≤ 0.15 below 19 m)
with thin columns of 1 m. Exchanges of `ln h` do as well as the least change in
these boxes (×0.98 and ×0.97, 27 and 34 % off); it is the strait and the
trenches of the whole coast that tell the two apart.

Single pixels do nearly as well as the rule on the projected bed, and keep the
volume with it: they have the data's own distribution of depths, so every mean
of it is right but for their noise. It is averaging the depth that loses the
conveyance, not the mesh's size.

### A tide over the boxes

An M2 slope drives the same boxes, periodic west–east between walls, 15.5 h;
the last 12.42 h are scored against the 2D model on 188 m elements. Means over
the three boxes; "transport" is the whole channel's.

| Elements, model | Bed | transport | transports on 1.5 km off | currents on 1.5 km off | speed |
|---|---|---|---|---|---|
| 500 m, 2D | projected, volume | ×1.01, 1.02, 0.96 | 19 % | 23 % | ×0.97 |
| | projected, conveyance | ×0.90, 0.94, 0.91 | 18 % | 19 % | ×0.94 |
| | the pixel at each node | ×0.85, 0.94, 0.90 | 19 % | 19 % | ×0.89 |
| | 3D bed, volume | ×1.60, 1.51, 1.58 | 77 % | 70 % | ×1.18 |
| | 3D bed, conveyance | ×0.95, 1.01, 1.11 | 41 % | 53 % | ×1.04 |
| 750 m, 2D | projected, volume | ×1.14, 1.07, 0.99 | 27 % | 35 % | ×1.04 |
| | projected, conveyance | ×0.93, 0.96, 0.93 | 25 % | 31 % | ×1.00 |
| | the pixel at each node | ×0.86, 0.87, 0.81 | 28 % | 29 % | ×0.87 |
| | 3D bed, volume | ×2.68, 1.83, 1.71 | 121 % | 103 % | ×1.34 |
| | 3D bed, conveyance | ×0.96, 1.07, 1.12 | 49 % | 64 % | ×1.07 |
| 750 m, 3D (today's default) | 3D bed, volume | ×1.88, 1.66, 1.19 | 100 % | 89 % | ×0.99 |
| | 3D bed, conveyance | ×0.63, 0.94, 0.92 | 52 % | 61 % | ×0.81 |
| 750 m, 3D, `shallow_lines` | 3D bed, volume | ×2.63, 1.87, 1.62 | 121 % | 103 % | ×1.32 |
| | 3D bed, conveyance | ×0.95, 1.10, 1.08 | 48 % | 67 % | ×1.07 |
| | projected, volume | ×1.08, 1.04, 0.91 | 30 % | 40 % | ×0.98 |
| | projected, conveyance | ×0.90, 0.95, 0.85 | 30 % | 37 % | ×0.97 |

- **On the 3D bed the transports' error halves**, and the currents' falls by a
  quarter to two fifths. These boxes are the coast's hardest ground, and their
  tide has no other way than through them, so the gain is larger than on the
  whole coast above.
- **On the bed as projected the gain is small.** The currents' error falls from
  23 to 19 % at 500 m and from 35 to 31 % at 750 m; the transports' hardly
  moves. The reference is no finer judge than that: against 125 m elements at
  Froan it is itself 12 % off, and there the two beds' transports come out alike
  (20 and 19 % at 500 m, 26 and 28 % at 750 m). The 3D beds' do not (68 and
  46 %, 89 and 53 %).
- **At 750 m today's 3D model hides half of it.** Without `shallow_lines` it
  loses transport over shoals (`notes/geometry-mesh.md`, "Tidal transport across
  a shoal"), and the bed's excess covers part of that loss, so the mean speed
  comes out right for two wrong reasons. With the conveyance kept and that loss
  still there, currents in these boxes are up to 35 % too weak: turn the two on
  together on such elements. On the whole coast at 500 m (above) the new bed is
  the better one with the lines and without them.

### A parent's bed

NorKyst-800's bed on the same three boxes, at rest, carries ×2.35, 1.86 and
1.27 of what the raster at mean sea level does west–east and ×2.65, 1.71 and
1.97 south–north. A twentieth of its water there is shallower than 19–30 m,
where a twentieth of the raster's is shallower than 3 m; the medians are 48–53
against 26–38 m. The chart's raster leans shallow (P1.6), so part of this is the
raster's, but in the skerries NorKyst's transport is not a target: a run that
carries less than it there may be the better one (P3.1's "0.56–0.61 of NorKyst
where NorKyst is under 50 m deep").

## What it does not hold

- **The slope bound's own error.** It closes the channels between the skerries,
  and no choice within it opens them. Two beds take the tide off it, not the
  layers.
- **The volume.** With the conveyance kept, the 3D bed holds 4 % less water over
  the nested box and 17 % less in its skerries (29–35 % less in the periodic
  boxes, 2–4 % less as projected). The time to flush them, and a tracer's
  dilution, are short by as much.
- **Friction, inertia and rotation.** Both results are for the linear balance at
  rest. The measured runs have all three, at 0.1–0.2 m/s on average. In a strait
  at 1 m/s friction and inertia are the larger terms, and neither result has
  anything to say about them. Rotation adds a Hall-like part that a depth cannot
  hold: between walls and in open water the same rough bed answers as a depth
  below and one above `H`, whose geometric mean is `H`.
- **Direction.** A channel or a ridge that a cell cuts lengthwise conveys more
  along than across; one depth cannot say so. This concerns `restore_conveyance`
  only: the least change knows which way the tide runs.
- **The tracers' range over shoals.** In a tide over stratified water T leaves its
  range in twice as many elements as on today's bed if one bed keeps the
  conveyance, unless `free_depth_m` is at the pycnocline's top, which costs the
  currents their gain (above). Two beds have neither problem; with `shallow_lines`
  they need that free depth too.
- **The layers' speeds over two beds**, over shoals above all ("What it costs").
- **Not run:** a 3D day on the real coast with NorKyst's own stratification,
  weather and rivers, nor anything against measured currents. The GPU has one bed
  only and refuses two.

## What is new here and what is not

Known: the theorems (composite conductors; the geometric mean is textbook in
groundwater, Matheron 1967, Renard & de Marsily 1997); homogenised equations for
long waves over rough beds (Goldsmith & Esler 2021 and the work they cite);
subgrid depths for flooding, storage and friction (Kennedy et al. 2019), and
porous barriers (Adcroft 2013); a coarse cell's resistance to steady flow through
reefs computed numerically cell by cell (Bode, Mason & Middleton 1997), the
nearest precedent of the first result. The hypercircle is an error estimate for
finite elements (Ladevèze & Leguillon 1983) and, between two conductivities, a
misfit in impedance tomography (Kohn & Vogelius 1987). Slope bounds have been met
by optimisation before: Sikirić et al. (2009) move the bed least, `Σ |δh|`, by
linear programming. ROMS tools smooth the logarithm of the depth, for the slope
factor's sake. Adjoint models have estimated a bed from observations of the sea
(Losch & Wunsch 2003; Zaron 2016).

For two beds: the split into a depth-mean flow and layers, and the care their
exchange takes, are ROMS's (Shchepetkin & McWilliams 2005). That a tide is best
served by the shelf's real bed and the layers of a steep slope by gentler levels
is known too (Wise et al. 2022), and so are levels on an envelope of the bed
(above). Subgrid models give coarse cells the volumes and face areas of a fine
bed, on z-layers in three dimensions (Casulli & Stelling 2011). The nearest we saw
is a plan for MPAS-Ocean to run its barotropic flow on a finer mesh than its layers
(an E3SM project page, known to us from a search engine's summary only).

Not found, in searches of arXiv, Crossref and the web on 2026-12-24 and 25: the
duality, the geometric mean or Bruggeman's mean as the rule by which a coastal
model's bed is put on its mesh; the hypercircle, or the functional it gives,
applied to a sea's bed; a slope bound met by the bed that changes a tide least,
or posed as a convex problem in `ln h`; a σ-level model whose layers lie on the
bounded bed while its depth-mean flow, on the same mesh, keeps the bed without the
bound, or the factors their exchange and drag then need. A null search is not
proof.

## References

- Adcroft (2013), Ocean Modelling 67, 13–27.
- Bode, Mason & Middleton (1997), Prog. Oceanogr. 40, 285–324,
  doi:10.1016/S0079-6611(98)00006-8.
- Boyd, Kim, Vandenberghe & Hassibi (2007), Optim. Eng. 8, 67–127,
  doi:10.1007/s11081-007-9001-7 (geometric programming).
- Boyd, Parikh, Chu, Peleato & Eckstein (2011), Found. Trends Mach. Learn. 3,
  1–122, doi:10.1561/2200000016 (the alternating direction method).
- Bruggeman (1935), Annalen der Physik 416, 636–664.
- Casulli & Stelling (2011), Int. J. Numer. Meth. Fluids 67, 441–449,
  doi:10.1002/fld.2361.
- Dukhovskoy, Morey, Martin, O'Brien & Cooper (2009), Ocean Modelling 28, 250–265,
  doi:10.1016/j.ocemod.2009.02.009.
- Dykhne (1971), Sov. Phys. JETP 32, 63–65.
- Goldsmith & Esler (2021), J. Fluid Mech. 923, A24, doi:10.1017/jfm.2021.573.
- Keller (1964), J. Math. Phys. 5, 548–549, doi:10.1063/1.1704146.
- Kennedy, Wirasaet, Begmohammadi et al. (2019), Ocean Modelling 144, 101491.
- Kohn & Vogelius (1987), Commun. Pure Appl. Math. 40, 745–777,
  doi:10.1002/cpa.3160400605.
- Ladevèze & Leguillon (1983), SIAM J. Numer. Anal. 20, 485–509,
  doi:10.1137/0720033.
- Losch & Wunsch (2003), J. Atmos. Oceanic Technol. 20, 1685–1696.
- Matheron (1967), *Éléments pour une théorie des milieux poreux*, Masson.
- Mendelson (1975), J. Appl. Phys. 46, 4740–4741, doi:10.1063/1.321549 (the
  duality for any two-dimensional medium).
- Prager & Synge (1947), Quart. Appl. Math. 5, 241–269, doi:10.1090/qam/25902.
- Renard & de Marsily (1997), Adv. Water Resour. 20, 253–278,
  doi:10.1016/S0309-1708(96)00050-4.
- Shapiro, Luneva, Pickering & Storkey (2013), Ocean Sci. 9, 377–390,
  doi:10.5194/os-9-377-2013.
- Shchepetkin & McWilliams (2005), Ocean Modelling 9, 347–404,
  doi:10.1016/j.ocemod.2004.08.002.
- Sikirić, Janeković & Kuzmić (2009), Ocean Modelling 29, 128–136,
  doi:10.1016/j.ocemod.2009.03.009.
- Wise, Harle, Bruciaferri, O'Dea & Polton (2022), Ocean Modelling 170, 101935,
  doi:10.1016/j.ocemod.2021.101935.
- Yuille & Rangarajan (2003), Neural Comput. 15, 915–936,
  doi:10.1162/08997660360581958 (the convex–concave procedure).
- Zaron (2016), Ocean Modelling 102, 55–63, doi:10.1016/j.ocemod.2016.04.008.
