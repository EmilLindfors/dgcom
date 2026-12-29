# Gmsh meshes

The 2D solver takes meshes of first-order, straight-sided quadrilaterals.
`read_gmsh_mesh` loads them from Gmsh MSH 4.1 files (ASCII or binary; Gmsh's
default format) and from MSH 2.2 ASCII files. This page covers the Gmsh settings
that produce such meshes and how the physical groups become boundary conditions.

## Coordinates

Mesh in metres, in a projected system (UTM zone 32/33 N for the Norwegian coast;
see `io::UtmProjection`). The reader keeps x and y and ignores z.

## All-quadrilateral meshes

Recombination alone often leaves a few triangles, and the reader rejects those.
To get only quads, recombine and then subdivide:

```
Mesh.Algorithm = 8;               // Frontal-Delaunay for quads
Mesh.RecombinationAlgorithm = 3;  // Blossom full-quad
Mesh.RecombineAll = 1;
Mesh.SubdivisionAlgorithm = 1;    // split every element into quads: all-quad
Mesh.ElementOrder = 1;
```

Subdivision halves the element size, so set the size fields to twice the target
size.

Also set a minimum quality for recombination:

```
Mesh.RecombineMinimumQuality = 0.3;  // default 0.01
```

With the default, recombination accepts nearly degenerate quads, for example
two triangles along a straight stretch of coastline. After subdivision these
leave quads with a corner of up to 179°. There the bilinear map's Jacobian
nearly vanishes, and the time step collapses with it, whatever the element's
size. With 0.3, the poor pairs stay triangles and are subdivided into three
good quads each. The time step follows `CFL/(2N+1)·4/(λ_r + λ_s)` with
λ_r = c|∇r|, so check the largest corner angle of a new mesh as well as its
shortest edge.

The reader also rejects:
- degenerate or non-convex quads (their bilinear map has J ≤ 0);
- high-order elements;
- periodic and partitioned meshes.

Each error names the Gmsh element and node tags.

## Boundary groups

Put every boundary curve in a named physical curve, and put the water in a
physical surface. Once a model has any physical group, Gmsh saves only the
elements in physical groups, so without the surface the file has no quads.

| Group name (case-insensitive) | `BoundaryTag` |
|---|---|
| `coast`, `coastline`, `land`, `shore`, `shoreline`, `wall`, `walls`, `closed` | `Wall` |
| `open`, `ocean`, `sea`, `open_boundary` | `Open` |
| `tidal`, `tide`, `tides`, `tidal_forcing` | `TidalForcing` |
| `river`, `rivers` | `River` |
| any other name | `Custom(group number)` |

Groups without a name map by their number: 1 is a wall, 2 open, 3 tidal forcing,
4 river, 5 Dirichlet, 6 Neumann, and any other n is `Custom(n)`. A boundary edge
outside every group is a wall. A curve in two groups that map to different tags
is an error.

## Example: a fjord arm with a refined farm site

```
SetFactory("OpenCASCADE");
// Coastline polygon in UTM metres (e.g. from io::coastline), open to the sea
// along the western edge
Point(1) = {500000, 7050000, 0};  Point(2) = {512000, 7050000, 0};
Point(3) = {512000, 7056000, 0};  Point(4) = {500000, 7056000, 0};
Line(1) = {1, 2}; Line(2) = {2, 3}; Line(3) = {3, 4}; Line(4) = {4, 1};
Curve Loop(1) = {1, 2, 3, 4};
Plane Surface(1) = {1};

Physical Curve("coast") = {1, 2, 3};
Physical Curve("open") = {4};
Physical Surface("water") = {1};

// 40 m quads (80 m before subdivision) within 500 m of the farm, 800 m offshore
Point(10) = {506000, 7053000, 0};
Field[1] = Distance; Field[1].PointsList = {10};
Field[2] = Threshold; Field[2].InField = 1;
Field[2].SizeMin = 80; Field[2].SizeMax = 1600;
Field[2].DistMin = 500; Field[2].DistMax = 4000;
Background Field = 2;
Mesh.MeshSizeExtendFromBoundary = 0;

Mesh.Algorithm = 8;
Mesh.RecombinationAlgorithm = 3;
Mesh.RecombineAll = 1;
Mesh.RecombineMinimumQuality = 0.3;
Mesh.SubdivisionAlgorithm = 1;
```

Mesh and save it with `gmsh fjord.geo -2 -format msh41 -o fjord.msh`. Then load
it and dispatch the conditions by tag:

```rust
use dgcom::boundary::{CharacteristicOBC, MultiBoundaryCondition2D, Reflective2D};
use dgcom::mesh::read_gmsh_mesh;

let mesh = read_gmsh_mesh(std::path::Path::new("fjord.msh"))?;
let wall = Reflective2D::new();
let sea = CharacteristicOBC::new(tides); // e.g. BoundaryTides from a TidalAtlas
let bc = MultiBoundaryCondition2D::new(&wall).with_open(&sea);
```

The cages themselves do not need to be meshed. A cage is usually smaller than
an element, and `CageDrag2D` weights its drag onto the nodes it covers:

```rust
use dgcom::source::{CageDrag2D, NetBuild, NetCage};

// Two 50 m ring cages with 20 m nets and a 10 m cone, solidity 0.25 (clean
// netting), held down against the current by 60 kg/m in water
let net = NetBuild { depth: 20.0, cone: 10.0, solidity: 0.25, sinker: 60.0 };
let cages = [
    NetCage::circular([506000.0, 7053000.0], 25.0, net),
    NetCage::circular([506070.0, 7053000.0], 25.0, net),
];
let drag = CageDrag2D::new(&mesh, &ops, &cages);
let physics = builder.with_cage_drag(drag).build();
```

## Coastline-fitted meshes from an elevation model

`scripts/gmsh_coastline_mesh.py` meshes the water of a lon/lat box from an
elevation model with land heights and depths (Kartverket's topobathy model,
`scripts/kartverket_topobathy.sh`). A case runs on the result (`[mesh] gmsh`,
in place of `[mesh.geographic]`'s grid), with the bed L2-projected from the
same model (`[bathymetry.raster]`); `cases/froya/storm_2025-10-09.toml` does:

```bash
uv run scripts/gmsh_coastline_mesh.py [coast=200] [far=1500] [dist=6000] \
    [min_land=2·coast] [min_water=2·coast] [min_island=40000] [farm=lon,lat;…] \
    [farm_size=50] [farm_radius=1000] [rivers=<file>] [river_size=50] \
    [river_radius=1000] [river_min_water=2·river_size] [keep=lon,lat] \
    [keep_size=25] [keep_radius=1000] [out=data/froya_coast.msh]
cargo run --release --bin dgcom -- run cases/froya/storm_2025-10-09.toml
```

- **Coastline.** The 0 m contour of the model. Water not connected to the
  edge of the box becomes land.
- **Unresolvable features.** Land narrower than `min_land` is removed (an
  opening of the land); skerries and thin points stay in the bed as shoals,
  which the wet/dry scheme dries. Water narrower than `min_water` is filled
  (an opening of the water), which also joins islands that nearly touch.
  Both default to twice the coastal size. Coastline segments are that long
  before subdivision, and a narrower feature would be cut by them, or would
  force elements as small as itself.
- **Coastline segments.** They are resampled at twice `coast`, and the
  mesher cuts each in four: in two, then by subdivision. So the coast's own
  edges are `coast`/2 long, and the elements within 500 m of a 200 m coast
  126 m across (median). The script states the cut (`setTransfiniteCurve`)
  and stops if it did not happen: Gmsh 4 made it by itself, Gmsh 5 does not,
  which left 8,734 quads on Frøya's box instead of 12,500. Sides on the box
  are one straight line each, tagged `open`, and the coastline is `coast`.
- **Mesher.** The default is recombination (minimum quality
  `recombine_quality=0.3`) and subdivision, then `smooth=5` Laplace passes,
  with sizes from `coast` at the shore to `far` beyond `dist`, optionally
  `farm_size` within `farm_radius` of `farm` (several: `;` between them, or a
  soundings file for all its farms). A farm's mean current needs elements of
  about 100 m there (`notes/farm.md`, "What a mesh costs at a farm"). Gmsh's quasi-structured quads (`mesher=qs`) took
  over 20 minutes on the Frøya coastline.
- **River mouths.** `rivers=<file>` (a river file from
  `examples/norkyst_river_subset.rs`) refines to `river_size` within
  `river_radius` of every mouth inside the box. A river enters an element
  whose nodes are all under water (`source::river`), so on a 200 m coast
  its mouth moves to the nearest such element, hundreds of metres off.
  - **Size:** a Gmsh `Ball` field per mouth (no model point, since mouths
    often lie on land), growing beyond the radius as fast as the coast's
    size does.
  - **Estuaries:** near the mouths only water narrower than
    `river_min_water` is filled, so estuaries and fjord heads stay open.
  - **Coastline:** resampled at the local size, equally spaced in
    `∫ ds / size`.
- **The coast kept as it is around a point.** `keep=lon,lat` (several:
  `;` between them): within `keep_radius` of it, land down to
  `keep_min_land` wide stays (default `2·keep_size`), water down to
  `keep_min_water` stays open, islands of `keep_min_island` or more are
  kept (default `keep_min_land²`), and the size is `keep_size`, growing
  beyond the radius as from a river mouth. Land that reaches out of the
  radius is kept whole to twice the radius, so an island is not cut at the
  circle. For the parent of a nested box (`docs/nesting-in-a-run.md`): the
  islands that shape the flow at the box's faces must be in the parent's
  mesh. The Mausund box's default mesh has open water where the tip of
  Kattholmen's island is, 150–300 m wide and 100 m from the farm's frame;
  `keep=8.6790,63.8710 keep_radius=1300 keep_size=40 keep_min_land=50
  keep_min_water=50 keep_min_island=2000` keeps it and the islets around
  the farm (19 islands in the box against 9; 8,135 quads with
  `farm_size=20 farm_radius=220`).
- **Tide gauges.** A gauge stands at the shore, where `min_water` fills in
  the water around it and the resampled coast cuts the corner. `keep=` at the
  gauges meshes the water the elevation model has there; Chiloé's three at
  `keep_size=150 keep_radius=600` cost 1 % more elements. What is left is the
  model's own shore: a station's current is sampled where the bed is 3 m deep
  (`open_water_depth_m`), and `dgcom check` prints how far off that is.
- **Check.** Every quad must be convex and oriented like the rest (Laplace
  smoothing can fold elements). The script prints the shortest edges and
  the largest corner angle.

**Frøya** (8.0–9.2°E, 63.6–64.0°N, the defaults): 12,490 quads, 33 islands,
479 km of coastline, coastlines at least 278 m apart; the largest corner is
153°. At rest, max |dq/dt| is 1e-11. The quads of subdivided triangles are
smaller than the rest: 1 % under 51 m and the smallest 19 m across, at a
200 m coast. The smallest time step is 0.11 s (P2). With local time
stepping (`lts=8`, which uses 5 levels here), a coarse step of 3.5 s costs
≈ 115 ms at 24 threads: 2 min per simulated hour, against 3.7 min with
global steps.

**Frøya refined at its river mouths** (`rivers=data/froya_rivers.nc`, the
nine mouths inside the box at 50 m within 1 km; `data/froya_coast_rivers.msh`,
`cases/froya/rivers_coast_3d.toml`):
- **Size:** 25,383 quads, against 12,490 without. Nearly all the extra
  quads are in the nine discs. The opened estuaries add 5 km of coastline.
  The 1st percentile of the shortest edges is 17 m (51 m without), and the
  largest corner is still 153°.
- **Where the rivers enter,** the farthest a river moves to an element
  under water:
  - 1,376 m on the 500 m geographic grid (`rivers_3d.toml`);
  - 565 m on the unrefined coastline mesh;
  - 195 m here.
  The remaining 195 m is river 848, whose NorKyst mouth sits 250 m from the
  DEM's water. NorKyst places its mouths on an 800 m grid.
- **Cost:** 1,337 s per model hour in 3D (20 levels), against 456 s
  without the refinement: 2.9×. A smaller `river_radius` cuts most of it.

Before the minimum recombination quality (Gmsh's default 0.01, no
smoothing), the mesh had 12,206 quads and 110 corners over 160°. The worst
reached 178° in 50–110 m of water and set a time step of 0.0096 s. Local time
stepping then needed 8 levels and a 2.3 s coarse step at ≈ 140 ms: 3.6 min
per simulated hour, 1.84× the current mesh.

**Mausund sub-domain** (8.45–8.90°E, 63.78–63.95°N, 22 × 19 km around the
Mausund gauge): for quicker checks. The same coastal sizes give 2,929 quads
(2,799 in water, 9 islands), a quarter of Frøya, at ≈ 25 s per simulated
hour with `lts=8` on 24 threads (a 3-day gauge comparison in ≈ 30 min). A
sub-box needs its own boundary atlas, since the Frøya atlas only covers the
Frøya perimeter (≈ 10 min over OPeNDAP, netCDF build):

```bash
uv run scripts/gmsh_coastline_mesh.py bbox=8.45,63.78,8.90,63.95 out=data/mausund_coast.msh
cargo run --release --example norkyst_boundary_tides -- bbox=8.45,63.78,8.90,63.95 \
    start=2025-06-01 days=30 out=data/mausund_boundary_tides.txt
```

A case on it takes the mesh (`[mesh] gmsh`), its box's centre as the origin
(`[mesh] origin = { lon = 8.675, lat = 63.865 }`), the atlas
(`[boundary.atlas]`) and `local_time_stepping_levels = 8`.

Use the atlas's `transport_scaling = 3.0`: the sub-box's sides cross the skerries in 20–45 m of
water, where the bed is on average 0.6 of NorKyst's smoothed one, and
NorKyst's velocity unscaled pushes too little transport through them. At
Mausund (hours 24–72 from 2025-06-15) the centred RMSE against the gauge's
tidal prediction is 8.1 cm without scaling and 4.2 cm with it (M2 0.96× →
1.01× the gauge's), against 2.3 cm for the full Frøya coastline mesh. The
sub-domain is for relative comparisons (a bed or scheme change against a
baseline), not for the absolute skill.

The case's origin must be the mesh's, the centre of its box: both place the
local projection there.

A case can also cut such a sub-domain out of its own mesh, without
meshing it again: `[mesh.patch]` (`bbox`, or `element`/`center` and
`radius_km`) keeps the whole mesh's elements and bed there bit for bit,
and `--resume` with the whole run's restart starts it from that run's
state (`notes/case-files.md`, P8.14):

```bash
dgcom run cases/froya/rivers_3d.toml --set "mesh.patch.center={lat=63.869331,lon=8.665231}" \
    --set mesh.patch.radius_km=5 --set boundary.0.nesting.band_km=1 \
    --set boundary.0.nesting.atlas_coverage_m=25000
```

(The nesting's tide correction reads the case's atlas, whose points lie on
the whole box's perimeter, 19 km from this cut.) Nested in NorKyst a patch
follows NorKyst at its cut; `mesh.patch.whole_run` nests it in a whole
run's own snapshots instead, which it then replays (`docs/patches.md`).

## Test meshes

`scripts/gmsh_fixtures.py` builds the meshes in `tests/data/gmsh/` with the Gmsh
Python API (`uv run scripts/gmsh_fixtures.py`). It meshes a bay with a curved
coastline and an island and saves the result in the three supported formats,
plus a quad-dominant version that the reader must reject.

`scripts/gmsh_farm_mesh.py` builds `tests/data/gmsh/fjord_farm.msh`: the fjord
arm above, in local metres, with ≈ 20 m quads at the farm growing to ≈ 450 m
(`uv run scripts/gmsh_farm_mesh.py`). It is the benchmark for local time
stepping (`MultirateSSPRK3`, `examples/local_time_stepping_farm.rs`). With
`farm=40 out=tests/data/gmsh/fjord_farm_3d.msh` it builds the same fjord with
40 m quads at the farm (2016 elements against 3584), the mesh the viewer's 3D
fjord runs on (`dg-viz --scenario fjord3d`): the 3D model has no local time
stepping, so the farm's quads set its one step.
