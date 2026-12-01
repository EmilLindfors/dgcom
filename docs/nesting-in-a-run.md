# Nesting a run in a dgcom run

A box of a few hundred metres (a farm's pens, a harbour, a river mouth)
needs the sea's state at its open faces. A parent ocean model's cell is
often larger than the box: NorKyst-800 gives the Kattholmen pen box one
level and one current, the same at every face (`[boundary.series]`). That
suits a box in open water. Beside an island it does not: the parent's
current enters through the faces just upstream of the island, where the
real sea has parted around it, and makes a jet along the island's shore
(`notes/farm.md`, "The ebb's jet is the box's").

`[boundary.run]` nests the box in another dgcom run instead, as ROMS nests
a child offline in a parent's history file: one farm-scale run that
resolves the islands drives any box inside it, each on a mesh, order,
projection, start time, σ-grid and bed of its own
(`dgcom::boundary::RunParent`).

The measurements below are from 2026-11-30 (`notes/farm.md`, F.5).

## The loop

1. **The parent run.** A case on a mesh that keeps the coast as it is
   around the box, and a bed from the box's own inputs:

   - `scripts/gmsh_coastline_mesh.py … keep=lon,lat keep_radius=1300
     keep_size=40`: within the radius, land down to `keep_min_land` wide
     and islands down to `keep_min_island` stay, where `min_land` and
     `min_island` drop them elsewhere (the Mausund box's default mesh has
     open water where Kattholmen island's tip is).
   - The same raster, datum and soundings as the box
     (`[bathymetry.raster]`), or the two beds differ at the faces by more
     than their smoothing does.
   - `[[output.region]]`: the elements around the box in a snapshot file
     of their own, every minute or two. The whole 3D state so often is
     gigabytes per model hour; the region is all the box reads.

   ```toml
   [output]
   interval_minutes = 60.0          # the whole state

   [[output.region]]                # → <run.name>_pen.dgsnap
   name = "pen"
   bbox = [8.6636, 63.8643, 8.6944, 63.8777]   # the box and 150 m around it
   interval_minutes = 2.0
   ```

   The steps land on the regions' frames; `output.interval_minutes` must
   be a whole multiple of every region's interval, and each of the finest
   region's. Start the parent early enough for what the box needs to have
   spun up (the Kattholmen parent: 12 h before the box).

2. **The box, nested in the parent's file.**

   ```toml
   [[boundary]]
   tag = "open"
   [boundary.run]
   file = "output/kattholmen_parent_3d/kattholmen_parent_3d_pen.dgsnap"
   band_km = 0.06                   # the band inside the faces
   band_minutes = 10.0
   start = "run"                    # from the parent's state, no ramp
   ```

   Both runs must be placed (`mesh.origin` or `mesh.geographic`), or
   neither (the same coordinates); both with `run.start`, or neither (the
   same model time). A 3D case nests every `[[boundary]]` in the run (its
   band takes one parent's columns). A path in a case is relative to its
   file.

3. **Check it.** `nest_check` puts the box beside its parent, frame by
   frame: the level's spread across the box, the largest speeds, and the
   differences at the nodes, as the nesting itself evaluates the parent:

   ```bash
   cargo run --release --example nest_check -- <box run> <parent .dgsnap> \
       strip=<west,south,east,north> away=<lon,lat,radius_m>
   ```

Shipped: `cases/froya/kattholmen_parent.toml` (2D) and
`kattholmen_parent_3d.toml`, and the box `kattholmen_pen_nested_3d.toml`.

## What the box takes

- **At the open faces:** the parent's η, ū and v̄ as the external state of
  the characteristic condition, at every face node.
- **Across the band** (`band_km`, weight 1 at the faces falling to 0, at
  rate `weight / band_minutes`): η, ū and v̄ relax to the parent's; in a
  3D box nested in a 3D parent also the shear, T and S, to the parent's
  columns. Under a 2D parent a 3D box's band relaxes its shear, T and S to
  its own start, as without a parent.
- **At the start** (`start = "run"`): the parent's state at the box's
  start time at every node; `start = "rest"` (the default) starts still
  water and ramps the parent's level and current up over `ramp_hours`
  (default 1).

**Where.** A node is mapped to the parent's mesh through longitude and
latitude, each run's own projection, and takes the parent's DG polynomial
there: the element holding the point and its basis' values, not the
nearest node. The velocity keeps its east and north components (two local
projections have x east everywhere: no rotation; a few 10⁻⁴ of scale
between projections about different latitudes is left alone).

**When.** Linear between the parent's frames, each frame's time mapped
through UTC to the box's clock.

**In the vertical.** The parent's profile is taken at the box's own layer
depths below the surface, `d_l = −σ_l (η − B)` over the box's bed: linear
between the parent's layer centres, which lie at `−σ_j (η_run − B_run)`.
The depth mean is the 2D module's; the band takes the shear and the
tracers.

A `[mesh.patch]` nested in its whole run (`mesh.patch.whole_run`,
`docs/patches.md`) is the same nesting on the parent's own mesh: the
patch's nodes are the parent's, so it reads them as they are, and at a
face the cut made the dropped neighbour's trace. Its results are bit for
bit what they were before the two were one type.

## Where the two runs do not overlap

| | what the box takes |
|---|---|
| a node outside the parent's mesh (the coastlines differ) | the nearest point of the parent's mesh; farther than `max_gap_km` (default 1) is an error |
| a parent element with a dry node (shallower than 5 cm in that frame) | that element's nearest wet node (its level, its current, its columns over its own depth), not its polynomial, which runs from the water's level to the bed's |
| a dry parent element | the level of the nearest nested node that has water, no current, no columns (the 3D band leaves the node alone) |
| water below the parent's bed, a box column deeper than the parent's | the parent's bottom layer, held |
| a box layer above the parent's top layer centre | the parent's top layer, held |
| beds that differ at the faces | the parent's velocity as it is; `transport_scaling = r` scales it by the depth ratio, by at most `r`, to carry the parent's transport |

The run's notes count each: nodes outside the mesh and the largest gap,
node-frames taken from a nearest wet node or dry, and the parent's depth
over the box's at the face nodes.

## How close a nested box is

The gate's fixture (`tests/nest_in_run_test.rs`): a 2.4 km channel with an
island that takes 43 % of its width, a current reversing every 15 minutes,
80 m quads; and a 700 m box in the island's lee on 35 m quads, about
another origin, started 20 minutes later. Its west side runs through the
island, so its open stretches there lie in the passages beside it.

| | nested in the run | one point's series at every face |
|---|---|---|
| speed in the north passage (the parent's 0.54 m/s) | 0.051 m/s off | 0.343 |
| speed in the south passage (0.47 m/s) | 0.034 m/s off | 0.313 |
| speed in the lee (0.11 m/s) | 0.004 m/s off | 0.065 |
| the level's spread across the box (the parent's 87 mm) | 75 mm | 34 mm |

What is left under the nesting is the parent's resolution of the island's
tips (80 m quads against the box's 35 m), not the nesting: the box's
polygon of the island is another than the parent's.

- **Start from the parent.** Over minutes 2 to 12 the box started from
  the parent's state is 0.039 m/s off in the passages; started from rest
  under a 6-minute ramp it is 0.258 m/s off, and reaches the nested run's
  0.05 after a quarter of an hour.
- **Frames.** Between frames the parent is linear in time. With frames
  every 2 minutes of the 30-minute current the box is as close as with
  every minute (0.051 against 0.048 m/s in the north passage); with the
  frames held instead of interpolated it is 0.164 m/s off. For a tide a
  frame every 10 minutes is enough: at Kattholmen's peak ebb the current
  at the box's faces is 1–3 mm/s (4-minute frames), 3–8 mm/s (10), 4–5
  cm/s (30) and 8–12 cm/s (60) off the run on 2-minute frames
  (`examples/snapshot_thin.rs` thins a parent's file). Inside the box two
  runs that differ by so little part by 0.03–0.04 m/s RMS within the hour
  (0.1 m/s at the pen): the eddies' own variability, which bounds how
  closely any two runs agree point by point.
- **A region's file is the whole run's** inside the region: the box
  nested in `<name>_<region>.dgsnap` ends on the same bits.
- **Columns.** 72 band columns of a 10-level box over a 30 m bed take a
  6-level, 20 m parent's profile at their layer depths to 1.3e-6 (the
  frames are `f32`).

## The Kattholmen pen box

The first real use (2026-11-30/12-01, `notes/farm.md`): the 1.2 km pen box
(4.5 m quads at the pen, 16 σ-levels) in the Mausund box's 3D run (40 m
quads within 1.3 km of the farm, 16 σ-levels of another stretching), both
on the laptop's GPU, the box from the parent's state at 06:00 UTC for
13.5 h. Against its parent, the box driven by NorKyst's cell beside it:

| | nested in the 3D run | the cell's series |
|---|---|---|
| flood: the current over the box, RMS apart | 0.045 m/s | 0.098 |
| ebb: the level's spread across the box (the parent's) | 8.6 cm (9.0) | 26.4 cm (6.8) |
| ebb: the south face's current, at most apart | 0.05 m/s | 0.49 |
| ebb: the largest speed in the box | 1.1–1.3 m/s | 1.8 |
| ebb: the current over the box, RMS apart | 0.28–0.30 m/s | 0.44 |

The level and the faces follow the parent, and so does the flood. On the
ebb the box still routes the water its own way inside: along the island's
shore, where its parent crosses the farm. The two meshes' coasts differ
by 50–70 m at the headland that decides it, each from a 50 m raster, and
the box resolves a rock's wake the parent does not. So:

- **Give the parent the box's coast.** A parent whose shore near the box
  comes from the same raster at the same coastal size leaves the nesting
  only what it can carry: the state at the faces. `nest_check` and the
  viewer (`dg-viz --replay <box> --mesh-of <parent>`, X) show where the
  two part.
- **Judge the faces and the level, then the far field.** Inside, two runs
  of an eddying flow that differ by millimetres per second at the faces
  part by centimetres per second within the hour.
- **Cost.** The nested box steps 1.3 % slower than the series-driven one
  (0.25 h on 12 threads, three alternating rounds). The parent: 121 s per
  model hour on an RTX 4060, 3.5 GB for its region over 26 h.

## On a GPU

`dgcom-gpu run … --set compute.device=cuda` runs a nested box: its open
faces and its 2D band are a parent's series per node, which the device
evaluates with the kernels of a parent model's nesting; a 3D box's band
columns are evaluated on the host and uploaded, as a patch's.

## Checks

- `tests/nest_in_run_test.rs`: the island fixture (nested against one
  point's series), the start from the parent, the region's file, the 3D
  columns on another σ-grid and a deeper bed, and the cases where the runs
  do not overlap (a shore in the parent, a box reaching beyond its mesh,
  another clock, a box that is not placed).
- Three mutants fail the island gate: positions not mapped through each
  run's projection (the north passage 0.338 m/s off), the parent's frames
  held (0.164), the parent's clock ignored (0.849).
- `tests/case_patch_test.rs` prints a hash of the nested patch's records;
  the same-mesh path kept them when the two paths became one.
