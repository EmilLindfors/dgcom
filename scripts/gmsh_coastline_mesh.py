#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "gmsh>=4.11",
#     "netCDF4",
#     "numpy",
#     "scipy",
#     "rasterio",
#     "shapely>=2",
# ]
# ///
"""
Coastline-fitted all-quad mesh of a coastal domain from an elevation model
(Kartverket's topobathy model from scripts/kartverket_topobathy.sh), for a
case's `[mesh] gmsh`.

1. Land is where the model is above 0 m. Water not connected to the edge of
   the box (lakes, and sea pockets cut off at this resolution) becomes land.
   With `fine_land=<file>`, a finer model of the land (Kartverket's 1 m
   level from scripts/kartverket_topobathy.sh at cells of 40 m or less:
   lidar land over a flat 0) takes the place of the model's land inside its
   extent, as `[bathymetry.raster.fine_land]` does for the bed (the same
   file there, or the coast and the bed disagree).
2. Land features narrower than `min_land` (m) are removed (an opening of the
   land polygons: erode, then dilate): skerries and thin points the mesh
   cannot resolve. They stay in the bed as shoals, which the wet/dry scheme
   dries. Removing land never closes a sound; the opposite choice (closing
   the water) would block the through-flow that the Mausund comparison showed
   a coarse bed already chokes (TODO P3.1).
3. Islands smaller than `min_island` (m²) are dropped, coastlines are
   simplified and then resampled at twice the coastal size `coast`. The
   mesher cuts every segment in four (two, then subdivision), so the coast's
   own edges are `coast`/2 long and the elements on them ≈ 0.6 `coast`
   across (126 m within 500 m of a 200 m coast).
4. Gmsh meshes the water with a size field growing from `coast` (m) at the
   coastline to `far` (m) `dist` metres offshore, optionally refined to
   `farm_size` within `farm_radius` of `farm=lon,lat[;lon,lat…]` (or of every
   farm of a soundings file, `farm=data/froya_farm_soundings.csv`), further to
   `pen_size` within `pen_radius` of `pen=lon,lat` (one cage resolved inside
   the farm, growing as fast as from the coast), and to `river_size`
   within `river_radius` of the river mouths of `rivers=<file>` (a river
   file as `examples/norkyst_river_subset.rs` writes it, `river_lon`,
   `river_lat`; the mouths inside the box). A river enters an element whose
   nodes are all under water (`source::river`), so on a coarse coast its
   mouth moves to the nearest such element, a kilometre or more away; at
   `river_size` it moves less than an element. Near the mouths the water
   narrower than `river_min_water` (default 2·`river_size`) is kept, not
   `min_water` (estuaries and fjord heads stay open), and the coastline is
   resampled at the local size. The size grows away from a mouth as fast as
   from the coast (`(far − coast)/dist`). Around the points of
   `keep=lon,lat[;lon,lat…]` the coast is kept as it is: within
   `keep_radius` of one, land narrower than `keep_min_land` (default
   2·`keep_size`) stays, water narrower than `keep_min_water` (the same)
   stays open, islands of `keep_min_island` (default `keep_min_land²`) or
   more are kept, and the size is `keep_size`, growing as from a mouth.
   That is for the parent of a nested box (a farm's pen box nested in a
   farm-scale run, `docs/nesting-in-a-run.md`): the islands that shape the
   flow at the box's faces must be in the parent's mesh, where `min_land`
   and `min_island` would drop them. It is also for tide gauges, which stand at
   the shore: with the coast kept around a gauge the water the elevation
   model has there is meshed, and the station is sampled nearer to it. Recombination and
   subdivision give an all-quad mesh (sizes here are after subdivision).
   Recombination only pairs triangles into quads of quality at least
   `recombine_quality` (0.3); the other triangles become three quads each on
   subdivision. Gmsh's default (0.01) accepts nearly degenerate quads, and
   the corners of up to 179° they leave after subdivision (mostly quads with
   two coastline edges) collapse the bilinear Jacobian and set the time
   step: 0.0096 s at Frøya, against 0.11 s with 0.3 and `smooth=5` Laplace
   passes.
5. Boundary curves on the box are the physical group "open", the rest
   "coast"; the water is "water".
6. Every quad is checked: one folded over its neighbours stops the script.
   Gmsh's quad algorithm (`algorithm=8`, Frontal-Delaunay for quads, the
   default) folded a triangle 10 km from Kattholmen in the Mausund box with
   `fine_land=` (the coast's nodes all moved along the ring, whatever the
   smoothing, recombination or size); `algorithm=6` (Frontal-Delaunay)
   meshed the same geometry cleanly.

Coordinates are the example's local projection (`io::LocalProjection` centred
on the box), in metres.

Usage:
    uv run scripts/gmsh_coastline_mesh.py [dem=data/froya_topobathy.tif] \\
        [bbox=8.0,63.6,9.2,64.0] [coast=200] [far=1500] [dist=6000] \\
        [min_land=2·coast] [min_water=2·coast] [min_island=40000] [farm=lon,lat;…] [farm_size=50] \\
        [farm_radius=1000] [pen=lon,lat] [pen_size=4] [pen_radius=40] [rivers=data/froya_rivers.nc] [river_size=50] [river_radius=1000] \\
        [river_min_water=2·river_size] [keep=lon,lat] [keep_size=25] [keep_radius=1000] \\
        [keep_min_land=2·keep_size] [keep_min_water=2·keep_size] [keep_min_island=keep_min_land²] \
        [fine_land=data/kattholmen_topobathy_2m.tif] [algorithm=8] \\
        [recombine_quality=0.3] [smooth=5] [out=data/froya_coast.msh]
"""

import csv
import math
import sys

import gmsh
import numpy as np
import rasterio
import rasterio.features
import shapely
from scipy import ndimage
from shapely.geometry import LineString, Polygon, box, shape
from shapely.ops import unary_union


def farm_points(spec):
    """lon, lat of `farm=`: `lon,lat[;lon,lat…]`, or a soundings file, whose farms
    stand at the mean of their surveys' stations."""
    if not spec.endswith(".csv"):
        return [tuple(float(v) for v in p.split(",")) for p in spec.split(";")]
    stations = {}
    with open(spec, encoding="utf-8") as f:
        for row in csv.DictReader(line for line in f if not line.startswith("#")):
            if row["kind"] == "survey":
                stations.setdefault(row["site"], []).append((float(row["lon"]), float(row["lat"])))
    return [tuple(np.mean(p, 0)) for p in stations.values()]


def local_projection(lat0, lon0):
    """`io::LocalProjection` (WGS84 radii of curvature at the centre)."""
    a, e2 = 6378137.0, 6.69437999014e-3
    s = math.sin(math.radians(lat0))
    per_lat = a * (1 - e2) / (1 - e2 * s * s) ** 1.5 * math.pi / 180
    per_lon = a / math.sqrt(1 - e2 * s * s) * math.cos(math.radians(lat0)) * math.pi / 180
    return lambda lon, lat: ((lon - lon0) * per_lon, (lat - lat0) * per_lat)


def land_polygons(dem, bbox, project, fine_land=None):
    """Land of the elevation model inside `bbox` as polygons in metres, with
    unconnected water filled; with `fine_land`, a finer model of the land
    (`fine_land=`), its land in place of the model's inside its extent,
    except where it has no data (the model's land stays there, as the
    case's `[bathymetry.raster.fine_land]` keeps the raster's elevation)."""
    land = model_land(dem, bbox, project)
    if fine_land is None:
        return land
    with rasterio.open(fine_land) as src:
        b = src.bounds
    window = [max(bbox[0], b.left), max(bbox[1], b.bottom), min(bbox[2], b.right), min(bbox[3], b.top)]
    if window[0] >= window[2] or window[1] >= window[3]:
        sys.exit(f"fine_land={fine_land} ({b}) does not overlap the box {bbox}")
    (wx0, wy0), (wx1, wy1) = project(window[0], window[1]), project(window[2], window[3])
    gaps = no_data(fine_land, window, project)
    inside = box(wx0, wy0, wx1, wy1).difference(gaps)
    fine = model_land(fine_land, window, project)
    print(
        f"fine land {fine_land} over {window}: land {fine.intersection(inside).area / 1e6:.3f} km², "
        f"the model's {land.intersection(inside).area / 1e6:.3f} km² there; "
        f"no data (the model's kept) {gaps.area / 1e6:.3f} km²"
    )
    return land.difference(inside).union(fine.intersection(inside))


def model_land(dem, bbox, project):
    """Land of one elevation model inside `bbox` as polygons in metres, with
    unconnected water filled."""
    with rasterio.open(dem) as src:
        window = rasterio.windows.from_bounds(*bbox, transform=src.transform)
        z = src.read(1, window=window, boundless=True, fill_value=10.0)
        transform = src.window_transform(window)
    land = z > 0.0
    # Water not connected to the box edge is land
    labels, _ = ndimage.label(~land)
    edge = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    land |= ~np.isin(labels, edge[edge > 0])
    return mask_polygons(land, transform, project)


def no_data(dem, bbox, project):
    """The pixels of one elevation model inside `bbox` with no data (its
    no-data value, not finite, or outside the file) as polygons in metres."""
    with rasterio.open(dem) as src:
        window = rasterio.windows.from_bounds(*bbox, transform=src.transform)
        z = src.read(1, window=window, boundless=True, masked=True)
        transform = src.window_transform(window)
    missing = np.ma.getmaskarray(z) | ~np.isfinite(np.ma.getdata(z))
    return mask_polygons(missing, transform, project)


def mask_polygons(mask, transform, project):
    """The true pixels of `mask` (on the raster grid `transform`) as
    polygons in metres."""
    polygons = [
        shape(geom)
        for geom, value in rasterio.features.shapes(mask.astype(np.uint8), transform=transform)
        if value == 1
    ]
    to_xy = lambda coords: np.column_stack(project(coords[:, 0], coords[:, 1]))
    return unary_union([shapely.transform(p, to_xy) for p in polygons])


def resample(line, spacing):
    """Points along `line` about `spacing` apart, keeping both ends.
    `spacing` is a number, or a `Spacing` of the position: the points are
    then equally spaced in `∫ ds / spacing`."""
    if not isinstance(spacing, Spacing):
        n = max(1, round(line.length / spacing))
        return [line.interpolate(i / n, normalized=True).coords[0] for i in range(n + 1)]
    # The spacing along the line, sampled at a quarter of its finest
    m = max(2, int(np.ceil(line.length / (0.25 * spacing.finest))) + 1)
    s = np.linspace(0.0, line.length, m)
    h = spacing(shapely.get_coordinates(shapely.line_interpolate_point(line, s)))
    count = np.concatenate([[0.0], np.cumsum(0.5 * (1 / h[1:] + 1 / h[:-1]) * np.diff(s))])
    n = max(1, round(count[-1]))
    at = np.interp(np.linspace(0.0, count[-1], n + 1), count, s)
    points = [tuple(c) for c in shapely.get_coordinates(shapely.line_interpolate_point(line, at))]
    # The ends are the line's own, to the bit: the loops join on them
    points[0], points[-1] = line.coords[0], line.coords[-1]
    return points


class Spacing:
    """A coastline spacing varying with the position: `base` (m), or less
    near the points of `groups`, each `(centres, size)` with `size(r)` the
    spacing `r` metres from one of its centres; `finest` is the smallest."""

    def __init__(self, base, groups, finest):
        self.base, self.finest = base, finest
        self.groups = [(np.asarray(centres), size) for centres, size in groups]

    def __call__(self, xy):
        h = np.full(len(xy), float(self.base))
        for centres, size in self.groups:
            r = np.hypot(xy[:, None, 0] - centres[None, :, 0], xy[:, None, 1] - centres[None, :, 1])
            h = np.minimum(h, size(r.min(axis=1)))
        return h


def river_mouths(path, bbox, project):
    """The mouths (x, y) in metres of the river file's rivers inside `bbox`."""
    import netCDF4

    with netCDF4.Dataset(path) as d:
        lon, lat = d.variables["river_lon"][:], d.variables["river_lat"][:]
    inside = [
        (float(x), float(y))
        for x, y in zip(lon, lat)
        if bbox[0] <= x <= bbox[2] and bbox[1] <= y <= bbox[3]
    ]
    print(f"rivers: {len(inside)} of {len(lon)} mouths of {path} inside the box")
    return [project(x, y) for x, y in inside]


def main(opts):
    bbox = [float(v) for v in opts.get("bbox", "8.0,63.6,9.2,64.0").split(",")]
    coast, far = float(opts.get("coast", 200)), float(opts.get("far", 1500))
    dist = float(opts.get("dist", 6000))
    min_land = float(opts.get("min_land", 2 * coast))
    min_water = float(opts.get("min_water", 2 * coast))
    min_island = float(opts.get("min_island", 40_000))
    out = opts.get("out", "data/froya_coast.msh")
    lat0, lon0 = 0.5 * (bbox[1] + bbox[3]), 0.5 * (bbox[0] + bbox[2])
    project = local_projection(lat0, lon0)
    x0, y0 = project(bbox[0], bbox[1])
    x1, y1 = project(bbox[2], bbox[3])
    domain = box(x0, y0, x1, y1)

    mouths = river_mouths(opts["rivers"], bbox, project) if "rivers" in opts else []
    river_size = float(opts.get("river_size", 50))
    river_radius = float(opts.get("river_radius", 1000))
    river_min_water = float(opts.get("river_min_water", 2 * river_size))
    near_mouths = unary_union([shapely.Point(m).buffer(river_radius) for m in mouths])

    # keep=: the coast kept as it is around these points
    keeps = [
        project(*[float(v) for v in p.split(",")]) for p in opts["keep"].split(";")
    ] if "keep" in opts else []
    keep_size = float(opts.get("keep_size", 25))
    keep_radius = float(opts.get("keep_radius", 1000))
    keep_min_land = float(opts.get("keep_min_land", 2 * keep_size))
    keep_min_water = float(opts.get("keep_min_water", 2 * keep_size))
    keep_min_island = float(opts.get("keep_min_island", keep_min_land**2))
    near_keeps = unary_union([shapely.Point(k).buffer(keep_radius) for k in keeps])

    opened = lambda w, width: w.buffer(-0.5 * width, quad_segs=2).buffer(0.5 * width, quad_segs=2)
    raw_land = land_polygons(
        opts.get("dem", "data/froya_topobathy.tif"), bbox, project, opts.get("fine_land")
    )
    # Land narrower than min_land: removed (erode, then dilate the land);
    # near the kept points only land narrower than keep_min_land
    land = opened(raw_land, min_land)
    if keeps:
        # ... whole where it reaches out of the radius, to twice it: an
        # island cut at the circle would let the sea through its far end
        fine = opened(raw_land, keep_min_land)
        reaching = [g for g in getattr(fine, "geoms", [fine]) if g.intersects(near_keeps)]
        within = unary_union([shapely.Point(k).buffer(2 * keep_radius) for k in keeps])
        land = land.union(unary_union(reaching).intersection(within))
    # Water narrower than min_water: filled (erode, then dilate the water),
    # which also joins islands that (nearly) touch; near the river mouths
    # only water narrower than river_min_water, near the kept points than
    # keep_min_water
    water = domain.difference(land)
    sea = opened(water, min_water)
    if mouths:
        sea = sea.union(opened(water, river_min_water).intersection(near_mouths))
    if keeps:
        sea = sea.union(opened(water, keep_min_water).intersection(near_keeps))
    sea = sea.intersection(domain)
    sea = max(getattr(sea, "geoms", [sea]), key=lambda p: p.area)
    smallest = lambda h: keep_min_island if keeps and h.intersects(near_keeps) else min_island
    sea = Polygon(
        sea.exterior, [h for h in sea.interiors if Polygon(h).area >= smallest(Polygon(h))]
    )
    finest = min([coast] + ([river_size] if mouths else []) + ([keep_size] if keeps else []))
    sea = sea.simplify(0.1 * finest, preserve_topology=True)
    rings = [LineString(sea.exterior.coords)] + [LineString(h.coords) for h in sea.interiors]
    gap = min(
        (rings[i].distance(rings[j]) for i in range(len(rings)) for j in range(i + 1, len(rings))),
        default=math.inf,
    )
    print(
        f"sea {sea.area / 1e6:.0f} km² of {domain.area / 1e6:.0f}; {len(sea.interiors)} islands; "
        f"coastline {sea.length / 1e3:.0f} km; closest two coastlines {gap:.0f} m apart"
    )

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("coast")
    geo = gmsh.model.geo
    eps = 1e-6
    side = lambda p: (
        0 if abs(p[1] - y0) < eps else 1 if abs(p[0] - x1) < eps else 2 if abs(p[1] - y1) < eps
        else 3 if abs(p[0] - x0) < eps else None
    )
    point_tags = {}

    def point(p):
        key = (round(p[0], 6), round(p[1], 6))
        if key not in point_tags:
            point_tags[key] = geo.addPoint(p[0], p[1], 0.0)
        return point_tags[key]

    open_lines, coast_lines = [], []
    # Coastline segments of the element size before subdivision (one
    # element each; features narrower than it were removed above)
    mesher = opts.get("mesher", "subdivide")
    scale = 2.0 if mesher == "subdivide" else 1.0
    # A mouth's or a kept point's size grows as fast as the coast's away
    # from the coast
    reach = lambda size: (far - size) * dist / (far - coast)

    def ball(size, radius):
        """The size (before scaling) `r` metres from the centre of a ball
        of `size` within `radius` (Gmsh's Ball fields below)."""

        def at(r):
            grown = size + (far - size) * (r - radius) / reach(size)
            return np.where(r <= radius, size, np.minimum(far, grown))

        return at

    balls = [(mouths, river_size, river_radius)] if mouths else []
    balls += [(keeps, keep_size, keep_radius)] if keeps else []
    if balls:
        spacing = Spacing(
            scale * coast,
            [
                (centres, lambda r, at=ball(size, radius): scale * at(r))
                for centres, size, radius in balls
            ],
            scale * finest,
        )
    else:
        spacing = scale * coast

    def ring_loop(ring):
        """Curve loop of a ring. Edges along one side of the box are "open",
        one straight line per side (meshed by the size field); coastline runs
        are resampled at the size before subdivision. A run shorter than
        half the coastal size takes its neighbour's type."""
        coords = list(ring.coords)[:-1]
        n = len(coords)
        on_side = lambda a, b: side(a) is not None and side(a) == side(b)
        kind = ["open" if on_side(coords[i], coords[(i + 1) % n]) else "coast" for i in range(n)]
        # Runs of one kind, and of one box side for open ones
        key = lambda i: (kind[i], side(coords[i]) if kind[i] == "open" else None)
        start = next((i for i in range(n) if key(i) != key(i - 1)), 0)
        order = [(start + k) % n for k in range(n)]
        runs = []
        for i in order:
            if runs and key(i) == runs[-1][0]:
                runs[-1][1].append(coords[(i + 1) % n])
            else:
                runs.append([key(i), [coords[i], coords[(i + 1) % n]]])
        for k, run in enumerate(runs):
            if len(runs) > 1 and LineString(run[1]).length < 0.5 * coast:
                run[0] = runs[k - 1][0]
        lines = []
        for (run_kind, _), pts in runs:
            if run_kind == "open":
                lines.append(geo.addLine(point(pts[0]), point(pts[-1])))
                open_lines.append(lines[-1])
            else:
                pts = resample(LineString(pts), spacing)
                for a, b in zip(pts, pts[1:]):
                    lines.append(geo.addLine(point(a), point(b)))
                    coast_lines.append(lines[-1])
        return geo.addCurveLoop(lines)

    loops = [ring_loop(sea.exterior)] + [ring_loop(h) for h in sea.interiors]
    surface = geo.addPlaneSurface(loops)
    geo.synchronize()
    gmsh.model.addPhysicalGroup(1, open_lines, name="open")
    gmsh.model.addPhysicalGroup(1, coast_lines, name="coast")
    gmsh.model.addPhysicalGroup(2, [surface], name="water")

    # Meshers:
    # - subdivide (default): recombination + subdivision at twice the size.
    #   The quads of subdivided triangles are smaller than the rest (1 %
    #   under 38 m, the smallest 19 m across, at a 200 m coast); local time
    #   stepping keeps them from setting the cost (`lts=` in the example).
    #   Gmsh's full-quad recombination halves every curve the same way.
    # - qs: quasi-structured quads (Gmsh algorithm 11) at the final size;
    #   more than 20 min on the Frøya coastline
    subdivide = mesher == "subdivide"
    field = gmsh.model.mesh.field
    distance = field.add("Distance")
    field.setNumbers(distance, "CurvesList", coast_lines)
    field.setNumber(distance, "Sampling", 4)
    threshold = field.add("Threshold")
    field.setNumber(threshold, "InField", distance)
    field.setNumber(threshold, "SizeMin", scale * coast)
    field.setNumber(threshold, "SizeMax", scale * far)
    field.setNumber(threshold, "DistMin", 0.5 * coast)
    field.setNumber(threshold, "DistMax", dist)
    fields = [threshold]
    if "farm" in opts:
        farms = [geo.addPoint(*project(*p), 0.0) for p in farm_points(opts["farm"])]
        geo.synchronize()
        gmsh.model.mesh.embed(0, farms, 2, surface)
        farm_distance = field.add("Distance")
        field.setNumbers(farm_distance, "PointsList", farms)
        farm_threshold = field.add("Threshold")
        field.setNumber(farm_threshold, "InField", farm_distance)
        field.setNumber(farm_threshold, "SizeMin", scale * float(opts.get("farm_size", 50)))
        field.setNumber(farm_threshold, "SizeMax", scale * far)
        field.setNumber(farm_threshold, "DistMin", float(opts.get("farm_radius", 1000)))
        field.setNumber(farm_threshold, "DistMax", dist)
        fields.append(farm_threshold)
    if "pen" in opts:
        # One pen resolved inside the farm: pen_size within pen_radius,
        # growing as fast as from the coast
        px, py = project(*[float(v) for v in opts["pen"].split(",")])
        pen_size = float(opts.get("pen_size", 4))
        pen_radius = float(opts.get("pen_radius", 40))
        pen = geo.addPoint(px, py, 0.0)
        geo.synchronize()
        gmsh.model.mesh.embed(0, [pen], 2, surface)
        pen_distance = field.add("Distance")
        field.setNumbers(pen_distance, "PointsList", [pen])
        pen_threshold = field.add("Threshold")
        field.setNumber(pen_threshold, "InField", pen_distance)
        field.setNumber(pen_threshold, "SizeMin", scale * pen_size)
        field.setNumber(pen_threshold, "SizeMax", scale * far)
        field.setNumber(pen_threshold, "DistMin", pen_radius)
        field.setNumber(pen_threshold, "DistMax", pen_radius + dist * (far - pen_size) / (far - coast))
        fields.append(pen_threshold)
    for centres, size, radius in balls:
        for cx, cy in centres:
            # `ball`: the size within the radius, then growing
            ball_field = field.add("Ball")
            field.setNumber(ball_field, "XCenter", cx)
            field.setNumber(ball_field, "YCenter", cy)
            field.setNumber(ball_field, "Radius", radius)
            field.setNumber(ball_field, "Thickness", reach(size))
            field.setNumber(ball_field, "VIn", scale * size)
            field.setNumber(ball_field, "VOut", scale * far)
            fields.append(ball_field)
    minimum = field.add("Min")
    field.setNumbers(minimum, "FieldsList", fields)
    field.setAsBackgroundMesh(minimum)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)

    if mesher == "qs":
        gmsh.option.setNumber("Mesh.Algorithm", 11)
    else:
        gmsh.option.setNumber("Mesh.Algorithm", int(opts.get("algorithm", 8)))
        gmsh.option.setNumber("Mesh.RecombineAll", 1)
        gmsh.option.setNumber("Mesh.Smoothing", 5)
        # Blossom (1): subdivision turns any triangle left into quads
        gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 1)
        gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 1)
        # Pairs worse than this stay triangles (and become three good quads
        # on subdivision); see the module docs
        gmsh.option.setNumber(
            "Mesh.RecombineMinimumQuality", float(opts.get("recombine_quality", 0.3))
        )
        # Every coastline segment in two before subdivision, so in four after
        # it. Gmsh 4 did this to a curve of one element by itself (blossom
        # recombination wanted an odd number of points on it); Gmsh 5 leaves
        # it whole, and the coast's elements came out twice as long (8,734
        # quads at Frøya against 12,490)
        for line in coast_lines:
            gmsh.model.mesh.setTransfiniteCurve(line, 3)
    gmsh.option.setNumber("Mesh.ElementOrder", 1)
    gmsh.model.mesh.generate(2)
    smoothing = int(opts.get("smooth", 5 if subdivide else 0))
    if smoothing:
        # Evens out the short edges subdivided triangles leave next to the
        # coastline (1st percentile 38 → 51 m at Frøya, smallest time step
        # 0.091 → 0.112 s), but can fold elements: checked below
        gmsh.model.mesh.optimize("Laplace2D", niter=smoothing)

    gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
    gmsh.option.setNumber("Mesh.Binary", 1)
    gmsh.write(out)
    if subdivide:
        # The sizes above hold only if Gmsh cut the coast as it was told to
        cuts = {len(gmsh.model.mesh.getElements(1, line)[1][0]) for line in coast_lines}
        if cuts != {4}:
            sys.exit(f"coastline segments of {sorted(cuts)} element edges, not 4 (Gmsh {gmsh.__version__})")
    types, tags, _ = gmsh.model.mesh.getElements(2)
    node_tags, coords, _ = gmsh.model.mesh.getNodes()
    xyz = dict(zip(node_tags, coords.reshape(-1, 3)))
    _, _, quad_nodes = gmsh.model.mesh.getElements(2)
    quads = np.array([xyz[n][:2] for n in quad_nodes[0]]).reshape(-1, 4, 2)
    edges = np.linalg.norm(quads - np.roll(quads, 1, axis=1), axis=2).min(axis=1)
    # Every corner of every quad must turn the same way as the mesh's
    # majority: convex, and not folded over a neighbour
    a, b = np.roll(quads, -1, axis=1) - quads, np.roll(quads, 1, axis=1) - quads
    turn = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    sign = 1.0 if (turn > 0).all(axis=1).sum() >= (turn < 0).all(axis=1).sum() else -1.0
    bad = ~(sign * turn > 0).all(axis=1)
    if bad.any():
        centre = quads[np.argmax(bad)].mean(axis=0)
        sys.exit(f"{bad.sum()} non-convex quads, e.g. at ({centre[0]:.0f}, {centre[1]:.0f})")
    # A corner near 180° collapses the bilinear map's Jacobian there and sets
    # the time step, whatever the element's size
    cos = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
    angles = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
    print(
        f"{out}: {sum(len(t) for t in tags)} surface elements (types {list(types)}); shortest edge "
        f"min {edges.min():.0f} m, 1st percentile {np.percentile(edges, 1):.0f} m, median {np.median(edges):.0f} m; "
        f"largest corner {angles.max():.0f}°, {(angles > 160).sum()} corners over 160°"
    )
    gmsh.finalize()


if __name__ == "__main__":
    main(dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a))
