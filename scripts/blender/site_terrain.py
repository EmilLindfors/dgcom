#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "rasterio", "scipy"]
# ///
"""A farm site and its surroundings in local metres, for the Blender model
(`scripts/blender/salmon_farm.py`).

usage: uv run scripts/blender/site_terrain.py SITE OUT_DIR fine.tif coarse.tif
           [soundings=FILE.csv] [near_radius=1300] [near_res=4]
           [far_radius=7000] [far_res=25]

SITE is a Fiskeridirektoratet site file (`scripts/fiskeridir_site.sh`, read
by `dgcom::io::farm_site`); fine.tif the 1 m level of Kartverket's topobathy
service (`scripts/kartverket_topobathy.sh … 2`: lidar land over a flat 0 sea);
coarse.tif the 50 m topobathy model that gives the sea's depths (the case's
raster, e.g. `data/froya_topobathy.tif`); soundings the MOM-B stations
(`data/<site>_soundings.csv`, depths as sounded) that correct it near the farm.

Coordinates are `io::LocalProjection`'s about the frame's centre (x east,
y north, metres; WGS84 radii at the centre's latitude), z up from mean sea
level. Writes:

- `site.json`: the frame's corners, its cells (`FarmSite::frame_cells`: as
  the anchor lines show them, else about 90 m), the grid's nodes, the cage centres (`FarmSite::cage_centres`), the
  mooring lines (from the frame or raft to the anchor, with the bed's height
  at the anchor), the feed raft (the first point of the `raft` line, as the
  viewer draws it) and the bed under each node and cage.
- `terrain.npz`: `near` (lidar land and the corrected bed, `near_res` m within
  `near_radius` of the centre) and `far` (the coarse raster alone, `far_res` m
  within `far_radius`, NaN where `near` covers it), each `z[row, col]` with
  `x0, y0, res` (row 0 is the south edge).

The bed is a picture, not the model's: under the lidar's sea it is the coarse
raster plus the soundings' residual (Gaussian weights over 150 m, fading to
the raw raster a few hundred metres from the stations), held below the water
and no steeper than 1.2 from the lidar's shore. The model's own bed is
`[bathymetry.raster]` with its `soundings` and `fine_land`
(`BedRaster::with_fine_land`); the datum (chart datum 1.4 m below mean sea
level at Mausund) is not taken off the soundings here.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import rasterio
from scipy import ndimage

CELL_SPACING = 90.0  # `CageGrid::RING_160M.spacing`


def per_degree(lat0):
    """`io::LocalProjection`'s metres per degree (WGS84 radii at `lat0`)."""
    a, e2 = 6378137.0, 6.69437999014e-3
    s = math.sin(math.radians(lat0))
    per_lat = a * (1 - e2) / (1 - e2 * s * s) ** 1.5 * math.pi / 180
    per_lon = a / math.sqrt(1 - e2 * s * s) * math.cos(math.radians(lat0)) * math.pi / 180
    return per_lon, per_lat


def read_site(path):
    site = {"boundary": [], "moorings": [], "cages": []}
    for line in Path(path).read_text().splitlines():
        words = line.split("#", 1)[0].split()
        if not words:
            continue
        key, rest = words[0], words[1:]
        if key == "site":
            site["number"], site["name"] = rest[0], " ".join(rest[1:])
        elif key == "position":
            site["position"] = [float(rest[0]), float(rest[1])]
        elif key == "capacity":
            site["capacity"] = " ".join(rest)
        elif key == "boundary":
            site["boundary"].append([float(rest[0]), float(rest[1])])
        elif key == "mooring":
            # after the kind, key=value: depth (of the bottom end, m), end
            # (anchor or bolt), id, system (`io::farm_site`)
            extra = dict(w.split("=", 1) for w in rest[5:])
            if "depth" in extra:
                extra["depth"] = float(extra["depth"])
            site["moorings"].append(
                {
                    "from": [float(rest[0]), float(rest[1])],
                    "to": [float(rest[2]), float(rest[3])],
                    "kind": rest[4] if len(rest) > 4 else "farm",
                    **extra,
                }
            )
        elif key == "cage":
            site["cages"].append([float(rest[0]), float(rest[1])])
    return site


def frame_cells(corners, tops, spacing):
    """`FarmSite::frame_cells`: the cell counts along the first and second side
    of the frame the farm's anchor lines leave at `tops`."""
    p0, p1, p2, p3 = (np.asarray(c, float) for c in corners)
    axes = np.stack([(p1 + p2 - p0 - p3) / 2, (p2 + p3 - p0 - p1) / 2])
    shares = np.zeros((0, 2))
    if len(tops):
        shares = 0.5 + (np.asarray(tops, float) - (p0 + p1 + p2 + p3) / 4) @ np.linalg.inv(axes)
        shares = shares[((shares >= -0.1) & (shares < 1.1)).all(axis=1)]

    def cells(length, along):
        about = max(int(round(length / spacing)), 1)
        inner = along[(along >= 0.05) & (along < 0.95)]
        if not len(inner):
            return about
        fits = [
            n
            for n in range(1, int(np.ceil(length / (0.6 * spacing))) + 1)
            if 0.6 <= length / n / spacing <= 1.6
            and np.abs(inner * n - np.round(inner * n)).max() <= 0.15
        ]
        return min(fits, key=lambda n: abs(np.log(length / n / spacing)), default=about)

    return tuple(cells(float(np.hypot(*axes[d])), shares[:, d]) for d in (0, 1))


def frame_point(corners, s, t):
    """`FrameCells::point`: bilinear in the corners."""
    p0, p1, p2, p3 = (np.asarray(c) for c in corners)
    return (1 - s) * (1 - t) * p0 + s * (1 - t) * p1 + s * t * p2 + (1 - s) * t * p3


class Raster:
    def __init__(self, path):
        with rasterio.open(path) as src:
            self.z = src.read(1).astype(float)
            self.inv = ~src.transform
            self.transform = src.transform
            nodata = src.nodata
        if nodata is not None:
            self.z[self.z == nodata] = np.nan

    def bilinear(self, lon, lat):
        col, row = self.inv * (np.asarray(lon), np.asarray(lat))
        col, row = col - 0.5, row - 0.5
        ny, nx = self.z.shape
        c0 = np.clip(np.floor(col).astype(int), 0, nx - 2)
        r0 = np.clip(np.floor(row).astype(int), 0, ny - 2)
        fc = np.clip(col - c0, 0, 1)
        fr = np.clip(row - r0, 0, 1)
        z = self.z
        return (
            z[r0, c0] * (1 - fc) * (1 - fr)
            + z[r0, c0 + 1] * fc * (1 - fr)
            + z[r0 + 1, c0] * (1 - fc) * fr
            + z[r0 + 1, c0 + 1] * fc * fr
        )

    def bounds(self):
        ny, nx = self.z.shape
        lon0, lat1 = self.transform * (0, 0)
        lon1, lat0 = self.transform * (nx, ny)
        return min(lon0, lon1), min(lat0, lat1), max(lon0, lon1), max(lat0, lat1)


def residual_field(soundings, coarse, to_xy, length=150.0, background=0.3):
    """The soundings' residual against the coarse raster, as a function of
    local x, y: Gaussian weights over `length` m, against a background weight
    of zero residual so it fades away from the stations."""
    if not soundings:
        return lambda x, y: np.zeros_like(np.asarray(x, float))
    lon = np.array([s[0] for s in soundings])
    lat = np.array([s[1] for s in soundings])
    depth = np.array([s[2] for s in soundings])
    res = -depth - coarse.bilinear(lon, lat)
    sx, sy = to_xy(lon, lat)

    def field(x, y):
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        num = np.zeros_like(x)
        den = np.full_like(x, background)
        for xi, yi, ri in zip(sx, sy, res):
            w = np.exp(-((x - xi) ** 2 + (y - yi) ** 2) / length**2)
            num += w * ri
            den += w
        return num / den

    return field, res


def read_soundings(path, site_number=None):
    rows = []
    for line in Path(path).read_text().splitlines():
        if line.startswith("#") or line.startswith("site,") or not line.strip():
            continue
        w = line.split(",")
        rows.append((float(w[3]), float(w[4]), float(w[5])))
    return rows


def main(argv):
    args = [a for a in argv if "=" not in a]
    opts = dict(a.split("=", 1) for a in argv if "=" in a)
    if len(args) != 4:
        sys.exit(__doc__)
    site_path, out_dir, fine_path, coarse_path = args
    near_radius = float(opts.get("near_radius", 1300))
    near_res = float(opts.get("near_res", 4))
    far_radius = float(opts.get("far_radius", 7000))
    far_res = float(opts.get("far_res", 25))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    site = read_site(site_path)
    if len(site["boundary"]) != 4:
        sys.exit("site_terrain: the frame must have four boundary vertices")
    lon0 = sum(b[0] for b in site["boundary"]) / 4
    lat0 = sum(b[1] for b in site["boundary"]) / 4
    plon, plat = per_degree(lat0)

    def to_xy(lon, lat):
        return (np.asarray(lon) - lon0) * plon, (np.asarray(lat) - lat0) * plat

    def to_geo(x, y):
        return lon0 + np.asarray(x) / plon, lat0 + np.asarray(y) / plat

    fine = Raster(fine_path)
    coarse = Raster(coarse_path)
    soundings = read_soundings(opts["soundings"]) if "soundings" in opts else []
    if soundings:
        residual, station_res = residual_field(soundings, coarse, to_xy)
        print(
            f"soundings: {len(soundings)} stations, residual against the coarse raster "
            f"median {np.median(station_res):+.1f} m (quartiles {np.percentile(station_res, 25):+.1f}, "
            f"{np.percentile(station_res, 75):+.1f})"
        )
    else:
        residual = lambda x, y: np.zeros_like(np.asarray(x, float))

    # --- near: lidar land over the corrected coarse bed --------------------
    n = int(round(2 * near_radius / near_res)) + 1
    xs = -near_radius + near_res * np.arange(n)
    X, Y = np.meshgrid(xs, xs)  # row 0 = south
    lon, lat = to_geo(X, Y)
    fb = fine.bounds()
    inside = (lon >= fb[0]) & (lon <= fb[2]) & (lat >= fb[1]) & (lat <= fb[3])
    if not inside.all():
        sys.exit(f"site_terrain: near_radius {near_radius} m leaves the fine raster {fb}")
    land_h = fine.bilinear(lon, lat)
    land = land_h > 0.0
    bed = coarse.bilinear(lon, lat) + residual(X, Y)
    dist = ndimage.distance_transform_edt(~land) * near_res
    sea_bed = np.minimum(bed, -0.3 - 0.05 * dist)
    sea_bed = np.maximum(sea_bed, -(0.4 + 1.2 * dist))
    near = np.where(land, land_h, sea_bed).astype(np.float32)

    # --- far: the coarse raster, a hole where near lies --------------------
    m = int(round(2 * far_radius / far_res)) + 1
    fxs = -far_radius + far_res * np.arange(m)
    FX, FY = np.meshgrid(fxs, fxs)
    flon, flat = to_geo(FX, FY)
    cb = coarse.bounds()
    far = coarse.bilinear(np.clip(flon, cb[0], cb[2]), np.clip(flat, cb[1], cb[3]))
    inner = near_radius - 2 * far_res
    far[(np.abs(FX) < inner) & (np.abs(FY) < inner)] = np.nan
    far = far.astype(np.float32)

    np.savez_compressed(
        out / "terrain.npz",
        near=near,
        near_x0=xs[0],
        near_y0=xs[0],
        near_res=near_res,
        far=far,
        far_x0=fxs[0],
        far_y0=fxs[0],
        far_res=far_res,
    )

    def bed_at(x, y):
        """The near bed (or the far one beyond it) at local points."""
        x = np.atleast_1d(np.asarray(x, float))
        y = np.atleast_1d(np.asarray(y, float))
        col = (x - xs[0]) / near_res
        row = (y - xs[0]) / near_res
        ok = (col >= 0) & (col <= n - 1) & (row >= 0) & (row <= n - 1)
        out = np.full(x.shape, np.nan)
        out[ok] = ndimage.map_coordinates(near, [row[ok], col[ok]], order=1)
        if (~ok).any():
            lo, la = to_geo(x[~ok], y[~ok])
            out[~ok] = coarse.bilinear(lo, la)
        return out

    # --- the site ----------------------------------------------------------
    corners = [list(map(float, to_xy(*b))) for b in site["boundary"]]
    tops = [to_xy(*m["from"]) for m in site["moorings"] if m["kind"] == "farm"]
    n_s, n_t = frame_cells(corners, [list(map(float, t)) for t in tops], CELL_SPACING)
    nodes = [
        [list(map(float, frame_point(corners, i / n_s, j / n_t))) for i in range(n_s + 1)]
        for j in range(n_t + 1)
    ]
    if site["cages"]:
        cages = [list(map(float, to_xy(*c))) for c in site["cages"]]
    else:
        cages = [
            list(map(float, frame_point(corners, (i + 0.5) / n_s, (j + 0.5) / n_t)))
            for j in range(n_t)
            for i in range(n_s)
        ]
    moorings = []
    raft = None
    for mo in site["moorings"]:
        a = list(map(float, to_xy(*mo["from"])))
        b = list(map(float, to_xy(*mo["to"])))
        z = float(bed_at(*b)[0])
        reported = {k: mo[k] for k in ("depth", "end", "id", "system") if k in mo}
        moorings.append({"from": a, "to": b, "kind": mo["kind"], "anchor_z": z, **reported})
        if mo["kind"] == "raft" and raft is None:
            raft = {"at": a, "toward": b}
    flat_nodes = [p for row in nodes for p in row]
    node_bed = bed_at([p[0] for p in flat_nodes], [p[1] for p in flat_nodes])
    cage_bed = bed_at([c[0] for c in cages], [c[1] for c in cages])
    info = {
        "site": {k: site.get(k) for k in ("number", "name", "position", "capacity")},
        "origin_lonlat": [lon0, lat0],
        "metres_per_degree": [plon, plat],
        "frame": {"corners": corners, "n_s": n_s, "n_t": n_t, "nodes": nodes},
        "cages": [{"centre": c, "bed_z": float(z)} for c, z in zip(cages, cage_bed)],
        "node_bed_z": [[float(node_bed[j * (n_s + 1) + i]) for i in range(n_s + 1)] for j in range(n_t + 1)],
        "moorings": moorings,
        "raft": raft,
        "bed_at_lonlat_note": "z up from mean sea level, metres",
    }
    (out / "site.json").write_text(json.dumps(info, indent=1))
    print(
        f"{site.get('name')}: frame {n_s} x {n_t} cells, {len(cages)} cages; "
        f"near {n}^2 at {near_res} m (land {land.mean():.1%}), far {m}^2 at {far_res} m; "
        f"bed under the cages {cage_bed.min():.1f} to {cage_bed.max():.1f} m"
    )
    for mo in moorings:
        a, b = np.array(mo["from"]), np.array(mo["to"])
        said = f" (the certificate: {mo['depth']:g} m, {mo.get('end', '?')})" if "depth" in mo else ""
        print(
            f"  {mo['kind']:5s} {mo.get('id', ''):5s} {a.round(1)} -> {b.round(1)}: {np.hypot(*(b - a)):.0f} m, "
            f"anchor at {mo['anchor_z']:.1f} m{said}"
        )


if __name__ == "__main__":
    main(sys.argv[1:])
