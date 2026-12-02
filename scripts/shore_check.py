#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "rasterio", "meshio", "matplotlib", "scipy", "pyproj"]
# ///
"""The shore near a point in a fine elevation model against coarser rasters'
and meshes' shores (F.5: which pixel of the 50 m topobathy is right at a
farm's headland?).

The fine model is the 1 m level of Kartverket's topobathy service
(`scripts/kartverket_topobathy.sh ... 2`): lidar land heights (NN2000, within
a decimetre of mean sea level on this coast), a flat 0 over unsurveyed sea,
surveyed depths where a project has them. Land is where it is above 0. Each
coarse raster's land is where its bilinear value at the fine pixels is above
0 (the mesher takes its own pixels above 0, `gmsh_coastline_mesh.py`); each
mesh's land is what its quads do not cover.

Within `radius_m` of the point (metres on a local projection about it) the
script prints, for each coarse shore against the fine one: the land of each
that the other has as sea (m²), and the distance from each fine shore pixel
to the coarse shore (median, 90 %, largest). Then a figure: the fine model's
land heights, the coarse rasters' 0 m lines and the meshes' coasts.

usage: uv run scripts/shore_check.py out.png lon lat radius_m fine.tif \\
           [label=raster.tif ...] [label=mesh.msh:lat0:lon0 ...] [frame=sitefile] \
           [chart=dir] [view=x,y,half_width_m]

chart=dir: Kartverket's chart features as WFS answers (`wfs.dybdedata`,
EPSG:25833) in dir/<type>.xml: Kystkontur (the chart's coast), Dybdekurve
(depth contours), Grunne (shoals, least depth) and Dybdepunkt (soundings);
the commands in notes/farm.md ("The headland in the finer model").

e.g.   uv run scripts/shore_check.py output/shore/kattholmen.png 8.679 63.871 1000 \\
           data/kattholmen_topobathy_2m.tif parent=data/froya_topobathy.tif \\
           box=data/kattholmen_topobathy_50m.tif \\
           parent_mesh=data/mausund_kattholmen_island.msh:63.865:8.675 \\
           box_mesh=data/kattholmen_pen.msh:63.871:8.679 frame=data/sites/14042.txt
"""
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path as FilePath

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import meshio
import numpy as np
import rasterio
from matplotlib.path import Path
from pyproj import Transformer
from scipy import ndimage

GML = "{http://www.opengis.net/gml/3.2}"
APP = "{http://skjema.geonorge.no/SOSI/produktspesifikasjon/Dybdedata/20201001}"


def chart_features(directory, kind):
    """A WFS answer of Kartverket's chart data (`wfs.dybdedata`, EPSG:25833):
    (lon, lat arrays, depth or None) per feature of `kind`."""
    path = FilePath(directory) / f"{kind}.xml"
    if not path.exists():
        return []
    to_geo = Transformer.from_crs(25833, 4326, always_xy=True)
    out = []
    for member in ET.parse(path).getroot():
        feature = next(iter(member), None)
        if feature is None:
            continue
        depth = feature.find(f"{APP}dybde")
        depth = float(depth.text) if depth is not None else None
        for node in feature.iter():
            if node.tag in (f"{GML}posList", f"{GML}pos"):
                v = np.array(node.text.split(), float).reshape(-1, 2)
                lon, lat = to_geo.transform(v[:, 0], v[:, 1])
                out.append((np.asarray(lon), np.asarray(lat), depth))
    return out


def per_degree(lat0):
    """`io::LocalProjection`'s metres per degree (WGS84 radii at `lat0`)."""
    a, e2 = 6378137.0, 6.69437999014e-3
    s = math.sin(math.radians(lat0))
    per_lat = a * (1 - e2) / (1 - e2 * s * s) ** 1.5 * math.pi / 180
    per_lon = a / math.sqrt(1 - e2 * s * s) * math.cos(math.radians(lat0)) * math.pi / 180
    return per_lon, per_lat


def bilinear(src, lon, lat):
    """The raster's bilinear value at points (pixel centres as samples)."""
    z = src.read(1).astype(float)
    inv = ~src.transform
    col, row = inv * (lon, lat)
    c, r = col - 0.5, row - 0.5
    c0 = np.clip(np.floor(c).astype(int), 0, z.shape[1] - 2)
    r0 = np.clip(np.floor(r).astype(int), 0, z.shape[0] - 2)
    fc, fr = np.clip(c - c0, 0, 1), np.clip(r - r0, 0, 1)
    return (
        z[r0, c0] * (1 - fc) * (1 - fr)
        + z[r0, c0 + 1] * fc * (1 - fr)
        + z[r0 + 1, c0] * (1 - fc) * fr
        + z[r0 + 1, c0 + 1] * fc * fr
    )


def pixel_value(src, lon, lat):
    """The raster's own pixel at points (as the mesher reads it)."""
    z = src.read(1).astype(float)
    inv = ~src.transform
    col, row = inv * (lon, lat)
    c = np.clip(np.floor(col).astype(int), 0, z.shape[1] - 1)
    r = np.clip(np.floor(row).astype(int), 0, z.shape[0] - 1)
    return z[r, c]


def mesh_water(path, lat0, lon0, transform, shape):
    """Whether each pixel centre of a lon/lat grid lies in one of the mesh's
    quads."""
    m = meshio.read(path)
    quads = np.vstack([c.data for c in m.cells if c.type == "quad"])
    plon, plat = per_degree(lat0)
    glon = lon0 + m.points[:, 0] / plon
    glat = lat0 + m.points[:, 1] / plat
    corners = np.stack([glon[quads], glat[quads]], axis=-1)
    inside = np.zeros(shape, bool)
    inv = ~transform
    for q in corners:
        cols, rows = inv * (q[:, 0], q[:, 1])
        c0, c1 = max(int(np.floor(cols.min() - 0.5)), 0), min(int(np.ceil(cols.max() - 0.5)), shape[1] - 1)
        r0, r1 = max(int(np.floor(rows.min() - 0.5)), 0), min(int(np.ceil(rows.max() - 0.5)), shape[0] - 1)
        if c1 < c0 or r1 < r0:
            continue
        rr, cc = np.mgrid[r0 : r1 + 1, c0 : c1 + 1]
        px, py = transform * (cc + 0.5, rr + 0.5)
        hit = Path(q).contains_points(np.column_stack([px.ravel(), py.ravel()])).reshape(rr.shape)
        inside[r0 : r1 + 1, c0 : c1 + 1] |= hit
    return inside, corners


def shore(land):
    """Land pixels with a sea pixel beside them."""
    return land & ~ndimage.binary_erosion(land, border_value=1)


def main():
    out, lon0, lat0, radius, fine = sys.argv[1], *map(float, sys.argv[2:5]), sys.argv[5]
    frame = None
    chart = None
    view = [0.0, 0.0, radius]
    others = []
    for a in sys.argv[6:]:
        label, spec = a.split("=", 1)
        if label == "frame":
            frame = spec
        elif label == "chart":
            chart = spec
        elif label == "view":
            view = [float(v) for v in spec.split(",")]
        else:
            others.append((label, spec))

    plon, plat = per_degree(lat0)
    with rasterio.open(fine) as src:
        z = src.read(1).astype(float)
        t = src.transform
        rows, cols = np.indices(z.shape)
        lon, lat = t * (cols + 0.5, rows + 0.5)
        pixel_m = abs(t.a) * plon, abs(t.e) * plat
    x, y = (lon - lon0) * plon, (lat - lat0) * plat
    near = np.hypot(x, y) <= radius
    cell = pixel_m[0] * pixel_m[1]
    fine_land = z > 0.0
    surveyed = (z < 0.0).sum()
    print(
        f"{fine}: {z.shape[1]} x {z.shape[0]} pixels of {pixel_m[0]:.2f} x {pixel_m[1]:.2f} m; "
        f"within {radius:.0f} m: {100 * fine_land[near].mean():.1f} % land, "
        f"{100 * (z[near] < 0).mean():.2f} % surveyed sea ({surveyed} pixels in the file)"
    )
    fine_shore = shore(fine_land) & near
    # distance from every pixel to the nearest pixel of a shore, in metres
    def distance_to(shore_mask):
        return ndimage.distance_transform_edt(~shore_mask, sampling=(pixel_m[1], pixel_m[0]))

    fig, ax = plt.subplots(figsize=(11, 10))
    land_z = np.where(fine_land, z, np.nan)
    sea_z = np.where(z < 0.0, z, np.nan)
    extent = [x.min() - pixel_m[0] / 2, x.max() + pixel_m[0] / 2, y.min() - pixel_m[1] / 2, y.max() + pixel_m[1] / 2]
    ax.imshow(np.where(z == 0.0, 1.0, np.nan), extent=extent, cmap="Blues", vmin=0, vmax=4, origin="upper")
    im = ax.imshow(land_z, extent=extent, cmap="YlOrBr", vmin=0, vmax=20, origin="upper")
    ax.imshow(sea_z, extent=extent, cmap="Blues_r", vmin=-20, vmax=0, origin="upper")
    fig.colorbar(im, ax=ax, shrink=0.6, label=f"{fine}: land height (m, NN2000)")

    colours = ["tab:red", "tab:purple", "tab:green", "tab:cyan", "k", "tab:olive"]
    for (label, spec), colour in zip(others, colours):
        if spec.endswith(".tif"):
            with rasterio.open(spec) as src:
                coarse = bilinear(src, lon, lat)
                own = pixel_value(src, lon, lat)
            land = coarse > 0.0
            ax.contour(x, y, coarse, levels=[0.0], colors=[colour], linewidths=1.6)
            ax.contour(x, y, (own > 0).astype(float), levels=[0.5], colors=[colour], linewidths=0.7, linestyles=":")
            ax.plot([], [], color=colour, label=f"{label}: 0 m, bilinear (dotted: its pixels > 0)")
            what = f"{label} (bilinear 0 m)"
            report(what, land, fine_land, fine_shore, near, cell, distance_to)
            report(f"{label} (its pixels > 0, as the mesher)", own > 0, fine_land, fine_shore, near, cell, distance_to)
        else:
            path, mlat, mlon = spec.rsplit(":", 2)
            water, corners = mesh_water(path, float(mlat), float(mlon), t, z.shape)
            inside = near_mesh(corners, lon, lat)
            land = ~water & inside
            ax.contour(x, y, np.where(inside, water, 1.0).astype(float), levels=[0.5], colors=[colour], linewidths=1.2, linestyles="--")
            ax.plot([], [], color=colour, ls="--", label=f"{label}: the mesh's coast")
            report(f"{label} (mesh)", land, fine_land, fine_shore & inside, near & inside, cell, distance_to)
    if chart:
        to_xy = lambda lo, la: ((lo - lon0) * plon, (la - lat0) * plat)
        for i, (lo, la, _) in enumerate(chart_features(chart, "Kystkontur")):
            ax.plot(*to_xy(lo, la), color="k", lw=0.8, label="the chart's coast" if i == 0 else None)
        styles = {10.0: ("tab:blue", "-"), 20.0: ("navy", "-"), 50.0: ("navy", ":")}
        seen = set()
        for lo, la, d in chart_features(chart, "Dybdekurve"):
            colour, ls = styles.get(d, ("0.5", ":"))
            ax.plot(*to_xy(lo, la), color=colour, ls=ls, lw=1.0, label=f"the chart's {d:.0f} m contour" if d not in seen else None)
            seen.add(d)
        for kind, marker in (("Grunne", "v"), ("Dybdepunkt", "o")):
            for lo, la, d in chart_features(chart, kind):
                if lo.size != 1 or d is None:
                    continue
                px, py = to_xy(lo[0], la[0])
                if abs(px - view[0]) < view[2] and abs(py - view[1]) < view[2]:
                    ax.plot(px, py, marker, color="navy", ms=4)
                    ax.annotate(f"{d:g}", (px, py), fontsize=7, color="navy", xytext=(3, 3), textcoords="offset points")
    if frame:
        corners = [list(map(float, l.split()[1:3])) for l in open(frame) if l.startswith("boundary ")]
        fx = [(c[0] - lon0) * plon for c in corners + corners[:1]]
        fy = [(c[1] - lat0) * plat for c in corners + corners[:1]]
        ax.plot(fx, fy, "b-", lw=1.5, label="the farm's frame")
    ax.add_patch(plt.Circle((0, 0), radius, fill=False, ls=":", color="0.4"))
    ax.set_xlim(view[0] - view[2], view[0] + view[2])
    ax.set_ylim(view[1] - view[2], view[1] + view[2])
    ax.set_aspect("equal")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title(f"the shore within {radius:.0f} m of ({lon0}, {lat0}): metres east and north")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print("wrote", out)


def near_mesh(corners, lon, lat):
    """Points inside the mesh's bounding box (a mesh says nothing outside it)."""
    lo, hi = corners.reshape(-1, 2).min(axis=0), corners.reshape(-1, 2).max(axis=0)
    return (lon >= lo[0]) & (lon <= hi[0]) & (lat >= lo[1]) & (lat <= hi[1])


def report(label, land, fine_land, fine_shore, near, cell, distance_to):
    their_shore = shore(land) & near
    d_fine = distance_to(their_shore)[fine_shore]
    d_theirs = distance_to(fine_shore)[their_shore]
    extra = (land & ~fine_land & near).sum() * cell
    missing = (fine_land & ~land & near).sum() * cell
    q = lambda d: f"median {np.median(d):.0f}, 90 % {np.percentile(d, 90):.0f}, largest {d.max():.0f} m"
    print(
        f"  {label}: land the fine model has as sea {extra / 1e3:.1f}e3 m², sea it has as land "
        f"{missing / 1e3:.1f}e3 m²; the fine shore to it: {q(d_fine)}; it to the fine shore: {q(d_theirs)}"
    )


if __name__ == "__main__":
    main()
