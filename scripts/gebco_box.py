#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "rasterio",
# ]
# ///
"""
A longitude/latitude box of GEBCO's global 15″ grid (land heights and depths
below mean sea level, m) as a GeoTIFF, for a case's `[bathymetry.raster]` and
`scripts/gmsh_coastline_mesh.py dem=`.

Reads only the box's rows out of the global GeoTIFFs at CEDA (one per 90° × 90°,
933 MB each), by HTTP ranges: seconds, no account. The grid is public domain;
cite GEBCO Compilation Group (2026), GEBCO 2026 Grid.

Usage:
    uv run scripts/gebco_box.py <west> <south> <east> <north> <out.tif> [year=2026]

Example (Chiloé):
    uv run scripts/gebco_box.py -75.9 -46.6 -72.3 -41.3 data/chiloe_gebco.tif
"""

import math
import os
import sys

import rasterio
from rasterio.merge import merge

BASE = "https://dap.ceda.ac.uk/bodc/gebco/global/gebco_{y}/ice_surface_elevation/geotiff"
TILE = "gebco_{y}_n{n:.1f}_s{s:.1f}_w{w:.1f}_e{e:.1f}_geotiff.tif"


def tiles(west, south, east, north, year):
    """The URLs of the 90° tiles the box touches."""
    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
        sys.exit(f"not a box: west {west}, south {south}, east {east}, north {north}")
    return [
        "/vsicurl/" + BASE.format(y=year) + "/" + TILE.format(y=year, n=s + 90, s=s, w=w, e=w + 90)
        for s in range(90 * math.floor(south / 90), 90 * math.ceil(north / 90), 90)
        for w in range(90 * math.floor(west / 90), 90 * math.ceil(east / 90), 90)
    ]


def main(argv):
    opts = dict(a.split("=", 1) for a in argv if "=" in a)
    args = [a for a in argv if "=" not in a]
    if len(args) != 5:
        sys.exit(__doc__)
    bounds, out = tuple(float(v) for v in args[:4]), args[4]
    # The tiles are striped by row: large chunks, and no listing of the folder
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_CHUNK_SIZE="4194304"):
        z, transform = merge(tiles(*bounds, opts.get("year", "2026")), bounds=bounds, dtype="float32")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with rasterio.open(
        out, "w", driver="GTiff", dtype="float32", count=1, compress="deflate",
        height=z.shape[1], width=z.shape[2], crs="EPSG:4326", transform=transform,
    ) as dst:
        dst.write(z)
    print(f"{out}: {z.shape[2]} x {z.shape[1]} pixels, {z.min():.0f} to {z.max():.0f} m")


if __name__ == "__main__":
    main(sys.argv[1:])
