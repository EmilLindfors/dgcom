#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "numpy",
#     "pyproj",
# ]
# ///
"""The public sea chart's depths as a case's soundings.

Kartverket's chart data (WFS wfs.dybdedata, open: the chart's level of detail)
have depth contours (Dybdekurve: 10, 20, 50, 100 m ...), soundings (Dybdepunkt)
and shoals with their least depth (Grunne), below chart datum. The open 50 m
elevation model follows the soundings and the shoals but not always the
contours: round Frøya it is 8-15 m off them in the median, and the depths
measured at the farms side with the contours (notes/inputs-forcing.md P1.6,
2026-12-26). As `[bathymetry.raster.soundings]` they correct it along the
whole coast.

A contour gives a point every 25 m at most, and each kind at most one point per
50 m cell (one per 100 m is worse at the farms' depths). `offset` m (mean sea
level above chart datum) are added below that depth and the depth itself above
it, as the case's `sea_datum` lowers the raster (`BedRaster::lower_sea_to_mean_sea_level`).

usage: uv run scripts/chart_soundings.py <cache_dir> <min_lon,min_lat,max_lon,max_lat> \
           <offset_m> <out.csv>

e.g.   uv run scripts/chart_soundings.py output/chart_froya 8.0,63.6,9.2,64.0 1.434 \
           data/froya_chart_soundings.csv
"""
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from pyproj import Transformer

WFS = "https://wfs.geonorge.no/skwms1/wfs.dybdedata"
KINDS = {"Dybdekurve": "contour", "Dybdepunkt": "sounding", "Grunne": "shoal"}
PAGE = 5000
SPACING = 25.0  # m, along a contour
CELL = 50.0  # m: at most one point of a kind in each


def get(url, path):
    """The answer to `url`, kept at `path`."""
    if not path.exists():
        with urllib.request.urlopen(url, timeout=180) as r:
            path.write_bytes(r.read())
    return path.read_text(encoding="utf-8")


def features(kind, box, cache):
    """The chart's features of a kind in `box` (min lon, min lat, max lon, max
    lat): (points [n, 2] in EPSG:25833, depth below chart datum) each."""
    query = (f"{WFS}?service=WFS&version=2.0.0&request=GetFeature&typeNames=app:{kind}"
             f"&bbox={box[1]},{box[0]},{box[3]},{box[2]},urn:ogc:def:crs:EPSG::4258")
    name = f"{kind}_{'_'.join(str(b) for b in box)}"
    hits = get(query + "&resultType=hits", cache / f"{name}_hits.xml")
    n = int(re.search(r'numberMatched="(\d+)"', hits)[1])

    def page(start):
        return get(f"{query}&count={PAGE}&startIndex={start}&srsName=urn:ogc:def:crs:EPSG::25833",
                   cache / f"{name}_{start}.xml")

    out, seen = [], 0
    with ThreadPoolExecutor(3) as pool:
        for text in pool.map(page, range(0, n, PAGE)):
            for member in text.split("<wfs:member>")[1:]:
                seen += 1
                depth = re.search(r"<app:dybde>([-\d.]+)<", member)
                pos = re.search(r"<gml:pos(?:List)?[^>]*>([^<]+)<", member)
                if depth and pos:
                    out.append((np.array(pos[1].split(), float).reshape(-1, 2), float(depth[1])))
    if seen != n:
        sys.exit(f"{kind}: {seen} features of {n} (delete {cache}/{name}_*.xml and run again)")
    return out


def along(line):
    """Points on a line, its ends and one every SPACING m or less."""
    if len(line) == 1:
        return line
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    at = np.linspace(0.0, s[-1], max(2, int(np.ceil(s[-1] / SPACING)) + 1))
    return np.stack([np.interp(at, s, line[:, k]) for k in (0, 1)], axis=1)


def main():
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    cache, box, offset, out = (Path(sys.argv[1]), tuple(float(x) for x in sys.argv[2].split(",")),
                               float(sys.argv[3]), Path(sys.argv[4]))
    cache.mkdir(parents=True, exist_ok=True)
    to_geo = Transformer.from_crs(25833, 4258, always_xy=True)
    rows = []
    for kind, name in KINDS.items():
        found = features(kind, box, cache)
        points = [np.c_[p, np.full(len(p), d)] for p, d in ((along(p), d) for p, d in found)]
        q = np.concatenate(points) if points else np.zeros((0, 3))
        lon, lat = to_geo.transform(q[:, 0], q[:, 1])
        # Above chart datum the chart has rocks that dry, not a bed to follow
        keep = (q[:, 2] > 0) & (lon >= box[0]) & (lon <= box[2]) & (lat >= box[1]) & (lat <= box[3])
        q, lon, lat = q[keep], lon[keep], lat[keep]
        first = np.sort(np.unique(np.floor(q[:, :2] / CELL).astype(int), axis=0, return_index=True)[1])
        depth = q[first, 2] + np.minimum(q[first, 2], offset)
        rows += [(name, *r) for r in zip(lon[first], lat[first], depth)]
        print(f"{name}s: {len(found)} in the chart, {len(first)} points")
    with out.open("w", encoding="utf-8") as f:
        f.write(f"# Kartverket's sea chart ({WFS}), {offset} m from chart datum to mean sea level\n")
        f.write("kind,lon,lat,depth_m\n")
        for name, lon, lat, depth in rows:
            f.write(f"{name},{lon:.6f},{lat:.6f},{depth:.2f}\n")
    print(f"{len(rows)} points: {out}")


if __name__ == "__main__":
    main()
