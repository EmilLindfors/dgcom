#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "numpy",
#     "rasterio",
# ]
# ///
"""Measured depths at fish farms against a topobathy raster.

Fiskeridirektoratet's site register (pub-aqua) gives the sites in a box. Two
of its registers have depths there:

- the environmental reports (envreportreg), each site's MOM-B surveys: 10-20+
  stations under and around the farm with positions and the depth as sounded
  (the tide not taken off);
- the installation certificates (NYTEK), the depth at the bottom end of each
  mooring line, an anchor or a bolt in the rock: 10-60 a site, on the slopes
  round the farm. Not quality controlled by Fiskeridirektoratet; within 25 m
  of a survey's station the two agree to some 3 m, within 50 m to some 6
  (notes/inputs-forcing.md P1.6, 2026-12-26). An older certificate has no depths.

Each is compared with the raster sampled at it, the raster's sea part lowered
by `offset` m (mean sea level above chart datum: the topobathy's sea part is
in chart datum, notes/inputs-forcing.md P1.6, 2026-11-15).

usage: uv run scripts/farm_survey_depths.py <raster.tif> <cache_dir> \
           <min_lon,min_lat,max_lon,max_lat> <offset_m> <municipality code>...

e.g.   uv run scripts/farm_survey_depths.py data/froya_topobathy.tif output/farm_depths \
           8.0,63.6,9.2,64.0 1.434 5014 5056 1573 5055 5057
Writes <cache_dir>/stations.csv (site, name, kind, report, date, lon, lat, measured,
raster) and <cache_dir>/soundings.csv, the depths as a case's
`[bathymetry.raster.soundings]` reads them (site, kind, report, date, lon, lat, depth_m:
as sounded, below mean sea level to within the tide). `kind` is survey, anchor or bolt.
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import rasterio

AQUA = "https://api.fiskeridir.no/pub-aqua/api/v1/sites"
REPORTS = "https://api.fiskeridir.no/envreportreg-public/api/v2/report"
NYTEK = "https://gis.fiskeridir.no/server/rest/services/NYTEK_FEATURE_API_OGC/FeatureServer"
MAX_FROM_SITE = 2000.0  # m: a station farther from its site's median position is a typo


def get(url, path):
    """The JSON at `url`, cached in `path`; {} for a 404 (a site without reports)."""
    if not path.exists():
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                path.write_bytes(r.read())
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
            path.write_text("{}", encoding="utf-8")
        time.sleep(0.2)
    return json.loads(path.read_text(encoding="utf-8"))


def nytek(layer, sites, cache):
    """The features of a NYTEK layer (7: mooring lines, 8: areas) at `sites`."""
    features = []
    for start in range(0, len(sites), 25):
        some = ",".join(str(nr) for nr in sites[start:start + 25])
        offset = 0
        while True:
            page = get(f"{NYTEK}/{layer}/query?where=loknr%20IN%20({some})&outFields=*&outSR=4326"
                       f"&orderByFields=objectid&resultOffset={offset}&f=json",
                       cache / f"nytek_{layer}_{start}_{offset}.json")
            if "features" not in page:
                sys.exit(f"NYTEK layer {layer}: {page.get('error')}")
            features += page["features"]
            offset += len(page["features"])
            if not page.get("exceededTransferLimit"):
                break
    return features


def line_ends(sites, cache):
    """The bottom ends with a depth of the certificates' mooring lines, as
    (site, certificate's date, lon, lat, depth, kind)."""
    areas = {}
    for f in nytek(8, sites, cache):
        a = f["attributes"]
        if (f.get("geometry") or {}).get("rings"):
            centre = np.mean(np.array(f["geometry"]["rings"][0])[:, :2], axis=0)
            areas.setdefault((a["loknr"], a.get("areatype") == "RAFT"), []).append(centre)
    units = {}
    for f in nytek(7, sites, cache):
        a = f["attributes"]
        if None in (a["top_lng"], a["top_lat"], a["bottom_lng"], a["bottom_lat"]) or not a["bottom_depth"]:
            continue
        if a["bottom_depth"] < 0:
            continue
        units.setdefault((a["loknr"], a.get("moring_mooredunittype") == "RAFT"), []).append(a)
    ends = {}
    for (nr, raft), lines in units.items():
        # Some certificates have the lines' tops and bottoms swapped: their
        # bottoms at the unit (as scripts/fiskeridir_site.sh)
        centres = areas.get((nr, raft)) or areas.get((nr, False)) or []

        def off(a, end):
            east = np.cos(np.radians(a["top_lat"]))
            return min(np.hypot((a[f"{end}_lng"] - c[0]) * east, a[f"{end}_lat"] - c[1]) for c in centres)

        turned = 2 * sum(off(a, "bottom") < off(a, "top") for a in lines) > len(lines) if centres else False
        end = "top" if turned else "bottom"
        for a in lines:
            kind = "bolt" if a["bottom_attachmenttype"] == "BOLT" else "anchor"
            # A line may be listed twice
            ends[nr, a[f"{end}_lng"], a[f"{end}_lat"]] = (a["sertif_fra_dato"], float(a["bottom_depth"]), kind)
    return [(nr, date, lon, lat, depth, kind) for (nr, lon, lat), (date, depth, kind) in ends.items()]


def reach(rows, diff):
    """How far a residual (measured less raster) reaches: half the mean square
    difference of two residuals (m2, from the median square, which typos do not
    move) by the distance between them. The case's `range_m` is where the row
    between surveys and lines levels off, not the others': two points of one kind
    lie on alike beds and are alike farther than that."""
    lags = [0, 25, 50, 100, 150, 200, 300, 400, 800, 1600]
    lat0 = np.radians(np.median([r[5] for r in rows]))
    x = np.array([[r[4] * 111320 * np.cos(lat0), r[5] * 111000] for r in rows])
    survey = np.array([r[7] == "survey" for r in rows])
    wet = np.isfinite(diff)
    print("semivariance (m2) at lags of " + ", ".join(f"{a}-{b}" for a, b in zip(lags, lags[1:])) + " m:")
    for what, one, other in (("surveys", survey, survey), ("lines", ~survey, ~survey),
                             ("surveys and lines", survey, ~survey)):
        i, j = np.nonzero((one & wet)[:, None] & (other & wet)[None, :])
        i, j = (i, j) if what == "surveys and lines" else (i[i < j], j[i < j])
        d, g = np.hypot(*(x[i] - x[j]).T), (diff[i] - diff[j]) ** 2
        at = [g[(d >= a) & (d < b)] for a, b in zip(lags, lags[1:])]
        print(f"  {what:18s} " + "  ".join(f"{np.median(v) / 0.455 / 2:4.0f}" if len(v) > 5 else "   -" for v in at))


def main():
    raster, cache = Path(sys.argv[1]), Path(sys.argv[2])
    lo0, la0, lo1, la1 = (float(x) for x in sys.argv[3].split(","))
    offset = float(sys.argv[4])
    cache.mkdir(parents=True, exist_ok=True)

    sites = {}
    for code in sys.argv[5:]:
        start = 0
        while True:
            page = get(f"{AQUA}?municipality-code={code}&range={start}-{start + 99}",
                       cache / f"sites_{code}_{start}.json")
            for s in page:
                if (s.get("waterType") == "Salt" and s.get("latitude")
                        and lo0 <= s["longitude"] <= lo1 and la0 <= s["latitude"] <= la1):
                    sites[s["siteNr"]] = s
            if len(page) < 100:
                break
            start += 100
    print(f"{len(sites)} salt-water sites in the box")

    rows = []
    for nr, s in sorted(sites.items()):
        found = get(f"{REPORTS}/search?siteNumber={nr}&size=100", cache / f"search_{nr}.json")
        mom_b = [r for r in found.get("content", []) if r.get("envExaminationType") == "b"]
        if not mom_b:
            continue
        latest = max(mom_b, key=lambda r: r.get("reportCreated") or "")
        rep = get(f"{REPORTS}/{latest['reportId']}", cache / f"report_{latest['reportId']}.json")
        for m in rep.get("measurements") or []:
            if m.get("depthMeters") is None or m.get("longitudeDecimal") is None:
                continue
            rows.append((nr, s["name"], latest["reportId"], rep.get("measurementDate"),
                         m["longitudeDecimal"], m["latitudeDecimal"], float(m["depthMeters"]), "survey"))
    for nr, date, lon, lat, depth, kind in line_ends(sorted(sites), cache):
        rows.append((nr, sites[nr]["name"], "", date, lon, lat, depth, kind))

    # A point far from its site's others is a typo in the register (a dropped
    # digit: Rataren 28636 has one at 8.05918 E, its 28 others at 8.513-8.528 E):
    # the farms' stations lie within 875 m of their site's median position, the
    # typos 5.7-49 km from it (2026-11-16).
    kept = []
    for nr in sorted({r[0] for r in rows}):
        site_rows = [r for r in rows if r[0] == nr]
        lon0 = float(np.median([r[4] for r in site_rows]))
        lat0 = float(np.median([r[5] for r in site_rows]))
        for r in site_rows:
            far = np.hypot((r[4] - lon0) * 111320 * np.cos(np.radians(lat0)), (r[5] - lat0) * 111000)
            if far > MAX_FROM_SITE:
                print(f"dropped: site {nr} {r[1]}, {r[7]} at {r[4]}, {r[5]} ({r[6]} m deep) is "
                      f"{far / 1000:.1f} km from the site's median position")
            else:
                kept.append(r)
    rows = kept

    with rasterio.open(raster) as src:
        vals = np.array([v[0] for v in src.sample([(r[4], r[5]) for r in rows])], dtype=float)
    model = -vals + offset  # depth below mean sea level on the raster
    out = cache / "stations.csv"
    with out.open("w", encoding="utf-8") as f:
        f.write("site,name,kind,report,date,lon,lat,measured_m,raster_m\n")
        for r, d in zip(rows, model):
            name = r[1].replace(",", " ")
            f.write(f"{r[0]},{name},{r[7]},{r[2]},{r[3]},{r[4]},{r[5]},{r[6]},{d:.2f}\n")
    with (cache / "soundings.csv").open("w", encoding="utf-8") as f:
        f.write("# Fiskeridirektoratet: the farms' MOM-B surveys (envreportreg, the latest per site),\n"
                "# depths as sounded, the tide not taken off; and the bottom ends of their mooring\n"
                "# lines (NYTEK certificates, not quality controlled)\n")
        f.write("site,kind,report,date,lon,lat,depth_m\n")
        for r in rows:
            f.write(f"{r[0]},{r[7]},{r[2]},{r[3]},{r[4]},{r[5]},{r[6]}\n")

    measured = np.array([r[6] for r in rows])
    kinds = np.array([r[7] for r in rows])
    diff = measured - model
    print(f"{len(rows)} depths at {len({r[0] for r in rows})} sites: {out}")
    for kind in ("survey", "anchor", "bolt"):
        d, z = diff[kinds == kind], measured[kinds == kind]
        if len(d) == 0:
            continue
        q = np.percentile(d, [10, 25, 50, 75, 90])
        print(f"{kind}, {len(d)}: measured - raster: median {q[2]:+.1f} m, quartiles {q[1]:+.1f}, "
              f"{q[3]:+.1f}, 10-90 % {q[0]:+.1f}, {q[4]:+.1f}; raster shallower by more than 5 m at "
              f"{np.mean(d > 5):.0%}, by more than half the measured depth at {np.mean(d > 0.5 * z):.0%}")
    reach(rows, diff)
    print("per site (median measured, median raster, median difference, number), surveys | lines:")
    for nr in sorted({r[0] for r in rows}):
        name = next(r[1] for r in rows if r[0] == nr)
        here = np.array([r[0] == nr for r in rows])
        cells = []
        for k in (here & (kinds == "survey"), here & (kinds != "survey")):
            cells.append(f"{np.median(measured[k]):6.1f} {np.median(model[k]):6.1f} {np.median(diff[k]):+6.1f}  "
                         f"{k.sum():3d}" if k.any() else " " * 26)
        print(f"  {nr:6d} {name[:22]:22s} {' | '.join(cells)}")


main()
