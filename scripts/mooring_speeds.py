#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "netcdf4"]
# ///
"""Runs' current speeds at surveyed moorings, against the survey's statistics
and the parent model: the speed distribution, not a matched time series (a
survey report gives means and maxima over its own weeks, not the record).

    uv run scripts/mooring_speeds.py <moorings.csv> <run.dgsnap or run dir>... \
        [parent=<NorKyst file>] [window=3,24] [box=name:x0,x1,y0,y1,dmin]...

`moorings.csv` is `scripts/froya_current_moorings.csv`'s format (site, mooring,
lat, lon, bed_m, depth_m, mean_cm_s, ...). For each run (its snapshot file, read
by `dgsnap_check.Snap`, placed by the header's `projection=local,lat,lon`) and
each mooring and depth: the speed at that depth below the surface over the
window's frames (hours since the run's start), interpolated linearly between the
σ-levels at the point (the bottom level below the deepest one; such a depth is
marked `*`). A 2D run has no levels: its depth mean stands for every depth
(marked `~`). Printed: the model's bed at each mooring, the mean and median
speed, and each mooring's mean over the site's first mooring at the same depth
(the survey's gradient). The parent (`parent=`, NorKyst's `u_eastward`,
`v_northward` on z-levels) is taken at its nearest wet point over the same
hours.

`box=name:x0,x1,y0,y1,dmin` (km east and north of the projection's origin, m)
also prints each run's mean depth-mean speed over the box's nodes deeper than
dmin, and the parent's (`ubar_eastward`, `vbar_northward`) over its points there.
"""
import csv
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.dgsnap_check import Snap, local_xy, node_xy, probe  # noqa: E402


def sigma_rho(path, s):
    """The layer centres' σ (bed −1, surface 0) from the header, or None in 2D."""
    with open(path, "rb") as f:
        f.read(8)
        hlen = int(np.frombuffer(f.read(8), "<u8")[0])
        h = f.read(hlen)
    o = 0

    def take(fmt, n=1):
        nonlocal o
        a = np.frombuffer(h, dtype=np.dtype("<" + fmt), count=n, offset=o)
        o += a.nbytes
        return a

    def skip_text():
        nonlocal o
        n = int(take("u8")[0])  # not `o += take(...)`: that reads `o` before take moves it
        o += n

    take("u4")
    take("f8", 2 * int(take("u8")[0]))
    ne = int(take("u8")[0])
    take("u4", 4 * ne)
    take("u4", 4 * int(take("u8")[0]))
    take("u4", 4 * int(take("u8")[0]))
    take("f8", ne * s.np_)
    take("f8")
    skip_text()
    if s.version < 2:
        return None
    nl = int(take("u4")[0])
    if nl == 0:
        return None
    take("f8", nl + 1)
    return take("f8", nl).copy()


def origin(s):
    for key, value in s.meta:
        if key == "projection" and value.startswith("local,"):
            _, lat, lon = value.split(",")
            return float(lat), float(lon)
    sys.exit("the snapshot has no `projection=local,lat,lon` line")


def main(argv):
    if len(argv) < 3:
        sys.exit(__doc__)
    rows = []
    with open(argv[1], encoding="utf-8") as f:
        lines = [line for line in f if not line.startswith("#")]
    for r in csv.DictReader(lines):
        rows.append(r)
    runs, parent, window, boxes = [], None, None, []
    for a in argv[2:]:
        if a.startswith("parent="):
            parent = a[7:]
        elif a.startswith("window="):
            window = tuple(float(v) for v in a[7:].split(","))
        elif a.startswith("box="):
            name, spec = a[4:].split(":")
            x0, x1, y0, y1, dmin = (float(v) for v in spec.split(","))
            boxes.append((name, x0 * 1e3, x1 * 1e3, y0 * 1e3, y1 * 1e3, dmin))
        else:
            p = Path(a)
            if p.is_dir():
                snaps = sorted(p.glob("*.dgsnap"), key=lambda q: -q.stat().st_size)
                if not snaps:
                    sys.exit(f"{a}: no snapshot file")
                p = snaps[0]
            runs.append(p)

    sites = {}
    for r in rows:
        sites.setdefault(r["site"], []).append(r)
    depths = sorted({float(r["depth_m"]) for r in rows})
    first = {(r["site"], float(r["depth_m"])): r["mooring"] for r in reversed(rows)}

    def report(label, beds, stats, mark):
        """stats[(site, mooring, depth)] = (mean, median) in cm/s."""
        print(f"\n{label}")
        for site, rs in sites.items():
            moorings = list(dict.fromkeys(r["mooring"] for r in rs))
            print(f"  {site}: bed " + ", ".join(f"{m} {beds[(site, m)]:.0f} m" for m in moorings))
            for d in depths:
                cells = []
                ref = stats.get((site, first.get((site, d)), d))
                for m in moorings:
                    v = stats.get((site, m, d))
                    if v is None:
                        continue
                    ratio = f" ({v[0] / ref[0]:.2f})" if ref and ref[0] > 0 else ""
                    median = "" if np.isnan(v[1]) else f"/{v[1]:5.1f}"
                    cells.append(f"{m} {v[0]:5.1f}{median}{mark.get((site, m, d), '')}{ratio}")
                if cells:
                    print(f"    {d:4.0f} m mean/median cm/s (÷ first): " + "  ".join(cells))

    beds = {(r["site"], r["mooring"]): float(r["bed_m"]) for r in rows}
    obs = {(r["site"], r["mooring"], float(r["depth_m"])): (float(r["mean_cm_s"]), float("nan")) for r in rows}
    report("survey (its whole record)", beds, obs, {})

    clock = None
    for path in runs:
        s = Snap(str(path))
        clock = s.clock if clock is None else clock
        lat0, lon0 = origin(s)
        sr = sigma_rho(path, s)
        t = np.array([s.time(k) for k in range(s.n_frames)]) / 3600.0
        a, b = window if window else (min(3.0, t[-1]), t[-1])
        frames = np.where((t >= a - 1e-9) & (t <= b + 1e-9))[0]
        if t[-1] < b - 1e-6:
            print(f"\n{path}: ends at {t[-1]:.2f} h, before the window's {b} h")
        model_beds, stats, mark, elements = {}, {}, {}, {}
        for r in rows:
            x, y = local_xy(float(r["lat"]), float(r["lon"]), lat0, lon0)
            pe = probe(s, x, y)
            key = (r["site"], r["mooring"])
            if pe is None:
                model_beds[key] = float("nan")
                continue
            e, w = pe
            nodes = slice(e * s.np_, (e + 1) * s.np_)
            bed = float(w @ s.bed[e])
            model_beds[key] = -bed
            q = s.verts[s.quads[e]]
            area = 0.5 * abs((q[2, 0] - q[0, 0]) * (q[3, 1] - q[1, 1]) - (q[2, 1] - q[0, 1]) * (q[3, 0] - q[1, 0]))
            elements[key] = (e, np.sqrt(area))
            d = float(r["depth_m"])
            speeds = []
            for k in frames:
                eta = float(w @ s.surface(k, "e")[nodes])
                if sr is None:
                    u, v = w @ s.surface(k, "u")[nodes], w @ s.surface(k, "v")[nodes]
                    mark[(*key, d)] = "~"
                else:
                    z = eta + (eta - bed) * sr
                    zq = eta - d
                    if zq < z[0]:
                        mark[(*key, d)] = "*"
                    u = np.interp(zq, z, w @ s.field(k, "u")[nodes])
                    v = np.interp(zq, z, w @ s.field(k, "v")[nodes])
                speeds.append(np.hypot(u, v))
            speeds = 100 * np.array(speeds)
            stats[(*key, d)] = (speeds.mean(), np.median(speeds))
        report(f"{path} (hours {t[frames[0]]:.2f}-{t[frames[-1]]:.2f}, {len(frames)} frames)", model_beds, stats, mark)
        for site in sites:
            here = {m: el for (st, m), el in elements.items() if st == site}
            print(f"  {site}: elements " + ", ".join(f"{m} {e} ({size:.0f} m)" for m, (e, size) in here.items()))
            shared = {}
            for m, (e, _) in here.items():
                shared.setdefault(e, []).append(m)
            for e, ms in shared.items():
                if len(ms) > 1:
                    print(f"  WARNING: {', '.join(ms)} lie in one element ({e}): the mesh does not resolve their difference")
        if boxes:
            xy = node_xy(s).reshape(-1, 2)
            depth = -s.bed.ravel()
            for name, x0, x1, y0, y1, dmin in boxes:
                m = (xy[:, 0] > x0) & (xy[:, 0] < x1) & (xy[:, 1] > y0) & (xy[:, 1] < y1) & (depth > dmin)
                sp = [np.mean(np.hypot(s.surface(k, "u")[m], s.surface(k, "v")[m])) for k in frames]
                print(f"  box {name}: {m.sum()} nodes, mean depth-mean speed {100 * np.mean(sp):.1f} cm/s")

    if parent:
        import netCDF4 as nc
        lat0, lon0 = origin(Snap(str(runs[0])))
        with nc.Dataset(parent) as ds:
            lat = ds["lat"][:].filled(np.nan)
            lon = ds["lon"][:].filled(np.nan)
            pt = (ds["time"][:].filled(np.nan) - clock) / 3600.0
            a, b = window if window else (3.0, float(np.nanmax(pt)))
            keep = np.where((pt >= a - 1e-9) & (pt <= b + 1e-9))[0]
            zl = ds["depth"][:].filled(np.nan)
            h = ds["h"][:].filled(np.nan)
            wet = np.isfinite(ds["zeta"][0].filled(np.nan))
            px, py = local_xy(lat, lon, lat0, lon0)
            pbeds, stats = {}, {}
            for r in rows:
                x, y = local_xy(float(r["lat"]), float(r["lon"]), lat0, lon0)
                dist = np.where(wet, np.hypot(px - x, py - y), np.inf)
                i, j = np.unravel_index(np.argmin(dist), dist.shape)
                pbeds[(r["site"], r["mooring"])] = float(h[i, j])
                d = float(r["depth_m"])
                if d > h[i, j]:
                    continue
                kb = int(np.clip(np.searchsorted(zl, d), 1, len(zl) - 1))
                ka = kb - 1
                f = (d - zl[ka]) / (zl[kb] - zl[ka])
                u = (1 - f) * ds["u_eastward"][keep, ka, i, j].filled(np.nan) + f * ds["u_eastward"][keep, kb, i, j].filled(np.nan)
                v = (1 - f) * ds["v_northward"][keep, ka, i, j].filled(np.nan) + f * ds["v_northward"][keep, kb, i, j].filled(np.nan)
                sp = 100 * np.hypot(u, v)
                sp = sp[np.isfinite(sp)]
                if len(sp):
                    stats[(r["site"], r["mooring"], d)] = (sp.mean(), np.median(sp))
            report(f"parent {os.path.basename(parent)}, nearest wet point (hours {pt[keep[0]]:.0f}-{pt[keep[-1]]:.0f}, {len(keep)} records)", pbeds, stats, {})
            if boxes:
                ub = ds["ubar_eastward"][keep].filled(np.nan)
                vb = ds["vbar_northward"][keep].filled(np.nan)
                for name, x0, x1, y0, y1, dmin in boxes:
                    m = wet & (px > x0) & (px < x1) & (py > y0) & (py < y1) & (h > dmin)
                    print(f"  box {name}: {m.sum()} points, mean depth-mean speed {100 * np.nanmean(np.hypot(ub[:, m], vb[:, m])):.1f} cm/s")


if __name__ == "__main__":
    main(sys.argv)
