#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "netCDF4"]
# ///
"""NorKyst v3 (best estimate, z-levels) at one point: the depth-mean current
and level as a case's `[boundary.series]` reads them, and the water column's
mean temperature and salinity as a `[three_d] profile`.

    uv run scripts/norkyst_point_series.py <lon> <lat> <start> <end> <out.txt>

e.g. the Kattholmen farm (Frøya) over the spring tide of 2025-08-24:

    uv run scripts/norkyst_point_series.py 8.6790 63.8710 2025-08-22T00 2025-08-26T00 \\
        data/kattholmen_norkyst_series.txt

Takes the nearest wet NorKyst cell (800 m) to the point inside the Frøya
window (Y 584+121, X 1104+121), its hourly ζ and its velocity on the z-levels
down to the cell's depth, and writes

    # time eta_m u_m_s v_m_s
    2025-08-22T00:00:00Z  0.512  0.031 -0.044
    ...

with u, v east and north, the depth means of the levels weighted by their
thickness (trapezoids between the levels, the last level held to the bed).
The parent's ζ has no geodetic datum: its mean over the window is taken
off. The mean T/S profile over the window (and its range) goes to standard
output as a `profile = [[z, T, S], ...]` line, from the surface down.

A pen-scale box (hundreds of metres) lies inside one NorKyst cell, so the
parent's own current is uniform over it: the cell's series drives every
open face of the box (`notes/farm.md`, "Pen scale"). An ADCP record's depth
means drive it the same way.
"""
import sys
from datetime import datetime, timezone

import netCDF4 as nc
import numpy as np

URL = "https://thredds.met.no/thredds/dodsC/fou-hi/norkystv3_800m_m00_be"
Y0, X0, N = 584, 1104, 121  # the Frøya window

lon0, lat0 = float(sys.argv[1]), float(sys.argv[2])
start, end = (datetime.fromisoformat(a).replace(tzinfo=timezone.utc) for a in sys.argv[3:5])
out_path = sys.argv[5]

d = nc.Dataset(URL)
lon = d["lon"][Y0:Y0 + N, X0:X0 + N]
lat = d["lat"][Y0:Y0 + N, X0:X0 + N]
h = np.ma.filled(d["h"][Y0:Y0 + N, X0:X0 + N].astype(float), np.nan)
z = np.asarray(d["depth"][:], dtype=float)
times = np.asarray(d["time"][:], dtype=float)
t_idx = np.where((times >= start.timestamp()) & (times <= end.timestamp()))[0]
if len(t_idx) == 0:
    sys.exit(f"no NorKyst times in {start} – {end}")
a, b = t_idx[0], t_idx[-1] + 1

t_first = np.ma.filled(d["temperature"][a, 0, Y0:Y0 + N, X0:X0 + N].astype(float), np.nan)
dist = np.hypot((lon - lon0) * np.cos(np.radians(lat0)), lat - lat0) * 111.2
dist = np.where(np.isfinite(t_first), dist, np.inf)
j, i = np.unravel_index(np.argmin(dist), dist.shape)
J, I = Y0 + j, X0 + i
depth = float(h[j, i])
print(f"# NorKyst cell Y={J} X={I} at {float(lon[j, i]):.5f} {float(lat[j, i]):.5f}, "
      f"{float(dist[j, i]):.2f} km from the point, h = {depth:.1f} m", file=sys.stderr)


def column(name):
    v = d[name][a:b, :, J, I]
    return np.ma.filled(v.astype(float), np.nan)


zeta = np.ma.filled(d["zeta"][a:b, J, I].astype(float), np.nan)
u, v, temp, salt = column("u_eastward"), column("v_northward"), column("temperature"), column("salinity")

# Levels in the water, the last one held to the bed: trapezoid weights
levels = [k for k in range(len(z)) if z[k] < depth and np.all(np.isfinite(u[:, k]))]
zk = np.array([z[k] for k in levels] + [depth])
w = np.zeros(len(zk))
w[:-1] += 0.5 * np.diff(zk)
w[1:] += 0.5 * np.diff(zk)
w[-2] += w[-1]  # the bed value is the deepest level's
w = w[:-1] / depth


def mean(f):
    return f[:, levels] @ w


ubar, vbar = mean(u), mean(v)
eta = zeta - np.nanmean(zeta)
speed = np.hypot(ubar, vbar)
print(f"# {len(t_idx)} hours; depth-mean speed mean {speed.mean():.3f}, max {speed.max():.3f} m/s; "
      f"zeta range {eta.min():+.2f} … {eta.max():+.2f} m", file=sys.stderr)
for k in levels:
    s = np.hypot(u[:, k], v[:, k])
    print(f"#   {z[k]:5.0f} m: speed mean {s.mean():.3f} max {s.max():.3f} m/s, "
          f"T {temp[:, k].min():.2f}–{temp[:, k].max():.2f}, S {salt[:, k].min():.2f}–{salt[:, k].max():.2f}",
          file=sys.stderr)

with open(out_path, "w") as f:
    f.write(f"# NorKyst v3 best estimate ({URL}), cell Y={J} X={I} "
            f"({float(lon[j, i]):.5f} E {float(lat[j, i]):.5f} N, h = {depth:.1f} m), "
            f"nearest wet cell to {lon0} E {lat0} N\n")
    f.write("# depth-mean current east/north over the z-levels to the cell's depth; "
            "zeta less its mean over the window\n")
    f.write("# time eta_m u_m_s v_m_s\n")
    for r, ti in enumerate(range(a, b)):
        when = datetime.fromtimestamp(times[ti], timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        f.write(f"{when} {eta[r]:.4f} {ubar[r]:.4f} {vbar[r]:.4f}\n")

profile = ", ".join(
    f"[{-z[k]:.1f}, {np.nanmean(temp[:, k]):.2f}, {np.nanmean(salt[:, k]):.2f}]" for k in levels
)
print(f"profile = [{profile}]")
