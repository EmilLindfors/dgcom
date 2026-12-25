#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "numpy",
#     "scipy",
#     "netCDF4",
# ]
# ///
"""
Compare the M2 tidal current of a case's run with NorKyst-800's,
map-wide: tide against tide, at every NorKyst grid point in the domain.

NorKyst's ū, v̄ are the total depth-mean flow (tides, coastal current,
wind), so peak speeds are not comparable with a tide-only run. Here both
are fitted identically (mean + M2 + K1 + M4 over hourly samples of the same
window), and the M2 ellipse semi-major axes and η amplitudes are compared at
the NorKyst points that have a wet model node within 300 m. Results are
binned by NorKyst depth, with the model/NorKyst depth ratio: NorKyst's
bathymetry is smoothed, so in shallow water its depth (and so its velocity
for a given transport) differs from the child's.

The run's snapshot file is read, which needs hourly frames over the window, e.g.

    dgcom run cases/froya/case.toml --set run.duration_hours=72 --set output.interval_minutes=60
    uv run scripts/norkyst_current_comparison.py cases/froya/output/froya/froya.dgsnap \\
        [norkyst=data/froya_norkyst.nc] [start=24] [end=72] [station=8.665231,63.869331] \\
        [points=<file.csv>] [nodes=<file.csv>]

`norkyst=` is a subset from examples/norkyst_nesting_subset.rs starting at
the run's `start`; `station` (lon,lat) adds the statistics within 3 km of it. `points=` writes
every compared NorKyst point (position, both depths, both M2 current
semi-major axes and η amplitudes, both M4 η amplitudes); `nodes=` the
model's M2 current and M2/M4 η amplitudes at every wet node, for maps of
where the overtides are made.
Hours are counted from the run's start.
"""

import sys
from pathlib import Path

import netCDF4
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.dgsnap_check import Snap, local_xy, node_xy  # noqa: E402

PERIODS_H = {"M2": 12.4206012, "K1": 23.93447213, "M4": 6.210300601}


def m2_amplitude(series, pinv, constituent=0):
    """Complex amplitude of `series` [time, ...] of the `constituent`-th of
    PERIODS_H (M2 by default): a cos ωt + b sin ωt → a − ib."""
    c = np.tensordot(pinv, series, axes=(1, 0))
    return c[1 + 2 * constituent] - 1j * c[2 + 2 * constituent]


def semi_major(u, v):
    """Semi-major axis |W+| + |W-| of the ellipse of complex amplitudes u, v."""
    return np.abs(0.5 * (u + 1j * v)) + np.abs(0.5 * (np.conj(u) + 1j * np.conj(v)))


def frames_at(s, hours):
    """The snapshot's η, u, v at `hours` of the run's time, `[hour, node]`."""
    times = np.array([s.time(k) for k in range(s.n_frames)])
    at = [int(np.argmin(np.abs(times - 3600.0 * h))) for h in hours]
    if np.any(np.abs(times[at] - 3600.0 * hours) > 1.0):
        sys.exit(f"no hourly frames from {hours[0]} to {hours[-1]} h: the run's are at {times / 3600.0} h")
    return tuple(np.array([s.surface(k, which) for k in at], float) for which in ("eta", "u", "v"))


def main():
    run = sys.argv[1]
    opts = dict(a.split("=", 1) for a in sys.argv[2:])
    hours = np.arange(int(opts.get("start", 24)), int(opts.get("end", 72)) + 1)
    s = Snap(run)
    kind, lat0, lon0 = dict(s.meta).get("projection", ",,").split(",")
    if kind != "local":
        sys.exit(f"{run}: a run on a mesh without a place")
    to_xy = lambda lon, lat: local_xy(lat, lon, float(lat0), float(lon0))
    design = np.column_stack([np.ones(len(hours))] + sum(
        [[np.cos(2 * np.pi * hours / p), np.sin(2 * np.pi * hours / p)] for p in PERIODS_H.values()],
        [],
    ))
    pinv = np.linalg.pinv(design)

    nk = netCDF4.Dataset(opts.get("norkyst", "data/froya_norkyst.nc"))
    t = nk["time"][:]
    idx = [int(np.argmin(abs(t - (t[0] + 3600 * h)))) for h in hours]
    fill = lambda x: np.ma.filled(x, 0.0)
    land = np.ma.getmaskarray(nk["ubar_eastward"][idx[0]]).ravel()
    nk_major = semi_major(
        m2_amplitude(fill(nk["ubar_eastward"][idx]), pinv),
        m2_amplitude(fill(nk["vbar_northward"][idx]), pinv),
    ).ravel()
    nk_zeta = fill(nk["zeta"][idx])
    nk_eta = np.abs(m2_amplitude(nk_zeta, pinv)).ravel()
    nk_m4 = np.abs(m2_amplitude(nk_zeta, pinv, 2)).ravel()
    x, y = to_xy(nk["lon"][:], nk["lat"][:])
    x, y, h = np.asarray(x).ravel(), np.asarray(y).ravel(), np.asarray(nk["h"][:]).ravel()

    model_eta, u, v = frames_at(s, hours)
    points = node_xy(s).reshape(-1, 2)
    depth = -s.bed.ravel()
    wet = np.flatnonzero((model_eta + depth).min(axis=0) > 0.1)
    major = semi_major(m2_amplitude(u, pinv), m2_amplitude(v, pinv))
    eta = np.abs(m2_amplitude(model_eta, pinv))
    m4 = np.abs(m2_amplitude(model_eta, pinv, 2))
    distance, nearest = cKDTree(points[wet]).query(np.c_[x, y])
    nearest = wet[nearest]
    ok = (distance < 300) & ~land & (h > 3) & (nk_major > 0.02)
    ratio = major[nearest][ok] / nk_major[ok]
    depth_ratio = depth[nearest][ok] / h[ok]
    print(
        f"{ok.sum()} NorKyst points (hours {hours[0]}-{hours[-1]}): M2 eta amplitude model/NorKyst "
        f"median {np.median(eta[nearest][ok] / nk_eta[ok]):.3f}; M2 current semi-major model/NorKyst "
        f"median {np.median(ratio):.2f} (quartiles {np.percentile(ratio, 25):.2f}-{np.percentile(ratio, 75):.2f})"
    )
    for lo, hi in [(3, 30), (30, 60), (60, 120), (120, 400)]:
        sel = (h[ok] >= lo) & (h[ok] < hi)
        if sel.any():
            print(
                f"  NorKyst h {lo:3}-{hi:3} m: {sel.sum():5} points, current {np.median(ratio[sel]):.2f}, "
                f"depth {np.median(depth_ratio[sel]):.2f}, transport {np.median(ratio[sel] * depth_ratio[sel]):.2f}"
            )
    if "points" in opts:
        lon, lat = np.asarray(nk["lon"][:]).ravel(), np.asarray(nk["lat"][:]).ravel()
        n = nearest[ok]
        np.savetxt(
            opts["points"],
            np.c_[lon[ok], lat[ok], x[ok], y[ok], h[ok], depth[n], nk_major[ok], major[n],
                  nk_eta[ok], eta[n], nk_m4[ok], m4[n]],
            fmt="%.6f", delimiter=",",
            header="lon,lat,x,y,h_norkyst,depth_model,m2_major_norkyst,m2_major_model,"
            "m2_eta_norkyst,m2_eta_model,m4_eta_norkyst,m4_eta_model",
            comments="",
        )
    if "nodes" in opts:
        np.savetxt(
            opts["nodes"],
            np.c_[points[wet], depth[wet], major[wet], eta[wet], m4[wet]],
            fmt="%.6f", delimiter=",",
            header="x,y,depth,m2_major,m2_eta,m4_eta", comments="",
        )
    if "station" in opts:
        sx, sy = to_xy(*map(float, opts["station"].split(",")))
        sel = np.hypot(x[ok] - sx, y[ok] - sy) < 3000
        if sel.any():
            print(
                f"  within 3 km of {opts['station']}: {sel.sum()} points, current {np.median(ratio[sel]):.2f} "
                f"(NorKyst M2 {np.median(nk_major[ok][sel]):.3f} m/s), depth {np.median(depth_ratio[sel]):.2f}"
            )


if __name__ == "__main__":
    main()
