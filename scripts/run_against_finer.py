#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""Runs of a coast against one on a finer mesh: the depth-mean current in blocks over the
box and at the farms.

    uv run scripts/run_against_finer.py <finer.dgsnap> [<name>=]<run.dgsnap>... \
        --origin 63.8,8.6 --farms data/froya_farm_soundings.csv [--hours 4,16]

The finer run is the same case on `scripts/refine_mesh.py`'s mesh. The runs, 2D or 3D,
may have other meshes and beds than each other; they need the finer run's box and a
frame at each of its times (from the first of `--hours` to the last).

- *Blocks* (1.5 km, those at least 4.5 km from the box's sides and 30 % water): how far
  the transport per width and the current (transport over water) are off the finer
  run's, RMS over blocks and frames as a share of the finer run's own RMS, in all and
  by the block's mean depth.
- *Farms* (the sites of a soundings file with `kind` = `survey`, at their stations'
  mean position): the mean speed over the finer run's, the correlation of the speeds'
  logarithms, the vectors' RMS distance, and the depth. `--origin` is the case's
  `mesh.origin`.

A run is no measurement: this tells what a mesh, a bed or a scheme costs against one
better resolved (`notes/inputs-forcing.md`, "The slope bound costs the farms' currents").
"""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.dgsnap_check import Snap, local_xy, node_xy, probe  # noqa: E402

BLOCK = 1500.0  # m
MARGIN = 3  # blocks left out along the box's sides
DEPTHS = [(0, 30), (30, 60), (60, 120), (120, 500)]
GLL = {2: [1, 1], 3: [1 / 3, 4 / 3, 1 / 3], 4: [1 / 6, 5 / 6, 5 / 6, 1 / 6]}


def rms(z):
    return np.sqrt((z**2).mean())


def farm_sites(path, origin):
    """The farms' positions (m) from the surveys' stations."""
    sites = {}
    with open(path) as f:
        for row in csv.DictReader(line for line in f if not line.startswith("#")):
            if row["kind"] == "survey":
                sites.setdefault(row["site"], []).append((float(row["lat"]), float(row["lon"])))
    return {k: local_xy(*np.mean(p, 0), *origin) for k, p in sites.items()}


class Run:
    """A run's currents at the farms and in blocks over `box`."""

    def __init__(self, path, times, box, sites):
        s = Snap(path)
        at = {round(s.time(k)): k for k in range(s.n_frames)}
        missing = [t for t in times if t not in at]
        if missing:
            sys.exit(f"{path}: no frame at {missing[0] / 3600:.2f} h")
        nodes = lambda k, name: s.surface(k, name).astype(float).reshape(-1, s.np_)
        bed = s.bed.reshape(-1, s.np_).astype(float)
        velocity = np.array([[nodes(at[t], c) for c in "uv"] for t in times])
        water = np.maximum(np.array([nodes(at[t], "eta") for t in times]) - bed, 0)

        self.farms = {}  # site: (depth, its current [frame, component])
        for site, (x, y) in sites.items():
            found = probe(s, x, y)
            if found is not None:
                element, weights = found
                self.farms[site] = (-weights @ bed[element], velocity[:, :, element] @ weights)

        # Every node's share of its element's area, by the GLL weights
        xy = node_xy(s)
        x, y = xy[..., 0], xy[..., 1]
        n = round(s.np_**0.5)
        a, b, c, d = 0, n - 1, n * n - 1, n * n - n
        area = 0.5 * abs(
            (x[:, c] - x[:, a]) * (y[:, d] - y[:, b]) - (x[:, d] - x[:, b]) * (y[:, c] - y[:, a])
        )
        share = area[:, None] * np.outer(GLL[n], GLL[n]).ravel() / 4
        west, east, south, north = box
        nx, ny = int((east - west) // BLOCK) + 1, int((north - south) // BLOCK) + 1
        i = np.clip((x - west) // BLOCK, 0, nx - 1).astype(int)
        j = np.clip((y - south) // BLOCK, 0, ny - 1).astype(int)
        block = (j * nx + i).ravel()
        over = lambda q: np.bincount(block, (share * q).ravel(), nx * ny) / BLOCK**2
        self.wet = over((bed < -1).astype(float))
        self.water = np.array([over(h) for h in water])
        self.transport = np.array([[over(h * v) for v in uv] for h, uv in zip(water, velocity)])
        self.current = self.transport / np.maximum(self.water, 0.3)[:, None]
        gx, gy = np.arange(nx * ny) % nx, np.arange(nx * ny) // nx
        inside = (gx >= MARGIN) & (gx < nx - MARGIN) & (gy >= MARGIN) & (gy < ny - MARGIN)
        self.inside = inside & (self.wet > 0.3)


def compare(name, run, finer):
    blocks = finer.inside & (run.wet > 0.3)
    depth = finer.water.mean(0) / np.maximum(finer.wet, 0.05)

    def off(which, where):
        ours, theirs = getattr(run, which)[:, :, where], getattr(finer, which)[:, :, where]
        return 100 * rms(ours - theirs) / rms(theirs)

    print(f"{name}\n  {blocks.sum()} blocks: transport {off('transport', blocks):.0f} % off, "
          f"current {off('current', blocks):.0f} %")
    for lo, hi in DEPTHS:
        where = blocks & (depth >= lo) & (depth < hi)
        if where.any():
            print(f"    {lo}-{hi} m ({where.sum()}): {off('transport', where):.0f}, "
                  f"{off('current', where):.0f} %")
    sites = [k for k in finer.farms if k in run.farms and min(finer.farms[k][0], run.farms[k][0]) > 5]
    if len(sites) < 3:
        return
    speed = lambda r: np.array([np.hypot(*r.farms[k][1].T).mean() for k in sites])
    deep = lambda r: np.median([r.farms[k][0] for k in sites])
    ours, theirs = speed(run), speed(finer)
    apart = np.array([rms(run.farms[k][1] - finer.farms[k][1]) * 2**0.5 for k in sites])
    lo, mid, hi = np.percentile(ours / theirs, [25, 50, 75])
    print(f"  {len(sites)} farms: speed {mid:.2f} of the finer run's in the median (quartiles "
          f"{lo:.2f}, {hi:.2f}), r of ln speed {np.corrcoef(np.log(ours), np.log(theirs))[0, 1]:.2f}, "
          f"vectors {np.median(apart / theirs):.2f} of its mean speed apart, "
          f"{deep(run):.1f} m deep for {deep(finer):.1f}")


def main():
    pair = lambda text: tuple(float(v) for v in text.split(","))
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("finer")
    parser.add_argument("runs", nargs="+", metavar="[name=]run")
    parser.add_argument("--origin", type=pair, required=True, help="lat,lon of mesh.origin")
    parser.add_argument("--farms", required=True, help="a soundings file of the farms' surveys")
    parser.add_argument("--hours", type=pair, default=(4.0, 16.0), help="first,last (4,16)")
    args = parser.parse_args()

    finer = Snap(args.finer)
    first, last = (3600 * h for h in args.hours)
    times = [round(finer.time(k)) for k in range(finer.n_frames)]
    times = [t for t in times if first - 1 <= t <= last + 1]
    if not times:
        sys.exit(f"{args.finer}: no frame in hours {args.hours[0]:g} to {args.hours[1]:g}")
    xy = node_xy(finer).reshape(-1, 2)
    box = (*np.sort(xy[:, 0])[[0, -1]], *np.sort(xy[:, 1])[[0, -1]])
    sites = farm_sites(args.farms, args.origin)
    reference = Run(args.finer, times, box, sites)
    print(f"{len(times)} frames, {times[0] / 3600:g} to {times[-1] / 3600:g} h")
    for spec in args.runs:
        name, _, path = spec.rpartition("=")
        compare(name or path, Run(path, times, box, sites), reference)


if __name__ == "__main__":
    main()
