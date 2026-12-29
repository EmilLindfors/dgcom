#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""Runs of a coast against one on a finer mesh: the depth-mean current in blocks over the
box and at the farms.

    uv run scripts/run_against_finer.py <finer.dgsnap> [<name>=]<run.dgsnap>[@<bed.dgsnap>]... \
        --farms data/froya_farm_soundings.csv [--hours 4,16] [--within 63.82,8.55,6]

The finer run is the same case on `scripts/refine_mesh.py`'s mesh. The runs, 2D or 3D,
may have other meshes and beds than each other. They need the finer run's place on the
Earth, and a frame at the instant of each of its frames (from the first of `--hours`, on
its own time, to the last): by the runs' clocks, so a run may start later than it.

`--within lat,lon,km` judges only what is that near to the point, by the middles of the
blocks and the farms' positions. A cut-out (`[mesh.patch]`, `docs/patches.md`) is judged
so, well inside its cut; without it a run needs the finer run's box.

- *Blocks* (1.5 km and 30 % water, at least 4.5 km from the box's sides if not `--within`
  a circle): how far
  the transport per width and the current (transport over water) are off the finer
  run's, RMS over blocks and frames as a share of the finer run's own RMS, in all and
  by the block's mean depth.
- *Farms* (the sites of a soundings file with `kind` = `survey`, the 150 m round their
  stations' mean position: a farm's frame): the mean speed over the finer run's, the
  correlation of the speeds' logarithms, the RMS distance of the mean velocities, and the
  depth. Not at one point: over 100 m the mean speed can change by a factor of three
  (`notes/farm.md`, "What a mesh costs at a farm").

A 3D run on two beds (`[bathymetry.slopes_3d] layers_only`) writes the layers' bed and
their speeds, which are not the depth-mean flow's. `<run.dgsnap>@<other.dgsnap>` takes its
transport over the bed of another run on the same mesh, whose bed is the flow's own (one
with `slopes_3d = false`; their shores differ in a few nodes).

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
FOOTPRINT = [(x, y) for x in range(-150, 151, 75) for y in range(-150, 151, 75) if x * x + y * y <= 150**2]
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


def instants(s):
    """The frames' times (s): Unix time where the run has a clock, else its own."""
    start = np.nan_to_num(s.clock)
    return [round(start + s.time(k)) for k in range(s.n_frames)]


def bed_of(path, s):
    """The bed of the run at `path` at the nodes of `s`, a run on the same mesh; an element
    that only `s` keeps (its water is a shore's) has its own."""
    other = Snap(path)
    corners = lambda r: [tuple(q) for q in r.verts[r.quads].round(2).reshape(-1, 8)]
    at = {q: k for k, q in enumerate(corners(other))}
    found = np.array([at.get(q, -1) for q in corners(s)])
    if (found < 0).mean() > 0.05:
        sys.exit(f"{path}: another mesh")
    return np.where(found[:, None] < 0, s.bed, other.bed[found]).astype(float)


class Run:
    """A run's currents at the farms and in blocks over `box`."""

    def __init__(self, path, times, box, sites, within):
        path, _, flow_bed = path.partition("@")
        s = Snap(path)
        at = {t: k for k, t in enumerate(instants(s))}
        missing = [t for t in times if t not in at]
        if missing:
            sys.exit(f"{path}: no frame {(missing[0] - times[0]) / 3600:.2f} h after the first compared")
        nodes = lambda k, name: s.surface(k, name).astype(float).reshape(-1, s.np_)
        bed = s.bed.reshape(-1, s.np_).astype(float)
        velocity = np.array([[nodes(at[t], c) for c in "uv"] for t in times])
        eta = np.array([nodes(at[t], "eta") for t in times])
        water = np.maximum(eta - bed, 0)
        if flow_bed:  # the layers' transport over the flow's bed
            bed, layers = bed_of(flow_bed, s), water
            water = np.maximum(eta - bed, 0)
            velocity *= (layers / np.maximum(water, 0.3))[:, None]

        self.farms = {}  # site: (depth, mean velocity [frame, component], mean speed)
        for site, (x, y) in sites.items():
            found = [f for f in (probe(s, x + dx, y + dy) for dx, dy in FOOTPRINT) if f]
            if found:
                depth = np.mean([-weights @ bed[element] for element, weights in found])
                u = np.stack([velocity[:, :, element] @ weights for element, weights in found])
                self.farms[site] = (depth, u.mean(0), np.hypot(u[..., 0], u[..., 1]).mean())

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
        if within:
            x, y, radius = within
            inside = np.hypot(west + (gx + 0.5) * BLOCK - x, south + (gy + 0.5) * BLOCK - y) < radius
        else:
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
    speed = lambda r: np.array([r.farms[k][2] for k in sites])
    deep = lambda r: np.median([r.farms[k][0] for k in sites])
    ours, theirs = speed(run), speed(finer)
    apart = np.array([rms(run.farms[k][1] - finer.farms[k][1]) * 2**0.5 for k in sites])
    lo, mid, hi = np.percentile(ours / theirs, [25, 50, 75])
    print(f"  {len(sites)} farms: speed {mid:.2f} of the finer run's in the median (quartiles "
          f"{lo:.2f}, {hi:.2f}), r of ln speed {np.corrcoef(np.log(ours), np.log(theirs))[0, 1]:.2f}, "
          f"vectors {np.median(apart / theirs):.2f} of its mean speed apart, "
          f"{deep(run):.1f} m deep for {deep(finer):.1f}")


def main():
    numbers = lambda text: tuple(float(v) for v in text.split(","))
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("finer")
    parser.add_argument("runs", nargs="+", metavar="[name=]run[@bed]")
    parser.add_argument("--farms", required=True, help="a soundings file of the farms' surveys")
    parser.add_argument("--hours", type=numbers, default=(4.0, 16.0),
                        help="first,last of the finer run's time (4,16)")
    parser.add_argument("--within", type=numbers, help="lat,lon,km: judge only this circle")
    args = parser.parse_args()

    finer = Snap(args.finer.partition("@")[0])
    first, last = (3600 * h for h in args.hours)
    start = np.nan_to_num(finer.clock)
    times = [t for t in instants(finer) if first - 1 <= t - start <= last + 1]
    if not times:
        sys.exit(f"{args.finer}: no frame in hours {args.hours[0]:g} to {args.hours[1]:g}")
    xy = node_xy(finer).reshape(-1, 2)
    box = (*np.sort(xy[:, 0])[[0, -1]], *np.sort(xy[:, 1])[[0, -1]])
    sites, within = farm_sites(args.farms, finer.origin()), None
    if args.within:
        lat, lon, km = args.within
        x, y = local_xy(lat, lon, *finer.origin())
        within = x, y, 1e3 * km
        sites = {k: p for k, p in sites.items() if np.hypot(p[0] - x, p[1] - y) < 1e3 * km}
    reference = Run(args.finer, times, box, sites, within)
    print(f"{len(times)} frames, {(times[0] - start) / 3600:g} to {(times[-1] - start) / 3600:g} h")
    for spec in args.runs:
        name, _, path = spec.rpartition("=")
        compare(name or path, Run(path, times, box, sites, within), reference)


if __name__ == "__main__":
    main()
