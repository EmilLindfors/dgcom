#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# ///
"""The site film's shots of the model itself, recorded in dgcom's viewer
(`viz/`, `dg-viz --record`): what the run is, before the Blender shots show
what it means at the farm.

usage: uv run scripts/blender/promo_viewer.py VIEWER PARENT_RUN BOX_RUN BOX_OPEN_RUN FRAMES_DIR
           [shots=model,pens] [fps=25] [size=1920x1080]

VIEWER is the viewer's executable (`viz/target/release/dg-viz.exe`), run
from its own directory (`viz/`, where it finds its assets and the default
terrain). Each RUN directory holds a 3D run's snapshot file
(`*.dgsnap`; the parent's region file is passed over), `case.resolved.toml`
(its start) and `station_points.csv` (its farm). FRAMES_DIR gets a
directory per shot laid out as `promo.py`'s (`pens/pens_0001.png`…, with
`pens.json`: each frame's UTC), so `promo_video.py` cuts them in with the
rest; the camera path is kept beside them (`pens.cam`).

The shots:
- model: the run of the sound (the parent: 22 × 19 km, nested in
  NorKyst-800) with its mesh (X) and the pen box's in orange (`--mesh-of`),
  from the whole domain down to the farm, 12:00 to 12:30 UTC;
- pens: the pen box nested in it, from above at the same view and time,
  through the ebb to 17:00 UTC, with the pen panel (E: the north-west pen's
  inflow, flushing time, speeds inside, around and without the farm).

Both show the surface layer's current on a fixed 0–1 m/s scale. The first
3 s of each recording hold while the scene (and the pen panel's series)
load, and are dropped. Between keys the viewer runs the model time linearly
and the view on a cubic (`viz/src/record.rs`), so each frame's UTC here is
the same linear map.
"""

import csv
import json
import os
import shutil
import subprocess
import sys
import tomllib
from datetime import datetime, timedelta
from pathlib import Path

HOLD = 3.0  # s at the start of a recording, dropped: the scene loading
COMMON = ["--vz", "1", "--sheet", "off", "--layer", "surface", "--water-alpha", "0.7", "--minimap", "off", "--scale-max", "1.0"]

# The pen shot's view, relative to the farm (km): the box left of the pen
# panel (the right 38 % of the frame below its middle). The model shot ends
# on it, so the two cross-fade at the same view and time.
PEN_VIEW = (0.30, 0.02, 1.35, 0.0, 82.0)  # dx, dy, distance km, bearing, pitch


def run_files(run):
    run = Path(run)
    snap = next(p for p in sorted(run.glob("*.dgsnap")) if not p.stem.endswith("_pen"))
    start = tomllib.loads((run / "case.resolved.toml").read_text())["run"]["start"]
    start = datetime.fromisoformat(start)
    with open(run / "station_points.csv", newline="") as f:
        farm = next(r for r in csv.DictReader(f) if r["station"] == "farm")
    return snap, start, (float(farm["x_m"]) / 1e3, float(farm["y_m"]) / 1e3)


def model_h(start, hhmm):
    """Hours from the run's start to HH:MM UTC on 24 Aug 2025."""
    t = datetime.fromisoformat(f"2025-08-24T{hhmm}:00+00:00")
    return (t - start).total_seconds() / 3600


def keys_model(start, farm):
    """The run of the sound: the whole domain held, then down to the pens."""
    fx, fy = farm
    dx, dy, dist, bearing, pitch = PEN_VIEW
    t0, t1 = model_h(start, "12:00"), model_h(start, "12:30")
    m = lambda s: t0 + (t1 - t0) * max(s - HOLD, 0.0) / 10.0
    return [
        (0.0, m(0.0), 0.0, 0.0, 25.0, 0.0, 88.0),
        (HOLD, m(HOLD), 0.0, 0.0, 25.0, 0.0, 88.0),
        (HOLD + 2.0, m(HOLD + 2.0), 0.02, 0.05, 20.0, 0.0, 87.0),
        (HOLD + 10.0, t1, fx + dx, fy + dy, dist, bearing, pitch),
    ]


def keys_pens(start, farm):
    """The pen box at the model shot's last view, then nearer the pens
    through the ebb, the farm kept above the caption."""
    fx, fy = farm
    dx, dy, dist, bearing, pitch = PEN_VIEW
    t0, t1 = model_h(start, "12:30"), model_h(start, "17:00")
    return [
        (0.0, t0, fx + dx, fy + dy, dist, bearing, pitch),
        (HOLD, t0, fx + dx, fy + dy, dist, bearing, pitch),
        (HOLD + 14.0, t1, fx + 0.17, fy - 0.05, 0.85, 12.0, 80.0),
    ]


def camera_text(keys, title):
    lines = [f"# {title}", "# video_s  model_h  kind  X_km  Y_km  DIST_km  BEARING  PITCH"]
    lines += [f"{s:<6g} {h:.4f}  orbit  {x:.4f}  {y:.4f}  {d:g}  {b:g}  {p:g}" for s, h, x, y, d, b, p in keys]
    return "\n".join(lines) + "\n"


def record(viewer, name, snap, extra, keys, title, start, out, fps, size):
    shot = out / name
    raw = shot / "raw"
    shutil.rmtree(shot, ignore_errors=True)
    raw.mkdir(parents=True)
    cam = shot / f"{name}.cam"
    cam.write_text(camera_text(keys, title))
    viewer = Path(viewer).resolve()
    crate = next(d for d in viewer.parents if (d / "Cargo.toml").exists())
    cmd = [str(viewer), "--replay", str(Path(snap).resolve()), *extra, *COMMON, "--fps", f"{fps:g}", "--size", size, "--record", str(raw.resolve()), "--camera", str(cam.resolve())]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=crate, check=True, env={**os.environ, "RUST_LOG": "error"})
    # drop the hold; number from 1 as promo.py's shots, each frame's UTC
    # from the path's model time (linear between keys)
    frames = sorted(raw.glob("frame_*.png"))
    first = round(HOLD * fps)
    meta = []
    for k, path in enumerate(frames[first:], start=1):
        s = (first + k - 1) / fps
        i = max(j for j in range(len(keys) - 1) if keys[j][0] <= s) if s < keys[-1][0] else len(keys) - 2
        (s0, h0, *_), (s1, h1, *_) = keys[i], keys[i + 1]
        h = h0 + (h1 - h0) * min(max((s - s0) / (s1 - s0), 0.0), 1.0)
        path.rename(shot / f"{name}_{k:04d}.png")
        meta.append({"frame": k, "utc": (start + timedelta(hours=h)).isoformat(), "model_h": round(h, 5)})
    shutil.rmtree(raw)
    (shot / f"{name}.json").write_text(json.dumps({"shot": name, "fps": fps, "source": str(snap), "frames": meta}, indent=1))
    print(f"{name}: {len(meta)} frames, {meta[0]['utc']} to {meta[-1]['utc']}", flush=True)


def main(argv):
    flags = [a for a in argv if "=" not in a]
    opts = dict(a.split("=", 1) for a in argv if "=" in a)
    viewer, parent, box, box_open, out = flags
    out = Path(out)
    fps = float(opts.get("fps", 25))
    size = opts.get("size", "1920x1080")
    shots = opts.get("shots", "model,pens").split(",")
    p_snap, p_start, p_farm = run_files(parent)
    b_snap, b_start, b_farm = run_files(box)
    o_snap, _, _ = run_files(box_open)
    if "model" in shots:
        extra = ["--station", "farm", "--mesh-of", str(Path(b_snap).resolve()), "--ui", "off"]
        record(viewer, "model", p_snap, extra, keys_model(p_start, p_farm), "The run of the sound with its mesh and the pen box's, down to the pens", p_start, out, fps, size)
    if "pens" in shots:
        # the still sea around the box out to its own width each side, where
        # the view reaches past it
        extra = ["--station", "pen", "--pen-open", str(Path(o_snap).resolve()), "--ui", "legend", "--terrain-margin", "1.0"]
        record(viewer, "pens", b_snap, extra, keys_pens(b_start, b_farm), "The pen box from above through the ebb, with the pen panel", b_start, out, fps, size)


if __name__ == "__main__":
    main(sys.argv[1:])
