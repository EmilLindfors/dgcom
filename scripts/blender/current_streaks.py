#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pillow"]
# ///
"""A run's surface current as streaks over the farm's picture: particles
carried by the current near the surface, each drawn as a short trail, for
`salmon_farm.py`'s `build_streaks` (a mesh of the trails moved by a PC2 point
cache, as the nets are).

usage: uv run scripts/blender/current_streaks.py SITE_DIR OUT_DIR FIELD_DIR [FIELD_DIR…]
           [from_utc=2025-08-24T09:00] [to_utc=2025-08-24T17:00] [frames=300]
           [fps=25] [particles=6000] [trail=12] [flow_speedup=250]
           [life=2.5] [region=x0,y0,x1,y1] [smooth_min=20] [seed=1] [preview=FRAME,FRAME…]

Each FIELD_DIR is `pen_currents … field=` output (`field.json`,
`field_u.npy`, `field_v.npy`); where several cover a point the first wins
(the pen box nested in its parent: box first). Grids are mapped to the site's
metres (`site.json`: east and north of the frame's centre) through their
corners' longitude and latitude, and their frames to UTC through each run's
clock (`epoch_unix`), linear in time between frames.

Two clocks, as in flow maps: the picture's model time runs from `from_utc`
to `to_utc` over `frames` video frames (the tide's pace); the particles move
in the current of the frame's moment at `flow_speedup` times its speed
(`flow_speedup / fps` seconds of flow per video frame), so a trail of
`trail` frames is `speed · trail · flow_speedup / fps` metres long: its
length is the speed. A particle lives `life` s of video (±40 %), is born at
a random wet point of `region` (site metres; default: the fields' common
extent), and dies where the current is not known (land, outside the fields)
or at the end of its life; its trail then shrinks to its head, so nothing
pops.

The current, averaged in time. The pen box's current swings by a third of
its speed within 10 minutes (eddies; `notes/farm.md`, "The pen's current in
time"), against 0.024 m/s per 10 minutes from the tide. At a time-lapse's
3,600× each swing plays in a sixth of a second and the streaks shimmer.
With `smooth_min` (σ in minutes; 0 for the instants) each moment's current
is the Gaussian mean of the grid's frames, linear between them (each
frame's weight its hat function against the Gaussian, so the parent's
hourly frames blend without kinks), over the points wet at that moment: a
plain mean of the velocity, as the streaks draw the current (the nets take
the mean of their drag, `net_motion.py`).

Written to OUT_DIR: `streaks.pc2` (the trails' vertices per video frame,
`particles × trail` points, z 0), `streaks.json` (counts, the clocks, each
frame's UTC and the mean speed) and, with `preview=`, a PNG per listed frame
drawn in plan.
"""

import json
import struct
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


class Field:
    """One `pen_currents … field=` grid in site metres, its frames in Unix
    time."""

    def __init__(self, directory, site, smooth_s=0.0):
        d = Path(directory)
        meta = json.loads((d / "field.json").read_text())
        self.u = np.load(d / "field_u.npy")  # [frame][j][i]
        self.v = np.load(d / "field_v.npy")
        lon0, lat0 = site["origin_lonlat"]
        mx, my = site["metres_per_degree"]
        to_site = lambda p: np.array([(p[0] - lon0) * mx, (p[1] - lat0) * my])  # noqa: E731
        self.p0 = to_site(meta["origin"])
        nx, ny = meta["nx"], meta["ny"]
        self.ei = (to_site(meta["east"]) - self.p0) / (nx - 1)  # one step in i
        self.ej = (to_site(meta["north"]) - self.p0) / (ny - 1)
        self.inv = np.linalg.inv(np.column_stack([self.ei, self.ej]))
        self.nx, self.ny = nx, ny
        self.unix = meta["epoch_unix"] + np.array(meta["times"], float)
        self.smooth_s = smooth_s
        self._weights = {}

    def extent(self):
        corners = [self.p0, self.p0 + (self.nx - 1) * self.ei, self.p0 + (self.ny - 1) * self.ej]
        corners.append(corners[1] + corners[2] - self.p0)
        c = np.array(corners)
        return c.min(0), c.max(0)

    def covers(self, unix):
        return self.unix[0] <= unix <= self.unix[-1]

    def time_weights(self, unix):
        """[(frame, weight)] of the current at `unix`: the Gaussian mean
        (σ = `smooth_s`) of the frames' linear interpolation, so each frame
        weighs its hat function against the Gaussian; within the record,
        normalised."""
        if unix not in self._weights:
            sig = self.smooth_s
            step = min(sig, np.diff(self.unix).min()) / 20
            t = np.arange(max(unix - 4 * sig, self.unix[0]), min(unix + 4 * sig, self.unix[-1]) + step, step)
            t = t[t <= self.unix[-1]]
            k = np.interp(t, self.unix, np.arange(len(self.unix)))
            k0 = np.minimum(k.astype(int), len(self.unix) - 2)
            g = np.exp(-0.5 * ((t - unix) / sig) ** 2)
            w = np.zeros(len(self.unix))
            np.add.at(w, k0, g * (1 - (k - k0)))
            np.add.at(w, k0 + 1, g * (k - k0))
            w /= w.sum()
            self._weights[unix] = [(int(i), float(w[i])) for i in np.flatnonzero(w > 1e-4)]
        return self._weights[unix]

    def sample(self, P, unix):
        """(u, v) at site points P (n, 2) at Unix time `unix`; NaN where the
        grid has no water at any of the four nodes around a point. With
        `smooth_s`, the mean in time over the frames where those nodes are
        wet, where they are wet at `unix`."""
        out = self._at(P, self._frames_at(unix))
        if self.smooth_s <= 0:
            return out
        num = np.zeros_like(out)
        den = np.zeros(len(P))
        for frame, wt in self.time_weights(unix):
            q = self._at(P, [(frame, 1.0)])
            ok = ~np.isnan(q[:, 0])
            num[ok] += wt * q[ok]
            den[ok] += wt
        wet = ~np.isnan(out[:, 0])
        out[wet] = num[wet] / den[wet, None]
        return out

    def _frames_at(self, unix):
        k = np.interp(unix, self.unix, np.arange(len(self.unix)))
        k0 = min(int(k), len(self.unix) - 2)
        return [(k0, 1 - (k - k0)), (k0 + 1, k - k0)]

    def _at(self, P, frames):
        ij = (P - self.p0) @ self.inv.T
        i, j = ij[:, 0], ij[:, 1]
        inside = (i >= 0) & (j >= 0) & (i < self.nx - 1) & (j < self.ny - 1)
        i0 = np.clip(np.floor(i).astype(int), 0, self.nx - 2)
        j0 = np.clip(np.floor(j).astype(int), 0, self.ny - 2)
        fi, fj = i - i0, j - j0
        out = np.full((len(P), 2), np.nan)
        for comp, arr in enumerate((self.u, self.v)):
            val = 0.0
            for frame, wt in frames:
                g = arr[frame]
                q = g[j0, i0] * (1 - fi) * (1 - fj) + g[j0, i0 + 1] * fi * (1 - fj) + g[j0 + 1, i0] * (1 - fi) * fj + g[j0 + 1, i0 + 1] * fi * fj
                val = val + wt * q
            out[:, comp] = np.where(inside, val, np.nan)
        return out


class Fields:
    def __init__(self, dirs, site, smooth_s=0.0):
        self.fields = [Field(d, site, smooth_s) for d in dirs]

    def sample(self, P, unix):
        out = np.full((len(P), 2), np.nan)
        for f in self.fields:
            if not f.covers(unix):
                continue
            todo = np.isnan(out[:, 0])
            if not todo.any():
                break
            out[todo] = f.sample(P[todo], unix)
        return out

    def extent(self):
        lo, hi = zip(*(f.extent() for f in self.fields))
        return np.min(lo, axis=0), np.max(hi, axis=0)


def write_pc2(path, frames, start=1.0, sampling=1.0):
    """`frames` (n_samples, n_points, 3) as a PC2 point cache."""
    frames = np.asarray(frames, np.float32)
    n_samples, n_points, _ = frames.shape
    with open(path, "wb") as f:
        f.write(struct.pack("<12sIIffI", b"POINTCACHE2\0", 1, n_points, start, sampling, n_samples))
        f.write(frames.tobytes())


def run(site_dir, out_dir, field_dirs, from_utc, to_utc, frames=300, fps=25, particles=6000, trail=12, flow_speedup=250.0, life=2.5, region=None, smooth_min=20.0, seed=1, preview=()):
    site = json.loads((Path(site_dir) / "site.json").read_text())
    fields = Fields(field_dirs, site, 60.0 * smooth_min)
    lo, hi = fields.extent()
    if region is not None:
        lo, hi = np.maximum(lo, region[:2]), np.minimum(hi, region[2:])
    t0 = datetime.fromisoformat(from_utc).replace(tzinfo=timezone.utc).timestamp()
    t1 = datetime.fromisoformat(to_utc).replace(tzinfo=timezone.utc).timestamp()
    rng = np.random.default_rng(seed)
    dt = flow_speedup / fps  # s of flow per video frame
    life_frames = life * fps

    def spawn(n, unix):
        """n wet points of the region (rejection sampling)."""
        out = np.empty((0, 2))
        for _ in range(50):
            P = lo + rng.random((4 * n, 2)) * (hi - lo)
            ok = ~np.isnan(fields.sample(P, unix)[:, 0])
            out = np.vstack([out, P[ok]])
            if len(out) >= n:
                return out[:n]
        raise RuntimeError("no water in the region")

    hist = np.empty((particles, trail, 2))
    first = spawn(particles, t0)
    hist[:] = first[:, None, :]
    # random ages, so they do not die together; a particle dying freezes its
    # head and lets its tail catch up over `trail` frames
    lifetime = life_frames * rng.uniform(0.6, 1.4, particles)
    age = rng.uniform(0, 1, particles) * lifetime
    dying = np.full(particles, -1)  # frames left of the shrink, −1 while alive
    out = np.empty((frames, particles * trail, 3), np.float32)
    meta_frames = []
    for f in range(frames):
        unix = t0 + (t1 - t0) * f / max(frames - 1, 1)
        head = hist[:, 0].copy()
        alive = dying < 0
        # midpoint rule in the frame's current
        v1 = fields.sample(head[alive], unix)
        mid = head[alive] + 0.5 * dt * v1
        v2 = fields.sample(mid, unix)
        new = head[alive] + dt * v2
        lost = np.isnan(new[:, 0])
        new[lost] = head[alive][lost]
        idx = np.flatnonzero(alive)
        # a particle that leaves the water or ends its life starts dying
        age[idx] += 1
        end = lost | (age[idx] >= lifetime[idx])
        dying[idx[end]] = trail
        head[idx] = new
        hist[:, 1:] = hist[:, :-1].copy()
        hist[:, 0] = head
        # the dying: their head stays; when the tail has caught up, reborn
        d = dying >= 0
        dying[d] -= 1
        reborn = np.flatnonzero(dying == 0)
        if len(reborn):
            P = spawn(len(reborn), unix)
            hist[reborn] = P[:, None, :]
            age[reborn] = 0
            lifetime[reborn] = life_frames * rng.uniform(0.6, 1.4, len(reborn))
            dying[reborn] = -1
        out[f, :, :2] = hist.reshape(-1, 2)
        out[f, :, 2] = 0.0
        speed = np.linalg.norm(v2[~lost], axis=1) if (~lost).any() else np.array([0.0])
        meta_frames.append({"frame": f + 1, "utc": datetime.fromtimestamp(unix, timezone.utc).isoformat(), "mean_speed": round(float(speed.mean()), 4)})
        if f + 1 in preview:
            draw_preview(Path(out_dir) / f"preview_{f + 1:04d}.png", hist, site, lo, hi, unix)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_pc2(out_dir / "streaks.pc2", out)
    meta = {
        "particles": particles,
        "trail": trail,
        "frames": frames,
        "fps": fps,
        "flow_speedup": flow_speedup,
        "smooth_min": smooth_min,
        "from_utc": from_utc,
        "to_utc": to_utc,
        "region": [*map(float, lo), *map(float, hi)],
        "per_frame": meta_frames,
    }
    (out_dir / "streaks.json").write_text(json.dumps(meta, indent=1))
    return meta


def draw_preview(path, hist, site, lo, hi, unix):
    from PIL import Image, ImageDraw

    W = 1000
    H = int(W * (hi[1] - lo[1]) / (hi[0] - lo[0]))
    img = Image.new("RGB", (W, H), (12, 30, 40))
    d = ImageDraw.Draw(img)
    to_px = lambda p: ((p[0] - lo[0]) / (hi[0] - lo[0]) * W, (hi[1] - p[1]) / (hi[1] - lo[1]) * H)  # noqa: E731
    for c in site["cages"]:
        x, y = to_px(c["centre"])
        r = 25.5 / (hi[0] - lo[0]) * W
        d.ellipse([x - r, y - r, x + r, y + r], outline=(200, 200, 200))
    for tr in hist:
        pts = [to_px(p) for p in tr]
        d.line(pts, fill=(220, 240, 255), width=1)
    d.text((10, 10), datetime.fromtimestamp(unix, timezone.utc).strftime("%H:%M UTC"), fill=(255, 255, 255))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def main(argv):
    flags = [a for a in argv if "=" not in a]
    opts = dict(a.split("=", 1) for a in argv if "=" in a)
    site_dir, out_dir, *field_dirs = flags
    region = None
    if "region" in opts:
        region = np.array([float(x) for x in opts["region"].split(",")])
    meta = run(
        site_dir,
        out_dir,
        field_dirs,
        opts.get("from_utc", "2025-08-24T09:00"),
        opts.get("to_utc", "2025-08-24T17:00"),
        frames=int(opts.get("frames", 300)),
        fps=int(opts.get("fps", 25)),
        particles=int(opts.get("particles", 6000)),
        trail=int(opts.get("trail", 12)),
        flow_speedup=float(opts.get("flow_speedup", 250)),
        life=float(opts.get("life", 2.5)),
        region=region,
        smooth_min=float(opts.get("smooth_min", 20.0)),
        seed=int(opts.get("seed", 1)),
        preview=tuple(int(x) for x in opts.get("preview", "").split(",") if x),
    )
    speeds = [f["mean_speed"] for f in meta["per_frame"]]
    print(f"{meta['particles']} particles × {meta['trail']} over {meta['frames']} frames; mean speed {min(speeds):.3f}–{max(speeds):.3f} m/s")


if __name__ == "__main__":
    main(sys.argv[1:])
