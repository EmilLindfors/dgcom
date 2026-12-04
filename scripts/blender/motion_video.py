#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pillow", "imageio-ffmpeg"]
# ///
"""The nets in motion as a video: the Blender frames (`salmon_farm.py`'s
`render_animation`) with what moves them written over them.

usage: uv run scripts/blender/motion_video.py FRAMES_DIR MOTION_DIR SITE_DIR OUT.mp4
           [cam=nets] [utc_offset=2] [note=...]

FRAMES_DIR holds `<cam>_0001.png`… and `camera.json` (where the camera is and
where its pens fall in the picture), MOTION_DIR `motion.json`
(`net_motion.py`), SITE_DIR `site.json` and `terrain.npz`.

Over each frame: the local time and the tide (a line over the run's window,
the frame marked); a plan of the farm with each pen's current (mean over the
net's depth, an arrow) and the volume its net has lost (one-hue sequential
blue, stepped for a dark panel: lighter is more lost), the camera's view, the
island's shore; and at each pen in the picture its number and the volume it
keeps. Colours: the dataviz skill's dark-surface tokens (surface `#191919`,
text `#efefef`/`#9c9c9c`, the blue ramp).
"""

import json
import math
import sys
from datetime import datetime, timedelta
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SURFACE = (25, 25, 25)
TEXT = (239, 239, 239)
TEXT2 = (156, 156, 156)
GRID = (64, 64, 64)
LAND = (58, 62, 54)
# the sequential blue ramp, dark (nothing lost) to light (most lost) on the
# dark panel
RAMP = ["#0e3d7e", "#0f4a96", "#1757ac", "#1b64be", "#2370cd", "#257de0", "#338ced", "#519ced", "#6aabf1", "#84b9f3", "#9dc8f7", "#b6d5f8", "#cce3fd"]
LOSS_MAX = 0.40  # the ramp's top: 40 % of the volume lost


def _hex(h):
    return tuple(int(h[i : i + 2], 16) for i in (1, 3, 5))


def ramp(x):
    """The ramp at x in [0, 1], linear between its steps."""
    x = min(max(x, 0.0), 1.0) * (len(RAMP) - 1)
    i = min(int(x), len(RAMP) - 2)
    a, b = np.array(_hex(RAMP[i])), np.array(_hex(RAMP[i + 1]))
    return tuple(int(round(v)) for v in a + (b - a) * (x - i))


def averaged(motion):
    """How the nets' currents were averaged in time (`net_motion.py`'s
    `smooth_min`), for a caption: the Gaussian's width as the boxcar's of
    the same area, σ√(2π); empty for the run's instants."""
    sigma = motion.get("smooth_min", 0.0)
    return f", averaged over {sigma * math.sqrt(2 * math.pi):.0f} minutes" if sigma > 0 else ""


def font(size, bold=False):
    for name in (("segoeuib.ttf" if bold else "segoeui.ttf"), "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def arrow(draw, start, end, colour, width=2, head=7):
    draw.line([start, end], fill=colour, width=width)
    dx, dy = end[0] - start[0], end[1] - start[1]
    n = math.hypot(dx, dy)
    if n < 1:
        return
    ux, uy = dx / n, dy / n
    h = min(head, 0.6 * n)
    left = (end[0] - h * ux + 0.55 * h * uy, end[1] - h * uy - 0.55 * h * ux)
    right = (end[0] - h * ux - 0.55 * h * uy, end[1] - h * uy + 0.55 * h * ux)
    draw.polygon([end, left, right], fill=colour)


class Overlay:
    def __init__(self, motion, site, terrain, camera, size, utc_offset=2.0, note=None):
        self.m, self.site, self.cam = motion, site, camera
        self.W, self.H = size
        s = self.H / 720
        self.s = s
        self.f_big, self.f, self.f_small = font(int(26 * s), True), font(int(17 * s)), font(int(14 * s))
        self.f_bold = font(int(17 * s), True)
        self.utc_offset = utc_offset
        self.note = note
        fr = motion["frames"]
        self.sample_frames = np.array([f["frame"] for f in fr], float)
        self.eta = np.array([np.mean(f["eta"]) for f in fr])
        self.vol = np.array([f["volume"] for f in fr])
        self.cur = np.array([f["current"] for f in fr])
        self.t = np.array([f["t"] for f in fr])
        self.utc0 = datetime.fromisoformat(fr[0]["utc"]) if fr[0]["utc"] else None
        # the plan: its extent (m) and the land under it
        cages = np.array([c["centre"] for c in site["cages"]])
        self.cages = cages
        self.ext = (cages[:, 0].min() - 215, cages[:, 0].max() + 95, cages[:, 1].min() - 95, cages[:, 1].max() + 95)
        self.map_w = int(190 * s)
        x0, x1, y0, y1 = self.ext
        self.map_h = int(self.map_w * (y1 - y0) / (x1 - x0))
        # bottom right, over the sea bed
        self.map_xy = (self.W - self.map_w - int(24 * s), self.H - int(24 * s) - int(64 * s) - self.map_h)
        t = terrain
        xs = np.linspace(x0, x1, self.map_w)
        ys = np.linspace(y1, y0, self.map_h)
        c = ((xs - float(t["near_x0"])) / float(t["near_res"])).astype(int)
        r = ((ys - float(t["near_y0"])) / float(t["near_res"])).astype(int)
        near = t["near"]
        c = np.clip(c, 0, near.shape[1] - 1)
        r = np.clip(r, 0, near.shape[0] - 1)
        self.land = near[r[:, None], c[None, :]] > 0

    def at(self, frame):
        """The motion's figures at video frame `frame`, linear between samples."""
        k = np.interp(frame, self.sample_frames, np.arange(len(self.sample_frames)))
        i = min(int(k), len(self.sample_frames) - 2)
        w = k - i
        lerp = lambda a: (1 - w) * a[i] + w * a[i + 1]  # noqa: E731
        return lerp(self.t), lerp(self.eta), lerp(self.vol), lerp(self.cur)

    def to_map(self, x, y):
        x0, x1, y0, y1 = self.ext
        mx, my = self.map_xy
        return (mx + (x - x0) / (x1 - x0) * self.map_w, my + (y1 - y) / (y1 - y0) * self.map_h)

    def panel(self, draw, box):
        draw.rounded_rectangle(box, radius=int(8 * self.s), fill=SURFACE + (205,))

    def draw(self, img, frame):
        s = self.s
        t, eta, vol, cur = self.at(frame)
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)

        # time and tide, top left
        pad = int(14 * s)
        bx, by = int(24 * s), int(24 * s)
        bw, bh = int(330 * s), int(150 * s)
        self.panel(d, (bx, by, bx + bw, by + bh))
        if self.utc0:
            local = self.utc0 + timedelta(seconds=t - self.t[0]) + timedelta(hours=self.utc_offset)
            d.text((bx + pad, by + pad), local.strftime("%H:%M"), font=self.f_big, fill=TEXT)
            d.text((bx + pad + int(80 * s), by + pad + int(8 * s)), local.strftime("%a %d %b %Y") + f", UTC+{self.utc_offset:g}", font=self.f_small, fill=TEXT2)
        d.text((bx + pad, by + pad + int(36 * s)), f"Tide {eta:+.2f} m", font=self.f_bold, fill=TEXT)
        # the tide's line over the window
        cx0, cy0 = bx + pad, by + int(86 * s)
        cw, ch = bw - 2 * pad, int(50 * s)
        lo, hi = self.eta.min(), self.eta.max()
        py = lambda e: cy0 + ch - (e - lo) / (hi - lo) * ch  # noqa: E731
        px = lambda tt: cx0 + (tt - self.t[0]) / (self.t[-1] - self.t[0]) * cw  # noqa: E731
        d.line([(cx0, py(0.0)), (cx0 + cw, py(0.0))], fill=GRID, width=1)
        d.line([(px(a), py(b)) for a, b in zip(self.t, self.eta)], fill=_hex(RAMP[6]), width=2)
        d.ellipse([px(t) - 5 * s, py(eta) - 5 * s, px(t) + 5 * s, py(eta) + 5 * s], fill=TEXT, outline=SURFACE + (255,), width=2)
        d.text((cx0 + cw, py(0.0) - int(2 * s)), "MSL", font=self.f_small, fill=TEXT2, anchor="rb")

        # the plan, top right
        mx, my = self.map_xy
        top = my - int(30 * s)
        self.panel(d, (mx - pad, top - pad + int(6 * s), mx + self.map_w + pad, my + self.map_h + int(64 * s)))
        d.text((mx, top), "The farm from above", font=self.f_bold, fill=TEXT)
        land = np.zeros((self.map_h, self.map_w, 4), np.uint8)
        land[self.land] = LAND + (255,)
        layer.alpha_composite(Image.fromarray(land, "RGBA"), (int(mx), int(my)))
        # the camera's view
        cam = self.cam
        cxy = self.to_map(*cam["location"][:2])
        heading = math.atan2(cam["direction"][1], cam["direction"][0])
        half = 0.5 * cam["fov"]
        reach = 160.0
        pts = [cxy] + [
            self.to_map(cam["location"][0] + reach * math.cos(heading + a), cam["location"][1] + reach * math.sin(heading + a))
            for a in (-half, half)
        ]
        d.polygon(pts, fill=(239, 239, 239, 28), outline=TEXT2 + (255,))
        d.ellipse([cxy[0] - 3 * s, cxy[1] - 3 * s, cxy[0] + 3 * s, cxy[1] + 3 * s], fill=TEXT)
        # pens: fill by the volume lost, numbered; the current an arrow
        r_px = 25.5 / (self.ext[1] - self.ext[0]) * self.map_w
        for k, (x, y) in enumerate(self.cages):
            p = self.to_map(x, y)
            loss = 1 - vol[k]
            d.ellipse([p[0] - r_px, p[1] - r_px, p[0] + r_px, p[1] + r_px], fill=ramp(loss / LOSS_MAX), outline=SURFACE + (255,), width=2)
            d.text((p[0] - 0.75 * r_px, p[1] - 0.75 * r_px), str(k + 1), font=self.f_small, fill=TEXT2, anchor="rb")
        scale = 5.0 * r_px  # px per m/s
        for k, (x, y) in enumerate(self.cages):
            p = self.to_map(x, y)
            u, v = cur[k]
            q = (p[0] + scale * u, p[1] - scale * v)
            arrow(d, p, q, TEXT + (255,), width=max(2, int(2 * s)), head=int(8 * s))
        # key: the arrow's scale and the ramp
        ky = my + self.map_h + int(10 * s)
        arrow(d, (mx, ky + int(8 * s)), (mx + scale * 0.5, ky + int(8 * s)), TEXT + (255,), width=max(2, int(2 * s)), head=int(8 * s))
        d.text((mx + scale * 0.5 + 6 * s, ky + int(8 * s)), "0.5 m/s (mean, 0-20 m)", font=self.f_small, fill=TEXT2, anchor="lm")
        gy = ky + int(26 * s)
        gw = int(110 * s)
        for i in range(gw):
            d.line([(mx + i, gy), (mx + i, gy + int(10 * s))], fill=ramp(i / (gw - 1)))
        d.text((mx, gy + int(13 * s)), "0", font=self.f_small, fill=TEXT2)
        d.text((mx + gw, gy + int(13 * s)), f"{LOSS_MAX:.0%}", font=self.f_small, fill=TEXT2, anchor="ra")
        d.text((mx + gw + 8 * s, gy + int(5 * s)), "volume lost", font=self.f_small, fill=TEXT2, anchor="lm")
        # north
        nx, ny = mx + self.map_w - int(10 * s), my + int(8 * s)
        arrow(d, (nx, ny + int(22 * s)), (nx, ny), TEXT2 + (255,), width=2, head=int(7 * s))
        d.text((nx, ny + int(24 * s)), "N", font=self.f_small, fill=TEXT2, anchor="mt")

        # the pens in the picture
        for key, (u, v) in cam["pens"].items():
            k = int(key) - 1
            x, y = u * self.W, v * self.H
            text = f"Pen {k + 1}: keeps {vol[k]:.0%} of its volume"
            tb = d.textbbox((x, y), text, font=self.f_bold, anchor="mb")
            self.panel(d, (tb[0] - 8 * s, tb[1] - 6 * s, tb[2] + 8 * s, tb[3] + 6 * s))
            d.text((x, y), text, font=self.f_bold, fill=TEXT, anchor="mb")

        # the note, bottom left
        if self.note:
            tb = d.multiline_textbbox((0, 0), self.note, font=self.f_small, spacing=4)
            nx, ny = int(24 * s), self.H - int(24 * s) - (tb[3] - tb[1])
            self.panel(d, (nx - 10 * s, ny - 8 * s, nx + tb[2] + 10 * s, ny + tb[3] - tb[1] + 10 * s))
            d.multiline_text((nx, ny), self.note, font=self.f_small, fill=TEXT2, spacing=4)
        return Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")


def main(argv):
    flags = [a for a in argv if "=" not in a]
    opts = dict(a.split("=", 1) for a in argv if "=" in a)
    frames_dir, motion_dir, site_dir, out = (Path(a) for a in flags)
    name = opts.get("cam", "nets")
    motion = json.loads((motion_dir / "motion.json").read_text())
    site = json.loads((site_dir / "site.json").read_text())
    terrain = np.load(site_dir / "terrain.npz")
    camera = json.loads((frames_dir / "camera.json").read_text())
    files = sorted(frames_dir.glob(f"{name}_*.png"))
    if not files:
        sys.exit(f"no {name}_*.png in {frames_dir}")
    first = Image.open(files[0])
    hours = (motion["frames"][-1]["t"] - motion["frames"][0]["t"]) / 3600
    speedup = hours * 3600 / (motion["n_frames"] / motion["fps"])
    note = opts.get(
        "note",
        "The water drawn clear to show the nets whole: coastal water hides them past about 10 m.\n"
        "Nets: a cable model (sinker tube 60 kg/m, cone weight 300 kg, typical, not the site's) under\n"
        f"Løland's drag in a dgcom 3D run's currents{averaged(motion)}, and its tide;\n"
        f"{hours:.1f} h at {speedup:,.0f}× speed.",
    )
    ov = Overlay(motion, site, terrain, camera, first.size, float(opts.get("utc_offset", 2)), note)
    writer = imageio_ffmpeg.write_frames(str(out), first.size, fps=motion["fps"], codec="libx264", quality=8, macro_block_size=8)
    writer.send(None)
    for path in files:
        frame = int(path.stem.rsplit("_", 1)[1])
        img = ov.draw(Image.open(path), frame)
        writer.send(img.tobytes())
    writer.close()
    if "still" in opts:
        k = int(opts["still"])
        ov.draw(Image.open(frames_dir / f"{name}_{k:04d}.png"), k).save(out.with_name(out.stem + f"_{k:04d}.png"))
    print(f"{len(files)} frames to {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
