#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pillow", "imageio-ffmpeg"]
# ///
"""The site's film from `promo.py`'s shots and `promo_viewer.py`'s (the
model itself, recorded in dgcom's viewer): each shot's frames with its
captions, cross-faded into one video.

usage: uv run scripts/blender/promo_video.py FRAMES_DIR MOTION_DIR SITE_DIR OUT.mp4
           [utc_offset=2] [stills=DIR]

FRAMES_DIR holds a directory per shot (`aerial/aerial_0001.png`…, with the
shot's `aerial.json`: each frame's UTC); MOTION_DIR `motion.json`
(`net_motion.py`), SITE_DIR `site.json` and `terrain.npz`. With `stills=`
one captioned frame per shot is written there too (for a look before the
whole cut).

What the captions say is what the pictures are: the run's current and its
time, what is modelled and what is a typical figure, and that the pens, the
barge and the fish are generic models placed on the site's registered frame.
"""

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import motion_video as mv  # noqa: E402

FPS = 25
FADE = 15  # frames of cross-fade between shots
SURFACE, TEXT, TEXT2 = mv.SURFACE, mv.TEXT, mv.TEXT2
INK = (20, 36, 50)  # titles on the sky
# the streaks' colours (`salmon_farm.STREAKS`'s ramp, as they come out of
# the render: blue, cyan, white at 0, 0.36 and 0.8 m/s)
STREAK_RAMP = [(0.0, (63, 149, 255)), (0.45, (108, 237, 255)), (1.0, (255, 255, 255))]
SPEED_TOP = 0.8
# the viewer's speed colouring (`viz/src/colormap.rs`, VIRIDIS) on the
# viewer shots' fixed 0–1 m/s scale (`--scale-max 1.0`)
_VIRIDIS = ["440154", "482475", "414487", "355F8D", "2A788E", "21918C", "22A884", "44BF70", "7AD151", "BDDF26", "FDE725"]
VIRIDIS = [(k / 10, tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))) for k, h in enumerate(_VIRIDIS)]

# the cut: shot, its frames used (first, last), captions
CUT = [
    ("aerial", (1, 200)),
    ("model", (1, 251)),
    ("pens", (1, 351)),
    ("current", (1, 300)),
    ("collar", (1, 200)),
    ("school", (1, 200)),
    ("nets", (1, 375)),
    ("outro", (1, 225)),
]


def font(name, size):
    for f in (name, "segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


def ramp(stops, x):
    x = min(max(x, 0.0), 1.0)
    for (a, ca), (b, cb) in zip(stops, stops[1:]):
        if x <= b:
            w = (x - a) / (b - a)
            return tuple(int(round(p + (q - p) * w)) for p, q in zip(ca, cb))
    return stops[-1][1]


def ease(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def fade_window(f, a, b, ramp_frames=12):
    """1 inside frames [a, b], easing in and out over `ramp_frames`."""
    return ease((f - a) / ramp_frames) * ease((b - f) / ramp_frames)


class Captions:
    def __init__(self, size, motion, site, terrain, frames_dir, utc_offset):
        self.W, self.H = size
        s = self.s = self.H / 1080
        self.f_title = font("segoeuil.ttf", int(150 * s))
        self.f_sub = font("segoeuil.ttf", int(44 * s))
        self.f_cap = font("seguisb.ttf", int(34 * s))
        self.f_text = font("segoeui.ttf", int(25 * s))
        self.f_lead = font("segoeui.ttf", int(32 * s))
        self.f_small = font("segoeui.ttf", int(21 * s))
        self.f_clock = font("seguisb.ttf", int(40 * s))
        self.motion, self.site, self.utc_offset = motion, site, utc_offset
        fr = motion["frames"]
        self.m_unix = np.array([datetime.fromisoformat(f["utc"]).timestamp() for f in fr])
        self.m_frame = np.array([f["frame"] for f in fr], float)
        self.m_eta = np.array([np.mean(f["eta"]) for f in fr])
        nets_cam = frames_dir / "nets" / "camera.json"
        self.nets = None
        if nets_cam.exists():
            camera = json.loads(nets_cam.read_text())
            note = (
                f"Nets: a cable model under Løland's drag in the run's own currents{mv.averaged(motion)};\n"
                "sinker tube 60 kg/m and cone weight 300 kg are typical figures, not the site's.\n"
                "The water is drawn clear to show the nets whole: coastal water hides them past about 10 m.\n"
                "11.8 h of the run in 15 s."
            )
            self.nets = mv.Overlay(motion, site, terrain, camera, size, utc_offset, note)

    # --- pieces -----------------------------------------------------------

    def scrim(self, layer, y0, y1, alpha, strength=150):
        """Darken a band of the frame behind titles, fading out above and
        below, so they read over sky and streaks alike."""
        if alpha <= 0:
            return
        ys = np.arange(self.H)
        c, half = (y0 + y1) / 2, (y1 - y0) / 2
        a = np.clip(1 - ((ys - c) / (1.6 * half)) ** 2, 0, 1) ** 1.5 * strength * alpha
        arr = np.zeros((self.H, self.W, 4), np.uint8)
        arr[..., 3] = a.astype(np.uint8)[:, None]
        layer.alpha_composite(Image.fromarray(arr, "RGBA"))

    def panel(self, d, box, alpha=205):
        d.rounded_rectangle(box, radius=int(10 * self.s), fill=SURFACE + (alpha,))

    def text_shadow(self, d, xy, text, f, fill, anchor, alpha=255, shadow=True):
        x, y = xy
        o = max(1, int(2 * self.s))
        if shadow:
            d.text((x + o, y + o), text, font=f, fill=(0, 0, 0, int(0.55 * alpha)), anchor=anchor)
        d.text((x, y), text, font=f, fill=fill + (int(alpha),), anchor=anchor)

    def lower_third(self, d, title, lines, alpha, bottom=60):
        """A caption panel at the bottom left, `bottom` px (at 1080) over
        the frame's edge."""
        if alpha <= 0:
            return
        s = self.s
        x, pad = int(60 * s), int(22 * s)
        heights = [self.f_cap.getbbox(title)[3]] + [self.f_text.getbbox(t)[3] + int(8 * s) for t in lines]
        widths = [d.textlength(title, font=self.f_cap)] + [d.textlength(t, font=self.f_text) for t in lines]
        h = sum(heights) + 2 * pad + int(6 * s)
        y = self.H - int(bottom * s) - h
        a = int(205 * alpha)
        d.rounded_rectangle((x, y, x + max(widths) + 2 * pad, y + h), radius=int(10 * s), fill=SURFACE + (a,))
        d.rectangle((x, y + int(12 * s), x + int(5 * s), y + h - int(12 * s)), fill=(108, 237, 255, int(255 * alpha)))
        yy = y + pad
        d.text((x + pad, yy), title, font=self.f_cap, fill=TEXT + (int(255 * alpha),))
        yy += heights[0] + int(10 * s)
        for t in lines:
            d.text((x + pad, yy), t, font=self.f_text, fill=TEXT2 + (int(255 * alpha),))
            yy += self.f_text.getbbox(t)[3] + int(8 * s)

    def clock(self, d, when, alpha, label=None):
        """Local time and the tide (the run's mean surface at the pens over
        the motion's window), top left."""
        s = self.s
        u = when.timestamp()
        eta = float(np.interp(u, self.m_unix, self.m_eta))
        bx, by = int(60 * s), int(50 * s)
        bw, bh = int(400 * s), int(190 * s)
        a = int(255 * alpha)
        self.panel(d, (bx, by, bx + bw, by + bh), int(205 * alpha))
        pad = int(20 * s)
        local = when + timedelta(hours=self.utc_offset)
        d.text((bx + pad, by + pad), local.strftime("%H:%M"), font=self.f_clock, fill=TEXT + (a,))
        d.text((bx + pad + int(120 * s), by + pad + int(14 * s)), local.strftime("%d %b %Y") + f", UTC+{self.utc_offset:g}", font=self.f_small, fill=TEXT2 + (a,))
        d.text((bx + pad, by + pad + int(56 * s)), label or f"Tide {eta:+.2f} m", font=self.f_text, fill=TEXT + (a,))
        cx0, cy0 = bx + pad, by + int(120 * s)
        cw, ch = bw - 2 * pad, int(50 * s)
        lo, hi = self.m_eta.min(), self.m_eta.max()
        py = lambda e: cy0 + ch - (e - lo) / (hi - lo) * ch  # noqa: E731
        px = lambda t: cx0 + (t - self.m_unix[0]) / (self.m_unix[-1] - self.m_unix[0]) * cw  # noqa: E731
        d.line([(cx0, py(0.0)), (cx0 + cw, py(0.0))], fill=mv.GRID + (a,), width=1)
        d.line([(px(t), py(e)) for t, e in zip(self.m_unix, self.m_eta)], fill=mv._hex(mv.RAMP[6]) + (a,), width=max(2, int(2 * s)))
        uc = min(max(u, self.m_unix[0]), self.m_unix[-1])
        r = 6 * s
        d.ellipse([px(uc) - r, py(eta) - r, px(uc) + r, py(eta) + r], fill=TEXT + (a,), outline=SURFACE + (a,), width=2)
        d.text((cx0 + cw, py(0.0) - int(3 * s)), "mean sea level", font=self.f_small, fill=TEXT2 + (a,), anchor="rb")

    def speed_key(self, d, alpha, stops=STREAK_RAMP, top=SPEED_TOP, note="streaks drawn 250× the water's speed"):
        s = self.s
        a = int(255 * alpha)
        w, h = int(300 * s), int(14 * s)
        x = self.W - int(60 * s) - w - int(44 * s)
        y = self.H - int(60 * s) - int(150 * s)
        self.panel(d, (x - int(22 * s), y - int(20 * s), x + w + int(44 * s), y + int(130 * s)), int(205 * alpha))
        d.text((x, y), "Surface current (m/s)", font=self.f_text, fill=TEXT + (a,))
        gy = y + int(42 * s)
        for i in range(w):
            d.line([(x + i, gy), (x + i, gy + h)], fill=ramp(stops, i / (w - 1)) + (a,))
        for v in (0.0, top / 2, top):
            xx = x + v / top * (w - 1)
            d.text((xx, gy + h + int(6 * s)), f"{v:.1f}", font=self.f_small, fill=TEXT2 + (a,), anchor="ma")
        d.text((x, gy + h + int(38 * s)), note, font=self.f_small, fill=TEXT2 + (a,))

    # --- per shot ---------------------------------------------------------

    def draw(self, img, shot, f, n, meta):
        if shot == "nets" and self.nets is not None:
            u = datetime.fromisoformat(meta["utc"]).timestamp()
            mframe = float(np.interp(u, self.m_unix, self.m_frame))
            img = self.nets.draw(img, mframe)
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        s = self.s
        when = datetime.fromisoformat(meta["utc"]) if meta else None
        if shot == "aerial":
            # dark on the bright evening sky, above the horizon
            a = fade_window(f, 60, n - 14, 25)
            cx, cy = self.W / 2, self.H * 0.17
            self.text_shadow(d, (cx, cy), "DGCOM", self.f_title, INK, "ms", 255 * a, shadow=False)
            self.text_shadow(d, (cx, cy + int(22 * s)), "the water at every pen", self.f_sub, INK, "mt", 255 * fade_window(f, 85, n - 14, 25), shadow=False)
        elif shot == "model":
            # recorded with the viewer's own legend hidden: the key here.
            # The clock stays through the cut to the pens, at the same time
            a = fade_window(f, 15, n - 5)
            self.clock(d, when, fade_window(f, 15, n + 12))
            self.speed_key(d, a, VIRIDIS, 1.0, "orange: the pen box's mesh")
            self.lower_third(
                d,
                "The model itself: a 3D run of the sound, in dgcom's viewer",
                ["8,573 elements, from over a kilometre offshore down to 12 m at the farm; 16 layers.", "Nested in NorKyst-800. The 26 h run took 52 minutes on a laptop's GPU."],
                fade_window(f, 25, n - 10),
            )
        elif shot == "pens":
            # the viewer's legend (bottom left) and pen panel (bottom right)
            # are in the frames: the caption sits over the legend
            self.clock(d, when, fade_window(f, -12, n - 5))
            self.lower_third(
                d,
                "At the pens: a box nested in that run",
                ["Elements 4.5 m across at the pens. The surface current through the ebb, 4.5 h in 14 s.", "The panel: one pen's speed inside, around and without the farm, and its flushing time."],
                fade_window(f, 25, n - 10),
                bottom=105,
            )
        elif shot == "current":
            a = fade_window(f, 15, n - 5)
            self.clock(d, when, a)
            self.speed_key(d, a)
            self.lower_third(
                d,
                "The same current, drawn as streaks",
                ["Kattholmen, Frøya: on the ebb the stream splits around the farm.", "12 h of the run in 12 s, averaged over 50 minutes."],
                fade_window(f, 25, n - 10),
            )
        elif shot == "collar":
            self.lower_third(
                d,
                "Eight 160 m ring pens on the site's moored frame",
                ["The frame from Fiskeridirektoratet's records; the pens, their moorings, the feed", "barge and the fish are generic models."],
                fade_window(f, 20, n - 15),
            )
        elif shot == "school":
            self.lower_third(
                d,
                "Inside a pen",
                ["The run resolves the water in and around the nets: the inflow, the flushing", "time and the current the fish swim in."],
                fade_window(f, 20, n - 15),
            )
        elif shot == "outro":
            a = fade_window(f, 110, n + 40, 30)
            cx, cy = self.W / 2, self.H * 0.30
            self.scrim(layer, cy - 150 * s, cy + 220 * s, a, 170)
            self.scrim(layer, self.H - 110 * s, self.H + 20 * s, fade_window(f, 150, n + 40, 30), 150)
            self.text_shadow(d, (cx, cy), "DGCOM", self.f_title, TEXT, "ms", 255 * a)
            lines = [
                "Discontinuous Galerkin coastal ocean model, 2D and 3D, on CPU and GPU",
                "Nested from NorKyst-800 down to metres at the pen",
                "Currents and flushing at the pens, and the nets' shape in them",
            ]
            for k, t in enumerate(lines):
                self.text_shadow(d, (cx, cy + int((40, 112, 156)[k] * s)), t, self.f_sub if k == 0 else self.f_lead, TEXT, "mt", 255 * fade_window(f, 130 + 12 * k, n + 40, 30))
            self.text_shadow(
                d,
                (cx, self.H - int(50 * s)),
                "Run: 24 Aug 2025, Kattholmen (Frøya). Not yet checked against a measured current at the site.",
                self.f_small,
                TEXT2,
                "ms",
                255 * fade_window(f, 150, n + 40, 30),
            )
        return Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")


def main(argv):
    flags = [a for a in argv if "=" not in a]
    opts = dict(a.split("=", 1) for a in argv if "=" in a)
    frames_dir, motion_dir, site_dir, out = (Path(a) for a in flags)
    motion = json.loads((motion_dir / "motion.json").read_text())
    site = json.loads((site_dir / "site.json").read_text())
    terrain = np.load(site_dir / "terrain.npz")
    first = Image.open(next((frames_dir / CUT[0][0]).glob("*.png")))
    size = first.size
    cap = Captions(size, motion, site, terrain, frames_dir, float(opts.get("utc_offset", 2)))
    stills = Path(opts["stills"]) if "stills" in opts else None
    if stills:
        stills.mkdir(parents=True, exist_ok=True)

    def shot_frames(name, a, b):
        meta = {}
        p = frames_dir / name / f"{name}.json"
        if p.exists():
            meta = {x["frame"]: x for x in json.loads(p.read_text())["frames"]}
        for f in range(a, b + 1):
            path = frames_dir / name / f"{name}_{f:04d}.png"
            if not path.exists():
                continue
            yield f, cap.draw(Image.open(path), name, f, b, meta.get(f))

    writer = imageio_ffmpeg.write_frames(str(out), size, fps=FPS, codec="libx264", quality=9, macro_block_size=8, output_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    writer.send(None)
    total = 0
    timeline = []
    tail = []  # the previous shot's last FADE frames, for the cross-fade
    black = Image.new("RGB", size, (0, 0, 0))
    for k, (name, (a, b)) in enumerate(CUT):
        frames = shot_frames(name, a, b)
        # the shot's first FADE frames blend over the previous one's last
        head, fading = [], bool(tail)
        start, count = (total if fading else total + len(tail)), 0
        for f, img in frames:
            count += 1
            if stills and f == (a + b) // 2:
                img.save(stills / f"{name}.jpg", quality=92)
            if fading:
                head.append(img)
                if len(head) == FADE:
                    for i, (x, y) in enumerate(zip(tail, head)):
                        w = ease((i + 1) / (FADE + 1))
                        writer.send(Image.blend(x, y, w).tobytes())
                        total += 1
                    head, tail, fading = [], [], False
                continue
            if k == 0 and f - a < 12:
                img = Image.blend(black, img, ease((f - a + 1) / 12))
            # hold back the last FADE frames for the next cut
            tail.append(img)
            if len(tail) > FADE:
                writer.send(tail.pop(0).tobytes())
                total += 1
        if head:  # a shot shorter than the fade: cut straight to it
            for img in tail:
                writer.send(img.tobytes())
                total += 1
            tail = head
        if count:
            timeline.append({"shot": name, "start": start, "end": start + count})
        print(f"{name}: {count} frames", flush=True)
    for i, img in enumerate(tail):
        writer.send(Image.blend(img, black, ease((i + 1) / len(tail))).tobytes())
        total += 1
    writer.close()
    # where each shot sits in the film (video frames, cross-fades overlap),
    # for `promo_audio.py`
    out.with_suffix(".timeline.json").write_text(json.dumps({"fps": FPS, "fade": FADE, "frames": total, "shots": timeline}, indent=1))
    print(f"{total} frames ({total / FPS:.1f} s) to {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
