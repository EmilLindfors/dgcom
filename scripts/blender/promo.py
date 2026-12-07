"""The site's film: Kattholmen's farm in a dgcom run's currents, shot by shot,
on the model `salmon_farm.py` builds (the nets moved by `net_motion.py`, the
surface current drawn by `current_streaks.py`).

Two clocks run through every shot. The picture's seconds (the scene's frame
over its rate) move what moves in real time: the waves, the fish, the
camera. The run's time (UTC) is set per frame from the shot: still for a
real-time shot, running for a time-lapse. It places the nets (their Mesh
Cache sample), the tide (the empty `Tide`), the sun (`set_sun`) and the
streaks' frame. Each shot is rendered on its own (`render_shot`), frame by
frame from Python, so nothing of the run's time is keyed.

Prepare the file once, where the Procedural Fish add-on is (the salmon):

    blender -b -P scripts/blender/promo.py -- prepare output/blender/kattholmen \\
        output/blender/kattholmen/motion current=output/promo/streaks_current \\
        outro=output/promo/streaks_outro save=output/blender/kattholmen/promo.blend

The point caches are stored relative to the file, so the file, `motion/` and
the streak directories copy elsewhere as a tree. Then render a shot
(anywhere with Blender 5.2; Cycles on the GPU):

    blender -b output/blender/kattholmen/promo.blend -P scripts/blender/promo.py -- \\
        shot aerial out=output/promo/frames/aerial [frames=1-200] [size=1920x1080] [samples=N]

A frame at 1920 × 1080 on an RTX 3090, with the shots' own samples
(2026-12-03, Blender 5.2.2): aerial 2.6 s, current 3.8 s, outro 3.6 s,
collar 8.1 s, school 10.6 s, nets 11.4 s. The film's 1,500 frames took
2.9 h, the nets' 375 (the run's 11.8 h) 71 minutes of it.

`scripts/blender/promo_video.py` cuts the frames into the film, with its
titles and captions.
"""

import json
import math
import sys
from datetime import datetime
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

HERE = Path(globals().get("__file__") or "scripts/blender/promo.py").resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import importlib  # noqa: E402

import salmon_farm as sf  # noqa: E402

importlib.reload(sf)

FPS = 25
DAY = "2025-08-24"


def utc(hhmm):
    return datetime.fromisoformat(f"{DAY}T{hhmm}:00+00:00")


# Under water, light that scatters more than once in the sea adds little a
# viewer sees and doubles a sample's cost (0.85 → 0.55 s a 1080p sample on a
# RTX 3090), as do long chains of bounces between fish
UNDERWATER = {"max_bounces": 4, "volume_bounces": 0, "transparent_max_bounces": 8, "diffuse_bounces": 2, "glossy_bounces": 2}

# Samples a frame, denoised (OpenImageDenoise on the GPU): 16 under water
# looks as 32 does, at half the time; the streaks' thin lines take 48

# The shots. `cam`: key poses (shot fraction, location, target, lens), eased
# between; `run`: the run's UTC at the start and the end (equal for real
# time); `streaks`: the streak set drawn and its opacity over the shot (key
# fractions); `clarity` and `exposure` as `salmon_farm.render`'s; `hide`:
# collections left out (what the camera cannot see, to save time);
# `samples` a frame; `cycles`: Cycles settings over `setup_render`'s.
SHOTS = {
    # in from the east-north-east over open water, into the low sun, the
    # island behind the farm
    "aerial": {
        "frames": 200,
        "run": ("17:40", "17:40"),
        "cam": [
            (0.0, (1600, 600, 240), (-60, -40, -8), 28),
            (1.0, (290, 150, 36), (-30, -20, -3), 28),
        ],
        "hide": ("Salmon", "Current streaks"),
        "exposure": 0.2,
        "samples": 48,
    },
    # the run's surface current over the farm and the island, 12 h in 12 s
    "current": {
        "frames": 300,
        "run": ("06:50", "18:50"),
        "cam": [
            (0.0, (480, -980, 540), (-90, 10, 0), 30),
            (1.0, (760, -700, 540), (-90, 10, 0), 30),
        ],
        "streaks": ("Current streaks", [(0.0, 0.0), (0.08, 1.0), (1.0, 1.0)]),
        "hide": ("Salmon",),
        "auto_exposure": True,
        "samples": 48,
    },
    # along a pen's walkway, at the water, in the afternoon
    "collar": {
        "frames": 200,
        "run": ("15:20", "15:20"),
        "cam": "collar",
        "hide": ("Current streaks",),
        "exposure": 0.0,
        "samples": 32,
    },
    # inside a pen, among the salmon
    "school": {
        "frames": 200,
        "run": ("11:30", "11:30"),
        "cam": "school",
        "hide": ("Current streaks",),
        "clarity": 1.4,
        "exposure": 2.7,
        "cycles": UNDERWATER,
        "samples": 16,
    },
    # the nets in the run's currents, 11.8 h in 15 s, the water cleared
    "nets": {
        "frames": 375,
        "run": ("07:00", "18:50"),
        "cam": "nets",
        "hide": ("Current streaks",),
        "clarity": 30.0,
        "exposure": 0.8,
        "auto_exposure": True,
        "cycles": UNDERWATER,
        "samples": 16,
    },
    # up and away at sunset, the ebb's streaks coming back
    "outro": {
        "frames": 225,
        "run": ("18:45", "18:45"),
        "cam": [
            (0.0, (260, -330, 45), (-30, 20, -4), 28),
            (1.0, (420, -1300, 1250), (-150, 40, 0), 30),
        ],
        "streaks": ("Outro streaks", [(0.0, 0.0), (0.35, 0.0), (0.7, 1.0), (1.0, 1.0)]),
        "hide": ("Salmon",),
        "exposure": 1.1,
        "samples": 48,
    },
}


def _pen(site, which):
    cages = [np.array(c["centre"]) for c in site["cages"]]
    if which == "sw":
        return min(cages, key=lambda c: c[0] + c[1])
    raise ValueError(which)


def _poses(name, site):
    """A shot's key poses, the named ones from the site's geometry."""
    cam = SHOTS[name]["cam"]
    if not isinstance(cam, str):
        return cam
    if cam == "collar":
        # along the south-west pen's south side, a walker's eye over the
        # walkway, looking along the collar into the low sun
        c = _pen(site, "sw")
        return [
            (0.0, (c[0] + 22, c[1] - 30.5, 2.4), (c[0] + 2, c[1] - 24, 0.8), 24),
            (1.0, (c[0] + 9, c[1] - 33.5, 2.4), (c[0] - 11, c[1] - 22, 0.8), 24),
        ]
    if cam == "school":
        c = _pen(site, "sw")
        a0, a1, b = math.radians(150), math.radians(160), math.radians(205)
        return [
            (0.0, (c[0] + 9 * math.cos(a0), c[1] + 9 * math.sin(a0), -6.0), (c[0] + 25 * math.cos(b), c[1] + 25 * math.sin(b), -3.0), 18),
            (1.0, (c[0] + 7 * math.cos(a1), c[1] + 7 * math.sin(a1), -5.6), (c[0] + 25 * math.cos(b + 0.1), c[1] + 25 * math.sin(b + 0.1), -3.2), 18),
        ]
    if cam == "nets":
        o = bpy.data.objects["Cam nets"]
        fwd = o.matrix_world.to_3x3() @ Vector((0, 0, -1))
        loc = tuple(o.location)
        return [(0.0, loc, tuple(Vector(loc) + 80 * fwd), o.data.lens)]
    raise ValueError(cam)


def _ease(t):
    """Smooth start and stop."""
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def _pose_at(poses, t):
    if len(poses) == 1:
        return poses[0][1:]
    for (t0, l0, g0, f0), (t1, l1, g1, f1) in zip(poses, poses[1:]):
        if t <= t1 or (t1, l1) == poses[-1][:2]:
            w = _ease((t - t0) / (t1 - t0))
            lerp = lambda a, b: tuple(x + (y - x) * w for x, y in zip(a, b))  # noqa: E731
            return lerp(l0, l1), lerp(g0, g1), f0 + (f1 - f0) * w
    return poses[-1][1:]


def _keys_at(keys, t):
    xs, ys = zip(*keys)
    return float(np.interp(t, xs, ys))


class RunClock:
    """The run's time in the picture: the nets' cache sample, the tide and
    the sun at a UTC instant (`motion.json`'s solved frames, linear between,
    held at its ends)."""

    def __init__(self, motion_meta, site):
        self.m, self.site = motion_meta, site
        fr = motion_meta["frames"]
        self.unix = np.array([datetime.fromisoformat(f["utc"]).timestamp() for f in fr])
        self.frame = np.array([f["frame"] for f in fr], float)
        self.eta = np.array([np.mean(f["eta"]) for f in fr])
        self.every = motion_meta["every"]

    def apply(self, when):
        u = when.timestamp()
        frame = float(np.interp(u, self.unix, self.frame))
        sample = (frame - 1.0) / self.every
        for obj in bpy.data.collections["Nets in motion"].all_objects:
            for mod in obj.modifiers:
                if mod.type == "MESH_CACHE":
                    mod.eval_frame = sample
        bpy.data.objects["Tide"].location.z = float(np.interp(u, self.unix, self.eta))
        return sf.set_sun(when, self.site)


def _auto_ev(elevation):
    """A camera's own exposure as the sun sinks (EV over the shot's): none
    over 20°, +3 at the horizon."""
    x = min(max((20.0 - elevation) / 20.0, 0.0), 1.0)
    return 3.0 * x * x


def prepare(site_dir, motion_dir, streak_sets, save):
    """Build the site with the nets in motion and the fish (`salmon_farm.
    build`), add each streak set, hand every point cache to the shots
    (custom frames; the tide unkeyed), store the cache paths relative to
    `save`, and save it."""
    site_dir, save = Path(site_dir).resolve(), Path(save).resolve()
    sf.build(site_dir, "render", motion=motion_dir)
    for name, d in streak_sets.items():
        sf.build_streaks(d, bpy.data.collections[sf.ROOT], name=name)
    tide = bpy.data.objects["Tide"]
    tide.animation_data_clear()
    for obj in bpy.data.objects:
        for mod in obj.modifiers:
            if mod.type == "MESH_CACHE":
                mod.play_mode = "CUSTOM"
                mod.time_mode = "FRAME"
                rel = bpy.path.relpath(str(Path(bpy.path.abspath(mod.filepath)).resolve()), start=str(save.parent))
                mod.filepath = rel.replace("\\", "/")  # the same on Linux
    # the motion's and the site's figures the shots need, beside the file
    meta = json.loads((Path(motion_dir) / "motion.json").read_text())
    scene = bpy.context.scene
    scene["motion_meta"] = json.dumps(meta)
    scene["site"] = (site_dir / "site.json").read_text()
    scene.render.fps = FPS
    bpy.ops.wm.save_as_mainfile(filepath=str(save))
    return {"saved": str(save), "streaks": list(streak_sets)}


def render_shot(name, out_dir, frames=None, size=(1920, 1080), samples=None, still=False):
    """Shot `name`'s frames (1-based, default all) as `name_0001.png`… in
    `out_dir`, with `name.json` (the frames' UTC, sun and camera, for the
    captions); `samples` a frame, default the shot's."""
    shot = SHOTS[name]
    scene = bpy.context.scene
    site = json.loads(scene["site"])
    clock = RunClock(json.loads(scene["motion_meta"]), site)
    sf.setup_render("render")
    for k, v in shot.get("cycles", {}).items():
        setattr(scene.cycles, k, v)
    scene.render.resolution_x, scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    scene.cycles.samples = samples or shot["samples"]
    scene.render.use_persistent_data = True
    scene.render.fps = FPS
    hide = set(shot.get("hide", ()))
    streak_name, streak_keys = shot.get("streaks", (None, None))
    for lc in bpy.context.view_layer.layer_collection.children[sf.ROOT].children:
        if lc.name != "Pen template":
            lc.collection.hide_render = lc.name in hide
    if streak_name is not None:
        bpy.data.collections["Current streaks"].hide_render = False
    for obj in bpy.data.collections["Current streaks"].objects:
        obj.hide_render = obj.name != streak_name
    opacity = bpy.data.materials["Current streak"].node_tree.nodes["Opacity"].outputs[0]
    cam = bpy.data.objects.get(f"Cam promo {name}")
    if cam is None:
        cam = bpy.data.objects.new(f"Cam promo {name}", bpy.data.cameras.new(f"Cam promo {name}"))
        bpy.data.collections["Cameras"].objects.link(cam)
    cam.data.clip_start, cam.data.clip_end = 0.1, 30000.0
    scene.camera = cam
    poses = _poses(name, site)
    t0, t1 = (utc(x) for x in shot["run"])
    n = shot["frames"]
    frames = frames or range(1, n + 1)
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    base_ev = scene.view_settings.exposure
    sf.set_water(shot.get("clarity", 1.0))
    log = {"shot": name, "fps": FPS, "frames": []}
    try:
        for f in frames:
            t = (f - 1) / max(n - 1, 1)
            # the picture's clock: each shot its own stretch of frames, so the
            # waves and the fish never repeat between shots
            scene.frame_set(list(SHOTS).index(name) * 1000 + f)
            when = t0 + (t1 - t0) * t
            el = clock.apply(when)
            loc, target, lens = _pose_at(poses, t)
            cam.location = loc
            cam.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
            cam.data.lens = lens
            ev = shot.get("exposure", 0.0) + (_auto_ev(el) if shot.get("auto_exposure") else 0.0)
            scene.view_settings.exposure = base_ev + ev
            if streak_name is not None:
                opacity.default_value = _keys_at(streak_keys, t)
                for obj in bpy.data.collections["Current streaks"].objects:
                    for mod in obj.modifiers:
                        if mod.type == "MESH_CACHE":
                            mod.eval_frame = float(f - 1)
            bpy.context.view_layer.update()
            scene.render.filepath = str(out / f"{name}_{f:04d}.png")
            bpy.ops.render.render(write_still=True)
            log["frames"].append({"frame": f, "utc": when.isoformat(), "sun_elevation": round(el, 2), "ev": round(ev, 2), "camera": [list(loc), list(target), lens]})
            print("rendered", name, f, flush=True)
    finally:
        scene.view_settings.exposure = base_ev
        sf.set_water(1.0)
    path = out / f"{name}.json"
    if path.exists() and frames != range(1, n + 1):
        old = json.loads(path.read_text())
        known = {x["frame"]: x for x in old["frames"]}
        known.update({x["frame"]: x for x in log["frames"]})
        log["frames"] = [known[k] for k in sorted(known)]
    path.write_text(json.dumps(log, indent=1))
    if name == "nets":
        (out / "camera.json").write_text(json.dumps(sf._camera_info("nets"), indent=1))


def _main(argv):
    flags = [a for a in argv if "=" not in a]
    opts = dict(a.split("=", 1) for a in argv if "=" in a)
    if flags[0] == "prepare":
        sets = {}
        if "current" in opts:
            sets["Current streaks"] = opts["current"]
        if "outro" in opts:
            sets["Outro streaks"] = opts["outro"]
        print(prepare(flags[1], flags[2], sets, opts["save"]))
    elif flags[0] == "shot":
        frames = None
        if "frames" in opts:
            a, b = (int(x) for x in opts["frames"].split("-"))
            frames = range(a, b + 1)
        w, h = (int(x) for x in opts.get("size", "1920x1080").split("x"))
        render_shot(flags[1], opts["out"], frames, (w, h), int(opts["samples"]) if "samples" in opts else None)
    else:
        raise SystemExit(f"unknown command {flags[0]}")


if __name__ == "__main__" and "--" in sys.argv:
    _main(sys.argv[sys.argv.index("--") + 1 :])
