"""A salmon farm site in Blender: ring pens on a submerged mooring grid, a feed
barge with its feed lines, the island and the sea bed, from a site prepared
by `scripts/blender/site_terrain.py`.

Inside Blender (the MCP server, or the Python console):

    ns = {}
    exec(open("scripts/blender/salmon_farm.py").read(), ns)
    ns["build"]("output/blender/kattholmen")

Headless:

    blender -b -P scripts/blender/salmon_farm.py -- build output/blender/kattholmen \
        [save=out.blend] [render=overview,pen] [preview]
    blender -b out.blend -P scripts/blender/salmon_farm.py -- render overview,pen,under \
        out=DIR [preview]

The salmon come from the Procedural Fish add-on (its `salmonid/atlantic_salmon`
preset); without it, leave `salmon` out of `build(parts=...)`.

The nets in a run's currents: `build(site_dir, motion=DIR)` with the output of
`net_motion.py` (from `examples/pen_currents.rs`) draws each pen's net, ropes,
sinker tube, chains, weight and lift hose as that solve moved them, frame by
frame (Mesh Cache modifiers), and hangs everything afloat from the run's tide;
then, headless, `-- animate nets out=DIR` renders the frames and
`motion_video.py` writes them as a video with the time, the tide and the
farm's currents over them:

    blender -b -P scripts/blender/salmon_farm.py -- build output/blender/kattholmen         motion=output/blender/kattholmen/motion save=motion.blend
    blender -b motion.blend -P scripts/blender/salmon_farm.py -- animate nets out=DIR

Units are metres; x east, y north, z up from mean sea level, the origin at the
frame's centre (`io::LocalProjection` there, as `site.json` gives it).

What is drawn, and from where:

- **The pens** (one template, instanced at each cage centre): an HDPE ring of
  two 500 mm floating pipes (`PEN["circumference"]` along the inner one, 160 m
  at Kattholmen as `CageGrid::RING_160M`), brackets every 2.5 m with a
  stanchion and a 160 mm handrail, a walkway on the brackets; the net hung
  from the handrail, its jump net on poles above it, a wall to the net depth
  (20 m, `CageGrid`) and a cone below, ropes along it; a sinker tube under the
  wall on suspension lines and a weight at the cone's tip; a bird net over
  the top on a mast from a central float that carries the feed spreader;
  underwater lights; the dead-fish lift's hose from the cone's tip to a
  separator on the walkway. Sizes are those of common Norwegian ring pens
  (500 mm pipes, 160 mm handrail, brackets 1.5–2.5 m apart); heights above
  the water that no product sheet gives are guesses, flagged in `PEN`.
- **The mooring**: the frame's cells as the grid of ropes at `GRID["depth"]`
  with a coupling plate at each node hung from a buoy, eight bridles from
  each pen to the plates at its cell's corners, and anchor lines from the
  grid's edge nodes down to the bed. The lines the site file gives (the NYTEK
  certificate's) are drawn where they are; the others go out across the edge,
  four times the depth at the node long (a common rule), shortened to a rock
  bolt where they would reach land.
- **The feed barge** at the site file's raft point, its long axis along the
  raft's mooring line: a concrete hull, a silo house with roof hatches, an
  accommodation block with the control room on top, mast, crane, railings;
  one feed line per pen from its doser end along the grid's middle line to
  the pen and across to the spreader. A generic barge of about 450–500 t of
  feed (22–32 m × 12–14 m in builders' figures); no make is copied.
- **The terrain**: Kartverket's lidar land and the sea bed corrected to the
  site's MOM-B soundings near the farm, the 50 m model farther out.
- **The sea**: a surface with small waves over a volume that absorbs light
  (Cycles), a sky and a sun.
"""

import json
import math
import sys
from pathlib import Path

import importlib

import bpy
import numpy as np
from mathutils import Matrix, Vector

# the pen's sizes and the nets' motion are plain Python beside this file
# (reloaded, so that a running Blender takes their changes)
HERE = Path(globals().get("__file__") or "scripts/blender/salmon_farm.py").resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import pen_design  # noqa: E402
import net_motion  # noqa: E402

importlib.reload(pen_design)
importlib.reload(net_motion)
from pen_design import PEN, pen_dims  # noqa: E402

TAU = 2.0 * math.pi

# --- parameters ---------------------------------------------------------

GRID = {
    "depth": 7.0,  # the frame ropes and coupling plates (m)
    "buoy_r": 0.7,  # node buoys (m)
    "rope_r": 0.03,
    "bridle_r": 0.025,
    "bridle_spread": 15.0,  # each bridle pair either side of the diagonal (degrees)
    "anchor_line_per_depth": 4.0,
    "anchor_line_max": 350.0,
    "chain_share": 0.25,  # the anchor end that is chain lying on the bed
}

BARGE = {
    "length": 30.0,
    "beam": 13.0,
    "freeboard": 2.2,
    "draft": 2.8,
    "corner_cut": 1.6,
    "silos": (2, 4),  # across, along
    "silo_house": (16.0, 5.8),  # length, height above deck
    "accommodation": (8.5, 3.0),  # length, height of the lower deck
    "control_room": (6.0, 2.8),
}

WAVES = {
    "toward": (0.8, 0.6),  # where the wind sends the small waves (east, north)
    # noise scale (1/m), detail, drift (m/s: deep water's phase speed at
    # about the noise's feature size, 8 m, 1.4 m, 0.3 m), change in place (1/s)
    "scales": ((0.12, 4.0, 3.5, 0.1), (0.7, 3.0, 1.5, 0.3), (3.0, 2.0, 0.7, 0.8)),
}

FEED_LINE_R = 0.0625  # 125 mm PE feed hoses
QUALITY = {"preview": {"samples": 48, "scale": 50}, "render": {"samples": 256, "scale": 100}}

ROOT = "Salmon farm"

# --- materials ------------------------------------------------------------


def _principled(name, color, roughness=0.5, metallic=0.0, alpha=None, extra=None):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (-300, 0)
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    if alpha is not None:
        bsdf.inputs["Alpha"].default_value = alpha
        mat.surface_render_method = "BLENDED"
    if extra:
        extra(mat, nt, bsdf)
    mat.diffuse_color = (*color, 1.0 if alpha is None else alpha)
    return mat


def _node(nt, kind, loc=(0, 0), **values):
    n = nt.nodes.new(kind)
    n.location = loc
    for k, v in values.items():
        if k == "operation" or k == "blend_type" or k == "data_type":
            setattr(n, k, v)
        else:
            n.inputs[k].default_value = v
    return n


def _math(nt, op, a, b=None, loc=(0, 0), clamp=False):
    n = nt.nodes.new("ShaderNodeMath")
    n.operation = op
    n.location = loc
    n.use_clamp = clamp
    for i, x in enumerate((a, b)):
        if x is None:
            continue
        if isinstance(x, (int, float)):
            n.inputs[i].default_value = x
        else:
            nt.links.new(x, n.inputs[i])
    return n.outputs[0]


def _net_material(name, color, line_alpha, base_alpha, cells_per_m):
    """A knotted net: lines on a UV grid (u around, v along the net, metres),
    drawn coarser than the real 25 mm mesh so they show; seen from afar the
    coverage averages to a dark veil."""

    def extra(mat, nt, bsdf):
        tc = _node(nt, "ShaderNodeTexCoord", (-1400, 0))
        sep = _node(nt, "ShaderNodeSeparateXYZ", (-1200, 0))
        nt.links.new(tc.outputs["UV"], sep.inputs[0])
        lines = []
        for axis in ("X", "Y"):
            s = _math(nt, "MULTIPLY", sep.outputs[axis], cells_per_m)
            f = _math(nt, "FRACT", s)
            d = _math(nt, "ABSOLUTE", _math(nt, "SUBTRACT", f, 0.5))
            lines.append(_math(nt, "GREATER_THAN", d, 0.38))
        line = _math(nt, "MAXIMUM", lines[0], lines[1])
        alpha = _math(nt, "ADD", _math(nt, "MULTIPLY", line, line_alpha - base_alpha), base_alpha)
        nt.links.new(alpha, bsdf.inputs["Alpha"])
        mat.surface_render_method = "DITHERED"
        mat.use_backface_culling = False

    return _principled(name, color, roughness=0.8, extra=extra)


def _hull_material():
    """Concrete above a dark antifouling band below the waterline."""

    def extra(mat, nt, bsdf):
        geo = _node(nt, "ShaderNodeNewGeometry", (-1200, 200))
        sep = _node(nt, "ShaderNodeSeparateXYZ", (-1000, 200))
        nt.links.new(geo.outputs["Position"], sep.inputs[0])
        noise = _node(nt, "ShaderNodeTexNoise", (-1000, -100), Scale=0.6, Detail=8.0)
        nt.links.new(geo.outputs["Position"], noise.inputs["Vector"])
        mix_c = _node(nt, "ShaderNodeMix", (-700, 100), data_type="RGBA")
        mix_c.inputs["A"].default_value = (0.42, 0.42, 0.40, 1)
        mix_c.inputs["B"].default_value = (0.33, 0.33, 0.32, 1)
        nt.links.new(noise.outputs["Fac"], mix_c.inputs["Factor"])
        below = _math(nt, "LESS_THAN", sep.outputs["Z"], 0.25)
        band = _node(nt, "ShaderNodeMix", (-450, 100), data_type="RGBA")
        band.inputs["B"].default_value = (0.08, 0.05, 0.04, 1)
        nt.links.new(below, band.inputs["Factor"])
        nt.links.new(mix_c.outputs["Result"], band.inputs["A"])
        nt.links.new(band.outputs["Result"], bsdf.inputs["Base Color"])

    return _principled("Barge hull", (0.4, 0.4, 0.38), roughness=0.85, extra=extra)


def _cladding_material(name, color):
    """Ribbed steel cladding: vertical corrugations as a bump."""

    def extra(mat, nt, bsdf):
        tc = _node(nt, "ShaderNodeTexCoord", (-1000, -200))
        # ribs every 0.25 m along the object's x and y alike (vertical on
        # the walls; the roofs are flat to the eye)
        sep = _node(nt, "ShaderNodeSeparateXYZ", (-1000, -400))
        nt.links.new(tc.outputs["Object"], sep.inputs[0])
        s = _math(nt, "ADD", sep.outputs["X"], sep.outputs["Y"])
        s = _math(nt, "MULTIPLY", s, 4.0)
        tri = _math(nt, "SINE", _math(nt, "MULTIPLY", s, TAU))
        bump = _node(nt, "ShaderNodeBump", (-400, -200), Strength=0.25, Distance=0.02)
        nt.links.new(tri, bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    return _principled(name, color, roughness=0.45, metallic=0.2, extra=extra)


def _terrain_material():
    """Rock and heath by height and slope, a wrack band at the tide line, sand
    and silt under water."""

    def extra(mat, nt, bsdf):
        geo = _node(nt, "ShaderNodeNewGeometry", (-1800, 300))
        sep = _node(nt, "ShaderNodeSeparateXYZ", (-1600, 300))
        nt.links.new(geo.outputs["Position"], sep.inputs[0])
        nsep = _node(nt, "ShaderNodeSeparateXYZ", (-1600, 0))
        nt.links.new(geo.outputs["Normal"], nsep.inputs[0])
        z = sep.outputs["Z"]
        noise = _node(nt, "ShaderNodeTexNoise", (-1600, -300), Scale=0.09, Detail=10.0, Roughness=0.65)
        nt.links.new(geo.outputs["Position"], noise.inputs["Vector"])
        fine = _node(nt, "ShaderNodeTexNoise", (-1600, -550), Scale=0.5, Detail=6.0)
        nt.links.new(geo.outputs["Position"], fine.inputs["Vector"])

        def rgb(c):
            return (*c, 1.0)

        def mix(a, b, fac, loc):
            m = _node(nt, "ShaderNodeMix", loc, data_type="RGBA")
            for sock, v in (("A", a), ("B", b)):
                if isinstance(v, tuple):
                    m.inputs[sock].default_value = rgb(v)
                else:
                    nt.links.new(v, m.inputs[sock])
            if isinstance(fac, (int, float)):
                m.inputs["Factor"].default_value = fac
            else:
                nt.links.new(fac, m.inputs["Factor"])
            return m.outputs["Result"]

        heath = mix((0.065, 0.065, 0.03), (0.10, 0.115, 0.045), noise.outputs["Fac"], (-1200, -200))
        heath = mix(heath, (0.12, 0.085, 0.045), _math(nt, "MULTIPLY", fine.outputs["Fac"], 0.6), (-1000, -200))
        # weathered gneiss, grey with lichen's warmth: lighter than this
        # read as snow from the air
        rock = mix((0.065, 0.062, 0.055), (0.135, 0.125, 0.11), fine.outputs["Fac"], (-1200, 0))
        rock = mix(rock, heath, _math(nt, "GREATER_THAN", noise.outputs["Fac"], 0.58), (-1100, 0))
        steep = _math(nt, "LESS_THAN", nsep.outputs["Z"], 0.70)
        shore = _math(nt, "LESS_THAN", z, 5.0)
        slabs = _math(nt, "MULTIPLY", shore, _math(nt, "GREATER_THAN", noise.outputs["Fac"], 0.55))
        rocky = _math(nt, "MAXIMUM", steep, slabs)
        land = mix(heath, rock, rocky, (-800, -100))
        wrack = mix((0.10, 0.08, 0.03), (0.16, 0.12, 0.05), fine.outputs["Fac"], (-800, 200))
        # rock and kelp near the shore, silt deeper down
        sand = mix((0.05, 0.045, 0.03), (0.13, 0.12, 0.09), _math(nt, "MULTIPLY", _math(nt, "ADD", z, 3.0), -0.05, clamp=True), (-800, 400))
        # up from the bed: sand, wrack from 1.5 m under to 1 m over, land above
        lw = _math(nt, "GREATER_THAN", z, 1.0)
        ws = _math(nt, "GREATER_THAN", z, -1.5)
        c = mix(sand, wrack, ws, (-500, 300))
        c = mix(c, land, lw, (-300, 200))
        nt.links.new(c, bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 1.0
        # heath and rock show no sky at grazing angles
        bsdf.inputs["Specular IOR Level"].default_value = 0.05

    return _principled("Terrain", (0.3, 0.3, 0.25), extra=extra)


def _wave_clock(nt):
    """A Value node in `nt` that reads the picture's own seconds (the scene's
    frame over its rate, a driver Blender evaluates without Python): the
    clock of everything that moves in real time (the waves, the fish), as
    against the run's time, which a shot sets (`promo.py`)."""
    clock = _node(nt, "ShaderNodeValue", (-1300, 500))
    clock.name = clock.label = "Picture seconds"
    fc = clock.outputs[0].driver_add("default_value")
    var = fc.driver.variables.new()
    var.name = "fps"
    var.type = "SINGLE_PROP"
    var.targets[0].id_type = "SCENE"
    var.targets[0].id = bpy.context.scene
    var.targets[0].data_path = "render.fps"
    fc.driver.expression = "frame / fps"
    return clock.outputs[0]


def _water_material():
    """The sea's surface: clear water with small waves as a bump, letting
    shadow rays through so what lies under it is lit; a volume that absorbs
    towards green-blue (coastal water, about 10 m to see into)."""
    mat = bpy.data.materials.get("Sea") or bpy.data.materials.new("Sea")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = _node(nt, "ShaderNodeOutputMaterial", (600, 0))
    surf = _node(nt, "ShaderNodeBsdfPrincipled", (0, 200))
    surf.inputs["Base Color"].default_value = (1, 1, 1, 1)
    surf.inputs["Roughness"].default_value = 0.02
    surf.inputs["IOR"].default_value = 1.333
    surf.inputs["Transmission Weight"].default_value = 1.0
    geo = _node(nt, "ShaderNodeNewGeometry", (-900, 200))
    # the waves move: each scale drifts down the wind at about its phase
    # speed and changes in place (4D noise, w the picture's seconds)
    clock = _wave_clock(nt)
    wind = np.array(WAVES["toward"], float)
    noises = []
    for k, (scale, detail, speed, rate) in enumerate(WAVES["scales"]):
        n = _node(nt, "ShaderNodeTexNoise", (-700, 300 - 250 * k), Scale=scale, Detail=detail)
        n.noise_dimensions = "4D"
        nt.links.new(_math(nt, "MULTIPLY", clock, rate), n.inputs["W"])
        shift = _node(nt, "ShaderNodeVectorMath", (-900, 300 - 250 * k), operation="SCALE")
        shift.inputs[0].default_value = (*(-wind / np.linalg.norm(wind)), 0.0)
        nt.links.new(_math(nt, "MULTIPLY", clock, speed), shift.inputs["Scale"])
        moved = _node(nt, "ShaderNodeVectorMath", (-800, 300 - 250 * k), operation="ADD")
        nt.links.new(geo.outputs["Position"], moved.inputs[0])
        nt.links.new(shift.outputs["Vector"], moved.inputs[1])
        nt.links.new(moved.outputs["Vector"], n.inputs["Vector"])
        noises.append(n)
    n1, n2, n3 = noises
    h = _math(nt, "ADD", n1.outputs["Fac"], _math(nt, "MULTIPLY", n2.outputs["Fac"], 0.3))
    h = _math(nt, "ADD", h, _math(nt, "MULTIPLY", n3.outputs["Fac"], 0.06))
    bump = _node(nt, "ShaderNodeBump", (-250, 200), Strength=1.0, Distance=0.9)
    nt.links.new(h, bump.inputs["Height"])
    # fade the waves out with distance: far off they are below a pixel, and
    # at grazing angles bumped normals reflect rays under the surface, where
    # they light up the islands' flanks past the absorbing volume
    cam = _node(nt, "ShaderNodeCameraData", (-700, 500))
    fade = _math(nt, "SUBTRACT", 1.0, _math(nt, "DIVIDE", _math(nt, "SUBTRACT", cam.outputs["View Distance"], 150.0), 700.0), clamp=True)
    nt.links.new(fade, bump.inputs["Strength"])
    nt.links.new(bump.outputs["Normal"], surf.inputs["Normal"])
    transparent = _node(nt, "ShaderNodeBsdfTransparent", (0, -100))
    lp = _node(nt, "ShaderNodeLightPath", (0, 450))
    mix = _node(nt, "ShaderNodeMixShader", (350, 100))
    nt.links.new(lp.outputs["Is Shadow Ray"], mix.inputs[0])
    nt.links.new(surf.outputs["BSDF"], mix.inputs[1])
    nt.links.new(transparent.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    vol = _node(nt, "ShaderNodeVolumePrincipled", (300, -300))
    vol.inputs["Color"].default_value = (0.35, 0.75, 0.65, 1)
    vol.inputs["Density"].default_value = 0.0
    vol.inputs["Absorption Color"].default_value = (0.45, 0.78, 0.72, 1)
    absorb = _node(nt, "ShaderNodeVolumeAbsorption", (300, -500))
    absorb.inputs["Color"].default_value = (0.0, 0.82, 0.78, 1)
    absorb.inputs["Density"].default_value = 0.5
    scatter = _node(nt, "ShaderNodeVolumeScatter", (300, -650))
    scatter.inputs["Color"].default_value = (0.55, 0.9, 0.85, 1)
    scatter.inputs["Density"].default_value = 0.15
    scatter.inputs["Anisotropy"].default_value = 0.9
    add = _node(nt, "ShaderNodeAddShader", (500, -500))
    nt.links.new(absorb.outputs[0], add.inputs[0])
    nt.links.new(scatter.outputs[0], add.inputs[1])
    nt.links.new(add.outputs[0], out.inputs["Volume"])
    nt.nodes.remove(vol)
    mat.diffuse_color = (0.05, 0.15, 0.17, 0.6)
    return mat


def materials():
    m = {}
    m["hdpe"] = _principled("HDPE black", (0.012, 0.012, 0.012), roughness=0.35)
    m["walkway"] = _principled("Walkway grating", (0.05, 0.055, 0.05), roughness=0.8)
    m["steel"] = _principled("Galvanised steel", (0.55, 0.56, 0.56), roughness=0.4, metallic=0.9)
    m["chain"] = _principled("Chain", (0.10, 0.09, 0.08), roughness=0.7, metallic=0.6)
    m["rope_net"] = _principled("Net rope", (0.03, 0.035, 0.03), roughness=0.9)
    m["rope_mooring"] = _principled("Mooring rope", (0.12, 0.15, 0.18), roughness=0.85)
    m["rope_bridle"] = _principled("Bridle rope", (0.16, 0.15, 0.10), roughness=0.85)
    m["net"] = _net_material("Net", (0.025, 0.04, 0.03), 0.9, 0.03, 12.0)
    m["bird_net"] = _net_material("Bird net", (0.05, 0.05, 0.05), 0.35, 0.0, 6.0)
    m["buoy"] = _principled("Buoy orange", (0.85, 0.22, 0.02), roughness=0.4)
    m["float"] = _principled("Float yellow", (0.9, 0.62, 0.03), roughness=0.4)
    m["spreader"] = _principled("Spreader", (0.15, 0.16, 0.17), roughness=0.5, metallic=0.3)
    m["lamp"] = _principled("Lamp", (0.7, 0.7, 0.72), roughness=0.3, metallic=0.5)
    m["hull"] = _hull_material()
    m["deck"] = _principled("Barge deck", (0.16, 0.2, 0.17), roughness=0.9)
    m["cladding"] = _cladding_material("Silo house cladding", (0.78, 0.79, 0.78))
    m["house"] = _cladding_material("Accommodation", (0.86, 0.86, 0.84))
    m["trim"] = _principled("Trim blue", (0.05, 0.13, 0.28), roughness=0.5)
    m["glass"] = _principled("Window glass", (0.02, 0.025, 0.03), roughness=0.05, metallic=0.6)
    m["railing"] = _principled("Railing", (0.7, 0.7, 0.68), roughness=0.4, metallic=0.8)
    m["crane"] = _principled("Crane yellow", (0.85, 0.55, 0.02), roughness=0.45)
    m["rubber"] = _principled("Rubber fender", (0.02, 0.02, 0.02), roughness=0.8)
    m["white"] = _principled("White", (0.85, 0.85, 0.85), roughness=0.4)
    m["boat_hull"] = _principled("Workboat hull", (0.45, 0.06, 0.04), roughness=0.4)
    m["feed_hose"] = _principled("Feed hose", (0.015, 0.015, 0.015), roughness=0.55)
    m["terrain"] = _terrain_material()
    m["sea"] = _water_material()
    return m


# --- geometry -----------------------------------------------------------


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def _perp(t):
    a = np.array([0.0, 0.0, 1.0]) if abs(t[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    return _unit(np.cross(t, a))


class Builder:
    """Collects polygons with a material and smooth/flat shading each, and
    optional face-corner UVs, then makes one mesh object."""

    def __init__(self):
        self.verts = []  # arrays (n, 3)
        self.nv = 0
        self.faces = []  # tuples of global indices
        self.mats = []  # material key per face
        self.smooth = []
        self.uvs = []  # per face: list of (u, v) or None

    def add(self, verts, faces, mat, smooth=True, uvs=None):
        verts = np.asarray(verts, float).reshape(-1, 3)
        base = self.nv
        self.verts.append(verts)
        self.nv += len(verts)
        for k, f in enumerate(faces):
            self.faces.append(tuple(base + i for i in f))
            self.mats.append(mat)
            self.smooth.append(smooth)
            self.uvs.append(None if uvs is None else uvs[k])

    def tube(self, pts, r, mat, seg=8, closed=False, caps=True, smooth=True):
        """A tube of radius `r` (scalar or per point) along a polyline."""
        p = np.asarray(pts, float)
        n = len(p)
        if n < 2:
            return
        rad = np.broadcast_to(np.asarray(r, float), (n,))
        tang = np.empty_like(p)
        if closed:
            tang = p[(np.arange(n) + 1) % n] - p[(np.arange(n) - 1) % n]
        else:
            tang[1:-1] = p[2:] - p[:-2]
            tang[0] = p[1] - p[0]
            tang[-1] = p[-1] - p[-2]
        tang = tang / np.linalg.norm(tang, axis=1, keepdims=True)
        normal = _perp(tang[0])
        rings = np.empty((n, seg, 3))
        ang = np.arange(seg) * TAU / seg
        for i in range(n):
            normal = _unit(normal - np.dot(normal, tang[i]) * tang[i])
            bi = np.cross(tang[i], normal)
            rings[i] = p[i] + rad[i] * (np.outer(np.cos(ang), normal) + np.outer(np.sin(ang), bi))
        faces = []
        last = n if closed else n - 1
        for i in range(last):
            j = (i + 1) % n
            for k in range(seg):
                k2 = (k + 1) % seg
                faces.append((i * seg + k, i * seg + k2, j * seg + k2, j * seg + k))
        self.add(rings, faces, mat, smooth)
        if caps and not closed:
            base = self.nv - n * seg
            self._cap(base, seg, reverse=True, mat=mat)
            self._cap(base + (n - 1) * seg, seg, reverse=False, mat=mat)

    def _cap(self, start, seg, reverse, mat):
        f = tuple(start + k for k in range(seg))
        self.faces.append(tuple(reversed(f)) if reverse else f)
        self.mats.append(mat)
        self.smooth.append(False)
        self.uvs.append(None)

    def cylinder(self, p0, p1, r, mat, seg=12, caps=True):
        self.tube([p0, p1], r, mat, seg=seg, caps=caps)

    def box(self, centre, size, mat, rot=None, smooth=False):
        sx, sy, sz = (0.5 * s for s in size)
        c = np.array(
            [[-sx, -sy, -sz], [sx, -sy, -sz], [sx, sy, -sz], [-sx, sy, -sz],
             [-sx, -sy, sz], [sx, -sy, sz], [sx, sy, sz], [-sx, sy, sz]]
        )
        if rot is not None:
            c = c @ np.asarray(rot).T
        c = c + np.asarray(centre, float)
        f = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
        self.add(c, f, mat, smooth)

    def sphere(self, centre, r, mat, seg=16, rings=8, scale=(1, 1, 1)):
        v = []
        for i in range(1, rings):
            th = math.pi * i / rings
            for k in range(seg):
                ph = TAU * k / seg
                v.append([math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)])
        v.append([0, 0, 1])
        v.append([0, 0, -1])
        v = np.array(v) * np.asarray(scale) * r + np.asarray(centre)
        faces = []
        for i in range(rings - 2):
            for k in range(seg):
                k2 = (k + 1) % seg
                faces.append((i * seg + k, i * seg + k2, (i + 1) * seg + k2, (i + 1) * seg + k))
        top, bot = len(v) - 2, len(v) - 1
        for k in range(seg):
            k2 = (k + 1) % seg
            faces.append((top, k2, k))
            faces.append((bot, (rings - 2) * seg + k, (rings - 2) * seg + k2))
        self.add(v, faces, mat, True)

    def ring(self, R, z, r, mat, seg_major=128, seg_minor=12, centre=(0, 0)):
        a = np.arange(seg_major) * TAU / seg_major
        pts = np.column_stack([centre[0] + R * np.cos(a), centre[1] + R * np.sin(a), np.full(seg_major, z)])
        self.tube(pts, r, mat, seg=seg_minor, closed=True)

    def revolve(self, profile, mat, seg=128, uv_scale=1.0, z_mod=None, smooth=True):
        """A surface of revolution about z through profile points (r, z),
        UVs in metres: u around at each profile point's own radius' mean,
        v along the profile. `z_mod(r, theta)` adds to z."""
        prof = np.asarray(profile, float)
        m = len(prof)
        th = np.arange(seg + 1) * TAU / seg
        s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(prof, axis=0).T))])
        rmean = max(prof[:, 0].max(), 1e-3)
        verts = np.empty((m, seg + 1, 3))
        for i, (r, z) in enumerate(prof):
            verts[i, :, 0] = r * np.cos(th)
            verts[i, :, 1] = r * np.sin(th)
            verts[i, :, 2] = z + (z_mod(r, th) if z_mod else 0.0)
        faces, uvs = [], []
        w = seg + 1
        for i in range(m - 1):
            for k in range(seg):
                faces.append((i * w + k, i * w + k + 1, (i + 1) * w + k + 1, (i + 1) * w + k))
                u0 = th[k] * rmean * uv_scale
                u1 = th[k + 1] * rmean * uv_scale
                v0, v1 = s[i] * uv_scale, s[i + 1] * uv_scale
                uvs.append([(u0, v0), (u1, v0), (u1, v1), (u0, v1)])
        self.add(verts, faces, mat, smooth, uvs)

    def build(self, name, collection, mats):
        mesh = bpy.data.meshes.new(name)
        verts = np.concatenate(self.verts) if self.verts else np.zeros((0, 3))
        mesh.vertices.add(len(verts))
        mesh.vertices.foreach_set("co", verts.astype(np.float32).ravel())
        sizes = np.array([len(f) for f in self.faces], dtype=np.int32)
        loops = np.fromiter((i for f in self.faces for i in f), dtype=np.int32, count=int(sizes.sum()))
        mesh.loops.add(len(loops))
        mesh.loops.foreach_set("vertex_index", loops)
        mesh.polygons.add(len(self.faces))
        starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int32)
        mesh.polygons.foreach_set("loop_start", starts)
        keys = list(dict.fromkeys(self.mats))
        for k in keys:
            mesh.materials.append(mats[k])
        idx = {k: i for i, k in enumerate(keys)}
        mesh.polygons.foreach_set("material_index", np.array([idx[k] for k in self.mats], dtype=np.int32))
        sharp = mesh.attributes.new("sharp_face", "BOOLEAN", "FACE")
        sharp.data.foreach_set("value", np.array([not s for s in self.smooth], dtype=bool))
        if any(u is not None for u in self.uvs):
            uv = np.zeros((len(loops), 2), np.float32)
            for f, (st, sz) in enumerate(zip(starts, sizes)):
                if self.uvs[f] is not None:
                    uv[st : st + sz] = self.uvs[f]
            layer = mesh.uv_layers.new(name="UVMap")
            layer.data.foreach_set("uv", uv.ravel())
        mesh.update(calc_edges=True)
        mesh.validate(clean_customdata=False)
        obj = bpy.data.objects.new(name, mesh)
        collection.objects.link(obj)
        return obj


def sag(a, b, sag_m, n=12):
    """Points from a to b with a parabolic dip of `sag_m` at the middle."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = np.linspace(0, 1, n)[:, None]
    p = a + (b - a) * t
    p[:, 2] -= 4 * sag_m * (t[:, 0] * (1 - t[:, 0]))
    return p


# --- the pen --------------------------------------------------------------


def build_pen(collection, mats, P=PEN, moving=False):
    """One pen about the origin, each kind of part one object; `moving`
    leaves out the parts the current moves (the net under the water, its
    ropes and sinker, the lift's hose), which `build_motion` draws per pen."""
    d = pen_dims(P)
    R1, R2, rp, zp, top, zh, zj = (d[k] for k in ("R1", "R2", "rp", "zp", "top", "zh", "zj"))
    Rn, Rj, D, tip, zs, Rs = (d[k] for k in ("Rn", "Rj", "D", "tip", "zs", "Rs"))
    seg = 192

    # collar: pipes, brackets, stanchions, handrail, walkway
    col = Builder()
    col.ring(R1, zp, rp, "hdpe", seg, 16)
    col.ring(R2, zp, rp, "hdpe", seg, 16)
    col.ring(R1, zh, 0.5 * P["handrail_d"], "hdpe", seg, 10)
    nb = int(round(P["circumference"] / P["bracket_spacing"]))
    walk = Builder()
    steel = Builder()
    for k in range(nb):
        a = TAU * k / nb
        er = np.array([math.cos(a), math.sin(a), 0.0])
        et = np.array([-math.sin(a), math.cos(a), 0.0])
        ez = np.array([0.0, 0.0, 1.0])
        rot = np.column_stack([er, et, ez])
        for R in (R1, R2):
            c = R * er + zp * ez
            col.cylinder(c - 0.2 * et, c + 0.2 * et, rp + 0.035, "hdpe", seg=16)
        col.box(0.5 * (R1 + R2) * er + (zp + 0.12) * ez, (R2 - R1, 0.28, 0.3), "hdpe", rot)
        col.box(0.5 * (R1 + R2) * er + (top + 0.03) * ez, (R2 - R1 + 0.45, 0.32, 0.06), "hdpe", rot)
        col.cylinder(R1 * er + (top + 0.04) * ez, R1 * er + zh * ez, 0.5 * P["stanchion_d"], "hdpe", seg=10)
        if k % P["jump_pole_every"] == 0:
            steel.cylinder(R1 * er + (zh - 0.1) * ez, Rj * er + zj * ez, 0.025, "steel", seg=6)
        # walkway panel to the next bracket
        a2 = TAU * (k + 1) / nb
        rin, rout, zw = R1 - 0.2, R2 + 0.2, top + 0.075
        n_arc = 4
        pts_in = [[rin * math.cos(a + (a2 - a) * i / n_arc), rin * math.sin(a + (a2 - a) * i / n_arc)] for i in range(n_arc + 1)]
        pts_out = [[rout * math.cos(a + (a2 - a) * i / n_arc), rout * math.sin(a + (a2 - a) * i / n_arc)] for i in range(n_arc + 1)]
        v = [[*p, zw] for p in pts_in] + [[*p, zw] for p in pts_out]
        m = n_arc + 1
        f = [(i, m + i, m + i + 1, i + 1) for i in range(n_arc)]
        walk.add(v, f, "walkway", smooth=False)
        v2 = [[*p, zw - 0.04] for p in pts_in] + [[*p, zw - 0.04] for p in pts_out]
        walk.add(v2, [tuple(reversed(x)) for x in f], "walkway", smooth=False)
    col.build("Pen collar", collection, mats)
    walk.build("Pen walkway", collection, mats)

    # the net: jump net up to the poles, then under the water the wall and
    # the cone
    profile = [(Rj, zj), (R1 - 0.08, zh - 0.05), (Rn, d["z_net"])]
    for z in np.linspace(zp - 1.4, -D, 12):
        profile.append((Rn, z))
    for t in np.linspace(0, 1, 10)[1:]:
        profile.append((Rn * (1 - t) + 0.4 * t, -D + (tip + D) * t))
    jump = Builder()
    jump.revolve(profile[:3], "net", seg=seg)
    jump.build("Pen jump net", collection, mats)
    net = Builder()
    net.revolve(profile[2:], "net", seg=seg)
    moved = [net.build("Pen net", collection, mats)]

    # ropes on the net: vertical, a ring at the waterline, the wall's middle
    # and its bottom
    ropes = Builder()
    for k in range(P["net_ropes"]):
        a = TAU * (k + 0.5) / P["net_ropes"]
        c, s = math.cos(a), math.sin(a)
        pts = [(r * c * 1.002, r * s * 1.002, z) for r, z in profile[1:]]
        ropes.tube(pts, 0.03, "rope_net", seg=6)
    ropes.ring(Rn + 0.03, -D, 0.04, "rope_net", seg, 6)
    ropes.ring(Rn + 0.03, -0.5 * D, 0.025, "rope_net", seg, 6)
    # sinker tube on its suspension lines, with a line down to it from the
    # wall's bottom at each
    ropes.ring(Rs, zs, 0.5 * P["sinker_d"], "hdpe", seg, 12)
    for k in range(P["sinker_lines"]):
        a = TAU * k / P["sinker_lines"]
        c, s = math.cos(a), math.sin(a)
        ropes.tube([(R1 * c, R1 * s, zp - rp), (Rs * c, Rs * s, zs + 0.2)], 0.022, "chain", seg=5)
        ropes.tube([(Rn * c, Rn * s, -D), (Rs * c, Rs * s, zs)], 0.02, "rope_net", seg=5)
    # the weight at the cone's tip
    ropes.tube([(0, 0, tip), (0, 0, tip - 1.2)], 0.03, "rope_net", seg=6)
    ropes.cylinder((0, 0, tip - 1.2), (0, 0, tip - 2.6), 0.5, "chain", seg=16)
    moved.append(ropes.build("Pen ropes and sinker", collection, mats))

    # bird net over the top: a tent from the jump-net poles to the mast,
    # dipping between its ropes
    nr = P["bird_net_ropes"]
    rise = d["apex"] - zj

    def bird_z(r, th):
        x = np.clip(r / Rj, 0, 1)
        return rise * (1 - x) ** 1.4 - 0.5 * 4 * x * (1 - x) * np.sin(0.5 * nr * th) ** 2

    bird_prof = [(Rj * (1 - t) + 0.35 * t, zj) for t in np.linspace(0, 1, 20)]
    bird = Builder()
    bird.revolve(bird_prof, "bird_net", seg=seg, z_mod=bird_z)
    for k in range(nr):
        th = TAU * k / nr
        pts = []
        for t in np.linspace(0, 1, 16):
            r = Rj * (1 - t) + 0.3 * t
            pts.append((r * math.cos(th), r * math.sin(th), zj + float(bird_z(r, np.array(th))) + 0.02))
        bird.tube(pts, 0.015, "rope_net", seg=4)
    bird.ring(Rj, zj, 0.02, "rope_net", seg, 4)
    bird.build("Pen bird net", collection, mats)

    # the central float: mast, feed spreader, lights hung under it
    mid = Builder()
    mid.ring(1.0, 0.05, 0.3, "float", 32, 12)
    mid.box((0, 0, 0.12), (2.0, 0.25, 0.12), "steel")
    mid.box((0, 0, 0.12), (0.25, 2.0, 0.12), "steel")
    mid.cylinder((0, 0, 0.15), (0, 0, d["apex"]), 0.06, "steel", seg=10)
    mid.cylinder((0, 0, 0.18), (0, 0, 0.75), 0.36, "spreader", seg=20)
    mid.cylinder((0, 0, 0.75), (0, 0, 0.95), 0.2, "spreader", seg=16)
    mid.box((0.45, 0, 0.6), (0.5, 0.18, 0.18), "spreader")  # the rotor's outlet
    for k in range(P["lights"]):
        a = TAU * k / max(P["lights"], 1) + 0.3
        x, y = 0.7 * math.cos(a), 0.7 * math.sin(a)
        zl = -6.0 - 4.0 * k
        mid.tube([(x, y, -0.2), (x, y, zl + 0.45)], 0.012, "rope_net", seg=4)
        mid.cylinder((x, y, zl + 0.45), (x, y, zl - 0.45), 0.16, "lamp", seg=12)
    # the dead-fish lift: a hose from the cone's tip, up the cone and the
    # wall outside the net, to a separator on the walkway
    a = math.radians(P["lift_angle"])
    c, s = math.cos(a), math.sin(a)
    hose = [(0.3 * c, 0.3 * s, tip + 0.3)]
    for r, z in reversed(profile[3:]):
        hose.append(((r + 0.12) * c, (r + 0.12) * s, z))
    hose += [((R1 - 0.1) * c, (R1 - 0.1) * s, zh - 0.3), ((R1 + 0.3) * c, (R1 + 0.3) * s, top + 0.5)]
    lift = Builder()
    lift.tube(hose, 0.07, "feed_hose", seg=8)
    sc = np.array([(R1 + 0.5) * c, (R1 + 0.5) * s, top + 0.5])
    mid.box(sc, (0.9, 0.7, 0.8), "steel", rot=np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]))
    mid.build("Pen centre and lift", collection, mats)
    moved.append(lift.build("Pen lift hose", collection, mats))
    steel.build("Pen jump-net poles", collection, mats)
    if moving:
        for obj in moved:
            data = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            bpy.data.meshes.remove(data)
    return d


# --- site ---------------------------------------------------------------


def _collection(name, parent=None):
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        (parent or bpy.context.scene.collection).children.link(col)
    return col


def _clear(root_name):
    root = bpy.data.collections.get(root_name)
    if root is None:
        return
    def walk(c):
        for ch in list(c.children):
            walk(ch)
            bpy.data.collections.remove(ch)
        for o in list(c.objects):
            data = o.data
            bpy.data.objects.remove(o, do_unlink=True)
            if data is not None and data.users == 0:
                if isinstance(data, bpy.types.Mesh):
                    bpy.data.meshes.remove(data)
                elif isinstance(data, bpy.types.Camera):
                    bpy.data.cameras.remove(data)
                elif isinstance(data, bpy.types.Light):
                    bpy.data.lights.remove(data)
    walk(root)
    bpy.data.collections.remove(root)


class Terrain:
    def __init__(self, path):
        t = np.load(path)
        self.near = t["near"]
        self.nx0, self.ny0, self.nres = float(t["near_x0"]), float(t["near_y0"]), float(t["near_res"])
        self.far = t["far"]
        self.fx0, self.fy0, self.fres = float(t["far_x0"]), float(t["far_y0"]), float(t["far_res"])

    def z(self, x, y):
        """The bed or land (m) at a point: bilinear in the near grid, the far
        grid beyond it."""
        for g, x0, y0, res in ((self.near, self.nx0, self.ny0, self.nres), (self.far, self.fx0, self.fy0, self.fres)):
            c = (x - x0) / res
            r = (y - y0) / res
            if 0 <= c < g.shape[1] - 1 and 0 <= r < g.shape[0] - 1:
                c0, r0 = int(c), int(r)
                fc, fr = c - c0, r - r0
                q = g[r0 : r0 + 2, c0 : c0 + 2]
                if np.isnan(q).any():
                    continue
                return float(q[0, 0] * (1 - fc) * (1 - fr) + q[0, 1] * fc * (1 - fr) + q[1, 0] * (1 - fc) * fr + q[1, 1] * fc * fr)
        return -60.0


def _grid_mesh(name, z, x0, y0, res, collection, mat, skirt=None):
    ny, nx = z.shape
    xs = x0 + res * np.arange(nx)
    ys = y0 + res * np.arange(ny)
    X, Y = np.meshgrid(xs, ys)
    valid = ~np.isnan(z)
    zz = np.where(valid, z, -80.0)
    verts = np.column_stack([X.ravel(), Y.ravel(), zz.ravel()]).astype(np.float32)
    idx = np.arange(nx * ny).reshape(ny, nx)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]
    ok = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, 1:] & valid[1:, :-1]
    quads = np.stack([a[ok], b[ok], c[ok], d[ok]], axis=1).astype(np.int32)
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(verts))
    mesh.vertices.foreach_set("co", verts.ravel())
    mesh.loops.add(quads.size)
    mesh.loops.foreach_set("vertex_index", quads.ravel())
    mesh.polygons.add(len(quads))
    mesh.polygons.foreach_set("loop_start", np.arange(0, quads.size, 4, dtype=np.int32))
    mesh.update(calc_edges=True)
    mesh.validate(clean_customdata=False)
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    return obj


def build_terrain(site_dir, collection, mats):
    t = Terrain(Path(site_dir) / "terrain.npz")
    _grid_mesh("Terrain near", t.near, t.nx0, t.ny0, t.nres, collection, mats["terrain"])
    _grid_mesh("Terrain far", t.far, t.fx0, t.fy0, t.fres, collection, mats["terrain"])
    return t


def build_sea(collection, mats, size=100_000.0, depth=300.0):
    b = Builder()
    b.box((0, 0, -0.5 * depth), (size, size, depth), "sea")
    obj = b.build("Sea", collection, mats)
    obj.visible_shadow = False
    return obj


def build_mooring(site, terrain, d, collection, mats, G=GRID):
    """The grid of ropes at depth, its buoys and plates, the bridles from the
    pens and the anchor lines."""
    nodes = np.array(site["frame"]["nodes"], float)  # [j][i] -> (x, y)
    nt, ns = nodes.shape[0] - 1, nodes.shape[1] - 1
    zg = -G["depth"]
    rope = Builder()
    gear = Builder()
    for j in range(nt + 1):
        for i in range(ns + 1):
            x, y = nodes[j, i]
            gear.sphere((x, y, 0.15), G["buoy_r"], "buoy", seg=20, rings=10)
            gear.ring(0.18, 0.15 + G["buoy_r"] + 0.05, 0.05, "steel", 16, 6, centre=(x, y))
            gear.tube([(x, y, 0.15 - G["buoy_r"]), (x, y, zg + 0.1)], 0.04, "chain", seg=6)
            gear.cylinder((x, y, zg + 0.04), (x, y, zg - 0.04), 0.45, "steel", seg=16)
            for di, dj in ((1, 0), (0, 1)):
                if i + di <= ns and j + dj <= nt:
                    x2, y2 = nodes[j + dj, i + di]
                    rope.tube(sag((x, y, zg), (x2, y2, zg), 0.8, 16), G["rope_r"], "rope_mooring", seg=6)
    # bridles: each pen to the plates at its cell's corners, a pair either
    # side of each diagonal
    bridle = Builder()
    for c in range(len(site["cages"])):
        j, i = divmod(c, ns)
        cx, cy = site["cages"][c]["centre"]
        for dj, di in ((0, 0), (0, 1), (1, 1), (1, 0)):
            px, py = nodes[j + dj, i + di]
            phi = math.atan2(py - cy, px - cx)
            for sgn in (-1, 1):
                a = phi + sgn * math.radians(G["bridle_spread"])
                ax, ay = cx + d["R2"] * math.cos(a), cy + d["R2"] * math.sin(a)
                bridle.tube(sag((ax, ay, d["zp"] - 0.1), (px, py, zg), 0.6, 14), G["bridle_r"], "rope_bridle", seg=5)
    # anchor lines: the site file's where they leave a node, else across the
    # edge, 4 × the depth at the node
    given = [m for m in site["moorings"] if m["kind"] != "raft"]
    lines = []
    for j in range(nt + 1):
        for i in range(ns + 1):
            outs = []
            if i == 0:
                outs.append(nodes[j, 0] - nodes[j, 1])
            if i == ns:
                outs.append(nodes[j, ns] - nodes[j, ns - 1])
            if j == 0:
                outs.append(nodes[0, i] - nodes[1, i])
            if j == nt:
                outs.append(nodes[nt, i] - nodes[nt - 1, i])
            p = nodes[j, i]
            for o in outs:
                o = o / np.linalg.norm(o)
                match = None
                for m in given:
                    a, b = np.array(m["from"]), np.array(m["to"])
                    dirm = (b - a) / np.linalg.norm(b - a)
                    if np.linalg.norm(a - p) < 15 and np.dot(dirm, o) > 0.5:
                        match = b
                if match is None:
                    depth = -terrain.z(*p)
                    L = min(G["anchor_line_per_depth"] * max(depth, 10.0), G["anchor_line_max"])
                    match = p + L * o
                    # stop at the shore: a rock bolt there
                    for t in np.linspace(0.05, 1, 60):
                        q = p + t * L * o
                        if terrain.z(*q) > -0.5:
                            match = q
                            break
                lines.append((p, np.asarray(match, float)))
    anchors = Builder()
    for p, q in lines:
        zq = terrain.z(*q)
        on_shore = zq > -0.5
        L = np.linalg.norm(q - p)
        if on_shore:
            pts = sag((*p, zg), (*q, zq + 0.3), 0.02 * L, 24)
            anchors.tube(pts, G["rope_r"], "rope_mooring", seg=6)
            anchors.cylinder((*q, zq - 0.3), (*q, zq + 0.6), 0.12, "steel", seg=10)
            continue
        touch = p + (1 - G["chain_share"]) * (q - p)
        zt = terrain.z(*touch) + 0.2
        anchors.tube(sag((*p, zg), (*touch, zt), 0.03 * L, 24), G["rope_r"], "rope_mooring", seg=6)
        bed = [(*(touch + (q - touch) * t), terrain.z(*(touch + (q - touch) * t)) + 0.08) for t in np.linspace(0, 1, 12)]
        anchors.tube(bed, 0.05, "chain", seg=6)
        # a drag anchor: shank and flukes, dug in toward the farm
        u = (q - p) / L
        rot = np.array([[u[0], -u[1], 0], [u[1], u[0], 0], [0, 0, 1]])
        anchors.box((*q, zq + 0.3), (2.2, 0.25, 0.25), "chain", rot)
        anchors.box((*(q + 0.8 * u), zq + 0.35), (0.9, 1.8, 0.12), "chain", rot)
    rope.build("Grid ropes", collection, mats)
    gear.build("Grid buoys and plates", collection, mats)
    bridle.build("Bridles", collection, mats)
    anchors.build("Anchor lines", collection, mats)
    return lines


# --- the feed barge -------------------------------------------------------


def _railing(b, pts, height=1.1, spacing=1.5, closed=False, mat="railing"):
    """Stanchions and two rails along a polyline (z of the deck at each point)."""
    p = np.asarray(pts, float)
    segs = len(p) if closed else len(p) - 1
    for k in range(segs):
        a, c = p[k], p[(k + 1) % len(p)]
        L = np.linalg.norm(c[:2] - a[:2])
        n = max(int(L / spacing), 1)
        for t in np.linspace(0, 1, n + 1)[: (n if (closed or k < segs - 1) else n + 1)]:
            q = a + (c - a) * t
            b.cylinder(q, q + (0, 0, height), 0.025, mat, seg=6)
    for h in (0.5 * height, height):
        rail = p + (0, 0, h)
        b.tube(rail, 0.025, mat, seg=6, closed=closed)


def build_barge(collection, mats, B=BARGE):
    """The barge in its own frame: x along it (the feed lines leave at +x),
    the deck at z = freeboard; returns the object (parent) and the feed
    lines' exit points in that frame."""
    L, W, fb, dr, cc = B["length"], B["beam"], B["freeboard"], B["draft"], B["corner_cut"]
    hx, hy = 0.5 * L, 0.5 * W
    plan = np.array(
        [[-hx + cc, -hy], [hx - cc, -hy], [hx, -hy + cc], [hx, hy - cc], [hx - cc, hy], [-hx + cc, hy], [-hx, hy - cc], [-hx, -hy + cc]]
    )
    n = len(plan)
    hull = Builder()
    # the hull's sides chamfered in at the bottom
    chamf = 0.6
    inner = plan * np.array([(hx - chamf) / hx, (hy - chamf) / hy])
    v = [[*q, fb] for q in plan] + [[*q, -dr + chamf] for q in plan] + [[*q, -dr] for q in inner]
    faces = []
    for k in range(n):
        k2 = (k + 1) % n
        faces.append((k, k2, n + k2, n + k))  # side, outward (counter-clockwise plan)
        faces.append((n + k, n + k2, 2 * n + k2, 2 * n + k))
    faces = [tuple(reversed(f)) for f in faces]
    hull.add(v, faces, "hull", smooth=False)
    hull.add([[*q, -dr] for q in inner], [tuple(reversed(range(n)))], "hull", smooth=False)
    hull.add([[*q, fb] for q in plan], [tuple(range(n))], "deck", smooth=False)
    # rubbing strip along the deck edge, a boot of fenders
    hull.tube([[*q, fb - 0.35] for q in plan * 1.0], 0.2, "rubber", seg=8, closed=True)
    for x in (-8.0, -2.0, 4.0):
        for side in (-1, 1):
            y = side * (hy + 0.45)
            hull.cylinder((x, y, fb - 0.8), (x, y, fb - 2.1), 0.42, "rubber", seg=14)
    hull.build("Barge hull", collection, mats)

    sup = Builder()
    # silo house over the middle and the +x end
    sl, sh = B["silo_house"]
    sx0 = hx - cc - sl
    sw = W - 2.4
    sup.box((sx0 + 0.5 * sl, 0, fb + 0.5 * sh), (sl, sw, sh), "cladding")
    sup.box((sx0 + 0.5 * sl, 0, fb + sh + 0.08), (sl + 0.2, sw + 0.2, 0.16), "trim")
    na, nl = B["silos"]
    for a in range(na):
        for l in range(nl):
            x = sx0 + sl * (l + 0.5) / nl
            y = sw * ((a + 0.5) / na - 0.5)
            sup.cylinder((x, y, fb + sh + 0.16), (x, y, fb + sh + 0.55), 0.75, "white", seg=24)
            sup.cylinder((x, y, fb + sh + 0.55), (x, y, fb + sh + 0.62), 0.82, "trim", seg=24)
    roof = fb + sh + 0.16
    _railing(sup, [[sx0, -0.5 * sw, roof], [sx0 + sl, -0.5 * sw, roof], [sx0 + sl, 0.5 * sw, roof], [sx0, 0.5 * sw, roof]], closed=True)
    # the feed filling pipe up the house's side, the doser room's outlets
    sup.tube([[sx0 + 2.0, -0.5 * sw - 0.25, fb + 0.6], [sx0 + 2.0, -0.5 * sw - 0.25, fb + sh + 0.6], [sx0 + 3.0, -0.5 * sw + 0.6, fb + sh + 0.6]], 0.1, "railing", seg=10, caps=True)
    # accommodation at the -x end, the control room on top
    al, ah = B["accommodation"]
    ax0 = -hx + 1.2
    aw = W - 2.4
    sup.box((ax0 + 0.5 * al, 0, fb + 0.5 * ah), (al, aw, ah), "house")
    cl, ch = B["control_room"]
    cx = ax0 + 0.5 * al - 0.3
    cw = aw - 2.5
    z1 = fb + ah
    sup.box((ax0 + 0.5 * al, 0, z1 + 0.06), (al + 0.3, aw + 0.3, 0.12), "trim")
    sup.box((cx, 0, z1 + 0.12 + 0.45), (cl, cw, 0.9), "house")
    sup.box((cx, 0, z1 + 0.12 + 0.9 + 0.75), (cl - 0.1, cw - 0.1, 1.5), "glass")
    for xx in (cx - 0.5 * cl + 0.05, cx + 0.5 * cl - 0.05):
        for yy in np.linspace(-0.5 * cw + 0.05, 0.5 * cw - 0.05, 5):
            sup.box((xx, yy, z1 + 0.12 + 0.9 + 0.75), (0.1, 0.1, 1.5), "house")
    for yy in (-0.5 * cw + 0.05, 0.5 * cw - 0.05):
        for xx in np.linspace(cx - 0.5 * cl + 0.05, cx + 0.5 * cl - 0.05, 4):
            sup.box((xx, yy, z1 + 0.12 + 0.9 + 0.75), (0.1, 0.1, 1.5), "house")
    z2 = z1 + 0.12 + ch
    sup.box((cx, 0, z2 + 0.1), (cl + 0.8, cw + 0.8, 0.2), "trim")
    # windows and doors of the lower deck
    for side in (-1, 1):
        y = side * (0.5 * aw + 0.03)
        for xx in np.linspace(ax0 + 1.2, ax0 + al - 1.2, 4):
            sup.box((xx, y, fb + 1.8), (1.0, 0.06, 0.8), "glass")
        sup.box((ax0 + al - 0.9, y, fb + 1.05), (0.9, 0.06, 2.0), "trim")
    for xx in (ax0 - 0.03,):
        for yy in np.linspace(-0.3 * aw, 0.3 * aw, 3):
            sup.box((xx, yy, fb + 1.8), (0.06, 1.2, 0.8), "glass")
    _railing(sup, [[ax0, -0.5 * aw, z1 + 0.12], [ax0 + al, -0.5 * aw, z1 + 0.12], [ax0 + al, 0.5 * aw, z1 + 0.12], [ax0, 0.5 * aw, z1 + 0.12]], closed=True)
    # stairs: deck to the accommodation's roof, deck to the silo roof
    for (x0, y0, za), (x1, y1, zb) in (
        ((ax0 + al + 2.6, 0.5 * aw + 0.2, fb), (ax0 + al - 0.2, 0.5 * aw + 0.2, z1 + 0.12)),
        ((sx0 + 4.5, 0.5 * sw + 0.6, fb), (sx0 + 0.8, 0.5 * sw + 0.6, roof)),
    ):
        a, c = np.array([x0, y0, za]), np.array([x1, y1, zb])
        for side in (-0.4, 0.4):
            sup.tube([a + (0, side, 0), c + (0, side, 0)], 0.04, "railing", seg=6)
            sup.tube([a + (0, side, 1.0), c + (0, side, 1.0)], 0.025, "railing", seg=6)
        steps = int((zb - za) / 0.22)
        for k in range(1, steps):
            q = a + (c - a) * k / steps
            sup.box(q, (0.25, 0.8, 0.04), "railing")
    # mast on the control room: radar, lights, antennas, a dome
    mz = z2 + 0.2
    mx = cx - 0.5
    sup.cylinder((mx, 0, mz), (mx, 0, mz + 4.2), 0.1, "white", seg=10)
    sup.box((mx, 0, mz + 3.0), (0.12, 2.4, 0.12), "white")
    sup.box((mx, 0, mz + 3.4), (0.35, 0.35, 0.3), "white")
    sup.box((mx, 0, mz + 3.65), (0.25, 2.0, 0.12), "trim")
    for yy in (-1.1, 1.1):
        sup.sphere((mx, yy, mz + 3.15), 0.09, "white", 10, 6)
        sup.cylinder((mx, yy, mz + 3.06), (mx, yy, mz + 5.2), 0.02, "white", seg=5)
    sup.sphere((mx, 0, mz + 4.35), 0.12, "white", 10, 6)
    sup.cylinder((cx + 1.5, 1.2, mz), (cx + 1.5, 1.2, mz + 0.6), 0.06, "white", seg=8)
    sup.sphere((cx + 1.5, 1.2, mz + 0.85), 0.32, "white", 16, 8)
    sup.cylinder((cx + 2.2, -1.4, mz), (cx + 2.2, -1.4, mz + 1.6), 0.22, "trim", seg=12)
    # life rafts on the accommodation roof
    for yy in (-0.5 * aw + 1.0, 0.5 * aw - 1.0):
        sup.cylinder((ax0 + 1.6, yy, z1 + 0.5), (ax0 + 2.9, yy, z1 + 0.5), 0.33, "white", seg=14)
    # deck railing, leaving a landing on each side
    railing_pts = [[*q, fb] for q in plan[[1, 2, 3, 4]]]
    _railing(sup, railing_pts)
    _railing(sup, [[*q, fb] for q in plan[[5, 6, 7, 0]]])
    _railing(sup, [[plan[0][0], plan[0][1], fb], [plan[0][0] + 5.0, plan[0][1], fb]])
    _railing(sup, [[plan[5][0], plan[5][1], fb], [plan[5][0] + 5.0, plan[5][1], fb]])
    for yy in (-hy + 0.25, hy - 0.25):
        for xx in (-hx + 3.0, hx - 3.0, 0.0):
            sup.cylinder((xx, yy, fb), (xx, yy, fb + 0.5), 0.15, "trim", seg=10)
    # lifebuoys on the railing
    for xx, yy in ((-4.0, -hy + 0.05), (6.0, hy - 0.05)):
        a = np.arange(16) * TAU / 16
        ring = np.column_stack([xx + 0.32 * np.cos(a), np.full(16, yy), fb + 0.75 + 0.32 * np.sin(a)])
        sup.tube(ring, 0.07, "buoy", seg=8, closed=True)
    sup.build("Barge superstructure", collection, mats)

    crane = Builder()
    cxp, cyp = sx0 - 1.6, -0.5 * W + 2.0
    crane.cylinder((cxp, cyp, fb), (cxp, cyp, fb + 2.2), 0.45, "crane", seg=16)
    crane.cylinder((cxp, cyp, fb + 2.2), (cxp, cyp, fb + 2.8), 0.6, "crane", seg=16)
    j1 = np.array([cxp, cyp, fb + 2.8])
    j2 = j1 + np.array([3.2, 1.6, 4.6])
    j3 = j2 + np.array([1.6, 0.8, -2.4])
    crane.tube([j1, j2], 0.28, "crane", seg=8)
    crane.tube([j2, j3], 0.22, "crane", seg=8)
    crane.tube([j1 + (0, 0, 0.6), j1 + (1.4, 0.7, 1.7)], 0.12, "railing", seg=8)
    crane.tube([j3, j3 - (0, 0, 2.2)], 0.015, "chain", seg=4)
    crane.box(j3 - (0, 0, 2.4), (0.3, 0.2, 0.35), "crane")
    crane.build("Barge crane", collection, mats)

    build_workboat(collection, mats, (-1.5, -hy - 1.2 - 4.0))

    # the feed lines leave the doser room at the +x end, eight side by side
    exits = [np.array([hx - 0.2, y, fb - 0.3]) for y in np.linspace(-2.0, 2.0, 8)]
    return exits


def build_workboat(collection, mats, at, length=15.0, beam=8.0):
    """A service catamaran (the farm's workboat) lying alongside, its bow
    along +x: two hulls, a working deck aft with a crane, the wheelhouse
    forward. Generic, no make copied."""
    ox, oy = at
    hull = Builder()
    for side in (-1, 1):
        yc = oy + side * (0.5 * beam - 1.1)
        L, w = length, 2.2
        # plan: a hull with a pointed bow, bottom narrower than the top
        top = [(-0.5 * L, -0.5 * w), (0.25 * L, -0.5 * w), (0.5 * L, 0.0), (0.25 * L, 0.5 * w), (-0.5 * L, 0.5 * w)]
        bot = [(-0.5 * L + 0.3, -0.3 * w), (0.22 * L, -0.3 * w), (0.47 * L, 0.0), (0.22 * L, 0.3 * w), (-0.5 * L + 0.3, 0.3 * w)]
        v = [(ox + x, yc + y, 0.9) for x, y in top] + [(ox + x, yc + y, -1.1) for x, y in bot]
        n = len(top)
        f = [(k, (k + 1) % n, n + (k + 1) % n, n + k) for k in range(n)]
        hull.add(v, [tuple(reversed(x)) for x in f], "boat_hull", smooth=False)
        hull.add(v[n:], [tuple(range(n))[::-1]], "boat_hull", smooth=False)
    # the deck across both hulls, a bulwark, tyre fenders along the sides
    hull.box((ox - 0.5, oy, 1.05), (length - 1.5, beam, 0.3), "boat_hull")
    hull.box((ox - 0.5, oy, 1.21), (length - 1.7, beam - 0.2, 0.02), "deck")
    for side in (-1, 1):
        hull.box((ox - 0.5, oy + side * (0.5 * beam - 0.05), 1.6), (length - 1.5, 0.1, 0.8), "boat_hull")
        for x in np.linspace(-5.5, 4.5, 5):
            a = np.arange(12) * TAU / 12
            ring = np.column_stack([ox + x + 0.35 * np.cos(a), np.full(12, oy + side * (0.5 * beam + 0.15)), 0.75 + 0.35 * np.sin(a)])
            hull.tube(ring, 0.12, "rubber", seg=6, closed=True)
    hull.build("Workboat hull", collection, mats)
    top = Builder()
    # wheelhouse forward: white, a band of windows, the roof's mast and lights
    wx = ox + 0.5 * length - 5.0
    top.box((wx, oy, 1.2 + 1.3), (3.8, beam - 2.2, 2.6), "white")
    top.box((wx + 1.92, oy, 1.2 + 1.9), (0.06, beam - 2.5, 1.0), "glass")
    for side in (-1, 1):
        top.box((wx, oy + side * (0.5 * (beam - 2.2) + 0.02), 1.2 + 1.9), (3.2, 0.05, 0.9), "glass")
    top.box((wx - 0.3, oy, 1.2 + 2.68), (4.6, beam - 1.8, 0.16), "boat_hull")
    top.cylinder((wx - 0.8, oy, 3.9), (wx - 0.8, oy, 6.4), 0.06, "white", seg=8)
    top.box((wx - 0.8, oy, 5.6), (0.1, 1.6, 0.1), "white")
    top.box((wx - 0.8, oy, 6.0), (0.25, 1.4, 0.1), "trim")
    for yy in (-0.7, 0.7):
        top.sphere((wx - 0.8, oy + yy, 5.7), 0.07, "white", 8, 5)
    # deck crane aft, folded, and a winch drum
    cx, cy = ox - 3.5, oy + 2.4
    top.cylinder((cx, cy, 1.22), (cx, cy, 2.6), 0.32, "crane", seg=14)
    j1 = np.array([cx, cy, 2.6])
    j2 = j1 + np.array([2.6, -0.8, 2.0])
    j3 = j2 + np.array([1.6, -0.5, -1.8])
    top.tube([j1, j2], 0.2, "crane", seg=8)
    top.tube([j2, j3], 0.16, "crane", seg=8)
    top.cylinder((ox - 5.6, oy - 1.0, 1.7), (ox - 5.6, oy + 1.0, 1.7), 0.45, "trim", seg=16)
    _railing(top, [[wx + 1.9, oy - 0.5 * (beam - 2.2), 3.96], [wx - 2.5, oy - 0.5 * (beam - 2.2), 3.96], [wx - 2.5, oy + 0.5 * (beam - 2.2), 3.96], [wx + 1.9, oy + 0.5 * (beam - 2.2), 3.96]], height=0.8)
    top.build("Workboat superstructure", collection, mats)


def _barge_matrix(site):
    raft = site["raft"]
    at = np.array(raft["at"], float)
    to = np.array(raft["toward"], float)
    u = (to - at) / np.linalg.norm(to - at)
    ang = math.atan2(u[1], u[0])
    return at, ang


def build_feed_lines(site, d, exits_world, axis, collection, mats, nodes):
    """One feed line per pen: from the barge's end to the grid's middle line,
    along it to the pen's row, across to the collar and over the water to the
    spreader, floating."""
    ns = len(nodes[0]) - 1
    axis = np.asarray(axis, float)[:2]
    hose = Builder()
    floats = Builder()
    cages = site["cages"]
    # the column line between the pens' columns (or the frame's first side)
    mid_i = ns // 2
    south = np.array(nodes[-1][mid_i], float)
    order = sorted(range(len(cages)), key=lambda c: -cages[c]["centre"][1])
    for k, c in enumerate(order):
        cx, cy = cages[c]["centre"]
        start = exits_world[k % len(exits_world)]
        off = (k - 0.5 * (len(order) - 1)) * 0.35
        p1 = start[:2] + 2.5 * axis
        p2 = south + np.array([off, -12.0])
        col_x = nodes[0][mid_i][0] + off
        p3 = np.array([col_x, cy])
        side = 1 if cx > col_x else -1
        entry = np.array([cx - side * d["R2"], cy])
        pts = [tuple(start), (p1[0], p1[1], 0.02)]
        # a gentle path: the barge's end, the bundle south of the frame, up the
        # middle line, across to the collar
        for q in (p2, np.array([col_x, south[1] - 2.0]), p3, entry):
            pts.append((q[0], q[1], 0.02))
        pts = _smooth_polyline(np.array(pts, float), 3.0)
        hose.tube(pts, FEED_LINE_R, "feed_hose", seg=8)
        # over the collar and across the water to the spreader
        over = [(entry[0], entry[1], 0.02), (cx - side * d["R1"], cy, d["top"] + 0.25), (cx - side * (d["Rn"] - 0.5), cy, 0.05), (cx - side * 1.2, cy, 0.1), (cx - side * 0.3, cy, 0.7)]
        hose.tube(_smooth_polyline(np.array(over, float), 0.6), FEED_LINE_R, "feed_hose", seg=8)
        for t in np.linspace(0.08, 0.9, 6):
            x = cx - side * ((d["Rn"] - 0.5) * (1 - t) + 1.2 * t)
            floats.sphere((x, cy, 0.08), 0.22, "float", 12, 6, scale=(1, 1, 0.8))
    hose.build("Feed lines", collection, mats)
    floats.build("Feed line floats", collection, mats)


def _smooth_polyline(p, step):
    """Resample a polyline every `step` m and round its corners."""
    seg = np.diff(p, axis=0)
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(seg, axis=1))])
    n = max(int(L[-1] / step), 2)
    s = np.linspace(0, L[-1], n + 1)
    q = np.column_stack([np.interp(s, L, p[:, k]) for k in range(3)])
    for _ in range(6):
        q[1:-1] = 0.25 * q[:-2] + 0.5 * q[1:-1] + 0.25 * q[2:]
    return q


# --- salmon ---------------------------------------------------------------

SALMON = {
    "preset": "salmonid/atlantic_salmon",  # the Procedural Fish add-on's
    "seeds": (1, 2, 3, 4),  # individuals
    "length": (0.60, 0.78),  # fork length (m): 3–5 kg growers
    "count": 16000,  # per pen: a picture's school (a full pen holds 10× more)
    "band": (5.0, 1.2),  # the school's inner radius, and its gap to the net (m)
    "depth": (1.5, 6.0, 17.0),  # least, most common, deepest (m)
    "speed": (0.4, 0.7),  # cruising, about one body length a second (m/s)
    "tail_beat": (1.4, 2.0),  # Hz at that speed
    "phases": 12,  # copies of each individual through one tail beat
    "keep_out": 3.0,  # no fish nearer the camera (m)
    "far": 8.0,  # beyond it (m from the camera) a fish is drawn in its far form
    "far_ratio": 0.12,  # the far form's share of the mesh's faces
}


def _salmon_variants(collection, S=SALMON):
    """One mesh per individual from the Procedural Fish add-on (its parts
    joined, modifiers applied), head along +x."""
    import importlib

    presets = importlib.import_module("bl_ext.user_default.procedural_fish.core.presets")
    fbuild = importlib.import_module("bl_ext.user_default.procedural_fish.blender.build")
    variants = []
    for k, seed in enumerate(S["seeds"]):
        genome = presets.load_preset(S["preset"])
        genome.seed = seed
        root = fbuild.build_fish(genome, scene=bpy.context.scene)
        root.location = (0, 0, 0)
        bpy.context.view_layer.update()
        parts = [c for c in root.children_recursive if c.type == "MESH"]
        bpy.ops.object.select_all(action="DESELECT")
        for p in parts:
            p.select_set(True)
        body = next(p for p in parts if p.name.startswith("Body"))
        bpy.context.view_layer.objects.active = body
        bpy.ops.object.convert(target="MESH")
        bpy.ops.object.join()
        fish = bpy.context.view_layer.objects.active
        fish.parent = None
        fish.matrix_world = Matrix.Identity(4)
        fish.name = f"Salmon {k + 1}"
        fish.data.name = f"Salmon {k + 1}"
        for c in list(fish.users_collection):
            c.objects.unlink(fish)
        collection.objects.link(fish)
        bpy.data.objects.remove(root, do_unlink=True)
        variants.append(fish)
    empty = bpy.data.collections.get("Procedural Fish")
    if empty is not None and not empty.all_objects:
        bpy.data.collections.remove(empty)
    return variants


def tail_beat(x, length, phase):
    """The lateral offset (m) of a swimming salmon's body at `x` (m along
    it, the head at 0) at `phase` (radians) of its tail beat: a wave of one
    body length running tailwards whose amplitude grows from 2 % of the
    length at the head to 10 % at the tail (carangiform; Videler 1993)."""
    s = np.clip(x / length, 0.0, 1.0)
    amplitude = length * (0.02 - 0.0825 * s + 0.1625 * s * s)
    return amplitude * np.sin(TAU * s / 1.0 - phase)


def _far_salmon_material():
    """A distant salmon's look, cheap to shade: a dark blue-grey back over
    silver flanks to a white belly, by height in the fish (the add-on's
    shader, 311 nodes, doubles a frame's samples when 128,000 fish carry
    it, and its scales show only within a few metres)."""

    def extra(mat, nt, bsdf):
        tc = _node(nt, "ShaderNodeTexCoord", (-1000, 0))
        sep = _node(nt, "ShaderNodeSeparateXYZ", (-800, 0))
        nt.links.new(tc.outputs["Object"], sep.inputs[0])
        rng = _node(nt, "ShaderNodeMapRange", (-600, 0))
        rng.inputs["From Min"].default_value = -0.07
        rng.inputs["From Max"].default_value = 0.08
        nt.links.new(sep.outputs["Z"], rng.inputs["Value"])
        ramp = _node(nt, "ShaderNodeValToRGB", (-400, 0))
        els = ramp.color_ramp.elements
        els[0].position, els[0].color = 0.0, (0.36, 0.38, 0.39, 1.0)
        els[1].position, els[1].color = 0.85, (0.035, 0.05, 0.065, 1.0)
        mid = els.new(0.55)
        mid.color = (0.20, 0.23, 0.25, 1.0)
        nt.links.new(rng.outputs["Result"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])

    return _principled("Salmon far", (0.2, 0.23, 0.25), roughness=0.45, metallic=0.3, extra=extra)


def _tail_phases(variants, collection, S=SALMON):
    """Each individual bent through its tail beat: `phases` copies of its
    mesh, linked in order (variant-major); then the same in a far form
    (decimated to `far_ratio`, `Salmon far`'s plain shading), so that the
    instance index `far · variants · phases + variant · phases + phase`
    picks one."""
    P = S["phases"]
    far_mat = _far_salmon_material()
    out = []
    for far in (False, True):
        for k, fish in enumerate(variants):
            base = fish.data
            if far:
                dec = fish.modifiers.new("Far", "DECIMATE")
                dec.ratio = S["far_ratio"]
                dg = bpy.context.evaluated_depsgraph_get()
                base = bpy.data.meshes.new_from_object(fish.evaluated_get(dg))
                fish.modifiers.remove(dec)
                base.materials.clear()
                base.materials.append(far_mat)
            co = np.empty(3 * len(base.vertices))
            base.vertices.foreach_get("co", co)
            co = co.reshape(-1, 3)
            head, length = co[:, 0].max(), np.ptp(co[:, 0])
            for p in range(P):
                me = base.copy()
                me.name = f"Salmon {'far' if far else 'near'} {k + 1} beat {p:02d}"
                bent = co.copy()
                bent[:, 1] += tail_beat(head - co[:, 0], length, TAU * p / P)
                me.vertices.foreach_set("co", bent.ravel())
                me.update()
                obj = bpy.data.objects.new(me.name, me)
                collection.objects.link(obj)
                out.append(obj)
            if far:
                bpy.data.meshes.remove(base)
    return out


def _gn(ng, kind, inputs=(), loc=(0, 0), **props):
    """A node in geometry-node tree `ng`: `props` set on it, then `inputs`
    by socket index (a socket is linked, anything else is a default)."""
    node = ng.nodes.new(kind)
    node.location = loc
    for k, v in props.items():
        setattr(node, k, v)
    for i, v in enumerate(inputs):
        if v is None:
            continue
        if isinstance(v, bpy.types.NodeSocket):
            ng.links.new(v, node.inputs[i])
        else:
            node.inputs[i].default_value = v
    return node


def _school_nodes(phase_col, rest, S=SALMON):
    """Geometry nodes: each point a salmon circling the pen.

    The points carry the fish's still place in the ring (`r0`, `th0`, `z0`),
    its speed round (`w`, rad/s), tail beat (`tb`, Hz) and its phase (`ph`),
    its individual (`var`), size (`scale`) and attitude (`yaw`, `pitch`,
    `roll`), and the row of the net at its depth (`row`, `zrow`). At the
    picture's seconds T (Scene Time) it is at angle θ = th0 + w·T, facing
    along the ring, and bent through its tail beat (the instance of phase
    ⌊ph + tb·T·phases⌋). With a net object (`Net`, `Follow` 1) it moves as
    the net moved it: the chord from the net's meridian at θ to the opposite
    one, at the fish's depth row, displaced by the two nodes' displacements
    weighted by where the fish lies on it, so a school stays inside a net
    the current pushes in (`net_motion.py`'s nodes, rows of `M` meridians)."""
    ng = bpy.data.node_groups.new("Salmon school", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    s_net = ng.interface.new_socket("Net", in_out="INPUT", socket_type="NodeSocketObject")
    s_follow = ng.interface.new_socket("Follow", in_out="INPUT", socket_type="NodeSocketFloat")
    s_follow.default_value = 0.0
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gin = ng.nodes.new("NodeGroupInput")
    gout = ng.nodes.new("NodeGroupOutput")
    M, Rn, P = rest["meridians"], rest["Rn"], S["phases"]

    def attr(name, kind="FLOAT"):
        return _gn(ng, "GeometryNodeInputNamedAttribute", [name], data_type=kind).outputs["Attribute"]

    def m(op, a, b=None, c=None):
        return _gn(ng, "ShaderNodeMath", [a, b, c], operation=op).outputs[0]

    def v(op, a, b=None, scale=None):
        node = _gn(ng, "ShaderNodeVectorMath", [a, b], operation=op)
        if scale is not None:
            if isinstance(scale, bpy.types.NodeSocket):
                ng.links.new(scale, node.inputs["Scale"])
            else:
                node.inputs["Scale"].default_value = scale
        return node.outputs["Vector"]

    def xyz(x, y, z):
        return _gn(ng, "ShaderNodeCombineXYZ", [x, y, z]).outputs[0]

    def to_int(x):
        return _gn(ng, "FunctionNodeFloatToInt", [x], rounding_mode="ROUND").outputs[0]

    T = _gn(ng, "GeometryNodeInputSceneTime").outputs["Seconds"]
    r0, th0, z0 = attr("r0"), attr("th0"), attr("z0")
    theta = m("ADD", th0, m("MULTIPLY", attr("w"), T))
    bob = m("MULTIPLY", attr("bob"), m("SINE", m("ADD", m("MULTIPLY", T, 0.4), th0)))
    still = xyz(m("MULTIPLY", r0, m("COSINE", theta)), m("MULTIPLY", r0, m("SINE", theta)), m("ADD", z0, bob))

    # the net's displacement along the fish's chord
    mf = m("FLOORED_MODULO", m("FLOOR", m("ADD", m("MULTIPLY", theta, M / TAU), 0.5)), M)
    row = m("MULTIPLY", attr("row"), M)
    ia = to_int(m("ADD", row, mf))
    ib = to_int(m("ADD", row, m("FLOORED_MODULO", m("ADD", mf, M // 2), M)))
    thm = m("MULTIPLY", mf, TAU / M)
    ca, sa = m("MULTIPLY", m("COSINE", thm), Rn), m("MULTIPLY", m("SINE", thm), Rn)
    zrow = attr("zrow")
    rest_a = xyz(ca, sa, zrow)
    rest_b = xyz(m("MULTIPLY", ca, -1.0), m("MULTIPLY", sa, -1.0), zrow)
    info = _gn(ng, "GeometryNodeObjectInfo", transform_space="ORIGINAL")
    ng.links.new(gin.outputs[s_net.identifier], info.inputs["Object"])
    pos = _gn(ng, "GeometryNodeInputPosition").outputs[0]
    pa = _gn(ng, "GeometryNodeSampleIndex", [info.outputs["Geometry"], pos, ia], data_type="FLOAT_VECTOR", domain="POINT").outputs[0]
    pb = _gn(ng, "GeometryNodeSampleIndex", [info.outputs["Geometry"], pos, ib], data_type="FLOAT_VECTOR", domain="POINT").outputs[0]
    da, db = v("SUBTRACT", pa, rest_a), v("SUBTRACT", pb, rest_b)
    rho = m("MULTIPLY", m("DIVIDE", r0, Rn), m("COSINE", m("SUBTRACT", theta, thm)))
    wa = m("ADD", m("MULTIPLY", rho, 0.5), 0.5)
    shift = v("ADD", v("SCALE", da, scale=wa), v("SCALE", db, scale=m("SUBTRACT", 1.0, wa)))
    shift = v("SCALE", shift, scale=gin.outputs[s_follow.identifier])
    where = v("ADD", still, shift)

    pts = _gn(ng, "GeometryNodeMeshToPoints", [gin.outputs[0]])
    setp = _gn(ng, "GeometryNodeSetPosition", [pts.outputs[0], None, where])
    # none within `keep_out` m of the camera: a fish swimming through the
    # lens fills the picture with its scale pattern
    cam = _gn(ng, "GeometryNodeInputActiveCamera").outputs[0]
    cam_info = _gn(ng, "GeometryNodeObjectInfo", transform_space="RELATIVE")
    ng.links.new(cam, cam_info.inputs["Object"])
    near = _gn(ng, "ShaderNodeVectorMath", [_gn(ng, "GeometryNodeInputPosition").outputs[0], cam_info.outputs["Location"]], operation="DISTANCE").outputs["Value"]
    near = m("LESS_THAN", near, S["keep_out"])
    setp = _gn(ng, "GeometryNodeDeleteGeometry", [setp.outputs[0], near], domain="POINT")
    info_c = _gn(ng, "GeometryNodeCollectionInfo", [phase_col, True, True])
    yaw = m("ADD", m("ADD", theta, 0.5 * math.pi), attr("yaw"))
    euler = xyz(attr("roll"), attr("pitch"), yaw)
    rot = _gn(ng, "FunctionNodeEulerToRotation", [euler]).outputs[0]
    beat = m("FLOORED_MODULO", m("FLOOR", m("ADD", attr("ph"), m("MULTIPLY", m("MULTIPLY", attr("tb"), T), P))), P)
    # the far form beyond `far` m of the camera
    dist = _gn(ng, "ShaderNodeVectorMath", [_gn(ng, "GeometryNodeInputPosition").outputs[0], cam_info.outputs["Location"]], operation="DISTANCE").outputs["Value"]
    far = m("MULTIPLY", m("GREATER_THAN", dist, S["far"]), rest["variants"] * P)
    index = to_int(m("ADD", m("ADD", m("MULTIPLY", attr("var"), P), beat), far))
    inst = _gn(ng, "GeometryNodeInstanceOnPoints", [setp.outputs[0], None, info_c.outputs[0], True, index, rot, attr("scale")])
    ng.links.new(inst.outputs["Instances"], gout.inputs[0])
    return ng


def build_salmon(site, d, pens, collection, nets=None, S=SALMON, rng_seed=7):
    """A school circling in each of `pens` (indices into the site's cages):
    salmon in a pen swim round in a ring, all one way, deeper by day; the
    add-on's individuals, bent through their tail beats, on points in a band
    between `band[0]` m from the centre and the net, `depth` m down. With
    `nets` (pen index → its moving net object, `build_motion`) each school
    follows its net's deformation; otherwise the nets are the still ones."""
    variants = _collection("Salmon variants", collection)
    fish = _salmon_variants(variants)
    beats = _collection("Salmon tail beats", collection)
    _tail_phases(fish, beats)
    for name in ("Salmon variants", "Salmon tail beats"):
        lc = bpy.context.view_layer.layer_collection.children[ROOT].children["Salmon"].children[name]
        lc.exclude = True
    net = net_motion.PenNet()
    rows_z = net.rest[: net.n_wall * net.M : net.M, 2]  # the wall's rows, top down
    group = _school_nodes(beats, {"meridians": net.M, "Rn": d["Rn"], "variants": len(fish)})
    base = max(f.dimensions.x for f in fish)
    rng = np.random.default_rng(rng_seed)
    schools = []
    for k in pens:
        n = S["count"]
        r0, gap = S["band"]
        r1 = d["Rn"] - gap
        r = np.sqrt(rng.uniform(r0**2, r1**2, n))
        th = rng.uniform(0, TAU, n)
        zmin, zmode, zmax = S["depth"]
        z = -rng.triangular(zmin, zmode, zmax, n)
        row = np.clip(np.searchsorted(-rows_z, -z), 0, len(rows_z) - 1)
        attrs = {
            "r0": r,
            "th0": th,
            "z0": z,
            "w": rng.uniform(*S["speed"], n) / r,  # anticlockwise
            "tb": rng.uniform(*S["tail_beat"], n),
            "ph": rng.uniform(0, S["phases"], n),
            "bob": rng.uniform(0.0, 0.25, n),
            "yaw": rng.normal(0, 0.18, n),
            "pitch": rng.normal(0, 0.07, n),
            "roll": rng.normal(0, 0.05, n),
            "scale": rng.uniform(*S["length"], n) / base,
            "var": rng.integers(0, len(fish), n).astype(float),
            "row": row.astype(float),
            "zrow": rows_z[row],
        }
        mesh = bpy.data.meshes.new(f"Salmon school {k + 1}")
        mesh.vertices.add(n)
        mesh.vertices.foreach_set("co", np.zeros(3 * n, np.float32))
        for name, values in attrs.items():
            a = mesh.attributes.new(name, "FLOAT", "POINT")
            a.data.foreach_set("value", np.asarray(values, np.float32))
        obj = bpy.data.objects.new(f"Salmon school {k + 1}", mesh)
        collection.objects.link(obj)
        obj.location = (*site["cages"][k]["centre"], 0.0)
        mod = obj.modifiers.new("School", "NODES")
        mod.node_group = group
        sockets = {i.name: i.identifier for i in group.interface.items_tree if i.in_out == "INPUT"}
        if nets is not None and k in nets:
            getattr(mod.properties.inputs, sockets["Net"]).value = nets[k]
            getattr(mod.properties.inputs, sockets["Follow"]).value = 1.0
        schools.append(obj)
    return schools


# --- scene ----------------------------------------------------------------


def sun_position(when, lon, lat):
    """The sun's elevation and azimuth (degrees; azimuth clockwise from
    north) at the aware datetime `when`: the Astronomical Almanac's low-
    precision formulas (about 0.01° in 1950–2050), with Sæmundsson's
    refraction above the horizon."""
    n = when.timestamp() / 86400.0 + 2440587.5 - 2451545.0
    L = (280.460 + 0.9856474 * n) % 360.0
    g = math.radians((357.528 + 0.9856003 * n) % 360.0)
    lam = math.radians(L + 1.915 * math.sin(g) + 0.020 * math.sin(2 * g))
    eps = math.radians(23.439 - 4.0e-7 * n)
    ra = math.atan2(math.cos(eps) * math.sin(lam), math.cos(lam))
    dec = math.asin(math.sin(eps) * math.sin(lam))
    gmst = (18.697374558 + 24.06570982441908 * n) % 24.0
    ha = math.radians(gmst * 15.0 + lon) - ra
    la = math.radians(lat)
    el = math.degrees(math.asin(math.sin(la) * math.sin(dec) + math.cos(la) * math.cos(dec) * math.cos(ha)))
    az = math.degrees(math.atan2(-math.sin(ha), math.tan(dec) * math.cos(la) - math.sin(la) * math.cos(ha))) % 360.0
    if el > -1.0:
        el += 1.02 / math.tan(math.radians(el + 10.3 / (el + 5.11))) / 60.0
    return el, az


def set_sun(when, site):
    """The sky and the sun lamp for the site (`site.json`'s origin) at the
    aware datetime `when`: the sky texture's sun where the sun is, the lamp
    along it, weaker and warmer as it sinks (air mass), off below the
    horizon (the sky's twilight lights the scene then). Returns the
    elevation."""
    el, az = sun_position(when, *site["origin_lonlat"])
    sky = bpy.data.worlds[bpy.context.scene.world.name].node_tree.nodes["Sky"]
    sky.sun_elevation = math.radians(max(el, -6.0))
    sky.sun_rotation = math.radians(-az)
    sun = bpy.data.objects["Sun"]
    a, e = math.radians(az), math.radians(max(el, 0.5))
    to_sun = Vector((math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)))
    sun.rotation_euler = (-to_sun).to_track_quat("-Z", "Y").to_euler()
    # the direct beam through the air mass (Kasten–Young), against the
    # 24° sun the scene was lit for (3.5)
    def beam(elev):
        if elev <= -0.5:
            return 0.0
        z = math.radians(90.0 - max(elev, 0.0))
        m = 1.0 / (math.cos(z) + 0.50572 * (96.07995 - math.degrees(z)) ** -1.6364)
        return 0.7 ** (m**0.678)

    sun.data.energy = 3.5 * beam(el) / beam(24.0)
    warm = min(max((12.0 - el) / 12.0, 0.0), 1.0)
    sun.data.color = (1.0, 0.95 - 0.25 * warm, 0.88 - 0.45 * warm)
    return el


def setup_world(sun_elevation=24.0, sun_azimuth=215.0):
    scene = bpy.context.scene
    world = scene.world or bpy.data.worlds.new("World")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = _node(nt, "ShaderNodeOutputWorld", (300, 0))
    bg = _node(nt, "ShaderNodeBackground", (100, 0))
    sky = nt.nodes.new("ShaderNodeTexSky")
    sky.name = "Sky"
    sky.location = (-200, 0)
    sky.sky_type = "MULTIPLE_SCATTERING"
    sky.sun_disc = False
    sky.sun_elevation = math.radians(sun_elevation)
    # Blender's sky: rotation 0 puts the sun along +y (north here); azimuth is
    # clockwise from north
    sky.sun_rotation = math.radians(-sun_azimuth)
    sky.altitude = 10.0
    sky.air_density = 1.0
    sky.aerosol_density = 0.8
    nt.links.new(sky.outputs[0], bg.inputs[0])
    bg.inputs[1].default_value = 0.28
    nt.links.new(bg.outputs[0], out.inputs[0])
    sun = bpy.data.objects.get("Sun")
    if sun is None:
        sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
        scene.collection.objects.link(sun)
    sun.data.energy = 3.5
    sun.data.angle = math.radians(0.53)
    sun.data.color = (1.0, 0.95, 0.88)
    az = math.radians(sun_azimuth)
    el = math.radians(sun_elevation)
    to_sun = Vector((math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)))
    sun.rotation_euler = (-to_sun).to_track_quat("-Z", "Y").to_euler()


def setup_render(quality="preview"):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
            prefs.refresh_devices()
            for dev in prefs.devices:
                dev.use = dev.type == kind
            scene.cycles.device = "GPU"
            break
        except TypeError:
            continue
    q = QUALITY[quality]
    scene.cycles.samples = q["samples"]
    scene.cycles.use_denoising = True
    # on the GPU: OpenImageDenoise on a small CPU takes longer than the
    # samples (10 s a 1080p frame on 4 cores against 0.1 s a sample on a 3090)
    scene.cycles.denoising_use_gpu = scene.cycles.device == "GPU"
    scene.cycles.max_bounces = 8
    scene.cycles.transparent_max_bounces = 24
    scene.cycles.volume_bounces = 1
    scene.cycles.volume_step_rate = 4.0
    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.render.resolution_percentage = q["scale"]
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = -0.7
    scene.render.film_transparent = False


def _camera(name, loc, target, lens, collection):
    cam = bpy.data.objects.get(name)
    if cam is None:
        cam = bpy.data.objects.new(name, bpy.data.cameras.new(name))
        collection.objects.link(cam)
    cam.location = loc
    cam.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    cam.data.lens = lens
    cam.data.clip_start = 0.1
    cam.data.clip_end = 30000.0
    return cam


def setup_cameras(site, barge_at, collection):
    cages = [np.array(c["centre"]) for c in site["cages"]]
    sw = min(cages, key=lambda c: c[0] + c[1])
    cams = {}
    cams["overview"] = _camera("Cam overview", (-430, -700, 230), (-30, -110, -10), 32, collection)
    cams["pen"] = _camera("Cam pen", (sw[0] + 40, sw[1] - 52, 9.0), (sw[0] - 4, sw[1] + 6, -1.5), 24, collection)
    cams["barge"] = _camera("Cam barge", (barge_at[0] + 48, barge_at[1] - 30, 14), (barge_at[0] + 4, barge_at[1] + 10, 3), 30, collection)
    cams["collar"] = _camera("Cam collar", (sw[0] + 8, sw[1] - 33, 2.6), (sw[0] - 4, sw[1] - 22, 0.6), 24, collection)
    cams["top"] = _camera("Cam top", (0, -60, 900), (0, -60, 0), 40, collection)
    # inside the south-west pen, 6 m down, looking out across the school to
    # the net on the sun's side
    a, b = math.radians(150), math.radians(205)
    cams["under"] = _camera(
        "Cam under",
        (sw[0] + 9 * math.cos(a), sw[1] + 9 * math.sin(a), -6.0),
        (sw[0] + 25 * math.cos(b), sw[1] + 25 * math.sin(b), -3.0),
        18,
        collection,
    )
    # under water west of the western column's two northern pens, across
    # the shore current, from below their nets' tops (`set_water` clears the
    # water for it: `CLARITY`)
    west = sorted((c for c in cages if c[0] < np.mean([q[0] for q in cages])), key=lambda c: -c[1])[:2]
    mid = 0.5 * (west[0] + west[1])
    cams["nets"] = _camera("Cam nets", (mid[0] - 82, mid[1] - 1, -17.0), (mid[0] + 1, mid[1] - 7, -12.0), 18, collection)
    return cams


def build(site_dir, quality="preview", parts=("terrain", "sea", "pens", "mooring", "barge", "feed", "salmon"), motion=None):
    """Build (or rebuild) the site from `site_dir` (site.json, terrain.npz);
    with `motion` (a `net_motion.py` output directory) the nets move with the
    run's currents and everything afloat with its tide (`build_motion`)."""
    site_dir = Path(site_dir)
    site = json.loads((site_dir / "site.json").read_text())
    _clear(ROOT)
    root = _collection(ROOT)
    mats = materials()
    d = pen_dims()
    report = {}

    terrain = None
    if "terrain" in parts or "mooring" in parts:
        tcol = _collection("Terrain", root)
        if "terrain" in parts:
            terrain = build_terrain(site_dir, tcol, mats)
        else:
            terrain = Terrain(site_dir / "terrain.npz")
    if "sea" in parts:
        build_sea(_collection("Sea", root), mats)

    corners = np.array(site["frame"]["corners"])
    frame_angle = math.atan2(*(corners[1] - corners[0])[::-1])
    if "pens" in parts:
        template = _collection("Pen template", root)
        build_pen(template, mats, moving=motion is not None)
        template.hide_render = False
        lc = bpy.context.view_layer.layer_collection.children[ROOT].children["Pen template"]
        lc.exclude = True
        pens = _collection("Pens", root)
        for k, c in enumerate(site["cages"]):
            inst = bpy.data.objects.new(f"Pen {k + 1}", None)
            inst.instance_type = "COLLECTION"
            inst.instance_collection = template
            inst.location = (*c["centre"], 0.0)
            inst.rotation_euler = (0, 0, frame_angle)
            pens.objects.link(inst)
        report["pens"] = len(site["cages"])
    if "mooring" in parts:
        lines = build_mooring(site, terrain, d, _collection("Mooring", root), mats)
        report["anchor_lines"] = len(lines)
    at, ang = _barge_matrix(site)
    if "barge" in parts:
        bcol = _collection("Feed barge", root)
        exits = build_barge(bcol, mats)
        M = Matrix.Translation((at[0], at[1], 0.0)) @ Matrix.Rotation(ang, 4, "Z")
        for o in bcol.objects:
            o.matrix_world = M
        exits_world = [np.array(M @ Vector(e))[:3] for e in exits]
        if "feed" in parts:
            axis = (math.cos(ang), math.sin(ang))
            build_feed_lines(site, d, exits_world, axis, _collection("Feed lines", root), mats, site["frame"]["nodes"])
    nets = None
    if motion is not None:
        report["motion"] = build_motion(site, motion, root, mats)
        nets = {k: bpy.data.objects[f"{MOTION_PARTS['net'][0]} {k + 1}"] for k in range(len(site["cages"]))}
    if "salmon" in parts:
        pens = range(len(site["cages"]))
        build_salmon(site, d, pens, _collection("Salmon", root), nets=nets)
        report["salmon"] = SALMON["count"] * len(pens)
        if motion is not None:
            _tide(json.loads((Path(motion) / "motion.json").read_text()))  # the schools afloat too
    cams = setup_cameras(site, at, _collection("Cameras", root))
    setup_world()
    setup_render(quality)
    bpy.context.scene.camera = cams["overview"]
    report["objects"] = sum(1 for _ in root.all_objects)
    return report


def export_gltf(out_dir):
    """`pen.glb` (the template's collar, walkway, poles, centre float, sinker
    tube and ropes about the pen's centre; not the nets, whose look is a
    procedural shader glTF does not carry) and `barge.glb` (barge and
    workboat in the barge's frame: x along it, the feed lines' end at +x),
    for a viewer that places them itself. Materials go as their base colour."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sets = {
        "pen": [o for o in bpy.data.collections["Pen template"].objects if o.name not in ("Pen net", "Pen bird net")],
        "barge": list(bpy.data.collections["Feed barge"].objects),
    }
    window = bpy.context.window
    home = window.scene
    written = {}
    for name, objs in sets.items():
        tmp = bpy.data.scenes.new(f"export {name}")
        copies = []
        for o in objs:
            c = bpy.data.objects.new(o.name, o.data)
            tmp.collection.objects.link(c)
            copies.append(c)
        window.scene = tmp
        try:
            path = out / f"{name}.glb"
            bpy.ops.export_scene.gltf(filepath=str(path.resolve()), export_format="GLB", use_active_scene=True, export_apply=True)
            written[name] = round(path.stat().st_size / 1e6, 2)
        finally:
            window.scene = home
            for c in copies:
                bpy.data.objects.remove(c, do_unlink=True)
            bpy.data.scenes.remove(tmp)
    return written


# --- the nets in motion ---------------------------------------------------

MOTION_PARTS = {  # net_motion's part: object name, material
    "net": ("Net", "net"),
    "ropes": ("Net ropes", "rope_net"),
    "tube": ("Sinker tube", "hdpe"),
    "chains": ("Sinker chains", "chain"),
    "weight": ("Net weight", "chain"),
    "hose": ("Lift hose", "feed_hose"),
}
# what floats, and so rises and falls with the tide
AFLOAT = ("Sea", "Pens", "Nets in motion", "Mooring", "Feed barge", "Feed lines", "Salmon")


def _tube_nodes():
    """Geometry nodes: a mesh's edges as round tubes of a radius, in a
    material."""
    ng = bpy.data.node_groups.get("Lines to tubes")
    if ng is not None:
        return ng
    ng = bpy.data.node_groups.new("Lines to tubes", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Radius", in_out="INPUT", socket_type="NodeSocketFloat")
    ng.interface.new_socket("Material", in_out="INPUT", socket_type="NodeSocketMaterial")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    n, L = ng.nodes, ng.links
    gin, gout = n.new("NodeGroupInput"), n.new("NodeGroupOutput")
    to_curve = n.new("GeometryNodeMeshToCurve")
    circle = n.new("GeometryNodeCurvePrimitiveCircle")
    circle.inputs["Resolution"].default_value = 8
    to_mesh = n.new("GeometryNodeCurveToMesh")
    to_mesh.inputs["Fill Caps"].default_value = True
    smooth = n.new("GeometryNodeSetShadeSmooth")
    mat = n.new("GeometryNodeSetMaterial")
    L.new(gin.outputs["Geometry"], to_curve.inputs["Mesh"])
    L.new(gin.outputs["Radius"], circle.inputs["Radius"])
    L.new(to_curve.outputs["Curve"], to_mesh.inputs["Curve"])
    L.new(circle.outputs["Curve"], to_mesh.inputs["Profile Curve"])
    L.new(to_mesh.outputs["Mesh"], smooth.inputs["Geometry"])
    L.new(smooth.outputs["Geometry"], mat.inputs["Geometry"])
    L.new(gin.outputs["Material"], mat.inputs["Material"])
    L.new(mat.outputs["Geometry"], gout.inputs["Geometry"])
    return ng


def _edge_mesh(name, verts, edges, collection):
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(verts))
    mesh.vertices.foreach_set("co", np.asarray(verts, np.float32).ravel())
    mesh.edges.add(len(edges))
    mesh.edges.foreach_set("vertices", np.asarray(edges, np.int32).ravel())
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    return obj


def build_motion(site, motion_dir, root, mats):
    """Each pen's net, ropes, sinker tube, chains, weight and lift hose as
    `net_motion.py` moved them (a Mesh Cache modifier on each part's PC2
    file, linear between its solved frames), the timeline at its frames, and
    the tide: an empty `Tide` at the run's surface that everything afloat
    (`AFLOAT`) hangs from."""
    motion_dir = Path(motion_dir).resolve()
    meta = json.loads((motion_dir / "motion.json").read_text())
    net = net_motion.PenNet(loads=meta["loads"])
    parts = {p: len(net.vertices(net.rest, p)) for p in net_motion.PARTS}
    if parts != meta["parts"]:
        raise ValueError(f"{motion_dir} was solved on another net ({meta['parts']} against {parts})")
    every = meta["every"]
    col = _collection("Nets in motion", bpy.data.collections[ROOT])
    tubes = _tube_nodes()
    sockets = {i.name: i.identifier for i in tubes.interface.items_tree if i.in_out == "INPUT"}
    radius = dict(net_motion.PARTS, tube=0.5 * PEN["sinker_d"])
    for k, cage in enumerate(site["cages"]):
        for part, (label, mat) in MOTION_PARTS.items():
            name = f"{label} {k + 1}"
            V = net.vertices(net.rest, part)
            if part == "net":
                b = Builder()
                faces = [tuple(f) for f in net.quads] + [tuple(f) for f in net.tris]
                uvs = [u.tolist() for u in net.uv_quads] + [u.tolist() for u in net.uv_tris]
                b.add(V, faces, mat, True, uvs)
                obj = b.build(name, col, mats)
            else:
                obj = _edge_mesh(name, V, net.lines[part][3], col)
                mod = obj.modifiers.new("Tubes", "NODES")
                mod.node_group = tubes
                inputs = mod.properties.inputs  # Blender 5's modifier inputs
                getattr(inputs, sockets["Radius"]).value = radius[part]
                getattr(inputs, sockets["Material"]).value = mats[mat]
            obj.location = (*cage["centre"], 0.0)
            cache = obj.modifiers.new("Motion", "MESH_CACHE")
            cache.cache_format = "PC2"
            cache.filepath = str(motion_dir / f"{part}_{k + 1}.pc2")
            cache.interpolation = "LINEAR"
            # Blender reads sample `frame·scale − frame_start`: frame 1 + every·k is sample k
            cache.frame_scale = 1.0 / every
            cache.frame_start = 1.0 / every
            # the cache before the tubes
            while obj.modifiers[0] != cache:
                with bpy.context.temp_override(object=obj):
                    bpy.ops.object.modifier_move_up(modifier=cache.name)
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, meta["n_frames"]
    scene.render.fps = meta["fps"]
    _tide(meta)
    return {"pens": len(site["cages"]), "frames": meta["n_frames"]}


STREAKS = {
    "height": 0.3,  # over the mean surface (m), the trails afloat with the tide
    "radius": 0.45,  # the ribbons' (m): about a pixel at 1.5 km in 1080p
    "speed_top": 0.8,  # m/s, the colour ramp's white end
    "strength": 3.0,  # emission
}


def _streak_material(S=STREAKS):
    """The trails' glow: blue to cyan to white with the speed (`speed`,
    m/s), fading towards each trail's tail (`trail`, 0 at the head) and
    where the water is nearly still."""
    mat = bpy.data.materials.get("Current streak") or bpy.data.materials.new("Current streak")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = _node(nt, "ShaderNodeOutputMaterial", (700, 0))
    trail = _node(nt, "ShaderNodeAttribute", (-900, 200))
    trail.attribute_name = "trail"
    speed = _node(nt, "ShaderNodeAttribute", (-900, -100))
    speed.attribute_name = "speed"
    ramp = _node(nt, "ShaderNodeValToRGB", (-500, -100))
    els = ramp.color_ramp.elements
    els[0].position, els[0].color = 0.0, (0.05, 0.30, 1.0, 1.0)
    els[1].position, els[1].color = 1.0, (1.0, 1.0, 1.0, 1.0)
    mid = els.new(0.45)
    mid.color = (0.15, 0.85, 1.0, 1.0)
    nt.links.new(_math(nt, "DIVIDE", speed.outputs["Fac"], S["speed_top"], clamp=True), ramp.inputs["Fac"])
    emit = _node(nt, "ShaderNodeEmission", (0, -100), Strength=S["strength"])
    nt.links.new(ramp.outputs["Color"], emit.inputs["Color"])
    fade = _math(nt, "POWER", _math(nt, "SUBTRACT", 1.0, trail.outputs["Fac"], clamp=True), 1.5)
    still = _node(nt, "ShaderNodeMapRange", (-500, 300))
    still.inputs["From Min"].default_value = 0.02
    still.inputs["From Max"].default_value = 0.10
    still.interpolation_type = "SMOOTHSTEP"
    nt.links.new(speed.outputs["Fac"], still.inputs["Value"])
    alpha = _math(nt, "MULTIPLY", fade, still.outputs["Result"])
    # the whole layer's opacity, for fading it in and out (`promo.py`)
    opacity = _node(nt, "ShaderNodeValue", (-200, 400))
    opacity.name = opacity.label = "Opacity"
    opacity.outputs[0].default_value = 1.0
    alpha = _math(nt, "MULTIPLY", alpha, opacity.outputs[0])
    clear = _node(nt, "ShaderNodeBsdfTransparent", (0, 150))
    mix = _node(nt, "ShaderNodeMixShader", (400, 0))
    nt.links.new(alpha, mix.inputs[0])
    nt.links.new(clear.outputs[0], mix.inputs[1])
    nt.links.new(emit.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    mat.surface_render_method = "BLENDED"
    return mat


def _streak_nodes():
    """Geometry nodes: the trails (edges) as round ribbons, with each
    point's `speed` (its segment's length times `Speed per metre`, the
    picture's frames per second of flow) for the material; `trail` passes
    through."""
    ng = bpy.data.node_groups.get("Streak ribbons")
    if ng is not None:
        return ng
    ng = bpy.data.node_groups.new("Streak ribbons", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    s_r = ng.interface.new_socket("Radius", in_out="INPUT", socket_type="NodeSocketFloat")
    s_r.default_value = STREAKS["radius"]
    s_m = ng.interface.new_socket("Material", in_out="INPUT", socket_type="NodeSocketMaterial")
    s_k = ng.interface.new_socket("Speed per metre", in_out="INPUT", socket_type="NodeSocketFloat")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gin, gout = ng.nodes.new("NodeGroupInput"), ng.nodes.new("NodeGroupOutput")
    nb = _gn(ng, "GeometryNodeInputNamedAttribute", ["nb"], data_type="INT").outputs["Attribute"]
    pos = _gn(ng, "GeometryNodeInputPosition").outputs[0]
    there = _gn(ng, "GeometryNodeSampleIndex", [gin.outputs[0], pos, nb], data_type="FLOAT_VECTOR", domain="POINT").outputs[0]
    dist = _gn(ng, "ShaderNodeVectorMath", [pos, there], operation="DISTANCE").outputs["Value"]
    speed = _gn(ng, "ShaderNodeMath", [dist, gin.outputs[s_k.identifier]], operation="MULTIPLY").outputs[0]
    store = _gn(ng, "GeometryNodeStoreNamedAttribute", [gin.outputs[0], None, "speed", speed], data_type="FLOAT", domain="POINT")
    to_curve = _gn(ng, "GeometryNodeMeshToCurve", [store.outputs[0]])
    circle = _gn(ng, "GeometryNodeCurvePrimitiveCircle", [6])
    ng.links.new(gin.outputs[s_r.identifier], circle.inputs["Radius"])
    to_mesh = _gn(ng, "GeometryNodeCurveToMesh", [to_curve.outputs[0], circle.outputs["Curve"]])
    setm = _gn(ng, "GeometryNodeSetMaterial", [to_mesh.outputs[0]])
    ng.links.new(gin.outputs[s_m.identifier], setm.inputs["Material"])
    ng.links.new(setm.outputs[0], gout.inputs[0])
    return ng


def build_streaks(streaks_dir, root, name="Current streaks"):
    """The run's surface current as trails over the sea
    (`current_streaks.py`'s `streaks.pc2`): one edge mesh `name` of every
    particle's trail, moved by a Mesh Cache modifier (sample = the shot's
    frame, `promo.py` sets it), drawn by `Streak ribbons` in `Current
    streak`; seen by the camera only (no shadows, no reflections), afloat
    with the tide."""
    streaks_dir = Path(streaks_dir).resolve()
    meta = json.loads((streaks_dir / "streaks.json").read_text())
    n, K = meta["particles"], meta["trail"]
    col = _collection("Current streaks", bpy.data.collections[ROOT])
    old = bpy.data.objects.get(name)
    if old is not None:
        bpy.data.objects.remove(old, do_unlink=True)
    k = np.tile(np.arange(K), n)
    base = np.repeat(np.arange(n) * K, K)
    verts = np.zeros((n * K, 3))
    edges = np.array([(p * K + j, p * K + j + 1) for p in range(n) for j in range(K - 1)])
    obj = _edge_mesh(name, verts, edges, col)
    me = obj.data
    a = me.attributes.new("trail", "FLOAT", "POINT")
    a.data.foreach_set("value", (k / (K - 1)).astype(np.float32))
    nb = np.where(k < K - 1, base + k + 1, base + k - 1)
    a = me.attributes.new("nb", "INT", "POINT")
    a.data.foreach_set("value", nb.astype(np.int32))
    obj.location = (0.0, 0.0, STREAKS["height"])
    cache = obj.modifiers.new("Motion", "MESH_CACHE")
    cache.cache_format = "PC2"
    cache.filepath = str(streaks_dir / "streaks.pc2")
    cache.play_mode = "CUSTOM"
    cache.time_mode = "FRAME"
    cache.eval_frame = 0.0
    mod = obj.modifiers.new("Ribbons", "NODES")
    mod.node_group = _streak_nodes()
    sockets = {i.name: i.identifier for i in mod.node_group.interface.items_tree if i.in_out == "INPUT"}
    getattr(mod.properties.inputs, sockets["Material"]).value = bpy.data.materials.get("Current streak") or _streak_material()
    getattr(mod.properties.inputs, sockets["Speed per metre"]).value = meta["fps"] / meta["flow_speedup"]
    for ray in ("visible_diffuse", "visible_glossy", "visible_transmission", "visible_volume_scatter", "visible_shadow"):
        setattr(obj, ray, False)
    tide = bpy.data.objects.get("Tide")
    if tide is not None:
        obj.parent = tide
        obj.matrix_parent_inverse.identity()
    return obj


def _tide(meta):
    """The empty `Tide` at the run's surface (the pens' mean), keyed at the
    solved frames, linear between; everything afloat its child."""
    root = bpy.data.collections[ROOT]
    tide = bpy.data.objects.get("Tide")
    if tide is None:
        tide = bpy.data.objects.new("Tide", None)
        root.objects.link(tide)
    tide.animation_data_clear()
    prefs = bpy.context.preferences.edit
    interp = prefs.keyframe_new_interpolation_type
    prefs.keyframe_new_interpolation_type = "LINEAR"
    try:
        for f in meta["frames"]:
            tide.location = (0.0, 0.0, float(np.mean(f["eta"])))
            tide.keyframe_insert("location", index=2, frame=f["frame"])
    finally:
        prefs.keyframe_new_interpolation_type = interp
    for name in AFLOAT:
        col = bpy.data.collections.get(name)
        if col is None:
            continue
        for obj in col.all_objects:
            if obj.parent is None:
                obj.parent = tide
                obj.matrix_parent_inverse.identity()
    return tide


def set_water(clarity=1.0):
    """The sea's absorption and scattering over `clarity` (1: coastal water,
    about 10 m to see; 5: a picture's water, the nets seen whole)."""
    nt = bpy.data.materials["Sea"].node_tree
    for node in nt.nodes:
        if node.type == "VOLUME_ABSORPTION":
            node.inputs["Density"].default_value = 0.5 / clarity
        elif node.type == "VOLUME_SCATTER":
            node.inputs["Density"].default_value = 0.15 / clarity


def _camera_info(name, label_z=1.0, reach=1.5):
    """Camera `name` in plan (location, direction, horizontal field of view)
    and where the tops of the pens nearest it (within `reach` times the
    nearest's distance) fall in its picture (0–1 from the top left), for
    `motion_video.py`."""
    from bpy_extras.object_utils import world_to_camera_view

    scene = bpy.context.scene
    bpy.context.view_layer.update()  # the camera's matrix after a move
    cam = bpy.data.objects[f"Cam {name}"]
    forward = cam.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))
    seen = []
    for obj in bpy.data.collections["Pens"].objects:
        x, y, _ = obj.matrix_world.translation
        p = world_to_camera_view(scene, cam, Vector((x, y, label_z)))
        if p.z > 0 and 0.05 < p.x < 0.95 and 0.05 < p.y < 0.95:
            seen.append((p.z, obj.name.split()[-1], [p.x, 1.0 - p.y]))
    near = min((z for z, _, _ in seen), default=0.0)
    pens = {k: xy for z, k, xy in seen if z <= reach * near}
    return {
        "name": name,
        "location": list(cam.location),
        "direction": list(forward),
        "fov": cam.data.angle_x,
        "pens": pens,
    }


def render_animation(name, out_dir, frames=None, quality=None):
    """Camera `name`'s frames (default: the timeline) as PNGs in `out_dir`."""
    scene = bpy.context.scene
    if quality:
        setup_render(quality)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "camera.json").write_text(json.dumps(_camera_info(name), indent=1))
    frames = frames or range(scene.frame_start, scene.frame_end + 1)
    for f in frames:
        scene.frame_set(f)
        render(name, (out / f"{name}_{f:04d}.png").resolve())
        print("rendered", name, f, flush=True)


# exposure (EV) per camera over the scene's: underwater a camera opens up
EXPOSURE = {"under": 2.7, "nets": 0.5}
# the water's clarity per camera (`set_water`): the nets seen whole
CLARITY = {"nets": 30.0}


def render(name, path, quality=None):
    scene = bpy.context.scene
    if quality:
        setup_render(quality)
    scene.camera = bpy.data.objects[f"Cam {name}"]
    scene.render.filepath = str(path)
    base = scene.view_settings.exposure
    scene.view_settings.exposure = base + EXPOSURE.get(name, 0.0)
    set_water(CLARITY.get(name, 1.0))
    try:
        bpy.ops.render.render(write_still=True)
    finally:
        scene.view_settings.exposure = base
        set_water(1.0)


def _main(argv):
    """`build SITE_DIR [motion=DIR] [save=FILE.blend] [render=CAMS] [preview]`;
    on the open file (`blender -b FILE -P ...`) `render CAMS out=DIR
    [preview]`, or `animate CAM out=DIR [frames=FIRST-LAST] [size=1280x720]
    [samples=32]`."""
    flags = [a for a in argv if "=" not in a]
    opts = dict(a.split("=", 1) for a in argv if "=" in a)
    quality = "preview" if "preview" in flags else "render"
    flags = [f for f in flags if f != "preview"]
    if flags[0] == "animate":
        setup_render(quality)
        scene = bpy.context.scene
        w, h = (int(x) for x in opts.get("size", "1280x720").split("x"))
        scene.render.resolution_x, scene.render.resolution_y = w, h
        scene.render.resolution_percentage = 100
        scene.cycles.samples = int(opts.get("samples", 32))
        first, last = (int(x) for x in opts.get("frames", f"{scene.frame_start}-{scene.frame_end}").split("-"))
        render_animation(flags[1], Path(opts["out"]).resolve(), range(first, last + 1))
        return
    if flags[0] == "build":
        site_dir = Path(flags[1])
        print(build(site_dir, quality, motion=opts.get("motion")))
        if "save" in opts:
            bpy.ops.wm.save_as_mainfile(filepath=str(Path(opts["save"]).resolve()))
        out = site_dir
    else:
        setup_render(quality)
        out = Path(opts.get("out", "."))
        opts["render"] = flags[1]
    for name in filter(None, opts.get("render", "").split(",")):
        render(name, (out / f"{name}.png").resolve())
        print("rendered", name, flush=True)


if __name__ == "__main__" and "--" in sys.argv:
    _main(sys.argv[sys.argv.index("--") + 1 :])
