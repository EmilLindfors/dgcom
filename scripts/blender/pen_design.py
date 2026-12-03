"""The ring pen's sizes, shared by the Blender model (`salmon_farm.py`) and
the nets' motion (`net_motion.py`). Plain Python: no Blender."""

import math

TAU = 2.0 * math.pi

PEN = {
    "circumference": 160.0,  # along the inner floating pipe (m)
    "pipe_d": 0.50,  # floating pipes (m)
    "pipe_spacing": 0.95,  # inner to outer pipe, centre to centre (m)
    "pipe_z": 0.05,  # pipe centres above the water (m): about half under
    "bracket_spacing": 2.5,  # along the inner pipe (m)
    "stanchion_d": 0.14,
    "handrail_d": 0.16,
    "handrail_h": 1.0,  # handrail above the pipes' top (m), a guess
    "jump_net_h": 1.2,  # jump net's top above the handrail (m), a guess
    "jump_pole_every": 2,  # a jump-net pole on every n-th bracket
    "net_inset": 0.45,  # net inside the inner pipe's centre line (m)
    "net_depth": 20.0,  # the wall (m), `CageGrid::RING_160M.net_depth`
    "cone_depth": 12.0,  # the cone below the wall (m), a guess
    "net_ropes": 16,  # vertical ropes on the net
    "sinker_d": 0.40,  # sinker tube (m)
    "sinker_below": 1.5,  # sinker tube below the wall's bottom (m)
    "sinker_lines": 16,
    "bird_net_rise": 4.0,  # the mast's top above the jump net (m), a guess
    "bird_net_ropes": 16,
    "lights": 2,
    "lift_angle": 200.0,  # the dead-fish lift's hose, degrees from east
}


def pen_dims(P=PEN):
    """Radii and heights (m, z up from the water) the parts are drawn at."""
    R1 = P["circumference"] / TAU
    d = {
        "R1": R1,
        "R2": R1 + P["pipe_spacing"],
        "rp": 0.5 * P["pipe_d"],
        "zp": P["pipe_z"],
    }
    d["top"] = d["zp"] + d["rp"]
    d["zh"] = d["top"] + P["handrail_h"]
    d["zj"] = d["zh"] + P["jump_net_h"]
    d["Rn"] = R1 - P["net_inset"]
    d["Rj"] = R1 - 0.25
    d["D"] = P["net_depth"]
    d["tip"] = -(P["net_depth"] + P["cone_depth"])
    d["zs"] = -(P["net_depth"] + P["sinker_below"])
    d["Rs"] = d["Rn"] + 0.3
    d["apex"] = d["zj"] + P["bird_net_rise"]
    # where the net leaves the collar: the top of the part under water
    d["z_net"] = d["zp"] - 0.4
    return d
