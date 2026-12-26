#!/usr/bin/env python3
"""One cage on its moorings solved by MoorPy: the reference of the test
`one_cage_hangs_as_in_moorpy` (src/analysis/cable_net.rs, TODO F.1).

MoorPy (NREL's quasi-static mooring code) gives each rope and chain its
closed-form elastic catenary, with the part on the bed, and finds the joints'
equilibrium; `CableNet` cuts them into elements and minimises the energy. The
two share nothing but the numbers below.

    uv run --with moorpy scripts/moorpy_farm.py
"""

import math

import moorpy as mp
import numpy as np

G, RHO = 9.81, 1025.0
CELL, RADIUS, FRAME_DEPTH, BED = 100.0, 25.5, 8.0, 60.0
# Weight in water (N/m), stiffness EA (N)
CHAIN, ROPE = (150.0, 7.7e7), (2.0, 3.0e6)
FRAME, BRIDLE = (2.0, 4.0e6), (1.0, 2.0e6)
CHAIN_LENGTH, ROPE_LENGTH, FRAME_LENGTH = 30.0, 167.0, 99.6
BUOY_LIFT, BUOY_HEIGHT = 15.0e3, 1.5
COLLAR_HEAVE = 1.2e6
REACH = 190.0  # an anchor's horizontal distance from its plate


def solve(load):
    ms = mp.System(depth=BED, rho=RHO, g=G)
    for name, (w, ea) in dict(chain=CHAIN, rope=ROPE, frame=FRAME, bridle=BRIDLE).items():
        ms.lineTypes[name] = dict(
            # MoorPy takes the weight from the mass in air and the volume too
            name=name, d_vol=0.01, m=w / G + RHO * math.pi / 4 * 0.01**2, w=w, EA=ea, MBL=1e9, cost=0.0, material=name,
            input_type=name, input_d=0.01, d_nom=0.01, EAd=None, EAd_Lm=None, BA=0, EI=0,
            Cd=1.0, Ca=1.0, CdAx=0.0, CaAx=0.0,
        )
    ms.addBody(0, [0, 0, 0, 0, 0, 0], AWP=COLLAR_HEAVE / (RHO * G), DOFs=[0, 1, 2],
               f6Ext=np.array([load[0], load[1], 0, 0, 0, 0], float))
    n = 0

    def point(kind, r, **more):
        nonlocal n
        ms.addPoint(kind, np.array(r, float), **more)
        n += 1
        return n

    def line(kind, a, b, length):
        ms.addLine(length, kind, pointA=a, pointB=b)
        return ms.lineList[-1]

    corners = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    plates, anchors, frame, bridles = [], [], [], []
    for sx, sy in corners:
        # The buoy lifts from 8 m down, all of it 1.5 m further
        plates.append(point(0, [sx * CELL / 2, sy * CELL / 2, -FRAME_DEPTH - 0.5]))
        ms.pointList[-1].v = BUOY_LIFT / (RHO * G)
        ms.pointList[-1].zSpan = np.array([FRAME_DEPTH, FRAME_DEPTH + BUOY_HEIGHT])
    for (sx, sy), plate in zip(corners, plates):
        for dx, dy in [(sx, 0), (0, sy)]:
            at = lambda s, z: [sx * CELL / 2 + s * dx, sy * CELL / 2 + s * dy, z]
            anchor = point(1, at(REACH, -BED))
            between = point(0, at(REACH - 28, -BED + 5))
            low = line("chain", anchor, between, CHAIN_LENGTH)
            high = line("rope", between, plate, ROPE_LENGTH)
            anchors.append((low, high))
    for i in range(4):
        frame.append(line("frame", plates[i], plates[(i + 1) % 4], FRAME_LENGTH))
    for (sx, sy), plate in zip(corners, plates):
        towards = math.atan2(sy, sx)
        for off in (-math.pi / 8, math.pi / 8):
            arm = [RADIUS * math.cos(towards + off), RADIUS * math.sin(towards + off), 0.0]
            end = point(1, arm)
            ms.bodyList[0].attachPoint(end, np.array(arm))
            across = math.hypot(sx * CELL / 2 - arm[0], sy * CELL / 2 - arm[1])
            bridles.append(line("bridle", plate, end, math.hypot(across, FRAME_DEPTH)))
    ms.initialize()
    ms.solveEquilibrium(DOFtype="free", tol=1e-6, maxIter=5000)
    ends = lambda l: (np.linalg.norm(l.fA), np.linalg.norm(l.fB))
    print(f"load {load}: collar at {np.round(ms.bodyList[0].r6[:3], 4).tolist()} m, "
          f"unbalanced {np.max(np.abs(ms.getForces())):.2g} N")
    print("  anchor lines (bottom, top):",
          [[round(float(ends(a)[0]), 1), round(float(ends(b)[1]), 1)] for a, b in anchors])
    print("  frame:", [round(float(max(ends(l))), 1) for l in frame])
    print("  bridles:", [round(float(max(ends(l))), 1) for l in bridles])


solve([0.0, 0.0])
solve([40e3, 0.0])
solve([90e3, 60e3])
