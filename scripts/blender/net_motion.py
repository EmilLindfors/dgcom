#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""The farm's nets moved by a dgcom run's currents, for the Blender model
(`salmon_farm.py`'s `build_motion`).

usage: uv run scripts/blender/net_motion.py SITE_DIR CURRENTS_DIR OUT_DIR
           [run=RUN_DIR] [from_h=1] [to_h=13.5] [fps=25] [seconds=24]
           [every=3] [steps=2500] [smooth_min=20]
       uv run scripts/blender/net_motion.py check [speeds=0,0.1,0.2,0.3,0.5,0.7]

SITE_DIR holds `site.json` (`site_terrain.py`), CURRENTS_DIR the run's
currents around each pen (`cargo run --release --example pen_currents`), RUN_DIR
the run itself (its `case.resolved.toml` gives the start time and the
netting's solidity). `check` hangs one pen in uniform currents and prints its
shape: the volume it keeps, the sinker tube's offset, the drag.

**The net** of each pen is a cable net found by dynamic relaxation (Barnes
1999, "Form finding and analysis of tension structures by dynamic
relaxation", Int. J. Space Struct. 14): bars along the netting's meridians and
hoops (tension only, with a small share in compression so that its folds stay
smooth), the vertical ropes and two hoop ropes on it, the sinker tube (a ring
of bars that also carry compression, with bars to second neighbours for its
bending), its suspension chains from the collar, the lines from the wall's
bottom to the tube, and the weight under the cone's tip. The net's top and the
chains' upper ends are held by the collar, which floats: depths are below the
moving surface, and the whole rises and falls with it (the tide). The collar
and the mooring are taken as fixed in plan.

**The loads**: the weight in water of the tube, the netting and the weight
(`LOADS`: typical figures, not Kattholmen's); the current's drag on each panel
of netting by Løland's coefficient, the one the run took out of the water
(`dgcom::source::swe_2d::cage`):

    F = ½ ρ A (0.04 |u| + c |u·n̂|) u,   c = −0.04 + 0.33 S_n + 6.54 S_n² − 4.88 S_n³,

along the current u, A the panel's outline area and n̂ its normal (the run's
`C_d(θ) = 0.04 + c |cos θ|`); and on the tube the cross-flow drag of a
cylinder. The current at each panel is the run's at that point and depth,
linear in time between its frames and in space between its samples: the
water the run resolves at the net, slowed by the farm's own drag, so no
shielding of the back wall is added on top. Lift on the panels is left out,
as in the run.

**Quasi-static**: the net answers a change of current in seconds to a
minute, against the tide's hours, so each frame is the equilibrium under its
current, relaxed from the previous frame's. A node is held above the bed
under its pen's centre (`site.json`) at the frame's tide.

**The current, averaged in time** (`smooth_min`, the σ of a Gaussian in
minutes; 0 takes each instant as the run has it). A time-lapse cannot show
what the run's snapshots do not resolve: at Kattholmen's north-west pen the
depth-mean current swings between 0.2 and 0.76 m/s within 5 to 10 minutes,
half its variance at periods under 30 minutes, and the run writes its fields
every 10. Solved instant by instant, the nets jump between the eddies' states
every 10 model minutes, a fifth of a second at the film's 2,840×. So each
point's current is averaged over the window by its drag: the Gaussian mean
q̄ of q = u|u|, and the current that drags as much, q̄ / √|q̄|. The net then
takes the window's mean load, and its shape is about the window's mean
shape. Near the record's ends the window is the part inside it. For the
drag and volume figures of a production run (F.1), take `smooth_min=0`.

Writes to OUT_DIR, for pen k (1-based, as the model's `Pen k`) and each part
(`PARTS`: the netting's surface, its ropes, the tube, the chains, the weight,
the lift's hose): `<part>_<k>.pc2`, the vertices frame by frame (Point Cache
2, read by Blender's Mesh Cache modifier) about the pen's centre, z up from
the moving surface; and `motion.json`: per frame the run's time, the UTC
time, and per pen the surface, the volume the net keeps (fraction of still
water's), the tube's offset, the current at the pen (mean over the net's
depth) and the drag on it.
"""

import json
import math
import struct
import sys
import tomllib
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pen_design import PEN, TAU, pen_dims  # noqa: E402

RHO, GRAV = 1025.0, 9.81

LOADS = {
    "solidity": 0.25,  # Løland's S_n, the case's `[farm] solidity`
    "sinker_kg_per_m": 60.0,  # the tube in water; builders give 40-100 for 160 m pens
    "netting_kg_per_m2": 0.08,  # nylon netting with antifouling, in water (a guess)
    "weight_kg": 300.0,  # under the cone's tip, in water (a guess)
    "tube_cd": 1.2,  # cross-flow drag coefficient of the tube
}
# Axial stiffness EA (N): strains stay under a per cent or so, so the shapes
# are those of inextensible lines
STIFFNESS = {
    "netting_per_m": 5.0e4,  # per metre of netting across the bar (nylon)
    "slack": 0.01,  # the netting's share in compression
    "rope": 4.0e5,  # 20 mm polyester
    "line": 4.0e5,
    "chain": 1.0e7,
    "tube": 2.0e6,
    "tube_ei": 2.7e5,  # N m², a 315 mm SDR11 HDPE pipe (E ≈ 1 GPa)
}
MESH = {"meridians": 64, "cone_rows": 10}
PARTS = {  # part: tube radius (m) its polylines are drawn with (None: a surface)
    "net": None,
    "ropes": 0.03,
    "tube": None,  # the sinker tube's radius, `PEN["sinker_d"]`
    "chains": 0.022,
    "weight": 0.5,
    "hose": 0.07,
}


def loland_c(solidity):
    """The normal part of Løland's coefficient, `C_d(0) − 0.04`."""
    s = solidity
    return -0.04 + 0.33 * s + 6.54 * s * s - 4.88 * s**3


class PenNet:
    """One pen's net and rigging as nodes and bars, about the pen's centre
    with z up from the surface (see the module docs)."""

    def __init__(self, P=PEN, M=MESH["meridians"], cone_rows=MESH["cone_rows"], loads=LOADS, stiff=STIFFNESS):
        d = pen_dims(P)
        self.d, self.M = d, M
        S, nr = P["sinker_lines"], P["net_ropes"]
        assert M % S == 0 and M % (2 * nr) == 0, "meridians on every line and rope"
        Rn, D, tip, z0 = d["Rn"], d["D"], d["tip"], d["z_net"]
        n_wall = int(round(D + z0)) + 1
        self.n_wall = n_wall
        t = np.arange(1, cone_rows) / cone_rows
        prof_r = np.concatenate([np.full(n_wall, Rn), Rn * (1 - t)])
        prof_z = np.concatenate([np.linspace(z0, -D, n_wall), -D + (tip + D) * t])
        prof_r = np.append(prof_r, 0.0)
        prof_z = np.append(prof_z, tip)
        n_rows = len(prof_r) - 1  # rings; the last profile point is the apex
        self.n_rows = n_rows
        s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(prof_r), np.diff(prof_z)))])
        th = TAU * np.arange(M) / M
        ring = lambda r: r * M + np.arange(M)  # noqa: E731

        apex = n_rows * M
        self.n_net = apex + 1
        tube0 = self.n_net
        wtop, wbot = tube0 + M, tube0 + M + 1
        tops0 = tube0 + M + 2
        n = tops0 + S
        X = np.zeros((n, 3))
        X[:apex, 0] = (prof_r[:n_rows, None] * np.cos(th)).ravel()
        X[:apex, 1] = (prof_r[:n_rows, None] * np.sin(th)).ravel()
        X[:apex, 2] = np.repeat(prof_z[:n_rows], M)
        X[apex] = (0, 0, tip)
        X[tube0 : tube0 + M] = np.column_stack([d["Rs"] * np.cos(th), d["Rs"] * np.sin(th), np.full(M, d["zs"])])
        X[wtop], X[wbot] = (0, 0, tip - 1.2), (0, 0, tip - 2.6)
        ts = th[:: M // S]
        X[tops0:] = np.column_stack([d["R1"] * np.cos(ts), d["R1"] * np.sin(ts), np.full(S, d["zp"] - d["rp"])])
        self.rest = X
        self.n = n
        self.fixed = np.zeros(n, bool)
        self.fixed[ring(0)] = True
        self.fixed[tops0:] = True

        # bars: (i, j, EA, share in compression)
        bars = []
        rope_m = set(((2 * np.arange(nr) + 1) * (M // (2 * nr))).tolist())
        hoop_ropes = {n_wall - 1, int(np.argmin(abs(prof_z[:n_wall] + 0.5 * D)))}
        for r in range(n_rows):
            nxt = ring(r + 1) if r + 1 < n_rows else np.full(M, apex)
            width = TAU * 0.5 * (prof_r[r] + prof_r[r + 1]) / M
            for m in range(M):
                ea = stiff["netting_per_m"] * width + (stiff["rope"] if m in rope_m else 0.0)
                bars.append((r * M + m, nxt[m], ea, stiff["slack"]))
        for r in range(1, n_rows):
            height = 0.5 * (s[r + 1] - s[r - 1])
            ea = stiff["netting_per_m"] * height + (stiff["rope"] if r in hoop_ropes else 0.0)
            for m in range(M):
                bars.append((r * M + m, r * M + (m + 1) % M, ea, stiff["slack"]))
        for m in range(M):
            bars.append((tube0 + m, tube0 + (m + 1) % M, stiff["tube"], 1.0))
        # the tube's bending: E = ½ k Σ |x_{m−1} − 2 x_m + x_{m+1} − κ_m|², κ_m its
        # rest value, toward the ring's centre (k = EI/h³)
        h = 2 * d["Rs"] * math.sin(math.pi / M)
        self.bend_k = stiff["tube_ei"] / h**3
        self.bend_rest = 4 * d["Rs"] * math.sin(math.pi / M) ** 2
        bottom = ring(n_wall - 1)
        for k in range(S):
            m = k * (M // S)
            bars.append((tops0 + k, tube0 + m, stiff["chain"], 0.0))
            bars.append((bottom[m], tube0 + m, stiff["line"], 0.0))
        bars.append((apex, wtop, stiff["line"], 0.0))
        bars.append((wtop, wbot, stiff["line"], 1.0))
        b = np.array(bars)
        self.bi, self.bj = b[:, 0].astype(int), b[:, 1].astype(int)
        self.ea, self.comp = b[:, 2], b[:, 3]
        self.L0 = np.linalg.norm(X[self.bj] - X[self.bi], axis=1)

        # the netting's faces, outward: quads down the wall and cone, triangles
        # to the apex; UVs in metres (u around at the wall's radius, v down
        # the profile), as the static model's net
        quads, tris, uv_q, uv_t = [], [], [], []
        for r in range(n_rows - 1):
            for m in range(M):
                m1 = (m + 1) % M
                quads.append((r * M + m, (r + 1) * M + m, (r + 1) * M + m1, r * M + m1))
                u0, u1 = th[m] * Rn, (th[m] + TAU / M) * Rn
                uv_q.append(((u0, s[r]), (u0, s[r + 1]), (u1, s[r + 1]), (u1, s[r])))
        r = n_rows - 1
        for m in range(M):
            tris.append((r * M + m, apex, r * M + (m + 1) % M))
            u0, u1 = th[m] * Rn, (th[m] + TAU / M) * Rn
            uv_t.append(((u0, s[r]), (0.5 * (u0 + u1), s[-1]), (u1, s[r])))
        self.quads, self.tris = np.array(quads), np.array(tris)
        self.uv_quads, self.uv_tris = np.array(uv_q), np.array(uv_t)

        # static loads (N): the tube, the netting, the weight
        self.load = np.zeros((n, 3))
        self.load[tube0 : tube0 + M, 2] -= loads["sinker_kg_per_m"] * TAU * d["Rs"] / M * GRAV
        area_q = 0.5 * np.linalg.norm(np.cross(X[self.quads[:, 2]] - X[self.quads[:, 0]], X[self.quads[:, 3]] - X[self.quads[:, 1]]), axis=1)
        area_t = 0.5 * np.linalg.norm(np.cross(X[self.tris[:, 1]] - X[self.tris[:, 0]], X[self.tris[:, 2]] - X[self.tris[:, 0]]), axis=1)
        w = loads["netting_kg_per_m2"] * GRAV
        np.add.at(self.load[:, 2], self.quads.ravel(), -np.repeat(w * area_q / 4, 4))
        np.add.at(self.load[:, 2], self.tris.ravel(), -np.repeat(w * area_t / 3, 3))
        self.load[wbot, 2] -= loads["weight_kg"] * GRAV
        self.net_area = area_q.sum() + area_t.sum()
        self.c_normal = loland_c(loads["solidity"])
        self.tube = tube0 + np.arange(M)
        self.tube_seg = TAU * d["Rs"] / M
        self.tube_cd = loads["tube_cd"] * P["sinker_d"]
        self.z0 = z0

        # the parts drawn from the nodes: polylines of (node, radial offset),
        # or of fixed points (node −1)
        lines = {k: [] for k in PARTS if k != "net"}
        for m in sorted(rope_m):
            lines["ropes"].append([(r * M + m, 0.02) for r in range(n_rows)] + [(apex, 0.0)])
        for r in sorted(hoop_ropes):
            lines["ropes"].append([(r * M + m, 0.03) for m in range(M)] + [(r * M, 0.03)])
        for k in range(S):
            m = k * (M // S)
            lines["ropes"].append([(bottom[m], 0.0), (tube0 + m, 0.0)])
            lines["chains"].append([(tops0 + k, 0.0), (tube0 + m, 0.0)])
        lines["ropes"].append([(apex, 0.0), (wtop, 0.0)])
        lines["tube"].append([(tube0 + m, 0.0) for m in range(M)] + [(tube0, 0.0)])
        lines["weight"].append([(wtop, 0.0), (wbot, 0.0)])
        a = math.radians(P["lift_angle"])
        mh = int(round(a / TAU * M)) % M
        c, si = math.cos(TAU * mh / M), math.sin(TAU * mh / M)
        hose = [(apex, 0.0)] + [(r * M + mh, 0.12) for r in reversed(range(n_rows))]
        hose += [(-1, ((d["R1"] - 0.1) * c, (d["R1"] - 0.1) * si, d["zh"] - 0.3)), (-1, ((d["R1"] + 0.3) * c, (d["R1"] + 0.3) * si, d["top"] + 0.5))]
        lines["hose"].append(hose)
        self.lines = {}
        for part, polys in lines.items():
            idx, off, fix, edges = [], [], [], []
            for poly in polys:
                start = len(idx)
                for node, extra in poly:
                    idx.append(node)
                    off.append(extra if node >= 0 else 0.0)
                    fix.append(extra if node < 0 else (0.0, 0.0, 0.0))
                edges += [(start + i, start + i + 1) for i in range(len(poly) - 1)]
            self.lines[part] = (np.array(idx), np.array(off), np.array(fix, float), np.array(edges))

    # --- geometry ------------------------------------------------------

    def vertices(self, X, part):
        """The vertices of `part` for node positions X (…, n, 3)."""
        if part == "net":
            return X[..., : self.n_net, :]
        idx, off, fix, _ = self.lines[part]
        P = X[..., np.maximum(idx, 0), :].copy()
        radial = P[..., :2] / np.maximum(np.linalg.norm(P[..., :2], axis=-1, keepdims=True), 1e-6)
        P[..., :2] += off[:, None] * radial
        P[..., idx < 0, :] = fix[idx < 0]
        return P

    def volume(self, X):
        """The water inside the net (m³), closed by the plane of its top."""
        o = np.array([0.0, 0.0, self.z0])
        q, t = self.quads, self.tris
        tri = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]], t])
        a, b, c = (X[..., tri[:, k], :] - o for k in range(3))
        # outward faces: the signed volumes from a point inside are positive
        return np.einsum("...i,...i->...", a, np.cross(b, c)).sum(-1) / 6.0

    # --- loads and relaxation -------------------------------------------

    def _panels(self, X):
        q, t = self.quads, self.tris
        Aq = 0.5 * np.cross(X[..., q[:, 2], :] - X[..., q[:, 0], :], X[..., q[:, 3], :] - X[..., q[:, 1], :])
        At = 0.5 * np.cross(X[..., t[:, 1], :] - X[..., t[:, 0], :], X[..., t[:, 2], :] - X[..., t[:, 0], :])
        cq = X[..., q, :].mean(-2)
        ct = X[..., t, :].mean(-2)
        return np.concatenate([Aq, At], -2), np.concatenate([cq, ct], -2)

    def drag(self, X, current):
        """The current's drag on every node (…, n, 3) and in all (…, 3);
        `current(points)` gives the water's velocity (…, m, 3) at points
        (…, m, 3)."""
        A, centre = self._panels(X)
        U = current(centre)
        un = np.abs(np.einsum("...i,...i->...", U, A))  # |u·n̂| A
        area = np.linalg.norm(A, axis=-1)
        speed = np.linalg.norm(U, axis=-1)
        Fd = 0.5 * RHO * (0.04 * area * speed + self.c_normal * un)[..., None] * U
        nq = len(self.quads)
        # the tube: cross-flow drag on its segments
        tube = X[..., self.tube, :]
        axis = np.roll(tube, -1, -2) - np.roll(tube, 1, -2)
        axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
        Ut = current(tube)
        Un = Ut - np.einsum("...i,...i->...", Ut, axis)[..., None] * axis
        Ft = 0.5 * RHO * self.tube_cd * self.tube_seg * np.linalg.norm(Un, axis=-1)[..., None] * Un
        idx = np.concatenate([self.quads.ravel(), self.tris.ravel(), self.tube])
        vals = np.concatenate([np.repeat(Fd[..., :nq, :] / 4, 4, axis=-2), np.repeat(Fd[..., nq:, :] / 3, 3, axis=-2), Ft], -2)
        return _scatter(idx, vals, self.n), Fd.sum(-2) + Ft.sum(-2)

    def forces(self, X, drag):
        """The residual force on every node (…, n, 3) under the drag on the
        nodes `drag`, the bars' tensions and their lengths."""
        d = X[..., self.bj, :] - X[..., self.bi, :]
        L = np.maximum(np.linalg.norm(d, axis=-1), 1e-6)
        strain = L / self.L0 - 1.0
        T = np.where(strain > 0, self.ea, self.ea * self.comp) * strain
        f = (T / L)[..., None] * d
        # the tube's bending, about the ring's centre now (so a tilted or
        # moved ring is not bent)
        tube = X[..., self.tube, :]
        inward = tube.mean(-2, keepdims=True) - tube
        inward /= np.linalg.norm(inward, axis=-1, keepdims=True)
        lap = np.roll(tube, 1, -2) - 2 * tube + np.roll(tube, -1, -2) - self.bend_rest * inward
        Fb = self.bend_k * (2 * lap - np.roll(lap, 1, -2) - np.roll(lap, -1, -2))
        idx = np.concatenate([self.bi, self.bj, self.tube])
        F = _scatter(idx, np.concatenate([f, -f, Fb], -2), self.n) + self.load + drag
        F[..., self.fixed, :] = 0.0
        return F, T, L

    def masses(self, T, L):
        """Dynamic relaxation's fictitious masses (Δt = 1): the sum of the
        bars' stiffness at each node (twice the stability bound's half, a
        margin the tension-only bars need)."""
        k = self.ea / self.L0 + np.abs(T) / L
        k2 = np.concatenate([k, k], -1)
        m = _scatter(np.concatenate([self.bi, self.bj]), k2[..., None], self.n)[..., 0]
        m[..., self.tube] += 8 * self.bend_k
        return 1.2 * m + 1.0

    def relax(self, X, current, floor=None, iters=400, tol=2.0, drag_every=4):
        """Relax X (…, n, 3) to equilibrium under `current` by dynamic
        relaxation with kinetic damping, until no free node is left with more
        than `tol` N; nodes kept at or above `floor` (…,), which pushes but
        does not pull. The drag, which turns slowly with the net, is
        evaluated every `drag_every` steps. Returns X, the steps taken and
        the drag (…, 3)."""
        X = X.copy()
        V = np.zeros_like(X)
        ke_prev = np.zeros(X.shape[:-2])
        m = None
        for it in range(iters):
            if it % drag_every == 0:
                on_nodes, drag = self.drag(X, current)
            F, T, L = self.forces(X, on_nodes)
            if m is None or it % 25 == 0:
                m = self.masses(T, L)
            V += F / m[..., None]
            ke = (m * (V * V).sum(-1)).sum(-1)
            peak = ke < ke_prev
            V[peak] = 0.0
            ke_prev = np.where(peak, 0.0, ke)
            X += V
            if floor is not None:
                on = X[..., 2] <= floor[..., None]
                X[..., 2] = np.where(on, floor[..., None], X[..., 2])
                V[..., 2] = np.where(on, np.maximum(V[..., 2], 0.0), V[..., 2])
                F[..., 2] = np.where(on, np.maximum(F[..., 2], 0.0), F[..., 2])
            if it % 10 == 9 and np.abs(F).max() < tol:
                break
        return X, it + 1, drag


def _scatter(idx, vals, n):
    """Sum vals (…, m, k) into n nodes by idx (m,)."""
    lead = vals.shape[:-2]
    k = vals.shape[-1]
    flat = vals.reshape(-1, len(idx), k)
    B = flat.shape[0]
    full = (np.arange(B)[:, None] * n + idx[None, :]).ravel()
    out = np.stack([np.bincount(full, flat[..., c].ravel(), B * n) for c in range(k)], -1)
    return out.reshape(*lead, n, k)


# --- the run's currents ------------------------------------------------------


class Currents:
    """The run's currents around each pen (`pen_currents`), in the order of
    the site's cages: `at(t)` the fields at time t (s from the run's start),
    `sample(field, points)` the velocity at points about each pen's centre;
    with `smooth_s` > 0 each point's current averaged over a Gaussian of
    that σ (seconds) by its drag (`drag_mean`)."""

    def __init__(self, directory, site, smooth_s=0.0):
        directory = Path(directory)
        meta = json.loads((directory / "currents.json").read_text())
        u, v = np.load(directory / "u.npy"), np.load(directory / "v.npy")
        eta = np.load(directory / "eta.npy")
        uv = np.stack([u, v], -1).astype(np.float64)
        # below the bed: the deepest water's; outside the mesh: still
        for k in range(1, uv.shape[-2]):
            uv[..., k, :] = np.where(np.isnan(uv[..., k, :]), uv[..., k - 1, :], uv[..., k, :])
        uv = np.nan_to_num(uv)
        # the run's cages in the site's order (nearest centre)
        lon0, lat0 = site["origin_lonlat"]
        per_lon, per_lat = site["metres_per_degree"]
        run_xy = np.array([((c["lon"] - lon0) * per_lon, (c["lat"] - lat0) * per_lat) for c in meta["cages"]])
        site_xy = np.array([c["centre"] for c in site["cages"]])
        dist = np.linalg.norm(site_xy[:, None] - run_xy[None], axis=-1)
        order = dist.argmin(1)
        assert len(set(order.tolist())) == len(order) and dist.min(1).max() < 5.0, dist.min(1)
        self.times = np.array(meta["times"], float)
        self.uv = drag_mean(uv[:, order], self.times, smooth_s) if smooth_s > 0 else uv[:, order]
        self.eta = np.nanmean(eta[:, order], axis=(2, 3))
        self.spacing, self.half = float(meta["spacing"]), int(meta["half"])
        self.step = float(meta["depths"][1] - meta["depths"][0])
        self.cages = [meta["cages"][k] for k in order]

    def at(self, t):
        f = np.interp(t, self.times, np.arange(len(self.times)))
        f0 = min(int(f), len(self.times) - 2)
        w = f - f0
        return (1 - w) * self.uv[f0] + w * self.uv[f0 + 1], (1 - w) * self.eta[f0] + w * self.eta[f0 + 1]

    def sample(self, field, P):
        """field (C, side, side, nd, 2); P (C, m, 3) → velocity (C, m, 3)."""
        C, side, _, nd, _ = field.shape
        gi = np.clip(P[..., 0] / self.spacing + self.half, 0, side - 1.000001)
        gj = np.clip(P[..., 1] / self.spacing + self.half, 0, side - 1.000001)
        gk = np.clip(-P[..., 2] / self.step, 0, nd - 1.000001)
        i0, j0, k0 = gi.astype(int), gj.astype(int), gk.astype(int)
        fi, fj, fk = gi - i0, gj - j0, gk - k0
        c = np.arange(C)[:, None]
        out = np.zeros(P.shape[:-1] + (2,))
        for dj, wj in ((0, 1 - fj), (1, fj)):
            for di, wi in ((0, 1 - fi), (1, fi)):
                for dk, wk in ((0, 1 - fk), (1, fk)):
                    out += (wj * wi * wk)[..., None] * field[c, j0 + dj, i0 + di, k0 + dk]
        return np.concatenate([out, np.zeros(P.shape[:-1] + (1,))], -1)


def drag_mean(uv, times, sigma):
    """The current (frames, …, 2) at `times` (s) averaged over a Gaussian of
    σ `sigma` (s) by its drag: the mean q̄ of q = u|u| and the current that
    drags as much, q̄ / √|q̄|. Near the ends the window is the part inside
    the record (its weights normalized)."""
    w = np.exp(-0.5 * ((times[:, None] - times[None, :]) / sigma) ** 2)
    w /= w.sum(1, keepdims=True)
    q = uv * np.linalg.norm(uv, axis=-1, keepdims=True)
    qbar = np.tensordot(w, q, axes=(1, 0))
    return qbar / np.sqrt(np.maximum(np.linalg.norm(qbar, axis=-1, keepdims=True), 1e-30))


# --- Point Cache 2 -----------------------------------------------------------


class PC2:
    """A Point Cache 2 file of `n_samples` samples of `n_points` points,
    written one by one (Blender's Mesh Cache modifier reads it; sample k at
    frame `start + sampling·k`)."""

    def __init__(self, path, n_points, n_samples, start=1.0, sampling=1.0):
        self.f = open(path, "wb")
        self.f.write(struct.pack("<12siiffi", b"POINTCACHE2\0", 1, n_points, start, sampling, n_samples))
        self.n = n_points

    def write(self, points):
        assert points.shape == (self.n, 3)
        self.f.write(np.ascontiguousarray(points, dtype="<f4").tobytes())

    def close(self):
        self.f.close()


# --- the runs ------------------------------------------------------------------


def check(speeds=(0.0, 0.1, 0.2, 0.3, 0.5, 0.7)):
    """One pen in uniform currents toward east, from still water up."""
    net = PenNet()
    X, _, _ = net.relax(net.rest[None], lambda P: np.zeros_like(P), iters=30000)
    v0 = net.volume(X)[0]
    rows = []
    for s in speeds:
        cur = lambda P, s=s: np.concatenate([np.full(P.shape[:-1] + (1,), s), np.zeros(P.shape[:-1] + (2,))], -1)  # noqa: E731
        X, its, drag = net.relax(X, cur, iters=30000, tol=0.5, drag_every=1)
        tube = X[0, net.tube].mean(0) - net.rest[net.tube].mean(0)
        rows.append((s, net.volume(X)[0] / v0, *tube, np.linalg.norm(drag[0]) / 1e3, its))
        print(
            f"{s:.2f} m/s: volume {rows[-1][1]:.3f} of still water's ({v0:.0f} m³), tube "
            f"{tube[0]:+.2f} m along, {tube[2]:+.2f} m up, drag {rows[-1][5]:.1f} kN ({its} iterations)",
            flush=True,
        )
    return rows


def run(site_dir, currents_dir, out_dir, run_dir=None, from_h=1.0, to_h=13.5, fps=25, seconds=24, every=3, steps=2500, smooth_min=20.0):
    """The nets from `from_h` to `to_h` hours into the run as `seconds` of
    video at `fps`, solved on every `every`-th frame (`steps` relaxation
    steps each; the Mesh Cache interpolates between them), in the run's
    current averaged over a Gaussian of σ `smooth_min` minutes by its drag
    (the module's docs; 0: each instant's)."""
    site = json.loads((Path(site_dir) / "site.json").read_text())
    loads = dict(LOADS)
    start = None
    if run_dir:
        case = tomllib.loads((Path(run_dir) / "case.resolved.toml").read_text(encoding="utf-8"))
        start = datetime.fromisoformat(case["run"]["start"].replace("Z", "+00:00"))
        loads["solidity"] = case.get("farm", {}).get("solidity", loads["solidity"])
    net = PenNet(loads=loads)
    cur = Currents(currents_dir, site, smooth_s=60.0 * smooth_min)
    C = len(site["cages"])
    bed = np.array([c["bed_z"] for c in site["cages"]])
    n_frames = int(round(fps * seconds))
    dt = (to_h - from_h) * 3600 / (n_frames - 1)
    n_samples = -(-(n_frames - 1) // every) + 1
    times = np.minimum(from_h * 3600 + every * dt * np.arange(n_samples), cur.times[-1])
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = {
        (part, k): PC2(out / f"{part}_{k + 1}.pc2", len(net.vertices(net.rest, part)), n_samples, sampling=every)
        for part in PARTS
        for k in range(C)
    }
    X = np.repeat(net.rest[None], C, 0)
    still = lambda P: np.zeros_like(P)  # noqa: E731
    X, its, _ = net.relax(X, still, floor=bed - cur.eta[0].mean() + 0.3, iters=50000)
    v0 = net.volume(X)
    print(f"still water: {its} iterations, {v0.mean():.0f} m³ in the net ({net.volume(net.rest[None])[0]:.0f} drawn)", flush=True)
    frames = []
    for f, t in enumerate(times):
        field, eta = cur.at(t)
        current = lambda P, field=field: cur.sample(field, P)  # noqa: E731
        X, its, drag = net.relax(X, current, floor=bed - eta + 0.3, iters=4 * steps if f == 0 else steps)
        for (part, k), pc in files.items():
            pc.write(net.vertices(X[k], part))
        vol = net.volume(X) / v0
        tube = X[:, net.tube].mean(1) - net.rest[net.tube].mean(0)
        centre = np.zeros((C, 11, 3))
        centre[..., 2] = -np.linspace(0, net.d["D"], 11)
        u = cur.sample(field, centre).mean(1)
        frames.append(
            {
                "frame": 1 + every * f,
                "t": float(t),
                "utc": (start + timedelta(seconds=float(t))).isoformat() if start else None,
                "eta": [round(float(e), 3) for e in eta],
                "volume": [round(float(x), 4) for x in vol],
                "tube": [[round(float(x), 3) for x in p] for p in tube],
                "current": [[round(float(x), 4) for x in p[:2]] for p in u],
                "drag_kN": [round(float(np.linalg.norm(x)) / 1e3, 2) for x in drag],
                "iterations": its,
            }
        )
        if f % 10 == 0:
            print(
                f"frame {1 + every * f}/{n_frames} at {t / 3600:5.2f} h: {its} iterations; volume "
                + " ".join(f"{x:.2f}" for x in vol),
                flush=True,
            )
    for pc in files.values():
        pc.close()
    meta = {
        "fps": fps,
        "n_frames": n_frames,
        "every": every,
        "smooth_min": smooth_min,
        "frames": frames,
        "volume_still_m3": [round(float(x)) for x in v0],
        "loads": loads,
        "stiffness": STIFFNESS,
        "mesh": MESH,
        "parts": {p: len(net.vertices(net.rest, p)) for p in PARTS},
    }
    (out / "motion.json").write_text(json.dumps(meta, indent=1))
    return meta


def _main(argv):
    flags = [a for a in argv if "=" not in a]
    opts = dict(a.split("=", 1) for a in argv if "=" in a)
    if flags[:1] == ["check"]:
        speeds = [float(s) for s in opts.get("speeds", "0,0.1,0.2,0.3,0.5,0.7").split(",")]
        check(speeds)
        return
    site_dir, currents_dir, out_dir = flags
    run(
        site_dir,
        currents_dir,
        out_dir,
        run_dir=opts.get("run"),
        from_h=float(opts.get("from_h", 1.0)),
        to_h=float(opts.get("to_h", 13.5)),
        fps=int(opts.get("fps", 25)),
        seconds=float(opts.get("seconds", 24)),
        every=int(opts.get("every", 3)),
        steps=int(opts.get("steps", 2500)),
        smooth_min=float(opts.get("smooth_min", 20.0)),
    )


if __name__ == "__main__":
    _main(sys.argv[1:])
