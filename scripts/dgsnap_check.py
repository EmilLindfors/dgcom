#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""A case run's snapshot file against the run's own station records, read by a decoder
written from the format spec in src/io/snapshot.rs (not from the viewer's or the
library's reader): what the viewer replays is what the model computed.

    uv run scripts/dgsnap_check.py <the run's output directory>

For every station of `station_points.csv`, at every frame: the surface at its level's
point and the current at its current's, by the element polynomial of the snapshot's
nodes (the current as the transport over the depth, as the run samples it), against
`stations.csv` at the frame's time. A point on an element's edge has a value from each
side; the record must be one of them. Also checks the node order (r fastest) by the
bed's continuity between elements, and reports the range of a 3D run's temperature in
wet and dry nodes.

A run with waves (format version 3, surface fields `wave_*`) is checked for the
stations' H_s too, and against `wave_points.csv` (the parent wave model's points), if
it has one: there the run samples H_s by the wave mesh's polynomial, and the snapshot
holds it interpolated onto the circulation's nodes, so they must agree to a few per
cent. T_p and the direction are the run's at the nearest wave node: reported, not
judged.
"""
import csv
import os
import sys
import tomllib

import numpy as np


class Snap:
    def __init__(self, path):
        with open(path, "rb") as f:
            magic = f.read(8)
            if magic[:6] != b"DGSNAP":
                sys.exit(f"{path}: not a snapshot file")
            self.version = magic[7]
            hlen = int(np.frombuffer(f.read(8), "<u8")[0])
            h = f.read(hlen)
        o = 0

        def take(fmt, n=1):
            nonlocal o
            a = np.frombuffer(h, dtype=np.dtype("<" + fmt), count=n, offset=o)
            o += a.nbytes
            return a

        def text():
            nonlocal o
            n = int(take("u8")[0])
            o += n
            return h[o - n:o].decode()

        self.order = int(take("u4")[0])
        nv = int(take("u8")[0])
        self.verts = take("f8", 2 * nv).reshape(nv, 2)
        ne = int(take("u8")[0])
        self.quads = take("u4", 4 * ne).reshape(ne, 4)
        take("u4", 4 * int(take("u8")[0]))  # periodic pairs
        take("u4", 4 * int(take("u8")[0]))  # boundary faces
        self.np_ = (self.order + 1) ** 2
        self.n_nodes = ne * self.np_
        self.bed = take("f8", self.n_nodes).reshape(ne, self.np_)
        self.clock = float(take("f8")[0])
        self.meta = [line.split("=", 1) for line in text().splitlines() if "=" in line]
        self.n_levels, self.fields = 0, []
        if self.version >= 2:
            self.n_levels = int(take("u4")[0])
            if self.n_levels:
                take("f8", 2 * self.n_levels + 1)  # sigma_w, sigma_rho
                text()  # stretching
                self.fields = [text() for _ in range(int(take("u4")[0]))]
        self.surface_fields = []
        if self.version >= 3:
            self.surface_fields = [text() for _ in range(int(take("u4")[0]))]
        assert o == hlen, (o, hlen)
        nn, nl, ns = self.n_nodes, self.n_levels, len(self.surface_fields)
        self.frame_bytes = 8 + 4 * nn * (3 + ns) + 4 * nn * nl * len(self.fields)
        self.n_frames = (os.path.getsize(path) - 16 - hlen) // self.frame_bytes
        self.mm = np.memmap(path, np.uint8, "r", 16 + hlen, (self.n_frames * self.frame_bytes,))

    def origin(self):
        """Latitude and longitude of x = y = 0, from the header's projection."""
        kind, *point = dict(self.meta).get("projection", "").split(",")
        if kind != "local":
            sys.exit("the snapshot has no `projection=local,lat,lon` line")
        return tuple(map(float, point))

    def _f32(self, start, n):
        return np.frombuffer(self.mm[start:start + 4 * n].tobytes(), "<f4")

    def time(self, k):
        b = self.mm[k * self.frame_bytes:k * self.frame_bytes + 8].tobytes()
        return float(np.frombuffer(b, "<f8")[0])

    def surface(self, k, which):
        i = "euv".index(which[0])
        return self._f32(k * self.frame_bytes + 8 + 4 * self.n_nodes * i, self.n_nodes)

    def sea(self, k, name):
        """Surface field `name` of frame k, one value per node."""
        j = 3 + self.surface_fields.index(name)
        return self._f32(k * self.frame_bytes + 8 + 4 * self.n_nodes * j, self.n_nodes)

    def field(self, k, name):
        nn, nl = self.n_nodes, self.n_levels
        j = self.fields.index(name)
        start = k * self.frame_bytes + 8 + 4 * nn * (3 + len(self.surface_fields)) + 4 * nn * nl * j
        return self._f32(start, nn * nl).reshape(nn, nl)


def gll(n):
    from numpy.polynomial import legendre
    c = np.zeros(n + 1)
    c[n] = 1
    inner = np.sort(legendre.legroots(legendre.legder(c)).real) if n > 1 else []
    return np.concatenate([[-1.0], inner, [1.0]])


def node_xy(s, r_fastest=True):
    g = gll(s.order)
    r, t = np.meshgrid(g, g, indexing="xy" if r_fastest else "ij")
    r, t = r.ravel(), t.ravel()
    shape = np.stack([(1 - r) * (1 - t), (1 + r) * (1 - t), (1 + r) * (1 + t), (1 - r) * (1 + t)], 1) / 4
    return np.einsum("pk,ekd->epd", shape, s.verts[s.quads])


def bed_jump(s, r_fastest):
    """Largest difference of the bed between elements' nodes at the same point."""
    _, inv = np.unique(np.round(node_xy(s, r_fastest).reshape(-1, 2), 3), axis=0, return_inverse=True)
    inv = inv.ravel()
    lo = np.full(inv.max() + 1, np.inf)
    hi = np.full(inv.max() + 1, -np.inf)
    np.minimum.at(lo, inv, s.bed.ravel())
    np.maximum.at(hi, inv, s.bed.ravel())
    return float(np.max(hi - lo))


def local_xy(lat, lon, ref_lat, ref_lon):
    """io::LocalProjection: metres east and north of the reference on the WGS84
    ellipsoid's radii of curvature there."""
    a, f = 6378137.0, 1 / 298.257223563
    e2 = 2 * f - f * f
    phi = np.radians(ref_lat)
    w = 1 - e2 * np.sin(phi) ** 2
    rho, nu = a * (1 - e2) / w ** 1.5, a / np.sqrt(w)
    return (lon - ref_lon) * nu * np.cos(phi) * np.pi / 180, (lat - ref_lat) * rho * np.pi / 180


def probes(s, x, y):
    """(element, weights over its nodes) of every element the point is in or on the
    edge of, by the inverse bilinear map and the GLL Lagrange polynomials (r fastest)."""
    v = s.verts[s.quads]
    centre = v.mean(axis=1)
    g = gll(s.order)

    def lagrange(z):
        return np.array([np.prod([(z - g[m]) / (g[j] - g[m]) for m in range(len(g)) if m != j])
                         for j in range(len(g))])

    found = []
    for e in np.argsort(np.hypot(centre[:, 0] - x, centre[:, 1] - y))[:16]:
        q = v[e]
        r = t = 0.0
        for _ in range(30):
            sh = np.array([(1 - r) * (1 - t), (1 + r) * (1 - t), (1 + r) * (1 + t), (1 - r) * (1 + t)]) / 4
            dr = np.array([-(1 - t), 1 - t, 1 + t, -(1 + t)]) / 4
            dt = np.array([-(1 - r), -(1 + r), 1 + r, 1 - r]) / 4
            res = sh @ q - [x, y]
            J = np.stack([dr @ q, dt @ q], 1)
            r, t = np.array([r, t]) - np.linalg.solve(J, res)
        # (the points are written to the centimetre)
        slack = 0.02 / np.sqrt(abs(np.linalg.det(J)))
        if abs(r) <= 1 + slack and abs(t) <= 1 + slack:
            found.append((e, np.outer(lagrange(t), lagrange(r)).ravel()))
    return found


def probe(s, x, y):
    """The first of `probes`, or None outside the mesh."""
    return next(iter(probes(s, x, y)), None)


def rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check_stations(s, run):
    """The snapshot at the stations' points against `stations.csv`."""
    points = {}
    for row in rows(os.path.join(run, "station_points.csv")):
        points.setdefault(row["station"], {})[row["sample"]] = (float(row["x_m"]), float(row["y_m"]))
    records = {}
    for row in rows(os.path.join(run, "stations.csv")):
        records.setdefault(row["station"], []).append(row)
    times = np.array([s.time(k) for k in range(s.n_frames)])
    ok = True

    def level(k, e, w):
        return w @ s.surface(k, "eta")[e]

    def current(k, e, w, which):
        depth = np.maximum(s.surface(k, "eta")[e] - s.bed.ravel()[e], 0)
        return w @ (depth * s.surface(k, which)[e]) / (w @ depth)

    checks = [("eta_m", "level", level, 2e-5),
              ("u_m_s", "current", lambda *a: current(*a, "u"), 2e-5),
              ("v_m_s", "current", lambda *a: current(*a, "v"), 2e-5)]
    if "wave_hs" in s.surface_fields:
        checks.append(("hs_m", "level", lambda k, e, w: w @ s.sea(k, "wave_hs")[e], 2e-5))
    for name, at in points.items():
        record = records[name]
        t = np.array([float(r["time_s"]) for r in record])
        matched = [(k, i) for k in range(s.n_frames) for i in np.flatnonzero(np.abs(t - times[k]) < 1e-3)[:1]]
        worst = []
        for column, sample, value, bound in checks:
            sides = [(slice(e * s.np_, (e + 1) * s.np_), w) for e, w in probes(s, *at[sample])]
            off = min((max((abs(value(k, e, w) - float(record[i][column])) for k, i in matched), default=np.inf)
                       for e, w in sides), default=np.inf)
            worst.append((column, off, off < bound))
        good = len(matched) == s.n_frames and all(g for _, _, g in worst)
        ok &= good
        print(f"  {name}: {len(matched)} of {s.n_frames} frames at the record's times, worst difference "
              + ", ".join(f"{c} {off:.1e}" for c, off, _ in worst) + f" ({'ok' if good else 'MISMATCH'})")
    return ok


def check_waves(s, path):
    """The snapshot's sea state against the run's `wave_points.csv`."""
    ref_lat, ref_lon = s.origin()
    times = np.array([s.time(k) for k in range(s.n_frames)])
    points = {}
    for row in rows(path):
        points.setdefault((row["lon"], row["lat"]), []).append(row)
    ok = True
    for (lon, lat), record in points.items():
        x, y = local_xy(float(lat), float(lon), ref_lat, ref_lon)
        found = probe(s, x, y)
        if found is None:
            print(f"  {lon}E {lat}N: outside the mesh")
            continue
        e, w = found
        nodes = slice(e * s.np_, (e + 1) * s.np_)
        hs_d, tp_d, dir_d, n = [], [], [], 0
        for row in record:
            k = np.flatnonzero(np.abs(times - float(row["time_s"])) < 1e-3)
            hs, tp, came_from = (float(row[c]) for c in ("hs_m", "tp_s", "wave_from_deg"))
            if not len(k) or not hs > 0:
                continue
            k, n = k[0], n + 1
            at = {name: float(w @ s.sea(k, name)[nodes]) for name in s.surface_fields}
            hs_d.append(at["wave_hs"] / hs - 1)
            tp_d.append(at["wave_tp"] / tp - 1)
            came = (np.degrees(np.arctan2(at["wave_dir_x"], at["wave_dir_y"])) + 180) % 360
            dir_d.append((came - came_from + 180) % 360 - 180)
        if not n:
            print(f"  {lon}E {lat}N: no sea at the frames' times")
            continue
        hs_d, tp_d, dir_d = map(np.abs, map(np.array, (hs_d, tp_d, dir_d)))
        # Interpolated onto the circulation's nodes and back to the point: close, not
        # equal where the field bends within a wave element (a lee)
        good = np.median(hs_d) < 0.05
        ok &= good
        print(f"  {lon}E {lat}N, {n} frames: H_s {100 * np.median(hs_d):.1f} % (median), "
              f"{100 * hs_d.max():.1f} % (worst); T_p {100 * np.median(tp_d):.1f} %, "
              f"{100 * tp_d.max():.1f} %; direction {np.median(dir_d):.1f}, {dir_d.max():.1f} deg "
              f"({'ok' if good else 'MISMATCH'})")
    return ok


def main(run):
    with open(os.path.join(run, "case.resolved.toml"), "rb") as f:
        name = tomllib.load(f)["run"]["name"]
    s = Snap(os.path.join(run, f"{name}.dgsnap"))
    print(f"{s.n_frames} frames, P{s.order}, {len(s.quads)} elements, {s.n_levels} levels {s.fields}")
    jumps = bed_jump(s, True), bed_jump(s, False)
    print(f"node order: bed jump {jumps[0]:.1e} m with r fastest, {jumps[1]:.1e} m with s fastest")
    ok = jumps[0] < 1e-6

    if not os.path.exists(os.path.join(run, "stations.csv")):
        sys.exit("the run has no stations")
    ok &= check_stations(s, run)
    waves = os.path.join(run, "wave_points.csv")
    if "wave_hs" in s.surface_fields and os.path.exists(waves):
        print(f"the sea at the parent wave model's points ({s.surface_fields}):")
        ok &= check_waves(s, waves)

    if "temp" in s.fields:
        lo_wet = lo_dry = np.inf
        hi_wet = hi_dry = -np.inf
        for k in range(s.n_frames):
            temp = s.field(k, "temp")
            wet = s.surface(k, "eta") - s.bed.ravel() > 0.01
            if wet.any():
                lo_wet, hi_wet = min(lo_wet, temp[wet].min()), max(hi_wet, temp[wet].max())
            if (~wet).any():
                lo_dry, hi_dry = min(lo_dry, temp[~wet].min()), max(hi_dry, temp[~wet].max())
        print(f"temperature over the run: wet nodes {lo_wet:.2f}..{hi_wet:.2f} °C, "
              f"dry nodes {lo_dry:.2f}..{hi_dry:.2f} °C")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
