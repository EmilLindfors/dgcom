# /// script
# dependencies = ["numpy"]
# ///
"""The longest step from one slow forcing to the next that the 3D model's mode splitting holds.

    uv run scripts/split_step_stability.py [profiles] [chi ...]

A grid-scale flow v(x) in every layer, carried along x by layers of constant speeds u_l: 1D periodic DG on GLL
nodes with upwind faces, unstratified, so nothing may grow. The step is `ModeSplitIntegrator::step`'s:

- the slow forcing G = sum_l ds_l A_l(v_l) - A(vbar), its step average by AB3;
- the pass: vbar by its own advection and G. Over a bed of its own (`TwoBeds`), chi = D/D' times as deep as the
  layers', it runs at 1/chi of their mean speed and takes chi times their G;
- the layers by SSP-RK(4,3) on substeps of their own (a Courant number of 1.2/(2N + 1)), every stage with the pass's
  constant rate as its column's mean rate.

It prints, over random profiles of 2 to 4 layers, the largest max(1, chi) sqrt(u' |u|) dt/h (u' the root mean square of
the shear, |u| the largest speed, h the element) before an eigenvalue of the step's matrix leaves the unit circle, and
the growth of the worst profile while the water crosses an element, on a step of 0.03 h/|u|:

- "all of it in G": all of the layers' upwinding, and all of the mean flow's taken back;
- "relieved": the share that a step carries (`relieve_mean_flow_damping`), all of the mean flow's taken back;
- "as G has it": the same, with the share s = q + (1 - q) a^4 of the mean flow's taken back, q = 1/max(1, chi)^2 what
  the pass dissipates of it and a = 1/(sum_l ds_l/|u_l|)/|U| how alike the layers move (`LayerUpwinding::alike`). Up to
  s = 1/chi^2 + a the layers' own upwinding dissipates what the pass does not; the fourth power leaves the room that the
  extrapolation takes. ALIKE_POWER has the others.

`slow_forcing_limit` is 2/(N + 1)^2 here. The notes: notes/3d-numerics.md, "The mean flow on long outer steps".
"""

import sys

import numpy as np

ELEMENTS = 3
DAMPING_LIMIT = 0.5  # MEAN_FLOW_DAMPING_LIMIT
ALIKE_POWER = 4
AB3 = (23 / 12, -16 / 12, 5 / 12)
GLL = {
    1: ([-1, 1], [1, 1]),
    2: ([-1, 0, 1], [1 / 3, 4 / 3, 1 / 3]),
    3: ([-1, -(0.2**0.5), 0.2**0.5, 1], [1 / 6, 5 / 6, 5 / 6, 1 / 6]),
}


def advection(order):
    """`C`, `J` and the lift for elements of length 1: dv/dt = -(u C + |u| J) v."""
    x, w = (np.array(a, float) for a in GLL[order])
    n = order + 1
    vander = np.vander(x, n, increasing=True)
    slopes = np.zeros((n, n))
    slopes[:, 1:] = vander[:, :-1] * np.arange(1, n)
    d = slopes @ np.linalg.inv(vander)
    size, lift = n * ELEMENTS, 2 / w[0]
    c, j = np.zeros((size, size)), np.zeros((size, size))
    for k in range(ELEMENTS):
        first, last = k * n, k * n + n - 1
        c[first : last + 1, first : last + 1] += 2 * d
        for node, other, normal in ((last, (last + 1) % size, 1), (first, (first - 1) % size, -1)):
            c[node, other] += normal * lift / 2
            c[node, node] -= normal * lift / 2
            j[node, node] += lift / 2
            j[node, other] -= lift / 2
    return c, j, lift


def rk43(a, dt):
    stage = np.eye(len(a)) + dt / 2 * a
    return stage @ (2 / 3 * np.eye(len(a)) + 1 / 3 * stage @ stage @ stage)


def spectral_radius(order, u, ds, dt, scheme, chi=1.0):
    c, j, lift = advection(order)
    size, layers, one = len(c), len(u), np.eye(len(c))
    both, net = (ds * abs(u)).sum(), abs((ds * u).sum())
    taken_back = net
    if scheme == "as G has it" and net > 0:
        alike = min(1.0, 1 / (ds / abs(u)).sum() / net) if abs(u).min() > 0 else 0.0
        taken_back *= 1 - (1 - 1 / max(1, chi) ** 2) * (1 - alike**ALIKE_POWER)
    a = [-(ul * c + abs(ul) * j) for ul in u]
    a_pass = -((ds * u).sum() * c + net * j) / chi
    mean = np.hstack([d * one for d in ds])
    g = np.hstack([d * al for d, al in zip(ds, a)]) + ((ds * u).sum() * c + taken_back * j) @ mean
    if scheme != "all of it in G":
        kept = min(both - taken_back, DAMPING_LIMIT / (2 * dt * lift * chi))
        share = (taken_back + kept) / both
        g += (1 - share) * np.hstack([d * abs(ul) * j for d, ul in zip(ds, u)])
    g *= chi
    # The state: the layers' values, then the last two G
    n = size * layers
    zeros = np.zeros((size, n))
    values = np.hstack([np.eye(n), np.zeros((n, 2 * size))])
    v_bar = np.hstack([mean, np.zeros((size, 2 * size))])
    newest = np.hstack([g, np.zeros((size, 2 * size))])
    before = np.hstack([zeros, one, 0 * one])
    average = AB3[0] * newest + AB3[1] * before + AB3[2] * np.hstack([zeros, 0 * one, one])
    # The pass over the step: v_bar -> flow v_bar + forced G
    substeps = 4 * max(1, int(np.ceil(dt * net / chi * (2 * order + 1) / 0.3)))
    fine, flow, forced = dt / substeps, one, 0 * one
    phi = fine * (one + fine / 2 * a_pass @ (one + fine / 3 * a_pass @ (one + fine / 4 * a_pass)))
    fine_step = rk43(a_pass, fine)
    for _ in range(substeps):
        flow, forced = fine_step @ flow, fine_step @ forced + phi
    # The layers, their column's mean rate the pass's
    columns = np.vstack([one] * layers)
    rate = columns @ ((flow - one) @ v_bar + forced @ average) / dt
    own = np.zeros((n, n))
    for l, al in enumerate(a):
        own[l * size : (l + 1) * size, l * size : (l + 1) * size] = al
    own -= columns @ (mean @ own)
    substeps = max(1, int(np.ceil(dt * abs(u).max() * (2 * order + 1) / 1.2)))
    h = dt / substeps
    for _ in range(substeps):
        stage = values
        for _ in range(3):
            stage = stage + h / 2 * (own @ stage + rate)
        stage = 2 / 3 * values + 1 / 3 * stage
        values = stage + h / 2 * (own @ stage + rate)
    return abs(np.linalg.eigvals(np.vstack([values, newest, before]))).max()


def critical(order, u, ds, scheme, chi=1.0, growth=1e-6):
    """The largest max(1, chi) sqrt(u' |u|) dt/h that holds, on a grid of steps 13 % apart."""
    shear = np.sqrt((ds * (u - (ds * u).sum()) ** 2).sum())
    last = 0.0
    for courant in np.geomspace(0.03, 12, 50):
        dt = courant / abs(u).max()
        if spectral_radius(order, u, ds, dt, scheme, chi) > 1 + growth:
            break
        last = max(1, chi) * np.sqrt(shear * abs(u).max()) * dt
    return last


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    ratios = [float(chi) for chi in sys.argv[2:]] or [1.0]
    for order, chi in ((order, chi) for order in GLL for chi in ratios):
        rng, profiles = np.random.default_rng(1), []
        for i in range(count):
            ds = rng.dirichlet(2 * np.ones(rng.integers(2, 5)))
            u = rng.normal(size=len(ds))
            u -= (ds * u).sum()
            u /= np.sqrt((ds * u**2).sum())
            profiles.append((u + (0, 0.1, 0.3, 1, 2)[i % 5], ds))
        print(f"P{order}, chi = {chi:g}: 2/(N + 1)^2 = {2 / (order + 1) ** 2:.3f}", flush=True)
        for scheme in ("all of it in G", "relieved", "as G has it"):
            held = [critical(order, u, ds, scheme, chi) for u, ds in profiles]
            opposed = critical(order, np.array([-1.0, 1.0]), np.array([0.5, 0.5]), scheme, chi)
            rest = critical(order, np.array([0.0, 1.0]), np.array([0.1, 0.9]), scheme, chi, 1e-4)
            short = 0.03
            grown = max(
                spectral_radius(order, u, ds, short / abs(u).max(), scheme, chi) ** (1 / short)
                for u, ds in profiles
            )
            print(
                f"  {scheme:16s} least {min(held):.3f}, median {np.median(held):.3f}; two opposed layers "
                f"{opposed:.3f}, a layer at rest under nine {rest:.3f}; a short step grows {grown - 1:.1e}",
                flush=True,
            )


if __name__ == "__main__":
    main()
