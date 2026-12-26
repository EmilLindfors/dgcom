# /// script
# dependencies = ["numpy"]
# ///
"""The longest step from one slow forcing to the next that the 3D model's mode splitting holds.

    uv run scripts/split_step_stability.py [profiles]

A grid-scale flow v(x) in every layer, carried along x by layers of constant speeds u_l: 1D periodic DG on GLL
nodes with upwind faces, unstratified, so nothing may grow. The step is `ModeSplitIntegrator::step`'s:

- the slow forcing G = sum_l ds_l A_l(v_l) - A(vbar), its step average by AB3;
- the pass: vbar by its own advection and G;
- the layers by SSP-RK(4,3) on substeps of their own (a Courant number of 1.2/(2N + 1)), their mean put to the
  pass's after each.

It prints, over random profiles of 2 to 4 layers, the largest sqrt(u' |u|) dt/h (u' the root mean square of the shear,
|u| the largest speed, h the element) before an eigenvalue of the step's matrix leaves the unit circle: with all of the
layers' upwinding in G, and with the share that `relieve_mean_flow_damping` leaves. `slow_forcing_limit` is 2/(N + 1)^2
here. The notes: notes/3d-numerics.md, "The mean flow on long outer steps".
"""

import sys

import numpy as np

ELEMENTS = 3
DAMPING_LIMIT = 0.5  # MEAN_FLOW_DAMPING_LIMIT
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


def spectral_radius(order, u, ds, dt, relieved):
    c, j, lift = advection(order)
    size, layers, one = len(c), len(u), np.eye(len(c))
    both, net = (ds * abs(u)).sum(), abs((ds * u).sum())
    a = [-(ul * c + abs(ul) * j) for ul in u]
    a_bar = -((ds * u).sum() * c + net * j)
    mean = np.hstack([d * one for d in ds])
    g = np.hstack([d * al for d, al in zip(ds, a)]) - a_bar @ mean
    if relieved:
        kept = min(both - net, DAMPING_LIMIT / (2 * dt * lift))
        share = (net + kept) / both
        g += (1 - share) * np.hstack([d * abs(ul) * j for d, ul in zip(ds, u)])
    # The state: the layers' values, then the last two G
    zeros = np.zeros((size, size * layers))
    values = np.hstack([np.eye(size * layers), np.zeros((size * layers, 2 * size))])
    v_bar = np.hstack([mean, np.zeros((size, 2 * size))])
    newest = np.hstack([g, np.zeros((size, 2 * size))])
    before = np.hstack([zeros, one, 0 * one])
    average = AB3[0] * newest + AB3[1] * before + AB3[2] * np.hstack([zeros, 0 * one, one])
    substeps = max(1, int(np.ceil(dt * abs(u).max() * (2 * order + 1) / 1.2)))
    h = dt / substeps
    # The pass over a substep of the layers: v_bar -> flow v_bar + forced G
    fine, flow, forced = h / 16, one, 0 * one
    phi = fine * (one + fine / 2 * a_bar @ (one + fine / 3 * a_bar @ (one + fine / 4 * a_bar)))
    for _ in range(16):
        flow, forced = rk43(a_bar, fine) @ flow, rk43(a_bar, fine) @ forced + phi
    steps = [rk43(al, h) for al in a]
    for _ in range(substeps):
        values = np.vstack([s @ values[l * size : (l + 1) * size] for l, s in enumerate(steps)])
        v_bar = flow @ v_bar + forced @ average
        values = values + np.vstack([v_bar - mean @ values] * layers)
    return abs(np.linalg.eigvals(np.vstack([values, newest, before]))).max()


def critical(order, u, ds, relieved, growth=1e-6):
    """The largest sqrt(u' |u|) dt/h that holds, on a grid of steps 13 % apart."""
    shear = np.sqrt((ds * (u - (ds * u).sum()) ** 2).sum())
    last = 0.0
    for courant in np.geomspace(0.03, 12, 50):
        dt = courant / abs(u).max()
        if spectral_radius(order, u, ds, dt, relieved) > 1 + growth:
            break
        last = np.sqrt(shear * abs(u).max()) * dt
    return last


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    for order in GLL:
        rng, profiles = np.random.default_rng(1), []
        for i in range(count):
            ds = rng.dirichlet(2 * np.ones(rng.integers(2, 5)))
            u = rng.normal(size=len(ds))
            u -= (ds * u).sum()
            u /= np.sqrt((ds * u**2).sum())
            profiles.append((u + (0, 0.1, 0.3, 1, 2)[i % 5], ds))
        print(f"P{order}: 2/(N + 1)^2 = {2 / (order + 1) ** 2:.3f}")
        for name, relieved in (("all of it in G", False), ("relieved", True)):
            held = [critical(order, u, ds, relieved) for u, ds in profiles]
            opposed = critical(order, np.array([-1.0, 1.0]), np.array([0.5, 0.5]), relieved)
            print(
                f"  {name:16s} least {min(held):.3f}, median {np.median(held):.3f}; "
                f"two opposed layers {opposed:.3f}"
            )


if __name__ == "__main__":
    main()
