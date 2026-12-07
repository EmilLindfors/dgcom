//! Pairs at equal heights (TODO P1.3): the route of a horizontal pair's
//! layer flux through the columns' own levels.
//!
//! The split form moves a layer's volume along the pairs of nodes of an
//! element on one σ-level, from the node `(a, l)` at height `z_a` to
//! `(b, l)` at `z_b`. Over a steep bed the two heights are far apart, and
//! everything that differences the stratification along the pair takes its
//! chord across the pycnocline: the σ form's error, which the reference
//! profile cancels for the reference alone
//! (`docs/stratified-rest-over-steep-beds.md`, "Pairs at equal heights").
//!
//! A route takes the same volume from `(a, l)` to `(b, l)` through edges that
//! each join two heights at most one layer apart. Half of it climbs column
//! `a` from level `l` to the height `z_b` and hops across there; the other
//! half hops across at `z_a` and climbs column `b` to level `l`:
//!
//! ```text
//!     via a:  (a, l) → … → (a, t) → (b, l),   t ∈ {m, m + 1},  z_a,m ≤ z_b ≤ z_a,m+1
//!     via b:  (a, l) → (b, t) → … → (b, l),   t ∈ {m, m + 1},  z_b,m ≤ z_a ≤ z_b,m+1
//! ```
//!
//! each target `t` with its linear weight in the bracket, so that the
//! route's hops leave and land at `z_b` and `z_a` on average. A route is
//! taken only where the column it climbs holds water at the other end's
//! height (`z ≥ bed`); where one does not (a node below the other column's
//! bed), the other takes all of the flux. The net volume of every node is
//! the direct edge's, so the layers' continuity, `Ω`, the mode splitter's
//! shares and the 2D/3D identity are untouched: a route only changes where
//! the water passes on its way, and so what the stratification sees.
//!
//! Every edge of a route is then treated as the scheme treats any edge
//! (the conservative central value; the reference's tangent at both ends;
//! the force's trapezoid of the anomaly), so the exchange of the
//! pseudo-energy is exact edge by edge, as for the direct edge. The force
//! of a route telescopes through each column's own pressures to σ-pair
//! differences between nodes at nearly one height:
//!
//! ```text
//!     Δp_l = s_a Σ_t w_t Δp^σ(a_t, b_l) + s_b Σ_t w_t Δp^σ(a_l, b_t),
//! ```
//!
//! the constant-depth difference of Stelling & van Kester (1994) with
//! piecewise-linear profiles, now with its adjoint in the transport.

/// The two sides of a pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    A,
    B,
}

/// The route of a pair's flux on one level (see the module docs).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Route {
    /// The shares of the flux through column `a` (climbing it to `z_b`) and
    /// through column `b` (climbing it from `z_a`); they sum to one.
    pub via: [f64; 2],
    /// Column `a`'s levels around `z_b`, with their linear weights.
    pub a: [(usize, f64); 2],
    /// Column `b`'s levels around `z_a`, with their linear weights.
    pub b: [(usize, f64); 2],
}

/// The levels of the column of level heights `z` (ascending) around the
/// height `at`, with their linear weights (clamped to the end levels).
/// Heights that are not numbers (a run that has blown up) give weights that
/// are not numbers and no panic: the run then stops at its own check of the
/// state.
#[inline]
pub fn bracket(z: &[f64], at: f64) -> [(usize, f64); 2] {
    let top = z.len() - 1;
    if top == 0 || at <= z[0] {
        return [(0, 1.0), (0, 0.0)];
    }
    if at >= z[top] {
        return [(top, 1.0), (top, 0.0)];
    }
    // z[m] ≤ at < z[m + 1] (the bounds only bind for heights that are not
    // numbers, where no level compares)
    let m = z
        .partition_point(|&zl| zl <= at)
        .saturating_sub(1)
        .min(top - 1);
    let w = (at - z[m]) / (z[m + 1] - z[m]);
    [(m, 1.0 - w), (m + 1, w)]
}

/// [`bracket`], searched from `cursor`, the lower level of the bracket
/// found last: for the heights of one column's levels in another, which rise
/// with the level, the search is a step or two (the kernels' routes of a
/// pair, level by level). The same bracket as [`bracket`]'s for heights
/// that are numbers, whatever the order.
#[inline]
pub fn bracket_from(z: &[f64], at: f64, cursor: &mut usize) -> [(usize, f64); 2] {
    let top = z.len() - 1;
    if top == 0 || at <= z[0] {
        return [(0, 1.0), (0, 0.0)];
    }
    if at >= z[top] {
        return [(top, 1.0), (top, 0.0)];
    }
    // z[m] ≤ at < z[m + 1]
    let mut m = (*cursor).min(top - 1);
    while m + 1 < top && z[m + 1] <= at {
        m += 1;
    }
    while m > 0 && z[m] > at {
        m -= 1;
    }
    *cursor = m;
    let w = (at - z[m]) / (z[m + 1] - z[m]);
    [(m, 1.0 - w), (m + 1, w)]
}

/// The route of level `l` between the columns `a` and `b`, with level
/// heights `z_a`, `z_b` (ascending) over the beds `bed_a`, `bed_b`.
#[inline]
pub fn route(l: usize, z_a: &[f64], bed_a: f64, z_b: &[f64], bed_b: f64) -> Route {
    route_from(l, z_a, bed_a, z_b, bed_b, &mut [l, l])
}

/// [`route`], its two brackets searched from `cursors` ([`bracket_from`]):
/// start a pair's levels with `[0, 0]` and take them in order.
#[inline]
pub fn route_from(
    l: usize,
    z_a: &[f64],
    bed_a: f64,
    z_b: &[f64],
    bed_b: f64,
    cursors: &mut [usize; 2],
) -> Route {
    let (at_a, at_b) = (z_a[l], z_b[l]);
    // Column a holds water at z_b; column b at z_a (one of them does: the
    // shallower node's height is above both beds)
    let (via_a, via_b) = (at_b >= bed_a, at_a >= bed_b);
    let via = match (via_a, via_b) {
        (true, false) => [1.0, 0.0],
        (false, true) => [0.0, 1.0],
        _ => [0.5, 0.5],
    };
    let [cursor_a, cursor_b] = cursors;
    Route {
        via,
        a: bracket_from(z_a, at_b, cursor_a),
        b: bracket_from(z_b, at_a, cursor_b),
    }
}

impl Route {
    /// Every hop of the route of level `l` for a unit flux from `(a, l)` to
    /// `(b, l)`: `f(level in a, level in b, flux)`.
    #[inline]
    pub fn for_each_hop(&self, l: usize, mut f: impl FnMut(usize, usize, f64)) {
        for &(t, w) in &self.a {
            let flux = self.via[0] * w;
            if flux != 0.0 {
                f(t, l, flux);
            }
        }
        for &(t, w) in &self.b {
            let flux = self.via[1] * w;
            if flux != 0.0 {
                f(l, t, flux);
            }
        }
    }

    /// Every climb of the route of level `l` for a unit flux from `(a, l)`
    /// to `(b, l)`: `f(side, from level, to level, flux)` (the flux passes up
    /// every σ-surface between the two levels if `to > from`, down if not).
    #[inline]
    pub fn for_each_climb(&self, l: usize, mut f: impl FnMut(Side, usize, usize, f64)) {
        for &(t, w) in &self.a {
            let flux = self.via[0] * w;
            if flux != 0.0 && t != l {
                f(Side::A, l, t, flux);
            }
        }
        for &(t, w) in &self.b {
            let flux = self.via[1] * w;
            if flux != 0.0 && t != l {
                f(Side::B, t, l, flux);
            }
        }
    }
}

/// Add a climb of volume flux `flux` from level `from` to level `to` to the
/// fluxes up a column's σ-surfaces `up` (`up[s]` between the levels `s` and
/// `s + 1`).
#[inline]
pub fn add_climb(up: &mut [f64], from: usize, to: usize, flux: f64) {
    if to > from {
        up[from..to].iter_mut().for_each(|u| *u += flux);
    } else {
        up[to..from].iter_mut().for_each(|u| *u -= flux);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Regression (2026-12-07): a run that had blown up panicked in a
    /// kernel thread here (`partition_point` of heights that are not
    /// numbers is 0, less one), before the run's own check of its state
    /// could name the field and the elements. Heights that are not numbers
    /// give levels of the column and no panic; numbers give what they gave.
    #[test]
    fn a_bracket_of_heights_that_are_not_numbers_does_not_panic() {
        let z = [-30.0, -20.0, -10.0];
        assert_eq!(bracket(&z, -25.0), [(0, 0.5), (1, 0.5)]);
        assert_eq!(bracket(&z, -15.0), [(1, 0.5), (2, 0.5)]);
        assert_eq!(bracket(&z, -40.0), [(0, 1.0), (0, 0.0)]);
        assert_eq!(bracket(&z, 0.0), [(2, 1.0), (2, 0.0)]);
        for (z, at) in [
            ([f64::NAN; 3], -15.0),
            (z, f64::NAN),
            ([-30.0, f64::NAN, -10.0], -15.0),
            ([f64::NAN, -20.0, -10.0], -25.0),
        ] {
            let around = bracket(&z, at);
            assert!(around.iter().all(|&(level, _)| level < 3), "{around:?}");
            let r = route(1, &z, -35.0, &z, -35.0);
            assert!(r.a.iter().chain(&r.b).all(|&(level, _)| level < 3));
        }
    }

    /// The walking search finds the binary search's bracket to the bit,
    /// from any cursor and for heights in any order.
    #[test]
    fn the_walking_bracket_is_the_searched_one() {
        // Stretched levels, and heights below, between, on and above them
        let z: Vec<f64> = (0..12)
            .map(|l| -80.0 + 0.5 * (l * l) as f64 + l as f64)
            .collect();
        let heights: Vec<f64> = (0..200).map(|i| -90.0 + 0.61 * i as f64).collect();
        let on_levels = z.iter().copied();
        for start in [0, 3, 11, 40] {
            // rising, as the kernels take them
            let mut cursor = start;
            for at in heights.iter().copied().chain(on_levels.clone()) {
                assert_eq!(bracket_from(&z, at, &mut cursor), bracket(&z, at), "{at}");
            }
            // falling, and jumping
            for at in heights.iter().rev().copied() {
                assert_eq!(bracket_from(&z, at, &mut cursor), bracket(&z, at), "{at}");
            }
            for i in 0..200 {
                let at = heights[(i * 73) % 200];
                assert_eq!(bracket_from(&z, at, &mut cursor), bracket(&z, at), "{at}");
            }
        }
        // one level, and two
        for z in [&[-5.0][..], &[-5.0, -1.0][..]] {
            for at in [-9.0, -5.0, -3.0, -1.0, 2.0] {
                assert_eq!(bracket_from(z, at, &mut 7), bracket(z, at), "{at}");
            }
        }
    }

    /// A route's hops leave and land at the other end's height on average,
    /// and every node's net volume is the direct edge's: `a, l` gives one,
    /// `b, l` takes one, the levels the climbs pass keep theirs.
    #[test]
    fn a_route_keeps_the_direct_edges_volumes_and_hops_at_one_height() {
        let z_a: Vec<f64> = (0..10).map(|l| -100.0 + 10.0 * l as f64 + 5.0).collect();
        let z_b: Vec<f64> = (0..10).map(|l| -20.0 + 2.0 * l as f64 + 1.0).collect();
        for l in 0..10 {
            let r = route(l, &z_a, -100.0, &z_b, -20.0);
            assert!((r.via[0] + r.via[1] - 1.0).abs() < 1e-15);
            // the net volume of every node of each column
            let (mut net_a, mut net_b) = (vec![0.0; 10], vec![0.0; 10]);
            let (mut height, mut total) = (0.0, 0.0);
            r.for_each_hop(l, |ta, tb, flux| {
                net_a[ta] -= flux;
                net_b[tb] += flux;
                height += flux * (z_b[tb] - z_a[ta]);
                total += flux;
            });
            let (mut up_a, mut up_b) = (vec![0.0; 9], vec![0.0; 9]);
            r.for_each_climb(l, |side, from, to, flux| match side {
                Side::A => add_climb(&mut up_a, from, to, flux),
                Side::B => add_climb(&mut up_b, from, to, flux),
            });
            for s in 0..9 {
                net_a[s] -= up_a[s];
                net_a[s + 1] += up_a[s];
                net_b[s] -= up_b[s];
                net_b[s + 1] += up_b[s];
            }
            for m in 0..10 {
                let (want_a, want_b) = if m == l { (-1.0, 1.0) } else { (0.0, 0.0) };
                assert!(
                    (net_a[m] - want_a).abs() < 1e-14,
                    "level {l}: a{m} {}",
                    net_a[m]
                );
                assert!(
                    (net_b[m] - want_b).abs() < 1e-14,
                    "level {l}: b{m} {}",
                    net_b[m]
                );
            }
            assert!((total - 1.0).abs() < 1e-14);
            // the hops' mean height difference: zero where each bracket
            // taken lies within its column's levels, half an end layer at
            // most where it is clamped
            let inside = |z: &[f64], at: f64| z[0] <= at && at <= z[z.len() - 1];
            let exact = (r.via[0] == 0.0 || inside(&z_a, z_b[l]))
                && (r.via[1] == 0.0 || inside(&z_b, z_a[l]));
            let bound = if exact { 1e-12 } else { 5.0 };
            assert!(height.abs() <= bound, "level {l}: hops {height} m apart");
        }
    }
}
