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
//! height, between its bed and its free surface ([`Water`]); where one
//! does not (a node below the other column's bed, or above its surface),
//! the other takes all of the flux. Where neither does the two levels
//! have no water at one height: the level of one column lies over the
//! other's surface, and the other's under the first one's bed (a fall:
//! water perched over its neighbour's, a film on a beach over the next
//! one down). The flux then passes the nearest water there is, the lower
//! column's top level: the route through the lower column, its bracket
//! clamped to the surface.
//! The net volume of every node is the direct edge's, so the layers'
//! continuity, `Ω`, the mode splitter's shares and the 2D/3D identity are
//! untouched: a route only changes where the water passes on its way, and
//! so what the stratification sees.
//!
//! The surface bounds a route as the bed does since 2026-12-10. At rest it
//! never binds (the surfaces are level, and a level's centre lies under
//! its own). Until then a height above a column's surface was taken at
//! the column's top level, as a height within its top half-layer is,
//! whether or not the other column held water at this one's heights:
//! where the surface is steep (a bore, a front flooding a beach), every
//! level of the higher column above the lower one's surface then crossed
//! through the lower column's top cell, which over a stretched grid is
//! millimetres thick, for half of its flux. The hops are explicit: that
//! cell passed 163 times its volume in a stage (the wet/dry beach of the
//! device's judges, 4 mm of a 1.2 m column), and a uniform tracer left its
//! value from round-off within one step (1e-5 on one level of local 3D
//! steps, 1e19 on two; `notes/gpu.md`, "The scheme at equal heights on the
//! device"). Now the higher column, which holds water at the lower one's
//! heights, takes all of it there.
//!
//! A fall keeps the top level, because nothing else is as near: on its
//! direct edge (tried the same day) a film on a beach is joined along its
//! σ-level to the water a step down, and the shore elements of the 0.5 m
//! seiche over the 2926 patch left their range by 5.6e-4 °C where they
//! leave it by 4.0e-5 (`a_seiche_over_a_steep_shore_keeps_its_tracers_in_range`).
//! What a fall lands in one cell is not bounded by this rule
//! (`notes/geometry-mesh.md`, Parked: the hops' advective bound).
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

/// Where a column holds water: from its bed up to its free surface.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Water {
    pub bed: f64,
    pub surface: f64,
}

impl Water {
    /// Every column's water under the free surfaces `eta` over the beds
    /// `bed`.
    pub fn of_columns(eta: &[f64], bed: &[f64]) -> Vec<Self> {
        eta.iter()
            .zip(bed)
            .map(|(&surface, &bed)| Self { bed, surface })
            .collect()
    }

    /// Whether the column holds water at the height `z`.
    #[inline]
    pub fn holds(&self, z: f64) -> bool {
        z >= self.bed && z <= self.surface
    }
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
    bracket_of(z.len(), |m| z[m], at, cursor)
}

/// [`bracket_from`] in a column of `n` levels whose heights are `z(level)`
/// (ascending): the same steps on the same numbers, for a caller that holds
/// the heights as a formula and not as a slice (the device's kernels,
/// `gpu/src/baroclinic.rs`: `η + σ_l D` of a column).
#[inline]
pub fn bracket_of(
    n: usize,
    z: impl Fn(usize) -> f64,
    at: f64,
    cursor: &mut usize,
) -> [(usize, f64); 2] {
    let top = n - 1;
    if top == 0 || at <= z(0) {
        return [(0, 1.0), (0, 0.0)];
    }
    if at >= z(top) {
        return [(top, 1.0), (top, 0.0)];
    }
    // z[m] ≤ at < z[m + 1]
    let mut m = (*cursor).min(top - 1);
    while m + 1 < top && z(m + 1) <= at {
        m += 1;
    }
    while m > 0 && z(m) > at {
        m -= 1;
    }
    *cursor = m;
    let (below, above) = (z(m), z(m + 1));
    let w = (at - below) / (above - below);
    [(m, 1.0 - w), (m + 1, w)]
}

/// The route of level `l` between the columns `a` and `b`, with level
/// heights `z_a`, `z_b` (ascending) in the waters `water_a`, `water_b`.
#[inline]
pub fn route(l: usize, z_a: &[f64], water_a: Water, z_b: &[f64], water_b: Water) -> Route {
    route_from(l, z_a, water_a, z_b, water_b, &mut [l, l])
}

/// [`route`], its two brackets searched from `cursors` ([`bracket_from`]):
/// start a pair's levels with `[0, 0]` and take them in order.
#[inline]
pub fn route_from(
    l: usize,
    z_a: &[f64],
    water_a: Water,
    z_b: &[f64],
    water_b: Water,
    cursors: &mut [usize; 2],
) -> Route {
    route_of(
        l,
        z_a.len(),
        |m| z_a[m],
        water_a,
        |m| z_b[m],
        water_b,
        cursors,
    )
}

/// [`route_from`] between two columns of `n` levels whose heights are
/// `z_a(level)`, `z_b(level)` ([`bracket_of`]).
#[inline]
pub fn route_of(
    l: usize,
    n: usize,
    z_a: impl Fn(usize) -> f64,
    water_a: Water,
    z_b: impl Fn(usize) -> f64,
    water_b: Water,
    cursors: &mut [usize; 2],
) -> Route {
    let (at_a, at_b) = (z_a(l), z_b(l));
    // Column a holds water at z_b; column b at z_a
    let via = match (water_a.holds(at_b), water_b.holds(at_a)) {
        (true, true) => [0.5, 0.5],
        (true, false) => [1.0, 0.0],
        (false, true) => [0.0, 1.0],
        // Neither, a fall: the level of one column lies over the other's
        // surface and the other's under the first one's bed. Through the
        // lower column, whose bracket is its top level (heights that are
        // not numbers come here too, with brackets that are not numbers)
        (false, false) if at_b > water_a.surface => [1.0, 0.0],
        (false, false) => [0.0, 1.0],
    };
    Route {
        via,
        a: bracket_of(n, z_a, at_b, &mut cursors[0]),
        b: bracket_of(n, z_b, at_a, &mut cursors[1]),
    }
}

/// A route's four hops for a unit flux from `(a, l)` to `(b, l)`, as
/// [`Route::hops`] gives them: `(level in a, level in b, flux)`, a flux of
/// zero where the route has no such hop.
pub type Hops = [(usize, usize, f64); 4];

impl Route {
    /// The hops of [`Self::for_each_hop`] in its order, as an array: a
    /// kernel that cannot take a closure's captures by `&mut` (the device's)
    /// loops over these and leaves out the hops without flux, as
    /// [`Self::for_each_hop`] does. The first two climb column `a`
    /// ([`Self::for_each_climb`]: from `l` to the hop's level in `a`, where
    /// they differ), the last two column `b` (from the hop's level in `b` to
    /// `l`).
    #[inline]
    pub fn hops(&self, l: usize) -> Hops {
        let [(a0, wa0), (a1, wa1)] = self.a;
        let [(b0, wb0), (b1, wb1)] = self.b;
        [
            (a0, l, self.via[0] * wa0),
            (a1, l, self.via[0] * wa1),
            (l, b0, self.via[1] * wb0),
            (l, b1, self.via[1] * wb1),
        ]
    }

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
            let water = Water {
                bed: -35.0,
                surface: -5.0,
            };
            let r = route(1, &z, water, &z, water);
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

    /// What the device's kernels take of a route (`gpu/src/three_d.rs`,
    /// `gpu/src/baroclinic.rs`): the hops as an array are `for_each_hop`'s
    /// in its order, a hop without flux where it gives none, and the climbs
    /// follow from them; clamped brackets, one-sided routes and a single
    /// level among them.
    #[test]
    fn the_hops_as_an_array_are_the_routes_own() {
        let water = |bed: f64, surface: f64| Water { bed, surface };
        let columns: [(Vec<f64>, Water); 5] = [
            (
                (0..10).map(|l| -100.0 + 10.0 * l as f64 + 5.0).collect(),
                water(-100.0, 0.0),
            ),
            (
                (0..10).map(|l| -20.0 + 2.0 * l as f64 + 1.0).collect(),
                water(-20.0, 0.0),
            ),
            // stretched, and the surface 0.3 m up
            (
                (0..10)
                    .map(|l| -41.0 + 0.4 * (l * l) as f64 + 0.7 * l as f64)
                    .collect(),
                water(-41.5, 0.3),
            ),
            // a level of the first column's, to the bit; its surface far
            // under the others'
            (
                (0..10).map(|l| -95.0 + 1.0 * l as f64).collect(),
                water(-95.5, -85.5),
            ),
            (
                (0..10).map(|l| -3.0 + 0.3 * l as f64).collect(),
                water(-3.15, -0.15),
            ),
        ];
        let mut one_sided = 0;
        let mut clamped = 0;
        let mut falls = 0;
        for (z_a, water_a) in &columns {
            for (z_b, water_b) in &columns {
                for l in 0..10 {
                    let r = route(l, z_a, *water_a, z_b, *water_b);
                    falls += usize::from(!water_a.holds(z_b[l]) && !water_b.holds(z_a[l]));
                    let mut listed = Vec::new();
                    r.for_each_hop(l, |ta, tb, flux| listed.push((ta, tb, flux)));
                    let with_flux = |hops: Hops| -> Vec<(usize, usize, f64)> {
                        hops.into_iter().filter(|hop| hop.2 != 0.0).collect()
                    };
                    assert_eq!(with_flux(r.hops(l)), listed, "level {l}");
                    // The climbs: column a's from l to the hop's level in a
                    // (the first two hops), column b's from the hop's level
                    // in b to l (the last two)
                    let mut climbs = Vec::new();
                    r.for_each_climb(l, |side, from, to, flux| {
                        climbs.push((side, from, to, flux))
                    });
                    let from_hops: Vec<_> = r
                        .hops(l)
                        .into_iter()
                        .enumerate()
                        .filter(|&(_, (ta, tb, flux))| flux != 0.0 && ta != tb)
                        .map(|(h, (ta, tb, flux))| match h {
                            0 | 1 => (Side::A, tb, ta, flux),
                            _ => (Side::B, tb, ta, flux),
                        })
                        .collect();
                    assert_eq!(from_hops, climbs, "level {l}: the climbs");
                    one_sided += usize::from(r.via != [0.5, 0.5]);
                    clamped += usize::from(r.a[0].0 == r.a[1].0 || r.b[0].0 == r.b[1].0);
                }
            }
        }
        assert!(
            one_sided > 20 && clamped > 20 && falls > 5,
            "{one_sided}, {clamped}, {falls}"
        );
        // one level: every bracket is the level itself
        let r = route(0, &[-5.0], water(-10.0, 0.0), &[-1.0], water(-2.0, 0.0));
        let mut listed = Vec::new();
        r.for_each_hop(0, |ta, tb, flux| listed.push((ta, tb, flux)));
        let hops: Vec<_> = r.hops(0).into_iter().filter(|hop| hop.2 != 0.0).collect();
        assert_eq!(hops, listed);
    }

    /// A route's hops leave and land at the other end's height on average,
    /// and every node's net volume is the direct edge's: `a, l` gives one,
    /// `b, l` takes one, the levels the climbs pass keep theirs.
    #[test]
    fn a_route_keeps_the_direct_edges_volumes_and_hops_at_one_height() {
        let z_a: Vec<f64> = (0..10).map(|l| -100.0 + 10.0 * l as f64 + 5.0).collect();
        let z_b: Vec<f64> = (0..10).map(|l| -20.0 + 2.0 * l as f64 + 1.0).collect();
        let (water_a, water_b) = (
            Water {
                bed: -100.0,
                surface: 0.0,
            },
            Water {
                bed: -20.0,
                surface: 0.0,
            },
        );
        for l in 0..10 {
            let r = route(l, &z_a, water_a, &z_b, water_b);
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

    /// The heights of the centres of `n` layers thinning to the surface (a
    /// stretched grid's) in a column's water.
    fn stretched(n: usize, water: Water) -> Vec<f64> {
        let edge = |m: usize| -(1.0 - m as f64 / n as f64).powi(3);
        (0..n)
            .map(|l| water.surface + 0.5 * (edge(l) + edge(l + 1)) * (water.surface - water.bed))
            .collect()
    }

    /// Regression (2026-12-10): a route climbed a column to a height above
    /// its own free surface, taken at its top level. Across a bore every
    /// level of the higher column over the lower one's surface then hopped
    /// through the lower column's top cell, 0.15 mm thick here: with a unit
    /// flux on every level it passed 9 fluxes (now its own level's), over
    /// heights 1.3 m apart (now within a layer). The explicit hops through
    /// such a cell took a uniform tracer from its value within a step (the
    /// device's judges, `dgcom-gpu judges`, on local 3D steps).
    #[test]
    fn a_route_does_not_climb_a_column_above_its_surface() {
        let n = 20;
        let (water_a, water_b) = (
            Water {
                bed: -5.0,
                surface: -3.8,
            },
            Water {
                bed: -5.0,
                surface: -2.5,
            },
        );
        let (z_a, z_b) = (stretched(n, water_a), stretched(n, water_b));
        // The widest gap an edge of a route joins: two centres of a column,
        // or an end's half layer
        let widest = |z: &[f64], water: Water| {
            z.windows(2)
                .map(|pair| pair[1] - pair[0])
                .fold((z[0] - water.bed).max(water.surface - z[n - 1]), f64::max)
        };
        let gap = widest(&z_a, water_a).max(widest(&z_b, water_b));
        let above = z_b.iter().filter(|&&z| z > water_a.surface).count();
        assert!(above >= 10, "{above} levels of b lie over a's surface");
        for (z_a, water_a, z_b, water_b) in [
            (&z_a, water_a, &z_b, water_b),
            (&z_b, water_b, &z_a, water_a),
        ] {
            // What passes the top cell of each column, a unit flux on
            // every level
            let (mut top_a, mut top_b) = (0.0, 0.0);
            for l in 0..n {
                let r = route(l, z_a, water_a, z_b, water_b);
                let mut total = 0.0;
                r.for_each_hop(l, |ta, tb, flux| {
                    total += flux;
                    let apart = (z_b[tb] - z_a[ta]).abs();
                    assert!(
                        apart <= gap,
                        "level {l}: a hop between a{ta} and b{tb}, {apart:.2} m apart (the \
                         widest layer: {gap:.2} m)"
                    );
                    top_a += if ta == n - 1 { flux } else { 0.0 };
                    top_b += if tb == n - 1 { flux } else { 0.0 };
                });
                assert!((total - 1.0).abs() < 1e-15, "level {l}: {total}");
            }
            assert!(
                top_a <= 1.5 && top_b <= 1.5,
                "the top cells pass {top_a} and {top_b} levels' fluxes"
            );
        }
    }

    /// Where a level of each column lies past the other's water (one over
    /// the other's surface, that one's under the first one's bed: a fall)
    /// the flux passes the lower column's top level, the nearest water:
    /// one hop from there to the upper column's level, and the climb of
    /// the lower column between its level and its top. Where one column
    /// holds the other's height, that one's route takes all. In both
    /// orders of the pair.
    ///
    /// A fall on its direct edge (the mutant: the rule tried first on
    /// 2026-12-10) joins the film on a beach to the water a step down
    /// along its σ-level; `a_seiche_over_a_steep_shore_keeps_its_tracers_in_range`
    /// has what that costs.
    #[test]
    fn a_fall_lands_on_the_lower_columns_top_level() {
        let n = 10;
        let (lower, upper) = (
            Water {
                bed: -5.0,
                surface: -3.0,
            },
            Water {
                bed: -3.5,
                surface: -1.0,
            },
        );
        let column = |water: Water| -> Vec<f64> {
            (0..n)
                .map(|l| water.bed + (l as f64 + 0.5) / n as f64 * (water.surface - water.bed))
                .collect()
        };
        let (z_lower, z_upper) = (column(lower), column(upper));
        let top = n - 1;
        let mut kinds = [0; 3];
        for l in 0..n {
            let r = route(l, &z_lower, lower, &z_upper, upper);
            let swapped = route(l, &z_upper, upper, &z_lower, lower);
            assert_eq!(swapped.via, [r.via[1], r.via[0]], "level {l}");
            assert_eq!((swapped.a, swapped.b), (r.b, r.a), "level {l}");
            match (lower.holds(z_upper[l]), upper.holds(z_lower[l])) {
                (false, false) => {
                    // over the lower column's surface, under the upper
                    // one's bed
                    assert!(z_upper[l] > lower.surface && z_lower[l] < upper.bed);
                    let mut hops = Vec::new();
                    r.for_each_hop(l, |ta, tb, flux| hops.push((ta, tb, flux)));
                    assert_eq!(hops, [(top, l, 1.0)], "level {l}");
                    let mut climbs = Vec::new();
                    r.for_each_climb(l, |side, from, to, flux| {
                        climbs.push((side, from, to, flux))
                    });
                    assert_eq!(climbs, [(Side::A, l, top, 1.0)], "level {l}");
                    // ... and with the upper column first
                    let mut hops = Vec::new();
                    swapped.for_each_hop(l, |ta, tb, flux| hops.push((ta, tb, flux)));
                    assert_eq!(hops, [(l, top, 1.0)], "level {l}, swapped");
                    let mut climbs = Vec::new();
                    swapped.for_each_climb(l, |side, from, to, flux| {
                        climbs.push((side, from, to, flux))
                    });
                    assert_eq!(climbs, [(Side::B, top, l, 1.0)], "level {l}, swapped");
                    kinds[0] += 1;
                }
                (true, false) => {
                    assert_eq!(r.via, [1.0, 0.0]);
                    kinds[1] += 1;
                }
                (false, true) => {
                    assert_eq!(r.via, [0.0, 1.0]);
                    kinds[2] += 1;
                }
                (true, true) => panic!("level {l}: both columns hold the other's height"),
            }
        }
        assert!(kinds.iter().all(|&count| count >= 2), "{kinds:?}");
    }

    /// Under level surfaces the surface bounds no route: the routes are
    /// those of the beds alone, to the bit (the rest states the scheme was
    /// built on), also with the surfaces a wave's height apart.
    #[test]
    fn level_surfaces_bound_no_route() {
        let n = 20;
        for (bed_a, bed_b, wave) in [
            (-300.0, -15.0, 0.0),
            (-15.0, -300.0, 0.0),
            (-8.0, -0.2, 0.0),
            (-40.0, -35.0, 1e-9),
            (-2.0, -60.0, -1e-9),
        ] {
            let (water_a, water_b) = (
                Water {
                    bed: bed_a,
                    surface: 0.3,
                },
                Water {
                    bed: bed_b,
                    surface: 0.3 + wave,
                },
            );
            let (z_a, z_b) = (stretched(n, water_a), stretched(n, water_b));
            let unbounded = |water: Water| Water {
                surface: f64::INFINITY,
                ..water
            };
            for l in 0..n {
                assert_eq!(
                    route(l, &z_a, water_a, &z_b, water_b),
                    route(l, &z_a, unbounded(water_a), &z_b, unbounded(water_b)),
                    "beds {bed_a} and {bed_b}, level {l}"
                );
            }
        }
    }
}
