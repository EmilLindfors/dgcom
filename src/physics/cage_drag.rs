//! Drag of fish-farm net cages in the 3D model.
//!
//! The 3D form of [`crate::source::CageDrag2D`]: the netting removes
//! momentum per unit volume at `S = −½ C_d a |u| u` wherever it hangs, from
//! the surface (the collar floats, so the net rides `η`) down to the depth
//! it reaches in the current, `d cos θ`. On σ-layer `l` of a column of depth
//! `D` that is a linear sink
//!
//! ```text
//!     ∂u_l/∂t = −λ_l u_l,
//!     λ_l = ½ φ χ_l [(c a + 0.04 a_t/cos θ) |u_l| + c a |n̂·u_l|],
//! ```
//!
//! with `φ` the node's share of the cage footprint (the weights of
//! [`CageDrag2D`]) and `χ_l` the fraction of the layer above the net bottom
//! `z = η − d cos θ` ([`net_fraction`]); the last term is a net band's drag
//! on the flow across its net (normal n̂, [`CageNode::normal`]), the first a
//! footprint's. The tilt is the column's own ([`crate::source::net_reach`]),
//! under the load of its current, `|u|²` meaned over the still net's depth
//! `d` (with the 2D module on a bed of its own the flow's current, `1/κ` times
//! the layers': [`crate::time::mode_split`], "Two beds"). Only the layers the net reaches feel it, each with its own velocity.
//! Over the column, `Σ_l Δσ_l χ_l = min(d cos θ, D)/D`, so for a velocity
//! uniform in depth the column-mean rate `Λ̄ = Σ_l Δσ_l λ_l` is the 2D cage
//! drag's ([`CageDrag2D::damping_rate`]).
//!
//! # Time discretisation (with [`crate::time::ModeSplitIntegrator`])
//!
//! As for the bottom drag ([`crate::physics::bottom_drag`]), the rates
//! `λ_l` are frozen at `tⁿ` over each baroclinic step
//! ([`crate::time::ModeSplitPhysics::layer_drag_into`]):
//! - the depth mean feels `−Λ̄ ū` in the barotropic pass, point-implicitly
//!   (`(hu, hv) ← (hu, hv)/(1 + Δt_s Λ̄)` per stage);
//! - the slow forcing `G` carries the rest, `−D Σ_l Δσ_l λ_l (u_l − ū)`,
//!   which vanishes without vertical shear: unsheared flow feels exactly the
//!   2D cage drag;
//! - the vertical diffusion takes `−λ_l u_lⁿ⁺¹` on every layer, implicitly.
//!   It shapes the profile only: the splitter resets the depth mean to the
//!   pass's `ū` afterwards.
//!
//! Freezing `λ` makes the drag first order in time, like the point-implicit
//! 2D drag. The 2D module must not carry the cages as well.
//!
//! The rear net sees the local velocity, so the reduction of the current
//! inside and behind the cage is left to the resolved flow, as in 2D.
//!
//! What the netting takes from the water loads the farm: [`force_on_cages`].

use crate::operators::GeometricFactors2D;
use crate::source::{CageDrag2D, CageNode, RHO_WATER, net_reach};
use crate::vertical::SigmaGrid;

/// Fraction of σ-layer `level` that lies above the bottom of a net hanging
/// `net_depth` (m) below the surface, in a column of depth `depth > 0`.
#[inline]
pub fn net_fraction(sigma: &SigmaGrid, level: usize, net_depth: f64, depth: f64) -> f64 {
    net_fraction_on([sigma.sigma_w(), sigma.d_sigma()], level, net_depth, depth)
}

/// [`net_fraction`] on the σ-surfaces and layer thicknesses
/// `[σ_w, Δσ]`.
#[inline]
pub fn net_fraction_on(
    [sigma_w, d_sigma]: [&[f64]; 2],
    level: usize,
    net_depth: f64,
    depth: f64,
) -> f64 {
    let net_bottom = (-net_depth / depth).max(-1.0);
    let (bottom, top) = (sigma_w[level].max(net_bottom), sigma_w[level + 1]);
    ((top - bottom) / d_sigma[level]).max(0.0)
}

/// The share of its still depth `drag_depth` (m) that a net of
/// [`crate::source::NetCage::give`] `give` reaches in a column of depth
/// `depth > 0` ([`net_reach`]), under the load of the layers' velocities
/// `velocity(l)`: `|u|²` meaned over the still net's depth, on `[σ_w, Δσ]`.
#[inline]
pub fn net_reach_in(
    give: f64,
    drag_depth: f64,
    levels: [&[f64]; 2],
    depth: f64,
    velocity: impl Fn(usize) -> [f64; 2],
) -> f64 {
    if give == 0.0 {
        return 1.0;
    }
    let (mut load, mut hung) = (0.0, 0.0);
    for (l, &ds) in levels[1].iter().enumerate() {
        let share = ds * net_fraction_on(levels, l, drag_depth, depth);
        let [u, v] = velocity(l);
        load += share * (u * u + v * v);
        hung += share;
    }
    if hung > 0.0 {
        net_reach(give, load / hung)
    } else {
        1.0
    }
}

/// The drag rate `λ_l` (1/s) of each of the `n` cage entries of one node, on
/// every σ-layer of `[σ_w, Δσ]` its net reaches in a column of depth
/// `depth > 0` with the layers' velocities `velocity(l)`: call
/// `add(l, rate)`, so that a layer's rate is the sum over its calls.
#[inline]
pub fn for_each_layer_rate(
    n: usize,
    entry: impl Fn(usize) -> CageNode,
    levels: [&[f64]; 2],
    depth: f64,
    velocity: impl Fn(usize) -> [f64; 2],
    mut add: impl FnMut(usize, f64),
) {
    for e in 0..n {
        let net = entry(e);
        let reach = net_reach_in(net.give, net.drag_depth, levels, depth, &velocity);
        for l in 0..levels[1].len() {
            let chi = net_fraction_on(levels, l, reach * net.drag_depth, depth);
            if chi > 0.0 {
                let [u, v] = velocity(l);
                // The speed as the GPU has it
                add(l, chi * net.rate(reach, [u, v], crate::math::hypot(u, v)));
            }
        }
    }
}

/// The cage-drag rates `λ_l` (1/s, [`for_each_layer_rate`]) of every layer
/// of a column of depth `depth` (m) under `n` cage entries into `rate`, on
/// `[σ_w, Δσ]`: with the layers' velocities `[u, v]`, or the depth mean's
/// `mean` in a column shallower than `thin_depth`; zero where it is dry.
#[allow(clippy::too_many_arguments)]
pub fn cage_rates(
    n: usize,
    entry: impl Fn(usize) -> CageNode,
    levels: [&[f64]; 2],
    depth: f64,
    thin_depth: f64,
    [u, v]: [&[f64]; 2],
    mean: [f64; 2],
    rate: &mut [f64],
) {
    rate.fill(0.0);
    if depth <= 0.0 {
        return;
    }
    let thin = depth < thin_depth;
    let velocity = |l: usize| if thin { mean } else { [u[l], v[l]] };
    for_each_layer_rate(n, entry, levels, depth, velocity, |l, r| rate[l] += r);
}

/// The force of the water on the cages (N, in the mesh axes), all of them
/// together: the momentum their drag takes from the flow,
///
/// ```text
///     F = ρ₀ ∫ Σ_l H_l λ_l u_l dA,
/// ```
///
/// by the nodes' quadrature (`geom.mass`), with `λ_l` as
/// [`for_each_layer_rate`], the column's `depth(node)` and each layer's `velocity(node, level)` on the
/// σ-levels `sigma`. A 2D run is one layer ([`SigmaGrid::uniform`]`(1)`) of
/// its depth mean, with [`CageDrag2D::damping_rate`]'s rate. Columns
/// no deeper than `h_dry` carry none.
pub fn force_on_cages(
    cages: &CageDrag2D,
    geom: &GeometricFactors2D,
    sigma: &SigmaGrid,
    h_dry: f64,
    depth: impl Fn(usize) -> f64,
    velocity: impl Fn(usize, usize) -> [f64; 2],
) -> [f64; 2] {
    let mut force = [0.0; 2];
    for entries in cages.nodes().chunk_by(|a, b| a.node == b.node) {
        let node = entries[0].node;
        let depth = depth(node);
        if depth <= h_dry {
            continue;
        }
        for_each_layer_rate(
            entries.len(),
            |e| entries[e],
            [sigma.sigma_w(), sigma.d_sigma()],
            depth,
            |l| velocity(node, l),
            |l, rate| {
                let u = velocity(node, l);
                let weight = RHO_WATER * geom.mass[node] * sigma.d_sigma()[l] * depth * rate;
                force[0] += weight * u[0];
                force[1] += weight * u[1];
            },
        );
    }
    force
}

/// The cage entries of every node of element `k` (`n_nodes` nodes), in
/// order: call `f(i, entries)` for each node `i` that has any.
pub fn for_each_caged_node(
    cages: &CageDrag2D,
    k: usize,
    n_nodes: usize,
    mut f: impl FnMut(usize, &[CageNode]),
) {
    let nodes = cages.nodes();
    let (first, end) = (k * n_nodes, (k + 1) * n_nodes);
    let mut start = cages.first_at_or_after(first);
    while start < nodes.len() && nodes[start].node < end {
        let node = nodes[start].node;
        let stop = start + nodes[start..].partition_point(|n| n.node == node);
        f(node - first, &nodes[start..stop]);
        start = stop;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{Footprint, Mesh2D};
    use crate::operators::DGOperators2D;
    use crate::source::NetCage;
    use crate::vertical::{SigmaGrid, UniformStretching};

    /// In a uniform current `U` the force on a cage over its footprint is
    /// `½ ρ₀ C_d a A min(d, D) U²` along it, whatever the elements and the
    /// levels, in 2D as in 3D; with a sheared current it is the layers', and
    /// a dry column carries none.
    #[test]
    fn the_force_on_a_cage_is_its_drag_in_the_current() {
        let mesh = Mesh2D::uniform_rectangle(0.0, 300.0, 0.0, 200.0, 7, 5);
        let ops = DGOperators2D::new(2);
        let geom = GeometricFactors2D::compute(&mesh, &ops);
        let (radius, drag, net) = (25.0, 0.02, 12.0);
        let center = [140.0, 90.0];
        let cage = NetCage::new(Footprint::Circle { center, radius }, net, drag);
        let cages = CageDrag2D::new(&mesh, &ops, &[cage]);
        let area = std::f64::consts::PI * radius * radius;
        let u = [0.3, -0.4];
        for (levels, depth) in [(1, 20.0), (8, 20.0), (1, 9.0), (8, 9.0)] {
            let sigma = SigmaGrid::uniform(levels);
            let f = force_on_cages(&cages, &geom, &sigma, 1e-3, |_| depth, |_, _| u);
            let size = 0.5 * RHO_WATER * drag * area * f64::min(net, depth) * 0.25;
            // The footprint's area on the nodes is exact to the bisection's
            // tolerance
            for (f, u) in f.iter().zip(u) {
                let expect = size * u / 0.5;
                assert!(
                    (f / expect - 1.0).abs() < 1e-3,
                    "{levels} levels of {depth} m: {f} against {expect}"
                );
            }
        }
        // u in the upper half of 20 m alone: 10 of the net's 12 m
        let sigma = SigmaGrid::uniform(2);
        let upper = |_, l| if l == 1 { u } else { [0.0; 2] };
        let f = force_on_cages(&cages, &geom, &sigma, 1e-3, |_| 20.0, upper);
        let size = 0.5 * RHO_WATER * drag * area * 10.0 * 0.25;
        assert!((f[0].hypot(f[1]) / size - 1.0).abs() < 1e-3, "{f:?}");
        let f = force_on_cages(&cages, &geom, &sigma, 1e-3, |_| 1e-4, |_, _| u);
        assert_eq!(f, [0.0; 2]);
    }

    #[test]
    fn layers_above_the_net_bottom_are_inside() {
        // Four layers of a 20 m column, net to 7.5 m: the top layer whole,
        // the second half, the lower two not at all
        let sigma = SigmaGrid::new(4, UniformStretching);
        let fractions: Vec<f64> = (0..4).map(|l| net_fraction(&sigma, l, 7.5, 20.0)).collect();
        let expect = [0.0, 0.0, 0.5, 1.0];
        for (f, e) in fractions.iter().zip(expect) {
            assert!((f - e).abs() < 1e-14, "{fractions:?}");
        }
        // A net deeper than the column reaches every layer
        for l in 0..4 {
            assert!((net_fraction(&sigma, l, 30.0, 20.0) - 1.0).abs() < 1e-14);
        }
    }

    #[test]
    fn the_column_sum_is_the_2d_net_share() {
        // Σ Δσ_l χ_l = min(d, D)/D on stretched levels too
        let sigma = SigmaGrid::new(
            7,
            crate::vertical::SongHaidvogelStretching::new(5.0, 0.4, 10.0),
        );
        for (d, depth) in [(3.0, 40.0), (17.3, 40.0), (40.0, 40.0), (55.0, 40.0)] {
            let sum: f64 = (0..7)
                .map(|l| sigma.d_sigma()[l] * net_fraction(&sigma, l, d, depth))
                .sum();
            let expect = f64::min(d, depth) / depth;
            assert!((sum - expect).abs() < 1e-14, "d {d}: {sum} vs {expect}");
        }
    }

    #[test]
    fn overlapping_cages_add_layer_by_layer() {
        let sigma = SigmaGrid::new(2, UniformStretching);
        let entry = |coefficient, drag_depth| CageNode {
            node: 0,
            coefficient,
            tangential: 0.0,
            normal: [0.0; 2],
            drag_depth,
            give: 0.0,
        };
        let u = [1.2, 1.6];
        let rates = |entries: &[CageNode]| {
            let mut rate = [f64::NAN; 2];
            cage_rates(
                entries.len(),
                |e| entries[e],
                [sigma.sigma_w(), sigma.d_sigma()],
                10.0,
                0.1,
                [&[u[0]; 2], &[u[1]; 2]],
                u,
                &mut rate,
            );
            rate
        };
        // Shallow and deep net over a 10 m column of two layers, at speed 2
        let [low, high] = rates(&[entry(0.01, 5.0), entry(0.02, 10.0)]);
        assert!((high - 0.06).abs() < 1e-15 && (low - 0.04).abs() < 1e-15);
        // A band's entry adds its speed across the net, |n·u| = 0.6 · 1.6
        let band = CageNode {
            normal: [0.0, 0.6],
            ..entry(0.01, 5.0)
        };
        let [low, high] = rates(&[band]);
        assert!((high - (0.02 + 0.96)).abs() < 1e-15 && low == 0.0);
    }

    /// A net that gives to the current drags on the layers above its lifted
    /// bottom alone, as the still net does but for the netting's tangential
    /// drag, which the lost depth packs together; the load is the current's
    /// over the still net's depth.
    #[test]
    fn a_lifted_net_leaves_the_layers_below_it() {
        let sigma = SigmaGrid::new(20, UniformStretching);
        let still = CageNode {
            node: 0,
            coefficient: 0.01,
            tangential: 0.002,
            normal: [0.0; 2],
            drag_depth: 26.0,
            give: 0.0,
        };
        let net = CageNode { give: 9.0, ..still };
        // 0.8 m/s above 10 m of 40 and 0.4 below: |u|² over the net's 26 m
        let speed = |l: usize| if l >= 15 { 0.8 } else { 0.4 };
        let (u, v): ([f64; 20], _) = (std::array::from_fn(speed), [0.0; 20]);
        let rates = |entry: CageNode| {
            let mut rate = [f64::NAN; 20];
            let levels = [sigma.sigma_w(), sigma.d_sigma()];
            cage_rates(
                1,
                |_| entry,
                levels,
                40.0,
                0.1,
                [&u, &v],
                [0.5, 0.0],
                &mut rate,
            );
            rate
        };
        let load = (10.0 * 0.64 + 16.0 * 0.16) / 26.0;
        let reach = net_reach(9.0, load);
        assert!((0.6..0.8).contains(&reach), "{reach}");
        let (lifted, flat) = (rates(net), rates(still));
        for l in 0..20 {
            // Layers of 2 m, the lowest first
            let top = 2.0 * (19 - l) as f64;
            let share = |bottom: f64| ((bottom - top) / 2.0).clamp(0.0, 1.0);
            let expect = share(26.0) * 0.012 * speed(l);
            assert!(
                (flat[l] - expect).abs() < 1e-15,
                "still, {top} m: {}",
                flat[l]
            );
            let expect = share(26.0 * reach) * (0.01 + 0.002 / reach) * speed(l);
            assert!((lifted[l] - expect).abs() < 1e-14, "{top} m: {}", lifted[l]);
        }
    }
}
