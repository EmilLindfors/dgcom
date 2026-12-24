//! Drag of fish-farm net cages in the 3D model.
//!
//! The 3D form of [`crate::source::CageDrag2D`]: the netting removes
//! momentum per unit volume at `S = −½ C_d a |u| u` wherever it hangs, from
//! the surface (the collar floats, so the net rides `η`) down to the net
//! depth `d`. On σ-layer `l` of a column of depth `D` that is a linear sink
//!
//! ```text
//!     ∂u_l/∂t = −λ_l u_l,    λ_l = ½ a φ χ_l (C_d |u_l| + c |n̂·u_l|),
//! ```
//!
//! with `φ` the node's share of the cage footprint (the weights of
//! [`CageDrag2D`]) and `χ_l` the fraction of the layer above the net bottom
//! `z = η − d` ([`net_fraction`]); the second term is a net band's drag on
//! the flow across its net (normal n̂, [`CageNode::normal`]; zero for a
//! footprint). Only the layers the net reaches feel it, each with its own
//! velocity. Over the column, `Σ_l Δσ_l χ_l = min(d, D)/D`, so for a
//! velocity uniform in depth the column-mean rate `Λ̄ = Σ_l Δσ_l λ_l` is the
//! 2D cage drag's ([`CageDrag2D::damping_rate`]) times `min(d, D)/D`.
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
use crate::source::{CageDrag2D, CageNode, RHO_WATER};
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

/// One cage entry as the rates read it: `(coefficient, net depth,
/// normal)` of a [`CageNode`].
pub type CageEntry = (f64, f64, [f64; 2]);

/// The entry `e` of `entries`, as [`layer_rate_on`] reads it.
#[inline]
pub fn cage_entry(entries: &[CageNode], e: usize) -> CageEntry {
    let n = &entries[e];
    (n.coefficient, n.net_depth, n.normal)
}

/// The drag rate `λ_l` (1/s) of the cage entries of one node on σ-layer
/// `level` with velocity `[u, v]`, in a column of depth `depth > 0`.
#[inline]
pub fn layer_rate(
    entries: &[CageNode],
    sigma: &SigmaGrid,
    level: usize,
    depth: f64,
    velocity: [f64; 2],
) -> f64 {
    layer_rate_on(
        entries.len(),
        |e| cage_entry(entries, e),
        [sigma.sigma_w(), sigma.d_sigma()],
        level,
        depth,
        velocity,
    )
}

/// [`layer_rate`] of `n` entries ([`CageEntry`]) on `[σ_w, Δσ]`:
/// `Σ_e χ_e coefficient_e · |u|`, the speed [`crate::math::hypot`]'s (the
/// GPU's bits), plus `Σ_e χ_e |normal_e·u|`, which is zero for footprints
/// (their rates keep the bits of the speed term alone).
#[inline]
pub fn layer_rate_on(
    n: usize,
    entry: impl Fn(usize) -> CageEntry,
    levels: [&[f64]; 2],
    level: usize,
    depth: f64,
    [u, v]: [f64; 2],
) -> f64 {
    let (mut along, mut across) = (0.0, 0.0);
    for e in 0..n {
        let (coefficient, net_depth, normal) = entry(e);
        let chi = net_fraction_on(levels, level, net_depth, depth);
        along += coefficient * chi;
        across += chi * (normal[0] * u + normal[1] * v).abs();
    }
    along * crate::math::hypot(u, v) + across
}

/// The cage-drag rates `λ_l` (1/s, [`layer_rate_on`]) of every layer of a
/// column of depth `depth` (m) under `n` cage entries ([`CageEntry`]) into
/// `rate`, on `[σ_w, Δσ]`: with the layers' velocities `[u, v]`, or the
/// depth mean's `mean` in a column shallower than `thin_depth`; zero where
/// it is dry.
#[allow(clippy::too_many_arguments)]
pub fn cage_rates(
    n: usize,
    entry: impl Fn(usize) -> CageEntry,
    levels: [&[f64]; 2],
    depth: f64,
    thin_depth: f64,
    [u, v]: [&[f64]; 2],
    mean: [f64; 2],
    rate: &mut [f64],
) {
    if depth <= 0.0 {
        rate.fill(0.0);
        return;
    }
    let thin = depth < thin_depth;
    for (l, r) in rate.iter_mut().enumerate() {
        let velocity = if thin { mean } else { [u[l], v[l]] };
        *r = layer_rate_on(n, &entry, levels, l, depth, velocity);
    }
}

/// The force of the water on the cages (N, in the mesh axes), all of them
/// together: the momentum their drag takes from the flow,
///
/// ```text
///     F = ρ₀ ∫ Σ_l H_l λ_l u_l dA,
/// ```
///
/// by the nodes' quadrature (`geom.mass`), with `λ_l` as [`layer_rate`], the
/// column's `depth(node)` and each layer's `velocity(node, level)` on the
/// σ-levels `sigma`. A 2D run is one layer ([`SigmaGrid::uniform`]`(1)`) of
/// its depth mean: `χ = min(d, D)/D`, [`CageDrag2D::damping_rate`]'s. Columns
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
        for (l, &ds) in sigma.d_sigma().iter().enumerate() {
            let u = velocity(node, l);
            let rate = layer_rate(entries, sigma, l, depth, u);
            let weight = RHO_WATER * geom.mass[node] * ds * depth * rate;
            force[0] += weight * u[0];
            force[1] += weight * u[1];
        }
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
        let entry = |coefficient, net_depth| CageNode {
            node: 0,
            coefficient,
            net_depth,
            normal: [0.0; 2],
        };
        // Shallow and deep net over a 10 m column of two layers, at speed 2
        let entries = [entry(0.01, 5.0), entry(0.02, 10.0)];
        let u = [1.2, 1.6];
        assert!((layer_rate(&entries, &sigma, 1, 10.0, u) - 0.06).abs() < 1e-15);
        assert!((layer_rate(&entries, &sigma, 0, 10.0, u) - 0.04).abs() < 1e-15);
        // A band's entry adds its speed across the net, |n·u| = 0.6 · 1.6
        let band = CageNode {
            normal: [0.0, 0.6],
            ..entry(0.01, 5.0)
        };
        let rate = layer_rate(&[band], &sigma, 1, 10.0, u);
        assert!((rate - (0.02 + 0.96)).abs() < 1e-15, "{rate}");
        assert_eq!(layer_rate(&[band], &sigma, 0, 10.0, u), 0.0);
    }
}
