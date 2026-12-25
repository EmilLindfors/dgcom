//! The advection of tracers at an element's lowest node, held to the local
//! maximum principle.
//!
//! On a steep bed the lowest σ-cells of an element's deepest node lie below
//! the beds of all its other nodes: no other water of the element stands at
//! their height. The horizontal tracer limiter compares a node with the
//! element's own columns at its height
//! ([`crate::solver::TracerLimiter3DConfig::with_columns_at_heights`]), and
//! there that column is the node itself. Whatever the advection makes of it
//! is within its bounds, so an undershoot stays, and the next stage starts
//! from it. (On the Frøya coastline a node 68 m deep in water of 8.2 °C and
//! up fell to 6.4 °C within two and a half hours.)
//!
//! What it lacks is what the σ-layer itself says of the advection: transport
//! brings a node the water of the nodes around it, so a node colder than all
//! of them cannot be made colder by it. In the semi-discrete form (a *local
//! extremum diminishing* scheme; Jameson 1995, Kuzmin & Turek 2002) the
//! advective tendency of the concentration,
//!
//! ```text
//!     R_i = ∂(H_z C)_i/∂t − C_i ∂H_z,i/∂t,
//! ```
//!
//! is not negative where `C_i` is the least of its stencil, and not positive
//! where it is the largest. [`hold_lone_extrema`] sees to it at those cells
//! alone. The stencil is the element's nodes on the layer, the two cells
//! above and below, and the nodes at the same point of the elements beside
//! it. Where `R_i` has the wrong sign it is taken to zero by an exchange with
//! the element's other nodes on the layer, in proportion to their difference
//! from the node:
//!
//! ```text
//!     M_j ∂(H_z C)_j/∂t += M_i R_i · M_j |C_j − C_i| / Σ_m M_m |C_m − C_i|,
//! ```
//!
//! the least diffusion between the node and the rest that keeps it from
//! growing. It moves the other nodes towards the node, so it makes no new
//! extremum of theirs; it conserves the layer's inventory; it is nothing for
//! a uniform tracer and in water at rest, where `R_i = 0`. A cold pool that
//! lies in the hole stays: only its growth from within is stopped.

use crate::mesh::{Bathymetry2D, Mesh2D};
use crate::operators::{DGOperators2D, GeometricFactors2D};
use crate::solver::core::blocks::{Blocks, Pooled, for_each_block};
use crate::solver::rhs::{Boundaries3D, FaceExterior};
use crate::solver::state::Solution3D;
use crate::types::ElementIndex;
use crate::vertical::SigmaGrid;

/// The node of an element that alone holds water at the height of its lowest
/// cells, and the height those cells stay under: the lowest bed of the other
/// nodes. `None` if two nodes share the lowest bed, or fewer than two nodes
/// have water. `bed(j)` is `None` for a node left out (a thin column).
#[inline]
pub fn lone_node(n_nodes: usize, bed: impl Fn(usize) -> Option<f64>) -> Option<(usize, f64)> {
    let (mut lowest, mut least, mut second) = (0, f64::INFINITY, f64::INFINITY);
    for j in 0..n_nodes {
        let Some(b) = bed(j) else {
            continue;
        };
        if b < least {
            (lowest, second, least) = (j, least, b);
        } else if b < second {
            second = b;
        }
    }
    (least < second && second < f64::INFINITY).then_some((lowest, second))
}

/// The inventory tendency that node `i`'s cell gives up for its tracer `C_i`
/// not to grow past its stencil's range `(low, high)`, as `R_i` of the module
/// docs: `rate − C_i · thickness_rate` where the node is at or beyond an end
/// of the range and the tendency drives it further, else 0.
#[inline]
pub fn growth_of_extremum(
    value: f64,
    rate: f64,
    thickness_rate: f64,
    (low, high): (f64, f64),
) -> f64 {
    let growth = rate - value * thickness_rate;
    if (value <= low && growth < 0.0) || (value >= high && growth > 0.0) {
        growth
    } else {
        0.0
    }
}

/// The exchange that takes the growth of an extremum out of node `i`'s cell
/// in a layer of an element: `(growth, exchange)`, with which the cell's
/// inventory tendency changes by `−growth` and node `j`'s by `exchange ·
/// |C_j − C_i|` (see the module docs). `None` where nothing grows, or no
/// other node has a value to exchange with.
///
/// `value(j)` is the layer's `C_j`, `mass(j)` the node's mass, 0 for a node
/// that takes no part (a thin column); `(low, high)` the range of the rest of
/// the stencil, the cells outside this layer or element; `rate` and
/// `thickness_rate` the cell's `∂(H_z C)/∂t` and `∂H_z/∂t`.
#[inline]
pub fn lone_exchange(
    i: usize,
    n_nodes: usize,
    value: impl Fn(usize) -> f64,
    mass: impl Fn(usize) -> f64,
    (mut low, mut high): (f64, f64),
    rate: f64,
    thickness_rate: f64,
) -> Option<(f64, f64)> {
    let own = value(i);
    let mut total = 0.0;
    for j in 0..n_nodes {
        if j != i {
            let c = value(j);
            low = low.min(c);
            high = high.max(c);
            total += mass(j) * (c - own).abs();
        }
    }
    let growth = growth_of_extremum(own, rate, thickness_rate, (low, high));
    (growth != 0.0 && total > 0.0).then(|| (growth, mass(i) * growth / total))
}

/// Take the growth of extrema out of the inventory tendencies `rhs` of
/// `state`'s T and S at the lone cells of `elements` (see the module docs).
///
/// `thickness_rates(k, i, out)` writes the layers' `∂H_z/∂t` at node `i` of
/// element `k` as `rhs` has it: the tendency, over `C`, of a uniform tracer.
/// Columns shallower than `thin_depth` give nothing. A node on an open face
/// is left alone: what lies beyond is not in the stencil.
#[allow(clippy::too_many_arguments)]
pub fn hold_lone_extrema(
    rhs: [&mut [f64]; 2],
    state: &Solution3D,
    thickness_rates: impl Fn(usize, usize, &mut [f64]) + Sync,
    mesh: &Mesh2D,
    ops: &DGOperators2D,
    geom: &GeometricFactors2D,
    sigma: &SigmaGrid,
    bathymetry: &Bathymetry2D,
    boundaries: &Boundaries3D,
    thin_depth: f64,
    elements: Blocks,
) {
    let (nn, nl, nfn) = (state.n_nodes, state.n_levels, ops.n_face_nodes);
    let tracers = [&state.temp[..], &state.salt[..]];
    for_each_block(
        elements,
        rhs,
        || Pooled::take(|rates: &Vec<f64>| rates.len() == nl, || vec![0.0; nl]),
        |rates, k, mut rhs_k| {
            let bed = &bathymetry.data[k * nn..(k + 1) * nn];
            let eta = &state.eta.data[k * nn..(k + 1) * nn];
            let water = |j: usize| (eta[j] - bed[j] >= thin_depth).then_some(bed[j]);
            let Some((i, others)) = lone_node(nn, water) else {
                return;
            };
            let depth = eta[i] - bed[i];
            // The same point in the elements beside this one
            let mut beside = [usize::MAX; 2];
            let mut n_beside = 0;
            for f in 0..4 {
                let Some(fi) = ops.face_nodes[f].iter().position(|&node| node == i) else {
                    continue;
                };
                match boundaries.exterior(mesh, ElementIndex::new(k), f) {
                    FaceExterior::Element(nb) => {
                        beside[n_beside] = nb.element * nn + ops.face_nodes[nb.face][nfn - 1 - fi];
                        n_beside += 1;
                    }
                    FaceExterior::Open(_) => return,
                    FaceExterior::Wall => {}
                }
            }
            let lone = |s: &&f64| eta[i] + **s * depth < others;
            let n_lone = sigma.sigma_rho().iter().take_while(lone).count();
            if n_lone == 0 {
                return;
            }
            thickness_rates(k, i, rates);
            for l in 0..n_lone {
                for (rhs_k, tracer) in rhs_k.iter_mut().zip(tracers) {
                    let own = &tracer[k * nn * nl..(k + 1) * nn * nl];
                    let value = |j: usize| own[j * nl + l];
                    let mass = |j: usize| water(j).map_or(0.0, |_| geom.node_mass(k, j));
                    let mut range = (f64::INFINITY, f64::NEG_INFINITY);
                    let mut see = |c: f64| range = (range.0.min(c), range.1.max(c));
                    if l > 0 {
                        see(own[i * nl + l - 1]);
                    }
                    if l + 1 < nl {
                        see(own[i * nl + l + 1]);
                    }
                    for &at in &beside[..n_beside] {
                        see(tracer[at * nl + l]);
                    }
                    let rate = rhs_k[i * nl + l];
                    let exchange = lone_exchange(i, nn, value, mass, range, rate, rates[l]);
                    if let Some((growth, exchange)) = exchange {
                        rhs_k[i * nl + l] -= growth;
                        for j in (0..nn).filter(|&j| j != i && water(j).is_some()) {
                            rhs_k[j * nl + l] += exchange * (value(j) - value(i)).abs();
                        }
                    }
                }
            }
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vertical::UniformStretching;

    /// The lowest bed alone has a height of its own; a shared lowest bed or
    /// a single wet node has none.
    #[test]
    fn the_lowest_bed_stands_alone_up_to_the_second_lowest() {
        let pick = |beds: &[Option<f64>]| lone_node(beds.len(), |j| beds[j]);
        assert_eq!(
            pick(&[Some(-50.0), Some(-68.0), Some(-64.0), Some(-55.0)]),
            Some((1, -64.0))
        );
        // The lowest first, and a thin column left out
        assert_eq!(
            pick(&[Some(-68.0), None, Some(-55.0), Some(-60.0)]),
            Some((0, -60.0))
        );
        assert_eq!(pick(&[Some(-68.0), Some(-50.0), Some(-68.0)]), None);
        assert_eq!(pick(&[None, Some(-50.0), None]), None);
        assert_eq!(pick(&[]), None);
    }

    /// Only a tendency that drives an extremum further is growth, and the
    /// share of it that is the cell's own thickening is not.
    #[test]
    fn growth_is_what_drives_an_extremum_out_of_its_range() {
        let range = (8.0, 10.0);
        // Below or at the least: cooling is growth, warming is not
        assert_eq!(growth_of_extremum(7.5, -1.0, 0.0, range), -1.0);
        assert_eq!(growth_of_extremum(8.0, -1.0, 0.0, range), -1.0);
        assert_eq!(growth_of_extremum(7.5, 1.0, 0.0, range), 0.0);
        // Above or at the largest: the other way round
        assert_eq!(growth_of_extremum(10.0, 1.0, 0.0, range), 1.0);
        assert_eq!(growth_of_extremum(10.5, -1.0, 0.0, range), 0.0);
        // Within the range: free
        assert_eq!(growth_of_extremum(9.0, -1.0, 0.0, range), 0.0);
        // A layer that thickens at its own value does not change it
        assert_eq!(growth_of_extremum(7.5, 7.5 * 0.25, 0.25, range), 0.0);
        assert_eq!(growth_of_extremum(7.5, 7.5 * 0.25 - 1.0, 0.25, range), -1.0);
    }

    /// Two elements beside each other in `x` (P2, five layers): the first
    /// with its deepest node at its centre, the second with its deepest at
    /// the middle of the face between them.
    struct Pits {
        mesh: Mesh2D,
        ops: DGOperators2D,
        geom: GeometricFactors2D,
        sigma: SigmaGrid,
        bathymetry: Bathymetry2D,
        state: Solution3D,
    }

    impl Pits {
        const NL: usize = 5;

        fn new() -> Self {
            let mut mesh = Mesh2D::uniform_rectangle(0.0, 2.0, 0.0, 1.0, 2, 1);
            // General quadrilaterals: node masses of their own
            mesh.vertices[1][0] += 0.2;
            mesh.vertices[4][1] -= 0.1;
            let ops = DGOperators2D::new(2);
            let geom = GeometricFactors2D::compute(&mesh, &ops);
            let sigma = SigmaGrid::new(Self::NL, UniformStretching);
            let nn = ops.n_nodes;
            let mut bathymetry = Bathymetry2D::constant(2, nn, -50.0);
            bathymetry.data[Self::CENTRE] = -80.0;
            let mut state = Solution3D::new(2, nn, Self::NL);
            for (n, (t, s)) in state.temp.iter_mut().zip(&mut state.salt).enumerate() {
                // Bounded and without order
                *t = 9.0 + (1.7 * n as f64).sin();
                *s = 34.0 + (2.3 * n as f64).cos();
            }
            let beside = nn + ops.face_nodes[3][1];
            bathymetry.data[beside] = -80.0;
            Self {
                mesh,
                ops,
                geom,
                sigma,
                bathymetry,
                state,
            }
        }

        /// The first element's centre node (P2: nine nodes).
        const CENTRE: usize = 4;

        fn hold(&self, rhs: [&mut [f64]; 2], thickness_rate: f64) {
            hold_lone_extrema(
                rhs,
                &self.state,
                |_, _, out| out.fill(thickness_rate),
                &self.mesh,
                &self.ops,
                &self.geom,
                &self.sigma,
                &self.bathymetry,
                &Boundaries3D::default(),
                1.0,
                2.into(),
            );
        }
    }

    /// At a lone cell that is the coldest of its stencil the tendency loses
    /// its cooling and the element's other nodes on the layer take it, each
    /// towards the cell's value: the layer keeps its inventory, and nothing
    /// else changes. The cells of the pit that stand beside other water are
    /// free, as is one with colder water beyond the face.
    #[test]
    fn a_lone_extremum_stops_growing_and_the_layer_keeps_its_inventory() {
        let mut pits = Pits::new();
        let (nn, nl) = (pits.ops.n_nodes, Pits::NL);
        // The centre's cells at −72 and −56 m are below the bed of the rest
        // (−50 m), those from −40 m up are not
        let lone = 2;
        for l in 0..nl {
            pits.state.temp[Pits::CENTRE * nl + l] = 7.0;
            pits.state.salt[Pits::CENTRE * nl + l] = 36.0;
        }
        let rates = |n: usize| (0.9 * n as f64).sin();
        let before = [
            (0..2 * nn * nl).map(rates).collect::<Vec<_>>(),
            (0..2 * nn * nl).map(|n| -rates(n)).collect::<Vec<_>>(),
        ];
        let mut before = before;
        for l in 0..nl {
            before[0][Pits::CENTRE * nl + l] = -2.0;
            before[1][Pits::CENTRE * nl + l] = 3.0;
        }
        let mut after = before.clone();
        let [t, s] = &mut after;
        pits.hold([t, s], 0.0);
        let tracers = [&pits.state.temp, &pits.state.salt];
        for ((after, before), tracer) in after.iter().zip(&before).zip(tracers) {
            for l in 0..nl {
                let inventory = |rhs: &[f64]| -> f64 {
                    (0..nn)
                        .map(|i| pits.geom.node_mass(0, i) * rhs[i * nl + l])
                        .sum()
                };
                assert!((inventory(after) - inventory(before)).abs() < 1e-14);
                let centre = tracer[Pits::CENTRE * nl + l];
                for i in 0..nn {
                    let n = i * nl + l;
                    let change = after[n] - before[n];
                    if l >= lone {
                        assert_eq!(change, 0.0, "node {i}, level {l} stands beside others");
                    } else if i == Pits::CENTRE {
                        assert_eq!(after[n], 0.0, "level {l} still grows");
                    } else {
                        // Towards the centre's value, by its difference
                        assert!(change * (centre - tracer[n]) > 0.0);
                    }
                }
            }
        }

        // The second element's pit is on the face: with colder water at the
        // same point of the first element it is no extremum
        let pit = nn + pits.ops.face_nodes[3][1];
        let mirror = pits.ops.face_nodes[1][1];
        let mut rhs = [vec![0.0; 2 * nn * nl], vec![0.0; 2 * nn * nl]];
        pits.state.temp[pit * nl] = 6.0;
        rhs[0][pit * nl] = -1.0;
        let [t, s] = &mut rhs;
        pits.hold([t, s], 0.0);
        assert_eq!(rhs[0][pit * nl], 0.0);
        rhs[0].fill(0.0);
        rhs[0][pit * nl] = -1.0;
        pits.state.temp[mirror * nl] = 5.0;
        let [t, s] = &mut rhs;
        pits.hold([t, s], 0.0);
        assert_eq!(rhs[0][pit * nl], -1.0);
    }

    /// A uniform tracer in layers that thicken, and one with a tendency
    /// that brings a lone cell back into its range, are left to the bit.
    #[test]
    fn a_uniform_tracer_and_a_returning_extremum_are_left_alone() {
        let mut pits = Pits::new();
        let n = pits.state.temp.len();
        pits.state.temp.fill(8.0);
        pits.state.salt.fill(35.0);
        let (mut t, mut s) = (vec![8.0 * 0.25; n], vec![35.0 * 0.25; n]);
        let before = (t.clone(), s.clone());
        pits.hold([&mut t, &mut s], 0.25);
        assert_eq!((t, s), before);

        for l in 0..Pits::NL {
            pits.state.temp[Pits::CENTRE * Pits::NL + l] = 7.0;
        }
        let (mut t, mut s) = (vec![0.5; n], vec![0.0; n]);
        let before = (t.clone(), s.clone());
        pits.hold([&mut t, &mut s], 0.0);
        assert_eq!((t, s), before);
    }
}
