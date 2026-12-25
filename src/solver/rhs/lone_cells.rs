//! The advection of tracers at an element's lowest cells, held to the local
//! maximum principle.
//!
//! On a steep bed the lowest σ-cells of an element's deep nodes lie below the
//! beds of its other nodes: little or no other water of the element stands at
//! their height. The horizontal tracer limiter compares a node with the
//! element's own columns at its height
//! ([`crate::solver::TracerLimiter3DConfig::with_columns_at_heights`]), and
//! there those are the node itself, and at most a few beside it. Whatever the
//! advection makes of it is within its bounds, so an undershoot stays, and
//! the next stage starts from it. (On the Frøya coastline a node 68 m deep in
//! water of 8.2 °C and up fell to 6.4 °C within two and a half hours, and two
//! nodes side by side at the foot of a cliff fell 0.8 °C below the coldest
//! water there was.)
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
//! where it is the largest. Over a stage's forward-Euler step `Δt` it does
//! not take `C_i` beyond the stencil's range either,
//!
//! ```text
//!     (min_S C − C_i) H_z,i ≤ Δt R_i ≤ (max_S C − C_i) H_z,i,
//! ```
//!
//! which an SSP scheme's stages, being means of such steps, inherit. (With
//! the signs alone two nodes at one point, in elements side by side, take
//! turns: each may fall a step's worth below the other.)
//! [`hold_lone_extrema`] sees to it at the *lone* cells alone: those below
//! the beds of at least half the element's other nodes ([`stands_alone`]).
//! The stencil `S` is the element's nodes on the layer, the cells above and
//! below, and the nodes at the same point of the elements beside it; a node
//! beyond their range already may stay where it is. The excess `E_i` of `R_i`
//! over its bound is taken out by an exchange with the element's other nodes
//! on the layer, in proportion to their distance from the value `B` that
//! bounds the node (the range's end, or `C_i` where it lies beyond):
//!
//! ```text
//!     M_j ∂(H_z C)_j/∂t += M_i E_i · M_j |C_j − B| / Σ_m M_m |C_m − B|.
//! ```
//!
//! It moves the other nodes towards the bound, and one that is there already
//! not at all, so it makes no new extremum of theirs; it conserves the
//! layer's inventory; it is nothing for a uniform tracer and in water at
//! rest, where `R_i = 0`. A cold pool that lies in the hole stays: only its
//! growth from within is stopped. On a bed the mesh resolves (one that rises
//! by less than half a layer across an element) no cell stands alone, so the
//! scheme's order for a smooth solution is what it was.

use crate::mesh::{Bathymetry2D, Mesh2D};
use crate::operators::{DGOperators2D, GeometricFactors2D};
use crate::solver::core::blocks::{Blocks, Pooled, for_each_block};
use crate::solver::rhs::{Boundaries3D, FaceExterior};
use crate::solver::state::Solution3D;
use crate::types::ElementIndex;
use crate::vertical::SigmaGrid;

/// Whether a cell of node `i` centred at the height `z` stands alone: below
/// the beds of at least half the element's other nodes. `bed(j)` is `None`
/// for a node left out (a thin column); with no other node there is nothing
/// to stand beside, or to exchange with, and the answer is no.
#[inline]
pub fn stands_alone(i: usize, n_nodes: usize, z: f64, bed: impl Fn(usize) -> Option<f64>) -> bool {
    let (mut others, mut above) = (0, 0);
    for j in 0..n_nodes {
        if j != i
            && let Some(b) = bed(j)
        {
            others += 1;
            if b > z {
                above += 1;
            }
        }
    }
    others > 0 && 2 * above >= others
}

/// A cell's rates, for [`lone_exchange`].
#[derive(Clone, Copy, Debug)]
pub struct CellRates {
    /// The tendency `∂(H_z C)/∂t` of its inventory.
    pub inventory: f64,
    /// `∂H_z/∂t`, as the inventory's tendency has it.
    pub thickness: f64,
    /// Its thickness `H_z`.
    pub height: f64,
    /// The longest forward-Euler step of the stages (s).
    pub euler_dt: f64,
}

/// The part of the inventory tendency of a cell with the concentration
/// `value` that would take it beyond the range `(low, high)` of its stencil
/// in a forward-Euler step, or further beyond it (the module docs' `E_i`).
#[inline]
pub fn growth_of_extremum(value: f64, rates: CellRates, (low, high): (f64, f64)) -> f64 {
    let CellRates {
        inventory,
        thickness,
        height,
        euler_dt,
    } = rates;
    // The change of the inventory about that of the thickness at `value`,
    // and the most that leaves the new concentration in the range
    let change = euler_dt * (inventory - value * thickness);
    let new_height = height + euler_dt * thickness;
    let least = (low.min(value) - value) * new_height;
    let most = (high.max(value) - value) * new_height;
    if change < least {
        (change - least) / euler_dt
    } else if change > most {
        (change - most) / euler_dt
    } else {
        0.0
    }
}

/// What takes the growth of an extremum out of a node's cell in a layer of an
/// element: the node's inventory tendency changes by `−growth`, that of every
/// other node of the layer by its [`Self::share`].
#[derive(Clone, Copy, Debug)]
pub struct LoneExchange {
    /// The growth, the module docs' `E_i`.
    pub growth: f64,
    /// The value that bounds the node.
    bound: f64,
    /// The growth per node mass and distance from the bound.
    rate: f64,
}

impl LoneExchange {
    /// The change of the inventory tendency of another node of the layer,
    /// whose value is `value`.
    #[inline]
    pub fn share(&self, value: f64) -> f64 {
        self.rate * (value - self.bound).abs()
    }
}

/// The exchange that takes the growth of an extremum out of node `i`'s cell
/// (see the module docs), or `None` where nothing grows, or no other node
/// has anything to give.
///
/// `value(j)` is the layer's `C_j`, `mass(j)` the node's mass, 0 for a node
/// that takes no part (a thin column); `(low, high)` the range of the rest of
/// the stencil, the cells outside this layer or element; `rates` the cell's.
#[inline]
pub fn lone_exchange(
    i: usize,
    n_nodes: usize,
    value: impl Fn(usize) -> f64,
    mass: impl Fn(usize) -> f64,
    (mut low, mut high): (f64, f64),
    rates: CellRates,
) -> Option<LoneExchange> {
    let own = value(i);
    for j in 0..n_nodes {
        if j != i {
            low = low.min(value(j));
            high = high.max(value(j));
        }
    }
    let growth = growth_of_extremum(own, rates, (low, high));
    if growth == 0.0 {
        return None;
    }
    let bound = if growth < 0.0 {
        low.min(own)
    } else {
        high.max(own)
    };
    let mut total = 0.0;
    for j in 0..n_nodes {
        if j != i {
            total += mass(j) * (value(j) - bound).abs();
        }
    }
    (total > 0.0).then(|| LoneExchange {
        growth,
        bound,
        rate: mass(i) * growth / total,
    })
}

/// Take the growth of extrema out of the inventory tendencies `rhs` of
/// `state`'s T and S at the lone cells of `elements` (see the module docs).
///
/// `thickness_rates(k, i, out)` writes the layers' `∂H_z/∂t` at node `i` of
/// element `k` as `rhs` has it: the tendency, over `C`, of a uniform tracer.
/// `euler_dt[k]` is element k's longest forward-Euler step in the stages.
/// Columns shallower than `thin_depth` give nothing. A node on an open face
/// is left alone: what lies beyond is not in the stencil.
#[allow(clippy::too_many_arguments)]
pub fn hold_lone_extrema(
    rhs: [&mut [f64]; 2],
    state: &Solution3D,
    thickness_rates: impl Fn(usize, usize, &mut [f64]) + Sync,
    euler_dt: &[f64],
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
            for i in (0..nn).filter(|&i| water(i).is_some()) {
                let depth = eta[i] - bed[i];
                let lone = |s: &&f64| stands_alone(i, nn, eta[i] + **s * depth, water);
                let n_lone = sigma.sigma_rho().iter().take_while(lone).count();
                if n_lone == 0 {
                    continue;
                }
                // The same point in the elements beside this one
                let mut beside = [usize::MAX; 2];
                let mut n_beside = 0;
                let mut open = false;
                for f in 0..4 {
                    let Some(fi) = ops.face_nodes[f].iter().position(|&node| node == i) else {
                        continue;
                    };
                    match boundaries.exterior(mesh, ElementIndex::new(k), f) {
                        FaceExterior::Element(nb) => {
                            beside[n_beside] =
                                nb.element * nn + ops.face_nodes[nb.face][nfn - 1 - fi];
                            n_beside += 1;
                        }
                        FaceExterior::Open(_) => open = true,
                        FaceExterior::Wall => {}
                    }
                }
                if open {
                    continue;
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
                        let rates = CellRates {
                            inventory: rhs_k[i * nl + l],
                            thickness: rates[l],
                            height: sigma.d_sigma()[l] * depth,
                            euler_dt: euler_dt[k],
                        };
                        let exchange = lone_exchange(i, nn, value, mass, range, rates);
                        if let Some(exchange) = exchange {
                            rhs_k[i * nl + l] -= exchange.growth;
                            for j in (0..nn).filter(|&j| j != i && water(j).is_some()) {
                                rhs_k[j * nl + l] += exchange.share(value(j));
                            }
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

    /// A cell stands alone below the beds of half the other nodes or more,
    /// a thin column's not counted.
    #[test]
    fn a_cell_stands_alone_below_the_beds_of_half_the_others() {
        let beds = [Some(-90.0), Some(-60.0), Some(-60.0), Some(-80.0), None];
        let alone = |i: usize, z: f64| stands_alone(i, beds.len(), z, |j| beds[j]);
        // Below every other bed, below two of three, below none
        assert!(alone(0, -85.0));
        assert!(alone(0, -70.0));
        assert!(!alone(0, -55.0));
        // The second deepest, beside the deepest: two of three
        assert!(alone(3, -75.0));
        // One of three stands on ground above its cell
        let beds = [Some(-90.0), Some(-60.0), Some(-80.0), Some(-80.0)];
        assert!(!stands_alone(0, 4, -70.0, |j| beds[j]));
        // Nothing to stand beside
        assert!(!stands_alone(0, 2, -70.0, |j| [Some(-90.0), None][j]));
    }

    /// Only what takes the cell beyond its stencil's range, or further
    /// beyond it, is growth, and the share of the tendency that is the
    /// cell's own thickening is not.
    #[test]
    fn growth_is_what_drives_an_extremum_out_of_its_range() {
        let range = (8.0, 10.0);
        let growth = |value: f64, inventory: f64, thickness: f64| {
            let rates = CellRates {
                inventory,
                thickness,
                height: 2.0,
                euler_dt: 0.5,
            };
            growth_of_extremum(value, rates, range)
        };
        // Below or at the least: cooling is growth, warming is not
        assert_eq!(growth(7.5, -1.0, 0.0), -1.0);
        assert_eq!(growth(8.0, -1.0, 0.0), -1.0);
        assert_eq!(growth(7.5, 1.0, 0.0), 0.0);
        // Above or at the largest: the other way round
        assert_eq!(growth(10.0, 1.0, 0.0), 1.0);
        assert_eq!(growth(10.5, -1.0, 0.0), 0.0);
        // Within the range: free up to its ends, at a rate of 4 per degree
        assert_eq!(growth(8.25, -1.0, 0.0), 0.0);
        assert_eq!(growth(8.25, -1.5, 0.0), -0.5);
        assert_eq!(growth(9.75, 3.0, 0.0), 2.0);
        // A layer that thickens at its own value does not change it, and a
        // thicker one takes more to leave the range
        assert_eq!(growth(7.5, 7.5 * 0.25, 0.25), 0.0);
        assert_eq!(growth(7.5, 7.5 * 0.25 - 1.0, 0.25), -1.0);
        assert_eq!(growth(8.25, 8.25 * 0.25 - 1.5, 0.25), -1.5 + 0.25 * 4.25);
        // No step: nothing to bound
        let still = CellRates {
            inventory: -1.0,
            thickness: 0.0,
            height: 2.0,
            euler_dt: 0.0,
        };
        assert_eq!(growth_of_extremum(7.5, still, range), 0.0);
    }

    /// A node that would fall from within its range to below it is stopped at
    /// the least value there, which gives nothing: the warmer nodes give, in
    /// proportion to their distance from it, and what is taken is given.
    #[test]
    fn the_exchange_takes_nothing_from_a_node_at_the_bound() {
        let values = [8.5, 8.0, 9.0, 10.0];
        let mass = [1.0, 4.0, 1.0, 2.0];
        let rates = CellRates {
            inventory: -3.0,
            thickness: 0.0,
            height: 2.0,
            euler_dt: 0.5,
        };
        let range = (8.25, 8.75);
        let exchange = lone_exchange(0, 4, |j| values[j], |j| mass[j], range, rates).unwrap();
        // -3 for half a second on 2 m from 8.5 is 7.75: 8.0 leaves -2
        assert_eq!(exchange.growth, -1.0);
        assert_eq!(exchange.share(8.0), 0.0);
        assert_eq!(exchange.share(10.0), 2.0 * exchange.share(9.0));
        let given: f64 = (1..4).map(|j| mass[j] * exchange.share(values[j])).sum();
        assert!((given - mass[0] * exchange.growth).abs() < 1e-15);
        // All the others at the bound: nobody has anything to give
        let flat = |j: usize| if j == 0 { 8.0 } else { 7.9 };
        assert!(lone_exchange(0, 4, flat, |j| mass[j], (7.9, 7.9), rates).is_none());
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
                &[10.0; 2],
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
