//! What a change of the bed does to a tide, and the bed within a bound on
//! its slopes on which the tide changes least.
//!
//! # The error of a changed bed
//!
//! Over a patch short beside its wavelength a tide's transport is
//! `U = −h ∇φ` with `∇·U = s` (`super::conveyance`): φ is given where the sea
//! is open, nothing passes the coast, and `s` is the water the falling
//! surface gives up. Over another depth h' the same tide is `U' = −h' ∇φ'`,
//! with the same `s` and the same φ at the open sea. Then, exactly,
//!
//! ```text
//! ∫ |U' − U|²/h' + h' |∇φ' − ∇φ|² = ∫ h |∇φ|² (h'/h + h/h' − 2):
//! ```
//!
//! the error of the transports and of the surface's slopes on the changed bed
//! (left) is known from the flow over the *first* bed alone (right), node by
//! node, however large the change. For `U + h' ∇φ = (h' − h) ∇φ` is also
//! `(U − U') + h' ∇(φ − φ')`, whose two parts are orthogonal: `U − U'` has no
//! divergence and passes no coast, and `φ − φ'` is zero at the open sea.
//!
//! This is the hypercircle of Prager & Synge (1947), who bounded the error of
//! approximate stresses with it, and the measure of Ladevèze & Leguillon's
//! (1983) error estimates for finite elements. Between two conductivities it
//! is the misfit of Kohn & Vogelius (1987) in impedance tomography.
//!
//! It holds to round-off on the mesh for the continuous Galerkin flows of
//! [`tide_flows`], whose integrals are the elements' GLL quadrature. It speaks
//! of a tide without rotation, friction and inertia; the runs that judge the
//! beds it leads to have all three (`docs/conveyance.md`).
//!
//! # The least change
//!
//! A bound on the bed's slopes (`Bathymetry2D::smooth_element_slopes`) holds
//! the nodes of a set (an element) within a depth ratio R of each other, or
//! else no deeper than a free depth F. [`least_change`] looks for the bed
//! within it that makes the right-hand side least,
//!
//! ```text
//! min Σ_i c_i (h'_i/h_i + h_i/h'_i − 2),   c_i = Σ w J h |∇φ|² at node i,
//! max_e h' ≤ max(F, R min_e h')   for every element e.
//! ```
//!
//! In `x = ln h'` the cost is `4 c sinh²(½ (x − ln h))`, strictly convex, and
//! the ratio is linear, `max_e x − min_e x ≤ ln R`: a geometric programme
//! (Boyd et al. 2007) with one best bed. The free depth is not convex: an
//! element has the choice of two bounds. The convex–concave procedure (Yuille
//! & Rangarajan 2003) settles it in rounds, the ratio for every element
//! first, then only for those whose shallowest node was left deeper than F/R;
//! the others need to be no deeper than F. Every round starts from a bed
//! within its bounds, so none ends on a worse one.
//!
//! A round is solved by the alternating direction method of multipliers
//! (Boyd et al. 2011), an element at a time, until the bed is within the
//! bound and its cost within 1 % of the least there is, which the multipliers
//! bound from below (the dual function). Then every node moves back towards
//! its own depth as far as its elements allow. On a real bed that ends 0.03 %
//! above the cost of an interior-point method (`docs/conveyance.md`). It takes
//! additions, multiplications and the crate's own `exp` and `ln` in a fixed
//! order: the same bits on every CPU, which a restart asks of its bed,
//! whatever order the mesh has its elements in.
//!
//! Which tide? Three flows, each counted by the shares of its own power: one
//! down a slope of the open sea along x, one along y, and the filling of the
//! basin. A tide over a mesh much shorter than its wave is close to a sum of
//! the three.
//!
//! # References
//!
//! - Prager & Synge (1947), Quart. Appl. Math. 5, 241–269,
//!   doi:10.1090/qam/25902.
//! - Ladevèze & Leguillon (1983), SIAM J. Numer. Anal. 20, 485–509,
//!   doi:10.1137/0720033.
//! - Kohn & Vogelius (1987), Commun. Pure Appl. Math. 40, 745–777,
//!   doi:10.1002/cpa.3160400605.
//! - Yuille & Rangarajan (2003), Neural Comput. 15, 915–936,
//!   doi:10.1162/08997660360581958.
//! - Boyd, Kim, Vandenberghe & Hassibi (2007), Optim. Eng. 8, 67–127,
//!   doi:10.1007/s11081-007-9001-7.
//! - Boyd, Parikh, Chu, Peleato & Eckstein (2011), Found. Trends Mach. Learn.
//!   3, 1–122, doi:10.1561/2200000016.

use super::bathymetry_2d::NodeGraph;
use super::boundary_tags::BoundaryTag;
use super::conveyance::LOG_DEPTH_FLOOR;
use crate::math::{exp, ln};
use crate::mesh::Mesh2D;
use crate::operators::{DGOperators2D, GeometricFactors2D};

/// The depth the flows take: land and the shallowest water are a film.
fn film(depth: f64) -> f64 {
    depth.max(LOG_DEPTH_FLOOR)
}

/// The stiffness matrix of −∇·(h ∇φ) on the mesh's global nodes, by element,
/// with φ held at the open sea.
struct Stiffness {
    n_nodes: usize,
    /// The elements' global nodes, `[element × node]`
    nodes: Vec<usize>,
    /// `[element × node × node]`
    matrix: Vec<f64>,
    diagonal: Vec<f64>,
    held: Vec<bool>,
}

impl Stiffness {
    /// The residual, relative in the preconditioner's norm, at which
    /// [`Self::solve`] stops
    const TOLERANCE: f64 = 1e-8;

    fn apply(&self, x: &[f64], y: &mut [f64], element: &mut [f64]) {
        let n = self.n_nodes;
        y.fill(0.0);
        let matrices = self.matrix.chunks_exact(n * n);
        for (nodes, matrix) in self.nodes.chunks_exact(n).zip(matrices) {
            // By columns, which are the symmetric matrix's rows: a loop over
            // the element's nodes that vectorises
            element.fill(0.0);
            for (&j, column) in nodes.iter().zip(matrix.chunks_exact(n)) {
                let x = x[j];
                for (e, a) in element.iter_mut().zip(column) {
                    *e += a * x;
                }
            }
            for (&i, e) in nodes.iter().zip(&*element) {
                y[i] += e;
            }
        }
        for (y, &held) in y.iter_mut().zip(&self.held) {
            if held {
                *y = 0.0;
            }
        }
    }

    /// The potential of the sources `residual`, by conjugate gradients with
    /// the diagonal as the preconditioner.
    fn solve(&self, mut residual: Vec<f64>) -> Vec<f64> {
        let n = residual.len();
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        for (r, &held) in residual.iter_mut().zip(&self.held) {
            if held {
                *r = 0.0;
            }
        }
        let (mut x, mut direction) = (vec![0.0; n], vec![0.0; n]);
        let (mut z, mut image) = (vec![0.0; n], vec![0.0; n]);
        let mut element = vec![0.0; self.n_nodes];
        let (mut first, mut last) = (0.0, 0.0);
        for iteration in 0..10 * n {
            for ((z, r), d) in z.iter_mut().zip(&residual).zip(&self.diagonal) {
                *z = r / d;
            }
            let size = dot(&residual, &z);
            if iteration == 0 {
                first = size;
            }
            if size <= Self::TOLERANCE * Self::TOLERANCE * first {
                break;
            }
            let turn = if iteration == 0 { 0.0 } else { size / last };
            for (d, z) in direction.iter_mut().zip(&z) {
                *d = z + turn * *d;
            }
            self.apply(&direction, &mut image, &mut element);
            let step = size / dot(&direction, &image);
            for i in 0..n {
                x[i] += step * direction[i];
                residual[i] -= step * image[i];
            }
            last = size;
        }
        x
    }
}

/// The flows a tide is made of over the still-water `depth` of the graph's
/// global nodes: the slope ∇φ of each at every node `k·n_nodes + i`.
///
/// One runs down a unit slope of the open sea along x, one along y (φ = x and
/// φ = y at the open sea), and one fills the basin (φ = 0 there, a unit source
/// over the water). They are continuous Galerkin solutions of
/// `∇·(h ∇φ) = −s` on the elements' own nodes and quadrature, with land as a
/// film [`LOG_DEPTH_FLOOR`] deep. A mesh without an open face has the two
/// slopes only, about the periodic mean in a periodic one; a closed basin
/// holds against those, and has none.
pub(super) fn tide_flows(
    mesh: &Mesh2D,
    ops: &DGOperators2D,
    geom: &GeometricFactors2D,
    graph: &NodeGraph,
    depth: &[f64],
) -> Vec<Vec<[f64; 2]>> {
    let n = ops.n_nodes;
    let n_global = graph.area.len();
    let mut held = vec![false; n_global];
    for edge in &mesh.edges {
        if let Some(BoundaryTag::Open | BoundaryTag::TidalForcing | BoundaryTag::Dirichlet) =
            edge.boundary_tag
        {
            for &i in &ops.face_nodes[edge.left.face] {
                held[graph.global[edge.left.element * n + i]] = true;
            }
        }
    }
    let open = held.contains(&true);
    if !open {
        // The potential's constant
        held[0] = true;
    }

    // ∇ℓ_j at the nodes q of element k, `[q × j]`, and w J h there
    let gradients = |k: usize, gradient: &mut [[f64; 2]]| {
        for q in 0..n {
            let at = k * n + q;
            for j in 0..n {
                let (dr, ds) = (ops.dr[(q, j)], ops.ds[(q, j)]);
                gradient[q * n + j] = [
                    geom.rx[at] * dr + geom.sx[at] * ds,
                    geom.ry[at] * dr + geom.sy[at] * ds,
                ];
            }
        }
    };
    let weight = |node: usize| geom.mass[node] * film(depth[graph.global[node]]);
    let order = graph.elements_by_place(n);
    let mut gradient = vec![[0.0; 2]; n * n];
    let mut stiffness = Stiffness {
        n_nodes: n,
        nodes: Vec::with_capacity(order.len() * n),
        matrix: Vec::with_capacity(order.len() * n * n),
        diagonal: vec![0.0; n_global],
        held,
    };
    // Sources of the two slopes, −∫ h ∂_d ψ, and of the filling
    let mut sources = vec![vec![0.0; n_global]; 2];
    for &k in &order {
        gradients(k, &mut gradient);
        let nodes = &graph.global[k * n..][..n];
        stiffness.nodes.extend_from_slice(nodes);
        for (i, &g) in nodes.iter().enumerate() {
            for j in 0..n {
                let entry: f64 = (0..n)
                    .map(|q| {
                        let (a, b) = (gradient[q * n + i], gradient[q * n + j]);
                        weight(k * n + q) * (a[0] * b[0] + a[1] * b[1])
                    })
                    .sum();
                stiffness.matrix.push(entry);
                if i == j {
                    stiffness.diagonal[g] += entry;
                }
            }
            for (d, source) in sources.iter_mut().enumerate() {
                source[g] -= (0..n)
                    .map(|q| weight(k * n + q) * gradient[q * n + i][d])
                    .sum::<f64>();
            }
        }
    }
    if open {
        let water = graph.area.iter().zip(depth);
        sources.push(
            water
                .map(|(&a, &h)| if h > 0.0 { a } else { 0.0 })
                .collect(),
        );
    }

    // The power a unit slope would have with nothing in its way
    let free: f64 = graph.sums(weight).iter().sum();
    sources
        .into_iter()
        .enumerate()
        .filter_map(|(flow, source)| {
            let potential = stiffness.solve(source);
            let mut slopes = vec![[0.0; 2]; geom.mass.len()];
            for &k in &order {
                gradients(k, &mut gradient);
                let nodes = &graph.global[k * n..][..n];
                for (q, slope) in slopes[k * n..][..n].iter_mut().enumerate() {
                    if flow < 2 {
                        slope[flow] = 1.0;
                    }
                    for (g, &j) in gradient[q * n..][..n].iter().zip(nodes) {
                        slope[0] += g[0] * potential[j];
                        slope[1] += g[1] * potential[j];
                    }
                }
            }
            let power: f64 = graph
                .sums(|node| {
                    let [x, y] = slopes[node];
                    weight(node) * (x * x + y * y)
                })
                .iter()
                .sum();
            (power > 1e-9 * free || (flow == 2 && power > 0.0)).then_some(slopes)
        })
        .collect()
}

/// Every global node's share of a tide's power over the still-water `depth`:
/// `Σ w J h |∇φ|²` over its coincident nodes as a share of the whole mesh's,
/// the mean of the [`tide_flows`]. The share of the volume where there is no
/// flow (a closed basin).
pub(super) fn tide_power(
    mesh: &Mesh2D,
    ops: &DGOperators2D,
    geom: &GeometricFactors2D,
    graph: &NodeGraph,
    depth: &[f64],
) -> Vec<f64> {
    let share = |term: &dyn Fn(usize) -> f64| {
        let mut power =
            graph.sums(|node| geom.mass[node] * film(depth[graph.global[node]]) * term(node));
        let whole: f64 = power.iter().sum();
        power.iter_mut().for_each(|p| *p /= whole);
        power
    };
    let flows = tide_flows(mesh, ops, geom, graph, depth);
    if flows.is_empty() {
        return share(&|_| 1.0);
    }
    let mut power = vec![0.0; depth.len()];
    for slopes in &flows {
        let of_flow = share(&|node| {
            let [x, y] = slopes[node];
            x * x + y * y
        });
        for (p, s) in power.iter_mut().zip(of_flow) {
            *p += s / flows.len() as f64;
        }
    }
    power
}

/// The error a tide makes when the depths `old`, over which its power is
/// `power` ([`tide_power`]), become `new`: the root mean square of the error
/// of its transports and slopes in the norm of its energy (the module docs'
/// left-hand side over `∫ h |∇φ|²`).
pub(super) fn tide_error(power: &[f64], old: &[f64], new: &[f64]) -> f64 {
    power
        .iter()
        .zip(old.iter().zip(new))
        .map(|(c, (&old, &new))| {
            let (old, new) = (film(old), film(new));
            c * (new - old) * (new - old) / (new * old)
        })
        .sum::<f64>()
        .sqrt()
}

/// Sets of nodes whose depths a slope bound ties to each other.
#[derive(Default)]
pub(super) struct NodeSets {
    nodes: Vec<usize>,
    /// One past the last of each set's `nodes`
    ends: Vec<usize>,
}

impl NodeSets {
    /// Add a set; one of fewer than two nodes is nothing to a bound.
    pub(super) fn push(&mut self, set: impl Iterator<Item = usize>) {
        let first = self.nodes.len();
        self.nodes.extend(set);
        self.nodes[first..].sort_unstable();
        // (a node twice in an element: a mesh one element wide and periodic)
        let mut last = first;
        for at in first..self.nodes.len() {
            if at == first || self.nodes[at] != self.nodes[last - 1] {
                self.nodes[last] = self.nodes[at];
                last += 1;
            }
        }
        self.nodes
            .truncate(if last - first < 2 { first } else { last });
        if last - first >= 2 {
            self.ends.push(last);
        }
    }

    fn range(&self, set: usize) -> std::ops::Range<usize> {
        let first = if set == 0 { 0 } else { self.ends[set - 1] };
        first..self.ends[set]
    }

    fn of(&self, set: usize) -> &[usize] {
        &self.nodes[self.range(set)]
    }
}

/// Move `values` to the nearest ones, by `weights`, that lie within `width`
/// of each other: all of them clipped to `[m, m + width]`, with m the root of
/// `Σ_{v<m} w (m − v) = Σ_{v>m+width} w (v − m − width)`.
fn clip_to_width(values: &mut [f64], weights: &[f64], width: f64) {
    let (lo, hi) = values
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| {
            (lo.min(v), hi.max(v))
        });
    if hi - lo <= width {
        return;
    }
    let (mut least, mut most) = (lo, hi - width);
    let mut m = 0.5 * (least + most);
    for _ in 0..100 {
        let (mut pull, mut slope) = (0.0, 0.0);
        for (&v, &w) in values.iter().zip(weights) {
            if v < m {
                pull += w * (m - v);
                slope += w;
            } else if v > m + width {
                pull -= w * (v - m - width);
                slope += w;
            }
        }
        if pull > 0.0 {
            most = m;
        } else {
            least = m;
        }
        let next = m - pull / slope;
        let next = if next > least && next < most {
            next
        } else {
            0.5 * (least + most)
        };
        if (next - m).abs() <= 1e-14 {
            break;
        }
        m = next;
    }
    for v in values {
        *v = v.clamp(m, m + width);
    }
}

/// The logarithms of the depths a tide changes least on, being looked for.
struct Search<'a> {
    sets: &'a NodeSets,
    /// The sets of node i are `sets_of[first_set[i]..first_set[i + 1]]`
    sets_of: Vec<usize>,
    first_set: Vec<usize>,
    /// ln h of every node before
    own: Vec<f64>,
    /// The cost's weight at every node, about 1
    weight: Vec<f64>,
    /// ln R and ln F
    width: f64,
    free: f64,
    /// Whether each set has to keep the ratio, or else to stay above F
    ratio: Vec<bool>,
    /// ln h' of every node
    depth: Vec<f64>,
    /// Each set's copy of its nodes' ln h', within its own bound, and the
    /// multipliers (over the penalty) that pull the two together
    copy: Vec<f64>,
    pull: Vec<f64>,
}

impl Search<'_> {
    /// The multipliers' penalty beside the cost's weights: about where the
    /// bed is within the bound in the fewest iterations
    const PENALTY: f64 = 30.0;
    /// The penalty doubles after as many iterations of a round
    const PATIENCE: usize = 1000;
    const MAX_ITERATIONS: usize = 10 * Self::PATIENCE;
    /// The bound the iterations aim at is tighter by this share of ln R, so
    /// that the bed gets within the bound itself
    const MARGIN: f64 = 1e-3;
    /// Over-relaxation (Boyd et al. 2011, 3.4.3)
    const RELAXATION: f64 = 1.7;
    /// How far, relative to it, a round's cost may be from the least one
    const GAP: f64 = 0.01;

    /// `Σ c (h'/h + h/h' − 2)`
    fn cost(&self, depth: &[f64]) -> f64 {
        let nodes = self.weight.iter().zip(depth.iter().zip(&self.own));
        nodes
            .map(|(w, (&x, &own))| {
                let up = exp(0.5 * (x - own));
                w * (up - 1.0 / up) * (up - 1.0 / up)
            })
            .sum()
    }

    fn within_bound(&self) -> bool {
        self.ratio.iter().enumerate().all(|(set, &ratio)| {
            let [lo, hi] = range_of(self.sets.of(set).iter().map(|&i| self.depth[i]));
            if ratio {
                hi - lo <= self.width
            } else {
                hi <= self.free
            }
        })
    }

    /// What no bed within `[width, free]`, the logarithms of the round's
    /// ratio and free depth, costs less than: the dual function at the
    /// multipliers `λ = penalty · c · pull`,
    ///
    /// ```text
    /// Σ_i min_x [4 c sinh²(½ (x − own)) + x Σ_sets λ] − Σ_sets max_z λ·z,
    /// ```
    ///
    /// where the greatest λ·z within a set's ratio is ln R times the sum of
    /// its positive λ (they add up to nothing), and above the free depth
    /// ln F times their sum.
    fn least_cost(&self, penalty: f64, [width, free]: [f64; 2]) -> f64 {
        let mut total = vec![0.0; self.own.len()];
        let mut support = 0.0;
        for (set, &ratio) in self.ratio.iter().enumerate() {
            for (&i, &u) in self
                .sets
                .of(set)
                .iter()
                .zip(&self.pull[self.sets.range(set)])
            {
                let multiplier = penalty * self.weight[i] * u;
                total[i] += multiplier;
                support += if ratio {
                    width * multiplier.max(0.0)
                } else {
                    free * multiplier
                };
            }
        }
        let nodes = self.weight.iter().zip(total.iter().zip(&self.own));
        nodes
            .filter(|&(&w, _)| w > 0.0)
            .map(|(w, (&total, &own))| {
                // 2 c sinh(x − own) = −total
                let q = 0.5 * total / w;
                let root = (1.0 + q * q).sqrt();
                let arsinh = if q < 0.0 { -ln(root - q) } else { ln(root + q) };
                2.0 * w * (root - 1.0 - q * arsinh) + total * own
            })
            .sum::<f64>()
            - support
    }

    /// Iterate until the bed is within the bound and its cost within
    /// [`Self::GAP`] of the least there is; the number of iterations.
    fn alternate(&mut self) -> usize {
        let mut penalty = Self::PENALTY;
        let width = (1.0 - Self::MARGIN) * self.width;
        let free = self.free - Self::MARGIN * self.width;
        let mut weights = Vec::new();
        let mut towards = vec![0.0; self.depth.len()];
        let mut iterations = 0;
        while iterations < Self::MAX_ITERATIONS {
            iterations += 1;
            towards.fill(0.0);
            for (set, &ratio) in self.ratio.iter().enumerate() {
                let range = self.sets.range(set);
                let nodes = self.sets.of(set);
                let (copy, pull) = (&mut self.copy[range.clone()], &mut self.pull[range]);
                // The (over-relaxed) depths with the multipliers, then the
                // nearest ones within the set's bound
                for ((z, u), &i) in copy.iter_mut().zip(pull.iter_mut()).zip(nodes) {
                    *z = Self::RELAXATION * self.depth[i] + (1.0 - Self::RELAXATION) * *z + *u;
                    *u = *z;
                }
                if ratio {
                    weights.clear();
                    weights.extend(nodes.iter().map(|&i| self.weight[i]));
                    clip_to_width(copy, &weights, width);
                } else {
                    copy.iter_mut().for_each(|z| *z = z.min(free));
                }
                for ((&z, u), &i) in copy.iter().zip(pull).zip(nodes) {
                    *u -= z;
                    towards[i] += z - *u;
                }
            }
            // 2 sinh(x − own) + penalty Σ_sets (x − (z − u)) = 0
            for (i, x) in self.depth.iter_mut().enumerate() {
                let sets = self.first_set[i + 1] - self.first_set[i];
                if sets == 0 {
                    continue;
                }
                let stiffness = penalty * sets as f64;
                // (Newton's: what a step leaves goes as its square)
                for _ in 0..30 {
                    let up = exp(*x - self.own[i]);
                    let step = (up - 1.0 / up + stiffness * *x - penalty * towards[i])
                        / (up + 1.0 / up + stiffness);
                    *x -= step;
                    if step.abs() < 1e-7 {
                        break;
                    }
                }
            }
            if self.within_bound() {
                let cost = self.cost(&self.depth);
                if cost - self.least_cost(penalty, [width, free]) <= Self::GAP * cost {
                    break;
                }
            }
            if iterations % Self::PATIENCE == 0 {
                penalty *= 2.0;
                self.pull.iter_mut().for_each(|u| *u *= 0.5);
            }
        }
        // For the next round, which starts from the first penalty again
        let scale = penalty / Self::PENALTY;
        self.pull.iter_mut().for_each(|u| *u *= scale);
        iterations
    }

    /// Move every node of a bed within the bound back towards its own depth
    /// as far as its sets allow, until nothing moves. The cost falls with
    /// every move, and a node that need not move is left where it was.
    fn settle(&mut self) {
        for _ in 0..100 {
            let mut largest = 0.0_f64;
            for i in 0..self.depth.len() {
                let (mut lo, mut hi) = (f64::NEG_INFINITY, f64::INFINITY);
                for &set in &self.sets_of[self.first_set[i]..self.first_set[i + 1]] {
                    if !self.ratio[set] {
                        hi = hi.min(self.free);
                        continue;
                    }
                    let others = self.sets.of(set).iter().filter(|&&j| j != i);
                    let [shallowest, deepest] = range_of(others.map(|&j| self.depth[j]));
                    lo = lo.max(deepest - self.width);
                    hi = hi.min(shallowest + self.width);
                }
                if lo <= hi {
                    let x = self.own[i].clamp(lo, hi);
                    largest = largest.max((x - self.depth[i]).abs());
                    self.depth[i] = x;
                }
            }
            if largest < 1e-9 {
                break;
            }
        }
    }

    /// The convex–concave procedure's next round: the ratio for the sets
    /// whose shallowest node is at F/R or deeper, the free depth for the
    /// others. Whether any set changed.
    fn choose(&mut self) -> bool {
        let mut changed = false;
        for set in 0..self.ratio.len() {
            let [shallowest, _] = range_of(self.sets.of(set).iter().map(|&i| self.depth[i]));
            let ratio = shallowest >= self.free - self.width;
            if ratio != self.ratio[set] {
                changed = true;
                self.ratio[set] = ratio;
                for at in self.sets.range(set) {
                    self.copy[at] = self.depth[self.sets.nodes[at]];
                    self.pull[at] = 0.0;
                }
            }
        }
        changed
    }
}

/// The least and the largest of `values`.
fn range_of(values: impl Iterator<Item = f64>) -> [f64; 2] {
    values.fold([f64::INFINITY, f64::NEG_INFINITY], |[lo, hi], x| {
        [lo.min(x), hi.max(x)]
    })
}

/// The depths within a slope bound over which a tide changes least, and the
/// iterations it took to find them (see the module docs).
///
/// Every one of `sets` is to be within the depth ratio `ratio`, or no deeper
/// than `free` (0: the ratio everywhere). `depth` (positive) and `power`
/// ([`tide_power`]) are the nodes' before, and `area` their masses. Nodes of
/// no set stay, as does every node that need not move, to the last bit. No
/// depth leaves the range of the sets' own.
pub(super) fn least_change(
    depth: &[f64],
    power: &[f64],
    area: &[f64],
    sets: &NodeSets,
    ratio: f64,
    free: f64,
) -> (Vec<f64>, usize) {
    /// What the volume counts for beside the power, so that a node in still
    /// water is not moved for nothing
    const STILL_WATER: f64 = 1e-3;
    /// The rounds end when one takes no more than this share off the cost
    const GAIN: f64 = 1e-3;
    const MAX_ROUNDS: usize = 10;

    let n = depth.len();
    let mut first_set = vec![0; n + 1];
    for &i in &sets.nodes {
        first_set[i + 1] += 1;
    }
    for i in 0..n {
        first_set[i + 1] += first_set[i];
    }
    let mut next = first_set.clone();
    let mut sets_of = vec![0; sets.nodes.len()];
    for set in 0..sets.ends.len() {
        for &i in sets.of(set) {
            sets_of[next[i]] = set;
            next[i] += 1;
        }
    }
    let bound = |i: usize| first_set[i + 1] > first_set[i];
    let (mut nodes, mut whole, mut volume) = (0.0, 0.0, 0.0);
    for i in (0..n).filter(|&i| bound(i)) {
        nodes += 1.0;
        whole += power[i];
        volume += area[i] * depth[i];
    }
    let share = |i: usize| power[i] / whole + STILL_WATER * area[i] * depth[i] / volume;
    let weight = (0..n)
        .map(|i| if bound(i) { nodes * share(i) } else { 0.0 })
        .collect();
    let own: Vec<f64> = (0..n)
        .map(|i| if bound(i) { ln(depth[i]) } else { 0.0 })
        .collect();

    let mut search = Search {
        sets,
        sets_of,
        weight,
        width: ln(ratio),
        free: if free > 0.0 {
            ln(free)
        } else {
            f64::NEG_INFINITY
        },
        ratio: vec![true; sets.ends.len()],
        depth: own.clone(),
        copy: sets.nodes.iter().map(|&i| own[i]).collect(),
        pull: vec![0.0; sets.nodes.len()],
        first_set,
        own,
    };
    let mut best = (f64::INFINITY, search.depth.clone());
    let mut iterations = 0;
    for _ in 0..MAX_ROUNDS {
        iterations += search.alternate();
        search.settle();
        let cost = search.cost(&search.depth);
        let gained = cost < (1.0 - GAIN) * best.0;
        if cost < best.0 {
            best = (cost, search.depth.clone());
        }
        if !gained || !search.choose() {
            break;
        }
    }
    let [shallowest, deepest] = range_of(sets.nodes.iter().map(|&i| depth[i]));
    let new = depth.iter().zip(best.1.iter().zip(&search.own));
    let new = new.map(|(&h, (&x, &own))| {
        if x == own {
            h
        } else {
            exp(x).clamp(shallowest, deepest)
        }
    });
    (new.collect(), iterations)
}

#[cfg(test)]
mod tests {
    use super::super::bathymetry_2d::tests::{distorted_mesh, setup};
    use super::*;
    use crate::types::ElementIndex;

    const TAU: f64 = std::f64::consts::TAU;

    /// A mesh and its graph
    struct Sheet {
        mesh: Mesh2D,
        ops: DGOperators2D,
        geom: GeometricFactors2D,
        graph: NodeGraph,
    }

    impl Sheet {
        fn new(mesh: Mesh2D, order: usize) -> Self {
            let (mesh, ops, geom) = setup(mesh, order);
            let graph = NodeGraph::new(&mesh, &ops, &geom);
            Self {
                mesh,
                ops,
                geom,
                graph,
            }
        }

        /// `f(x, y)` at the global nodes.
        fn at_nodes(&self, f: impl Fn(f64, f64) -> f64) -> Vec<f64> {
            let n = self.ops.n_nodes;
            let mut values = vec![0.0; self.graph.area.len()];
            for (node, &g) in self.graph.global.iter().enumerate() {
                let (k, i) = (ElementIndex::new(node / n), node % n);
                let [x, y] =
                    self.mesh
                        .reference_to_physical(k, self.ops.nodes_r[i], self.ops.nodes_s[i]);
                values[g] = f(x, y);
            }
            values
        }

        fn flows(&self, depth: &[f64]) -> Vec<Vec<[f64; 2]>> {
            tide_flows(&self.mesh, &self.ops, &self.geom, &self.graph, depth)
        }

        fn power(&self, depth: &[f64]) -> Vec<f64> {
            tide_power(&self.mesh, &self.ops, &self.geom, &self.graph, depth)
        }

        /// `∫ term(node)`
        fn integral(&self, term: impl Fn(usize) -> f64) -> f64 {
            let mass = self.geom.mass.iter().enumerate();
            mass.map(|(node, m)| m * term(node)).sum()
        }

        /// The elements' sets, all their nodes wet.
        fn sets(&self) -> NodeSets {
            let n = self.ops.n_nodes;
            let mut sets = NodeSets::default();
            for k in self.graph.elements_by_place(n) {
                sets.push(self.graph.global[k * n..][..n].iter().copied());
            }
            sets
        }
    }

    /// The sides of a mesh of the unit square that `open(x, y)` says are open
    /// at their middle become open sea.
    fn opened(mut mesh: Mesh2D, open: impl Fn(f64, f64) -> bool) -> Mesh2D {
        for e in 0..mesh.edges.len() {
            if mesh.edges[e].right.is_none() {
                let (a, b) = mesh.edges[e].vertices;
                let ([xa, ya], [xb, yb]) = (mesh.vertices[a], mesh.vertices[b]);
                let tag = if open(0.5 * (xa + xb), 0.5 * (ya + yb)) {
                    BoundaryTag::Open
                } else {
                    BoundaryTag::Wall
                };
                mesh.edges[e].boundary_tag = Some(tag);
            }
        }
        mesh
    }

    /// 2 to 180 m of water over shoals a few elements apart.
    fn skerries(x: f64, y: f64) -> f64 {
        let wave = |a: f64, b: f64, c: f64| (TAU * (a * x + b * y) + c).sin();
        19.0 * (0.8 * wave(3.0, 1.0, 0.3)
            + 0.9 * wave(-1.0, 4.0, 1.1)
            + 0.55 * wave(6.0, -5.0, 2.0))
        .exp()
    }

    /// The identity the module rests on, for changes of the bed up to a
    /// factor of three either way: the errors of the transports and of the
    /// slopes, from the flows over both beds, are the sum over the nodes of
    /// what the flow over the first one says.
    #[test]
    fn the_error_of_a_changed_bed_is_known_from_the_flow_before() {
        for order in 1..=3 {
            let mesh = opened(distorted_mesh(6), |x, y| x < 1e-9 || y > 1.0 - 1e-9);
            let sheet = Sheet::new(mesh, order);
            let old = sheet.at_nodes(skerries);
            let new = sheet.at_nodes(|x, y| {
                skerries(x, y) * (3.0_f64.ln() * (37.0 * x + 0.4).sin() * (29.0 * y).cos()).exp()
            });
            let (before, after) = (sheet.flows(&old), sheet.flows(&new));
            assert_eq!((before.len(), after.len()), (3, 3));
            let depths =
                |node: usize| (old[sheet.graph.global[node]], new[sheet.graph.global[node]]);
            let square = |[x, y]: [f64; 2]| x * x + y * y;
            let mut mean = 0.0;
            for (before, after) in before.iter().zip(&after) {
                let errors = sheet.integral(|node| {
                    let ((h, h_new), (p, q)) = (depths(node), (before[node], after[node]));
                    let transport = [0, 1].map(|d| h_new * q[d] - h * p[d]);
                    let slope = [0, 1].map(|d| q[d] - p[d]);
                    square(transport) / h_new + h_new * square(slope)
                });
                let known = sheet.integral(|node| {
                    let (h, h_new) = depths(node);
                    h * square(before[node]) * (h_new / h + h / h_new - 2.0)
                });
                let power = sheet.integral(|node| depths(node).0 * square(before[node]));
                println!("N = {order}: {:.9} {:.9}", errors / power, known / power);
                assert!((errors / known - 1.0).abs() < 1e-6, "{errors} {known}");
                assert!(known > 0.05 * power, "a change worth the name");
                mean += known / power / 3.0;
            }
            let error = tide_error(&sheet.power(&old), &old, &new);
            assert!((error * error / mean - 1.0).abs() < 1e-9, "{error} {mean}");
        }
    }

    /// The flows are a tide's: over an egg carton of depths, its own dual, a
    /// slope of the sea does the work it would over the geometric mean
    /// (Keller 1964), though the mean depth is 31 % more; a flat bed's slope
    /// is the sea's; and a closed basin has none.
    #[test]
    fn the_flows_have_the_conveyance_of_the_bed() {
        let sheet = Sheet::new(Mesh2D::uniform_periodic(0.0, 1.0, 0.0, 1.0, 10, 10), 2);
        let bed = |x: f64, y: f64| 20.0 * (1.5 * (TAU * x).sin() * (TAU * y).sin()).exp();
        let depth = sheet.at_nodes(bed);
        let of = |node: usize| depth[sheet.graph.global[node]];
        assert!(sheet.integral(of) > 1.3 * 20.0);
        let flows = sheet.flows(&depth);
        assert_eq!(flows.len(), 2);
        for slopes in &flows {
            let power = sheet.integral(|node| {
                let [x, y] = slopes[node];
                of(node) * (x * x + y * y)
            });
            assert!((power / 20.0 - 1.0).abs() < 5e-3, "{power}");
        }

        let open = Sheet::new(opened(distorted_mesh(4), |_, _| true), 2);
        let flat = vec![30.0; open.graph.area.len()];
        let flows = open.flows(&flat);
        assert_eq!(flows.len(), 3);
        for (d, slopes) in flows[..2].iter().enumerate() {
            for slope in slopes {
                assert!((slope[d] - 1.0).abs() < 1e-8 && slope[1 - d].abs() < 1e-8);
            }
        }

        let closed = Sheet::new(opened(distorted_mesh(4), |_, _| false), 2);
        let depth = closed.at_nodes(skerries);
        assert!(closed.flows(&depth).is_empty());
        let volume: f64 = closed
            .graph
            .area
            .iter()
            .zip(&depth)
            .map(|(a, h)| a * h)
            .sum();
        let shares = closed.power(&depth);
        for (share, (a, h)) in shares.iter().zip(closed.graph.area.iter().zip(&depth)) {
            assert!((share * volume / (a * h) - 1.0).abs() < 1e-12);
        }
    }

    /// `Σ c (h'/h + h/h' − 2)`
    fn cost(power: &[f64], old: &[f64], new: &[f64]) -> f64 {
        tide_error(power, old, new).powi(2)
    }

    /// Three nodes in two sets, the middle one in both, against the best of
    /// all beds: for every depth of the middle one, the others go no farther
    /// than they must.
    #[test]
    fn the_least_change_is_the_least_of_all() {
        let ratio = 1.15 / 0.85;
        let mut sets = NodeSets::default();
        sets.push([0, 1].into_iter());
        sets.push([1, 2, 1].into_iter());
        for (old, power) in [
            ([5.0, 100.0, 8.0], [0.1, 0.6, 0.3]),
            ([5.0, 100.0, 8.0], [0.5, 0.01, 0.49]),
            ([60.0, 4.0, 90.0], [0.3, 0.3, 0.4]),
            ([10.0, 30.0, 70.0], [0.2, 0.5, 0.3]),
        ] {
            let beside = |middle: f64| {
                let near = |h: f64| h.clamp(middle / ratio, middle * ratio);
                [near(old[0]), middle, near(old[2])]
            };
            let best = (0..=200_000)
                .map(|i| cost(&power, &old, &beside(3.0 * 40.0_f64.powf(i as f64 / 2e5))))
                .fold(f64::INFINITY, f64::min);
            let (new, _) = least_change(&old, &power, &[1.0; 3], &sets, ratio, 0.0);
            let found = cost(&power, &old, &new);
            println!("{old:?} → {new:.3?}: {found:.6}, best {best:.6}");
            assert!(found > best * (1.0 - 1e-6) && found < 1.01 * best);
            for pair in [[0, 1], [1, 2]].map(|p| p.map(|i| new[i])) {
                assert!(pair[0].max(pair[1]) <= ratio * pair[0].min(pair[1]) * (1.0 + 1e-12));
            }
        }

        // Under a free depth: 25 m beside 2 m is cheapest at 19 m, 100 m
        // beside 16 m within the ratio, and 18 m beside 2 m is left alone
        let mut sets = NodeSets::default();
        (0..3).for_each(|i| sets.push([2 * i, 2 * i + 1].into_iter()));
        let old = [2.0, 25.0, 16.0, 100.0, 2.0, 18.0];
        let (new, _) = least_change(&old, &[1.0 / 6.0; 6], &[1.0; 6], &sets, ratio, 19.0);
        assert_eq!([new[0], new[4], new[5]], [2.0, 2.0, 18.0], "{new:?}");
        assert!((new[1] - 19.0).abs() < 1e-9, "{new:?}");
        // equal weights meet about halfway in ln h
        assert!((new[2] * new[3] / 1600.0 - 1.0).abs() < 0.01, "{new:?}");
        assert!((new[3] / new[2] / ratio - 1.0).abs() < 1e-9, "{new:?}");
    }

    /// Over skerries: the bound holds, the tide's error is less than the
    /// exchange of volume makes and than any bed's near the one found, and
    /// the flows keep their power, which the volume kept does not.
    #[test]
    fn a_tide_changes_least_and_keeps_its_transport() {
        let (ratio, free) = (1.15 / 0.85, 19.0);
        let sheet = Sheet::new(opened(distorted_mesh(12), |x, _| x < 1.0 - 1e-9), 2);
        let sets = sheet.sets();
        let old = sheet.at_nodes(skerries);
        let power = sheet.power(&old);
        let (new, iterations) = least_change(&old, &power, &sheet.graph.area, &sets, ratio, free);
        let excess = |depth: &[f64]| {
            (0..sets.ends.len())
                .map(|set| {
                    let [shallow, deep] = range_of(sets.of(set).iter().map(|&i| depth[i]));
                    deep / free.max(ratio * shallow) - 1.0
                })
                .fold(0.0, f64::max)
        };
        assert!(
            excess(&old) > 1.0 && excess(&new) < 1e-12,
            "{}",
            excess(&new)
        );
        let [lo, hi] = range_of(old.iter().copied());
        assert!(new.iter().all(|h| (lo..=hi).contains(h)));

        // The power of each flow over a bed, beside the first bed's: more is
        // more transport down a slope, and less resistance to the filling
        let conveys = |depth: &[f64]| -> Vec<f64> {
            let powers = |depth: &[f64]| -> Vec<f64> {
                let square = |[x, y]: [f64; 2]| x * x + y * y;
                sheet
                    .flows(depth)
                    .iter()
                    .map(|s| {
                        sheet.integral(|node| depth[sheet.graph.global[node]] * square(s[node]))
                    })
                    .collect()
            };
            let (first, now) = (powers(&old), powers(depth));
            vec![now[0] / first[0], now[1] / first[1], first[2] / now[2]]
        };
        let mut volume = old.clone();
        for _ in 0..10_000 {
            if excess(&volume) < 1e-9 {
                break;
            }
            for set in 0..sets.ends.len() {
                let nodes = sets.of(set);
                for (a, &i) in nodes.iter().enumerate() {
                    for &j in &nodes[a + 1..] {
                        let (d, s) = if volume[i] > volume[j] {
                            (i, j)
                        } else {
                            (j, i)
                        };
                        if volume[d] > free.max(ratio * volume[s]) {
                            let area = [sheet.graph.area[d], sheet.graph.area[s]];
                            let v = ((volume[d] - free) * area[0]).min(
                                (volume[d] - ratio * volume[s]) / (1.0 / area[0] + ratio / area[1]),
                            );
                            volume[d] -= v / area[0];
                            volume[s] += v / area[1];
                        }
                    }
                }
            }
        }
        let errors = [&volume, &new].map(|bed| tide_error(&power, &old, bed));
        let kept = [&volume, &new].map(|bed| conveys(bed));
        println!(
            "{iterations} iterations; tide off by {errors:.3?} with the volume kept and at least, \
             which convey {kept:.3?}"
        );
        assert!(errors[1] < 0.93 * errors[0], "{errors:?}");
        assert!(kept[1].iter().all(|k| (k - 1.0).abs() < 0.05), "{kept:?}");
        assert!(kept[0].iter().any(|k| *k > 1.06), "{kept:?}");

        // Beds beside it, brought within the bound, are no better
        for seed in 1..=20 {
            let nudged: Vec<f64> = new
                .iter()
                .enumerate()
                .map(|(i, h)| h * (0.03 * ((i * seed) as f64 * 12.9898).sin()).exp())
                .collect();
            let (nudged, _) = least_change(&nudged, &power, &sheet.graph.area, &sets, ratio, free);
            assert!(cost(&power, &old, &nudged) > 0.995 * errors[1] * errors[1]);
        }
        let unmoved = new.iter().zip(&old).filter(|(a, b)| a == b).count();
        assert!(unmoved > new.len() / 20, "{unmoved} of {}", new.len());
    }
}
