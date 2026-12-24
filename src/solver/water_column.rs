//! The water column at a point of a 3D run.
//!
//! A 3D state holds a column of values under every node of an element. Its
//! columns are not all water: a dry node's velocity is 0 and its tracers are
//! whatever they last were (at a run's start, the domain's mean surface
//! water), and the σ-levels of a steep element's nodes lie at different
//! depths. The element's basis applied to a level's nodal values mixes both
//! into the water at the point. A [`WaterColumn`] samples the water alone:
//!
//! - **The velocity** of a layer is its transport over its depth, as the
//!   depth-mean current is in [`crate::solver::Probe2D::sample_swe`]: the
//!   nodes count by the water they hold ([`transport_mean`]). The layers'
//!   velocities, weighted by their thicknesses, have the depth mean's
//!   velocity as their mean.
//! - **A tracer** at depth `d` below the surface is the element's basis over
//!   the nodes' own columns, each read at `d` (linear between its layer
//!   centres, held beyond the end ones). Water that is the same everywhere at
//!   each depth is sampled exactly, whatever the profile and the bed. Where a
//!   node's column does not reach `d` (a dry node's reaches no depth) the
//!   value is the mean of the nodes that do, by the positive weights of the
//!   basis: first order, and within the range of the water there.

use crate::types::ElementIndex;
use crate::vertical::SigmaGrid;

/// Interpolated depths may be cancelled down to this much more negative
/// weight than the basis has itself ([`transport_mean`]).
const MAX_CANCELLATION: f64 = 0.5;

/// The water depth and the velocity at a point of an element: from the nodal
/// basis's `weights` there, each node's depth `h_i ≥ 0` and its transport
/// `h_i u_i`, for `N` components at once. The velocity is 0 where the depth
/// is not positive.
///
/// The velocity is the ratio of the interpolated transport and depth,
/// `Σ w_i h_i u_i / Σ w_i h_i`: a mean of the nodes' velocities with the
/// weights `p_i = w_i h_i / h`, which sum to 1, so a dry node has none. Some
/// are negative (the basis is), and beside a steep shore, where `h` is a
/// small difference of large terms, they are large: the ratio then leaves the
/// range of the nodes' velocities by several times its width. So the weights
/// are taken towards their positive part `c_i = w_i⁺ h_i / Σ w_j⁺ h_j` until
/// the negative ones sum to no more than ½ beyond the basis's own,
///
/// ```text
/// u = c + θ (p − c),   θ = min(1, (½ + Σ w_i⁻) / Σ p_i⁻),
/// ```
///
/// which leaves the range by no more than that share of its width. Over a bed
/// that varies little within the element `θ = 1`: the polynomials' ratio, at
/// their order.
#[inline]
pub fn transport_mean<const N: usize>(
    weights: &[f64],
    node: impl Fn(usize) -> (f64, [f64; N]),
) -> (f64, [f64; N]) {
    let (mut depth, mut transport) = (0.0, [0.0; N]);
    let (mut positive_depth, mut positive) = (0.0, [0.0; N]);
    let mut negative_weight = 0.0;
    for (i, &w) in weights.iter().enumerate() {
        let (h, hu) = node(i);
        depth += w * h;
        for (sum, &q) in transport.iter_mut().zip(&hu) {
            *sum += w * q;
        }
        if w > 0.0 {
            positive_depth += w * h;
            for (sum, &q) in positive.iter_mut().zip(&hu) {
                *sum += w * q;
            }
        } else {
            negative_weight -= w;
        }
    }
    if depth.is_nan() || depth <= 0.0 {
        return (depth, [0.0; N]);
    }
    let cancelled = (positive_depth - depth) / depth;
    let allowed = MAX_CANCELLATION + negative_weight;
    let velocity = std::array::from_fn(|c| {
        let ratio = transport[c] / depth;
        if cancelled <= allowed {
            ratio
        } else {
            let mean = positive[c] / positive_depth;
            mean + allowed / cancelled * (ratio - mean)
        }
    });
    (depth, velocity)
}

/// The water column at a point of an element of a 3D run (see the module
/// docs). It borrows the surface and the bed; the layered fields it samples
/// are `[node][level]` from the bed up, over the whole mesh, as
/// [`crate::solver::state::Solution3D`] (`V = f64`) and the snapshots
/// (`V = f32`) hold them.
#[derive(Clone, Copy)]
pub struct WaterColumn<'a, V> {
    /// The element's first node
    first: usize,
    weights: &'a [f64],
    eta: &'a [V],
    bed: &'a [f64],
    sigma: &'a SigmaGrid,
    depth: f64,
}

impl<'a, V: Copy + Into<f64>> WaterColumn<'a, V> {
    /// The column at the point of `element` where the nodal basis takes the
    /// values `weights`, under the surface `eta` over the bed `bed` (m,
    /// negative under water; both a value per node of the mesh).
    pub fn new(
        element: ElementIndex,
        weights: &'a [f64],
        eta: &'a [V],
        bed: &'a [f64],
        sigma: &'a SigmaGrid,
    ) -> Self {
        assert_eq!(eta.len(), bed.len(), "a surface and a bed per node");
        let mut column = Self {
            first: element.as_usize() * weights.len(),
            weights,
            eta,
            bed,
            sigma,
            depth: 0.0,
        };
        column.depth = weights
            .iter()
            .enumerate()
            .map(|(i, w)| w * column.node_depth(i))
            .sum();
        column
    }

    /// The depth of the water at node `i` of the element (m), 0 if dry.
    #[inline]
    fn node_depth(&self, i: usize) -> f64 {
        let eta: f64 = self.eta[self.first + i].into();
        (eta - self.bed[self.first + i]).max(0.0)
    }

    /// The water depth at the point (m), as [`crate::solver::Probe2D`] has
    /// it: not positive on dry ground.
    pub fn depth(&self) -> f64 {
        self.depth
    }

    /// The surface at the point (m).
    pub fn surface(&self) -> f64 {
        self.weights
            .iter()
            .zip(&self.eta[self.first..])
            .map(|(w, &eta)| w * eta.into())
            .sum()
    }

    /// The velocity with components `u` of layer `level` of `n_levels` (0 at
    /// the bed; a depth mean is layer 0 of 1).
    fn mean<const N: usize>(&self, u: [&[V]; N], n_levels: usize, level: usize) -> [f64; N] {
        transport_mean(self.weights, |i| {
            let h = self.node_depth(i);
            let at = (self.first + i) * n_levels + level;
            (h, u.map(|u| h * u[at].into()))
        })
        .1
    }

    /// The depth-mean velocity (m/s) at the point from its components at the
    /// nodes: [`crate::solver::Probe2D::sample_swe`]'s.
    pub fn depth_mean_velocity<const N: usize>(&self, u: [&[V]; N]) -> [f64; N] {
        self.mean(u, 1, 0)
    }

    /// The velocity (m/s) of layer `level` (0 at the bed) at the point.
    pub fn layer_velocity<const N: usize>(&self, u: [&[V]; N], level: usize) -> [f64; N] {
        self.mean(u, self.sigma.n_levels(), level)
    }

    /// The velocity (m/s) at σ-level `sigma` of the point: linear between the
    /// layer centres, held above the top one and below the bottom one.
    pub fn velocity_at_sigma<const N: usize>(&self, u: [&[V]; N], sigma: f64) -> [f64; N] {
        let (l, a) = bracket(self.sigma.sigma_rho(), sigma);
        let below = self.layer_velocity(u, l);
        if a == 0.0 {
            return below;
        }
        let above = self.layer_velocity(u, l + 1);
        std::array::from_fn(|c| (1.0 - a) * below[c] + a * above[c])
    }

    /// The velocity (m/s) `d` metres below the surface
    /// ([`Self::velocity_at_sigma`]); `None` below the bed.
    pub fn velocity_at<const N: usize>(&self, u: [&[V]; N], d: f64) -> Option<[f64; N]> {
        (self.depth > 0.0 && d <= self.depth)
            .then(|| self.velocity_at_sigma(u, -d.max(0.0) / self.depth))
    }

    /// The tracer `field` at `d` metres below the surface (see the module
    /// docs). `None` where none of the nodes the point lies between has water
    /// at that depth; whether the point itself does is
    /// [`Self::depth`]`() ≥ d`.
    pub fn tracer_at(&self, field: &[V], d: f64) -> Option<f64> {
        let nl = self.sigma.n_levels();
        let d = d.max(0.0);
        let (mut value, mut mean, mut total) = (0.0, 0.0, 0.0);
        let mut every_node = true;
        for (i, &w) in self.weights.iter().enumerate() {
            let h = self.node_depth(i);
            if h <= 0.0 || h < d {
                every_node = false;
                continue;
            }
            let (l, a) = bracket(self.sigma.sigma_rho(), -d / h);
            let at = |l: usize| -> f64 { field[(self.first + i) * nl + l].into() };
            let c = if a == 0.0 {
                at(l)
            } else {
                (1.0 - a) * at(l) + a * at(l + 1)
            };
            value += w * c;
            mean += w.max(0.0) * c;
            total += w.max(0.0);
        }
        if every_node {
            Some(value)
        } else {
            (total > 0.0).then_some(mean / total)
        }
    }
}

/// Bracketing index and weight of `x` in the increasing `grid`: `x` lies
/// at `(1 − a)·grid[j] + a·grid[j + 1]`, held at the ends.
#[inline]
pub(crate) fn bracket(grid: &[f64], x: f64) -> (usize, f64) {
    let last = grid.len() - 1;
    if x <= grid[0] {
        return (0, 0.0);
    }
    if x >= grid[last] {
        return (last.saturating_sub(1), if last == 0 { 0.0 } else { 1.0 });
    }
    let j = grid.partition_point(|&g| g <= x) - 1;
    (j, (x - grid[j]) / (grid[j + 1] - grid[j]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{Mesh2D, PointLocator2D};
    use crate::operators::DGOperators2D;
    use crate::solver::{Probe2D, SWESolution2D, SWEState2D};
    use crate::vertical::UniformStretching;

    const N_LEVELS: usize = 10;

    /// One 100 m element of order `order` over the bed `bed(x, y)`, dry nodes
    /// with the surface at the bed.
    struct Element {
        mesh: Mesh2D,
        ops: DGOperators2D,
        sigma: SigmaGrid,
        nodes: Vec<[f64; 2]>,
        eta: Vec<f64>,
        bed: Vec<f64>,
    }

    impl Element {
        fn new(order: usize, bed: impl Fn(f64, f64) -> f64) -> Self {
            let mesh = Mesh2D::uniform_rectangle(0.0, 100.0, 0.0, 100.0, 1, 1);
            let ops = DGOperators2D::new(order);
            let nodes: Vec<[f64; 2]> = (0..ops.n_nodes)
                .map(|i| {
                    mesh.reference_to_physical(ElementIndex::new(0), ops.nodes_r[i], ops.nodes_s[i])
                })
                .collect();
            let bed: Vec<f64> = nodes.iter().map(|&[x, y]| bed(x, y)).collect();
            Self {
                mesh,
                sigma: SigmaGrid::new(N_LEVELS, UniformStretching),
                eta: bed.iter().map(|b| b.max(0.0)).collect(),
                ops,
                nodes,
                bed,
            }
        }

        fn probe(&self, p: [f64; 2]) -> Probe2D {
            Probe2D::at(&PointLocator2D::new(&self.mesh), &self.ops, p).expect("in the element")
        }

        /// A layered field, `value(node, z)` at the layer centres.
        fn layered(&self, value: impl Fn(usize, f64) -> f64) -> Vec<f64> {
            (0..self.ops.n_nodes)
                .flat_map(|i| {
                    let (eta, bed) = (self.eta[i], self.bed[i]);
                    let value = &value;
                    self.sigma
                        .sigma_rho()
                        .iter()
                        .map(move |s| value(i, eta + s * (eta - bed)))
                })
                .collect()
        }
    }

    /// The farm scores' defect (P4.6): water of one temperature at each
    /// height, warmer than the domain's mean surface water that a run's start
    /// leaves on dry land. A point of the shore element reads the water's
    /// own at every depth. The basis over the σ-levels' nodal values read it
    /// up to 0.3 °C too cold here, by the land's share.
    #[test]
    fn a_dry_nodes_tracer_is_not_the_waters() {
        // Land at x = 0, 30 m of water at the middle nodes, 40 m at the far side
        let shore = Element::new(2, |x, _| if x < 1.0 { 2.0 } else { -20.0 - 0.2 * x });
        let water = |z: f64| 11.0 + 0.05 * z;
        let land = 10.0;
        let temp = shore.layered(|i, z| if shore.bed[i] >= 0.0 { land } else { water(z) });
        let mut coldest = 0.0_f64;
        for x in [30.0, 45.0, 60.0, 85.0] {
            let probe = shore.probe([x, 37.0]);
            let column = probe.column(&shore.eta, &shore.bed, &shore.sigma);
            assert!(column.depth() > 5.0, "test regime: {} m", column.depth());
            for d in [3.0, 4.5] {
                let t = column.tracer_at(&temp, d).unwrap();
                assert!((t - water(-d)).abs() < 1e-12, "{x} m, {d} m down: {t}");
            }
            let top: f64 = (0..shore.ops.n_nodes)
                .map(|i| probe.weights()[i] * temp[i * N_LEVELS + N_LEVELS - 1])
                .sum();
            coldest = coldest.min(top - water(0.0));
        }
        assert!(coldest < -0.3, "test regime: the basis alone {coldest}");
    }

    /// Water that is the same everywhere at each depth is sampled as it is
    /// there, over a sloping bed: exactly for a profile linear in depth, and
    /// beside a node whose column does not reach the depth. Below every
    /// node's bed there is none.
    #[test]
    fn a_profile_of_depth_alone_is_sampled_over_any_bed() {
        let slope = Element::new(3, |x, y| -4.0 - 0.3 * x - 0.1 * y);
        let water = |z: f64| 9.0 + 0.1 * z;
        let temp = slope.layered(|_, z| water(z));
        for p in [[20.0, 30.0], [55.0, 80.0], [93.0, 11.0]] {
            let probe = slope.probe(p);
            let column = probe.column(&slope.eta, &slope.bed, &slope.sigma);
            let top = 0.5 * 44.0 / N_LEVELS as f64;
            for d in [top, 3.0, 6.0, 9.0] {
                let t = column.tracer_at(&temp, d).unwrap();
                assert!((t - water(-d)).abs() < 1e-12, "{p:?}, {d} m: {t}");
            }
            assert_eq!(column.tracer_at(&temp, 44.1), None);
        }
    }

    /// The layers' velocities, weighted by their thicknesses, have the depth
    /// mean's as their mean: what [`Probe2D::sample_swe`] reads from the 2D
    /// state, in a shore element too.
    #[test]
    fn the_layers_mean_velocity_is_the_depth_means() {
        let shore = Element::new(2, |x, y| 3.0 - 0.3 * x + 0.05 * y);
        assert!(shore.bed.iter().any(|&b| b > 0.0), "test regime: land");
        let speed = |i: usize, z: f64| {
            let [x, y] = shore.nodes[i];
            let wet = f64::from(u8::from(shore.bed[i] < 0.0));
            wet * (0.2 + 0.004 * x - 0.002 * y + 0.01 * z)
        };
        let u = shore.layered(speed);
        let v =
            shore.layered(|i, z| -0.5 * speed(i, z) + if shore.bed[i] < 0.0 { 0.1 } else { 0.0 });
        let thickness = shore.sigma.d_sigma();
        let mean = |field: &[f64], i: usize| -> f64 {
            (0..N_LEVELS)
                .map(|l| thickness[l] * field[i * N_LEVELS + l])
                .sum()
        };
        let nn = shore.ops.n_nodes;
        let (ubar, vbar): (Vec<f64>, Vec<f64>) =
            (0..nn).map(|i| (mean(&u, i), mean(&v, i))).unzip();
        let mut q = SWESolution2D::new(1, nn);
        for i in 0..nn {
            let h = shore.eta[i] - shore.bed[i];
            q.set_state(
                ElementIndex::new(0),
                i,
                SWEState2D::new(h, h * ubar[i], h * vbar[i]),
            );
        }
        for p in [[25.0, 50.0], [40.0, 90.0], [80.0, 20.0]] {
            let probe = shore.probe(p);
            let column = probe.column(&shore.eta, &shore.bed, &shore.sigma);
            let of_2d = probe.sample_swe(&q, None, 1e-3);
            let depth_mean = column.depth_mean_velocity([&ubar, &vbar]);
            let mut layers = [0.0; 2];
            for (l, w) in thickness.iter().enumerate() {
                let layer = column.layer_velocity([&u, &v], l);
                layers = [layers[0] + w * layer[0], layers[1] + w * layer[1]];
            }
            assert!((column.depth() - of_2d.h).abs() < 1e-12);
            for (c, expected) in [of_2d.u, of_2d.v].into_iter().enumerate() {
                assert!((layers[c] - expected).abs() < 1e-12, "{p:?}: {layers:?}");
                assert!(
                    (depth_mean[c] - expected).abs() < 1e-12,
                    "{p:?}: {depth_mean:?}"
                );
            }
        }
    }

    /// A uniform current is itself wherever there is water. Beside a steep
    /// shore the ratio of the interpolated transport and depth leaves the
    /// range of the nodes' velocities (3.1 m/s here, from nodes at 0, 0.2 and
    /// 1 m/s) and the sample does not leave it by more than the share of its
    /// width that the weights are allowed; over a gentle bed the sample is
    /// the ratio, bit for bit, at any order.
    #[test]
    fn a_velocity_stays_near_the_nodes_beside_a_steep_shore() {
        // Along x at P2: land, 1 m and 50 m of water
        let ops = DGOperators2D::new(2);
        let of_node = |i: usize| match ops.nodes_r[i] {
            r if r < -0.5 => (0.0, 0.0),
            r if r < 0.5 => (1.0, 1.0),
            _ => (50.0, 0.2),
        };
        let (mut widest, mut sampled) = (0.0_f64, 0);
        for j in 0..=200 {
            let weights = ops.interpolation_weights(-1.0 + 0.01 * j as f64, 0.3);
            let (h, [u, uniform]) = transport_mean(&weights, |i| {
                let (h, u) = of_node(i);
                (h, [h * u, h * 0.7])
            });
            if h < 0.1 {
                continue;
            }
            sampled += 1;
            let ratio = weights
                .iter()
                .enumerate()
                .map(|(i, w)| w * of_node(i).0 * of_node(i).1)
                .sum::<f64>()
                / h;
            widest = widest.max(ratio);
            assert!(
                (uniform - 0.7).abs() < 1e-12,
                "a uniform current: {uniform}"
            );
            // ½ and the basis's negative weights, of the width 1 − 0.2
            let negative: f64 = weights.iter().map(|w| (-w).max(0.0)).sum();
            let beyond = (0.5 + negative) * 0.8;
            assert!((0.2 - beyond..=1.0 + beyond).contains(&u), "{h} m: {u}");
        }
        assert!(
            sampled > 100 && widest > 3.0,
            "test regime: {sampled}, {widest}"
        );

        for order in 1..=5 {
            let ops = DGOperators2D::new(order);
            let node = |i: usize| {
                let (r, s) = (ops.nodes_r[i], ops.nodes_s[i]);
                let h = 30.0 + 3.0 * r - 2.0 * s;
                (h, [h * (0.3 + 0.1 * r * s)])
            };
            for (r, s) in [(-0.93, 0.95), (0.1, -0.4), (0.97, 0.9)] {
                let weights = ops.interpolation_weights(r, s);
                let (mut h, mut hu) = (0.0, 0.0);
                for (i, w) in weights.iter().enumerate() {
                    h += w * node(i).0;
                    hu += w * node(i).1[0];
                }
                assert_eq!(transport_mean(&weights, node), (h, [hu / h]), "P{order}");
            }
        }
        // Dry ground has no velocity
        assert_eq!(transport_mean(&[0.5, 0.5], |_| (0.0, [0.0])), (0.0, [0.0]));
    }

    #[test]
    fn bracket_holds_at_the_ends() {
        let grid = [-0.9, -0.5, -0.1];
        assert_eq!(bracket(&grid, -1.0), (0, 0.0));
        assert_eq!(bracket(&grid, 0.0), (1, 1.0));
        let (j, a) = bracket(&grid, -0.3);
        assert_eq!(j, 1);
        assert!((a - 0.5).abs() < 1e-15);
    }
}
