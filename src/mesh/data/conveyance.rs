//! The depth that carries a tide over a bed the mesh cannot hold.
//!
//! # What a coarse bed has to keep
//!
//! An element of a few hundred metres over skerries covers shoals and channels
//! far finer than its nodes, and the depths its nodes are given stand for all
//! of them. [`Bathymetry2D::project`] keeps their volume, the mean depth. The
//! tide does not ask for the mean depth. Over a patch short beside its
//! wavelength (hundreds of kilometres) the rising surface stores next to
//! nothing, and the linear balance of a transport U = h u is
//!
//! ```text
//! ∂U/∂t = −g h ∇η,   ∇·U = 0     ⇒     ∇·(h ∇η) = 0:
//! ```
//!
//! the conduction of a current through a sheet whose conductivity is the depth
//! h(x, y). What the element has to keep is the sheet's *effective*
//! conductivity H, the constant depth that lets the same transport through
//! under the same slope of the surface: its conveyance.
//!
//! - H lies between the harmonic mean of h (shoals across the flow) and the
//!   arithmetic mean (channels along it). The volume's depth is the upper
//!   bound, so a bed that keeps the volume carries too much wherever it is
//!   rough.
//! - In two dimensions there is an exact answer. A transport without
//!   divergence, turned by 90°, is the gradient of a potential, and the
//!   potential obeys the same equation over the bed 1/h. So the conveyance of
//!   the bed c²/h is c²/H (Keller 1964; Dykhne 1971; Mendelson 1975), and a
//!   bed that looks the same as its own dual, with ln h scattered evenly about
//!   ln c in every direction, conveys exactly as the constant depth c: its
//!   *geometric* mean, however rough it is.
//!
//! The theorems are those of composite conductors and of flow through porous
//! rock (Matheron 1967). The effective depth of rotating shallow water over
//! small relief, and its bounds, are in Goldsmith & Esler (2021), worked out
//! for arrays of cylinders. Taking the duality as the rule by which a real bed
//! is put on a model's mesh is, as far as we could find (2026-12), new
//! (`docs/conveyance.md`, with the measurements).
//!
//! # The mean
//!
//! [`conveyance_depth`] is Bruggeman's (1935) effective medium in two
//! dimensions, the H for which
//!
//! ```text
//! ⟨(h − H)/(h + H)⟩ = 0,   that is   ⟨tanh(½ ln(h/H))⟩ = 0
//! ```
//!
//! over the area: every piece of bed is a disc in the medium the others make.
//! It has the exact properties, M[c²/h] = c²/M[h] and the geometric mean of a
//! bed symmetric in ln h; it lies between the harmonic and the arithmetic
//! mean; and it takes land as it is (h = 0). Few islands, a share φ of the
//! area, leave 1 − 2φ of the depth, and where land takes half the area or
//! more the water does not connect and M = 0 (one half is the percolation
//! threshold of a sheet that is its own dual). The rougher the bed, the more
//! the tanh is a sign and M the *median* depth.
//!
//! # The correction of a projected bed
//!
//! [`Bathymetry2D::restore_conveyance`] takes the projected bed p to the data
//! node by node, over the node's cell C_i: the share of its elements that its
//! quadrature weights stand for, the subcells of the wet/dry scheme
//! (`crate::solver::rhs`), of all the elements that meet at it.
//!
//! ```text
//! H_i = M[h]^(1−ρ) (p_i min(1, M[h]/M[p]))^ρ,
//! ρ   = 1 − var(ln h − ln p)/var(ln h)   (within [0, 1])
//! ```
//!
//! with the means and variances over C_i and depths under
//! [`LOG_DEPTH_FLOOR`] taken as it in the logarithms. ρ is the share of the
//! log-depth's variance that the polynomials hold. Where they hold the bed
//! (ρ = 1) the node keeps the projected depth, less what the scales below the
//! cell take from its conveyance; a fjord whose cross-section the nodes
//! resolve is not counted as roughness a second time. Where they hold nothing
//! of it (ρ = 0) the node takes the cell's conveyance depth, not a ripple of
//! the projection. A cell that is land for half its area or more takes the
//! median elevation of its data, so it is land and the coastline stays where
//! the data has it.
//!
//! - **Exact** for a bed in Q_N (away from its shoreline).
//! - **Order N + 1.** Both of its parts, 1 − M[h]/M[p] and the share 1 − ρ of
//!   the node's departure from its cell's mean, are of the size of the
//!   projection's own error in ln h over the cell.
//! - **Bounded:** no deeper than the projected depth or M[h], and within the
//!   data over the cell.
//!
//! # Slope bounds
//!
//! The bounds that σ-levels ask for ([`Bathymetry2D::smooth_element_slopes`],
//! [`Bathymetry2D::smooth_rx0`]) move water between two nodes until their
//! depths are close enough. Moved as *volume* ([`BedKeeps::Volume`], `Σ A h`
//! stays), every exchange raises `Σ A ln h`, since the logarithm is concave
//! and the two depths approach each other: each one adds conveyance, and
//! nothing takes it back. Over skerries, where most nodes are over the bound,
//! the bed ends up carrying 1.3 to 1.9 times what the data do at 500–750 m.
//!
//! The same exchanges of `ln h` would keep `Σ A ln h`, but a coast has
//! channels and trenches, where the conveyance is not the geometric mean:
//! a strait lost a third of it that way. Nor is a guess needed. The mesh holds
//! the bed that is to be bounded, so the tide over it can be computed, and
//! from that flow alone the error of any other bed (`super::tide_change`).
//! With [`BedKeeps::Conveyance`] the bound takes the bed within it on which a
//! tide changes least.
//!
//! # What it does not hold
//!
//! The conveyance is the linear, frictionless response of an isotropic patch.
//! Friction and the currents' own inertia weigh on shoals beyond it, rotation
//! gives a rough bed a Hall-like part (a channel between walls and the open
//! sea feel depths on either side of H, whose geometric mean is H), and a
//! channel or ridge the cell cuts lengthwise is not isotropic. The volume, and
//! with it the time to flush a basin, is no longer the data's.
//!
//! # References
//!
//! - Bruggeman (1935), Annalen der Physik 416, 636–664.
//! - Keller (1964), J. Math. Phys. 5, 548–549, doi:10.1063/1.1704146.
//! - Matheron (1967), *Éléments pour une théorie des milieux poreux*.
//! - Dykhne (1971), Sov. Phys. JETP 32, 63–65.
//! - Mendelson (1975), J. Appl. Phys. 46, 4740–4741, doi:10.1063/1.321549.
//! - Goldsmith & Esler (2021), J. Fluid Mech. 923, A24,
//!   doi:10.1017/jfm.2021.573.

use serde::{Deserialize, Serialize};

use super::bathymetry_2d::{Bathymetry2D, NodeGraph, bilinear_map, projection_subcells};
use crate::math::{exp, ln, pow};
use crate::mesh::Mesh2D;
use crate::operators::{DGOperators2D, GeometricFactors2D};
use crate::polynomial::{gauss_legendre_nodes_weights, lagrange_basis};
use crate::types::ElementIndex;

/// What a bed keeps of the data where the mesh, or a bound on its slopes,
/// cannot hold them (see `docs/conveyance.md`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BedKeeps {
    /// The water's volume: the mean depth.
    #[default]
    Volume,
    /// What the water carries under a given slope of the surface. A projected
    /// bed takes its data's conveyance, for an isotropic one the geometric
    /// mean of their depths ([`Bathymetry2D::restore_conveyance`]), and a
    /// bound on the bed's slopes the bed within it on which a tide changes
    /// least (`super::tide_change`).
    Conveyance,
}

/// The depth (m) the logarithms of [`Bathymetry2D::restore_conveyance`]
/// take for anything shallower, land included.
pub const LOG_DEPTH_FLOOR: f64 = 0.1;

/// The conveyance depth M of a patch: the constant depth that carries, under
/// the same slope of the surface, the transport the patch does. `samples` are
/// `(weight, depth)`, the weights the areas the depths stand for and land any
/// depth ≤ 0.
///
/// Bruggeman's two-dimensional mean, the root H of `Σ w (h − H)/(h + H) = 0`
/// (see the module docs); 0 where land takes half the area or more. Newton's
/// iteration in ln H inside the bracket the shallowest and the deepest water
/// give.
pub fn conveyance_depth(samples: impl Iterator<Item = (f64, f64)> + Clone) -> f64 {
    let (mut area, mut wet, mut log_sum) = (0.0, 0.0, 0.0);
    let (mut lo, mut hi) = (f64::INFINITY, 0.0_f64);
    for (w, h) in samples.clone() {
        area += w;
        if h > 0.0 {
            wet += w;
            log_sum += w * ln(h);
            lo = lo.min(h);
            hi = hi.max(h);
        }
    }
    // 1 − 2φ: what a uniform depth keeps with a share φ of land
    let connected = 2.0 * wet / area - 1.0;
    if connected.is_nan() || connected <= 0.0 {
        return 0.0;
    }
    // M grows with every depth, so it lies between those of a uniform bed of
    // the shallowest and of the deepest water
    lo *= connected;
    hi *= connected;
    let mut depth = (exp(log_sum / wet) * connected).clamp(lo, hi);
    for _ in 0..100 {
        let (mut residual, mut slope) = (0.0, 0.0);
        for (w, h) in samples.clone() {
            let t = if h > 0.0 {
                (h - depth) / (h + depth)
            } else {
                -1.0
            };
            residual += w * t;
            slope += w * (1.0 - t * t);
        }
        if residual > 0.0 {
            lo = depth;
        } else {
            hi = depth;
        }
        // d(residual)/d(ln H) = −slope/2
        let step = 2.0 * residual / slope;
        if step.abs() < 1e-14 {
            break;
        }
        let next = depth * exp(step);
        depth = if next > lo && next < hi {
            next
        } else if hi - lo <= 1e-15 * hi {
            break;
        } else {
            (lo * hi).sqrt()
        };
    }
    depth
}

/// What [`Bathymetry2D::restore_conveyance`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ConveyanceRestored {
    /// Global nodes (sets of coincident nodes) that took a corrected depth
    pub nodes: usize,
    /// ... that took their cell's median elevation, its water not connected
    pub land: usize,
    /// The mean over the corrected nodes, by area, of the share ρ of the
    /// log-depth's variance that the projected bed holds
    pub held: f64,
    /// Largest change of the bed (m)
    pub max_change: f64,
    /// The factor on the still water's volume, `Σ w J max(−B, 0)`
    pub volume: f64,
    /// The factor on the mesh's geometric mean depth, `exp(Σ w J ln h / Σ w J)`
    /// with depths under [`LOG_DEPTH_FLOOR`], land included, taken as it:
    /// about one over what the projected bed carried too much
    pub conveyance: f64,
}

/// One axis of a node's cell: a composite two-point Gauss rule over the
/// node's share of [−1, 1], with the element's Lagrange basis at its points.
struct CellAxis {
    points: Vec<f64>,
    weights: Vec<f64>,
    /// `[point × n_1d]`
    basis: Vec<f64>,
}

impl CellAxis {
    /// The axes of all the 1D nodes of an element, on pieces no longer than
    /// `1/pieces` of the element.
    fn all(ops: &DGOperators2D, pieces: usize) -> Vec<Self> {
        let (gauss_x, gauss_w) = gauss_legendre_nodes_weights(2);
        let mut start = -1.0;
        ops.weights_1d
            .iter()
            .map(|&width| {
                let m = ((0.5 * width * pieces as f64).ceil() as usize).max(1);
                let half = 0.5 * width / m as f64;
                let mut axis = Self {
                    points: Vec::with_capacity(2 * m),
                    weights: Vec::with_capacity(2 * m),
                    basis: vec![0.0; 2 * m * ops.n_1d],
                };
                for c in 0..m {
                    let centre = start + (2 * c + 1) as f64 * half;
                    for (&x, &w) in gauss_x.iter().zip(&gauss_w) {
                        axis.points.push(centre + half * x);
                        axis.weights.push(half * w);
                    }
                }
                for (&x, basis) in axis.points.iter().zip(axis.basis.chunks_mut(ops.n_1d)) {
                    lagrange_basis(&ops.nodes_1d, x, basis);
                }
                start += width;
                axis
            })
            .collect()
    }
}

/// A point of a node's cell.
#[derive(Clone, Copy)]
struct Sample {
    /// Its area, w J (m²)
    area: f64,
    /// The data's bed elevation (m)
    bed: f64,
    /// The projected bed's (m)
    projected: f64,
}

/// ln h of the bed elevation `bed`, floored at [`LOG_DEPTH_FLOOR`].
fn log_depth(bed: f64) -> f64 {
    ln((-bed).max(LOG_DEPTH_FLOOR))
}

/// The share of the variance of the data's ln h over a cell that the
/// projected bed holds, 1 − var(ln h − ln p)/var(ln h), within [0, 1].
fn held_share(cell: &[Sample]) -> f64 {
    let logs = |s: &Sample| {
        let data = log_depth(s.bed);
        [data, data - log_depth(s.projected)]
    };
    let (mut area, mut mean) = (0.0, [0.0; 2]);
    for s in cell {
        area += s.area;
        for (m, x) in mean.iter_mut().zip(logs(s)) {
            *m += s.area * x;
        }
    }
    let mean = mean.map(|m| m / area);
    let mut square = [0.0; 2];
    for s in cell {
        for ((q, x), m) in square.iter_mut().zip(logs(s)).zip(mean) {
            *q += s.area * (x - m) * (x - m);
        }
    }
    let [data, missed] = square;
    if data > 0.0 {
        (1.0 - missed / data).clamp(0.0, 1.0)
    } else {
        1.0
    }
}

/// The elevation with half of the cell's area on either side.
fn median_bed(cell: &mut [Sample]) -> f64 {
    cell.sort_unstable_by(|a, b| a.bed.total_cmp(&b.bed));
    let half = 0.5 * cell.iter().map(|s| s.area).sum::<f64>();
    let mut below = 0.0;
    for s in cell.iter() {
        below += s.area;
        if below >= half {
            return s.bed;
        }
    }
    cell.last().map_or(0.0, |s| s.bed)
}

impl Bathymetry2D {
    /// Give a bed projected from the data `f(x, y)` ([`Self::project`], with
    /// the same `f` and `resolution`) the data's conveyance in place of their
    /// volume, and recompute the gradients.
    ///
    /// Every node takes, over the cell its quadrature weights stand for,
    /// `H = M[h]^(1−ρ) (p min(1, M[h]/M[p]))^ρ` (see the module docs), with M
    /// the cell's [`conveyance_depth`], p the projected bed and ρ the share
    /// of the log-depth's variance p holds. A cell that is land for half its
    /// area or more takes the median elevation of its data. The correction is
    /// exact for beds in Q_N, keeps the projection's order N + 1 and its
    /// continuity (coincident nodes have one cell), and leaves every node
    /// within the data over its cell.
    ///
    /// The cell is integrated on pieces no longer than half the resolution
    /// (at most [`Self::MAX_PROJECTION_SUBCELLS`] across an element), with
    /// two Gauss points each and direction.
    pub fn restore_conveyance<F, R>(
        &mut self,
        mesh: &Mesh2D,
        ops: &DGOperators2D,
        geom: &GeometricFactors2D,
        f: F,
        resolution: R,
    ) -> ConveyanceRestored
    where
        F: Fn(f64, f64) -> f64,
        R: Fn(&[[f64; 2]; 4]) -> f64,
    {
        let n = ops.n_nodes;
        let n_1d = ops.n_1d;
        let graph = NodeGraph::new(mesh, ops, geom);
        let pieces: Vec<[usize; 2]> = ElementIndex::iter(mesh.n_elements)
            .map(|k| {
                let verts = mesh.element_vertices(k);
                projection_subcells(&verts, resolution(&verts))
            })
            .collect();
        let mut axes: Vec<Option<Vec<CellAxis>>> = Vec::new();
        axes.resize_with(Self::MAX_PROJECTION_SUBCELLS + 1, || None);
        for &m in pieces.iter().flatten() {
            axes[m].get_or_insert_with(|| CellAxis::all(ops, m));
        }

        // The still water's volume and the mean of ln h
        let water = |bed: &[f64]| -> [f64; 2] {
            let (mut area, mut volume, mut log) = (0.0, 0.0, 0.0);
            for (b, m) in bed.iter().zip(&geom.mass) {
                area += m;
                volume += m * (-b).max(0.0);
                log += m * log_depth(*b);
            }
            [volume, log / area]
        };
        let mut report = ConveyanceRestored::default();
        let projected = self.data.clone();
        let mut cell: Vec<Sample> = Vec::new();
        let mut held_area = [0.0; 2];
        for (g, range) in graph.first_member.windows(2).enumerate() {
            let members = &graph.members[range[0]..range[1]];
            cell.clear();
            // The data's range over the cell, with the node itself
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            for &member in members {
                let (k, i) = (ElementIndex::new(member / n), member % n);
                let verts = mesh.element_vertices(k);
                let [m_r, m_s] = pieces[k.as_usize()];
                let axis = |m: usize, node: usize| &axes[m].as_ref().expect("built above")[node];
                let (axis_r, axis_s) = (axis(m_r, i % n_1d), axis(m_s, i / n_1d));
                let nodal = &projected[k.as_usize() * n..][..n];
                for (b, &s) in axis_s.points.iter().enumerate() {
                    let basis_s = &axis_s.basis[b * n_1d..][..n_1d];
                    for (a, &r) in axis_r.points.iter().enumerate() {
                        let basis_r = &axis_r.basis[a * n_1d..][..n_1d];
                        let ([x, y], jac) = bilinear_map(&verts, r, s);
                        let at_point: f64 = nodal
                            .chunks(n_1d)
                            .zip(basis_s)
                            .map(|(row, l_s)| {
                                l_s * row.iter().zip(basis_r).map(|(b, l)| b * l).sum::<f64>()
                            })
                            .sum();
                        cell.push(Sample {
                            area: axis_r.weights[a] * axis_s.weights[b] * jac,
                            bed: f(x, y),
                            projected: at_point,
                        });
                    }
                }
                let [x, y] = mesh.reference_to_physical(k, ops.nodes_r[i], ops.nodes_s[i]);
                let at_node = f(x, y);
                lo = lo.min(at_node);
                hi = hi.max(at_node);
            }
            for s in &cell {
                lo = lo.min(s.bed);
                hi = hi.max(s.bed);
            }

            let old = projected[members[0]];
            let data = conveyance_depth(cell.iter().map(|s| (s.area, -s.bed)));
            let new = if data > 0.0 {
                let held = held_share(&cell);
                held_area[0] += graph.area[g];
                held_area[1] += graph.area[g] * held;
                report.nodes += 1;
                let of_projected = conveyance_depth(cell.iter().map(|s| (s.area, -s.projected)));
                let depth = if old < 0.0 && of_projected > 0.0 {
                    let kept = -old * (data / of_projected).min(1.0);
                    if held == 1.0 {
                        kept
                    } else {
                        data * pow(kept / data, held)
                    }
                } else {
                    data
                };
                (-depth).clamp(lo, hi)
            } else {
                report.land += 1;
                median_bed(&mut cell)
            };
            report.max_change = report.max_change.max((new - old).abs());
            for &member in members {
                self.data[member] = new;
            }
        }
        if held_area[0] > 0.0 {
            report.held = held_area[1] / held_area[0];
        }
        let ([v_old, log_old], [v_new, log_new]) = (water(&projected), water(&self.data));
        report.volume = v_new / v_old;
        report.conveyance = exp(log_new - log_old);
        self.compute_gradients(ops, geom);
        report
    }
}

#[cfg(test)]
mod tests {
    use super::super::bathymetry_2d::tests::{
        assert_continuous, distorted_mesh, nodal_error, setup,
    };
    use super::*;

    const TAU: f64 = std::f64::consts::TAU;

    fn depth_of(samples: &[(f64, f64)]) -> f64 {
        conveyance_depth(samples.iter().copied())
    }

    /// `n` samples with depths spread over `octuples` factors of eight about
    /// 10 m, from a small congruential generator.
    fn scattered(n: usize, octuples: f64, seed: u64) -> Vec<(f64, f64)> {
        let mut state = seed;
        let mut uniform = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        (0..n)
            .map(|_| {
                let x = uniform() - 0.4;
                (0.5 + uniform(), 10.0 * (octuples * x).exp2().powi(3))
            })
            .collect()
    }

    fn mean(samples: &[(f64, f64)], f: impl Fn(f64) -> f64) -> f64 {
        let area: f64 = samples.iter().map(|s| s.0).sum();
        samples.iter().map(|&(w, h)| w * f(h)).sum::<f64>() / area
    }

    #[test]
    fn a_uniform_bed_conveys_as_its_depth_and_islands_take_twice_their_area() {
        assert_eq!(depth_of(&[(2.0, 17.0), (1.0, 17.0)]), 17.0);
        for land in [0.01, 0.1, 0.3, 0.49] {
            let h = depth_of(&[(1.0 - land, 40.0), (land, 0.0)]);
            let expected = 40.0 * (1.0 - 2.0 * land);
            assert!((h - expected).abs() < 1e-12 * 40.0, "{land}: {h}");
            // Land is land however high
            assert_eq!(h, depth_of(&[(1.0 - land, 40.0), (land, -5.0)]));
        }
        // Half the area: the water does not connect
        for land in [0.5, 0.7, 1.0] {
            assert_eq!(depth_of(&[(1.0 - land, 40.0), (land, -5.0)]), 0.0);
        }
        assert_eq!(depth_of(&[]), 0.0);
    }

    /// M[c²/h] = c²/M[h] (Keller 1964), M[a h] = a M[h], and the harmonic
    /// and arithmetic means on either side.
    #[test]
    fn the_conveyance_depth_is_dual_and_between_the_wiener_bounds() {
        for (seed, octuples) in [(1, 0.2), (2, 1.0), (3, 3.0), (4, 6.0)] {
            let bed = scattered(200, octuples, seed);
            let h = depth_of(&bed);
            let map = |f: &dyn Fn(f64) -> f64| -> Vec<(f64, f64)> {
                bed.iter().map(|&(w, d)| (w, f(d))).collect()
            };
            let dual = depth_of(&map(&|d| 144.0 / d));
            assert!((dual * h / 144.0 - 1.0).abs() < 1e-12, "{dual} {h}");
            let scaled = depth_of(&map(&|d| 3.0 * d));
            assert!((scaled / (3.0 * h) - 1.0).abs() < 1e-12);
            let (arithmetic, harmonic) = (mean(&bed, |d| d), 1.0 / mean(&bed, |d| 1.0 / d));
            assert!(
                harmonic < h && h < arithmetic,
                "{harmonic} {h} {arithmetic}"
            );
        }
    }

    #[test]
    fn a_bed_symmetric_in_its_log_depth_conveys_as_its_geometric_mean() {
        // Pairs c eˣ, c e⁻ˣ of equal area, up to 400 times apart
        let bed: Vec<(f64, f64)> = (0..40)
            .flat_map(|i| {
                let (w, x) = (1.0 + (i % 7) as f64, 3.0 * (i as f64 / 39.0).powi(2));
                [(w, 12.0 * x.exp()), (w, 12.0 * (-x).exp())]
            })
            .collect();
        assert!((depth_of(&bed) / 12.0 - 1.0).abs() < 1e-12);
        assert!(mean(&bed, |h| h) > 25.0);

        // Gentle relief of any shape, to second order: h̄ (1 − σ²/2h̄²)
        let error = |size: f64| {
            let bed: Vec<(f64, f64)> = scattered(100, 1.0, 9)
                .iter()
                .map(|&(w, d)| (w, 30.0 + size * (d - 10.0)))
                .collect();
            let average = mean(&bed, |h| h);
            let variance = mean(&bed, |h| (h - average).powi(2));
            (depth_of(&bed) - average * (1.0 - 0.5 * variance / average.powi(2))).abs()
        };
        let (coarse, fine) = (error(0.1), error(0.05));
        assert!((coarse / fine).log2() > 2.7, "{coarse:e} {fine:e}");

        // The roughest beds convey as the median depth, not the geometric
        // mean (6 m here)
        let h = depth_of(&[(3.0, 3e-4), (4.0, 3.0), (3.0, 3e5)]);
        assert!((h / 3.0 - 1.0).abs() < 1e-3, "{h}");
    }

    /// The effective conductivity along x of a doubly periodic `n × n` sheet
    /// of conductivities `h`: ∇·(h (∇φ + e_x)) = 0 by finite volumes with
    /// harmonic means at the faces and conjugate gradients.
    fn sheet_conductivity(h: &[f64], n: usize) -> f64 {
        let face = |a: f64, b: f64| 2.0 * a * b / (a + b);
        let right = |i: usize| i / n * n + (i + 1) % n;
        let up = |i: usize| (i + n) % (n * n);
        let (east, north): (Vec<f64>, Vec<f64>) = (0..n * n)
            .map(|i| (face(h[i], h[right(i)]), face(h[i], h[up(i)])))
            .unzip();
        // A φ = Σ_faces h (φ_i − φ_j)
        let apply = |x: &[f64]| {
            let mut y = vec![0.0; n * n];
            for i in 0..n * n {
                for (g, j) in [(east[i], right(i)), (north[i], up(i))] {
                    let flux = g * (x[i] - x[j]);
                    y[i] += flux;
                    y[j] -= flux;
                }
            }
            y
        };
        let mut residual = vec![0.0; n * n];
        for i in 0..n * n {
            residual[i] += east[i];
            residual[right(i)] -= east[i];
        }
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        let mut phi = vec![0.0; n * n];
        let mut direction = residual.clone();
        let mut rr = dot(&residual, &residual);
        let start = rr;
        for _ in 0..10 * n * n {
            if rr <= 1e-20 * start {
                break;
            }
            let ad = apply(&direction);
            let alpha = rr / dot(&direction, &ad);
            for i in 0..n * n {
                phi[i] += alpha * direction[i];
                residual[i] -= alpha * ad[i];
            }
            let new = dot(&residual, &residual);
            for i in 0..n * n {
                direction[i] = residual[i] + new / rr * direction[i];
            }
            rr = new;
        }
        (0..n * n)
            .map(|i| east[i] * (1.0 + phi[right(i)] - phi[i]))
            .sum::<f64>()
            / (n * n) as f64
    }

    /// The mean against the sheet itself: exactly the geometric mean over an
    /// egg carton of depths (its own dual), and Bruggeman's close by over
    /// scattered shoals, where the mean depth is far off.
    #[test]
    fn the_conveyance_depth_is_a_sheets_conductivity() {
        let all = |h: &[f64]| -> Vec<(f64, f64)> { h.iter().map(|&d| (1.0, d)).collect() };
        let n = 48;
        let carton: Vec<f64> = (0..n * n)
            .map(|i| {
                let at = |c: usize| (TAU * (c as f64 + 0.5) / n as f64).sin();
                20.0 * (1.5 * at(i % n) * at(i / n)).exp()
            })
            .collect();
        let sheet = sheet_conductivity(&carton, n);
        let mean_depth = mean(&all(&carton), |h| h);
        println!(
            "egg carton: sheet {sheet:.3} m, M {:.3} m, mean depth {mean_depth:.3} m",
            depth_of(&all(&carton))
        );
        assert!((sheet / 20.0 - 1.0).abs() < 5e-3, "{sheet}");
        assert!((depth_of(&all(&carton)) / 20.0 - 1.0).abs() < 1e-12);
        assert!(mean_depth > 1.25 * 20.0);

        // A quarter of the area in 3 m shoals of 3 × 3 cells in 45 m of water
        let blocks = 20;
        let shoal: Vec<bool> = scattered(blocks * blocks, 1.0, 5)
            .iter()
            .map(|s| s.0 < 0.75)
            .collect();
        let n = 3 * blocks;
        let shoals: Vec<f64> = (0..n * n)
            .map(|i| {
                if shoal[i / n / 3 * blocks + i % n / 3] {
                    3.0
                } else {
                    45.0
                }
            })
            .collect();
        let sheet = sheet_conductivity(&shoals, n);
        let (m, mean_depth) = (depth_of(&all(&shoals)), mean(&all(&shoals), |h| h));
        println!("shoals: sheet {sheet:.2} m, M {m:.2} m, mean depth {mean_depth:.2} m");
        assert!((m / sheet - 1.0).abs() < 0.1, "{m} {sheet}");
        assert!(mean_depth > 1.3 * sheet, "{mean_depth} {sheet}");
    }

    #[test]
    fn a_bed_the_elements_hold_is_left_alone() {
        // Q_N on distorted quadrilaterals, 10–40 m deep
        for order in 1..=3 {
            let (mesh, ops, geom) = setup(distorted_mesh(3), order);
            let f = |x: f64, y: f64| {
                -20.0 - 8.0 * x
                    + 5.0 * y
                    + 6.0
                        * (0..=order)
                            .map(|a| x.powi(a as i32) * (-y).powi((order - a) as i32))
                            .sum::<f64>()
            };
            let mut bed = Bathymetry2D::project(&mesh, &ops, &geom, f, |_| 0.05);
            let report = bed.restore_conveyance(&mesh, &ops, &geom, f, |_| 0.05);
            let error = nodal_error(&bed, &mesh, &ops, f);
            assert!(error < 1e-10, "N = {order}: {error:e}");
            assert!((report.held - 1.0).abs() < 1e-12, "{report:?}");
            assert_eq!(report.land, 0);
        }
        // A plane beach: the shoreline stays, land and water
        let beach = |x: f64, y: f64| 12.0 * x + 3.0 * y - 7.0;
        let (mesh, ops, geom) = setup(Mesh2D::uniform_rectangle(0.0, 1.0, 0.0, 1.0, 4, 4), 2);
        let mut bed = Bathymetry2D::project(&mesh, &ops, &geom, beach, |_| 0.05);
        let report = bed.restore_conveyance(&mesh, &ops, &geom, beach, |_| 0.05);
        assert!(report.land > 0);
        for (node, &b) in bed.data.iter().enumerate() {
            let k = ElementIndex::new(node / ops.n_nodes);
            let i = node % ops.n_nodes;
            let [x, y] = mesh.reference_to_physical(k, ops.nodes_r[i], ops.nodes_s[i]);
            // Nodes on the domain's edge have one-sided cells, whose median
            // is off the node by a fraction of the cell's own relief
            let interior = [x, y].iter().all(|c| (1e-9..=1.0 - 1e-9).contains(c));
            let tolerance = if interior { 0.1 } else { 0.5 };
            let exact = beach(x, y);
            assert!((b - exact).abs() < tolerance, "({x}, {y}): {b} {exact}");
            if interior && exact.abs() > 0.1 {
                assert_eq!(b < 0.0, exact < 0.0, "({x}, {y}): {b} {exact}");
            }
        }
    }

    #[test]
    fn restoring_the_conveyance_keeps_the_projections_order() {
        let f = |x: f64, y: f64| -40.0 + 10.0 * (3.0 * x + 1.0).sin() * (2.0 * y - 0.5).cos();
        for order in 1..=3 {
            let errors: Vec<[f64; 2]> = [4, 8, 16]
                .iter()
                .map(|&n| {
                    let (mesh, ops, geom) = setup(distorted_mesh(n), order);
                    let resolution = 0.25 / n as f64;
                    let mut bed = Bathymetry2D::project(&mesh, &ops, &geom, f, |_| resolution);
                    let projected = nodal_error(&bed, &mesh, &ops, f);
                    bed.restore_conveyance(&mesh, &ops, &geom, f, |_| resolution);
                    [projected, nodal_error(&bed, &mesh, &ops, f)]
                })
                .collect();
            println!("N = {order}: projected, restored {errors:?}");
            assert!(
                errors
                    .iter()
                    .all(|[projected, restored]| restored < &(1.1 * projected)),
                "N = {order}: {errors:?}"
            );
            let rate = (errors[1][1] / errors[2][1]).log2();
            assert!(rate > order as f64 + 0.9, "N = {order}: rate {rate:.2}");
        }
    }

    #[test]
    fn an_unresolved_bed_takes_its_conveyance_and_not_its_mean_depth() {
        // An egg carton of ln h, 1/12 long, on periodic elements of 1/4: the
        // nodes' cells hold whole periods (the corners' one, the centres' two)
        let f =
            |x: f64, y: f64| -20.0 * (1.5 * (12.0 * TAU * x).sin() * (12.0 * TAU * y).sin()).exp();
        let (mesh, ops, geom) = setup(Mesh2D::uniform_periodic(0.0, 1.0, 0.0, 1.0, 4, 4), 2);
        let projected = Bathymetry2D::project(&mesh, &ops, &geom, f, |_| 0.01);
        let mut bed = projected.clone();
        let report = bed.restore_conveyance(&mesh, &ops, &geom, f, |_| 0.01);
        let range = |b: &Bathymetry2D| {
            b.data
                .iter()
                .fold([f64::MAX, 0.0_f64], |[lo, hi], v| [lo.min(-v), hi.max(-v)])
        };
        let ([p_lo, p_hi], [lo, hi]) = (range(&projected), range(&bed));
        println!("projected {p_lo:.2}–{p_hi:.2} m, restored {lo:.3}–{hi:.3} m, {report:?}");
        // The mean depth is ⟨exp(1.5 sin sin)⟩ = 1.31 times the conveyance's
        assert!((report.volume - 20.0 / 26.25).abs() < 5e-3, "{report:?}");
        assert!(report.conveyance < report.volume * 1.05, "{report:?}");
        assert!(p_lo > 1.1 * 20.0);
        assert!(lo > 0.995 * 20.0 && hi < 1.005 * 20.0);
        assert!(report.held < 0.05, "{report:?}");
        assert_continuous(&bed, &mesh, &ops, 2);
        let mut fresh = bed.clone();
        fresh.compute_gradients(&ops, &geom);
        assert_eq!(fresh.gradient_x, bed.gradient_x);
    }

    #[test]
    fn a_cell_that_is_mostly_land_is_land() {
        // A cliff coast at x = 0.6: land at +5 m east of it, 60 m of water
        // west. The projection leaves nodes well under water whose cells are
        // mostly land
        let coast = 0.6;
        let f = |x: f64, _: f64| if x > coast { 5.0 } else { -60.0 };
        let (mesh, ops, geom) = setup(Mesh2D::uniform_rectangle(0.0, 1.0, 0.0, 1.0, 4, 4), 2);
        let projected = Bathymetry2D::project(&mesh, &ops, &geom, f, |_| 0.01);
        let mut bed = projected.clone();
        let report = bed.restore_conveyance(&mesh, &ops, &geom, f, |_| 0.01);
        assert!(report.land > 0, "{report:?}");
        assert_continuous(&bed, &mesh, &ops, 2);
        for (node, (&b, &p)) in bed.data.iter().zip(&projected.data).enumerate() {
            let k = ElementIndex::new(node / ops.n_nodes);
            let i = node % ops.n_nodes;
            let [x, _] = mesh.reference_to_physical(k, ops.nodes_r[i], ops.nodes_s[i]);
            // Cells: element centres ± 1/12, element edges ± 1/24
            let centre = (4.0 * x).fract() > 0.25 && (4.0 * x).fract() < 0.75;
            let half = if centre { 1.0 / 12.0 } else { 1.0 / 24.0 };
            let land = ((x + half - coast) / (2.0 * half)).clamp(0.0, 1.0);
            assert!((-60.0..=5.0).contains(&b), "{x}: {b}");
            assert_eq!(
                b >= 0.0,
                land >= 0.5,
                "{x}: {b} (projected {p}), land {land}"
            );
            if land >= 0.5 {
                assert_eq!(b, 5.0);
            }
        }
        let wet_land = projected
            .data
            .iter()
            .zip(&bed.data)
            .any(|(&p, &b)| p < -5.0 && b == 5.0);
        assert!(wet_land, "the projection had no such node");
    }
}
