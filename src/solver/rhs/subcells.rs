//! The GLL subcells of a quadrilateral element, shared by the 2D wet/dry
//! scheme and the 3D layers that must move the same water.
//!
//! In `SWEFormulation2D::WetDry` an element with a shallow node replaces its
//! volume term by a finite-volume update on the GLL subcells, per GLL line
//! and in both directions (see `swe_2d_split_form`): along a line of nodes
//! `0..n₁`, subcell `a` has width `w_a` (the GLL weight) and exchanges the
//! flux `F̂_{a+½}` with subcell `a + 1` through an interface whose
//! contravariant direction `m_{a+½}` is the telescoping sum of the
//! flux-differencing metric ([`telescoped_interfaces`]). The element's
//! nodal mass rate is then
//!
//! ```text
//!     J_i dh_i/dt = −Σ_dir (F̂_{a+½} − F̂_{a−½}) / w_a  − (face terms),
//! ```
//!
//! with the end "interfaces" the node's own physical flux, which the surface
//! term replaces by `F*`. The 3D layers of such an element carry their
//! volume, tracers and momentum through the same interfaces
//! ([`crate::solver::rhs::LayerTransport`]), so that their column sums are
//! the 2D update node by node.
//!
//! Interfaces are numbered per element as `slot = (dir · n₁ + line) · (n₁ − 1)
//! + a` for the interface between nodes `a` and `a + 1` of `line` in
//! direction `dir` (0: r-lines, nodes `line · n₁ + a`; 1: s-lines, nodes
//! `a · n₁ + line`).

use crate::mesh::Mesh2D;
use crate::operators::{DGOperators2D, GeometricFactors2D};
use crate::solver::rhs::swe_2d_split_form::{SWESide2D, reconstruct_subcell_bed};
use crate::types::ElementIndex;

/// Number of interior subcell interfaces of an element with `n_1d` nodes per
/// direction: `n₁ − 1` per line, `n₁` lines, two directions.
#[inline]
pub fn subcell_interfaces(n_1d: usize) -> usize {
    2 * n_1d * (n_1d - 1)
}

/// Slot of the interface between nodes `a` and `a + 1` of `line` in
/// direction `dir` (see the module docs).
#[inline]
pub fn subcell_slot(n_1d: usize, dir: usize, line: usize, a: usize) -> usize {
    (dir * n_1d + line) * (n_1d - 1) + a
}

/// Node of position `a` on `line` in direction `dir`.
#[inline]
pub fn line_node(n_1d: usize, dir: usize, line: usize, a: usize) -> usize {
    if dir == 0 {
        line * n_1d + a
    } else {
        a * n_1d + line
    }
}

/// The subcell interface directions of one line (`n₁ + 1` values into `out`)
/// from the contravariant vectors `metric` of the line's direction at its
/// nodes: `out[0]` and `out[n₁]` are the end nodes' own, and
/// `out[a + 1] = Σ_{b ≤ a} Σ_{c≠b} 2 w_b D_bc ½(Ja_b + Ja_c)` (the telescoping
/// sum of the flux-differencing metric, so the subcell update is the split
/// form's on constant states; by summation by parts its last step lands on
/// the end node's metric). On an affine element every interface takes the
/// one metric.
#[inline]
pub fn telescoped_interfaces(
    w: &[f64],
    d1: &[f64],
    metric: &[(f64, f64)],
    affine: bool,
    out: &mut [(f64, f64)],
) {
    let n1 = w.len();
    if affine {
        out[..=n1].fill(metric[0]);
        return;
    }
    out[0] = metric[0];
    // From zero: the summation-by-parts boundary term makes the first step
    // the first node's metric
    let mut m = (0.0, 0.0);
    for a in 0..n1 - 1 {
        for c in (0..n1).filter(|&c| c != a) {
            let q2 = 2.0 * w[a] * d1[a * n1 + c];
            m.0 += q2 * 0.5 * (metric[a].0 + metric[c].0);
            m.1 += q2 * 0.5 * (metric[a].1 + metric[c].1);
        }
        out[a + 1] = m;
    }
    out[n1] = metric[n1 - 1];
}

/// The contravariant vectors of direction `dir` (`J∇r` on r-lines, `J∇s` on
/// s-lines) at the nodes of `line` of element `k` into `metric` (`n₁`
/// values), as the 2D wet/dry kernel takes them; returns whether the element
/// is affine (one metric).
pub fn line_metric(
    ops: &DGOperators2D,
    geom: &GeometricFactors2D,
    k: usize,
    dir: usize,
    line: usize,
    metric: &mut [(f64, f64)],
) -> bool {
    let n1 = ops.n_1d;
    for (a, m) in metric[..n1].iter_mut().enumerate() {
        *m = node_metric(geom, k, dir, line_node(n1, dir, line, a));
    }
    geom.element_geometry(k).affine
}

/// The contravariant vector of direction `dir` at node `node` of element
/// `k` ([`line_metric`]'s): the element's one on an affine element.
#[inline]
pub fn node_metric(geom: &GeometricFactors2D, k: usize, dir: usize, node: usize) -> (f64, f64) {
    let element = geom.element_geometry(k);
    let (r, s) = if element.affine {
        element.metric.contravariant()
    } else {
        geom.contravariant(k, node)
    };
    if dir == 0 { r } else { s }
}

/// The lines of an element on the subcells that keep the flux differencing
/// (`SubcellReconstruction::BedOnShallowLines`): bit `dir · n₁ + line` is set
/// where every node of that line is at least `subcell_depth` deep. `depth(i)`
/// is node `i`'s.
///
/// A shallow node puts its element on the subcells, but only the two lines
/// through it need them, a dry node's as well: every node of the other
/// lines holds the subcell depth of water, which the flux differencing does
/// not empty. On those the 2D kernel keeps its volume term, and passes the
/// pairs' water on through the cuts between them ([`add_pair_fluxes`]), so
/// the layers of a 3D model still move through adjacent interfaces. The
/// force and the step's bound of that model read the same lines here
/// ([`crate::solver::rhs::baroclinic`]).
pub fn deep_lines(n_1d: usize, depth: impl Fn(usize) -> f64, subcell_depth: f64) -> u32 {
    debug_assert!(2 * n_1d <= u32::BITS as usize);
    let mut lines = 0;
    for dir in 0..2 {
        for line in 0..n_1d {
            if (0..n_1d).all(|a| depth(line_node(n_1d, dir, line, a)) >= subcell_depth) {
                lines |= 1 << (dir * n_1d + line);
            }
        }
    }
    lines
}

/// Whether [`deep_lines`]' `lines` hold `line` along `dir`.
#[inline]
pub fn is_deep_line(lines: u32, n_1d: usize, dir: usize, line: usize) -> bool {
    lines >> (dir * n_1d + line) & 1 == 1
}

/// The flux differencing of one GLL line as fluxes through its cuts: pair
/// `(a, b)`, `a < b`, moves `2 w_a D_ab F#_ab` from `a` to `b`, and that
/// water passes every cut from `a` through `b − 1`. Adds each pair's to the
/// `n₁ − 1` cuts in `out`, with `pair(a, b)` the two-point flux `F#_ab` along
/// the pair's mean metric.
///
/// By summation by parts (`w_a D_ab = −w_b D_ba` off the diagonal) the cuts'
/// divergence `(out[a] − out[a − 1]) / w_a` is the flux differencing's
/// `Σ_b 2 D_ab F#_ab` at every node, less the end nodes' own flux, which the
/// surface term replaces.
#[inline]
pub fn add_pair_fluxes(
    w: &[f64],
    d1: &[f64],
    mut pair: impl FnMut(usize, usize) -> f64,
    out: &mut [f64],
) {
    let n1 = w.len();
    for a in 0..n1 {
        for b in a + 1..n1 {
            let through = 2.0 * w[a] * d1[a * n1 + b] * pair(a, b);
            for cut in &mut out[a..b] {
                *cut += through;
            }
        }
    }
}

/// Whether the 2D wet/dry kernel moves an element whose columns are
/// `depths` deep on its GLL subcells: one of them shallower than its
/// `subcell_depth` (`SWE2DRhsConfig::subcells`; `f64::NEG_INFINITY` for a
/// formulation without subcells). A 3D model's layers move through the
/// subcell interfaces of such an element with their shares of the
/// barotropic flux (`LayerTransport::subcell_elements`), and the force and
/// the step's bound treat it as a shore element
/// ([`crate::solver::rhs::baroclinic`]).
pub fn on_subcells(depths: impl IntoIterator<Item = f64>, subcell_depth: f64) -> bool {
    depths.into_iter().any(|depth| depth < subcell_depth)
}

/// The first interior node of the neighbour across `face` of element `k` on
/// the GLL line through its face node `fi`, as `(element · n_nodes + node)`,
/// and its distance from the face in `k`'s reference coordinate: the outer
/// neighbour of the end subcell's reconstruction in the 2D wet/dry kernel.
/// `None` at a boundary.
pub fn outer_neighbour(
    mesh: &Mesh2D,
    ops: &DGOperators2D,
    geom: &GeometricFactors2D,
    k: usize,
    face: usize,
    fi: usize,
) -> Option<(usize, f64)> {
    let n1 = ops.n_1d;
    // Element height normal to a face at a face node, in physical units / 2
    let height = |e: usize, f: usize, fi: usize, node: usize| {
        let element = geom.element_geometry(e);
        if element.affine {
            element.metric.det_j / element.faces[f].1
        } else {
            geom.jacobian(e, node) / geom.surface_jacobian(e, f, fi)
        }
    };
    mesh.neighbor(ElementIndex::new(k), face).map(|nb| {
        let nb_node = ops.face_nodes[nb.face][n1 - 1 - fi];
        // One node into the neighbour, normal to its face
        let inner = match nb.face {
            0 => nb_node + n1,
            1 => nb_node - 1,
            2 => nb_node - n1,
            _ => nb_node + 1,
        };
        let own_node = ops.face_nodes[face][fi];
        let distance = (ops.nodes_1d[1] - ops.nodes_1d[0])
            * height(nb.element, nb.face, n1 - 1 - fi, nb_node)
            / height(k, face, fi, own_node);
        (nb.element * ops.n_nodes + inner, distance)
    })
}

/// The depth of water on each side of every interior subcell interface of
/// element `k` that the 2D wet/dry kernel's mass flux moves with that
/// side's velocity where its subcells are first order in the departure from
/// rest ([`crate::solver::rhs::SubcellReconstruction::Bed`]):
/// `out[slot] = [h*_a, h*_b]` for the interface between the line's nodes `a`
/// and `a + 1`.
///
/// The kernel gives every subcell its node's free surface and velocity over
/// a bed with the limited slope of the nodes' beds
/// ([`reconstruct_subcell_bed`]), and takes the hydrostatic reconstruction
/// of the two face states at the interface (Audusse et al. 2004),
/// `h* = max(0, η − max(B_a, B_b))` with the two face beds. Its HLL mass
/// flux is then, for a small departure from rest,
///
/// ```text
///     F̂ = m·½(h*_a u_a + h*_b u_b) − ½ |m| √(g h*) (η_b − η_a),
/// ```
///
/// linear in the two nodes' velocities and free surfaces. The depths here
/// are the `h*` of that flux, at the free surface `eta` over the bed `bed`
/// (`[element][node]`, the whole mesh: an end subcell's slope reads the
/// neighbour element's first node), zero for a side the kernel takes as dry
/// (at or below `h_min`). At rest the two sides' are equal: the smaller of
/// the two face depths, zero beside a dry node.
#[allow(clippy::too_many_arguments)]
pub fn interface_depths(
    mesh: &Mesh2D,
    ops: &DGOperators2D,
    geom: &GeometricFactors2D,
    k: usize,
    eta: &[f64],
    bed: &[f64],
    h_min: f64,
    out: &mut [[f64; 2]],
) {
    let (n1, nn) = (ops.n_1d, ops.n_nodes);
    let mut nodes = [SWESide2D::default(); MAX_LINE];
    for dir in 0..2 {
        for line in 0..n1 {
            // Line ends on faces 3/1 (r-lines) and 0/2 (s-lines); faces 2
            // and 3 list their nodes in reverse
            let (rev, fwd) = (n1 - 1 - line, line);
            let ends = if dir == 0 {
                [(3, rev), (1, fwd)]
            } else {
                [(0, fwd), (2, rev)]
            }
            .map(|(face, fi)| {
                outer_neighbour(mesh, ops, geom, k, face, fi)
                    .map(|(flat, distance)| (side_at_rest(eta, bed, flat), distance))
            });
            for (a, node) in nodes[..n1].iter_mut().enumerate() {
                *node = side_at_rest(eta, bed, k * nn + line_node(n1, dir, line, a));
            }
            let first = subcell_slot(n1, dir, line, 0);
            line_interface_depths(
                &ops.weights_1d,
                &ops.nodes_1d,
                &nodes[..n1],
                ends,
                h_min,
                &mut out[first..first + n1 - 1],
            );
        }
    }
}

/// Most nodes of a GLL line in [`line_interface_depths`]'s stack buffer.
const MAX_LINE: usize = 16;

/// The column `flat` at rest as the 2D kernel's subcells read it: its depth
/// under the free surface `eta` over the bed `bed`, no velocity.
#[inline]
pub fn side_at_rest(eta: &[f64], bed: &[f64], flat: usize) -> SWESide2D {
    SWESide2D {
        h: eta[flat] - bed[flat],
        u: 0.0,
        v: 0.0,
        b: bed[flat],
    }
}

/// [`interface_depths`] of one GLL line: `out[a] = [h*_a, h*_b]` for the
/// interface between its nodes `a` and `a + 1`, from the line's nodes at
/// rest `nodes` ([`side_at_rest`]; `w.len()` of them, on the GLL nodes `xi`
/// with the weights `w`) and its end subcells' outer slope neighbours
/// `ends` (the neighbour element's first node on the line and its distance
/// from the face, [`outer_neighbour`]; `None` at a boundary, where the end
/// subcell is flat). A device's kernel calls it too: the depths of a line
/// are the same bits everywhere.
#[inline]
pub fn line_interface_depths(
    w: &[f64],
    xi: &[f64],
    nodes: &[SWESide2D],
    ends: [Option<(SWESide2D, f64)>; 2],
    h_min: f64,
    out: &mut [[f64; 2]],
) {
    let n1 = w.len();
    let mut faces = [(SWESide2D::default(), SWESide2D::default()); MAX_LINE];
    let mut x_left = -1.0;
    for a in 0..n1 {
        let q = nodes[a];
        let x_right = x_left + w[a];
        let left = if a > 0 {
            Some((nodes[a - 1], xi[a - 1]))
        } else {
            ends[0].map(|(side, d)| (side, -1.0 - d))
        };
        let right = if a + 1 < n1 {
            Some((nodes[a + 1], xi[a + 1]))
        } else {
            ends[1].map(|(side, d)| (side, 1.0 + d))
        };
        faces[a] = match (left, right) {
            (Some((l, x_l)), Some((r, x_r))) => {
                reconstruct_subcell_bed([l, q, r], [x_l, xi[a], x_r], (x_left, x_right))
            }
            _ => (q, q),
        };
        x_left = x_right;
    }
    for a in 0..n1 - 1 {
        let (q_a, q_b) = (faces[a].1, faces[a + 1].0);
        let b_face = q_a.b.max(q_b.b);
        let star = |q: SWESide2D| (q.h + q.b - b_face).max(0.0);
        let (h_a, h_b) = (star(q_a), star(q_b));
        let closed = h_a <= h_min && h_b <= h_min;
        let carried = |q: SWESide2D, h_star: f64| {
            if closed || q.h <= h_min || h_star <= h_min {
                0.0
            } else {
                h_star
            }
        };
        out[a] = [carried(q_a, h_a), carried(q_b, h_b)];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slots_cover_every_interface_once() {
        for n1 in 2..=5 {
            let mut seen = vec![false; subcell_interfaces(n1)];
            for dir in 0..2 {
                for line in 0..n1 {
                    for a in 0..n1 - 1 {
                        let slot = subcell_slot(n1, dir, line, a);
                        assert!(!seen[slot]);
                        seen[slot] = true;
                    }
                }
            }
            assert!(seen.iter().all(|&s| s));
        }
    }

    /// On an affine element every interface is the element's metric; on a
    /// general quadrilateral the ends are the end nodes' and the interior
    /// interfaces telescope (the last step lands on the end metric, the
    /// discrete metric identity of the averaged form).
    #[test]
    fn telescoped_interfaces_end_on_the_line_metric() {
        let mesh = Mesh2D::uniform_rectangle(0.0, 2.0, 0.0, 1.0, 2, 1);
        let ops = DGOperators2D::new(3);
        let geom = GeometricFactors2D::compute(&mesh, &ops);
        let n1 = ops.n_1d;
        let mut metric = vec![(0.0, 0.0); n1];
        let mut out = vec![(0.0, 0.0); n1 + 1];
        assert!(line_metric(&ops, &geom, 0, 0, 1, &mut metric));
        telescoped_interfaces(
            &ops.weights_1d,
            &ops.dr_1d_row_major,
            &metric,
            true,
            &mut out,
        );
        assert!(out.iter().all(|&m| m == metric[0]));
        // The general formula on the same constant metric telescopes to it
        telescoped_interfaces(
            &ops.weights_1d,
            &ops.dr_1d_row_major,
            &metric,
            false,
            &mut out,
        );
        for m in &out {
            assert!((m.0 - metric[0].0).abs() < 1e-13 && (m.1 - metric[0].1).abs() < 1e-13);
        }
    }
}
