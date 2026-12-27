//! Layer volume transport of the 3D stages, consistent with the barotropic mode.
//!
//! # Formulation
//!
//! In σ-coordinates the volume of layer `l` obeys
//!
//! ```text
//!     ∂H_z,l/∂t + ∇·Q_l + Ω_{l+1/2} − Ω_{l−1/2} = 0,    H_z,l = D·Δσ_l,
//! ```
//!
//! with `Q_l` the horizontal transport of the layer (m²/s) and `Ω` the volume
//! flux through the σ-surfaces (m/s). A tracer `C` is advected with the same
//! fluxes, `∂(H_z C)/∂t = −∇·(Q C) − δ(Ω C)`. Constant `C` stays constant, and
//! the inventory `Σ H_z C` is conserved, only if the fluxes that move the
//! tracer are exactly the fluxes that move the water (Shchepetkin &
//! McWilliams 2005, §3; ROMS `set_depth`/`omega`).
//!
//! Under mode splitting the free surface is moved by the barotropic pass:
//! `η̄ − ηⁿ = −Δt·∇·DU_avg2` ([`crate::time::BarotropicTransport`]). The layer
//! transports of every 3D stage are therefore built as (ROMS `set_massflux`,
//! corrector step):
//!
//! 1. `Q_l = H_z,l u_l` at the nodes, and the central average
//!    `{{Q_l}}·n` at the element faces (at open boundaries the interior's
//!    `Q_l·n`, at walls none; [`crate::solver::rhs::boundary_3d`]);
//! 2. corrected by the layer's share of the difference to the barotropic
//!    transport, `Q_l += Δσ_l (DU_avg2 − Σ_m Q_m)` at the nodes and on the
//!    faces, so that `Σ_l Q_l = DU_avg2` exactly. The dissipative part of the
//!    2D face flux is shared out the same way;
//! 3. `Ω` integrated up from the bed, with the layer's share of the barotropic
//!    `∂η/∂t` and its volume source `s_l` from rivers ([`crate::source::river`]):
//!    `Ω_{l+1/2} = Ω_{l−1/2} − ∇·Q_l − Δσ_l ∂η/∂t + s_l`.
//!
//! The DG divergence ([`transport_divergence_element`]) is linear in the nodal
//! transport and the face flux, and its volume term takes the 2D module's
//! metric form ([`MetricForm`]: on general quadrilaterals its averaged
//! metric is a different operator from the conservative form's), so
//! `Σ_l ∇·Q_l = ∇·DU_avg2 = Σ_l s_l − ∂η/∂t`
//! and `Ω` at the surface vanishes to round-off. That holds wherever the barotropic pass
//! keeps the nodal identity and its 2D module has no mass source of its own.
//!
//! **Volume sources.** Whatever `Ω` leaves at the surface is water that no
//! transport carried: the 2D module's own mass sources (a nesting band or
//! sponge relaxing the level, `SourceTerm2D::changes_mass`), and in the
//! elements described below the nodal residual of the pass. The layers take
//! it as a volume source in proportion to `Δσ_l`, which closes `Ω`
//! ([`LayerTransport::volume_source`]), and the tracers get that water at
//! the concentration it joins ([`LayerTransport::add_volume_sources`]), so it
//! changes no concentration. Without that term a relaxed level thickened the
//! layers with no tracer in the water: at Mausund a uniform 10 °C fell to
//! 8.5 °C within an hour (TODO P1.3).
//!
//! **Wetting and drying.** `WetDry` elements with a shallow node move their
//! mass on GLL subcells instead (finite volumes with Audusse et al.'s
//! hydrostatic reconstruction, which closes the interface to a dry bank;
//! [`crate::solver::rhs::subcells`]). The pass reports and averages the mass
//! flux through every subcell interface, and in the elements it moved on
//! the subcells throughout, the layers move through the same interfaces
//! ([`LayerTransport::compute`], [`subcell_divergence_element`]): between
//! two columns that are not thin with their own transports, corrected to
//! the barotropic flux as at the element's faces
//! ([`subcell_layer_fluxes`]), beside a thin one with their shares of that
//! flux. So the nodal identity holds there too, and a dry bank passes no
//! layer volume. A thin column exchanges no baroclinic transport, through
//! interfaces or across faces, as the pressure gradient exerts no force
//! between thin columns (as ROMS masks its wet–dry cells). Where the pass
//! keeps only element balances
//! (an element that switched to the subcells during the step, or one the
//! positivity limiter changed, see `BarotropicTransport`), the surface
//! residual is such a volume source too. Besides the element's true source
//! it integrates to zero over the element (the element balance): it is
//! water the pass moved between the element's nodes by no flux it reported.
//! The nodes that lose it lose it at their own concentration, and the nodes
//! that gain it gain it at the mean concentration of what the others lost,
//! level by level ([`LayerTransport::add_volume_sources`]): every layer's
//! continuity holds node by node, a constant tracer stays constant, the
//! element's inventory is kept, and each node's new value is a mean of
//! values the element held.
//!
//! [`apply_tracer_transport_3d`] then advects a tracer with these fluxes in
//! inventory form: in split form within the elements
//! ([`advective_divergence_element`], which the 3D model's energy balance
//! over sloping σ-levels needs; on the subcell interfaces of a subcell
//! element the donor's value beside a thin column, and between two columns
//! that are not thin the donor's with half the jump that the reference
//! stratification supports, [`supported_interface_value`]; along its routes
//! the central one, with the hops into another level limited by
//! [`hop_value`]), upwind in `C` on the face fluxes, and on `Ω`
//! by one of the [`VerticalAdvection`] schemes (by default fourth-order
//! Akima under a TVD limiter, [`VerticalAdvection::LimitedAkima`]).
//!
//! # Thin and dry columns keep their tracers in range
//!
//! An element with a thin column is a subcell element. A thin column's
//! layers carry their shares `Δσ_l` of the barotropic fluxes through its
//! subcell's interfaces and faces and nothing else, so `Ω` is zero in it
//! and each of its levels is a finite volume of the 2D mass fluxes, with
//! the donor's value on every flux. One forward-Euler step then leaves it
//! the mean of its own value and of what flowed in, weighted by their
//! volumes, if no more water leaves it than it holds; where more does it
//! is carried with its neighbours as one cell
//! ([`crate::solver::rhs::MergedCells`]). Its water from a nodal residual
//! comes at the mean of what the element's other nodes lost (above). The
//! stages of the SSP schemes are convex combinations of such steps,
//! [`from_inventory`] divides by the volume the same fluxes made, and a
//! node with no water keeps its value. So a column thin at every stage of
//! a step ends it within the range of the water that reached it: on a
//! tidal flat at a 1 m thin depth no thin or dry value left that range,
//! with either scheme, local time steps, explicit or implicit vertical
//! advection (TODO P4.5).
//!
//! What this does not cover, measured on the same flat at a 0.1 m thin
//! depth, where the columns just deeper than it drain to a fraction of
//! their water within a step (thin columns up to 0.1 °C beyond what the
//! others have had, 0.2 °C beyond the water around them; `notes/3d-numerics.md`):
//! - a column that is not thin at some stage of the step takes the central
//!   value on its interfaces with other such columns, the reference's
//!   tangent, and vertical advection, none of which is monotone, and
//!   carries what that made into its thin stages;
//! - a merged group with members that are not thin, whose own faces and
//!   `Ω` move water by levels, is convex for the group's column sums, not
//!   level by level; a flushed element's shown value is convex only as
//!   far as its neighbours' values at the stage are what it saw;
//! - the subcell elements without the pass's interface fluxes
//!   ([`LayerTransport::fallback`]) are not searched for over-drained
//!   cells.
//!
//! The columns that are not thin are the limiter's to bound
//! ([`crate::solver::TracerLimiter3DConfig`]).
//!
//! # Momentum
//!
//! The horizontal velocity is advected with the same fluxes, also in
//! inventory form ([`apply_momentum_transport_3d`]; ROMS `rhs3d`/`step3d_uv`):
//!
//! ```text
//!     ∂(H_z u)_l/∂t = −∇·(Q_l u_l) − (Ω_{l+1/2} u_{l+1/2} − Ω_{l−1/2} u_{l−1/2}) + …
//! ```
//!
//! in split form within the elements (by default, [`MomentumAdvectionForm`]),
//! upwind in `u` on the face fluxes and (by default) centred on `Ω`. A velocity that is
//! uniform in space changes its inventory exactly as the layer thickness
//! changes, and the layer momentum `∫ H_z,l u_l` is changed by the advection
//! only through open boundaries. In the split form with centred `Ω` fluxes
//! the advection changes the kinetic energy only through open boundaries and
//! by the upwind faces' dissipation: it cannot feed a grid-scale
//! instability, as the conservative form's aliasing did (P2 lock exchange
//! without horizontal viscosity: NaN within 2 h in conservative form; fronts
//! at Fr 0.46 in split form).

use crate::mesh::Mesh2D;
use crate::mesh::data::Bathymetry2D;
use crate::mesh::data::BoundaryTag;
use crate::operators::{DGOperators2D, GeometricFactors2D};
use crate::solver::core::blocks::{Blocks, Neighbourhood, Pooled, for_each_block, max_over_blocks};
use crate::solver::rhs::advection_3d::{TracerBCContext3D, TracerBoundaryCondition3D};
use crate::solver::rhs::boundary_3d::{Boundaries3D, Exterior3D, ExteriorField, FaceExterior};
use crate::solver::rhs::merged_cells::MergedCells;
use crate::solver::rhs::routes::Water;
use crate::solver::rhs::subcells::{
    line_metric, line_node, on_subcells, subcell_interfaces, subcell_slot, telescoped_interfaces,
};
use crate::solver::state::Solution3D;
use crate::source::RiverInflow;
use crate::types::ElementIndex;
use crate::vertical::SigmaGrid;

/// How the curvilinear metric enters the volume term of a horizontal flux
/// divergence. The 3D kernels take the 2D module's form (the split forms'
/// [`Self::Averaged`], the default), so that the layer continuity is the
/// barotropic mass equation's operator and `Σ_l ∇·Q_l = ∇·DU_avg2` holds node
/// by node (see the module docs). On a parallelogram the metric is constant and the two
/// are the same operator; on a general quadrilateral they differ by the
/// aliasing of the metric times the flux.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MetricForm {
    /// The collocated strong form `J⁻¹[D_r(J∇r·q) + D_s(J∇s·q)]`: what the
    /// other form is on a parallelogram. No run takes it elsewhere.
    Conservative,
    /// Two-point fluxes with the averaged metric,
    /// `J⁻¹ Σ_j [D_r,ij {{J∇r}}_ij + D_s,ij {{J∇s}}_ij]·(q_i + q_j)`: the
    /// mass flux of the split forms (`EntropyConservative`, `EntropyStable`,
    /// `WetDry`; Wintermeyer et al. 2017).
    #[default]
    Averaged,
}

impl MetricForm {
    /// Whether element `k` takes the averaged two-point volume term (on a
    /// parallelogram it is the conservative one, which is cheaper).
    #[inline]
    pub(crate) fn averaged_on(self, geom: &GeometricFactors2D, k: usize) -> bool {
        self == Self::Averaged && !geom.element_is_affine(k)
    }
}

/// The DG divergence of a transport `q = (hu, hv)` on element `k`, in the
/// strong form of the 2D shallow-water kernel with the volume term in
/// `metric`'s form (conservative shown):
///
/// ```text
///     J⁻¹[Dr·(J∇r·q) + Ds·(J∇s·q)] − J⁻¹ Σ_f LIFT_f sJ_f (q·n − F*)
/// ```
///
/// `hu`, `hv` are the element's nodal values; `face` holds the numerical flux
/// `F*` out of every face node, `face · n_face_nodes + fi`. The result is
/// linear in `(hu, hv, face)`, which the layer transports rely on.
pub fn transport_divergence_element(
    ops: &DGOperators2D,
    geom: &GeometricFactors2D,
    metric: MetricForm,
    k: usize,
    hu: &[f64],
    hv: &[f64],
    face: &[f64],
    div: &mut [f64],
) {
    let nn = ops.n_nodes;
    if metric.averaged_on(geom, k) {
        // ½ Σ_j D_ij (Ja_i + Ja_j)·(q_i + q_j), each sum over the nodes of
        // its GLL line alone (`DGOperators2D::line_nodes`)
        for (i, d) in div.iter_mut().enumerate() {
            let (ar_i, as_i) = geom.contravariant(k, i);
            let (mut dr, mut ds) = (0.0, 0.0);
            for j in ops.r_line(i) {
                let (ar_j, _) = geom.contravariant(k, j);
                let (qx, qy) = (hu[i] + hu[j], hv[i] + hv[j]);
                dr += ops.dr[(i, j)] * ((ar_i.0 + ar_j.0) * qx + (ar_i.1 + ar_j.1) * qy);
            }
            for j in ops.s_line(i) {
                let (_, as_j) = geom.contravariant(k, j);
                let (qx, qy) = (hu[i] + hu[j], hv[i] + hv[j]);
                ds += ops.ds[(i, j)] * ((as_i.0 + as_j.0) * qx + (as_i.1 + as_j.1) * qy);
            }
            *d = 0.5 * geom.jacobian_inv(k, i) * (dr + ds);
        }
    } else {
        let (mut fr, mut fs) = ([0.0; MAX_NODES], [0.0; MAX_NODES]);
        for j in 0..nn {
            let ((ar_x, ar_y), (as_x, as_y)) = geom.contravariant(k, j);
            fr[j] = ar_x * hu[j] + ar_y * hv[j];
            fs[j] = as_x * hu[j] + as_y * hv[j];
        }
        for (i, d) in div.iter_mut().enumerate() {
            let (mut dr, mut ds) = (0.0, 0.0);
            for j in ops.r_line(i) {
                dr += ops.dr[(i, j)] * fr[j];
            }
            for j in ops.s_line(i) {
                ds += ops.ds[(i, j)] * fs[j];
            }
            *d = geom.jacobian_inv(k, i) * (dr + ds);
        }
    }
    subtract_face_lift(ops, geom, k, hu, hv, face, div);
}

/// The face part of the strong-form divergence, `− J⁻¹ Σ_f LIFT_f sJ_f (q·n −
/// F*)`, subtracted from `div`.
fn subtract_face_lift(
    ops: &DGOperators2D,
    geom: &GeometricFactors2D,
    k: usize,
    hu: &[f64],
    hv: &[f64],
    face: &[f64],
    div: &mut [f64],
) {
    let nfn = ops.n_face_nodes;
    for f in 0..4 {
        let f_star = &face[f * nfn..(f + 1) * nfn];
        for (fi, &node) in ops.face_nodes[f].iter().enumerate() {
            let (nx, ny) = geom.normal(k, f, fi);
            let scale = geom.lift_scale(k, f, fi, node);
            let jump = nx * hu[node] + ny * hv[node] - f_star[fi];
            for (i, d) in div.iter_mut().enumerate() {
                *d -= scale * ops.lift[f][(i, fi)] * jump;
            }
        }
    }
}

/// The divergence of a transport on the GLL subcells of element `k`, the
/// form of the 2D wet/dry kernel's subcell finite volumes
/// ([`crate::solver::rhs::subcells`]):
///
/// ```text
///     J_i⁻¹ Σ_dir (q_{a+½} − q_{a−½}) / w_a  − J⁻¹ Σ_f LIFT_f sJ_f (q·n − F*),
/// ```
///
/// with `q_{a+½}` the flux through each interior interface (`interfaces`, one
/// per subcell slot, already along the interface's contravariant direction)
/// and, at the two ends of a line, the node's own `m·(hu, hv)` with its
/// contravariant vector `m`, which the face term replaces by `F*` (`face`).
/// Linear in `(hu, hv, interfaces, face)`. With the 2D kernel's interface
/// mass fluxes and `F*_h` it is that kernel's mass tendency node by node.
pub fn subcell_divergence_element(
    ops: &DGOperators2D,
    geom: &GeometricFactors2D,
    k: usize,
    hu: &[f64],
    hv: &[f64],
    interfaces: &[f64],
    face: &[f64],
    div: &mut [f64],
) {
    let n1 = ops.n_1d;
    let w = &ops.weights_1d;
    div.fill(0.0);
    let mut metric = [(0.0, 0.0); MAX_N_1D];
    for dir in 0..2 {
        for line in 0..n1 {
            line_metric(ops, geom, k, dir, line, &mut metric[..n1]);
            let end_flux = |a: usize| {
                let node = line_node(n1, dir, line, a);
                metric[a].0 * hu[node] + metric[a].1 * hv[node]
            };
            for a in 0..n1 {
                let right = if a + 1 < n1 {
                    interfaces[subcell_slot(n1, dir, line, a)]
                } else {
                    end_flux(a)
                };
                let left = if a > 0 {
                    interfaces[subcell_slot(n1, dir, line, a - 1)]
                } else {
                    end_flux(a)
                };
                div[line_node(n1, dir, line, a)] += (right - left) / w[a];
            }
        }
    }
    for (i, d) in div.iter_mut().enumerate() {
        *d *= geom.jacobian_inv(k, i);
    }
    subtract_face_lift(ops, geom, k, hu, hv, face, div);
}

/// Largest number of GLL nodes per direction of the subcell kernels' stack
/// buffers (polynomial order 15).
pub(crate) const MAX_N_1D: usize = 16;

/// Largest number of nodes per element of the element kernels' stack
/// buffers (polynomial order 15).
const MAX_NODES: usize = MAX_N_1D * MAX_N_1D;

/// The DG divergence of the advective flux `q φ` of a field `φ` carried by
/// the transport `q = (hu, hv)` on element `k`, with the volume term in
/// split (flux-differencing) form:
///
/// ```text
///     J⁻¹ Σ_j [Dr_ij ({{J∇r·q}}_ij) + Ds_ij ({{J∇s·q}}_ij)] 2{{φ}}_ij
///         − J⁻¹ Σ_f LIFT_f sJ_f (q·n φ − F*),
/// ```
///
/// `{{a}}_ij = ½(a_i + a_j)`. It is `½[∇·(qφ) + q·∇φ + φ∇·q]` at the nodes
/// (Kennedy & Gruber 2008; Gassner 2013 for the GLL summation-by-parts
/// property that makes it conservative), where
/// [`transport_divergence_element`] of `qφ` is `∇·(qφ)` alone, and the two
/// differ by aliasing only. With `φ` constant both are `φ∇·q`, so the
/// continuity of the layers (which keeps the conservative form) still
/// keeps a constant field constant.
///
/// Why the split form: the 3D model's energy balance needs the advection of
/// the background stratification to be the negative adjoint of the
/// baroclinic pressure gradient's `ρ∇z` term (see
/// [`crate::solver::rhs::baroclinic`]), and under GLL summation by parts
/// that holds for this form, not for the conservative one. Over a
/// stratified seamount at rest the conservative form let round-off grow
/// tenfold every 6 h (`examples/seamount_3d.rs`). For the momentum it is
/// what keeps the kinetic energy (see [`MomentumAdvectionForm::Split`]).
///
/// That is the [`MetricForm::Conservative`] pairing, `{{J∇r·q}}_ij`; with
/// [`MetricForm::Averaged`] the contravariant transport of a pair is
/// `{{J∇r}}_ij·{{q}}_ij` instead (the 2D split forms' mass flux). Either way
/// a constant `φ` gives `φ` times [`transport_divergence_element`] of `q` in
/// the same form, the layer continuity.
///
/// `hu`, `hv` and `phi` are the element's nodal values, `face` the
/// numerical flux `F*` of `qφ` out of every face node, `fr`, `fs` scratch
/// of `n_nodes` values.
pub fn advective_divergence_element(
    ops: &DGOperators2D,
    geom: &GeometricFactors2D,
    metric: MetricForm,
    k: usize,
    hu: &[f64],
    hv: &[f64],
    phi: &[f64],
    face: &[f64],
    fr: &mut [f64],
    fs: &mut [f64],
    div: &mut [f64],
) {
    let (nn, nfn) = (ops.n_nodes, ops.n_face_nodes);
    if metric.averaged_on(geom, k) {
        // 2{{Ja}}·{{q}} = ½(Ja_i + Ja_j)·(q_i + q_j)
        for (i, d) in div.iter_mut().enumerate() {
            let (ar_i, as_i) = geom.contravariant(k, i);
            let mut sum = 0.0;
            // The nodes on i's GLL lines alone (`DGOperators2D::line_nodes`)
            for j in ops.line_nodes(i) {
                let (ar_j, as_j) = geom.contravariant(k, j);
                let (qx, qy) = (hu[i] + hu[j], hv[i] + hv[j]);
                let flux = 0.5
                    * (ops.dr[(i, j)] * ((ar_i.0 + ar_j.0) * qx + (ar_i.1 + ar_j.1) * qy)
                        + ops.ds[(i, j)] * ((as_i.0 + as_j.0) * qx + (as_i.1 + as_j.1) * qy));
                sum += flux * (phi[i] + phi[j]);
            }
            *d = 0.5 * geom.jacobian_inv(k, i) * sum;
        }
    } else {
        for j in 0..nn {
            let ((ar_x, ar_y), (as_x, as_y)) = geom.contravariant(k, j);
            fr[j] = ar_x * hu[j] + ar_y * hv[j];
            fs[j] = as_x * hu[j] + as_y * hv[j];
        }
        for (i, d) in div.iter_mut().enumerate() {
            let mut sum = 0.0;
            for j in ops.line_nodes(i) {
                let flux = ops.dr[(i, j)] * (fr[i] + fr[j]) + ops.ds[(i, j)] * (fs[i] + fs[j]);
                sum += flux * (phi[i] + phi[j]);
            }
            *d = 0.5 * geom.jacobian_inv(k, i) * sum;
        }
    }
    for f in 0..4 {
        let f_star = &face[f * nfn..(f + 1) * nfn];
        for (fi, &node) in ops.face_nodes[f].iter().enumerate() {
            let (nx, ny) = geom.normal(k, f, fi);
            let scale = geom.lift_scale(k, f, fi, node);
            let jump = (nx * hu[node] + ny * hv[node]) * phi[node] - f_star[fi];
            for (i, d) in div.iter_mut().enumerate() {
                *d -= scale * ops.lift[f][(i, fi)] * jump;
            }
        }
    }
}

/// Buffers of the all-levels kernels ([`transport_divergence_levels`],
/// [`advective_divergence_levels`]) for one element.
pub struct LevelScratch {
    /// The contravariant transports `J∇r·q`, `J∇s·q`, `[node][level]`.
    fr: Vec<f64>,
    fs: Vec<f64>,
    /// One value per level.
    acc: Vec<f64>,
}

impl LevelScratch {
    /// Buffers for elements of `n_nodes` nodes and `n_levels` levels.
    pub fn new(n_nodes: usize, n_levels: usize) -> Self {
        Self {
            fr: vec![0.0; n_nodes * n_levels],
            fs: vec![0.0; n_nodes * n_levels],
            acc: vec![0.0; n_levels],
        }
    }

    fn fits(&self, n_nodes: usize, n_levels: usize) -> bool {
        self.fr.len() == n_nodes * n_levels && self.acc.len() == n_levels
    }
}

/// [`transport_divergence_element`] of every level of element `k` at once:
/// `hu`, `hv` and `div` are the element's `[node][level]` blocks (the layout
/// of [`Solution3D`]) and `face` its `[face node][level]` block (that of
/// [`LayerTransport::face`]).
///
/// Level by level the operations and their order are those of
/// [`transport_divergence_element`], so the result is the same to the bit;
/// the levels are the innermost loop, contiguous, which vectorises, and the
/// metric of each node pair is read once for all levels instead of once per
/// level (the 3D kernels' per-level loops gathered every value at a stride
/// of the level count).
#[allow(clippy::too_many_arguments)]
pub fn transport_divergence_levels(
    ops: &DGOperators2D,
    geom: &GeometricFactors2D,
    metric: MetricForm,
    k: usize,
    hu: &[f64],
    hv: &[f64],
    face: &[f64],
    div: &mut [f64],
    scratch: &mut LevelScratch,
) {
    let nn = ops.n_nodes;
    let nl = hu.len() / nn;
    debug_assert!(scratch.fits(nn, nl));
    let LevelScratch { fr, fs, acc } = scratch;
    let acc = &mut acc[..nl];
    if metric.averaged_on(geom, k) {
        for i in 0..nn {
            let (ar_i, as_i) = geom.contravariant(k, i);
            let (hu_i, hv_i) = (level_row(hu, i, nl), level_row(hv, i, nl));
            let d = &mut div[i * nl..(i + 1) * nl];
            d.fill(0.0);
            acc.fill(0.0);
            let (hu_i, hv_i) = (&hu_i[..nl], &hv_i[..nl]);
            // Each sum over the nodes of its GLL line alone
            // (`DGOperators2D::line_nodes`)
            for j in ops.r_line(i) {
                let (ar_j, _) = geom.contravariant(k, j);
                let (rx, ry) = (ar_i.0 + ar_j.0, ar_i.1 + ar_j.1);
                let dr = ops.dr[(i, j)];
                let (hu_j, hv_j) = (level_row(hu, j, nl), level_row(hv, j, nl));
                let d = &mut d[..nl];
                for l in 0..nl {
                    let (qx, qy) = (hu_i[l] + hu_j[l], hv_i[l] + hv_j[l]);
                    d[l] += dr * (rx * qx + ry * qy);
                }
            }
            for j in ops.s_line(i) {
                let (_, as_j) = geom.contravariant(k, j);
                let (sx, sy) = (as_i.0 + as_j.0, as_i.1 + as_j.1);
                let ds = ops.ds[(i, j)];
                let (hu_j, hv_j) = (level_row(hu, j, nl), level_row(hv, j, nl));
                let acc = &mut acc[..nl];
                for l in 0..nl {
                    let (qx, qy) = (hu_i[l] + hu_j[l], hv_i[l] + hv_j[l]);
                    acc[l] += ds * (sx * qx + sy * qy);
                }
            }
            let scale = 0.5 * geom.jacobian_inv(k, i);
            for (d, &a) in d.iter_mut().zip(acc.iter()) {
                *d = scale * (*d + a);
            }
        }
    } else {
        contravariant_levels(geom, k, nl, hu, hv, fr, fs);
        for i in 0..nn {
            let d = &mut div[i * nl..(i + 1) * nl];
            d.fill(0.0);
            acc.fill(0.0);
            for j in ops.r_line(i) {
                let (dr, fr_j, d) = (ops.dr[(i, j)], level_row(fr, j, nl), &mut d[..nl]);
                for l in 0..nl {
                    d[l] += dr * fr_j[l];
                }
            }
            for j in ops.s_line(i) {
                let (ds, fs_j, acc) = (ops.ds[(i, j)], level_row(fs, j, nl), &mut acc[..nl]);
                for l in 0..nl {
                    acc[l] += ds * fs_j[l];
                }
            }
            let scale = geom.jacobian_inv(k, i);
            for (d, &a) in d.iter_mut().zip(acc.iter()) {
                *d = scale * (*d + a);
            }
        }
    }
    subtract_face_lift_levels(ops, geom, k, hu, hv, None, face, div, acc);
}

/// [`advective_divergence_element`] of every level of element `k` at once,
/// for `N` fields carried by the same transport (u and v, T and S, k and ψ),
/// with the blocks of [`transport_divergence_levels`] (each `phi[t]` as `hu`,
/// each `face[t]` as its `face`, each `div[t]` as its `div`): for each field
/// the same to the bit, level by level. The fields share the metric of each
/// node pair and its transport flux.
#[allow(clippy::too_many_arguments)]
pub fn advective_divergence_levels<const N: usize>(
    ops: &DGOperators2D,
    geom: &GeometricFactors2D,
    metric: MetricForm,
    k: usize,
    hu: &[f64],
    hv: &[f64],
    phi: [&[f64]; N],
    face: [&[f64]; N],
    mut div: [&mut [f64]; N],
    scratch: &mut LevelScratch,
) {
    let nn = ops.n_nodes;
    let nl = hu.len() / nn;
    debug_assert!(scratch.fits(nn, nl));
    let LevelScratch { fr, fs, acc } = scratch;
    if metric.averaged_on(geom, k) {
        // 2{{Ja}}·{{q}} = ½(Ja_i + Ja_j)·(q_i + q_j)
        for i in 0..nn {
            let (ar_i, as_i) = geom.contravariant(k, i);
            let (hu_i, hv_i) = (level_row(hu, i, nl), level_row(hv, i, nl));
            let phi_i = phi.map(|phi| level_row(phi, i, nl));
            let mut d = div.each_mut().map(|div| &mut div[i * nl..][..nl]);
            d.iter_mut().for_each(|d| d.fill(0.0));
            // The nodes on i's GLL lines alone (`DGOperators2D::line_nodes`)
            for j in ops.line_nodes(i) {
                let (ar_j, as_j) = geom.contravariant(k, j);
                let (rx, ry) = (ar_i.0 + ar_j.0, ar_i.1 + ar_j.1);
                let (sx, sy) = (as_i.0 + as_j.0, as_i.1 + as_j.1);
                let (dr, ds) = (ops.dr[(i, j)], ops.ds[(i, j)]);
                let (hu_j, hv_j) = (level_row(hu, j, nl), level_row(hv, j, nl));
                let phi_j = phi.map(|phi| level_row(phi, j, nl));
                for l in 0..nl {
                    let (qx, qy) = (hu_i[l] + hu_j[l], hv_i[l] + hv_j[l]);
                    let flux = 0.5 * (dr * (rx * qx + ry * qy) + ds * (sx * qx + sy * qy));
                    for t in 0..N {
                        d[t][l] += flux * (phi_i[t][l] + phi_j[t][l]);
                    }
                }
            }
            let scale = 0.5 * geom.jacobian_inv(k, i);
            d.iter_mut()
                .flat_map(|d| d.iter_mut())
                .for_each(|d| *d *= scale);
        }
    } else {
        contravariant_levels(geom, k, nl, hu, hv, fr, fs);
        for i in 0..nn {
            let (fr_i, fs_i) = (level_row(fr, i, nl), level_row(fs, i, nl));
            let phi_i = phi.map(|phi| level_row(phi, i, nl));
            let mut d = div.each_mut().map(|div| &mut div[i * nl..][..nl]);
            d.iter_mut().for_each(|d| d.fill(0.0));
            for j in ops.line_nodes(i) {
                let (dr, ds) = (ops.dr[(i, j)], ops.ds[(i, j)]);
                let (fr_j, fs_j) = (level_row(fr, j, nl), level_row(fs, j, nl));
                let phi_j = phi.map(|phi| level_row(phi, j, nl));
                for l in 0..nl {
                    let flux = dr * (fr_i[l] + fr_j[l]) + ds * (fs_i[l] + fs_j[l]);
                    for t in 0..N {
                        d[t][l] += flux * (phi_i[t][l] + phi_j[t][l]);
                    }
                }
            }
            let scale = 0.5 * geom.jacobian_inv(k, i);
            d.iter_mut()
                .flat_map(|d| d.iter_mut())
                .for_each(|d| *d *= scale);
        }
    }
    for t in 0..N {
        subtract_face_lift_levels(
            ops,
            geom,
            k,
            hu,
            hv,
            Some(phi[t]),
            face[t],
            div[t],
            &mut acc[..nl],
        );
    }
}

/// The routes' correction to [`advective_divergence_levels`] of element `k`
/// (pairs at equal heights, [`crate::solver::rhs::routes`]): on every level
/// the direct edge of each pair, which moves the pair's volume flux
/// `Φ_ij = w_i f_ij` (the split form's) from `(i, l)` to `(j, l)` with the
/// central value of its ends, is replaced by its route: each climb with the
/// central value of its own ends, each hop too, but for the hops across more
/// than [`PAIR_REACH`] levels, which keep of the jump between their ends what
/// the field's reference supports ([`hop_value`]; `fields` are each a field
/// and its reference, empty without one). Every node keeps the
/// direct edge's volume, so a constant field gets no correction. `heights`
/// (`[node][level]`) and `water` (`[node]`) are the element's
/// ([`LayerTransport::heights`]); `up` holds `n_nodes · (n_levels − 1)`
/// values: on return the volume the climbs carry up each node's σ-surfaces
/// (surface `s` between the cells `s` and `s + 1`; times the node's mass).
///
/// Without `central_climbs` the climbs are left out, for the caller to pass
/// their volume through the vertical scheme with `Ω`'s
/// ([`LayerTransport::net_vertical_flux`]); the hops and the direct edges
/// alone then leave every node the climbs' volume short.
#[allow(clippy::too_many_arguments)]
pub fn route_correction_levels<const N: usize>(
    ops: &DGOperators2D,
    geom: &GeometricFactors2D,
    metric: MetricForm,
    k: usize,
    hu: &[f64],
    hv: &[f64],
    heights: &[f64],
    water: &[Water],
    fields: [(&[f64], &[f64]); N],
    mut div: [&mut [f64]; N],
    up: &mut [f64],
    central_climbs: bool,
) {
    use crate::solver::rhs::routes::{Side, add_climb, route_from};
    let nn = ops.n_nodes;
    let nl = hu.len() / nn;
    if nl < 2 {
        return;
    }
    let surfaces = nl - 1;
    up[..nn * surfaces].fill(0.0);
    let averaged = metric.averaged_on(geom, k);
    let mass: [f64; MAX_NODES] =
        std::array::from_fn(|i| if i < nn { geom.node_mass(k, i) } else { 0.0 });
    for i in 0..nn {
        let w_i = mass[i] * geom.jacobian_inv(k, i);
        let (ar_i, as_i) = geom.contravariant(k, i);
        let (z_i, water_i) = (level_row(heights, i, nl), water[i]);
        for j in ops.line_nodes(i).filter(|&j| j > i) {
            let (ar_j, as_j) = geom.contravariant(k, j);
            let (dr, ds) = (ops.dr[(i, j)], ops.ds[(i, j)]);
            let (z_j, water_j) = (level_row(heights, j, nl), water[j]);
            let mut cursors = [0; 2];
            for l in 0..nl {
                let flux = pair_flux(
                    averaged,
                    (dr, ds),
                    [(ar_i, as_i), (ar_j, as_j)],
                    [
                        (hu[i * nl + l], hv[i * nl + l]),
                        (hu[j * nl + l], hv[j * nl + l]),
                    ],
                );
                let phi_flux = w_i * flux;
                if phi_flux == 0.0 {
                    continue;
                }
                let r = route_from(l, z_i, water_i, z_j, water_j, &mut cursors);
                for (&(phi, reference), div) in fields.iter().zip(div.iter_mut()) {
                    // The direct edge out
                    let c = 0.5 * (phi[i * nl + l] + phi[j * nl + l]);
                    div[i * nl + l] -= phi_flux * c / mass[i];
                    div[j * nl + l] += phi_flux * c / mass[j];
                    // The route's hops in
                    r.for_each_hop(l, |ta, tb, share| {
                        let c =
                            hop_value(phi_flux, nl, [i, j], [ta, tb], PAIR_REACH, phi, reference);
                        div[i * nl + ta] += share * phi_flux * c / mass[i];
                        div[j * nl + tb] -= share * phi_flux * c / mass[j];
                    });
                }
                r.for_each_climb(l, |side, from, to, share| {
                    let node = match side {
                        Side::A => i,
                        Side::B => j,
                    };
                    add_climb(
                        &mut up[node * surfaces..][..surfaces],
                        from,
                        to,
                        share * phi_flux,
                    );
                });
            }
        }
    }
    if !central_climbs {
        return;
    }
    // The climbs, up every σ-surface of each column
    for node in 0..nn {
        let up = &up[node * surfaces..][..surfaces];
        for (&(phi, _), div) in fields.iter().zip(div.iter_mut()) {
            for (s, &v) in up.iter().enumerate() {
                if v == 0.0 {
                    continue;
                }
                let c = 0.5 * (phi[node * nl + s] + phi[node * nl + s + 1]);
                div[node * nl + s] += v * c / mass[node];
                div[node * nl + s + 1] -= v * c / mass[node];
            }
        }
    }
}

/// The split form's flux of a pair of nodes `i`, `j` on one GLL line of an
/// element, on one level, as [`advective_divergence_levels`] takes it
/// (`averaged`: in the averaged metric form): `(dr, ds)` the entries
/// `D_r[i][j]`, `D_s[i][j]`, `metric` the nodes' `(J∇r, J∇s)`
/// ([`GeometricFactors2D::contravariant`]), `q` their layer transports
/// `(H_z u, H_z v)`. Times `w_i = m_i / J_i` it is the volume the pair moves
/// from `i` to `j` ([`route_correction_levels`], and the device's kernels of
/// the routes, `gpu/src/three_d.rs`: one expression, so the same bits).
#[inline]
pub fn pair_flux(
    averaged: bool,
    (dr, ds): (f64, f64),
    [(ar_i, as_i), (ar_j, as_j)]: [((f64, f64), (f64, f64)); 2],
    [(hu_i, hv_i), (hu_j, hv_j)]: [(f64, f64); 2],
) -> f64 {
    if averaged {
        // 2{{Ja}}·{{q}} = ½(Ja_i + Ja_j)·(q_i + q_j)
        let (qx, qy) = (hu_i + hu_j, hv_i + hv_j);
        let (rx, ry) = (ar_i.0 + ar_j.0, ar_i.1 + ar_j.1);
        let (sx, sy) = (as_i.0 + as_j.0, as_i.1 + as_j.1);
        0.5 * (dr * (rx * qx + ry * qy) + ds * (sx * qx + sy * qy))
    } else {
        // fr_i + fr_j with fr = J∇r·q at each node
        dr * (ar_i.0 * hu_i + ar_i.1 * hv_i + ar_j.0 * hu_j + ar_j.1 * hv_j)
            + ds * (as_i.0 * hu_i + as_i.1 * hv_i + as_j.0 * hu_j + as_j.1 * hv_j)
    }
}

/// Node `i`'s levels of an element's `[node][level]` block.
#[inline]
fn level_row(values: &[f64], i: usize, nl: usize) -> &[f64] {
    &values[i * nl..][..nl]
}

/// The contravariant transports `J∇r·q`, `J∇s·q` of element `k`'s
/// `[node][level]` blocks `hu`, `hv` into `fr`, `fs`.
fn contravariant_levels(
    geom: &GeometricFactors2D,
    k: usize,
    nl: usize,
    hu: &[f64],
    hv: &[f64],
    fr: &mut [f64],
    fs: &mut [f64],
) {
    for (j, (((fr, fs), hu), hv)) in fr
        .chunks_exact_mut(nl)
        .zip(fs.chunks_exact_mut(nl))
        .zip(hu.chunks_exact(nl))
        .zip(hv.chunks_exact(nl))
        .enumerate()
    {
        let ((ar_x, ar_y), (as_x, as_y)) = geom.contravariant(k, j);
        for l in 0..nl {
            fr[l] = ar_x * hu[l] + ar_y * hv[l];
            fs[l] = as_x * hu[l] + as_y * hv[l];
        }
    }
}

/// [`subtract_face_lift`] of every level (of the advective flux `q φ` if
/// `phi`), with the blocks of [`transport_divergence_levels`]; `jump` holds
/// one value per level.
#[allow(clippy::too_many_arguments)]
fn subtract_face_lift_levels(
    ops: &DGOperators2D,
    geom: &GeometricFactors2D,
    k: usize,
    hu: &[f64],
    hv: &[f64],
    phi: Option<&[f64]>,
    face: &[f64],
    div: &mut [f64],
    jump: &mut [f64],
) {
    let nfn = ops.n_face_nodes;
    let nl = jump.len();
    for f in 0..4 {
        for (fi, &node) in ops.face_nodes[f].iter().enumerate() {
            let (nx, ny) = geom.normal(k, f, fi);
            let scale = geom.lift_scale(k, f, fi, node);
            let f_star = &face[(f * nfn + fi) * nl..(f * nfn + fi + 1) * nl];
            let (hu, hv) = (
                &hu[node * nl..(node + 1) * nl],
                &hv[node * nl..(node + 1) * nl],
            );
            match phi {
                None => {
                    for l in 0..nl {
                        jump[l] = nx * hu[l] + ny * hv[l] - f_star[l];
                    }
                }
                Some(phi) => {
                    let phi = &phi[node * nl..(node + 1) * nl];
                    for l in 0..nl {
                        jump[l] = (nx * hu[l] + ny * hv[l]) * phi[l] - f_star[l];
                    }
                }
            }
            for (i, d) in div.chunks_exact_mut(nl).enumerate() {
                let lift = scale * ops.lift[f][(i, fi)];
                for (d, &jump) in d.iter_mut().zip(jump.iter()) {
                    *d -= lift * jump;
                }
            }
        }
    }
}

/// Probe (P1.3): the layers of a subcell element take their shares of the
/// central flux of the column transports, not of the pass's interface flux.
#[cfg(test)]
pub(crate) static PROBE_CENTRAL_SHARES: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

fn central_shares() -> bool {
    #[cfg(test)]
    return PROBE_CENTRAL_SHARES.load(std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(test))]
    false
}

/// The barotropic side of one baroclinic step, as the layer transports need
/// it: `DU_avg2` and the rate of the free surface over the step.
#[derive(Clone, Copy)]
pub struct BarotropicFlux<'a> {
    /// Length of the baroclinic step (s).
    pub dt: f64,
    /// The longest forward-Euler step of every element in the 3D stages'
    /// scheme (s), `[element]`: its step over the scheme's SSP coefficient
    /// (`dt` for SSP-RK3, `dt/2` for SSP-RK(4,3) at global steps; an
    /// element's own step with local time stepping). A stage's explicit
    /// Courant number is taken for it.
    pub euler_dt: &'a [f64],
    /// Nodal barotropic transport `DU_avg2` (m²/s), `[element][node]`.
    pub hu: &'a [f64],
    pub hv: &'a [f64],
    /// Barotropic mass flux out of every element face node (m²/s),
    /// `(k · 4 + face) · n_face_nodes + fi`.
    pub face: &'a [f64],
    /// Barotropic mass flux through every subcell interface,
    /// `k · n_sub + slot` ([`crate::solver::rhs::subcells`]); NaN in the
    /// elements where the pass did not move the mass on the subcells
    /// throughout ([`crate::time::BarotropicTransport::subcell`]).
    pub subcell: &'a [f64],
    /// `∂η/∂t = (η̄ − ηⁿ)/Δt` over the step (m/s), `[element][node]`.
    pub eta_rate: &'a [f64],
    /// The rivers of the step, if any: volume sources of the layers, so
    /// that `∂η/∂t = −∇·DU_avg2 + Σ Q̄/A_k` (see [`crate::source::river`]).
    pub rivers: Option<RiverInflow<'a>>,
    /// The elements whose nodes the pass balanced only as a whole
    /// (`[element]`; empty for none): there the volume source of
    /// [`LayerTransport::volume_source`] is water moved between the
    /// element's nodes, which the nodes that gain it get at the mean
    /// concentration of what the others lost
    /// ([`LayerTransport::add_volume_sources`]).
    pub pooled: &'a [bool],
}

/// Layer transports and `Ω` of one 3D stage (see the module docs).
pub struct LayerTransport {
    n_levels: usize,
    /// Layer transport `Q_l = H_z u` at the nodes (m²/s), corrected to
    /// `DU_avg2`; layout of [`Solution3D`], `[element][node][level]`.
    pub hu: Vec<f64>,
    pub hv: Vec<f64>,
    /// Layer volume flux out of every element face node (m²/s),
    /// `((k · 4 + face) · n_face_nodes + fi) · n_levels + level`.
    pub face: Vec<f64>,
    /// Layer volume flux through every subcell interface of the subcell
    /// elements, along the interface's contravariant direction (as the 2D
    /// kernel's), `((k · n_sub + slot) · n_levels + level`
    /// ([`crate::solver::rhs::subcells`]; zero in other elements).
    pub subcell: Vec<f64>,
    /// Elements whose layers move through their subcell interfaces: those
    /// with a column thinner than the minimum column depth, where the 2D
    /// wet/dry kernel moves the mass on the GLL subcells (see
    /// [`Self::compute`]).
    pub subcell_elements: Vec<bool>,
    /// `Ω` at the w-points (m/s), `n_levels + 1` per column, bed first.
    pub omega: Vec<f64>,
    /// The volume source of every column that no transport carries (m/s,
    /// `[element][node]`): the surface residual of `Ω`, negated, which the
    /// layers take in proportion to `Δσ_l` (see [`Self::compute`]). Where
    /// the barotropic pass keeps the nodal identity it is round-off, except
    /// where its 2D module has a mass source of its own (the nesting band's
    /// relaxation of `η`, `crate::boundary::NestingRelaxation2D`). The
    /// tracers get its water through [`Self::add_volume_sources`].
    pub volume_source: Vec<f64>,
    /// The longest forward-Euler step of the stages over the water depth,
    /// `Δt_E/D` at the nodes (s/m, `[element][node]`; zero without a
    /// barotropic pass, in a column with no water): a layer's explicit
    /// outflow Courant number is `Δt_E/D · |Ω|/Δσ_l`. Set by
    /// [`Self::compute`]; the vertical advection bounds the water an end layer
    /// sheds by it ([`VerticalAdvection::LimitedAkima`]).
    pub dt_over_depth: Vec<f64>,
    /// The columns thinner than the minimum column depth at the last
    /// [`Self::compute`], in the subcell elements (`[element][node]`; not
    /// set in the others): the tracers cross a subcell interface beside one
    /// at the donor's value ([`apply_tracer_transport_3d`]).
    pub thin: Vec<bool>,
    /// The subcell elements the pass did not move on the subcells
    /// throughout (`[element]`): their interfaces carry the column
    /// transport's central value, and their volume sources are water the
    /// pass moved between their nodes ([`Self::add_volume_sources`]).
    pub fallback: Vec<bool>,
    /// σ-thickness `Δσ_l` of the layers (uniform until the first
    /// [`Self::compute`]; [`Self::d_sigma`]).
    d_sigma: Vec<f64>,
    /// [`ColumnCells::inverse_pairs`] of `d_sigma`, set with it.
    inverse_pairs: Vec<f64>,
    /// Largest `|Ω|` at the surface before the residual was spread over the
    /// column (m/s): round-off where the barotropic pass keeps the nodal
    /// identity `η̄ − ηⁿ = −Δt∇·DU_avg2`.
    pub surface_residual: f64,
    /// The volume form of every horizontal divergence of these transports:
    /// the 2D module's ([`MetricForm::Averaged`]; see [`Self::with_metric`]).
    pub metric: MetricForm,
    /// Pairs at equal heights ([`crate::solver::rhs::routes`]): the tracers
    /// cross the pairs of an element that moves its layers by the pairs
    /// along their routes, not along the σ-levels (set with the force's
    /// [`crate::solver::rhs::PressureGradientForm::EqualHeights`]). The
    /// layers' volumes and `Ω` are the same either way.
    pub equal_heights: bool,
    /// With [`Self::equal_heights`], the heights of the layer centres at
    /// the last [`Self::compute`] (`[element][node][level]`) and where each
    /// column holds water, from its bed to its surface (`[element][node]`);
    /// empty without.
    pub heights: Vec<f64>,
    pub water: Vec<Water>,
    /// A column that is not thin exchanges water with a thin column beside
    /// it (through their subcell interface) at the thin column's heights:
    /// its layers carry the interface's flux where the interface is open,
    /// above the higher of the two beds ([`open_height_share`]), not each
    /// its share `Δσ_l`. `Ω` then brings the deeper column's water up to
    /// those layers, and the tracers and the momentum cross between the
    /// layers of the two columns that lie at one height
    /// ([`thin_interface_exchange`]). Off: the shares `Δσ_l` on both sides,
    /// which pass the deeper column's water of every depth into the thin
    /// one's levels and back, level by level.
    pub thin_at_heights: bool,
    /// With [`Self::equal_heights`]: the tracers cross a subcell element's
    /// own interfaces between two columns that are not thin along their
    /// routes too ([`shore_route_correction`]), as the force and the
    /// reference's advection take them there
    /// (`Hydrostatic3D::with_shore_routes`). Off: along the σ-levels, each
    /// level's share `Δσ_l` of the interface's flux with the central value
    /// of the two cells of that level, whatever their heights (the bed
    /// cell of an 8.6 m column of the Frøya shore patch exchanged with the
    /// bed cell of the 63 m column beside it, 52 m below, and warmed by
    /// 1e-2 °C an hour in water at half the reference's stratification).
    /// The layers' volumes and `Ω` are the same either way. The climbs pass
    /// thin layers at Courant numbers far over one: they belong in the
    /// vertical scheme ([`Self::net_vertical_flux`], where the step's bound
    /// and the implicit split have them), and `Hydrostatic3D` takes the
    /// shore routes with it alone.
    pub shore_routes: bool,
    /// With [`Self::equal_heights`]: the volume the routes' climbs carry
    /// through a column's σ-surfaces joins `Ω`'s there, and the tracers'
    /// vertical scheme takes the two as one flux, with one surface value
    /// (upwind of the sum, limited as the scheme limits). Off: the climbs
    /// carry the central value of the two cells whatever `Ω` does, so that
    /// where the water moves level over sloping σ-surfaces (`Ω` and the
    /// climbs equal and opposite) the scheme's value for `Ω` and the
    /// climbs' central one leave their difference behind, a flux of the
    /// size of `Ω` at the pycnocline's kinks.
    pub net_vertical_flux: bool,
    /// With [`Self::net_vertical_flux`]: the volume the tracers' vertical
    /// scheme carries, `Ω` and the routes' climbs together, at the w-points
    /// (as [`Self::omega`]), where [`Self::fill_tracers_omega`] has filled
    /// it since the last [`Self::compute`] (`tracers_omega_filled`). The
    /// tracers' kernel then reads it; without it the kernel forms the same
    /// volume element by element as it goes.
    omega_tracers: Vec<f64>,
    tracers_omega_filled: bool,
    /// The elements of a [`Self::compute`] on a list and their neighbours.
    neighbourhood: Neighbourhood,
}

impl LayerTransport {
    /// Buffers for `n_elements` elements of `ops` and `n_levels` layers.
    pub fn new(n_elements: usize, ops: &DGOperators2D, n_levels: usize) -> Self {
        let (nn, nfn) = (ops.n_nodes, ops.n_face_nodes);
        Self {
            n_levels,
            hu: vec![0.0; n_elements * nn * n_levels],
            hv: vec![0.0; n_elements * nn * n_levels],
            face: vec![0.0; n_elements * 4 * nfn * n_levels],
            subcell: vec![0.0; n_elements * subcell_interfaces(ops.n_1d) * n_levels],
            subcell_elements: vec![false; n_elements],
            omega: vec![0.0; n_elements * nn * (n_levels + 1)],
            volume_source: vec![0.0; n_elements * nn],
            dt_over_depth: vec![0.0; n_elements * nn],
            thin: vec![false; n_elements * nn],
            fallback: vec![false; n_elements],
            d_sigma: vec![1.0 / n_levels as f64; n_levels],
            inverse_pairs: inverse_pair_sums_of(&vec![1.0 / n_levels as f64; n_levels]),
            surface_residual: 0.0,
            metric: MetricForm::default(),
            equal_heights: false,
            heights: Vec::new(),
            water: Vec::new(),
            thin_at_heights: false,
            shore_routes: false,
            net_vertical_flux: false,
            omega_tracers: Vec::new(),
            tracers_omega_filled: false,
            neighbourhood: Neighbourhood::default(),
        }
    }

    /// The transports with `metric`'s volume form (the default is
    /// [`MetricForm::Averaged`], the 2D module's).
    pub fn with_metric(mut self, metric: MetricForm) -> Self {
        self.metric = metric;
        self
    }

    /// Number of layers.
    pub fn n_levels(&self) -> usize {
        self.n_levels
    }

    /// Layer transports and `Ω` of `state` (its `η`, `u`, `v`), corrected to
    /// the barotropic transport `barotropic`, with the physical boundaries
    /// `boundaries`.
    ///
    /// With `barotropic = None` they are the state's own transports: `H_z u`
    /// at the nodes and the central average on the faces, uncorrected, with
    /// `Ω` closed by the free-surface rate their divergence implies,
    /// `∂η/∂t = −Σ_l ∇·Q_l`. (The slow forcing of the mode splitter uses them
    /// before the barotropic pass of a step exists.)
    ///
    /// # Wetting and drying
    ///
    /// A column thinner than `min_column_depth` exchanges no baroclinic
    /// transport: across a face with such a column on either side the layers
    /// carry only their share `Δσ_l F*` of the barotropic flux, as the
    /// baroclinic pressure gradient exerts no force between such columns.
    /// An element with a thin column is a subcell element
    /// ([`Self::subcell_elements`]): its layers move through the GLL subcell
    /// interfaces of the 2D wet/dry kernel ([`crate::solver::rhs::subcells`])
    /// instead of the DG volume term. With `F̄` the pass's flux through the
    /// interface (where it moved the element's mass on the subcells
    /// throughout; else the central `m·{{DU_avg2}}`, none beside a thin
    /// column), the layers sum to the 2D update node by node and `Ω` closes
    /// at the surface (the 2D kernel blocks a dry bank, its hydrostatic
    /// reconstruction giving `F̄ = 0`):
    ///
    /// - between two columns that are not thin each layer carries its share
    ///   of `F̄` and the central average of the columns' shear, as at the
    ///   faces ([`subcell_layer_fluxes`]); the pressure gradient's force
    ///   along the interface is its adjoint
    ///   ([`crate::solver::rhs::compute_pressure_gradient`]);
    /// - beside a thin column each carries its share of `F̄` alone.
    ///
    /// From 2026-10-04 to 2026-12-25 every interface carried the shares
    /// alone. A sheared current then crossed the element's face and stopped
    /// at its first subcell, a sixth of the element wide at P2, and all of
    /// its exchange went up or down there: at a cliff on the Frøya mesh, by
    /// 0.45 °C in ten minutes at 0.1 m/s (`notes/3d-numerics.md`, "The wall
    /// inside a shore element"). The growth at rest that had ruled the
    /// exchange out (an e-folding of 38 min) was the vertical advection's
    /// of the background stratification, cured by the reference.
    pub fn compute(
        &mut self,
        state: &Solution3D,
        barotropic: Option<BarotropicFlux>,
        mesh: &Mesh2D,
        ops: &DGOperators2D,
        geom: &GeometricFactors2D,
        sigma: &SigmaGrid,
        bathymetry: &Bathymetry2D,
        boundaries: &Boundaries3D,
        exterior: &Exterior3D,
        min_column_depth: f64,
        elements: Blocks,
    ) {
        let (nn, nfn, nl) = (ops.n_nodes, ops.n_face_nodes, self.n_levels);
        assert_eq!(state.n_levels, nl, "layer count of the state");
        let n1 = ops.n_1d;
        let n_sub = subcell_interfaces(n1);
        let d_sigma = sigma.d_sigma();
        self.set_d_sigma(d_sigma);
        self.tracers_omega_filled = false;
        let Self {
            hu: layer_hu,
            hv: layer_hv,
            face: layer_face,
            subcell: layer_subcell,
            subcell_elements,
            omega: layer_omega,
            volume_source,
            dt_over_depth,
            thin: thin_columns,
            fallback,
            metric,
            neighbourhood,
            equal_heights,
            heights,
            water,
            thin_at_heights,
            ..
        } = self;
        let metric = *metric;
        let thin_at_heights = *thin_at_heights;
        // The routes' heights (`crate::solver::rhs::routes`)
        if *equal_heights {
            let sigma_rho = sigma.sigma_rho();
            heights.resize(state.n_elements * nn * nl, 0.0);
            water.resize(state.n_elements * nn, Water::default());
            for k in elements.iter() {
                for flat in k * nn..(k + 1) * nn {
                    let (eta, bed) = (state.eta.data[flat], bathymetry.data[flat]);
                    water[flat] = Water { bed, surface: eta };
                    for (z, &s) in heights[flat * nl..(flat + 1) * nl]
                        .iter_mut()
                        .zip(sigma_rho)
                    {
                        *z = eta + s * (eta - bed);
                    }
                }
            }
        }
        let thin = |flat: usize| state.eta.data[flat] - bathymetry.data[flat] < min_column_depth;
        // The subcell elements: those the pass moved on the subcells
        // throughout (so the layers sum to its update node by node), and
        // those with a thin column (their interfaces then carry the column
        // transport's central value, none beside a thin column, and what
        // the pass moved otherwise is a volume source, below). An element
        // with a thin column whose layers moved by the DG pairs exchanged
        // transport along pairs which the pressure gradient does not
        // balance there (its force goes along the interfaces,
        // `crate::solver::rhs::baroclinic`), and moved its thin columns'
        // tracers with a volume term that is not monotone (0.3 °C beyond
        // the water around a film on a flat at a 0.1 m thin depth, 1.4 °C
        // at 240 s steps)
        for k in elements.iter() {
            let pass = barotropic.is_some_and(|b| {
                b.subcell[k * n_sub..(k + 1) * n_sub]
                    .iter()
                    .all(|f| f.is_finite())
            });
            subcell_elements[k] = pass || (k * nn..(k + 1) * nn).any(thin);
            fallback[k] = subcell_elements[k] && (!pass || central_shares());
        }
        let subcell_elements: &[bool] = subcell_elements;
        for k in elements.iter().filter(|&k| subcell_elements[k]) {
            for flat in k * nn..(k + 1) * nn {
                thin_columns[flat] = thin(flat);
            }
        }

        // 1. Nodal layer transports, corrected to DU_avg2, on the elements
        // and their face neighbours (whose transports the faces read)
        for_each_block(
            neighbourhood.faces(mesh, elements),
            [&mut layer_hu[..], &mut layer_hv[..], &mut dt_over_depth[..]],
            || (),
            |_, k, [hu_k, hv_k, dt_k]| {
                let bed = bathymetry.element(ElementIndex::new(k));
                for (i, &b) in bed.iter().enumerate() {
                    let idx = k * nn + i;
                    let depth = state.eta.data[idx] - b;
                    dt_k[i] = match barotropic {
                        Some(flux) if depth > 0.0 => flux.euler_dt[k] / depth,
                        _ => 0.0,
                    };
                    let column = idx * nl..(idx + 1) * nl;
                    let local = i * nl..(i + 1) * nl;
                    let (mut sum_u, mut sum_v) = (0.0, 0.0);
                    for (((hu, hv), (&u, &v)), &ds) in hu_k[local.clone()]
                        .iter_mut()
                        .zip(&mut hv_k[local.clone()])
                        .zip(state.u[column.clone()].iter().zip(&state.v[column]))
                        .zip(d_sigma)
                    {
                        *hu = depth * ds * u;
                        *hv = depth * ds * v;
                        sum_u += *hu;
                        sum_v += *hv;
                    }
                    let Some(barotropic) = barotropic else {
                        continue;
                    };
                    let (corr_u, corr_v) = (barotropic.hu[idx] - sum_u, barotropic.hv[idx] - sum_v);
                    for ((hu, hv), &ds) in hu_k[local.clone()]
                        .iter_mut()
                        .zip(&mut hv_k[local])
                        .zip(d_sigma)
                    {
                        *hu += ds * corr_u;
                        *hv += ds * corr_v;
                    }
                }
            },
        );
        let (layer_hu, layer_hv): (&[f64], &[f64]) = (layer_hu, layer_hv);

        // 2. Face fluxes: central average of the nodal transports, corrected
        // to the barotropic face flux
        for_each_block(
            elements,
            [&mut layer_face[..]],
            || (),
            |_, k, [face_k]| {
                let el = ElementIndex::new(k);
                for f in 0..4 {
                    let face_exterior = boundaries.exterior(mesh, el, f);
                    for (fi, &node) in ops.face_nodes[f].iter().enumerate() {
                        let (nx, ny) = geom.normal(k, f, fi);
                        let flat = k * nn + node;
                        let interior = flat * nl;
                        // The profile of the layer fluxes: central between
                        // elements, the interior's at open boundaries (the
                        // shear leaves with the flow) or central with a
                        // nesting parent's, none at walls
                        let across = match face_exterior {
                            FaceExterior::Element(nb) => Across::Node(
                                (nb.element * nn + ops.face_nodes[nb.face][nfn - 1 - fi]) * nl,
                            ),
                            FaceExterior::Open(tag) => match exterior.velocity {
                                Some([u, v]) if u.at(tag, flat, 0).is_some() => {
                                    let depth = state.eta.data[flat] - bathymetry.data[flat];
                                    Across::Parent(u, v, tag, depth)
                                }
                                _ => Across::Node(interior),
                            },
                            FaceExterior::Wall => Across::Nothing,
                        };
                        let local = f * nfn + fi;
                        let fluxes = &mut face_k[local * nl..(local + 1) * nl];
                        // A thin column on either side: no baroclinic
                        // exchange (the barotropic share only)
                        let blocked =
                            thin(flat) || matches!(across, Across::Node(e) if thin(e / nl));
                        let mut sum = 0.0;
                        for (l, flux) in fluxes.iter_mut().enumerate() {
                            let q_in = nx * layer_hu[interior + l] + ny * layer_hv[interior + l];
                            *flux = match across {
                                _ if blocked => 0.0,
                                Across::Node(e) => {
                                    0.5 * (q_in + nx * layer_hu[e + l] + ny * layer_hv[e + l])
                                }
                                Across::Parent(u, v, tag, depth) => {
                                    let u = u.at(tag, flat, l).expect("checked");
                                    let v = v.at(tag, flat, l).expect("checked");
                                    0.5 * (q_in + depth * d_sigma[l] * (nx * u + ny * v))
                                }
                                Across::Nothing => 0.0,
                            };
                            sum += *flux;
                        }
                        let Some(barotropic) = barotropic else {
                            continue;
                        };
                        let corr = barotropic.face[(k * 4 + f) * nfn + fi] - sum;
                        for (flux, &ds) in fluxes.iter_mut().zip(d_sigma) {
                            *flux += ds * corr;
                        }
                    }
                }
            },
        );
        let layer_face: &[f64] = layer_face;

        // 2b. Subcell interface fluxes of the subcell elements: the layers'
        // own transports corrected to the barotropic flux, its shares
        // beside a thin column
        let open_levels = sigma.sigma_w();
        for_each_block(
            elements,
            [&mut layer_subcell[..]],
            || (),
            |_, k, [sub_k]| {
                if !subcell_elements[k] {
                    sub_k.fill(0.0);
                    return;
                }
                let pass = barotropic.filter(|_| !central_shares()).and_then(|b| {
                    let fluxes = &b.subcell[k * n_sub..(k + 1) * n_sub];
                    fluxes.iter().all(|f| f.is_finite()).then_some(fluxes)
                });
                let mut metric = [(0.0, 0.0); MAX_N_1D];
                let mut interfaces = [(0.0, 0.0); MAX_N_1D + 1];
                for dir in 0..2 {
                    for line in 0..n1 {
                        let affine = line_metric(ops, geom, k, dir, line, &mut metric[..n1]);
                        telescoped_interfaces(
                            &ops.weights_1d,
                            &ops.dr_1d_row_major,
                            &metric[..n1],
                            affine,
                            &mut interfaces,
                        );
                        for a in 0..n1 - 1 {
                            let slot = subcell_slot(n1, dir, line, a);
                            let m = interfaces[a + 1];
                            let (ia, ib) = (
                                k * nn + line_node(n1, dir, line, a),
                                k * nn + line_node(n1, dir, line, a + 1),
                            );
                            let bar = pass.map(|fluxes| fluxes[slot]);
                            let fluxes = &mut sub_k[slot * nl..(slot + 1) * nl];
                            if !thin(ia) && !thin(ib) {
                                let rows = [ia, ib].map(|i| {
                                    let row = i * nl..(i + 1) * nl;
                                    [&layer_hu[row.clone()], &layer_hv[row]]
                                });
                                let depth = |i: usize| state.eta.data[i] - bathymetry.data[i];
                                let shares = shear_shares(depth(ia), depth(ib));
                                subcell_layer_fluxes(m, rows, shares, bar, d_sigma, fluxes);
                                continue;
                            }
                            let bar = bar.unwrap_or(0.0);
                            // Beside a thin column at equal heights: the
                            // fluxes of the column that is not thin, over
                            // the open height (the thin column's are its
                            // shares Δσ_l of their sum)
                            let deep = match (thin(ia), thin(ib)) {
                                (true, false) if thin_at_heights => Some((ib, ia)),
                                (false, true) if thin_at_heights => Some((ia, ib)),
                                _ => None,
                            };
                            match deep {
                                Some((deep, other)) => {
                                    let (eta, bed) = (state.eta.data[deep], bathymetry.data[deep]);
                                    let open = eta - bed.max(bathymetry.data[other]);
                                    let fraction = open / (eta - bed);
                                    for (l, flux) in fluxes.iter_mut().enumerate() {
                                        *flux = bar * open_height_share(open_levels, l, fraction);
                                    }
                                }
                                None => {
                                    for (flux, &ds) in fluxes.iter_mut().zip(d_sigma) {
                                        *flux = ds * bar;
                                    }
                                }
                            }
                        }
                    }
                }
            },
        );
        let layer_subcell: &[f64] = layer_subcell;

        // 3. Ω from the bed up
        let sigma_w = sigma.sigma_w();
        let residual = max_over_blocks(
            elements,
            [&mut layer_omega[..], &mut volume_source[..]],
            || {
                Pooled::take(
                    |s: &OmegaScratch| s.fits(nn, nfn, nl, n_sub),
                    || OmegaScratch::new(nn, nfn, nl, n_sub),
                )
            },
            |scratch, k, [omega_k, source_k]| {
                let OmegaScratch {
                    hu,
                    hv,
                    face,
                    sub,
                    layer_div,
                    div,
                    source,
                    levels,
                } = &mut **scratch;
                // The rivers' volume sources of the layers, per node (their
                // profiles follow each node's depth)
                let rivers = barotropic
                    .and_then(|b| b.rivers)
                    .filter(|r| !r.rivers.in_element(k).is_empty());
                source.fill(0.0);
                // Every layer's divergence, `[node][level]`
                if subcell_elements[k] {
                    for l in 0..nl {
                        for i in 0..nn {
                            hu[i] = layer_hu[(k * nn + i) * nl + l];
                            hv[i] = layer_hv[(k * nn + i) * nl + l];
                        }
                        for (slot, flux) in face.iter_mut().enumerate() {
                            *flux = layer_face[((k * 4 * nfn) + slot) * nl + l];
                        }
                        for (slot, flux) in sub.iter_mut().enumerate() {
                            *flux = layer_subcell[(k * n_sub + slot) * nl + l];
                        }
                        subcell_divergence_element(ops, geom, k, hu, hv, sub, face, layer_div);
                        for (i, &d) in layer_div.iter().enumerate() {
                            div[i * nl + l] = d;
                        }
                    }
                    // A thin column's levels take their shares of its
                    // divergence: its interfaces to the columns that are not
                    // thin hold the other side's fluxes
                    if thin_at_heights {
                        for i in (0..nn).filter(|&i| thin(k * nn + i)) {
                            let div = &mut div[i * nl..(i + 1) * nl];
                            let total: f64 = div.iter().sum();
                            for (d, &ds) in div.iter_mut().zip(d_sigma) {
                                *d = ds * total;
                            }
                        }
                    }
                } else {
                    let block = k * nn * nl..(k + 1) * nn * nl;
                    transport_divergence_levels(
                        ops,
                        geom,
                        metric,
                        k,
                        &layer_hu[block.clone()],
                        &layer_hv[block],
                        &layer_face[k * 4 * nfn * nl..(k + 1) * 4 * nfn * nl],
                        div,
                        levels,
                    );
                }
                let mut largest = 0.0_f64;
                for i in 0..nn {
                    let idx = k * nn + i;
                    let div = &div[i * nl..(i + 1) * nl];
                    let rate = match barotropic {
                        Some(barotropic) => barotropic.eta_rate[idx],
                        None => -div.iter().sum::<f64>(),
                    };
                    let omega = &mut omega_k[i * (nl + 1)..(i + 1) * (nl + 1)];
                    if let Some(rivers) = rivers {
                        source.fill(0.0);
                        rivers.add_layer_rates(k, i, source);
                    }
                    omega[0] = 0.0;
                    for l in 0..nl {
                        omega[l + 1] = omega[l] - div[l] - d_sigma[l] * rate + source[l];
                    }
                    let residual = omega[nl];
                    largest = largest.max(residual.abs());
                    // The layers take the residual as a volume source in
                    // proportion to Δσ_l, which closes Ω at the surface
                    for (w, &s) in omega.iter_mut().zip(sigma_w) {
                        *w -= (s + 1.0) * residual;
                    }
                    source_k[i] = -residual;
                }
                largest
            },
        );
        self.surface_residual = residual.max(0.0);
    }

    /// σ-thickness `Δσ_l` of the layers (uniform until the first
    /// [`Self::compute`]).
    pub fn d_sigma(&self) -> &[f64] {
        &self.d_sigma
    }

    /// Set the layers' σ-thicknesses (and their reciprocal pair sums, which
    /// the vertical advection reads: [`ColumnCells`]); [`Self::compute`]
    /// sets the grid's.
    pub fn set_d_sigma(&mut self, d_sigma: &[f64]) {
        self.d_sigma.copy_from_slice(d_sigma);
        inverse_pair_sums(d_sigma, &mut self.inverse_pairs);
    }

    /// With [`Self::net_vertical_flux`]: every element's largest rate (1/s)
    /// at which the water its tracers' vertical scheme carries crosses a
    /// layer, into `out` (`[element]`): `|Ω̃|/H_z`, with `Ω̃` the mean over
    /// the layer's two σ-surfaces of `Ω` and the routes' climbs together,
    /// as the time step's vertical bound takes `Ω`'s own
    /// (`Hydrostatic3D::compute_dt`), over columns of depth `depth(node)`
    /// (the flat node index). Zero for an element whose climbs the
    /// vertical scheme does not take: none routed, or one on the subcells
    /// without [`Self::shore_routes`]. The stages put an element on the
    /// subcells where its depth-mean flow, `flow_depth(node)` deep (`depth`'s
    /// unless that has a bed of its own), is under `subcell_depth` (the 2D
    /// kernel's, twice the thin depth), and these transports, taken at a state
    /// outside the stages, know only its thin columns: an element with a
    /// column between the two had its pairs' climbs counted here until
    /// 2026-12-10, though no scheme carries them (the 2 m seiche over the
    /// 2926 patch was bound at 2.70 s in its first minute by such an
    /// element, for 3.89 s). With the shore routes an element on the
    /// subcells counts, its columns that are not thin: with the fluxes
    /// these transports hold through its interfaces, or, for one with a
    /// column between the two depths, with the central flux of its
    /// columns' transports there ([`central_subcell_fluxes`]: the pass's
    /// own are not held outside the stages).
    pub fn net_vertical_rates_into(
        &self,
        ops: &DGOperators2D,
        geom: &GeometricFactors2D,
        depth: impl Fn(usize) -> f64 + Sync,
        flow_depth: impl Fn(usize) -> f64 + Sync,
        subcell_depth: f64,
        out: &mut [f64],
    ) {
        let (nn, nl) = (ops.n_nodes, self.n_levels);
        for_each_block(
            out.len(),
            [out],
            || TransportScratch::take(ops, nl),
            |scratch, k, [rate]| {
                let element = self.element(k);
                rate[0] = 0.0;
                if !climbs_in_vertical_scheme(&element) {
                    return;
                }
                // On the subcells in the stages, a pairs' element here
                let between = !element.subcell_element
                    && on_subcells((0..nn).map(|i| flow_depth(k * nn + i)), subcell_depth);
                if between && !element.shore_routes {
                    return;
                }
                let scratch: &mut TransportScratch = scratch;
                let TransportScratch {
                    climbs, div_levels, ..
                } = scratch;
                let up = &mut climbs[..nn * (nl - 1)];
                if between {
                    let fluxes = &mut div_levels[..subcell_interfaces(ops.n_1d) * nl];
                    central_subcell_fluxes(ops, geom, k, &element, fluxes);
                    shore_routes_of::<0>(
                        ops,
                        geom,
                        k,
                        &element,
                        fluxes,
                        &[false; MAX_NODES][..nn],
                        [],
                        &mut [],
                        up,
                        false,
                    );
                } else {
                    element_climbs(ops, geom, k, &element, up);
                }
                for i in 0..nn {
                    // (a thin column is the 2D module's)
                    if element.subcell_element && element.thin[i] {
                        continue;
                    }
                    let mass = geom.node_mass(k, i);
                    let omega = &element.omega[i * (nl + 1)..][..nl + 1];
                    let up = &up[i * (nl - 1)..][..nl - 1];
                    // Through the σ-surface `s` (`Ω`'s index; the climbs
                    // pass the inner ones)
                    let net = |s: usize| {
                        omega[s]
                            + if (1..nl).contains(&s) {
                                up[s - 1] / mass
                            } else {
                                0.0
                            }
                    };
                    let depth = depth(k * nn + i);
                    for (l, &d_sigma) in self.d_sigma.iter().enumerate() {
                        let mean = 0.5 * (net(l) + net(l + 1));
                        rate[0] = rate[0].max(mean.abs() / (d_sigma * depth));
                    }
                }
            },
        );
    }

    /// The volume the tracers' vertical scheme carries through every
    /// σ-surface of the elements `elements`, kept for the tracers' kernel
    /// ([`apply_tracer_transport_3d`]) until the next [`Self::compute`]:
    /// `Ω` with the routes' climbs where [`Self::net_vertical_flux`] puts
    /// them in the vertical scheme, `Ω` in every other element. The same
    /// numbers as the kernel forms without this; a caller that splits the
    /// volume into an explicit and an implicit part
    /// (`Hydrostatic3D::with_implicit_vertical_advection`) fills it first
    /// and splits [`Self::tracers_omega_mut`] beside `Ω`, since the climbs
    /// are no part of `Ω`.
    pub fn fill_tracers_omega(
        &mut self,
        ops: &DGOperators2D,
        geom: &GeometricFactors2D,
        elements: Blocks,
    ) {
        let (nn, nl) = (ops.n_nodes, self.n_levels);
        let mut net = std::mem::take(&mut self.omega_tracers);
        net.resize(self.omega.len(), 0.0);
        self.tracers_omega_filled = false;
        let transport = &*self;
        for_each_block(
            elements,
            [&mut net[..]],
            || TransportScratch::take(ops, nl),
            |scratch, k, [net]| {
                let element = transport.element(k);
                net.copy_from_slice(element.omega);
                if !climbs_in_vertical_scheme(&element) {
                    return;
                }
                let up = &mut scratch.climbs[..nn * (nl - 1)];
                element_climbs(ops, geom, k, &element, up);
                for i in 0..nn {
                    // Cell `s` passes `up[s] / mass` to the cell above it,
                    // through the surface that is `Ω`'s `s + 1`
                    let mass = geom.node_mass(k, i);
                    let net = &mut net[i * (nl + 1)..][..nl + 1];
                    let up = &up[i * (nl - 1)..][..nl - 1];
                    for (s, &climb) in up.iter().enumerate() {
                        net[s + 1] += climb / mass;
                    }
                }
            },
        );
        self.omega_tracers = net;
        self.tracers_omega_filled = true;
    }

    /// The volume of [`Self::fill_tracers_omega`] (`[element][node][n_levels
    /// + 1]`), if it was filled since the last [`Self::compute`].
    pub fn tracers_omega_mut(&mut self) -> Option<&mut [f64]> {
        self.tracers_omega_filled
            .then_some(&mut self.omega_tracers[..])
    }

    /// Element `k`'s block of every field the transport kernels read.
    fn element(&self, k: usize) -> ElementTransport<'_> {
        // Every field is `[element][…]`
        let n_elements = self.subcell_elements.len();
        fn block_of<T>(values: &[T], k: usize, n_elements: usize) -> std::ops::Range<usize> {
            let len = values.len() / n_elements;
            k * len..(k + 1) * len
        }
        let block = |values: &'_ [f64]| block_of(values, k, n_elements);
        ElementTransport {
            n_levels: self.n_levels,
            hu: &self.hu[block(&self.hu)],
            hv: &self.hv[block(&self.hv)],
            face: &self.face[block(&self.face)],
            subcell: &self.subcell[block(&self.subcell)],
            subcell_element: self.subcell_elements[k],
            omega: &self.omega[block(&self.omega)],
            dt_over_depth: &self.dt_over_depth[block(&self.dt_over_depth)],
            thin: &self.thin[block_of(&self.thin, k, n_elements)],
            d_sigma: &self.d_sigma,
            inverse_pairs: &self.inverse_pairs,
            metric: self.metric,
            heights: if self.equal_heights {
                &self.heights[block_of(&self.heights, k, n_elements)]
            } else {
                &[]
            },
            water: if self.equal_heights {
                &self.water[block_of(&self.water, k, n_elements)]
            } else {
                &[]
            },
            thin_at_heights: self.thin_at_heights,
            shore_routes: self.shore_routes && self.equal_heights,
            net_vertical_flux: self.net_vertical_flux,
            omega_tracers: if self.tracers_omega_filled {
                &self.omega_tracers[block(&self.omega_tracers)]
            } else {
                &[]
            },
        }
    }

    /// Add the inventory tendency of [`Self::volume_source`]'s water to
    /// `rhs` (`∂(H C)/∂t` of a field `field` over cells of σ-thickness
    /// `cells`: the layers' `Δσ_l`, or the w-cells' of
    /// [`w_cell_thicknesses`], whose sources are the layers', averaged, see
    /// [`apply_w_point_transport_3d`]): `Δσ_c s C`, the water at the concentration
    /// it joins, so the source changes no concentration (constancy) and
    /// adds exactly what its volume holds (conservation).
    ///
    /// `C` is the node's own value. In the elements of `pooled` (and the
    /// subcell elements without the pass's interface fluxes,
    /// [`Self::fallback`]) the barotropic pass kept only the element
    /// balance, or the layers' divergence is not the pass's, and the nodal
    /// sources
    /// hold its nodal residual besides the element's true source: water the
    /// pass moved from the nodes with a negative source to those with a
    /// positive one. There a node that loses water loses it at its own
    /// value, and a node that gains water gains it at the mean value of
    /// what the others lost,
    ///
    /// ```text
    ///     C_pool = Σ_{s_i < 0} w_i J_i |s_i| C_i / Σ_{s_i < 0} w_i J_i |s_i|
    /// ```
    ///
    /// per cell (what it gains beyond what they lost, the element's true
    /// source, at its own). The residual then moves the tracer with the
    /// water: the element's inventory changes by its true source's only,
    /// and every node's new value is a mean of values the element held,
    /// with weights that are not negative. At one concentration for every
    /// node (the element's mean, as before 2026-11-22) a node that lost
    /// water kept `C_i + |s|Δt (C_i − C̄)/(V − |s|Δt)`, further from the
    /// mean than it was.
    pub fn add_volume_sources(
        &self,
        rhs: &mut [f64],
        field: &[f64],
        cells: &[f64],
        geom: &GeometricFactors2D,
        pooled: &[bool],
        elements: Blocks,
    ) {
        let nc = cells.len();
        let n_elements = self.subcell_elements.len();
        let nn = self.volume_source.len() / n_elements.max(1);
        for_each_block(
            elements,
            [&mut rhs[..n_elements * nn * nc]],
            || (),
            |_, k, [rhs_k]| {
                let source = &self.volume_source[k * nn..(k + 1) * nn];
                let field_k = &field[k * nn * nc..(k + 1) * nn * nc];
                // What the element's nodes lose and gain (m³/s per unit of
                // the reference element's area)
                let (mut lost, mut gained) = (0.0, 0.0);
                if pooled.get(k).copied().unwrap_or(false) || self.fallback[k] {
                    for (i, &s) in source.iter().enumerate() {
                        let rate = geom.node_mass(k, i) * s;
                        lost += (-rate).max(0.0);
                        gained += rate.max(0.0);
                    }
                }
                if lost <= 0.0 || gained <= 0.0 {
                    for (i, &s) in source.iter().enumerate() {
                        for (c, &dc) in cells.iter().enumerate() {
                            rhs_k[i * nc + c] += dc * s * field_k[i * nc + c];
                        }
                    }
                    return;
                }
                // The share of a gain that is the others' loss
                let share = (lost / gained).min(1.0);
                for (c, &dc) in cells.iter().enumerate() {
                    let mut pool = 0.0;
                    for (i, &s) in source.iter().enumerate() {
                        if s < 0.0 {
                            pool -= geom.node_mass(k, i) * s * field_k[i * nc + c];
                        }
                    }
                    let pool = pool / lost;
                    for (i, &s) in source.iter().enumerate() {
                        let own = field_k[i * nc + c];
                        let value = if s > 0.0 {
                            share * pool + (1.0 - share) * own
                        } else {
                            own
                        };
                        rhs_k[i * nc + c] += dc * s * value;
                    }
                }
            },
        );
    }
}

/// The reciprocals `1/(Δσ_{c−1} + Δσ_c)` of the summed σ-thicknesses of
/// neighbouring cells `d_sigma` into `out` (one per cell, entry `c` for the
/// surface below cell `c`; entry 0, the bed, is 0): [`ColumnCells`]'s table,
/// once per grid where the vertical advection would divide per column.
pub fn inverse_pair_sums(d_sigma: &[f64], out: &mut [f64]) {
    debug_assert_eq!(out.len(), d_sigma.len());
    if let Some(bed) = out.first_mut() {
        *bed = 0.0;
    }
    for c in 1..d_sigma.len() {
        out[c] = 1.0 / (d_sigma[c - 1] + d_sigma[c]);
    }
}

/// [`inverse_pair_sums`] into a new vector.
pub fn inverse_pair_sums_of(d_sigma: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; d_sigma.len()];
    inverse_pair_sums(d_sigma, &mut out);
    out
}

/// A column's cells as the vertical advection ([`column_vertical_flux`])
/// reads them: their σ-thicknesses, and the reciprocals of neighbouring
/// cells' summed thicknesses tabled once per grid ([`inverse_pair_sums`]):
/// Akima's gradients and surface values divide by nothing but those.
#[derive(Clone, Copy, Debug)]
pub struct ColumnCells<'a> {
    /// `Δσ_c` of each cell, bed first.
    pub d_sigma: &'a [f64],
    /// `1/(Δσ_{c−1} + Δσ_c)` at the surface below cell `c` (`c ≥ 1`).
    pub inverse_pairs: &'a [f64],
}

/// σ-thicknesses of the w-cells of layers of σ-thickness `d_sigma` into
/// `out` (one more): half the bed layer, the mean of each pair of adjacent
/// layers, half the top layer (see [`apply_w_point_transport_3d`]). They
/// sum to one, and a w-cell's thickness is `D` times its value.
pub fn w_cell_thicknesses(d_sigma: &[f64], out: &mut [f64]) {
    let nl = d_sigma.len();
    assert_eq!(out.len(), nl + 1, "w-cells of {nl} layers");
    out[0] = 0.5 * d_sigma[0];
    for j in 1..nl {
        out[j] = 0.5 * (d_sigma[j - 1] + d_sigma[j]);
    }
    out[nl] = 0.5 * d_sigma[nl - 1];
}

/// One element's layers of [`LayerTransport::compute`]: a layer's nodal
/// transport and face fluxes, the divergence of every layer, and the
/// layers' volume sources.
struct OmegaScratch {
    hu: Vec<f64>,
    hv: Vec<f64>,
    face: Vec<f64>,
    /// A layer's subcell interface fluxes
    sub: Vec<f64>,
    /// A layer's divergence (subcell elements)
    layer_div: Vec<f64>,
    /// Every layer's divergence, `[node][level]`
    div: Vec<f64>,
    source: Vec<f64>,
    levels: LevelScratch,
}

impl OmegaScratch {
    fn new(nn: usize, nfn: usize, nl: usize, n_sub: usize) -> Self {
        Self {
            hu: vec![0.0; nn],
            hv: vec![0.0; nn],
            face: vec![0.0; 4 * nfn],
            sub: vec![0.0; n_sub],
            layer_div: vec![0.0; nn],
            div: vec![0.0; nn * nl],
            source: vec![0.0; nl],
            levels: LevelScratch::new(nn, nl),
        }
    }

    fn fits(&self, nn: usize, nfn: usize, nl: usize, n_sub: usize) -> bool {
        self.hu.len() == nn
            && self.face.len() == 4 * nfn
            && self.sub.len() == n_sub
            && self.div.len() == nn * nl
            && self.source.len() == nl
    }
}

/// What lies across a face for the layer volume fluxes.
#[derive(Clone, Copy)]
enum Across<'a> {
    /// A node's layer transports, at this offset.
    Node(usize),
    /// A nesting parent's velocity, over the interior's depth.
    Parent(
        ExteriorField<'a>,
        ExteriorField<'a>,
        crate::mesh::data::BoundaryTag,
        f64,
    ),
    /// A wall.
    Nothing,
}

/// Layer thickness `H_z = D·Δσ` (m), floored at the same small positive value
/// as the 3D advection kernels, so that dividing an inventory by it is safe.
#[inline]
pub fn layer_thickness_of(depth: f64, d_sigma: f64) -> f64 {
    (depth * d_sigma).max(crate::solver::rhs::advection_3d::MIN_LAYER_THICKNESS)
}

/// The volume of a cell of σ-thickness `d_sigma` per unit area, `D·Δσ` (m),
/// zero where the column has no water. Inventories hold exactly this
/// volume's content: [`layer_thickness_of`]'s floor guards divisions only,
/// and as an inventory's volume it gave a node wetting from dry the
/// concentration of the floor's phantom water (1e-12 m; 2.3e-7 of a 4 μm
/// film's tracers at a beach's wetting front, TODO P1.3).
#[inline]
pub fn layer_volume_of(depth: f64, d_sigma: f64) -> f64 {
    (depth * d_sigma).max(0.0)
}

/// Depth (m) below which a node's (or, as a mean, an element's) tracers are
/// left as they were: it holds no water to define a concentration.
pub const DRY_DEPTH: f64 = 1e-6;

/// Multiply a field by the thickness of its cells under `η`: concentration
/// `C` → inventory `H_z C`, with `H_z = D·Δσ` for the σ-thicknesses
/// `d_sigma` of the cells in a column (the layers' [`SigmaGrid::d_sigma`],
/// or the w-cells' of [`w_cell_thicknesses`] for a field at the w-points),
/// zero without water ([`layer_volume_of`]), on `elements`.
pub fn to_inventory(
    tracer: &mut [f64],
    eta: &[f64],
    d_sigma: &[f64],
    bathymetry: &Bathymetry2D,
    elements: Blocks,
) {
    let (nn, nl) = (bathymetry.n_nodes, d_sigma.len());
    let n_elements = bathymetry.n_elements;
    for_each_block(
        elements,
        [&mut tracer[..n_elements * nn * nl]],
        || (),
        |_, k, [block]| {
            let nodes = k * nn..(k + 1) * nn;
            for ((column, &e), &b) in block
                .chunks_exact_mut(nl)
                .zip(&eta[nodes.clone()])
                .zip(&bathymetry.data[nodes])
            {
                for (c, &ds) in column.iter_mut().zip(d_sigma) {
                    *c *= layer_volume_of(e - b, ds);
                }
            }
        },
    );
}

/// [`to_inventory`] of the concentrations `values` into `q`, on `elements`:
/// the bits of copying them there first, in one pass. Not in the flushed
/// elements of `merged`, whose inventories are not their nodes' values
/// times their volumes within a step ([`MergedCells::pass_through`]).
pub fn inventory_of(
    q: &mut [f64],
    values: &[f64],
    eta: &[f64],
    d_sigma: &[f64],
    bathymetry: &Bathymetry2D,
    merged: Option<&MergedCells>,
    elements: Blocks,
) {
    let (nn, nl) = (bathymetry.n_nodes, d_sigma.len());
    let n_elements = bathymetry.n_elements;
    for_each_block(
        elements,
        [&mut q[..n_elements * nn * nl]],
        || (),
        |_, k, [block]| {
            if merged.is_some_and(|m| m.is_flushed(k)) {
                return;
            }
            let nodes = k * nn..(k + 1) * nn;
            let values = &values[k * nn * nl..(k + 1) * nn * nl];
            for (((column, values), &e), &b) in block
                .chunks_exact_mut(nl)
                .zip(values.chunks_exact(nl))
                .zip(&eta[nodes.clone()])
                .zip(&bathymetry.data[nodes])
            {
                for ((q, &c), &ds) in column.iter_mut().zip(values).zip(d_sigma) {
                    *q = c * layer_volume_of(e - b, ds);
                }
            }
        },
    );
}

/// [`to_inventory`] of `values` into `q` at the nodes with (almost) no water
/// only, shallower than `DRY_DEPTH`, where [`from_inventory`] keeps the last
/// value: their inventories become that value's, the rest are left alone
/// (on `elements`; not in the flushed elements of `merged`, as
/// [`inventory_of`]).
pub fn dry_inventories(
    q: &mut [f64],
    values: &[f64],
    eta: &[f64],
    d_sigma: &[f64],
    bathymetry: &Bathymetry2D,
    merged: Option<&MergedCells>,
    elements: Blocks,
) {
    let (nl, nn) = (d_sigma.len(), bathymetry.n_nodes);
    let n_elements = bathymetry.n_elements;
    for_each_block(
        elements,
        [&mut q[..n_elements * nn * nl]],
        || (),
        |_, k, [block]| {
            if merged.is_some_and(|m| m.is_flushed(k)) {
                return;
            }
            for (i, column) in block.chunks_exact_mut(nl).enumerate() {
                let idx = k * nn + i;
                let depth = eta[idx] - bathymetry.data[idx];
                if depth < DRY_DEPTH {
                    let values = &values[idx * nl..(idx + 1) * nl];
                    for ((q, &c), &ds) in column.iter_mut().zip(values).zip(d_sigma) {
                        *q = c * layer_volume_of(depth, ds);
                    }
                }
            }
        },
    );
}

/// Inventory `q = H_z C` → concentration, written to `out`, for cells of
/// σ-thickness `d_sigma` in a column (as [`to_inventory`]), on `elements`:
/// `C = q / H_z` at every node.
///
/// - A node with (almost) no water, shallower than `DRY_DEPTH`, keeps the
///   value `out` already holds (the last concentration) instead of dividing
///   by a vanishing layer: a dry node keeps its last wet value.
/// - The cells of a group of `merged` (thin cells that lose more than their
///   water in a stage, with the neighbours they are carried with) take the
///   group's inventory over its volume, whether they hold water or not
///   ([`crate::solver::rhs::MergedCells`]).
/// - A flushed element of `merged` takes its inventory over its volume at a
///   step's `end`, and before that the value that passes its inflow
///   through ([`MergedCells::pass_through`]), which is not its
///   inventory's: do not set its inventory from it (`inventory_of`).
///
/// Converting back with [`to_inventory`] keeps each node's inventory, and
/// each group's.
///
/// Until 2026-11-22 the elements where the barotropic pass kept only the
/// element balance took the element's mean per level plus each node's
/// departure from the mean of its last values. That kept a constant
/// constant and the element's inventory, but not a node's value in range:
/// with water moving from a node at 8° to one at 12°, both rose by the
/// shift of the mean. Their nodal residual is now moved with its water
/// ([`LayerTransport::add_volume_sources`]), so the nodal quotient is
/// constant for a constant tracer there too, and no value is flattened
/// along a σ-level (the mean alone drove 0.1–1 m/s at rest over the Frøya
/// bed, 2026-10-03: across a shoreline element spanning 0.6 to 105 m of
/// water a σ-level crosses 100 m of depth).
pub fn from_inventory(
    q: &[f64],
    eta: &[f64],
    d_sigma: &[f64],
    bathymetry: &Bathymetry2D,
    geom: &GeometricFactors2D,
    merged: Option<&MergedCells>,
    out: &mut [f64],
    elements: Blocks,
    end: bool,
) {
    let keep = |_: usize, _: &mut [f64]| {};
    from_inventory_after(
        q, eta, d_sigma, bathymetry, geom, merged, out, elements, end, keep,
    );
}

/// [`from_inventory`] with the last values written by `last(k, out_k)`
/// into element `k`'s block of `out` first (a copy from another buffer,
/// say): the bits of writing them to `out` before the call, in one pass
/// over the field.
#[allow(clippy::too_many_arguments)]
pub fn from_inventory_after(
    q: &[f64],
    eta: &[f64],
    d_sigma: &[f64],
    bathymetry: &Bathymetry2D,
    geom: &GeometricFactors2D,
    merged: Option<&MergedCells>,
    out: &mut [f64],
    elements: Blocks,
    end: bool,
    last: impl Fn(usize, &mut [f64]) + Sync + Send,
) {
    let nl = d_sigma.len();
    let nn = bathymetry.n_nodes;
    let n_elements = bathymetry.n_elements;
    for_each_block(
        elements,
        [&mut out[..n_elements * nn * nl]],
        || (),
        |_, k, [out_k]| {
            last(k, out_k);
            let bed = bathymetry.element(ElementIndex::new(k));
            let eta_k = &eta[k * nn..(k + 1) * nn];
            let q_k = &q[k * nn * nl..(k + 1) * nn * nl];
            let merged = merged.filter(|m| m.in_element(k));
            for (i, (&e, &b)) in eta_k.iter().zip(bed).enumerate() {
                if e - b < DRY_DEPTH || merged.is_some_and(|m| m.carries(k, i)) {
                    continue;
                }
                for (l, &ds) in d_sigma.iter().enumerate() {
                    out_k[i * nl + l] = q_k[i * nl + l] / layer_thickness_of(e - b, ds);
                }
            }
            if let Some(merged) = merged {
                merged.convert_element(k, q_k, eta_k, bed, d_sigma, geom, out_k);
            }
        },
    );
    // The flushed elements read their neighbours' values
    if let Some(merged) = merged {
        merged.pass_through(q, eta, d_sigma, bathymetry, geom, out, elements, end);
    }
}

/// The form of the horizontal momentum advection `∇·(Q_l u_l)` within the
/// elements ([`apply_momentum_transport_3d`]). Both are conservative and keep
/// a uniform velocity uniform; they differ by aliasing only.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MomentumAdvectionForm {
    /// Split (flux-differencing) form, `½[∇·(Qu) + Q·∇u + u∇·Q]`
    /// ([`advective_divergence_element`]): kinetic-energy preserving within
    /// the elements (Gassner, Winters & Kopriva 2016), so the advection only
    /// removes kinetic energy, at the upwind faces. The default: in the
    /// conservative form the aliasing feeds the grid-scale shear instability
    /// of a sharp interface, and the P2 lock exchange blew up without
    /// horizontal viscosity (as did the P2 fjord estuary with ν = 5 m²/s);
    /// in this form both run with none.
    #[default]
    Split,
    /// Strong conservative form, the DG divergence of `Q_l u_l` at the nodes
    /// ([`transport_divergence_element`]). For comparison.
    Conservative,
}

/// A tracer for [`apply_tracer_transport_3d`]: its concentration and
/// where its inventory tendency goes, its exterior values, and the
/// reference stratification its vertical reconstruction is taken about, if
/// any (`[element][node][level]`: the reference profile at the stage's
/// levels, [`crate::solver::rhs::ReferenceFields::tracers`]).
pub struct AdvectedTracer<'a> {
    /// Overwritten with the inventory tendency (layout of [`Solution3D`]).
    pub rhs: &'a mut [f64],
    /// The concentration (layout of [`Solution3D`]).
    pub tracer: &'a [f64],
    /// The exterior value on inflow through a physical boundary.
    pub bc: &'a dyn TracerBoundaryCondition3D,
    /// A nesting parent's values outside its open faces, which take the
    /// place of `bc`'s where they have one.
    pub exterior: Option<ExteriorField<'a>>,
    /// The reference stratification of the vertical reconstruction.
    pub reference: Option<&'a [f64]>,
    /// The tracer's physical range `(min, max)`, which the water leaving an
    /// end layer stays within ([`UNBOUNDED`] for none).
    pub range: (f64, f64),
}

/// The [`AdvectedTracer::range`] of a tracer with no bounds.
pub const UNBOUNDED: (f64, f64) = (f64::NEG_INFINITY, f64::INFINITY);

impl<'a> AdvectedTracer<'a> {
    /// `tracer` into `rhs` with `bc`'s exterior values, no parent, no
    /// reference and no range.
    pub fn new(
        rhs: &'a mut [f64],
        tracer: &'a [f64],
        bc: &'a dyn TracerBoundaryCondition3D,
    ) -> Self {
        Self {
            rhs,
            tracer,
            bc,
            exterior: None,
            reference: None,
            range: UNBOUNDED,
        }
    }
}

/// Overwrite each tracer's `rhs` with the inventory tendency `∂(H_z C)/∂t`
/// of its concentration `C`, advected by the layer transports `transport`:
///
/// ```text
///     ∂(H_z C)_l/∂t = −∇·(Q_l C_l) − (Ω_{l+1/2} C_{l+1/2} − Ω_{l−1/2} C_{l−1/2})
/// ```
///
/// Horizontally the nodal flux is `Q_l C_l` and the face flux `F_l C↑`, with
/// `C↑` the concentration upwind of the layer's face flux `F_l`: the element's
/// own on outflow, the neighbour's on inflow, and the tracer's `bc` exterior
/// value on inflow through a physical boundary (a nesting parent's value, from
/// its `exterior`, where it has one). Vertically `C_{l±1/2}` is reconstructed
/// by `vertical` ([`VerticalAdvection`]).
///
/// For constant `C` the tendency is `C·(−∇·Q_l − δΩ_l) = C·Δσ_l ∂η/∂t`, the
/// change of the layer's thickness: constancy. Both fluxes are single-valued
/// on each face, so the inventory is conserved.
///
/// With a `reference`, at every σ-surface the surface value is `vertical`'s,
/// less the share `ψ` of the reference's own departure from the centred
/// value:
///
/// ```text
///     C_s = V(C)_s − ψ_s [V(C_ref)_s − ½(C_ref,l−1 + C_ref,l)],
///     ψ_s = clamp((C_l − C_l−1)/(C_ref,l − C_ref,l−1), 0, 1),
/// ```
///
/// with both reconstructions taken for the same `Ω`, the correction moving
/// `C_s` towards the column's centred value `½(C_l−1 + C_l)` and never past
/// it (so a bounded `V` stays bounded where its limiter clipped `C` but not
/// `C_ref`). In a column at its
/// reference (`ψ = 1`) this is the centred value, so about a fluid resting
/// in the reference the flux of the background is the arithmetic mean to
/// first order, whatever `V` does to the departures. A dissipative or
/// higher-order `V` otherwise feeds a grid-scale instability of the
/// stratified rest state: it mixes the background at a rate set by the
/// perturbation's own `|Ω|`, and that drives the perturbation (TODO P1.3,
/// `docs/stratified-rest-over-steep-beds.md`: e-folding 26–75 min on the
/// Frøya coastline mesh for upwind to the Hermite mean; centred holds).
/// [`crate::solver::rhs::add_reference_advection`] then turns the
/// reference's arithmetic mean into its tangent, the advection that is the
/// pressure gradient's adjoint.
///
/// - A uniform tracer stays uniform (`ψ = 0`): constancy, whatever the
///   reference.
/// - A column stratified like its reference at a fraction of its strength
///   (`C = a + b C_ref`, `0 < b ≤ 1`) has `ψ = b`, and its surface values are
///   exactly centred (every [`VerticalAdvection`] commutes with
///   `C → a + bC` for `b > 0`).
/// - Jumps beyond the reference's, or against it, keep `V`'s full limiting
///   (fronts).
/// - The flux is single-valued on every surface: conservative.
///
/// Up to two tracers go through each element together, sharing
/// its transports; each tracer's tendency is what it would be alone, to the
/// bit.
#[allow(clippy::too_many_arguments)]
pub fn apply_tracer_transport_3d<const N: usize>(
    tracers: [AdvectedTracer; N],
    transport: &LayerTransport,
    mesh: &Mesh2D,
    ops: &DGOperators2D,
    geom: &GeometricFactors2D,
    boundaries: &Boundaries3D,
    vertical: VerticalAdvection,
    elements: Blocks,
) {
    let cells = Cells::Layers;
    advect_fields(
        tracers, transport, cells, mesh, ops, geom, boundaries, vertical, elements,
    );
}

/// [`apply_tracer_transport_3d`] of fields that live at the w-points
/// (`n_levels + 1` per column, bed first: the turbulence of
/// [`crate::physics::GlsMixing`]; ROMS `gls_corstep`), over the control
/// volumes around them (the w-cells) and with the transports of the layers
/// `layers`, averaged to them.
///
/// The w-cell of an interior w-point spans from the centre of the layer
/// below to the centre of the layer above; those of the bed and the surface
/// are the lower half of the bed layer and the upper half of the top layer
/// ([`w_cell_thicknesses`]). Each carries half of the horizontal transport
/// of the two layers it overlaps, nodally and on the faces, and passes the
/// mean of the layer's two `Ω` through a layer centre (none through the bed
/// and the surface). Averaging the continuity of the two layers gives the
/// w-cell's (its volume source is the layers', [`LayerTransport::volume_source`]
/// over [`w_cell_thicknesses`]), so these fields keep the constancy and
/// conservation of [`apply_tracer_transport_3d`]. The end w-cells shed
/// without the bound of [`LayerTransport::dt_over_depth`]. Each element's
/// w-cells are built as the kernel reaches it, from its layers' block: no
/// second copy of the transports.
///
/// The bed and surface w-points hold boundary values (the closure's, which
/// it sets again after every step), not means over their w-cells: with
/// three w-points or more the vertical reconstruction takes them as their
/// interior neighbours' (zero gradient), so that what flows through the end
/// layers' centres is the interior's. They are read as they are everywhere
/// else, so their own tendencies are not those of their neighbours' values;
/// nothing else in a column depends on them.
#[allow(clippy::too_many_arguments)]
pub fn apply_w_point_transport_3d<const N: usize>(
    fields: [AdvectedTracer; N],
    layers: &LayerTransport,
    mesh: &Mesh2D,
    ops: &DGOperators2D,
    geom: &GeometricFactors2D,
    boundaries: &Boundaries3D,
    vertical: VerticalAdvection,
    elements: Blocks,
) {
    let cells = Cells::WPoints;
    advect_fields(
        fields, layers, cells, mesh, ops, geom, boundaries, vertical, elements,
    );
}

/// The control volumes a field is advected over: the layers, or the
/// w-cells between their centres ([`apply_w_point_transport_3d`]).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Cells {
    Layers,
    WPoints,
}

/// [`apply_tracer_transport_3d`] and [`apply_w_point_transport_3d`].
#[allow(clippy::too_many_arguments)]
fn advect_fields<const N: usize>(
    tracers: [AdvectedTracer; N],
    transport: &LayerTransport,
    cells: Cells,
    mesh: &Mesh2D,
    ops: &DGOperators2D,
    geom: &GeometricFactors2D,
    boundaries: &Boundaries3D,
    vertical: VerticalAdvection,
    elements: Blocks,
) {
    let nn = ops.n_nodes;
    let nl = match cells {
        Cells::Layers => transport.n_levels,
        Cells::WPoints => transport.n_levels + 1,
    };
    let context = LayerContext {
        mesh,
        ops,
        geom,
        boundaries,
    };
    let fields = tracers
        .each_ref()
        .map(|t| (t.tracer, t.reference, t.bc, t.exterior, t.range));
    let n = mesh.n_elements * nn * nl;
    for_each_block(
        elements,
        tracers.map(|t| &mut t.rhs[..n]),
        || {
            let w_cells = (cells == Cells::WPoints).then(WCellBlock::take);
            (TransportScratch::take(ops, nl), w_cells)
        },
        |(scratch, w_cells), k, mut rhs_k| {
            let transport = match w_cells {
                Some(w_cells) => w_cells.stagger(transport, k),
                None => transport.element(k),
            };
            let transport = &transport;
            let inflow = |t: usize, f, fi, node, tag, interior, flux, l| {
                let (_, _, bc, exterior, _) = fields[t];
                exterior
                    .and_then(|e: ExteriorField| e.at(tag, node, l))
                    .unwrap_or_else(|| {
                        bc.exterior_value(&TracerBCContext3D {
                            element: k,
                            face: f,
                            level: l,
                            face_node: fi,
                            boundary_tag: Some(tag),
                            interior_value: interior,
                            normal_velocity: flux,
                        })
                    })
            };
            if levels_at_once(transport, true) {
                let div = context.flux_divergence_levels(
                    transport,
                    k,
                    fields.map(|(tracer, ..)| tracer),
                    Some(fields.map(|(_, reference, ..)| reference.unwrap_or_default())),
                    inflow,
                    scratch,
                );
                for (rhs_k, div) in rhs_k.iter_mut().zip(div.chunks_exact(nn * nl)) {
                    for (r, &d) in rhs_k.iter_mut().zip(div) {
                        *r = -d;
                    }
                }
            } else {
                let interface = if shore_routed(transport) {
                    InterfaceValue::DonorBesideThin
                } else {
                    InterfaceValue::Supported
                };
                for (t, rhs_k) in rhs_k.iter_mut().enumerate() {
                    for l in 0..nl {
                        let inflow = |f, fi, node, tag, interior, flux| {
                            inflow(t, f, fi, node, tag, interior, flux, l)
                        };
                        let field = (fields[t].0, fields[t].1);
                        let div = context.flux_divergence(
                            transport, k, l, field, true, interface, inflow, scratch,
                        );
                        for (i, &d) in div.iter().enumerate() {
                            rhs_k[i * nl + l] = -d;
                        }
                    }
                }
                if transport.subcell_element && transport.thin_at_heights {
                    thin_interface_exchange(
                        ops,
                        geom,
                        k,
                        transport,
                        fields.map(|(tracer, ..)| tracer),
                        interface,
                        &mut rhs_k,
                    );
                }
                // The routes of its own interfaces between two columns
                // that are not thin, in place of their direct edges
                if shore_routed(transport) {
                    shore_route_correction(
                        ops,
                        geom,
                        k,
                        transport,
                        fields
                            .map(|(tracer, reference, ..)| (tracer, reference.unwrap_or_default())),
                        &mut rhs_k,
                        &mut scratch.climbs,
                        !transport.net_vertical_flux,
                    );
                }
            }

            let ends_from_neighbours = cells == Cells::WPoints;
            // The routes' climbs join Ω: in the volume a caller filled, or
            // here (`scratch.climbs`, of the element's routed layers)
            let volume = if !transport.omega_tracers.is_empty() {
                VerticalVolume::Tracers
            } else if climbs_in_vertical_scheme(transport) {
                VerticalVolume::WithClimbs(geom)
            } else {
                VerticalVolume::Omega
            };
            for (rhs_k, &(tracer, reference, _, _, range)) in rhs_k.iter_mut().zip(&fields) {
                subtract_vertical_flux(
                    rhs_k,
                    tracer,
                    reference,
                    range,
                    transport,
                    k,
                    nn,
                    vertical,
                    ends_from_neighbours,
                    volume,
                    scratch,
                );
            }
        },
    );
}

/// The volume [`subtract_vertical_flux`] carries through the σ-surfaces.
#[derive(Clone, Copy)]
enum VerticalVolume<'a> {
    /// `Ω` ([`LayerTransport::omega`]).
    Omega,
    /// `Ω` and the routes' climbs of the element together
    /// ([`LayerTransport::net_vertical_flux`]): the climbs as
    /// [`route_correction_levels`] left them in `scratch.climbs`, over the
    /// node masses of this geometry.
    WithClimbs(&'a GeometricFactors2D),
    /// The same, as [`LayerTransport::fill_tracers_omega`] left it (and a
    /// caller may have split it).
    Tracers,
}

/// Subtract `δ(Ω φ)`, with `φ` at the σ-surfaces reconstructed by `scheme`,
/// from `rhs_k` (element `k`'s block, `[node][level]`) in every column of
/// element `k`. With `ends_from_neighbours` (and three cells or more) the
/// reconstruction takes each column's end values as their neighbours'.
///
/// `volume` is the flux through the σ-surfaces: `Ω`, or with
/// [`LayerTransport::net_vertical_flux`] `Ω` and the routes' climbs
/// together, one flux through each σ-surface with one surface value.
#[allow(clippy::too_many_arguments)]
fn subtract_vertical_flux(
    rhs_k: &mut [f64],
    field: &[f64],
    reference: Option<&[f64]>,
    range: (f64, f64),
    transport: &ElementTransport,
    k: usize,
    nn: usize,
    scheme: VerticalAdvection,
    ends_from_neighbours: bool,
    volume: VerticalVolume,
    scratch: &mut TransportScratch,
) {
    let nl = transport.n_levels;
    let ends_from_neighbours = ends_from_neighbours && nl >= 3;
    let TransportScratch {
        vertical: flux,
        slope,
        reference_surface,
        column: own,
        climbs: up,
        net_omega,
        ..
    } = scratch;
    for i in 0..nn {
        let idx = k * nn + i;
        let mut column = &field[idx * nl..(idx + 1) * nl];
        if ends_from_neighbours {
            own.copy_from_slice(column);
            own[0] = own[1];
            own[nl - 1] = own[nl - 2];
            column = own;
        }
        let mut omega = &transport.omega[i * (nl + 1)..(i + 1) * (nl + 1)];
        match volume {
            VerticalVolume::Omega => {}
            VerticalVolume::Tracers => {
                omega = &transport.omega_tracers[i * (nl + 1)..(i + 1) * (nl + 1)];
            }
            VerticalVolume::WithClimbs(geom) => {
                // Cell `s` passes `up[s] / mass` to the cell above it,
                // through the surface that is `Ω`'s `s + 1` (none through
                // the bed and the top)
                let mass = geom.node_mass(k, i);
                let up = &up[i * (nl - 1)..][..nl - 1];
                net_omega[0] = omega[0];
                net_omega[nl] = omega[nl];
                for (s, &climb) in up.iter().enumerate() {
                    net_omega[s + 1] = omega[s + 1] + climb / mass;
                }
                omega = &net_omega[..nl + 1];
            }
        }
        column_vertical_flux(
            &mut rhs_k[i * nl..(i + 1) * nl],
            column,
            reference.map(|reference| &reference[idx * nl..(idx + 1) * nl]),
            omega,
            ColumnCells {
                d_sigma: transport.d_sigma,
                inverse_pairs: transport.inverse_pairs,
            },
            EndLayerShed::new(range, transport.dt_over_depth[i]),
            scheme,
            ColumnScratch {
                slope,
                surface: flux,
                reference_surface,
            },
        );
    }
}

/// Scratch of [`column_vertical_flux`] for a column of `nl` cells: `nl`
/// slopes and two sets of `nl + 1` surface values.
pub struct ColumnScratch<'a> {
    pub slope: &'a mut [f64],
    pub surface: &'a mut [f64],
    pub reference_surface: &'a mut [f64],
}

/// Subtract `δ(Ω φ)` of one column from its tendencies `rhs` (`nl` cells,
/// bed first, `nl` the length of `column`): `φ` at the `nl + 1` σ-surfaces
/// reconstructed from `column` by `scheme` for the volume fluxes `omega`
/// through cells of σ-thickness `d_sigma`, the water leaving an end layer
/// kept by `shed`; with a `reference` (the column's reference
/// stratification) each surface value is moved towards the column's centred
/// value by the share of the reference's own departure from it (see
/// [`apply_tracer_transport_3d`]).
///
/// The column kernel of the vertical advection, pointwise and core-only: the
/// CPU's kernels call it column by column, the GPU's (`gpu/src/three_d.rs`)
/// one column per thread, so both take the same steps.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn column_vertical_flux(
    rhs: &mut [f64],
    column: &[f64],
    reference: Option<&[f64]>,
    omega: &[f64],
    cells: ColumnCells,
    shed: EndLayerShed,
    scheme: VerticalAdvection,
    scratch: ColumnScratch,
) {
    let nl = column.len();
    let ColumnScratch {
        slope,
        surface: flux,
        reference_surface,
    } = scratch;
    scheme.surface_values(column, omega, cells, shed, slope, flux);
    if let Some(reference) = reference {
        let unbounded = EndLayerShed {
            range: UNBOUNDED,
            ..shed
        };
        scheme.surface_values(reference, omega, cells, unbounded, slope, reference_surface);
        for l in 1..nl {
            let jump = reference[l] - reference[l - 1];
            if jump == 0.0 {
                continue;
            }
            let share = ((column[l] - column[l - 1]) / jump).clamp(0.0, 1.0);
            let correction =
                -share * (reference_surface[l] - 0.5 * (reference[l - 1] + reference[l]));
            // Only ever towards the column's centred value, not past it: a
            // limited value stays bounded
            let to_centred = 0.5 * (column[l - 1] + column[l]) - flux[l];
            flux[l] += correction.clamp(to_centred.min(0.0), to_centred.max(0.0));
        }
    }
    for l in 0..=nl {
        flux[l] *= omega[l];
    }
    for (l, r) in rhs[..nl].iter_mut().enumerate() {
        *r -= flux[l + 1] - flux[l];
    }
}

/// Reconstruction of a tracer at the σ-surfaces `l ± 1/2` for its vertical
/// advection `−δ(Ω C)` ([`apply_tracer_transport_3d`]). All are
/// conservative, keep a constant tracer constant and take the layers'
/// thicknesses into account (`H_z ∝ Δσ` within a column), so a linear
/// profile is reconstructed exactly on stretched levels too, except by
/// `Upwind`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VerticalAdvection {
    /// Second-order centred, `C_{l−1/2} = ½(C_{l−1} + C_l)`: non-dissipative
    /// and linear, the momentum's default (ROMS `UV_C2VADVECTION`). It
    /// oscillates at fronts and is exact for a linear profile only on
    /// uniform levels. Stable with the SSP-RK3 stages up to a vertical
    /// Courant number `|Ω|Δt/H_z` ≈ 1.7 (√3).
    Centred,
    /// First-order upwind on `Ω`: monotone, but it diffuses with
    /// `κ ≈ |w|Δz/2`. A mode-1 internal seiche on 10 uniform levels runs
    /// 1.1 % slow and loses 1.2 % of its amplitude per period (Akima: 0.37 %
    /// and 0.14 %).
    Upwind,
    /// Fourth-order Akima (ROMS `TS_A4VADVECTION`; Shchepetkin & McWilliams
    /// 2005, §3): the surface value of the cubic that has the two layers'
    /// means and, at their centres, the harmonic-mean slopes
    /// `d = 2δ₋δ₊/(δ₋ + δ₊)` of the neighbouring gradients (zero at an
    /// extremum, one-sided at the bed and the surface). On layers `a` below
    /// and `b` above,
    ///
    /// ```text
    ///     C_{l−1/2} = (b C_{l−1} + a C_l)/(a + b) + ab (d_{l−1} − d_l) / (3(a + b)),
    /// ```
    ///
    /// ROMS's `½(C_{l−1} + C_l) − (d_l − d_{l−1})/6` on uniform levels (ROMS
    /// applies that in index space on stretched levels too). Centred: no
    /// numerical diffusion, but not monotone; it over- and undershoots
    /// slightly at extrema and fronts, where the zero slope leaves
    /// second-order centred.
    ///
    /// With the SSP-RK3 stages it is stable up to a vertical Courant number
    /// `|Ω|Δt/H_z` ≈ 1.2 (the fourth-order centred operator's eigenvalues
    /// reach 1.37 `|Ω|/H_z` on the imaginary axis, RK3's limit there is √3);
    /// upwind up to 1.
    Akima,
    /// Third-order upwind-biased with a TVD limiter: the surface value of the
    /// parabola with the means of the upwind layer, the one beyond it and the
    /// downwind one (`C_{l−1/2} = (5C_{l−1} + 2C_l − C_{l−2})/6` on uniform
    /// levels, upwind `C_{l−1}`), its increment over the upwind layer's mean
    /// limited to at most the upwind and downwind differences and zero at an
    /// extremum (Koren 1993). This is the spatial part of HSIMT (Wu & Zhu
    /// 2010, ROMS `TS_HSIMT`), whose Courant-number terms the SSP-RK3 stages
    /// replace. Out of the bed or the surface layer, where there is no layer
    /// beyond, the surface value is linear through the two end layers'
    /// means: first order there would freeze the end layer's mean where the
    /// horizontal flow vanishes (at a wall), and a mode-1 internal seiche
    /// with a thick bed layer drifted by a third of its amplitude per period.
    /// Its increment is bounded by the end layer's own gradient, extrapolated
    /// from the gradients between the three end layers, and by the
    /// continuation of that slope into the neighbouring layers
    /// ([`end_layer_limited`]). It is first order on a plateau and where
    /// the slope reverses within this stencil. Unbounded, the water
    /// leaving a warm layer was cooler than its mean, and the warm water
    /// flowing in along it carried its mean past the column's range: a light
    /// gravity current's head in a P2 lock exchange 2.4e-2 °C above it.
    ///
    /// Monotone in the interior: no new extrema up to a vertical Courant
    /// number `|Ω|Δt/H_z` of ½ (SSP-RK3 inherits the forward-Euler bound).
    /// The end layers' means can still leave the column's range where a
    /// profile is linear to the end, as the water at the bed or the surface
    /// beyond the end layer's mean is carried into the layer above or below
    /// (that is the profile, not an overshoot), but not the tracer's own
    /// range ([`AdvectedTracer::range`]): the end layer's linear profile is kept
    /// within it, so that a fresh surface layer over a halocline does not shed
    /// more salt than it has (and, beyond an outflow Courant number of ½,
    /// only `(1 − c)/c` of the distance to the bound, so that its mean stays
    /// in the range: [`in_range`]). The limiter adds some
    /// diffusion at extrema and fronts.
    Tvd,
    /// [`Self::Akima`]'s surface values under [`Self::Tvd`]'s limiter: the
    /// increment over the upwind layer's mean at most the upwind and
    /// downwind differences and zero at an extremum (out of an end layer,
    /// the end layer's own extrapolated gradient takes the upwind
    /// difference's place, as in [`Self::Tvd`]), i.e. bounded by the layers
    /// below and above. Where a profile is smooth and monotone Akima's value lies
    /// within those bounds and is kept. At the foot of a front, where the
    /// upwind layer's harmonic-mean slope is small and the next one steep,
    /// Akima's centred value lies far towards the downwind layer's, more
    /// than the upwind gradient allows, and the scheme oscillates there; it
    /// is clipped to the bound.
    ///
    /// Akima's undershoots at a sharp interface are in the layers' element
    /// means, which no conservative slope limiter of the nodal values can
    /// change: a P2 lock exchange on 125 m (ν = 10 m²/s) left 7.27 °C in a
    /// layer of a 7.5–12.5 °C range. The bounds have to be on the flux.
    /// Monotone in the interior up to a vertical Courant number of ½, and the
    /// end layers kept within the tracer's range, as [`Self::Tvd`]. The tracers'
    /// default.
    #[default]
    LimitedAkima,
    /// The mean between the two layer centres of the Hermite cubic with the
    /// harmonic-mean slopes of the baroclinic pressure integral,
    /// `½(C_{l−1} + C_l) + h(d_{l−1} − d_l)/12` with `h` the centres'
    /// spacing: the energy partner of that pressure integral
    /// (experimental, TODO P1.3).
    HermiteMean,
}

impl VerticalAdvection {
    /// `C` at the `nl + 1` σ-surfaces of `column` (bed first) into
    /// `surface`, for the volume fluxes `omega` (which decide the upwind
    /// side) through layers of σ-thickness `d_sigma`. The bed and surface
    /// pass no flux; their values are zero. `slope` holds `nl` values of
    /// scratch. `shed` is the tracer's physical range and the stage's
    /// Courant scale, which [`Self::Tvd`] and [`Self::LimitedAkima`] keep the
    /// water leaving an end layer within (see [`EndLayerShed`]).
    fn surface_values(
        self,
        column: &[f64],
        omega: &[f64],
        cells: ColumnCells,
        shed: EndLayerShed,
        slope: &mut [f64],
        surface: &mut [f64],
    ) {
        let nl = column.len();
        let d_sigma = cells.d_sigma;
        surface[0] = 0.0;
        surface[nl] = 0.0;
        match self {
            Self::Centred => {
                for l in 1..nl {
                    surface[l] = 0.5 * (column[l - 1] + column[l]);
                }
            }
            Self::Upwind => {
                for l in 1..nl {
                    surface[l] = if omega[l] >= 0.0 {
                        column[l - 1]
                    } else {
                        column[l]
                    };
                }
            }
            Self::Akima if nl > 1 => akima_surface_values(column, cells, slope, surface),
            Self::HermiteMean if nl > 1 => {
                // Akima's slopes are the pressure integral's harmonic means
                akima_surface_values(column, cells, slope, surface);
                let weight = curvature_weight();
                for l in 1..nl {
                    let h = 0.5 * (d_sigma[l - 1] + d_sigma[l]);
                    surface[l] = 0.5 * (column[l - 1] + column[l])
                        + weight * h * (slope[l - 1] - slope[l]) / 6.0;
                }
            }
            Self::LimitedAkima if nl > 1 => {
                akima_surface_values(column, cells, slope, surface);
                for l in 1..nl {
                    let (up, far, down) = upwind_stencil(l, nl, omega[l]);
                    let Some(far) = far else {
                        // Out of an end layer: bounded by a ghost layer, and
                        // by the range
                        let increment =
                            end_layer_limited(surface[l] - column[up], column, cells, up, down);
                        surface[l] =
                            column[up] + shed.limit(increment, column[up], omega[l], d_sigma[up]);
                        continue;
                    };
                    surface[l] = column[up]
                        + tvd_limited(
                            surface[l] - column[up],
                            column[up] - column[far],
                            column[down] - column[up],
                        );
                }
            }
            Self::Tvd => {
                for l in 1..nl {
                    let (up, far, down) = upwind_stencil(l, nl, omega[l]);
                    let Some(far) = far else {
                        // Out of an end layer: linear through the two layers'
                        // means (first order would freeze the end layer's
                        // mean against a wall, where u = 0), bounded by a
                        // ghost layer
                        let (a, b) = (d_sigma[up], d_sigma[down]);
                        let increment = a / (a + b) * (column[down] - column[up]);
                        let increment = end_layer_limited(increment, column, cells, up, down);
                        surface[l] =
                            column[up] + shed.limit(increment, column[up], omega[l], d_sigma[up]);
                        continue;
                    };
                    let (a, b, c) = (d_sigma[up], d_sigma[down], d_sigma[far]);
                    let (behind, ahead) = (column[up] - column[far], column[down] - column[up]);
                    let increment = a * b / ((a + c) * (a + b + c)) * behind
                        + a * (a + c) / ((a + b) * (a + b + c)) * ahead;
                    surface[l] = column[up] + tvd_limited(increment, behind, ahead);
                }
            }
            Self::Akima | Self::LimitedAkima | Self::HermiteMean => {}
        }
    }
}

/// Experiment (TODO P1.3): the weight of Akima's curvature correction in
/// [`VerticalAdvection::HermiteMean`] (½), settable from tests.
#[cfg(test)]
pub(crate) static CURVATURE_WEIGHT: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0x3FE0_0000_0000_0000);

#[cfg(test)]
fn curvature_weight() -> f64 {
    f64::from_bits(CURVATURE_WEIGHT.load(std::sync::atomic::Ordering::Relaxed))
}

#[cfg(not(test))]
fn curvature_weight() -> f64 {
    0.5
}

/// The layers around σ-surface `l` of a column of `nl` for the volume flux
/// `omega` through it: the upwind layer, the one beyond it (if any) and the
/// downwind layer.
fn upwind_stencil(l: usize, nl: usize, omega: f64) -> (usize, Option<usize>, usize) {
    if omega >= 0.0 {
        (l - 1, l.checked_sub(2), l)
    } else {
        (l, Some(l + 1).filter(|&f| f < nl), l - 1)
    }
}

/// Koren's (1993) TVD bound on the `increment` of a surface value over its
/// upwind layer's mean: at most the differences `behind` (upwind layer
/// minus the one beyond) and `ahead` (downwind minus upwind), and zero at an
/// extremum or against the flow's gradient.
fn tvd_limited(increment: f64, behind: f64, ahead: f64) -> f64 {
    if behind * ahead > 0.0 && increment * ahead > 0.0 {
        increment.signum() * increment.abs().min(behind.abs()).min(ahead.abs())
    } else {
        0.0
    }
}

/// What keeps the water an end layer sheds within the tracer's physical
/// range: the range itself and the stage's Courant scale at the column.
#[derive(Clone, Copy, Debug)]
pub struct EndLayerShed {
    /// The tracer's physical range `(min, max)` ([`UNBOUNDED`] for none).
    range: (f64, f64),
    /// `Δt_E/D` of the column ([`LayerTransport::dt_over_depth`]), zero for
    /// none: the Courant number is not known and taken as small.
    dt_over_depth: f64,
}

impl EndLayerShed {
    /// The tracer's physical `range` (`(min, max)`, [`UNBOUNDED`] for none)
    /// and the column's `Δt_E/D` (`dt_over_depth`, zero for none).
    #[inline]
    pub fn new(range: (f64, f64), dt_over_depth: f64) -> Self {
        Self {
            range,
            dt_over_depth,
        }
    }

    /// No range, so nothing to keep.
    #[cfg(test)]
    const NONE: Self = Self {
        range: UNBOUNDED,
        dt_over_depth: 0.0,
    };

    /// The `increment` of the surface value out of the end layer (mean
    /// `mean`, σ-thickness `d_sigma`) through the σ-surface of volume flux
    /// `omega` (out of the layer), kept within the range at the layer's own
    /// outflow Courant number `Δt_E |Ω|/(D Δσ)` (see [`in_range`]).
    fn limit(self, increment: f64, mean: f64, omega: f64, d_sigma: f64) -> f64 {
        let courant = self.dt_over_depth * omega.abs() / d_sigma;
        in_range(increment, mean, self.range, courant)
    }
}

/// The `increment` of the surface value out of an end layer over its mean
/// `mean`, kept so that the end layer stays within `range` after a
/// forward-Euler step in which its outflow is the Courant number `courant`
/// (`Δt|Ω|/H_z`) of its thickness.
///
/// The surface value `mean + increment` at the layer's inner surface and its
/// reflection `mean − increment` at the bed or the free surface are the two
/// ends of the layer's linear profile. The layer loses (gains) the water at
/// the inner surface's value, so it keeps the part of the profile nearer its
/// end: its mean changes by `−c δ/(1 − c)` of the increment `δ` at a Courant
/// number `c` of the water it sheds while it thins. For `c ≤ ½` (the
/// interior's monotone bound too) that is within `δ`, so keeping the profile
/// within the range leaves the layer's mean in it. Beyond ½ the mean stays in
/// the range only if `δ` is at most `(1 − c)/c` of the distance from the mean
/// to the bound, which is the same factor that Koren's limiter loses at that
/// Courant number to stay monotone (`φ ≤ 2(1 − c)/c`); at `c ≥ 1` the layer
/// keeps only its own mean (first order). The default
/// [`crate::physics::ImplicitVerticalAdvection`] holds the explicit outflow
/// of a layer to 0.8, a factor ¼, and without it the step bound allows 1.
///
/// Without the range the end layer's own gradient ([`end_layer_limited`])
/// lets the profile reach beyond the layers' means by half a layer. That is
/// the profile, not an overshoot, until it reaches a bound of the tracer: the
/// surface layer of fresh river water (`S` = 0.03 over 0.9 over 1.8) over a
/// halocline has a linear profile of −0.4 at the surface, and its mean fell
/// to −3.6 within an hour where the bed rises under it (the landward flank of
/// a 60 m sill in 400 m of water, `examples/sill_fjord_3d.rs`). The bound
/// matters only within that distance of the range; a mean beyond the range
/// keeps only an increment towards it. (The layer's horizontal outflow is not
/// counted in `c`: its Courant number is a fraction of the vertical one in
/// thin layers, `TODO.md` P4.5.)
fn in_range(increment: f64, mean: f64, (min, max): (f64, f64), courant: f64) -> f64 {
    // Not scaled below ½, where the profile in the range is the bound:
    // bit for bit as before
    let share = if courant > 0.5 {
        (1.0 - courant).max(0.0) / courant
    } else {
        1.0
    };
    // An infinite distance (no bound) stays infinite at share 0
    let reach = |distance: f64| {
        if share < 1.0 && distance.is_finite() {
            share * distance
        } else {
            distance
        }
    };
    // `max` and `min`, not `clamp`: the bounds can be NaN beside a NaN mean
    increment
        .max(reach((mean - max).min(0.0)))
        .min(reach((mean - min).max(0.0)))
}

/// [`tvd_limited`] for the `increment` of the surface value out of the end
/// layer `up` (the bed or the surface layer) towards its neighbour `down`,
/// where there is no layer beyond to bound it. The difference behind is the
/// end layer's own gradient times its thickness, the gradient at its centre
/// extrapolated linearly from those between the three end layers' centres.
/// This limits a plateau over a front. A front running above the bed
/// under drag can instead leave a warm layer *under* cold water. The
/// local extrapolation then steepens the gradient, and a cold outflow
/// warms the layer further.
///
/// Require each nearby slope to support the ghost gradient over one
/// spacing `h2` past the second layer. A slope `g` at distance `s` (from
/// the second centre to the farther centre of the pair) allows a signed
/// contrast `s g`. Take the smallest in the direction of the first jump.
/// A flat or reversed pair gives zero. For a linear profile the tightest
/// bound is `h2 g` even on stretched levels. An inversion farther inside
/// the column has no bearing on the end layer.
///
/// With two layers there is no curvature to see, and the increment is
/// only kept between the two layers' means.
fn end_layer_limited(
    increment: f64,
    column: &[f64],
    cells: ColumnCells,
    up: usize,
    down: usize,
) -> f64 {
    let d_sigma = cells.d_sigma;
    let ahead = column[down] - column[up];
    let next = (2 * down).checked_sub(up).filter(|&n| n < column.len());
    let Some(next) = next else {
        return increment.max(ahead.min(0.0)).min(ahead.max(0.0));
    };
    let (a, b, c) = (d_sigma[up], d_sigma[down], d_sigma[next]);
    // Gradients into the column between the centres, midway between them
    let (h1, h2) = (0.5 * (a + b), 0.5 * (b + c));
    let (g1, g2) = (ahead / h1, (column[next] - column[down]) / h2);
    let gradient = g1 - (g2 - g1) * h1 / (h1 + h2);
    let limited = tvd_limited(increment, gradient * a, ahead);

    // The nose can span several layers. Check the nearest quarter of
    // the column, with four gaps to see a turn after three linear jumps
    // and at most sixteen so the stencil shrinks under refinement.
    let reach = (column.len() / 4).clamp(4, 16);
    let mut limited = tvd_limited(limited, g2 * a, ahead);
    let scale = a / h2;
    let mut span = h2;
    let mut i = next;
    for offset in 3..column.len().min(reach + 1) {
        let j = if up == 0 { offset } else { up - offset };
        span += 0.5 * (d_sigma[i] + d_sigma[j]);
        let slope = 2.0 * (column[j] - column[i]) * cells.inverse_pairs[i.max(j)];
        limited = tvd_limited(limited, slope * span * scale, ahead);
        i = j;
    }
    limited
}

/// [`VerticalAdvection::Akima`]'s values at the interior σ-surfaces of
/// `column` (`nl > 1` layers of σ-thickness `d_sigma`) into `surface`, with
/// the harmonic-mean slopes in `slope`.
fn akima_surface_values(
    column: &[f64],
    cells: ColumnCells,
    slope: &mut [f64],
    surface: &mut [f64],
) {
    let nl = column.len();
    let (d_sigma, inverse_pairs) = (cells.d_sigma, cells.inverse_pairs);
    // The gradient across surface l (between the centres of layers l − 1
    // and l), repeated at the bed and the surface; the grid's divisions are
    // its table's
    let gradient = |l: usize| {
        let l = l.clamp(1, nl - 1);
        2.0 * (column[l] - column[l - 1]) * inverse_pairs[l]
    };
    // Each gradient once: the one above a layer is the one below the next (a
    // division per layer less, which a GPU's few FP64 units feel)
    let mut below = gradient(0);
    for (l, d) in slope.iter_mut().enumerate() {
        let above = gradient(l + 1);
        let product = below * above;
        *d = if product > 0.0 {
            2.0 * product / (below + above)
        } else {
            0.0
        };
        below = above;
    }
    const THIRD: f64 = 1.0 / 3.0;
    for l in 1..nl {
        let (a, b) = (d_sigma[l - 1], d_sigma[l]);
        surface[l] =
            (b * column[l - 1] + a * column[l] + a * b * (slope[l - 1] - slope[l]) * THIRD)
                * inverse_pairs[l];
    }
}

/// Add the inventory tendency `∂(H_z u)/∂t` of the momentum advection by the
/// layer transports `transport` to `rhs_u` and `rhs_v`:
///
/// ```text
///     ∂(H_z u)_l/∂t += −∇·(Q_l u_l) − (Ω_{l+1/2} u_{l+1/2} − Ω_{l−1/2} u_{l−1/2})
/// ```
///
/// for the advected velocity `(u, v)`; `Q` and `Ω` come from `transport`.
/// Within the elements `∇·(Q_l u_l)` is in the `form` of
/// [`MomentumAdvectionForm`] (`Hydrostatic3D` uses the split form by
/// default). Horizontally the face flux is `F_l u↑`, with `u↑` upwind of the layer's
/// face flux as for the tracers. Flowing in through an open boundary it is
/// a nesting parent's velocity (`exterior`) where there is one, otherwise
/// the interior's (zero gradient, ROMS's "gradient" condition for the 3D
/// velocity; see [`crate::solver::rhs::boundary_3d`]). Walls carry no volume, so no
/// momentum. Vertically `u` at the σ-surfaces is reconstructed by `vertical`
/// (`Hydrostatic3D` uses [`VerticalAdvection::Centred`] by default).
///
/// A velocity uniform in space gets `u·Δσ_l ∂η/∂t`: divided by the new layer
/// thickness it stays uniform. The layer momentum `∫ H_z,l u_l` changes
/// only through open faces. In the split form with
/// [`VerticalAdvection::Centred`] the kinetic energy `½ Σ_l H_z,l |u_l|²`
/// changes only through open faces and by the upwind faces' dissipation,
/// `−½ Σ_faces |F_l| |u_l − u_l'|²`.
pub fn apply_momentum_transport_3d(
    rhs_u: &mut [f64],
    rhs_v: &mut [f64],
    u: &[f64],
    v: &[f64],
    transport: &LayerTransport,
    mesh: &Mesh2D,
    ops: &DGOperators2D,
    geom: &GeometricFactors2D,
    boundaries: &Boundaries3D,
    exterior: Option<[ExteriorField; 2]>,
    form: MomentumAdvectionForm,
    vertical: VerticalAdvection,
    elements: Blocks,
) {
    let (nn, nl) = (ops.n_nodes, transport.n_levels);
    let split = form == MomentumAdvectionForm::Split;
    let context = LayerContext {
        mesh,
        ops,
        geom,
        boundaries,
    };
    let [exterior_u, exterior_v] = exterior.map_or([None, None], |[u, v]| [Some(u), Some(v)]);
    let n = mesh.n_elements * nn * nl;
    for_each_block(
        elements,
        [&mut rhs_u[..n], &mut rhs_v[..n]],
        || TransportScratch::take(ops, nl),
        |scratch, k, [rhs_u, rhs_v]| {
            let transport = &transport.element(k);
            let exterior = [exterior_u, exterior_v];
            let inflow = |t: usize, _, _, node, tag, interior, _, l| {
                exterior[t]
                    .and_then(|e: ExteriorField| e.at(tag, node, l))
                    .unwrap_or(interior)
            };
            let mut rhs_k = [rhs_u, rhs_v];
            if levels_at_once(transport, split) {
                // The momentum along the pairs: the routes are the tracers'
                let div =
                    context.flux_divergence_levels(transport, k, [u, v], None, inflow, scratch);
                for (rhs_k, div) in rhs_k.iter_mut().zip(div.chunks_exact(nn * nl)) {
                    for (r, &d) in rhs_k.iter_mut().zip(div) {
                        *r -= d;
                    }
                }
            } else {
                for (t, (rhs_k, field)) in rhs_k.iter_mut().zip([u, v]).enumerate() {
                    for l in 0..nl {
                        let inflow = |f, fi, node, tag, interior, flux| {
                            inflow(t, f, fi, node, tag, interior, flux, l)
                        };
                        let interface = InterfaceValue::Central;
                        let div = context.flux_divergence(
                            transport,
                            k,
                            l,
                            (field, None),
                            split,
                            interface,
                            inflow,
                            scratch,
                        );
                        for (i, &d) in div.iter().enumerate() {
                            rhs_k[i * nl + l] -= d;
                        }
                    }
                }
                if transport.subcell_element && transport.thin_at_heights {
                    let interface = InterfaceValue::Central;
                    thin_interface_exchange(ops, geom, k, transport, [u, v], interface, &mut rhs_k);
                }
            }
            for (rhs_k, field) in rhs_k.iter_mut().zip([u, v]) {
                subtract_vertical_flux(
                    rhs_k,
                    field,
                    None,
                    UNBOUNDED,
                    transport,
                    k,
                    nn,
                    vertical,
                    false,
                    VerticalVolume::Omega,
                    scratch,
                );
            }
        },
    );
}

/// `λ Δt` at most this for the damping of the depth-mean flow that the slow
/// forcing carries ([`relieve_mean_flow_damping`]): AB3 is stable down to
/// `−6/11` on the negative real axis.
pub const MEAN_FLOW_DAMPING_LIMIT: f64 = 0.5;

/// The layers' upwinding at a face node, summed over the column
/// ([`layer_upwinding`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LayerUpwinding {
    /// `Σ_l |F_l|` (m²/s), the layers' volume fluxes whichever way.
    pub both: f64,
    /// `|Σ_l F_l|`, the column's.
    pub net: f64,
    /// `½ Σ_l |F_l| (u_l⁻ − u_l⁺)` and the same of `v` (m³/s²): what the
    /// upwind fluxes take out of this side's column beyond the central ones.
    pub flux: [f64; 2],
    /// How alike the layers move, 0 to 1: `H/|Σ_l F_l|` with the harmonic
    /// mean `H = 1/Σ_l (Δσ_l²/|F_l|)`, 1 where all have one velocity and 0
    /// where one is at rest. Read over two beds alone
    /// ([`relieve_mean_flow_damping`]).
    pub alike: f64,
}

/// The layers' upwinding ([`LayerUpwinding`]) in the momentum advection
/// ([`apply_momentum_transport_3d`]) of `(u, v)` by `transport`, at every
/// face node between two elements; zero at walls and open faces, where the
/// layers' velocity has no jump. `[element][face][face node]`. With the
/// layers' shares `d_sigma` of the depth it holds [`LayerUpwinding::alike`],
/// else 1 there.
pub fn layer_upwinding(
    transport: &LayerTransport,
    [u, v]: [&[f64]; 2],
    d_sigma: Option<&[f64]>,
    mesh: &Mesh2D,
    ops: &DGOperators2D,
    out: &mut [LayerUpwinding],
) {
    let (nn, nfn, nl) = (ops.n_nodes, ops.n_face_nodes, transport.n_levels);
    for_each_block(
        mesh.n_elements,
        [&mut out[..mesh.n_elements * 4 * nfn]],
        || (),
        |_, k, [out]| {
            for f in 0..4 {
                let neighbor = mesh.neighbor(ElementIndex::new(k), f);
                for (fi, &node) in ops.face_nodes[f].iter().enumerate() {
                    let out = &mut out[f * nfn + fi];
                    *out = LayerUpwinding::default();
                    let Some(nb) = neighbor else {
                        continue;
                    };
                    let own = (k * nn + node) * nl;
                    let other = (nb.element * nn + ops.face_nodes[nb.face][nfn - 1 - fi]) * nl;
                    let slot = ((k * 4 + f) * nfn + fi) * nl;
                    let mut net = 0.0;
                    for l in 0..nl {
                        let flux = transport.face[slot + l];
                        let size = flux.abs();
                        out.both += size;
                        net += flux;
                        out.flux[0] += 0.5 * size * (u[own + l] - u[other + l]);
                        out.flux[1] += 0.5 * size * (v[own + l] - v[other + l]);
                    }
                    out.net = net.abs();
                    out.alike = 1.0;
                    if let Some(d_sigma) = d_sigma.filter(|_| out.net > 0.0) {
                        let layers = d_sigma.iter().zip(&transport.face[slot..slot + nl]);
                        let inverse: f64 = layers.map(|(ds, flux)| ds * ds / flux.abs()).sum();
                        out.alike = (1.0 / (inverse * out.net)).min(1.0);
                    }
                }
            }
        },
    );
}

/// Take out of the slow forcing `g = [G_hu, G_hv]` the share of the layers'
/// upwinding (`upwinding`, [`layer_upwinding`]) that a step `dt` cannot
/// carry.
///
/// A layer's upwind flux dissipates its own jump, `½ |F_l| (u_l⁻ − u_l⁺)`.
/// With `u_l = ū + u_l'` the column's sum holds `½ Σ_l |F_l| (ū⁻ − ū⁺)`,
/// where the pass and one layer carrying `ū` have `½ |Σ_l F_l| (ū⁻ − ū⁺)`:
/// the same while all layers cross the face one way. Where they cross it
/// both ways, `κ = Σ_l |F_l| − |Σ_l F_l|` is a damping of the mean flow in
/// `G`, `∂(Dū)/∂t = −ℓ ½ κ (ū⁻ − ū⁺)` with the lift `ℓ = sJ / (w J)`. `G` is
/// extrapolated over the step from its values at the steps' starts (AB3;
/// [`crate::time::mode_split`]). The damping's rate at a node is at most
/// `Σ_f κ_f ℓ_f / D` (Gershgorin, the jump counted twice), over the node's
/// one or two faces, and an element that takes 8 or 16 steps of its own
/// within the step goes past AB3's `6/11` there. Its mean flow then swings
/// with a growing amplitude from step to step (−2 a step at `λ Δt = 1.1`). So
/// each face keeps
///
/// ```text
///     κ' = min(κ, C/(2 Δt) · min(D⁻/ℓ⁻, D⁺/ℓ⁺)),   C = [`MEAN_FLOW_DAMPING_LIMIT`],
/// ```
///
/// and with it the share `θ = (|Σ_l F_l| + κ')/Σ_l |F_l|` of all of the
/// layers' upwind flux `½ Σ_l |F_l| (u_l⁻ − u_l⁺)`, the jumps of the shear in it
/// too: with those left whole the mean flow gains energy from the shear's
/// jumps (P2 without a net flow: stable to a third of the step at worst).
/// `θ` is the face's own, so what is taken out is a flux and the momentum is
/// conserved; the flux vanishes with the jumps, at the scheme's order. The
/// layers keep their own upwinding in their stages, and the pass that of the
/// mean flow. Where the step carries `κ`, nothing changes.
///
/// `depth` is the columns' depth and `share` what `g` takes of the layers'
/// forces: 1, or over a bed of the mean flow's own its depth over the
/// layers' ([`crate::time::TwoBeds::exchange`], `χ`), which is then in the
/// damping's rate too (`D/ℓ` is `D/(χℓ)`). It is zero in a thin column:
/// `g` stays zero there, and it does not bound its neighbour's `κ'`.
///
/// # Over two beds
///
/// `g` comes with the upwinding of one layer that carries `ū` (`mean`)
/// taken back, `½ |Σ_l F_l| (ū⁻ − ū⁺)`, for the pass to put in its own.
/// The pass's is of its own speed `ū/χ`. In the energy of the transport
/// `U = D' ū` over its own bed, `U²/2D`, it dissipates
/// `½ |Σ_l F_l| [ū]²/χ²` (`χ` the same on both sides) where `g` gave back
/// `½ |Σ_l F_l| [ū]²`. The layers' own upwinding dissipates
/// `½ Σ_l |F_l| [u_l]²`, at least `½ H [ū]²` whatever the shear's jumps
/// (Cauchy–Schwarz; [`LayerUpwinding::alike`] is `a = H/|Σ_l F_l|`). So
/// what is taken back may be at most the share `1/χ² + a` of it, or with
/// `χ > 1` the shear feeds the mean flow on a step of any length. It is
///
/// ```text
///     s = 1/χ² + (1 − 1/χ²) a⁴,   χ = max(1, χ⁻, χ⁺),
/// ```
///
/// and `|Σ_l F_l|` is `s |Σ_l F_l|` in `κ` and `θ` above. Without shear
/// that is all of it, and the mean flow is the 2D module's on its own bed;
/// with a layer at rest it is what the pass dissipates. Any power of `a` from
/// the first keeps the energy; the fourth leaves the room that the
/// extrapolation takes (`scripts/split_step_stability.py`: P2 on the longest
/// step grows by up to 1.29, 1.09 and 1.00 times over an element's transit
/// at `χ = 4` with the first, second and fourth). With `χ ≤ 1` the pass
/// dissipates at least what is taken back, and nothing changes.
#[allow(clippy::too_many_arguments)]
pub fn relieve_mean_flow_damping(
    g: [&mut [f64]; 2],
    upwinding: &[LayerUpwinding],
    mean: [&[f64]; 2],
    share: impl Fn(usize) -> f64 + Sync,
    depth: impl Fn(usize) -> f64 + Sync,
    dt: f64,
    mesh: &Mesh2D,
    ops: &DGOperators2D,
    geom: &GeometricFactors2D,
) {
    let (nn, nfn) = (ops.n_nodes, ops.n_face_nodes);
    let [g_hu, g_hv] = g;
    let n = mesh.n_elements * nn;
    for_each_block(
        mesh.n_elements,
        [&mut g_hu[..n], &mut g_hv[..n]],
        || (),
        |_, k, [g_hu, g_hv]| {
            for f in 0..4 {
                let Some(nb) = mesh.neighbor(ElementIndex::new(k), f) else {
                    continue;
                };
                for (fi, &node) in ops.face_nodes[f].iter().enumerate() {
                    let layers = &upwinding[(k * 4 + f) * nfn + fi];
                    let own = share(k * nn + node);
                    if own <= 0.0 {
                        continue;
                    }
                    let other_node = ops.face_nodes[nb.face][nfn - 1 - fi];
                    let other = nb.element * nn + other_node;
                    // `1 − s`, zero over one bed and without shear
                    let deeper = own.max(share(other)).max(1.0);
                    let kept = (1.0 - 1.0 / (deeper * deeper)) * (1.0 - layers.alike.powi(4));
                    let net = layers.net * (1.0 - kept);
                    let kappa = layers.both - net;
                    if kappa <= 0.0 {
                        continue;
                    }
                    let own_lift = geom.lift_scale(k, f, fi, node) * ops.lift[f][(node, fi)];
                    if kept > 0.0 {
                        let left = 0.5 * own * own_lift * layers.net * kept;
                        g_hu[node] -= left * (mean[0][k * nn + node] - mean[0][other]);
                        g_hv[node] -= left * (mean[1][k * nn + node] - mean[1][other]);
                    }
                    let mut room = depth(k * nn + node) / (own * own_lift);
                    if share(other) > 0.0 {
                        // The same face from its other side: `sJ` and `w` are one
                        let other_lift = own_lift
                            * (geom.jacobian_inv(nb.element, other_node)
                                / geom.jacobian_inv(k, node));
                        room = room.min(depth(other) / (share(other) * other_lift));
                    }
                    let excess = kappa - 0.5 * MEAN_FLOW_DAMPING_LIMIT / dt * room;
                    if excess > 0.0 {
                        let relief = own * own_lift * (excess / layers.both);
                        g_hu[node] += relief * layers.flux[0];
                        g_hv[node] += relief * layers.flux[1];
                    }
                }
            }
        },
    );
}

/// One element's block of a [`LayerTransport`] (or of its w-cells,
/// [`WCellBlock`]): what the transport kernels read of element `k`, indexed
/// from the element's first node.
struct ElementTransport<'a> {
    n_levels: usize,
    /// `[node][level]`
    hu: &'a [f64],
    hv: &'a [f64],
    /// `[face · n_face_nodes + face node][level]`
    face: &'a [f64],
    /// `[subcell interface][level]`
    subcell: &'a [f64],
    subcell_element: bool,
    /// `[node][level + 1]`
    omega: &'a [f64],
    /// `[node]`
    dt_over_depth: &'a [f64],
    /// `[node]`: the thin columns
    thin: &'a [bool],
    d_sigma: &'a [f64],
    /// [`ColumnCells::inverse_pairs`] of `d_sigma`
    inverse_pairs: &'a [f64],
    metric: MetricForm,
    /// With [`LayerTransport::equal_heights`] (else empty): the heights of
    /// the layer centres, `[node][level]`, and the columns' water, `[node]`
    heights: &'a [f64],
    water: &'a [Water],
    /// [`LayerTransport::thin_at_heights`]
    thin_at_heights: bool,
    /// [`LayerTransport::shore_routes`], where the transport has the
    /// routes' heights
    shore_routes: bool,
    /// [`LayerTransport::net_vertical_flux`]
    net_vertical_flux: bool,
    /// The tracers' vertical volume of [`LayerTransport::fill_tracers_omega`],
    /// `[node][level + 1]`; empty if not filled
    omega_tracers: &'a [f64],
}

/// One element's w-cells of a [`LayerTransport`]
/// ([`apply_w_point_transport_3d`]), built as the kernel reaches it.
#[derive(Default)]
struct WCellBlock {
    hu: Vec<f64>,
    hv: Vec<f64>,
    face: Vec<f64>,
    /// Empty unless the element is a subcell element
    subcell: Vec<f64>,
    omega: Vec<f64>,
    /// Zero: the end w-cells' outflow is not bounded
    dt_over_depth: Vec<f64>,
    d_sigma: Vec<f64>,
    inverse_pairs: Vec<f64>,
}

impl WCellBlock {
    /// Buffers from this thread's cache (they take their sizes in
    /// [`Self::stagger`]).
    fn take() -> Pooled<Self> {
        Pooled::take(|_: &Self| true, Self::default)
    }

    /// Element `k`'s w-cells of `layers` (see [`apply_w_point_transport_3d`]).
    fn stagger<'a>(&'a mut self, layers: &'a LayerTransport, k: usize) -> ElementTransport<'a> {
        let element = layers.element(k);
        let nl = element.n_levels;
        let nw = nl + 1;
        // Only a subcell element reads its subcell fluxes
        let subcell = if element.subcell_element {
            element.subcell
        } else {
            &[]
        };
        for (w_cells, layer_values) in [
            (&mut self.hu, element.hu),
            (&mut self.hv, element.hv),
            (&mut self.face, element.face),
            (&mut self.subcell, subcell),
        ] {
            w_cells.resize(layer_values.len() / nl * nw, 0.0);
            for (w, l) in w_cells
                .chunks_exact_mut(nw)
                .zip(layer_values.chunks_exact(nl))
            {
                w[0] = 0.5 * l[0];
                for j in 1..nl {
                    w[j] = 0.5 * (l[j - 1] + l[j]);
                }
                w[nl] = 0.5 * l[nl - 1];
            }
        }
        self.omega
            .resize(element.omega.len() / (nl + 1) * (nw + 1), 0.0);
        for (w, omega) in self
            .omega
            .chunks_exact_mut(nw + 1)
            .zip(element.omega.chunks_exact(nl + 1))
        {
            w[0] = 0.0;
            for l in 0..nl {
                w[l + 1] = 0.5 * (omega[l] + omega[l + 1]);
            }
            w[nw] = 0.0;
        }
        // Never written: stays zero
        self.dt_over_depth.resize(element.dt_over_depth.len(), 0.0);
        self.d_sigma.resize(nw, 0.0);
        w_cell_thicknesses(element.d_sigma, &mut self.d_sigma);
        self.inverse_pairs.resize(nw, 0.0);
        inverse_pair_sums(&self.d_sigma, &mut self.inverse_pairs);
        ElementTransport {
            n_levels: nw,
            hu: &self.hu,
            hv: &self.hv,
            face: &self.face,
            subcell: &self.subcell,
            subcell_element: element.subcell_element,
            omega: &self.omega,
            dt_over_depth: &self.dt_over_depth,
            thin: element.thin,
            d_sigma: &self.d_sigma,
            inverse_pairs: &self.inverse_pairs,
            metric: element.metric,
            // The w-cells are not routed
            heights: &[],
            water: &[],
            thin_at_heights: element.thin_at_heights,
            shore_routes: false,
            net_vertical_flux: false,
            omega_tracers: &[],
        }
    }
}

/// The value a field crosses a subcell interface of a subcell element with
/// ([`LayerContext::flux_divergence`]).
///
/// The central value is second order and moves no stratification along a
/// σ-level that cuts through it, but it is not monotone: a node `a` that
/// loses the share `c` of its water to a neighbour `b` in a forward-Euler
/// step keeps
///
/// ```text
///     C_a' = [V_a C_a − c V_a ½(C_a + C_b)] / [(1 − c) V_a]
///          = C_a + c/(2(1 − c)) (C_a − C_b),
/// ```
///
/// so its difference from the neighbour it drains into grows by
/// `1 + c/(2(1 − c))` per step, `(V/V')^½` over a drain from `V` to `V'`,
/// without bound as the node falls dry: 700× between half a metre and the
/// micrometre below which a value is held (a draining film on a tidal flat
/// at −2070 and 751 °C beside water at 8 to 11, TODO P4.5). A column that is
/// not thin cannot drain that far. With the donor's value the water that
/// leaves a node takes the node's own concentration and changes none, and
/// the node's new value is the mean of its own and of what flowed in,
/// weighted by their volumes.
///
/// A column that is not thin runs away as well where it lasts: the bed cell
/// of a hole in a narrow sound (Frøya, bed −19 m between nodes at −11, −4
/// and −2 m and rest on land) gave its water to the warmer cells beside it
/// at the mean of the two for hours, got it back from above, and cooled
/// from 8.1 to 3.9 °C in water no colder than 7.1. So between two columns
/// that are not thin a tracer crosses at the donor's value and half of what
/// the reference stratification supports of the jump
/// ([`supported_interface_value`]): central where the water is stratified
/// like the reference, whose vertical advection makes up for the
/// difference, and the donor's where it is not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InterfaceValue {
    /// `½(C_a + C_b)` on every interface (the momentum: thin columns are at
    /// rest for it and take no tendency).
    Central,
    /// The donor's value on an interface beside a thin column, the central
    /// one between two columns that are not thin (tracers whose routes then
    /// take the place of those edges, [`shore_route_correction`]).
    DonorBesideThin,
    /// The donor's value on an interface beside a thin column,
    /// [`supported_interface_value`] between two columns that are not thin
    /// (the tracers and the turbulence).
    Supported,
}

/// What the reference stratification supports of a tracer's `jump` between
/// two cells across which the reference jumps by `chord`: the reference's
/// jump less the tracer's departure from it,
///
/// ```text
///     sgn(chord) max(0, |chord| − |jump − chord|).
/// ```
///
/// All of a jump between none and the reference's; past the reference's
/// less the farther, down to nothing at twice it; nothing of a jump the
/// other way or where the reference has none.
#[inline]
pub fn supported_jump(jump: f64, chord: f64) -> f64 {
    let kept = (chord.abs() - (jump - chord).abs()).max(0.0);
    if chord >= 0.0 { kept } else { -kept }
}

/// The value a tracer crosses a subcell interface with, out of its cell `a`
/// for a positive `flux` and out of `b` for a negative one: the donor's and
/// half the jump to the receiver that the reference supports,
/// `C* = C_D + ½ `[`supported_jump`]`(C_R − C_D, C̄_R − C̄_D)`, with `chord`
/// the reference's `C̄_b − C̄_a` (0 without a reference: the donor's value).
///
/// - Along a σ-level that cuts steeply through the reference's own
///   stratification (or a weaker copy of it, or with an offset) it is the
///   central value, to round-off: the flux of the reference that
///   [`crate::solver::rhs::add_reference_advection`] turns into the pressure
///   gradient's adjoint. The donor's value alone mixes a steep shore's
///   stratification along the σ-levels (by 8e-3 °C under a 1 cm seiche).
/// - A cell farther from its neighbour than twice the reference's jump gives
///   its water at its own value, so that what leaves it changes none and
///   every other flux draws it towards the others' values. Keeping the
///   reference's jump there (the minmod of the two, as on
///   [`hop_value`]'s short hops) still cooled the hole above to
///   6.3 °C.
/// - The departure from the central value is a product of the flux and the
///   tracer's departure from the reference: second order about a fluid at
///   rest in it.
/// - A uniform tracer crosses at its value, to the bit.
#[inline]
pub fn supported_interface_value(flux: f64, [a, b]: [f64; 2], chord: f64) -> f64 {
    let kept = 0.5 * supported_jump(b - a, chord);
    if flux >= 0.0 { a + kept } else { b - kept }
}

/// The share of a flux through the top `fraction` of a column's depth
/// that its layer `l` carries: the layer's thickness within that height
/// over the height (`sigma_w`: the σ-surfaces, bed first). All of it in the
/// top layer where the height is round-off or less.
#[inline]
pub fn open_height_share(sigma_w: &[f64], l: usize, fraction: f64) -> f64 {
    // (a NaN is no height either)
    if fraction.is_nan() || fraction <= 1e-12 {
        return if l + 2 == sigma_w.len() { 1.0 } else { 0.0 };
    }
    let fraction = fraction.min(1.0);
    ((sigma_w[l + 1] - sigma_w[l].max(-fraction)) / fraction).max(0.0)
}

/// The exchange of `fields` (layout of [`Solution3D`]) through the subcell
/// interfaces of the subcell element `k` between a thin column and one
/// that is not, with [`LayerTransport::thin_at_heights`]: its divergence,
/// subtracted from `rhs` (the element's blocks, `[node][level]`).
///
/// Such an interface is open above the higher of the two beds: over the
/// thin column's whole depth and the top of the other's. The thin
/// column's cells carry their shares `Δσ_l` of the interface's flux, the
/// other column's cells carry it where they lie in the open height
/// ([`LayerTransport::subcell`] holds their side), and both divide the
/// one flux in order from the bed of the open height up. Where a cell of
/// one column and a cell of the other overlap in that order, which is in
/// the height they share, the overlap is the flux between the two, with
/// `interface`'s value: the donor's for a tracer, so that a thin column's
/// cell is still a finite volume with the donor's value on every flux
/// (see the module docs), and the mean of the two for the momentum.
fn thin_interface_exchange<const N: usize>(
    ops: &DGOperators2D,
    geom: &GeometricFactors2D,
    k: usize,
    transport: &ElementTransport,
    fields: [&[f64]; N],
    interface: InterfaceValue,
    rhs: &mut [&mut [f64]; N],
) {
    let (n1, nn, nl) = (ops.n_1d, ops.n_nodes, transport.n_levels);
    let w = &ops.weights_1d;
    for dir in 0..2 {
        for line in 0..n1 {
            for a in 0..n1 - 1 {
                let (ia, ib) = (line_node(n1, dir, line, a), line_node(n1, dir, line, a + 1));
                if transport.thin[ia] == transport.thin[ib] {
                    continue;
                }
                let slot = subcell_slot(n1, dir, line, a);
                let deep = &transport.subcell[slot * nl..(slot + 1) * nl];
                let total: f64 = deep.iter().sum();
                if total == 0.0 {
                    continue;
                }
                // The interface's flux leaves node a's cells for node a + 1's
                let (out_a, in_b) = (
                    geom.jacobian_inv(k, ia) / w[a],
                    geom.jacobian_inv(k, ib) / w[a + 1],
                );
                let thin_is_a = transport.thin[ia];
                let size = total.abs();
                // The cell of the column that is not thin, the thin
                // column's, and what is left of each one's flux
                let (mut t, mut l) = (0, 0);
                let (mut left_deep, mut left_thin) = (deep[0].abs(), transport.d_sigma[0] * size);
                loop {
                    let moved = left_deep.min(left_thin);
                    if moved > 0.0 {
                        let (la, lb) = if thin_is_a { (l, t) } else { (t, l) };
                        let flux = moved.copysign(total);
                        for (field, rhs) in fields.iter().zip(rhs.iter_mut()) {
                            let at_a = field[(k * nn + ia) * nl + la];
                            let at_b = field[(k * nn + ib) * nl + lb];
                            let value = match interface {
                                InterfaceValue::Central => 0.5 * (at_a + at_b),
                                _ if flux >= 0.0 => at_a,
                                _ => at_b,
                            };
                            rhs[ia * nl + la] -= out_a * flux * value;
                            rhs[ib * nl + lb] += in_b * flux * value;
                        }
                    }
                    left_deep -= moved;
                    left_thin -= moved;
                    if left_deep <= 0.0 {
                        t += 1;
                        if t == nl {
                            break;
                        }
                        left_deep = deep[t].abs();
                    }
                    if left_thin <= 0.0 {
                        l += 1;
                        if l == nl {
                            break;
                        }
                        left_thin = transport.d_sigma[l] * size;
                    }
                }
            }
        }
    }
}

/// Whether the tracers cross the element of `transport`'s own subcell
/// interfaces along their routes ([`LayerTransport::shore_routes`]): it is
/// on the subcells, and it has σ-surfaces to climb.
fn shore_routed(transport: &ElementTransport) -> bool {
    transport.shore_routes
        && transport.subcell_element
        && !transport.heights.is_empty()
        && transport.n_levels >= 2
}

/// The levels a route's hop may cross between two nodes of a whole element
/// ([`route_correction_levels`]) and still carry the mean of its two cells
/// ([`hop_value`]).
///
/// Where a level rises by less than a layer between the nodes, its route hops
/// into the same level and the next: that pair is resolved, and the split
/// form keeps its order. On a mesh refined at a fixed σ-grid every pair
/// becomes one. A hop further than that joins columns the σ-levels do not
/// resolve (the levels the limiter calls steep,
/// [`crate::solver::limiters::tracer_3d::STEEP_LEVEL`]). The share of a route
/// that hops further grows from zero as the rise passes a layer, so the
/// scheme is continuous in the depths.
pub const PAIR_REACH: usize = 1;

/// The levels a hop through a shore element's own interface may cross and
/// still carry the mean of its two cells: none ([`shore_routes_of`]).
pub const SHORE_REACH: usize = 0;

/// The tracer carried by a route's hop from the cell `levels[0]` of column
/// `nodes[0]` to `levels[1]` of `nodes[1]` for positive `flux`, the reverse
/// for negative. Both fields are column major with `nl` layers per column. An
/// empty `reference` means no stratification. A hop across at most `reach`
/// levels ([`PAIR_REACH`], [`SHORE_REACH`]) carries the mean of the two.
///
/// A hop into another level can export a tracer anomaly from the whole
/// layer. The layer limiter conserves that inventory, and cannot take the
/// anomaly back. With donor D and receiver R, a centred outflow Q > 0 alone
/// contributes `−Q (C_R − C_D) / 2` to the donor's inventory relative to its
/// water. It cools a cold donor even if every inflow is warmer. An end cell
/// has no cell beyond it to support a centred reconstruction either, but an
/// interior one runs away as well where most of its water crosses to a much
/// shallower column (0.77 °C past the start's range beside a shoal of the
/// stratified channel, `notes/geometry-mesh.md`, "Every hop limited"), and so
/// does the bed cell of an element that is wet everywhere and 28 to 120 m
/// deep (7.06 °C in water of 7.9 and up, "The pairs' hops too" there).
///
/// On these hops retain only the part of the jump supported by the
/// reference at the two actual heights, as on the vertical edges:
/// `C* = C_D + minmod(C_R − C_D, ref_R − ref_D) / 2`. The remainder is
/// upwind. Thus a mixed tracer and any offset or weaker copy of the
/// reference keep the centred flux exactly, including the reference
/// required by the pressure work identity. Both cells use one flux.
/// This bounds the outgoing increment, not the sum of a cell's fluxes.
#[inline]
pub fn hop_value(
    flux: f64,
    nl: usize,
    nodes: [usize; 2],
    levels: [usize; 2],
    reach: usize,
    tracer: &[f64],
    reference: &[f64],
) -> f64 {
    let (p, q) = (nodes[0] * nl + levels[0], nodes[1] * nl + levels[1]);
    let centred = 0.5 * (tracer[p] + tracer[q]);
    if levels[0].abs_diff(levels[1]) <= reach {
        return centred;
    }
    let (donor, receiver) = if flux >= 0.0 { (p, q) } else { (q, p) };
    let own = tracer[donor];
    if reference.is_empty() {
        return own;
    }
    let jump = tracer[receiver] - own;
    let chord = reference[receiver] - reference[donor];
    let kept = jump.clamp(chord.min(0.0), chord.max(0.0));
    if kept == jump {
        centred
    } else {
        own + 0.5 * kept
    }
}

/// The routes' correction on the subcell interfaces of the subcell element
/// `k` between two columns that are not thin
/// ([`LayerTransport::shore_routes`]; pairs at equal heights,
/// [`crate::solver::rhs::routes`]), to `rhs` (the element's blocks,
/// `[node][level]`) of the `fields` (layout of [`Solution3D`]). Through
/// such an interface every level carries its flux `q_l`
/// ([`subcell_layer_fluxes`]) from the cell `(a, l)` to `(b, l)`, with the
/// central value of the two ([`LayerContext::flux_divergence`]): an edge
/// along the
/// σ-level, which between a column of 8.6 m and one of 63 m joins two
/// cells 52 m apart. Here that edge is replaced by its route, each hop
/// with [`hop_value`] of its own two cells, which lie at most a layer
/// apart in height: [`route_correction_levels`], for the interfaces'
/// fluxes. Every cell keeps the direct edge's volume, so the layers, `Ω`
/// and the 2D update are untouched and a constant field gets no
/// correction.
///
/// `up` holds `n_nodes · (n_levels − 1)` values: on return the volume the
/// climbs carry up each node's σ-surfaces (as [`route_correction_levels`]
/// leaves it). Without `central_climbs` the climbs are left to the caller
/// ([`LayerTransport::net_vertical_flux`]).
#[allow(clippy::too_many_arguments)]
fn shore_route_correction<const N: usize>(
    ops: &DGOperators2D,
    geom: &GeometricFactors2D,
    k: usize,
    transport: &ElementTransport,
    fields: [(&[f64], &[f64]); N],
    rhs: &mut [&mut [f64]; N],
    up: &mut [f64],
    central_climbs: bool,
) {
    shore_routes_of(
        ops,
        geom,
        k,
        transport,
        transport.subcell,
        transport.thin,
        fields,
        rhs,
        up,
        central_climbs,
    );
}

/// [`shore_route_correction`] for the fluxes `fluxes` through the
/// element's subcell interfaces (`[interface][level]`) and its thin
/// columns `thin` (`[node]`), with the heights and waters of `transport`.
#[allow(clippy::too_many_arguments)]
fn shore_routes_of<const N: usize>(
    ops: &DGOperators2D,
    geom: &GeometricFactors2D,
    k: usize,
    transport: &ElementTransport,
    fluxes: &[f64],
    thin: &[bool],
    fields: [(&[f64], &[f64]); N],
    rhs: &mut [&mut [f64]; N],
    up: &mut [f64],
    central_climbs: bool,
) {
    use crate::solver::rhs::routes::{Side, add_climb, route_from};
    let (n1, nn, nl) = (ops.n_1d, ops.n_nodes, transport.n_levels);
    if nl < 2 {
        return;
    }
    let surfaces = nl - 1;
    up[..nn * surfaces].fill(0.0);
    let w = &ops.weights_1d;
    for dir in 0..2 {
        for line in 0..n1 {
            for a in 0..n1 - 1 {
                let (ia, ib) = (line_node(n1, dir, line, a), line_node(n1, dir, line, a + 1));
                if thin[ia] || thin[ib] {
                    continue;
                }
                let slot = subcell_slot(n1, dir, line, a);
                let fluxes = &fluxes[slot * nl..(slot + 1) * nl];
                // The interface's flux leaves node a's cells for node a + 1's
                let (out_a, in_b) = (
                    geom.jacobian_inv(k, ia) / w[a],
                    geom.jacobian_inv(k, ib) / w[a + 1],
                );
                let (z_a, z_b) = (
                    level_row(transport.heights, ia, nl),
                    level_row(transport.heights, ib, nl),
                );
                let (water_a, water_b) = (transport.water[ia], transport.water[ib]);
                let mut cursors = [0; 2];
                for (l, &flux) in fluxes.iter().enumerate() {
                    if flux == 0.0 {
                        continue;
                    }
                    let r = route_from(l, z_a, water_a, z_b, water_b, &mut cursors);
                    for (&(field, reference), rhs) in fields.iter().zip(rhs.iter_mut()) {
                        let (at_a, at_b) = (
                            &field[(k * nn + ia) * nl..][..nl],
                            &field[(k * nn + ib) * nl..][..nl],
                        );
                        // The direct edge out
                        let c = 0.5 * (at_a[l] + at_b[l]);
                        rhs[ia * nl + l] += out_a * flux * c;
                        rhs[ib * nl + l] -= in_b * flux * c;
                        // The route's hops in
                        r.for_each_hop(l, |ta, tb, share| {
                            let c = hop_value(
                                flux,
                                nl,
                                [k * nn + ia, k * nn + ib],
                                [ta, tb],
                                SHORE_REACH,
                                field,
                                reference,
                            );
                            rhs[ia * nl + ta] -= out_a * share * flux * c;
                            rhs[ib * nl + tb] += in_b * share * flux * c;
                        });
                    }
                    // (the flux is per unit of the line's weight)
                    r.for_each_climb(l, |side, from, to, share| {
                        let node = match side {
                            Side::A => ia,
                            Side::B => ib,
                        };
                        add_climb(
                            &mut up[node * surfaces..][..surfaces],
                            from,
                            to,
                            share * flux * w[line],
                        );
                    });
                }
            }
        }
    }
    if !central_climbs {
        return;
    }
    // The climbs, up every σ-surface of each column
    for node in 0..nn {
        let mass = geom.node_mass(k, node);
        let up = &up[node * surfaces..][..surfaces];
        for (&(field, _), rhs) in fields.iter().zip(rhs.iter_mut()) {
            let column = &field[(k * nn + node) * nl..][..nl];
            for (s, &v) in up.iter().enumerate() {
                if v == 0.0 {
                    continue;
                }
                let c = 0.5 * (column[s] + column[s + 1]);
                rhs[node * nl + s] -= v * c / mass;
                rhs[node * nl + s + 1] += v * c / mass;
            }
        }
    }
}

/// How much deeper than its neighbour a column's shear moves water through
/// the subcell interface between them, at most, over the neighbour's depth
/// ([`shear_shares`]).
///
/// Below its free depth the bed of a 3D model is smoothed to a depth ratio
/// of 1.35 within an element
/// ([`crate::mesh::data::ElementSlopeBound::for_pycnocline`]): there every
/// share is one and the exchange central, as at the faces.
const SHEAR_DEPTH_RATIO: f64 = 2.0;

/// The shares of their own depths `D_a` and `D_b` over which the shear of
/// two columns moves water through the subcell interface between them:
/// `min(D_a, 2 D_b)/D_a`, and `b`'s.
///
/// A layer's transport `D Δσ_l u′` in a deep column may be many times the
/// water that the layer of a shallow one beside it holds: at half of it, 30 m
/// at 1 m/s emptied and filled the layers of a column of 1 m beside it 20
/// times a step (gate `a_column_just_out_of_thin_water_beside_a_deep_current_holds`).
/// The depth above the higher bed is what the two share; twice it keeps the
/// central average between columns that are not far apart.
#[inline]
pub fn shear_shares(depth_a: f64, depth_b: f64) -> [f64; 2] {
    let share = |own: f64, other: f64| (SHEAR_DEPTH_RATIO * other / own).min(1.0);
    [share(depth_a, depth_b), share(depth_b, depth_a)]
}

/// The layers' fluxes `q_l` through a subcell interface between two columns
/// `a` and `b` that are not thin, along its metric `m`, from the columns'
/// layer transports `[Q_a, Q_b]` (each `[x, y]`, by level) and their
/// [`shear_shares`] `c`:
///
/// ```text
///     q_l = ½ m·(c_a Q′_a,l + c_b Q′_b,l) + Δσ_l F̄,      Q′_l = Q_l − Δσ_l Σ_n Q_n,
/// ```
///
/// the shear's central average and the layer's share of the barotropic flux
/// `F̄` (`bar`; without one the columns' central `½ m·Σ_n (Q_a,n + Q_b,n)`),
/// so that `Σ_l q_l = F̄`. Where the shares are one it is the rule of the
/// element's faces.
#[inline]
pub fn subcell_layer_fluxes(
    m: (f64, f64),
    [a, b]: [[&[f64]; 2]; 2],
    [share_a, share_b]: [f64; 2],
    bar: Option<f64>,
    d_sigma: &[f64],
    fluxes: &mut [f64],
) {
    let through = |q: [&[f64]; 2], l: usize| m.0 * q[0][l] + m.1 * q[1][l];
    let (mut sum_a, mut sum_b) = (0.0, 0.0);
    for l in 0..d_sigma.len() {
        sum_a += through(a, l);
        sum_b += through(b, l);
    }
    let bar = bar.unwrap_or(0.5 * (sum_a + sum_b));
    // The layers' shares of F̄ less those of the two means
    let level = bar - 0.5 * (share_a * sum_a + share_b * sum_b);
    for (l, (flux, &ds)) in fluxes.iter_mut().zip(d_sigma).enumerate() {
        *flux = 0.5 * (share_a * through(a, l) + share_b * through(b, l)) + ds * level;
    }
}

/// The central fluxes of the layers' transports through every subcell
/// interface of element `k`, into `fluxes` (`[interface][level]`): what
/// [`LayerTransport::compute`] takes through the interfaces of a subcell
/// element the pass did not move, between two columns that are not thin
/// ([`subcell_layer_fluxes`]).
fn central_subcell_fluxes(
    ops: &DGOperators2D,
    geom: &GeometricFactors2D,
    k: usize,
    element: &ElementTransport,
    fluxes: &mut [f64],
) {
    let (n1, nl) = (ops.n_1d, element.n_levels);
    let mut metric = [(0.0, 0.0); MAX_N_1D];
    let mut interfaces = [(0.0, 0.0); MAX_N_1D + 1];
    for dir in 0..2 {
        for line in 0..n1 {
            let affine = line_metric(ops, geom, k, dir, line, &mut metric[..n1]);
            telescoped_interfaces(
                &ops.weights_1d,
                &ops.dr_1d_row_major,
                &metric[..n1],
                affine,
                &mut interfaces,
            );
            for a in 0..n1 - 1 {
                let m = interfaces[a + 1];
                let rows = [a, a + 1].map(|a| {
                    let row = line_node(n1, dir, line, a) * nl;
                    [&element.hu[row..row + nl], &element.hv[row..row + nl]]
                });
                let depth = |a: usize| {
                    let water = element.water[line_node(n1, dir, line, a)];
                    water.surface - water.bed
                };
                let slot = subcell_slot(n1, dir, line, a);
                let fluxes = &mut fluxes[slot * nl..(slot + 1) * nl];
                let shares = shear_shares(depth(a), depth(a + 1));
                subcell_layer_fluxes(m, rows, shares, None, element.d_sigma, fluxes);
            }
        }
    }
}

/// The volume the routes' climbs of element `k` carry up each node's
/// σ-surfaces, into `up` (`n_nodes · (n_levels − 1)` values, times the
/// node's mass): the pairs' ([`route_correction_levels`]), or in a subcell
/// element its own interfaces' ([`shore_route_correction`]). Only where
/// [`climbs_in_vertical_scheme`].
fn element_climbs(
    ops: &DGOperators2D,
    geom: &GeometricFactors2D,
    k: usize,
    element: &ElementTransport,
    up: &mut [f64],
) {
    if element.subcell_element {
        shore_route_correction::<0>(ops, geom, k, element, [], &mut [], up, false);
    } else {
        route_correction_levels::<0>(
            ops,
            geom,
            element.metric,
            k,
            element.hu,
            element.hv,
            element.heights,
            element.water,
            [],
            [],
            up,
            true,
        );
    }
}

/// Whether [`LayerContext::flux_divergence_levels`] takes the element of
/// `transport` (in split form, unless its layers move through the subcell
/// interfaces).
fn levels_at_once(transport: &ElementTransport, split: bool) -> bool {
    split && !transport.subcell_element
}

/// Whether the tracers' vertical scheme takes the routes' climbs of the
/// element of `transport` together with `Ω`
/// ([`LayerTransport::net_vertical_flux`]): its pairs are routed (it is
/// not on the subcells), or its own interfaces are
/// ([`LayerTransport::shore_routes`]), and it has σ-surfaces to climb.
fn climbs_in_vertical_scheme(transport: &ElementTransport) -> bool {
    transport.net_vertical_flux
        && (levels_at_once(transport, true) || transport.shore_routes)
        && !transport.heights.is_empty()
        && transport.n_levels >= 2
}

/// What the horizontal flux divergence of a layer needs besides the
/// element's transports.
struct LayerContext<'a> {
    mesh: &'a Mesh2D,
    ops: &'a DGOperators2D,
    geom: &'a GeometricFactors2D,
    boundaries: &'a Boundaries3D,
}

impl LayerContext<'_> {
    /// `∇·(Q_l φ)` on element `k` (whose transports are `transport`), layer
    /// `l`, of the field `φ` (layout of
    /// [`Solution3D`]): in the element in split form
    /// ([`advective_divergence_element`]) if `split`, else conservative
    /// ([`transport_divergence_element`] of `Q_l φ`); face flux `F_l φ↑`
    /// with `φ↑` upwind of `F_l`. On inflow through an open face `φ↑` is
    /// `inflow(face, face_node, node, tag, interior value, F_l)`, with `node`
    /// the face node's `[element][node]` index. In a subcell element `φ`
    /// crosses the subcell interfaces at `interface`'s value, about its
    /// `reference` if it has one. Written to (and returned from)
    /// `scratch.div`.
    #[allow(clippy::too_many_arguments)]
    fn flux_divergence<'s>(
        &self,
        transport: &ElementTransport,
        k: usize,
        l: usize,
        (field, reference): (&[f64], Option<&[f64]>),
        split: bool,
        interface: InterfaceValue,
        inflow: impl Fn(usize, usize, usize, BoundaryTag, f64, f64) -> f64,
        scratch: &'s mut TransportScratch,
    ) -> &'s [f64] {
        let ops = self.ops;
        let (nn, nfn, nl) = (ops.n_nodes, ops.n_face_nodes, transport.n_levels);
        let TransportScratch {
            hu,
            hv,
            phi,
            fr,
            fs,
            face,
            sub,
            div,
            ..
        } = scratch;
        for i in 0..nn {
            hu[i] = transport.hu[i * nl + l];
            hv[i] = transport.hv[i * nl + l];
            phi[i] = field[(k * nn + i) * nl + l];
        }
        let el = ElementIndex::new(k);
        for f in 0..4 {
            let exterior = self.boundaries.exterior(self.mesh, el, f);
            for (fi, &node) in ops.face_nodes[f].iter().enumerate() {
                let flux = transport.face[(f * nfn + fi) * nl + l];
                let interior = field[(k * nn + node) * nl + l];
                let upwind = match exterior {
                    _ if flux >= 0.0 => interior,
                    FaceExterior::Element(nb) => {
                        let nb_node = ops.face_nodes[nb.face][nfn - 1 - fi];
                        field[(nb.element * nn + nb_node) * nl + l]
                    }
                    FaceExterior::Open(tag) => inflow(f, fi, k * nn + node, tag, interior, flux),
                    // A wall passes no volume: only a round-off flux
                    FaceExterior::Wall => interior,
                };
                face[f * nfn + fi] = flux * upwind;
            }
        }
        if transport.subcell_element {
            // Through the subcell interfaces the 2D wet/dry kernel moves the
            // water through, with the value of `InterfaceValue`
            let n1 = ops.n_1d;
            let donor = interface != InterfaceValue::Central;
            let supported = interface == InterfaceValue::Supported;
            let chord = |a: usize, b: usize| {
                reference.map_or(0.0, |c| c[(k * nn + b) * nl + l] - c[(k * nn + a) * nl + l])
            };
            for dir in 0..2 {
                for line in 0..n1 {
                    for a in 0..n1 - 1 {
                        let slot = subcell_slot(n1, dir, line, a);
                        let flux = transport.subcell[slot * nl + l];
                        let (ia, ib) =
                            (line_node(n1, dir, line, a), line_node(n1, dir, line, a + 1));
                        let (thin_a, thin_b) = (transport.thin[ia], transport.thin[ib]);
                        sub[slot] = if transport.thin_at_heights && thin_a != thin_b {
                            // Every level at once: `thin_interface_exchange`
                            0.0
                        } else if donor && (thin_a || thin_b) {
                            flux * if flux >= 0.0 { phi[ia] } else { phi[ib] }
                        } else if supported {
                            flux * supported_interface_value(
                                flux,
                                [phi[ia], phi[ib]],
                                chord(ia, ib),
                            )
                        } else {
                            flux * 0.5 * (phi[ia] + phi[ib])
                        };
                    }
                }
            }
            for ((hu, hv), &phi) in hu.iter_mut().zip(hv.iter_mut()).zip(phi.iter()) {
                *hu *= phi;
                *hv *= phi;
            }
            subcell_divergence_element(ops, self.geom, k, hu, hv, sub, face, div);
        } else if split {
            let metric = transport.metric;
            advective_divergence_element(ops, self.geom, metric, k, hu, hv, phi, face, fr, fs, div);
        } else {
            for ((hu, hv), &phi) in hu.iter_mut().zip(hv.iter_mut()).zip(phi.iter()) {
                *hu *= phi;
                *hv *= phi;
            }
            transport_divergence_element(ops, self.geom, transport.metric, k, hu, hv, face, div);
        }
        div
    }

    /// [`Self::flux_divergence`] in split form of every layer of element `k`
    /// at once, for `N` (at most [`MAX_FIELDS`]) fields
    /// ([`advective_divergence_levels`], the same to the bit), into (and
    /// returned from) `scratch.div_levels`: field `t`'s `[node][level]` block
    /// at `t · n_nodes · n_levels`. `inflow` takes the field's index first and
    /// the level last. Only where [`levels_at_once`]. With `references` (each
    /// field's, empty for one without) the pairs' routes in place of their
    /// direct edges where the transport has them
    /// ([`route_correction_levels`]; the tracers, not the momentum).
    fn flux_divergence_levels<'s, const N: usize>(
        &self,
        transport: &ElementTransport,
        k: usize,
        fields: [&[f64]; N],
        references: Option<[&[f64]; N]>,
        inflow: impl Fn(usize, usize, usize, usize, BoundaryTag, f64, f64, usize) -> f64,
        scratch: &'s mut TransportScratch,
    ) -> &'s [f64] {
        const { assert!(N <= MAX_FIELDS, "the scratch holds MAX_FIELDS fields") };
        let ops = self.ops;
        let (nn, nfn, nl) = (ops.n_nodes, ops.n_face_nodes, transport.n_levels);
        let TransportScratch {
            face_levels,
            div_levels,
            levels,
            climbs,
            ..
        } = scratch;
        let (face_len, div_len) = (4 * nfn * nl, nn * nl);
        let block = k * nn * nl..(k + 1) * nn * nl;
        let el = ElementIndex::new(k);
        for f in 0..4 {
            let exterior = self.boundaries.exterior(self.mesh, el, f);
            for (fi, &node) in ops.face_nodes[f].iter().enumerate() {
                let slot = f * nfn + fi;
                let fluxes = &transport.face[slot * nl..(slot + 1) * nl];
                for (t, field) in fields.iter().enumerate() {
                    let interior = &field[(k * nn + node) * nl..(k * nn + node + 1) * nl];
                    let start = t * face_len + (f * nfn + fi) * nl;
                    let out = &mut face_levels[start..start + nl];
                    match exterior {
                        FaceExterior::Element(nb) => {
                            let nb_node = ops.face_nodes[nb.face][nfn - 1 - fi];
                            let start = (nb.element * nn + nb_node) * nl;
                            let outside = &field[start..start + nl];
                            for l in 0..nl {
                                let flux = fluxes[l];
                                out[l] = flux * if flux >= 0.0 { interior[l] } else { outside[l] };
                            }
                        }
                        FaceExterior::Open(tag) => {
                            for l in 0..nl {
                                let (flux, interior) = (fluxes[l], interior[l]);
                                out[l] = flux
                                    * if flux >= 0.0 {
                                        interior
                                    } else {
                                        inflow(t, f, fi, k * nn + node, tag, interior, flux, l)
                                    };
                            }
                        }
                        // A wall passes no volume: only a round-off flux
                        FaceExterior::Wall => {
                            for l in 0..nl {
                                out[l] = fluxes[l] * interior[l];
                            }
                        }
                    }
                }
            }
        }
        let mut faces = face_levels.chunks_exact(face_len);
        let mut divs = div_levels.chunks_exact_mut(div_len);
        advective_divergence_levels(
            ops,
            self.geom,
            transport.metric,
            k,
            transport.hu,
            transport.hv,
            fields.map(|field| &field[block.clone()]),
            [(); N].map(|()| faces.next().expect("a face block per field")),
            [(); N].map(|()| divs.next().expect("a divergence block per field")),
            levels,
        );
        // Pairs at equal heights: the routes in place of the direct edges
        if let Some(references) = references
            && !transport.heights.is_empty()
        {
            let mut divs = div_levels.chunks_exact_mut(div_len);
            route_correction_levels(
                ops,
                self.geom,
                transport.metric,
                k,
                transport.hu,
                transport.hv,
                transport.heights,
                transport.water,
                std::array::from_fn(|t| {
                    let reference = references[t];
                    // (empty: no stratification taken out)
                    let of_element = if reference.is_empty() {
                        0..0
                    } else {
                        block.clone()
                    };
                    (&fields[t][block.clone()], &reference[of_element])
                }),
                [(); N].map(|()| divs.next().expect("a divergence block per field")),
                climbs,
                !transport.net_vertical_flux,
            );
        }
        &div_levels[..N * div_len]
    }
}

/// The most fields one call of the all-levels kernels takes (a pair: u
/// and v, T and S, k and ψ).
const MAX_FIELDS: usize = 2;

/// Buffers of the transport kernels ([`apply_tracer_transport_3d`],
/// [`apply_momentum_transport_3d`]), sized for one element.
struct TransportScratch {
    hu: Vec<f64>,
    hv: Vec<f64>,
    phi: Vec<f64>,
    fr: Vec<f64>,
    fs: Vec<f64>,
    face: Vec<f64>,
    /// A layer's advective fluxes through the subcell interfaces
    sub: Vec<f64>,
    div: Vec<f64>,
    vertical: Vec<f64>,
    slope: Vec<f64>,
    /// The surface values of a column's reference (`[level]`, bed first)
    reference_surface: Vec<f64>,
    /// A column's values, its end values replaced
    /// ([`apply_w_point_transport_3d`])
    column: Vec<f64>,
    /// Every level's face fluxes, `[face node][level]`, and divergence,
    /// `[node][level]`, of up to [`MAX_FIELDS`] fields
    /// ([`LayerContext::flux_divergence_levels`])
    face_levels: Vec<f64>,
    div_levels: Vec<f64>,
    levels: LevelScratch,
    /// The routes' climbs up every node's σ-surfaces
    /// ([`route_correction_levels`])
    climbs: Vec<f64>,
    /// A column's `Ω` with its climbs ([`LayerTransport::net_vertical_flux`])
    net_omega: Vec<f64>,
}

impl TransportScratch {
    /// Buffers for elements of `ops` and `n_levels` layers, from this
    /// thread's cache.
    fn take(ops: &DGOperators2D, n_levels: usize) -> Pooled<Self> {
        Pooled::take(
            |s: &Self| {
                s.hu.len() == ops.n_nodes
                    && s.face.len() == 4 * ops.n_face_nodes
                    && s.slope.len() == n_levels
            },
            || Self::new(ops, n_levels),
        )
    }

    /// Buffers for elements of `ops` and `n_levels` layers.
    fn new(ops: &DGOperators2D, n_levels: usize) -> Self {
        Self {
            hu: vec![0.0; ops.n_nodes],
            hv: vec![0.0; ops.n_nodes],
            phi: vec![0.0; ops.n_nodes],
            fr: vec![0.0; ops.n_nodes],
            fs: vec![0.0; ops.n_nodes],
            face: vec![0.0; 4 * ops.n_face_nodes],
            sub: vec![0.0; subcell_interfaces(ops.n_1d)],
            div: vec![0.0; ops.n_nodes],
            vertical: vec![0.0; n_levels + 1],
            slope: vec![0.0; n_levels],
            reference_surface: vec![0.0; n_levels + 1],
            column: vec![0.0; n_levels],
            face_levels: vec![0.0; MAX_FIELDS * 4 * ops.n_face_nodes * n_levels],
            div_levels: vec![0.0; MAX_FIELDS * ops.n_nodes * n_levels],
            levels: LevelScratch::new(ops.n_nodes, n_levels),
            climbs: vec![0.0; ops.n_nodes * n_levels],
            net_omega: vec![0.0; n_levels + 1],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::data::BoundaryTag;
    use crate::solver::rhs::advection_3d::{
        ExtrapolationTracerBC3D, FixedTracerBC3D, UpwindTracerBC3D,
    };
    use std::f64::consts::PI;

    const LX: f64 = 2000.0;
    const LY: f64 = 1000.0;

    /// A closed, periodic or open basin over a sloping, uneven bed with a
    /// sheared, non-uniform flow, a barotropic transport that is not the depth
    /// integral of the 3D velocities, and the free-surface rate that transport
    /// implies.
    struct Case {
        mesh: Mesh2D,
        ops: DGOperators2D,
        geom: GeometricFactors2D,
        sigma: SigmaGrid,
        bathymetry: Bathymetry2D,
        state: Solution3D,
        du_hu: Vec<f64>,
        du_hv: Vec<f64>,
        du_face: Vec<f64>,
        /// No subcell fluxes from a pass (NaN): thin elements take the
        /// central DU_avg2
        du_subcell: Vec<f64>,
        eta_rate: Vec<f64>,
        boundaries: Boundaries3D,
    }

    fn wave(x: f64, y: f64) -> f64 {
        (2.0 * PI * x / LX).sin() * (PI * y / LY).cos()
    }

    impl Case {
        fn new(mesh: Mesh2D, closed: bool) -> Self {
            Self::of(mesh, closed, 2, 4)
        }

        /// [`Self::new`] at polynomial order `order` with `levels` layers.
        fn of(mesh: Mesh2D, closed: bool, order: usize, levels: usize) -> Self {
            let ops = DGOperators2D::new(order);
            let geom = GeometricFactors2D::compute(&mesh, &ops);
            let sigma = SigmaGrid::uniform(levels);
            let (nn, nfn, nl) = (ops.n_nodes, ops.n_face_nodes, sigma.n_levels());
            let bathymetry = Bathymetry2D::from_function(&mesh, &ops, &geom, |x, y| {
                -20.0 - 0.01 * x + 2.0 * (PI * y / LY).cos()
            });
            let mut state = Solution3D::new(mesh.n_elements, nn, nl);
            let mut du_hu = vec![0.0; mesh.n_elements * nn];
            let mut du_hv = vec![0.0; mesh.n_elements * nn];
            for k in 0..mesh.n_elements {
                let el = ElementIndex::new(k);
                for i in 0..nn {
                    let [x, y] = mesh.reference_to_physical(el, ops.nodes_r[i], ops.nodes_s[i]);
                    let idx = k * nn + i;
                    state.eta.data[idx] = 0.3 * wave(x, y);
                    for l in 0..nl {
                        let s = sigma.sigma_rho()[l];
                        state.u[idx * nl + l] = 0.4 * wave(x, y) + 0.2 * (s + 0.5);
                        state.v[idx * nl + l] = -0.2 + 0.1 * wave(y, x) - 0.1 * s;
                        state.temp[idx * nl + l] = 8.0 + 1e-3 * x - 2e-3 * y + l as f64;
                    }
                    // A transport with no normal component at the walls
                    let taper = if closed {
                        (PI * x / LX).sin() * (PI * y / LY).sin()
                    } else {
                        1.0
                    };
                    du_hu[idx] = 3.0 * taper * (1.0 + 0.5 * wave(x, y));
                    du_hv[idx] = -1.5 * taper * wave(y, x);
                }
            }
            // The barotropic face flux as a 2D kernel gives it: central average
            // of the nodal transport plus a jump term, single-valued on each
            // face, zero through walls; at open faces the interior's normal
            // transport plus an offset (an open-boundary condition's flux
            // differs from the interior's)
            let boundaries = Boundaries3D::default();
            let mut du_face = vec![0.0; mesh.n_elements * 4 * nfn];
            for k in 0..mesh.n_elements {
                let el = ElementIndex::new(k);
                for f in 0..4 {
                    let exterior = boundaries.exterior(&mesh, el, f);
                    for (fi, &node) in ops.face_nodes[f].iter().enumerate() {
                        let (nx, ny) = geom.normal(k, f, fi);
                        let a = k * nn + node;
                        let qa = nx * du_hu[a] + ny * du_hv[a];
                        du_face[(k * 4 + f) * nfn + fi] = match exterior {
                            FaceExterior::Element(nb) => {
                                let b = nb.element * nn + ops.face_nodes[nb.face][nfn - 1 - fi];
                                let qb = nx * du_hu[b] + ny * du_hv[b];
                                0.5 * (qa + qb) - 0.3 * (state.eta.data[b] - state.eta.data[a])
                            }
                            FaceExterior::Open(_) => qa + 0.4 * state.eta.data[a],
                            FaceExterior::Wall => 0.0,
                        };
                    }
                }
            }
            // ∂η/∂t = −∇·DU_avg2, the nodal identity of the barotropic pass
            let mut eta_rate = vec![0.0; du_hu.len()];
            for k in 0..mesh.n_elements {
                transport_divergence_element(
                    &ops,
                    &geom,
                    MetricForm::Conservative,
                    k,
                    &du_hu[k * nn..(k + 1) * nn],
                    &du_hv[k * nn..(k + 1) * nn],
                    &du_face[k * 4 * nfn..(k + 1) * 4 * nfn],
                    &mut eta_rate[k * nn..(k + 1) * nn],
                );
            }
            eta_rate.iter_mut().for_each(|r| *r = -*r);
            let du_subcell = vec![f64::NAN; mesh.n_elements * subcell_interfaces(ops.n_1d)];
            Self {
                mesh,
                ops,
                geom,
                sigma,
                bathymetry,
                state,
                du_hu,
                du_hv,
                du_subcell,
                du_face,
                eta_rate,
                boundaries,
            }
        }

        fn closed() -> Self {
            Self::new(Mesh2D::uniform_rectangle(0.0, LX, 0.0, LY, 4, 3), true)
        }

        /// [`Self::closed`] at polynomial order `order` with `levels`
        /// layers, its elements general quadrilaterals if `distort`.
        fn closed_at(order: usize, levels: usize, distort: bool) -> Self {
            let mut mesh = Mesh2D::uniform_rectangle(0.0, LX, 0.0, LY, 4, 3);
            if distort {
                for v in &mut mesh.vertices {
                    let [x, y] = *v;
                    let bump = 40.0 * (PI * x / LX).sin() * (PI * y / LY).sin();
                    *v = [x + bump, y - 0.7 * bump];
                }
            }
            Self::of(mesh, true, order, levels)
        }

        /// Open on all four sides, with flow through them.
        fn open() -> Self {
            let mesh = Mesh2D::uniform_rectangle_with_bc(0.0, LX, 0.0, LY, 4, 3, BoundaryTag::Open);
            Self::new(mesh, false)
        }

        fn periodic() -> Self {
            Self::new(Mesh2D::uniform_periodic(0.0, LX, 0.0, LY, 4, 3), false)
        }

        fn transport(&self) -> LayerTransport {
            self.transport_with(&Exterior3D::default())
        }

        fn transport_with(&self, exterior: &Exterior3D) -> LayerTransport {
            self.transport_set(exterior, |_| {})
        }

        /// [`Self::transport_with`] of a transport that `set` has set first
        /// (its switches).
        fn transport_set(
            &self,
            exterior: &Exterior3D,
            set: impl FnOnce(&mut LayerTransport),
        ) -> LayerTransport {
            self.transport_of(exterior, 0.0, true, set)
        }

        /// [`Self::transport_set`] at the thin depth `thin`, with the
        /// pass's barotropic flux or (without `pass`) the state's own
        /// transports, as a caller outside the stages takes them.
        fn transport_of(
            &self,
            exterior: &Exterior3D,
            thin: f64,
            pass: bool,
            set: impl FnOnce(&mut LayerTransport),
        ) -> LayerTransport {
            let mut transport =
                LayerTransport::new(self.mesh.n_elements, &self.ops, self.sigma.n_levels());
            set(&mut transport);
            let barotropic = BarotropicFlux {
                dt: 1.0,
                euler_dt: &vec![1.0; self.mesh.n_elements],
                hu: &self.du_hu,
                hv: &self.du_hv,
                face: &self.du_face,
                subcell: &self.du_subcell,
                eta_rate: &self.eta_rate,
                rivers: None,
                pooled: &[],
            };
            transport.compute(
                &self.state,
                pass.then_some(barotropic),
                &self.mesh,
                &self.ops,
                &self.geom,
                &self.sigma,
                &self.bathymetry,
                &self.boundaries,
                exterior,
                thin,
                self.mesh.n_elements.into(),
            );
            transport
        }

        fn tracer_rhs(
            &self,
            transport: &LayerTransport,
            tracer: &[f64],
            bc: &dyn TracerBoundaryCondition3D,
        ) -> Vec<f64> {
            let mut rhs = vec![f64::NAN; tracer.len()];
            apply_tracer_transport_3d(
                [AdvectedTracer {
                    rhs: &mut rhs,
                    tracer,
                    bc,
                    exterior: None,
                    reference: None,
                    range: UNBOUNDED,
                }],
                transport,
                &self.mesh,
                &self.ops,
                &self.geom,
                &self.boundaries,
                VerticalAdvection::default(),
                self.mesh.n_elements.into(),
            );
            rhs
        }

        /// [`Self::tracer_rhs`] of a field at the w-points
        /// ([`apply_w_point_transport_3d`]).
        fn w_point_rhs(&self, layers: &LayerTransport, field: &[f64]) -> Vec<f64> {
            let mut rhs = vec![f64::NAN; field.len()];
            apply_w_point_transport_3d(
                [AdvectedTracer::new(
                    &mut rhs,
                    field,
                    &ExtrapolationTracerBC3D,
                )],
                layers,
                &self.mesh,
                &self.ops,
                &self.geom,
                &self.boundaries,
                VerticalAdvection::default(),
                self.mesh.n_elements.into(),
            );
            rhs
        }

        /// `∫ Σ_l φ_l dA` (GLL quadrature) of a field in the 3D layout.
        fn integral(&self, field: &[f64]) -> f64 {
            let (nn, nl) = (self.ops.n_nodes, self.sigma.n_levels());
            (0..self.mesh.n_elements)
                .map(|k| {
                    let sums: Vec<f64> = (0..nn)
                        .map(|i| field[(k * nn + i) * nl..][..nl].iter().sum())
                        .collect();
                    self.geom.integrate_element(k, &sums)
                })
                .sum()
        }
    }

    fn max_abs(values: impl IntoIterator<Item = f64>) -> f64 {
        values.into_iter().fold(0.0, |m, x| m.max(x.abs()))
    }

    /// The layer transports add up to the barotropic transport, at the nodes
    /// and on every face, and walls carry nothing.
    #[test]
    fn layer_transports_add_up_to_the_barotropic_transport() {
        for case in [Case::closed(), Case::open()] {
            layer_transports_add_up(&case);
        }
    }

    fn layer_transports_add_up(case: &Case) {
        let transport = case.transport();
        let (nn, nfn, nl) = (
            case.ops.n_nodes,
            case.ops.n_face_nodes,
            case.sigma.n_levels(),
        );
        let scale = max_abs(case.du_hu.iter().chain(&case.du_hv).copied());
        for idx in 0..case.mesh.n_elements * nn {
            let column = idx * nl..(idx + 1) * nl;
            let sum_u: f64 = transport.hu[column.clone()].iter().sum();
            let sum_v: f64 = transport.hv[column].iter().sum();
            assert!((sum_u - case.du_hu[idx]).abs() < 1e-14 * scale);
            assert!((sum_v - case.du_hv[idx]).abs() < 1e-14 * scale);
        }
        for (slot, &du) in case.du_face.iter().enumerate() {
            let sum: f64 = transport.face[slot * nl..(slot + 1) * nl].iter().sum();
            assert!(
                (sum - du).abs() < 1e-14 * scale,
                "face slot {slot}: Σ F_l = {sum}, DU_avg2 = {du}"
            );
        }
        for k in 0..case.mesh.n_elements {
            for f in 0..4 {
                let exterior = case
                    .boundaries
                    .exterior(&case.mesh, ElementIndex::new(k), f);
                if exterior == FaceExterior::Wall {
                    let slots = (k * 4 + f) * nfn * nl..(k * 4 + f + 1) * nfn * nl;
                    assert_eq!(max_abs(transport.face[slots].iter().copied()), 0.0);
                }
            }
        }
    }

    /// The Courant scale the end layers' bound reads is the stage's longest
    /// Euler step over the water depth at each node, and zero (no Courant
    /// number known) without a barotropic pass.
    #[test]
    fn the_courant_scale_is_the_euler_step_over_the_depth() {
        let case = Case::closed();
        let transport = case.transport();
        assert!(!transport.dt_over_depth.is_empty());
        for (idx, &scale) in transport.dt_over_depth.iter().enumerate() {
            let depth = case.state.eta.data[idx] - case.bathymetry.data[idx];
            assert!(depth > 0.0);
            assert!(
                (scale - 1.0 / depth).abs() < 1e-15 * scale,
                "node {idx}: {scale} against Δt_E/D = {}",
                1.0 / depth
            );
        }
        let mut alone = LayerTransport::new(case.mesh.n_elements, &case.ops, case.sigma.n_levels());
        alone.compute(
            &case.state,
            None,
            &case.mesh,
            &case.ops,
            &case.geom,
            &case.sigma,
            &case.bathymetry,
            &case.boundaries,
            &Exterior3D::default(),
            0.0,
            case.mesh.n_elements.into(),
        );
        assert!(alone.dt_over_depth.iter().all(|&s| s == 0.0));
    }

    /// At an open face each layer carries the 2D flux in the interior's
    /// vertical profile: `F_l = Q_l·n + Δσ_l (F_2D − Σ_m Q_m·n)`, so the
    /// shear leaves (and enters) with the flow. Before, every layer took the
    /// uniform share `Δσ_l F_2D`, as at a wall.
    #[test]
    fn open_faces_carry_the_interior_layer_profile() {
        let case = Case::open();
        let transport = case.transport();
        let (nn, nfn, nl) = (
            case.ops.n_nodes,
            case.ops.n_face_nodes,
            case.sigma.n_levels(),
        );
        let d_sigma = case.sigma.d_sigma();
        let scale = max_abs(transport.face.iter().copied());
        let (mut max_err, mut max_shear) = (0.0_f64, 0.0_f64);
        for k in 0..case.mesh.n_elements {
            for f in 0..4 {
                let el = ElementIndex::new(k);
                if !matches!(
                    case.boundaries.exterior(&case.mesh, el, f),
                    FaceExterior::Open(_)
                ) {
                    continue;
                }
                for (fi, &node) in case.ops.face_nodes[f].iter().enumerate() {
                    let (nx, ny) = case.geom.normal(k, f, fi);
                    let column = (k * nn + node) * nl;
                    let q: Vec<f64> = (0..nl)
                        .map(|l| nx * transport.hu[column + l] + ny * transport.hv[column + l])
                        .collect();
                    let q_sum: f64 = q.iter().sum();
                    let slot = (k * 4 + f) * nfn + fi;
                    for l in 0..nl {
                        let expected = q[l] + d_sigma[l] * (case.du_face[slot] - q_sum);
                        max_err = max_err.max((transport.face[slot * nl + l] - expected).abs());
                        max_shear = max_shear.max((q[l] - d_sigma[l] * q_sum).abs());
                    }
                }
            }
        }
        assert!(
            max_shear > 0.05 * scale,
            "test regime: no shear at the open faces"
        );
        assert!(
            max_err < 1e-14 * scale,
            "open-face layer fluxes off the interior profile by {max_err:.3e}"
        );
    }

    /// With `∂η/∂t = −∇·DU_avg2` (the barotropic pass's nodal identity), Ω
    /// integrated from the bed closes at the surface to round-off: nothing is
    /// left for the linear correction.
    #[test]
    fn omega_vanishes_at_the_surface_without_correction() {
        for case in [Case::closed(), Case::periodic(), Case::open()] {
            let transport = case.transport();
            let scale = max_abs(transport.omega.iter().copied());
            assert!(scale > 1e-4, "test flow should drive a non-trivial Ω");
            assert!(
                transport.surface_residual < 1e-12 * scale,
                "surface residual {:.2e} (Ω scale {scale:.2e})",
                transport.surface_residual
            );
        }
    }

    /// Constancy: a uniform tracer changes its inventory exactly as its layer
    /// thickness changes, `∂(H_z C)/∂t = C Δσ_l ∂η/∂t`, so `C` stays put. The
    /// boundary value must not matter (walls carry no volume).
    #[test]
    fn uniform_tracer_follows_the_layer_thickness() {
        let c = 34.7;
        let fixed = FixedTracerBC3D::new(5.0);
        let same = FixedTracerBC3D::new(c);
        let cases: [(Case, [&dyn TracerBoundaryCondition3D; 2]); 2] = [
            (Case::closed(), [&ExtrapolationTracerBC3D, &fixed]),
            // Open: the inflow must be the same water
            (Case::open(), [&ExtrapolationTracerBC3D, &same]),
        ];
        for (case, bcs) in cases {
            uniform_tracer_follows(&case, c, bcs);
        }
    }

    fn uniform_tracer_follows(case: &Case, c: f64, bcs: [&dyn TracerBoundaryCondition3D; 2]) {
        let transport = case.transport();
        let tracer = vec![c; case.state.temp.len()];
        let (nn, nl) = (case.ops.n_nodes, case.sigma.n_levels());
        let scale = c * max_abs(case.eta_rate.iter().copied());
        for bc in bcs {
            let rhs = case.tracer_rhs(&transport, &tracer, bc);
            for idx in 0..case.mesh.n_elements * nn {
                for l in 0..nl {
                    let expected = c * case.sigma.d_sigma()[l] * case.eta_rate[idx];
                    let got = rhs[idx * nl + l];
                    assert!(
                        (got - expected).abs() < 1e-12 * scale,
                        "node {idx}, layer {l}: {got:.6e} vs C·Δσ·∂η/∂t = {expected:.6e}"
                    );
                }
            }
        }
    }

    /// The routes' climbs through the vertical scheme
    /// ([`LayerTransport::net_vertical_flux`]) carry the volume the climbs
    /// with central values carry, through the same σ-surfaces:
    ///
    /// - with the centred vertical scheme both are `(Ω + U)·½(C_s + C_s+1)`,
    ///   and the tendencies agree to round-off (the sign and the scale of
    ///   the climbs beside `Ω`);
    /// - with the tracers' default scheme a uniform tracer follows its
    ///   layer's thickness (constancy) and a closed basin keeps its
    ///   inventory, as with the central climbs, while the tendencies of a
    ///   tracer that curves in the vertical differ: the climbs are there,
    ///   and they take the scheme's value.
    #[test]
    fn the_climbs_through_the_vertical_scheme_carry_the_central_climbs_volume() {
        let case = Case::closed();
        let routed = |net: bool| {
            case.transport_set(&Exterior3D::default(), |transport| {
                transport.equal_heights = true;
                transport.net_vertical_flux = net;
            })
        };
        let (central, net) = (routed(false), routed(true));
        let rhs = |transport: &LayerTransport, tracer: &[f64], vertical: VerticalAdvection| {
            let mut rhs = vec![f64::NAN; tracer.len()];
            apply_tracer_transport_3d(
                [AdvectedTracer::new(
                    &mut rhs,
                    tracer,
                    &ExtrapolationTracerBC3D,
                )],
                transport,
                &case.mesh,
                &case.ops,
                &case.geom,
                &case.boundaries,
                vertical,
                case.mesh.n_elements.into(),
            );
            rhs
        };
        let (nn, nl) = (case.ops.n_nodes, case.sigma.n_levels());
        // A tracer that curves in the vertical (the fixture's is linear in
        // the level, which every scheme takes at its centred value)
        let mut tracer = case.state.temp.clone();
        for (idx, t) in tracer.iter_mut().enumerate() {
            let l = idx % nl;
            *t += 0.7 * (l * l) as f64;
        }
        let hu_scale = max_abs(central.hu.iter().copied());
        let scale = hu_scale / 1000.0 * max_abs(tracer.iter().copied());

        // The routes carry something here: without them the tendencies
        // differ
        let direct = rhs(&case.transport(), &tracer, VerticalAdvection::Centred);
        let centred = rhs(&central, &tracer, VerticalAdvection::Centred);
        let routes = max_abs(direct.iter().zip(&centred).map(|(a, b)| a - b));
        assert!(
            routes > 1e-3 * scale,
            "the fixture's routes change nothing ({routes:.3e} of {scale:.3e})"
        );
        let centred_net = rhs(&net, &tracer, VerticalAdvection::Centred);
        let difference = max_abs(centred.iter().zip(&centred_net).map(|(a, b)| a - b));
        assert!(
            difference < 1e-12 * scale,
            "centred: the tendencies differ by {difference:.3e} (scale {scale:.3e})"
        );

        let scheme = VerticalAdvection::default();
        assert_ne!(scheme, VerticalAdvection::Centred);
        let (limited, limited_net) = (rhs(&central, &tracer, scheme), rhs(&net, &tracer, scheme));
        let difference = max_abs(limited.iter().zip(&limited_net).map(|(a, b)| a - b));
        assert!(
            difference > 1e-4 * scale,
            "the climbs take the central value still ({difference:.3e} of {scale:.3e})"
        );
        let integral_scale = case.integral(&vec![scale; tracer.len()]);
        for (name, r) in [("central", &limited), ("net", &limited_net)] {
            let tendency = case.integral(r);
            assert!(
                tendency.abs() < 1e-12 * integral_scale,
                "{name}: inventory tendency {tendency:.3e} (scale {integral_scale:.3e})"
            );
        }
        let c = 34.7;
        let uniform = vec![c; tracer.len()];
        let follows = rhs(&net, &uniform, scheme);
        let rate_scale = c * max_abs(case.eta_rate.iter().copied());
        for idx in 0..case.mesh.n_elements * nn {
            for l in 0..nl {
                let expected = c * case.sigma.d_sigma()[l] * case.eta_rate[idx];
                let got = follows[idx * nl + l];
                assert!(
                    (got - expected).abs() < 1e-12 * rate_scale,
                    "node {idx}, layer {l}: {got:.6e} vs C·Δσ·∂η/∂t = {expected:.6e}"
                );
            }
        }
    }

    /// The tracers' vertical volume that a caller fills
    /// ([`LayerTransport::fill_tracers_omega`], for the split of an implicit
    /// vertical advection) is the one the kernel forms as it goes, and the
    /// kernel then advects with what the caller left of it:
    ///
    /// - filled and untouched, the tendencies are the kernel's own to the
    ///   bit;
    /// - it is `Ω` with the routes' climbs: it differs from `Ω` in this
    ///   fixture;
    /// - with all of it taken away (an implicit part of everything) a
    ///   uniform tracer's tendency is short of its layer's rate by
    ///   `C δ(Ω + U/m)` in every cell, the volume that was taken.
    #[test]
    fn the_filled_tracers_volume_is_the_kernels_own() {
        let case = Case::closed();
        let routed = || {
            case.transport_set(&Exterior3D::default(), |transport| {
                transport.equal_heights = true;
                transport.net_vertical_flux = true;
            })
        };
        let rhs = |transport: &LayerTransport, tracer: &[f64]| {
            let mut rhs = vec![f64::NAN; tracer.len()];
            apply_tracer_transport_3d(
                [AdvectedTracer::new(
                    &mut rhs,
                    tracer,
                    &ExtrapolationTracerBC3D,
                )],
                transport,
                &case.mesh,
                &case.ops,
                &case.geom,
                &case.boundaries,
                VerticalAdvection::default(),
                case.mesh.n_elements.into(),
            );
            rhs
        };
        let (nn, nl) = (case.ops.n_nodes, case.sigma.n_levels());
        let mut tracer = case.state.temp.clone();
        for (idx, t) in tracer.iter_mut().enumerate() {
            let l = idx % nl;
            *t += 0.7 * (l * l) as f64;
        }
        let mut kernel = routed();
        assert!(kernel.tracers_omega_mut().is_none());
        let own = rhs(&kernel, &tracer);
        let mut filled = routed();
        filled.fill_tracers_omega(&case.ops, &case.geom, case.mesh.n_elements.into());
        let same = rhs(&filled, &tracer);
        assert!(
            own.iter()
                .zip(&same)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "the filled volume is not the kernel's own"
        );

        let omega = filled.omega.clone();
        let net = filled
            .tracers_omega_mut()
            .expect("the volume was filled")
            .to_vec();
        let scale = max_abs(omega.iter().copied());
        let climbs = max_abs(net.iter().zip(&omega).map(|(a, b)| a - b));
        assert!(
            climbs > 1e-3 * scale,
            "the fixture's routes climb nothing ({climbs:.3e} of {scale:.3e})"
        );

        let c = 34.7;
        let uniform = vec![c; tracer.len()];
        let whole = rhs(&filled, &uniform);
        filled
            .tracers_omega_mut()
            .expect("the volume was filled")
            .fill(0.0);
        let none = rhs(&filled, &uniform);
        for idx in 0..case.mesh.n_elements * nn {
            let net = &net[idx * (nl + 1)..(idx + 1) * (nl + 1)];
            for l in 0..nl {
                let taken = c * (net[l + 1] - net[l]);
                let got = none[idx * nl + l] - whole[idx * nl + l];
                assert!(
                    (got - taken).abs() < 1e-12 * c * scale,
                    "node {idx}, layer {l}: {got:.6e} vs C δ(Ω + U/m) = {taken:.6e}"
                );
            }
        }

        // The rates of the step's vertical bound are this volume's: the
        // mean of a layer's two σ-surfaces over the layer, at its largest
        // in the element (they form the climbs again, with the surfaces'
        // indices of their own: a climb one surface off is the mutant). An
        // element on the subcells has none
        let ne = case.mesh.n_elements;
        let depth = |idx: usize| case.state.eta.data[idx] - case.bathymetry.data[idx];
        let mut rates = vec![f64::NAN; ne];
        filled.net_vertical_rates_into(&case.ops, &case.geom, depth, depth, 0.0, &mut rates);
        let d_sigma = filled.d_sigma().to_vec();
        for (k, &rate) in rates.iter().enumerate() {
            let expected = (k * nn..(k + 1) * nn)
                .flat_map(|idx| {
                    let net = &net[idx * (nl + 1)..(idx + 1) * (nl + 1)];
                    let depth = depth(idx);
                    d_sigma
                        .iter()
                        .enumerate()
                        .map(move |(l, ds)| (0.5 * (net[l] + net[l + 1])).abs() / (ds * depth))
                })
                .fold(0.0, f64::max);
            assert!(
                expected > 0.0 && (rate - expected).abs() < 1e-12 * expected,
                "element {k}: the bound's rate {rate:.6e} for the volume's {expected:.6e}"
            );
        }
        filled.net_vertical_rates_into(
            &case.ops,
            &case.geom,
            depth,
            depth,
            f64::INFINITY,
            &mut rates,
        );
        assert!(
            rates.iter().all(|&rate| rate == 0.0),
            "elements on the subcells are in the vertical bound: {rates:?}"
        );
    }

    #[test]
    fn shore_hops_centre_only_the_supported_jump() {
        // Out of the bed, an interior and the surface cell of column 0
        let reference = [7.0, 8.0, 9.5, 10.0, 5.0, 9.0, 8.5, 11.0];
        for (level, into) in [(0, 1), (1, 2), (2, 1), (3, 1)] {
            let chord = reference[4 + into] - reference[level];
            for fraction in [-1.0, 0.0, 0.5, 1.0, 2.0] {
                let mut tracer = [8.0; 8];
                tracer[4 + into] += fraction * chord;
                let hop = |flux, columns, levels| {
                    hop_value(flux, 4, columns, levels, SHORE_REACH, &tracer, &reference)
                };
                let kept = 0.5 * fraction.clamp(0.0, 1.0) * chord;
                assert_eq!(hop(1.0, [0, 1], [level, into]), 8.0 + kept);
                assert_eq!(hop(-1.0, [1, 0], [into, level]), 8.0 + kept);
                // The same water back: the other cell is the donor
                let back = hop(-1.0, [0, 1], [level, into]);
                assert!((back - (tracer[4 + into] - kept)).abs() < 1e-14);
                // A transfer within a layer
                let centred = 0.5 * (8.0 + tracer[4 + into]);
                assert_eq!(hop(1.0, [0, 1], [into, into]), centred);
            }
        }
    }

    /// Between the nodes of a whole element a hop into the next level is
    /// the mean whatever the reference (the split form's own value, and its
    /// order), a hop further is a shore's.
    #[test]
    fn a_pairs_hop_into_the_next_level_is_central() {
        let reference = [7.0, 8.0, 9.5, 10.0, 5.0, 9.0, 8.5, 11.0];
        let tracer = [8.3, 7.1, 9.9, 8.8, 9.4, 6.2, 8.1, 10.7];
        for flux in [1.0, -1.0] {
            for (a, b) in (0..4).flat_map(|a| (0..4).map(move |b| (a, b))) {
                let hop = |reach| hop_value(flux, 4, [0, 1], [a, b], reach, &tracer, &reference);
                let expected = if a.abs_diff(b) <= 1 {
                    0.5 * (tracer[a] + tracer[4 + b])
                } else {
                    hop(SHORE_REACH)
                };
                assert_eq!(hop(PAIR_REACH), expected, "{a} to {b}");
            }
        }
    }

    /// On a smooth slope with a fixed vertical grid, the share that
    /// changes level is O(dx). For C = x its upwind increment is O(dx)
    /// too. Check the whole bottom route's flux at the midpoint.
    #[test]
    fn a_shore_routes_flux_converges_quadratically_on_a_smooth_slope() {
        use crate::solver::rhs::routes::route;
        let error = |dx: f64| {
            let a = Water {
                bed: -4.0,
                surface: 0.0,
            };
            let b = Water {
                bed: a.bed - dx,
                ..a
            };
            let za = [-3.5, -2.5, -1.5, -0.5];
            let zb = za.map(|z| z * b.bed / a.bed);
            let tracer = [0.0, 0.0, 0.0, 0.0, dx, dx, dx, dx];
            let mut flux = 0.0;
            route(0, &za, a, &zb, b).for_each_hop(0, |ta, tb, share| {
                flux += share * hop_value(1.0, 4, [0, 1], [ta, tb], SHORE_REACH, &tracer, &[]);
            });
            (flux - 0.5 * dx).abs()
        };
        for dx in [0.25, 0.125, 0.0625] {
            let rate = (error(dx) / error(dx * 0.5)).log2();
            assert!((1.95..=2.0).contains(&rate), "dx {dx}, order {rate}");
        }
    }

    /// A shallow subcell drains past its bed into the interior of a deeper
    /// column. A centred hop takes half the receiving column's anomaly out
    /// of the donor, driving its minimum down (or its maximum up): out of
    /// the bed cell, and out of the interior cell above it. Compare
    /// inventories with the same flow carrying a uniform tracer, so a change
    /// of volume cannot count as a change of concentration.
    #[test]
    fn a_routed_outflow_cannot_export_the_receivers_anomaly() {
        let mut case = Case::closed();
        let (nl, n1) = (case.sigma.n_levels(), case.ops.n_1d);
        case.state.eta.data.fill(0.0);
        // No shear: every layer goes the interface's way
        case.state.u.fill(0.0);
        case.state.v.fill(0.0);
        case.du_subcell[..subcell_interfaces(n1)].fill(0.0);
        let uniform = vec![8.0; case.state.temp.len()];
        for (donor, receiver, flux) in [(0, 1, 2.0), (1, 0, -2.0)] {
            case.du_subcell[subcell_slot(n1, 0, 0, 0)] = flux;
            case.bathymetry.data[donor] = -45.0;
            case.bathymetry.data[receiver] = -90.0;
            let transport = case.transport_set(&Exterior3D::default(), |t| {
                t.equal_heights = true;
                t.shore_routes = true;
                t.net_vertical_flux = true;
            });
            assert!(transport.subcell_elements[0]);
            let rates = |c: &[f64]| {
                let rhs = case.tracer_rhs(&transport, c, &ExtrapolationTracerBC3D);
                [rhs[donor * nl], rhs[donor * nl + 1]]
            };
            assert!(nl > 2, "the second cell is an end cell");
            let expected = rates(&uniform);
            for receiving in [7.0, 9.0] {
                let mut tracer = uniform.clone();
                tracer[receiver * nl..][..nl].fill(receiving);
                for (level, (rate, expected)) in rates(&tracer).iter().zip(expected).enumerate() {
                    assert!(
                        (rate - expected).abs() < 1e-13,
                        "flux {flux}, receiver {receiving}, level {level}: change {}",
                        rate - expected
                    );
                }
            }
        }
    }

    /// Regression (Frøya's unsmoothed bed, TODO P1.3, 2026-12-25): the 29 m
    /// corner of an element down to 120 m, all of it wet, gave its bed
    /// cell's water to the deep columns at the mean of the two and fell to
    /// 7.06 °C among cells of 7.9 and up. Here a shoal's water flows out along
    /// the pairs of a whole element into columns more than four times as
    /// deep: the bed cell's hops land levels away, and what the receivers
    /// hold beyond the reference (none here) must not reach it.
    #[test]
    fn a_whole_elements_pairs_cannot_export_the_receivers_anomaly() {
        let mut case = Case::closed();
        let nl = case.sigma.n_levels();
        let shoal = 4;
        case.state.eta.data.fill(0.0);
        case.bathymetry.data.fill(-90.0);
        case.bathymetry.data[shoal] = -20.0;
        // Out of the middle of element 0 along x, the same on every level
        case.state.u.fill(0.0);
        case.state.v.fill(0.0);
        case.du_hu.fill(0.0);
        case.du_hv.fill(0.0);
        case.du_face.fill(0.0);
        (case.du_hu[shoal - 1], case.du_hu[shoal + 1]) = (-3.0, 3.0);
        let transport = case.transport_set(&Exterior3D::default(), |t| {
            t.equal_heights = true;
            t.net_vertical_flux = true;
        });
        assert!(!transport.subcell_elements[0], "a whole element");
        let bed_cell =
            |c: &[f64]| case.tracer_rhs(&transport, c, &ExtrapolationTracerBC3D)[shoal * nl];
        let uniform = vec![8.0; case.state.temp.len()];
        let expected = bed_cell(&uniform);
        assert!(expected < -1e-3, "water leaves the shoal: {expected}");
        for receiving in [7.0, 9.0] {
            let mut tracer = vec![receiving; uniform.len()];
            tracer[shoal * nl..][..nl].fill(8.0);
            let change = bed_cell(&tracer) - expected;
            assert!(change.abs() < 1e-13, "receivers {receiving}: {change}");
        }
    }

    /// All of a jump up to the reference's, less beyond it, none from twice
    /// it, against it or without one; and the interface's value is the same
    /// from either side, a uniform tracer's its own to the bit.
    #[test]
    fn an_interface_keeps_the_jump_its_reference_supports() {
        let shares = [
            (-1.0, 0.0),
            (0.0, 0.0),
            (0.5, 0.5),
            (1.0, 1.0),
            (1.25, 0.75),
            (1.75, 0.25),
            (2.0, 0.0),
            (5.0, 0.0),
        ];
        for chord in [-1.5, 0.25] {
            for (jump, kept) in shares {
                assert_eq!(supported_jump(jump * chord, chord), kept * chord);
                let (a, b) = (8.0, 8.0 + jump * chord);
                let half = 0.5 * kept * chord;
                assert_eq!(supported_interface_value(2.0, [a, b], chord), a + half);
                assert_eq!(supported_interface_value(-2.0, [a, b], chord), b - half);
                assert_eq!(supported_interface_value(2.0, [b, a], -chord), b - half);
            }
            assert_eq!(supported_interface_value(1.0, [0.1, 0.1], chord), 0.1);
            assert_eq!(supported_interface_value(1.0, [chord, 7.0], 0.0), chord);
        }
    }

    /// Regression (Frøya, TODO P4.3, 2026-12-25): the bed cell of a hole
    /// gave its water to the warmer, shallower cells beside it at the mean
    /// of the two and cooled to 3.9 °C in water no colder than 7.1. A cell
    /// that departs from its neighbour by twice the reference's jump along
    /// the σ-level, or against it, keeps its value whatever the neighbour
    /// holds; within the reference's jump the interface is central.
    #[test]
    fn a_hole_does_not_export_its_neighbours_warmth() {
        let mut case = Case::closed();
        let (nl, n1) = (case.sigma.n_levels(), case.ops.n_1d);
        case.state.eta.data.fill(0.0);
        // No shear: every layer goes the interface's way
        case.state.u.fill(0.0);
        case.state.v.fill(0.0);
        case.du_subcell[..subcell_interfaces(n1)].fill(0.0);
        // Out of the hole into the column beside it, on either side
        for (hole, beside, flux) in [(0, 1, 2.0), (1, 0, -2.0)] {
            case.du_subcell[subcell_slot(n1, 0, 0, 0)] = flux;
            case.bathymetry.data[hole] = -90.0;
            case.bathymetry.data[beside] = -45.0;
            let transport = case.transport();
            assert!(transport.subcell_elements[0]);
            // Warmer upwards
            let sigma_rho = case.sigma.sigma_rho();
            let reference: Vec<f64> = (0..case.state.temp.len())
                .map(|at| 8.0 - 0.02 * sigma_rho[at % nl] * case.bathymetry.data[at / nl])
                .collect();
            let chord = |l: usize| reference[beside * nl + l] - reference[hole * nl + l];
            // The tendencies of a tracer at 8 °C but beside the hole, warmer
            // there by `jump` reference jumps
            let rates = |jump: f64, reference: Option<&[f64]>| {
                let mut tracer = vec![8.0; case.state.temp.len()];
                for l in 0..nl {
                    tracer[beside * nl + l] += jump * chord(l);
                }
                let mut rhs = vec![f64::NAN; tracer.len()];
                apply_tracer_transport_3d(
                    [AdvectedTracer {
                        rhs: &mut rhs,
                        tracer: &tracer,
                        bc: &ExtrapolationTracerBC3D,
                        exterior: None,
                        reference,
                        range: UNBOUNDED,
                    }],
                    &transport,
                    &case.mesh,
                    &case.ops,
                    &case.geom,
                    &case.boundaries,
                    VerticalAdvection::default(),
                    case.mesh.n_elements.into(),
                );
                assert!(case.integral(&rhs).abs() < 1e-6, "the inventory");
                rhs[hole * nl..][..nl].to_vec()
            };
            let own = rates(0.0, Some(&reference));
            let central = rates(1.0, Some(&reference));
            for (jump, kept) in [(-1.0, 0.0), (0.5, 0.5), (1.5, 0.5), (2.5, 0.0), (20.0, 0.0)] {
                let (about, without) = (rates(jump, Some(&reference)), rates(jump, None));
                for l in 0..nl {
                    let half = central[l] - own[l];
                    assert!(half < -1e-8, "test regime: the central flux exports warmth");
                    let error = (about[l] - own[l]) - kept * half;
                    assert!(
                        error.abs() < 1e-9 * half.abs(),
                        "flux {flux}, {jump} reference jumps, level {l}: {error:.1e}"
                    );
                    // Without a reference: the donor's value
                    assert!((without[l] - own[l]).abs() < 1e-9 * half.abs());
                }
            }
        }
    }

    /// The routes on a subcell element's own interfaces
    /// ([`LayerTransport::shore_routes`]) change where the water passes on
    /// its way and nothing else. Two elements of the fixture on the
    /// subcells (the pass's fluxes through their interfaces), none of their
    /// columns thin:
    ///
    /// - a uniform tracer's tendency is the direct edges', in every cell
    ///   (each cell keeps the direct edge's volume);
    /// - every element's inventory tendency is the direct edges';
    /// - a tracer that varies gets other tendencies in the two elements
    ///   (the routes are there), and the same to the bit in the others;
    /// - with the centred vertical scheme the climbs through the vertical
    ///   scheme and the central climbs agree to round-off (the climbs'
    ///   sign and scale beside `Ω`), and with the tracers' default scheme
    ///   they differ (the scheme has them);
    /// - the volume a caller fills ([`LayerTransport::fill_tracers_omega`])
    ///   is the kernel's own, to the bit, and the step's vertical rates
    ///   count the two elements.
    #[test]
    fn the_shore_routes_keep_the_direct_edges_volumes() {
        let mut case = Case::closed();
        let (nn, nl) = (case.ops.n_nodes, case.sigma.n_levels());
        let ne = case.mesh.n_elements;
        let n_sub = subcell_interfaces(case.ops.n_1d);
        let shore = [1, 6];
        for k in shore {
            for (j, flux) in case.du_subcell[k * n_sub..(k + 1) * n_sub]
                .iter_mut()
                .enumerate()
            {
                *flux = 2.0 * (0.7 * j as f64 + k as f64).sin();
            }
        }
        // A bed steep enough for the routes to cross levels in the two
        for k in shore {
            for i in 0..nn {
                case.bathymetry.data[k * nn + i] -= 9.0 * ((i * 5 + k) % 4) as f64;
            }
        }
        let set = |routes: bool, net: bool| {
            case.transport_set(&Exterior3D::default(), |transport| {
                transport.equal_heights = true;
                transport.shore_routes = routes;
                transport.net_vertical_flux = net;
            })
        };
        let rhs = |transport: &LayerTransport, tracer: &[f64], vertical: VerticalAdvection| {
            let mut rhs = vec![f64::NAN; tracer.len()];
            apply_tracer_transport_3d(
                [AdvectedTracer::new(
                    &mut rhs,
                    tracer,
                    &ExtrapolationTracerBC3D,
                )],
                transport,
                &case.mesh,
                &case.ops,
                &case.geom,
                &case.boundaries,
                vertical,
                ne.into(),
            );
            rhs
        };
        let (direct, routed, routed_net) = (set(false, false), set(true, false), set(true, true));
        assert!(shore.iter().all(|&k| routed.subcell_elements[k]));
        assert_eq!(routed.subcell_elements.iter().filter(|&&s| s).count(), 2);
        // The volumes are the same either way
        assert_eq!(direct.omega, routed.omega);
        assert_eq!(direct.subcell, routed.subcell);

        let mut tracer = case.state.temp.clone();
        for (idx, t) in tracer.iter_mut().enumerate() {
            let l = idx % nl;
            *t += 0.7 * (l * l) as f64;
        }
        let scale =
            max_abs(direct.subcell.iter().copied()) / 1000.0 * max_abs(tracer.iter().copied());
        let element = |r: &[f64], k: usize| -> f64 {
            (0..nn)
                .map(|i| {
                    let column = &r[(k * nn + i) * nl..(k * nn + i + 1) * nl];
                    case.geom.node_mass(k, i) * column.iter().sum::<f64>()
                })
                .sum()
        };
        let mass_scale = scale * case.geom.node_mass(0, 0) * (nn * nl) as f64;
        let centred = VerticalAdvection::Centred;
        let scheme = VerticalAdvection::default();
        assert_ne!(scheme, centred);

        // A uniform tracer: no correction
        let uniform = vec![34.7; tracer.len()];
        for vertical in [centred, scheme] {
            let (a, b, c) = (
                rhs(&direct, &uniform, vertical),
                rhs(&routed, &uniform, vertical),
                rhs(&routed_net, &uniform, vertical),
            );
            let uniform_scale = 34.7 * max_abs(a.iter().copied());
            for other in [&b, &c] {
                let difference = max_abs(a.iter().zip(other).map(|(a, b)| a - b));
                assert!(
                    difference < 1e-12 * uniform_scale,
                    "{vertical:?}: a uniform tracer's tendency moved by {difference:.3e}"
                );
            }
        }

        // A tracer that varies
        let (a, b) = (
            rhs(&direct, &tracer, centred),
            rhs(&routed, &tracer, centred),
        );
        for k in 0..ne {
            let block = k * nn * nl..(k + 1) * nn * nl;
            let difference = max_abs(a[block.clone()].iter().zip(&b[block]).map(|(a, b)| a - b));
            if shore.contains(&k) {
                assert!(
                    difference > 1e-3 * scale,
                    "element {k}: the routes change nothing ({difference:.3e} of {scale:.3e})"
                );
            } else {
                assert_eq!(difference, 0.0, "element {k} is not on the subcells");
            }
            let (direct, routed) = (element(&a, k), element(&b, k));
            assert!(
                (direct - routed).abs() < 1e-12 * mass_scale,
                "element {k}: the inventory tendency {routed:.6e} for {direct:.6e}"
            );
        }

        // The climbs through the vertical scheme
        let c = rhs(&routed_net, &tracer, centred);
        let difference = max_abs(b.iter().zip(&c).map(|(a, b)| a - b));
        assert!(
            difference < 1e-12 * scale,
            "centred: the tendencies differ by {difference:.3e} (scale {scale:.3e})"
        );
        let (limited, limited_net) = (
            rhs(&routed, &tracer, scheme),
            rhs(&routed_net, &tracer, scheme),
        );
        for k in shore {
            let block = k * nn * nl..(k + 1) * nn * nl;
            let difference = max_abs(
                limited[block.clone()]
                    .iter()
                    .zip(&limited_net[block])
                    .map(|(a, b)| a - b),
            );
            assert!(
                difference > 1e-4 * scale,
                "element {k}: the climbs take the central value still ({difference:.3e})"
            );
            let (central, net) = (element(&limited, k), element(&limited_net, k));
            assert!(
                (central - net).abs() < 1e-12 * mass_scale,
                "element {k}: the inventory tendency {net:.6e} for {central:.6e}"
            );
        }

        // The filled volume, and the bound's rates
        let mut filled = set(true, true);
        filled.fill_tracers_omega(&case.ops, &case.geom, ne.into());
        let same = rhs(&filled, &tracer, scheme);
        assert!(
            limited_net
                .iter()
                .zip(&same)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "the filled volume is not the kernel's own"
        );
        let net = filled
            .tracers_omega_mut()
            .expect("the volume was filled")
            .to_vec();
        let depth = |idx: usize| case.state.eta.data[idx] - case.bathymetry.data[idx];
        let mut rates = vec![f64::NAN; ne];
        filled.net_vertical_rates_into(&case.ops, &case.geom, depth, depth, 0.0, &mut rates);
        let d_sigma = filled.d_sigma().to_vec();
        for k in shore {
            let climbs = max_abs(
                (k * nn * (nl + 1)..(k + 1) * nn * (nl + 1)).map(|i| net[i] - filled.omega[i]),
            );
            assert!(climbs > 0.0, "element {k}: its routes climb nothing");
            let expected = (k * nn..(k + 1) * nn)
                .flat_map(|idx| {
                    let net = &net[idx * (nl + 1)..(idx + 1) * (nl + 1)];
                    let depth = depth(idx);
                    d_sigma
                        .iter()
                        .enumerate()
                        .map(move |(l, ds)| (0.5 * (net[l] + net[l + 1])).abs() / (ds * depth))
                })
                .fold(0.0, f64::max);
            assert!(
                expected > 0.0 && (rates[k] - expected).abs() < 1e-12 * expected,
                "element {k}: the bound's rate {:.6e} for the volume's {expected:.6e}",
                rates[k]
            );
        }
        // An element the stages put on the subcells for a column under the
        // subcell depth, which these transports do not know: it counts
        // with the central flux of its columns' transports through its
        // interfaces (none without the shore routes: the pairs' climbs are
        // no scheme's there)
        let pairs = rates.clone();
        filled.net_vertical_rates_into(
            &case.ops,
            &case.geom,
            depth,
            depth,
            f64::INFINITY,
            &mut rates,
        );
        for k in 0..ne {
            if shore.contains(&k) {
                assert_eq!(rates[k], pairs[k], "element {k} is on the subcells already");
            } else {
                assert!(
                    rates[k] > 0.0 && rates[k].is_finite() && rates[k] != pairs[k],
                    "element {k}: the rate {:.3e} (the pairs' {:.3e})",
                    rates[k],
                    pairs[k]
                );
            }
        }
        let mut without = set(false, true);
        without.fill_tracers_omega(&case.ops, &case.geom, ne.into());
        without.net_vertical_rates_into(
            &case.ops,
            &case.geom,
            depth,
            depth,
            f64::INFINITY,
            &mut rates,
        );
        assert!(rates.iter().all(|&rate| rate == 0.0), "{rates:?}");
    }

    /// The checks of [`the_shore_routes_keep_the_direct_edges_volumes`] on
    /// the closed fixture at polynomial order `order` with `levels` layers,
    /// its elements general quadrilaterals if `distort`; with `thin_node`,
    /// the column of that node of the two shore elements is thin (its
    /// interfaces at equal heights if `thin_at_heights`), and then also:
    /// the routes leave a thin column's cells alone, to the bit (an
    /// interface beside a thin column is the thin exchange's), and the
    /// step's rates leave the thin columns out.
    fn shore_routes_hold(
        order: usize,
        levels: usize,
        distort: bool,
        thin_node: Option<usize>,
        thin_at_heights: bool,
    ) {
        let label = format!(
            "P{order}, {levels} levels, distorted {distort}, thin node {thin_node:?}, thin at \
             heights {thin_at_heights}"
        );
        let mut case = Case::closed_at(order, levels, distort);
        let (nn, nl) = (case.ops.n_nodes, case.sigma.n_levels());
        let ne = case.mesh.n_elements;
        let n_sub = subcell_interfaces(case.ops.n_1d);
        let shore = [1, 6];
        for k in shore {
            for (j, flux) in case.du_subcell[k * n_sub..(k + 1) * n_sub]
                .iter_mut()
                .enumerate()
            {
                *flux = 2.0 * (0.7 * j as f64 + k as f64).sin();
            }
            for i in 0..nn {
                case.bathymetry.data[k * nn + i] -= 9.0 * ((i * 5 + k) % 4) as f64;
            }
            if let Some(i) = thin_node {
                let idx = k * nn + i.min(nn - 1);
                case.bathymetry.data[idx] = case.state.eta.data[idx] - 0.05;
            }
        }
        let thin = if thin_node.is_some() { 0.1 } else { 0.0 };
        let set = |routes: bool, net: bool| {
            case.transport_of(&Exterior3D::default(), thin, true, |transport| {
                transport.equal_heights = true;
                transport.shore_routes = routes;
                transport.net_vertical_flux = net;
                transport.thin_at_heights = thin_at_heights;
            })
        };
        let rhs = |transport: &LayerTransport, tracer: &[f64], vertical: VerticalAdvection| {
            let mut rhs = vec![f64::NAN; tracer.len()];
            apply_tracer_transport_3d(
                [AdvectedTracer::new(
                    &mut rhs,
                    tracer,
                    &ExtrapolationTracerBC3D,
                )],
                transport,
                &case.mesh,
                &case.ops,
                &case.geom,
                &case.boundaries,
                vertical,
                ne.into(),
            );
            rhs
        };
        let (direct, routed, routed_net) = (set(false, false), set(true, false), set(true, true));
        assert!(shore.iter().all(|&k| routed.subcell_elements[k]), "{label}");
        assert_eq!(direct.omega, routed.omega, "{label}");
        assert_eq!(direct.subcell, routed.subcell, "{label}");
        let mut tracer = case.state.temp.clone();
        for (idx, t) in tracer.iter_mut().enumerate() {
            let l = idx % nl;
            *t += 0.7 * (l * l) as f64;
        }
        let scale =
            max_abs(direct.subcell.iter().copied()) / 1000.0 * max_abs(tracer.iter().copied());
        let element = |r: &[f64], k: usize| -> f64 {
            (0..nn)
                .map(|i| {
                    let column = &r[(k * nn + i) * nl..(k * nn + i + 1) * nl];
                    case.geom.node_mass(k, i) * column.iter().sum::<f64>()
                })
                .sum()
        };
        let mass_scale = scale * case.geom.node_mass(0, 0) * (nn * nl) as f64;
        let centred = VerticalAdvection::Centred;
        let scheme = VerticalAdvection::default();

        // A uniform tracer: no correction, the thin columns' cells included
        let uniform = vec![34.7; tracer.len()];
        for vertical in [centred, scheme] {
            let a = rhs(&direct, &uniform, vertical);
            let uniform_scale = 34.7 * max_abs(a.iter().copied());
            for (name, other) in [("routed", &routed), ("routed, net", &routed_net)] {
                let b = rhs(other, &uniform, vertical);
                let (mut worst, mut at) = (0.0_f64, 0);
                for (p, (a, b)) in a.iter().zip(&b).enumerate() {
                    if (a - b).abs() > worst {
                        (worst, at) = ((a - b).abs(), p);
                    }
                }
                assert!(
                    worst < 1e-11 * uniform_scale,
                    "{label}; {name}, {vertical:?}: a uniform tracer's tendency moved by \
                     {worst:.3e} of {uniform_scale:.3e} (element {}, node {}, level {})",
                    at / (nn * nl),
                    at / nl % nn,
                    at % nl
                );
            }
        }
        // A tracer that varies: the inventories, and the routes are there
        let (a, b) = (
            rhs(&direct, &tracer, centred),
            rhs(&routed, &tracer, centred),
        );
        let mut changed = 0.0_f64;
        for k in 0..ne {
            let block = k * nn * nl..(k + 1) * nn * nl;
            let difference = max_abs(a[block.clone()].iter().zip(&b[block]).map(|(a, b)| a - b));
            if shore.contains(&k) {
                changed = changed.max(difference);
            } else {
                assert_eq!(
                    difference, 0.0,
                    "{label}; element {k} is not on the subcells"
                );
            }
            let (direct, routed) = (element(&a, k), element(&b, k));
            assert!(
                (direct - routed).abs() < 1e-11 * mass_scale,
                "{label}; element {k}: the inventory tendency {routed:.6e} for {direct:.6e}"
            );
        }
        if nl < 2 {
            assert_eq!(changed, 0.0, "{label}: one layer has no routes");
        } else if thin_node.is_some() {
            assert!(changed > 0.0, "{label}: the routes change nothing");
        } else {
            assert!(changed > 1e-3 * scale, "{label}: the routes change nothing");
        }
        // A thin column's cells are the thin exchange's: no route passes them
        let mut thin_columns = 0;
        for k in shore {
            let flags = routed.element(k).thin;
            for i in (0..nn).filter(|&i| flags[i]) {
                thin_columns += 1;
                let cells = (k * nn + i) * nl..(k * nn + i + 1) * nl;
                assert!(
                    a[cells.clone()]
                        .iter()
                        .zip(&b[cells])
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{label}; element {k}, node {i}: a route passes a thin column"
                );
            }
        }
        assert_eq!(
            thin_columns > 0,
            thin_node.is_some(),
            "{label}: test regime"
        );
        // The climbs through the vertical scheme: centred, the central ones
        let c = rhs(&routed_net, &tracer, centred);
        let difference = max_abs(b.iter().zip(&c).map(|(a, b)| a - b));
        assert!(
            difference < 1e-11 * scale,
            "{label}; centred: the tendencies differ by {difference:.3e} (scale {scale:.3e})"
        );
        // The filled volume, and the bound's rates
        let limited_net = rhs(&routed_net, &tracer, scheme);
        let mut filled = set(true, true);
        filled.fill_tracers_omega(&case.ops, &case.geom, ne.into());
        let same = rhs(&filled, &tracer, scheme);
        assert!(
            limited_net
                .iter()
                .zip(&same)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "{label}: the filled volume is not the kernel's own"
        );
        let net = filled
            .tracers_omega_mut()
            .expect("the volume was filled")
            .to_vec();
        let depth = |idx: usize| case.state.eta.data[idx] - case.bathymetry.data[idx];
        let mut rates = vec![f64::NAN; ne];
        filled.net_vertical_rates_into(&case.ops, &case.geom, depth, depth, 0.0, &mut rates);
        let d_sigma = filled.d_sigma().to_vec();
        if nl < 2 {
            assert!(rates.iter().all(|&r| r == 0.0), "{label}: {rates:?}");
        } else {
            for k in shore {
                let expected = (k * nn..(k + 1) * nn)
                    .filter(|&idx| depth(idx) >= thin)
                    .flat_map(|idx| {
                        let net = &net[idx * (nl + 1)..(idx + 1) * (nl + 1)];
                        let depth = depth(idx);
                        d_sigma
                            .iter()
                            .enumerate()
                            .map(move |(l, ds)| (0.5 * (net[l] + net[l + 1])).abs() / (ds * depth))
                    })
                    .fold(0.0, f64::max);
                assert!(
                    (rates[k] - expected).abs() <= 1e-12 * expected,
                    "{label}; element {k}: the bound's rate {:.6e} for the volume's {expected:.6e}",
                    rates[k]
                );
            }
        }
        // Every other element as one between the two depths
        filled.net_vertical_rates_into(
            &case.ops,
            &case.geom,
            depth,
            depth,
            f64::INFINITY,
            &mut rates,
        );
        assert!(rates.iter().all(|r| r.is_finite()), "{label}: {rates:?}");
    }

    /// [`the_shore_routes_keep_the_direct_edges_volumes`] is not a matter of
    /// the fixture's order, its layer count or its rectangles: P1 to P4,
    /// one to five layers (one layer has no routes, and none is taken),
    /// general quadrilaterals (the review of 2026-12-10).
    #[test]
    fn the_shore_routes_hold_at_other_orders_and_layer_counts() {
        for (order, levels, distort) in [
            (1, 4, false),
            (3, 4, false),
            (4, 3, false),
            (2, 2, false),
            (2, 1, false),
            (1, 2, false),
            (1, 1, false),
            (2, 4, true),
            (1, 3, true),
            (3, 5, true),
        ] {
            shore_routes_hold(order, levels, distort, None, false);
        }
    }

    /// The shore routes beside a thin column (the review of 2026-12-10): an
    /// interface with a thin column on either side is left to the thin
    /// column's exchange ([`LayerTransport::thin_at_heights`] or the
    /// levels' shares), and the routes through the element's other
    /// interfaces keep every cell's volume. A thin column at a corner, on
    /// an edge and (P2 and up) inside the element. The mutant that routes
    /// an interface with one thin column passes every other check here and
    /// the pseudo-energy's exchange identity (whose thin interfaces carry
    /// nothing); it fails the thin column's cells.
    #[test]
    fn the_shore_routes_leave_the_interfaces_beside_a_thin_column() {
        for (order, levels, distort) in [(2, 4, false), (1, 4, false), (3, 3, true), (2, 2, true)] {
            for thin_at_heights in [false, true] {
                for node in [0, 1, 4] {
                    shore_routes_hold(order, levels, distort, Some(node), thin_at_heights);
                }
            }
        }
    }

    /// The step's vertical bound takes an element the stages put on the
    /// subcells for a column between the thin depth and twice it with the
    /// central flux of its columns' transports
    /// ([`central_subcell_fluxes`], in
    /// [`LayerTransport::net_vertical_rates_into`]). That flux is what
    /// [`LayerTransport::compute`] itself puts through the interfaces of a
    /// subcell element the pass did not move, between two columns that are
    /// not thin: to the bit, at P1 to P3 and on general quadrilaterals,
    /// with the state's own transports and with the pass's. (The review of
    /// 2026-12-10: its sign reversed, a tenth of it or the next interface's
    /// metric passed every other gate, the seiche in steps of the bound
    /// with 271 and 275 steps for 272.)
    #[test]
    fn the_bounds_central_fluxes_are_the_transports_own() {
        for (order, distort) in [(2, false), (2, true), (1, true), (3, true)] {
            let mut case = Case::closed_at(order, 4, distort);
            let (nn, nl) = (case.ops.n_nodes, case.sigma.n_levels());
            let n1 = case.ops.n_1d;
            let n_sub = subcell_interfaces(n1);
            let shore = [1, 6];
            for k in shore {
                let idx = k * nn;
                case.bathymetry.data[idx] = case.state.eta.data[idx] - 0.05;
            }
            // (the fixture's pass has no fluxes through the subcell
            // interfaces: the fallback either way)
            for pass in [false, true] {
                let transport = case.transport_of(&Exterior3D::default(), 0.1, pass, |transport| {
                    transport.equal_heights = true;
                    transport.shore_routes = true;
                    transport.net_vertical_flux = true;
                });
                for k in shore {
                    assert!(transport.subcell_elements[k] && transport.fallback[k]);
                    let element = transport.element(k);
                    let mut fluxes = vec![f64::NAN; n_sub * nl];
                    central_subcell_fluxes(&case.ops, &case.geom, k, &element, &mut fluxes);
                    let (mut compared, mut largest) = (0, 0.0_f64);
                    for dir in 0..2 {
                        for line in 0..n1 {
                            for a in 0..n1 - 1 {
                                let (ia, ib) =
                                    (line_node(n1, dir, line, a), line_node(n1, dir, line, a + 1));
                                let slot = subcell_slot(n1, dir, line, a);
                                for l in 0..nl {
                                    let held = element.subcell[slot * nl + l];
                                    if element.thin[ia] || element.thin[ib] {
                                        assert_eq!(held, 0.0);
                                        continue;
                                    }
                                    assert_eq!(
                                        held.to_bits(),
                                        fluxes[slot * nl + l].to_bits(),
                                        "P{order}, distorted {distort}, pass {pass}, element {k}, \
                                         slot {slot}, level {l}: {held:e} for {:e}",
                                        fluxes[slot * nl + l]
                                    );
                                    compared += 1;
                                    largest = largest.max(held.abs());
                                }
                            }
                        }
                    }
                    assert!(
                        compared > 0 && largest > 0.0,
                        "test regime: nothing to compare"
                    );
                }
            }
        }
    }

    /// Regression (Frøya's bed, P1.3, 2026-12-25): a sheared current passes
    /// an element with a dry corner as it passes any other. Uniform over a
    /// flat bed it moves no water up or down, at any node whose interfaces
    /// and faces do not touch the dry column, on parallelograms and general
    /// quadrilaterals. While the interfaces carried the layers' shares of
    /// the barotropic flux alone, the current ended at the element's first
    /// subcell as at a wall: here its `Ω` there was 3.2e-2 m/s at P2 and
    /// 6.2e-2 at P3, for layers that move at up to 0.075 m/s.
    #[test]
    fn a_sheared_current_passes_a_shore_element_without_moving_water_up_or_down() {
        for (order, distort) in [(1, true), (2, false), (2, true), (3, true)] {
            let mut case = Case::closed_at(order, 4, distort);
            let (nn, n1, nl) = (case.ops.n_nodes, case.ops.n_1d, case.sigma.n_levels());
            case.bathymetry.data.fill(-60.0);
            case.state.eta.data.fill(0.0);
            for idx in 0..case.mesh.n_elements * nn {
                for (l, &s) in case.sigma.sigma_rho().iter().enumerate() {
                    case.state.u[idx * nl + l] = 0.2 * (s + 0.5);
                    case.state.v[idx * nl + l] = -0.1 * (s + 0.5);
                }
            }
            // An element inside the basin, its first node dry
            let shore = 5;
            case.bathymetry.data[shore * nn] = -0.05;
            let transport = case.transport_of(&Exterior3D::default(), 0.1, false, |_| {});
            assert!(transport.subcell_elements[shore], "test regime");
            let element = transport.element(shore);
            let beside_the_dry = |i: usize| i == 0 || i == 1 || i == n1;
            let (mut checked, mut beside) = (0, 0.0_f64);
            for i in 0..nn {
                let omega = max_abs(element.omega[i * (nl + 1)..][..nl + 1].iter().copied());
                if beside_the_dry(i) {
                    beside = beside.max(omega);
                    continue;
                }
                checked += 1;
                assert!(
                    omega < 1e-14,
                    "P{order}, distorted {distort}, node {i}: Ω = {omega:.2e} m/s"
                );
            }
            assert!(checked > 0 && beside > 1e-4, "test regime: Ω {beside:.2e}");
        }
    }

    /// The layers' fluxes through a subcell interface add up to its
    /// barotropic flux, are the faces' rule between columns of like depth
    /// (the central average, corrected by the layers' shares), and take
    /// from a deep column's shear no more than twice its neighbour's depth
    /// carries.
    #[test]
    fn the_layers_fluxes_through_an_interface_hold_its_barotropic_flux() {
        let d_sigma = [0.4, 0.3, 0.2, 0.1];
        let m = (3.0, -2.0);
        for (depths, shares) in [
            ([30.0, 24.0], [1.0, 1.0]),
            ([30.0, 15.0], [1.0, 1.0]),
            ([30.0, 1.5], [0.1, 1.0]),
            ([1.5, 30.0], [1.0, 0.1]),
        ] {
            let held = shear_shares(depths[0], depths[1]);
            for (share, expected) in held.into_iter().zip(shares) {
                assert!((share - expected).abs() < 1e-15, "{depths:?}: {held:?}");
            }
            // The layer transports of two sheared columns
            let layers = |depth: f64, mean: f64, shear: f64| -> Vec<f64> {
                (0..4)
                    .map(|l| depth * d_sigma[l] * (mean + shear * (l as f64 - 1.0)))
                    .collect()
            };
            let (au, av) = (layers(depths[0], 0.3, 0.2), layers(depths[0], -0.1, 0.05));
            let (bu, bv) = (layers(depths[1], 0.1, -0.1), layers(depths[1], 0.2, 0.3));
            let columns = [[&au[..], &av[..]], [&bu[..], &bv[..]]];
            let sum = |q: &[f64]| q.iter().sum::<f64>();
            let means = [&au, &bu].map(|q| m.0 * sum(q));
            let central = 0.5 * (means[0] + means[1] + m.1 * (sum(&av) + sum(&bv)));
            for bar in [None, Some(7.0)] {
                let mut fluxes = [f64::NAN; 4];
                subcell_layer_fluxes(m, columns, held, bar, &d_sigma, &mut fluxes);
                let total = bar.unwrap_or(central);
                assert!((sum(&fluxes) - total).abs() < 1e-13, "{fluxes:?}: {total}");
                if shares == [1.0, 1.0] {
                    for l in 0..4 {
                        let own = 0.5 * (m.0 * (au[l] + bu[l]) + m.1 * (av[l] + bv[l]));
                        let faces = own + d_sigma[l] * (total - central);
                        assert!((fluxes[l] - faces).abs() < 1e-13, "layer {l}");
                    }
                }
            }
        }
    }

    /// P4.5: what [`relieve_mean_flow_damping`] leaves in the slow forcing of
    /// the layers' upwinding, on quadrilaterals of any shape over an uneven
    /// bed. Whatever the step, what it takes out moves momentum between
    /// elements and makes none. With layers of one velocity (`u_l = ū`) what
    /// is left beyond the net flow's own takes energy from the mean flow, at
    /// a rate of at most `MEAN_FLOW_DAMPING_LIMIT / Δt` at every node. A step
    /// that carries it all takes nothing out. So too over a bed of the mean
    /// flow's own, 0.3 to 3 times as deep from node to node: a force there
    /// goes to the flow by its share (`TwoBeds::exchange`), and the momentum
    /// and the energy are the layers', without it.
    #[test]
    fn the_relieved_upwinding_of_the_mean_flow_conserves_dissipates_and_fits_the_step() {
        for (order, distort) in [(1, true), (2, false), (2, true), (3, true)] {
            let case = Case::closed_at(order, 4, distort);
            let transport = case.transport();
            let (ne, nn, nl) = (case.mesh.n_elements, case.ops.n_nodes, 4);
            let depth = |idx: usize| case.state.eta.data[idx] - case.bathymetry.data[idx];
            let mass = |idx: usize| case.geom.mass[idx];
            let sum = |f: &dyn Fn(usize) -> f64| (0..ne * nn).map(f).sum::<f64>();
            // A mean flow with jumps, and the pattern that a face damps most
            let rough: Vec<f64> = (0..ne * nn).map(|i| (1.7 * i as f64).sin()).collect();
            let signs: Vec<f64> = (0..ne * nn)
                .map(|i| {
                    if (i / nn / 4 + i / nn % 4).is_multiple_of(2) {
                        1.0
                    } else {
                        -1.0
                    }
                })
                .collect();
            let columns = |mean: &[f64], shear: f64| -> Vec<f64> {
                (0..ne * nn * nl)
                    .map(|j| mean[j / nl] + shear * (0.9 * j as f64).cos())
                    .collect()
            };
            let one = |_: usize| 1.0;
            let two = |idx: usize| 3.0_f64.powf((2.3 * idx as f64).sin());
            let relief = |share: &(dyn Fn(usize) -> f64 + Sync), shear: f64, dt: f64| {
                let (u, v) = (columns(&rough, shear), columns(&signs, shear));
                let mut upwinding = vec![LayerUpwinding::default(); ne * 4 * case.ops.n_face_nodes];
                let ds = [0.25; 4];
                layer_upwinding(
                    &transport,
                    [&u, &v],
                    Some(&ds),
                    &case.mesh,
                    &case.ops,
                    &mut upwinding,
                );
                // The layers dissipate at least `H [ū]²`, whatever their jumps
                for (s, layers) in upwinding.iter().enumerate() {
                    let nfn = case.ops.n_face_nodes;
                    let (k, f, fi) = (s / (4 * nfn), s / nfn % 4, s % nfn);
                    let Some(nb) = case.mesh.neighbor(ElementIndex::new(k), f) else {
                        continue;
                    };
                    let own = (k * nn + case.ops.face_nodes[f][fi]) * nl;
                    let other = (nb.element * nn + case.ops.face_nodes[nb.face][nfn - 1 - fi]) * nl;
                    let jumps = (0..nl).map(|l| u[own + l] - u[other + l]);
                    let mean: f64 = jumps.clone().zip(ds).map(|(jump, ds)| ds * jump).sum();
                    let faces = &transport.face[s * nl..(s + 1) * nl];
                    let work: f64 = jumps.zip(faces).map(|(j, flux)| flux.abs() * j * j).sum();
                    let least = layers.alike * layers.net * mean * mean;
                    assert!(
                        least <= work * (1.0 + 1e-12),
                        "P{order}: {least} over {work}"
                    );
                }
                let mut g = [vec![0.0; ne * nn], vec![0.0; ne * nn]];
                let [gu, gv] = &mut g;
                relieve_mean_flow_damping(
                    [gu, gv],
                    &upwinding,
                    [&rough, &signs],
                    share,
                    depth,
                    dt,
                    &case.mesh,
                    &case.ops,
                    &case.geom,
                );
                g
            };
            let endless = f64::INFINITY;
            let mut most = 0.0_f64;
            let shares: [&(dyn Fn(usize) -> f64 + Sync); 2] = [&one, &two];
            for (share, dt) in shares
                .into_iter()
                .flat_map(|share| [1e-3, 200.0, 1e3, 1e4].map(|dt| (share, dt)))
            {
                // All of the excess κ is what an endless step gives back
                let (whole, out) = (relief(share, 0.0, endless), relief(share, 0.0, dt));
                for ((out, whole), mean) in out.iter().zip(&whole).zip([&rough, &signs]) {
                    let scale = sum(&|i| mass(i) * whole[i].abs());
                    let made = sum(&|i| mass(i) * out[i] / share(i));
                    assert!(made.abs() < 1e-12 * scale, "P{order}, {dt} s: {made:.2e}");
                    let work = sum(&|i| mass(i) * mean[i] * (out[i] - whole[i]) / share(i));
                    assert!(work <= 1e-12 * scale, "P{order}, {dt} s: energy {work:.2e}");
                    for i in 0..ne * nn {
                        let rate = (out[i] - whole[i]).abs() / depth(i) * dt;
                        assert!(
                            rate <= MEAN_FLOW_DAMPING_LIMIT * (1.0 + 1e-12),
                            "P{order}, {dt} s: node {i} is damped at {rate:.2} a step"
                        );
                    }
                }
                // (over two beds what the pass does not dissipate stays)
                let left = relief(share, 0.0, 1e-9);
                let taken = max_abs(out[1].iter().zip(&left[1]).map(|(out, left)| out - left));
                assert!(
                    dt > 1e-3 || taken == 0.0,
                    "P{order}: a short step carries it all"
                );
                most = most.max(taken);
                // With a shear of its own in every column
                let (whole, out) = (relief(share, 0.3, endless), relief(share, 0.3, dt));
                for (out, whole) in out.iter().zip(&whole) {
                    let scale = sum(&|i| mass(i) * whole[i].abs());
                    let made = sum(&|i| mass(i) * out[i] / share(i));
                    assert!(made.abs() < 1e-12 * scale, "P{order}, {dt} s: {made:.2e}");
                }
            }
            assert!(
                most > 0.0,
                "P{order}: test regime: a long step carries it all"
            );
            // On a bed `χ` times as deep less of the mean flow's upwinding is
            // taken back, by `(1 − 1/χ²)(1 − a⁴)`: that much, left in `g`,
            // dissipates. An endless step leaves none of either, as over one
            // bed
            let (deep, deeper) = (|_: usize| 2.0, |_: usize| 4.0);
            let (left, more) = (relief(&deep, 0.3, 1e-9), relief(&deeper, 0.3, 1e-9));
            let none = relief(&|_| 0.5, 0.3, 1e-9);
            let (whole, over_two) = (relief(&one, 0.0, endless), relief(&deep, 0.0, endless));
            for (c, mean) in [&rough, &signs].into_iter().enumerate() {
                let scale = max_abs(left[c].iter().copied());
                assert!(sum(&|i| mass(i) * mean[i] * left[c][i]) < 0.0);
                for i in 0..ne * nn {
                    let expected = left[c][i] / 2.0 * (1.0 - 1.0 / 16.0) / (1.0 - 1.0 / 4.0);
                    assert!((more[c][i] / 4.0 - expected).abs() < 1e-12 * scale);
                    assert_eq!(none[c][i], 0.0);
                    assert!((over_two[c][i] / 2.0 - whole[c][i]).abs() < 1e-12 * scale);
                }
            }
        }
    }

    /// Conservation: the inventory tendency integrates to zero in a closed
    /// basin, whatever the tracer's boundary value (the P0.22 regression: heat
    /// and salt must not cross a coastline that water cannot), and on a
    /// periodic mesh.
    #[test]
    fn tracer_inventory_is_conserved() {
        let bcs: [&dyn TracerBoundaryCondition3D; 3] = [
            &ExtrapolationTracerBC3D,
            &FixedTracerBC3D::new(5.0),
            &UpwindTracerBC3D::new(5.0),
        ];
        for case in [Case::closed(), Case::periodic()] {
            let transport = case.transport();
            let hu_scale = max_abs(transport.hu.iter().copied());
            let scale = case.integral(&vec![hu_scale / 1000.0; case.state.temp.len()])
                * max_abs(case.state.temp.iter().copied());
            for bc in bcs {
                let rhs = case.tracer_rhs(&transport, &case.state.temp, bc);
                let tendency = case.integral(&rhs);
                assert!(
                    tendency.abs() < 1e-12 * scale,
                    "inventory tendency {tendency:.3e} (advective scale {scale:.3e})"
                );
            }
        }
    }

    /// Open faces: the inventory changes by exactly the tracer carried through
    /// them, `d/dt ∫ Σ_l H_z C = −∮ Σ_l F_l C_up` (the interior's value on
    /// outflow, the boundary condition's on inflow): nothing is created or
    /// lost at the boundary.
    #[test]
    fn open_boundaries_change_the_inventory_by_the_boundary_flux() {
        let case = Case::open();
        let transport = case.transport();
        let (nn, nfn, nl) = (
            case.ops.n_nodes,
            case.ops.n_face_nodes,
            case.sigma.n_levels(),
        );
        let tracer = &case.state.temp;
        let bcs: [&dyn TracerBoundaryCondition3D; 2] =
            [&ExtrapolationTracerBC3D, &UpwindTracerBC3D::new(5.0)];
        for bc in bcs {
            let tendency = case.integral(&case.tracer_rhs(&transport, tracer, bc));
            let (mut outflow, mut scale) = (0.0, 0.0);
            for k in 0..case.mesh.n_elements {
                let el = ElementIndex::new(k);
                for f in 0..4 {
                    let FaceExterior::Open(tag) = case.boundaries.exterior(&case.mesh, el, f)
                    else {
                        continue;
                    };
                    for (fi, &node) in case.ops.face_nodes[f].iter().enumerate() {
                        let slot = (k * 4 + f) * nfn + fi;
                        let weight = case.ops.weights_1d[fi] * case.geom.surface_jacobian(k, f, fi);
                        for l in 0..nl {
                            let flux = transport.face[slot * nl + l];
                            let interior = tracer[(k * nn + node) * nl + l];
                            let c = if flux >= 0.0 {
                                interior
                            } else {
                                bc.exterior_value(&TracerBCContext3D {
                                    element: k,
                                    face: f,
                                    level: l,
                                    face_node: fi,
                                    boundary_tag: Some(tag),
                                    interior_value: interior,
                                    normal_velocity: flux,
                                })
                            };
                            outflow += weight * flux * c;
                            scale += (weight * flux * c).abs();
                        }
                    }
                }
            }
            assert!(
                (tendency + outflow).abs() < 1e-12 * scale,
                "inventory tendency {tendency:.6e} vs boundary outflow {outflow:.6e}"
            );
        }
    }

    /// Vertically the tracer is upwinded on Ω: upward flux takes the lower
    /// layer's value, downward the upper layer's. Inventory form: the flux
    /// difference is not divided by `H_z`.
    #[test]
    fn vertical_tracer_flux_is_upwind() {
        let mesh = Mesh2D::uniform_periodic(0.0, 1.0, 0.0, 1.0, 1, 1);
        let ops = DGOperators2D::new(1);
        let geom = GeometricFactors2D::compute(&mesh, &ops);
        let nl = 3;
        let mut transport = LayerTransport::new(1, &ops, nl);
        let tracer: Vec<f64> = (0..ops.n_nodes).flat_map(|_| [1.0, 2.0, 4.0]).collect();
        for (w, expected) in [(1.0, [-1.0, -1.0, 2.0]), (-1.0, [2.0, 2.0, -4.0])] {
            for column in transport.omega.chunks_exact_mut(nl + 1) {
                column.copy_from_slice(&[0.0, w, w, 0.0]);
            }
            let mut rhs = vec![0.0; tracer.len()];
            apply_tracer_transport_3d(
                [AdvectedTracer {
                    rhs: &mut rhs,
                    tracer: &tracer,
                    bc: &ExtrapolationTracerBC3D,
                    exterior: None,
                    reference: None,
                    range: UNBOUNDED,
                }],
                &transport,
                &mesh,
                &ops,
                &geom,
                &Boundaries3D::default(),
                VerticalAdvection::Upwind,
                mesh.n_elements.into(),
            );
            for column in rhs.chunks_exact(nl) {
                for (got, want) in column.iter().zip(expected) {
                    assert!((got - want).abs() < 1e-14, "Ω = {w}: {column:?}");
                }
            }
        }
    }

    const ALL_SCHEMES: [VerticalAdvection; 6] = [
        VerticalAdvection::Centred,
        VerticalAdvection::Upwind,
        VerticalAdvection::Tvd,
        VerticalAdvection::Akima,
        VerticalAdvection::LimitedAkima,
        VerticalAdvection::HermiteMean,
    ];

    /// The vertical tracer tendency of `tracer` (one column per node of a
    /// single P1 element, 4 stretched layers, no horizontal transport) for
    /// `Ω` = `omega` at the σ-surfaces, about `reference` if any.
    fn vertical_tendency(
        scheme: VerticalAdvection,
        tracer: &[f64],
        reference: Option<&[f64]>,
        omega: [f64; 5],
    ) -> Vec<f64> {
        let mesh = Mesh2D::uniform_periodic(0.0, 1.0, 0.0, 1.0, 1, 1);
        let ops = DGOperators2D::new(1);
        let geom = GeometricFactors2D::compute(&mesh, &ops);
        let mut transport = LayerTransport::new(1, &ops, 4);
        transport.set_d_sigma(&[0.4, 0.3, 0.2, 0.1]);
        for column in transport.omega.as_chunks_mut::<5>().0 {
            column.copy_from_slice(&omega);
        }
        let mut rhs = vec![0.0; tracer.len()];
        apply_tracer_transport_3d(
            [AdvectedTracer {
                rhs: &mut rhs,
                tracer,
                bc: &ExtrapolationTracerBC3D,
                exterior: None,
                reference,
                range: UNBOUNDED,
            }],
            &transport,
            &mesh,
            &ops,
            &geom,
            &Boundaries3D::default(),
            scheme,
            mesh.n_elements.into(),
        );
        rhs
    }

    /// One 4-layer column, bed first, repeated at the 4 nodes of a P1 element.
    fn columns(column: [f64; 4]) -> Vec<f64> {
        (0..4).flat_map(|_| column).collect()
    }

    /// Two up and one down: both upwind sides at the interior surfaces.
    const OMEGAS: [[f64; 5]; 2] = [[0.0, 0.3, -0.15, 0.3, 0.0], [0.0, -0.3, 0.15, -0.3, 0.0]];

    /// A curved stratification (warm above a pycnocline), where the schemes
    /// differ from centred.
    const STRATIFIED: [f64; 4] = [6.9, 7.0, 9.8, 10.0];

    /// About a reference equal to the tracer, every scheme's vertical flux is
    /// centred's (TODO P1.3: the background's surface values must be the
    /// arithmetic mean), as is a column stratified like the reference at a
    /// fraction of its strength.
    #[test]
    fn vertical_flux_about_its_own_stratification_is_centred() {
        let reference = columns(STRATIFIED);
        for omega in OMEGAS {
            for scaled in [1.0, 0.6, 0.1] {
                let tracer: Vec<f64> = reference.iter().map(|r| 3.0 + scaled * r).collect();
                let centred = vertical_tendency(VerticalAdvection::Centred, &tracer, None, omega);
                for scheme in ALL_SCHEMES {
                    let about = vertical_tendency(scheme, &tracer, Some(&reference), omega);
                    let error = about
                        .iter()
                        .zip(&centred)
                        .map(|(a, c)| (a - c).abs())
                        .fold(0.0, f64::max);
                    assert!(
                        error < 1e-13,
                        "{scheme:?} at {scaled}: off centred by {error:.2e}"
                    );
                    if scheme != VerticalAdvection::Centred && scaled == 1.0 {
                        let plain = vertical_tendency(scheme, &tracer, None, omega);
                        assert!(
                            plain
                                .iter()
                                .zip(&centred)
                                .any(|(a, c)| (a - c).abs() > 1e-3),
                            "{scheme:?} should differ from centred on a curved profile"
                        );
                    }
                }
            }
        }
    }

    /// A uniform tracer stays uniform about any reference (constancy: its
    /// tendency is `C δΩ`, the layer thickness's change), and the vertical
    /// fluxes conserve the column's inventory about any reference.
    #[test]
    fn vertical_flux_about_a_reference_keeps_constancy_and_inventory() {
        let reference = columns(STRATIFIED);
        let uniform = columns([4.0; 4]);
        let mixed = columns([7.2, 6.8, 9.9, 9.0]);
        for omega in OMEGAS {
            for scheme in ALL_SCHEMES {
                let about = vertical_tendency(scheme, &uniform, Some(&reference), omega);
                for column in about.as_chunks::<4>().0 {
                    for (l, &r) in column.iter().enumerate() {
                        let want = -4.0 * (omega[l + 1] - omega[l]);
                        assert!(
                            (r - want).abs() < 1e-14,
                            "{scheme:?} level {l}: {r} against {want}"
                        );
                    }
                }
                let about = vertical_tendency(scheme, &mixed, Some(&reference), omega);
                for column in about.as_chunks::<4>().0 {
                    let sum: f64 = column.iter().sum();
                    assert!(sum.abs() < 1e-14, "{scheme:?}: the column gained {sum:.2e}");
                }
            }
        }
    }

    /// A front far sharper than the reference keeps the scheme's limiting:
    /// with the bounded schemes its surface value stays between the two
    /// layers'.
    #[test]
    fn vertical_flux_about_a_reference_keeps_a_front_bounded() {
        let reference = columns([7.0, 7.1, 7.2, 7.3]);
        let front = columns([7.0, 7.0, 12.0, 12.0]);
        let omega = [0.0, 0.3, 0.3, 0.3, 0.0];
        for scheme in [
            VerticalAdvection::Upwind,
            VerticalAdvection::Tvd,
            VerticalAdvection::LimitedAkima,
        ] {
            let plain = vertical_tendency(scheme, &front, None, omega);
            let about = vertical_tendency(scheme, &front, Some(&reference), omega);
            // Below the front, layer 1 passes up water at a surface value
            // between 7 and 12 and gets 7: its tendency lies in
            // [−0.3·(12 − 7), 0] for a bounded surface value
            for (rhs, name) in [(&plain, "plain"), (&about, "about")] {
                for column in rhs.as_chunks::<4>().0 {
                    assert!(
                        (-1.5 - 1e-14..=1e-14).contains(&column[1]),
                        "{scheme:?} {name}: {column:?}"
                    );
                }
            }
        }
    }

    /// Forward-Euler steps of a column's layer inventories `H_z C` and
    /// thicknesses under the vertical advection of `scheme` alone, for `Ω` at
    /// the σ-surfaces (`omega`, bed first, up positive; no horizontal
    /// transport), `dt` apart: the concentrations after each step
    /// (`H_z' = −δΩ`, `(H_z C)' = −δ(Ω C_s)`), and the column's inventory.
    /// The column's depth is that of its layers, which no step changes
    /// (`Ω` is zero at both ends), so `shed`'s `dt_over_depth` is `dt/Σ hz`
    /// (or zero, for a bound that does not know the Courant number).
    fn euler_steps(
        scheme: VerticalAdvection,
        shed: EndLayerShed,
        mut column: Vec<f64>,
        mut hz: Vec<f64>,
        omega: &[f64],
        dt: f64,
        steps: usize,
    ) -> (Vec<Vec<f64>>, f64) {
        let nl = column.len();
        let d_sigma = vec![1.0 / nl as f64; nl];
        let (mut slope, mut surface) = (vec![0.0; nl], vec![0.0; nl + 1]);
        let inventory =
            |column: &[f64], hz: &[f64]| column.iter().zip(hz).map(|(c, h)| c * h).sum();
        let before: f64 = inventory(&column, &hz);
        let mut history = Vec::new();
        for _ in 0..steps {
            scheme.surface_values(
                &column,
                omega,
                ColumnCells {
                    d_sigma: &d_sigma,
                    inverse_pairs: &inverse_pair_sums_of(&d_sigma),
                },
                shed,
                &mut slope,
                &mut surface,
            );
            for l in 0..nl {
                let q = column[l] * hz[l]
                    - dt * (omega[l + 1] * surface[l + 1] - omega[l] * surface[l]);
                hz[l] -= dt * (omega[l + 1] - omega[l]);
                column[l] = q / hz[l];
            }
            history.push(column.clone());
        }
        let after: f64 = inventory(&column, &hz);
        assert!(
            (after - before).abs() < 1e-12 * before.abs().max(1.0),
            "{scheme:?}: the column's inventory went from {before} to {after}"
        );
        (history, after)
    }

    /// A surface layer that sheds water downward as the water column thins
    /// under it (the landward flank of a sill, where the bed rises under the
    /// brackish layer of a river), over a halocline: the surface layer is
    /// fresh (0.03) and the layers below salt up linearly. A linear profile
    /// through the three means is negative at the surface, so the unbounded
    /// second-order value for the water that leaves takes more salt out of the
    /// layer than it has, and its mean falls through zero; within the range the
    /// layer's salinity only falls by the share of the layer that leaves.
    #[test]
    fn a_surface_layer_shedding_water_over_a_halocline_stays_in_range() {
        let shed = EndLayerShed {
            range: (0.0, 42.0),
            dt_over_depth: 10.0 / 60.0,
        };
        // Bed first; all the layers thick against the shedding
        let column = vec![33.0, 33.0, 25.0, 1.8, 0.9, 0.03];
        let hz = vec![10.0; 6];
        // Downward through the surface layer's lower surface only: that layer
        // thins by a tenth of its thickness per step, the one under it grows
        let mut omega = vec![0.0; 7];
        omega[5] = -0.1;
        for scheme in [VerticalAdvection::LimitedAkima, VerticalAdvection::Tvd] {
            let (history, _) = euler_steps(
                scheme,
                EndLayerShed::NONE,
                column.clone(),
                hz.clone(),
                &omega,
                10.0,
                4,
            );
            let unbounded = history.iter().map(|c| c[5]).fold(f64::INFINITY, f64::min);
            assert!(
                unbounded < -0.01,
                "{scheme:?}: without the range the surface layer ended at {unbounded}, not \
                 below zero: the test does not test"
            );
            let (history, _) =
                euler_steps(scheme, shed, column.clone(), hz.clone(), &omega, 10.0, 4);
            let bounded = history.iter().map(|c| c[5]).fold(f64::INFINITY, f64::min);
            assert!(
                bounded >= 0.0,
                "{scheme:?}: the surface layer fell to {bounded}"
            );
            // and no other layer leaves the range either
            for column in &history {
                assert!(
                    column.iter().all(|&c| (0.0..=33.0 + 1e-12).contains(&c)),
                    "{scheme:?}: {column:?}"
                );
            }
        }
    }

    /// The same at the bed: a bed layer at the range's top, shedding water
    /// upward, stays below it.
    #[test]
    fn a_bed_layer_shedding_water_stays_in_range() {
        let shed = EndLayerShed {
            range: (-2.0, 40.0),
            dt_over_depth: 10.0 / 60.0,
        };
        // A bed layer at the top of the range under a steep thermocline
        let column = vec![39.99, 39.1, 38.2, 20.0, 10.0, 5.0];
        let hz = vec![10.0; 6];
        let mut omega = vec![0.0; 7];
        omega[1] = 0.1;
        for scheme in [VerticalAdvection::LimitedAkima, VerticalAdvection::Tvd] {
            let (history, _) = euler_steps(
                scheme,
                EndLayerShed::NONE,
                column.clone(),
                hz.clone(),
                &omega,
                10.0,
                4,
            );
            let unbounded = history
                .iter()
                .map(|c| c[0])
                .fold(f64::NEG_INFINITY, f64::max);
            assert!(
                unbounded > 40.01,
                "{scheme:?}: {unbounded}: the test does not test"
            );
            let (history, _) =
                euler_steps(scheme, shed, column.clone(), hz.clone(), &omega, 10.0, 4);
            let bounded = history
                .iter()
                .map(|c| c[0])
                .fold(f64::NEG_INFINITY, f64::max);
            assert!(
                bounded <= 40.0,
                "{scheme:?}: the bed layer rose to {bounded}"
            );
        }
    }

    /// The same layers at an outflow Courant number beyond ½ (the explicit
    /// part of the default implicit split reaches 0.8, the step bound
    /// without it 1): the layer's mean falls by `c δ/(1 − c)` of the
    /// increment `δ`, which a profile within the range does not bound
    /// beyond ½. One forward-Euler step, as in a stage.
    #[test]
    fn a_layer_shedding_water_at_a_high_courant_number_stays_in_range() {
        let (dt, depth) = (10.0, 60.0);
        let surface_column = vec![33.0, 33.0, 25.0, 1.8, 0.9, 0.03];
        let bed_column = vec![39.99, 39.1, 38.2, 20.0, 10.0, 5.0];
        let hz = vec![10.0; 6];
        for courant in [0.55, 0.6, 0.8, 0.95] {
            for scheme in [VerticalAdvection::LimitedAkima, VerticalAdvection::Tvd] {
                // `Ω dt/H_z = c` with H_z = 10 m
                let mut down = vec![0.0; 7];
                down[5] = -courant;
                let mut up = vec![0.0; 7];
                up[1] = courant;
                for (column, omega, range, end) in [
                    (&surface_column, &down, (0.0, 42.0), 5),
                    (&bed_column, &up, (-2.0, 40.0), 0),
                ] {
                    let step = |dt_over_depth| {
                        let shed = EndLayerShed {
                            range,
                            dt_over_depth,
                        };
                        let (history, _) =
                            euler_steps(scheme, shed, column.clone(), hz.clone(), omega, dt, 1);
                        history[0].clone()
                    };
                    // Without the Courant number the end layer ends out of the range
                    let blind = step(0.0);
                    assert!(
                        blind[end] < range.0 || blind[end] > range.1,
                        "{scheme:?}, c = {courant}: the blind bound ended at {} within {range:?}: \
                         the test does not test",
                        blind[end]
                    );
                    let aware = step(dt / depth);
                    assert!(
                        aware
                            .iter()
                            .all(|&c| c >= range.0 - 1e-12 && c <= range.1 + 1e-12),
                        "{scheme:?}, c = {courant}: {aware:?} leaves {range:?}"
                    );
                }
            }
        }
    }

    /// Away from the range's ends the bound changes nothing, to the bit, and
    /// a mean outside the range leaves first order.
    #[test]
    fn the_range_leaves_a_column_in_its_interior_alone() {
        let column = [10.0, 10.5, 11.2, 11.9, 12.1, 12.4];
        let d_sigma = [1.0 / 6.0; 6];
        for scheme in [VerticalAdvection::LimitedAkima, VerticalAdvection::Tvd] {
            for w in [1.0, -1.0] {
                let mut omega = [w; 7];
                (omega[0], omega[6]) = (0.0, 0.0);
                let at = |range| {
                    let (mut slope, mut surface) = ([0.0; 6], [0.0; 7]);
                    let shed = EndLayerShed {
                        range,
                        dt_over_depth: 0.0,
                    };
                    scheme.surface_values(
                        &column,
                        &omega,
                        ColumnCells {
                            d_sigma: &d_sigma,
                            inverse_pairs: &inverse_pair_sums_of(&d_sigma),
                        },
                        shed,
                        &mut slope,
                        &mut surface,
                    );
                    surface
                };
                assert_eq!(at((-2.0, 40.0)), at(UNBOUNDED), "{scheme:?}, Ω = {w}");
            }
        }
        // A mean beyond the range keeps only an increment towards it: 41 above
        // a range ending at 40 has a profile ending at 41 + 0.3 or 41 - 0.3
        assert_eq!(in_range(-0.3, 41.0, (-2.0, 40.0), 0.0), 0.0);
        assert_eq!(in_range(0.3, 41.0, (-2.0, 40.0), 0.0), 0.3);
        assert_eq!(in_range(0.3, -3.0, (-2.0, 40.0), 0.0), 0.0);
        assert_eq!(in_range(-0.3, -3.0, (-2.0, 40.0), 0.0), -0.3);
        // The profile's end value `mean − increment` stays within the range
        assert_eq!(in_range(5.0, 1.0, (0.0, 42.0), 0.0), 1.0);
        assert_eq!(in_range(-5.0, 41.0, (0.0, 42.0), 0.0), -1.0);
        assert_eq!(in_range(0.5, 1.0, (0.0, 42.0), 0.0), 0.5);
        assert_eq!(in_range(0.5, 1.0, UNBOUNDED, 0.0), 0.5);
    }

    /// Up to a Courant number of ½ the range is the profile's, bit for bit; beyond
    /// it the increment is `(1 − c)/c` of the distance from the mean to the
    /// bound, none at 1 and above; without a bound nothing changes.
    #[test]
    fn the_range_shrinks_with_the_courant_number_beyond_one_half() {
        let range = (0.0, 42.0);
        for c in [0.0, 0.25, 0.5] {
            assert_eq!(in_range(5.0, 1.0, range, c), 1.0, "c = {c}");
            assert_eq!(in_range(-5.0, 41.0, range, c), -1.0, "c = {c}");
        }
        assert!((in_range(5.0, 1.0, range, 0.8) - 0.25).abs() < 1e-15);
        assert!((in_range(-5.0, 41.0, range, 0.6) + 0.4 / 0.6).abs() < 1e-15);
        for c in [1.0, 1.5, 100.0] {
            assert_eq!(in_range(5.0, 1.0, range, c), 0.0, "c = {c}");
            assert_eq!(in_range(-5.0, 41.0, range, c), 0.0, "c = {c}");
        }
        // An increment already inside the share is kept
        assert_eq!(in_range(0.1, 1.0, range, 0.8), 0.1);
        // No bound, no Courant number to keep
        for c in [0.0, 0.8, 3.0] {
            assert_eq!(in_range(5.0, 1.0, UNBOUNDED, c), 5.0, "c = {c}");
            assert_eq!(in_range(-5.0, 1.0, UNBOUNDED, c), -5.0, "c = {c}");
        }
        // One bound: the other side is free
        assert_eq!(in_range(-5.0, 1.0, (0.0, f64::INFINITY), 0.8), -5.0);
        assert!((in_range(5.0, 1.0, (0.0, f64::INFINITY), 0.8) - 0.25).abs() < 1e-15);
    }

    /// Surface values of `scheme` on `column` with layers `d_sigma` and a
    /// uniform `Ω = w` through the interior surfaces.
    fn surfaces(scheme: VerticalAdvection, column: &[f64], d_sigma: &[f64], w: f64) -> Vec<f64> {
        let nl = column.len();
        let mut omega = vec![w; nl + 1];
        (omega[0], omega[nl]) = (0.0, 0.0);
        let (mut slope, mut surface) = (vec![0.0; nl], vec![f64::NAN; nl + 1]);
        let none = EndLayerShed::NONE;
        scheme.surface_values(
            column,
            &omega,
            ColumnCells {
                d_sigma,
                inverse_pairs: &inverse_pair_sums_of(d_sigma),
            },
            none,
            &mut slope,
            &mut surface,
        );
        surface
    }

    /// Layers stretched by up to 2.5× between neighbours, and a linear
    /// profile `C = 3 + 2z` sampled as layer means (their centre values).
    fn stretched_linear() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let d_sigma = vec![0.05, 0.125, 0.2, 0.25, 0.375];
        let mut faces = vec![-1.0];
        for ds in &d_sigma {
            faces.push(faces.last().unwrap() + ds);
        }
        let column = (0..5).map(|l| 3.0 + (faces[l] + faces[l + 1])).collect();
        (column, d_sigma, faces)
    }

    /// The Akima surface values: exact for a linear profile (on stretched
    /// levels too), the plain average next to an extremum (zero slope
    /// there), and independent of the sign of Ω (centred).
    #[test]
    fn vertical_akima_values_are_centred_and_exact_for_linear_profiles() {
        let akima = VerticalAdvection::Akima;
        let linear = [1.0, 3.0, 5.0, 7.0, 9.0];
        for w in [1.0, -1.0] {
            let surface = surfaces(akima, &linear, &[1.0; 5], w);
            for l in 1..linear.len() {
                assert!((surface[l] - (2.0 * l as f64)).abs() < 1e-14, "{surface:?}");
            }
        }
        let (column, d_sigma, faces) = stretched_linear();
        for w in [1.0, -1.0] {
            let surface = surfaces(akima, &column, &d_sigma, w);
            for l in 1..5 {
                let want = 3.0 + 2.0 * faces[l];
                assert!((surface[l] - want).abs() < 1e-13, "{surface:?}");
            }
        }
        // Harmonic-mean slopes d = [1, 4/3, 2] (one-sided at the ends):
        // C_{1/2} = ½(1 + 2 − (4/3 − 1)/3), C_{3/2} = ½(2 + 4 − (2 − 4/3)/3),
        // ROMS's index-space formula on uniform levels
        let surface = surfaces(akima, &[1.0, 2.0, 4.0], &[1.0; 3], 1.0);
        assert!((surface[1] - 13.0 / 9.0).abs() < 1e-14, "{surface:?}");
        assert!((surface[2] - 26.0 / 9.0).abs() < 1e-14, "{surface:?}");
        // The same on uniform levels of any thickness
        let thin = surfaces(akima, &[1.0, 2.0, 4.0], &[0.1; 3], 1.0);
        assert!((thin[1] - 13.0 / 9.0).abs() < 1e-13, "{thin:?}");
        // Level 1 is a maximum: its slope is zero
        let peaked = [1.0, 3.0, 2.0, 1.0];
        let surface = surfaces(akima, &peaked, &[1.0; 4], -1.0);
        let d = [2.0, 0.0, -1.0, -1.0];
        for l in 1..4 {
            let want = 0.5 * (peaked[l - 1] + peaked[l] - (d[l] - d[l - 1]) / 3.0);
            assert!((surface[l] - want).abs() < 1e-14, "{surface:?}");
        }
        // One level: nothing to reconstruct
        assert_eq!(surfaces(akima, &[4.0], &[1.0], 1.0), vec![0.0, 0.0]);
    }

    /// The TVD surface values: third-order upwind `(5C_up + 2C_down −
    /// C_far)/6` where the limiter allows it, linear out of an end layer,
    /// exact for a linear profile (on stretched levels too), first order at
    /// an extremum, and never outside the two neighbouring layers' values.
    #[test]
    fn vertical_tvd_values_are_third_order_upwind_and_bounded() {
        let tvd = VerticalAdvection::Tvd;
        // Smooth and monotone: 1, 2, 4, 7 (unlimited increments)
        let column = [1.0, 2.0, 4.0, 7.0];
        let up = surfaces(tvd, &column, &[1.0; 4], 1.0);
        assert_eq!(up[1], 1.5, "linear out of the bed layer");
        assert!((up[2] - (5.0 * 2.0 + 2.0 * 4.0 - 1.0) / 6.0).abs() < 1e-14);
        assert!((up[3] - (5.0 * 4.0 + 2.0 * 7.0 - 2.0) / 6.0).abs() < 1e-14);
        let down = surfaces(tvd, &column, &[1.0; 4], -1.0);
        assert!((down[1] - (5.0 * 2.0 + 2.0 * 1.0 - 4.0) / 6.0).abs() < 1e-14);
        assert!((down[2] - (5.0 * 4.0 + 2.0 * 2.0 - 7.0) / 6.0).abs() < 1e-14);
        assert_eq!(down[3], 5.5, "linear out of the surface layer");

        let (column, d_sigma, faces) = stretched_linear();
        for w in [1.0, -1.0] {
            let surface = surfaces(tvd, &column, &d_sigma, w);
            for l in 1..5 {
                let want = 3.0 + 2.0 * faces[l];
                assert!((surface[l] - want).abs() < 1e-13, "Ω = {w}: {surface:?}");
            }
        }

        // A step and a spike: no value outside its neighbours
        for column in [
            [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        ] {
            for w in [1.0, -1.0] {
                let surface = surfaces(tvd, &column, &[1.0; 6], w);
                for l in 1..6 {
                    let (lo, hi) = (column[l - 1].min(column[l]), column[l - 1].max(column[l]));
                    assert!(
                        (lo..=hi).contains(&surface[l]),
                        "Ω = {w}: {surface:?} for {column:?}"
                    );
                }
            }
        }
        // Upwind of the spike's peak (an extremum): first order
        let surface = surfaces(tvd, &[0.0, 0.0, 1.0, 0.0, 0.0, 0.0], &[1.0; 6], 1.0);
        assert_eq!(surface[3], 1.0);
    }

    /// The limited Akima surface values: Akima's where they lie within the
    /// TVD bounds (a smooth monotone profile, a linear one on stretched
    /// levels), never outside the two neighbouring layers' values, and the
    /// upwind layer's value next to an extremum. At the foot of a front
    /// Akima's value is clipped to the upwind gradient.
    #[test]
    fn vertical_limited_akima_values_are_akimas_within_the_tvd_bounds() {
        let (akima, limited) = (VerticalAdvection::Akima, VerticalAdvection::LimitedAkima);
        for w in [1.0, -1.0] {
            let column = [1.0, 2.0, 4.0, 7.0, 11.0];
            assert_eq!(
                surfaces(limited, &column, &[1.0; 5], w),
                surfaces(akima, &column, &[1.0; 5], w),
                "Ω = {w}"
            );
            let (column, d_sigma, faces) = stretched_linear();
            let surface = surfaces(limited, &column, &d_sigma, w);
            for l in 1..5 {
                let want = 3.0 + 2.0 * faces[l];
                assert!((surface[l] - want).abs() < 1e-13, "Ω = {w}: {surface:?}");
            }
        }

        // The foot of a front: harmonic-mean slopes 0, 0.18, 0 at layers
        // 1–3, so Akima's value at surface 3 is ½(0.1 + 1 + 0.18/3) = 0.58,
        // 0.48 above the upwind layer's 0.1 when the gradient behind it is
        // 0.1: clipped to 0.2
        let front = [0.0, 0.0, 0.1, 1.0, 1.0, 1.0];
        let unlimited = surfaces(akima, &front, &[1.0; 6], 1.0);
        assert!((unlimited[3] - 0.58).abs() < 1e-14, "{unlimited:?}");
        let clipped = surfaces(limited, &front, &[1.0; 6], 1.0);
        assert!((clipped[3] - 0.2).abs() < 1e-14, "{clipped:?}");
        for column in [front, [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]] {
            for w in [1.0, -1.0] {
                let surface = surfaces(limited, &column, &[1.0; 6], w);
                for l in 1..6 {
                    let (lo, hi) = (column[l - 1].min(column[l]), column[l - 1].max(column[l]));
                    assert!(
                        (lo..=hi).contains(&surface[l]),
                        "Ω = {w}: {surface:?} for {column:?}"
                    );
                }
            }
        }
        // Upwind of the spike's peak (an extremum): first order
        let surface = surfaces(limited, &[0.0, 0.0, 1.0, 0.0, 0.0, 0.0], &[1.0; 6], 1.0);
        assert_eq!(surface[3], 1.0);
    }

    /// Out of an end layer the surface value is bounded by the end layer's
    /// own gradient (`end_layer_limited`). A surface layer at a plateau over
    /// a front below it, the water sinking (a light gravity current's head):
    /// its water leaves at its own mean. A value between the two layers'
    /// means took cooler water out of the warmest layer, which was warmed
    /// past the column's range by the warm water flowing in along it (P2
    /// lock exchange on 125 m without viscosity: 6.0e-5 °C with limited
    /// Akima, 2.4e-2 °C with TVD). The same at the bed, rising; a linear
    /// profile (on stretched levels too) and a smooth curved one keep
    /// their values.
    #[test]
    fn vertical_values_out_of_an_end_layer_at_a_plateau_are_its_mean() {
        let plateau = [7.5, 8.0, 10.0, 12.4, 12.5];
        let bed_plateau: Vec<f64> = plateau.iter().rev().copied().collect();
        for scheme in [VerticalAdvection::LimitedAkima, VerticalAdvection::Tvd] {
            let sinking = surfaces(scheme, &plateau, &[1.0; 5], -1.0);
            assert_eq!(sinking[4], 12.5, "{scheme:?}: {sinking:?}");
            let rising = surfaces(scheme, &bed_plateau, &[1.0; 5], 1.0);
            assert_eq!(rising[1], 12.5, "{scheme:?}: {rising:?}");
            // Flattening less sharply (the difference next to the end layer
            // half the one beyond): kept, TVD's linear 13.0, Akima's 13.11
            let curved = surfaces(scheme, &[0.0, 4.0, 8.0, 12.0, 14.0], &[1.0; 5], -1.0);
            assert!((curved[4] - 13.0).abs() < 0.5, "{scheme:?}: {curved:?}");
            let (column, d_sigma, faces) = stretched_linear();
            for w in [1.0, -1.0] {
                let surface = surfaces(scheme, &column, &d_sigma, w);
                for l in [1, 4] {
                    let want = 3.0 + 2.0 * faces[l];
                    assert!((surface[l] - want).abs() < 1e-13, "{scheme:?}: {surface:?}");
                }
            }
        }
    }

    /// A front between two warm reservoirs. Even the first three means
    /// can be linear where the profile turns farther into the column.
    /// Check both directions of flow and both signs of the tracer jump.
    #[test]
    fn an_end_layer_shedding_into_a_returning_front_keeps_its_mean() {
        for scheme in [VerticalAdvection::LimitedAkima, VerticalAdvection::Tvd] {
            for sign in [1.0, -1.0] {
                let mut column = [12.5, 11.5, 10.5, 9.5, 11.0, 12.5].map(|t| sign * t);
                let rising = surfaces(scheme, &column, &[1.0; 6], 1.0);
                assert_eq!(rising[1], column[0], "{scheme:?}: {rising:?}");
                column.reverse();
                let sinking = surfaces(scheme, &column, &[1.0; 6], -1.0);
                assert_eq!(sinking[5], column[5], "{scheme:?}: {sinking:?}");
            }
        }
    }

    /// A thick end layer can have a larger increment than the entire jump
    /// across two thin ones. A thin one can face much wider gaps beyond it.
    #[test]
    fn a_stretched_end_layer_keeps_a_linear_outflow() {
        for scheme in [VerticalAdvection::LimitedAkima, VerticalAdvection::Tvd] {
            // C(z) = 2z, with faces at 0, 0.75, 0.875 and 1.
            let rising = surfaces(scheme, &[0.75, 1.625, 1.875], &[0.75, 0.125, 0.125], 1.0);
            assert!((rising[1] - 1.5).abs() < 1e-14, "{scheme:?}: {rising:?}");
            // Faces at 0, 1/16, 1/8, 1/2 and 1.
            let thin = surfaces(
                scheme,
                &[0.0625, 0.1875, 0.625, 1.5],
                &[0.0625, 0.0625, 0.375, 0.5],
                1.0,
            );
            assert!((thin[1] - 0.125).abs() < 1e-14, "{scheme:?}: {thin:?}");
        }
    }

    /// The one-sided surface values converge at second order on a smooth
    /// monotone profile. Use exact cell means of C(z) = z + z² on [0, 1].
    #[test]
    fn end_layer_outflow_converges_on_a_smooth_profile() {
        for scheme in [VerticalAdvection::LimitedAkima, VerticalAdvection::Tvd] {
            for w in [1.0, -1.0] {
                let error = |n: usize| {
                    let h = 1.0 / n as f64;
                    let column: Vec<_> = (0..n)
                        .map(|l| {
                            let z = (l as f64 + 0.5) * h;
                            z + z * z + h * h / 12.0
                        })
                        .collect();
                    let face = if w > 0.0 { 1 } else { n - 1 };
                    let z = face as f64 * h;
                    (surfaces(scheme, &column, &vec![h; n], w)[face] - (z + z * z)).abs()
                };
                let ratio = error(32) / error(64);
                assert!(ratio > 3.8, "{scheme:?}, Ω = {w}: error ratio {ratio}");
            }
        }
    }

    /// The opposite end comes back to the starting value or passes it.
    /// Take exact means of sin(kz) with z measured from the outflow end.
    /// A distant reversal used to halve the error with each refinement.
    #[test]
    fn end_layer_outflow_converges_through_a_distant_reversal() {
        for scheme in [VerticalAdvection::LimitedAkima, VerticalAdvection::Tvd] {
            for w in [1.0, -1.0] {
                for k in [PI, 1.2 * PI] {
                    let error = |n: usize| {
                        let h = 1.0 / n as f64;
                        let x = k * h;
                        let mut column: Vec<_> = (0..n)
                            .map(|l| ((l as f64 * x).cos() - ((l + 1) as f64 * x).cos()) / x)
                            .collect();
                        let face = if w > 0.0 {
                            1
                        } else {
                            column.reverse();
                            n - 1
                        };
                        (surfaces(scheme, &column, &vec![h; n], w)[face] - x.sin()).abs()
                    };
                    let ratio = error(32) / error(64);
                    assert!(
                        ratio > 3.8,
                        "{scheme:?}, Ω = {w}, k = {k}: error ratio {ratio}"
                    );
                }
            }
        }
    }

    /// `column` advected up a column of `d_sigma` layers by `Ω = w` for
    /// `steps` SSP-RK3 steps at the Courant number `courant` (on the thinnest
    /// layer), `scheme` at the interior surfaces, the same water flowing in
    /// at the bed and out at the surface.
    fn advect_column(
        scheme: VerticalAdvection,
        mut column: Vec<f64>,
        d_sigma: &[f64],
        courant: f64,
        steps: usize,
    ) -> Vec<f64> {
        let nl = column.len();
        let w = 1.0;
        let dt = courant * d_sigma.iter().copied().fold(f64::MAX, f64::min) / w;
        let omega = vec![w; nl + 1];
        let (mut slope, mut surface) = (vec![0.0; nl], vec![0.0; nl + 1]);
        let mut rate = |c: &[f64]| -> Vec<f64> {
            let none = EndLayerShed::NONE;
            scheme.surface_values(
                c,
                &omega,
                ColumnCells {
                    d_sigma,
                    inverse_pairs: &inverse_pair_sums_of(d_sigma),
                },
                none,
                &mut slope,
                &mut surface,
            );
            (surface[0], surface[nl]) = (c[0], c[nl - 1]);
            (0..nl)
                .map(|l| -w * (surface[l + 1] - surface[l]) / d_sigma[l])
                .collect()
        };
        for _ in 0..steps {
            let q0 = column.clone();
            let k: Vec<f64> = rate(&column);
            let q1: Vec<f64> = q0.iter().zip(&k).map(|(q, k)| q + dt * k).collect();
            let k: Vec<f64> = rate(&q1);
            let q2: Vec<f64> = (0..nl)
                .map(|l| 0.75 * q0[l] + 0.25 * (q1[l] + dt * k[l]))
                .collect();
            let k: Vec<f64> = rate(&q2);
            column = (0..nl)
                .map(|l| q0[l] / 3.0 + 2.0 / 3.0 * (q2[l] + dt * k[l]))
                .collect();
        }
        column
    }

    /// A front advected 16 layers up a column: TVD and limited Akima stay
    /// within [0, 1] and spread it over 6 layers, upwind over 18; Akima
    /// overshoots by 16 % (and spreads it over 19). A halocline-like tanh
    /// profile: the error is 800× smaller than upwind's with Akima and with
    /// limited Akima (whose limiter does not act on it: the same error to
    /// the last digit), 60× with TVD (whose limiter acts in the profile's
    /// tails), and 450× and 40× on stretched layers.
    #[test]
    fn vertical_schemes_on_a_front_and_a_smooth_profile() {
        use VerticalAdvection::{Akima, LimitedAkima, Tvd, Upwind};
        let nl = 100;
        let uniform = vec![1.0 / nl as f64; nl];
        let front: Vec<f64> = (0..nl).map(|l| if l < 30 { 1.0 } else { 0.0 }).collect();
        // 40 layers at 0.4 per step: the front moves 16 layers
        let run = |scheme| advect_column(scheme, front.clone(), &uniform, 0.4, 40);
        let (upwind, akima, tvd) = (run(Upwind), run(Akima), run(Tvd));
        let limited = run(LimitedAkima);
        let range = |c: &[f64]| {
            c.iter()
                .fold((f64::MAX, f64::MIN), |(lo, hi), &x| (lo.min(x), hi.max(x)))
        };
        let smeared = |c: &[f64]| c.iter().filter(|&&x| x > 0.01 && x < 0.99).count();
        for (name, c) in [("TVD", &tvd), ("limited Akima", &limited)] {
            let (lo, hi) = range(c);
            assert!(
                lo >= -1e-12 && hi <= 1.0 + 1e-12,
                "{name} left [0, 1]: [{lo}, {hi}]"
            );
            assert!(
                smeared(c) * 2 < smeared(&upwind),
                "{name}: front over {} layers, upwind {}",
                smeared(c),
                smeared(&upwind)
            );
        }
        let (lo, hi) = range(&upwind);
        assert!(
            lo >= -1e-12 && hi <= 1.0 + 1e-12,
            "upwind left [0, 1]: [{lo}, {hi}]"
        );
        let (lo, hi) = range(&akima);
        assert!(
            hi > 1.1,
            "test regime: Akima should overshoot: [{lo}, {hi}]"
        );

        // A smooth profile on uniform and stretched layers (2.5 % thicker
        // from each layer to the next), advected 16 thin layers
        let stretched: Vec<f64> = {
            let raw: Vec<f64> = (0..nl).map(|l| 1.05_f64.powf(l as f64 / 2.0)).collect();
            let total: f64 = raw.iter().sum();
            raw.iter().map(|r| r / total).collect()
        };
        for d_sigma in [&uniform, &stretched] {
            let mut faces = vec![0.0];
            for ds in d_sigma {
                faces.push(faces.last().unwrap() + ds);
            }
            // Layer means of a halocline-like ½(1 + tanh((σ − 0.4)/0.08)), and
            // of it shifted by the travel w·t
            let mean = |shift: f64| -> Vec<f64> {
                let primitive = |x: f64| {
                    let y = (x - shift - 0.4) / 0.08;
                    0.5 * (x + 0.08 * y.cosh().ln())
                };
                (0..nl)
                    .map(|l| (primitive(faces[l + 1]) - primitive(faces[l])) / d_sigma[l])
                    .collect()
            };
            let steps = 40;
            let thinnest = d_sigma.iter().copied().fold(f64::MAX, f64::min);
            let travel = 0.4 * thinnest * steps as f64;
            let exact = mean(travel);
            let error = |scheme| {
                let c = advect_column(scheme, mean(0.0), d_sigma, 0.4, steps);
                // Away from the inflow at the bed and the outflow at the
                // surface (both first order here)
                max_abs((nl / 4..nl - 4).map(|l| c[l] - exact[l]))
            };
            let (upwind, akima, tvd) = (error(Upwind), error(Akima), error(Tvd));
            let limited = error(LimitedAkima);
            assert!(
                akima * 200.0 < upwind && tvd * 20.0 < upwind && limited < 1.01 * akima,
                "smooth profile: upwind {upwind:.3e}, Akima {akima:.3e}, TVD {tvd:.3e}, limited Akima {limited:.3e}"
            );
        }
    }

    impl Case {
        /// Momentum inventory tendencies `(∂(H_z u)/∂t, ∂(H_z v)/∂t)` of the
        /// advection of `(u, v)` in `form`.
        fn momentum_rhs(
            &self,
            transport: &LayerTransport,
            u: &[f64],
            v: &[f64],
            form: MomentumAdvectionForm,
        ) -> (Vec<f64>, Vec<f64>) {
            let mut rhs_u = vec![0.0; u.len()];
            let mut rhs_v = vec![0.0; v.len()];
            apply_momentum_transport_3d(
                &mut rhs_u,
                &mut rhs_v,
                u,
                v,
                transport,
                &self.mesh,
                &self.ops,
                &self.geom,
                &self.boundaries,
                None,
                form,
                VerticalAdvection::Centred,
                self.mesh.n_elements.into(),
            );
            (rhs_u, rhs_v)
        }
    }

    /// Momentum constancy: a velocity uniform in space changes its inventory
    /// exactly as the layer thickness changes, `∂(H_z u)/∂t = u Δσ_l ∂η/∂t`,
    /// so it stays uniform, through walls, open faces and periodic ones, in
    /// either form. (The
    /// old velocity-form advection, `∇·(u u)` with its own Rusanov flux and
    /// `Ω` only in the vertical term, was not built on the layer transports.)
    #[test]
    fn uniform_velocity_follows_the_layer_thickness() {
        let (u0, v0) = (0.7, -0.3);
        for case in [Case::closed(), Case::open(), Case::periodic()] {
            let transport = case.transport();
            let n = case.state.u.len();
            for form in [
                MomentumAdvectionForm::Split,
                MomentumAdvectionForm::Conservative,
            ] {
                let (rhs_u, rhs_v) =
                    case.momentum_rhs(&transport, &vec![u0; n], &vec![v0; n], form);
                let (nn, nl) = (case.ops.n_nodes, case.sigma.n_levels());
                let scale = max_abs(case.eta_rate.iter().copied());
                for idx in 0..case.mesh.n_elements * nn {
                    for l in 0..nl {
                        let thickness_rate = case.sigma.d_sigma()[l] * case.eta_rate[idx];
                        for (c, rhs) in [(u0, &rhs_u), (v0, &rhs_v)] {
                            let got = rhs[idx * nl + l];
                            assert!(
                                (got - c * thickness_rate).abs() < 1e-12 * scale,
                                "{form:?}, node {idx}, layer {l}: {got:.6e} vs u·Δσ·∂η/∂t = {:.6e}",
                                c * thickness_rate
                            );
                        }
                    }
                }
            }
        }
    }

    /// Conservation: the momentum advection moves momentum between layers and
    /// elements but, summed over the layers, creates none in a closed basin
    /// (walls carry no volume, so no momentum) or on a periodic mesh, in
    /// either form.
    #[test]
    fn momentum_advection_conserves_the_column_momentum() {
        for case in [Case::closed(), Case::periodic()] {
            let transport = case.transport();
            for form in [
                MomentumAdvectionForm::Split,
                MomentumAdvectionForm::Conservative,
            ] {
                let (rhs_u, rhs_v) =
                    case.momentum_rhs(&transport, &case.state.u, &case.state.v, form);
                let hu_scale = max_abs(transport.hu.iter().copied());
                let u_scale = max_abs(case.state.u.iter().chain(&case.state.v).copied());
                let scale = case.integral(&vec![hu_scale * u_scale / 1000.0; rhs_u.len()]);
                assert!(
                    max_abs(rhs_u.iter().copied()) > 1e-3 * hu_scale * u_scale / 1000.0,
                    "test regime: no advection"
                );
                for rhs in [rhs_u, rhs_v] {
                    let tendency = case.integral(&rhs);
                    assert!(
                        tendency.abs() < 1e-12 * scale,
                        "{form:?}: momentum tendency {tendency:.3e} (advective scale {scale:.3e})"
                    );
                }
            }
        }
    }

    /// TODO P4.5 gate: the split form keeps the kinetic energy. In a closed
    /// basin or on a periodic mesh, with a sheared, non-uniform flow and
    /// barotropically corrected layer transports, the momentum advection in
    /// split form with centred `Ω` fluxes changes the kinetic energy
    /// `½ ∫ Σ_l H_z,l |u_l|²` only by the upwind faces' dissipation,
    ///
    /// ```text
    ///     ∫ Σ_l [u·A_u + v·A_v − ½|u|² ∂H_z,l/∂t] = −½ ∮ Σ_l |F_l| |u_l − u_l′|²
    /// ```
    ///
    /// (GLL summation by parts: the split volume term and the continuity's
    /// strong form leave `F(φ − φ′)[½(φ + φ′) − φ↑]` at every face, the
    /// centred σ-surface values nothing). The conservative form's volume
    /// term leaves an aliasing remainder of either sign: the energy source
    /// that fed the P2 lock exchange's grid-scale instability.
    #[test]
    fn split_momentum_advection_only_dissipates_kinetic_energy() {
        for case in [Case::closed(), Case::periodic()] {
            let transport = case.transport();
            let (nn, nfn, nl) = (
                case.ops.n_nodes,
                case.ops.n_face_nodes,
                case.sigma.n_levels(),
            );
            // Rough at the node scale, discontinuous across the faces
            let offset = |idx: usize| 0.05 * (1.37 * idx as f64).sin();
            let u: Vec<f64> = (case.state.u.iter().enumerate())
                .map(|(idx, &u)| u + offset(idx))
                .collect();
            let v: Vec<f64> = (case.state.v.iter().enumerate())
                .map(|(idx, &v)| v - 0.5 * offset(idx))
                .collect();
            let (u, v) = (&u[..], &v[..]);
            // ½ ∮ Σ_l |F_l| |Δu|², each face once (from both sides, halved)
            let mut dissipation = 0.0;
            for k in 0..case.mesh.n_elements {
                for f in 0..4 {
                    let el = ElementIndex::new(k);
                    let FaceExterior::Element(nb) = case.boundaries.exterior(&case.mesh, el, f)
                    else {
                        continue;
                    };
                    for (fi, &node) in case.ops.face_nodes[f].iter().enumerate() {
                        let slot = (k * 4 + f) * nfn + fi;
                        let weight = case.ops.weights_1d[fi] * case.geom.surface_jacobian(k, f, fi);
                        let nb_node = case.ops.face_nodes[nb.face][nfn - 1 - fi];
                        let (a, b) = ((k * nn + node) * nl, (nb.element * nn + nb_node) * nl);
                        for l in 0..nl {
                            let jump =
                                (u[a + l] - u[b + l]).powi(2) + (v[a + l] - v[b + l]).powi(2);
                            dissipation +=
                                0.25 * weight * transport.face[slot * nl + l].abs() * jump;
                        }
                    }
                }
            }
            let energy_rate = |form| {
                let (rhs_u, rhs_v) = case.momentum_rhs(&transport, u, v, form);
                let mut rate = vec![0.0; u.len()];
                for (idx, r) in rate.iter_mut().enumerate() {
                    let thickness_rate = case.sigma.d_sigma()[idx % nl] * case.eta_rate[idx / nl];
                    *r = u[idx] * rhs_u[idx] + v[idx] * rhs_v[idx]
                        - 0.5 * (u[idx].powi(2) + v[idx].powi(2)) * thickness_rate;
                }
                case.integral(&rate)
            };
            let split = energy_rate(MomentumAdvectionForm::Split);
            let conservative = energy_rate(MomentumAdvectionForm::Conservative);
            // Measured: split to 1e-15, conservative 5.5e-3 (closed) and
            // 7.6e-4 (periodic) of the dissipation short, energy the
            // aliasing made
            assert!(dissipation > 0.0, "test regime: no face jumps");
            assert!(
                (split + dissipation).abs() < 1e-10 * dissipation,
                "split form: kinetic energy rate {split:.6e} against the faces' −{dissipation:.6e}"
            );
            assert!(
                (conservative + dissipation).abs() > 1e-4 * dissipation,
                "test regime: the conservative form ({conservative:.6e}) has no aliasing"
            );
        }
    }

    /// Open faces: the column momentum changes by exactly what the layer
    /// fluxes carry out, `−∮ Σ_l F_l u_l`, with the interior's velocity both
    /// ways (zero gradient).
    #[test]
    fn open_boundaries_change_the_momentum_by_the_boundary_flux() {
        let case = Case::open();
        let transport = case.transport();
        let (nn, nfn, nl) = (
            case.ops.n_nodes,
            case.ops.n_face_nodes,
            case.sigma.n_levels(),
        );
        let (rhs_u, rhs_v) = case.momentum_rhs(
            &transport,
            &case.state.u,
            &case.state.v,
            MomentumAdvectionForm::default(),
        );
        for (rhs, field) in [(&rhs_u, &case.state.u), (&rhs_v, &case.state.v)] {
            let tendency = case.integral(rhs);
            let (mut outflow, mut scale) = (0.0, 0.0);
            for k in 0..case.mesh.n_elements {
                for f in 0..4 {
                    let exterior = case
                        .boundaries
                        .exterior(&case.mesh, ElementIndex::new(k), f);
                    if !matches!(exterior, FaceExterior::Open(_)) {
                        continue;
                    }
                    for (fi, &node) in case.ops.face_nodes[f].iter().enumerate() {
                        let slot = (k * 4 + f) * nfn + fi;
                        let weight = case.ops.weights_1d[fi] * case.geom.surface_jacobian(k, f, fi);
                        for l in 0..nl {
                            let carried = weight
                                * transport.face[slot * nl + l]
                                * field[(k * nn + node) * nl + l];
                            outflow += carried;
                            scale += carried.abs();
                        }
                    }
                }
            }
            assert!(
                (tendency + outflow).abs() < 1e-12 * scale,
                "momentum tendency {tendency:.6e} vs boundary outflow {outflow:.6e}"
            );
        }
    }

    /// Vertically the velocity is centred at the σ-surfaces, in inventory
    /// form: `−(Ω_{l+1/2} u_{l+1/2} − Ω_{l−1/2} u_{l−1/2})`, not divided by
    /// `H_z`. Linear `Ω(σ)` and `u(σ)` make the centred values exact.
    #[test]
    fn vertical_momentum_flux_is_centred() {
        let mesh = Mesh2D::uniform_periodic(0.0, 1.0, 0.0, 1.0, 1, 1);
        let ops = DGOperators2D::new(1);
        let geom = GeometricFactors2D::compute(&mesh, &ops);
        let sigma = SigmaGrid::uniform(4);
        let nl = sigma.n_levels();
        let omega = |s: f64| 0.03 * (s + 1.0) * s;
        let u = |s: f64| 0.4 - 0.5 * s;
        let mut transport = LayerTransport::new(1, &ops, nl);
        for column in transport.omega.chunks_exact_mut(nl + 1) {
            for (w, &s) in column.iter_mut().zip(sigma.sigma_w()) {
                *w = omega(s);
            }
        }
        let column: Vec<f64> = sigma.sigma_rho().iter().map(|&s| u(s)).collect();
        let field: Vec<f64> = (0..ops.n_nodes).flat_map(|_| column.clone()).collect();
        let (mut rhs_u, mut rhs_v) = (vec![0.0; field.len()], vec![0.0; field.len()]);
        apply_momentum_transport_3d(
            &mut rhs_u,
            &mut rhs_v,
            &field,
            &field,
            &transport,
            &mesh,
            &ops,
            &geom,
            &Boundaries3D::default(),
            None,
            MomentumAdvectionForm::default(),
            VerticalAdvection::Centred,
            mesh.n_elements.into(),
        );
        let sw = sigma.sigma_w();
        // Ω vanishes at the bed and the surface
        let flux = |f: usize| omega(sw[f]) * u(sw[f]);
        for rhs in [&rhs_u, &rhs_v] {
            for (i, column) in rhs.chunks_exact(nl).enumerate() {
                for (l, got) in column.iter().enumerate() {
                    let expected = -(flux(l + 1) - flux(l));
                    assert!(
                        (got - expected).abs() < 1e-15,
                        "node {i}, layer {l}: {got} vs {expected}"
                    );
                }
            }
        }
    }

    /// `None`: the state's own layer transports, `H_z u` uncorrected, with `Ω`
    /// closed at the surface by the free-surface rate they imply.
    #[test]
    fn own_layer_transports_close_omega() {
        let case = Case::closed();
        let mut transport =
            LayerTransport::new(case.mesh.n_elements, &case.ops, case.sigma.n_levels());
        transport.compute(
            &case.state,
            None,
            &case.mesh,
            &case.ops,
            &case.geom,
            &case.sigma,
            &case.bathymetry,
            &case.boundaries,
            &Exterior3D::default(),
            0.0,
            case.mesh.n_elements.into(),
        );
        let (nn, nl) = (case.ops.n_nodes, case.sigma.n_levels());
        for idx in 0..case.mesh.n_elements * nn {
            let depth = case.state.eta.data[idx] - case.bathymetry.data[idx];
            for l in 0..nl {
                let expected = depth * case.sigma.d_sigma()[l] * case.state.u[idx * nl + l];
                assert!((transport.hu[idx * nl + l] - expected).abs() < 1e-14 * expected.abs());
            }
        }
        let scale = max_abs(transport.omega.iter().copied());
        assert!(scale > 1e-4, "test flow should drive a non-trivial Ω");
        assert!(
            transport.surface_residual < 1e-12 * scale,
            "surface residual {:.2e}",
            transport.surface_residual
        );
    }

    /// Ω of the own transports is stored at the w-points and satisfies layer
    /// continuity (the regression of the old `compute_vertical_velocity`,
    /// whose layer-centre storage mixed neighbouring layers). A zero-mean
    /// shear `u_l = U_l sin(2πx)` over a flat bed has no column divergence,
    /// so Ω closes at the surface by itself and each layer's increment
    /// `Ω_{l+1/2} − Ω_{l−1/2} = −Δσ_l ∇·(D u_l)` scales with `U_l`.
    #[test]
    fn own_omega_of_a_zero_mean_shear_has_layer_continuity() {
        let mesh = Mesh2D::uniform_periodic(0.0, 1.0, 0.0, 1.0, 4, 1);
        let ops = DGOperators2D::new(3);
        let geom = GeometricFactors2D::compute(&mesh, &ops);
        let sigma = SigmaGrid::uniform(4);
        let (nn, nl) = (ops.n_nodes, sigma.n_levels());
        let bathymetry = Bathymetry2D::constant(mesh.n_elements, nn, -10.0);
        let shear: Vec<f64> = sigma.sigma_rho().iter().map(|&s| s + 0.5).collect();
        let mut state = Solution3D::new(mesh.n_elements, nn, nl);
        for k in 0..mesh.n_elements {
            let el = ElementIndex::new(k);
            for i in 0..nn {
                let [x, _] = mesh.reference_to_physical(el, ops.nodes_r[i], ops.nodes_s[i]);
                for (u, &shear_l) in state.u_column_mut(el, i).iter_mut().zip(&shear) {
                    *u = shear_l * (2.0 * PI * x).sin();
                }
            }
        }
        let mut transport = LayerTransport::new(mesh.n_elements, &ops, nl);
        transport.compute(
            &state,
            None,
            &mesh,
            &ops,
            &geom,
            &sigma,
            &bathymetry,
            &Boundaries3D::default(),
            &Exterior3D::default(),
            0.0,
            mesh.n_elements.into(),
        );
        let scale = max_abs(transport.omega.iter().copied());
        assert!(scale > 1e-3, "test flow should drive a non-trivial Ω");
        let tol = 1e-12 * scale;
        let d_sigma = sigma.d_sigma();
        for col in transport.omega.chunks_exact(nl + 1) {
            assert!(col[0].abs() < tol && col[nl].abs() < tol, "{col:?}");
            let rate = (col[1] - col[0]) / (shear[0] * d_sigma[0]);
            for l in 0..nl {
                let increment = col[l + 1] - col[l];
                let expected = rate * shear[l] * d_sigma[l];
                assert!(
                    (increment - expected).abs() < tol,
                    "layer {l}: Ω increment {increment}, continuity requires {expected}"
                );
            }
        }
    }

    /// A nesting parent at every node of the open case: a sheared velocity
    /// unlike the interior's, and `temp`, as `[u, v, temp]` per node and
    /// layer (slot = node).
    struct Parent {
        tags: Vec<BoundaryTag>,
        slot_of_node: Vec<u32>,
        fields: [Vec<f64>; 3],
        n_levels: usize,
    }

    impl Parent {
        fn new(case: &Case, temp: impl Fn(f64) -> f64) -> Self {
            let nl = case.sigma.n_levels();
            let n = case.state.u.len() / nl;
            let mut fields: [Vec<f64>; 3] = std::array::from_fn(|_| Vec::with_capacity(n * nl));
            for _ in 0..n {
                for &s in case.sigma.sigma_rho() {
                    fields[0].push(0.3 - 0.4 * s);
                    fields[1].push(0.2 * s);
                    fields[2].push(temp(s));
                }
            }
            Self {
                tags: vec![BoundaryTag::Open],
                slot_of_node: (0..n as u32).collect(),
                fields,
                n_levels: nl,
            }
        }

        fn field(&self, i: usize) -> ExteriorField<'_> {
            ExteriorField {
                tags: &self.tags,
                slot_of_node: &self.slot_of_node,
                n_levels: self.n_levels,
                values: &self.fields[i],
            }
        }

        fn exterior(&self) -> Exterior3D<'_> {
            Exterior3D {
                velocity: Some([self.field(0), self.field(1)]),
                temp: Some(self.field(2)),
                salt: None,
            }
        }
    }

    /// With a nesting parent, an open face's layer fluxes are the central
    /// average of the interior's and the parent's `H_z u`, corrected to the
    /// 2D flux, which they still add up to.
    #[test]
    fn open_faces_average_the_parent_profile() {
        let case = Case::open();
        let parent = Parent::new(&case, |s| 5.0 + s);
        let transport = case.transport_with(&parent.exterior());
        let (nn, nfn, nl) = (
            case.ops.n_nodes,
            case.ops.n_face_nodes,
            case.sigma.n_levels(),
        );
        let d_sigma = case.sigma.d_sigma();
        let scale = max_abs(transport.face.iter().copied());
        let mut open_faces = 0;
        for k in 0..case.mesh.n_elements {
            for f in 0..4 {
                let el = ElementIndex::new(k);
                if case.boundaries.exterior(&case.mesh, el, f)
                    != FaceExterior::Open(BoundaryTag::Open)
                {
                    continue;
                }
                open_faces += 1;
                for (fi, &node) in case.ops.face_nodes[f].iter().enumerate() {
                    let (nx, ny) = case.geom.normal(k, f, fi);
                    let flat = k * nn + node;
                    let depth = case.state.eta.data[flat] - case.bathymetry.data[flat];
                    let central: Vec<f64> = (0..nl)
                        .map(|l| {
                            let (i, p) = (flat * nl + l, flat * nl + l);
                            let q_in = nx * transport.hu[i] + ny * transport.hv[i];
                            let q_ex = depth
                                * d_sigma[l]
                                * (nx * parent.fields[0][p] + ny * parent.fields[1][p]);
                            0.5 * (q_in + q_ex)
                        })
                        .collect();
                    let slot = (k * 4 + f) * nfn + fi;
                    let correction = case.du_face[slot] - central.iter().sum::<f64>();
                    let fluxes = &transport.face[slot * nl..(slot + 1) * nl];
                    for l in 0..nl {
                        let expected = central[l] + d_sigma[l] * correction;
                        assert!((fluxes[l] - expected).abs() < 1e-14 * scale);
                    }
                    let sum: f64 = fluxes.iter().sum();
                    assert!((sum - case.du_face[slot]).abs() < 1e-14 * scale);
                }
            }
        }
        assert!(open_faces > 0);
    }

    /// Water flowing in through a nested open face brings the parent's
    /// tracer and velocity (and the tracer boundary condition is not
    /// consulted): the inventories change by exactly `−∮ Σ_l F_l φ↑`, with
    /// `φ↑` the parent's on inflow and the interior's on outflow.
    #[test]
    fn nested_inflow_brings_the_parent_values() {
        let case = Case::open();
        let parent = Parent::new(&case, |s| 5.0 + s);
        let exterior = parent.exterior();
        let transport = case.transport_with(&exterior);
        let (nn, nfn, nl) = (
            case.ops.n_nodes,
            case.ops.n_face_nodes,
            case.sigma.n_levels(),
        );
        // Tracer: a boundary condition that would give nonsense
        let mut rhs_t = vec![0.0; case.state.temp.len()];
        apply_tracer_transport_3d(
            [AdvectedTracer {
                rhs: &mut rhs_t,
                tracer: &case.state.temp,
                bc: &FixedTracerBC3D::new(-1e6),
                exterior: exterior.temp,
                reference: None,
                range: UNBOUNDED,
            }],
            &transport,
            &case.mesh,
            &case.ops,
            &case.geom,
            &case.boundaries,
            VerticalAdvection::default(),
            case.mesh.n_elements.into(),
        );
        let (mut rhs_u, mut rhs_v) = (vec![0.0; rhs_t.len()], vec![0.0; rhs_t.len()]);
        apply_momentum_transport_3d(
            &mut rhs_u,
            &mut rhs_v,
            &case.state.u,
            &case.state.v,
            &transport,
            &case.mesh,
            &case.ops,
            &case.geom,
            &case.boundaries,
            exterior.velocity,
            MomentumAdvectionForm::default(),
            VerticalAdvection::Centred,
            case.mesh.n_elements.into(),
        );
        let fields = [
            (&rhs_t, &case.state.temp, 2),
            (&rhs_u, &case.state.u, 0),
            (&rhs_v, &case.state.v, 1),
        ];
        for (rhs, field, p) in fields {
            let tendency = case.integral(rhs);
            let (mut outflow, mut scale, mut inflows) = (0.0, 0.0, 0);
            for k in 0..case.mesh.n_elements {
                for f in 0..4 {
                    let el = ElementIndex::new(k);
                    if !matches!(
                        case.boundaries.exterior(&case.mesh, el, f),
                        FaceExterior::Open(_)
                    ) {
                        continue;
                    }
                    for (fi, &node) in case.ops.face_nodes[f].iter().enumerate() {
                        let slot = (k * 4 + f) * nfn + fi;
                        let weight = case.ops.weights_1d[fi] * case.geom.surface_jacobian(k, f, fi);
                        for l in 0..nl {
                            let flux = transport.face[slot * nl + l];
                            let idx = (k * nn + node) * nl + l;
                            let value = if flux >= 0.0 {
                                field[idx]
                            } else {
                                inflows += 1;
                                parent.fields[p][idx]
                            };
                            outflow += weight * flux * value;
                            scale += (weight * flux * value).abs();
                        }
                    }
                }
            }
            assert!(inflows > 0, "test regime: no inflow");
            assert!(
                (tendency + outflow).abs() < 1e-12 * scale,
                "tendency {tendency:.6e} vs boundary outflow {outflow:.6e}"
            );
        }
    }

    /// Constancy with a nesting parent: a uniform tracer, and a parent of the
    /// same tracer, stays uniform however the parent shears the boundary
    /// fluxes (the layers still carry exactly the water the free surface
    /// moved).
    #[test]
    fn uniform_tracer_stays_uniform_with_a_parent() {
        let case = Case::open();
        let c = 34.7;
        let parent = Parent::new(&case, |_| c);
        let exterior = parent.exterior();
        let transport = case.transport_with(&exterior);
        let nl = case.sigma.n_levels();
        let tracer = vec![c; case.state.temp.len()];
        let mut rhs = vec![0.0; tracer.len()];
        apply_tracer_transport_3d(
            [AdvectedTracer {
                rhs: &mut rhs,
                tracer: &tracer,
                bc: &ExtrapolationTracerBC3D,
                exterior: exterior.temp,
                reference: None,
                range: UNBOUNDED,
            }],
            &transport,
            &case.mesh,
            &case.ops,
            &case.geom,
            &case.boundaries,
            VerticalAdvection::default(),
            case.mesh.n_elements.into(),
        );
        let scale = c * max_abs(case.eta_rate.iter().copied());
        for (idx, column) in rhs.chunks_exact(nl).enumerate() {
            for (l, got) in column.iter().enumerate() {
                let expected = c * case.sigma.d_sigma()[l] * case.eta_rate[idx];
                assert!(
                    (got - expected).abs() < 1e-12 * scale,
                    "{got} vs {expected}"
                );
            }
        }
    }

    /// The one-pass conversions give the bits of their two passes, on all
    /// elements and on a list: the last values written per element before
    /// the conversion ([`from_inventory_after`]), a copy then the product
    /// ([`inventory_of`]); and [`dry_inventories`] sets the dry nodes of the
    /// listed elements only.
    #[test]
    fn one_pass_conversions_equal_their_two_passes() {
        let case = Case::closed();
        let (nn, nl) = (case.ops.n_nodes, case.sigma.n_levels());
        let n_el = case.mesh.n_elements;
        let d_sigma = case.sigma.d_sigma();
        // As in `inventory_conversion_is_each_nodes_own`: dry nodes, a dry
        // element
        let mut eta = case.state.eta.data.clone();
        eta[0] = case.bathymetry.data[0];
        eta[nn..2 * nn].copy_from_slice(&case.bathymetry.data[nn..2 * nn]);
        eta[3 * nn] = case.bathymetry.data[3 * nn];
        let concentration = case.state.temp.clone();
        let len = concentration.len();
        let block = |k: usize| k * nn * nl..(k + 1) * nn * nl;
        let mut inventory = concentration.clone();
        to_inventory(&mut inventory, &eta, d_sigma, &case.bathymetry, n_el.into());
        let last: Vec<f64> = (0..len).map(|i| 0.5 + 1e-3 * i as f64).collect();
        let listed = [0u32, 1, 3];
        for elements in [Blocks::All(n_el), Blocks::list(n_el, &listed)] {
            let mut two = vec![7.0; len];
            for k in elements.iter() {
                two[block(k)].copy_from_slice(&concentration[block(k)]);
            }
            to_inventory(&mut two, &eta, d_sigma, &case.bathymetry, elements);
            let mut one = vec![7.0; len];
            inventory_of(
                &mut one,
                &concentration,
                &eta,
                d_sigma,
                &case.bathymetry,
                None,
                elements,
            );
            assert_eq!(one, two);

            let mut two = vec![-1.0; len];
            for k in elements.iter() {
                two[block(k)].copy_from_slice(&last[block(k)]);
            }
            from_inventory(
                &inventory,
                &eta,
                d_sigma,
                &case.bathymetry,
                &case.geom,
                None,
                &mut two,
                elements,
                false,
            );
            let mut one = vec![-1.0; len];
            from_inventory_after(
                &inventory,
                &eta,
                d_sigma,
                &case.bathymetry,
                &case.geom,
                None,
                &mut one,
                elements,
                false,
                |k, out_k| out_k.copy_from_slice(&last[block(k)]),
            );
            assert_eq!(one, two);

            let mut q = inventory.clone();
            dry_inventories(
                &mut q,
                &last,
                &eta,
                d_sigma,
                &case.bathymetry,
                None,
                elements,
            );
            let mut dry_nodes = 0;
            for idx in 0..n_el * nn {
                let depth = eta[idx] - case.bathymetry.data[idx];
                let dry = depth < DRY_DEPTH && elements.iter().any(|k| k == idx / nn);
                dry_nodes += usize::from(dry);
                for (l, &ds) in d_sigma.iter().enumerate() {
                    let expected = if dry {
                        last[idx * nl + l] * layer_volume_of(depth, ds)
                    } else {
                        inventory[idx * nl + l]
                    };
                    assert_eq!(q[idx * nl + l], expected, "node {idx} level {l}");
                }
            }
            assert!(dry_nodes > nn, "{dry_nodes} dry nodes");
        }
    }

    /// Inventory ↔ concentration: every node its own inventory over its
    /// volume, so a stratified element converts back to itself (no value
    /// is flattened along a σ-level, which over a steep shoreline drove
    /// 0.1–1 m/s at rest, Frøya 2026-10-03); a dry node, or a dry element,
    /// keeps its last concentration (a dry shore node of a marked element
    /// once took every step's shift of its level's mean and drifted to
    /// 33 °C, Frøya 2026-10-16).
    #[test]
    fn inventory_conversion_is_each_nodes_own() {
        let case = Case::closed();
        let (nn, nl) = (case.ops.n_nodes, case.sigma.n_levels());
        let n_el = case.mesh.n_elements;
        // Element 0 dry at one node, element 1 dry everywhere, element 3
        // dry at one node
        let mut eta = case.state.eta.data.clone();
        eta[0] = case.bathymetry.data[0];
        eta[nn..2 * nn].copy_from_slice(&case.bathymetry.data[nn..2 * nn]);
        eta[3 * nn] = case.bathymetry.data[3 * nn];
        let concentration = case.state.temp.clone();
        let mut inventory = concentration.clone();
        to_inventory(
            &mut inventory,
            &eta,
            case.sigma.d_sigma(),
            &case.bathymetry,
            case.bathymetry.n_elements.into(),
        );
        let last = vec![-1.0; concentration.len()];
        let mut out = last.clone();
        from_inventory(
            &inventory,
            &eta,
            case.sigma.d_sigma(),
            &case.bathymetry,
            &case.geom,
            None,
            &mut out,
            case.bathymetry.n_elements.into(),
            true,
        );
        let (mut dry_nodes, mut spread) = (0, (f64::MAX, f64::MIN));
        for k in 0..n_el {
            for i in 0..nn {
                let idx = k * nn + i;
                let dry = eta[idx] - case.bathymetry.data[idx] < DRY_DEPTH;
                dry_nodes += usize::from(dry);
                for l in 0..nl {
                    let (c, got) = (concentration[idx * nl + l], out[idx * nl + l]);
                    if dry {
                        assert_eq!(got, -1.0, "element {k} node {i}");
                    } else {
                        assert!((got - c).abs() < 1e-12 * c.abs(), "{got} vs {c}");
                        if k == 2 {
                            spread = (spread.0.min(c), spread.1.max(c));
                        }
                    }
                }
            }
        }
        assert_eq!(dry_nodes, nn + 2);
        assert!(
            spread.1 - spread.0 > 1e-3,
            "test regime: element 2 is stratified"
        );
    }

    /// The water a nodal residual moves within an element takes its tracer
    /// with it ([`LayerTransport::add_volume_sources`]): the nodes that lose
    /// water lose it at their own value, the nodes that gain it gain the
    /// mean of what the others lost. A constant gets its volume's worth, the
    /// element's inventory changes by its net source's only, and one
    /// forward-Euler step leaves every node within the values the element
    /// held, where one concentration for every node (the element's mean)
    /// took a node that lost water away from the mean.
    #[test]
    fn a_nodal_residual_moves_its_tracer_with_its_water() {
        let case = Case::closed();
        let (nn, nl) = (case.ops.n_nodes, case.sigma.n_levels());
        let n_el = case.mesh.n_elements;
        let d_sigma = case.sigma.d_sigma();
        let mut transport = LayerTransport::new(n_el, &case.ops, nl);
        // Element 1: node 0 loses 3, node 4 loses 1, nodes 2 and 6 gain
        // (by their masses) what the two lost; element 2: a net source too;
        // element 3: the same residual, not pooled
        let mass = |k: usize, i: usize| case.geom.node_mass(k, i);
        let lost = |k: usize| 3e-4 * mass(k, 0) + 1e-4 * mass(k, 4);
        for k in 1..4 {
            let source = &mut transport.volume_source[k * nn..(k + 1) * nn];
            source[0] = -3e-4;
            source[4] = -1e-4;
            let gain = if k == 2 { 1.5 } else { 1.0 } * lost(k);
            source[2] = 0.25 * gain / mass(k, 2);
            source[6] = 0.75 * gain / mass(k, 6);
        }
        let mut pooled = vec![false; n_el];
        pooled[1] = true;
        pooled[2] = true;
        // A field that differs from node to node and level to level
        let field: Vec<f64> = (0..n_el * nn * nl)
            .map(|j| 8.0 + ((7 * j) % 13) as f64 * 0.4)
            .collect();
        let tendency = |field: &[f64]| {
            let mut rhs = vec![0.0; n_el * nn * nl];
            transport.add_volume_sources(
                &mut rhs,
                field,
                d_sigma,
                &case.geom,
                &pooled,
                n_el.into(),
            );
            rhs
        };
        // A constant: Δσ s C at every node, pooled or not
        let constant = tendency(&vec![12.5; n_el * nn * nl]);
        for (j, r) in constant.iter().enumerate() {
            let expected = 12.5 * d_sigma[j % nl] * transport.volume_source[j / nl];
            assert!((r - expected).abs() < 1e-18, "{r} vs {expected}");
        }
        let rhs = tendency(&field);
        for l in 0..nl {
            let at = |k: usize, i: usize| (k * nn + i) * nl + l;
            let total = |k: usize| -> f64 { (0..nn).map(|i| mass(k, i) * rhs[at(k, i)]).sum() };
            // Element 1: nothing but its own water moved
            assert!(
                total(1).abs() < 1e-13 * lost(1) * 10.0,
                "level {l}: {}",
                total(1)
            );
            // Element 2: the net source at the gaining nodes' own values
            let pool = (3e-4 * mass(2, 0) * field[at(2, 0)] + 1e-4 * mass(2, 4) * field[at(2, 4)])
                / lost(2);
            let extra = 0.5 * lost(2) * (0.25 * field[at(2, 2)] + 0.75 * field[at(2, 6)]);
            assert!(
                (total(2) - d_sigma[l] * extra).abs() < 1e-13 * extra.abs(),
                "level {l}: {} vs {}",
                total(2),
                d_sigma[l] * extra
            );
            for k in 1..3 {
                // What leaves, at the node's own value
                for i in [0, 4] {
                    let s = transport.volume_source[k * nn + i];
                    assert_eq!(rhs[at(k, i)], d_sigma[l] * s * field[at(k, i)]);
                }
            }
            let gained = d_sigma[l] * transport.volume_source[2 * nn + 2];
            let share = 1.0 / 1.5;
            let expected = gained * (share * pool + (1.0 - share) * field[at(2, 2)]);
            assert!((rhs[at(2, 2)] - expected).abs() < 1e-13 * expected.abs());
            // Element 3: every node's own value
            for i in 0..nn {
                let s = transport.volume_source[3 * nn + i];
                assert_eq!(rhs[at(3, i)], d_sigma[l] * s * field[at(3, i)]);
            }

            // One forward-Euler step of element 1, each node's layer 1 m
            // thick: the new values within the element's
            let dt = 2000.0;
            let (low, high) = (0..nn)
                .map(|i| field[at(1, i)])
                .fold((f64::MAX, f64::MIN), |(a, b), x| (a.min(x), b.max(x)));
            for i in 0..nn {
                let s = transport.volume_source[nn + i];
                let (old, new) = (d_sigma[l], d_sigma[l] * (1.0 + dt * s));
                assert!(new > 0.2 * old, "test regime: node {i} keeps water");
                let value = (old * field[at(1, i)] + dt * rhs[at(1, i)]) / new;
                assert!(
                    value >= low - 1e-12 && value <= high + 1e-12,
                    "node {i}: {value} outside {low}..{high}"
                );
                // At the element's mean instead, the node that lost water
                // and holds the level's extreme leaves the range
                if s < 0.0
                    && field[at(1, i)] == high.max(field[at(1, i)])
                    && field[at(1, i)] == high
                {
                    let mean = (0..nn).map(|j| mass(1, j) * field[at(1, j)]).sum::<f64>()
                        / (0..nn).map(|j| mass(1, j)).sum::<f64>();
                    let at_mean = (old * high + dt * d_sigma[l] * s * mean) / new;
                    assert!(at_mean > high, "{at_mean} vs {high}");
                }
            }
        }
    }

    /// The w-cells' σ-thicknesses: half the end layers, the means between,
    /// summing to one on stretched levels.
    #[test]
    fn w_cells_span_the_column() {
        let sigma = SigmaGrid::new(
            6,
            crate::vertical::SongHaidvogelStretching::new(5.0, 0.4, 10.0),
        );
        let d = sigma.d_sigma();
        let mut w = vec![0.0; 7];
        w_cell_thicknesses(d, &mut w);
        assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-15);
        assert_eq!(w[0], 0.5 * d[0]);
        assert_eq!(w[3], 0.5 * (d[2] + d[3]));
        assert_eq!(w[6], 0.5 * d[5]);
    }

    /// The w-cells of the layer transports ([`apply_w_point_transport_3d`])
    /// carry the layers' water: their fluxes add up to the layers', `Ω`
    /// vanishes at the bed and the surface, a uniform field at the w-points
    /// changes its inventory exactly as its w-cell's thickness,
    /// `C Δσ_w ∂η/∂t` (constancy), and a varying one keeps its inventory in
    /// a closed basin and on a periodic mesh (conservation).
    #[test]
    fn w_cells_keep_constancy_and_conservation() {
        for (case, closed) in [
            (Case::closed(), true),
            (Case::open(), false),
            (Case::periodic(), true),
        ] {
            let layers = case.transport();
            let (ne, nn, nl) = (
                case.mesh.n_elements,
                case.ops.n_nodes,
                case.sigma.n_levels(),
            );
            let nw = nl + 1;
            let mut block = WCellBlock::default();
            let mut hu_scale = 0.0_f64;
            for k in 0..ne {
                let layer = layers.element(k);
                let w_cells = block.stagger(&layers, k);
                assert_eq!(w_cells.n_levels, nw);
                let subcell = if layer.subcell_element {
                    layer.subcell
                } else {
                    &[]
                };
                for (cells, layer) in [
                    (w_cells.hu, layer.hu),
                    (w_cells.hv, layer.hv),
                    (w_cells.face, layer.face),
                    (w_cells.subcell, subcell),
                ] {
                    assert_eq!(cells.len() / nw, layer.len() / nl);
                    for (w, l) in cells.chunks_exact(nw).zip(layer.chunks_exact(nl)) {
                        let (sum_w, sum_l) = (w.iter().sum::<f64>(), l.iter().sum::<f64>());
                        assert!((sum_w - sum_l).abs() <= 1e-14 * sum_l.abs().max(1.0));
                    }
                }
                for omega in w_cells.omega.chunks_exact(nw + 1) {
                    assert_eq!((omega[0], omega[nw]), (0.0, 0.0));
                }
                assert!(w_cells.dt_over_depth.iter().all(|&d| d == 0.0));
                hu_scale = hu_scale.max(max_abs(w_cells.hu.iter().copied()));
            }
            let mut d_sigma_w = vec![0.0; nw];
            w_cell_thicknesses(layers.d_sigma(), &mut d_sigma_w);

            let c = 0.37;
            let n = ne * nn * nw;
            let rhs = case.w_point_rhs(&layers, &vec![c; n]);
            let scale = c * max_abs(case.eta_rate.iter().copied());
            for idx in 0..ne * nn {
                for j in 0..nw {
                    let expected = c * d_sigma_w[j] * case.eta_rate[idx];
                    let got = rhs[idx * nw + j];
                    assert!(
                        (got - expected).abs() < 1e-12 * scale,
                        "node {idx}, w-point {j}: {got:.6e} vs C·Δσ_w·∂η/∂t = {expected:.6e}"
                    );
                }
            }

            // A field that varies in x, y and z, upwind horizontally and
            // limited-Akima vertically
            let field: Vec<f64> = (0..n)
                .map(|m| {
                    let (idx, j) = (m / nw, m % nw);
                    case.state.temp[idx * nl + j.min(nl - 1)] + 0.5 * j as f64
                })
                .collect();
            let rhs = case.w_point_rhs(&layers, &field);

            // The w-cells built per element are those of a whole staggered
            // copy of the transports, advected as layers, to the bit at the
            // interior w-points when the copy's field has its end values
            // replaced by their neighbours' (as the turbulence's advection
            // did before the reconstruction took them so): the ends reach
            // the interior through nothing else. Also with two elements
            // moving their layers through the subcell interfaces (fluxes of
            // no pattern: only the kernels are compared)
            let mut ends_replaced = field.clone();
            for column in ends_replaced.chunks_exact_mut(nw) {
                column[0] = column[1];
                column[nw - 1] = column[nw - 2];
            }
            let mut thin = case.transport();
            for k in [0, 5] {
                thin.subcell_elements[k] = true;
                let len = thin.subcell.len() / ne;
                for (j, flux) in thin.subcell[k * len..(k + 1) * len].iter_mut().enumerate() {
                    *flux = ((j as f64 + 0.3) * 12.9898).sin();
                }
            }
            for layers in [&layers, &thin] {
                let mut copy = LayerTransport::new(ne, &case.ops, nw).with_metric(layers.metric);
                copy.subcell_elements
                    .copy_from_slice(&layers.subcell_elements);
                let mut d_sigma_w = vec![0.0; nw];
                w_cell_thicknesses(layers.d_sigma(), &mut d_sigma_w);
                copy.set_d_sigma(&d_sigma_w);
                for k in 0..ne {
                    let w_cells = block.stagger(layers, k);
                    for (all, own) in [
                        (&mut copy.hu, w_cells.hu),
                        (&mut copy.hv, w_cells.hv),
                        (&mut copy.face, w_cells.face),
                        (&mut copy.subcell, w_cells.subcell),
                        (&mut copy.omega, w_cells.omega),
                    ] {
                        // A subcell block of an element that does not read
                        // it is empty; the copy's stays zero
                        let len = all.len() / ne;
                        all[k * len..k * len + own.len()].copy_from_slice(own);
                    }
                }
                let staggered = case.tracer_rhs(&copy, &ends_replaced, &ExtrapolationTracerBC3D);
                let fused = case.w_point_rhs(layers, &field);
                for (fused, staggered) in fused.chunks_exact(nw).zip(staggered.chunks_exact(nw)) {
                    for j in 1..nw - 1 {
                        assert_eq!(fused[j].to_bits(), staggered[j].to_bits(), "w-point {j}");
                    }
                }
                // Advected as it is, the field's ends would reach the interior
                let raw = case.tracer_rhs(&copy, &field, &ExtrapolationTracerBC3D);
                assert!(
                    fused
                        .chunks_exact(nw)
                        .zip(raw.chunks_exact(nw))
                        .any(|(a, b)| a[1] != b[1] || a[nw - 2] != b[nw - 2])
                );
            }

            if !closed {
                continue;
            }
            // The inventory tendency integrates to zero
            let integral = |values: &[f64]| -> f64 {
                (0..ne)
                    .map(|k| {
                        let sums: Vec<f64> = (0..nn)
                            .map(|i| values[(k * nn + i) * nw..][..nw].iter().sum())
                            .collect();
                        case.geom.integrate_element(k, &sums)
                    })
                    .sum()
            };
            let scale = integral(&vec![hu_scale / 1000.0; n]) * max_abs(field.iter().copied());
            let tendency = integral(&rhs);
            assert!(
                tendency.abs() < 1e-12 * scale,
                "inventory tendency {tendency:.3e} (advective scale {scale:.3e})"
            );
        }
    }

    /// The all-levels kernels are the per-level ones to the bit, on a general
    /// quadrilateral (the averaged metric's pair terms) and a parallelogram,
    /// in both metric forms, the advective one for each field of a pair.
    #[test]
    fn all_levels_kernels_are_the_per_level_kernels_bit_for_bit() {
        let mut distorted = Mesh2D::uniform_rectangle(0.0, LX, 0.0, LY, 3, 2);
        for v in &mut distorted.vertices {
            let [x, y] = *v;
            let bump = 60.0 * (PI * x / LX).sin() * (PI * y / LY).sin();
            *v = [x + bump, y - 0.7 * bump];
        }
        let affine = Mesh2D::uniform_rectangle(0.0, LX, 0.0, LY, 3, 2);
        let (nl, order) = (7, 2);
        let ops = DGOperators2D::new(order);
        let (nn, nfn) = (ops.n_nodes, ops.n_face_nodes);
        // Values of no pattern, of either sign
        let values = |n: usize, seed: f64| -> Vec<f64> {
            (0..n)
                .map(|j| ((j as f64 + seed) * 12.9898).sin() * 43.758_5 % 3.0)
                .collect()
        };
        let (hu, hv) = (values(nn * nl, 0.1), values(nn * nl, 0.2));
        // A pair of fields, as the kernels take u and v, T and S
        let phi = [values(nn * nl, 0.3), values(nn * nl, 0.5)];
        let face = [values(4 * nfn * nl, 0.4), values(4 * nfn * nl, 0.6)];
        // One level's values out of a `[node][level]` block
        let level = |block: &[f64], l: usize| -> Vec<f64> {
            block.iter().skip(l).step_by(nl).copied().collect()
        };
        let mut scratch = LevelScratch::new(nn, nl);
        let mut checked_averaged = false;
        for mesh in [&distorted, &affine] {
            let geom = GeometricFactors2D::compute(mesh, &ops);
            for metric in [MetricForm::Conservative, MetricForm::Averaged] {
                for k in 0..mesh.n_elements {
                    checked_averaged |= metric.averaged_on(&geom, k);
                    let mut transport = vec![0.0; nn * nl];
                    let mut advective = [vec![0.0; nn * nl], vec![0.0; nn * nl]];
                    transport_divergence_levels(
                        &ops,
                        &geom,
                        metric,
                        k,
                        &hu,
                        &hv,
                        &face[0],
                        &mut transport,
                        &mut scratch,
                    );
                    advective_divergence_levels(
                        &ops,
                        &geom,
                        metric,
                        k,
                        &hu,
                        &hv,
                        phi.each_ref().map(|phi| &phi[..]),
                        face.each_ref().map(|face| &face[..]),
                        advective.each_mut().map(|div| &mut div[..]),
                        &mut scratch,
                    );
                    for l in 0..nl {
                        let (hu_l, hv_l) = (level(&hu, l), level(&hv, l));
                        let face_l = level(&face[0], l);
                        let (mut div, mut fr, mut fs) =
                            (vec![0.0; nn], vec![0.0; nn], vec![0.0; nn]);
                        transport_divergence_element(
                            &ops, &geom, metric, k, &hu_l, &hv_l, &face_l, &mut div,
                        );
                        // The line loops are the dense loops to the bit
                        let mut dense = vec![0.0; nn];
                        dense_transport_divergence(
                            &ops, &geom, metric, k, &hu_l, &hv_l, &face_l, &mut dense,
                        );
                        assert_eq!(
                            div.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                            dense.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                            "dense transport divergence, element {k}, level {l}, {metric:?}"
                        );
                        assert_eq!(
                            level(&transport, l)
                                .iter()
                                .map(|x| x.to_bits())
                                .collect::<Vec<_>>(),
                            div.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                            "transport divergence, element {k}, level {l}, {metric:?}"
                        );
                        for t in 0..2 {
                            let (phi_l, face_l) = (level(&phi[t], l), level(&face[t], l));
                            advective_divergence_element(
                                &ops, &geom, metric, k, &hu_l, &hv_l, &phi_l, &face_l, &mut fr,
                                &mut fs, &mut div,
                            );
                            let mut dense = vec![0.0; nn];
                            dense_advective_divergence(
                                &ops, &geom, metric, k, &hu_l, &hv_l, &phi_l, &face_l, &mut dense,
                            );
                            assert_eq!(
                                div.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                                dense.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                                "dense advective divergence, element {k}, level {l}, {metric:?}"
                            );
                            assert_eq!(
                                level(&advective[t], l)
                                    .iter()
                                    .map(|x| x.to_bits())
                                    .collect::<Vec<_>>(),
                                div.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                                "advective divergence of field {t}, element {k}, level {l}, {metric:?}"
                            );
                        }
                    }
                }
            }
        }
        assert!(
            checked_averaged,
            "the distorted mesh takes the averaged pair terms"
        );
    }

    /// [`transport_divergence_element`] with its volume term summed over
    /// every node pair (the form before the line loops).
    #[allow(clippy::too_many_arguments)]
    fn dense_transport_divergence(
        ops: &DGOperators2D,
        geom: &GeometricFactors2D,
        metric: MetricForm,
        k: usize,
        hu: &[f64],
        hv: &[f64],
        face: &[f64],
        div: &mut [f64],
    ) {
        let nn = ops.n_nodes;
        for (i, d) in div.iter_mut().enumerate() {
            let (ar_i, as_i) = geom.contravariant(k, i);
            let (mut dr, mut ds) = (0.0, 0.0);
            for j in 0..nn {
                let (ar_j, as_j) = geom.contravariant(k, j);
                if metric.averaged_on(geom, k) {
                    let (qx, qy) = (hu[i] + hu[j], hv[i] + hv[j]);
                    dr += ops.dr[(i, j)] * ((ar_i.0 + ar_j.0) * qx + (ar_i.1 + ar_j.1) * qy);
                    ds += ops.ds[(i, j)] * ((as_i.0 + as_j.0) * qx + (as_i.1 + as_j.1) * qy);
                } else {
                    dr += ops.dr[(i, j)] * (ar_j.0 * hu[j] + ar_j.1 * hv[j]);
                    ds += ops.ds[(i, j)] * (as_j.0 * hu[j] + as_j.1 * hv[j]);
                }
            }
            let half = if metric.averaged_on(geom, k) {
                0.5
            } else {
                1.0
            };
            *d = half * geom.jacobian_inv(k, i) * (dr + ds);
        }
        subtract_face_lift(ops, geom, k, hu, hv, face, div);
    }

    /// [`advective_divergence_element`] with its volume term summed over
    /// every node pair (the form before the line loops).
    #[allow(clippy::too_many_arguments)]
    fn dense_advective_divergence(
        ops: &DGOperators2D,
        geom: &GeometricFactors2D,
        metric: MetricForm,
        k: usize,
        hu: &[f64],
        hv: &[f64],
        phi: &[f64],
        face: &[f64],
        div: &mut [f64],
    ) {
        let (nn, nfn) = (ops.n_nodes, ops.n_face_nodes);
        let contravariant = |j: usize| {
            let ((ar_x, ar_y), (as_x, as_y)) = geom.contravariant(k, j);
            (ar_x * hu[j] + ar_y * hv[j], as_x * hu[j] + as_y * hv[j])
        };
        for (i, d) in div.iter_mut().enumerate() {
            let (ar_i, as_i) = geom.contravariant(k, i);
            let mut sum = 0.0;
            for j in 0..nn {
                let flux = if metric.averaged_on(geom, k) {
                    let (ar_j, as_j) = geom.contravariant(k, j);
                    let (qx, qy) = (hu[i] + hu[j], hv[i] + hv[j]);
                    0.5 * (ops.dr[(i, j)] * ((ar_i.0 + ar_j.0) * qx + (ar_i.1 + ar_j.1) * qy)
                        + ops.ds[(i, j)] * ((as_i.0 + as_j.0) * qx + (as_i.1 + as_j.1) * qy))
                } else {
                    let ((fr_i, fs_i), (fr_j, fs_j)) = (contravariant(i), contravariant(j));
                    ops.dr[(i, j)] * (fr_i + fr_j) + ops.ds[(i, j)] * (fs_i + fs_j)
                };
                sum += flux * (phi[i] + phi[j]);
            }
            *d = 0.5 * geom.jacobian_inv(k, i) * sum;
        }
        for f in 0..4 {
            let f_star = &face[f * nfn..(f + 1) * nfn];
            for (fi, &node) in ops.face_nodes[f].iter().enumerate() {
                let (nx, ny) = geom.normal(k, f, fi);
                let scale = geom.lift_scale(k, f, fi, node);
                let jump = (nx * hu[node] + ny * hv[node]) * phi[node] - f_star[fi];
                for (i, d) in div.iter_mut().enumerate() {
                    *d -= scale * ops.lift[f][(i, fi)] * jump;
                }
            }
        }
    }
}
