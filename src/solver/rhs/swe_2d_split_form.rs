//! Split-form DGSEM element kernel for the 2D SWE with bathymetry
//! (Wintermeyer, Winters, Gassner & Kopriva 2017).
//!
//! [`SWEFormulation2D`] picks the interface fluxes and the treatment of dry
//! nodes; the two-point fluxes live in `flux::swe_2d_entropy`.
//!
//! # Semi-discrete form
//!
//! On a tensor-product GLL element, node `i = (a, j)` lies on r-line `j` and
//! s-line `a`. With `D` the 1D GLL differentiation matrix, the contravariant
//! vectors `Ja¹ = J∇r`, `Ja² = J∇s` at the nodes (`GeometricFactors2D`) and
//! `{{Ja}}_ic = ½(Ja_i + Ja_c)`, the element update is (Wintermeyer et al.
//! 2017, curvilinear form)
//!
//! ```text
//! J_i dq_i/dt = − Σ_c 2 D_ac F#(q_i, q_(c,j))·{{Ja¹}}_(i,(c,j)) − g h_i Σ_c D_ac B_(c,j) (0, {{Ja¹}}_(i,(c,j)))
//!               − Σ_c 2 D_jc F#(q_i, q_(a,c))·{{Ja²}}_(i,(a,c)) − g h_i Σ_c D_jc B_(a,c) (0, {{Ja²}}_(i,(a,c)))
//!               + Σ_f LIFT_f sJ_f (F(q⁻)·n − F*)
//!
//! F* = F#(q⁻, q⁺)·n + ½g h⁻ (B⁺ − B⁻)(0, n)    [ − ½λ H̄[[w]]  for EntropyStable ]
//! ```
//!
//! with `F(q⁻) = F#(q⁻, q⁻)`. On affine elements `Ja` is constant and this is
//! the Cartesian split form with `Ja/J = ∇r, ∇s` and the collocated bed slope
//! `g h_i ∇B_i`. At the faces `sJ n = ±Ja` of the face node, so the volume and
//! surface terms telescope as in the affine case.
//!
//! # Properties
//!
//! For any nodal bathymetry, continuous or discontinuous across faces:
//! - **Mass conservation**: the mass component of `F#` is symmetric and `D`
//!   is SBP (`M D + (M D)ᵀ = diag(−1, 0, …, 0, 1)`), so the volume term
//!   telescopes to the face flux and neighbours exchange exactly `∓F*`.
//! - **Well-balanced**: at lake at rest the pressure part of the volume term is
//!   `g h_i Σ_c D_ac h_c`, cancelled by `g h_i Σ_c D_ac B_c` up to round-off
//!   (`Σ_c D_ac η = 0`); at faces `½g h⁻h⁺ + ½g h⁻(B⁺ − B⁻) = ½g h⁻²`.
//!   Unlike a collocated scheme's (deg B ≤ p/2) this holds for bathymetry of
//!   any degree.
//! - **Entropy**: `EntropyConservative` conserves the total energy
//!   `∫ ½h|u|² + ½gh² + ghB` on periodic domains (up to round-off);
//!   `EntropyStable` dissipates it at faces. The split form also removes the
//!   aliasing of the collocated nonlinear flux derivative (notes/review-2026-09-25.md §1.6).
//!
//! # Wetting and drying (`SWEFormulation2D::WetDry`)
//!
//! The entropy-stable interface dissipation is not positivity preserving (its
//! mass component is `−½λ[[η]]`, which drains a wet node next to a dry one),
//! and the flux-differencing volume term is not balanced in an element with
//! dry nodes, where η = B ≠ η₀. The wet/dry variant therefore (following
//! Wintermeyer et al. 2018 and the Trixi.jl shallow-water solvers):
//!
//! - uses HLLC (HLL with the shear carried by the water, [`hydrostatic_hllc`])
//!   on Audusse et al. (2004) hydrostatically reconstructed states at
//!   every face, `F* = F_HLLC(q*⁻, q*⁺)·n + ½g(h⁻² − h*⁻²)(0, n)` with
//!   `h* = max(0, η − max(B⁻, B⁺))`. At lake at rest `F* = F(q⁻)·n`, wet or
//!   dry, and its mass part is positivity preserving (h* ≤ h). Where both
//!   `h*` are dry, a wet side's flow into the dry bank meets a wall's ram
//!   pressure (Brufau et al. 2002), unless its velocity head reaches over
//!   the bank (see [`wall_ram_pressure`]): without it a node walled in by
//!   higher dry nodes kept its velocity forever. A subcell between two
//!   higher ones meets it too, their steps dry or covered
//!   ([`closed_share`]);
//! - replaces the volume term at the shallow nodes of an element, line by
//!   line, by a second-order finite-volume update on the GLL subcells
//!   (Hennemann et al. 2021; Rueda-Ramírez et al. 2021 for the reconstruction),
//!   per GLL line and in both directions:
//!
//!   ```text
//!   dq_a/dt = −(F̂_{a,a+1} − F̂_{a−1,a} − S_a) / w_a
//!   S_a     = −½g (h_a,L + h_a,R)(B_a,R − B_a,L) (0, m)
//!   ```
//!
//!   Subcell `a` has width `w_a` (the GLL weight) and contains node `a`.
//!   `h`, `η`, `u`, `v` are reconstructed linearly from the node values with a
//!   monotonized-central limiter (`η` neither at a dry node nor through one
//!   below the water beside it: its `η` is its bed, not a water level); end
//!   subcells take their outer neighbour from the next element. `F̂` is the
//!   hydrostatic HLL flux on the reconstructed face states `q_a,L`, `q_a,R`,
//!   and `S_a` is the Audusse et al. (2004) second-order bed term. At the
//!   element faces `F̂` is the physical flux `F(q)·m` of the node, which
//!   the surface term replaces by `F*`.
//!
//!   The subcell fluxes telescope, so the element still exchanges exactly
//!   `∓F*` with its neighbours (mass conservation, and the Zhang–Shu argument
//!   for the element means). Face depths stay between neighbouring node
//!   values (`h ≥ 0`), and lake at rest is kept to round-off, dry subcells
//!   included (see [`reconstruct_subcell`]). On smooth flow the subcells
//!   converge at second order (first order without the reconstruction, about
//!   3× less accurate on Thacker's paraboloid at P2).
//!
//!   In an element with a shallow node (under
//!   [`SHALLOW_LINE_DEPTH_FACTOR`] times `h_dry`) only the lines through
//!   shallow nodes are on the subcells; the others keep the flux
//!   differencing, by default
//!   ([`SubcellReconstruction::StateOnShallowLines`]). Both telescope to the
//!   same end fluxes, line by line, so the element's exchange with its
//!   neighbours is as above, and at lake at rest both leave the same metric
//!   term, which cancels between a node's two lines whatever their kinds.
//!
//!   What the subcells reconstruct is [`SubcellReconstruction`]'s too: the
//!   state as above, or the bed alone ([`reconstruct_subcell_bed`]:
//!   first order in the departure from rest, with a mass flux that is the
//!   adjoint of the pressure force about rest), which the barotropic pass of
//!   a 3D model takes where the stratification's exchange with the
//!   depth-mean flow must not grow.
//!
//! Fully wet elements keep the flux-differencing volume term. The positivity
//! limiter and wet/dry correction (`SWEPhysics2D`) still run after every stage.

use crate::boundary::{BoundaryState, SWEBoundaryCondition2D};
use crate::flux::{
    HllSide, SWENodeState2D, entropy_stable_dissipation_2d, hll_flux_face_aligned_headed,
    hllc_flux_face_aligned_headed, rotate_from_normal, wintermeyer_bed_interface_term_2d,
    wintermeyer_flux_2d,
};
use crate::mesh::Mesh2D;
use crate::operators::{DGOperators2D, GeometricFactors2D};
use crate::solver::rhs::subcells::{
    add_pair_fluxes, deep_lines, is_deep_line, subcell_slot, telescoped_interfaces,
};
use crate::solver::{SWESolution2D, SWEState2D};
use crate::types::{ElementIndex, Lane};

use super::swe_2d::{SWE2DRhsConfig, SWEFormulation2D};

#[cfg(feature = "simd")]
#[path = "swe_2d_split_form_batch.rs"]
mod batch;

/// SIMD lanes (`simd` feature): the element terms are evaluated this many
/// elements at a time, one per lane.
#[cfg(feature = "simd")]
pub(super) const VOLUME_BATCH: usize = 8;

/// Elements per [`SplitFormSWE2D::chunk_rhs`]: sorted into the
/// flux-differencing and the subcell kind before they are batched, so both
/// kinds fill their lanes.
pub(super) const ELEMENT_CHUNK: usize = 64;

/// The momentum a dry sill `δ = B_face − η` above a wet side of depth `h`
/// takes from its flow `uₙ` towards it, beyond the hydrostatic `½g h²`:
/// `w h uₙ(2uₙ + c)` for `uₙ > 0`, `c = √(g h)`, with
/// `w = max(0, 1 − (uₙ²/2g)/δ)`.
///
/// Where both hydrostatically reconstructed depths are dry (`h* ≤ h_min`) no
/// water passes, but the Audusse flux still returns only `½g h²`, whatever
/// the velocity: a node walled in by higher dry nodes keeps its velocity
/// forever (on the Frøya coastline, a 25 m single-node tidal pond held a
/// 3.7 m/s jet through a 5 h ebb). Following Brufau, Vázquez-Cendón &
/// García-Navarro (2002), such an interface is a solid wall: the HLL flux
/// against the mirror state `(h, −uₙ, u_t)`, whose speeds are `∓(|uₙ| + c)`,
/// has no mass or tangential part and the normal momentum flux
/// `½g h² + h uₙ² + (|uₙ| + c) h uₙ`, which is `½g h² + h uₙ(2uₙ + c)`
/// against the flow.
///
/// Two restrictions keep shorelines moving:
/// - **Only against the flow** (`uₙ > 0`). Flow away from the wall gets the
///   mirror's rarefaction, `½g h² + c h uₙ < ½g h²`, which would hold a
///   receding shoreline back.
/// - **Only a sill the flow cannot climb.** An advancing shoreline's front
///   node lies a little below its dry neighbour, within the velocity head
///   `uₙ²/2g` (Thacker's 0.7 m/s: 2.5 cm), and runs up; a pond lies metres
///   below its walls. `w` is 0 where the head reaches the sill and → 1 for a
///   sill far above it, and the flux stays continuous where `h*` crosses
///   `h_min` (`δ ≤ 0`).
///
/// `dry` is that condition, both `h*` dry. A subcell `closed` at both its ends
/// along its line ([`closed_share`]) meets at least that share of the wall,
/// dry or not.
///
/// At rest the term vanishes, so lake at rest is kept.
#[inline(always)]
fn wall_ram_pressure<T: Lane>(h: T, un: T, sill: T, dry: T::Mask, closed: T, g: f64) -> T {
    let zero = h.constant(0.0);
    let un = un.max(zero);
    let head = un * un * h.constant(0.5 / g);
    let bank = T::select(
        dry & sill.greater_than(head),
        h.constant(1.0) - head / sill,
        zero,
    );
    bank.max(closed) * h * un * (h.constant(2.0) * un + (h.constant(g) * h).sqrt())
}

/// The share of a subcell's column that higher bed closes at both ends of
/// it along its line: `κ = β_l β_r`,
/// `β = min(1, max(0, B' − B − |u|²/2g)/h)` with `B` the bed of the subcell's
/// face and `B'` that of the face `before` or `after` it across the
/// interface. A step no higher than the flow's velocity head closes nothing:
/// the water climbs it (in the films at the edge of Thacker's bowl the bed's
/// own curvature is such a step; counting it cost 6.2 % for 5.4 at 16²).
///
/// **Why it is a wall there.** The Audusse flux passes the `h*` of water
/// above a step with the column's velocity `u` and returns `½g(h² − h*²)` for
/// the rest, whatever `u`. Where the subcell is open behind, `h u` comes in
/// and `h* u` goes out, the level rises before the step and stops the flow.
/// Closed at both ends it gets `h* u` at the most: no level answers to the
/// column's velocity, which gathers what the surface's slope along the line
/// gives it. [`wall_ram_pressure`] saw to this for a dry step only. On the
/// Frøya coastline a 5 m node between land and a sill 5 cm under the rising
/// tide reached 8 m/s and threw water onto land at +4.7 m; a 25 m pit in
/// still water 5 cm deep kept 0.97 of its 1 m/s for ten minutes. So the
/// column meets the share `κ` of a wall's ram pressure `h uₙ(2uₙ + c)` at the
/// end it flows to ([`hydrostatic_hll_with`]'s `closed`).
///
/// **Order.** On a smooth bed the reconstructed faces leave steps of
/// `O(Δx²)`: `κ` is `O(Δx⁴)` and its term `O(Δx³)` in the momentum balance.
/// It is zero on a slope, where one end is open: with the wall at every
/// covered step, by `β²`, the 3D stream over the shoals of
/// `tests/shoal_stream_test.rs` lost 24–31 % of its speed on them.
///
/// **The end nodes of a line** have their copy in the next element behind
/// them, and behind that the next element's bed. `after` (or `before`) is
/// then that element's first node past the face: the two copies are one
/// column, and a wall on each side closes both. Taking the copy for open
/// left a pit on an element's face without a wall: its water ran round
/// between the copies, up one element's side and down the other's, at
/// 1.6 m/s for hours in Bodø's scored day. That bed is a node's and no
/// face's, so on a slope its step is `O(Δx)`: `κ` is `O(Δx³)` there and its
/// term `O(Δx²)`, the subcells' own order. (With the bed's slope taken off
/// first the step is `O(Δx²)` as inside; it moves the currents of a patch of
/// that coast no less, and no node by a centimetre a second either way.)
#[inline(always)]
pub fn closed_share<T: Lane>(
    before: &SWESide2D<T>,
    faces: (&SWESide2D<T>, &SWESide2D<T>),
    after: &SWESide2D<T>,
    g: f64,
    h_min: f64,
) -> T {
    let (zero, one) = (before.h.constant(0.0), before.h.constant(1.0));
    let blocked = |face: &SWESide2D<T>, beyond: &SWESide2D<T>| {
        let head = (face.u * face.u + face.v * face.v) * zero.constant(0.5 / g);
        let step = (beyond.b - face.b - head).max(zero);
        (step / face.h.max(zero.constant(h_min))).min(one)
    };
    blocked(faces.0, before) * blocked(faces.1, after)
}

/// Limited slope of one variable at node `ξ` of a subcell spanning
/// `[x_l, x_r]`, from the values at the neighbouring nodes `ξ_m < ξ < ξ_p`:
/// the central slope, capped so that the face values `q + σ(x − ξ)` stay
/// between the neighbouring node values (a monotonized-central limiter on the
/// non-uniform GLL subcells); zero at an extremum.
///
/// `inv` holds the reciprocals of the stencil's distances
/// ([`SlopeDistances`]), which every variable of a subcell shares: three
/// divisions per subcell rather than three per variable.
#[inline(always)]
fn limited_slope<T: Lane>(q: [T; 3], inv: &SlopeDistances<T>) -> T {
    let zero = q[0].constant(0.0);
    let (dm, dp) = (q[1] - q[0], q[2] - q[1]);
    let extremum = (dm * dp).at_most(zero);
    let central = (q[2] - q[0]) * inv.central;
    let bound = (dm * inv.minus).abs().min((dp * inv.plus).abs());
    // The sign of the central slope, nonzero away from an extremum
    let one = q[0].constant(1.0);
    let sign = T::select(central.less_than(zero), -one, one);
    T::select(extremum, zero, sign * central.abs().min(bound))
}

/// The reciprocals of the distances a subcell's [`limited_slope`] divides by:
/// the central difference's `1/(ξ_p − ξ_m)`, and on each side the face's
/// distance from the node, or, for an end subcell whose face is on the node,
/// half the distance to the neighbour (the standard MC limiter's bound), so
/// that a round-off difference cannot let the central slope through.
struct SlopeDistances<T> {
    central: T,
    minus: T,
    plus: T,
}

impl<T: Lane> SlopeDistances<T> {
    #[inline(always)]
    fn new(xi: [T; 3], (x_l, x_r): (T, T)) -> Self {
        let zero = xi[0].constant(0.0);
        let (one, half) = (xi[0].constant(1.0), xi[0].constant(0.5));
        let side = |face: T, node: T| one / T::select(face.greater_than(zero), face, half * node);
        Self {
            central: one / (xi[2] - xi[0]),
            minus: side(xi[1] - x_l, xi[1] - xi[0]),
            plus: side(x_r - xi[1], xi[2] - xi[1]),
        }
    }
}

/// One side of a face as the hydrostatic HLL flux and the subcells'
/// reconstruction read it: a node's depth, velocity and bed (no momenta).
/// Generic over [`Lane`]: one node (the scalar and GPU kernels), or one per
/// SIMD lane (the batched kernel).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SWESide2D<T = f64> {
    /// Water depth h
    pub h: T,
    /// x-velocity
    pub u: T,
    /// y-velocity
    pub v: T,
    /// Bed elevation B
    pub b: T,
}

impl<T: Lane> SWESide2D<T> {
    /// Free-surface elevation η = h + B.
    #[inline(always)]
    pub fn eta(&self) -> T {
        self.h + self.b
    }

    /// `if_true` in the lanes of `mask`, `if_false` in the others.
    #[cfg_attr(not(feature = "simd"), allow(dead_code))]
    #[inline(always)]
    pub fn select(mask: T::Mask, if_true: Self, if_false: Self) -> Self {
        Self {
            h: T::select(mask, if_true.h, if_false.h),
            u: T::select(mask, if_true.u, if_false.u),
            v: T::select(mask, if_true.v, if_false.v),
            b: T::select(mask, if_true.b, if_false.b),
        }
    }
}

impl<T: Copy> From<&SWENodeState2D<T>> for SWESide2D<T> {
    #[inline(always)]
    fn from(q: &SWENodeState2D<T>) -> Self {
        Self {
            h: q.h,
            u: q.u,
            v: q.v,
            b: q.b,
        }
    }
}

/// Face states `(q_L, q_R)` of the subcell `[x_l, x_r]` around node `ξ`, from
/// a limited linear reconstruction of `h`, `η = h + B`, `u` and `v` between
/// the nodes `ξ_m < ξ < ξ_p` (second-order Audusse et al. 2004). The bed at
/// a face is `B = η − h`, held to the ground: between the beds of the two
/// nodes beside the face, give or take half the shallower one's depth. Where
/// that lowers it, the depth follows the surface, `h = η − B`, up to the
/// node's own.
///
/// **The bound on the bed.** `η` and `h` are limited apart, so `η − h` can
/// leave the ground, and an interface between two nodes closes that the
/// ground leaves open (`notes/2d-numerics.md`, "Films that do not run off"):
/// - A film's edge or a dry node lies below a deeper node: `η` is monotone
///   through the thin node's bed while `h` has no slope. The wet node's face
///   bed falls by up to the whole fall of the surface, the thin node's rises
///   to the wet node's surface. 0.24 m of water stood on a level shelf of the
///   Frøya coastline for hours, 0.8 m above the sea, beside a node that held
///   1 mm.
/// - The bed rises steeply to a node and gently to a dry one beyond it, both
///   below the water: `h` falls by the whole of the middle node's depth, to
///   nothing at the face. The dry node never floods: one stood dry 0.7 m
///   below the tide.
///
/// The bound does nothing at rest, nor where the surface's fall between the
/// nodes is small against the depth: there the slopes keep their second
/// order, also at the lowest node of a line, whose depth has none.
///
/// A dry node (shallower than `h_dry`) has no water level: its `η` is its
/// bed, and its subcell is flat at it. Beside lower water the limited slope
/// would set its face bed to that water's very level (the bound of a face
/// value), however high the node: a ripple then passes the face, and the
/// water is kept at the node's height. On a rough coast with a node every
/// 375 m the centimetres that got in stood up to 1.2 m above the highest tide
/// (`notes/2d-numerics.md`, "Films above the tide").
///
/// Every face value lies between the neighbouring node values, so `h ≥ 0` at
/// faces, and lake at rest (wet nodes at `η₀`, dry nodes with `B ≥ η₀`, so
/// every dry node is a bank) stays balanced, also across shorelines:
/// - at a wet node `η` is constant or has a minimum (a dry neighbour has
///   `η = B ≥ η₀`), so its slope is zero and `h + B = η₀` at both faces;
/// - at a dry node the depth has a minimum, so its face depths are zero, and
///   its face beds are its own bed `≥ η₀`, so the hydrostatic reconstruction
///   closes the interface to a wet side;
/// - each side of an interface then sees the flux `½g h_face² (0, m)`, and
///   these balance `S_a`: `½g(h_R² − h_L²) = −½g(h_L + h_R)(B_R − B_L)`.
#[inline(always)]
pub fn reconstruct_subcell<T: Lane>(
    nodes: [SWESide2D<T>; 3],
    xi: [T; 3],
    subcell: (T, T),
    h_dry: f64,
) -> (SWESide2D<T>, SWESide2D<T>) {
    let [m, c, p] = nodes;
    let zero = c.h.constant(0.0);
    let eta = [m.eta(), c.eta(), p.eta()];
    let h = [m.h, c.h, p.h];
    let dry = c.h.less_than(c.h.constant(h_dry));
    let inv = SlopeDistances::new(xi, subcell);
    let s_h = limited_slope(h, &inv);
    let s_eta = T::select(dry, zero, limited_slope(eta, &inv));
    let s_u = limited_slope([m.u, c.u, p.u], &inv);
    let s_v = limited_slope([m.v, c.v, p.v], &inv);
    #[cfg(test)]
    let (s_u, s_v) = if probe::VELOCITY_SLOPES.load(std::sync::atomic::Ordering::Relaxed) {
        (s_u, s_v)
    } else {
        (zero, zero)
    };
    #[cfg(test)]
    let (s_h, s_eta) = if probe::SURFACE_SLOPES.load(std::sync::atomic::Ordering::Relaxed) {
        (s_h, s_eta)
    } else {
        (bed_slope(&nodes, &inv), zero)
    };
    let at = |x: T, beside: &SWESide2D<T>| {
        let d = x - xi[1];
        let h = (c.h + s_h * d).max(zero);
        let surface = eta[1] + s_eta * d;
        let (low, high) = (c.b.min(beside.b), c.b.max(beside.b));
        let off = c.h.min(beside.h).max(zero) * zero.constant(0.5);
        let b = (surface - h).max(low - off).min(high + off);
        SWESide2D {
            h: h.max((surface - b).min(c.h)),
            u: c.u + s_u * d,
            v: c.v + s_v * d,
            b,
        }
    };
    (at(subcell.0, &m), at(subcell.1, &p))
}

/// What the wet/dry subcells reconstruct between the nodes
/// ([`crate::solver::SWE2DRhsConfig::subcell_reconstruction`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SubcellReconstruction {
    /// The depth, the free surface and the velocity, each with its limited
    /// slope ([`reconstruct_subcell`]): second order on smooth flow. Every
    /// line of the element is on the subcells. The barotropic pass of a 3D
    /// model takes it by default.
    State,
    /// [`Self::State`] on the lines with a shallow node alone: the default
    /// of a 2D run. A line whose nodes all reach the subcell depth keeps the
    /// flux differencing ([`crate::solver::rhs::subcells::deep_lines`]),
    /// beside a dry node too. One dry corner of a P2 element then costs two
    /// of its six lines their order, not all six, which had choked the tide
    /// past every island the mesh does not resolve (`notes/2d-numerics.md`,
    /// "Flux differencing beside dry nodes").
    ///
    /// The subcell depth is [`SHALLOW_LINE_DEPTH_FACTOR`] times the dry
    /// depth unless the run sets it: flux differencing through a film of a
    /// centimetre beside deep water drove 8 m/s through the film.
    #[default]
    StateOnShallowLines,
    /// The bed alone ([`reconstruct_subcell_bed`]): first order in the
    /// departure from rest, with a mass flux that is the adjoint of the
    /// pressure force about rest. In fully wet elements the flux scales
    /// velocity damping by the local Froude number. The 3D pass takes it
    /// where the stratification's exchange with the depth-mean flow must
    /// not grow ([`crate::physics::Hydrostatic3D::with_first_order_shore_flux`]).
    Bed,
    /// [`Self::Bed`] on the lines with a shallow node alone (P1.3, an
    /// experiment). A line whose nodes all reach the subcell depth keeps the
    /// flux differencing ([`crate::solver::rhs::subcells::deep_lines`]),
    /// beside a dry node too: one shallow corner of a P2 element then costs
    /// two of its six lines their order, not all six. Use it with a subcell
    /// depth well above the dry depth (a 3D model's is twice its thin
    /// depth): that depth keeps the flux differencing off the films.
    /// The pairs' water is passed on as fluxes through the cuts between
    /// adjacent nodes, so a 3D model's layers move as on any subcell element
    /// ([`crate::physics::Hydrostatic3D::with_shallow_lines`], which gives
    /// the stratification's force the adjoint of those fluxes).
    BedOnShallowLines,
}

/// The subcell depth over the dry depth of a run on the shallow lines alone
/// ([`SubcellReconstruction::StateOnShallowLines`]) that sets none: 5 cm at
/// the default dry depth of 1 mm. On rough drying coasts anything from 5 to
/// 50 cm gave the same tide. Half of
/// [`crate::solver::rhs::swe_2d::SUBCELL_CAP_DEPTH_FACTOR`], so that an
/// element's step has the subcells' limit before a node of it gets there.
pub const SHALLOW_LINE_DEPTH_FACTOR: f64 = 50.0;

impl SubcellReconstruction {
    /// Whether the subcells reconstruct the bed alone.
    #[inline(always)]
    pub fn bed_alone(self) -> bool {
        matches!(self, Self::Bed | Self::BedOnShallowLines)
    }

    /// Whether the lines without a shallow node keep the flux differencing.
    #[inline(always)]
    pub fn on_shallow_lines(self) -> bool {
        matches!(self, Self::StateOnShallowLines | Self::BedOnShallowLines)
    }
}

/// The limited slope of the depth under the centre node's free surface,
/// `max(0, η_c − B)` at the three nodes: the slope of the bed alone,
/// whatever the neighbours' water levels.
#[inline(always)]
fn bed_slope<T: Lane>(nodes: &[SWESide2D<T>; 3], inv: &SlopeDistances<T>) -> T {
    let [m, c, p] = nodes;
    let zero = c.h.constant(0.0);
    let eta = c.eta();
    limited_slope([(eta - m.b).max(zero), c.h, (eta - p.b).max(zero)], inv)
}

/// Face states `(q_L, q_R)` of the subcell `[x_l, x_r]` around node `ξ` that
/// are first order in the departure from rest: the node's free surface and
/// velocity at both faces, over a bed with the limited slope of the three
/// nodes' beds ([`SubcellReconstruction::Bed`]; the first-order scheme of
/// Audusse et al. 2004 on a piecewise linear bed).
///
/// The depth at a face is the node's plus the limited slope of the depths
/// under the node's own free surface, `max(0, η_c − B)` at the three nodes,
/// so it lies between those and is not negative, and the face's bed is
/// `η_c − h`. At lake at rest that is [`reconstruct_subcell`]'s state at a
/// wet node (the depths under its level are its neighbours'), and a dry
/// node's subcell is flat at its own bed (its depth is a minimum of the
/// three): the hydrostatic reconstruction closes its interface to a wet
/// side below it, and opens it to one above (the node floods). Each side of
/// an interface sees `½g h_face² (0, m)`, which the bed term of its subcell
/// balances as in [`reconstruct_subcell`].
///
/// **About rest the subcells' exchange is skew.** With the free surface and
/// the velocity those of the nodes, the hydrostatic HLL flux through the
/// interface between the nodes `a` and `b` is, to first order in a
/// departure `(δη, u)` from lake at rest,
///
/// ```text
///     F̂_h = ½ h* m·(u_a + u_b) − ½ |m| √(g h*) (δη_b − δη_a),
/// ```
///
/// with `h*` the smaller of the two face depths, and the fluxes and bed
/// terms of the momentum of node `a` add up to
/// `−½ g h* (δη_b − δη_a) m` from each of its interfaces, plus velocity
/// damping. That term is `½ |m| √(g h*) h* (u_b − u_a)` in elements with
/// a dry node and quadratic in the departure in fully wet elements
/// ([`hydrostatic_hll_with`]). The force is the mass flux's adjoint in
/// `½ Σ w J (h |u|² + g δη²)`, which the jump terms only lower. The
/// limited slopes of [`reconstruct_subcell`] have no such pair (the face
/// values of `η` and of `u` come from different stencils, and the face's
/// bed moves with the free surface), and under a force that the free
/// surface must answer (a 3D model's baroclinic one) their exchange can
/// feed a mode (`docs/stratified-rest-over-steep-beds.md`).
#[inline(always)]
pub fn reconstruct_subcell_bed<T: Lane>(
    nodes: [SWESide2D<T>; 3],
    xi: [T; 3],
    subcell: (T, T),
) -> (SWESide2D<T>, SWESide2D<T>) {
    let c = nodes[1];
    let zero = c.h.constant(0.0);
    let s_h = bed_slope(&nodes, &SlopeDistances::new(xi, subcell));
    let at = |x: T| {
        let h = (c.h + s_h * (x - xi[1])).max(zero);
        SWESide2D {
            h,
            u: c.u,
            v: c.v,
            b: c.eta() - h,
        }
    };
    (at(subcell.0), at(subcell.1))
}

/// HLL flux on hydrostatically reconstructed states in direction `m` (unit
/// normal or contravariant vector), as seen from side `a` and from side `b`:
/// `|m| F_HLL(q*_a, q*_b, m̂) + ½g(h² − h*²)(0, m)`, each with its own side's
/// depths. The mass parts are equal (conservative); at lake at rest each
/// equals the physical flux `½g h² (0, m)` of its side.
///
/// Audusse et al. (2004): `h* = max(0, η − max(B_a, B_b))` with the velocity
/// kept (zero on a side at or below `h_min`), so `hu* = h* u`: the node
/// states carry `u` and `v`, and HLL needs no division to recover them. HLL
/// gives zero, without the pressure `½g h*²`, where both sides are at or
/// below `h_min` (thin reconstructed subcell faces at a shoreline): the
/// correction then restores all of `½g h²`, and a wet side faces a wall
/// ([`wall_ram_pressure`]), which lies along `+m` from side a and along `−m`
/// from side b.
///
/// Generic over [`Lane`]: the scalar, batched and GPU kernels share it.
#[inline(always)]
pub fn hydrostatic_hll<T: Lane>(
    q_a: &SWESide2D<T>,
    q_b: &SWESide2D<T>,
    m: (T, T),
    g: f64,
    h_min: f64,
) -> (SWEState2D<T>, SWEState2D<T>) {
    let open = q_a.h.constant(0.0);
    hydrostatic_hll_with(q_a, q_b, None, q_a.h.none(), (open, open), m, g, h_min)
}

/// [`hydrostatic_hll`] for the interfaces between subcells, whose columns the
/// bed may close at both ends (`closed`, side a's subcell's and side b's
/// [`closed_share`]), and with what a 3D model's pass adds: a `head`, and
/// low-Froude momentum damping in the lanes of `low_froude`. That mask is for bed-only subcell interfaces of elements
/// whose every node is wet, where a standalone 2D run would use the DG
/// volume term; elements with a dry node keep full HLL. The faces between
/// elements take [`hydrostatic_hllc`].
///
/// With a head the mass flux dissipates the jump of the reconstructed
/// depths plus `head` (m, from side a to side b): the jump of a pressure
/// that the depths do not hold, as a head of water. The barotropic pass of
/// a 3D model hands it the depth mean of the baroclinic pressure difference
/// across the interface ([`crate::solver::rhs::MassFluxHead`]), so that the
/// dissipation lowers the jump of the whole depth-mean pressure, the one
/// the columns answer to, and not the free surface's alone. The flux stays
/// within the range of HLL's one-sided fluxes
/// ([`crate::flux::hll_flux_face_aligned_headed`]): positive depths under
/// the same step, nothing out of a dry side.
#[inline(always)]
pub fn hydrostatic_hll_with<T: Lane>(
    q_a: &SWESide2D<T>,
    q_b: &SWESide2D<T>,
    head: Option<T>,
    low_froude: T::Mask,
    closed: (T, T),
    m: (T, T),
    g: f64,
    h_min: f64,
) -> (SWEState2D<T>, SWEState2D<T>) {
    on_reconstructed_sides(q_a, q_b, closed, m, g, h_min, |a, b| {
        hll_flux_face_aligned_headed(a, b, head, low_froude, g, h_min)
    })
}

/// The flux of the faces between elements: [`hydrostatic_hll`] (with
/// the `head` of [`hydrostatic_hll_with`]) with the tangential velocity carried by the
/// water and not damped at the surface waves' speed
/// ([`crate::flux::hllc_flux_face_aligned_headed`]). The same mass flux and
/// normal momentum, to the bit.
#[inline(always)]
pub fn hydrostatic_hllc<T: Lane>(
    q_a: &SWESide2D<T>,
    q_b: &SWESide2D<T>,
    head: Option<T>,
    m: (T, T),
    g: f64,
    h_min: f64,
) -> (SWEState2D<T>, SWEState2D<T>) {
    let open = q_a.h.constant(0.0);
    on_reconstructed_sides(q_a, q_b, (open, open), m, g, h_min, |a, b| {
        hllc_flux_face_aligned_headed(a, b, head, g, h_min)
    })
}

/// The hydrostatic reconstruction of [`hydrostatic_hll`] around the flux
/// `between` two sides in face-aligned components.
#[inline(always)]
fn on_reconstructed_sides<T: Lane>(
    q_a: &SWESide2D<T>,
    q_b: &SWESide2D<T>,
    closed: (T, T),
    m: (T, T),
    g: f64,
    h_min: f64,
    between: impl Fn(HllSide<T>, HllSide<T>) -> SWEState2D<T>,
) -> (SWEState2D<T>, SWEState2D<T>) {
    let zero = m.0.constant(0.0);
    let h_min_v = m.0.constant(h_min);
    let norm = (m.0 * m.0 + m.1 * m.1).sqrt();
    let inv_norm = m.0.constant(1.0) / norm;
    let (nx, ny) = (m.0 * inv_norm, m.1 * inv_norm);
    let b_face = q_a.b.max(q_b.b);
    let side = |q: &SWESide2D<T>| {
        let h_star = (q.h + q.b - b_face).max(zero);
        let wet = q.h.greater_than(h_min_v);
        let (u, v) = (T::select(wet, q.u, zero), T::select(wet, q.v, zero));
        let (un, ut) = (u * nx + v * ny, -u * ny + v * nx);
        let (hun, hut) = (h_star * un, h_star * ut);
        let star_wet = h_star.greater_than(h_min_v);
        HllSide {
            h: h_star,
            hun,
            hut,
            un: T::select(star_wet, un, zero),
            ut: T::select(star_wet, ut, zero),
        }
    };
    let (a, b) = (side(q_a), side(q_b));
    let rotated = rotate_from_normal(&between(a, b), nx, ny);
    let flux = SWEState2D {
        h: norm * rotated.h,
        hu: norm * rotated.hu,
        hv: norm * rotated.hv,
    };
    // Pressure as in F(q)·m = F#(q, q)·m: all of it where HLL is dry
    let hll_dry = a.h.at_most(h_min_v) & b.h.at_most(h_min_v);
    let (h_star_a, h_star_b) = (T::select(hll_dry, zero, a.h), T::select(hll_dry, zero, b.h));
    // (zero unless a side is dry or closed: two divisions and a square root
    // per side that most faces do not need)
    let shut = closed.0.max(closed.1).greater_than(zero);
    let (wall_a, wall_b) = if T::any(hll_dry | shut) {
        let wall = |q: &SWESide2D<T>, closed: T, towards: f64| {
            let un = q.u.constant(towards) * (q.u * nx + q.v * ny);
            let sill = b_face - (q.h + q.b);
            let ram = wall_ram_pressure(q.h, un, sill, hll_dry, closed, g);
            T::select(q.h.greater_than(h_min_v), ram, zero)
        };
        (wall(q_a, closed.0, 1.0), wall(q_b, closed.1, -1.0))
    } else {
        (zero, zero)
    };
    let half_g = m.0.constant(0.5 * g);
    let dp_a = half_g * (q_a.h * q_a.h - h_star_a * h_star_a) + wall_a;
    let dp_b = half_g * (q_b.h * q_b.h - h_star_b * h_star_b) + wall_b;
    (
        SWEState2D {
            h: flux.h + zero,
            hu: flux.hu + dp_a * m.0,
            hv: flux.hv + dp_a * m.1,
        },
        SWEState2D {
            h: flux.h + zero,
            hu: flux.hu + dp_b * m.0,
            hv: flux.hv + dp_b * m.1,
        },
    )
}

/// Switches of the P1.3 probes (`simulation_3d`'s tests; nothing outside the
/// tests is built with them): which piece of the 2D wet/dry kernel's mass
/// flux a mode of the 3D rest state needs.
#[cfg(test)]
pub(crate) mod probe {
    use super::SWESide2D;
    use crate::types::Lane;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    const ONE: u64 = 0x3FF0_0000_0000_0000;
    /// The share kept of the dissipative part of the mass flux (the
    /// hydrostatic HLL flux less the central flux of its two reconstructed
    /// sides) on the subcell interfaces.
    pub(crate) static SUBCELL_DISSIPATION: AtomicU64 = AtomicU64::new(ONE);
    /// The same at the faces between elements.
    pub(crate) static FACE_DISSIPATION: AtomicU64 = AtomicU64::new(ONE);
    /// Whether the subcells reconstruct the velocity (else its node value
    /// at both faces of a subcell).
    pub(crate) static VELOCITY_SLOPES: AtomicBool = AtomicBool::new(true);
    /// Whether the subcell interfaces' mass flux, and their momentum flux,
    /// take the reconstructed velocity (else the two nodes').
    pub(crate) static MASS_VELOCITY_SLOPES: AtomicBool = AtomicBool::new(true);
    pub(crate) static MOMENTUM_VELOCITY_SLOPES: AtomicBool = AtomicBool::new(true);

    /// The interface fluxes `(f_a, f_b)` of the reconstructed sides, with
    /// the mass or the momentum part replaced by that of `nodal` (the same
    /// sides with the two nodes' velocities) where its switch is off.
    #[inline(always)]
    pub(crate) fn node_velocities<T: Lane>(
        fluxes: (crate::solver::SWEState2D<T>, crate::solver::SWEState2D<T>),
        sides: (&SWESide2D<T>, &SWESide2D<T>),
        velocities: ((T, T), (T, T)),
        m: (T, T),
        g: f64,
        h_min: f64,
    ) -> (crate::solver::SWEState2D<T>, crate::solver::SWEState2D<T>) {
        let (mass, momentum) = (
            MASS_VELOCITY_SLOPES.load(Ordering::Relaxed),
            MOMENTUM_VELOCITY_SLOPES.load(Ordering::Relaxed),
        );
        if mass && momentum {
            return fluxes;
        }
        let (mut q_a, mut q_b) = (*sides.0, *sides.1);
        ((q_a.u, q_a.v), (q_b.u, q_b.v)) = velocities;
        let (n_a, n_b) = super::hydrostatic_hll(&q_a, &q_b, m, g, h_min);
        let (mut f_a, mut f_b) = fluxes;
        if !mass {
            (f_a.h, f_b.h) = (n_a.h, n_b.h);
        }
        if !momentum {
            (f_a.hu, f_a.hv, f_b.hu, f_b.hv) = (n_a.hu, n_a.hv, n_b.hu, n_b.hv);
        }
        (f_a, f_b)
    }

    /// The share kept of the linear momentum damping about rest. With
    /// low-Froude damping there is no linear term to take back.
    pub(crate) static SUBCELL_MOMENTUM_DISSIPATION: AtomicU64 = AtomicU64::new(ONE);
    /// Whether the subcells reconstruct the free surface (else the depth's
    /// slope is that of the bed alone and the free surface the node's at
    /// both faces, as [`super::reconstruct_subcell_bed`]'s; the velocity is
    /// still reconstructed).
    pub(crate) static SURFACE_SLOPES: AtomicBool = AtomicBool::new(true);

    /// The momentum fluxes `f_a`, `f_b` of [`super::hydrostatic_hll`] with
    /// `share` of their dissipative part, as it is about rest.
    #[inline(always)]
    pub(crate) fn momentum_dissipation<T: Lane>(
        share: f64,
        low_froude: T::Mask,
        q_a: &SWESide2D<T>,
        q_b: &SWESide2D<T>,
        m: (T, T),
        g: f64,
        h_min: f64,
        f_a: &mut crate::solver::SWEState2D<T>,
        f_b: &mut crate::solver::SWEState2D<T>,
    ) {
        if share == 1.0 {
            return;
        }
        let zero = m.0.constant(0.0);
        let h_min = m.0.constant(h_min);
        let b_face = q_a.b.max(q_b.b);
        let side = |q: &SWESide2D<T>| {
            let h_star = (q.h + q.b - b_face).max(zero);
            let wet = q.h.greater_than(h_min) & h_star.greater_than(h_min);
            (
                h_star,
                h_star * T::select(wet, q.u, zero),
                h_star * T::select(wet, q.v, zero),
            )
        };
        let ((h_a, hu_a, hv_a), (h_b, hu_b, hv_b)) = (side(q_a), side(q_b));
        let dry = h_a.at_most(h_min) & h_b.at_most(h_min);
        let norm = (m.0 * m.0 + m.1 * m.1).sqrt();
        let c = (m.0.constant(g) * h_a.max(h_b)).sqrt();
        // The flux has −½ c |m| (U_b − U_a): give (1 − share) of it back
        let back = T::select(
            dry | low_froude,
            zero,
            m.0.constant(0.5 * (1.0 - share)) * c * norm,
        );
        let (du, dv) = (back * (hu_b - hu_a), back * (hv_b - hv_a));
        f_a.hu = f_a.hu + du;
        f_a.hv = f_a.hv + dv;
        f_b.hu = f_b.hu + du;
        f_b.hv = f_b.hv + dv;
    }

    /// The switch as a number.
    pub(crate) fn share(switch: &AtomicU64) -> f64 {
        f64::from_bits(switch.load(Ordering::Relaxed))
    }

    /// The mass flux `hll` of [`super::hydrostatic_hll`] between `q_a` and
    /// `q_b` along `m`, with `share` of its dissipative part: the central
    /// part is `|m| ½(h*_a uₙ_a + h*_b uₙ_b)` of the hydrostatically
    /// reconstructed sides.
    #[inline(always)]
    pub(crate) fn mass_flux<T: Lane>(
        share: f64,
        q_a: &SWESide2D<T>,
        q_b: &SWESide2D<T>,
        m: (T, T),
        h_min: f64,
        hll: T,
    ) -> T {
        if share == 1.0 {
            return hll;
        }
        let zero = m.0.constant(0.0);
        let h_min = m.0.constant(h_min);
        let b_face = q_a.b.max(q_b.b);
        let side = |q: &SWESide2D<T>| {
            let h_star = (q.h + q.b - b_face).max(zero);
            let wet = q.h.greater_than(h_min) & h_star.greater_than(h_min);
            (h_star, h_star * T::select(wet, q.u * m.0 + q.v * m.1, zero))
        };
        let ((h_a, flux_a), (h_b, flux_b)) = (side(q_a), side(q_b));
        let dry = h_a.at_most(h_min) & h_b.at_most(h_min);
        let central = T::select(dry, zero, m.0.constant(0.5) * (flux_a + flux_b));
        central + m.0.constant(share) * (hll - central)
    }
}

/// Interface flux of a split form.
#[derive(Clone, Copy, Debug, PartialEq)]
enum SurfaceFlux {
    /// Wintermeyer flux plus the bed interface term
    EntropyConservative,
    /// The same plus Lax–Friedrichs dissipation in entropy variables
    EntropyStable,
    /// HLL on hydrostatically reconstructed states (wet/dry)
    HydrostaticHll,
}

/// Per-thread scratch space for [`SplitFormSWE2D::element_rhs`].
pub(super) struct SplitFormWorkspace {
    /// Node states (with bed and velocity) of the current element
    nodes: Vec<SWENodeState2D>,
    /// RHS accumulator of the current element, times J (divided out at the end)
    rhs: Vec<SWEState2D>,
    /// Contravariant vector of the current line's direction (J∇r on r-lines,
    /// J∇s on s-lines) at each node of the line
    metric: Vec<(f64, f64)>,
    /// Subcell interface metrics of the current line (`n_1d + 1` values):
    /// `interfaces[a]` is the direction between subcells `a − 1` and `a`, the
    /// node metrics at the two line ends
    interfaces: Vec<(f64, f64)>,
    /// Reconstructed (left, right) face states of the subcells of one line
    faces: Vec<(SWESide2D, SWESide2D)>,
    /// Per face node (`face · n_1d + fi`): the first interior node of the
    /// neighbour element on the GLL line through it, and its distance from
    /// the face in this element's reference coordinate (`None` at boundaries)
    outer: Vec<Option<(SWENodeState2D, f64)>>,
    /// The RHS (`[h, hu, hv]`, volume and surface terms) of a chunk of
    /// elements, element `j` of the chunk from `j · n_nodes`
    /// ([`SplitFormSWE2D::chunk_rhs`])
    #[cfg_attr(not(feature = "simd"), allow(dead_code))]
    batch: [Vec<f64>; 3],
    /// Subcell interface mass fluxes of the chunk's subcell elements,
    /// element `j` from `j · subcell_interfaces(n_1d)`
    #[cfg_attr(not(feature = "simd"), allow(dead_code))]
    batch_mass: Vec<f64>,
    /// The mass component of `F*` at the chunk's face nodes, element `j`
    /// from `j · 4 n_1d` (if asked for)
    #[cfg_attr(not(feature = "simd"), allow(dead_code))]
    batch_face_mass: Vec<f64>,
    /// Bit `j`: element `j` of the chunk took the subcell volume term
    #[cfg_attr(not(feature = "simd"), allow(dead_code))]
    batch_subcells: u64,
}

impl SplitFormWorkspace {
    pub(super) fn new(n_nodes: usize) -> Self {
        // Unused trailing capacity keeps workspaces of different threads off
        // shared cache lines (see `padded` in swe_2d.rs).
        const SLACK: usize = 4;
        fn padded<T: Clone>(n: usize, value: T) -> Vec<T> {
            let mut v = Vec::with_capacity(n + SLACK);
            v.resize(n, value);
            v
        }
        let n_1d = (n_nodes as f64).sqrt().round() as usize;
        Self {
            nodes: padded(n_nodes, SWENodeState2D::default()),
            rhs: padded(n_nodes, SWEState2D::zero()),
            metric: padded(n_1d, (0.0, 0.0)),
            interfaces: padded(n_1d + 1, (0.0, 0.0)),
            faces: padded(n_1d, Default::default()),
            outer: padded(4 * n_1d, None),
            batch: std::array::from_fn(|_| padded(ELEMENT_CHUNK * n_nodes, 0.0)),
            batch_mass: padded(ELEMENT_CHUNK * 2 * n_1d * n_1d.saturating_sub(1), 0.0),
            batch_face_mass: padded(ELEMENT_CHUNK * 4 * n_1d, 0.0),
            batch_subcells: 0,
        }
    }
}

/// Split-form operator for one RHS evaluation.
pub(super) struct SplitFormSWE2D<'a, 'c, BC: SWEBoundaryCondition2D> {
    q: &'a SWESolution2D,
    mesh: &'a Mesh2D,
    ops: &'a DGOperators2D,
    geom: &'a GeometricFactors2D,
    config: &'a SWE2DRhsConfig<'c, BC>,
    time: f64,
    surface: SurfaceFlux,
    /// `WetDry` only: subcell finite volumes in elements with a node
    /// shallower than `.0` (`subcell_depth`), and the dry-node depth `.1`
    /// (`h_dry`) of their reconstruction
    subcells: Option<(f64, f64)>,
    /// What the subcells reconstruct between the nodes
    subcell_reconstruction: SubcellReconstruction,
    /// Depth (m) that desingularizes the velocity of the interface states
    h_min: f64,
}

impl<'a, 'c, BC: SWEBoundaryCondition2D> SplitFormSWE2D<'a, 'c, BC> {
    pub(super) fn new(
        q: &'a SWESolution2D,
        mesh: &'a Mesh2D,
        ops: &'a DGOperators2D,
        geom: &'a GeometricFactors2D,
        config: &'a SWE2DRhsConfig<'c, BC>,
        time: f64,
    ) -> Self {
        let (surface, subcells) = match config.formulation {
            SWEFormulation2D::EntropyConservative => (SurfaceFlux::EntropyConservative, None),
            SWEFormulation2D::EntropyStable => (SurfaceFlux::EntropyStable, None),
            SWEFormulation2D::WetDry => (SurfaceFlux::HydrostaticHll, config.subcells()),
        };
        Self {
            q,
            mesh,
            ops,
            geom,
            config,
            time,
            surface,
            subcells,
            subcell_reconstruction: config.subcell_reconstruction,
            h_min: config.equation.h_min.meters(),
        }
    }

    /// Without the `simd` feature nothing is batched: every element is
    /// evaluated by itself in [`Self::element_rhs`].
    #[cfg(not(feature = "simd"))]
    pub(super) fn chunk_rhs(
        &self,
        _ks: &[usize],
        _ahead: &[u32],
        _faces: &[SWEState2D],
        _time_of: &dyn Fn(usize) -> f64,
        _face_mass: bool,
        _ws: &mut SplitFormWorkspace,
    ) -> u64 {
        0
    }

    /// Without the `simd` feature the interior-face fluxes come from the face
    /// pass ([`Self::edge_fluxes`]).
    #[cfg(not(feature = "simd"))]
    pub(super) fn fuses_faces(&self) -> bool {
        false
    }

    #[inline]
    fn bed(&self, k: ElementIndex, node: usize) -> f64 {
        self.config.bathymetry.map_or(0.0, |b| b.get(k, node))
    }

    /// Length of the face buffer [`Self::edge_fluxes`] fills: both sides of
    /// every edge.
    pub(super) fn face_buffer_len(&self) -> usize {
        2 * self.mesh.n_edges * self.ops.n_face_nodes
    }

    /// F* of both sides of interior edge `e`, into `out` (`2 · n_face_nodes`
    /// values): first the left element's, then the right's, each in its own
    /// face-node order and outward-normal direction. Boundary edges are left
    /// untouched (their faces are evaluated per element).
    ///
    /// One surface-flux evaluation serves both sides, so the numerical flux
    /// is computed once per face instead of once per element face, and the
    /// two sides exchange exactly opposite interface fluxes.
    pub(super) fn edge_fluxes(&self, e: usize, out: &mut [SWEState2D]) {
        let edge = &self.mesh.edges[e];
        let Some(right) = edge.right else {
            return;
        };
        let n_face_nodes = self.ops.n_face_nodes;
        let g = self.config.equation.g;
        let h_min = self.config.equation.h_min.meters();
        let (left_k, right_k) = (
            ElementIndex::new(edge.left.element),
            ElementIndex::new(right.element),
        );
        let node = |k: ElementIndex, i: usize| {
            SWENodeState2D::new(&self.q.get_state(k, i), self.bed(k, i), h_min)
        };
        let (left_out, right_out) = out.split_at_mut(n_face_nodes);
        // A parallelogram's faces are straight with a constant normal
        let left = self.geom.element_geometry(edge.left.element);
        let affine_normal = left.faces[edge.left.face].0;
        for (fi, &left_node) in self.ops.face_nodes[edge.left.face].iter().enumerate() {
            let normal = if left.affine {
                affine_normal
            } else {
                self.geom.normal(edge.left.element, edge.left.face, fi)
            };
            let rfi = n_face_nodes - 1 - fi;
            let right_node = self.ops.face_nodes[right.face][rfi];
            let head = self
                .config
                .mass_flux_head
                .map(|head| head.face(edge.left.element, edge.left.face, fi));
            let (f_left, f_right) = self.surface_flux(
                &node(left_k, left_node),
                &node(right_k, right_node),
                normal,
                g,
                head,
            );
            left_out[fi] = f_left;
            right_out[rfi] = f_right;
        }
    }

    /// Interface flux `F*` between `q_a` and `q_b` across a face with unit
    /// normal `n` pointing from a to b: `F*·n` as seen from side a, and
    /// `F*·(−n)` as seen from side b (its own outward normal).
    ///
    /// The two-point flux and the dissipation are antisymmetric under
    /// swapping the sides and the normal, so they are evaluated once. Only
    /// the bed term (and, for HLL, the hydrostatic correction) is per side.
    ///
    /// `head`: the head of the mass flux from a to b, if the run has one
    /// ([`crate::solver::rhs::MassFluxHead`]; the hydrostatic HLL flux only).
    #[inline]
    fn surface_flux(
        &self,
        q_a: &SWENodeState2D,
        q_b: &SWENodeState2D,
        n: (f64, f64),
        g: f64,
        head: Option<f64>,
    ) -> (SWEState2D, SWEState2D) {
        match self.surface {
            SurfaceFlux::HydrostaticHll => {
                let h_min = self.h_min;
                #[allow(unused_mut)]
                let (mut f_a, mut f_b) =
                    hydrostatic_hllc(&q_a.into(), &q_b.into(), head, n, g, h_min);
                #[cfg(test)]
                {
                    let share = probe::share(&probe::FACE_DISSIPATION);
                    let h_min = self.h_min;
                    f_a.h = probe::mass_flux(share, &q_a.into(), &q_b.into(), n, h_min, f_a.h);
                    f_b.h = f_a.h;
                }
                (f_a, -f_b)
            }
            surface => {
                let mut shared = wintermeyer_flux_2d(q_a, q_b, n, g);
                if surface == SurfaceFlux::EntropyStable {
                    shared = shared + entropy_stable_dissipation_2d(q_a, q_b, n, g);
                }
                let minus_n = (-n.0, -n.1);
                (
                    shared + wintermeyer_bed_interface_term_2d(q_a.h, q_a.b, q_b.b, n, g),
                    -shared + wintermeyer_bed_interface_term_2d(q_b.h, q_b.b, q_a.b, minus_n, g),
                )
            }
        }
    }

    /// Volume, bed-slope and surface terms of element `k`, written to `out`
    /// (`[h, hu, hv]`, `n_nodes` values each), with interior-face fluxes from
    /// `faces` (filled by [`Self::edge_fluxes`]). Source terms are not
    /// included. `face_mass`, if given, receives the mass component of `F*` at
    /// every face node (outward normal, `face · n_face_nodes + fi`), and
    /// `subcell_mass`, if given, the mass flux through every subcell interface
    /// ([`crate::solver::rhs::subcells`]), or NaN in all of them if the element
    /// takes the flux-differencing volume term.
    ///
    /// `batched`: the slot of the workspace's batch holding this element's
    /// terms (and mass fluxes), if [`Self::chunk_rhs`] computed them: they
    /// are copied out, the same bit for bit as evaluated here.
    pub(super) fn element_rhs(
        &self,
        k: ElementIndex,
        ws: &mut SplitFormWorkspace,
        faces: &[SWEState2D],
        out: [&mut [f64]; 3],
        mut face_mass: Option<&mut [f64]>,
        mut subcell_mass: Option<&mut [f64]>,
        batched: Option<usize>,
    ) {
        let ops = self.ops;
        let n1 = ops.n_1d;
        let n_face_nodes = ops.n_face_nodes;
        let ki = k.as_usize();
        let g = self.config.equation.g;
        let h_min = self.config.equation.h_min.meters();

        if let Some(slot) = batched {
            let n = ops.n_nodes;
            for (out, batch) in out.into_iter().zip(&ws.batch) {
                out.copy_from_slice(&batch[slot * n..(slot + 1) * n]);
            }
            if let Some(mass) = face_mass {
                let len = mass.len();
                mass.copy_from_slice(&ws.batch_face_mass[slot * len..(slot + 1) * len]);
            }
            if let Some(mass) = subcell_mass {
                if (ws.batch_subcells >> slot) & 1 == 1 {
                    let len = mass.len();
                    mass.copy_from_slice(&ws.batch_mass[slot * len..(slot + 1) * len]);
                } else {
                    mass.fill(f64::NAN);
                }
            }
            return;
        }

        for i in 0..ops.n_nodes {
            ws.nodes[i] = SWENodeState2D::new(&self.q.get_state(k, i), self.bed(k, i), h_min);
        }
        ws.rhs.fill(SWEState2D::zero());

        // 1. Volume term (times J), line by line (node ordering i = j·n1 + a,
        //    r fastest): flux differencing with the collocated bed slope, or
        //    subcell finite volumes in elements with dry nodes. Each line uses
        //    the contravariant vector of its direction at its nodes.
        let subcells = self
            .subcells
            .is_some_and(|(depth, _)| ws.nodes.iter().any(|n| n.h < depth));
        let low_froude = subcells
            && self.subcell_reconstruction.bed_alone()
            && self
                .subcells
                .is_some_and(|(_, dry)| ws.nodes.iter().all(|n| n.h >= dry));
        match (subcells, subcell_mass.as_deref_mut()) {
            (true, _) => self.outer_nodes(k, ws),
            (false, Some(mass)) => mass.fill(f64::NAN),
            _ => {}
        }
        // The lines of a subcell element that keep the flux differencing
        let deep = match self.subcells {
            Some((depth, _)) if subcells && self.subcell_reconstruction.on_shallow_lines() => {
                deep_lines(n1, |i| ws.nodes[i].h, depth)
            }
            _ => 0,
        };
        // A parallelogram has a constant metric: take it from the dense
        // per-element geometry and skip the pair averages (the Cartesian
        // split form)
        let element = self.geom.element_geometry(ki);
        let affine = element.affine;
        let (affine_r, affine_s) = element.metric.contravariant();
        for line in 0..n1 {
            let r_line = |a: usize| line * n1 + a;
            let s_line = |j: usize| j * n1 + line;
            // Line ends on faces 3/1 (r-lines) and 0/2 (s-lines); faces 2
            // and 3 list their nodes in reverse
            let (rev, fwd) = (n1 - 1 - line, line);

            for a in 0..n1 {
                ws.metric[a] = if affine {
                    affine_r
                } else {
                    self.geom.contravariant(ki, r_line(a)).0
                };
            }
            if subcells {
                let ends = [ws.outer[3 * n1 + rev], ws.outer[n1 + fwd]];
                let first = subcell_slot(n1, 0, line, 0);
                let mass = subcell_mass
                    .as_deref_mut()
                    .map(|m| &mut m[first..first + n1 - 1]);
                let head = self.config.mass_flux_head.map(|head| (head, ki, first));
                if is_deep_line(deep, n1, 0, line) {
                    self.deep_line(ws, r_line, affine, g, mass);
                } else {
                    self.line_subcells(ws, r_line, ends, affine, g, mass, head, low_froude);
                }
            } else if affine {
                self.line_volume::<true>(ws, r_line, affine_r, g);
            } else {
                self.line_volume::<false>(ws, r_line, affine_r, g);
            }

            for j in 0..n1 {
                ws.metric[j] = if affine {
                    affine_s
                } else {
                    self.geom.contravariant(ki, s_line(j)).1
                };
            }
            if subcells {
                let ends = [ws.outer[fwd], ws.outer[2 * n1 + rev]];
                let first = subcell_slot(n1, 1, line, 0);
                let mass = subcell_mass
                    .as_deref_mut()
                    .map(|m| &mut m[first..first + n1 - 1]);
                let head = self.config.mass_flux_head.map(|head| (head, ki, first));
                if is_deep_line(deep, n1, 1, line) {
                    self.deep_line(ws, s_line, affine, g, mass);
                } else {
                    self.line_subcells(ws, s_line, ends, affine, g, mass, head, low_froude);
                }
            } else if affine {
                self.line_volume::<true>(ws, s_line, affine_s, g);
            } else {
                self.line_volume::<false>(ws, s_line, affine_s, g);
            }
        }

        // 2. Surface terms (times J): LIFT sJ (F(q⁻)·n − F*). For GLL
        //    collocation LIFT only couples a face node to itself. F* of
        //    interior faces comes from the face pass (`edge_fluxes`), once per
        //    face for both sides.
        for face in 0..4 {
            let edge_index = self.mesh.element_edges[ki][face];
            let edge = &self.mesh.edges[edge_index];
            // This side's slots in the face buffer, if the face is interior
            let slots = edge.right.map(|_| {
                let side = usize::from(edge.left.element != ki || edge.left.face != face);
                &faces[(2 * edge_index + side) * n_face_nodes..][..n_face_nodes]
            });

            for (fi, &node) in ops.face_nodes[face].iter().enumerate() {
                let (normal, scale) = if affine {
                    element.faces[face]
                } else {
                    (
                        self.geom.normal(ki, face, fi),
                        self.geom.surface_jacobian(ki, face, fi),
                    )
                };
                let q_int = ws.nodes[node];
                let f_star = match slots {
                    Some(slots) => slots[fi],
                    None => self.boundary_flux(k, face, node, &q_int, normal, self.time),
                };
                if let Some(face_mass) = face_mass.as_deref_mut() {
                    face_mass[face * n_face_nodes + fi] = f_star.h;
                }
                let flux_diff = wintermeyer_flux_2d(&q_int, &q_int, normal, g) - f_star;

                ws.rhs[node] = ws.rhs[node] + (scale * ops.lift[face][(node, fi)]) * flux_diff;
            }
        }

        let [out_h, out_hu, out_hv] = out;
        for (i, r) in ws.rhs.iter().enumerate() {
            let j_inv = if affine {
                element.metric.det_j_inv
            } else {
                self.geom.jacobian_inv(ki, i)
            };
            out_h[i] = j_inv * r.h;
            out_hu[i] = j_inv * r.hu;
            out_hv[i] = j_inv * r.hv;
        }
    }

    /// Accumulate (times J) the flux-differencing volume term with the bed
    /// slope along one line of nodes `idx(0..n1)`,
    ///
    /// ```text
    /// −Σ_c 2 D_ac F#(q_a, q_c)·{{Ja}}_ac − g h_a Σ_c D_ac B_c {{Ja}}_ac (0, 1, 1)
    /// ```
    ///
    /// with `Ja` the contravariant vector of the line direction
    /// ([`SplitFormWorkspace::metric`]) and `{{Ja}}_ac = ½(Ja_a + Ja_c)`
    /// (Wintermeyer et al. 2017, curvilinear form). At lake at rest the two
    /// terms leave `½g h_a η₀ (D Ja)_a`, which cancels between the r- and
    /// s-lines by the discrete metric identities; on affine elements `Ja` is
    /// constant and this is the Cartesian split form.
    ///
    /// `F#` is symmetric in its states (and `{{Ja}}` in its nodes), so each
    /// pair is evaluated once and applied to both ends.
    ///
    /// `AFFINE`: the metric is constant along the line (a parallelogram,
    /// [`SplitFormWorkspace::metric`] filled with one value), so the averages
    /// are skipped.
    #[inline]
    fn line_volume<const AFFINE: bool>(
        &self,
        ws: &mut SplitFormWorkspace,
        idx: impl Fn(usize) -> usize,
        affine_metric: (f64, f64),
        g: f64,
    ) {
        let n1 = self.ops.n_1d;
        let d1 = &self.ops.dr_1d_row_major;
        for a in 0..n1 {
            let ia = idx(a);
            let q_a = ws.nodes[ia];
            let m_a = if AFFINE { affine_metric } else { ws.metric[a] };

            // Diagonal pair F#(q_a, q_a) = F(q_a); D_aa ≠ 0 only at line ends
            let mut acc = (2.0 * d1[a * n1 + a]) * wintermeyer_flux_2d(&q_a, &q_a, m_a, g);
            for c in (a + 1)..n1 {
                let ic = idx(c);
                let m = if AFFINE {
                    m_a
                } else {
                    let m_c = ws.metric[c];
                    (0.5 * (m_a.0 + m_c.0), 0.5 * (m_a.1 + m_c.1))
                };
                let f = wintermeyer_flux_2d(&q_a, &ws.nodes[ic], m, g);
                acc = acc + (2.0 * d1[a * n1 + c]) * f;
                ws.rhs[ic] = ws.rhs[ic] - (2.0 * d1[c * n1 + a]) * f;
            }

            if self.config.bathymetry.is_some() {
                // g h_a Σ_c D_ac {{Ja}}_ac B_c = ½g h_a [Ja_a (D B)_a + (D (Ja B))_a]
                let (mut db, mut db_x, mut db_y) = (0.0, 0.0, 0.0);
                for c in 0..n1 {
                    let d_b = d1[a * n1 + c] * ws.nodes[idx(c)].b;
                    db += d_b;
                    if !AFFINE {
                        db_x += d_b * ws.metric[c].0;
                        db_y += d_b * ws.metric[c].1;
                    }
                }
                let (db_x, db_y) = if AFFINE {
                    (db * m_a.0, db * m_a.1)
                } else {
                    (0.5 * (db * m_a.0 + db_x), 0.5 * (db * m_a.1 + db_y))
                };
                let force = g * q_a.h;
                acc = acc + SWEState2D::new(0.0, force * db_x, force * db_y);
            }

            ws.rhs[ia] = ws.rhs[ia] - acc;
        }
    }

    /// Accumulate (times J) the subcell finite-volume update along one line of
    /// nodes `idx(0..n1)`:
    ///
    /// ```text
    /// J dq_a/dt = −(F̂_{a,a+1} − F̂_{a−1,a} − S_a) / w_a
    /// S_a       = −½g (h_a,L + h_a,R)(B_a,R − B_a,L) (0, m̄_a)
    ///             + ¼g [(h_a,R + h_a)(B_a − B_a,R) + (h_a,L + h_a)(B_a − B_a,L)]
    ///               (0, m_{a,a+1} − m_{a−1,a})
    /// ```
    ///
    /// with the hydrostatic HLL flux on the reconstructed subcell face states
    /// at the subcell interfaces, and the physical flux `F(q)·Ja` at the two
    /// ends, which the surface term then replaces by `F*`. See
    /// [`reconstruct_subcell`] for the face states.
    ///
    /// **Metrics.** Interface `(a, a+1)` has the direction
    /// `m_{a,a+1} = Σ_{k≤a} Σ_{l>a} 2 Q_kl {{Ja}}_kl` (`Q = W D`), the metric
    /// under which the flux-differencing volume term telescopes into subcell
    /// fluxes (Fisher et al. 2013; Hennemann et al. 2021 on curvilinear
    /// meshes); the line ends use `Ja` of the end nodes. Then
    /// `m_{a,a+1} − m_{a−1,a} = w_a (D Ja)_a`, so a uniform state is preserved
    /// by the discrete metric identities. On affine elements every `m` is `Ja`.
    ///
    /// **Bed term.** `m̄_a` is the mean of the subcell's two interface
    /// metrics. The second term vanishes on affine elements and on a flat bed
    /// (so momentum stays conserved there). At lake at rest it equals
    /// `¼g(h_L² + h_R² − 2h_a²)(m_{a,a+1} − m_{a−1,a})` (wet: `h + B = η₀` at
    /// the node and its faces; dry: all depths zero), which turns the metric
    /// part of the pressure difference, `¼g(h_L² + h_R²)(m_{a,a+1} −
    /// m_{a−1,a})`, into `½g h_a²(m_{a,a+1} − m_{a−1,a})`; that cancels between
    /// the r- and s-lines of the node by the metric identities. For smooth flow
    /// it is second-order small (a bed difference times a metric difference).
    ///
    /// `ends` are the outer neighbours of the two end nodes (see
    /// [`SplitFormWorkspace::outer`]); an end subcell without one (physical
    /// boundary) keeps its node state. `affine`: the metric is constant (every
    /// interface metric is `Ja`).
    ///
    /// `mass`, if given (`n₁ − 1` values), receives the mass flux `F̂_h`
    /// through each interface of the line, from node `a` to `a + 1`
    /// ([`crate::solver::rhs::subcells`]).
    ///
    /// `head`: the run's mass-flux heads, if it has them, with the element
    /// and the slot of the line's first interface
    /// ([`crate::solver::rhs::MassFluxHead::subcell`]).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn line_subcells(
        &self,
        ws: &mut SplitFormWorkspace,
        idx: impl Fn(usize) -> usize,
        ends: [Option<(SWENodeState2D, f64)>; 2],
        affine: bool,
        g: f64,
        mut mass: Option<&mut [f64]>,
        head: Option<(&super::MassFluxHead, usize, usize)>,
        low_froude: bool,
    ) {
        let n1 = self.ops.n_1d;
        let w = &self.ops.weights_1d;
        let xi = &self.ops.nodes_1d;
        // Subcells run only in the wet/dry formulation, which sets h_dry
        let h_dry = self.subcells.map_or(0.0, |(_, h_dry)| h_dry);

        // Interface metrics (the telescoping sum of the flux-differencing term)
        telescoped_interfaces(
            &self.ops.weights_1d,
            &self.ops.dr_1d_row_major,
            &ws.metric,
            affine,
            &mut ws.interfaces,
        );

        let (first, last) = (idx(0), idx(n1 - 1));
        let (q_first, q_last) = (ws.nodes[first], ws.nodes[last]);
        let (m_first, m_last) = (ws.metric[0], ws.metric[n1 - 1]);
        ws.rhs[first] =
            ws.rhs[first] + (1.0 / w[0]) * wintermeyer_flux_2d(&q_first, &q_first, m_first, g);
        ws.rhs[last] =
            ws.rhs[last] - (1.0 / w[n1 - 1]) * wintermeyer_flux_2d(&q_last, &q_last, m_last, g);

        // Face states. Subcell a spans [x_a, x_a + w_a] with x_0 = −1; the
        // end nodes sit on the element faces, where the face value is the node
        // value, and take their outer slope neighbour from the next element.
        let mut x_left = -1.0;
        for a in 0..n1 {
            let q = SWESide2D::from(&ws.nodes[idx(a)]);
            let x_right = x_left + w[a];
            let left = if a > 0 {
                Some((SWESide2D::from(&ws.nodes[idx(a - 1)]), xi[a - 1]))
            } else {
                ends[0].map(|(s, d)| (SWESide2D::from(&s), -1.0 - d))
            };
            let right = if a + 1 < n1 {
                Some((SWESide2D::from(&ws.nodes[idx(a + 1)]), xi[a + 1]))
            } else {
                ends[1].map(|(s, d)| (SWESide2D::from(&s), 1.0 + d))
            };
            ws.faces[a] = match (left, right) {
                (Some((l, x_l)), Some((r, x_r))) => {
                    let (nodes, at, faces) = ([l, q, r], [x_l, xi[a], x_r], (x_left, x_right));
                    if self.subcell_reconstruction.bed_alone() {
                        reconstruct_subcell_bed(nodes, at, faces)
                    } else {
                        reconstruct_subcell(nodes, at, faces, h_dry)
                    }
                }
                _ => (q, q),
            };
            x_left = x_right;
        }

        // What of each subcell's column the bed closes at both ends: for an
        // end node one of them is the next element's first node, past its own
        // copy there (none at a physical boundary)
        let outer = ends.map(|end| end.map(|(s, _)| SWESide2D::from(&s)));
        let closed = |a: usize| {
            let before = if a > 0 {
                Some(ws.faces[a - 1].1)
            } else {
                outer[0]
            };
            let after = if a + 1 < n1 {
                Some(ws.faces[a + 1].0)
            } else {
                outer[1]
            };
            let (left, right) = &ws.faces[a];
            before.zip(after).map_or(0.0, |(before, after)| {
                closed_share(&before, (left, right), &after, g, self.h_min)
            })
        };
        let mut closed_a = closed(0);
        for a in 0..n1 - 1 {
            let (ia, ib) = (idx(a), idx(a + 1));
            let m = ws.interfaces[a + 1];
            let closed_b = closed(a + 1);
            let (q_a, q_b) = (&ws.faces[a].1, &ws.faces[a + 1].0);
            let h_min = self.h_min;
            #[allow(unused_mut)]
            let (mut f_a, mut f_b) = hydrostatic_hll_with(
                q_a,
                q_b,
                head.map(|(head, k, first)| head.subcell(k, first + a)),
                low_froude,
                (closed_a, closed_b),
                m,
                g,
                h_min,
            );
            closed_a = closed_b;
            #[cfg(test)]
            {
                let h_min = self.h_min;
                let (q_a, q_b) = (&ws.faces[a].1, &ws.faces[a + 1].0);
                let (n_a, n_b) = (&ws.nodes[ia], &ws.nodes[ib]);
                let velocities = ((n_a.u, n_a.v), (n_b.u, n_b.v));
                if !self.subcell_reconstruction.bed_alone() {
                    (f_a, f_b) =
                        probe::node_velocities((f_a, f_b), (q_a, q_b), velocities, m, g, h_min);
                }
                let share = probe::share(&probe::SUBCELL_MOMENTUM_DISSIPATION);
                probe::momentum_dissipation(
                    share, low_froude, q_a, q_b, m, g, h_min, &mut f_a, &mut f_b,
                );
                let share = probe::share(&probe::SUBCELL_DISSIPATION);
                f_a.h = probe::mass_flux(share, q_a, q_b, m, h_min, f_a.h);
                f_b.h = f_a.h;
            }
            if let Some(mass) = mass.as_deref_mut() {
                mass[a] = f_a.h;
            }
            ws.rhs[ia] = ws.rhs[ia] - (1.0 / w[a]) * f_a;
            ws.rhs[ib] = ws.rhs[ib] + (1.0 / w[a + 1]) * f_b;
        }

        // Bed-slope term, zero in subcells without a slope (B_L = B_R), and
        // the metric balance term, zero on affine elements
        for (a, ((left, right), w_a)) in ws.faces.iter().zip(w).enumerate() {
            let ia = idx(a);
            let bed = -0.5 * g * (left.h + right.h) * (right.b - left.b) / w_a;
            let (force_x, force_y) = if affine {
                let m = ws.metric[0];
                (bed * m.0, bed * m.1)
            } else {
                let (m_l, m_r) = (ws.interfaces[a], ws.interfaces[a + 1]);
                let (h_a, b_a) = (ws.nodes[ia].h, ws.nodes[ia].b);
                let metric = 0.25
                    * g
                    * ((right.h + h_a) * (b_a - right.b) + (left.h + h_a) * (b_a - left.b))
                    / w_a;
                (
                    bed * 0.5 * (m_l.0 + m_r.0) + metric * (m_r.0 - m_l.0),
                    bed * 0.5 * (m_l.1 + m_r.1) + metric * (m_r.1 - m_l.1),
                )
            };
            ws.rhs[ia] = ws.rhs[ia] + SWEState2D::new(0.0, force_x, force_y);
        }
    }

    /// The flux differencing of [`Self::line_volume`] on one line of a
    /// subcell element, where the line has no shallow node
    /// ([`SubcellReconstruction::BedOnShallowLines`],
    /// [`crate::solver::rhs::subcells::deep_lines`]); the lines across it
    /// may be on the subcells.
    ///
    /// **Metrics.** At lake at rest the flux differencing leaves
    /// `−½g h_a η₀ (D Ja)_a` at a node and the subcells
    /// `−½g h_a² (D Ja)_a` ([`Self::line_subcells`]). Either cancels between
    /// a node's two lines by the metric identities, and a node with one line
    /// of each kind would keep `−½g h_a B_a (D Ja)_a`. So the line takes the
    /// subcells' form: `+½g h_a B_a (m_{a,a+1} − m_{a−1,a}) / w_a` with the
    /// telescoped interface metrics, whose difference is `w_a (D Ja)_a`.
    /// Nothing on an affine element.
    ///
    /// **Mass.** `mass`, if given, receives the water through each cut
    /// between adjacent nodes, as from [`Self::line_subcells`]: every pair
    /// `(a, b)` moves `2 w_a D_ab F#_h` through the cuts from `a` to `b − 1`
    /// ([`add_pair_fluxes`]). Their divergence is this line's update of `h`
    /// node by node, so a 3D model's layers carry the same water.
    #[inline]
    fn deep_line(
        &self,
        ws: &mut SplitFormWorkspace,
        idx: impl Fn(usize) -> usize,
        affine: bool,
        g: f64,
        mass: Option<&mut [f64]>,
    ) {
        let w = &self.ops.weights_1d;
        let d1 = &self.ops.dr_1d_row_major;
        if affine {
            self.line_volume::<true>(ws, &idx, ws.metric[0], g);
        } else {
            self.line_volume::<false>(ws, &idx, ws.metric[0], g);
            telescoped_interfaces(w, d1, &ws.metric, false, &mut ws.interfaces);
            for (a, w_a) in w.iter().enumerate() {
                let i = idx(a);
                let (l, r) = (ws.interfaces[a], ws.interfaces[a + 1]);
                let c = 0.5 * g * ws.nodes[i].h * ws.nodes[i].b / w_a;
                ws.rhs[i].hu += c * (r.0 - l.0);
                ws.rhs[i].hv += c * (r.1 - l.1);
            }
        }
        if let Some(mass) = mass {
            mass.fill(0.0);
            let pair = |a: usize, b: usize| {
                let (l, r) = (ws.metric[a], ws.metric[b]);
                let m = (0.5 * (l.0 + r.0), 0.5 * (l.1 + r.1));
                wintermeyer_flux_2d(&ws.nodes[idx(a)], &ws.nodes[idx(b)], m, g).h
            };
            add_pair_fluxes(w, d1, pair, mass);
        }
    }

    /// Fill [`SplitFormWorkspace::outer`] for element `k`.
    fn outer_nodes(&self, k: ElementIndex, ws: &mut SplitFormWorkspace) {
        let n1 = self.ops.n_1d;
        for face in 0..4 {
            for fi in 0..n1 {
                ws.outer[face * n1 + fi] = self.outer_node(k, face, fi);
            }
        }
    }

    /// The outer node of face node `fi` of `face` (see
    /// [`SplitFormWorkspace::outer`]): the neighbour's first interior node on
    /// the GLL line through it and its distance from the face in this
    /// element's reference coordinate, or `None` at a boundary.
    fn outer_node(&self, k: ElementIndex, face: usize, fi: usize) -> Option<(SWENodeState2D, f64)> {
        let ops = self.ops;
        let n1 = ops.n_1d;
        let h_min = self.config.equation.h_min.meters();
        // Element height normal to a face at a face node, in physical units / 2:
        // J / sJ there (constant on a parallelogram)
        let height = |e: usize, f: usize, fi: usize, node: usize| {
            let element = self.geom.element_geometry(e);
            if element.affine {
                element.metric.det_j / element.faces[f].1
            } else {
                self.geom.jacobian(e, node) / self.geom.surface_jacobian(e, f, fi)
            }
        };
        self.mesh.neighbor(k, face).map(|nb| {
            let nb_k = ElementIndex::new(nb.element);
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
                / height(k.as_usize(), face, fi, own_node);
            let state = self.q.get_state(nb_k, inner);
            (
                SWENodeState2D::new(&state, self.bed(nb_k, inner), h_min),
                distance,
            )
        })
    }

    /// `F*` at the boundary face node `node` (state `q_int`) of `face` of
    /// element `k` at `time`, from the configured boundary condition. The
    /// boundary state takes the node's bed: no bed step at boundaries.
    fn boundary_flux(
        &self,
        k: ElementIndex,
        face: usize,
        node: usize,
        q_int: &SWENodeState2D,
        normal: (f64, f64),
        time: f64,
    ) -> SWEState2D {
        let g = self.config.equation.g;
        let h_min = self.config.equation.h_min.meters();
        let state = super::swe_2d::boundary_state(
            self.q,
            self.mesh,
            self.ops,
            self.config,
            time,
            k,
            face,
            node,
            normal,
        );
        match state {
            // State on the boundary: its physical flux F(q_b)·n
            BoundaryState::Exact(q) => {
                let q_b = SWENodeState2D::new(&q, q_int.b, h_min);
                wintermeyer_flux_2d(&q_b, &q_b, normal, g)
            }
            BoundaryState::Ghost(q) => {
                let q_ext = SWENodeState2D::new(&q, q_int.b, h_min);
                self.surface_flux(q_int, &q_ext, normal, g, None).0
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::boundary::Reflective2D;
    use crate::equations::ShallowWater2D;
    use crate::flux::{SWENodeState2D, swe_entropy_variables_2d};
    use crate::mesh::{Bathymetry2D, Mesh2D};
    use crate::operators::{DGOperators2D, GeometricFactors2D};
    use crate::solver::rhs::swe_2d::{SWE2DRhsConfig, SWEFormulation2D, compute_rhs_swe_2d};
    use crate::solver::{SWESolution2D, SWEState2D};
    use crate::types::{Depth, ElementIndex};

    const G: f64 = 9.81;
    const L: f64 = 20_000.0;
    const SPLIT_FORMS: [SWEFormulation2D; 3] = [
        SWEFormulation2D::EntropyConservative,
        SWEFormulation2D::EntropyStable,
        SWEFormulation2D::WetDry,
    ];

    #[derive(Clone, Copy, Debug)]
    enum Bed {
        /// Smooth, nodal, degree ≥ p in every element; continuous across faces
        Smooth,
        /// Cell averages: constant per element, jumps at every face
        CellAverage,
        /// Smooth plus per-node noise: rough inside elements, jumps at faces
        Rough,
    }
    const BEDS: [Bed; 3] = [Bed::Smooth, Bed::CellAverage, Bed::Rough];

    fn smooth_bed(x: f64, y: f64) -> f64 {
        let tau = 2.0 * std::f64::consts::PI / L;
        -200.0 + 150.0 * (tau * x).sin() * (tau * y).cos()
    }

    fn setup(
        order: usize,
        periodic: bool,
        bed: Bed,
    ) -> (Mesh2D, DGOperators2D, GeometricFactors2D, Bathymetry2D) {
        let mesh = if periodic {
            Mesh2D::uniform_periodic(0.0, L, 0.0, L, 12, 12)
        } else {
            Mesh2D::uniform_rectangle(0.0, L, 0.0, 0.5 * L, 8, 5)
        };
        let ops = DGOperators2D::new(order);
        let geom = GeometricFactors2D::compute(&mesh, &ops);
        let mut bathymetry = Bathymetry2D::from_function(&mesh, &ops, &geom, smooth_bed);
        match bed {
            Bed::Smooth => {}
            Bed::CellAverage => {
                for cell in bathymetry.data.chunks_exact_mut(ops.n_nodes) {
                    let mean = cell.iter().sum::<f64>() / ops.n_nodes as f64;
                    cell.fill(mean);
                }
                bathymetry.compute_gradients(&ops, &geom);
            }
            Bed::Rough => {
                let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
                for b in bathymetry.data.iter_mut() {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    *b += 30.0 * ((seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5);
                }
                bathymetry.compute_gradients(&ops, &geom);
            }
        }
        (mesh, ops, geom, bathymetry)
    }

    /// η = 0.3 m over `bathymetry`, velocity `speed`·(cos·cos, ½ sin·cos) —
    /// correlated with the bed slope so that no symmetry hides errors.
    fn state(
        mesh: &Mesh2D,
        ops: &DGOperators2D,
        bathymetry: &Bathymetry2D,
        speed: f64,
    ) -> SWESolution2D {
        let tau = 2.0 * std::f64::consts::PI / L;
        let mut q = SWESolution2D::new(mesh.n_elements, ops.n_nodes);
        for k in ElementIndex::iter(mesh.n_elements) {
            for i in 0..ops.n_nodes {
                let [x, y] = mesh.reference_to_physical(k, ops.nodes_r[i], ops.nodes_s[i]);
                let h = 0.3 - bathymetry.get(k, i);
                let u = speed * (tau * x).cos() * (tau * y).cos();
                let v = 0.5 * speed * (tau * x).sin() * (tau * y).cos();
                q.set_state(k, i, SWEState2D::from_primitives(h, u, v));
            }
        }
        q
    }

    /// Σ_k Σ_i ω_i J_ki f(k, i)
    fn integrate(
        mesh: &Mesh2D,
        ops: &DGOperators2D,
        geom: &GeometricFactors2D,
        f: impl Fn(ElementIndex, usize) -> f64,
    ) -> f64 {
        let mut total = 0.0;
        for k in ElementIndex::iter(mesh.n_elements) {
            for i in 0..ops.n_nodes {
                total += geom.mass[geom.node_index(k.as_usize(), i)] * f(k, i);
            }
        }
        total
    }

    /// Entropy rate dE/dt = ∫ w·dq/dt and the scale ∫ |w·dq/dt|.
    fn entropy_rate(
        q: &SWESolution2D,
        rhs: &SWESolution2D,
        bathymetry: &Bathymetry2D,
        mesh: &Mesh2D,
        ops: &DGOperators2D,
        geom: &GeometricFactors2D,
    ) -> (f64, f64) {
        let w_dot_rhs = |k: ElementIndex, i: usize| {
            let node = SWENodeState2D::new(&q.get_state(k, i), bathymetry.get(k, i), 1e-6);
            let w = swe_entropy_variables_2d(&node, G);
            let r = rhs.get_state(k, i);
            w.h * r.h + w.hu * r.hu + w.hv * r.hv
        };
        (
            integrate(mesh, ops, geom, w_dot_rhs),
            integrate(mesh, ops, geom, |k, i| w_dot_rhs(k, i).abs()),
        )
    }

    fn max_momentum_rate(rhs: &SWESolution2D) -> f64 {
        rhs.data[1]
            .iter()
            .chain(rhs.data[2].iter())
            .fold(0.0_f64, |m, x| m.max(x.abs()))
    }

    #[test]
    fn test_lake_at_rest_any_nodal_bathymetry() {
        // notes/review-2026-09-25.md §1.1: a collocated scheme balances only
        // deg B ≤ p/2. The split form must balance smooth high-degree,
        // cell-averaged and rough nodal beds, with periodic and reflective-wall
        // boundaries.
        let equation = ShallowWater2D::new(G);
        let bc = Reflective2D::new();
        for order in 1..=4 {
            for periodic in [true, false] {
                for bed in BEDS {
                    let (mesh, ops, geom, bathymetry) = setup(order, periodic, bed);
                    let q = state(&mesh, &ops, &bathymetry, 0.0);
                    for formulation in SPLIT_FORMS {
                        let config = SWE2DRhsConfig::new(&equation, &bc)
                            .with_formulation(formulation)
                            .with_bathymetry(&bathymetry);
                        let rhs = compute_rhs_swe_2d(&q, &mesh, &ops, &geom, &config, 0.0);

                        let max_h = rhs.data[0].iter().fold(0.0_f64, |m, x| m.max(x.abs()));
                        let max_mom = max_momentum_rate(&rhs);
                        // O(1e-12) m/s of spurious acceleration in ~300 m of water
                        assert!(
                            max_h < 1e-12 && max_mom < 1e-9,
                            "p={order}, periodic={periodic}, {bed:?}, {formulation:?}: \
                             max |dh/dt| = {max_h:.3e}, max |d(hu)/dt| = {max_mom:.3e}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_mass_conservation() {
        let equation = ShallowWater2D::new(G);
        let bc = Reflective2D::new();
        for order in 1..=3 {
            for bed in BEDS {
                let (mesh, ops, geom, bathymetry) = setup(order, true, bed);
                let q = state(&mesh, &ops, &bathymetry, 1.0);
                let mass = integrate(&mesh, &ops, &geom, |k, i| q.get_var(k, i, 0));
                for formulation in SPLIT_FORMS {
                    let config = SWE2DRhsConfig::new(&equation, &bc)
                        .with_formulation(formulation)
                        .with_bathymetry(&bathymetry);
                    let rhs = compute_rhs_swe_2d(&q, &mesh, &ops, &geom, &config, 0.0);
                    let mass_rate = integrate(&mesh, &ops, &geom, |k, i| rhs.get_var(k, i, 0));
                    assert!(
                        mass_rate.abs() / mass < 1e-14,
                        "p={order}, {bed:?}, {formulation:?}: d(mass)/dt / mass = {:.3e}",
                        mass_rate / mass
                    );
                }
            }
        }
    }

    #[test]
    fn test_entropy_conservation_and_stability() {
        // EntropyConservative: dE/dt = 0 to round-off (periodic or walls).
        // EntropyStable: dE/dt < 0. The dissipation acts on jumps of the entropy
        // variables (η, u, v), not of h, so the free surface is given element-wise
        // offsets to make the states jump across every face.
        let equation = ShallowWater2D::new(G);
        let bc = Reflective2D::new();
        for order in 1..=3 {
            for periodic in [true, false] {
                for bed in BEDS {
                    let (mesh, ops, geom, bathymetry) = setup(order, periodic, bed);
                    let mut q = state(&mesh, &ops, &bathymetry, 1.0);
                    for k in ElementIndex::iter(mesh.n_elements) {
                        let offset = 0.05 * (k.as_usize() % 3) as f64;
                        for i in 0..ops.n_nodes {
                            let s = q.get_state(k, i);
                            q.set_state(k, i, SWEState2D::new(s.h + offset, s.hu, s.hv));
                        }
                    }

                    let config = SWE2DRhsConfig::new(&equation, &bc)
                        .with_formulation(SWEFormulation2D::EntropyConservative)
                        .with_bathymetry(&bathymetry);
                    let rhs = compute_rhs_swe_2d(&q, &mesh, &ops, &geom, &config, 0.0);
                    let (rate, scale) = entropy_rate(&q, &rhs, &bathymetry, &mesh, &ops, &geom);
                    assert!(
                        rate.abs() < 1e-12 * scale,
                        "EC p={order}, periodic={periodic}, {bed:?}: \
                         dE/dt = {rate:.3e} (scale {scale:.3e})"
                    );

                    // The hydrostatic-HLL interfaces of WetDry dissipate too
                    for formulation in [SWEFormulation2D::EntropyStable, SWEFormulation2D::WetDry] {
                        let config = SWE2DRhsConfig::new(&equation, &bc)
                            .with_formulation(formulation)
                            .with_bathymetry(&bathymetry);
                        let rhs = compute_rhs_swe_2d(&q, &mesh, &ops, &geom, &config, 0.0);
                        let (rate, scale) = entropy_rate(&q, &rhs, &bathymetry, &mesh, &ops, &geom);
                        assert!(
                            rate < -1e-10 * scale,
                            "{formulation:?} p={order}, periodic={periodic}, {bed:?}: \
                             dE/dt = {rate:.3e} (scale {scale:.3e})"
                        );
                    }
                }
            }
        }
    }

    /// Periodic bed with dry islands and shoreline elements: B = −1 + 1.5
    /// cos(2πx/L) cos(2πy/L) (plus ±0.2 m per-node noise if `rough`), η = 0.3.
    fn shoreline_setup(
        order: usize,
        periodic: bool,
        rough: bool,
    ) -> (Mesh2D, DGOperators2D, GeometricFactors2D, Bathymetry2D) {
        let (mesh, ops, geom, mut bathymetry) = setup(order, periodic, Bed::Smooth);
        let tau = 2.0 * std::f64::consts::PI / L;
        let mut seed: u64 = 0x2545_f491_4f6c_dd1d;
        for k in ElementIndex::iter(mesh.n_elements) {
            for i in 0..ops.n_nodes {
                let [x, y] = mesh.reference_to_physical(k, ops.nodes_r[i], ops.nodes_s[i]);
                let mut b = -1.0 + 1.5 * (tau * x).cos() * (tau * y).cos();
                if rough {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    b += 0.4 * ((seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5);
                }
                bathymetry.data[k.as_usize() * ops.n_nodes + i] = b;
            }
        }
        bathymetry.compute_gradients(&ops, &geom);
        (mesh, ops, geom, bathymetry)
    }

    /// Lake at rest η = 0.3 over `bathymetry` (h = max(0, η − B)), plus the
    /// velocity field of [`state`] times `speed` at wet nodes.
    fn shoreline_state(
        mesh: &Mesh2D,
        ops: &DGOperators2D,
        bathymetry: &Bathymetry2D,
        speed: f64,
    ) -> SWESolution2D {
        let mut q = state(mesh, ops, bathymetry, speed);
        for k in ElementIndex::iter(mesh.n_elements) {
            for i in 0..ops.n_nodes {
                let s = q.get_state(k, i);
                let h = (0.3 - bathymetry.get(k, i)).max(0.0);
                let scale = if s.h > 0.0 { h / s.h } else { 0.0 };
                q.set_state(k, i, SWEState2D::new(h, s.hu * scale, s.hv * scale));
            }
        }
        q
    }

    /// The face pass evaluates each interior face once for both sides: the
    /// mass fluxes the two neighbours see are exactly opposite, for
    /// every split form, over shorelines and rough beds; momentum differs only
    /// by each side's own bed/hydrostatic term.
    #[test]
    fn test_face_pass_exchanges_opposite_mass_fluxes() {
        use super::SplitFormSWE2D;

        let equation = ShallowWater2D::new(G);
        let bc = Reflective2D::new();
        for formulation in SPLIT_FORMS {
            for (order, rough) in [(2, true), (3, false)] {
                let (mesh, ops, geom, bathymetry) = shoreline_setup(order, true, rough);
                let q = shoreline_state(&mesh, &ops, &bathymetry, 0.5);
                let config = SWE2DRhsConfig::new(&equation, &bc)
                    .with_formulation(formulation)
                    .with_bathymetry(&bathymetry);
                let split = SplitFormSWE2D::new(&q, &mesh, &ops, &geom, &config, 0.0);
                let nf = ops.n_face_nodes;
                let mut slots = vec![SWEState2D::zero(); 2 * nf];
                let mut nonzero = 0;
                for e in 0..mesh.n_edges {
                    split.edge_fluxes(e, &mut slots);
                    for fi in 0..nf {
                        let (left, right) = (slots[fi], slots[nf + nf - 1 - fi]);
                        // Exact equality (== also equates the +0/−0 of dry faces)
                        assert!(
                            left.h == -right.h,
                            "{formulation:?}: {} vs {}",
                            left.h,
                            right.h
                        );
                        nonzero += usize::from(left.h != 0.0);
                    }
                }
                assert!(nonzero > 0, "{formulation:?}: no flow through faces");
            }
        }
    }

    #[test]
    fn test_wet_dry_lake_at_rest_with_shorelines() {
        // Elements cut by the shoreline have dry nodes where η = B ≠ 0.3, so the
        // flux-differencing volume term is not balanced there; WetDry switches
        // them to subcell finite volumes with hydrostatic reconstruction.
        let equation = ShallowWater2D::new(G);
        let bc = Reflective2D::new();
        for order in 1..=4 {
            for periodic in [true, false] {
                for rough in [false, true] {
                    let (mesh, ops, geom, bathymetry) = shoreline_setup(order, periodic, rough);
                    let q = shoreline_state(&mesh, &ops, &bathymetry, 0.0);
                    assert!(q.h_data().contains(&0.0), "no dry nodes");

                    let config = SWE2DRhsConfig::new(&equation, &bc)
                        .with_formulation(SWEFormulation2D::WetDry)
                        .with_bathymetry(&bathymetry);
                    let rhs = compute_rhs_swe_2d(&q, &mesh, &ops, &geom, &config, 0.0);
                    let max_h = rhs.data[0].iter().fold(0.0_f64, |m, x| m.max(x.abs()));
                    let max_mom = max_momentum_rate(&rhs);
                    assert!(
                        max_h < 1e-14 && max_mom < 1e-13,
                        "p={order}, periodic={periodic}, rough={rough}: \
                         max |dh/dt| = {max_h:.3e}, max |d(hu)/dt| = {max_mom:.3e}"
                    );

                    // Negative control: the wet-only split form is not balanced
                    if !rough {
                        let config = config.with_formulation(SWEFormulation2D::EntropyStable);
                        let rhs = compute_rhs_swe_2d(&q, &mesh, &ops, &geom, &config, 0.0);
                        assert!(max_momentum_rate(&rhs) > 1e-6, "p={order}: balanced?");
                    }
                }
            }
        }
    }

    /// The subcells that reconstruct the bed alone
    /// ([`SubcellReconstruction::Bed`]) keep what the wet/dry scheme's gates
    /// ask of the state's ([`test_wet_dry_lake_at_rest_with_shorelines`],
    /// `…_with_films_below_h_min`, `…_mass_conservation_with_dry_regions`,
    /// `…_floods_a_dry_node_below_the_water`): lake at rest across
    /// shorelines to round-off on smooth and rough beds, on parallelograms
    /// and with films under `h_min`; the mass under flow; and a dry node
    /// below the water beside it floods.
    #[test]
    fn test_bed_subcells_keep_lake_at_rest_mass_and_flood_dry_nodes() {
        use crate::solver::rhs::SubcellReconstruction;
        let bc = Reflective2D::new();
        let equation = ShallowWater2D::new(G);
        fn bed_only<'a>(
            config: SWE2DRhsConfig<'a, Reflective2D>,
        ) -> SWE2DRhsConfig<'a, Reflective2D> {
            config
                .with_formulation(SWEFormulation2D::WetDry)
                .with_subcell_reconstruction(SubcellReconstruction::Bed)
        }
        for order in 1..=4 {
            for periodic in [true, false] {
                for rough in [false, true] {
                    let (mesh, ops, geom, bathymetry) = shoreline_setup(order, periodic, rough);
                    let case = format!("p={order}, periodic={periodic}, rough={rough}");
                    let config =
                        bed_only(SWE2DRhsConfig::new(&equation, &bc)).with_bathymetry(&bathymetry);
                    // At rest
                    let q = shoreline_state(&mesh, &ops, &bathymetry, 0.0);
                    assert!(q.h_data().contains(&0.0), "no dry nodes");
                    let rhs = compute_rhs_swe_2d(&q, &mesh, &ops, &geom, &config, 0.0);
                    let max_h = rhs.data[0].iter().fold(0.0_f64, |m, x| m.max(x.abs()));
                    let max_mom = max_momentum_rate(&rhs);
                    assert!(
                        max_h < 1e-14 && max_mom < 1e-13,
                        "{case}: max |dh/dt| = {max_h:.3e}, max |d(hu)/dt| = {max_mom:.3e}"
                    );
                    // Under flow: the mass
                    let q = shoreline_state(&mesh, &ops, &bathymetry, 1.0);
                    let rhs = compute_rhs_swe_2d(&q, &mesh, &ops, &geom, &config, 0.0);
                    let rate = integrate(&mesh, &ops, &geom, |k, i| rhs.get_var(k, i, 0));
                    let scale = integrate(&mesh, &ops, &geom, |k, i| rhs.get_var(k, i, 0).abs());
                    assert!(
                        rate.abs() < 1e-14 * scale,
                        "{case}: d(mass)/dt = {rate:.3e} (scale {scale:.3e})"
                    );
                }
            }
        }
        // Films of 5 mm under h_min = 1 cm
        let shallow = ShallowWater2D::with_h_min(G, Depth::new(1e-2));
        for order in 1..=3 {
            let (mesh, ops, geom, mut bathymetry) = shoreline_setup(order, true, false);
            for b in bathymetry.data.iter_mut() {
                if (0.25..0.3).contains(b) {
                    *b = 0.3 - 5e-3;
                }
            }
            bathymetry.compute_gradients(&ops, &geom);
            let q = shoreline_state(&mesh, &ops, &bathymetry, 0.0);
            let config = bed_only(SWE2DRhsConfig::new(&shallow, &bc)).with_bathymetry(&bathymetry);
            let rhs = compute_rhs_swe_2d(&q, &mesh, &ops, &geom, &config, 0.0);
            let max_mom = max_momentum_rate(&rhs);
            assert!(max_mom < 1e-13, "p={order}: max |d(hu)/dt| = {max_mom:.3e}");
        }
        // A dry node below the water beside it floods: (bed, surface) at the
        // GLL nodes along x
        let ops = DGOperators2D::new(2);
        let cases: [(&str, &[(f64, f64)]); 2] = [
            (
                "bank | strip | sill | strip | bank",
                &[
                    (4.0, 0.0),
                    (-3.8, 0.8),
                    (0.35, 0.0),
                    (-3.8, 0.8),
                    (4.0, 0.0),
                ],
            ),
            (
                "high water | dry | low water",
                &[(-3.0, 0.8), (0.5, 0.0), (-3.0, -0.2)],
            ),
        ];
        for (name, nodes) in cases {
            let nx = (nodes.len() - 1) / (ops.n_1d - 1);
            let width = 100.0 * nx as f64;
            let mesh = Mesh2D::uniform_rectangle(0.0, width, 0.0, 100.0, nx, 1);
            let geom = GeometricFactors2D::compute(&mesh, &ops);
            let mut bathymetry = Bathymetry2D::from_function(&mesh, &ops, &geom, |_, _| 0.0);
            let mut q = SWESolution2D::new(mesh.n_elements, ops.n_nodes);
            let position = |k: ElementIndex, i: usize| {
                let [x, _] = mesh.reference_to_physical(k, ops.nodes_r[i], ops.nodes_s[i]);
                (x / width * (nodes.len() - 1) as f64).round() as usize
            };
            for k in ElementIndex::iter(mesh.n_elements) {
                for i in 0..ops.n_nodes {
                    let (b, eta) = nodes[position(k, i)];
                    bathymetry.data[k.as_usize() * ops.n_nodes + i] = b;
                    q.set_state(k, i, SWEState2D::new((eta - b).max(0.0), 0.0, 0.0));
                }
            }
            bathymetry.compute_gradients(&ops, &geom);
            let config = bed_only(SWE2DRhsConfig::new(&equation, &bc)).with_bathymetry(&bathymetry);
            let rhs = compute_rhs_swe_2d(&q, &mesh, &ops, &geom, &config, 0.0);
            let mut flooded = 0;
            for k in ElementIndex::iter(mesh.n_elements) {
                for i in 0..ops.n_nodes {
                    let at = position(k, i);
                    let (b, eta) = nodes[at];
                    let below_water = nodes
                        .iter()
                        .skip(at.saturating_sub(1))
                        .take(if at == 0 { 2 } else { 3 })
                        .any(|&(nb, n_eta)| n_eta > nb && n_eta > b);
                    if eta <= b && below_water {
                        let dh = rhs.get_var(k, i, 0);
                        assert!(dh > 1e-3, "{name}: dry node {i} of {k:?}: dh/dt = {dh:.3e}");
                        flooded += 1;
                    }
                }
            }
            assert!(flooded > 0, "{name}: no dry node below the water");
        }
    }

    /// Cost of the scalar barotropic RHS including the interface fluxes
    /// for the layers. One submerged corner in every P2 quad. Run without
    /// SIMD so both alternatives use the same scalar kernel.
    #[cfg(not(feature = "simd"))]
    #[test]
    #[ignore = "P1.3 timing on submerged shoals"]
    fn probe_shoal_cost() {
        use crate::solver::rhs::{
            SubcellReconstruction::{Bed, BedOnShallowLines},
            compute_rhs_swe_2d_mass_fluxes_into, face_mass_len, subcell_mass_len,
        };
        let mesh = Mesh2D::uniform_periodic(0.0, L, 0.0, L, 24, 24);
        let ops = DGOperators2D::new(2);
        let geom = GeometricFactors2D::compute(&mesh, &ops);
        let bed = Bathymetry2D::from_function(&mesh, &ops, &geom, |x, y| {
            let crest = |a: f64| (12.0 * std::f64::consts::PI * a / L).cos().powi(2);
            -40.0 + 38.8 * crest(x) * crest(y)
        });
        let eq = ShallowWater2D::new(G);
        let wall = Reflective2D::new();
        let q = state(&mesh, &ops, &bed, 0.25);
        let mut rhs = q.clone();
        let mut faces = vec![0.0; face_mass_len(&mesh, &ops)];
        let mut mass = vec![0.0; subcell_mass_len(&mesh, &ops)];
        let mut times = [[0.0; 9]; 2];
        for round in 0..10 {
            for i in [round % 2, 1 - round % 2] {
                let config = SWE2DRhsConfig::new(&eq, &wall)
                    .with_formulation(SWEFormulation2D::WetDry)
                    .with_bathymetry(&bed)
                    .with_subcell_depth(2.0)
                    .with_subcell_reconstruction([Bed, BedOnShallowLines][i]);
                let start = std::time::Instant::now();
                for _ in 0..100 {
                    compute_rhs_swe_2d_mass_fluxes_into(
                        &q, &mesh, &ops, &geom, &config, 0.0, &mut rhs, &mut faces, &mut mass,
                    );
                    std::hint::black_box((&rhs, &faces, &mass));
                }
                if round > 0 {
                    times[i][round - 1] =
                        1e9 * start.elapsed().as_secs_f64() / (100 * mesh.n_elements) as f64;
                }
            }
        }
        for t in &mut times {
            t.sort_by(f64::total_cmp);
        }
        println!("scalar ns/element, whole vs lines {times:.1?}");
    }

    /// One shallow vertex per distorted quad. At a node on just one of
    /// its GLL lines the two pressure terms must still balance. Under
    /// flow the fluxes given to the layers must reproduce every nodal
    /// depth rate, including the long DG pairs across several cuts.
    #[test]
    fn shallow_lines_balance_and_pass_their_water_on_distorted_quads() {
        shallow_lines_on_distorted_quads(-1.2);
    }

    /// [`shallow_lines_balance_and_pass_their_water_on_distorted_quads`]
    /// with the vertex 0.5 m above the water: the four lines of each
    /// element without a shallow node keep the flux differencing beside a
    /// dry node, and balance the two finite-volume lines through it.
    #[test]
    fn shallow_lines_balance_beside_a_dry_vertex() {
        shallow_lines_on_distorted_quads(0.8);
    }

    /// Four distorted quads round a vertex with its bed at `crest`, under a
    /// free surface at 0.3 m: the lake at rest, and the cuts' water against
    /// the nodes' depth rates under flow.
    fn shallow_lines_on_distorted_quads(crest: f64) {
        use crate::solver::SubcellReconstruction;
        for scheme in [
            SubcellReconstruction::BedOnShallowLines,
            SubcellReconstruction::StateOnShallowLines,
        ] {
            shallow_lines_of(scheme, crest);
        }
    }

    fn shallow_lines_of(scheme: crate::solver::SubcellReconstruction, crest: f64) {
        use crate::solver::rhs::subcells::deep_lines;
        use crate::solver::rhs::{
            compute_rhs_swe_2d_mass_fluxes_into, face_mass_len, subcell_divergence_element,
            subcell_mass_len,
        };
        let mut mesh = Mesh2D::uniform_rectangle(0.0, L, 0.0, L, 2, 2);
        let centre = [0.56 * L, 0.42 * L];
        let middle = mesh
            .vertices
            .iter_mut()
            .find(|v| **v == [0.5 * L, 0.5 * L])
            .unwrap();
        *middle = centre;
        let equation = ShallowWater2D::new(G);
        let bc = Reflective2D::new();
        for order in 1..=4 {
            let ops = DGOperators2D::new(order);
            let geom = GeometricFactors2D::compute(&mesh, &ops);
            assert!(!geom.is_affine());
            let bed = Bathymetry2D::from_function(&mesh, &ops, &geom, |x, y| {
                crest - 80.0 * (x - centre[0]).hypot(y - centre[1]) / L
            });
            // (no water over a bed above the surface)
            let state = |mesh: &Mesh2D, ops: &DGOperators2D, bed: &Bathymetry2D, speed: f64| {
                let mut q = state(mesh, ops, bed, speed);
                for idx in 0..q.data[0].len() {
                    if q.data[0][idx] <= 0.0 {
                        (q.data[0][idx], q.data[1][idx], q.data[2][idx]) = (0.0, 0.0, 0.0);
                    }
                }
                q
            };
            let config = SWE2DRhsConfig::new(&equation, &bc)
                .with_formulation(SWEFormulation2D::WetDry)
                .with_bathymetry(&bed)
                .with_subcell_depth(2.0)
                .with_subcell_reconstruction(scheme);
            let rest = state(&mesh, &ops, &bed, 0.0);
            // Every element has lines of both kinds
            let nn = ops.n_nodes;
            for k in 0..mesh.n_elements {
                let lines = deep_lines(ops.n_1d, |i| rest.data[0][k * nn + i], 2.0).count_ones();
                assert_eq!(lines as usize, 2 * order, "P{order}, element {k}");
            }
            let mut rhs = compute_rhs_swe_2d(&rest, &mesh, &ops, &geom, &config, 0.0);
            let moving = max_momentum_rate(&rhs);
            assert!(moving < 1e-12, "P{order}: moving at rest, {moving:.2e}");
            assert!(rhs.h_data().iter().all(|x| x.abs() < 1e-13));
            let q = state(&mesh, &ops, &bed, 0.7);
            let mut face = vec![f64::NAN; face_mass_len(&mesh, &ops)];
            let mut mass = vec![f64::NAN; subcell_mass_len(&mesh, &ops)];
            compute_rhs_swe_2d_mass_fluxes_into(
                &q, &mesh, &ops, &geom, &config, 0.0, &mut rhs, &mut face, &mut mass,
            );
            let rate = integrate(&mesh, &ops, &geom, |k, i| rhs.get_var(k, i, 0));
            let scale = integrate(&mesh, &ops, &geom, |k, i| rhs.get_var(k, i, 0).abs());
            assert!(rate.abs() < 1e-13 * scale, "P{order}: mass drift {rate}");
            let mut div = vec![0.0; nn];
            for k in 0..mesh.n_elements {
                let rows = |f: usize| &q.data[f][k * nn..(k + 1) * nn];
                assert_eq!(rows(0).iter().filter(|&&h| h < 2.0).count(), 1);
                subcell_divergence_element(
                    &ops,
                    &geom,
                    k,
                    rows(1),
                    rows(2),
                    &mass[k * (mass.len() / mesh.n_elements)..],
                    &face[k * 4 * ops.n_face_nodes..],
                    &mut div,
                );
                for (i, &d) in div.iter().enumerate() {
                    assert!(
                        (rhs.h_data()[k * nn + i] + d).abs() < 1e-13,
                        "P{order}, element {k}, node {i}"
                    );
                }
            }
        }
    }

    /// The subcells that reconstruct the bed alone
    /// ([`SubcellReconstruction::Bed`]) about lake at rest with shorelines,
    /// under a small departure of the free surface and the velocity at the
    /// wet nodes, on smooth and rough beds:
    /// - the mass flux through every subcell interface is
    ///   `½ m·(h*_a u_a + h*_b u_b) − ½ |m| √(g h*) (h*_b − h*_a)` with the
    ///   depths of [`crate::solver::rhs::subcells::interface_depths`] (their
    ///   difference is the free surface's);
    /// - the energy `½ Σ w J (h |u|² + g δη²)` changes by minus the Riemann
    ///   fluxes' leading jump terms: `½ √(g h*) g Δη²` on each subcell
    ///   interface and face, also `½ √(g h*) h* |Δu|²` on an interface in a
    ///   partially dry element and `½ √(g h*) h* Δuₙ²` on a face (its flux
    ///   does not damp the shear), and `√(g h) h uₙ²` at a wall. So
    ///   the exchange between the velocity and the free surface is skew.
    ///
    /// With the state's limited slopes ([`SubcellReconstruction::State`]) the
    /// energy's rate is not that: the control.
    #[test]
    fn test_bed_subcells_exchange_is_skew_about_rest() {
        use crate::flux::node_velocity;
        use crate::solver::rhs::subcells::{
            interface_depths, line_metric, line_node, outer_neighbour, subcell_interfaces,
            subcell_slot, telescoped_interfaces,
        };
        use crate::solver::rhs::swe_2d::{compute_rhs_swe_2d_mass_fluxes_into, face_mass_len};
        use crate::solver::rhs::{SWESide2D, SubcellReconstruction, reconstruct_subcell_bed};
        let equation = ShallowWater2D::new(G);
        let bc = Reflective2D::new();
        let h_min = equation.h_min.meters();
        for order in 1..=3 {
            for rough in [false, true] {
                let (mesh, ops, geom, bathymetry) = shoreline_setup(order, false, rough);
                let rest = shoreline_state(&mesh, &ops, &bathymetry, 0.0);
                let (nn, n1) = (ops.n_nodes, ops.n_1d);
                let n = mesh.n_elements * nn;
                let n_sub = subcell_interfaces(n1);
                // The departure: 1e-8 m at the nodes deeper than 5 cm, and
                // 1e-8 m/s at those whose neighbours along their GLL lines
                // and across their faces are that deep too (a flow towards
                // a closed interface meets the wall's ram pressure, a
                // one-sided jump term of its own)
                let deep = |idx: usize| rest.data[0][idx] > 0.05;
                let mut calm: Vec<bool> = (0..n).map(deep).collect();
                for k in 0..mesh.n_elements {
                    for dir in 0..2 {
                        for line in 0..n1 {
                            for a in 0..n1 - 1 {
                                let (i, j) = (
                                    k * nn + line_node(n1, dir, line, a),
                                    k * nn + line_node(n1, dir, line, a + 1),
                                );
                                (calm[i], calm[j]) = (calm[i] && deep(j), calm[j] && deep(i));
                            }
                        }
                    }
                }
                for edge in &mesh.edges {
                    let Some(right) = edge.right else { continue };
                    for (fi, &node) in ops.face_nodes[edge.left.face].iter().enumerate() {
                        let other = ops.face_nodes[right.face][ops.n_face_nodes - 1 - fi];
                        let (i, j) = (edge.left.element * nn + node, right.element * nn + other);
                        (calm[i], calm[j]) = (calm[i] && deep(j), calm[j] && deep(i));
                    }
                }
                let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
                let mut random = || {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
                };
                let mut q = SWESolution2D::new(mesh.n_elements, nn);
                let (mut d_eta, mut u, mut v) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
                for idx in 0..n {
                    let h = rest.data[0][idx];
                    if h > 0.05 {
                        d_eta[idx] = 1e-8 * random();
                    }
                    if calm[idx] {
                        (u[idx], v[idx]) = (1e-8 * random(), 1e-8 * random());
                    }
                    let h = h + d_eta[idx];
                    (q.data[0][idx], q.data[1][idx], q.data[2][idx]) = (h, h * u[idx], h * v[idx]);
                }
                let eta: Vec<f64> = (0..n).map(|i| q.data[0][i] + bathymetry.data[i]).collect();
                let mut depths = vec![[0.0; 2]; n_sub];
                let mut rates = [0.0; 2];
                let (mut jumps, mut sills, mut on_faces) = (0.0, 0.0, 0.0);
                for (r, reconstruction) in
                    [SubcellReconstruction::Bed, SubcellReconstruction::State]
                        .into_iter()
                        .enumerate()
                {
                    let config = SWE2DRhsConfig::new(&equation, &bc)
                        .with_formulation(SWEFormulation2D::WetDry)
                        .with_bathymetry(&bathymetry)
                        .with_subcell_depth(1.0)
                        .with_subcell_reconstruction(reconstruction);
                    let rhs_of = |q: &SWESolution2D| {
                        let mut out = SWESolution2D::new(mesh.n_elements, nn);
                        let mut face = vec![0.0; face_mass_len(&mesh, &ops)];
                        let mut mass = vec![0.0; mesh.n_elements * n_sub];
                        compute_rhs_swe_2d_mass_fluxes_into(
                            q, &mesh, &ops, &geom, &config, 0.0, &mut out, &mut face, &mut mass,
                        );
                        (out, mass)
                    };
                    let (at_rest, _) = rhs_of(&rest);
                    let (rhs, mass) = rhs_of(&q);
                    // The energy's rate, to second order in the departure
                    rates[r] = (0..n)
                        .map(|idx| {
                            let d = |f: usize| rhs.data[f][idx] - at_rest.data[f][idx];
                            geom.node_mass(idx / nn, idx % nn)
                                * (u[idx] * d(1) + v[idx] * d(2) + G * d_eta[idx] * d(0))
                        })
                        .sum();
                    if reconstruction != SubcellReconstruction::Bed {
                        continue;
                    }
                    // The subcell interfaces: the flux, and its jump terms
                    let velocity = |idx: usize| {
                        node_velocity(q.data[0][idx], q.data[1][idx], q.data[2][idx], h_min)
                    };
                    let (mut open, mut closed) = (0, 0);
                    for k in 0..mesh.n_elements {
                        if mass[k * n_sub].is_nan() {
                            continue;
                        }
                        let wet = (0..nn).all(|i| q.data[0][k * nn + i] >= config.h_dry);
                        interface_depths(
                            &mesh,
                            &ops,
                            &geom,
                            k,
                            &eta,
                            &bathymetry.data,
                            h_min,
                            &mut depths,
                        );
                        let mut metric = vec![(0.0, 0.0); n1];
                        let mut interfaces = vec![(0.0, 0.0); n1 + 1];
                        for dir in 0..2 {
                            for line in 0..n1 {
                                let affine = line_metric(&ops, &geom, k, dir, line, &mut metric);
                                telescoped_interfaces(
                                    &ops.weights_1d,
                                    &ops.dr_1d_row_major,
                                    &metric,
                                    affine,
                                    &mut interfaces,
                                );
                                // A flow towards a sill meets the share of a
                                // wall's ram pressure that the beds at both
                                // ends of its subcell close, 1 − h*/h at each
                                // (past an element's face the next element's
                                // node is that bed; the wall is at the
                                // interior end)
                                let side = |i: usize| {
                                    let (u, v) = velocity(i);
                                    let (h, b) = (q.data[0][i], bathymetry.data[i]);
                                    SWESide2D { h, u, v, b }
                                };
                                let (rev, fwd) = (n1 - 1 - line, line);
                                let outer = if dir == 0 {
                                    [(3, rev), (1, fwd)]
                                } else {
                                    [(0, fwd), (2, rev)]
                                }
                                .map(|(face, fi)| outer_neighbour(&mesh, &ops, &geom, k, face, fi));
                                for a in 0..n1 {
                                    let (xi, w) = (&ops.nodes_1d, &ops.weights_1d);
                                    let at = |a: usize| k * nn + line_node(n1, dir, line, a);
                                    let before = match a {
                                        0 => outer[0].map(|(i, d)| (i, -1.0 - d)),
                                        _ => Some((at(a - 1), xi[a - 1])),
                                    };
                                    let after = match a + 1 {
                                        b if b == n1 => outer[1].map(|(i, d)| (i, 1.0 + d)),
                                        b => Some((at(b), xi[b])),
                                    };
                                    let (Some((i, x_i)), Some((j, x_j))) = (before, after) else {
                                        continue;
                                    };
                                    let left = w[..a].iter().sum::<f64>() - 1.0;
                                    let faces = reconstruct_subcell_bed(
                                        [side(i), side(at(a)), side(j)],
                                        [x_i, xi[a], x_j],
                                        (left, left + w[a]),
                                    );
                                    let (h_l, h_r) = (faces.0.h, faces.1.h);
                                    if h_l.min(h_r) <= h_min {
                                        continue;
                                    }
                                    let past = |at: usize, end: usize| {
                                        depths[subcell_slot(n1, dir, line, at)][end]
                                    };
                                    let over = |i: usize, h: f64| {
                                        (eta[at(a)] - bathymetry.data[i]).clamp(0.0, h)
                                    };
                                    let (first, last) = (a == 0, a + 1 == n1);
                                    let past_l = if first { over(i, h_l) } else { past(a - 1, 1) };
                                    let past_r = if last { over(j, h_r) } else { past(a, 0) };
                                    let share = (1.0 - past_l / h_l) * (1.0 - past_r / h_r);
                                    let (u, v) = velocity(at(a));
                                    let ends = [(first, h_l, a, -1.0), (last, h_r, a + 1, 1.0)];
                                    for (on_face, h, at, towards) in ends {
                                        if on_face {
                                            continue;
                                        }
                                        let (mx, my) = interfaces[at];
                                        let norm = mx.hypot(my);
                                        let un = (towards * (u * mx + v * my) / norm).max(0.0);
                                        let wall =
                                            w[line] * norm * share * (G * h).sqrt() * h * un * un;
                                        sills += wall;
                                        if first || last {
                                            on_faces += wall;
                                        }
                                    }
                                }
                                for a in 0..n1 - 1 {
                                    let slot = subcell_slot(n1, dir, line, a);
                                    let (mx, my) = interfaces[a + 1];
                                    let norm = mx.hypot(my);
                                    let (i, j) = (
                                        k * nn + line_node(n1, dir, line, a),
                                        k * nn + line_node(n1, dir, line, a + 1),
                                    );
                                    let ((u_a, v_a), (u_b, v_b)) = (velocity(i), velocity(j));
                                    let [h_a, h_b] = depths[slot];
                                    let c = (G * h_a.max(h_b)).sqrt();
                                    let expected = 0.5
                                        * (h_a * (mx * u_a + my * v_a)
                                            + h_b * (mx * u_b + my * v_b))
                                        - 0.5 * norm * c * (h_b - h_a);
                                    let got = mass[k * n_sub + slot];
                                    let scale = norm * 1e-8 * (h_a.max(h_b) + c).max(1.0);
                                    assert!(
                                        (got - expected).abs() < 1e-4 * scale,
                                        "p={order}, rough={rough}, element {k} slot {slot}: the \
                                         kernel's flux {got:.6e}, the depths' {expected:.6e} \
                                         ({h_a}, {h_b})"
                                    );
                                    if h_a.max(h_b) == 0.0 {
                                        closed += 1;
                                        continue;
                                    }
                                    open += 1;
                                    // The Froude-scaled velocity jump does
                                    // work of third order in the departure.
                                    let momentum = if wet {
                                        0.0
                                    } else {
                                        (h_b * u_b - h_a * u_a) * (u_b - u_a)
                                            + (h_b * v_b - h_a * v_a) * (v_b - v_a)
                                    };
                                    jumps += ops.weights_1d[line]
                                        * norm
                                        * 0.5
                                        * c
                                        * (G * (h_b - h_a).powi(2) + momentum);
                                }
                            }
                        }
                    }
                    assert!(
                        open >= 8 && closed > 0,
                        "p={order}: {open} open, {closed} closed"
                    );
                    // The faces between elements, and the walls
                    let bed = &bathymetry.data;
                    for edge in &mesh.edges {
                        let (k, f) = (edge.left.element, edge.left.face);
                        for (fi, &node) in ops.face_nodes[f].iter().enumerate() {
                            let weight = geom.node_mass(k, node)
                                * geom.lift_scale(k, f, fi, node)
                                * ops.lift[f][(node, fi)];
                            let left = k * nn + node;
                            let (u_l, v_l) = velocity(left);
                            let Some(right) = edge.right else {
                                let (nx, ny) = geom.normal(k, f, fi);
                                let h = q.data[0][left];
                                let un = u_l * nx + v_l * ny;
                                jumps += weight * (G * h).sqrt() * h * un * un;
                                continue;
                            };
                            let other = ops.face_nodes[right.face][ops.n_face_nodes - 1 - fi];
                            let right = right.element * nn + other;
                            let (u_r, v_r) = velocity(right);
                            let b_face = bed[left].max(bed[right]);
                            let star = |idx: usize| (eta[idx] - b_face).max(0.0);
                            let (h_l, h_r) = (star(left), star(right));
                            if h_l <= h_min && h_r <= h_min {
                                continue;
                            }
                            let c = (G * 0.5 * (h_l + h_r)).sqrt();
                            let (nx, ny) = geom.normal(k, f, fi);
                            let (un_l, un_r) = (u_l * nx + v_l * ny, u_r * nx + v_r * ny);
                            let momentum = (h_r * un_r - h_l * un_l) * (un_r - un_l);
                            jumps += weight * 0.5 * c * (G * (h_r - h_l).powi(2) + momentum);
                        }
                    }
                }
                let [bed_rate, state_rate] = rates;
                println!(
                    "p={order}, rough={rough}: covered sills {sills:.3e} of {jumps:.3e}, \
                     {on_faces:.3e} at nodes on a face"
                );
                jumps += sills;
                println!(
                    "p={order}, rough={rough}: the energy's rate {bed_rate:.6e} (bed), \
                     {state_rate:.6e} (state), the jump terms {:.6e}",
                    -jumps
                );
                assert!(jumps > 0.0);
                assert!(
                    (bed_rate + jumps).abs() < 1e-5 * jumps,
                    "p={order}, rough={rough}: the energy's rate {bed_rate:.6e} is not minus \
                     the jump terms {jumps:.6e}"
                );
                // (the faces and the walls, which both share, are most of the
                // sum: the control misses by far more than the identity does)
                let missed = (bed_rate + jumps).abs().max(1e-7 * jumps);
                assert!(
                    (state_rate + jumps).abs() > 100.0 * missed,
                    "p={order}, rough={rough}: the control has the same rate {state_rate:.6e}"
                );
            }
        }
    }

    #[test]
    fn test_wet_dry_lake_at_rest_with_films_below_h_min() {
        // The HLL flux returns zero, pressure included, when both sides are
        // shallower than h_min; the hydrostatic correction must then supply
        // all of ½g h². Films of 5 mm under h_min = 1 cm make the dropped
        // pressure visible (~1e-7 m/s² before the fix).
        let equation = ShallowWater2D::with_h_min(G, Depth::new(1e-2));
        let bc = Reflective2D::new();
        for order in 1..=3 {
            let (mesh, ops, geom, mut bathymetry) = shoreline_setup(order, true, false);
            for b in bathymetry.data.iter_mut() {
                if (0.25..0.3).contains(b) {
                    *b = 0.3 - 5e-3;
                }
            }
            bathymetry.compute_gradients(&ops, &geom);
            let q = shoreline_state(&mesh, &ops, &bathymetry, 0.0);
            assert!(q.h_data().iter().any(|&h| (h - 5e-3).abs() < 1e-12));

            let config = SWE2DRhsConfig::new(&equation, &bc)
                .with_formulation(SWEFormulation2D::WetDry)
                .with_bathymetry(&bathymetry);
            let rhs = compute_rhs_swe_2d(&q, &mesh, &ops, &geom, &config, 0.0);
            let max_mom = max_momentum_rate(&rhs);
            assert!(max_mom < 1e-13, "p={order}: max |d(hu)/dt| = {max_mom:.3e}");
        }
    }

    #[test]
    fn test_wet_dry_mass_conservation_with_dry_regions() {
        let equation = ShallowWater2D::new(G);
        let bc = Reflective2D::new();
        for order in 1..=3 {
            for rough in [false, true] {
                let (mesh, ops, geom, bathymetry) = shoreline_setup(order, true, rough);
                let q = shoreline_state(&mesh, &ops, &bathymetry, 1.0);
                let mass = integrate(&mesh, &ops, &geom, |k, i| q.get_var(k, i, 0));
                let config = SWE2DRhsConfig::new(&equation, &bc)
                    .with_formulation(SWEFormulation2D::WetDry)
                    .with_bathymetry(&bathymetry);
                let rhs = compute_rhs_swe_2d(&q, &mesh, &ops, &geom, &config, 0.0);
                let mass_rate = integrate(&mesh, &ops, &geom, |k, i| rhs.get_var(k, i, 0));
                // Relative to the mass flux scale ∫|dh/dt|
                let scale = integrate(&mesh, &ops, &geom, |k, i| rhs.get_var(k, i, 0).abs());
                assert!(
                    mass_rate.abs() < 1e-14 * scale,
                    "p={order}, rough={rough}: d(mass)/dt = {mass_rate:.3e} (scale {scale:.3e}, mass {mass:.3e})"
                );
            }
        }
    }

    #[test]
    fn test_wet_dry_on_submesh_with_new_walls() {
        // A water-only submesh (Mesh2D::retain_elements) with an island cut out
        // of the middle: the new faces are walls, and the operator stays
        // conservative and well-balanced there
        use crate::mesh::BoundaryTag;
        let equation = ShallowWater2D::new(G);
        let bc = Reflective2D::new();
        let full = Mesh2D::uniform_rectangle(0.0, L, 0.0, L, 8, 8);
        let island = |k: ElementIndex| {
            let [x, y] = full.reference_to_physical(k, 0.0, 0.0);
            (0.3 * L..0.6 * L).contains(&x) && (0.4 * L..0.7 * L).contains(&y)
        };
        let (mesh, _) = full.retain_elements(|k| !island(k), BoundaryTag::Wall);
        assert!(mesh.n_elements < full.n_elements);
        let ops = DGOperators2D::new(3);
        let geom = GeometricFactors2D::compute(&mesh, &ops);
        let bathymetry = Bathymetry2D::from_function(&mesh, &ops, &geom, smooth_bed);
        let config = SWE2DRhsConfig::new(&equation, &bc)
            .with_formulation(SWEFormulation2D::WetDry)
            .with_bathymetry(&bathymetry);

        let rest = state(&mesh, &ops, &bathymetry, 0.0);
        let rhs = compute_rhs_swe_2d(&rest, &mesh, &ops, &geom, &config, 0.0);
        assert!(rhs.max_abs() < 1e-9, "lake at rest: {:.3e}", rhs.max_abs());

        let q = state(&mesh, &ops, &bathymetry, 1.0);
        let rhs = compute_rhs_swe_2d(&q, &mesh, &ops, &geom, &config, 0.0);
        let mass_rate = integrate(&mesh, &ops, &geom, |k, i| rhs.get_var(k, i, 0));
        let scale = integrate(&mesh, &ops, &geom, |k, i| rhs.get_var(k, i, 0).abs());
        assert!(
            mass_rate.abs() < 1e-14 * scale,
            "d(mass)/dt = {mass_rate:.3e} (scale {scale:.3e})"
        );
    }

    /// A dry node below the water beside it must flood. Two P2 stencils
    /// closed that interface: a wet node between a bank and the dry node
    /// (the Frøya strait, a one-node strip between land at +4 m and a sill
    /// at +0.35 m, where the sill stayed dry under 0.65 m of water while a
    /// 5 m/s jet pushed at it), and a dry node between a higher and a lower
    /// wet node. Both took the dry node's η = B for a water level, so the
    /// limited η slope set the reconstructed face to the dry node's bed.
    #[test]
    fn test_wet_dry_floods_a_dry_node_below_the_water() {
        let equation = ShallowWater2D::new(G);
        let bc = Reflective2D::new();
        let ops = DGOperators2D::new(2);
        // (bed, surface) at the GLL nodes along x, uniform in y; the surface
        // of a dry node is ignored
        let cases: [(&str, &[(f64, f64)]); 2] = [
            (
                "bank | strip | sill | strip | bank",
                &[
                    (4.0, 0.0),
                    (-3.8, 0.8),
                    (0.35, 0.0),
                    (-3.8, 0.8),
                    (4.0, 0.0),
                ],
            ),
            (
                "high water | dry | low water",
                &[(-3.0, 0.8), (0.5, 0.0), (-3.0, -0.2)],
            ),
        ];
        for (name, nodes) in cases {
            let nx = (nodes.len() - 1) / (ops.n_1d - 1);
            let width = 100.0 * nx as f64;
            let mesh = Mesh2D::uniform_rectangle(0.0, width, 0.0, 100.0, nx, 1);
            let geom = GeometricFactors2D::compute(&mesh, &ops);
            let mut bathymetry = Bathymetry2D::from_function(&mesh, &ops, &geom, |_, _| 0.0);
            let mut q = SWESolution2D::new(mesh.n_elements, ops.n_nodes);
            let position = |k: ElementIndex, i: usize| {
                let [x, _] = mesh.reference_to_physical(k, ops.nodes_r[i], ops.nodes_s[i]);
                (x / width * (nodes.len() - 1) as f64).round() as usize
            };
            for k in ElementIndex::iter(mesh.n_elements) {
                for i in 0..ops.n_nodes {
                    let (b, eta) = nodes[position(k, i)];
                    bathymetry.data[k.as_usize() * ops.n_nodes + i] = b;
                    q.set_state(k, i, SWEState2D::new((eta - b).max(0.0), 0.0, 0.0));
                }
            }
            bathymetry.compute_gradients(&ops, &geom);
            let config = SWE2DRhsConfig::new(&equation, &bc)
                .with_formulation(SWEFormulation2D::WetDry)
                .with_bathymetry(&bathymetry);
            let rhs = compute_rhs_swe_2d(&q, &mesh, &ops, &geom, &config, 0.0);
            for k in ElementIndex::iter(mesh.n_elements) {
                for i in 0..ops.n_nodes {
                    let (b, eta) = nodes[position(k, i)];
                    let below_water = nodes
                        .iter()
                        .skip(position(k, i).saturating_sub(1))
                        .take(if position(k, i) == 0 { 2 } else { 3 })
                        .any(|&(nb, n_eta)| n_eta > nb && n_eta > b);
                    if eta <= b && below_water {
                        let dh = rhs.get_var(k, i, 0);
                        assert!(dh > 1e-3, "{name}: dry node {i} of {k:?}: dh/dt = {dh:.3e}");
                    }
                }
            }
        }
    }

    /// A dry node above the water beside it takes none of it, also where that
    /// water stands against the shore and runs at it. Its face bed was the
    /// neighbour's level, which water sloping up to the shore passes
    /// (`dh/dt` = 2e-4 m/s, 0.7 m an hour, at a node 1.8 m above it).
    #[test]
    fn a_dry_node_above_the_water_beside_it_stays_dry() {
        let equation = ShallowWater2D::new(G);
        let bc = Reflective2D::new();
        let ops = DGOperators2D::new(2);
        let mesh = Mesh2D::uniform_rectangle(0.0, 1000.0, 0.0, 500.0, 2, 1);
        let geom = GeometricFactors2D::compute(&mesh, &ops);
        // (bed, surface) at the GLL nodes along x, uniform in y
        let nodes = [
            (-12.0, 0.80),
            (-9.0, 0.85),
            (-6.8, 0.95),
            (2.8, 2.8),
            (7.2, 7.2),
        ];
        let mut bathymetry = Bathymetry2D::from_function(&mesh, &ops, &geom, |_, _| 0.0);
        let mut q = SWESolution2D::new(mesh.n_elements, ops.n_nodes);
        let mut dry = Vec::new();
        for k in ElementIndex::iter(mesh.n_elements) {
            for i in 0..ops.n_nodes {
                let [x, _] = mesh.reference_to_physical(k, ops.nodes_r[i], ops.nodes_s[i]);
                let (b, eta) = nodes[(x / 250.0).round() as usize];
                bathymetry.data[k.as_usize() * ops.n_nodes + i] = b;
                q.set_state(k, i, SWEState2D::from_primitives(eta - b, 1.0, 0.0));
                if eta <= b {
                    dry.push((k, i));
                }
            }
        }
        bathymetry.compute_gradients(&ops, &geom);
        let config = SWE2DRhsConfig::new(&equation, &bc)
            .with_formulation(SWEFormulation2D::WetDry)
            .with_bathymetry(&bathymetry);
        let rhs = compute_rhs_swe_2d(&q, &mesh, &ops, &geom, &config, 0.0);
        assert_eq!(dry.len(), 6);
        for (k, i) in dry {
            assert_eq!(rhs.get_var(k, i, 0), 0.0, "node {i} of {k:?}");
        }
    }

    #[test]
    fn test_uniform_flow_flat_bottom_is_steady() {
        let equation = ShallowWater2D::new(G);
        let bc = Reflective2D::new();
        let mesh = Mesh2D::uniform_periodic(0.0, 1.0, 0.0, 1.0, 4, 4);
        let ops = DGOperators2D::new(3);
        let geom = GeometricFactors2D::compute(&mesh, &ops);
        let mut q = SWESolution2D::new(mesh.n_elements, ops.n_nodes);
        for k in ElementIndex::iter(mesh.n_elements) {
            for i in 0..ops.n_nodes {
                q.set_state(k, i, SWEState2D::from_primitives(2.0, 0.5, -0.2));
            }
        }
        for formulation in SPLIT_FORMS {
            let config = SWE2DRhsConfig::new(&equation, &bc).with_formulation(formulation);
            let rhs = compute_rhs_swe_2d(&q, &mesh, &ops, &geom, &config, 0.0);
            assert!(
                rhs.max_abs() < 1e-12,
                "{formulation:?}: {:.3e}",
                rhs.max_abs()
            );
        }
    }

    #[test]
    #[cfg(all(feature = "parallel", feature = "simd"))]
    fn test_parallel_matches_serial() {
        use crate::solver::rhs::swe_2d::compute_rhs_swe_2d_parallel;

        let equation = ShallowWater2D::new(G);
        let bc = Reflective2D::new();
        let coriolis = crate::source::CoriolisSource2D::f_plane(1.2e-4);
        for periodic in [true, false] {
            let (mesh, ops, geom, bathymetry) = setup(3, periodic, Bed::Rough);
            let q = state(&mesh, &ops, &bathymetry, 1.0);
            for formulation in SPLIT_FORMS {
                let config = SWE2DRhsConfig::new(&equation, &bc)
                    .with_formulation(formulation)
                    .with_bathymetry(&bathymetry)
                    .with_source_terms(&coriolis);
                let serial = compute_rhs_swe_2d(&q, &mesh, &ops, &geom, &config, 0.0);
                let parallel = compute_rhs_swe_2d_parallel(&q, &mesh, &ops, &geom, &config, 0.0);
                // Same kernel, same summation order: bitwise identical
                assert_eq!(
                    serial.data, parallel.data,
                    "periodic={periodic}, {formulation:?}"
                );
            }

            // Wet/dry subcells active in the shoreline elements
            let (mesh, ops, geom, bathymetry) = shoreline_setup(3, periodic, true);
            let q = shoreline_state(&mesh, &ops, &bathymetry, 1.0);
            let config = SWE2DRhsConfig::new(&equation, &bc)
                .with_formulation(SWEFormulation2D::WetDry)
                .with_bathymetry(&bathymetry)
                .with_source_terms(&coriolis);
            let serial = compute_rhs_swe_2d(&q, &mesh, &ops, &geom, &config, 0.0);
            let parallel = compute_rhs_swe_2d_parallel(&q, &mesh, &ops, &geom, &config, 0.0);
            assert_eq!(serial.data, parallel.data, "periodic={periodic}, WetDry");
        }
    }

    /// Every value of a solution as bits (NaN and the sign of zero included)
    #[cfg(feature = "simd")]
    fn bits(q: &SWESolution2D) -> Vec<u64> {
        q.data.iter().flatten().map(|x| x.to_bits()).collect()
    }

    /// The volume terms batched across elements and the face fluxes across
    /// edges (one per SIMD lane) give every element's RHS bit for bit:
    /// P1–P5 (P5 is not batched), on
    /// parallelograms, general quadrilaterals and a mesh of both (mixed
    /// batches), with and without bathymetry, with shoreline subcells in
    /// some lanes, and 35 elements (a short last batch). Also through the
    /// subset RHS of local time stepping, whose batches are arbitrary lists,
    /// and the face and subcell mass fluxes, serial and parallel.
    #[test]
    #[cfg(feature = "simd")]
    fn test_batched_kernels_are_bit_for_bit() {
        use super::batch::UNBATCHED;
        #[cfg(feature = "parallel")]
        use crate::solver::rhs::swe_2d::compute_rhs_swe_2d_parallel_mass_fluxes_into;
        use crate::solver::rhs::swe_2d::{
            compute_rhs_swe_2d_mass_fluxes_into, compute_rhs_swe_2d_subset_mass_fluxes_then,
            compute_rhs_swe_2d_subset_then, face_mass_len, subcell_mass_len,
        };

        let equation = ShallowWater2D::new(G);
        let bc = Reflective2D::new();
        let unbatched = |f: &dyn Fn() -> SWESolution2D| {
            UNBATCHED.with(|u| u.set(true));
            let q = f();
            UNBATCHED.with(|u| u.set(false));
            q
        };
        let tau = 2.0 * std::f64::consts::PI / L;
        for order in 1..=5 {
            // 0: parallelograms, 1: all distorted, 2: distorted for x > L/2
            for distortion in 0..3 {
                let mut mesh = Mesh2D::uniform_rectangle(0.0, L, 0.0, 0.5 * L, 7, 5);
                if distortion > 0 {
                    let a = 0.03 * L;
                    for v in &mut mesh.vertices {
                        let [x, y] = *v;
                        if distortion == 1 || x > 0.5 * L {
                            let (sx, sy) = ((tau * x).sin(), (2.0 * tau * y).sin());
                            *v = [x + a * sx * sy, y - 0.7 * a * sx * sy];
                        }
                    }
                }
                let ops = DGOperators2D::new(order);
                let geom = GeometricFactors2D::compute(&mesh, &ops);
                if order > 1 {
                    assert_eq!(
                        geom.is_affine(),
                        distortion == 0,
                        "P{order}, distortion {distortion}"
                    );
                }
                let mut bathymetry = Bathymetry2D::from_function(&mesh, &ops, &geom, |x, y| {
                    -1.0 + 1.5 * (tau * x).cos() * (tau * y).cos()
                });
                let mut seed: u64 = 0x2545_f491_4f6c_dd1d;
                for b in bathymetry.data.iter_mut() {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    *b += 0.4 * ((seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5);
                }
                bathymetry.compute_gradients(&ops, &geom);
                let q = shoreline_state(&mesh, &ops, &bathymetry, 1.0);
                let deep = state(&mesh, &ops, &bathymetry, 1.0);

                use crate::solver::rhs::SubcellReconstruction::*;
                for (formulation, q, with_bed, subcells) in [
                    (SWEFormulation2D::WetDry, &q, true, State),
                    (SWEFormulation2D::WetDry, &q, true, Bed),
                    (SWEFormulation2D::WetDry, &q, true, StateOnShallowLines),
                    (SWEFormulation2D::WetDry, &q, true, BedOnShallowLines),
                    (SWEFormulation2D::EntropyStable, &deep, true, State),
                    (SWEFormulation2D::EntropyConservative, &deep, false, State),
                ] {
                    let mut config = SWE2DRhsConfig::new(&equation, &bc)
                        .with_formulation(formulation)
                        .with_subcell_reconstruction(subcells);
                    if subcells.bed_alone() {
                        config = config.with_subcell_depth(1.0);
                    }
                    if subcells == StateOnShallowLines {
                        config = config.with_subcell_depth(0.3);
                    }
                    if with_bed {
                        config = config.with_bathymetry(&bathymetry);
                    }
                    let case =
                        format!("P{order}, distortion {distortion}, {formulation:?}, {subcells:?}");
                    let batched = compute_rhs_swe_2d(q, &mesh, &ops, &geom, &config, 0.0);
                    let reference =
                        unbatched(&|| compute_rhs_swe_2d(q, &mesh, &ops, &geom, &config, 0.0));
                    assert!(bits(&batched) == bits(&reference), "{case}");

                    // The face and subcell mass fluxes (from the batch of the
                    // subcell elements), serial and parallel
                    let mass_fluxes = |parallel: bool| {
                        let mut rhs = SWESolution2D::new(mesh.n_elements, ops.n_nodes);
                        let mut face = vec![0.0; face_mass_len(&mesh, &ops)];
                        let mut subcell = vec![0.0; subcell_mass_len(&mesh, &ops)];
                        if parallel {
                            #[cfg(feature = "parallel")]
                            compute_rhs_swe_2d_parallel_mass_fluxes_into(
                                q,
                                &mesh,
                                &ops,
                                &geom,
                                &config,
                                0.0,
                                &mut rhs,
                                &mut face,
                                &mut subcell,
                            );
                        } else {
                            compute_rhs_swe_2d_mass_fluxes_into(
                                q,
                                &mesh,
                                &ops,
                                &geom,
                                &config,
                                0.0,
                                &mut rhs,
                                &mut face,
                                &mut subcell,
                            );
                        }
                        let mut all = bits(&rhs);
                        all.extend(face.iter().chain(&subcell).map(|x| x.to_bits()));
                        all
                    };
                    UNBATCHED.with(|u| u.set(true));
                    let reference_fluxes = mass_fluxes(false);
                    UNBATCHED.with(|u| u.set(false));
                    assert!(
                        mass_fluxes(false) == reference_fluxes,
                        "{case}, mass fluxes"
                    );
                    if cfg!(feature = "parallel") {
                        assert!(mass_fluxes(true) == reference_fluxes, "{case}, parallel");
                    }

                    // Subset RHS over a scrambled list of most elements
                    let elements: Vec<u32> = (0..mesh.n_elements as u32)
                        .map(|k| (k * 11) % mesh.n_elements as u32)
                        .filter(|k| k % 5 != 2)
                        .collect();
                    let mut subset = SWESolution2D::new(mesh.n_elements, ops.n_nodes);
                    compute_rhs_swe_2d_subset_then(
                        q,
                        &mesh,
                        &ops,
                        &geom,
                        &config,
                        &elements,
                        &|_| 0.0,
                        &mut subset,
                        None,
                        &|_, _, _| {},
                    );
                    let n = ops.n_nodes;
                    for &k in &elements {
                        let rows = k as usize * n..(k as usize + 1) * n;
                        for (a, b) in subset.data.iter().zip(&reference.data) {
                            assert!(
                                a[rows.clone()]
                                    .iter()
                                    .zip(&b[rows.clone()])
                                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                                "{case}, subset element {k}"
                            );
                        }
                    }

                    // And its elements' mass fluxes
                    let (n_face, n_sub) = (
                        face_mass_len(&mesh, &ops) / mesh.n_elements,
                        subcell_mass_len(&mesh, &ops) / mesh.n_elements,
                    );
                    let face = std::sync::Mutex::new(vec![f64::NAN; face_mass_len(&mesh, &ops)]);
                    let subcell =
                        std::sync::Mutex::new(vec![f64::NAN; subcell_mass_len(&mesh, &ops)]);
                    let mut subset = SWESolution2D::new(mesh.n_elements, ops.n_nodes);
                    compute_rhs_swe_2d_subset_mass_fluxes_then(
                        q,
                        &mesh,
                        &ops,
                        &geom,
                        &config,
                        &elements,
                        &|_| 0.0,
                        &mut subset,
                        &|k, _, mass| {
                            face.lock().unwrap()[k * n_face..(k + 1) * n_face]
                                .copy_from_slice(mass.face);
                            subcell.lock().unwrap()[k * n_sub..(k + 1) * n_sub]
                                .copy_from_slice(mass.subcell);
                        },
                    );
                    let (face, subcell) =
                        (face.into_inner().unwrap(), subcell.into_inner().unwrap());
                    let n_rhs = 3 * mesh.n_elements * n;
                    let (ref_face, ref_subcell) =
                        reference_fluxes[n_rhs..].split_at(face_mass_len(&mesh, &ops));
                    for &k in &elements {
                        let k = k as usize;
                        let faces = k * n_face..(k + 1) * n_face;
                        let subs = k * n_sub..(k + 1) * n_sub;
                        assert!(
                            face[faces.clone()]
                                .iter()
                                .zip(&ref_face[faces])
                                .all(|(a, &b)| a.to_bits() == b),
                            "{case}, subset face mass fluxes of element {k}"
                        );
                        assert!(
                            subcell[subs.clone()]
                                .iter()
                                .zip(&ref_subcell[subs])
                                .all(|(a, &b)| a.to_bits() == b),
                            "{case}, subset subcell mass fluxes of element {k}"
                        );
                    }
                }
            }
        }
    }

    /// The batches against the per-element kernel where the gate above does
    /// not reach. Periodic pairs: faces that do not share their vertices, so
    /// that the edge's normal is not minus the right side's own and the
    /// neighbour's `sJ` not the element's (`FaceLink::shares_vertices`); on
    /// general quadrilaterals, with walls (the channel) and without. And a
    /// boundary condition that depends on time, in a subset pass that gives
    /// each element its own time, as local time stepping does.
    #[test]
    #[cfg(feature = "simd")]
    fn test_batches_are_bit_for_bit_at_periodic_faces_and_timed_boundaries() {
        use super::batch::UNBATCHED;
        use crate::boundary::{BCContext2D, SWEBoundaryCondition2D};
        use crate::solver::rhs::swe_2d::compute_rhs_swe_2d_subset_then;

        /// A ghost state that changes with time
        struct Pulsing;
        impl SWEBoundaryCondition2D for Pulsing {
            fn ghost_state(&self, ctx: &BCContext2D) -> SWEState2D {
                let q = ctx.interior_state;
                let a = 1.0 + 0.1 * (0.37 * ctx.time).sin();
                SWEState2D::new(a * q.h, -q.hu, 0.5 * a * q.hv)
            }
            fn name(&self) -> &'static str {
                "pulsing"
            }
        }

        let equation = ShallowWater2D::new(G);
        let bc = Pulsing;
        let unbatched = |f: &dyn Fn() -> SWESolution2D| {
            UNBATCHED.with(|u| u.set(true));
            let q = f();
            UNBATCHED.with(|u| u.set(false));
            q
        };
        let tau = 2.0 * std::f64::consts::PI / L;
        for order in 1..=4 {
            for (name, mut mesh) in [
                (
                    "periodic",
                    Mesh2D::uniform_periodic(0.0, L, 0.0, 0.5 * L, 7, 5),
                ),
                (
                    "channel",
                    Mesh2D::channel_periodic_x(0.0, L, 0.0, 0.5 * L, 7, 5),
                ),
            ] {
                // General quadrilaterals; the two sides of a periodic pair
                // are moved apart in shape as well
                let a = 0.03 * L;
                for v in &mut mesh.vertices {
                    let [x, y] = *v;
                    let (sx, sy) = ((0.7 * tau * x).sin(), (1.3 * tau * y).cos());
                    *v = [x + a * sx * sy, y - 0.7 * a * sx * sy];
                }
                assert!(
                    mesh.face_links
                        .iter()
                        .flatten()
                        .any(|link| !link.is_boundary() && !link.shares_vertices()),
                    "{name}: periodic pairs"
                );
                let ops = DGOperators2D::new(order);
                let geom = GeometricFactors2D::compute(&mesh, &ops);
                let bathymetry = Bathymetry2D::from_function(&mesh, &ops, &geom, |x, y| {
                    -1.0 + 1.5 * (tau * x).cos() * (tau * y).cos()
                });
                let q = shoreline_state(&mesh, &ops, &bathymetry, 1.0);
                let deep = state(&mesh, &ops, &bathymetry, 1.0);
                for (formulation, q) in [
                    (SWEFormulation2D::WetDry, &q),
                    (SWEFormulation2D::EntropyStable, &deep),
                ] {
                    let config = SWE2DRhsConfig::new(&equation, &bc)
                        .with_formulation(formulation)
                        .with_bathymetry(&bathymetry);
                    let case = format!("P{order}, {name}, {formulation:?}");
                    let rhs = || compute_rhs_swe_2d(q, &mesh, &ops, &geom, &config, 1.7);
                    assert!(bits(&rhs()) == bits(&unbatched(&rhs)), "{case}");

                    // Each element at its own time (35 elements: on this
                    // thread, so that the reference is unbatched)
                    let elements: Vec<u32> = (0..mesh.n_elements as u32)
                        .map(|k| (k * 11) % mesh.n_elements as u32)
                        .collect();
                    let subset = || {
                        let mut out = SWESolution2D::new(mesh.n_elements, ops.n_nodes);
                        compute_rhs_swe_2d_subset_then(
                            q,
                            &mesh,
                            &ops,
                            &geom,
                            &config,
                            &elements,
                            &|k| 0.3 * k as f64,
                            &mut out,
                            None,
                            &|_, _, _| {},
                        );
                        out
                    };
                    assert!(
                        bits(&subset()) == bits(&unbatched(&subset)),
                        "{case}, own times"
                    );
                }
            }
        }
    }
}
