//! Baroclinic pressure gradient in σ-coordinates, from pairwise pressure
//! differences.
//!
//! # The σ-coordinate problem
//!
//! The horizontal pressure gradient force is `F = −(1/ρ₀) ∇p|_z`. On a
//! σ-surface the chain rule gives two large terms that must cancel,
//! `∇p|_z = ∇p|_σ + gρ ∇z|_σ`, and over steep bathymetry any inconsistency in
//! their discretisations appears as a spurious force as large as the physical
//! one (Haney 1991; Mellor et al. 1994). An early discretisation — the
//! element-local derivative of `p` along σ plus `gρ∇z`, with a first-order
//! half-layer pressure — made ~1e-4 m/s² in a stratified fjord at rest.
//!
//! # Pairwise pressure differences
//!
//! Every term of the DG derivative is a pressure difference of a pair of
//! columns. With `D` the element's nodal differentiation matrix
//! (`(Dx)_ij = r_x,i (D_r)_ij + s_x,i (D_s)_ij`, the metric at node `i`),
//!
//! ```text
//!     (∂p/∂x|_z)_i ≈ Σ_j Dx_ij Δp_ij,
//! ```
//!
//! with `Δp_ij` antisymmetric, in one of two forms ([`PressureGradientForm`]).
//! `p_c(z)` is the hydrostatic pressure of column `c` at depth `z`, and `z_i`,
//! `z_j` are the depths of nodes `i`, `j` on the σ-level.
//!
//! **Constant depth** (Stelling & van Kester 1994, in a DG form):
//!
//! ```text
//!     Δp_ij = ½ [ (p_j(z_i) − p_i(z_i)) + (p_j(z_j) − p_i(z_j)) ].
//! ```
//!
//! A smooth function of the node positions, so the sum is a high-order,
//! consistent approximation of `∂p/∂x|_z` (`Σ_j Dx_ij (x_j − x_i) = 1`).
//! Where a node lies below the other column's bed (a hydrostatically
//! inconsistent pair, the discrete Haney condition), only the difference at
//! the shallower node's depth, which both columns reach, is used; first order
//! there, but balanced. In a fluid at rest with `ρ = ρ(z)` every column
//! samples the same profile, so `Δp_ij` is the difference of two
//! interpolants of one profile: zero when `ρ` is linear in `z` (constant
//! `N²`), and the interpolation error otherwise — not amplified by the slope
//! as in the σ form.
//!
//! **σ-pairs** (the σ form `∇_σp + gρ∇_σz` in flux-differencing form):
//!
//! ```text
//!     Δp_ij = (p_j(z_j) − p_i(z_i)) + ½(ρ_i + ρ_j)(z_j − z_i),
//! ```
//!
//! whose second term is `½[ρ∇z + ∇(ρz) − z∇ρ]` at the nodes, the split form
//! of `ρ∇_σz`. Exact for linear `ρ(z)` as well (the trapezoid rule of the
//! pressure along the pair); for a curved profile its error is that rule's,
//! `ρ″Δz³/12` with `Δz` the depth difference of the pair, the σ form's
//! hydrostatic inconsistency (Haney 1991; Mellor et al. 1994): a pycnocline
//! sampled by levels far apart in neighbouring columns makes a large force.
//!
//! # Energy: why σ-pairs are the default
//!
//! In the continuum the work of the pressure gradient on the flow is the
//! conversion to potential energy by the density advection, which is what
//! keeps a stratified fluid at rest stable. Discretely that needs the PGF's
//! `ρ∇z` term to be the negative adjoint of the advection of the background
//! stratification along the sloping σ-levels. Under the GLL nodes'
//! summation by parts `MD + DᵀM = B`, the σ-pairs' term is exactly that for
//! the split-form advection of
//! [`crate::solver::rhs::advective_divergence_element`]: with `ρ̄ = a + bz`,
//! the advection makes `−b·½[∇·(Qz) + Q·∇z − z∇·Q]` of the background, and
//! summed against the nodes it pairs with `½[ρ′∇z + ∇(ρ′z) − z∇ρ′]` up to
//! face terms. In terms of the total potential energy `Σ gρz H_z` the
//! horizontal exchange is exact for any `ρ`, not only about a linear
//! background: both terms are sums of `(MD)_ij {{Q}}_ij {{ρ}}_ij (z_j − z_i)`
//! with opposite signs. (The vertical half, the Hermite pressure integral
//! against the vertical advection's face values, matches only for linear
//! profiles.) The constant-depth form has no such partner: its vertical
//! interpolation of the neighbour's pressure is not the transpose of
//! anything the advection does.
//!
//! Measured over a stratified seamount at rest (`examples/seamount_3d.rs`:
//! constant `N²`, 16 × 16 P2 elements of 4 km, 20 stretched levels, bed
//! 40–400 m, `r_x0` 0.32), the growth of the round-off velocity every 6 h:
//!
//! | PGF | horizontal advection | growth per 6 h |
//! |---|---|---|
//! | constant depth | conservative `∇·(Qφ)` | × 11 (× 18 on 2 km elements) |
//! | constant depth | split form | × 5 |
//! | σ-pairs | conservative | × 3.5 |
//! | σ-pairs | split form | none (7e-11 m/s after 2 days) |
//!
//! Neither horizontal viscosity (10 m²/s), vertical viscosity (1e-2 m²/s),
//! a penalty on the layer velocities' face jumps, nor a gentler slope
//! (`r_x0` 0.08: blew up after 3 days) stopped the growth of the first row.
//!
//! Exact energy exchange is not enough on its own. Rest is stable when a
//! conserved functional has its minimum there. The split form also conserves
//! the tracer variance `Σ H_z ρ²`, and for a linear `ρ(z)` energy plus
//! `g/(2|∂_z ρ|)` times the variance is such a functional. For a curved
//! profile there is none once a σ-level crosses the pycnocline between two
//! nodes of one element, as at the cliffs of a fjord coast. There the pair's
//! chord `Δρ/Δz` is far steeper than the stratification at either node, and
//! round-off grows (e-folding ≈ 15 min on the Frøya bed, 47 min in the x–z
//! cliff of `a_pycnocline_over_a_cliff_stays_at_rest`). The cure is a
//! reference stratification (next section).
//!
//! # About a reference: the anomaly, and the advection that is its adjoint
//!
//! With a reference stratification, a horizontally uniform `T̄(z)`, `S̄(z)`
//! with the density `ρ̄(z)` of its water
//! ([`crate::physics::Hydrostatic3D::with_reference_profile`]), the force is
//! the σ-pairs force of the anomaly `ρ′ = ρ − ρ̄(z)`, `ρ̄` taken at every
//! node's own height at the stage's `η` ([`reference_density_into`]), with
//! the anomaly's pressure integrated by the trapezoid rule,
//! `p_l − p_{l+1} = ½(ρ′_l + ρ′_{l+1})(z_{l+1} − z_l)`: linear in `ρ′`
//! (the monotone cubic's slopes are not). A fluid at rest in the reference
//! feels no force at all, over any bed (Mellor et al. 1998).
//!
//! **The force's work.** The layers move their volume along the edges of a
//! graph: the pairs of nodes `(i, j)` of an element on a level, each with the
//! volume flux `Φ_ij = m_i Dx_ij·Q_i − m_j Dx_ji·Q_j` from `i` to `j`
//! (`m = wJ` the nodal mass; on a parallelogram `2 m_i Dx_ij·{{Q}}_ij`, the
//! split form's), the element faces, and the σ-surfaces between the layers
//! of a column, each with `m Ω`. Summing the force against the layer
//! transports `Q`, by parts with the layers' continuity (the pressure
//! differences of the pairs and faces become those across the σ-surfaces):
//!
//! ```text
//!     −(ρ₀/g) Σ_a m_a Q_a·F_a = Σ_edges F_ab ½(ρ′_a + ρ′_b)(z_b − z_a)
//!                             = Σ_a m_a ρ′_a (H_z w)_a,
//!     (H_z w)_a = (1/m_a) Σ_b ½ F_ab (z_b − z_a),
//! ```
//!
//! over the edges the force acts along: the pairs of an element without a
//! thin column, and the σ-surfaces of the columns that are not thin (a face
//! joins nodes at one height, where the bed is continuous). `w` is the rate
//! at which the layer's water rises relative to its node, `u·∇_σ z + Ω`, in
//! the split form and with `Ω` averaged to the layer centre by the
//! trapezoid rule's weights: the force's adjoint.
//!
//! **A depth mean, and the free surface.** Transports with a depth mean move
//! the free surface, the layers thicken by `Δσ_l ∂η/∂t`, and a layer's
//! centre rises through the reference by `(1 + σ) ∂η/∂t`: the anomaly gets
//! `Γ (1 + σ) ∂η/∂t` besides. Summing by parts as above, what is left of the
//! force's work is `−g Σ_i m_i ∂η/∂t Σ_l Δσ_l p_l`, and of the potential
//! energy's rate `g Σ_i m_i ∂η/∂t Σ_l ρ′_l H_z (1 + σ_l)`: the two cancel if
//! the pressure's mean over a column is the anomaly's first moment about
//! the bed,
//!
//! ```text
//!     Σ_l Δσ_l p_l = Σ_l Δσ_l ρ′_l (z_l − B),
//! ```
//!
//! which is the mean of the exact pressure of layers of uniform `ρ′` (the
//! layer centres are the midpoints of their σ-surfaces). The trapezoid
//! rule's mean differs from it on stretched levels, and by the mean
//! displacement's term below, so the column's pressure is shifted by the
//! difference, the same at every level: only the depth-mean force changes,
//! by a term of the size of the rule's error, and a uniform anomaly still
//! exerts none (an anomaly linear in `z` does, at second order: the moment
//! is the midpoint rule's). With it the identity holds to round-off for any
//! transports, with a depth mean or without, for the layers' rise as the
//! tangent takes it, with the reference's gradient over the layer; the
//! model's reference, at the layer centre, rises at its gradient there,
//! which is the same where a layer resolves it (gate
//! `the_reference_advection_and_the_pressure_gradient_exchange_pseudo_energy_exactly`:
//! on parallelograms and distorted elements, both metric forms, stretched
//! levels, over a cliff, with a shore element).
//!
//! **An element with a thin column** moves its layers through the GLL
//! subcell interfaces of the 2D wet/dry kernel, between two of its columns
//! that are not thin with their own transports corrected to the barotropic
//! flux ([`crate::solver::rhs::subcell_layer_fluxes`]). That flux moves the
//! stratification along the sloping levels like any other, so the interface
//! is an edge of the graph too: the reference is advected by the tangent
//! along it, and the force has the adjoint, level by level
//! (`subcell_interface_term`). An interface with a thin column on one side
//! stays outside (the wet/dry front: the 2D kernel's hydrostatic
//! reconstruction decides its flux).
//!
//! Which barotropic flux the force's depth mean is the adjoint of is
//! [`ShorePairing`]'s, by the model's
//! [`crate::physics::ShoreScheme`]. With its `State` it is the central flux
//! of the two columns' transports, `½ m·(Q̄_a + Q̄_b)`, which the 2D
//! kernel's flux of limited, reconstructed states is not; and that kernel's
//! own exchange between the depth-mean flow and the free surface is not
//! skew there, so that the free surface that answers this force does work
//! on the flow (a shore element of the Frøya coastline grew at rest). With
//! the others (the default is one) the 2D kernel's subcells are first order
//! in the departure from rest
//! ([`crate::solver::rhs::reconstruct_subcell_bed`]), their flux about rest
//! is `½ m·(h*_a ū_a + h*_b ū_b)` less the Riemann flux's jump term, with
//! the depths `h*` its hydrostatic reconstruction leaves at the interface,
//! and the force is that flux's adjoint
//! ([`ShorePairing::InterfaceDepths`]): the central exchange between the
//! depth-mean flow, the free surface and the stratification then cancels
//! term by term (`docs/stratified-rest-over-steep-beds.md`, "The shore
//! elements' barotropic exchange").
//!
//! A shore element, for the force and for the step's bound, is one the 2D
//! kernel moves on its subcells: with a column shallower than its subcell
//! depth ([`crate::solver::rhs::subcells::on_subcells`]; twice the thin
//! depth in a 3D model), thin or not. Its layers move through the subcell
//! interfaces either way, so the pairs' volume term of the force has no
//! transport to answer it there. Until
//! 2026-11-29 an element counted only with a thin column, and one whose
//! shallowest column lay between the thin depth and twice it took the
//! pairs' force: with the first-order shore flux the Frøya shore patch
//! grew at rest at every thin depth that left it such an element.
//!
//! Where the depth-mean flow has a bed of its own ("Two beds" in
//! [`crate::time::mode_split`]), the barotropic flux is over that bed, and
//! what the force has of it is read there: which elements are shore
//! elements, their lines on the pairs, and the depths `h*` with the column's
//! own depth in the shares `h*/D` they are of. The shear is the layers', and
//! its shares of a column ([`crate::solver::rhs::shear_shares`]) are over
//! their depths, as in the transports.
//!
//! **The tracers.** The conservative advection moves a tracer along an
//! edge by `−½ F_ab (C_b − C_a)/m_a`. In a fluid at rest in the reference
//! that jump is the reference's chord `C̄(z_b) − C̄(z_a)`, which across a
//! pair that straddles the pycnocline has nothing to do with the
//! stratification at either end. [`add_reference_advection`] replaces the
//! chord by the tangent, `γ_a (z_b − z_a)` with `γ_a` the reference's mean
//! gradient over the layer of `a`, on exactly the edges the force acts
//! along, so that the reference is advected as
//!
//! ```text
//!     H_z ∂C/∂t = −γ^C H_z w,    hence    H_z ∂ρ′/∂t = Γ H_z w,
//!     Γ = −(ρ_T γ^T + ρ_S γ^S) ≥ 0  (a statically stable reference),
//! ```
//!
//! with the same `w`. Then, for the scheme linearised about rest in the
//! reference,
//!
//! ```text
//!     d/dt [ ½ρ₀ Σ m H_z |u|² + ½ g Σ m H_z ρ′²/Γ ] = −g b + g b = 0,
//! ```
//!
//! `b` the sum above: the kinetic energy and the available potential energy
//! (Holliday & McIntyre 1981) with positive weights exchange exactly, the
//! operator is skew-adjoint in that norm (Bell, Peixoto & Thuburn 2017), and
//! no mode grows, whatever the bed, the mesh, or how the σ-levels cross the
//! pycnocline. The weights are those of the stratification at each node, so
//! none is singular: the fastest mode is an internal wave's, among them the
//! one along a sloping level, `N |∇_σ z|`, which the step must resolve
//! ([`ReferenceFields::sloping_level_rate`]). Where `Γ = 0` the anomaly does
//! not change. Coriolis does no work; the viscosities and the upwind faces
//! only remove kinetic energy.
//!
//! **Conservation, and the element's displacement.** The tangent is not a
//! flux between two cells: along an edge the two ends' terms add up to
//! `F_ab τ_ab`, `τ_ab = (C̄_b − C̄_a) − ½(γ_a + γ_b)(z_b − z_a)`, the
//! trapezoid rule's error of the reference's gradient. (No single-valued
//! flux between cells paired by level index has this structure with bounded
//! weights: the conservative one's linearisation is the stiff pair
//! density's, `docs/stratified-rest-over-steep-beds.md`.) The element takes
//! that back: with `R = Σ_edges F_ab τ_ab` over its edges, every layer gets
//! `−H_z Γ g R/N`, a displacement of the element's stratification at the
//! rate `R/N` in the shape of `g`, the stratification's residual about its
//! column's own line in `z` ([`ReferenceFields::residual`]), with
//! `N = Σ m H_z Γ g`. So each element keeps its inventories of `T` and `S`
//! to round-off, as the conservative scheme does (gates
//! `the_reference_advection_and_the_pressure_gradient_exchange_pseudo_energy_exactly`,
//! `a_curved_reference_keeps_constancy_and_the_tracers_inventories`).
//!
//! The force has the adjoint of that step. With the element's displacement
//! `κ = Σ m H_z g ρ′/N` (the regression of the anomaly on the stratification
//! within the columns; [`ReferenceFields::set_displacements`]), every
//! pressure difference along an edge of the element leaves out the
//! trapezoid rule's error of that displacement's anomaly,
//!
//! ```text
//!     ½(ρ′_a + ρ′_b)(z_b − z_a) − κ [(ρ̄_b − ρ̄_a) + ½(Γ_a + Γ_b)(z_b − z_a)],
//! ```
//!
//! which integrates `κΓ` along the edge exactly, as `−κ(ρ̄_b − ρ̄_a)`. A
//! stratification displaced as a whole within an element (`ρ′ = κΓ`) then
//! exerts no force within it, where the trapezoid rule alone gives the σ
//! form's error of the displaced profile at every straddle. With both, the
//! identity above holds term by term again: the rate of the potential
//! energy gets `−g κ R`, and the force's work `+g κ R`.
//!
//! The residual, and not the stratification itself, because `κ` multiplies
//! the trapezoid error of the reference along the edge, which at a straddle
//! is the tangent's overshoot. An anomaly that is uniform or linear in `z`
//! in each column (a state warmer than its reference) is no displacement,
//! and must have no `κ`: `g` is orthogonal to both in every column. With the
//! plain projection `Σ m H_z ρ′/Σ m H_z Γ`, a state 0.5 °C off its
//! reference everywhere, which is at rest, was driven to 0.2 m/s within 15
//! minutes over a 15 → 300 m cliff (gate
//! `an_offset_from_the_reference_stays_at_rest`).
//!
//! Of a tracer's jump along an edge only the reference's share `θ_ab` is
//! treated so: with `r = clamp(ΔC/ΔC̄, 0, 1)` the tracer's own jump over the
//! reference's, `θ = r² (3 − 2r)`, none of a uniform tracer, all of the
//! reference itself. So constancy holds, and a stratification that has
//! drifted from the reference falls back on the conservative scheme. The
//! share is flat at both ends (`dθ/dr = 0` at `r = 0` and `r = 1`): about a
//! tracer that is mixed along an edge, or stratified there at least as the
//! reference, a perturbation is advected by the conservative scheme alone.
//! With `θ = r` (until 2026-11-29) the edge advected the part of a small
//! jump that has the reference's sign at the tangent's rate over the
//! chord's, `γ dz/ΔC̄`, a different gain at each end: at a straddle that
//! made tracer variance, and a uniform tracer under flow over an unsmoothed
//! shore left its value from round-off with an e-folding of 28 s
//! (`docs/stratified-rest-over-steep-beds.md`, "The tangent's share"). The
//! price: a column stratified at a fraction `b` of the reference is no
//! longer exact (it takes `θ(b)`). And where the reference's jump along an
//! edge is under a millionth of its range ([`CHORD_FLOOR`], the flat tails
//! of a profile), the edge takes no share: a perturbation of round-off size
//! is not small against such a jump, sits where any share has a slope, and
//! a tail's tangent is many times its chord (the fixture's salinity, a
//! `tanh` step, left a mixed column's value by 1e-3 within 90 minutes
//! without the floor). At rest those edges take the chord, which differs
//! from the tangent by less than the floor times the ratio of the edge's
//! height to the tail's scale. The identity is exact for an equation of
//! state linear in `T` and `S` (for another, `Γ` is taken with its partials
//! at the reference, and the reference density's chords differ from the
//! tracers' at the equation's curvature).
//!
//! # Balanced reference
//!
//! The price of σ-pairs is the σ form's error at rest, for what is not in
//! the reference stratification. A stored reference state `ρ_s` (the
//! initial stratification, or a parent model's) takes it back
//! ([`BalancedReference`]):
//!
//! ```text
//!     F(ρ) = F_σ(ρ) + [F_z(ρ_s) − F_σ(ρ_s)],
//! ```
//!
//! with `F_σ`, `F_z` the σ-pair and constant-depth forces. The bracket is a
//! fixed field, so the dynamics (and their stability) are σ-pairs', while a
//! fluid resting in the reference state feels the constant-depth form's
//! force. (For a horizontally uniform `ρ_s(z)` take the reference
//! stratification above instead: it is exact at rest.)
//!
//! # Curvilinear elements
//!
//! On a general quadrilateral the metric varies over the element, and which
//! metric a pair is differenced with decides the energy argument above. The
//! work of the force on the layer transport `Q` is
//! `Σ_ij w_i D_ij Q_i·X_ij S_ij` for the pair's metric `X_ij` and an
//! antisymmetric `S_ij`, and under summation by parts (the boundary matrix is
//! diagonal and `S_ii = 0`) an advection whose pair transport is
//! `A_ij·Q_i + B_ij·Q_j` matches it when `X_ij = A_ij + B_ji`. The 3D
//! advection must reduce, for a constant field, to the layer continuity, the
//! 2D module's mass divergence ([`MetricForm`]), and must be a symmetric
//! two-point flux to conserve. So the force takes:
//!
//! - [`MetricForm::Conservative`] (no run's, but on parallelograms): each node's own
//!   metric, `(Dx)_ij = J_i⁻¹[(J∇r)_i (D_r)_ij + (J∇s)_i (D_s)_ij]·x̂`, the
//!   chain rule, the adjoint of the advection's `{{J∇r·Q}}_ij`;
//! - [`MetricForm::Averaged`] (the split forms): the pair's mean,
//!   `J_i⁻¹[{{J∇r}}_ij (D_r)_ij + {{J∇s}}_ij (D_s)_ij]·x̂`, the adjoint of
//!   `{{J∇r}}_ij·{{Q}}_ij`.
//!
//! On a parallelogram both are the affine derivative. Both are consistent
//! (the averaged one is `½[J∇r·D_r p + D_r(J∇r p)]/J` by the discrete metric
//! identities) and move momentum only across faces over level σ-surfaces, and
//! the balances at rest (`Δp_ij = 0`) do not depend on the element shape.
//! What differs is the aliasing of the metric times the pressure: on meshes
//! that are not asymptotically parallelograms (each element's bilinear term
//! a fixed fraction of its size, as on a coastline mesh) the averaged form
//! is one order lower pointwise (P2 1.1, P3 2.1 against the chain rule's 1.9
//! and 2.8, `tests/curvilinear_3d_test.rs`), while its element means are the
//! chain rule's and converge at about `N + 1`: the extra error is grid-scale,
//! with zero mean on every element. On the faces the normal, `sJ` and `J`
//! are those of each face node, as in the 3D transport.
//!
//! # Common to both forms
//!
//! Each column's density anomaly `ρ − ρ_ref` is a piecewise Hermite cubic in
//! `z` through the level values, with monotone harmonic-mean slopes
//! (Shchepetkin & McWilliams 2003, §5), continued linearly above the top and
//! below the bottom level. `p_c(z)` integrates it exactly from the surface.
//! A horizontally uniform `ρ(x)` over a flat bed is exact in both forms.
//!
//! **Faces.** The element-local sum ignores the neighbours. The jump of the
//! pressure across each face, in the same form, is lifted with a central
//! flux (`p* − p⁻ = ½Δp`), so a density front (or an `η` jump, for the full
//! PGF) sitting on a face exerts its force. In a fluid at rest the jump is
//! zero.
//!
//! **Wetting and drying.** A column thinner than `min_column_depth` exerts
//! and feels no pressure difference, and exchanges no baroclinic transport
//! ([`crate::solver::rhs::LayerTransport::compute`]). An element on the GLL
//! subcells of the 2D wet/dry kernel (such a column, or one shallower than
//! the kernel's subcell depth, twice the thin depth) moves its layers there,
//! so it has no volume term here either: its columns feel the pressure of
//! their neighbours through its faces and along its subcell interfaces. (The
//! DG pairs of a shore element exchanged layer volume with dry nodes that
//! had no pressure-work partner, and a stratified shore at rest grew within
//! hours.)
//!
//! **Reference density.** The integrated density is `ρ − rho_ref`:
//! `rho_ref = 0` gives the full PGF, whose `ρ`-uniform part is `−g∇η`
//! (DG-coupled through the face lift); `rho_ref = ρ₀` gives the
//! baroclinic-only PGF of mode splitting, where `−g∇η` comes from the 2D
//! module.

use crate::mesh::Mesh2D;
use crate::mesh::data::Bathymetry2D;
use crate::operators::{DGOperators2D, GeometricFactors2D};
use crate::solver::TracerReferenceProfile;
use crate::solver::core::blocks::{Blocks, Pooled, for_each_block};
use crate::solver::rhs::MassFluxHead;
use crate::solver::rhs::routes;
use crate::solver::rhs::subcells::{
    deep_lines, interface_depths, is_deep_line, line_metric, line_node, node_metric, on_subcells,
    subcell_interfaces, subcell_slot, telescoped_interfaces,
};
use crate::solver::rhs::transport_3d::{LayerTransport, MAX_N_1D, MetricForm, shear_shares};
use crate::solver::state::Solution3D;
use crate::types::ElementIndex;
use crate::vertical::SigmaGrid;

/// The share `h*/D` of a column's own depth `depth` that its velocity
/// carries through a subcell interface, `carried` deep there; none in a dry
/// column (under resolved layers, only a flow on a bed of its own has one).
#[inline]
fn share_of(carried: f64, depth: f64) -> f64 {
    if depth > 0.0 { carried / depth } else { 0.0 }
}

/// Most subcell interfaces of an element in the kernels' stack buffers.
const MAX_INTERFACES: usize = 2 * MAX_N_1D * (MAX_N_1D - 1);

/// The barotropic flux through a subcell interface of a shore element (one
/// on the 2D kernel's subcells) that the depth-mean force of the anomaly is
/// the adjoint of (see "An element with a thin column" in the module docs).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum ShorePairing {
    /// `½ m·(Q̄_a + Q̄_b)`, the central flux of the two columns' transports.
    #[default]
    ColumnTransports,
    /// `½ m·(h*_a ū_a + h*_b ū_b)`, the central part of the 2D wet/dry
    /// kernel's own flux where its subcells are first order in the
    /// departure from rest
    /// ([`crate::solver::rhs::SubcellReconstruction::Bed`]): each column's
    /// velocity with the depth the kernel's hydrostatic reconstruction
    /// leaves at the interface ([`interface_depths`]; `h_min` is the 2D
    /// equation's, below which a side carries no water).
    InterfaceDepths { h_min: f64 },
}

/// Probes (P1.3): bit 0 takes the force along a shore element's
/// subcell interfaces out, bit 1 the pressure's face terms of a shore
/// element, bit 2 the depth mean of those face terms alone. Of the mass
/// flux's head ([`MassFluxHead`]): bit 6 (64) leaves the faces without one,
/// bit 5 (32) the faces between two shore elements, bit 7 (128) the shore
/// elements' own interfaces. Bit 7 alone is the scheme until 2026-12-10,
/// under which the rest state grew between two shore elements; bits 5 and 7
/// the rule of that morning, under which it rose slowly.
#[cfg(test)]
pub(crate) static PROBE_FORCE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Probes (P1.3, the tangent's share): how the horizontal edges (the pairs
/// and the subcell interfaces) take the share `θ` of the reference's jump;
/// the σ-surfaces keep theirs. 0: the scheme (the smooth step of the edge's
/// ratio `r`, `r²(3 − 2r)`); 1: each end its column's vertical ratio over
/// the levels around it; 2: the smaller of the two ends' vertical ratios; 3:
/// `r²`; 4: one; 5: `r` with the mean of the two ends' gradients at both (a
/// probe of the asymmetry, not a scheme: it is not the force's adjoint at
/// rest); 6: none; 7: `r` itself (the scheme until 2026-11-29).
#[cfg(test)]
pub(crate) static PROBE_SHARE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Probes (P1.3): the σ-surfaces' share, as [`PROBE_SHARE`]'s (0 the scheme;
/// 3 the ratio squared; 4 one; 5 the mean gradient; 6 none: no tangent on
/// the σ-surfaces).
#[cfg(test)]
pub(crate) static PROBE_SHARE_VERTICAL: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0);

fn probe_force() -> u8 {
    #[cfg(test)]
    return PROBE_FORCE.load(std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(test))]
    0
}

/// Probes (P1.3): bit 3 of `PROBE_FORCE` takes the reference's own advection
/// ([`add_reference_advection`]) out: the tracers by the conservative scheme
/// alone, under the anomaly's force.
pub(crate) fn probe_no_tangent() -> bool {
    probe_force() & 8 != 0
}

/// How [`compute_pressure_gradient`] differences the pressures of two columns
/// (see the module docs).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PressureGradientForm {
    /// `(p_j − p_i) + ½(ρ_i + ρ_j)(z_j − z_i)` along the σ-level: consistent
    /// in energy with the split-form advection, so a stratified fluid over a
    /// slope stays stable (for curved profiles only while no σ-level crosses
    /// the pycnocline within an element, see the module docs); the σ form's
    /// error at rest for curved profiles (take it back with a
    /// [`BalancedReference`]).
    #[default]
    SigmaPairs,
    /// Differences at a common depth (Stelling & van Kester 1994): at rest
    /// only the vertical interpolation error, but not consistent in energy:
    /// over a slope a stratified fluid at rest is unstable (round-off grew
    /// tenfold every 6 h over a seamount). For diagnostics and comparison.
    ConstantDepth,
    /// Pairs at equal heights (TODO P1.3, [`crate::solver::rhs::routes`]):
    /// the layers' fluxes of an element's pairs are routed through the
    /// columns' own levels, half climbing each column to the other end's
    /// height and hopping across there, and the force is the adjoint, the
    /// σ-pairs differences between nodes at nearly one height,
    /// `s_a Σ_t w_t Δp^σ(a_t, b_l) + s_b Σ_t w_t Δp^σ(a_l, b_t)`: the
    /// constant-depth difference with piecewise-linear profiles, consistent
    /// in energy. About a reference only (the column pressures are then the
    /// trapezoid rule's, which the routes' climbs telescope through); the
    /// faces keep σ-pairs (their two sides are at one height).
    EqualHeights,
}

/// The force of a stored reference state in the constant-depth form minus
/// that in the σ-pairs form, `F_z(ρ_s) − F_σ(ρ_s)` (m/s²,
/// `[element][node][level]`), added to the σ-pairs force so that a fluid
/// resting in the reference state is balanced as by the constant-depth form
/// while the dynamics keep σ-pairs' energy consistency (see the module
/// docs).
///
/// Built from a state at its free surface `η`: a tide that moves the levels
/// by `η(1 + σ)` moves the reference's sampling with them, a relative error
/// of `η/D` in the correction.
#[derive(Clone, Debug)]
pub struct BalancedReference {
    /// x and y components of the correction.
    pub correction: [Vec<f64>; 2],
}

impl BalancedReference {
    /// The correction of `state` (its `rho` must be current), with the
    /// arguments of [`compute_pressure_gradient`]: with a `reference`, of
    /// the state's anomaly about it in both forms.
    pub fn new(
        state: &Solution3D,
        mesh: &Mesh2D,
        bathymetry: &Bathymetry2D,
        flow_bed: Option<&Bathymetry2D>,
        sigma: &SigmaGrid,
        ops: &DGOperators2D,
        geom: &GeometricFactors2D,
        g: f64,
        rho_0: f64,
        rho_ref: f64,
        min_column_depth: f64,
        subcell_depth: f64,
        metric: MetricForm,
        reference: Option<&ReferenceFields>,
    ) -> Self {
        let n = state.n_elements * ops.n_nodes * sigma.n_levels();
        let force = |form| {
            let (mut fx, mut fy) = (vec![0.0; n], vec![0.0; n]);
            compute_pressure_gradient(
                state,
                mesh,
                bathymetry,
                flow_bed,
                sigma,
                ops,
                geom,
                g,
                rho_0,
                rho_ref,
                min_column_depth,
                subcell_depth,
                form,
                metric,
                reference,
                None,
                &mut fx,
                &mut fy,
                Blocks::All(state.n_elements),
            );
            [fx, fy]
        };
        let [sx, sy] = force(PressureGradientForm::SigmaPairs);
        let [mut zx, mut zy] = force(PressureGradientForm::ConstantDepth);
        for (z, s) in zx.iter_mut().zip(&sx).chain(zy.iter_mut().zip(&sy)) {
            *z -= s;
        }
        Self {
            correction: [zx, zy],
        }
    }

    /// Add the correction to the forces `fx`, `fy`.
    pub fn add_to(&self, fx: &mut [f64], fy: &mut [f64], elements: Blocks) {
        let [cx, cy] = &self.correction;
        let len = cx.len() / elements.n().max(1);
        for k in elements.iter() {
            let block = k * len..(k + 1) * len;
            for (f, c) in fx[block.clone()].iter_mut().zip(&cx[block.clone()]) {
                *f += c;
            }
            for (f, c) in fy[block.clone()].iter_mut().zip(&cy[block]) {
                *f += c;
            }
        }
    }
}

/// Level spacing (m) below which a column is treated as collapsed: its
/// density slope is taken as zero.
const MIN_LEVEL_SPACING: f64 = 1e-9;

/// The most σ-levels a reference stratification's kernels take (their
/// per-level buffers are on the stack).
const MAX_LEVELS: usize = 128;

/// The least `Σ m H_z g Γ⁺` of an element, as a fraction of `Σ m H_z Γ⁺²`,
/// for which its stratification has a residual to displace
/// ([`ReferenceFields::set_displacements`], [`add_reference_advection`]).
const RESIDUAL_FLOOR: f64 = 1e-12;

/// Whether an element's stratification has a residual about its columns'
/// lines in `z`: `weight = Σ m H_z g Γ⁺` against `scale = Σ m H_z Γ⁺²`
/// (public for a device's own form of [`sloping_level_frequency_of`]).
#[inline]
pub fn has_residual(weight: f64, scale: f64) -> bool {
    weight > RESIDUAL_FLOOR * scale
}

/// A column's stratification `gamma` (its negative parts counted as zero)
/// less its line in `z` by least squares over the layers, weighted by their
/// thicknesses `d_sigma`, into `out`: `g = Γ⁺ − α − β σ` at the layer centres
/// `sigma_rho` (a line in `σ` is one in `z` in a column). Then
/// `Σ Δσ g = Σ Δσ σ g = 0`, and `Σ Δσ Γ⁺ g = Σ Δσ g² ≥ 0`.
pub fn stratification_residual(gamma: &[f64], sigma_rho: &[f64], d_sigma: &[f64], out: &mut [f64]) {
    let (mut mean, mut centre) = (0.0, 0.0);
    for ((&g, &s), &w) in gamma.iter().zip(sigma_rho).zip(d_sigma) {
        mean += w * g.max(0.0);
        centre += w * s;
    }
    let (mut spread, mut slope) = (0.0, 0.0);
    for ((&g, &s), &w) in gamma.iter().zip(sigma_rho).zip(d_sigma) {
        spread += w * (s - centre) * (s - centre);
        slope += w * (s - centre) * (g.max(0.0) - mean);
    }
    let slope = if spread > 0.0 { slope / spread } else { 0.0 };
    for ((o, &g), &s) in out.iter_mut().zip(gamma).zip(sigma_rho) {
        *o = g.max(0.0) - mean - slope * (s - centre);
    }
}

/// `1/Δσ` of every layer between the σ-surfaces `sigma_w` into `out`.
pub fn inverse_layer_thicknesses(sigma_w: &[f64], out: &mut [f64]) {
    for (inverse, w) in out.iter_mut().zip(sigma_w.windows(2)) {
        *inverse = 1.0 / (w[1] - w[0]);
    }
}

/// One column's [`ReferenceFields`], one value per level.
pub struct ReferenceColumn<'a> {
    pub tracers: [&'a mut [f64]; 2],
    pub gradients: [&'a mut [f64]; 2],
    pub density: &'a mut [f64],
    pub stratification: &'a mut [f64],
    pub residual: &'a mut [f64],
}

/// [`ReferenceFields::fill`] of the column at the free surface `eta` over
/// the bed `bed`: the reference `profile(z) = (T̄, S̄)` at the layer centres,
/// their gradients over each layer (between the σ-surfaces that bound it,
/// none in a column without water), the density `density(T̄, S̄)`, the
/// stratification `Γ` with the partials `partials(T̄, S̄)`, and its residual
/// ([`stratification_residual`]). `levels` are `[σ_ρ, σ_w, Δσ]`,
/// `inverse_d_sigma` the layers' `1/Δσ` ([`inverse_layer_thicknesses`]).
pub fn reference_column(
    profile: impl Fn(f64) -> (f64, f64),
    density: impl Fn(f64, f64) -> f64,
    partials: impl Fn(f64, f64) -> (f64, f64),
    eta: f64,
    bed: f64,
    levels: [&[f64]; 3],
    inverse_d_sigma: &[f64],
    out: ReferenceColumn,
) {
    let [sigma_rho, sigma_w, d_sigma] = levels;
    let ReferenceColumn {
        tracers: [temp, salt],
        gradients: [temp_gradient, salt_gradient],
        density: rho,
        stratification,
        residual,
    } = out;
    let depth = eta - bed;
    // No gradient in a column without water
    let inverse_depth = if depth > MIN_LEVEL_SPACING {
        1.0 / depth
    } else {
        0.0
    };
    let mut below = profile(eta + sigma_w[0] * depth);
    for l in 0..sigma_rho.len() {
        let (t, s) = profile(eta + sigma_rho[l] * depth);
        (temp[l], salt[l]) = (t, s);
        rho[l] = density(t, s);
        let above = profile(eta + sigma_w[l + 1] * depth);
        let inverse = inverse_d_sigma[l] * inverse_depth;
        let (gt, gs) = ((above.0 - below.0) * inverse, (above.1 - below.1) * inverse);
        (temp_gradient[l], salt_gradient[l]) = (gt, gs);
        let (rho_t, rho_s) = partials(t, s);
        stratification[l] = -(rho_t * gt + rho_s * gs);
        below = above;
    }
    stratification_residual(stratification, sigma_rho, d_sigma, residual);
}

/// An element's [`ReferenceFields`] (`[node][level]`) as
/// [`element_displacement`] and [`taken_back_weight`] read them.
#[derive(Clone, Copy, Debug)]
pub struct ElementReference<'a> {
    pub density: &'a [f64],
    pub stratification: &'a [f64],
    pub residual: &'a [f64],
}

/// [`ReferenceFields::set_displacements`] of one element: its nodes' free
/// surface `eta`, bed `bed` and nodal masses `mass`, its density `rho` and
/// reference (`[node][level]`), the layers' `d_sigma`.
pub fn element_displacement(
    eta: &[f64],
    bed: &[f64],
    mass: &[f64],
    rho: &[f64],
    reference: ElementReference,
    d_sigma: &[f64],
    min_column_depth: f64,
) -> f64 {
    let nl = d_sigma.len();
    let ElementReference {
        density,
        stratification,
        residual,
    } = reference;
    // Against the residual, and against the stratification itself where it
    // has no residual
    let (mut anomaly, mut weight, mut scale) = (0.0, 0.0, 0.0);
    let (mut mean_anomaly, mut mean_weight) = (0.0, 0.0);
    for i in 0..eta.len() {
        let depth = eta[i] - bed[i];
        if depth < min_column_depth {
            continue;
        }
        let mass = mass[i] * depth;
        for l in 0..nl {
            let c = i * nl + l;
            let (gamma, g) = (stratification[c].max(0.0), residual[c]);
            let volume = mass * d_sigma[l];
            let departure = rho[c] - density[c];
            anomaly += volume * g * departure;
            weight += volume * g * gamma;
            scale += volume * gamma * gamma;
            if gamma > 0.0 {
                mean_anomaly += volume * departure;
                mean_weight += volume * gamma;
            }
        }
    }
    if has_residual(weight, scale) {
        anomaly / weight
    } else if mean_weight > 0.0 {
        mean_anomaly / mean_weight
    } else {
        0.0
    }
}

/// The weight `N` over which [`add_reference_advection`] takes an element's
/// tracer error back, and whether in the shape of the stratification's
/// residual (else a uniform displacement): `Σ m H_z Γ⁺ g` over the element's
/// columns at least `min_column_depth` deep, or `Σ m H_z Γ⁺` where the
/// levels see no residual. Arguments as for [`element_displacement`].
pub fn taken_back_weight(
    eta: &[f64],
    bed: &[f64],
    mass: &[f64],
    reference: ElementReference,
    d_sigma: &[f64],
    min_column_depth: f64,
) -> (bool, f64) {
    let nl = d_sigma.len();
    let ElementReference {
        stratification,
        residual,
        ..
    } = reference;
    let (mut weight, mut scale, mut mean_weight) = (0.0, 0.0, 0.0);
    for i in 0..eta.len() {
        let depth = eta[i] - bed[i];
        if depth < min_column_depth {
            continue;
        }
        let mass = mass[i] * depth;
        for l in 0..nl {
            let gamma = stratification[i * nl + l].max(0.0);
            weight += mass * d_sigma[l] * gamma * residual[i * nl + l];
            scale += mass * d_sigma[l] * gamma * gamma;
            mean_weight += mass * d_sigma[l] * gamma;
        }
    }
    // Without a residual: a uniform displacement
    // (`ReferenceFields::set_displacements`)
    let shaped = has_residual(weight, scale);
    (shaped, if shaped { weight } else { mean_weight })
}

/// One water column's density anomaly as a piecewise Hermite cubic in `z`,
/// and its hydrostatic pressure (per `g`) at the level centres.
#[derive(Clone, Copy)]
struct ColumnView<'a> {
    /// Level-centre depths, bottom first (ascending).
    z: &'a [f64],
    /// Density anomaly at the levels.
    rho: &'a [f64],
    /// `∂ρ/∂z` at the levels (monotone harmonic mean).
    slope: &'a [f64],
    /// `∫_z^η (ρ − ρ_ref) dz'` at the levels.
    pressure: &'a [f64],
    /// The same as [`Self::pressure_at`] evaluates it at the levels: equal
    /// to `pressure` but for rounding. The pressure differences take this,
    /// so that their own and cross-column terms round alike (round-off at
    /// rest stays ≤ 1.5e-14 m/s², not 3e-14).
    at_level: &'a [f64],
    /// Bed elevation, and the free surface's.
    bed: f64,
    surface: f64,
    /// At least the minimum column depth deep.
    wet: bool,
    /// The reference stratification's density and gradient `Γ` at the
    /// levels (zeros without one, where `rho` is not an anomaly).
    reference: &'a [f64],
    stratification: &'a [f64],
}

impl ColumnView<'_> {
    /// Where the column holds water (the routes').
    #[inline]
    fn water(&self) -> routes::Water {
        routes::Water {
            bed: self.bed,
            surface: self.surface,
        }
    }

    /// `∫_z^η (ρ − ρ_ref) dz'` at depth `z`, and whether `z` is in the water
    /// column (above the bed). `cursor` is a level at or below the interval
    /// that holds `z` (`z[cursor] ≤ z`, or 0); it is moved up to that
    /// interval, so that a caller evaluating at rising depths finds each
    /// interval by stepping, not searching.
    #[inline]
    fn pressure_at(&self, z: f64, cursor: &mut usize) -> (f64, bool) {
        let n = self.z.len();
        let valid = z >= self.bed;
        let (top, bottom) = (n - 1, 0);
        let p = if z >= self.z[top] {
            let dz = z - self.z[top];
            self.pressure[top] - (self.rho[top] * dz + 0.5 * self.slope[top] * dz * dz)
        } else if z <= self.z[bottom] {
            let dz = self.z[bottom] - z;
            self.pressure[bottom] + self.rho[bottom] * dz - 0.5 * self.slope[bottom] * dz * dz
        } else {
            // z[m] ≤ z < z[m + 1]; z < z[top] ends the walk
            while self.z[*cursor + 1] <= z {
                *cursor += 1;
            }
            let m = *cursor;
            let h = self.z[m + 1] - self.z[m];
            let t = (z - self.z[m]) / h;
            self.pressure[m + 1]
                + h * (hermite_integral(1.0, self, m, h) - hermite_integral(t, self, m, h))
        };
        (p, valid)
    }
}

/// `(1/h) ∫_{z_m}^{z_m + t h}` of the Hermite cubic on level interval `m`.
#[inline]
fn hermite_integral(t: f64, column: &ColumnView, m: usize, h: f64) -> f64 {
    hermite_integral_of(t, column.rho, column.slope, m, h)
}

/// [`hermite_integral`] of the profile `rho` with slopes `slope`.
#[inline]
fn hermite_integral_of(t: f64, rho: &[f64], slope: &[f64], m: usize, h: f64) -> f64 {
    let (t2, t3, t4) = (t * t, t * t * t, t * t * t * t);
    let h00 = 0.5 * t4 - t3 + t;
    let h10 = 0.25 * t4 - 2.0 / 3.0 * t3 + 0.5 * t2;
    let h01 = -0.5 * t4 + t3;
    let h11 = 0.25 * t4 - t3 / 3.0;
    rho[m] * h00 + h * slope[m] * h10 + rho[m + 1] * h01 + h * slope[m + 1] * h11
}

/// One end of a pair of columns at a level, as [`sigma_pair_difference`]
/// takes it.
#[derive(Clone, Copy, Debug)]
pub struct PairEnd {
    /// The column's pressure (per `g`) at the level ([`column_pressure`]'s
    /// `at_level`)
    pub pressure: f64,
    /// The density anomaly at the level
    pub rho: f64,
    /// The level's height
    pub z: f64,
    /// The reference stratification's density and gradient `Γ` at the level
    /// (zeros without one)
    pub reference: f64,
    pub stratification: f64,
}

impl ColumnView<'_> {
    #[inline]
    fn end(&self, l: usize) -> PairEnd {
        PairEnd {
            pressure: self.at_level[l],
            rho: self.rho[l],
            z: self.z[l],
            reference: self.reference[l],
            stratification: self.stratification[l],
        }
    }
}

/// The σ-pairs pressure difference (per `g`) of the ends `a`, `b` of a pair
/// at one level, `(p_b − p_a) + ½(ρ_a + ρ_b)(z_b − z_a)`, less the trapezoid
/// rule's error of the pair's element's `displacement` κ (zero without a
/// reference, and across a face),
/// `κ [(ρ̄_b − ρ̄_a) + ½(Γ_a + Γ_b)(z_b − z_a)]` (see "About a reference").
/// Both columns must be wet ([`pressure_differences`]).
#[inline]
pub fn sigma_pair_difference(a: PairEnd, b: PairEnd, displacement: f64) -> f64 {
    let mut dp = (b.pressure - a.pressure) + 0.5 * (a.rho + b.rho) * (b.z - a.z);
    if displacement != 0.0 {
        dp -= displacement
            * ((b.reference - a.reference)
                + 0.5 * (a.stratification + b.stratification) * (b.z - a.z));
    }
    dp
}

/// The pressure difference `Δp_l` (per `g`) of columns `a` and `b` at every
/// level `l` into `out`, in `form`: for
/// [`PressureGradientForm::ConstantDepth`]
/// `½[(p_b(z_a) − p_a(z_a)) + (p_b(z_b) − p_a(z_b))]`, with `z_a`, `z_b` the
/// two columns' own depths of that level, using only the depths both columns
/// reach; for [`PressureGradientForm::SigmaPairs`]
/// `(p_b(z_b) − p_a(z_a)) + ½(ρ_a + ρ_b)(z_b − z_a)`. Zero if either column
/// is thin (a dry bank exerts no pressure on the water beside it).
///
/// A column's pressure at its own level is its table value, and the depths
/// at which each column is evaluated in the other rise with the level, so
/// one upward walk per column finds every interval.
///
/// `displacement` is the displacement `κ` of the two columns' element
/// about its reference stratification (zero without one, and for the two
/// sides of a face): the σ-pairs difference then leaves out the trapezoid
/// rule's error of that displacement's anomaly along the pair,
/// `κ [(ρ̄_b − ρ̄_a) + ½(Γ_a + Γ_b)(z_b − z_a)]` (see "About a reference").
fn pressure_differences(
    a: &ColumnView,
    b: &ColumnView,
    form: PressureGradientForm,
    displacement: f64,
    out: &mut [f64],
) {
    if !(a.wet && b.wet) {
        out.fill(0.0);
        return;
    }
    if form == PressureGradientForm::SigmaPairs {
        for (l, dp) in out.iter_mut().enumerate() {
            *dp = sigma_pair_difference(a.end(l), b.end(l), displacement);
        }
        return;
    }
    if form == PressureGradientForm::EqualHeights {
        // The route's edges: the climbs telescope through each column's
        // pressures, which leaves the σ-pairs differences of its hops
        let mut cursors = [0; 2];
        for (l, dp) in out.iter_mut().enumerate() {
            let route = routes::route_from(l, a.z, a.water(), b.z, b.water(), &mut cursors);
            let mut sum = 0.0;
            route.for_each_hop(l, |ta, tb, flux| {
                sum += flux * sigma_pair_difference(a.end(ta), b.end(tb), displacement);
            });
            *dp = sum;
        }
        return;
    }
    let (mut cursor_a, mut cursor_b) = (0, 0);
    for (l, dp) in out.iter_mut().enumerate() {
        let (pb_at_a, b_reaches_a) = b.pressure_at(a.z[l], &mut cursor_b);
        let (pa_at_b, a_reaches_b) = a.pressure_at(b.z[l], &mut cursor_a);
        let (pa, pb) = (a.at_level[l], b.at_level[l]);
        *dp = match (b_reaches_a, a_reaches_b) {
            (true, true) => 0.5 * ((pb_at_a - pa) + (pb - pa_at_b)),
            (true, false) => pb_at_a - pa,
            (false, true) => pb - pa_at_b,
            // Impossible for columns with z ≥ bed at their own nodes (one of
            // the two depths is the shallower one, which both reach); keep
            // the symmetric form for degenerate input.
            (false, false) => 0.5 * ((pb_at_a - pa) + (pb - pa_at_b)),
        };
    }
}

/// Per-column profiles of the nodes of one element or face, stored flat as
/// `[node][level]`.
struct Columns {
    n_levels: usize,
    z: Vec<f64>,
    rho: Vec<f64>,
    slope: Vec<f64>,
    pressure: Vec<f64>,
    at_level: Vec<f64>,
    bed: Vec<f64>,
    surface: Vec<f64>,
    wet: Vec<bool>,
    min_column_depth: f64,
    /// An element with a column of the depth-mean flow shallower than this
    /// is on the 2D kernel's subcells
    subcell_depth: f64,
    /// The reference's density and gradient at the levels (zeros without)
    reference: Vec<f64>,
    stratification: Vec<f64>,
}

impl Columns {
    /// Whether `el` is a shore element: one of its `n_nodes` columns is not
    /// wet, or its depth-mean flow, over `flow_bed`, is on the subcells.
    fn shore_element(
        &self,
        state: &Solution3D,
        bathymetry: &Bathymetry2D,
        flow_bed: &Bathymetry2D,
        el: ElementIndex,
        n_nodes: usize,
    ) -> bool {
        let depth = |bed: &Bathymetry2D, i: usize| state.eta.get(el.as_usize(), i) - bed.get(el, i);
        (0..n_nodes).any(|i| depth(bathymetry, i) < self.min_column_depth)
            || on_subcells((0..n_nodes).map(|i| depth(flow_bed, i)), self.subcell_depth)
    }

    fn new(n_columns: usize, n_levels: usize, min_column_depth: f64) -> Self {
        let n = n_columns * n_levels;
        Self {
            min_column_depth,
            wet: vec![true; n_columns],
            subcell_depth: f64::NEG_INFINITY,
            n_levels,
            z: vec![0.0; n],
            rho: vec![0.0; n],
            slope: vec![0.0; n],
            pressure: vec![0.0; n],
            at_level: vec![0.0; n],
            bed: vec![0.0; n_columns],
            surface: vec![0.0; n_columns],
            reference: vec![0.0; n],
            stratification: vec![0.0; n],
        }
    }

    fn view(&self, c: usize) -> ColumnView<'_> {
        let range = c * self.n_levels..(c + 1) * self.n_levels;
        ColumnView {
            z: &self.z[range.clone()],
            rho: &self.rho[range.clone()],
            slope: &self.slope[range.clone()],
            pressure: &self.pressure[range.clone()],
            at_level: &self.at_level[range.clone()],
            bed: self.bed[c],
            surface: self.surface[c],
            wet: self.wet[c],
            reference: &self.reference[range.clone()],
            stratification: &self.stratification[range],
        }
    }

    /// Fill column `c` from `ρ − rho_ref` of the state's column at (`el`,
    /// `node`), or with a `reference` from the density anomaly about it.
    fn fill(
        &mut self,
        c: usize,
        state: &Solution3D,
        bathymetry: &Bathymetry2D,
        sigma: &SigmaGrid,
        el: ElementIndex,
        node: usize,
        rho_ref: f64,
        reference: Option<&ReferenceFields>,
    ) {
        let nl = self.n_levels;
        let range = c * nl..(c + 1) * nl;
        let eta = state.eta.get(el.as_usize(), node);
        let bed = bathymetry.get(el, node);
        let depth = eta - bed;
        self.bed[c] = bed;
        self.surface[c] = eta;
        self.wet[c] = depth >= self.min_column_depth;
        let reference = reference.map(|fields| {
            let start = (el.as_usize() * state.n_nodes + node) * nl;
            let density = &fields.density[start..start + nl];
            let stratification = &fields.stratification[start..start + nl];
            self.reference[range.clone()].copy_from_slice(density);
            self.stratification[range.clone()].copy_from_slice(stratification);
            ColumnReference {
                density,
                stratification,
                displacement: fields.displacement[el.as_usize()],
            }
        });
        column_pressure(
            eta,
            bed,
            sigma.sigma_rho(),
            sigma.d_sigma(),
            state.rho_column(el, node),
            rho_ref,
            reference,
            ColumnPressure {
                z: &mut self.z[range.clone()],
                rho: &mut self.rho[range.clone()],
                slope: &mut self.slope[range.clone()],
                pressure: &mut self.pressure[range.clone()],
                at_level: &mut self.at_level[range],
            },
        );
    }
}

/// The reference stratification of a column as [`column_pressure`] takes
/// it: its density and gradient `Γ` at the column's levels, and the
/// displacement `κ` of the column's element.
#[derive(Clone, Copy, Debug)]
pub struct ColumnReference<'a> {
    pub density: &'a [f64],
    pub stratification: &'a [f64],
    pub displacement: f64,
}

/// What [`column_pressure`] fills, one value per level: the levels' heights,
/// the density anomaly, its slopes `∂ρ/∂z`, and the pressure (per `g`) at
/// the levels, as integrated and as the pressure differences take it.
pub struct ColumnPressure<'a> {
    pub z: &'a mut [f64],
    pub rho: &'a mut [f64],
    pub slope: &'a mut [f64],
    pub pressure: &'a mut [f64],
    pub at_level: &'a mut [f64],
}

/// The density anomaly of the water column at the free surface `eta` over
/// the bed `bed`, of density `rho_column` at the layer centres `sigma_rho`
/// (thicknesses `d_sigma`), and its hydrostatic pressure into `out`: about a
/// `reference` stratification, the anomaly `ρ − ρ̄` with its pressure by the
/// trapezoid rule less the rule's error of the element's displacement, its
/// mean over the column the anomaly's first moment about the bed (see
/// "About a reference"); without one `ρ − rho_ref` as a monotone piecewise
/// Hermite cubic, integrated exactly from the surface (see "Common to both
/// forms").
pub fn column_pressure(
    eta: f64,
    bed: f64,
    sigma_rho: &[f64],
    d_sigma: &[f64],
    rho_column: &[f64],
    rho_ref: f64,
    reference: Option<ColumnReference>,
    out: ColumnPressure,
) {
    let ColumnPressure {
        z,
        rho,
        slope,
        pressure,
        at_level,
    } = out;
    let nl = z.len();
    let depth = eta - bed;
    for (zl, &s) in z.iter_mut().zip(sigma_rho) {
        *zl = eta + s * depth;
    }
    let Some(ColumnReference {
        density,
        stratification: gamma,
        displacement,
    }) = reference
    else {
        for (r, &c) in rho.iter_mut().zip(rho_column) {
            *r = c - rho_ref;
        }
        monotone_slopes(z, rho, slope);
        // ∫_z^η from the surface down: the top half-layer with the linear
        // continuation, then exact integrals of the cubic between levels
        let dz = eta - z[nl - 1];
        pressure[nl - 1] = rho[nl - 1] * dz + 0.5 * slope[nl - 1] * dz * dz;
        for l in (0..nl - 1).rev() {
            let h = z[l + 1] - z[l];
            pressure[l] = pressure[l + 1]
                + h * (0.5 * (rho[l] + rho[l + 1]) + h * (slope[l] - slope[l + 1]) / 12.0);
        }
        // `pressure_at(z[l])`: the end levels exactly, the others from the
        // interval above them at t = 0
        for (l, p) in at_level.iter_mut().enumerate() {
            *p = if l == 0 || l == nl - 1 {
                pressure[l]
            } else {
                let h = z[l + 1] - z[l];
                pressure[l + 1]
                    + h * (hermite_integral_of(1.0, rho, slope, l, h)
                        - hermite_integral_of(0.0, rho, slope, l, h))
            };
        }
        return;
    };

    // The anomaly about the reference at the column's own levels, its
    // pressure by the trapezoid rule (no slopes: linear in the anomaly, so
    // that the force has an adjoint), less the rule's error of the element's
    // displacement κ (see "About a reference")
    for ((r, &c), &b) in rho.iter_mut().zip(rho_column).zip(density) {
        *r = c - b;
    }
    slope.fill(0.0);
    pressure[nl - 1] = rho[nl - 1] * (eta - z[nl - 1]);
    for l in (0..nl - 1).rev() {
        let h = z[l + 1] - z[l];
        let trapezoid_error = (density[l + 1] - density[l]) + 0.5 * (gamma[l] + gamma[l + 1]) * h;
        pressure[l] =
            pressure[l + 1] + h * 0.5 * (rho[l] + rho[l + 1]) - displacement * trapezoid_error;
    }
    // The pressure's mean over the column is the anomaly's first moment
    // about the bed, Σ Δσ ρ′ (z − B): the adjoint of the layers' rise through
    // the reference with η, (1 + σ) ∂η/∂t. The rule's own mean differs from
    // it on stretched levels and by the displacement's term; the same offset
    // at every level changes the depth-mean force alone
    let (mut mean, mut moment) = (0.0, 0.0);
    for (((&p, &r), &zl), &ds) in pressure.iter().zip(&*rho).zip(&*z).zip(d_sigma) {
        mean += ds * p;
        moment += ds * r * (zl - bed);
    }
    let offset = moment - mean;
    pressure.iter_mut().for_each(|p| *p += offset);
    at_level.copy_from_slice(pressure);
}

/// Monotone slopes `∂ρ/∂z` at the levels `z` of the profile `rho`: the
/// harmonic mean of the neighbouring secants, zero at extrema; one-sided at
/// the ends. Exact for linear `ρ(z)`.
fn monotone_slopes(z: &[f64], rho: &[f64], slope: &mut [f64]) {
    let nl = z.len();
    let secant = |l: usize| {
        let h = z[l + 1] - z[l];
        if h > MIN_LEVEL_SPACING {
            (rho[l + 1] - rho[l]) / h
        } else {
            0.0
        }
    };
    if nl == 1 {
        slope[0] = 0.0;
    } else {
        slope[0] = secant(0);
        slope[nl - 1] = secant(nl - 2);
        for (l, s) in slope.iter_mut().enumerate().take(nl - 1).skip(1) {
            let (a, b) = (secant(l - 1), secant(l));
            *s = if a * b > 0.0 {
                2.0 * a * b / (a + b)
            } else {
                0.0
            };
        }
    }
}

/// Compute the σ-coordinate pressure gradient force at constant depth (see
/// the module docs).
///
/// Output is stored in `grad_px` and `grad_py` with layout `[element][node][level]`.
/// The result is the force per unit mass: -1/ρ₀ ∇p.
///
/// The density used in the hydrostatic pressure and its gradient is `ρ − rho_ref`.
/// This lets the caller select which part of the PGF is computed:
///
/// - `rho_ref = 0` → **full** PGF (barotropic + baroclinic). The barotropic part
///   is exactly the free-surface term `−g∇η`.
/// - `rho_ref = ρ₀` → **baroclinic-only** PGF. The ρ₀ contribution integrates to
///   exactly `−g∇η`, so subtracting ρ₀ removes the barotropic term. Under mode
///   splitting the barotropic `−g∇η` is supplied by the 2D sub-model's `½gh²`
///   flux, so the 3D internal mode must use the baroclinic-only PGF to avoid
///   double-counting the surface pressure gradient (see `ModeSplitIntegrator`).
///
/// # Arguments
/// * `state` - 3D solution state (contains η and ρ)
/// * `mesh` - Mesh (face neighbours, for the lifted pressure jumps)
/// * `bathymetry` - Bed elevation B
/// * `flow_bed` - The bed of the depth-mean flow, where it has one of its own:
///   the 2D kernel's subcells are its ("An element with a thin column")
/// * `sigma` - Vertical grid configuration
/// * `ops` - 2D DG operators (for gradients)
/// * `geom` - Geometric factors (per node: general quadrilaterals)
/// * `g` - Gravitational acceleration (m/s²)
/// * `rho_0` - Reference density ρ₀ used in the `-1/ρ₀` normalization (kg/m³)
/// * `rho_ref` - Density subtracted from ρ before integrating (0 = full PGF, ρ₀ = baroclinic-only)
/// * `min_column_depth` - Columns shallower than this (m) exert and feel no
///   pressure difference (3D wetting and drying)
/// * `subcell_depth` - An element whose flow has a column shallower than this (m) is
///   on the 2D kernel's subcells: no force between the pairs of its nodes
///   ([`crate::solver::rhs::subcells::on_subcells`])
/// * `form` - How two columns' pressures are differenced (see the module docs)
/// * `metric` - The 3D advection's volume form, whose adjoint the volume term
///   is on general quadrilaterals (see "Curvilinear elements")
/// * `head` - If given, receives the head of the 2D mass flux at every
///   interior face node of `elements` and, about a reference, on the subcell
///   interfaces of its shore elements between two columns that are not
///   thin: the depth mean of the pressure differences there over `rho_0`,
///   in metres of water ([`MassFluxHead`])
/// * `grad_px` - Output x-component of PGF (m/s²)
/// * `grad_py` - Output y-component of PGF (m/s²)
pub fn compute_pressure_gradient(
    state: &Solution3D,
    mesh: &Mesh2D,
    bathymetry: &Bathymetry2D,
    flow_bed: Option<&Bathymetry2D>,
    sigma: &SigmaGrid,
    ops: &DGOperators2D,
    geom: &GeometricFactors2D,
    g: f64,
    rho_0: f64,
    rho_ref: f64,
    min_column_depth: f64,
    subcell_depth: f64,
    form: PressureGradientForm,
    metric: MetricForm,
    reference: Option<&ReferenceFields>,
    head: Option<&MassFluxHead>,
    grad_px: &mut [f64],
    grad_py: &mut [f64],
    elements: Blocks,
) {
    let (nn, nfn) = (ops.n_nodes, ops.n_face_nodes);
    let nl = sigma.n_levels();
    let scale = -g / rho_0;

    let n = state.n_elements * nn * nl;
    for_each_block(
        elements,
        [&mut grad_px[..n], &mut grad_py[..n]],
        || {
            let mut scratch = Pooled::take(
                |s: &PressureScratch| s.fits(nn, nfn, nl),
                || PressureScratch::new(nn, nfn, nl),
            );
            scratch.own.min_column_depth = min_column_depth;
            scratch.across.min_column_depth = min_column_depth;
            scratch.own.subcell_depth = subcell_depth;
            scratch
        },
        |scratch, k, [out_x, out_y]| {
            let PressureScratch {
                own,
                across,
                px,
                py,
                dp,
            } = &mut **scratch;
            pressure_gradient_element(
                k,
                state,
                mesh,
                bathymetry,
                flow_bed.unwrap_or(bathymetry),
                sigma,
                ops,
                geom,
                rho_ref,
                reference,
                form,
                metric,
                head.map(|head| (head, rho_0)),
                own,
                across,
                px,
                py,
                dp,
            );
            for ((fx, fy), (&dx, &dy)) in out_x.iter_mut().zip(out_y).zip(px.iter().zip(&*py)) {
                *fx = scale * dx;
                *fy = scale * dy;
            }
        },
    );
}

/// Buffers of one element of [`compute_pressure_gradient`].
struct PressureScratch {
    own: Columns,
    across: Columns,
    /// ∂p/∂x, ∂p/∂y per g, [node][level]
    px: Vec<f64>,
    py: Vec<f64>,
    /// Δp of one pair of columns, [level]
    dp: Vec<f64>,
}

impl PressureScratch {
    fn new(nn: usize, nfn: usize, nl: usize) -> Self {
        Self {
            own: Columns::new(nn, nl, 0.0),
            across: Columns::new(nfn, nl, 0.0),
            px: vec![0.0; nn * nl],
            py: vec![0.0; nn * nl],
            dp: vec![0.0; nl],
        }
    }

    fn fits(&self, nn: usize, nfn: usize, nl: usize) -> bool {
        self.own.n_levels == nl && self.own.bed.len() == nn && self.across.bed.len() == nfn
    }
}

/// `∂p/∂x`, `∂p/∂y` per `g` of element `k` into `px`, `py` (`[node][level]`),
/// with the columns of its nodes in `own` and of a face's neighbours in
/// `across`, and one pair's pressure differences in `dp` (see
/// [`compute_pressure_gradient`]). `flow_bed`: the 2D kernel's bed (the
/// layers', but for a depth-mean flow with its own). `head`: where the heads
/// of the faces and of a shore element's own interfaces go, and `ρ₀`.
#[allow(clippy::too_many_arguments)]
fn pressure_gradient_element(
    k: usize,
    state: &Solution3D,
    mesh: &Mesh2D,
    bathymetry: &Bathymetry2D,
    flow_bed: &Bathymetry2D,
    sigma: &SigmaGrid,
    ops: &DGOperators2D,
    geom: &GeometricFactors2D,
    rho_ref: f64,
    reference: Option<&ReferenceFields>,
    form: PressureGradientForm,
    metric: MetricForm,
    head: Option<(&MassFluxHead, f64)>,
    own: &mut Columns,
    across: &mut Columns,
    px: &mut [f64],
    py: &mut [f64],
    dp: &mut [f64],
) {
    let nn = ops.n_nodes;
    let el = ElementIndex::new(k);
    for i in 0..nn {
        own.fill(i, state, bathymetry, sigma, el, i, rho_ref, reference);
    }
    px.fill(0.0);
    py.fill(0.0);
    // A head on the element's own interfaces only where the force takes a
    // pressure difference below
    if let Some((head, _)) = head {
        head.clear_subcells(k);
    }

    // An element on the 2D kernel's subcells (a thin column, or one under
    // twice the thin depth) moves its layers through the subcell interfaces
    // (`LayerTransport`), so the force goes along those, not its pairs
    let flow_depth = |i: usize| state.eta.get(k, i) - flow_bed.get(el, i);
    let on_subcells = on_subcells((0..nn).map(flow_depth), own.subcell_depth);
    // The faces keep their direct edges (the two sides of a face are two
    // columns at one place), and the subcell interfaces do unless their
    // transports are routed (`ReferenceFields::shore_routes`): σ-pairs
    // there under the routes
    let direct = match form {
        PressureGradientForm::EqualHeights => PressureGradientForm::SigmaPairs,
        other => other,
    };
    if own.wet[..nn].iter().all(|&w| w) && !on_subcells {
        // The element's displacement about its reference, if any
        let displacement = reference.map_or(0.0, |fields| fields.displacement[k]);
        dg_volume_term(k, ops, geom, form, metric, displacement, own, px, py, dp);
    } else if probe_force() & 1 == 0 {
        // The force along the subcell interfaces between its columns that
        // are not thin: the adjoint of the layers' fluxes there
        let (shore, shallow_lines, shore_routes, displacement) = reference.map_or(
            (ShorePairing::ColumnTransports, false, false, 0.0),
            |fields| {
                (
                    fields.shore,
                    fields.shallow_lines,
                    fields.shore_routes,
                    fields.displacement[k],
                )
            },
        );
        subcell_interface_term(
            k,
            mesh,
            ops,
            geom,
            sigma,
            if shore_routes { form } else { direct },
            displacement,
            shore,
            shallow_lines,
            &state.eta.data,
            &flow_bed.data,
            head.filter(|_| probe_force() & 128 == 0),
            own,
            px,
            py,
            dp,
        );
    }

    // Face terms: LIFT (n·(p* − p⁻)), p* − p⁻ = ½ Δp at a common depth
    let (nfn, nl) = (ops.n_face_nodes, own.n_levels);
    let shore = on_subcells || !own.wet[..nn].iter().all(|&w| w);
    if shore && probe_force() & 2 != 0 {
        return;
    }
    for f in 0..4 {
        let Some(nb) = mesh.neighbor(el, f) else {
            continue;
        };
        let nb_el = ElementIndex::new(nb.element);
        for fi in 0..nfn {
            let nb_node = ops.face_nodes[nb.face][nfn - 1 - fi];
            across.fill(
                fi, state, bathymetry, sigma, nb_el, nb_node, rho_ref, reference,
            );
        }
        // Every interior face takes the head, as every subcell interface
        // of a shore element does (`MassFluxHead`, "Where the head is
        // taken"; the probes' bits take it from all faces, or from those
        // between two shore elements)
        let headed = head.filter(|_| {
            probe_force() & 64 == 0
                && (probe_force() & 32 == 0
                    || !(shore && own.shore_element(state, bathymetry, flow_bed, nb_el, nn)))
        });
        for (fi, &node) in ops.face_nodes[f].iter().enumerate() {
            // The two sides of a face are at one height: no displacement
            // term (their pressures hold their own elements')
            pressure_differences(&own.view(node), &across.view(fi), direct, 0.0, dp);
            if let Some((head, rho_0)) = head {
                // The layers' shares Δσ_l of a flux through the face do the
                // work Σ_l Δσ_l Δp_l against these differences
                let mean: f64 = match headed {
                    Some(_) => dp.iter().zip(sigma.d_sigma()).map(|(dp, ds)| dp * ds).sum(),
                    None => 0.0,
                };
                head.set_face(k, f, fi, mean / rho_0);
            }
            let normal = geom.normal(k, f, fi);
            let lift_scale = geom.lift_scale(k, f, fi, node);
            if shore && probe_force() & 4 != 0 {
                let mean: f64 = dp.iter().zip(sigma.d_sigma()).map(|(dp, ds)| dp * ds).sum();
                dp.iter_mut().for_each(|dp| *dp -= mean);
            }
            for (l, &dp) in dp.iter().enumerate() {
                let jump = 0.5 * dp;
                if jump == 0.0 {
                    continue;
                }
                let (jx, jy) = (lift_scale * normal.0 * jump, lift_scale * normal.1 * jump);
                for i in 0..nn {
                    let lift = ops.lift[f][(i, fi)];
                    px[i * nl + l] += lift * jx;
                    py[i * nl + l] += lift * jy;
                }
            }
        }
    }
}

/// The derivative coefficients of the pair of nodes `(i, j)` of element `k`:
/// `(Dx, Dy)_ij` (the force at `i`) and `(Dx, Dy)_ji` (at `j`), with the
/// contravariant vectors the pair is differenced with at each node, each
/// node's own or both their mean (`averaged`, see "Curvilinear elements").
/// The pressure gradient's volume term and its adjoint
/// ([`add_reference_advection`]) take the same.
#[inline]
fn pair_derivatives(
    ops: &DGOperators2D,
    geom: &GeometricFactors2D,
    k: usize,
    i: usize,
    j: usize,
    averaged: bool,
) -> [(f64, f64); 2] {
    pair_coefficients(
        [geom.contravariant(k, i), geom.contravariant(k, j)],
        [geom.jacobian_inv(k, i), geom.jacobian_inv(k, j)],
        [
            (ops.dr[(i, j)], ops.ds[(i, j)]),
            (ops.dr[(j, i)], ops.ds[(j, i)]),
        ],
        averaged,
    )
}

/// [`pair_derivatives`] of a pair `(i, j)` from the nodes' contravariant
/// vectors `(J∇r, J∇s)`, their `1/J` and the differentiation matrices'
/// entries `(D_r, D_s)` at `(i, j)` and at `(j, i)`.
#[inline]
pub fn pair_coefficients(
    contravariant: [((f64, f64), (f64, f64)); 2],
    jacobian_inv: [f64; 2],
    d: [(f64, f64); 2],
    averaged: bool,
) -> [(f64, f64); 2] {
    let [(ar_i, as_i), (ar_j, as_j)] = contravariant;
    let [j_inv_i, j_inv_j] = jacobian_inv;
    let ((ar_ij, as_ij), (ar_ji, as_ji)) = if averaged {
        let mean = |a: (f64, f64), b: (f64, f64)| (0.5 * (a.0 + b.0), 0.5 * (a.1 + b.1));
        let m = (mean(ar_i, ar_j), mean(as_i, as_j));
        (m, m)
    } else {
        ((ar_i, as_i), (ar_j, as_j))
    };
    let [(dr_ij, ds_ij), (dr_ji, ds_ji)] = d;
    [
        (
            j_inv_i * (ar_ij.0 * dr_ij + as_ij.0 * ds_ij),
            j_inv_i * (ar_ij.1 * dr_ij + as_ij.1 * ds_ij),
        ),
        (
            j_inv_j * (ar_ji.0 * dr_ji + as_ji.0 * ds_ji),
            j_inv_j * (ar_ji.1 * dr_ji + as_ji.1 * ds_ji),
        ),
    ]
}

/// The DG volume term of `pressure_gradient_element`: `Σ_j Dx_ij Δp_ij`,
/// with `Δp_ji = −Δp_ij`, and the metric of the pair in the advection's form
/// (see "Curvilinear elements"); `displacement` is the element's (see
/// [`pressure_differences`]).
#[allow(clippy::too_many_arguments)]
fn dg_volume_term(
    k: usize,
    ops: &DGOperators2D,
    geom: &GeometricFactors2D,
    form: PressureGradientForm,
    metric: MetricForm,
    displacement: f64,
    own: &Columns,
    px: &mut [f64],
    py: &mut [f64],
    dp: &mut [f64],
) {
    let (nn, nl) = (ops.n_nodes, own.n_levels);
    let averaged = metric.averaged_on(geom, k);
    for i in 0..nn {
        let a = own.view(i);
        // The pairs on a GLL line alone: off the lines `D_r` and `D_s` are
        // zero (`DGOperators2D::line_nodes`)
        for j in ops.line_nodes(i).filter(|&j| j > i) {
            let b = own.view(j);
            let [(dx_ij, dy_ij), (dx_ji, dy_ji)] = pair_derivatives(ops, geom, k, i, j, averaged);
            pressure_differences(&a, &b, form, displacement, dp);
            for (l, &dp) in dp.iter().enumerate() {
                px[i * nl + l] += dx_ij * dp;
                py[i * nl + l] += dy_ij * dp;
                px[j * nl + l] -= dx_ji * dp;
                py[j * nl + l] -= dy_ji * dp;
            }
        }
    }
}

/// The force within an element with a thin column, about a reference: such
/// an element moves its layers through the GLL subcell interfaces of the 2D
/// wet/dry kernel, between two columns that are not thin with the central
/// average of their own transports, corrected to the barotropic flux `F̄` by
/// their shares `Δσ_l` ([`crate::solver::rhs::subcell_layer_fluxes`]):
///
/// ```text
///     q_l = ½ m·(c_a Q′_a,l + c_b Q′_b,l) + Δσ_l F̄,      Q′_l = Q_l − Δσ_l Q̄
/// ```
///
/// (`m` the interface's metric, `c` the columns'
/// [`crate::solver::rhs::shear_shares`]: one but beside a column of less than
/// half the depth). The reference is advected by the tangent along the
/// interface ([`add_reference_advection`]) with `q_l`, and the force is the
/// adjoint of that. With `Δp_l` the pair's pressure
/// differences, `⟨Δp⟩ = Σ_l Δσ_l Δp_l` their mean over the column and `w`
/// the line's quadrature weight, the shear's part gives
///
/// ```text
///     ∂p/∂x at a and at b, level l:  ½ w m c_node (Δp_l − ⟨Δp⟩) / m_node,
/// ```
///
/// and `F̄`'s the same at every level: for the central flux of the columns'
/// transports, `F̄ = ½ m·(Q̄_a + Q̄_b)` ([`ShorePairing::ColumnTransports`]),
/// `½ w m ⟨Δp⟩ / m_node`, so that with `c = 1` the two add up to the pair's
/// own `Δp_l`; for the flux of the 2D kernel's first-order subcells about rest,
/// `F̄ = ½ m·(h*_a ū_a + h*_b ū_b)` ([`ShorePairing::InterfaceDepths`]), that
/// times `h*/D` at each node, its side's depth at the interface over its own
/// column's: a column's velocity moves the interface's depth of water, not
/// its own.
///
/// With `form` [`PressureGradientForm::EqualHeights`]
/// ([`ReferenceFields::shore_routes`]) each level's share of the flux
/// crosses the interface along its route, and `Δp_l` is the route's: the
/// σ-pairs differences of its hops, between cells at most a layer apart in
/// height ([`pressure_differences`]), where the σ-pair of a level joins
/// cells as far apart as the two beds.
///
/// **Lines that keep the flux differencing** (`shallow_lines`;
/// [`ReferenceFields::shallow_lines`]). On a line of
/// [`deep_lines`] the 2D kernel moves the water by its pairs, and the layers
/// take their shares of what passes each cut ([`add_pair_fluxes`]): pair
/// `(a, b)` sends `2 w_a D_ab ½ m_ab·(Q̄_a + Q̄_b)` through the cuts from `a`
/// to `b − 1`, `m_ab` the mean of the two nodes' metrics. Each cut advects
/// the reference along its own tangent, so the pair's flux works against the
/// sum of its cuts' mean pressure differences, and the adjoint of `F̄` is,
/// with `𝒫_c = ⟨Δp⟩` of cut `c` and `S_a = Σ_{c<a} 𝒫_c`:
///
/// ```text
///     ∂p/∂x at a, every level:  w Σ_{b≠a} w_a D_ab m_ab (S_b − S_a) / m_node
/// ```
///
/// the split form's derivative of the line's cumulative mean pressure, with
/// the columns' own depths (the pairs' flux is central in the transports).
/// At P1 it is the central flux's term above. The lines with a shallow node
/// keep the interfaces' form, and the shear has it on every line.
///
/// `bed`: the 2D kernel's, the depth-mean flow's own where it has one (the
/// columns in `own` are the layers', and so are the depths of `c`). A column
/// whose flow is dry on it takes nothing of the mean.
///
/// `head`: where the interfaces' heads of the 2D mass flux go, the same
/// means over `ρ₀` ([`MassFluxHead`]), and `ρ₀`. A line that keeps the flux
/// differencing reads none, and has them for the step of the pass in which a
/// node of it turns shallow.
#[allow(clippy::too_many_arguments)]
fn subcell_interface_term(
    k: usize,
    mesh: &Mesh2D,
    ops: &DGOperators2D,
    geom: &GeometricFactors2D,
    sigma: &SigmaGrid,
    form: PressureGradientForm,
    displacement: f64,
    shore: ShorePairing,
    shallow_lines: bool,
    eta: &[f64],
    bed: &[f64],
    head: Option<(&MassFluxHead, f64)>,
    own: &Columns,
    px: &mut [f64],
    py: &mut [f64],
    dp: &mut [f64],
) {
    let (n1, nn, nl) = (ops.n_1d, ops.n_nodes, own.n_levels);
    let (w, d1) = (&ops.weights_1d, &ops.dr_1d_row_major);
    let mut metric = [(0.0, 0.0); MAX_N_1D];
    let mut interfaces = [(0.0, 0.0); MAX_N_1D + 1];
    // The lines the 2D kernel keeps on its pairs, and the mean pressure
    // differences of such a line's cuts, summed from its first node
    let deep = if shallow_lines {
        deep_lines(n1, |i| eta[k * nn + i] - bed[k * nn + i], own.subcell_depth)
    } else {
        0
    };
    let mut summed = [0.0; MAX_N_1D];
    // The depths each side's velocity carries through the interfaces
    let depths = match shore {
        ShorePairing::ColumnTransports => None,
        ShorePairing::InterfaceDepths { h_min } => {
            let mut depths = [[0.0; 2]; MAX_INTERFACES];
            interface_depths(mesh, ops, geom, k, eta, bed, h_min, &mut depths);
            Some(depths)
        }
    };
    for dir in 0..2 {
        for line in 0..n1 {
            let affine = line_metric(ops, geom, k, dir, line, &mut metric[..n1]);
            telescoped_interfaces(w, d1, &metric[..n1], affine, &mut interfaces);
            let pairs = is_deep_line(deep, n1, dir, line);
            for a in 0..n1 - 1 {
                let (i, j) = (line_node(n1, dir, line, a), line_node(n1, dir, line, a + 1));
                if !(own.wet[i] && own.wet[j]) {
                    debug_assert!(!pairs, "a thin column on a line without a shallow node");
                    continue;
                }
                pressure_differences(&own.view(i), &own.view(j), form, displacement, dp);
                let mean: f64 = dp.iter().zip(sigma.d_sigma()).map(|(dp, ds)| dp * ds).sum();
                if let Some((head, rho_0)) = head {
                    head.set_subcell(k, subcell_slot(n1, dir, line, a), mean / rho_0);
                }
                summed[a + 1] = summed[a] + mean;
                let (mx, my) = interfaces[a + 1];
                // The shear is over the layers' own depths, the mean over the
                // depth-mean flow's
                let layers = |i: usize| own.surface[i] - own.bed[i];
                let shear = shear_shares(layers(i), layers(j));
                // What each end's depth-mean velocity carries, over its own
                // depth: none of it here on a line of pairs (below)
                let flow = match depths {
                    _ if pairs => [0.0; 2],
                    Some(depths) => {
                        let depth = |i: usize| eta[k * nn + i] - bed[k * nn + i];
                        let carried = depths[subcell_slot(n1, dir, line, a)];
                        [
                            share_of(carried[0], depth(i)),
                            share_of(carried[1], depth(j)),
                        ]
                    }
                    None => [1.0; 2],
                };
                for (end, node) in [i, j].into_iter().enumerate() {
                    let scale = 0.5 * w[line] / geom.node_mass(k, node);
                    let (shear, rest) = (shear[end], (flow[end] - shear[end]) * mean);
                    let row = node * nl..(node + 1) * nl;
                    for ((px, py), dp) in px[row.clone()].iter_mut().zip(&mut py[row]).zip(&*dp) {
                        let force = scale * (shear * dp + rest);
                        *px += force * mx;
                        *py += force * my;
                    }
                }
            }
            if !pairs {
                continue;
            }
            // The adjoint of the pairs' water through the cuts between them
            for a in 0..n1 {
                for b in a + 1..n1 {
                    let through = w[line] * w[a] * d1[a * n1 + b] * (summed[b] - summed[a]);
                    let mx = 0.5 * (metric[a].0 + metric[b].0);
                    let my = 0.5 * (metric[a].1 + metric[b].1);
                    for node in [line_node(n1, dir, line, a), line_node(n1, dir, line, b)] {
                        let scale = through / geom.node_mass(k, node);
                        for l in 0..nl {
                            px[node * nl + l] += scale * mx;
                            py[node * nl + l] += scale * my;
                        }
                    }
                }
            }
        }
    }
}

/// The reference stratification at a stage's levels (see "About a
/// reference"): what the pressure gradient ([`compute_pressure_gradient`])
/// and the tracers' advection ([`add_reference_advection`], and the vertical
/// reconstruction about it, [`crate::solver::rhs::AdvectedTracer::reference`])
/// read of it. All `[element][node][level]` but the displacements.
#[derive(Clone, Debug, Default)]
pub struct ReferenceFields {
    /// `T̄` and `S̄` at the layer centres.
    pub tracers: [Vec<f64>; 2],
    /// Their gradients over each layer,
    /// `γ = (C̄(z_{l+½}) − C̄(z_{l−½})) / H_z` between the σ-surfaces that
    /// bound it (zero in a column without water).
    pub gradients: [Vec<f64>; 2],
    /// `ρ̄`, the density of `(T̄, S̄)`, at the layer centres.
    pub density: Vec<f64>,
    /// The stratification `Γ = −(ρ_T γ^T + ρ_S γ^S)` of each layer, with the
    /// equation of state's partials at the layer centre's `(T̄, S̄)`
    /// (positive where the reference is statically stable).
    pub stratification: Vec<f64>,
    /// The stratification's residual `g = Γ⁺ − α − β z` about each
    /// column's own line in `z` (least squares over the column's layers,
    /// weighted by their thickness; `Γ⁺ = max(Γ, 0)`): the shape an
    /// element's displacement is measured and its tracer error taken back
    /// with ([`Self::set_displacements`], [`add_reference_advection`]).
    /// Orthogonal to a constant and to `z` in every column, so an anomaly
    /// that is uniform or linear in `z` in each column is no displacement.
    pub residual: Vec<f64>,
    /// The displacement `κ` (m) of every element's stratification about the
    /// reference, `[element]` ([`Self::set_displacements`]).
    pub displacement: Vec<f64>,
    /// The flux through a shore element's subcell interfaces that the
    /// depth-mean force is the adjoint of.
    pub shore: ShorePairing,
    /// With [`PressureGradientForm::EqualHeights`]: the force
    /// along a shore element's own interfaces takes the routes' pressure
    /// differences, as the tracers cross them along their routes
    /// ([`LayerTransport::shore_routes`]; the two are set together,
    /// `Hydrostatic3D::with_shore_routes`). Off: the σ-pairs'.
    pub shore_routes: bool,
    /// Whether the 2D kernel keeps the flux differencing on a shore
    /// element's lines without a shallow node
    /// ([`crate::solver::rhs::SubcellReconstruction::BedOnShallowLines`],
    /// [`deep_lines`]; `ShoreScheme::ShallowLines`): the depth-mean
    /// force along such a line is then the adjoint of the pairs' water
    /// through its cuts ([`subcell_interface_term`]), and the step's bound counts
    /// their couplings. Off: every line of a shore element is on the
    /// subcells.
    pub shallow_lines: bool,
    /// The reference's jump along an edge under which the edge takes no
    /// share of it, per tracer: [`CHORD_FLOOR`] times the profile's range
    /// ([`Self::fill`]; none before).
    pub chord_floor: [f64; 2],
    /// The free surface the fields of each column were last filled at
    /// (`[element][node]`, NaN before the first): [`Self::fill`] leaves an
    /// element whose columns have not moved as it is.
    filled_at: Vec<f64>,
}

impl ReferenceFields {
    /// `profile` at the levels of the columns of `elements` at `state`'s
    /// `η`, with the density `density(T, S)` and its partials
    /// `partials(T, S) = (∂ρ/∂T, ∂ρ/∂S)` (the state's equation of state).
    /// A layer's gradient is the reference's mean over the layer, so that
    /// the gradients of a column add up to the reference's change over it
    /// whatever the levels resolve.
    ///
    /// The fields are functions of the columns' `η` alone, so an element
    /// whose `η` is that of its last fill is left as it is (a stage's
    /// pressure gradient and its transport take the same levels, and a fluid
    /// at rest never moves them): the same profile, equation of state, bed
    /// and levels must be given every time (a new [`Self::default`] for
    /// others).
    #[allow(clippy::too_many_arguments)]
    pub fn fill(
        &mut self,
        profile: &TracerReferenceProfile,
        density: impl Fn(f64, f64) -> f64 + Sync,
        partials: impl Fn(f64, f64) -> (f64, f64) + Sync,
        state: &Solution3D,
        bathymetry: &Bathymetry2D,
        sigma: &SigmaGrid,
        elements: Blocks,
    ) {
        let (nn, nl) = (state.n_nodes, sigma.n_levels());
        let n = state.n_elements * nn * nl;
        self.chord_floor = profile.view().ranges().map(|range| CHORD_FLOOR * range);
        let Self {
            tracers: [temp, salt],
            gradients: [temp_gradient, salt_gradient],
            density: rho,
            stratification,
            residual,
            displacement,
            filled_at,
            ..
        } = self;
        for field in [
            &mut *temp,
            &mut *salt,
            &mut *temp_gradient,
            &mut *salt_gradient,
            &mut *rho,
            &mut *stratification,
            &mut *residual,
        ] {
            field.resize(n, 0.0);
        }
        displacement.resize(state.n_elements, 0.0);
        filled_at.resize(state.n_elements * nn, f64::NAN);
        let (sigma_rho, sigma_w) = (sigma.sigma_rho(), sigma.sigma_w());
        // 1/Δσ of every layer: a layer's thickness is Δσ times the depth
        assert!(nl <= MAX_LEVELS, "at most {MAX_LEVELS} levels, not {nl}");
        let mut inverse_d_sigma = [0.0; MAX_LEVELS];
        inverse_layer_thicknesses(sigma_w, &mut inverse_d_sigma);
        for_each_block(
            elements,
            [
                &mut temp[..],
                &mut salt[..],
                &mut temp_gradient[..],
                &mut salt_gradient[..],
                &mut rho[..],
                &mut stratification[..],
                &mut residual[..],
                &mut filled_at[..],
            ],
            || (),
            |_,
             k,
             [
                temp,
                salt,
                temp_gradient,
                salt_gradient,
                rho,
                stratification,
                residual,
                filled_at,
            ]| {
                let eta_k = &state.eta.data[k * nn..(k + 1) * nn];
                if filled_at.iter().zip(eta_k).all(|(a, b)| a == b) {
                    return;
                }
                filled_at.copy_from_slice(eta_k);
                for (i, &eta) in eta_k.iter().enumerate() {
                    let column = i * nl..(i + 1) * nl;
                    reference_column(
                        |z| profile.at(z),
                        &density,
                        &partials,
                        eta,
                        bathymetry.data[k * nn + i],
                        [sigma_rho, sigma_w, sigma.d_sigma()],
                        &inverse_d_sigma[..nl],
                        ReferenceColumn {
                            tracers: [&mut temp[column.clone()], &mut salt[column.clone()]],
                            gradients: [
                                &mut temp_gradient[column.clone()],
                                &mut salt_gradient[column.clone()],
                            ],
                            density: &mut rho[column.clone()],
                            stratification: &mut stratification[column.clone()],
                            residual: &mut residual[column],
                        },
                    );
                }
            },
        );
    }

    /// Set the displacement of the elements of `elements` from `state`'s
    /// density (after [`Self::fill`] on them): the part of the anomaly
    /// `ρ′ = ρ − ρ̄` that is a displacement of the element's stratification
    /// (whose anomaly is `κ Γ`),
    ///
    /// ```text
    ///     κ = Σ m H_z g ρ′ / Σ m H_z g Γ⁺,
    /// ```
    ///
    /// over the element's columns at least `min_column_depth` deep, with `g`
    /// the stratification's residual about each column's own line in `z`
    /// ([`Self::residual`]): the regression of the anomaly on the
    /// stratification within the columns. An anomaly that is uniform or
    /// linear in `z` in each column has none (the trapezoid rule's force of
    /// it is exact), and `κ Γ` has `κ`.
    ///
    /// Where the levels see no residual in the stratification (one or two
    /// levels, or a reference quadratic in `z` over the element, to
    /// [`RESIDUAL_FLOOR`]) they cannot tell a displacement from an offset,
    /// and the element's mean anomaly counts as one, `g = 1`:
    /// `κ = Σ m H_z ρ′ / Σ m H_z Γ⁺` over its stratified layers. The
    /// element's tracer error is taken back in the same shape either way
    /// ([`add_reference_advection`]), so the inventories are kept always;
    /// in this case a state offset from its reference is not held at rest
    /// where the tangents make an error.
    pub fn set_displacements(
        &mut self,
        state: &Solution3D,
        geom: &GeometricFactors2D,
        bathymetry: &Bathymetry2D,
        sigma: &SigmaGrid,
        min_column_depth: f64,
        elements: Blocks,
    ) {
        let (nn, nl) = (state.n_nodes, sigma.n_levels());
        let (density, stratification, residual) =
            (&self.density, &self.stratification, &self.residual);
        let d_sigma = sigma.d_sigma();
        for_each_block(
            elements,
            [&mut self.displacement[..state.n_elements]],
            || (),
            |_, k, [displacement]| {
                let (nodes, block) = (k * nn..(k + 1) * nn, k * nn * nl..(k + 1) * nn * nl);
                displacement[0] = element_displacement(
                    &state.eta.data[nodes.clone()],
                    &bathymetry.data[nodes.clone()],
                    &geom.mass[nodes],
                    &state.rho[block.clone()],
                    ElementReference {
                        density: &density[block.clone()],
                        stratification: &stratification[block.clone()],
                        residual: &residual[block],
                    },
                    d_sigma,
                    min_column_depth,
                );
            },
        );
    }

    /// A bound (1/s) on the frequency of the reference's internal waves
    /// along the σ-levels of element `k` (after [`Self::fill`] on it): of
    /// the oscillation in which the flow along a pair of nodes on a sloping
    /// level displaces the stratification, [`add_reference_advection`], and
    /// the anomaly's pressure gradient pushes back. `buoyancy` is `g/ρ₀`;
    /// `scratch` holds five numbers per node. In an element with a column
    /// thinner than `min_column_depth` the edges are the subcell interfaces
    /// between its other columns (below).
    ///
    /// In the pseudo-energy's coordinates, `r = ρ′ √(g m H_z/Γ)` and
    /// `v = u √(ρ₀ m H_z)`, the pairs' part of the operator linearised about
    /// rest is `[[0, −Bᵀ], [B, 0]]` on each level, with
    ///
    /// ```text
    ///     B[i; i]  =  ½ N_i Σ_j (z_j − z_i) D_ij              (½ N ∇_σ z)
    ///     B[i; j]  = −½ N_i (z_j − z_i) √(m_j D_j / m_i D_i) D_ji
    /// ```
    ///
    /// (`N² = (g/ρ₀) Γ`, `D_ij` the pair's derivative coefficients, `D_i`
    /// the depth): frequencies `N |∇_σ z|`, the buoyancy frequency times
    /// the slope of the level. Its eigenvalues are `±i` times `B`'s singular
    /// values, at most `√(‖B‖₁ ‖B‖∞)`: the row and column sums here, with
    /// `z_j − z_i = (1 + σ)(η_j − η_i) − σ (B_j − B_i)` bounded over the
    /// levels by each column's largest `N` and largest `N |σ|`. The
    /// element's displacement adds a term of rank one to `B`, which this
    /// bound does not count; the gate measures the bound against the
    /// operator with it (1.2 to 1.5 times its largest singular value).
    /// [`Self::sloping_level_frequency`] measures that value.
    ///
    /// Along a subcell interface between the columns `a` and `b` layer `l`
    /// carries `w ½ m·(c_a Q′_a,l + c_b Q′_b,l) + Δσ_l w ½ m·(f_a Q̄_a + f_b Q̄_b)`:
    /// the shear with its shares `c` ([`shear_shares`]) and the mean with
    /// `f = 1`, or with the interfaces' depths in the flux
    /// ([`ShorePairing::InterfaceDepths`], which needs the `mesh`)
    /// `f = h*/D`. Over the levels of the pair, `B`'s blocks are then
    ///
    /// ```text
    ///     B[a; a]  = ¼ w m / m_a                       diag(N_al (z_b − z_a)_l) L_a
    ///     B[a; b]  = ¼ w m √(D_b / (m_a m_b D_a))      diag(N_al (z_b − z_a)_l) L_b
    ///     L        = c (I − s sᵀ) + f s sᵀ,            s_l = √Δσ_l,  |s| = 1,
    /// ```
    ///
    /// of norm at most the largest `|N_al (z_b − z_a)_l|` times `max(c, f)`;
    /// and `‖B‖₂` is at most the root of the largest row sum of its blocks'
    /// norms times the largest column sum. An element on the 2D kernel's
    /// subcells (a column under `subcell_depth`) has the subcell
    /// interfaces' bound whether or not a column is thin.
    ///
    /// Over a `flow_bed` of the depth-mean flow's own the subcells and the
    /// interfaces' depths are that bed's, and the depth mean of a column's
    /// velocity displaces `√κ` times as much
    /// ([`SlopingElement::mean_gain`]): `√κ f` for `f` above, the shear as it
    /// was.
    #[allow(clippy::too_many_arguments)]
    pub fn sloping_level_rate(
        &self,
        state: &Solution3D,
        mesh: &Mesh2D,
        ops: &DGOperators2D,
        geom: &GeometricFactors2D,
        bathymetry: &Bathymetry2D,
        flow_bed: Option<&Bathymetry2D>,
        sigma: &SigmaGrid,
        buoyancy: f64,
        min_column_depth: f64,
        subcell_depth: f64,
        metric: MetricForm,
        k: usize,
        scratch: &mut [f64],
    ) -> f64 {
        let (nn, nl) = (ops.n_nodes, sigma.n_levels());
        let (eta, bed) = (&state.eta.data, &bathymetry.data);
        let flow_bed = flow_bed.map(|own| &own.data[..]);
        // The 2D kernel's bed
        let own = flow_bed.unwrap_or(bed);
        let depth = |i: usize| eta[k * nn + i] - bed[k * nn + i];
        let flow_depth = |i: usize| eta[k * nn + i] - own[k * nn + i];
        let shore = on_subcells((0..nn).map(flow_depth), subcell_depth)
            || on_subcells((0..nn).map(depth), min_column_depth);
        // Its lines on the 2D kernel's pairs, if that keeps any
        let deep = if self.shallow_lines && shore {
            deep_lines(ops.n_1d, flow_depth, subcell_depth)
        } else {
            0
        };
        let element = CpuElement::new(ops, geom, eta, bed, metric, k)
            .with_flow_bed(flow_bed)
            .with_subcells(shore)
            .with_deep_lines(deep);
        let mut rate = |element: &CpuElement| {
            sloping_level_rate_of(
                element,
                &self.stratification[k * nn * nl..(k + 1) * nn * nl],
                sigma.sigma_rho(),
                buoyancy,
                min_column_depth,
                scratch,
            )
        };
        // With its interfaces' depths, if it is a shore element and the
        // force is their flux's adjoint
        match self.shore {
            ShorePairing::InterfaceDepths { h_min } if shore => {
                let mut depths = [[0.0; 2]; MAX_INTERFACES];
                interface_depths(mesh, ops, geom, k, eta, own, h_min, &mut depths);
                rate(&element.with_interface_depths(&depths))
            }
            _ => rate(&element),
        }
    }

    /// The largest frequency (1/s) of the reference's waves along the
    /// σ-levels of element `k`, measured: the largest singular value of the
    /// element's operator `B` of [`Self::sloping_level_rate`] with the
    /// element's displacement in it, by power iteration on `BᵀB` (from
    /// below; to 0.03 % between two iterations, 40 at most: within 1 % of
    /// it on the gate's elements). `None` for an
    /// element with a column thinner than `min_column_depth`, whose flow
    /// along the interfaces is the barotropic pass's. `scratch` holds five
    /// numbers per node and level.
    ///
    /// `B` is applied pair by pair as [`add_reference_advection`] applies it
    /// at rest in the reference, in the pseudo-energy's coordinates with
    /// `g/ρ₀` (`buoyancy`) taken into `n = √((g/ρ₀) Γ⁺)`: with a velocity
    /// `v` in them, the pair `(i, j)` on level `l` carries the half flux
    ///
    /// ```text
    ///     h = ½ √Δσ_l [√(m_i D_i) D_ij·v_i − √(m_j D_j) D_ji·v_j]
    /// ```
    ///
    /// and makes `n_a (z_j − z_i) h / √(m_a D_a Δσ_l)` at each end `a`, the
    /// tangent's advection. The displacement takes back, in the shape `s`
    /// of [`add_reference_advection`]'s last step (`g` or 1),
    ///
    /// ```text
    ///     −s_a n_a √(m_a D_a Δσ_l) / W  ·  Σ_pairs h e,
    ///     e = 2 (ρ̄_j − ρ̄_i) + (Γ_i + Γ_j)(z_j − z_i),     W = Σ m D Δσ Γ⁺ s,
    /// ```
    ///
    /// the density the tangents' errors of `T̄` and `S̄` add up to along the
    /// edge (with the equation of state's partials taken as one along it:
    /// exact for a linear one; the force's displacement term,
    /// [`Self::set_displacements`], is this one's transpose as it stands).
    ///
    /// Over a `flow_bed` of the depth-mean flow's own `v` is first taken
    /// through the depth means' gain ([`SlopingElement::mean_gain`]).
    #[allow(clippy::too_many_arguments)]
    pub fn sloping_level_frequency(
        &self,
        state: &Solution3D,
        ops: &DGOperators2D,
        geom: &GeometricFactors2D,
        bathymetry: &Bathymetry2D,
        flow_bed: Option<&Bathymetry2D>,
        sigma: &SigmaGrid,
        buoyancy: f64,
        min_column_depth: f64,
        subcell_depth: f64,
        metric: MetricForm,
        k: usize,
        scratch: &mut [f64],
    ) -> Option<f64> {
        let (nn, nl) = (ops.n_nodes, sigma.n_levels());
        assert!(nl <= MAX_LEVELS, "at most {MAX_LEVELS} levels, not {nl}");
        // An element on the subcells has no pairs to measure
        let element = CpuElement::new(ops, geom, &state.eta.data, &bathymetry.data, metric, k)
            .with_flow_bed(flow_bed.map(|own| &own.data[..]));
        if on_subcells((0..nn).map(|i| element.flow_depth(i)), subcell_depth) {
            return None;
        }
        let block = k * nn * nl..(k + 1) * nn * nl;
        sloping_level_frequency_of(
            &element,
            ElementReference {
                density: &self.density[block.clone()],
                stratification: &self.stratification[block.clone()],
                residual: &self.residual[block],
            },
            sigma.sigma_rho(),
            sigma.d_sigma(),
            buoyancy,
            min_column_depth,
            scratch,
        )
    }

    /// [`Self::sloping_level_frequency`] with the pairs at equal heights
    /// (the routes): the largest frequency of the routes' own operator
    /// ([`route_frequency_of`]). `scratch` holds eight numbers per node and
    /// level.
    #[allow(clippy::too_many_arguments)]
    pub fn route_frequency(
        &self,
        state: &Solution3D,
        ops: &DGOperators2D,
        geom: &GeometricFactors2D,
        bathymetry: &Bathymetry2D,
        flow_bed: Option<&Bathymetry2D>,
        sigma: &SigmaGrid,
        buoyancy: f64,
        min_column_depth: f64,
        subcell_depth: f64,
        metric: MetricForm,
        k: usize,
        scratch: &mut [f64],
    ) -> Option<f64> {
        let (nn, nl) = (ops.n_nodes, sigma.n_levels());
        assert!(nl <= MAX_LEVELS, "at most {MAX_LEVELS} levels, not {nl}");
        let element = CpuElement::new(ops, geom, &state.eta.data, &bathymetry.data, metric, k)
            .with_flow_bed(flow_bed.map(|own| &own.data[..]));
        if on_subcells((0..nn).map(|i| element.flow_depth(i)), subcell_depth) {
            return None;
        }
        let block = k * nn * nl..(k + 1) * nn * nl;
        route_frequency_of(
            &element,
            ElementReference {
                density: &self.density[block.clone()],
                stratification: &self.stratification[block.clone()],
                residual: &self.residual[block],
            },
            sigma.sigma_rho(),
            sigma.d_sigma(),
            buoyancy,
            min_column_depth,
            scratch,
        )
    }
}

/// An element as the sloping levels' bounds read it
/// ([`ReferenceFields::sloping_level_rate`],
/// [`ReferenceFields::sloping_level_frequency`]): the CPU's from its
/// operators and geometry ([`CpuElement`]), a device's from its tables.
pub trait SlopingElement {
    /// Its nodes, and the nodes along a GLL line.
    fn n_nodes(&self) -> usize;
    fn n_1d(&self) -> usize;
    /// Node `i`'s free surface and bed.
    fn eta(&self, i: usize) -> f64;
    fn bed(&self, i: usize) -> f64;
    /// What the depth mean of node `i`'s velocity displaces over what it
    /// would with the depth-mean flow on the layers' bed: `√κ`, `κ = D/D′`
    /// the flow's depth over the layers' ("Two beds" in
    /// [`crate::time::mode_split`]), one over one bed. The depth-mean
    /// flow's energy is `U²/2D`, so its coordinate in the pseudo-energy is
    /// `U √(ρ₀ m/D)`, and a unit of it moves `√(D/D′)` times the water of a
    /// unit of `√(ρ₀ m D′) ū`; the shear moves over `D′` as it did.
    fn mean_gain(&self, _i: usize) -> f64 {
        1.0
    }
    /// Node `i`'s mass (its GLL weight times `J`).
    fn node_mass(&self, i: usize) -> f64;
    /// The pair `(i, j)`'s derivative coefficients ([`pair_coefficients`],
    /// the volume terms' form).
    fn pair(&self, i: usize, j: usize) -> [(f64, f64); 2];
    /// Whether `D_r` and `D_s` are both zero at `(a, b)`.
    fn apart(&self, a: usize, b: usize) -> bool;
    /// The GLL weight of line `at`.
    fn weight_1d(&self, at: usize) -> f64;
    /// The contravariant directions of line `at`'s (along `dir`) subcell
    /// interfaces into `out[1..n_1d]` (`telescoped_interfaces` of its
    /// `line_metric`).
    fn line_interfaces(&self, dir: usize, at: usize, out: &mut [(f64, f64)]);
    /// The water the velocities of the nodes `a` and `a + 1` of line `at`
    /// (along `dir`) carry through the subcell interface between them, each
    /// over its own column's depth: one for both where the force is the
    /// adjoint of the columns' central flux
    /// ([`ShorePairing::ColumnTransports`]), `h*/D` with the interface's
    /// depths otherwise ([`ShorePairing::InterfaceDepths`]).
    fn interface_shares(&self, _dir: usize, _at: usize, _a: usize) -> [f64; 2] {
        [1.0, 1.0]
    }
    /// Whether the element's flow along its sloping levels is the subcell
    /// interfaces' although none of its columns need be thin: it is on the
    /// 2D kernel's subcells ([`crate::solver::rhs::subcells::on_subcells`]).
    fn on_subcells(&self) -> bool {
        false
    }
    /// The lines of an element on the subcells that keep the flux
    /// differencing ([`deep_lines`]; [`ReferenceFields::shallow_lines`]):
    /// none unless the 2D kernel has them.
    fn deep_lines(&self) -> u32 {
        0
    }
    /// `w_a D_ab ½(Ja_a + Ja_b)` of the nodes `a < b` of line `at` (along
    /// `dir`), with the 1D weights and derivative and the line's
    /// contravariant vectors: the water the pair sends through each cut
    /// between its nodes per unit of the sum of their transports
    /// ([`add_pair_fluxes`], halved). Read on the lines of
    /// [`Self::deep_lines`] alone.
    fn pair_through(&self, _dir: usize, _at: usize, _a: usize, _b: usize) -> (f64, f64) {
        (0.0, 0.0)
    }
}

/// Element `k` of `ops` and `geom`, with the free surface `eta` and the bed
/// `bed` (`[element][node]`), its volume terms in `metric`'s form.
pub struct CpuElement<'a> {
    ops: &'a DGOperators2D,
    geom: &'a GeometricFactors2D,
    eta: &'a [f64],
    bed: &'a [f64],
    /// The depth-mean flow's own bed ([`Self::with_flow_bed`])
    flow_bed: Option<&'a [f64]>,
    k: usize,
    averaged: bool,
    /// Whether it is on the 2D kernel's subcells ([`Self::with_subcells`])
    subcells: bool,
    /// The depths its subcell interfaces carry
    /// ([`Self::with_interface_depths`])
    depths: Option<&'a [[f64; 2]]>,
    /// Its lines that keep the flux differencing
    /// ([`Self::with_deep_lines`])
    deep: u32,
}

impl<'a> CpuElement<'a> {
    pub fn new(
        ops: &'a DGOperators2D,
        geom: &'a GeometricFactors2D,
        eta: &'a [f64],
        bed: &'a [f64],
        metric: MetricForm,
        k: usize,
    ) -> Self {
        Self {
            ops,
            geom,
            eta,
            bed,
            flow_bed: None,
            k,
            averaged: metric.averaged_on(geom, k),
            subcells: false,
            depths: None,
            deep: 0,
        }
    }

    /// With the depth-mean flow on a bed of its own
    /// ([`SlopingElement::mean_gain`]), where it has one.
    pub fn with_flow_bed(mut self, bed: Option<&'a [f64]>) -> Self {
        self.flow_bed = bed;
        self
    }

    /// The depth of the depth-mean flow at node `i`.
    fn flow_depth(&self, i: usize) -> f64 {
        self.eta(i) - self.flow_bed.unwrap_or(self.bed)[self.k * self.ops.n_nodes + i]
    }

    /// On the 2D kernel's subcells or not
    /// ([`SlopingElement::on_subcells`]).
    pub fn with_subcells(mut self, on: bool) -> Self {
        self.subcells = on;
        self
    }

    /// With the depths `depths` of its subcell interfaces
    /// ([`interface_depths`], by slot): the force along them is the adjoint
    /// of the flux of [`ShorePairing::InterfaceDepths`].
    pub fn with_interface_depths(mut self, depths: &'a [[f64; 2]]) -> Self {
        self.depths = Some(depths);
        self
    }

    /// With the lines `lines` ([`deep_lines`]) on the 2D kernel's pairs
    /// ([`SlopingElement::deep_lines`]).
    pub fn with_deep_lines(mut self, lines: u32) -> Self {
        self.deep = lines;
        self
    }
}

impl SlopingElement for CpuElement<'_> {
    fn n_nodes(&self) -> usize {
        self.ops.n_nodes
    }

    fn n_1d(&self) -> usize {
        self.ops.n_1d
    }

    fn eta(&self, i: usize) -> f64 {
        self.eta[self.k * self.ops.n_nodes + i]
    }

    fn bed(&self, i: usize) -> f64 {
        self.bed[self.k * self.ops.n_nodes + i]
    }

    fn mean_gain(&self, i: usize) -> f64 {
        match self.flow_bed {
            Some(_) => share_of(self.flow_depth(i).max(0.0), self.eta(i) - self.bed(i)).sqrt(),
            None => 1.0,
        }
    }

    fn node_mass(&self, i: usize) -> f64 {
        self.geom.node_mass(self.k, i)
    }

    fn pair(&self, i: usize, j: usize) -> [(f64, f64); 2] {
        pair_derivatives(self.ops, self.geom, self.k, i, j, self.averaged)
    }

    fn apart(&self, a: usize, b: usize) -> bool {
        self.ops.dr[(a, b)] == 0.0 && self.ops.ds[(a, b)] == 0.0
    }

    fn weight_1d(&self, at: usize) -> f64 {
        self.ops.weights_1d[at]
    }

    fn line_interfaces(&self, dir: usize, at: usize, out: &mut [(f64, f64)]) {
        let n1 = self.ops.n_1d;
        let mut line = [(0.0, 0.0); MAX_N_1D];
        let affine = line_metric(self.ops, self.geom, self.k, dir, at, &mut line[..n1]);
        telescoped_interfaces(
            &self.ops.weights_1d,
            &self.ops.dr_1d_row_major,
            &line[..n1],
            affine,
            out,
        );
    }

    fn on_subcells(&self) -> bool {
        self.subcells
    }

    fn interface_shares(&self, dir: usize, at: usize, a: usize) -> [f64; 2] {
        let Some(depths) = self.depths else {
            return [1.0, 1.0];
        };
        let n1 = self.ops.n_1d;
        let carried = depths[subcell_slot(n1, dir, at, a)];
        let depth = |a: usize| self.flow_depth(line_node(n1, dir, at, a));
        [
            share_of(carried[0], depth(a)),
            share_of(carried[1], depth(a + 1)),
        ]
    }

    fn deep_lines(&self) -> u32 {
        self.deep
    }

    fn pair_through(&self, dir: usize, at: usize, a: usize, b: usize) -> (f64, f64) {
        let n1 = self.ops.n_1d;
        let (l, r) = (
            node_metric(self.geom, self.k, dir, line_node(n1, dir, at, a)),
            node_metric(self.geom, self.k, dir, line_node(n1, dir, at, b)),
        );
        let through = self.ops.weights_1d[a] * self.ops.dr_1d_row_major[a * n1 + b];
        (through * 0.5 * (l.0 + r.0), through * 0.5 * (l.1 + r.1))
    }
}

/// [`ReferenceFields::sloping_level_rate`] of the element `e` with its
/// reference's stratification `stratification` (`[node][level]`) over the
/// levels `sigma_rho`: a device's bound calls it too. `scratch` holds five
/// numbers per node.
pub fn sloping_level_rate_of<E: SlopingElement>(
    e: &E,
    stratification: &[f64],
    sigma_rho: &[f64],
    buoyancy: f64,
    min_column_depth: f64,
    scratch: &mut [f64],
) -> f64 {
    let (nn, nl) = (e.n_nodes(), sigma_rho.len());
    let wet = |i: usize| e.eta(i) - e.bed(i) >= min_column_depth;
    // Each column's largest N and largest N |σ|
    let (strata, sums) = scratch[..5 * nn].split_at_mut(2 * nn);
    let (largest, deepest) = strata.split_at_mut(nn);
    for i in 0..nn {
        let column = &stratification[i * nl..(i + 1) * nl];
        let (mut n2, mut n2_sigma2) = (0.0_f64, 0.0_f64);
        for (&gamma, &s) in column.iter().zip(sigma_rho) {
            let gamma = gamma.max(0.0);
            n2 = n2.max(gamma);
            n2_sigma2 = n2_sigma2.max(gamma * s * s);
        }
        (largest[i], deepest[i]) = if wet(i) {
            ((buoyancy * n2).sqrt(), (buoyancy * n2_sigma2).sqrt())
        } else {
            (0.0, 0.0)
        };
    }
    if largest.iter().all(|&n| n == 0.0) {
        return 0.0;
    }
    let weight = |i: usize| e.node_mass(i) * (e.eta(i) - e.bed(i));
    if !(0..nn).all(wet) || e.on_subcells() {
        // The subcell interfaces between two columns that are not thin
        let n1 = e.n_1d();
        let (row, columns) = sums.split_at_mut(nn);
        let (column_x, column_y) = columns.split_at_mut(nn);
        // (loops: a device has no `fill`)
        for x in row
            .iter_mut()
            .chain(column_x.iter_mut())
            .chain(column_y.iter_mut())
        {
            *x = 0.0;
        }
        let mut interfaces = [(0.0, 0.0); MAX_N_1D + 1];
        let deep = e.deep_lines();
        for dir in 0..2 {
            for at in 0..n1 {
                let pairs = is_deep_line(deep, n1, dir, at);
                e.line_interfaces(dir, at, &mut interfaces);
                for a in 0..n1 - 1 {
                    let (i, j) = (line_node(n1, dir, at, a), line_node(n1, dir, at, a + 1));
                    if !(wet(i) && wet(j)) {
                        continue;
                    }
                    let (d_eta, d_bed) = ((e.eta(j) - e.eta(i)).abs(), (e.bed(j) - e.bed(i)).abs());
                    // N |z_b − z_a| at most, in each end's stratification
                    let rise = |a: usize| largest[a] * d_eta + deepest[a] * d_bed;
                    // Each velocity's share of its column's depth in the
                    // flux: its shear's, and its mean's on the interface
                    // with its gain
                    let depth = |i: usize| e.eta(i) - e.bed(i);
                    let [mut share_i, mut share_j] = shear_shares(depth(i), depth(j));
                    if pairs {
                        // The cut's mean flux is Σ_c Φ_c·Q̄_c over the line's
                        // nodes, Φ_c the sum of c's pairs across the cut:
                        // the interface's `½ w m` for each of its two nodes
                        // becomes `w Φ_c` for every node of the line
                        for c in 0..n1 {
                            let (mut x, mut y) = (0.0, 0.0);
                            let across = if c <= a { a + 1..n1 } else { 0..a + 1 };
                            for b in across {
                                let through = e.pair_through(dir, at, c.min(b), c.max(b));
                                (x, y) = (x + through.0, y + through.1);
                            }
                            let scale = 2.0 * e.weight_1d(at);
                            let (mx, my) = (scale * x.abs(), scale * y.abs());
                            let node = line_node(n1, dir, at, c);
                            // √(D_c / (m_i m_c D_i)), and for the cut's
                            // other end
                            let (m_c, gain) = (e.node_mass(node), e.mean_gain(node));
                            let cross_i = gain * (weight(node) / weight(i)).sqrt() / m_c;
                            let cross_j = gain * (weight(node) / weight(j)).sqrt() / m_c;
                            row[i] += rise(i) * (mx + my) * cross_i;
                            row[j] += rise(j) * (mx + my) * cross_j;
                            let to_c = rise(i) * cross_i + rise(j) * cross_j;
                            column_x[node] += to_c * mx;
                            column_y[node] += to_c * my;
                        }
                    } else {
                        let flow = e.interface_shares(dir, at, a);
                        share_i = share_i.max(flow[0] * e.mean_gain(i));
                        share_j = share_j.max(flow[1] * e.mean_gain(j));
                    }
                    let (mx, my) = interfaces[a + 1];
                    let (mx, my) = (e.weight_1d(at) * mx.abs(), e.weight_1d(at) * my.abs());
                    let (m_i, m_j) = (e.node_mass(i), e.node_mass(j));
                    let ratio = (weight(j) / weight(i)).sqrt();
                    // √(D_b / (m_a m_b D_a)), and with a and b exchanged
                    let (cross_ij, cross_ji) = (ratio / m_j, 1.0 / (ratio * m_i));
                    row[i] += rise(i) * (mx + my) * (share_i / m_i + share_j * cross_ij);
                    row[j] += rise(j) * (mx + my) * (share_j / m_j + share_i * cross_ji);
                    let to_i = (rise(i) / m_i + rise(j) * cross_ji) * share_i;
                    let to_j = (rise(j) / m_j + rise(i) * cross_ij) * share_j;
                    column_x[i] += to_i * mx;
                    column_y[i] += to_i * my;
                    column_x[j] += to_j * mx;
                    column_y[j] += to_j * my;
                }
            }
        }
        let rows = 0.25 * row.iter().fold(0.0_f64, |m, &r| m.max(r));
        let columns = 0.25
            * column_x
                .iter()
                .zip(&*column_y)
                .fold(0.0_f64, |m, (&x, &y)| m.max(x).max(y));
        return (rows * columns).sqrt();
    }
    // Each velocity's depth mean with its gain, its shear without
    let gain = |i: usize| e.mean_gain(i).max(1.0);
    let (mut rows, mut columns) = (0.0_f64, 0.0_f64);
    for i in 0..nn {
        // ∇η and ∇B at the node, and the sums over the other nodes of
        // its row and of its velocity's two columns
        let (mut grad_eta, mut grad_bed) = ((0.0, 0.0), (0.0, 0.0));
        let (mut row, mut column) = (0.0, (0.0, 0.0));
        for j in (0..nn).filter(|&j| j != i) {
            let [(dx_ij, dy_ij), (dx_ji, dy_ji)] = e.pair(i, j);
            let (d_eta, d_bed) = (e.eta(j) - e.eta(i), e.bed(j) - e.bed(i));
            grad_eta = (grad_eta.0 + dx_ij * d_eta, grad_eta.1 + dy_ij * d_eta);
            grad_bed = (grad_bed.0 + dx_ij * d_bed, grad_bed.1 + dy_ij * d_bed);
            let ratio = (weight(j) / weight(i)).sqrt();
            row += gain(j)
                * (largest[i] * d_eta.abs() + deepest[i] * d_bed.abs())
                * ratio
                * (dx_ji.abs() + dy_ji.abs());
            let from_j = (largest[j] * d_eta.abs() + deepest[j] * d_bed.abs()) / ratio;
            column = (
                column.0 + from_j * dx_ij.abs(),
                column.1 + from_j * dy_ij.abs(),
            );
        }
        let own_x = largest[i] * grad_eta.0.abs() + deepest[i] * grad_bed.0.abs();
        let own_y = largest[i] * grad_eta.1.abs() + deepest[i] * grad_bed.1.abs();
        let gain = gain(i);
        rows = rows.max(0.5 * (gain * (own_x + own_y) + row));
        columns = columns.max(0.5 * gain * (own_x + column.0).max(own_y + column.1));
    }
    (rows * columns).sqrt()
}

/// [`ReferenceFields::sloping_level_frequency`] of the element `e` with its
/// reference `reference` (`[node][level]`) over the levels `sigma_rho`,
/// `d_sigma` (at most [`MAX_LEVELS`]): a device's bound calls it too.
/// `scratch` holds five numbers per node and level.
///
/// With the depth means' gain ([`SlopingElement::mean_gain`]) the operator is
/// `B S`, `S` the gain on each column's depth mean (`gain_depth_means`).
pub fn sloping_level_frequency_of<E: SlopingElement>(
    e: &E,
    reference: ElementReference<'_>,
    sigma_rho: &[f64],
    d_sigma: &[f64],
    buoyancy: f64,
    min_column_depth: f64,
    scratch: &mut [f64],
) -> Option<f64> {
    let (nn, nl) = (e.n_nodes(), d_sigma.len());
    let eta = |i: usize| e.eta(i);
    let depth = |i: usize| e.eta(i) - e.bed(i);
    if !(0..nn).all(|i| depth(i) >= min_column_depth) {
        return None;
    }
    let ElementReference {
        density,
        stratification,
        residual,
    } = reference;
    let per_element = nn * nl;
    let (velocity, rest) = scratch[..5 * per_element].split_at_mut(2 * per_element);
    let (vx, vy) = velocity.split_at_mut(per_element);
    let (anomaly, rest) = rest.split_at_mut(per_element);
    // n / √(m D) of every row, and the displacement's s n √(m D Δσ) / W
    let (tangent, taken) = rest.split_at_mut(per_element);
    let (mut weight, mut scale, mut mean_weight) = (0.0, 0.0, 0.0);
    for i in 0..nn {
        let volume = e.node_mass(i) * depth(i);
        for l in 0..nl {
            let gamma = stratification[i * nl + l].max(0.0);
            tangent[i * nl + l] = (buoyancy * gamma / volume).sqrt();
            weight += volume * d_sigma[l] * gamma * residual[i * nl + l];
            scale += volume * d_sigma[l] * gamma * gamma;
            mean_weight += volume * d_sigma[l] * gamma;
        }
    }
    if mean_weight <= 0.0 {
        return Some(0.0);
    }
    let shaped = has_residual(weight, scale);
    let weight = if shaped { weight } else { mean_weight };
    for i in 0..nn {
        let volume = e.node_mass(i) * depth(i);
        for l in 0..nl {
            let c = i * nl + l;
            let shape = if shaped { residual[c] } else { 1.0 };
            taken[c] = shape * tangent[c] * volume * d_sigma[l].sqrt() / weight;
        }
    }
    // Every pair's (i, j, ½ √(m_i D_i) D_ij, ½ √(m_j D_j) D_ji, η_j − η_i,
    // D_j − D_i)
    let pairs = || {
        (0..nn).flat_map(move |i| {
            (i + 1..nn)
                .filter(move |&j| !(e.apart(i, j) && e.apart(j, i)))
                .map(move |j| {
                    let [(dx_ij, dy_ij), (dx_ji, dy_ji)] = e.pair(i, j);
                    let at_i = 0.5 * (e.node_mass(i) * depth(i)).sqrt();
                    let at_j = 0.5 * (e.node_mass(j) * depth(j)).sqrt();
                    (
                        (i, j),
                        (at_i * dx_ij, at_i * dy_ij),
                        (at_j * dx_ji, at_j * dy_ji),
                        (eta(j) - eta(i), depth(j) - depth(i)),
                    )
                })
        })
    };
    // e √Δσ of a pair on level l
    let mut root = [0.0; MAX_LEVELS];
    for (root, ds) in root.iter_mut().zip(d_sigma) {
        *root = ds.sqrt();
    }
    let error = |i: usize, j: usize, l: usize, dz: f64| {
        let (a, c) = (i * nl + l, j * nl + l);
        root[l] * (2.0 * (density[c] - density[a]) + (stratification[a] + stratification[c]) * dz)
    };
    // v ← Bᵀ r
    let transpose = |anomaly: &[f64], vx: &mut [f64], vy: &mut [f64]| {
        // (loops: a device has no `fill`)
        for v in vx.iter_mut().chain(vy.iter_mut()) {
            *v = 0.0;
        }
        let moved: f64 = taken.iter().zip(anomaly).map(|(t, r)| t * r).sum();
        for ((i, j), (ax, ay), (bx, by), (d_eta, d_depth)) in pairs() {
            for l in 0..nl {
                let (a, c) = (i * nl + l, j * nl + l);
                let dz = d_eta + sigma_rho[l] * d_depth;
                let w = (tangent[a] * anomaly[a] + tangent[c] * anomaly[c]) * dz
                    - moved * error(i, j, l, dz);
                vx[a] += ax * w;
                vy[a] += ay * w;
                vx[c] -= bx * w;
                vy[c] -= by * w;
            }
        }
    };
    // Start from the anomaly n: every stratified row, in phase
    for (r, &gamma) in anomaly.iter_mut().zip(stratification) {
        *r = (buoyancy * gamma.max(0.0)).sqrt();
    }
    transpose(anomaly, vx, vy);
    gain_depth_means(e, &root[..nl], vx, vy);
    let norm = |x: &[f64]| x.iter().map(|x| x * x).sum::<f64>().sqrt();
    let mut frequency = 0.0_f64;
    for iteration in 0..40 {
        // (the squares as products: `powi(2)`'s bits)
        let (norm_x, norm_y) = (norm(vx), norm(vy));
        let length = (norm_x * norm_x + norm_y * norm_y).sqrt();
        if length == 0.0 {
            return Some(frequency);
        }
        vx.iter_mut()
            .chain(vy.iter_mut())
            .for_each(|v| *v /= length);
        // r ← B S v
        gain_depth_means(e, &root[..nl], vx, vy);
        for r in anomaly.iter_mut() {
            *r = 0.0;
        }
        let mut made = 0.0;
        for ((i, j), (ax, ay), (bx, by), (d_eta, d_depth)) in pairs() {
            for l in 0..nl {
                let (a, c) = (i * nl + l, j * nl + l);
                let half = (ax * vx[a] + ay * vy[a]) - (bx * vx[c] + by * vy[c]);
                let dz = d_eta + sigma_rho[l] * d_depth;
                anomaly[a] += tangent[a] * dz * half;
                anomaly[c] += tangent[c] * dz * half;
                made += half * error(i, j, l, dz);
            }
        }
        for (r, t) in anomaly.iter_mut().zip(&*taken) {
            *r -= t * made;
        }
        let last = frequency;
        frequency = norm(anomaly);
        if iteration >= 2 && (frequency - last).abs() <= 3e-4 * frequency {
            break;
        }
        transpose(anomaly, vx, vy);
        gain_depth_means(e, &root[..nl], vx, vy);
    }
    Some(frequency)
}

/// `v ← S v` for the layers' velocities `vx`, `vy` (`[node][level]`) in the
/// pseudo-energy's coordinates `u √(ρ₀ m D Δσ)`: every column's depth mean
/// times its gain ([`SlopingElement::mean_gain`]), its shear as it is.
/// `root` holds the levels' `√Δσ`, the depth mean's unit vector there, so
/// `S = I + (√κ − 1) e eᵀ` is symmetric.
#[inline]
fn gain_depth_means<E: SlopingElement>(e: &E, root: &[f64], vx: &mut [f64], vy: &mut [f64]) {
    let nl = root.len();
    for i in 0..e.n_nodes() {
        let gain = e.mean_gain(i);
        if gain == 1.0 {
            continue;
        }
        let (mut mean_x, mut mean_y) = (0.0, 0.0);
        for (l, r) in root.iter().enumerate() {
            mean_x += r * vx[i * nl + l];
            mean_y += r * vy[i * nl + l];
        }
        for (l, r) in root.iter().enumerate() {
            vx[i * nl + l] += (gain - 1.0) * mean_x * r;
            vy[i * nl + l] += (gain - 1.0) * mean_y * r;
        }
    }
}

/// [`sloping_level_frequency_of`] with the pairs at equal heights (the
/// routes, [`crate::solver::rhs::routes`]): the largest frequency (1/s) of
/// the reference's waves along the routes' edges in the element `e`, by
/// power iteration on `BᵀB` (from below, to 0.03 % between two iterations,
/// 40 at most). `None` with a column thinner than `min_column_depth`.
/// `scratch` holds eight numbers per node and level.
///
/// The route of the pair `(i, j)` on level `l` carries the pair's flux
/// through hops between the two columns at heights at most a layer apart,
/// and through climbs up or down one of the columns. Every edge of it, from
/// the cell `p` to the cell `q`, `z_q − z_p` apart, is an edge as the direct
/// one is: with the half flux `h` of the level (in the coordinates of
/// [`ReferenceFields::sloping_level_frequency`]) and the share `s` of it
/// that the edge carries, it makes
///
/// ```text
///     n_c (z_q − z_p) s h √Δσ_l / √(m_c D_c Δσ_c)        at each end c,
/// ```
///
/// `Δσ_c` the end's own level's (the direct edge has both ends on level
/// `l`, where the two roots cancel), and it adds
/// `s h √Δσ_l [2 (ρ̄_q − ρ̄_p) + (Γ_p + Γ_q)(z_q − z_p)]` to what the
/// element's displacement takes back. A climb passes every σ-surface
/// between its two levels, each an edge between the two cells it parts.
///
/// The hops' heights differ by less than a layer where the direct edge's
/// differ by the bed's rise, but every level's climb displaces the cells it
/// passes: the frequency is of the direct pairs' size, `N |∇_σ z|`, and
/// lower where the stratification the chord crosses is thinner than the
/// chord (the 15 → 300 m cliff under the summer pycnocline: the rest state
/// holds at 1.3 times the pairs' reach and beyond, where the pairs' own
/// has blown up).
pub fn route_frequency_of<E: SlopingElement>(
    e: &E,
    reference: ElementReference<'_>,
    sigma_rho: &[f64],
    d_sigma: &[f64],
    buoyancy: f64,
    min_column_depth: f64,
    scratch: &mut [f64],
) -> Option<f64> {
    let (nn, nl) = (e.n_nodes(), d_sigma.len());
    let depth = |i: usize| e.eta(i) - e.bed(i);
    if !(0..nn).all(|i| depth(i) >= min_column_depth) {
        return None;
    }
    if nl < 2 {
        return Some(0.0);
    }
    let ElementReference {
        density,
        stratification,
        residual,
    } = reference;
    let per_element = nn * nl;
    let (velocity, rest) = scratch[..8 * per_element].split_at_mut(2 * per_element);
    let (vx, vy) = velocity.split_at_mut(per_element);
    let (anomaly, rest) = rest.split_at_mut(per_element);
    let (tangent, rest) = rest.split_at_mut(per_element);
    let (taken, rest) = rest.split_at_mut(per_element);
    // The cells' heights; the climbs' fluxes up every column's σ-surfaces
    // (B), or the sums of the surfaces' terms from the bed up (Bᵀ)
    let (heights, rest) = rest.split_at_mut(per_element);
    let (climbs, sums) = rest.split_at_mut(per_element);
    let mut root = [0.0; MAX_LEVELS];
    for (root, ds) in root.iter_mut().zip(d_sigma) {
        *root = ds.sqrt();
    }
    let (mut weight, mut scale, mut mean_weight) = (0.0, 0.0, 0.0);
    for i in 0..nn {
        let volume = e.node_mass(i) * depth(i);
        for l in 0..nl {
            let gamma = stratification[i * nl + l].max(0.0);
            // n / √(m D Δσ) of the cell
            tangent[i * nl + l] = (buoyancy * gamma / volume).sqrt() / root[l];
            heights[i * nl + l] = e.eta(i) + sigma_rho[l] * depth(i);
            weight += volume * d_sigma[l] * gamma * residual[i * nl + l];
            scale += volume * d_sigma[l] * gamma * gamma;
            mean_weight += volume * d_sigma[l] * gamma;
        }
    }
    if mean_weight <= 0.0 {
        return Some(0.0);
    }
    let shaped = has_residual(weight, scale);
    let weight = if shaped { weight } else { mean_weight };
    for i in 0..nn {
        let volume = e.node_mass(i) * depth(i);
        for l in 0..nl {
            let c = i * nl + l;
            let shape = if shaped { residual[c] } else { 1.0 };
            taken[c] = shape * tangent[c] * volume * d_sigma[l] / weight;
        }
    }
    let heights = &*heights;
    // Every pair's (i, j, ½ √(m_i D_i) D_ij, ½ √(m_j D_j) D_ji)
    let pairs = || {
        (0..nn).flat_map(move |i| {
            (i + 1..nn)
                .filter(move |&j| !(e.apart(i, j) && e.apart(j, i)))
                .map(move |j| {
                    let [(dx_ij, dy_ij), (dx_ji, dy_ji)] = e.pair(i, j);
                    let at_i = 0.5 * (e.node_mass(i) * depth(i)).sqrt();
                    let at_j = 0.5 * (e.node_mass(j) * depth(j)).sqrt();
                    (
                        (i, j),
                        (at_i * dx_ij, at_i * dy_ij),
                        (at_j * dx_ji, at_j * dy_ji),
                    )
                })
        })
    };
    let water = |i: usize| routes::Water {
        bed: e.bed(i),
        surface: e.eta(i),
    };
    let route_of = |i: usize, j: usize, l: usize| {
        routes::route(
            l,
            &heights[i * nl..(i + 1) * nl],
            water(i),
            &heights[j * nl..(j + 1) * nl],
            water(j),
        )
    };
    // The trapezoid's error of the reference along the edge from p to q
    let error = |p: usize, q: usize, dz: f64| {
        2.0 * (density[q] - density[p]) + (stratification[p] + stratification[q]) * dz
    };
    let surfaces = nl - 1;
    // v ← Bᵀ r
    let transpose = |anomaly: &[f64], vx: &mut [f64], vy: &mut [f64], sums: &mut [f64]| {
        // (loops: as the direct pairs' form)
        for v in vx.iter_mut().chain(vy.iter_mut()) {
            *v = 0.0;
        }
        let moved: f64 = taken.iter().zip(anomaly).map(|(t, r)| t * r).sum();
        // What a unit of flux up through the surfaces below each level
        // gathers, from the bed up
        for node in 0..nn {
            sums[node * nl] = 0.0;
            for s in 0..surfaces {
                let (p, q) = (node * nl + s, node * nl + s + 1);
                let dz = heights[q] - heights[p];
                sums[q] = sums[p] + dz * (tangent[p] * anomaly[p] + tangent[q] * anomaly[q])
                    - moved * error(p, q, dz);
            }
        }
        let sums = &*sums;
        for ((i, j), (ax, ay), (bx, by)) in pairs() {
            for l in 0..nl {
                let route = route_of(i, j, l);
                let mut w = 0.0;
                route.for_each_hop(l, |ta, tb, share| {
                    let (p, q) = (i * nl + ta, j * nl + tb);
                    let dz = heights[q] - heights[p];
                    w += share
                        * (dz * (tangent[p] * anomaly[p] + tangent[q] * anomaly[q])
                            - moved * error(p, q, dz));
                });
                route.for_each_climb(l, |side, from, to, share| {
                    let node = match side {
                        routes::Side::A => i,
                        routes::Side::B => j,
                    };
                    w += share * (sums[node * nl + to] - sums[node * nl + from]);
                });
                let w = w * root[l];
                let (a, c) = (i * nl + l, j * nl + l);
                vx[a] += ax * w;
                vy[a] += ay * w;
                vx[c] -= bx * w;
                vy[c] -= by * w;
            }
        }
    };
    // Start from the anomaly n: every stratified row, in phase
    for (r, &gamma) in anomaly.iter_mut().zip(stratification) {
        *r = (buoyancy * gamma.max(0.0)).sqrt();
    }
    transpose(anomaly, vx, vy, sums);
    gain_depth_means(e, &root[..nl], vx, vy);
    let norm = |x: &[f64]| x.iter().map(|x| x * x).sum::<f64>().sqrt();
    let mut frequency = 0.0_f64;
    for iteration in 0..40 {
        let (norm_x, norm_y) = (norm(vx), norm(vy));
        let length = (norm_x * norm_x + norm_y * norm_y).sqrt();
        if length == 0.0 {
            return Some(frequency);
        }
        vx.iter_mut()
            .chain(vy.iter_mut())
            .for_each(|v| *v /= length);
        // r ← B S v (as the direct pairs')
        gain_depth_means(e, &root[..nl], vx, vy);
        for r in anomaly.iter_mut().chain(climbs.iter_mut()) {
            *r = 0.0;
        }
        let mut made = 0.0;
        for ((i, j), (ax, ay), (bx, by)) in pairs() {
            for l in 0..nl {
                let (a, c) = (i * nl + l, j * nl + l);
                let half = root[l] * ((ax * vx[a] + ay * vy[a]) - (bx * vx[c] + by * vy[c]));
                if half == 0.0 {
                    continue;
                }
                let route = route_of(i, j, l);
                route.for_each_hop(l, |ta, tb, share| {
                    let (p, q) = (i * nl + ta, j * nl + tb);
                    let dz = heights[q] - heights[p];
                    anomaly[p] += tangent[p] * dz * share * half;
                    anomaly[q] += tangent[q] * dz * share * half;
                    made += share * half * error(p, q, dz);
                });
                route.for_each_climb(l, |side, from, to, share| {
                    let node = match side {
                        routes::Side::A => i,
                        routes::Side::B => j,
                    };
                    routes::add_climb(&mut climbs[node * nl..][..surfaces], from, to, share * half);
                });
            }
        }
        // The climbs: half the flux at each end of every surface's edge
        for node in 0..nn {
            for s in 0..surfaces {
                let flux = climbs[node * nl + s];
                if flux == 0.0 {
                    continue;
                }
                let (p, q) = (node * nl + s, node * nl + s + 1);
                let dz = heights[q] - heights[p];
                anomaly[p] += tangent[p] * dz * flux;
                anomaly[q] += tangent[q] * dz * flux;
                made += flux * error(p, q, dz);
            }
        }
        for (r, t) in anomaly.iter_mut().zip(&*taken) {
            *r -= t * made;
        }
        let last = frequency;
        frequency = norm(anomaly);
        if iteration >= 2 && (frequency - last).abs() <= 3e-4 * frequency {
            break;
        }
        transpose(anomaly, vx, vy, sums);
        gain_depth_means(e, &root[..nl], vx, vy);
    }
    Some(frequency)
}

#[allow(clippy::too_many_arguments)]
pub fn add_reference_advection(
    rhs: [&mut [f64]; 2],
    tracers: [&[f64]; 2],
    reference: &ReferenceFields,
    state: &Solution3D,
    transport: &LayerTransport,
    ops: &DGOperators2D,
    geom: &GeometricFactors2D,
    sigma: &SigmaGrid,
    bathymetry: &Bathymetry2D,
    min_column_depth: f64,
    elements: Blocks,
) {
    let (nn, nl) = (ops.n_nodes, sigma.n_levels());
    assert!(nl <= MAX_LEVELS, "at most {MAX_LEVELS} levels, not {nl}");
    let n = state.n_elements * nn * nl;
    let (sigma_rho, d_sigma) = (sigma.sigma_rho(), sigma.d_sigma());
    let metric = transport.metric;
    let [rhs_t, rhs_s] = rhs;
    for_each_block(
        elements,
        [&mut rhs_t[..n], &mut rhs_s[..n]],
        // The routes' climbs up every node's σ-surfaces, per unit area
        || Pooled::take(|s: &Vec<f64>| s.len() == nn * nl, || vec![0.0; nn * nl]),
        |climbs, k, [rhs_t, rhs_s]| {
            let climbs: &mut [f64] = &mut climbs[..];
            climbs.fill(0.0);
            let mut out = [rhs_t, rhs_s];
            let block = k * nn * nl..(k + 1) * nn * nl;
            let fields = [0, 1].map(|t| EdgeFields {
                reference: &reference.tracers[t][block.clone()],
                gradient: &reference.gradients[t][block.clone()],
                tracer: &tracers[t][block.clone()],
                inverse_floor: match reference.chord_floor[t] {
                    floor if floor > 0.0 => 1.0 / floor,
                    _ => f64::INFINITY,
                },
            });
            let (hu, hv) = (&transport.hu[block.clone()], &transport.hv[block.clone()]);
            let eta = |i: usize| state.eta.data[k * nn + i];
            let depth = |i: usize| state.eta.data[k * nn + i] - bathymetry.data[k * nn + i];
            let wet = |i: usize| depth(i) >= min_column_depth;
            // Where node i holds water (the routes')
            let water = |i: usize| routes::Water {
                bed: bathymetry.data[k * nn + i],
                surface: eta(i),
            };
            // The heights of node i's layer centres
            let heights = |i: usize| {
                let mut z = [0.0; MAX_LEVELS];
                for (z, &s) in z.iter_mut().zip(sigma_rho) {
                    *z = eta(i) + s * depth(i);
                }
                z
            };
            // What the edges' terms make of each tracer in the element, per
            // level (m² · m C/s)
            let mut made = [[0.0; MAX_LEVELS]; 2];
            // An edge's half flux (½ F, out of its first end) and height
            // difference on every level
            let (mut half, mut dz) = ([0.0; MAX_LEVELS], [0.0; MAX_LEVELS]);

            // The pairs of the split form, with the pressure gradient's own
            // coefficients, where it has its volume term: in an element
            // without a thin column that moves its layers by the pairs
            if !transport.subcell_elements[k] && (0..nn).all(wet) {
                let averaged = metric.averaged_on(geom, k);
                // Only nodes on one GLL line are a pair
                let apart = |a: usize, b: usize| ops.dr[(a, b)] == 0.0 && ops.ds[(a, b)] == 0.0;
                for i in 0..nn {
                    let m_i = geom.node_mass(k, i);
                    for j in (i + 1..nn).filter(|&j| !(apart(i, j) && apart(j, i))) {
                        let [(dx_ij, dy_ij), (dx_ji, dy_ji)] =
                            pair_derivatives(ops, geom, k, i, j, averaged);
                        let m_j = geom.node_mass(k, j);
                        let (ci, cj) = (i * nl..(i + 1) * nl, j * nl..(j + 1) * nl);
                        // The pair's volume flux from i to j on every level,
                        // m_i Dx_ij·Q_i − m_j Dx_ji·Q_j, and z_j − z_i,
                        // (η_j − η_i) + σ_l (D_j − D_i)
                        let (ax, ay) = (m_i * dx_ij, m_i * dy_ij);
                        let (bx, by) = (m_j * dx_ji, m_j * dy_ji);
                        let (d_eta, d_depth) = (eta(j) - eta(i), depth(j) - depth(i));
                        let (hu_i, hv_i) = (&hu[ci.clone()], &hv[ci.clone()]);
                        let (hu_j, hv_j) = (&hu[cj.clone()], &hv[cj.clone()]);
                        for l in 0..nl {
                            half[l] = 0.5
                                * ((ax * hu_i[l] + ay * hv_i[l]) - (bx * hu_j[l] + by * hv_j[l]));
                            dz[l] = d_eta + sigma_rho[l] * d_depth;
                        }
                        if transport.equal_heights {
                            // Pairs at equal heights: the route's hops, each
                            // an edge; its climbs join Ω below
                            let (z_i, z_j) = (heights(i), heights(j));
                            let mut cursors = [0; 2];
                            for l in 0..nl {
                                let r = routes::route_from(
                                    l,
                                    &z_i[..nl],
                                    water(i),
                                    &z_j[..nl],
                                    water(j),
                                    &mut cursors,
                                );
                                for (t, field) in fields.iter().enumerate() {
                                    r.for_each_hop(l, |ta, tb, share| {
                                        let (p, q) = (i * nl + ta, j * nl + tb);
                                        let [at_p, at_q] = reference_edge(
                                            share * half[l],
                                            z_j[tb] - z_i[ta],
                                            [field.reference[p], field.reference[q]],
                                            [field.gradient[p], field.gradient[q]],
                                            [field.tracer[p], field.tracer[q]],
                                            field.inverse_floor,
                                        );
                                        out[t][p] += at_p / m_i;
                                        out[t][q] += at_q / m_j;
                                        made[t][l] += at_p + at_q;
                                    });
                                }
                                r.for_each_climb(l, |side, from, to, share| {
                                    let (node, mass) = match side {
                                        routes::Side::A => (i, m_i),
                                        routes::Side::B => (j, m_j),
                                    };
                                    routes::add_climb(
                                        &mut climbs[node * (nl - 1)..][..nl - 1],
                                        from,
                                        to,
                                        2.0 * share * half[l] / mass,
                                    );
                                });
                            }
                            continue;
                        }
                        for (t, field) in fields.iter().enumerate() {
                            // i < j: the two ends' rows are disjoint
                            let (low, high) = out[t].split_at_mut(cj.start);
                            edges_over_levels(
                                true,
                                &half[..nl],
                                &dz[..nl],
                                field.rows(ci.clone()),
                                field.rows(cj.clone()),
                                (1.0 / m_i, 1.0 / m_j),
                                &mut low[ci.clone()],
                                &mut high[..nl],
                                &mut made[t][..nl],
                            );
                        }
                    }
                }
            } else if transport.subcell_elements[k] {
                // The subcell interfaces between two columns that are not
                // thin, where the layers carry their own transports and the
                // force has the adjoint (`subcell_interface_term`): the flux
                // out of the line's node a towards a + 1 is the interface's
                // times the line's weight
                let n1 = ops.n_1d;
                let n_sub = subcell_interfaces(n1);
                let sub = &transport.subcell[k * n_sub * nl..(k + 1) * n_sub * nl];
                for dir in 0..2 {
                    for line in 0..n1 {
                        let weight = ops.weights_1d[line];
                        for a in 0..n1 - 1 {
                            let (i, j) =
                                (line_node(n1, dir, line, a), line_node(n1, dir, line, a + 1));
                            if !(wet(i) && wet(j)) {
                                continue;
                            }
                            let q = &sub[subcell_slot(n1, dir, line, a) * nl..][..nl];
                            let (d_eta, d_depth) = (eta(j) - eta(i), depth(j) - depth(i));
                            for l in 0..nl {
                                half[l] = 0.5 * weight * q[l];
                                dz[l] = d_eta + sigma_rho[l] * d_depth;
                            }
                            let (ci, cj) = (i * nl..(i + 1) * nl, j * nl..(j + 1) * nl);
                            let masses = (1.0 / geom.node_mass(k, i), 1.0 / geom.node_mass(k, j));
                            if transport.shore_routes && transport.equal_heights && nl >= 2 {
                                // The interface's routes
                                // (`LayerTransport::shore_routes`): each
                                // hop an edge, the climbs with Ω below
                                let (z_i, z_j) = (heights(i), heights(j));
                                let mut cursors = [0; 2];
                                for l in 0..nl {
                                    if half[l] == 0.0 {
                                        continue;
                                    }
                                    let r = routes::route_from(
                                        l,
                                        &z_i[..nl],
                                        water(i),
                                        &z_j[..nl],
                                        water(j),
                                        &mut cursors,
                                    );
                                    for (t, field) in fields.iter().enumerate() {
                                        r.for_each_hop(l, |ta, tb, share| {
                                            let (p, q) = (i * nl + ta, j * nl + tb);
                                            let [at_p, at_q] = reference_edge(
                                                share * half[l],
                                                z_j[tb] - z_i[ta],
                                                [field.reference[p], field.reference[q]],
                                                [field.gradient[p], field.gradient[q]],
                                                [field.tracer[p], field.tracer[q]],
                                                field.inverse_floor,
                                            );
                                            out[t][p] += at_p * masses.0;
                                            out[t][q] += at_q * masses.1;
                                            made[t][l] += at_p + at_q;
                                        });
                                    }
                                    r.for_each_climb(l, |side, from, to, share| {
                                        let (node, mass) = match side {
                                            routes::Side::A => (i, masses.0),
                                            routes::Side::B => (j, masses.1),
                                        };
                                        routes::add_climb(
                                            &mut climbs[node * (nl - 1)..][..nl - 1],
                                            from,
                                            to,
                                            2.0 * share * half[l] * mass,
                                        );
                                    });
                                }
                                continue;
                            }
                            for (t, field) in fields.iter().enumerate() {
                                let (low, high) = out[t].split_at_mut(cj.start);
                                edges_over_levels(
                                    true,
                                    &half[..nl],
                                    &dz[..nl],
                                    field.rows(ci.clone()),
                                    field.rows(cj.clone()),
                                    masses,
                                    &mut low[ci.clone()],
                                    &mut high[..nl],
                                    &mut made[t][..nl],
                                );
                            }
                        }
                    }
                }
            }
            // The σ-surfaces of every column that is not thin: Ω up through
            // surface l, between the layers l − 1 and l (per unit area: the
            // node's mass in `made`)
            let (mut lower, mut upper) = ([0.0; MAX_LEVELS], [0.0; MAX_LEVELS]);
            let mut made_column = [0.0; MAX_LEVELS];
            let surfaces = nl - 1;
            for i in (0..nn).filter(|&i| wet(i)) {
                let (depth, mass) = (depth(i), geom.node_mass(k, i));
                let omega = &transport.omega[(k * nn + i) * (nl + 1)..][..nl + 1];
                // Ω, and the routes' climbs (pairs at equal heights)
                let climb = &climbs[i * (nl - 1)..][..nl - 1];
                for l in 1..nl {
                    half[l - 1] = 0.5 * (omega[l] + climb[l - 1]);
                    dz[l - 1] = (sigma_rho[l] - sigma_rho[l - 1]) * depth;
                }
                let column = i * nl..(i + 1) * nl;
                for (t, field) in fields.iter().enumerate() {
                    lower[..surfaces].fill(0.0);
                    upper[..surfaces].fill(0.0);
                    made_column[..surfaces].fill(0.0);
                    edges_over_levels(
                        false,
                        &half[..surfaces],
                        &dz[..surfaces],
                        field.rows(column.start..column.end - 1),
                        field.rows(column.start + 1..column.end),
                        (1.0, 1.0),
                        &mut lower[..surfaces],
                        &mut upper[..surfaces],
                        &mut made_column[..surfaces],
                    );
                    let out = &mut out[t][column.clone()];
                    for l in 0..surfaces {
                        out[l] += lower[l];
                        out[l + 1] += upper[l];
                        made[t][l] += mass * made_column[l];
                    }
                }
            }
            // Taken back as a displacement of the element's stratification,
            // in the shape of its residual about each column's line in z
            // (`ReferenceFields::residual`): the element keeps its
            // inventories
            let made = made.map(|levels| levels[..nl].iter().sum::<f64>());
            if made == [0.0; 2] || probe_force() & 16 != 0 {
                return;
            }
            let stratification = &reference.stratification[block.clone()];
            let residual = &reference.residual[block.clone()];
            let nodes = k * nn..(k + 1) * nn;
            let (shaped, weight) = taken_back_weight(
                &state.eta.data[nodes.clone()],
                &bathymetry.data[nodes.clone()],
                &geom.mass[nodes],
                ElementReference {
                    density: &reference.density[block],
                    stratification,
                    residual,
                },
                d_sigma,
                min_column_depth,
            );
            if weight <= 0.0 {
                return;
            }
            for i in (0..nn).filter(|&i| wet(i)) {
                let share = depth(i) / weight;
                let column = i * nl..(i + 1) * nl;
                for (t, out) in out.iter_mut().enumerate() {
                    let taken = share * made[t];
                    for (((o, &gamma), &g), &ds) in out[column.clone()]
                        .iter_mut()
                        .zip(&stratification[column.clone()])
                        .zip(&residual[column.clone()])
                        .zip(d_sigma)
                    {
                        let shape = if shaped { g } else { 1.0 };
                        *o -= taken * ds * gamma.max(0.0) * shape;
                    }
                }
            }
        },
    );
}

/// One tracer's rows of an element for [`add_reference_advection`]
/// (`[node][level]`): the reference, its gradient over each layer, and the
/// tracer itself.
#[derive(Clone, Copy)]
struct EdgeFields<'a> {
    reference: &'a [f64],
    gradient: &'a [f64],
    tracer: &'a [f64],
    /// One over the tracer's [`ReferenceFields::chord_floor`]
    inverse_floor: f64,
}

impl<'a> EdgeFields<'a> {
    /// The fields over `range` of the element's rows: one end of an edge
    /// per level.
    fn rows(&self, range: std::ops::Range<usize>) -> EdgeFields<'a> {
        EdgeFields {
            reference: &self.reference[range.clone()],
            gradient: &self.gradient[range.clone()],
            tracer: &self.tracer[range],
            inverse_floor: self.inverse_floor,
        }
    }
}

/// The terms of [`add_reference_advection`] of one edge per level, between
/// the ends `a` and `b`: with the half flux `half` (½ F, out of `a`) and the
/// height difference `dz = z_b − z_a` of every level's edge,
/// `½ F θ [(C̄_b − C̄_a) − γ dz]` at each end with its own `γ`, added to
/// `out_a`, `out_b` over the ends' masses (`inverse_mass`), and their sum to
/// `made`. `θ` is the share of the reference's jump along the edge that the
/// tracer's own jump holds, in `[0, 1]` ([`tangent_share`]): 1 in a fluid
/// stratified like the reference (or more), 0 where the tracer is uniform or
/// stratified the other way. Every slice has one value per level.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn edges_over_levels(
    horizontal: bool,
    half: &[f64],
    dz: &[f64],
    a: EdgeFields,
    b: EdgeFields,
    inverse_mass: (f64, f64),
    out_a: &mut [f64],
    out_b: &mut [f64],
    made: &mut [f64],
) {
    let inverse_floor = a.inverse_floor;
    #[cfg(test)]
    {
        use std::sync::atomic::Ordering::Relaxed;
        let probe = if horizontal {
            PROBE_SHARE.load(Relaxed)
        } else {
            PROBE_SHARE_VERTICAL.load(Relaxed)
        };
        if probe != 0 {
            return probed_edges(probe, half, dz, a, b, inverse_mass, out_a, out_b, made);
        }
    }
    #[cfg(not(test))]
    let _ = horizontal;
    let n = half.len();
    let (dz, out_a, out_b, made) = (&dz[..n], &mut out_a[..n], &mut out_b[..n], &mut made[..n]);
    let (ref_a, ref_b) = (&a.reference[..n], &b.reference[..n]);
    let (grad_a, grad_b) = (&a.gradient[..n], &b.gradient[..n]);
    let (c_a, c_b) = (&a.tracer[..n], &b.tracer[..n]);
    // Not inlined: the slices are then known not to overlap, and the loop
    // (a division per level) is taken several levels at once
    for l in 0..n {
        let [at_a, at_b] = reference_edge(
            half[l],
            dz[l],
            [ref_a[l], ref_b[l]],
            [grad_a[l], grad_b[l]],
            [c_a[l], c_b[l]],
            inverse_floor,
        );
        out_a[l] += at_a * inverse_mass.0;
        out_b[l] += at_b * inverse_mass.1;
        made[l] += at_a + at_b;
    }
}

/// [`edges_over_levels`] with the share of [`PROBE_SHARE`]'s `probe`.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn probed_edges(
    probe: u8,
    half: &[f64],
    dz: &[f64],
    a: EdgeFields,
    b: EdgeFields,
    inverse_mass: (f64, f64),
    out_a: &mut [f64],
    out_b: &mut [f64],
    made: &mut [f64],
) {
    let n = half.len();
    // A column's share at level l: its tracer's difference over the levels
    // around l over its reference's
    let vertical = |end: &EdgeFields, l: usize| {
        let (lo, hi) = (l.saturating_sub(1), (l + 1).min(n - 1));
        let reference = end.reference[hi] - end.reference[lo];
        if reference == 0.0 {
            0.0
        } else {
            ((end.tracer[hi] - end.tracer[lo]) / reference).clamp(0.0, 1.0)
        }
    };
    for l in 0..n {
        let chord = b.reference[l] - a.reference[l];
        let ratio = if chord == 0.0 {
            0.0
        } else {
            ((b.tracer[l] - a.tracer[l]) / chord).clamp(0.0, 1.0)
        };
        let (gamma_a, gamma_b) = (a.gradient[l], b.gradient[l]);
        let (share_a, share_b, gamma_a, gamma_b) = match probe {
            1 => (vertical(&a, l), vertical(&b, l), gamma_a, gamma_b),
            2 => {
                let share = vertical(&a, l).min(vertical(&b, l));
                (share, share, gamma_a, gamma_b)
            }
            3 => (ratio * ratio, ratio * ratio, gamma_a, gamma_b),
            4 => (1.0, 1.0, gamma_a, gamma_b),
            5 => {
                let mean = 0.5 * (gamma_a + gamma_b);
                (ratio, ratio, mean, mean)
            }
            6 => (0.0, 0.0, gamma_a, gamma_b),
            7 => (ratio, ratio, gamma_a, gamma_b),

            _ => unreachable!("probe {probe}"),
        };
        let at_a = half[l] * share_a * (chord - gamma_a * dz[l]);
        let at_b = half[l] * share_b * (chord - gamma_b * dz[l]);
        out_a[l] += at_a * inverse_mass.0;
        out_b[l] += at_b * inverse_mass.1;
        made[l] += at_a + at_b;
    }
}

/// The reference's jump along an edge under which the edge takes no share
/// of it ([`tangent_share`]), as a fraction of the reference's range over
/// its profile (per tracer, [`ReferenceFields::chord_floor`]); the share
/// rises smoothly from none at the floor to all at twice it.
pub const CHORD_FLOOR: f64 = 1e-6;

/// The share `θ` of the reference's jump `chord` along an edge that the
/// tracer's own `jump` holds, which the tangent replaces: the smooth step
/// `θ = r² (3 − 2r)` of their ratio `r = clamp(jump/chord, 0, 1)` (none
/// without a reference jump). 1 where the tracer is stratified like the
/// reference along the edge (or more, or offset from it), 0 where it is
/// mixed (or stratified the other way), and flat at both:
/// `dθ/dr = 6r(1 − r)` is 0 at `r = 0` and `r = 1` and 1.5 at most. A
/// share with a slope there (`θ = r`) makes the edge advect a small jump at
/// the tangent's rate over the chord's at each end, which is not skew where
/// the two ends' gradients differ (module docs, "The tracers").
///
/// Times the smooth step of how far `|chord|` is above the floor, in floors
/// (`inverse_floor` is one over it; `f64::INFINITY` for none): no share
/// where the reference's jump is under the floor ([`CHORD_FLOOR`]).
#[inline]
pub fn tangent_share(jump: f64, chord: f64, inverse_floor: f64) -> f64 {
    if chord == 0.0 {
        return 0.0;
    }
    let smooth = |x: f64| x * x * (3.0 - 2.0 * x);
    let ratio = (jump / chord).clamp(0.0, 1.0);
    let above = (chord.abs() * inverse_floor - 1.0).clamp(0.0, 1.0);
    smooth(ratio) * smooth(above)
}

/// [`edges_over_levels`]' terms of one edge at one level, at its ends `a`
/// and `b`: `½ F θ [(C̄_b − C̄_a) − γ dz]` with each end's `γ`, from the half
/// flux `half` (½ F, out of `a`), the height difference `dz = z_b − z_a`,
/// the reference `C̄`, its gradient `γ` and the tracer `C` at the two ends;
/// `θ` is [`tangent_share`] with the floor `1/inverse_floor`.
#[inline]
pub fn reference_edge(
    half: f64,
    dz: f64,
    reference: [f64; 2],
    gradient: [f64; 2],
    tracer: [f64; 2],
    inverse_floor: f64,
) -> [f64; 2] {
    let chord = reference[1] - reference[0];
    let share = tangent_share(tracer[1] - tracer[0], chord, inverse_floor);
    let weight = half * share;
    [
        weight * (chord - gradient[0] * dz),
        weight * (chord - gradient[1] * dz),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vertical::{ROMSVstretching4, SongHaidvogelStretching, UniformStretching};

    const G: f64 = 9.81;
    const RHO0: f64 = 1025.0;

    /// The pairs the pressure gradient and the reference's advection leave
    /// out, the nodes on no common GLL line, have coefficients of exactly
    /// zero both ways in either metric form, on a general quadrilateral: their
    /// terms are `±0`, and the sums from `+0` they would join are the same
    /// without them, to the bit. The pairs kept are the nodes of one line.
    #[test]
    fn pairs_off_the_gll_lines_have_zero_coefficients() {
        let mut mesh = Mesh2D::uniform_rectangle(0.0, 3000.0, 0.0, 2000.0, 3, 2);
        for v in &mut mesh.vertices {
            let [x, y] = *v;
            let bump = 60.0
                * (std::f64::consts::PI * x / 3000.0).sin()
                * (std::f64::consts::PI * y / 2000.0).sin();
            *v = [x + bump, y - 0.7 * bump];
        }
        for order in 1..=4 {
            let ops = DGOperators2D::new(order);
            let geom = GeometricFactors2D::compute(&mesh, &ops);
            for k in 0..mesh.n_elements {
                for i in 0..ops.n_nodes {
                    let lines: Vec<usize> = ops.line_nodes(i).collect();
                    for j in (0..ops.n_nodes).filter(|&j| j != i) {
                        let apart = ops.dr[(i, j)] == 0.0 && ops.ds[(i, j)] == 0.0;
                        assert_eq!(apart, !lines.contains(&j), "order {order}, ({i}, {j})");
                        for averaged in [false, true] {
                            let coefficients = pair_derivatives(&ops, &geom, k, i, j, averaged);
                            if apart {
                                assert!(
                                    coefficients.iter().all(|&(x, y)| x == 0.0 && y == 0.0),
                                    "order {order}, element {k}, ({i}, {j})"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// A channel `[0, length] × [0, width]` with the bed `bed(x, y)`, the
    /// density `rho(x, z)` at every node and level, and `η = eta(x)`.
    struct Column3D {
        mesh: Mesh2D,
        ops: DGOperators2D,
        geom: GeometricFactors2D,
        sigma: SigmaGrid,
        bathymetry: Bathymetry2D,
        state: Solution3D,
    }

    impl Column3D {
        fn new(
            length: f64,
            nx: usize,
            order: usize,
            sigma: SigmaGrid,
            bed: impl Fn(f64, f64) -> f64,
            eta: impl Fn(f64) -> f64,
            rho: impl Fn(f64, f64) -> f64,
        ) -> Self {
            let mesh = Mesh2D::uniform_rectangle(0.0, length, 0.0, length / nx as f64, nx, 1);
            let ops = DGOperators2D::new(order);
            let geom = GeometricFactors2D::compute(&mesh, &ops);
            let bathymetry = Bathymetry2D::from_function(&mesh, &ops, &geom, bed);
            let nl = sigma.n_levels();
            let mut state = Solution3D::new(mesh.n_elements, ops.n_nodes, nl);
            for k in 0..mesh.n_elements {
                let el = ElementIndex::new(k);
                for i in 0..ops.n_nodes {
                    let [x, _] = mesh.reference_to_physical(el, ops.nodes_r[i], ops.nodes_s[i]);
                    let idx = k * ops.n_nodes + i;
                    let e = eta(x);
                    state.eta.data[idx] = e;
                    let depth = e - bathymetry.data[idx];
                    for (l, &s) in sigma.sigma_rho().iter().enumerate() {
                        state.rho[idx * nl + l] = rho(x, e + s * depth);
                    }
                }
            }
            Self {
                mesh,
                ops,
                geom,
                sigma,
                bathymetry,
                state,
            }
        }

        /// The PGF (x, y) at every node and level.
        fn pgf(&self, rho_ref: f64, form: PressureGradientForm) -> (Vec<f64>, Vec<f64>) {
            let n = self.state.rho.len();
            let (mut fx, mut fy) = (vec![f64::NAN; n], vec![f64::NAN; n]);
            compute_pressure_gradient(
                &self.state,
                &self.mesh,
                &self.bathymetry,
                None,
                &self.sigma,
                &self.ops,
                &self.geom,
                G,
                RHO0,
                rho_ref,
                0.0,
                f64::NEG_INFINITY, // no subcells
                form,
                MetricForm::Conservative,
                None,
                None,
                &mut fx,
                &mut fy,
                Blocks::All(self.state.n_elements),
            );
            (fx, fy)
        }

        /// The σ-pairs force of the density anomaly about `profile(z)`, as
        /// the model takes it: the reference's density at the layer
        /// centres, its gradient over each layer, the residual and the
        /// elements' displacements of the state.
        fn anomaly_pgf(&self, profile: impl Fn(f64) -> f64) -> (Vec<f64>, Vec<f64>) {
            let n = self.state.rho.len();
            let nl = self.sigma.n_levels();
            let mut reference = ReferenceFields {
                density: vec![0.0; n],
                stratification: vec![0.0; n],
                residual: vec![0.0; n],
                displacement: vec![0.0; self.state.n_elements],
                ..ReferenceFields::default()
            };
            for idx in 0..n / nl {
                let eta = self.state.eta.data[idx];
                let depth = eta - self.bathymetry.data[idx];
                let column = idx * nl..(idx + 1) * nl;
                for l in 0..nl {
                    let at = |s: f64| profile(eta + s * depth);
                    let (below, above) = (self.sigma.sigma_w()[l], self.sigma.sigma_w()[l + 1]);
                    reference.density[idx * nl + l] = at(self.sigma.sigma_rho()[l]);
                    reference.stratification[idx * nl + l] =
                        -(at(above) - at(below)) / ((above - below) * depth);
                }
                stratification_residual(
                    &reference.stratification[column.clone()],
                    self.sigma.sigma_rho(),
                    self.sigma.d_sigma(),
                    &mut reference.residual[column],
                );
            }
            reference.set_displacements(
                &self.state,
                &self.geom,
                &self.bathymetry,
                &self.sigma,
                0.0,
                Blocks::All(self.state.n_elements),
            );
            let (mut fx, mut fy) = (vec![f64::NAN; n], vec![f64::NAN; n]);
            compute_pressure_gradient(
                &self.state,
                &self.mesh,
                &self.bathymetry,
                None,
                &self.sigma,
                &self.ops,
                &self.geom,
                G,
                RHO0,
                RHO0,
                0.0,
                f64::NEG_INFINITY, // no subcells
                PressureGradientForm::SigmaPairs,
                MetricForm::Conservative,
                Some(&reference),
                None,
                &mut fx,
                &mut fy,
                Blocks::All(self.state.n_elements),
            );
            (fx, fy)
        }

        /// Largest |F| over every node and level.
        fn max_force(&self, rho_ref: f64, form: PressureGradientForm) -> f64 {
            let (fx, fy) = self.pgf(rho_ref, form);
            largest(&fx, &fy)
        }

        /// The σ-pairs force with the state itself as the balanced reference.
        fn balanced_force(&self) -> f64 {
            let reference = BalancedReference::new(
                &self.state,
                &self.mesh,
                &self.bathymetry,
                None,
                &self.sigma,
                &self.ops,
                &self.geom,
                G,
                RHO0,
                RHO0,
                0.0,
                f64::NEG_INFINITY, // no subcells
                MetricForm::Conservative,
                None,
            );
            let (mut fx, mut fy) = self.pgf(RHO0, PressureGradientForm::SigmaPairs);
            reference.add_to(&mut fx, &mut fy, Blocks::All(self.state.n_elements));
            largest(&fx, &fy)
        }
    }

    /// σ-pairs alone on the pycnocline fjord: measured ≤ 6.8e-4 m/s².
    const SIGMA_PAIRS_BOUND: f64 = 1e-3;

    const FORMS: [PressureGradientForm; 2] = [
        PressureGradientForm::SigmaPairs,
        PressureGradientForm::ConstantDepth,
    ];

    /// Largest |F| over every node and level.
    fn largest(fx: &[f64], fy: &[f64]) -> f64 {
        // NaN-propagating (f64::max would drop a NaN)
        fx.iter()
            .zip(fy)
            .map(|(x, y)| x.hypot(*y))
            .fold(0.0, |m, f| if f.is_nan() || f > m { f } else { m })
    }

    /// The review's fjord (notes/review-2026-09-25.md §3.3): the bed drops from 30 to 400 m
    /// over ≈ 1.5 km.
    fn fjord_bed(x: f64, _y: f64) -> f64 {
        -(30.0 + 185.0 * (1.0 + ((x - 1500.0) / 375.0).tanh()))
    }

    /// 5 kg/m³ lighter in the upper 20 m.
    fn pycnocline(z: f64) -> f64 {
        RHO0 - 2.5 + 2.5 * (-(z + 10.0) / 3.0).tanh()
    }

    /// TODO P4.3 gate: constant N² at rest over the steep fjord slope, at
    /// every order and for stretched levels, is balanced to round-off in
    /// both forms (the old element-local σ form: 2.6e-6 m/s² for
    /// N² = 1e-4 s⁻² on a 30→400 m slope at every resolution, notes/review-2026-09-25.md
    /// §3.3(a); σ-pairs integrate a linear profile exactly).
    #[test]
    fn constant_n2_at_rest_is_balanced_over_a_steep_slope() {
        // N² = 1e-4 s⁻²: ∂ρ/∂z = −ρ₀N²/g
        let n2 = 1e-4;
        let linear = |_: f64, z: f64| RHO0 - RHO0 * n2 / G * z;
        for order in 1..=4 {
            for sigma in [
                SigmaGrid::new(30, UniformStretching),
                SigmaGrid::new(20, SongHaidvogelStretching::new(5.0, 0.4, 10.0)),
            ] {
                let case = Column3D::new(3000.0, 6, order, sigma, fjord_bed, |_| 0.0, linear);
                for rho_ref in [RHO0, 0.0] {
                    for form in FORMS {
                        // Measured ≤ 1.5e-14 (the old σ form: 1.3e-5 – 2.5e-3)
                        let force = case.max_force(rho_ref, form);
                        assert!(
                            force < 1e-13,
                            "P{order}, rho_ref {rho_ref}, {form:?}: spurious |F| = {force:.3e} m/s²"
                        );
                    }
                }
            }
        }
    }

    /// TODO P4.3 gate: the review's stratified fjord at rest (a 5 kg/m³
    /// pycnocline in the upper 20 m over a 30→400 m slope), on 30
    /// surface-stretched levels (θs = 5, θb = 0.4), against ≈ 5e-5 m/s² of
    /// real estuarine forcing. Spurious |F| (m/s²):
    ///
    /// | | P1, 500 m | P3, 250 m | P3, 100 m |
    /// |---|---|---|---|
    /// | old element-local σ form | 1.6e-3 | 1.1e-4 | 2.2e-5 |
    /// | σ-pairs | 6.8e-4 | 1.5e-4 | 1.7e-5 |
    /// | constant depth | 2.0e-7 | 1.5e-6 | 3.3e-6 |
    /// | σ-pairs, balanced reference | 2.0e-7 | 1.5e-6 | 3.3e-6 |
    ///
    /// σ-pairs alone carry the σ form's error (their default use is with
    /// a [`BalancedReference`], which gives a fluid resting in it the
    /// constant-depth form's force).
    ///
    /// On 30 *uniform* levels both schemes stay at 2e-4 – 1.6e-3 (new 2.0e-4
    /// – 4.1e-4): 13 m apart at 400 m, the deep columns do not sample the 3 m
    /// pycnocline, so no column-to-column comparison can match them. That is
    /// a vertical-resolution requirement (resolve the pycnocline in every
    /// column, as NorKyst's stretched levels do), not a PGF one.
    #[test]
    fn stratified_fjord_at_rest_has_a_small_spurious_force() {
        for (order, nx) in [(1, 6), (3, 12), (3, 30)] {
            let case = Column3D::new(
                3000.0,
                nx,
                order,
                SigmaGrid::new(30, SongHaidvogelStretching::new(5.0, 0.4, 10.0)),
                fjord_bed,
                |_| 0.0,
                |_, z| pycnocline(z),
            );
            let force = case.max_force(RHO0, PressureGradientForm::ConstantDepth);
            let balanced = case.balanced_force();
            let sigma_pairs = case.max_force(RHO0, PressureGradientForm::SigmaPairs);
            println!(
                "P{order}, {} m: constant depth {force:.3e}, balanced {balanced:.3e}, \
                 σ-pairs {sigma_pairs:.3e} m/s²",
                3000 / nx
            );
            for (name, force) in [("constant depth", force), ("balanced σ-pairs", balanced)] {
                assert!(
                    force < 5e-6,
                    "P{order}, {} m, {name}: spurious |F| = {force:.3e} m/s²",
                    3000 / nx
                );
            }
            assert!(
                sigma_pairs < SIGMA_PAIRS_BOUND,
                "P{order}, {} m, σ-pairs: spurious |F| = {sigma_pairs:.3e} m/s²",
                3000 / nx
            );
        }
    }

    /// The anomaly about a reference profile on the review's stratified
    /// fjord: at rest in the profile the force vanishes exactly (the σ-pairs
    /// form of the full density leaves ≈ 1e-3 m/s² here, and a balanced
    /// reference state the constant-depth form's interpolation error,
    /// ≈ 2e-7–2e-6 m/s²), and a departure from the profile that is uniform in
    /// each column (a horizontal density gradient) feels exactly the σ-pairs
    /// force of the departure alone: the anomaly's pressure is its trapezoid
    /// rule, which is the monotone cubic's of a column-uniform density.
    #[test]
    fn a_reference_profile_balances_the_fjord_at_rest_exactly() {
        let a = 1e-4;
        for (order, nx) in [(1, 6), (3, 12)] {
            for anomaly in [0.0, a] {
                let case = |rho: &dyn Fn(f64, f64) -> f64| {
                    Column3D::new(
                        3000.0,
                        nx,
                        order,
                        SigmaGrid::new(30, SongHaidvogelStretching::new(5.0, 0.4, 10.0)),
                        fjord_bed,
                        |_| 0.0,
                        rho,
                    )
                };
                let stratified = case(&|x, z| pycnocline(z) + anomaly * (x - 1500.0));
                let (fx, fy) = stratified.anomaly_pgf(pycnocline);
                let departure = case(&|x, _| RHO0 + anomaly * (x - 1500.0));
                let (dx, dy) = departure.pgf(RHO0, PressureGradientForm::SigmaPairs);
                let error = largest(
                    &fx.iter().zip(&dx).map(|(f, d)| f - d).collect::<Vec<_>>(),
                    &fy.iter().zip(&dy).map(|(f, d)| f - d).collect::<Vec<_>>(),
                );
                // Measured 0 at rest; with the departure the round-off of
                // subtracting the profile (1e-13 kg/m³ of 1e3)
                assert!(
                    error < 1e-14,
                    "P{order}, anomaly {anomaly}: off the departure's force by {error:.3e} m/s²"
                );
                if anomaly == 0.0 {
                    assert_eq!(largest(&fx, &fy), 0.0, "P{order}: a force at rest");
                }
            }
        }
    }

    /// A basin of 3 × 2 P2 elements (distorted by `distort` of an element)
    /// over a cliff from 5 to 125 m with land in one corner, 6 stretched
    /// levels, at rest but for a velocity `amplitude × random` with no depth
    /// mean in every column that is not thin (0.1 m): the mesh, the
    /// operators, the bed, the levels and the state (its `rho` not set).
    fn cliff_basin(
        distort: f64,
        amplitude: f64,
    ) -> (
        Mesh2D,
        DGOperators2D,
        GeometricFactors2D,
        Bathymetry2D,
        SigmaGrid,
        Solution3D,
    ) {
        cliff_basin_with(distort, amplitude, false, 6)
    }

    /// [`cliff_basin`] with `levels` levels, the velocity with its depth
    /// mean if `depth_mean`.
    fn cliff_basin_with(
        distort: f64,
        amplitude: f64,
        depth_mean: bool,
        levels: usize,
    ) -> (
        Mesh2D,
        DGOperators2D,
        GeometricFactors2D,
        Bathymetry2D,
        SigmaGrid,
        Solution3D,
    ) {
        use std::f64::consts::PI;
        let (lx, ly) = (900.0, 600.0);
        let mut mesh = Mesh2D::uniform_rectangle(0.0, lx, 0.0, ly, 3, 2);
        for v in &mut mesh.vertices {
            let [x, y] = *v;
            let bump = (PI * x / lx).sin() * (PI * y / ly).sin();
            *v = [x + distort * 300.0 * bump, y - distort * 300.0 * bump];
        }
        let ops = DGOperators2D::new(2);
        let geom = GeometricFactors2D::compute(&mesh, &ops);
        // Probes (P1.3): DGRS_IDENTITY_STEP=1 is a 15 → 300 m step inside
        // the middle elements (the probes' cliff slice's)
        let sharp = std::env::var("DGRS_IDENTITY_STEP").is_ok();
        let bathymetry = Bathymetry2D::from_function(&mesh, &ops, &geom, |x, y| {
            let cliff = if sharp {
                -157.5 - 142.5 * ((x - 450.0) / 20.0).tanh()
            } else {
                -65.0 - 60.0 * ((x - 450.0) / 120.0).tanh()
            };
            let land =
                0.25 * (1.0 + ((x - 750.0) / 60.0).tanh()) * (1.0 + ((y - 450.0) / 60.0).tanh());
            cliff + (2.0 - cliff) * land
        });
        let sigma = SigmaGrid::new(levels, SongHaidvogelStretching::new(5.0, 0.4, 10.0));
        let (nn, nl) = (ops.n_nodes, sigma.n_levels());
        let mut state = Solution3D::new(mesh.n_elements, nn, nl);
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut random = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        for idx in 0..mesh.n_elements * nn {
            let bed = bathymetry.data[idx];
            let eta = bed.max(0.0);
            state.eta.data[idx] = eta;
            if eta - bed < 0.1 {
                continue;
            }
            for field in [&mut state.u, &mut state.v] {
                let column = &mut field[idx * nl..(idx + 1) * nl];
                column.iter_mut().for_each(|u| *u = amplitude * random());
                if !depth_mean {
                    let mean: f64 = column.iter().zip(sigma.d_sigma()).map(|(u, d)| u * d).sum();
                    column.iter_mut().for_each(|u| *u -= mean);
                }
            }
        }
        (mesh, ops, geom, bathymetry, sigma, state)
    }

    /// The layer transports of `state` alone (no barotropic pass), in
    /// `metric`'s form, with walls around.
    /// The layer transports of `state` under a barotropic pass that moves
    /// the water of the elements with a column under `subcell_depth` on the
    /// subcells, with `pairing`'s flux through every interface between two
    /// columns that are not thin: the central flux of the columns'
    /// transports, `½ m·(Q̄_a + Q̄_b)` ([`ShorePairing::ColumnTransports`]),
    /// or the 2D kernel's first-order subcells' about rest,
    /// `½ m·(h*_a ū_a + h*_b ū_b)` ([`ShorePairing::InterfaceDepths`],
    /// [`interface_depths`]; `ū` the column's own transport over its depth).
    /// The pass's nodal transports and face fluxes are [`own_transports`]'
    /// column sums, and its free surface follows their divergence, so the
    /// layers sum to it node by node.
    ///
    /// With `shallow_lines` the lines of
    /// [`deep_lines`] carry what the 2D kernel's flux differencing passes
    /// through their cuts instead ([`add_pair_fluxes`] of its two-point
    /// flux's mass part): `SubcellReconstruction::BedOnShallowLines`.
    ///
    /// The pass runs on `flow_bed`: its subcells, its deep lines and the
    /// interfaces' depths are that bed's, and so is the depth its velocity
    /// is over.
    #[allow(clippy::too_many_arguments)]
    fn pass_transports(
        state: &Solution3D,
        mesh: &Mesh2D,
        ops: &DGOperators2D,
        geom: &GeometricFactors2D,
        sigma: &SigmaGrid,
        bathymetry: &Bathymetry2D,
        flow_bed: &Bathymetry2D,
        metric: MetricForm,
        pairing: ShorePairing,
        subcell_depth: f64,
        shallow_lines: bool,
    ) -> LayerTransport {
        use crate::flux::{SWENodeState2D, wintermeyer_flux_2d};
        use crate::solver::SWEState2D;
        use crate::solver::rhs::subcells::add_pair_fluxes;
        use crate::solver::rhs::{
            BarotropicFlux, Boundaries3D, Exterior3D, subcell_divergence_element,
            transport_divergence_element,
        };
        let own = own_transports(state, mesh, ops, geom, sigma, bathymetry, metric);
        let (ne, nn, n1, nl) = (state.n_elements, ops.n_nodes, ops.n_1d, sigma.n_levels());
        let nfn = ops.n_face_nodes;
        let n_sub = subcell_interfaces(n1);
        let sum = |layers: &[f64]| -> Vec<f64> {
            layers.chunks_exact(nl).map(|c| c.iter().sum()).collect()
        };
        let (hu, hv, face) = (sum(&own.hu), sum(&own.hv), sum(&own.face));
        let depth = |flat: usize| state.eta.data[flat] - flow_bed.data[flat];
        let mut subcell = vec![f64::NAN; ne * n_sub];
        let mut depths = vec![[0.0; 2]; n_sub];
        let (mut line, mut interfaces) = (vec![(0.0, 0.0); n1], vec![(0.0, 0.0); n1 + 1]);
        let on_subcells: Vec<bool> = (0..ne)
            .map(|k| on_subcells((0..nn).map(|i| depth(k * nn + i)), subcell_depth))
            .collect();
        let mut shore = 0;
        for k in (0..ne).filter(|&k| on_subcells[k]) {
            shore += 1;
            let (eta, bed) = (&state.eta.data, &flow_bed.data);
            if let ShorePairing::InterfaceDepths { h_min } = pairing {
                interface_depths(mesh, ops, geom, k, eta, bed, h_min, &mut depths);
            }
            let deep = if shallow_lines {
                deep_lines(n1, |i| depth(k * nn + i), subcell_depth)
            } else {
                0
            };
            for dir in 0..2 {
                for at in 0..n1 {
                    let affine = line_metric(ops, geom, k, dir, at, &mut line);
                    if is_deep_line(deep, n1, dir, at) {
                        // The 2D kernel's pairs, passed on through the cuts
                        let node = |a: usize| {
                            let flat = k * nn + line_node(n1, dir, at, a);
                            let q = SWEState2D::new(depth(flat), hu[flat], hv[flat]);
                            SWENodeState2D::new(&q, flow_bed.data[flat], 1e-3)
                        };
                        let pair = |a: usize, b: usize| {
                            let m = (0.5 * (line[a].0 + line[b].0), 0.5 * (line[a].1 + line[b].1));
                            wintermeyer_flux_2d(&node(a), &node(b), m, G).h
                        };
                        let first = k * n_sub + subcell_slot(n1, dir, at, 0);
                        let cuts = &mut subcell[first..first + n1 - 1];
                        cuts.fill(0.0);
                        add_pair_fluxes(&ops.weights_1d, &ops.dr_1d_row_major, pair, cuts);
                        continue;
                    }
                    telescoped_interfaces(
                        &ops.weights_1d,
                        &ops.dr_1d_row_major,
                        &line,
                        affine,
                        &mut interfaces,
                    );
                    for a in 0..n1 - 1 {
                        let slot = subcell_slot(n1, dir, at, a);
                        let (mx, my) = interfaces[a + 1];
                        let (i, j) = (
                            k * nn + line_node(n1, dir, at, a),
                            k * nn + line_node(n1, dir, at, a + 1),
                        );
                        let along = |flat: usize, carried: f64| {
                            0.5 * carried * (mx * hu[flat] + my * hv[flat]) / depth(flat)
                        };
                        // What each side's velocity carries through
                        let carried = match pairing {
                            ShorePairing::ColumnTransports => [depth(i), depth(j)],
                            ShorePairing::InterfaceDepths { .. } => depths[slot],
                        };
                        subcell[k * n_sub + slot] = if depth(i) < 0.1 || depth(j) < 0.1 {
                            0.0
                        } else {
                            along(i, carried[0]) + along(j, carried[1])
                        };
                    }
                }
            }
        }
        assert!(shore > 0, "test regime: no shore element");
        let mut eta_rate = vec![0.0; ne * nn];
        for k in 0..ne {
            let nodes = k * nn..(k + 1) * nn;
            let (hu, hv) = (&hu[nodes.clone()], &hv[nodes.clone()]);
            let face = &face[k * 4 * nfn..(k + 1) * 4 * nfn];
            let div = &mut eta_rate[nodes];
            if on_subcells[k] {
                let sub = &subcell[k * n_sub..(k + 1) * n_sub];
                subcell_divergence_element(ops, geom, k, hu, hv, sub, face, div);
            } else {
                transport_divergence_element(ops, geom, metric, k, hu, hv, face, div);
            }
            div.iter_mut().for_each(|d| *d = -*d);
        }
        let euler_dt = vec![0.0; ne];
        let flux = BarotropicFlux {
            dt: 1.0,
            euler_dt: &euler_dt,
            hu: &hu,
            hv: &hv,
            face: &face,
            subcell: &subcell,
            eta_rate: &eta_rate,
            rivers: None,
            pooled: &[],
        };
        let mut transport = LayerTransport::new(ne, ops, nl).with_metric(metric);
        transport.compute(
            state,
            Some(flux),
            mesh,
            ops,
            geom,
            sigma,
            bathymetry,
            &Boundaries3D::default(),
            &Exterior3D::default(),
            0.1,
            Blocks::All(ne),
        );
        assert!(
            transport.surface_residual < 1e-12,
            "the layers do not sum to the pass: {:.2e}",
            transport.surface_residual
        );
        transport
    }

    /// The depth below which a column puts its element on the subcells in
    /// the gates' basins: twice their thin depth of 0.1 m.
    const SUBCELL_DEPTH: f64 = 0.2;

    /// A bed of the depth-mean flow's own under the basins' water: `κ` times
    /// as deep as the layers', `κ` from 0.4 to 2.2 from node to node, and the
    /// layers' where they are under 1 m deep (the two share the shores).
    fn flow_bed_under(state: &Solution3D, bathymetry: &Bathymetry2D) -> Bathymetry2D {
        let mut bed = bathymetry.clone();
        for (idx, b) in bed.data.iter_mut().enumerate() {
            let eta = state.eta.data[idx];
            if eta - *b >= 1.0 {
                *b = eta - (1.3 + 0.9 * (1.7 * idx as f64).sin()) * (eta - *b);
            }
        }
        bed
    }

    /// The layers' transports `H_m u_m` (to `q`) of one unit of the
    /// pseudo-energy's coordinate `l` in a column of node mass `mass`,
    /// `depth` deep for its layers and `flow_depth` for its depth-mean flow:
    /// the shear's `√(ρ₀ m D′Δσ_m) (u_m − ū)` is over the layers' depth, the
    /// depth mean's `√(ρ₀ m/D) U` over the flow's own. Over one bed it is
    /// the layer `l` alone, at `u = 1/√(ρ₀ m D Δσ_l)`.
    fn unit_transport(
        mass: f64,
        [depth, flow_depth]: [f64; 2],
        d_sigma: &[f64],
        l: usize,
        q: &mut [f64],
    ) {
        let mean = d_sigma[l].sqrt();
        for (m, (q, &ds)) in q.iter_mut().zip(d_sigma).enumerate() {
            let shear = if m == l { 1.0 } else { 0.0 } - mean * ds.sqrt();
            *q = shear * (depth * ds / (RHO0 * mass)).sqrt()
                + mean * ds * (flow_depth / (RHO0 * mass)).sqrt();
        }
    }

    /// The basins' land under 0.15 m of water, moving: their shore element
    /// then has a shallow corner and no dry node, and its lines that reach
    /// [`SUBCELL_DEPTH`] at every node ([`deep_lines`]) lie beside a wet
    /// node that is not on them.
    fn flood_the_land(state: &mut Solution3D, bathymetry: &Bathymetry2D, nl: usize) {
        for idx in 0..state.eta.data.len() {
            if state.eta.data[idx] - bathymetry.data[idx] >= 0.1 {
                continue;
            }
            state.eta.data[idx] = bathymetry.data[idx] + 0.15;
            for (c, field) in [&mut state.u, &mut state.v].into_iter().enumerate() {
                for (l, u) in field[idx * nl..(idx + 1) * nl].iter_mut().enumerate() {
                    *u = 0.4 * ((idx * nl + l + 7 * c) as f64).sin();
                }
            }
        }
    }

    /// The lines on the 2D kernel's pairs over the basin's elements on the
    /// subcells.
    fn count_deep_lines(
        state: &Solution3D,
        bathymetry: &Bathymetry2D,
        ops: &DGOperators2D,
        subcell_depth: f64,
    ) -> u32 {
        let nn = ops.n_nodes;
        (0..state.n_elements)
            .map(|k| {
                let depth = |i: usize| state.eta.data[k * nn + i] - bathymetry.data[k * nn + i];
                if !on_subcells((0..nn).map(depth), subcell_depth) {
                    return 0;
                }
                deep_lines(ops.n_1d, depth, subcell_depth).count_ones()
            })
            .sum()
    }

    fn own_transports(
        state: &Solution3D,
        mesh: &Mesh2D,
        ops: &DGOperators2D,
        geom: &GeometricFactors2D,
        sigma: &SigmaGrid,
        bathymetry: &Bathymetry2D,
        metric: MetricForm,
    ) -> LayerTransport {
        use crate::solver::rhs::{Boundaries3D, Exterior3D};
        let mut transport =
            LayerTransport::new(state.n_elements, ops, sigma.n_levels()).with_metric(metric);
        transport.compute(
            state,
            None,
            mesh,
            ops,
            geom,
            sigma,
            bathymetry,
            &Boundaries3D::default(),
            &Exterior3D::default(),
            0.1,
            Blocks::All(state.n_elements),
        );
        transport
    }

    /// A thermocline over a stratification that is stable everywhere, as a
    /// reference profile (S uniform), for the linear equation of state
    /// [`thermocline_density`].
    fn thermocline() -> TracerReferenceProfile {
        // (deeper under the probes' 300 m step, DGRS_IDENTITY_STEP)
        let bottom = if std::env::var("DGRS_IDENTITY_STEP").is_ok() {
            -320.0
        } else {
            -130.0
        };
        TracerReferenceProfile::from_smooth_fn(bottom, 5.0, 2701, |z| {
            (10.0 + 4.0 * ((z + 15.0) / 4.0).tanh() + 0.01 * z, 34.0)
        })
    }

    /// Thermal expansion of [`thermocline_density`] (1/°C).
    const ALPHA: f64 = 2e-4;

    /// `ρ = ρ₀ (1 − α (T − 10))`.
    fn thermocline_density(t: f64, _s: f64) -> f64 {
        RHO0 * (1.0 - ALPHA * (t - 10.0))
    }

    /// `(∂ρ/∂T, ∂ρ/∂S)` of [`thermocline_density`].
    fn thermocline_partials(_t: f64, _s: f64) -> (f64, f64) {
        (-RHO0 * ALPHA, 0.0)
    }

    /// TODO P1.3 gate, the identity the stability at rest stands on: about
    /// rest in a reference profile, the advection of the reference and the
    /// anomaly's pressure gradient exchange pseudo-energy exactly. For any
    /// layer transports `Q`, with a depth mean or without, and any density
    /// anomaly `ρ′`,
    ///
    /// ```text
    ///     g Σ m (ρ′/Γ) H_z ∂ρ′/∂t = −ρ₀ Σ m Q·F(ρ′),
    /// ```
    ///
    /// the rate of the available potential energy `½ g ρ′²/Γ` against the
    /// work of the force on the flow. The anomaly's rate is the tracers'
    /// whole advection of the fluid at rest in the reference (the
    /// conservative kernel, about the reference, with
    /// [`add_reference_advection`]) and, where the transports have a depth
    /// mean, the layer's own rise through the reference with the free
    /// surface, `Γ (1 + σ) ∂η/∂t`. On parallelograms and distorted elements,
    /// in both metric forms, over a cliff from 5 to 125 m under a
    /// thermocline, on stretched levels, through element faces, and in a
    /// shore element with dry nodes (the subcell interfaces between its
    /// columns that are not thin carry the layers' shear and their shares of
    /// the barotropic flux, and the force has the adjoint of both), and in
    /// elements on the subcells with no thin column, under either pairing of
    /// the depth mean ([`ShorePairing`]). The element's inventory of the
    /// advected reference is kept, too. Every case with the σ-pairs, with
    /// the pairs' routes, and with the routes on the shore elements' own
    /// interfaces as well ([`ReferenceFields::shore_routes`]); the tracers
    /// along those routes with the force's σ-pairs there miss the identity
    /// by 1.3e-3 to 6.3e-3 of its terms wherever the interfaces carry a flux
    /// (transports with a depth mean): that control.
    ///
    /// With the force's criterion for a shore element a thin column alone
    /// (as until 2026-11-29: the pairs' volume term in an element on the
    /// subcells that has none), the cases with such elements miss the
    /// identity by 9.6e-3, 1.2e-2 and 1.8e-2 of its terms (where it holds
    /// to 1e-11): the control.
    ///
    /// Every pass again over a bed of the depth-mean flow's own
    /// ([`flow_bed_under`]: "Two beds" in [`crate::time::mode_split`]): the
    /// pass's fluxes are over that bed, and the force that is their adjoint
    /// reads its shore elements, its lines and the shares `h*/D` there. With
    /// all of it read on the layers' bed instead (as until 2026-12-25) the
    /// identity misses: that control.
    ///
    /// Without the pressure's offset to the anomaly's first moment the
    /// identity misses by 8 % of the work for transports with a depth mean
    /// on these levels (3 % on uniform ones, the displacement's part), and
    /// without the shore element's terms by another 4 %.
    ///
    /// One term of the identity is the proof's and not the model's: the
    /// layers' rise is taken with the reference's gradient over the layer
    /// (what the tangent and the potential energy's weight take), while the
    /// model's reference, at the layer centre, changes with the free surface
    /// at its gradient there. The two agree where a layer resolves the
    /// reference, and the last assertion measures what the difference
    /// leaves of the identity for transports with a depth mean.
    #[test]
    fn the_reference_advection_and_the_pressure_gradient_exchange_pseudo_energy_exactly() {
        use crate::solver::rhs::{
            AdvectedTracer, Boundaries3D, ExtrapolationTracerBC3D, VerticalAdvection,
            apply_tracer_transport_3d,
        };
        // The identity's miss with the layers' true rise through the
        // reference, by the number of levels
        let mut missed = Vec::new();
        // `pass`: a barotropic pass moves the water of the elements with a
        // column under its subcell depth on the subcells, with the pairing's
        // flux through their interfaces, and the force is that flux's
        // adjoint: the central flux of the columns' transports (the
        // default), or the 2D kernel's first-order subcells' about rest,
        // `½ m·(h*_a ū_a + h*_b ū_b)` (`ShorePairing::InterfaceDepths`). At
        // a subcell depth of 30 m the shallow half of the basin (5 to 14 m)
        // is on the subcells with no thin column
        let interfaces = ShorePairing::InterfaceDepths { h_min: 1e-3 };
        let columns = ShorePairing::ColumnTransports;
        const FLOWS_SHALLOWS: f64 = 3.0;
        for (case, form, two_beds) in [
            (0.0, MetricForm::Conservative, false, 6, None),
            (0.12, MetricForm::Conservative, false, 6, None),
            (0.12, MetricForm::Averaged, false, 6, None),
            (0.0, MetricForm::Conservative, true, 6, None),
            (0.12, MetricForm::Conservative, true, 6, None),
            (0.12, MetricForm::Averaged, true, 6, None),
            (0.12, MetricForm::Averaged, true, 12, None),
            (0.12, MetricForm::Averaged, true, 24, None),
            (0.12, MetricForm::Averaged, true, 48, None),
            (
                0.0,
                MetricForm::Conservative,
                true,
                6,
                Some((interfaces, SUBCELL_DEPTH, None)),
            ),
            (
                0.12,
                MetricForm::Conservative,
                true,
                6,
                Some((interfaces, SUBCELL_DEPTH, None)),
            ),
            (
                0.12,
                MetricForm::Averaged,
                true,
                6,
                Some((interfaces, SUBCELL_DEPTH, None)),
            ),
            (
                0.0,
                MetricForm::Conservative,
                true,
                6,
                Some((columns, SUBCELL_DEPTH, None)),
            ),
            (
                0.0,
                MetricForm::Conservative,
                true,
                6,
                Some((columns, 30.0, None)),
            ),
            (
                0.12,
                MetricForm::Averaged,
                true,
                6,
                Some((columns, 30.0, None)),
            ),
            (
                0.12,
                MetricForm::Averaged,
                true,
                6,
                Some((interfaces, 30.0, None)),
            ),
            // (under the layers' shallows of 5 m and over the flow's of
            // 2.4 m: only its own bed puts an element without a thin column
            // there)
            (
                0.12,
                MetricForm::Averaged,
                true,
                6,
                Some((columns, FLOWS_SHALLOWS, None)),
            ),
            // The lines without a shallow node on the 2D kernel's pairs
            // (`ReferenceFields::shallow_lines`; `Some(flooded)`): across
            // the cliff at 30 m, and beside the shore's shallow and dry
            // nodes, with the land dry and with it flooded
            (
                0.0,
                MetricForm::Conservative,
                true,
                6,
                Some((interfaces, 30.0, Some(false))),
            ),
            (
                0.12,
                MetricForm::Averaged,
                true,
                6,
                Some((interfaces, 30.0, Some(false))),
            ),
            (
                0.12,
                MetricForm::Averaged,
                true,
                6,
                Some((columns, 30.0, Some(false))),
            ),
            (
                0.0,
                MetricForm::Conservative,
                true,
                6,
                Some((interfaces, SUBCELL_DEPTH, Some(true))),
            ),
            (
                0.12,
                MetricForm::Conservative,
                true,
                6,
                Some((interfaces, SUBCELL_DEPTH, Some(true))),
            ),
            (
                0.12,
                MetricForm::Averaged,
                true,
                6,
                Some((interfaces, SUBCELL_DEPTH, Some(true))),
            ),
            (
                0.0,
                MetricForm::Conservative,
                true,
                6,
                Some((interfaces, SUBCELL_DEPTH, Some(false))),
            ),
            (
                0.12,
                MetricForm::Conservative,
                true,
                6,
                Some((interfaces, SUBCELL_DEPTH, Some(false))),
            ),
            (
                0.12,
                MetricForm::Averaged,
                true,
                6,
                Some((interfaces, SUBCELL_DEPTH, Some(false))),
            ),
        ]
        .into_iter()
        .flat_map(|case| {
            // Every case with the σ-pairs, with pairs at equal heights
            // (the routes, `crate::solver::rhs::routes`), and with the
            // routes on the shore elements' own interfaces too
            // ... and those of a pass over two beds besides
            [
                (PressureGradientForm::SigmaPairs, false),
                (PressureGradientForm::EqualHeights, false),
                (PressureGradientForm::EqualHeights, true),
            ]
            .into_iter()
            .flat_map(move |form| [(case, form, false), (case, form, true)])
        })
        .filter(|&((.., pass), _, two_beds)| pass.is_some() || !two_beds)
        {
            let (distort, metric, depth_mean, levels, pass) = case;
            let (form, shore_routes) = form;
            let equal_heights = form == PressureGradientForm::EqualHeights;
            let paired = pass.is_some();
            // The force's subcell depth: the pass's, or (no pass: the layers
            // on the subcells where a column is thin) the thin depth
            let subcell_depth = pass.map_or(0.1, |(_, depth, _)| depth);
            // Whether the 2D kernel keeps its pairs on the lines without a
            // shallow node, and whether the land is flooded then
            let lines = pass.and_then(|(_, _, lines)| lines);
            let shallow_lines = lines.is_some();
            let (mesh, ops, geom, bathymetry, sigma, mut state) =
                cliff_basin_with(distort, 1.0, depth_mean, levels);
            let (nn, nl) = (ops.n_nodes, sigma.n_levels());
            let n = mesh.n_elements * nn * nl;
            let all = Blocks::All(mesh.n_elements);
            if lines == Some(true) {
                flood_the_land(&mut state, &bathymetry, nl);
            }
            if paired {
                // A free surface that is not level (continuous across the
                // faces; the shallows are left alone), so that the two
                // sides of a subcell interface carry different depths and
                // the force must give each node its own side's
                for idx in 0..mesh.n_elements * nn {
                    let depth = state.eta.data[idx] - bathymetry.data[idx];
                    let (r, s) = (ops.nodes_r[idx % nn], ops.nodes_s[idx % nn]);
                    let [x, y] = mesh.reference_to_physical(ElementIndex::new(idx / nn), r, s);
                    let ramp = ((depth - 1.0) / 5.0).clamp(0.0, 1.0);
                    state.eta.data[idx] += 0.3 * ramp * (x / 150.0).sin() * (y / 100.0).cos();
                }
            }
            let own_bed = two_beds.then(|| flow_bed_under(&state, &bathymetry));
            let flow_bed = own_bed.as_ref().unwrap_or(&bathymetry);
            let (profile, density, partials) =
                (thermocline(), thermocline_density, thermocline_partials);
            let mut fields = ReferenceFields::default();
            fields.fill(
                &profile,
                density,
                partials,
                &state,
                &bathymetry,
                &sigma,
                all,
            );
            // Any anomaly about the reference
            let mut seed = 0x2545_f491_4f6c_dd1d_u64;
            let anomaly: Vec<f64> = (0..n)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    0.3 * ((seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5)
                })
                .collect();
            for ((rho, &base), &a) in state.rho.iter_mut().zip(&fields.density).zip(&anomaly) {
                *rho = base + a;
            }
            fields.set_displacements(&state, &geom, &bathymetry, &sigma, 0.1, all);
            fields.shore_routes = shore_routes;
            fields.shallow_lines = shallow_lines;
            let mut transport = match pass {
                Some((pairing, depth, _)) => {
                    fields.shore = pairing;
                    pass_transports(
                        &state,
                        &mesh,
                        &ops,
                        &geom,
                        &sigma,
                        &bathymetry,
                        flow_bed,
                        metric,
                        pairing,
                        depth,
                        shallow_lines,
                    )
                }
                None => own_transports(&state, &mesh, &ops, &geom, &sigma, &bathymetry, metric),
            };
            if equal_heights {
                // The routes' heights, as `LayerTransport::compute` fills them
                transport.equal_heights = true;
                transport.shore_routes = shore_routes;
                transport.water = routes::Water::of_columns(&state.eta.data, &bathymetry.data);
                transport.heights = (0..n)
                    .map(|p| {
                        let (idx, l) = (p / nl, p % nl);
                        let (eta, bed) = (state.eta.data[idx], bathymetry.data[idx]);
                        eta + sigma.sigma_rho()[l] * (eta - bed)
                    })
                    .collect();
            }
            let transport = transport;
            // How many elements are on the subcells with no thin column (one
            // is thin over both beds or neither)
            let between = (0..mesh.n_elements)
                .filter(|&k| {
                    let depth = |i: usize| state.eta.data[k * nn + i] - flow_bed.data[k * nn + i];
                    (0..nn).all(|i| depth(i) >= 0.1)
                        && on_subcells((0..nn).map(depth), subcell_depth)
                })
                .count();

            // The force of the anomaly, and its work on the transports; and
            // the force with a thin column alone making a shore element, the
            // control
            let force_over =
                |flow_bed: Option<&Bathymetry2D>, subcell_depth: f64, fields: &ReferenceFields| {
                    let (mut fx, mut fy) = (vec![0.0; n], vec![0.0; n]);
                    compute_pressure_gradient(
                        &state,
                        &mesh,
                        &bathymetry,
                        flow_bed,
                        &sigma,
                        &ops,
                        &geom,
                        G,
                        RHO0,
                        RHO0,
                        0.1,
                        subcell_depth,
                        form,
                        metric,
                        Some(fields),
                        None,
                        &mut fx,
                        &mut fy,
                        all,
                    );
                    (fx, fy)
                };
            let force = |subcell_depth: f64, fields: &ReferenceFields| {
                force_over(own_bed.as_ref(), subcell_depth, fields)
            };
            let (fx, fy) = force(subcell_depth, &fields);
            let work_of = |(fx, fy): &(Vec<f64>, Vec<f64>)| -> f64 {
                (0..n)
                    .map(|p| {
                        let mass = geom.node_mass(p / nl / nn, p / nl % nn);
                        mass * RHO0 * (transport.hu[p] * fx[p] + transport.hv[p] * fy[p])
                    })
                    .sum()
            };
            let control = (between > 0).then(|| work_of(&force(0.1, &fields)));
            // The control of the two beds: the force's shores on the layers'
            let on_layers_bed =
                two_beds.then(|| work_of(&force_over(None, subcell_depth, &fields)));
            // The control of the shore elements' routes: the force's
            // σ-pairs along the interfaces the tracers cross by their routes
            let direct = shore_routes.then(|| {
                let direct = ReferenceFields {
                    shore_routes: false,
                    ..fields.clone()
                };
                work_of(&force(subcell_depth, &direct))
            });
            // The control of the lines on the pairs: the force with every
            // line's interfaces, against the pairs' water through the cuts
            let on_interfaces = shallow_lines.then(|| {
                let lines = count_deep_lines(&state, flow_bed, &ops, subcell_depth);
                assert!(lines >= 4, "test regime: {lines} lines on the pairs");
                let interfaces = ReferenceFields {
                    shallow_lines: false,
                    ..fields.clone()
                };
                (lines, work_of(&force(subcell_depth, &interfaces)))
            });

            // The tracers at rest in the reference: their whole advection,
            // and the layers' own (a uniform field's), as inventory rates
            let [reference_t, reference_s] = &fields.tracers;
            let ones = vec![1.0; n];
            let boundaries = Boundaries3D::default();
            let (mut rate_t, mut rate_s) = (vec![0.0; n], vec![0.0; n]);
            apply_tracer_transport_3d(
                [
                    AdvectedTracer {
                        reference: Some(reference_t),
                        ..AdvectedTracer::new(&mut rate_t, reference_t, &ExtrapolationTracerBC3D)
                    },
                    AdvectedTracer {
                        reference: Some(reference_s),
                        ..AdvectedTracer::new(&mut rate_s, reference_s, &ExtrapolationTracerBC3D)
                    },
                ],
                &transport,
                &mesh,
                &ops,
                &geom,
                &boundaries,
                VerticalAdvection::LimitedAkima,
                all,
            );
            let (mut rate_h, mut unused) = (vec![0.0; n], vec![0.0; n]);
            apply_tracer_transport_3d(
                [
                    AdvectedTracer::new(&mut rate_h, &ones, &ExtrapolationTracerBC3D),
                    AdvectedTracer::new(&mut unused, &ones, &ExtrapolationTracerBC3D),
                ],
                &transport,
                &mesh,
                &ops,
                &geom,
                &boundaries,
                VerticalAdvection::LimitedAkima,
                all,
            );
            let conservative: f64 = (0..n)
                .map(|p| geom.node_mass(p / nl / nn, p / nl % nn) * rate_t[p])
                .sum();
            // The exchange without the share's floor (`CHORD_FLOOR`), which
            // is exact; with it, what the edges under the floor miss
            let floor = fields.chord_floor;
            let mut floored = (rate_t.clone(), rate_s.clone());
            add_reference_advection(
                [&mut floored.0, &mut floored.1],
                [reference_t, reference_s],
                &fields,
                &state,
                &transport,
                &ops,
                &geom,
                &sigma,
                &bathymetry,
                0.1,
                all,
            );
            fields.chord_floor = [0.0; 2];
            add_reference_advection(
                [&mut rate_t, &mut rate_s],
                [reference_t, reference_s],
                &fields,
                &state,
                &transport,
                &ops,
                &geom,
                &sigma,
                &bathymetry,
                0.1,
                all,
            );
            fields.chord_floor = floor;

            let (rho_t, _) = partials(0.0, 0.0);
            let (mut potential, mut work, mut scale) = (0.0, 0.0, 0.0);
            let (mut inventory, mut inventory_scale) = (0.0, 0.0);
            let mut point_rate = 0.0;
            // The floor's share of the potential energy's rate
            let mut floor_rate = 0.0;
            for p in 0..n {
                let (idx, mass) = (p / nl, geom.node_mass(p / nl / nn, p / nl % nn));
                inventory += mass * rate_t[p];
                inventory_scale += mass * rate_t[p].abs();
                work += mass * RHO0 * (transport.hu[p] * fx[p] + transport.hv[p] * fy[p]);
                // H ∂ρ/∂t at the node: the temperature's rate less the
                // layer's own, times ∂ρ/∂T
                let gamma = fields.stratification[p];
                if state.eta.data[idx] - bathymetry.data[idx] < 0.1 {
                    continue;
                }
                assert!(gamma > 0.0, "test regime: Γ = {gamma:.2e} at a wet node");
                // … and the layer's own rise through the reference,
                // (1 + σ) ∂η/∂t, with ∂η/∂t the column's layers' rates
                let rise: f64 = rate_h[idx * nl..(idx + 1) * nl].iter().sum();
                let l = p % nl;
                let h = (state.eta.data[idx] - bathymetry.data[idx]) * sigma.d_sigma()[l];
                let lifted = rho_t * (rate_t[p] - reference_t[p] * rate_h[p])
                    + gamma * h * (1.0 + sigma.sigma_rho()[l]) * rise;
                potential += mass * G * anomaly[p] / gamma * lifted;
                scale += mass * (G * anomaly[p] / gamma * lifted).abs();
                floor_rate += mass * G * anomaly[p] / gamma * rho_t * (floored.0[p] - rate_t[p]);
                // The reference at the layer centre itself changes with the
                // free surface at its gradient there, not over the layer
                let z = state.eta.data[idx]
                    + sigma.sigma_rho()[l] * (state.eta.data[idx] - bathymetry.data[idx]);
                let at = |z: f64| {
                    let (t, s) = profile.at(z);
                    density(t, s)
                };
                let point = -(at(z + 1e-3) - at(z - 1e-3)) / 2e-3;
                point_rate += mass * G * anomaly[p] / gamma
                    * (point - gamma)
                    * h
                    * (1.0 + sigma.sigma_rho()[l])
                    * rise;
            }
            if depth_mean
                && distort > 0.0
                && metric == MetricForm::Averaged
                && !paired
                && !equal_heights
            {
                println!(
                    "{levels} levels: with the reference's gradient at the layer centres in \
                     the layers' rise, the identity misses by {:.2e} of its terms",
                    (point_rate / scale).abs()
                );
                missed.push((point_rate / scale).abs());
            }
            println!(
                "{form:?}, shore routes {shore_routes}, distortion {distort}, {metric:?}, \
                 depth mean {depth_mean}, \
                 {levels} levels, pass {pass:?}, two beds {two_beds} ({between} elements on \
                 the subcells with no thin column): \
                 the potential energy's rate {potential:.6e}, the force's work {work:.6e} \
                 (scale {scale:.2e}); the elements' inventory rate {inventory:.2e} \
                 (conservative {conservative:.2e}, scale {inventory_scale:.2e})"
            );
            assert!(scale > 1.0, "test regime: scale {scale:.2e}");
            // The floor: the edges where the reference's jump is under a
            // millionth of its range take the chord, not the tangent (the
            // thermocline's tails); they miss the identity by 3e-8 of its
            // terms on the cliff (measured)
            println!(
                "  the share's floor misses by {:.2e} of the terms",
                (floor_rate / scale).abs()
            );
            assert!(
                (floor_rate / scale).abs() < 1e-7,
                "the share's floor misses the identity by {:.2e}",
                (floor_rate / scale).abs()
            );
            assert!(
                (potential + work).abs() < 1e-11 * scale,
                "distortion {distort}, {metric:?}, pass {pass:?}, two beds {two_beds}: the \
                 potential energy's rate {potential:.12e} against the force's work {work:.12e} \
                 (scale {scale:.2e})"
            );
            // What a control misses at least: little at the flow's shallows,
            // where one element of six changes sides, from one force level by
            // level to another
            let at_flows_shallows = pass.is_some_and(|(_, depth, _)| depth == FLOWS_SHALLOWS);
            let least = |elsewhere: f64| if at_flows_shallows { 1e-5 } else { elsewhere };
            if pass.is_some_and(|(_, depth, _)| depth > 1.0) {
                assert_eq!(
                    between > 0,
                    two_beds || !at_flows_shallows,
                    "test regime: elements on the subcells without a thin column"
                );
            }
            if let Some(control) = control {
                let miss = (potential + control).abs() / scale;
                println!("  with a thin column alone making a shore element: misses by {miss:.2e}");
                assert!(
                    miss > least(1e-4),
                    "the control holds the identity: {miss:.2e}"
                );
            }
            if let Some(on_layers_bed) = on_layers_bed {
                let miss = (potential + on_layers_bed).abs() / scale;
                println!("  with the force's shores on the layers' bed: misses by {miss:.2e}");
                // (the columns' own transports ask the bed for the shore
                // elements alone, the same over both but at the flow's
                // shallows)
                let paired = pass.is_some_and(|(pairing, ..)| pairing == interfaces);
                assert!(
                    miss > least(1e-3) || !paired && !at_flows_shallows,
                    "the two beds' control holds the identity: {miss:.2e}"
                );
            }
            if let Some((lines, on_interfaces)) = on_interfaces {
                let miss = (potential + on_interfaces).abs() / scale;
                println!(
                    "  {lines} lines on the pairs; with the interfaces' force along them: \
                     misses by {miss:.2e}"
                );
                assert!(
                    miss > 1e-4,
                    "the lines' control holds the identity: {miss:.2e}"
                );
            }
            if let Some(direct) = direct {
                let miss = (potential + direct).abs() / scale;
                println!("  with the force's σ-pairs along the shore routes: misses by {miss:.2e}");
                // (the interfaces carry the depth mean's flux alone; with
                // eight of the basin's lines on the pairs the sum's parts
                // cancel to 3.4e-5 on the distorted elements)
                assert!(
                    !depth_mean || miss > 1e-5,
                    "the routes' control holds the identity: {miss:.2e}"
                );
            }
            // Walls around: the advected reference's inventory does not change
            assert!(
                inventory.abs() < 1e-12 * inventory_scale,
                "distortion {distort}, {metric:?}: the inventory changes at {inventory:.3e} \
                 (scale {inventory_scale:.2e})"
            );
        }
        // Measured 3.0e-2, 1.4e-2, 7.6e-4 and 4.5e-7 of the identity's terms
        // on 6, 12, 24 and 48 levels: gone once the layers resolve the
        // thermocline (8 m thick, in 5 to 125 m of water)
        assert!(
            missed.windows(2).all(|m| m[1] < m[0]) && missed[2] < 2e-3 && missed[3] < 1e-5,
            "the miss with the reference's own rise does not vanish with the levels: {missed:?}"
        );
    }

    /// The step's bound on the reference's waves along sloping levels
    /// ([`ReferenceFields::sloping_level_rate`]) against the kernels. In the
    /// pseudo-energy's coordinates, the pairs' advection of the reference
    /// (the split form's chords with [`add_reference_advection`], no flux
    /// through the σ-surfaces) is a matrix `B` from the layers' velocities
    /// to the anomaly's rate, assembled here column by column in every
    /// element of the cliff basin; its largest singular value (power
    /// iteration on `BᵀB`) is the largest frequency of the oscillation the
    /// pairs and the anomaly's pressure gradient make. The bound is at
    /// least that in every element without a thin column (measured 1.2 to
    /// 1.5 times it; on distorted elements too, in both metric forms). In
    /// the shore element the edges are the subcell interfaces between its
    /// columns that are not thin, whose flux corrects the layers' own to the
    /// barotropic one.
    ///
    /// The assembled operator has the element's displacement in it, which
    /// the bound does not count. Under a smooth reference (an exponential
    /// over 100 m) it is a larger part: the bound is then 1.07 to 1.54 times
    /// the frequency here, and the review of 2026-11-21 measured 0.97 for
    /// one such reference, so the gate allows the frequency 10 % over the
    /// bound there.
    ///
    /// The step does not take the bound where it could bind but the
    /// frequency itself ([`ReferenceFields::sloping_level_frequency`], the
    /// same operator applied pair by pair, displacement and all): within
    /// 1 % of the kernels' here (measured 0.4 % at most), under both
    /// references. The bound decides which elements are measured, and is
    /// the step's own in an element with a thin column.
    ///
    /// All of it again with the depth-mean flow on a bed of its own
    /// ([`flow_bed_under`], up to 2.2 times as deep as the layers): a unit of
    /// its energy then moves up to 1.48 times the water ([`unit_transport`]),
    /// which the bound and the measurement have to count
    /// ([`SlopingElement::mean_gain`]).
    #[test]
    fn the_sloping_level_rate_bounds_the_pairs_frequency() {
        // A smooth reference too (T̄ exponential over 100 m): the element's
        // displacement is then a larger part of the operator
        let smooth = TracerReferenceProfile::from_smooth_fn(-130.0, 5.0, 2701, |z| {
            (10.0 + 6.0 * (z / 100.0).exp(), 34.0)
        });
        // `paired`: the shore element's layers under the flux of the 2D
        // kernel's first-order subcells, and the bound with the
        // interfaces' depths (`ShorePairing::InterfaceDepths`). `lines`: its
        // lines without a shallow node on that kernel's pairs besides
        // (`ReferenceFields::shallow_lines`; `Some(flooded)`: beside the
        // dry land, and with the land flooded, a shallow corner and no dry
        // node)
        for (case, two_beds) in [
            (
                0.0,
                MetricForm::Conservative,
                thermocline(),
                true,
                false,
                None,
            ),
            (
                0.12,
                MetricForm::Conservative,
                thermocline(),
                true,
                false,
                None,
            ),
            (0.12, MetricForm::Averaged, thermocline(), true, false, None),
            (0.12, MetricForm::Averaged, smooth, false, false, None),
            (
                0.0,
                MetricForm::Conservative,
                thermocline(),
                true,
                true,
                None,
            ),
            (0.12, MetricForm::Averaged, thermocline(), true, true, None),
            (
                0.0,
                MetricForm::Conservative,
                thermocline(),
                true,
                true,
                Some(true),
            ),
            (
                0.12,
                MetricForm::Averaged,
                thermocline(),
                true,
                true,
                Some(true),
            ),
            (
                0.0,
                MetricForm::Conservative,
                thermocline(),
                true,
                true,
                Some(false),
            ),
            (
                0.12,
                MetricForm::Averaged,
                thermocline(),
                true,
                true,
                Some(false),
            ),
        ]
        .iter()
        .flat_map(|case| [(case, false), (case, true)])
        {
            let &(distort, metric, ref profile, sharp, paired, lines) = case;
            let (mesh, ops, geom, bathymetry, sigma, mut state) = cliff_basin(distort, 0.0);
            let (nn, nl) = (ops.n_nodes, sigma.n_levels());
            let (ne, per_element) = (mesh.n_elements, nn * nl);
            let n = ne * per_element;
            let h_min = 1e-3;
            let shallow_lines = lines.is_some();
            if lines == Some(true) {
                flood_the_land(&mut state, &bathymetry, nl);
                state.u.fill(0.0);
                state.v.fill(0.0);
            }
            let own_bed = two_beds.then(|| flow_bed_under(&state, &bathymetry));
            let flow_bed = own_bed.as_ref().unwrap_or(&bathymetry);
            if shallow_lines {
                let on_pairs = count_deep_lines(&state, flow_bed, &ops, SUBCELL_DEPTH);
                assert!(on_pairs >= 4, "test regime: {on_pairs} lines on the pairs");
            }
            let mut fields = ReferenceFields {
                shore: if paired {
                    ShorePairing::InterfaceDepths { h_min }
                } else {
                    ShorePairing::ColumnTransports
                },
                shallow_lines,
                ..ReferenceFields::default()
            };
            fields.fill(
                profile,
                thermocline_density,
                thermocline_partials,
                &state,
                &bathymetry,
                &sigma,
                Blocks::All(ne),
            );
            let depth =
                |k: usize, i: usize| state.eta.data[k * nn + i] - bathymetry.data[k * nn + i];
            let flow_depth =
                |k: usize, i: usize| state.eta.data[k * nn + i] - flow_bed.data[k * nn + i];
            // Off the subcells: the pairs move the layers
            let wet = |k: usize| !on_subcells((0..nn).map(|i| flow_depth(k, i)), SUBCELL_DEPTH);
            // m H_z of a layer
            let volume = |k: usize, i: usize, l: usize| {
                geom.node_mass(k, i) * depth(k, i) * sigma.d_sigma()[l]
            };
            let [reference_t, reference_s] = &fields.tracers;
            let mut transport = LayerTransport::new(ne, &ops, nl).with_metric(metric);
            // B of every element, [row = node, level][column = node, level, x|y]
            let columns = 2 * per_element;
            let mut b = vec![0.0; ne * per_element * columns];
            let (mut rate_t, mut rate_s) = (vec![0.0; n], vec![0.0; n]);
            for column in 0..columns {
                let (at, y) = (column / 2, column % 2 == 1);
                // A unit of √(ρ₀ m H_z) u at the column's node and level of
                // every element, as its layer transport H_z u
                transport.hu.fill(0.0);
                transport.hv.fill(0.0);
                for k in (0..ne).filter(|&k| wet(k)) {
                    let (i, l) = (at / nl, at % nl);
                    let field = if y {
                        &mut transport.hv
                    } else {
                        &mut transport.hu
                    };
                    let depths = [depth(k, i), flow_depth(k, i)];
                    let q = &mut field[k * per_element + i * nl..][..nl];
                    unit_transport(geom.node_mass(k, i), depths, sigma.d_sigma(), l, q);
                }
                rate_t.fill(0.0);
                rate_s.fill(0.0);
                add_reference_advection(
                    [&mut rate_t, &mut rate_s],
                    [reference_t, reference_s],
                    &fields,
                    &state,
                    &transport,
                    &ops,
                    &geom,
                    &sigma,
                    &bathymetry,
                    0.1,
                    Blocks::All(ne),
                );
                for k in (0..ne).filter(|&k| wet(k)) {
                    let averaged = metric.averaged_on(&geom, k);
                    let block = k * per_element;
                    // The split form's own advection of the reference along
                    // the pairs, −(1/m_i) Σ_j ½ Φ_ij (T̄_j − T̄_i)
                    for i in 0..nn {
                        for j in i + 1..nn {
                            let [(dx_ij, dy_ij), (dx_ji, dy_ji)] =
                                pair_derivatives(&ops, &geom, k, i, j, averaged);
                            let (m_i, m_j) = (geom.node_mass(k, i), geom.node_mass(k, j));
                            for l in 0..nl {
                                let (a, c) = (block + i * nl + l, block + j * nl + l);
                                let half = 0.5
                                    * (m_i * (dx_ij * transport.hu[a] + dy_ij * transport.hv[a])
                                        - m_j
                                            * (dx_ji * transport.hu[c] + dy_ji * transport.hv[c]));
                                let chord = reference_t[c] - reference_t[a];
                                rate_t[a] -= half * chord / m_i;
                                rate_t[c] -= half * chord / m_j;
                            }
                        }
                    }
                    // … as the rate of ρ′ √(g m H_z / Γ)
                    for row in 0..per_element {
                        let (i, l) = (row / nl, row % nl);
                        let gamma = fields.stratification[block + row];
                        assert!(gamma > 0.0, "the reference is stable");
                        let h = depth(k, i) * sigma.d_sigma()[l];
                        let rate = -RHO0 * ALPHA * rate_t[block + row] / h;
                        b[(block + row) * columns + column] =
                            rate * (G * volume(k, i, l) / gamma).sqrt();
                    }
                }
            }
            // In an element with a thin column: the subcell interfaces
            // between its other columns, one unit of √(ρ₀ m H_z) u at a node
            // and level of every such element at a time, as velocities
            let n1 = ops.n_1d;
            let n_sub = subcell_interfaces(n1);
            let deep = |k: usize, i: usize| depth(k, i) >= 0.1;
            let mut shore = vec![0.0; ne * per_element * columns];
            for column in 0..columns {
                let (at, y) = (column / 2, column % 2 == 1);
                let (node, level) = (at / nl, at % nl);
                let mut flow = state.clone();
                for k in (0..ne).filter(|&k| !wet(k) && deep(k, node)) {
                    let field = if y { &mut flow.v } else { &mut flow.u };
                    let u = &mut field[(k * nn + node) * nl..][..nl];
                    let depths = [depth(k, node), flow_depth(k, node)];
                    unit_transport(geom.node_mass(k, node), depths, sigma.d_sigma(), level, u);
                    for (u, &ds) in u.iter_mut().zip(sigma.d_sigma()) {
                        *u /= depths[0] * ds;
                    }
                }
                let mut transport = if paired {
                    let (sigma, bed) = (&sigma, &bathymetry);
                    let pairing = ShorePairing::InterfaceDepths { h_min };
                    pass_transports(
                        &flow,
                        &mesh,
                        &ops,
                        &geom,
                        sigma,
                        bed,
                        flow_bed,
                        metric,
                        pairing,
                        SUBCELL_DEPTH,
                        shallow_lines,
                    )
                } else {
                    own_transports(&flow, &mesh, &ops, &geom, &sigma, &bathymetry, metric)
                };
                transport.omega.fill(0.0);
                rate_t.fill(0.0);
                rate_s.fill(0.0);
                add_reference_advection(
                    [&mut rate_t, &mut rate_s],
                    [reference_t, reference_s],
                    &fields,
                    &state,
                    &transport,
                    &ops,
                    &geom,
                    &sigma,
                    &bathymetry,
                    0.1,
                    Blocks::All(ne),
                );
                for k in (0..ne).filter(|&k| !wet(k)) {
                    assert!(transport.subcell_elements[k], "element {k} on the subcells");
                    let block = k * per_element;
                    // The interfaces' own (central) advection of the reference
                    for dir in 0..2 {
                        for line in 0..n1 {
                            for a in 0..n1 - 1 {
                                let (i, j) =
                                    (line_node(n1, dir, line, a), line_node(n1, dir, line, a + 1));
                                let slot = k * n_sub + subcell_slot(n1, dir, line, a);
                                for l in 0..nl {
                                    let (a, c) = (block + i * nl + l, block + j * nl + l);
                                    let half = 0.5
                                        * ops.weights_1d[line]
                                        * transport.subcell[slot * nl + l];
                                    let chord = reference_t[c] - reference_t[a];
                                    rate_t[a] -= half * chord / geom.node_mass(k, i);
                                    rate_t[c] -= half * chord / geom.node_mass(k, j);
                                }
                            }
                        }
                    }
                    for row in (0..per_element).filter(|row| deep(k, row / nl)) {
                        let (i, l) = (row / nl, row % nl);
                        let gamma = fields.stratification[block + row];
                        let h = depth(k, i) * sigma.d_sigma()[l];
                        let rate = -RHO0 * ALPHA * rate_t[block + row] / h;
                        shore[(block + row) * columns + column] =
                            rate * (G * volume(k, i, l) / gamma).sqrt();
                    }
                }
            }
            // The largest singular value of an element's B, from below
            let largest = |b: &[f64], columns: usize| {
                let mut x: Vec<f64> = (0..columns)
                    .map(|c| 1.0 + 0.37 * (c as f64).sin())
                    .collect();
                let mut y = vec![0.0; per_element];
                let mut frequency = 0.0_f64;
                for _ in 0..500 {
                    for (row, y) in y.iter_mut().enumerate() {
                        *y = b[row * columns..(row + 1) * columns]
                            .iter()
                            .zip(&x)
                            .map(|(b, x)| b * x)
                            .sum();
                    }
                    let norm_x = x.iter().map(|x| x * x).sum::<f64>().sqrt();
                    let norm_y = y.iter().map(|y| y * y).sum::<f64>().sqrt();
                    frequency = norm_y / norm_x;
                    if frequency == 0.0 {
                        break;
                    }
                    for (c, x) in x.iter_mut().enumerate() {
                        *x = (0..per_element)
                            .map(|row| b[row * columns + c] * y[row])
                            .sum();
                    }
                    let norm = x.iter().map(|x| x * x).sum::<f64>().sqrt();
                    x.iter_mut().for_each(|x| *x /= norm);
                }
                frequency
            };
            let mut scratch = vec![0.0; 5 * per_element];
            let (mut steep, mut shores) = (0, 0);
            for k in 0..ne {
                let bound = fields.sloping_level_rate(
                    &state,
                    &mesh,
                    &ops,
                    &geom,
                    &bathymetry,
                    own_bed.as_ref(),
                    &sigma,
                    G / RHO0,
                    0.1,
                    SUBCELL_DEPTH,
                    metric,
                    k,
                    &mut scratch,
                );
                let measured = fields.sloping_level_frequency(
                    &state,
                    &ops,
                    &geom,
                    &bathymetry,
                    own_bed.as_ref(),
                    &sigma,
                    G / RHO0,
                    0.1,
                    SUBCELL_DEPTH,
                    metric,
                    k,
                    &mut scratch,
                );
                assert_eq!(measured.is_some(), wet(k), "element {k}");
                let b = &b[k * per_element * columns..(k + 1) * per_element * columns];
                if !wet(k) {
                    assert!(b.iter().all(|&x| x == 0.0), "pairs act in element {k}");
                    let rows = k * per_element * columns..(k + 1) * per_element * columns;
                    let frequency = largest(&shore[rows], columns);
                    println!(
                        "distortion {distort}, {metric:?}, paired {paired}, lines {lines:?}, two \
                         beds {two_beds}, shore element {k}: frequency {frequency:.4e} 1/s, bound \
                         {bound:.4e} ({:.2})",
                        bound / frequency
                    );
                    assert!(
                        frequency <= bound,
                        "shore element {k}: frequency {frequency:.4e} above the bound {bound:.4e}"
                    );
                    assert!(
                        bound < 4.0 * frequency,
                        "shore element {k}: the bound {bound:.4e} is slack on {frequency:.4e}"
                    );
                    if !two_beds && lines != Some(true) {
                        // The bound's slack would hide a depth mean's gain.
                        // A flow many times as deep everywhere has the same
                        // shares h*/D and outweighs the shear, and over four
                        // times the depth it moves twice the water for a
                        // unit of its energy
                        let mut over = |times: f64| {
                            let mut deep = bathymetry.clone();
                            for (b, &eta) in deep.data.iter_mut().zip(&state.eta.data) {
                                *b = eta - times * (eta - *b);
                            }
                            fields.sloping_level_rate(
                                &state,
                                &mesh,
                                &ops,
                                &geom,
                                &bathymetry,
                                Some(&deep),
                                &sigma,
                                G / RHO0,
                                0.1,
                                SUBCELL_DEPTH,
                                metric,
                                k,
                                &mut scratch,
                            )
                        };
                        let (once, twice) = (over(1e4), over(4e4));
                        println!("  over 1e4 and 4e4 times the depth: {once:.4e}, {twice:.4e} 1/s");
                        assert!(
                            once > 10.0 * bound && (twice / once - 2.0).abs() < 0.02,
                            "shore element {k}: {once:.6e} and {twice:.6e} over 1e4 and 4e4 \
                             times the depth, {bound:.6e} over the layers'"
                        );
                    }
                    shores += usize::from(frequency > 0.0);
                    continue;
                }
                let frequency = largest(b, columns);
                let measured = measured.expect("no thin column");
                println!(
                    "distortion {distort}, {metric:?}, {} reference, two beds {two_beds}, element \
                     {k}: frequency {frequency:.4e} 1/s, measured {measured:.4e} ({:.4}), bound \
                     {bound:.4e} ({:.2})",
                    if sharp { "thermocline" } else { "smooth" },
                    measured / frequency,
                    bound / frequency
                );
                // The step's own measurement is the kernels' frequency: the
                // same operator, displacement and all, from below
                assert!(
                    (measured - frequency).abs() <= 1e-2 * frequency.max(1e-6),
                    "element {k}: measured {measured:.6e}, the kernels' {frequency:.6e}"
                );
                // The bound is the pairs': the element's displacement, a
                // term of rank one, is not in it. Under a thermocline the
                // bound holds with it; under a smooth reference it may not,
                // by a few per cent
                assert!(
                    frequency <= if sharp { bound } else { 1.1 * bound },
                    "element {k}: frequency {frequency:.4e} above the bound {bound:.4e}"
                );
                if sharp {
                    assert!(
                        bound < 2.5 * frequency,
                        "element {k}: the bound {bound:.4e} is slack on {frequency:.4e}"
                    );
                }
                steep += usize::from(frequency > 5e-3);
            }
            if sharp {
                assert!(steep >= 2, "the cliff's elements carry the frequency");
            }
            assert!(shores >= 1, "the shore element carries its own");
        }
    }

    /// The step's frequency with the pairs at equal heights
    /// ([`ReferenceFields::route_frequency`]) against the kernels, as
    /// [`the_sloping_level_rate_bounds_the_pairs_frequency`] has the direct
    /// pairs'. `B`, from the layers' velocities to the anomaly's rate in
    /// the pseudo-energy's coordinates, is assembled column by column from
    /// the routes' advection of the reference: the direct pairs' chords,
    /// their replacement by the routes
    /// ([`crate::solver::rhs::transport_3d::route_correction_levels`]) and
    /// [`add_reference_advection`] along the routes. Its largest singular
    /// value is the measurement to 1 % in every element without a thin
    /// column, on distorted elements and in both metric forms, under a
    /// thermocline and under a smooth reference; and with the depth-mean
    /// flow on a bed of its own.
    ///
    /// The routes' frequency is not the direct pairs': over the cliff under
    /// the thermocline it is a fraction of it (the hops are a layer apart at
    /// most, and the climbs pass a stratification that is thin beside the
    /// chord), and the gate holds that it is lower there.
    #[test]
    fn the_route_frequency_is_the_routes_operators() {
        use crate::solver::rhs::transport_3d::route_correction_levels;
        let smooth = TracerReferenceProfile::from_smooth_fn(-130.0, 5.0, 2701, |z| {
            (10.0 + 6.0 * (z / 100.0).exp(), 34.0)
        });
        for (case, two_beds) in [
            (0.0, MetricForm::Conservative, thermocline(), true),
            (0.12, MetricForm::Conservative, thermocline(), true),
            (0.12, MetricForm::Averaged, thermocline(), true),
            (0.12, MetricForm::Averaged, smooth, false),
        ]
        .iter()
        .flat_map(|case| [(case, false), (case, true)])
        {
            let &(distort, metric, ref profile, sharp) = case;
            let (mesh, ops, geom, bathymetry, sigma, state) = cliff_basin(distort, 0.0);
            let own_bed = two_beds.then(|| flow_bed_under(&state, &bathymetry));
            let flow_bed = own_bed.as_ref().unwrap_or(&bathymetry);
            let (nn, nl) = (ops.n_nodes, sigma.n_levels());
            let (ne, per_element) = (mesh.n_elements, nn * nl);
            let n = ne * per_element;
            let mut fields = ReferenceFields::default();
            fields.fill(
                profile,
                thermocline_density,
                thermocline_partials,
                &state,
                &bathymetry,
                &sigma,
                Blocks::All(ne),
            );
            let depth =
                |k: usize, i: usize| state.eta.data[k * nn + i] - bathymetry.data[k * nn + i];
            let flow_depth =
                |k: usize, i: usize| state.eta.data[k * nn + i] - flow_bed.data[k * nn + i];
            let wet = |k: usize| (0..nn).all(|i| depth(k, i) >= 0.1);
            let volume = |k: usize, i: usize, l: usize| {
                geom.node_mass(k, i) * depth(k, i) * sigma.d_sigma()[l]
            };
            let [reference_t, reference_s] = &fields.tracers;
            let mut transport = LayerTransport::new(ne, &ops, nl).with_metric(metric);
            // The routes' heights, as `LayerTransport::compute` fills them
            transport.equal_heights = true;
            transport.water = routes::Water::of_columns(&state.eta.data, &bathymetry.data);
            transport.heights = (0..n)
                .map(|p| {
                    let (idx, l) = (p / nl, p % nl);
                    let (eta, bed) = (state.eta.data[idx], bathymetry.data[idx]);
                    eta + sigma.sigma_rho()[l] * (eta - bed)
                })
                .collect();
            let columns = 2 * per_element;
            let mut b = vec![0.0; ne * per_element * columns];
            let (mut rate_t, mut rate_s) = (vec![0.0; n], vec![0.0; n]);
            let (mut correction, mut up) = (vec![0.0; per_element], vec![0.0; nn * nl]);
            for column in 0..columns {
                let (at, y) = (column / 2, column % 2 == 1);
                transport.hu.fill(0.0);
                transport.hv.fill(0.0);
                for k in (0..ne).filter(|&k| wet(k)) {
                    let (i, l) = (at / nl, at % nl);
                    let field = if y {
                        &mut transport.hv
                    } else {
                        &mut transport.hu
                    };
                    let depths = [depth(k, i), flow_depth(k, i)];
                    let q = &mut field[k * per_element + i * nl..][..nl];
                    unit_transport(geom.node_mass(k, i), depths, sigma.d_sigma(), l, q);
                }
                rate_t.fill(0.0);
                rate_s.fill(0.0);
                add_reference_advection(
                    [&mut rate_t, &mut rate_s],
                    [reference_t, reference_s],
                    &fields,
                    &state,
                    &transport,
                    &ops,
                    &geom,
                    &sigma,
                    &bathymetry,
                    0.1,
                    Blocks::All(ne),
                );
                for k in (0..ne).filter(|&k| wet(k)) {
                    let averaged = metric.averaged_on(&geom, k);
                    let block = k * per_element;
                    let element = block..block + per_element;
                    // The direct pairs' advection of the reference …
                    for i in 0..nn {
                        for j in i + 1..nn {
                            let [(dx_ij, dy_ij), (dx_ji, dy_ji)] =
                                pair_derivatives(&ops, &geom, k, i, j, averaged);
                            let (m_i, m_j) = (geom.node_mass(k, i), geom.node_mass(k, j));
                            for l in 0..nl {
                                let (a, c) = (block + i * nl + l, block + j * nl + l);
                                let half = 0.5
                                    * (m_i * (dx_ij * transport.hu[a] + dy_ij * transport.hv[a])
                                        - m_j
                                            * (dx_ji * transport.hu[c] + dy_ji * transport.hv[c]));
                                let chord = reference_t[c] - reference_t[a];
                                rate_t[a] -= half * chord / m_i;
                                rate_t[c] -= half * chord / m_j;
                            }
                        }
                    }
                    // … taken along the routes
                    correction.fill(0.0);
                    route_correction_levels(
                        &ops,
                        &geom,
                        metric,
                        k,
                        &transport.hu[element.clone()],
                        &transport.hv[element.clone()],
                        &transport.heights[element.clone()],
                        &transport.water[k * nn..(k + 1) * nn],
                        [(&reference_t[element.clone()], &reference_t[element])],
                        [&mut correction[..]],
                        &mut up,
                        true,
                    );
                    for row in 0..per_element {
                        let (i, l) = (row / nl, row % nl);
                        let gamma = fields.stratification[block + row];
                        assert!(gamma > 0.0, "the reference is stable");
                        let h = depth(k, i) * sigma.d_sigma()[l];
                        let rate = -RHO0 * ALPHA * (rate_t[block + row] - correction[row]) / h;
                        b[(block + row) * columns + column] =
                            rate * (G * volume(k, i, l) / gamma).sqrt();
                    }
                }
            }
            // The largest singular value of an element's B, from below
            let largest = |b: &[f64]| {
                let mut x: Vec<f64> = (0..columns)
                    .map(|c| 1.0 + 0.37 * (c as f64).sin())
                    .collect();
                let mut y = vec![0.0; per_element];
                let mut frequency = 0.0_f64;
                for _ in 0..500 {
                    for (row, y) in y.iter_mut().enumerate() {
                        *y = b[row * columns..(row + 1) * columns]
                            .iter()
                            .zip(&x)
                            .map(|(b, x)| b * x)
                            .sum();
                    }
                    let norm_x = x.iter().map(|x| x * x).sum::<f64>().sqrt();
                    let norm_y = y.iter().map(|y| y * y).sum::<f64>().sqrt();
                    frequency = norm_y / norm_x;
                    if frequency == 0.0 {
                        break;
                    }
                    for (c, x) in x.iter_mut().enumerate() {
                        *x = (0..per_element)
                            .map(|row| b[row * columns + c] * y[row])
                            .sum();
                    }
                    let norm = x.iter().map(|x| x * x).sum::<f64>().sqrt();
                    x.iter_mut().for_each(|x| *x /= norm);
                }
                frequency
            };
            let mut scratch = vec![0.0; 8 * per_element];
            let (mut steep, mut lower) = (0, 0);
            for k in 0..ne {
                let measured = fields.route_frequency(
                    &state,
                    &ops,
                    &geom,
                    &bathymetry,
                    own_bed.as_ref(),
                    &sigma,
                    G / RHO0,
                    0.1,
                    SUBCELL_DEPTH,
                    metric,
                    k,
                    &mut scratch,
                );
                assert_eq!(measured.is_some(), wet(k), "element {k}");
                let Some(measured) = measured else {
                    continue;
                };
                let pairs = fields
                    .sloping_level_frequency(
                        &state,
                        &ops,
                        &geom,
                        &bathymetry,
                        own_bed.as_ref(),
                        &sigma,
                        G / RHO0,
                        0.1,
                        SUBCELL_DEPTH,
                        metric,
                        k,
                        &mut scratch,
                    )
                    .expect("no thin column");
                let bound = fields.sloping_level_rate(
                    &state,
                    &mesh,
                    &ops,
                    &geom,
                    &bathymetry,
                    own_bed.as_ref(),
                    &sigma,
                    G / RHO0,
                    0.1,
                    SUBCELL_DEPTH,
                    metric,
                    k,
                    &mut scratch,
                );
                let frequency = largest(&b[k * per_element * columns..][..per_element * columns]);
                println!(
                    "distortion {distort}, {metric:?}, {} reference, two beds {two_beds}, element \
                     {k}: the routes' frequency {frequency:.4e} 1/s, measured {measured:.4e} \
                     ({:.4}); the direct pairs' {pairs:.4e} ({:.2} of it), their bound \
                     {bound:.4e} ({:.2} of it)",
                    if sharp { "thermocline" } else { "smooth" },
                    measured / frequency,
                    frequency / pairs,
                    frequency / bound
                );
                assert!(
                    (measured - frequency).abs() <= 1e-2 * frequency.max(1e-6),
                    "element {k}: measured {measured:.6e}, the kernels' {frequency:.6e}"
                );
                // The step measures an element only where the direct pairs'
                // bound comes within 1.5 of the step the other bounds allow
                // (`sloping_level_step_unmeasured`): the routes' frequency
                // must stay under 1.5 times that bound for the others
                assert!(
                    frequency <= 1.3 * bound,
                    "element {k}: the routes' frequency {frequency:.4e} against the direct \
                     pairs' bound {bound:.4e}"
                );
                if pairs > 5e-3 {
                    steep += 1;
                    lower += usize::from(frequency < pairs);
                }
            }
            if sharp {
                assert!(
                    steep >= 2,
                    "the cliff's elements carry the pairs' frequency"
                );
                assert_eq!(lower, steep, "the routes' frequency is the lower there");
            }
        }
    }

    /// The largest force (m/s²) at rest over a ridge (20 m of water over
    /// its crest, 120 m beside it, 2 km from crest to crest, `nx` P2
    /// elements across, on the levels of `sigma`) of water that is not its
    /// reference: the thermocline and a smooth excess, `2 e^{z/40}` °C,
    /// about the thermocline as reference, in `form`.
    fn ridge_force_at_rest(nx: usize, sigma: &SigmaGrid, form: PressureGradientForm) -> f64 {
        use std::f64::consts::PI;
        let (lx, ly) = (2000.0, 500.0);
        let mesh = Mesh2D::uniform_rectangle(0.0, lx, 0.0, ly, nx, 1);
        let ops = DGOperators2D::new(2);
        let geom = GeometricFactors2D::compute(&mesh, &ops);
        let bathymetry = Bathymetry2D::from_function(&mesh, &ops, &geom, |x, _| {
            -70.0 + 50.0 * (2.0 * PI * x / lx).cos()
        });
        let (nn, nl) = (ops.n_nodes, sigma.n_levels());
        let n = mesh.n_elements * nn * nl;
        let all = Blocks::All(mesh.n_elements);
        let profile = thermocline();
        let mut state = Solution3D::new(mesh.n_elements, nn, nl);
        for idx in 0..mesh.n_elements * nn {
            let depth = -bathymetry.data[idx];
            for (l, &s) in sigma.sigma_rho().iter().enumerate() {
                let z = s * depth;
                let t = profile.temperature(z) + 2.0 * (z / 40.0).exp();
                state.temp[idx * nl + l] = t;
                state.salt[idx * nl + l] = 34.0;
                state.rho[idx * nl + l] = thermocline_density(t, 34.0);
            }
        }
        let mut fields = ReferenceFields::default();
        fields.fill(
            &profile,
            thermocline_density,
            thermocline_partials,
            &state,
            &bathymetry,
            sigma,
            all,
        );
        fields.set_displacements(&state, &geom, &bathymetry, sigma, 0.1, all);
        let (mut fx, mut fy) = (vec![0.0; n], vec![0.0; n]);
        compute_pressure_gradient(
            &state,
            &mesh,
            &bathymetry,
            None,
            sigma,
            &ops,
            &geom,
            G,
            RHO0,
            RHO0,
            0.1,
            0.1,
            form,
            MetricForm::Conservative,
            Some(&fields),
            None,
            &mut fx,
            &mut fy,
            all,
        );
        fx.iter()
            .zip(&fy)
            .map(|(x, y)| x.hypot(*y))
            .fold(0.0, f64::max)
    }

    /// The routes converge with the levels (TODO P1.3). Water at rest that
    /// is not its reference has no force. The scheme makes one from two
    /// trapezoid rules on the anomaly `ρ′(z)`, each erring by `Δz³ ρ′_zz / 12`
    /// over an interval `Δz` of height:
    ///
    /// - *in the columns*, between the layers' centres ([`column_pressure`]):
    ///   the pressure at a height errs by `h_z² [ρ′_z] / 12` (`h_z` the
    ///   layer thickness, `[ρ′_z]` the change of the anomaly's gradient from
    ///   that height to the surface), and two columns of different depth
    ///   differ in it: over a bed of slope `s` a force error of
    ///   `g s h_z Δσ [ρ′_z] / (6 ρ₀)`, second order in the layer thickness
    ///   and the same for every element size. Both forms have it.
    /// - *along the edges*. The direct pair's `Δz` is the bed's rise between
    ///   its two nodes at that level, `s Δx`: a force error of
    ///   `g s³ Δx² ρ′_zz / (12 ρ₀)`, second order in the element and no
    ///   smaller with more levels. A route's hops are a layer apart at most
    ///   and land at the other end's height on average: where the rise is
    ///   under a layer, the two hops weigh `Δz/h_z` and its complement and
    ///   the error is `g s h_z² ρ′_zz / (12 ρ₀)` at most, and over more
    ///   than a layer it is smaller by the layers the rise spans. Second
    ///   order in the layer thickness, whatever the elements.
    ///
    /// So the routes' force error falls four times with every doubling of
    /// the levels at any element size, where the direct pairs' stays at
    /// their edges' error until the elements resolve the bed's rise within
    /// a layer; there the two forms meet at the columns' own error.
    ///
    /// Measured (a ridge of slope 0.16 between 20 and 120 m of water, the
    /// thermocline as reference and an excess of `2 e^{z/40}` °C in the
    /// water; the largest force, m/s²): on 4 elements with 8 / 16 / 32 / 64
    /// levels the routes 9.41e-6 / 2.24e-6 / 6.22e-7 / 1.57e-7 (4.2, 3.6
    /// and 4.0 times per doubling), the direct pairs 1.35e-5 / 1.41e-5 /
    /// 1.44e-5 / 1.46e-5. With 16 levels on 2 / 4 / 8 / 16 elements the
    /// routes 1.08e-6 / 2.24e-6 / 6.41e-6 / 6.58e-6 and the direct pairs
    /// 2.81e-5 / 1.41e-5 / 6.40e-6 / 6.58e-6: the columns' error, which
    /// more levels take down in both.
    #[test]
    fn the_routes_force_at_rest_converges_with_the_levels() {
        let forms = [
            PressureGradientForm::EqualHeights,
            PressureGradientForm::SigmaPairs,
        ];
        let show = |x: [f64; 4]| x.map(|x| format!("{x:.3e}")).join(" ");
        let force = |nx: usize, levels: usize, form| {
            ridge_force_at_rest(nx, &SigmaGrid::new(levels, UniformStretching), form)
        };
        let [routes, pairs] =
            forms.map(|form| [8, 16, 32, 64].map(|levels| force(4, levels, form)));
        println!("4 elements, 8 to 64 levels: the routes {}", show(routes));
        println!(
            "4 elements, 8 to 64 levels: the direct pairs {}",
            show(pairs)
        );
        for pair in routes.windows(2) {
            assert!(
                pair[1] < pair[0] / 3.2,
                "the routes' force is not second order in the levels: {}",
                show(routes)
            );
        }
        // The regime: the direct pairs' edges set their error here, and
        // more levels do not take it down
        assert!(
            pairs[3] > 0.85 * pairs[0],
            "the direct pairs converge with the levels on this ridge: {}",
            show(pairs)
        );
        assert!(routes[3] < 0.02 * pairs[3]);

        let [routes, pairs] = forms.map(|form| [2, 4, 8, 16].map(|nx| force(nx, 16, form)));
        println!("16 levels, 2 to 16 elements: the routes {}", show(routes));
        println!(
            "16 levels, 2 to 16 elements: the direct pairs {}",
            show(pairs)
        );
        // The routes are never the worse (to the per cent of their climbs'
        // own edges), and finer elements do not take them past the
        // columns' error
        for (routes, pairs) in routes.iter().zip(&pairs) {
            assert!(
                routes <= &(1.02 * pairs),
                "routes {routes:.3e}, pairs {pairs:.3e}"
            );
        }
        assert!(
            routes[0] < 0.1 * pairs[0],
            "coarse elements: {}",
            show(routes)
        );
        assert!(
            routes[3] < 1.1 * routes[2],
            "the routes' force grows with finer elements: {}",
            show(routes)
        );
        // ... which is second order in the levels there too
        let finer = forms.map(|form| force(16, 32, form));
        println!(
            "16 elements, 32 levels: the routes {:.3e}, the direct pairs {:.3e}",
            finer[0], finer[1]
        );
        assert!(finer[0] < routes[3] / 3.2 && finer[1] < pairs[3] / 3.2);
    }

    /// Levels refined at the bed ([`ROMSVstretching4`], `[three_d.stretching]`)
    /// do not cost the pressure gradient over a steep bed (TODO P4.3). Thin
    /// layers there raise ROMS's r-factor r_x1, and with it the error of a
    /// Jacobian between neighbouring levels. The pairs' error is not of that
    /// kind (`the_routes_force_at_rest_converges_with_the_levels`): the
    /// columns' part falls with the layers' thickness, and the direct
    /// pairs' along the edges goes by the bed's rise at the level, largest
    /// at `σ = −1`, which the default grid's lowest centre (−0.89) is
    /// further from.
    ///
    /// Measured (the same ridge, 20 levels, on 2 / 4 / 8 / 16 elements; the
    /// largest force, m/s²): the routes 6.6e-7 / 1.23e-6 / 1.32e-6 / 1.76e-6
    /// against the default grid's 8.7e-7 / 1.96e-6 / 1.80e-6 / 2.05e-6, the
    /// direct pairs 2.91e-5 / 1.42e-5 / 4.82e-6 / 1.97e-6 against 2.47e-5 /
    /// 1.27e-5 / 3.84e-6 / 2.43e-6 (20 uniform levels: 2.88e-5 / 1.42e-5 /
    /// 4.83e-6 / 3.46e-6).
    #[test]
    fn levels_refined_at_the_bed_hold_the_force_at_rest() {
        let refined = SigmaGrid::new(20, ROMSVstretching4::default());
        let default = SigmaGrid::new(20, SongHaidvogelStretching::new(5.0, 0.4, 10.0));
        for (form, most) in [
            (PressureGradientForm::EqualHeights, 1.0),
            (PressureGradientForm::SigmaPairs, 1.3),
        ] {
            for nx in [2, 4, 8, 16] {
                let [refined, default] =
                    [&refined, &default].map(|sigma| ridge_force_at_rest(nx, sigma, form));
                println!("{form:?}, {nx} elements: {refined:.3e}, the default {default:.3e}");
                assert!(
                    refined < most * default,
                    "{form:?}, {nx} elements: {refined:.3e} against {default:.3e}"
                );
            }
        }
    }

    /// The tangent's share ([`tangent_share`]) is flat where the tracer is
    /// mixed along the edge and where it is stratified like the reference:
    /// the edge's terms ([`reference_edge`]) change with the tracer's jump
    /// at a rate of a millionth of the linear share's there, on both sides,
    /// at a straddle whose two ends' tangents are 12 and 0.05 times the
    /// chord. So about such a state a perturbation of the tracer is advected
    /// by the conservative scheme alone. In between the slope is 1.5 times
    /// the linear share's at most (at half the reference's jump). The
    /// linear share `θ = r` (the scheme until 2026-11-29) has the slope of
    /// one there, which is what the gate would catch.
    #[test]
    fn the_tangents_share_is_flat_at_a_mixed_tracer_and_at_the_reference() {
        let (half, dz) = (0.7, -60.0);
        for chord in [1.3, -2.1] {
            // Gradients that make the tangents 12 and 0.05 times the chord
            let gradient = [12.0 * chord / dz, 0.05 * chord / dz];
            let reference = [5.0, 5.0 + chord];
            let terms = |jump: f64| {
                reference_edge(
                    half,
                    dz,
                    reference,
                    gradient,
                    [3.0, 3.0 + jump],
                    f64::INFINITY,
                )
            };
            // The linear share's slope: the terms at r = 1 over the chord
            let linear = terms(chord).map(|t| t / chord);
            let slope = |at: f64, step: f64| {
                let (lo, hi) = (terms(at), terms(at + step));
                [0, 1].map(|end| (hi[end] - lo[end]) / step / linear[end])
            };
            let step = 1e-7 * chord.abs();
            for (what, at, step) in [
                ("a mixed tracer, above", 0.0, step),
                ("a mixed tracer, below", 0.0, -step),
                ("the reference, below", chord, -step),
                ("the reference, above", chord, step),
                ("an offset reference", chord, 0.5 * step),
            ] {
                let step = step * chord.signum();
                for (end, s) in slope(at, step).into_iter().enumerate() {
                    assert!(
                        s.abs() < 1e-6,
                        "chord {chord}, {what}: end {end}'s terms change at {s:.2e} of the \
                         linear share's"
                    );
                }
            }
            let middle = slope(0.5 * chord, step * chord.signum());
            for s in middle {
                assert!(
                    (s - 1.5).abs() < 1e-5,
                    "chord {chord}: at half the jump the slope is {s} of the linear share's"
                );
            }
        }
        // No reference jump: no share, whatever the tracer does
        assert_eq!(tangent_share(0.3, 0.0, f64::INFINITY), 0.0);
        assert_eq!(tangent_share(0.0, 0.0, 1e6), 0.0);
        // A reference jump under the floor: none; at twice it: all; between,
        // continuously
        let floor = 1e-6;
        assert_eq!(tangent_share(0.9e-6, 0.9e-6, 1.0 / floor), 0.0);
        assert_eq!(tangent_share(2.0e-6, 2.0e-6, 1.0 / floor), 1.0);
        let mut last = 0.0;
        for i in 0..=100 {
            let chord = floor * (1.0 + i as f64 / 100.0);
            let share = tangent_share(chord, chord, 1.0 / floor);
            assert!(share >= last && share - last < 0.016, "{chord:e}: {share}");
            last = share;
        }
    }

    /// Constancy, a linear reference, and every element's inventory: a
    /// uniform tracer gets nothing from [`add_reference_advection`] whatever
    /// the reference and the flow (it holds no share of the reference's
    /// stratification); a tracer in a reference linear in `z` gets nothing
    /// either (the reference's chords are its tangents), to round-off; and
    /// what a tracer in a curved reference gets adds up to nothing in every
    /// element.
    ///
    /// On 6 levels, and on 1 and 2, where the levels see no residual in the
    /// stratification and the element's error is taken back as a uniform
    /// displacement; and for a reference that is nearly quadratic in `z`
    /// (an exponential with a scale of 20 km), which is under the floor of
    /// the residual.
    #[test]
    fn the_reference_advection_keeps_constancy_a_linear_reference_and_the_elements_inventories() {
        for levels in [1, 2, 6] {
            constancy_and_inventories_on(levels);
        }
    }

    /// The body of the gate above on `levels` levels.
    fn constancy_and_inventories_on(levels: usize) {
        // (the flow with its depth mean: one level has no other)
        let (mesh, ops, geom, bathymetry, sigma, state) = cliff_basin_with(0.12, 1.0, true, levels);
        let (nn, nl) = (ops.n_nodes, sigma.n_levels());
        let n = mesh.n_elements * nn * nl;
        let transport = own_transports(
            &state,
            &mesh,
            &ops,
            &geom,
            &sigma,
            &bathymetry,
            MetricForm::Averaged,
        );
        let all = Blocks::All(mesh.n_elements);
        let (density, partials) = (thermocline_density, thermocline_partials);
        let apply = |profile: &TracerReferenceProfile, tracers: [&[f64]; 2]| {
            let mut fields = ReferenceFields::default();
            fields.fill(profile, density, partials, &state, &bathymetry, &sigma, all);
            let (mut t, mut s) = (vec![0.0; n], vec![0.0; n]);
            add_reference_advection(
                [&mut t, &mut s],
                tracers,
                &fields,
                &state,
                &transport,
                &ops,
                &geom,
                &sigma,
                &bathymetry,
                0.1,
                all,
            );
            (fields, t, s)
        };
        let largest = |x: &[f64]| x.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        // A thermocline (and a linear salinity) as the reference, uniform
        // tracers
        let curved = TracerReferenceProfile::from_smooth_fn(-130.0, 5.0, 2701, |z| {
            (
                10.0 + 4.0 * ((z + 15.0) / 4.0).tanh() + 0.01 * z,
                34.0 - 0.01 * z,
            )
        });
        let (uniform_t, uniform_s) = (vec![11.5; n], vec![33.0; n]);
        let (fields, t, s) = apply(&curved, [&uniform_t, &uniform_s]);
        assert_eq!(largest(&t), 0.0, "uniform T");
        assert_eq!(largest(&s), 0.0, "uniform S");
        // The tracers in the curved reference: a term of the advection's
        // size, which adds up to nothing in every element
        let (_, t, _) = apply(&curved, [&fields.tracers[0], &fields.tracers[1]]);
        assert!(largest(&t) > 1e-3, "test regime: {:.2e}", largest(&t));
        let kept = |t: &[f64], name: &str| {
            for (k, element) in t.chunks_exact(nn * nl).enumerate() {
                let (mut sum, mut scale) = (0.0, 0.0);
                for (i, column) in element.chunks_exact(nl).enumerate() {
                    let mass = geom.node_mass(k, i);
                    sum += mass * column.iter().sum::<f64>();
                    scale += mass * column.iter().map(|c| c.abs()).sum::<f64>();
                }
                assert!(
                    sum.abs() <= 1e-13 * scale,
                    "{levels} levels, {name}: element {k} gains {sum:.3e} (scale {scale:.2e})"
                );
            }
        };
        kept(&t, "the thermocline");
        // … and in a reference with next to no residual
        let gentle = TracerReferenceProfile::from_smooth_fn(-130.0, 5.0, 2701, |z| {
            (10.0 + 6.0 * (z / 2e4).exp(), 34.0)
        });
        let (fields, _, _) = apply(&gentle, [&uniform_t, &uniform_s]);
        let (_, t, _) = apply(&gentle, [&fields.tracers[0], &fields.tracers[1]]);
        kept(&t, "a nearly quadratic reference");
        // The tracers in a linear reference: nothing
        let linear = TracerReferenceProfile::new(
            vec![-130.0, 5.0],
            vec![4.0, 4.0 + 0.03 * 135.0],
            vec![36.0, 36.0 - 0.01 * 135.0],
        );
        let (fields, _, _) = apply(&linear, [&uniform_t, &uniform_s]);
        let (_, t, s) = apply(&linear, [&fields.tracers[0], &fields.tracers[1]]);
        // Against Ω and the pairs' fluxes of ≈ 1 m/s times a degree
        assert!(largest(&t) < 1e-12, "linear T: {:.3e}", largest(&t));
        assert!(largest(&s) < 1e-12, "linear S: {:.3e}", largest(&s));
    }

    /// A density that varies only horizontally, over a flat bed: the force
    /// is `−(g/ρ₀)(η − z) ∂ρ/∂x`, reproduced exactly for a polynomial `ρ(x)`
    /// of the element's degree.
    #[test]
    fn horizontal_density_gradient_over_a_flat_bed_is_exact() {
        let (a, depth) = (2e-4, 50.0);
        let case = Column3D::new(
            4000.0,
            4,
            2,
            SigmaGrid::new(10, UniformStretching),
            |_, _| -depth,
            |_| 0.0,
            |x, _| RHO0 + a * x,
        );
        for form in FORMS {
            let (fx, fy) = case.pgf(RHO0, form);
            let nl = case.sigma.n_levels();
            for (idx, (&x_force, &y_force)) in fx.iter().zip(&fy).enumerate() {
                let z = case.sigma.sigma_rho()[idx % nl] * depth;
                let expected = -G / RHO0 * (0.0 - z) * a;
                assert!(
                    (x_force - expected).abs() < 1e-9 * expected.abs().max(1e-6),
                    "{form:?}: {x_force:.6e} vs {expected:.6e}"
                );
                assert!(y_force.abs() < 1e-15, "{form:?}: {y_force:.3e}");
            }
        }
    }

    /// Constant density over a sloping bed with a flat surface: no force, for
    /// the full PGF too (the old σ form needed exact `∇B` for this).
    #[test]
    fn constant_density_over_a_sloping_bed_has_no_force() {
        let case = Column3D::new(
            1000.0,
            2,
            1,
            SigmaGrid::new(5, UniformStretching),
            |x, _| -100.0 - 0.1 * x,
            |_| 0.0,
            |_, _| 1000.0,
        );
        for rho_ref in [0.0, 1000.0] {
            for form in FORMS {
                let force = case.max_force(rho_ref, form);
                assert!(
                    force < 1e-12,
                    "rho_ref {rho_ref}, {form:?}: |F| = {force:.3e}"
                );
            }
        }
    }

    /// Regression (TODO P0.6): with constant density ρ = ρ₀ and a tilted free
    /// surface over a flat bottom, the FULL PGF must be the barotropic term
    /// −g∇η, while the BAROCLINIC-ONLY PGF (rho_ref = ρ₀) must vanish. If the
    /// baroclinic path still carried −g∇η, the mode-split G-term would double
    /// the surface pressure gradient already supplied by the 2D ½gh² flux.
    #[test]
    fn baroclinic_only_pgf_excludes_surface_slope() {
        let slope = 1.0e-4;
        let case = Column3D::new(
            1000.0,
            4,
            1,
            SigmaGrid::new(4, UniformStretching),
            |_, _| -100.0,
            |x| slope * x,
            |_, _| RHO0,
        );
        for form in FORMS {
            let (full_x, full_y) = case.pgf(0.0, form);
            let expected = -G * slope;
            let x_err = full_x
                .iter()
                .map(|v| (v - expected).abs())
                .fold(0.0, f64::max);
            let y_err = full_y.iter().map(|v| v.abs()).fold(0.0, f64::max);
            assert!(
                x_err < 1e-9,
                "full PGF x error {x_err:.3e} (−g∇η = {expected:.3e})"
            );
            assert!(y_err < 1e-9, "full PGF y {y_err:.3e}");
            let baroclinic = case.max_force(RHO0, form);
            assert!(
                baroclinic < 1e-12,
                "{form:?}: baroclinic-only PGF {baroclinic:.3e}"
            );
        }
    }

    /// A density front on an element face: the element-local sums see two
    /// uniform elements and no force; the lifted pressure jump gives the
    /// front its force, and the force on the two sides balances (it only
    /// moves momentum across the face).
    #[test]
    fn density_front_on_a_face_exerts_a_force() {
        let depth = 20.0;
        let case = Column3D::new(
            2000.0,
            2,
            2,
            SigmaGrid::new(4, UniformStretching),
            |_, _| -depth,
            |_| 0.0,
            |_, _| RHO0,
        );
        let mut case = case;
        let nl = case.sigma.n_levels();
        let nn = case.ops.n_nodes;
        // Heavier water in the right element, up to the shared face
        case.state.rho[nn * nl..].fill(RHO0 + 1.0);
        for form in FORMS {
            let (fx, _) = case.pgf(RHO0, form);
            // Depth-integrated, area-weighted force on each element
            let force = |k: usize| -> f64 {
                let per_node: Vec<f64> = (0..nn)
                    .map(|i| (0..nl).map(|l| fx[(k * nn + i) * nl + l]).sum::<f64>())
                    .collect();
                case.geom.integrate_element(k, &per_node)
            };
            let (left, right) = (force(0), force(1));
            // Heavier water on the right pushes towards the left, on both sides
            assert!(
                left < 0.0 && right < 0.0,
                "left {left:.3e}, right {right:.3e}"
            );
            assert!(
                (left - right).abs() < 1e-12 * left.abs(),
                "{form:?}: the face force is shared: left {left:.6e}, right {right:.6e}"
            );
        }
    }

    /// The mass flux's head at the faces ([`MassFluxHead`]): four elements
    /// down a slope, each a little denser than the one before, of which the
    /// last two are shore elements (a column shallower than the subcells'
    /// depth). Every interior face carries the depth mean of its pressure
    /// differences, from each side with its sign, the face between the two
    /// shore elements too (the shore elements' own interfaces have theirs
    /// about a reference:
    /// `the_shore_elements_interfaces_carry_the_mass_fluxs_head`).
    #[test]
    fn the_head_is_taken_at_every_interior_face() {
        let (length, nx) = (4000.0, 4);
        let depth = |x: f64| 100.0 - 90.0 * x / length;
        let mut case = Column3D::new(
            length,
            nx,
            2,
            SigmaGrid::new(6, UniformStretching),
            |x, _| -depth(x),
            |_| 0.0,
            |_, _| RHO0,
        );
        let (nn, nl, nfn) = (
            case.ops.n_nodes,
            case.sigma.n_levels(),
            case.ops.n_face_nodes,
        );
        let step = 0.5;
        for k in 0..nx {
            case.state.rho[k * nn * nl..(k + 1) * nn * nl].fill(RHO0 + step * k as f64);
        }
        // Elements 2 and 3 reach under 40 m (55 → 32.5 → 10 m)
        let subcell_depth = 40.0;
        let head = MassFluxHead::new(&case.mesh, &case.ops);
        let n = case.state.rho.len();
        let (mut fx, mut fy) = (vec![0.0; n], vec![0.0; n]);
        compute_pressure_gradient(
            &case.state,
            &case.mesh,
            &case.bathymetry,
            None,
            &case.sigma,
            &case.ops,
            &case.geom,
            G,
            RHO0,
            RHO0,
            0.0,
            subcell_depth,
            PressureGradientForm::SigmaPairs,
            MetricForm::Conservative,
            None,
            Some(&head),
            &mut fx,
            &mut fy,
            Blocks::All(nx),
        );
        // The face of `k` towards `to`, and the depth of its water
        let face_to = |k: usize, to: usize| {
            (0..4)
                .find(|&f| {
                    case.mesh
                        .neighbor(ElementIndex::new(k), f)
                        .is_some_and(|nb| nb.element == to)
                })
                .expect("neighbours along the channel")
        };
        for (k, to) in [(0, 1), (1, 2), (2, 3)] {
            // The denser element's pressure is the higher by g Δρ (η − z):
            // its depth mean over ρ₀ is Δρ D / (2 ρ₀), in metres of water
            let expected = step * depth(1000.0 * to as f64) / (2.0 * RHO0);
            for (from, to, sign) in [(k, to, 1.0), (to, k, -1.0)] {
                let f = face_to(from, to);
                for fi in 0..nfn {
                    let value = head.face(from, f, fi);
                    assert!(
                        (value - sign * expected).abs() < 1e-12 * expected,
                        "face {from} → {to}, node {fi}: head {value:.6e}, not {:.6e}",
                        sign * expected
                    );
                }
            }
        }
    }

    /// Smooth baroclinic field over a gentle slope: `ρ' = a sin(kx) e^{z/H}`,
    /// `∂p/∂x|_z = g a k H cos(kx) (1 − e^{z/H})`, at P2 under joint
    /// refinement of the mesh and the levels. The nodal P2 derivative is
    /// second order; measured ratios 1.69, 1.80, 1.75 for the constant-depth
    /// form (1.74 over a flat bed, so not the one-sided pairs at the bottom
    /// of the slope), 1.73, 1.93, 1.98 for σ-pairs (errors 2.3e-5 → 4.7e-7).
    #[test]
    fn smooth_baroclinic_force_converges() {
        let (a, h_scale, length) = (0.5, 40.0, 8000.0);
        let wavenumber = 2.0 * std::f64::consts::PI / length;
        for form in FORMS {
            let errors: Vec<f64> = [(4, 10), (8, 20), (16, 40), (32, 80)]
                .iter()
                .map(|&(nx, levels)| {
                    let case = Column3D::new(
                        length,
                        nx,
                        2,
                        SigmaGrid::new(levels, UniformStretching),
                        |x, _| -100.0 - 0.005 * x,
                        |_| 0.0,
                        |x, z| RHO0 + a * (wavenumber * x).sin() * (z / h_scale).exp(),
                    );
                    let (fx, _) = case.pgf(RHO0, form);
                    let nl = levels;
                    let mut err = 0.0_f64;
                    for k in 0..case.mesh.n_elements {
                        let el = ElementIndex::new(k);
                        for i in 0..case.ops.n_nodes {
                            let [x, _] = case.mesh.reference_to_physical(
                                el,
                                case.ops.nodes_r[i],
                                case.ops.nodes_s[i],
                            );
                            let idx = k * case.ops.n_nodes + i;
                            let depth = -case.bathymetry.data[idx];
                            for (l, &s) in case.sigma.sigma_rho().iter().enumerate() {
                                let z = s * depth;
                                let exact = -G / RHO0
                                    * a
                                    * wavenumber
                                    * h_scale
                                    * (wavenumber * x).cos()
                                    * (1.0 - (z / h_scale).exp());
                                err = err.max((fx[idx * nl + l] - exact).abs());
                            }
                        }
                    }
                    err
                })
                .collect();
            println!("{form:?}: errors {errors:?}");
            for pair in errors.windows(2) {
                let order = (pair[0] / pair[1]).log2();
                assert!(
                    order > 1.6,
                    "{form:?}: order {order:.2} (errors {errors:?})"
                );
            }
        }
    }
}
