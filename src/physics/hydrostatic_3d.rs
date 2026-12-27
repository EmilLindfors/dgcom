//! Hydrostatic 3D Physics Module.
//!
//! Handles the full 3D primitive equations with hydrostatic approximation.
//! Contains the 2D barotropic physics module as a sub-component.
//!
//! # Barotropic coupling
//!
//! Under mode splitting ([`crate::time::ModeSplitIntegrator`]) the 2D module
//! owns the depth-mean flow: the barotropic pressure gradient (with the DG face
//! coupling of `η`), advection of `ū`, Coriolis on `ū`, and any bottom friction
//! on `ū`. Configure it with the same Coriolis parameter as the 3D model
//! (`with_source(CoriolisSource2D::…)`), and without wind or friction sources
//! that duplicate [`Forcing`], [`Hydrostatic3D::with_surface_stress`] or
//! [`Hydrostatic3D::with_bottom_drag`]: the wind belongs to the 3D columns
//! (for a weather model's fields, [`crate::source::GriddedAtmosphere2D::split_for_3d`]
//! keeps the pressure gradient, a depth-uniform force, in the 2D module and
//! hands the wind stress to the columns). The slow forcing it receives
//! ([`ModeSplitPhysics::slow_forcing_into`]) is
//!
//! ```text
//!     G = D·⟨R_PGF+Cor(u)⟩ + Σ_l A_l(u) − A(ū) − D·R_Cor(ū) + (τ_s − τ_b)/ρ₀
//!         − r·(u_b − ū) − D Σ_l Δσ_l λ_l (u_l − ū)
//! ```
//!
//! `⟨R_PGF+Cor(u)⟩` is the depth mean of the 3D momentum tendency that does
//! not move with the layer fluxes (baroclinic PGF, Coriolis, and the
//! horizontal viscosity of the shear, [`Hydrostatic3D::with_horizontal_viscosity`],
//! whose column integral is zero for a constant ν: the depth mean's viscosity
//! is the 2D module's; with [`Hydrostatic3D::with_smagorinsky_viscosity`] it
//! is the stress of the shear on the mean flow). `A_l(u)` is the momentum
//! advection of layer `l` in inventory form, `−∇·(Q_l u_l) − δ(Ω u)_l`
//! ([`crate::solver::rhs::apply_momentum_transport_3d`]), with the state's own
//! layer transports `Q_l = H_z u_l` (the barotropic transport of the step
//! does not exist yet when `G` is built). `A(ū)` is the same operator on one
//! layer carrying `ū` with the transport `Dū`: with `R_Cor(ū)`, the advection
//! and Coriolis of the mean flow, which the 2D module already has. What
//! remains is the depth-mean baroclinic PGF and the momentum dispersion of
//! the vertical shear, `−∇·(Σ_l Q_l u_l − Dūū)`. Without shear
//! `Q_l = Δσ_l Dū`, so `Σ_l A_l(u) = A(ū)` exactly, Coriolis cancels (it is
//! pointwise and linear), and `G` reduces to the stresses. The vertical
//! fluxes sum to zero over the column.

//! The last two terms are the vertical-shear parts of the quadratic bottom
//! drag ([`Hydrostatic3D::with_bottom_drag`], rate `r = C_d|u_b|`) and of
//! the net cages ([`Hydrostatic3D::with_cage_drag`], rate `λ_l` per layer);
//! the splitter applies their depth-mean parts `−r·ū` and `−Λ̄ū` implicitly
//! in the barotropic pass (see [`crate::physics::bottom_drag`] and
//! [`crate::physics::cage_drag`]). `τ_s` is the stress of [`Forcing`]
//! plus the column's of [`Hydrostatic3D::with_surface_stress`], if any (see
//! [`crate::physics::surface_stress`] for when it is evaluated), `τ_b` the
//! prescribed stress of [`Forcing`], if any. Heat and fresh water enter
//! the columns' vertical diffusion only: the uniform heat flux of
//! [`Forcing`] and the per-column fluxes of
//! [`Hydrostatic3D::with_surface_fluxes`] (see
//! [`crate::physics::surface_fluxes`]). Thin columns
//! ([`Hydrostatic3D::with_min_column_depth`]) get no `G`: their depth mean
//! is the 2D module's alone.
//!
//! The 2D module may lie on another bed than the layers: the one it is given
//! (`SWEPhysics2DBuilder::with_bathymetry`) is its own, and
//! [`Hydrostatic3D::new`]'s is the layers'. With `D` the depth over the first
//! and `D′` over the second, everything in `G` but `τ_s` and `τ_b` is then
//! `D/D′` times the above, with the drags' rates `r` and `λ_l` the layers' own
//! share ([`crate::time::mode_split`], "Two beds").
//!
//! The 3D PGF is baroclinic-only (`ρ − ρ₀`), so the barotropic pressure
//! gradient comes from the 2D module. (Since P4.3 the 3D PGF lifts pressure
//! jumps at element faces and could carry `−g∇η` too; the division of labour
//! is kept, see TODO P4.1.)

use std::sync::{Arc, Mutex, Once};

use crate::boundary::{Nesting3D, SWEBoundaryCondition2D};
use crate::io::domain_fingerprint_3d;
use crate::mesh::Mesh2D;
use crate::mesh::data::Bathymetry2D;
use crate::operators::{DGOperators2D, GeometricFactors2D};
use crate::physics::SWEPhysics2D;
use crate::physics::air_sea::JerlovWater;
use crate::physics::bottom_drag::BottomDrag3D;
use crate::physics::cage_drag::{cage_rates, for_each_caged_node};
use crate::physics::eos::EquationOfState;
use crate::physics::implicit_advection::{
    ImplicitVerticalAdvection, apply_implicit_vertical_fluxes, split_vertical_velocity,
};
use crate::physics::surface_fluxes::{SeaSurface, SurfaceFluxFields, SurfaceFluxes3D};
use crate::physics::surface_stress::SurfaceStress3D;
use crate::physics::traits::PhysicsModule; // For SWEPhysics2D
use crate::physics::vertical_diffusion::{
    SurfaceFields, SurfaceTracerFluxes, apply_vertical_diffusion,
};
use crate::physics::vertical_mixing::{Forcing, VerticalMixing};
use crate::solver::SWESolution2D;
use crate::solver::core::blocks::{
    Blocks, Neighbourhood, Pooled, for_each_block, reduce_blocks, update_with,
};
use crate::solver::rhs::subcells::on_subcells;
use crate::solver::rhs::{
    AdvectedTracer, BalancedReference, BarotropicFlux, Boundaries3D, Exterior3D,
    ExtrapolationTracerBC3D, HorizontalViscosity3D, LayerTransport, LayerUpwinding, MetricForm,
    MomentumAdvectionForm, PressureGradientForm, ReferenceFields, Rhs3DConfig, ShorePairing,
    TracerBoundaryCondition3D, VerticalAdvection, ViscosityScratch3D, apply_coriolis_3d,
    apply_horizontal_viscosity_3d, apply_momentum_transport_3d, apply_w_point_transport_3d,
    compute_momentum_rhs_3d, compute_transport_rhs_3d, element_dt_viscous_swe_2d,
    hold_lone_extrema, largest_horizontal_viscosity_3d, layer_upwinding, relieve_mean_flow_damping,
    viscous_dt, viscous_metric, w_cell_thicknesses,
};
use crate::solver::state::SWE_VAR_H;
use crate::solver::state::Solution3D;
use crate::solver::{
    SubcellReconstruction, TracerLimiter3DConfig, TracerLimiter3DStats, TracerLimiterType3D,
    TracerReferenceProfile, apply_tracer_limiters_3d,
};
use crate::source::{CageDrag2D, CageNode, CoriolisSource2D, RiverSources};
use crate::time::multirate::RhsStencil;
use crate::time::{ModeSplitPhysics, SspScheme, StageElements, StageStash, StepDrag, TwoBeds};
use crate::types::ElementIndex;
use crate::vertical::{MeanProfile, SigmaGrid};

/// How the barotropic pass of a 3D model moves the water of a shore element
/// (one with a column shallower than [`Hydrostatic3D::subcell_depth`],
/// [`Hydrostatic3D::SUBCELL_DEPTH_RATIO`] thin depths), with the depth-mean
/// force of the stratification to match
/// ([`Hydrostatic3D::with_shore_scheme`]).
///
/// A stratification at rest in its reference
/// ([`Hydrostatic3D::with_reference_profile`]) holds there over a steep bed
/// if the pass's mass flux is the adjoint of its pressure force and the
/// stratification's force the adjoint of that flux
/// (`docs/stratified-rest-over-steep-beds.md`, "The shore elements'
/// barotropic exchange"). The first two have that, less the Riemann flux's
/// dissipation; the third holds by measurement alone.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ShoreScheme {
    /// [`Self::FirstOrder`] on the lines with a shallow node alone. The
    /// lines whose nodes all reach the subcell depth keep the flux
    /// differencing, beside a dry node too: one shallow corner of a P2
    /// element then costs two of its six lines their order, not all six. The
    /// pairs' water is passed on through the cuts between adjacent nodes,
    /// so the layers move as in any shore element, and the stratification's
    /// depth-mean force along such a line is the adjoint of those cut
    /// fluxes, each pair working against the sum of its cuts' mean pressure
    /// differences with the columns' own depths (`baroclinic`'s
    /// `subcell_interface_term`). The step's bound on the reference's waves
    /// counts every node of the line in a cut's flux
    /// ([`ReferenceFields::sloping_level_rate`]).
    ///
    /// The default since 2026-12-27. The tide's transport across a shoal
    /// with a 1.5 m crest came out 84 % short of the refined 2D answer with
    /// whole elements at first order and 10 % with this; over a day of the
    /// Frøya coast the current beside dry nodes is 0.5 to 0.76 of the 2D
    /// model's with it and 0.26 to 0.39 with [`Self::State`]
    /// (`notes/geometry-mesh.md`, "Subcells on shallow lines" and "The shore
    /// scheme over a whole day").
    #[default]
    ShallowLines,
    /// Every line of the element on subcells that are first order in the
    /// departure from rest: the node's free surface and velocity over a bed
    /// with the limited slope of the nodes' beds
    /// ([`SubcellReconstruction::Bed`]). The stratification's depth-mean
    /// force along a subcell interface takes each column's velocity with the
    /// depth the 2D kernel's hydrostatic reconstruction leaves at the
    /// interface ([`ShorePairing::InterfaceDepths`]), not with its own. The
    /// HLL mass flux damps the nodes' surface differences; between two wet
    /// nodes the velocity jump over the common water depth is damped at the
    /// current speed up to the gravity wave speed
    /// ([`crate::solver::rhs::hydrostatic_hll_with`]), beside a dry node at
    /// the latter.
    FirstOrder,
    /// Every line of the element on subcells with the limited slopes of the
    /// free surface and the velocity ([`SubcellReconstruction::State`],
    /// second order on smooth flow), the scheme until 2026-12-27. The mass
    /// flux is not the adjoint of the pressure force: the free surface that
    /// answers the stratification's depth-mean force does work on the flow.
    /// A shore element of the unsmoothed Frøya coastline grew at rest,
    /// e-folding 2.1 h, with HLL at the element faces; with
    /// [`crate::solver::rhs::hydrostatic_hllc`] there (2026-12-23) it holds.
    State,
}

/// Hydrostatic 3D Physics Module.
///
/// Bundles all configuration and static data for the 3D solver.
pub struct Hydrostatic3D<EOS, MIX, BC>
where
    EOS: EquationOfState,
    MIX: VerticalMixing,
    BC: SWEBoundaryCondition2D,
{
    pub mesh: Arc<Mesh2D>,
    pub ops: Arc<DGOperators2D>,
    pub geom: Arc<GeometricFactors2D>,
    pub sigma: Arc<SigmaGrid>,
    pub bathymetry: Arc<Bathymetry2D>,
    pub coriolis: Arc<CoriolisSource2D>,
    pub eos: EOS,
    pub mixing: MIX,
    pub swe_physics: SWEPhysics2D<BC>, // 2D sub-model
    /// Stresses and heat flux, the same on every column.
    pub forcing: Forcing,
    /// A surface stress field added to `forcing.surface_stress` column by
    /// column, if any (see [`Self::with_surface_stress`]).
    pub surface_stress: Option<Arc<dyn SurfaceStress3D>>,
    /// The surface roughness `z₀ₛ` (m) of every column (`[element][node]`),
    /// e.g. from the waves' height, for the closure (see
    /// [`Self::with_surface_roughness`]).
    pub surface_roughness: Option<Vec<f64>>,
    /// Heat and freshwater fluxes of every column, if any (see
    /// [`Self::with_surface_fluxes`]).
    pub surface_fluxes: Option<Arc<dyn SurfaceFluxes3D>>,
    /// The optical water type that absorbs the shortwave of
    /// `surface_fluxes` (see [`Self::with_shortwave_absorption`]).
    pub shortwave_absorption: JerlovWater,
    /// The bed's share in the thin columns' heat and freshwater fluxes, as
    /// a depth of water (m), if they take any (see
    /// [`Self::with_thin_column_fluxes`]).
    pub thin_column_bed: Option<f64>,
    pub g: f64,
    pub rho0: f64,
    /// Temperature of water flowing in through a physical boundary (walls
    /// carry none; see `TracerBoundaryCondition3D`).
    pub temp_bc: Arc<dyn TracerBoundaryCondition3D>,
    /// Salinity of water flowing in through a physical boundary (see `temp_bc`).
    pub salt_bc: Arc<dyn TracerBoundaryCondition3D>,
    /// Walls and open faces of the 3D kernels (see
    /// [`Self::with_wall_tags`]).
    pub boundaries: Boundaries3D,
    pub tracer_limiter: TracerLimiter3DConfig,
    /// Columns shallower than this (m) are thin (3D wetting and drying; see
    /// [`Self::with_min_column_depth`]).
    pub min_column_depth: f64,
    /// Reconstruction of the tracers at the σ-surfaces (see
    /// [`Self::with_vertical_advection`]).
    pub vertical_advection: VerticalAdvection,
    /// Form of the horizontal momentum advection within the elements (see
    /// [`Self::with_momentum_advection_form`]).
    pub momentum_advection_form: MomentumAdvectionForm,
    /// Reconstruction of the velocity at the σ-surfaces (see
    /// [`Self::with_momentum_vertical_advection`]).
    pub momentum_vertical_advection: VerticalAdvection,
    /// How the baroclinic pressure gradient differences the columns (see
    /// [`Self::with_pressure_gradient`]).
    pub pressure_gradient: PressureGradientForm,
    /// A column exchanges water with a thin column beside it at the thin
    /// column's heights (see [`Self::with_thin_interfaces_at_heights`]).
    pub thin_interfaces_at_heights: bool,
    /// A shore element's own interfaces take the routes too (see
    /// [`Self::with_shore_routes`]).
    pub shore_routes: bool,
    /// The routes' climbs join `Ω` in the tracers' vertical scheme (see
    /// [`Self::with_net_vertical_flux`]).
    pub net_vertical_flux: bool,
    /// A reference state whose pressure gradient is the constant-depth
    /// form's, if any (see [`Self::with_balanced_reference`]).
    pub balanced_reference: Option<Arc<BalancedReference>>,
    /// Advection of a prognostic closure's turbulence, with this vertical
    /// reconstruction; `None` keeps it in its column (see
    /// [`Self::with_turbulence_advection`]).
    pub turbulence_advection: Option<VerticalAdvection>,
    /// Quadratic drag of the bottom-layer velocity, if any (see
    /// [`Self::with_bottom_drag`]).
    pub bottom_drag: Option<BottomDrag3D>,
    /// Drag of fish-farm net cages on the layers they reach, if any (see
    /// [`Self::with_cage_drag`]).
    pub cage_drag: Option<CageDrag2D>,
    /// Horizontal eddy viscosity of the vertical shear (see
    /// [`Self::with_horizontal_viscosity`] and
    /// [`Self::with_smagorinsky_viscosity`]).
    pub horizontal_viscosity: HorizontalViscosity3D,
    /// A parent model's profiles at open boundaries and in a relaxation
    /// band, if nested (see [`Self::with_nesting`]).
    pub nesting: Option<Nesting3D>,
    /// Rivers, as volume sources with their own tracers (see
    /// [`Self::with_rivers`]).
    pub rivers: Option<Arc<RiverSources>>,
    /// The adaptive implicit part of the vertical advection, if any (see
    /// [`Self::with_implicit_vertical_advection`]).
    pub implicit_vertical_advection: Option<ImplicitVerticalAdvection>,
    /// Warns once about stratified open boundaries without nesting.
    open_boundary_check: Once,
    /// Layer transports (and their Ω) of the last 3D stage.
    transport_scratch: Mutex<LayerTransport>,
    /// The implicit part of `Ω` of the last 3D stage, and its statistics.
    implicit_split: Mutex<ImplicitSplit>,
    /// The bounds of the last [`Self::compute_dt`].
    last_time_step_limits: Mutex<Option<TimeStepLimits>>,
    /// With [`Self::net_vertical_flux`]: every element's largest rate of
    /// the water its tracers' vertical scheme carries, `Ω` and the routes'
    /// climbs together, at the last [`Self::update_vertical_velocity`]
    /// ([`LayerTransport::net_vertical_rates_into`]; empty without the
    /// switch, and before the first, when the step's bound takes them from
    /// its own state: [`Self::net_vertical_rates_at`]). The step's vertical
    /// bound takes it beside `Ω`'s own.
    net_vertical_rates: Mutex<Vec<f64>>,
    /// The w-cells' σ-thicknesses of the turbulence's advection
    /// ([`w_cell_thicknesses`], sized on first use).
    w_cell_d_sigma: Mutex<Vec<f64>>,
    /// Buffers of the slow forcing (allocated on the first step).
    slow_forcing_scratch: Mutex<Option<SlowForcingScratch>>,
    /// `state` with the velocity of thin columns zeroed, for the momentum
    /// advection (allocated on the first step with a thin column).
    masked_scratch: Mutex<Option<Solution3D>>,
    /// Buffers of the horizontal viscosity (allocated on first use).
    viscosity_scratch: Mutex<Option<ViscosityScratch3D>>,
    /// Whether the stages after a step's first take the horizontal
    /// viscosity's tendency of the step's start
    /// ([`Self::with_viscosity_once_per_step`]).
    viscosity_once_per_step: bool,
    /// That tendency, `[u, v]` (velocity tendencies, `[element][node][level]`).
    step_viscosity: Mutex<[Vec<f64>; 2]>,
    /// `[τ_x, τ_y]` of `surface_stress` on every column (allocated on first
    /// use).
    surface_stress_scratch: Mutex<[Vec<f64>; 2]>,
    /// `surface_fluxes`' surface temperature and salinity, and its
    /// non-solar, shortwave and freshwater fluxes on every column
    /// (allocated on first use).
    surface_flux_scratch: Mutex<[Vec<f64>; 5]>,
    /// The reference stratification, if any (see
    /// [`Self::with_reference_profile`]).
    reference_profile: Option<Arc<TracerReferenceProfile>>,
    /// Whether [`Self::ensure_reference_profile`] takes a stratified initial
    /// state's mean profile as the reference (the default; see
    /// [`Self::without_reference_profile`]).
    automatic_reference_profile: bool,
    /// The reference at the levels of the last stage's kernel (allocated on
    /// first use), and the elements the pressure gradient needs it on.
    reference_fields: Mutex<(ReferenceFields, Neighbourhood)>,
    /// The flux through a shore element's subcell interfaces that the
    /// anomaly's depth-mean force is the adjoint of (see
    /// [`Self::with_shore_scheme`]).
    pub shore_pairing: ShorePairing,
}

/// The implicit part of `Ω` of [`Hydrostatic3D`]'s last 3D stage (see
/// [`Hydrostatic3D::with_implicit_vertical_advection`]).
#[derive(Default)]
struct ImplicitSplit {
    /// `Ω_i` at the σ-surfaces, `[element][node][n_levels + 1]`.
    omega: Vec<f64>,
    /// The implicit part of the volume the tracers' vertical scheme
    /// carries, where that is not `Ω`'s (`tracers`: the routes' climbs are
    /// in it, [`Hydrostatic3D::with_net_vertical_flux`]); as `omega`.
    omega_tracers: Vec<f64>,
    tracers: bool,
    /// Columns of the last stage with an implicit part (of `Ω` or of the
    /// tracers' volume: the larger count).
    columns: usize,
    /// σ-thicknesses of the w-cells.
    d_sigma_w: Vec<f64>,
    /// Statistics since the last [`Hydrostatic3D::take_implicit_advection_stats`].
    stats: ImplicitAdvectionStats,
}

/// How much of the vertical advection was implicit (see
/// [`Hydrostatic3D::take_implicit_advection_stats`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ImplicitAdvectionStats {
    /// Most columns with an implicit part in one 3D stage.
    pub columns: usize,
    /// Largest outflow Courant number `Δt Σ Ω_out / H_z` of a layer.
    pub largest_courant: f64,
}

/// One bound of [`Hydrostatic3D`]'s time step and the element that sets
/// it (see [`Hydrostatic3D::time_step_limits`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TimeStepLimit {
    /// The longest step the bound allows (s; infinite if nothing bounds it).
    pub dt: f64,
    /// The element with that step.
    pub element: usize,
}

impl TimeStepLimit {
    /// No bound.
    pub const NONE: Self = Self {
        dt: f64::INFINITY,
        element: usize::MAX,
    };

    /// The shorter of the two (the lower element on a tie: exact, so a
    /// reduction does not depend on its grouping).
    pub fn min(self, other: Self) -> Self {
        if (other.dt, other.element) < (self.dt, self.element) {
            other
        } else {
            self
        }
    }
}

/// The lowest and highest temperature and salinity of a 3D state, in the
/// columns at least the thin depth deep and in the thinner ones
/// ([`Hydrostatic3D::tracer_ranges`]): a run's progress line. A thin column
/// takes no surface flux and its transport is monotone, so its range lies
/// within the range the others have had; one that does not is a defect
/// (TODO P4.5: thin columns at 3.6–29.0 °C beside 5.3–15.3 °C in a 72 h
/// run).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TracerRanges {
    /// `[(T low, T high), (S low, S high)]` over the columns at least the
    /// thin depth deep; `None` without one.
    pub resolved: Option<[(f64, f64); 2]>,
    /// The same over the thin columns, dry nodes included.
    pub thin: Option<[(f64, f64); 2]>,
}

impl std::fmt::Display for TracerRanges {
    /// `T 8.19 to 11.07 °C (thin 9.92 to 11.03), S 32.99 to 33.94 (thin
    /// 33.00 to 33.36)`; `none` where there is no such column.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let pair = |ranges: Option<[(f64, f64); 2]>, j: usize| match ranges {
            Some(ranges) => format!("{:.2} to {:.2}", ranges[j].0, ranges[j].1),
            None => "none".to_string(),
        };
        write!(
            f,
            "T {} °C (thin {}), S {} (thin {})",
            pair(self.resolved, 0),
            pair(self.thin, 0),
            pair(self.resolved, 1),
            pair(self.thin, 1)
        )
    }
}

/// The bounds of [`Hydrostatic3D::compute_dt_ssp`]
/// ([`Hydrostatic3D::time_step_limits`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TimeStepLimits {
    /// Horizontal advection and internal waves.
    pub advection: TimeStepLimit,
    /// Vertical advection, `|Ω|Δt/H_z ≤ 1`: the forward-Euler bound, which
    /// the step takes times the scheme's SSP coefficient (not applied with
    /// [`Hydrostatic3D::with_implicit_vertical_advection`]). With the
    /// routes' climbs in the tracers' vertical scheme
    /// ([`Hydrostatic3D::with_net_vertical_flux`]) it is the bound of `Ω`
    /// and of `Ω` with the climbs, whichever is shorter.
    pub vertical: TimeStepLimit,
    /// Coriolis, `|f|Δt ≤ 1`.
    pub coriolis: TimeStepLimit,
    /// The reference stratification's internal waves along sloping
    /// σ-levels, `ω ≈ N |∇_σ z|`, as the scheme the limits were asked for
    /// takes them ([`Hydrostatic3D::SLOPING_LEVEL_MARGIN`] of its
    /// imaginary-axis limit over the element's frequency; none without a
    /// reference profile, [`Hydrostatic3D::with_reference_profile`]). The
    /// frequency is measured ([`ReferenceFields::sloping_level_frequency`])
    /// in the elements whose bound
    /// ([`ReferenceFields::sloping_level_rate`]) could set the step, so
    /// this is the step's bound where it binds and a lower estimate of it
    /// where it does not.
    pub sloping_levels: TimeStepLimit,
    /// Horizontal viscosity.
    pub viscosity: TimeStepLimit,
    /// The depth mean's exchange with the shear, which the slow forcing
    /// holds and the splitter extrapolates over the step
    /// ([`slow_forcing_limit`]). It bounds the step from one slow forcing to
    /// the next: on local time steps the coarse one
    /// ([`Hydrostatic3D::element_steps_into`]).
    pub slow_forcing: TimeStepLimit,
}

impl TimeStepLimits {
    /// The step the bounds but the sloping levels' allow: what an element's
    /// sloping levels are measured against
    /// ([`sloping_level_step_unmeasured`]). The vertical bound counts with
    /// explicit vertical advection (`explicit_vertical`), times `scheme`'s
    /// SSP coefficient.
    pub fn needed(&self, explicit_vertical: bool, scheme: SspScheme) -> f64 {
        let mut needed = self
            .advection
            .dt
            .min(self.coriolis.dt)
            .min(self.viscosity.dt)
            .min(self.slow_forcing.dt);
        if explicit_vertical {
            needed = needed.min(scheme.ssp_coefficient() * self.vertical.dt);
        }
        needed
    }

    /// The step of every bound ([`Hydrostatic3D::compute_dt_ssp`]); 1 s if
    /// none bounds it.
    pub fn step(&self, explicit_vertical: bool, scheme: SspScheme) -> f64 {
        let mut dt = self
            .advection
            .dt
            .min(self.coriolis.dt)
            .min(self.sloping_levels.dt)
            .min(self.viscosity.dt)
            .min(self.slow_forcing.dt);
        if explicit_vertical {
            dt = dt.min(scheme.ssp_coefficient() * self.vertical.dt);
        }
        if dt == f64::INFINITY { 1.0 } else { dt }
    }
}

/// `√(u' |u|) Δt / h` at most this between two slow forcings at polynomial
/// order `order` ([`ElementRates::shear`]; `1/h` as [`inverse_length`]).
///
/// The slow forcing `G` holds the momentum dispersion `Σ_l A_l(u) − A(ū)` of
/// the shear `u' = u − ū`, and the shear is what the layers' advection makes
/// of `ū`: an exchange at the rate of the grid scale's advection by `u'`,
/// which `G` carries from step to step (AB3, in place while the flow moves
/// on at `ū`), however short the layers' own steps are. No bound of theirs
/// sees it. `4/(N + 1)²` is `√(u' |u|) Δt` against the side of a square of
/// `2/(N + 1)²`: 0.5, 0.22 and 0.125 at P1 to P3. The amplification matrix
/// of the split step of a flow `v(x)` carried by layers `u_l`
/// (`scripts/split_step_stability.py`) holds to 0.70, 0.29 and 0.10 at the
/// least over 40 profiles of 2 to 4 layers with a mean of 0 to 2 times the
/// shear, and to 0.93, 0.36 and 0.19 in the median (`u'` the root mean square
/// of the shear over the column, `|u|` the largest layer's speed; neither
/// alone holds its critical value over the profiles; `notes/3d-numerics.md`,
/// "The mean flow on long outer steps"). Over a bed of its own the mean flow
/// takes `χ` times what the layers push it with ([`TwoBeds::exchange`]).
/// The same analysis has a layer at rest under a current hold to
/// `χ √(u' |u|) Δt/h` of 0.19 to 0.24 at `χ` from 1.3 to 8 (P2; layers
/// without a net flow need only `√χ`), and all profiles to 0.29 without the
/// factor at `χ = ¼`: the step is `max(1, χ)` times shorter.
pub fn slow_forcing_limit(order: usize) -> f64 {
    4.0 / (order as f64 + 1.0).powi(2)
}

/// The share of the scheme's reach along the imaginary axis that the step
/// takes of the reference's waves along sloping levels
/// ([`Hydrostatic3D::SLOPING_LEVEL_MARGIN`]).
const SLOPING_LEVEL_MARGIN: f64 = 0.85;

/// [`Hydrostatic3D::SUBCELL_DEPTH_RATIO`], for code that does not name a
/// model's type: the 2D kernel's subcell depth over the thin depth.
pub const SUBCELL_DEPTH_RATIO: f64 = 2.0;

/// How far from setting the step an element's bound on its sloping levels'
/// frequency has to be for the frequency not to be measured: the bound is
/// the pairs' (1.2 to 1.5 times their frequency) and does not count the
/// element's displacement, which has put the frequency up to 3 % above it
/// under a smooth reference.
const SLOPING_LEVEL_SLACK: f64 = 1.5;

/// The numbers per node and level that the sloping levels' bounds and
/// frequencies need of scratch (the routes': eight,
/// [`crate::solver::rhs::baroclinic::route_frequency_of`]).
const SLOPING_SCRATCH: usize = 8;

/// An element's sloping levels ([`Hydrostatic3D::sloping_frequencies`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlopingFrequencies {
    /// The bound on the direct pairs' frequency (1/s).
    pub bound: f64,
    /// The direct pairs' frequency, measured.
    pub pairs: Option<f64>,
    /// The routes' frequency, measured.
    pub routes: Option<f64>,
}

/// `ω Δt` at most this on an element's sloping levels in `scheme`:
/// [`Hydrostatic3D::SLOPING_LEVEL_MARGIN`] of its reach along the imaginary
/// axis ([`SspScheme::imaginary_axis_limit`]).
pub fn sloping_level_limit(scheme: SspScheme) -> f64 {
    SLOPING_LEVEL_MARGIN * scheme.imaginary_axis_limit()
}

/// The step an element's sloping levels allow without measuring their
/// frequency, from the bound `rate` on it
/// ([`ReferenceFields::sloping_level_rate`]): unbounded at a zero rate, the
/// bound's `1/rate` with a thin column (`any_thin`: the barotropic pass's
/// flow), the bound's `limit / rate` ([`sloping_level_limit`]) if that is
/// [`SLOPING_LEVEL_SLACK`] times the step `needed` of the other bounds
/// ([`TimeStepLimits::needed`]); `None` where the frequency has to be
/// measured (the step is then `limit / frequency`,
/// [`ReferenceFields::sloping_level_frequency`]).
pub fn sloping_level_step_unmeasured(
    rate: f64,
    any_thin: bool,
    limit: f64,
    needed: f64,
) -> Option<f64> {
    if rate == 0.0 {
        return Some(f64::INFINITY);
    }
    if any_thin {
        return Some(1.0 / rate);
    }
    if limit / rate >= SLOPING_LEVEL_SLACK * needed {
        return Some(limit / rate);
    }
    None
}

/// An element's own step from horizontal advection and internal waves
/// ([`Hydrostatic3D::element_advection_steps`]) and what sets it at its
/// binding node.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ElementStep {
    /// The step (s).
    pub dt: f64,
    /// The largest layer speed `|u|` of the binding column (m/s).
    pub speed: f64,
    /// Its first-mode internal-wave speed `c₁` (m/s).
    pub c1: f64,
    /// The node's length scale `h` (m).
    pub length: f64,
    /// The column's depth (m).
    pub depth: f64,
}

/// [`Hydrostatic3D::element_rates`]' result: the rates an element's columns
/// put on the 3D step (1/s), and what set the wave rate.
#[derive(Clone, Copy, Debug, Default)]
pub struct ElementRates {
    /// The largest `(|u| + c₁)/h` of its columns
    pub wave: f64,
    /// The largest `|w|/(Δσ D)` of its layers
    pub vertical: f64,
    /// The reference's internal waves along the σ-levels (1/s)
    pub sloping_levels: f64,
    /// The largest `max(1, χ) √(u' |u|)/h` of its columns, `u'` the root mean
    /// square of the shear `u − ū` over the column, `|u|` its largest speed
    /// and `χ` the depth mean's share of the exchange
    /// ([`ColumnState::exchange`]): what the slow forcing's step is held to
    /// ([`slow_forcing_limit`])
    pub shear: f64,
    /// The speed, the internal-wave speed, the length and the depth of the
    /// column that set `wave`
    pub speed: f64,
    pub c1: f64,
    pub length: f64,
    pub depth: f64,
}

/// One water column as [`element_column_rates`] reads it.
#[derive(Clone, Copy, Debug)]
pub struct ColumnState<'a> {
    /// Its depth (m)
    pub depth: f64,
    /// Its `u`, `v`, `w` and `ρ` at the layers
    pub u: &'a [f64],
    pub v: &'a [f64],
    pub w: &'a [f64],
    pub rho: &'a [f64],
    /// `1/h = (|∇r| + |∇s|)/2` at its node
    pub inverse_length: f64,
    /// The depth mean's share of what its layers push it with: 1, or over a
    /// bed of its own [`TwoBeds::exchange`]
    pub exchange: f64,
}

/// Floor (m/s) of the internal-wave speed of the 3D step's bound
/// ([`Hydrostatic3D::MIN_INTERNAL_WAVE_SPEED`]).
pub const MIN_INTERNAL_WAVE_SPEED: f64 = 0.1;

/// An upper bound on the first-mode internal-wave speed `c₁` of a column of
/// depth `depth` with the densities `rho` at its layers (bed first) of
/// thicknesses `d_sigma`, under gravity `g` and the reference density
/// `rho0`; unstable jumps count as none. Within 0.2–2.6 % of `c₁`, never
/// below it.
///
/// The hydrostatic modes solve `w″ + (N²/c²) w = 0` with `w = 0` at the bed
/// and the surface (rigid lid; the free surface's correction to the first
/// baroclinic mode is of the order of the density's relative jump). With
/// the density jump between two layers as a point mass at their interface,
/// `J_a = (g/ρ₀)(ρ_below − ρ_above)` at the height `ζ_a` above the bed, the
/// `c_n²` are the eigenvalues of `K_ab = √(J_a J_b) G(ζ_a, ζ_b)`, with
/// `G(a, b) = min(a, b) (D − max(a, b))/D` the Green's function of `−d²/dz²`.
/// So `c₁⁴ ≤ Σ_n c_n⁴ = Σ_ab J_a J_b G(ζ_a, ζ_b)²` (the Hilbert–Schmidt
/// norm), exact for a single interface (`c₁² = g′ ζ (D − ζ)/D`, the two
/// layers' speed) and 2 % above `c₁ = N D/π` for a constant `N`; the
/// double sum takes one pass with the prefix sums `Σ_{a<b} J_a ζ_a²`.
///
/// Until 2026-11-30 the bound took the WKB estimate `(1/π) ∫ N dz` instead,
/// exact for a constant `N` and half of `c₁` under the runs' summer
/// pycnocline (4 °C and 1.5 psu over ≈ 8 m at 15 m): 0.208 against 0.421 m/s
/// over 69 m (`∫ N dz → √(g′ δ)` for an interface `δ` thick). The step at
/// rest was then 1.5–1.6 times the scheme's stable one under SSP-RK(4,3) at
/// `cfl_3d = 4`, and a run blew up within the hour wherever nothing else
/// held it (`notes/3d-numerics.md`, "The internal-wave speed of the step's
/// bound").
pub fn first_mode_speed_bound(rho: &[f64], d_sigma: &[f64], depth: f64, g: f64, rho0: f64) -> f64 {
    let (mut zeta, mut below, mut sum) = (0.0, 0.0, 0.0);
    for l in 1..d_sigma.len() {
        zeta += d_sigma[l - 1] * depth;
        let jump = (g / rho0 * (rho[l - 1] - rho[l])).max(0.0);
        let above = depth - zeta;
        let diagonal = jump * zeta * above / depth;
        sum += diagonal * diagonal + 2.0 * jump * (above * above) / (depth * depth) * below;
        below += jump * zeta * zeta;
    }
    sum.sqrt().sqrt()
}

/// The rates an element's `n_nodes` columns put on the 3D step, but the
/// sloping levels' ([`Hydrostatic3D::element_rates`]): `column(i)` is node
/// `i`'s column, `None` for a thin one (the 2D module's and its own CFL's
/// business). Over the levels `d_sigma`, with gravity `g` and the
/// reference density `rho0`. A device's bound calls it too, so its speeds
/// take `math::hypot` (the same bits everywhere).
pub fn element_column_rates<'a>(
    n_nodes: usize,
    d_sigma: &[f64],
    g: f64,
    rho0: f64,
    column: impl Fn(usize) -> Option<ColumnState<'a>>,
) -> ElementRates {
    let nl = d_sigma.len();
    let mut rates = ElementRates::default();
    for i in 0..n_nodes {
        let Some(c) = column(i) else {
            continue;
        };
        let mut speed = 0.0_f64;
        let (mut mean_u, mut mean_v, mut square) = (0.0, 0.0, 0.0);
        for l in 0..nl {
            speed = speed.max(crate::math::hypot(c.u[l], c.v[l]));
            rates.vertical = rates.vertical.max(c.w[l].abs() / (d_sigma[l] * c.depth));
            mean_u += d_sigma[l] * c.u[l];
            mean_v += d_sigma[l] * c.v[l];
            square += d_sigma[l] * (c.u[l] * c.u[l] + c.v[l] * c.v[l]);
        }
        let shear = (square - mean_u * mean_u - mean_v * mean_v).max(0.0).sqrt();
        let exchange = c.exchange.max(1.0) * (shear * speed).sqrt();
        rates.shear = rates.shear.max(exchange * c.inverse_length);
        let c1 =
            first_mode_speed_bound(c.rho, d_sigma, c.depth, g, rho0).max(MIN_INTERNAL_WAVE_SPEED);
        let wave = (speed + c1) * c.inverse_length;
        if wave > rates.wave {
            rates.wave = wave;
            rates.speed = speed;
            rates.c1 = c1;
            rates.length = 1.0 / c.inverse_length;
            rates.depth = c.depth;
        }
    }
    rates
}

/// `1/h = (|∇r| + |∇s|)/2` at node `i` of element `k` (`1/√J` on a square):
/// the length of [`element_column_rates`]. Static: a device takes it as a
/// table.
pub fn inverse_length(geom: &GeometricFactors2D, k: usize, i: usize) -> f64 {
    let ((rx, ry), (sx, sy)) = (geom.grad_r(k, i), geom.grad_s(k, i));
    0.5 * (rx.hypot(ry) + sx.hypot(sy))
}

impl<EOS, MIX, BC> Hydrostatic3D<EOS, MIX, BC>
where
    EOS: EquationOfState,
    MIX: VerticalMixing,
    SWEPhysics2D<BC>: PhysicsModule<crate::solver::SWESolution2D>,
    BC: Clone + Send + Sync + SWEBoundaryCondition2D,
{
    /// The 3D model of layers over `bathymetry` with the 2D module
    /// `swe_physics` for their depth mean, on the same bed or on one of its
    /// own ([`Self::barotropic_bathymetry`]).
    pub fn new(
        mesh: Arc<Mesh2D>,
        ops: Arc<DGOperators2D>,
        geom: Arc<GeometricFactors2D>,
        sigma: Arc<SigmaGrid>,
        bathymetry: Arc<Bathymetry2D>,
        coriolis: Arc<CoriolisSource2D>,
        eos: EOS,
        mixing: MIX,
        mut swe_physics: SWEPhysics2D<BC>,
        forcing: Forcing,
        g: f64,
        rho0: f64,
    ) -> Self {
        // The 2D wet/dry kernel's subcells where the layers take them
        swe_physics.subcell_depth =
            Some(Self::SUBCELL_DEPTH_RATIO * Self::DEFAULT_MIN_COLUMN_DEPTH);
        let transport_scratch =
            Mutex::new(LayerTransport::new(mesh.n_elements, &ops, sigma.n_levels()));
        // The 3D walls are the 2D boundary condition's
        let boundaries = Boundaries3D::matching(&mesh, &swe_physics.bc);
        Self {
            mesh,
            ops,
            geom,
            sigma,
            bathymetry,
            coriolis,
            eos,
            mixing,
            swe_physics,
            forcing,
            surface_stress: None,
            surface_roughness: None,
            surface_fluxes: None,
            shortwave_absorption: JerlovWater::default(),
            thin_column_bed: None,
            g,
            rho0,
            temp_bc: Arc::new(ExtrapolationTracerBC3D),
            salt_bc: Arc::new(ExtrapolationTracerBC3D),
            boundaries,
            tracer_limiter: TracerLimiter3DConfig::none(),
            min_column_depth: Self::DEFAULT_MIN_COLUMN_DEPTH,
            vertical_advection: VerticalAdvection::default(),
            momentum_advection_form: MomentumAdvectionForm::default(),
            momentum_vertical_advection: VerticalAdvection::Centred,
            pressure_gradient: PressureGradientForm::default(),
            thin_interfaces_at_heights: false,
            shore_routes: false,
            net_vertical_flux: false,
            balanced_reference: None,
            turbulence_advection: Some(VerticalAdvection::LimitedAkima),
            bottom_drag: None,
            cage_drag: None,
            horizontal_viscosity: HorizontalViscosity3D::default(),
            nesting: None,
            rivers: None,
            implicit_vertical_advection: None,
            open_boundary_check: Once::new(),
            transport_scratch,
            implicit_split: Mutex::new(ImplicitSplit::default()),
            last_time_step_limits: Mutex::new(None),
            net_vertical_rates: Mutex::new(Vec::new()),
            w_cell_d_sigma: Mutex::new(Vec::new()),
            slow_forcing_scratch: Mutex::new(None),
            masked_scratch: Mutex::new(None),
            viscosity_scratch: Mutex::new(None),
            viscosity_once_per_step: false,
            step_viscosity: Mutex::new([Vec::new(), Vec::new()]),
            surface_stress_scratch: Mutex::new([Vec::new(), Vec::new()]),
            surface_flux_scratch: Mutex::new(Default::default()),
            reference_profile: None,
            automatic_reference_profile: true,
            reference_fields: Mutex::new((ReferenceFields::default(), Neighbourhood::default())),
            shore_pairing: ShorePairing::default(),
        }
        .with_shore_scheme(ShoreScheme::default())
    }

    /// How the barotropic pass moves the water of the shore elements (those
    /// on the 2D kernel's subcells: a column shallower than
    /// [`Self::subcell_depth`]), and with it the depth-mean force of the
    /// stratification there ([`ShoreScheme`]; the lines with a shallow node
    /// alone at first order by default). It sets the 2D module's
    /// reconstruction and [`Self::shore_pairing`]; a 2D model run on its own
    /// is not touched.
    ///
    /// Not covered by any of them: an interface to a thin column that holds
    /// water beside deep ones, which the scheme leaves without tangent or
    /// force. The rest state grows slowly there (measured from a thin depth
    /// of 1.2 m on the Frøya shore patch, and on a slice of 0.5 m columns
    /// beside 150 m at 1 m; `docs/stratified-rest-over-steep-beds.md` has
    /// the numbers). [`Self::with_thin_interfaces_at_heights`] closes it.
    pub fn with_shore_scheme(mut self, scheme: ShoreScheme) -> Self {
        let interfaces = ShorePairing::InterfaceDepths {
            h_min: self.swe_physics.equation.h_min.meters(),
        };
        (self.swe_physics.subcell_reconstruction, self.shore_pairing) = match scheme {
            ShoreScheme::ShallowLines => (SubcellReconstruction::BedOnShallowLines, interfaces),
            ShoreScheme::FirstOrder => (SubcellReconstruction::Bed, interfaces),
            ShoreScheme::State => (SubcellReconstruction::State, ShorePairing::ColumnTransports),
        };
        self
    }

    /// Whether the shore elements' lines without a shallow node keep the
    /// flux differencing ([`ShoreScheme::ShallowLines`]).
    pub fn shallow_lines(&self) -> bool {
        self.swe_physics.subcell_reconstruction == SubcellReconstruction::BedOnShallowLines
    }

    /// The barotropic pass's mass flux dissipates the jump of the whole
    /// depth-mean pressure across the element faces, and across a shore
    /// element's subcell interfaces between two columns that are not thin:
    /// the free surface's and the stratification's, the depth mean of the
    /// baroclinic pressure differences that the force takes there, as a
    /// head of water ([`crate::solver::rhs::MassFluxHead`], written at the
    /// slow state of every step). Off by default: the 2D kernel's flux,
    /// which dissipates the jump of the free surface alone.
    ///
    /// # Panics
    /// If the 2D module is not `SWEFormulation2D::WetDry` (the flux is the
    /// hydrostatic HLL's).
    pub fn with_mass_flux_head(mut self, on: bool) -> Self {
        use crate::solver::SWEFormulation2D;
        use crate::solver::rhs::MassFluxHead;
        assert!(
            !on || self.swe_physics.formulation == SWEFormulation2D::WetDry,
            "the mass flux's head needs the 2D module's WetDry formulation, not {:?}",
            self.swe_physics.formulation
        );
        self.swe_physics.mass_flux_head =
            on.then(|| Arc::new(MassFluxHead::new(&self.mesh, &self.ops)));
        self
    }

    /// Whether [`Self::with_mass_flux_head`] is on.
    pub fn mass_flux_head(&self) -> bool {
        self.swe_physics.mass_flux_head.is_some()
    }

    /// A column that is not thin exchanges water with a thin column beside
    /// it at the thin column's heights: through their subcell interface
    /// its layers carry the flux over the height where the interface is
    /// open, above the higher of the two beds, and `Ω` brings its deeper
    /// water up to them ([`LayerTransport::thin_at_heights`]). Off by
    /// default: every layer of both columns carries its share `Δσ_l`, which
    /// passes the deep column's water of every depth through the thin
    /// column's levels, with no force to answer what that does to the
    /// stratification.
    pub fn with_thin_interfaces_at_heights(mut self, on: bool) -> Self {
        self.thin_interfaces_at_heights = on;
        self
    }

    /// With the pairs' routes ([`PressureGradientForm::EqualHeights`]): a
    /// shore element's own interfaces between two columns that are not
    /// thin take the routes too. Every level's share of the interface's
    /// flux crosses along its route, each hop between two cells at most a
    /// layer apart in height ([`LayerTransport::shore_routes`]), the
    /// reference is advected along the same edges, and the depth-mean
    /// force there, and with it the mass flux's head
    /// ([`Self::with_mass_flux_head`]), is the mean of the routes' pressure
    /// differences ([`crate::solver::rhs::ReferenceFields::shore_routes`]).
    /// Off by default: the levels' shares along the σ-levels, which join
    /// the bed cell of a shallow column to the bed cell of a deep one
    /// beside it, with the reference alone taken out of what that does.
    /// Without the routes it does nothing, and neither without their climbs
    /// in the tracers' vertical scheme ([`Self::with_net_vertical_flux`]).
    ///
    /// Its climbs are strong: a deep column sends its water up through the
    /// thin layers at its top to the shallow column beside it, at vertical
    /// Courant numbers far over one in the steps advection allows (131 in
    /// 20 s steps of a 2 m seiche over the Frøya shore patch). That is why
    /// it needs the climbs in the vertical scheme: at the central value of
    /// their two cells they are explicit, in no bound and in no split, and
    /// that seiche is 1e4 °C out of range within five minutes at any step
    /// advection allows. Take the implicit vertical advection with it
    /// ([`Self::with_implicit_vertical_advection`], as the case runner
    /// does). With explicit vertical advection the step's vertical bound
    /// counts the climbs and sets the step, from the transports at the
    /// step's first state: a margin and not a bound on every stage (a
    /// column that wets within the step turns its interface's climbs on,
    /// and the exchange with a thin column is not in it;
    /// `notes/geometry-mesh.md`, "The review of the sixth piece").
    pub fn with_shore_routes(mut self, on: bool) -> Self {
        self.shore_routes = on;
        self
    }

    /// With the pairs' routes ([`PressureGradientForm::EqualHeights`]): the
    /// volume their climbs carry through a column's σ-surfaces joins `Ω`'s,
    /// and the tracers' vertical scheme takes the sum
    /// ([`LayerTransport::net_vertical_flux`]). Off by default: the climbs
    /// carry the central value of the two cells, beside `Ω` with the
    /// scheme's value. Where water moves level over sloping σ-surfaces the
    /// two fluxes are equal and opposite, and their two values left a flux
    /// of the size of `Ω` behind: under a 2 m seiche over the Frøya shore
    /// patch a routed element's cell at the pycnocline's base left the
    /// water's range by 1.0 °C within three minutes, and by 0.095 °C with
    /// the switch (2026-12-09; `docs/stratified-rest-over-steep-beds.md`,
    /// "Pairs at equal heights", piece 5, has what this leaves). At rest
    /// about the reference both take the centred value. Without the routes
    /// it does nothing.
    ///
    /// The step's vertical bound then holds for the sum as for `Ω`
    /// ([`Self::compute_dt`]), and the adaptive implicit vertical advection
    /// ([`Self::with_implicit_vertical_advection`]) splits the sum for the
    /// tracers beside `Ω` for the momentum and the turbulence
    /// ([`LayerTransport::fill_tracers_omega`]). With the switch off the
    /// climbs are explicit in full, in no bound and in no split.
    pub fn with_net_vertical_flux(mut self, on: bool) -> Self {
        self.net_vertical_flux = on;
        self
    }

    /// The tracer limiter takes an element's own column at a node's height
    /// from its nodes' columns at that height, on the levels that rise
    /// across the element by more than a layer
    /// ([`TracerLimiter3DConfig::with_columns_at_heights`]; on by default,
    /// `false` is a control). It is a setting of the limiter's
    /// configuration: call it after [`Self::with_tracer_limiter`], which
    /// replaces that.
    pub fn with_limiter_at_heights(mut self, on: bool) -> Self {
        self.tracer_limiter.columns_at_heights = on;
        self
    }

    /// The scheme at equal heights, for a bed that is not smoothed (TODO
    /// P1.3; off by default), all of it at once: the pressure gradient and
    /// the tracers' advection along the pairs' routes
    /// ([`PressureGradientForm::EqualHeights`]; `false` gives the σ-pairs),
    /// on a shore element's own interfaces too
    /// ([`Self::with_shore_routes`]),
    /// with the routes' climbs in the tracers' vertical scheme
    /// ([`Self::with_net_vertical_flux`]),
    /// the 2D mass flux's head ([`Self::with_mass_flux_head`]) and a thin
    /// column's interfaces at equal heights
    /// ([`Self::with_thin_interfaces_at_heights`]). The routes need a
    /// reference ([`Self::with_reference_profile`]) and the tracer
    /// limiter's columns at equal heights
    /// ([`Self::with_limiter_at_heights`], its default). They run on the
    /// GPU too
    /// (`gpu/`, since 2026-12-10); the shore elements' exchange
    /// ([`Self::with_shore_scheme`]'s first two, also needed on an unsmoothed
    /// bed with shores) runs on both backends.
    ///
    /// `false` takes them back from a model whose pairs are routed and
    /// leaves any other as it is (its form and the other pieces, if they
    /// were set one by one).
    ///
    /// The pieces are meant together: the routes with the limiter on the
    /// layers' means are worse under flow than either scheme (2 °C out of
    /// range within 20 min of a 2 m seiche over the Frøya shore patch at a
    /// quarter of the reference's stratification, 2026-12-09).
    ///
    /// # Panics
    /// As [`Self::with_mass_flux_head`].
    pub fn with_equal_heights(self, on: bool) -> Self {
        if on {
            self.with_pressure_gradient(PressureGradientForm::EqualHeights)
                .with_shore_routes(true)
                .with_net_vertical_flux(true)
                .with_mass_flux_head(true)
                .with_thin_interfaces_at_heights(true)
        } else if self.pressure_gradient == PressureGradientForm::EqualHeights {
            self.with_pressure_gradient(PressureGradientForm::SigmaPairs)
                .with_shore_routes(false)
                .with_net_vertical_flux(false)
                .with_mass_flux_head(false)
                .with_thin_interfaces_at_heights(false)
        } else {
            self
        }
    }

    /// The reference stratification `profile`: a horizontally uniform
    /// `T̄(z)`, `S̄(z)` (the stratification at rest, a parent model's mean
    /// profile, [`TracerReferenceProfile::from_mean`]) about which the model
    /// takes its anomalies. A fluid at rest in it feels no force, over any
    /// bed, and for the scheme linearised about that state the baroclinic
    /// force's work and the rate of the available potential energy
    /// `½ g ρ′²/Γ` (`Γ = −∂ρ̄/∂z` over each layer) cancel exactly with the
    /// layers' central fluxes for transports without a depth mean (and with
    /// one where the layers resolve the reference), so that exchange cannot
    /// make round-off grow. What the proof does not cover (the 2D module's
    /// Riemann fluxes, the splitting in time, a state that has left the
    /// reference: only the reference, with or without a uniform offset, is
    /// held at rest) is listed with the measurements in
    /// `docs/stratified-rest-over-steep-beds.md` (TODO P1.3). With it:
    ///
    /// - the baroclinic pressure gradient is that of the density anomaly
    ///   `ρ − ρ̄(z)` at every node's own height, integrated by the trapezoid
    ///   rule (linear in the anomaly, so the force has an adjoint;
    ///   [`crate::solver::rhs::baroclinic`]), its mean over a column the
    ///   anomaly's first moment about the bed (the partner of the layers'
    ///   rise through the reference with the free surface), and in an
    ///   element with a thin column a depth-mean force between its other
    ///   columns (the partner of the barotropic flux that moves the
    ///   stratification along the element's levels);
    /// - the tracers' advection moves the reference's share of their
    ///   stratification by the vertical velocity that is that force's
    ///   adjoint, times the reference's gradient over the layer
    ///   ([`crate::solver::rhs::add_reference_advection`]), and
    ///   reconstructs them at the σ-surfaces about the reference, so the
    ///   vertical scheme ([`Self::with_vertical_advection`]) limits only the
    ///   departures from it
    ///   ([`crate::solver::rhs::apply_tracer_transport_3d`]).
    ///
    /// Give the same profile to the tracer limiter, which then bounds the
    /// departures from it ([`TracerLimiter3DConfig::with_reference_profile`]).
    ///
    /// Without a reference the scheme is the σ-pairs one, which exchanges
    /// energy exactly but holds a curved profile at rest only where no
    /// σ-level crosses it steeply within an element (round-off grew with an
    /// e-folding of 47 min over a 15 → 300 m cliff, and of 2 h at a terrace
    /// of the smoothed Frøya bed).
    ///
    /// The tracers' inventories are kept, element by element: the
    /// reference's advection is not a flux between cells, and what it makes
    /// in an element is taken back as a displacement of the element's
    /// stratification, with its adjoint in the force (a stratification
    /// displaced as a whole within an element exerts no force within it,
    /// and a state uniformly off the reference none at all). The water's
    /// volume and a uniform tracer are as before, and a reference linear in
    /// `z` changes nothing but the pressure integral.
    ///
    /// The step is bounded by the frequency of the stratification displaced
    /// along sloping levels, `N |∇_σ z|`
    /// ([`TimeStepLimits::sloping_levels`]), which this scheme carries in
    /// full.
    ///
    /// The profile is fixed in `z`: where the stratification drifts from it
    /// (mixing, rivers, a parent model's water), only the share of the
    /// reference that the tracers still hold is treated this way, and the
    /// rest as without one. [`Self::set_reference_profile`] replaces it.
    /// It applies to [`PressureGradientForm::SigmaPairs`] (the default).
    ///
    /// It is the default: [`crate::simulation::Simulation3D`] takes a
    /// stratified initial state's mean profile when none was given
    /// ([`Self::ensure_reference_profile`]; opt out with
    /// [`Self::without_reference_profile`]). Loops that step the model
    /// themselves call this, or [`Self::ensure_reference_profile`].
    pub fn with_reference_profile(
        mut self,
        profile: impl Into<Arc<TracerReferenceProfile>>,
    ) -> Self {
        self.set_reference_profile(Some(profile.into()));
        self
    }

    /// Replace the reference of [`Self::with_reference_profile`] (`None`:
    /// no reference, and no automatic one). A balanced reference
    /// ([`Self::with_balanced_reference`]) is that of the reference it was
    /// set with: set it again after this.
    pub fn set_reference_profile(&mut self, profile: Option<Arc<TracerReferenceProfile>>) {
        self.reference_profile = profile;
        self.automatic_reference_profile = false;
        // The fields of the profile before, if any
        self.reference_fields
            .get_mut()
            .expect("Failed to lock reference_fields")
            .0 = ReferenceFields::default();
    }

    /// No reference stratification, and no automatic one from
    /// [`Self::ensure_reference_profile`].
    pub fn without_reference_profile(mut self) -> Self {
        self.set_reference_profile(None);
        self
    }

    /// Take the mean profile of `state` ([`MeanProfile`]: its columns' mean
    /// at every height, made statically stable) as the reference of
    /// [`Self::with_reference_profile`] if none is set, the state is
    /// stratified (a column's T or S varies by more than 1e-9) and
    /// [`Self::without_reference_profile`] did not opt out.
    /// [`crate::simulation::Simulation3D`] calls it with its initial state.
    /// None is taken either where a balanced reference state is set
    /// ([`Self::with_balanced_reference`], computed for the force it was set
    /// under; set the profile first to have both).
    /// The first call decides: a later one (a run continued by another
    /// `run` call, whose state may have stratified since) takes no reference
    /// mid-run.
    pub fn ensure_reference_profile(&mut self, state: &Solution3D) {
        if self.reference_profile.is_some() || !self.automatic_reference_profile {
            return;
        }
        self.automatic_reference_profile = false;
        // A balanced reference state was computed for the force of the full
        // density: a reference profile taken now would change the force
        // under it
        if self.balanced_reference.is_some() {
            return;
        }
        let nl = state.n_levels;
        let stratified = [&state.temp, &state.salt].iter().any(|field| {
            field.chunks_exact(nl).any(|column| {
                let (lo, hi) = column
                    .iter()
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &c| {
                        (lo.min(c), hi.max(c))
                    });
                hi - lo > 1e-9
            })
        });
        if !stratified {
            return;
        }
        let mean = MeanProfile::of(
            state,
            &self.bathymetry.data,
            &self.sigma,
            |_| true,
            |t, s| self.eos.compute_density(t, s, 0.0),
        );
        if let Some(mean) = mean {
            self.set_reference_profile(Some(Arc::new(TracerReferenceProfile::from_mean(&mean))));
        }
    }

    /// The reference stratification, if any (see
    /// [`Self::with_reference_profile`]).
    pub fn reference_profile(&self) -> Option<&Arc<TracerReferenceProfile>> {
        self.reference_profile.as_ref()
    }

    /// The reference the kernels take: the profile, with the σ-pairs force
    /// whose adjoint its advection is.
    pub fn active_reference(&self) -> Option<&TracerReferenceProfile> {
        match self.pressure_gradient {
            PressureGradientForm::SigmaPairs | PressureGradientForm::EqualHeights => {
                self.reference_profile.as_deref()
            }
            PressureGradientForm::ConstantDepth => None,
        }
    }

    /// Whether the stages after a step's first take the horizontal
    /// viscosity's tendency of the step's start
    /// ([`Self::with_viscosity_once_per_step`]).
    pub fn viscosity_once_per_step(&self) -> bool {
        self.viscosity_once_per_step
    }

    /// Rivers as volume sources (see [`crate::source::river`]). The mode
    /// splitter adds their discharge to every barotropic stage and to the
    /// barotropic transport of the step; the 3D layers get it shared out by
    /// each river's [`crate::source::RiverProfile`], with the river water's
    /// temperature and salinity, and no momentum. Do not also give them to
    /// the 2D module.
    ///
    /// # Panics
    /// If a river's profile does not fit the σ-levels.
    pub fn with_rivers(mut self, mut rivers: RiverSources) -> Self {
        if let Err(error) = rivers.set_levels(&self.sigma, &self.bathymetry) {
            panic!("Hydrostatic3D::with_rivers: {error}");
        }
        self.rivers = Some(Arc::new(rivers));
        self
    }

    /// Floor (m/s) of the internal-wave speed in [`Self::compute_dt`]: keeps
    /// the step finite in unstratified water at rest, where nothing else
    /// bounds it (a run starting from rest would otherwise take its first
    /// step unbounded). 0.1 m/s is the first-mode speed of weak
    /// stratification, `g′ ≈ 10⁻³ m/s²` over 10 m. A heuristic, not a
    /// stability limit.
    pub const MIN_INTERNAL_WAVE_SPEED: f64 = MIN_INTERNAL_WAVE_SPEED;

    /// Default of [`Self::with_min_column_depth`] (m), ROMS's usual `Dcrit`.
    pub const DEFAULT_MIN_COLUMN_DEPTH: f64 = 0.1;

    /// The depth below which a column puts its element on the subcells, in
    /// thin depths ([`Self::with_min_column_depth`]): an element leaves them
    /// only once its shallowest column is twice the thin depth.
    ///
    /// A column that stops being thin starts its shear from the depth mean
    /// ū. In the DG volume terms its layers pair with those of the element's
    /// deeper nodes, and a pair weighs each side by its layer thickness, so
    /// at the shallow node the layer fluxes are the deep nodes': many times
    /// its layers' volume, which the implicit vertical advection carries up
    /// the column with the momentum they bring. In Frøya's element 6656
    /// (2026-11-27; a node at 1.0 m beside 16 m at 1.6 m/s, the column at
    /// ū = 0.05 m/s) the top layer reached −12.5 m/s within the first stage
    /// of a 60 s substep, at 0.93 of the element's bound, and the run blew up
    /// (`notes/3d-numerics.md`, "3D local time stepping"; TODO P4.5). On the
    /// subcells up to twice the thin depth the column rebuilds its shear in
    /// the element's finite-volume transport, and the DG terms meet it with
    /// half the contrast and a profile of its own.
    pub const SUBCELL_DEPTH_RATIO: f64 = SUBCELL_DEPTH_RATIO;

    /// 3D wetting and drying: columns shallower than `depth` (m), down to dry
    /// nodes, are thin (Warner et al. 2013, ROMS's `Dcrit` masks):
    /// - they carry no vertical shear: their 3D velocity is the depth mean ū,
    ///   their momentum tendency is zero, and they get no vertical diffusion;
    /// - the surface and bottom stresses do not reach the depth mean through
    ///   them (masked in G);
    /// - they exert and feel no baroclinic pressure difference, and exchange
    ///   no baroclinic transport (only their share of the barotropic flux);
    /// - an element with a thin column moves its layers, tracers and momentum
    ///   through the GLL subcell interfaces of the 2D `WetDry` kernel (see
    ///   [`crate::solver::rhs::LayerTransport::compute`]): the layers then
    ///   carry exactly the water the 2D pass moved node by node, a dry bank
    ///   blocked by its hydrostatic reconstruction.
    ///
    /// This sets the 2D kernel to take its subcells in the elements with a
    /// column shallower than [`Self::SUBCELL_DEPTH_RATIO`] times `depth`
    /// (`SWEPhysics2D::subcell_depth`), and the layers follow it where it
    /// did so throughout the step: an element whose columns are not thin but
    /// not twice as deep moves its layers on the subcells too. Between two
    /// columns that are not thin a subcell interface exchanges the layers'
    /// own transports, corrected to the barotropic flux as at the faces
    /// ([`crate::solver::rhs::subcell_layer_fluxes`]).
    ///
    /// Where the pass still kept an element's balance only as a whole (it
    /// switched to the subcells during the step, or the positivity limiter
    /// changed it), the water it moved between the element's nodes takes
    /// their tracers with it
    /// ([`crate::solver::rhs::LayerTransport::add_volume_sources`]); a thin
    /// column's tracers stay within the range of the water that reaches it
    /// as far as `crate::solver::rhs::transport_3d` says.
    ///
    /// Everything else stays 3D, including the wet nodes of shoreline
    /// elements.
    pub fn with_min_column_depth(mut self, depth: f64) -> Self {
        assert!(
            depth > 0.0,
            "minimum column depth must be positive, got {depth}"
        );
        self.min_column_depth = depth;
        self.swe_physics.subcell_depth = Some(Self::SUBCELL_DEPTH_RATIO * depth);
        self
    }

    /// The vertical advection of the tracers: fourth-order Akima under a TVD
    /// limiter by default ([`VerticalAdvection::LimitedAkima`]; see
    /// [`VerticalAdvection`]).
    pub fn with_vertical_advection(mut self, scheme: VerticalAdvection) -> Self {
        self.vertical_advection = scheme;
        self
    }

    /// The form of the horizontal momentum advection within the elements, in
    /// the 3D stages and in the slow forcing `G`: split (kinetic-energy
    /// preserving) by default, which holds a sharp interface's grid-scale
    /// shear instability without horizontal viscosity (see
    /// [`MomentumAdvectionForm`]).
    pub fn with_momentum_advection_form(mut self, form: MomentumAdvectionForm) -> Self {
        self.momentum_advection_form = form;
        self
    }

    /// The vertical advection of the velocity, in the 3D stages and in the
    /// slow forcing `G`: second-order centred by default (see
    /// [`VerticalAdvection`]). Centred is the one that keeps the kinetic
    /// energy exactly with the split form
    /// ([`Self::with_momentum_advection_form`]).
    pub fn with_momentum_vertical_advection(mut self, scheme: VerticalAdvection) -> Self {
        self.momentum_vertical_advection = scheme;
        self
    }

    /// How the baroclinic pressure gradient differences two columns:
    /// σ-pairs by default, the form consistent in energy with the advection
    /// (a stratified fluid at rest over a slope stays at rest; the
    /// constant-depth form let round-off grow tenfold every 6 h over a
    /// seamount). See [`crate::solver::rhs::baroclinic`].
    pub fn with_pressure_gradient(mut self, form: PressureGradientForm) -> Self {
        self.pressure_gradient = form;
        self
    }

    /// The form the kernels take. The pairs at equal heights are about a
    /// reference only (their climbs telescope through the trapezoid rule's
    /// column pressures, and the tracers' advection along the routes is the
    /// reference's): without one ([`Self::with_reference_profile`]) the
    /// model runs the σ-pairs, since the routed force alone, with the
    /// tracers along the σ-levels, is the adjoint of nothing.
    pub fn pressure_gradient_in_use(&self) -> PressureGradientForm {
        match self.pressure_gradient {
            PressureGradientForm::EqualHeights if self.reference_profile.is_none() => {
                PressureGradientForm::SigmaPairs
            }
            form => form,
        }
    }

    /// Balance `state`'s stratification (its `rho` must be current, see
    /// [`Self::update_density`]) as the constant-depth form does, while the
    /// dynamics keep the σ-pairs form ([`BalancedReference`]): a fluid
    /// resting in that state stays at rest to the constant-depth form's
    /// interpolation error, not the σ form's. Use the initial (or a parent
    /// model's) stratification; [`Self::set_balanced_reference`] refreshes
    /// it. No effect with [`PressureGradientForm::ConstantDepth`].
    pub fn with_balanced_reference(mut self, state: &Solution3D) -> Self {
        self.set_balanced_reference(state);
        self
    }

    /// Replace the balanced reference state (see
    /// [`Self::with_balanced_reference`]). With a reference stratification
    /// ([`Self::with_reference_profile`]) both forces are those of the
    /// state's anomaly about it.
    pub fn set_balanced_reference(&mut self, state: &Solution3D) {
        let reference = self.active_reference().map(|profile| {
            let mut fields = ReferenceFields::default();
            self.fill_reference(&mut fields, profile, state, Blocks::All(state.n_elements));
            fields
        });
        self.balanced_reference = Some(Arc::new(BalancedReference::new(
            state,
            &self.mesh,
            &self.bathymetry,
            self.barotropic_bathymetry(),
            &self.sigma,
            &self.ops,
            &self.geom,
            self.g,
            self.rho0,
            self.rho0,
            self.min_column_depth,
            self.subcell_depth(),
            self.metric_form(),
            reference.as_ref(),
        )));
    }

    /// `fields` of the reference `profile` at `state`'s levels on
    /// `elements`, with their displacements (the pressure gradient's;
    /// `state.rho` must be current).
    fn fill_reference(
        &self,
        fields: &mut ReferenceFields,
        profile: &TracerReferenceProfile,
        state: &Solution3D,
        elements: Blocks,
    ) {
        fields.shore = self.shore_pairing;
        fields.shore_routes = self.shore_routes_in_use();
        fields.shallow_lines = self.shallow_lines();
        fields.fill(
            profile,
            |t, s| self.eos.compute_density(t, s, 0.0),
            |t, s| self.eos.density_partials(t, s),
            state,
            &self.bathymetry,
            &self.sigma,
            elements,
        );
        fields.set_displacements(
            state,
            &self.geom,
            &self.bathymetry,
            &self.sigma,
            self.min_column_depth,
            elements,
        );
    }

    /// `f` with the reference's fields at `state`'s levels on every
    /// element, for the bounds on the step (`None` without a reference). A
    /// stage at the same state finds them filled.
    fn with_reference_fields<R>(
        &self,
        state: &Solution3D,
        f: impl FnOnce(Option<&ReferenceFields>) -> R,
    ) -> R {
        let mut guard = self
            .reference_fields
            .lock()
            .expect("Failed to lock reference_fields");
        let reference = self.active_reference().map(|profile| {
            let (fields, _) = &mut *guard;
            fields.shore = self.shore_pairing;
            fields.shore_routes = self.shore_routes_in_use();
            fields.shallow_lines = self.shallow_lines();
            crate::profiling::scope("3d: reference", || {
                fields.fill(
                    profile,
                    |t, s| self.eos.compute_density(t, s, 0.0),
                    |t, s| self.eos.density_partials(t, s),
                    state,
                    &self.bathymetry,
                    &self.sigma,
                    Blocks::All(self.mesh.n_elements),
                )
            });
            &*fields
        });
        f(reference)
    }

    /// The volume form of the 3D horizontal divergences: the 2D module's
    /// mass equation's, so that the layers carry exactly the barotropic
    /// pass's water on general quadrilaterals too ([`MetricForm`]).
    pub fn metric_form(&self) -> MetricForm {
        MetricForm::Averaged
    }

    /// Advection of the turbulence `k`, `ψ` of a prognostic closure
    /// ([`crate::physics::GlsMixing`]) by the 3D flow, as ROMS does
    /// (`gls_corstep`), with the vertical reconstruction `scheme`; by default
    /// the tracers' fourth-order Akima under a TVD limiter
    /// ([`VerticalAdvection::LimitedAkima`]). `None` keeps the turbulence in
    /// its column, as a one-dimensional model (GOTM) does.
    ///
    /// The turbulence is carried through the 3D stages as inventories over
    /// the control volumes of the w-points, with the layer transports
    /// averaged to them ([`crate::solver::rhs::apply_w_point_transport_3d`]): a uniform `k`
    /// stays uniform under any flow, and its inventory changes only through
    /// open faces. Upwind horizontally; at open faces the inflow carries the
    /// interior's value (zero gradient), and river water the column's own.
    /// The bed and surface w-points, which hold the closure's boundary
    /// values, are advected at their neighbours' values. The closure then
    /// steps production, dissipation and vertical diffusion in each column
    /// (operator splitting, as in ROMS), taking a point that the advection
    /// left without positive `k` or `ψ` as having no turbulence.
    pub fn with_turbulence_advection(mut self, scheme: Option<VerticalAdvection>) -> Self {
        self.turbulence_advection = scheme;
        self
    }

    /// Advect the part of the vertical flux `Ω` beyond an explicit Courant
    /// number implicitly (first-order upwind, backward Euler, after every
    /// 3D stage), and drop the vertical bound `|Ω|Δt/H_z ≤ 1` from
    /// [`Self::compute_dt`]: see [`crate::physics::implicit_advection`].
    /// Where the tracers' vertical scheme carries the routes' climbs with
    /// `Ω` ([`Self::with_net_vertical_flux`]) that volume is split in the
    /// same way for the tracers, beside `Ω` for the momentum and the
    /// turbulence.
    ///
    /// Columns below `split.courant_min` are advected as without it, bit for
    /// bit. It lifts the step where thin layers carry fast vertical flow: the
    /// columns just deeper than the thin depth on a flooding shore
    /// ([`Self::with_min_column_depth`]), which held the Frøya tide in 3D at
    /// 0.9–2.2 s (TODO P1.3).
    pub fn with_implicit_vertical_advection(mut self, split: ImplicitVerticalAdvection) -> Self {
        self.implicit_vertical_advection = Some(split);
        self
    }

    /// The most columns with an implicit part in one 3D stage, and the
    /// largest outflow Courant number of a layer, since the last call (see
    /// [`Self::with_implicit_vertical_advection`]).
    pub fn take_implicit_advection_stats(&self) -> ImplicitAdvectionStats {
        std::mem::take(
            &mut self
                .implicit_split
                .lock()
                .expect("Failed to lock implicit_split")
                .stats,
        )
    }

    /// Split `transport.omega` of `state` into the explicit part, left in
    /// `transport`, and the implicit part for a step `dt`, kept for
    /// [`ModeSplitPhysics::implicit_vertical_advection`]. Thin columns keep
    /// theirs explicit.
    ///
    /// Where the routes' climbs are in the tracers' vertical scheme
    /// ([`Self::with_net_vertical_flux`]) the tracers' volume, `Ω` with the
    /// climbs, is split in the same way beside it
    /// ([`LayerTransport::fill_tracers_omega`]): the climbs are no part of
    /// `Ω`, and a split of `Ω` alone would leave them explicit whatever
    /// their Courant number, beside an `Ω` that no longer cancels them.
    fn split_vertical_velocity(
        &self,
        split: &ImplicitVerticalAdvection,
        state: &Solution3D,
        transport: &mut LayerTransport,
        euler_dt: &[f64],
        elements: Blocks,
    ) {
        let (nn, nl) = (state.n_nodes, state.n_levels);
        let mut guard = self
            .implicit_split
            .lock()
            .expect("Failed to lock implicit_split");
        let ImplicitSplit {
            omega: implicit,
            omega_tracers: implicit_tracers,
            tracers,
            columns,
            d_sigma_w,
            stats,
        } = &mut *guard;
        implicit.resize(transport.omega.len(), 0.0);
        let d_sigma = self.sigma.d_sigma();
        if d_sigma_w.len() != nl + 1 {
            d_sigma_w.resize(nl + 1, 0.0);
            w_cell_thicknesses(d_sigma, d_sigma_w);
        }
        if transport.net_vertical_flux && transport.equal_heights {
            transport.fill_tracers_omega(&self.ops, &self.geom, elements);
        }
        let split_columns = |omega: &mut [f64], implicit: &mut [f64]| {
            split_vertical_velocity(
                split,
                [&state.eta.data, &self.bathymetry.data],
                self.min_column_depth,
                d_sigma,
                euler_dt,
                nn,
                [omega, implicit],
                elements,
            )
        };
        let (mut count, mut courant) = split_columns(&mut transport.omega, implicit);
        *tracers = false;
        if let Some(omega_tracers) = transport.tracers_omega_mut() {
            implicit_tracers.resize(omega_tracers.len(), 0.0);
            let (count_tracers, courant_tracers) = split_columns(omega_tracers, implicit_tracers);
            count = count.max(count_tracers);
            courant = courant.max(courant_tracers);
            *tracers = true;
        }
        *columns = count;
        stats.columns = stats.columns.max(count);
        stats.largest_courant = stats.largest_courant.max(courant);
    }

    /// Quadratic bottom drag `τ_b/ρ₀ = C_d|u_b|u_b` of the bottom-layer
    /// velocity, with a constant or log-layer `C_d` (see
    /// [`crate::physics::bottom_drag`] for the time discretisation). It adds
    /// to any prescribed `Forcing::bottom_stress`.
    ///
    /// Thin columns ([`Self::with_min_column_depth`]) have no shear, so their
    /// drag is `C_d|ū|ū` (with the `C_d` of their thin bottom layer, which a
    /// log layer puts at its upper bound). The 2D module should then carry no
    /// bottom friction of its own: it would count the drag twice.
    pub fn with_bottom_drag(mut self, drag: BottomDrag3D) -> Self {
        self.bottom_drag = Some(drag);
        self
    }

    /// The drag of fish-farm net cages, `−½ C_d a |u_l| u_l` on every layer
    /// a net reaches, from the surface down to its net depth, weighted by
    /// each node's share of the footprint (`CageDrag2D::new` on this model's
    /// mesh and operators; see [`crate::physics::cage_drag`] for the time
    /// discretisation). Without vertical shear it is the 2D cage drag. The
    /// 2D module must not carry the cages as well: it would count the drag
    /// twice.
    ///
    /// # Panics
    /// If `cages` was built for another mesh or order.
    pub fn with_cage_drag(mut self, cages: CageDrag2D) -> Self {
        assert_eq!(
            cages.n_total_nodes(),
            self.mesh.n_elements * self.ops.n_nodes,
            "CageDrag2D was built for a different mesh or order"
        );
        self.cage_drag = (!cages.is_empty()).then_some(cages);
        self
    }

    /// A surface stress that varies from column to column, such as a
    /// weather model's wind ([`crate::source::GriddedAtmosphere2D::split_for_3d`]),
    /// added to the uniform `Forcing::surface_stress`. It reaches the depth
    /// mean through `G`, and the shear, and with it the turbulence closure's
    /// shear production, through the vertical diffusion's surface flux (see
    /// [`crate::physics::surface_stress`]). The 2D module must not carry
    /// the same wind.
    pub fn with_surface_stress(mut self, stress: impl SurfaceStress3D + 'static) -> Self {
        self.surface_stress = Some(Arc::new(stress));
        self
    }

    /// Heat and freshwater fluxes that vary from column to column and with
    /// each column's surface temperature, such as the bulk formulae on a
    /// weather model's fields ([`crate::source::GriddedSurfaceFluxes`]),
    /// added to the uniform `Forcing::surface_heat_flux`: the non-solar
    /// heat at the surface, the shortwave absorbed with depth (see
    /// [`Self::with_shortwave_absorption`]) and E − P as a virtual salt flux,
    /// evaluated at the middle of each step from the surface layer at its
    /// start (see [`crate::physics::surface_fluxes`]).
    pub fn with_surface_fluxes(mut self, fluxes: impl SurfaceFluxes3D + 'static) -> Self {
        self.surface_fluxes = Some(Arc::new(fluxes));
        self
    }

    /// The optical water type that absorbs the shortwave of
    /// [`Self::with_surface_fluxes`] (default Jerlov III, turbid coastal
    /// water, as NorKyst v3).
    pub fn with_shortwave_absorption(mut self, water: JerlovWater) -> Self {
        self.shortwave_absorption = water;
        self
    }

    /// Give the thin columns ([`Self::with_min_column_depth`]) the surface
    /// heat and freshwater fluxes too (by default they take none: a tidal
    /// flat under a metre of water neither warms nor cools). A thin column
    /// with water takes them over its whole depth `D`, in one piece with
    /// the bed under it, which holds heat and salt as `bed_depth` m of
    /// water does: every level changes by the flux over `D + bed_depth`
    /// (see [`crate::physics::apply_vertical_diffusion`]; about 0.1 m for
    /// the sediment a day's heat reaches). So a sunlit flat warms as a flat
    /// does, and a film no faster than `bed_depth` of water: 7 °C an hour
    /// under 800 W/m² at 0.1 m. The bed's share of the fluxes leaves the
    /// model.
    ///
    /// Where a thin column lies beside deep water (a cliff shore), its
    /// levels hold the deep column's levels' water, which the tide takes
    /// back level by level: the heat it took at the surface then reaches
    /// the deep column's lower levels too, by the thin column's share of
    /// their water in a tide.
    pub fn with_thin_column_fluxes(mut self, bed_depth: f64) -> Self {
        assert!(
            bed_depth > 0.0,
            "the bed's depth of water must be positive, got {bed_depth}"
        );
        self.thin_column_bed = Some(bed_depth);
        self
    }

    /// A surface roughness `z₀ₛ` (m) per column (`[element][node]`), for a
    /// closure with one (GLS: the larger of it and its own, then Charnock's).
    /// From waves, Terray et al.'s (1996) `z₀ₛ ≈ 0.6 H_s` (ROMS `ZOS_HSIG`):
    /// [`crate::waves::WaveModel2D::surface_roughness`].
    pub fn with_surface_roughness(mut self, z0: Vec<f64>) -> Self {
        self.set_surface_roughness(Some(z0));
        self
    }

    /// Replace the per-column surface roughness (none: the closure's own), as
    /// a coupling to a wave model does every coupling interval.
    pub fn set_surface_roughness(&mut self, z0: Option<Vec<f64>>) {
        if let Some(z0) = &z0 {
            assert_eq!(
                z0.len(),
                self.bathymetry.data.len(),
                "one roughness per column"
            );
            assert!(
                z0.iter().all(|&z| z >= 0.0),
                "roughness must be non-negative"
            );
        }
        self.surface_roughness = z0;
    }

    /// Call `f` with the field of [`Self::with_surface_stress`] at time `t`
    /// on every column, `[τ_x, τ_y]`, or with `None` if there is none.
    fn surface_stress_at<R>(&self, t: f64, f: impl FnOnce(Option<[&[f64]; 2]>) -> R) -> R {
        let Some(stress) = &self.surface_stress else {
            return f(None);
        };
        let mut guard = self
            .surface_stress_scratch
            .lock()
            .expect("Failed to lock surface_stress_scratch");
        let [tau_x, tau_y] = &mut *guard;
        let n = self.mesh.n_elements * self.ops.n_nodes;
        tau_x.resize(n, 0.0);
        tau_y.resize(n, 0.0);
        stress.surface_stress_into(t, tau_x, tau_y);
        f(Some([tau_x, tau_y]))
    }

    /// The fluxes of [`Self::with_surface_fluxes`] at time `t` over
    /// `state`'s surface layer, as `[SST, SSS, non-solar, shortwave, E − P]`
    /// on every column (the fluxes fresh on the columns of `elements` only),
    /// or `None` if there are none.
    fn surface_fluxes_at(
        &self,
        state: &Solution3D,
        t: f64,
        elements: Blocks,
    ) -> Option<std::sync::MutexGuard<'_, [Vec<f64>; 5]>> {
        let fluxes = self.surface_fluxes.as_ref()?;
        let mut guard = self
            .surface_flux_scratch
            .lock()
            .expect("Failed to lock surface_flux_scratch");
        let [sst, sss, nonsolar, shortwave, freshwater] = &mut *guard;
        let (n, nl) = (state.eta.data.len(), state.n_levels);
        for buffer in [
            &mut *sst,
            &mut *sss,
            &mut *nonsolar,
            &mut *shortwave,
            &mut *freshwater,
        ] {
            buffer.resize(n, 0.0);
        }
        for (idx, (t, s)) in sst.iter_mut().zip(sss.iter_mut()).enumerate() {
            *t = state.temp[(idx + 1) * nl - 1];
            *s = state.salt[(idx + 1) * nl - 1];
        }
        fluxes.surface_fluxes_into(
            t,
            SeaSurface {
                temperature: sst,
                salinity: sss,
            },
            SurfaceFluxFields {
                nonsolar,
                shortwave,
                freshwater,
            },
            elements,
        );
        Some(guard)
    }

    /// Horizontal eddy viscosity `nu` (m²/s, constant) of the 3D momentum,
    /// along σ-surfaces, on the vertical shear `u − ū` only (BR1; see
    /// [`crate::solver::rhs::viscosity_3d`]). The depth mean is the 2D
    /// module's: give it its own `HorizontalViscosity2D` for a viscous mean
    /// flow. With [`Self::with_smagorinsky_viscosity`] it is the background
    /// added to Smagorinsky's.
    ///
    /// Higher orders need it in sheared, stratified flow: without it the
    /// shear instability of an interface grows at the grid scale (a P2 lock
    /// exchange blows up).
    pub fn with_horizontal_viscosity(mut self, nu: f64) -> Self {
        assert!(
            nu >= 0.0 && nu.is_finite(),
            "horizontal viscosity must be finite and non-negative, got {nu}"
        );
        self.horizontal_viscosity.background = nu;
        self
    }

    /// Smagorinsky's (1963) horizontal viscosity `(C_s Δ)²|S|` of the 3D
    /// shear, with coefficient `cs`, the strain rate `|S|` of each layer's
    /// velocity and the node spacing `Δ` (see
    /// [`crate::solver::rhs::viscosity_3d`]); added to the constant
    /// background of [`Self::with_horizontal_viscosity`], if any. Its column
    /// integral, the stress of the shear on the mean flow, reaches the depth
    /// mean through `G`.
    pub fn with_smagorinsky_viscosity(mut self, cs: f64) -> Self {
        assert!(
            cs >= 0.0 && cs.is_finite(),
            "Smagorinsky coefficient must be finite and non-negative, got {cs}"
        );
        self.horizontal_viscosity.smagorinsky = cs;
        self
    }

    /// Evaluate the horizontal viscosity once per mode-split step, at its
    /// start, and give the later stages that tendency, as ROMS applies its
    /// horizontal mixing of momentum once per baroclinic step. Its own error
    /// is first order in time, `O(Δt ∂ₜ(∇·ν∇u))`, against the third order of
    /// the stages; the viscosity's cost falls from one evaluation per stage
    /// to one per step. Off by default.
    pub fn with_viscosity_once_per_step(mut self) -> Self {
        self.viscosity_once_per_step = true;
        self
    }

    /// Nest the 3D fields in a parent model: its velocity and tracer profiles
    /// at the open faces of the nesting's tags, and relaxation within its
    /// band (see [`Nesting3D`]). The depth mean stays the
    /// 2D module's: nest it there too (its open-boundary condition and
    /// [`crate::boundary::NestingRelaxation2D`]).
    ///
    /// Stratified runs with open boundaries need it, with a relaxation band:
    /// without, the extrapolated open faces let the boundary columns'
    /// stratification run away (see [`crate::boundary::Nesting3D`]'s module
    /// docs; [`crate::boundary::ReferenceColumns`] relaxes to a fixed state
    /// where there is no parent model).
    ///
    /// # Panics
    /// If a nested tag is a wall for the 3D kernels.
    pub fn with_nesting(mut self, nesting: Nesting3D) -> Self {
        for tag in nesting.tags() {
            assert!(
                !self.boundaries.wall_tags.contains(tag),
                "nested boundary tag {tag:?} is a wall for the 3D kernels"
            );
        }
        self.nesting = Some(nesting);
        self
    }

    /// What the layers and the depth mean owe each other at node `idx`
    /// (`[element][node]`), the 2D module on the bed `own` or on the layers'.
    #[inline]
    fn two_beds(own: Option<&Bathymetry2D>, layers: f64, eta: f64, idx: usize) -> TwoBeds {
        own.map_or(TwoBeds::ONE, |own| {
            TwoBeds::new(layers, eta - own.data[idx])
        })
    }

    /// Drag rate `r = C_d(z_b)·|u_b|` (m/s) of the column at node `idx`
    /// (`[element][node]`), with `z_b` the height of the bottom-layer centre
    /// above the bed; zero where the column is dry. The layers' share of it
    /// where the 2D module is on the bed `own` ([`TwoBeds::layer_drag`]).
    #[inline]
    fn drag_rate(
        &self,
        drag: &BottomDrag3D,
        own: Option<&Bathymetry2D>,
        state: &Solution3D,
        idx: usize,
    ) -> f64 {
        let bottom = idx * state.n_levels;
        let eta = state.eta.data[idx];
        let depth = eta - self.bathymetry.data[idx];
        let rate = drag.column_rate(
            depth,
            self.min_column_depth,
            self.sigma.sigma_rho()[0],
            [state.u[bottom], state.v[bottom]],
            [state.ubar.data[idx], state.vbar.data[idx]],
        );
        Self::two_beds(own, depth, eta, idx).layer_drag * rate
    }

    /// Cage-drag rate `λ_l = c_l·|u_l|` (1/s) of every layer of the column at
    /// node `idx` (`[element][node]`) with cage entries `entries`, into
    /// `rate`: with the depth mean's speed in thin columns, zero where dry.
    /// A net tilts under the load of the flow's own speed: with the 2D module
    /// on the bed `own` that is `1/κ` times the layers'
    /// ([`TwoBeds::exchange`]).
    fn cage_rates_into(
        &self,
        entries: &[CageNode],
        own: Option<&Bathymetry2D>,
        state: &Solution3D,
        idx: usize,
        rate: &mut [f64],
    ) {
        let column = idx * state.n_levels..(idx + 1) * state.n_levels;
        let eta = state.eta.data[idx];
        let depth = eta - self.bathymetry.data[idx];
        let ratio = Self::two_beds(own, depth, eta, idx).exchange;
        // (dry on its own bed, the flow has no speed)
        let load = if ratio > 0.0 { ratio * ratio } else { 1.0 };
        let entry = |e: usize| CageNode {
            give: entries[e].give / load,
            ..entries[e]
        };
        cage_rates(
            entries.len(),
            entry,
            [self.sigma.sigma_w(), self.sigma.d_sigma()],
            depth,
            self.min_column_depth,
            [&state.u[column.clone()], &state.v[column]],
            [state.ubar.data[idx], state.vbar.data[idx]],
            rate,
        );
    }

    /// The range of `state`'s temperature and salinity in the columns that
    /// are not thin and in the thin ones, dry nodes included (see
    /// [`TracerRanges`]).
    pub fn tracer_ranges(&self, state: &Solution3D) -> TracerRanges {
        let nl = state.n_levels;
        // [not thin, thin][T, S]
        let mut seen = [[(f64::INFINITY, f64::NEG_INFINITY); 2]; 2];
        for idx in 0..state.eta.data.len() {
            let kind = &mut seen[usize::from(self.is_thin(state, idx))];
            for (range, field) in kind.iter_mut().zip([&state.temp, &state.salt]) {
                for &x in &field[idx * nl..(idx + 1) * nl] {
                    *range = (range.0.min(x), range.1.max(x));
                }
            }
        }
        let [resolved, thin] = seen.map(|ranges| (ranges[0].0 <= ranges[0].1).then_some(ranges));
        TracerRanges { resolved, thin }
    }

    /// Whether the column at node `idx` (`[element][node]`) is thin.
    #[inline]
    fn is_thin(&self, state: &Solution3D, idx: usize) -> bool {
        state.eta.data[idx] - self.bathymetry.data[idx] < self.min_column_depth
    }

    /// Call `f` with `state`, or with a copy of it whose thin columns have no
    /// velocity: the momentum advection sees them at rest (their momentum is
    /// the 2D module's; a film at the 2D velocity cap would otherwise carry
    /// its speed into the 3D shear), consistently in the stages and in `G`.
    /// The copy holds η, ū, v̄, u, v, and T, S, k and ψ if `tracers`: `f`
    /// must not read the others. No copy where the thin columns
    /// are at rest already (the mode splitter's stage values, see
    /// [`ModeSplitPhysics::mask_stage`]).
    fn with_thin_columns_at_rest<R>(
        &self,
        state: &Solution3D,
        tracers: bool,
        f: impl FnOnce(&Solution3D) -> R,
    ) -> R {
        let nl = state.n_levels;
        let n_columns = state.eta.data.len();
        let moving = |idx: usize| {
            self.is_thin(state, idx)
                && (state.ubar.data[idx] != 0.0
                    || state.vbar.data[idx] != 0.0
                    || state.u[idx * nl..(idx + 1) * nl].iter().any(|&u| u != 0.0)
                    || state.v[idx * nl..(idx + 1) * nl].iter().any(|&v| v != 0.0))
        };
        if !(0..n_columns).any(moving) {
            return f(state);
        }
        let mut guard = self
            .masked_scratch
            .lock()
            .expect("Failed to lock masked_scratch");
        let copy = crate::profiling::start();
        let masked = guard.get_or_insert_with(|| {
            Solution3D::new(state.n_elements, state.n_nodes, state.n_levels)
        });
        // Only the fields the callers read under the mask (the layer
        // transports η, u, v; the advection T, S; the turbulence k, ψ):
        // w, ρ and the eddy coefficients stay stale, and the tracers unless
        // asked for
        masked.eta.copy_from(&state.eta);
        masked.ubar.copy_from(&state.ubar);
        masked.vbar.copy_from(&state.vbar);
        let fields = [
            (&mut masked.u, &state.u),
            (&mut masked.v, &state.v),
            (&mut masked.temp, &state.temp),
            (&mut masked.salt, &state.salt),
            (&mut masked.tke, &state.tke),
            (&mut masked.gls, &state.gls),
        ];
        for (x, y) in fields.into_iter().take(if tracers { 6 } else { 2 }) {
            x.resize(y.len(), 0.0);
            update_with(x, y, |x, y| *x = y);
        }
        for idx in 0..n_columns {
            if self.is_thin(state, idx) {
                masked.u[idx * nl..(idx + 1) * nl].fill(0.0);
                masked.v[idx * nl..(idx + 1) * nl].fill(0.0);
                masked.ubar.data[idx] = 0.0;
                masked.vbar.data[idx] = 0.0;
            }
        }
        crate::profiling::stop("3d: thin-column copy", copy);
        f(masked)
    }

    /// Zero the momentum tendency of thin columns: they carry no shear, and
    /// the splitter adds the depth-mean rate.
    fn zero_thin_momentum(&self, state: &Solution3D, rhs: &mut Solution3D, elements: Blocks) {
        zero_thin_momentum(
            rhs,
            &state.eta.data,
            &self.bathymetry.data,
            self.min_column_depth,
            elements,
        );
    }

    /// Override the boundary tags that are walls for the 3D kernels (untagged
    /// faces are then walls too). Every other boundary is open: its layers
    /// carry the 2D open-boundary flux in the interior's vertical profile,
    /// and the 3D velocity is extrapolated there (see
    /// [`crate::solver::rhs::boundary_3d`]).
    ///
    /// [`Self::new`] already derives the walls from the 2D module's boundary
    /// condition ([`Boundaries3D::matching`]); override only for a condition
    /// that cannot tell (`SWEBoundaryCondition2D::is_wall` is `None`). A tag
    /// the 2D condition treats as a wall must be a wall here.
    pub fn with_wall_tags(
        mut self,
        tags: impl IntoIterator<Item = crate::mesh::BoundaryTag>,
    ) -> Self {
        self.boundaries = Boundaries3D::with_walls(tags);
        self
    }

    /// Override scalar tracer boundary conditions used by the high-level RHS path.
    pub fn with_tracer_boundary_conditions(
        mut self,
        temp_bc: Arc<dyn TracerBoundaryCondition3D>,
        salt_bc: Arc<dyn TracerBoundaryCondition3D>,
    ) -> Self {
        self.temp_bc = temp_bc;
        self.salt_bc = salt_bc;
        self
    }

    /// Set scalar tracer boundary conditions used by the high-level RHS path.
    pub fn set_tracer_boundary_conditions(
        &mut self,
        temp_bc: Arc<dyn TracerBoundaryCondition3D>,
        salt_bc: Arc<dyn TracerBoundaryCondition3D>,
    ) {
        self.temp_bc = temp_bc;
        self.salt_bc = salt_bc;
    }

    /// Override 3D tracer limiter configuration.
    pub fn with_tracer_limiter(mut self, tracer_limiter: TracerLimiter3DConfig) -> Self {
        self.tracer_limiter = tracer_limiter;
        self
    }

    /// Set 3D tracer limiter configuration.
    pub fn set_tracer_limiter(&mut self, tracer_limiter: TracerLimiter3DConfig) {
        self.tracer_limiter = tracer_limiter;
    }

    /// Apply configured 3D tracer limiters and refresh density if tracers changed.
    pub fn apply_tracer_limiters(
        &self,
        state: &mut Solution3D,
        elements: Blocks,
    ) -> TracerLimiter3DStats {
        let limiter = crate::profiling::start();
        let stats = apply_tracer_limiters_3d(
            state,
            &self.mesh,
            &self.ops,
            &self.geom,
            &self.bathymetry,
            &self.sigma,
            &self.tracer_limiter,
            self.min_column_depth,
            elements,
        );
        crate::profiling::stop("3d: tracer limiter", limiter);

        if stats.changed() {
            crate::profiling::scope("3d: density", || {
                self.eos.update_density_on(state, elements)
            });
        }

        stats
    }

    fn rhs_config(&self) -> Rhs3DConfig<'_> {
        Rhs3DConfig {
            mesh: &self.mesh,
            ops: &self.ops,
            geom: &self.geom,
            bathymetry: &self.bathymetry,
            flow_bed: self.barotropic_bathymetry(),
            sigma: &self.sigma,
            coriolis: &self.coriolis,
            temp_bc: &*self.temp_bc,
            salt_bc: &*self.salt_bc,
            boundaries: &self.boundaries,
            exterior: Exterior3D::default(),
            g: self.g,
            rho0: self.rho0,
            min_column_depth: self.min_column_depth,
            subcell_depth: self.subcell_depth(),
            vertical_advection: self.vertical_advection,
            momentum_advection_form: self.momentum_advection_form,
            momentum_vertical_advection: self.momentum_vertical_advection,
            pressure_gradient: self.pressure_gradient_in_use(),
            balanced_reference: match self.pressure_gradient_in_use() {
                PressureGradientForm::SigmaPairs => self.balanced_reference.as_deref(),
                PressureGradientForm::EqualHeights => None,
                PressureGradientForm::ConstantDepth => None,
            },
            // The reference is evaluated (and locked) where a kernel needs it
            reference: None,
            // (written at the slow state alone: `momentum_rhs`)
            mass_flux_head: None,
            metric: self.metric_form(),
            tracer_range: self.tracer_limiter.advection_ranges(),
            elements: Blocks::All(self.mesh.n_elements),
        }
    }

    /// Overwrite `rhs.u` and `rhs.v` with the velocity tendency of the
    /// momentum terms of `state` at time `t` that do not move with the layer
    /// fluxes (baroclinic PGF, Coriolis; see [`compute_momentum_rhs_3d`]; the
    /// horizontal viscosity of the shear; and the nesting's relaxation of
    /// the shear, which has no depth mean), zero in thin columns.
    /// `state.rho` must be current.
    pub fn compute_momentum_rhs_into(&self, state: &Solution3D, t: f64, rhs: &mut Solution3D) {
        self.momentum_rhs(state, StageElements::all(state.n_elements, t), rhs, false);
    }

    /// [`Self::compute_momentum_rhs_into`] on the elements of `on`, each
    /// at its stage time; at a later stage of a step (`stage`) with
    /// [`Self::with_viscosity_once_per_step`], the viscosity's tendency of
    /// the step's start instead of the state's (global steps only).
    fn momentum_rhs(
        &self,
        state: &Solution3D,
        on: StageElements,
        rhs: &mut Solution3D,
        stage: bool,
    ) {
        let elements = on.elements;
        // The reference at this state's levels, on the elements and the
        // neighbours whose columns their faces read
        let mut guard = self
            .reference_fields
            .lock()
            .expect("Failed to lock reference_fields");
        let reference = self.active_reference().map(|profile| {
            let (fields, neighbourhood) = &mut *guard;
            crate::profiling::scope("3d: reference", || {
                let around = neighbourhood.faces(&self.mesh, elements);
                self.fill_reference(fields, profile, state, around)
            });
            &*fields
        });
        let config = Rhs3DConfig {
            elements,
            reference,
            // The head of the barotropic pass's mass flux: the slow state's,
            // frozen over the pass as the slow forcing is
            mass_flux_head: match stage {
                false => self.swe_physics.mass_flux_head.as_deref(),
                true => None,
            },
            ..self.rhs_config()
        };
        crate::profiling::scope("3d: pgf, coriolis", || {
            compute_momentum_rhs_3d(rhs, state, &config)
        });
        drop(guard);
        let viscosity = crate::profiling::start();
        if !self.horizontal_viscosity.is_zero() && self.viscosity_once_per_step {
            assert!(
                elements.is_all(),
                "the viscosity once per step needs global steps (no common step start otherwise)"
            );
            let mut kept = self
                .step_viscosity
                .lock()
                .expect("Failed to lock step_viscosity");
            if !stage {
                let mut guard = self
                    .viscosity_scratch
                    .lock()
                    .expect("Failed to lock viscosity_scratch");
                let scratch = guard.get_or_insert_with(|| {
                    ViscosityScratch3D::new(self.mesh.n_elements, &self.ops)
                });
                let [u, v] = &mut *kept;
                for field in [&mut *u, &mut *v] {
                    field.clear();
                    field.resize(rhs.u.len(), 0.0);
                }
                apply_horizontal_viscosity_3d(
                    u,
                    v,
                    state,
                    self.horizontal_viscosity,
                    &self.mesh,
                    &self.ops,
                    &self.geom,
                    &self.bathymetry,
                    &self.sigma,
                    &self.boundaries,
                    self.min_column_depth,
                    scratch,
                    elements,
                );
            }
            let [u, v] = &*kept;
            update_with(&mut rhs.u, u, |r, x| *r += x);
            update_with(&mut rhs.v, v, |r, x| *r += x);
        } else if !self.horizontal_viscosity.is_zero() {
            let mut guard = self
                .viscosity_scratch
                .lock()
                .expect("Failed to lock viscosity_scratch");
            let scratch = guard
                .get_or_insert_with(|| ViscosityScratch3D::new(self.mesh.n_elements, &self.ops));
            apply_horizontal_viscosity_3d(
                &mut rhs.u,
                &mut rhs.v,
                state,
                self.horizontal_viscosity,
                &self.mesh,
                &self.ops,
                &self.geom,
                &self.bathymetry,
                &self.sigma,
                &self.boundaries,
                self.min_column_depth,
                scratch,
                elements,
            );
        }
        crate::profiling::stop("3d: viscosity", viscosity);
        if let Some(nesting) = &self.nesting {
            nesting
                .columns(
                    state,
                    &self.bathymetry,
                    &self.sigma,
                    on.time,
                    elements,
                    self.min_column_depth,
                )
                .relax_shear(state, &self.sigma, rhs, |idx| self.is_thin(state, idx));
        }
        self.zero_thin_momentum(state, rhs, elements);
    }

    /// The layer transports of `state` corrected to `barotropic`, then the
    /// inventory tendency of the momentum advection added to `rhs.u`, `rhs.v`
    /// (zero in thin columns, which the advection sees at rest) and the tracer
    /// inventory tendencies written to `rhs.temp`, `rhs.salt` (see
    /// [`compute_transport_rhs_3d`]), with the nesting parent's values at
    /// time `t` outside its open faces and its relaxation of the tracers.
    pub fn compute_transport_rhs_into(
        &self,
        state: &Solution3D,
        on: StageElements,
        barotropic: BarotropicFlux,
        rhs: &mut Solution3D,
    ) {
        let elements = on.elements;
        let mut guard = self
            .transport_scratch
            .lock()
            .expect("Failed to lock transport_scratch");
        let transport = &mut *guard;
        self.open_boundary_check
            .call_once(|| self.warn_if_stratified_open_boundaries(state));
        let columns = self.nesting.as_ref().map(|nesting| {
            nesting.columns(
                state,
                &self.bathymetry,
                &self.sigma,
                on.time,
                elements,
                self.min_column_depth,
            )
        });
        let exterior = columns
            .as_ref()
            .map_or_else(Exterior3D::default, |c| c.exterior());
        // Thin columns at rest change no layer transport: theirs are uniform
        // in σ, which the correction to the barotropic transport replaces
        self.with_thin_columns_at_rest(state, true, |state| {
            let layer = crate::profiling::start();
            self.configure_transport(transport);
            transport.compute(
                state,
                Some(barotropic),
                &self.mesh,
                &self.ops,
                &self.geom,
                &self.sigma,
                &self.bathymetry,
                &self.boundaries,
                &exterior,
                self.min_column_depth,
                elements,
            );
            // The stages advect with the explicit part of Ω; the rest is
            // the implicit relaxation's
            if let Some(split) = &self.implicit_vertical_advection {
                self.split_vertical_velocity(
                    split,
                    state,
                    transport,
                    barotropic.euler_dt,
                    elements,
                );
            }
            crate::profiling::stop("3d: layer transports", layer);
            // The reference at this stage's levels
            let mut fields = self
                .reference_fields
                .lock()
                .expect("Failed to lock reference_fields");
            let reference = self.active_reference().map(|profile| {
                let (fields, _) = &mut *fields;
                fields.shore = self.shore_pairing;
                fields.shore_routes = self.shore_routes_in_use();
                fields.shallow_lines = self.shallow_lines();
                crate::profiling::scope("3d: reference", || {
                    fields.fill(
                        profile,
                        |t, s| self.eos.compute_density(t, s, 0.0),
                        |t, s| self.eos.density_partials(t, s),
                        state,
                        &self.bathymetry,
                        &self.sigma,
                        elements,
                    )
                });
                &*fields
            });
            let config = Rhs3DConfig {
                exterior,
                reference,
                elements,
                ..self.rhs_config()
            };
            crate::profiling::scope("3d: advection kernels", || {
                compute_transport_rhs_3d(rhs, state, transport, &config)
            });
            drop(fields);
            // The water no transport carries (the 2D module's own mass
            // sources) at the concentrations and velocities it joins
            let pooled = barotropic.pooled;
            for (out, field) in [
                (&mut rhs.temp, &state.temp),
                (&mut rhs.salt, &state.salt),
                (&mut rhs.u, &state.u),
                (&mut rhs.v, &state.v),
            ] {
                transport.add_volume_sources(
                    out,
                    field,
                    self.sigma.d_sigma(),
                    &self.geom,
                    pooled,
                    elements,
                );
            }
            // The cells the horizontal limiter has little or nothing to bound
            // by, before the rivers bring their water
            if self.tracer_limiter.leaves_lone_cells() {
                crate::profiling::scope("3d: lone cells", || {
                    self.hold_lone_extrema(state, barotropic, rhs, elements)
                });
            }
            crate::profiling::scope("3d: turbulence advection", || {
                self.turbulence_transport_rhs(state, transport, barotropic, rhs, elements)
            });
        });
        // The river water's tracers, with the volume the layer transports
        // gave the layers
        if let Some(rivers) = barotropic.rivers {
            let nn = state.n_nodes;
            let time = on.time;
            rivers.add_tracer_sources(&mut rhs.temp, nn, elements, |r, k| {
                r.temperature.at(time.at(k))
            });
            rivers.add_tracer_sources(&mut rhs.salt, nn, elements, |r, k| {
                r.salinity.at(time.at(k))
            });
        }
        if let Some(columns) = &columns {
            let thin = |idx| self.is_thin(state, idx);
            columns.relax_tracers(state, &self.bathymetry, &self.sigma, rhs, thin);
        }
        self.zero_thin_momentum(state, rhs, elements);
    }

    /// [`crate::solver::rhs::hold_lone_extrema`] on the tracer tendencies as
    /// [`Self::compute_transport_rhs_into`] has them before its rivers' and
    /// its nesting's: a layer thickens by its share of `∂η/∂t`, less what the
    /// rivers bring it, and by the implicit part's share of `Ω`, which these
    /// tendencies leave out.
    fn hold_lone_extrema(
        &self,
        state: &Solution3D,
        barotropic: BarotropicFlux,
        rhs: &mut Solution3D,
        elements: Blocks,
    ) {
        let (nn, nl) = (state.n_nodes, state.n_levels);
        let split = self.implicit_vertical_advection.as_ref().map(|_| {
            self.implicit_split
                .lock()
                .expect("Failed to lock implicit_split")
        });
        let implicit = split.as_deref().map(|split| {
            if split.tracers {
                &split.omega_tracers[..]
            } else {
                &split.omega[..]
            }
        });
        let d_sigma = self.sigma.d_sigma();
        let thickness_rates = |k: usize, i: usize, out: &mut [f64]| {
            let node = k * nn + i;
            out.fill(0.0);
            if let Some(rivers) = barotropic.rivers {
                rivers.add_layer_rates(k, i, out);
            }
            for (l, (rate, &ds)) in out.iter_mut().zip(d_sigma).enumerate() {
                *rate = ds * barotropic.eta_rate[node] - *rate;
                if let Some(omega) = implicit {
                    let bottom = node * (nl + 1) + l;
                    *rate += omega[bottom + 1] - omega[bottom];
                }
            }
        };
        hold_lone_extrema(
            [&mut rhs.temp, &mut rhs.salt],
            state,
            thickness_rates,
            barotropic.euler_dt,
            &self.mesh,
            &self.ops,
            &self.geom,
            &self.sigma,
            &self.bathymetry,
            &self.boundaries,
            self.min_column_depth,
            elements,
        );
    }

    /// Overwrite `rhs.tke` and `rhs.gls` with the inventory tendencies of the
    /// turbulence advected by the w-cells of `transport` (zero without
    /// [`Self::with_turbulence_advection`]); nothing without a prognostic
    /// closure.
    ///
    /// The bed and surface w-points hold the closure's boundary values
    /// (`k = u*²/(c_μ⁰)²` and the length `κ z₀` of the wall itself), which
    /// nothing reads and the closure overwrites every step; they are not
    /// means over the half-layers of their w-cells. The vertical
    /// reconstruction takes them as their interior neighbours' values (zero
    /// gradient, [`apply_w_point_transport_3d`]), so that what flows through
    /// the end layers' centres is the interior's turbulence. Carried in
    /// instead, the surface's centimetre length cut the top interior
    /// w-point's viscosity to the background wherever Ω pointed down, and
    /// decoupled the surface layer from the water below (`profile_3d`: the
    /// wind-driven surface current 0.10 against 0.087 m/s after one step).
    /// Their own tendencies are the closure's to discard.
    fn turbulence_transport_rhs(
        &self,
        state: &Solution3D,
        transport: &LayerTransport,
        barotropic: BarotropicFlux,
        rhs: &mut Solution3D,
        elements: Blocks,
    ) {
        if state.tke.is_empty() {
            return;
        }
        let Some(scheme) = self.turbulence_advection else {
            for_each_block(
                elements,
                [&mut rhs.tke[..], &mut rhs.gls[..]],
                || (),
                |_, _, [tke, gls]| {
                    tke.fill(0.0);
                    gls.fill(0.0);
                },
            );
            return;
        };
        let mut d_sigma_w = self
            .w_cell_d_sigma
            .lock()
            .expect("Failed to lock w_cell_d_sigma");
        d_sigma_w.resize(state.n_levels + 1, 0.0);
        w_cell_thicknesses(transport.d_sigma(), &mut d_sigma_w);
        let (tke, gls) = (&state.tke, &state.gls);
        crate::profiling::scope("turb: kernel", || {
            apply_w_point_transport_3d(
                [
                    AdvectedTracer::new(&mut rhs.tke, tke, &ExtrapolationTracerBC3D),
                    AdvectedTracer::new(&mut rhs.gls, gls, &ExtrapolationTracerBC3D),
                ],
                transport,
                &self.mesh,
                &self.ops,
                &self.geom,
                &self.boundaries,
                scheme,
                elements,
            )
        });
        let sources = crate::profiling::start();
        for (out, field) in [(&mut rhs.tke, tke), (&mut rhs.gls, gls)] {
            // River water brings the column's own turbulence: its volume
            // source must not dilute it; nor the 2D module's
            if let Some(rivers) = barotropic.rivers {
                rivers.add_w_point_sources_at_own_value(out, field, state.n_nodes, elements);
            }
            // Each w-cell averages its two layers' continuity, sources
            // included
            transport.add_volume_sources(
                out,
                field,
                &d_sigma_w,
                &self.geom,
                barotropic.pooled,
                elements,
            );
        }
        crate::profiling::stop("turb: volume sources", sources);
    }

    /// Warn if `state` is stratified and has open 3D faces that no nesting
    /// relaxes (see [`Self::with_nesting`]).
    fn warn_if_stratified_open_boundaries(&self, state: &Solution3D) {
        let nested = |tag| {
            self.nesting
                .as_ref()
                .is_some_and(|n| n.tags().contains(&tag))
        };
        let open_tag = (0..self.mesh.n_elements).find_map(|k| {
            (0..4).find_map(|f| {
                match self
                    .boundaries
                    .exterior(&self.mesh, ElementIndex::new(k), f)
                {
                    crate::solver::rhs::FaceExterior::Open(tag) if !nested(tag) => Some(tag),
                    _ => None,
                }
            })
        });
        let Some(tag) = open_tag else {
            return;
        };
        let nl = state.n_levels;
        let stratified = state.rho.chunks_exact(nl).any(|column| {
            let (lo, hi) = column
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &r| {
                    (lo.min(r), hi.max(r))
                });
            hi - lo > 1e-6 * self.rho0
        });
        if stratified {
            eprintln!(
                "warning: Hydrostatic3D: the open boundary {tag:?} is not nested, and the \
                 water is stratified. Extrapolated open faces let the boundary columns' \
                 stratification run away; relax it with `with_nesting` (a parent model, or \
                 `ReferenceColumns` of the state at rest) and a relaxation band."
            );
        }
    }

    /// Largest surface residual of `Ω` in the last 3D stage before it was
    /// spread over the column (m/s): round-off where the barotropic pass keeps
    /// its nodal identity (see [`LayerTransport::surface_residual`]).
    pub fn last_surface_residual(&self) -> f64 {
        self.transport_scratch
            .lock()
            .expect("Failed to lock transport_scratch")
            .surface_residual
    }

    /// Update density field based on current temperature and salinity.
    pub fn update_density(&self, state: &mut Solution3D) {
        self.eos.update_density(state);
    }

    /// The baroclinic time step at Courant number `cfl` (the barotropic pass
    /// takes its own substeps).
    ///
    /// The explicit 3D terms bound it:
    /// - horizontal advection and internal waves, `cfl·h/(|u| + c₁)/(N+1)²`
    ///   at every node, with `h = 2/(|∇r| + |∇s|)` from the node's metric
    ///   (`√J`, half the side, on a square; the narrow side's scale on an
    ///   elongated element, as in the 2D step), `|u|` the largest layer speed
    ///   of the column and `c₁` its first-mode internal-wave speed, bounded
    ///   from above within a few per cent ([`first_mode_speed_bound`]: the
    ///   Hilbert–Schmidt norm of the vertical mode problem, exact for two
    ///   layers, 2 % above `NH/π` for a constant `N`), unstable jumps counted
    ///   as none, and at least [`Self::MIN_INTERNAL_WAVE_SPEED`]. Measured
    ///   at rest with P2 elements, the internal waves' frequency is about
    ///   `3.6–3.9 c₁/h`, so the SSP-RK(4,3) runs' `cfl = 4` takes 0.73–0.79
    ///   of the scheme's reach along the imaginary axis there;
    /// - vertical advection, `|Ω| Δt/H_z ≤ 1` on every layer (`Ω` from the
    ///   last `post_process`; the limit of upwind, below Akima's ≈ 1.2,
    ///   see [`VerticalAdvection`]), unless the excess is advected implicitly
    ///   ([`Self::with_implicit_vertical_advection`]). Where the tracers'
    ///   vertical scheme carries the routes' climbs with `Ω`
    ///   ([`Self::with_net_vertical_flux`]) the bound holds for their sum as
    ///   well (water that follows a steep level crosses the layers of the
    ///   columns it climbs);
    /// - Coriolis, `|f| Δt ≤ 1` (SSP-RK3 is stable on the imaginary axis up
    ///   to √3, SSP-RK(4,3) up to 2.16);
    /// - with a reference profile ([`Self::with_reference_profile`]), its
    ///   internal waves along sloping σ-levels, `ω ≈ N |∇_σ z|` (imaginary
    ///   too): the flow along a level that crosses the stratification
    ///   displaces it by the level's rise, and the anomaly's pressure
    ///   gradient pushes back. The advection that is the pressure gradient's
    ///   adjoint carries this frequency in full, and the step keeps `ω Δt`
    ///   within [`Self::SLOPING_LEVEL_MARGIN`] of the scheme's reach along
    ///   the imaginary axis ([`SspScheme::imaginary_axis_limit`]) with the
    ///   element's measured frequency
    ///   ([`ReferenceFields::sloping_level_frequency`]); a 285 m cliff over
    ///   500 m under `N = 0.05 s⁻¹` allows SSP-RK3 60 s, not 90 s. With the
    ///   pairs at equal heights ([`PressureGradientForm::EqualHeights`]) the
    ///   frequency is the routes' own ([`ReferenceFields::route_frequency`]),
    ///   a quarter to a third of the direct pairs' in a steep element under
    ///   a thermocline: the same cliff then allows 664 s, and advection sets
    ///   the step. In an
    ///   element with a thin column the flow along the subcell interfaces is
    ///   the barotropic pass's, not the stages': `ω Δt ≤ 1` there, with the
    ///   bound of [`ReferenceFields::sloping_level_rate`] (about three times
    ///   the frequency);
    /// - the horizontal viscosity, by the BR1 spectral radius.
    ///
    /// Thin columns are left to the 2D module (a domain of thin columns
    /// only gets 1 s).
    pub fn compute_dt(&self, state: &Solution3D, cfl: f64) -> f64 {
        self.compute_dt_ssp(state, cfl, SspScheme::Rk3)
    }

    /// The share of the scheme's reach along the imaginary axis
    /// ([`SspScheme::imaginary_axis_limit`]) that the step takes of the
    /// reference's waves along sloping levels: `ω Δt` at most this times
    /// `√3` (SSP-RK3) or 2.156 (SSP-RK(4,3)). The rest is for what the
    /// element's frequency does not count: the splitting from the
    /// barotropic pass, the faces, a nonlinear equation of state, and the
    /// power iteration's approach from below.
    pub const SLOPING_LEVEL_MARGIN: f64 = SLOPING_LEVEL_MARGIN;

    /// The step element `k`'s sloping levels allow `scheme`, with the
    /// depth-mean flow on `flow_bed` ([`Self::barotropic_bathymetry`]) and
    /// given the bound `rate` on their frequency
    /// ([`ReferenceFields::sloping_level_rate`]): with the measured
    /// frequency if the bound comes within [`SLOPING_LEVEL_SLACK`] of the
    /// step `needed` of it (the step the other bounds allow), with the
    /// bound itself otherwise (a shorter step than the element allows, and
    /// longer than `needed`; [`sloping_level_step_unmeasured`]). `scratch`
    /// holds [`SLOPING_SCRATCH`] numbers per node and level.
    ///
    /// With the pairs at equal heights the measured frequency is the
    /// routes' ([`ReferenceFields::route_frequency`]). The bound `rate` is
    /// the direct pairs' and still decides whether to measure: the routes'
    /// frequency is at most 1.3 times it (1.12 measured; the gate
    /// `the_route_frequency_is_the_routes_operators`), within
    /// [`SLOPING_LEVEL_SLACK`].
    #[allow(clippy::too_many_arguments)]
    fn sloping_level_step(
        &self,
        state: &Solution3D,
        k: usize,
        reference: &ReferenceFields,
        flow_bed: Option<&Bathymetry2D>,
        rate: f64,
        scheme: SspScheme,
        needed: f64,
        scratch: &mut [f64],
    ) -> f64 {
        // An element on the subcells (a thin column, or one under twice the
        // thin depth): the barotropic pass's flow, on the bound
        let nn = state.n_nodes;
        let own = &flow_bed.unwrap_or(&self.bathymetry).data;
        let depth = |i: usize| state.eta.data[k * nn + i] - own[k * nn + i];
        let any_thin = (0..nn).any(|i| self.is_thin(state, k * nn + i))
            || on_subcells((0..nn).map(depth), self.subcell_depth());
        let limit = sloping_level_limit(scheme);
        if let Some(dt) = sloping_level_step_unmeasured(rate, any_thin, limit, needed) {
            return dt;
        }
        // The operator the element's layers run: the pairs' routes with
        // the pairs at equal heights, the direct pairs otherwise
        let frequency = if self.pressure_gradient_in_use() == PressureGradientForm::EqualHeights {
            reference.route_frequency(
                state,
                &self.ops,
                &self.geom,
                &self.bathymetry,
                flow_bed,
                &self.sigma,
                self.g / self.rho0,
                self.min_column_depth,
                self.subcell_depth(),
                self.metric_form(),
                k,
                scratch,
            )
        } else {
            reference.sloping_level_frequency(
                state,
                &self.ops,
                &self.geom,
                &self.bathymetry,
                flow_bed,
                &self.sigma,
                self.g / self.rho0,
                self.min_column_depth,
                self.subcell_depth(),
                self.metric_form(),
                k,
                scratch,
            )
        }
        .expect("not on the subcells");
        limit / frequency
    }

    /// Every element's sloping levels as the step's bounds see them, for
    /// diagnostics: the bound on the direct pairs' frequency
    /// ([`ReferenceFields::sloping_level_rate`]), that frequency measured
    /// ([`ReferenceFields::sloping_level_frequency`]) and the routes' own
    /// ([`ReferenceFields::route_frequency`]), each in 1/s; the two measured
    /// ones are `None` in an element on the subcells. Empty without a
    /// reference.
    pub fn sloping_frequencies(&self, state: &Solution3D) -> Vec<SlopingFrequencies> {
        let per_element = state.n_nodes * state.n_levels;
        let mut scratch = vec![0.0; SLOPING_SCRATCH * per_element];
        let flow_bed = self.barotropic_bathymetry();
        self.with_reference_fields(state, |reference| {
            let Some(reference) = reference else {
                return Vec::new();
            };
            (0..self.mesh.n_elements)
                .map(|k| {
                    let buoyancy = self.g / self.rho0;
                    let (thin, subcell) = (self.min_column_depth, self.subcell_depth());
                    let metric = self.metric_form();
                    SlopingFrequencies {
                        bound: reference.sloping_level_rate(
                            state,
                            &self.mesh,
                            &self.ops,
                            &self.geom,
                            &self.bathymetry,
                            flow_bed,
                            &self.sigma,
                            buoyancy,
                            thin,
                            subcell,
                            metric,
                            k,
                            &mut scratch,
                        ),
                        pairs: reference.sloping_level_frequency(
                            state,
                            &self.ops,
                            &self.geom,
                            &self.bathymetry,
                            flow_bed,
                            &self.sigma,
                            buoyancy,
                            thin,
                            subcell,
                            metric,
                            k,
                            &mut scratch,
                        ),
                        routes: reference.route_frequency(
                            state,
                            &self.ops,
                            &self.geom,
                            &self.bathymetry,
                            flow_bed,
                            &self.sigma,
                            buoyancy,
                            thin,
                            subcell,
                            metric,
                            k,
                            &mut scratch,
                        ),
                    }
                })
                .collect()
        })
    }

    /// [`Self::compute_dt`] for 3D stages of the SSP scheme `scheme`: the
    /// vertical advection's bound is a forward-Euler one (the stages'
    /// upwind-limited reconstruction), so it holds for the scheme's SSP
    /// coefficient times its step
    /// ([`SspScheme::ssp_coefficient`]: 1 for SSP-RK3, 2 for SSP-RK(4,3)),
    /// and the sloping levels' is the scheme's reach along the imaginary
    /// axis. `cfl` sets the horizontal one, which is linear in the DG
    /// elements and a forward-Euler (positivity) bound in the subcell
    /// elements: raise it with the scheme (see
    /// `ModeSplitIntegrator::with_baroclinic_scheme`).
    pub fn compute_dt_ssp(&self, state: &Solution3D, cfl: f64, scheme: SspScheme) -> f64 {
        self.step_of(self.time_step_limits(state, cfl, scheme), scheme)
    }

    /// The step of `limits` in `scheme` ([`TimeStepLimits::step`]),
    /// recorded as the last ([`Self::last_time_step_limits`]): a device
    /// that computes the limits itself takes its step here.
    pub fn step_of(&self, limits: TimeStepLimits, scheme: SspScheme) -> f64 {
        *self
            .last_time_step_limits
            .lock()
            .expect("Failed to lock last_time_step_limits") = Some(limits);
        limits.step(self.implicit_vertical_advection.is_none(), scheme)
    }

    /// The bounds of the last [`Self::compute_dt`] (see
    /// [`Self::time_step_limits`]), if any.
    pub fn last_time_step_limits(&self) -> Option<TimeStepLimits> {
        *self
            .last_time_step_limits
            .lock()
            .expect("Failed to lock last_time_step_limits")
    }

    /// Element `k`'s rates of [`Self::compute_dt`]: the largest
    /// `(|u| + c₁)/h` and `|Ω|/H_z` over its nodes that are not thin, and
    /// what makes up the first at the node that sets it. `flow_bed`: the
    /// depth-mean flow's ([`Self::barotropic_bathymetry`]). `net_vertical`
    /// (`[element]`, or empty): the rates of the water the tracers' vertical
    /// scheme carries with the routes' climbs in it
    /// ([`Self::with_net_vertical_flux`]), which the vertical rate is at
    /// least.
    fn element_rates(
        &self,
        state: &Solution3D,
        k: usize,
        reference: Option<&ReferenceFields>,
        flow_bed: Option<&Bathymetry2D>,
        net_vertical: &[f64],
        scratch: &mut [f64],
    ) -> ElementRates {
        let (nn, nl) = (state.n_nodes, state.n_levels);
        let d_sigma = self.sigma.d_sigma();
        let sloping_levels = reference.map_or(0.0, |fields| {
            fields.sloping_level_rate(
                state,
                &self.mesh,
                &self.ops,
                &self.geom,
                &self.bathymetry,
                flow_bed,
                &self.sigma,
                self.g / self.rho0,
                self.min_column_depth,
                self.subcell_depth(),
                self.metric_form(),
                k,
                scratch,
            )
        });
        let column = |i: usize| {
            let idx = k * nn + i;
            // Thin films are the 2D module's (and its own CFL's) business
            if self.is_thin(state, idx) {
                return None;
            }
            let layers = idx * nl..(idx + 1) * nl;
            let eta = state.eta.data[idx];
            let depth = eta - self.bathymetry.data[idx];
            Some(ColumnState {
                depth,
                exchange: Self::two_beds(flow_bed, depth, eta, idx).exchange,
                u: &state.u[layers.clone()],
                v: &state.v[layers.clone()],
                w: &state.w[layers.clone()],
                rho: &state.rho[layers],
                inverse_length: inverse_length(&self.geom, k, i),
            })
        };
        let rates = element_column_rates(nn, d_sigma, self.g, self.rho0, column);
        ElementRates {
            sloping_levels,
            vertical: rates
                .vertical
                .max(net_vertical.get(k).copied().unwrap_or(0.0)),
            ..rates
        }
    }

    /// The vertical Courant number (on the forward-Euler step) up to which an
    /// element's local time step lets the implicit vertical advection take
    /// the excess ([`Self::element_steps_into`]). Global steps reach 7 at
    /// most on the Kattholmen tide; on its local steps, uncapped, a 2.4 m
    /// deep sound at 3 m/s on a 13–26 s substep (vertical Courant numbers
    /// of 30–60) blew up within one to four coarse steps, explicit vertical
    /// advection or a cap of 4 or 8 held (9 → 9.5 h, 2026-11-03).
    pub const LOCAL_STEP_IMPLICIT_COURANT: f64 = 4.0;

    /// Every element's own step under the bounds of [`Self::compute_dt_ssp`]
    /// for an SSP scheme of coefficient `ssp` at Courant number `cfl`, into
    /// `out` (`[element]`; their least is [`Self::compute_dt_ssp`]'s step):
    /// horizontal advection and internal waves, Coriolis, the horizontal
    /// viscosity (with its face neighbours' `ν`, which BR1 couples in), and
    /// the vertical advection (where its excess is implicit, at
    /// [`Self::LOCAL_STEP_IMPLICIT_COURANT`] times its explicit bound, which
    /// [`Self::compute_dt_ssp`] does not apply). The advective bound is
    /// the least over the element and its face neighbours, as the 2D
    /// module's local steps take theirs: the upwind fluxes bring the
    /// neighbours' waves in (on the Kattholmen mesh a slow element beside a
    /// 3 m/s sound, on its own bound, blew the tide up within four coarse
    /// steps). Infinite for an element of thin columns only with no wet
    /// neighbour, which no 3D bound limits.
    ///
    /// Returns the longest step from one slow forcing to the next
    /// ([`TimeStepLimits::slow_forcing`]), the coarse step's bound: it holds
    /// the whole mesh to the element that needs it most, whatever levels the
    /// elements take.
    pub fn element_steps_into(
        &self,
        state: &Solution3D,
        cfl: f64,
        scheme: SspScheme,
        out: &mut [f64],
    ) -> f64 {
        let ne = self.mesh.n_elements;
        assert_eq!(out.len(), ne, "one step per element");
        let order_factor = (self.ops.order as f64 + 1.0).powi(2);
        let explicit_vertical = self.implicit_vertical_advection.is_none();
        let ssp = scheme.ssp_coefficient();
        // Each element's rates once: its advective bound, and its vertical
        // rate for the pass below
        let (mut vertical, mut sloping_levels) = (vec![0.0; ne], vec![0.0; ne]);
        let mut shear = 0.0_f64;
        let scratch = SLOPING_SCRATCH * state.n_nodes * state.n_levels;
        let net_vertical = self.net_vertical_rates_at(state);
        let net_vertical: &[f64] = &net_vertical;
        let flow_bed = self.barotropic_bathymetry();
        self.with_reference_fields(state, |reference| {
            shear = reduce_blocks(
                ne,
                [&mut out[..], &mut vertical[..], &mut sloping_levels[..]],
                || vec![0.0; scratch],
                |scratch, k, [dt, vertical, sloping_levels]| {
                    let rates =
                        self.element_rates(state, k, reference, flow_bed, net_vertical, scratch);
                    dt[0] = cfl / rates.wave / order_factor;
                    vertical[0] = rates.vertical;
                    sloping_levels[0] = rates.sloping_levels;
                    rates.shear
                },
                || 0.0,
                f64::max,
            );
            // The advective bound over the face neighbours too, then the
            // element's own others
            let own = out.to_vec();
            for_each_block(
                ne,
                [&mut out[..]],
                || vec![0.0; scratch],
                |scratch, k, [dt]| {
                    let el = ElementIndex::new(k);
                    let mut bound = (0..4)
                        .filter_map(|face| self.mesh.neighbor(el, face))
                        .map(|nb| own[nb.element])
                        .fold(own[k], f64::min);
                    let f = self
                        .mesh
                        .element_vertices(el)
                        .iter()
                        .map(|&[_, y]| self.coriolis.f_at(y).abs())
                        .fold(0.0, f64::max);
                    // The vertical advection's Courant number: one where it
                    // is explicit, a few where its excess is implicit
                    let courant = if explicit_vertical {
                        1.0
                    } else {
                        Self::LOCAL_STEP_IMPLICIT_COURANT
                    };
                    bound = bound.min(1.0 / f).min(courant * ssp * (1.0 / vertical[k]));
                    if let Some(reference) = reference {
                        let rate = sloping_levels[k];
                        bound = bound.min(self.sloping_level_step(
                            state, k, reference, flow_bed, rate, scheme, bound, scratch,
                        ));
                    }
                    dt[0] = bound;
                },
            );
        });
        if !self.horizontal_viscosity.is_zero() {
            self.viscous_element_steps_into(state, cfl, out);
        }
        slow_forcing_limit(self.ops.order) / shear
    }

    /// Every element's step `out` bounded by its explicit horizontal
    /// viscosity at Courant number `cfl` (with its face neighbours' `ν`,
    /// which BR1 couples in).
    fn viscous_element_steps_into(&self, state: &Solution3D, cfl: f64, out: &mut [f64]) {
        let ne = self.mesh.n_elements;
        let mut guard = self
            .viscosity_scratch
            .lock()
            .expect("Failed to lock viscosity_scratch");
        let scratch =
            guard.get_or_insert_with(|| ViscosityScratch3D::new(self.mesh.n_elements, &self.ops));
        let mut largest = vec![0.0; ne];
        largest_horizontal_viscosity_3d(
            &mut largest,
            state,
            self.horizontal_viscosity,
            &self.mesh,
            &self.ops,
            &self.geom,
            &self.bathymetry,
            &self.sigma,
            &self.boundaries,
            self.min_column_depth,
            scratch,
        );
        for (k, dt) in out.iter_mut().enumerate() {
            let nu = (0..4)
                .filter_map(|face| self.mesh.neighbor(ElementIndex::new(k), face))
                .map(|nb| largest[nb.element])
                .fold(largest[k], f64::max);
            let viscous = element_dt_viscous_swe_2d(
                &self.mesh,
                &self.ops,
                &self.geom,
                nu,
                self.ops.order,
                cfl,
                k,
            );
            *dt = dt.min(viscous);
        }
    }

    /// Every element's own step from horizontal advection and internal
    /// waves at Courant number `cfl` (the bound of [`Self::compute_dt`] that
    /// usually sets it; infinite for an element of thin columns only), with
    /// what sets it: the layer speed `|u|`, `c₁`, the length `h` and the
    /// depth of the node that binds.
    pub fn element_advection_steps(&self, state: &Solution3D, cfl: f64) -> Vec<ElementStep> {
        let order_factor = (self.ops.order as f64 + 1.0).powi(2);
        (0..self.mesh.n_elements)
            .map(|k| {
                let r = self.element_rates(state, k, None, None, &[], &mut []);
                ElementStep {
                    dt: cfl / r.wave / order_factor,
                    speed: r.speed,
                    c1: r.c1,
                    length: r.length,
                    depth: r.depth,
                }
            })
            .collect()
    }

    /// Each bound of [`Self::compute_dt_ssp`] at Courant number `cfl` for
    /// 3D stages of `scheme`, and the element that sets it: horizontal
    /// advection and internal waves, vertical advection (the forward-Euler
    /// bound; reported also where it is implicit, when
    /// [`Self::compute_dt_ssp`] does not apply it), Coriolis, the
    /// reference's waves along sloping levels as `scheme` takes them, and
    /// the horizontal viscosity. A bound nothing sets is infinite.
    pub fn time_step_limits(
        &self,
        state: &Solution3D,
        cfl: f64,
        scheme: SspScheme,
    ) -> TimeStepLimits {
        let (ne, scratch) = (
            self.mesh.n_elements,
            SLOPING_SCRATCH * state.n_nodes * state.n_levels,
        );
        // Every element's bound on its sloping levels' frequency, for the
        // pass that measures the ones that could set the step
        let mut sloping_rates = vec![0.0; ne];
        let net_vertical = self.net_vertical_rates_at(state);
        let net_vertical: &[f64] = &net_vertical;
        let flow_bed = self.barotropic_bathymetry();
        let slow_limit = slow_forcing_limit(self.ops.order);
        let limits = self.with_reference_fields(state, |reference| {
            reduce_blocks(
                ne,
                [&mut sloping_rates[..]],
                || vec![0.0; scratch],
                |scratch, k, [sloping_rate]| {
                    let ElementRates {
                        wave: wave_rate,
                        vertical: vertical_rate,
                        sloping_levels,
                        shear,
                        ..
                    } = self.element_rates(state, k, reference, flow_bed, net_vertical, scratch);
                    sloping_rate[0] = sloping_levels;
                    let f = self
                        .mesh
                        .element_vertices(ElementIndex::new(k))
                        .iter()
                        .map(|&[_, y]| self.coriolis.f_at(y).abs())
                        .fold(0.0, f64::max);
                    let bound = |dt: f64| TimeStepLimit { dt, element: k };
                    [
                        bound(cfl / wave_rate / (self.ops.order as f64 + 1.0).powi(2)),
                        bound(1.0 / vertical_rate),
                        bound(1.0 / f),
                        bound(slow_limit / shear),
                    ]
                },
                || [TimeStepLimit::NONE; 4],
                |a, b| [0, 1, 2, 3].map(|j| a[j].min(b[j])),
            )
        });
        let [advection, vertical, coriolis, slow_forcing] = limits;

        // The horizontal viscosity, explicit in the SSP stages: BR1
        // couples an element to its face neighbours' gradients, so each
        // element is bounded by the largest ν of its own and theirs
        let mut viscosity = TimeStepLimit::NONE;
        if !self.horizontal_viscosity.is_zero() {
            let mut guard = self
                .viscosity_scratch
                .lock()
                .expect("Failed to lock viscosity_scratch");
            let scratch = guard
                .get_or_insert_with(|| ViscosityScratch3D::new(self.mesh.n_elements, &self.ops));
            let mut largest = vec![0.0; self.mesh.n_elements];
            largest_horizontal_viscosity_3d(
                &mut largest,
                state,
                self.horizontal_viscosity,
                &self.mesh,
                &self.ops,
                &self.geom,
                &self.bathymetry,
                &self.sigma,
                &self.boundaries,
                self.min_column_depth,
                scratch,
            );
            for k in 0..self.mesh.n_elements {
                let nu = (0..4)
                    .filter_map(|face| self.mesh.neighbor(ElementIndex::new(k), face))
                    .map(|nb| largest[nb.element])
                    .fold(largest[k], f64::max);
                let dt = viscous_dt(
                    nu,
                    viscous_metric(&self.mesh, &self.ops, &self.geom, k),
                    self.ops.order,
                    cfl,
                );
                viscosity = viscosity.min(TimeStepLimit { dt, element: k });
            }
        }

        // The sloping levels, against the step the others allow
        let mut limits = TimeStepLimits {
            advection,
            vertical,
            coriolis,
            sloping_levels: TimeStepLimit::NONE,
            viscosity,
            slow_forcing,
        };
        let needed = limits.needed(self.implicit_vertical_advection.is_none(), scheme);
        limits.sloping_levels = self.with_reference_fields(state, |reference| {
            let Some(reference) = reference else {
                return TimeStepLimit::NONE;
            };
            reduce_blocks::<f64, _, _, 0>(
                ne,
                [],
                || vec![0.0; scratch],
                |scratch, k, []| TimeStepLimit {
                    dt: self.sloping_level_step(
                        state,
                        k,
                        reference,
                        flow_bed,
                        sloping_rates[k],
                        scheme,
                        needed,
                        scratch,
                    ),
                    element: k,
                },
                || TimeStepLimit::NONE,
                TimeStepLimit::min,
            )
        });
        limits
    }

    /// The end state of a step: its tracers limited (the mode splitter's
    /// last stage leaves them to this, after the vertical terms), their
    /// density, and `Ω` for output ([`Self::update_vertical_velocity`]).
    pub fn post_process(&self, state: &mut Solution3D) {
        let all = Blocks::All(state.n_elements);
        if !self.apply_tracer_limiters(state, all).changed() {
            self.update_density(state);
        }

        crate::profiling::scope("post: omega", || self.update_vertical_velocity(state));
    }

    /// Write `Ω` (m/s) at the layer centres to `state.w`, for output: the
    /// mean of the two bounding σ-surfaces, from the state's own layer
    /// transports ([`LayerTransport::compute`] without a barotropic flux, thin
    /// columns at rest as in the stages). Their column sum is `Dū`, which
    /// after a mode-split step is the filtered barotropic transport, and `Ω`
    /// closes with the free-surface rate its divergence implies.
    ///
    /// The same transports advect the momentum of `G` at the start of the
    /// next step ([`ModeSplitPhysics::slow_forcing_into`]): that advection is
    /// kept for it, and taken again only if the state's velocities or
    /// free surface have changed in between. The physics' configuration
    /// (bed, minimum column depth, boundaries, advection forms) must not
    /// change between the two.
    pub fn update_vertical_velocity(&self, state: &mut Solution3D) {
        let mut guard = self
            .slow_forcing_scratch
            .lock()
            .expect("Failed to lock slow_forcing_scratch");
        let scratch = guard.get_or_insert_with(|| {
            SlowForcingScratch::new(state.n_elements, &self.ops, state.n_levels)
        });
        let mut transport_guard = self
            .transport_scratch
            .lock()
            .expect("Failed to lock transport_scratch");
        let transport = &mut *transport_guard;
        self.layer_advection(state, transport, scratch);
        let (ne, nl) = (state.n_elements, state.n_levels);
        // The water the tracers' vertical scheme carries where the routes'
        // climbs are in it: its rates, for the step's bound
        let mut rates = self
            .net_vertical_rates
            .lock()
            .expect("Failed to lock net_vertical_rates");
        rates.clear();
        if transport.net_vertical_flux && transport.equal_heights {
            rates.resize(ne, 0.0);
            self.net_vertical_rates_of(state, transport, &mut rates);
        }
        drop(rates);
        let omega: &[f64] = &transport.omega;
        let len = omega.len() / ne.max(1);
        for_each_block(
            ne,
            [&mut state.w[..]],
            || (),
            |_, k, [w]| {
                let omega = &omega[k * len..(k + 1) * len];
                for (w_col, omega_col) in w.chunks_exact_mut(nl).zip(omega.chunks_exact(nl + 1)) {
                    for (l, w) in w_col.iter_mut().enumerate() {
                        *w = 0.5 * (omega_col[l] + omega_col[l + 1]);
                    }
                }
            },
        );
    }

    /// This model's switches of the layers' transports: the metric's form,
    /// the routes ([`PressureGradientForm::EqualHeights`]: the tracers along
    /// the force's), a thin column's interfaces and the climbs' place.
    fn configure_transport(&self, transport: &mut LayerTransport) {
        transport.metric = self.metric_form();
        transport.equal_heights =
            self.pressure_gradient_in_use() == PressureGradientForm::EqualHeights;
        transport.thin_at_heights = self.thin_interfaces_at_heights;
        transport.shore_routes = self.shore_routes_in_use();
        transport.net_vertical_flux = self.net_vertical_flux;
    }

    /// Whether a shore element's own interfaces take the routes
    /// ([`Self::with_shore_routes`], with the pairs' routes in use and
    /// their climbs in the tracers' vertical scheme: at central values the
    /// shore routes' climbs, at Courant numbers far over one, would be in
    /// no bound and in no split).
    pub fn shore_routes_in_use(&self) -> bool {
        self.shore_routes
            && self.net_vertical_flux
            && self.pressure_gradient_in_use() == PressureGradientForm::EqualHeights
    }

    /// [`Self::net_vertical_rates`] for the step's bound at `state`, taken
    /// from it first where the model keeps none: before a run's first step
    /// and after a resume ([`Self::forget_net_vertical_rates`]; a restart
    /// holds `w`, which is `Ω`'s bound, and not the climbs' rates). The
    /// transports are the state's own, as [`Self::update_vertical_velocity`]
    /// takes them, so a resumed run's first step is the stopped run's.
    fn net_vertical_rates_at(&self, state: &Solution3D) -> std::sync::MutexGuard<'_, Vec<f64>> {
        let lock = || {
            self.net_vertical_rates
                .lock()
                .expect("Failed to lock net_vertical_rates")
        };
        let needed = self.net_vertical_flux
            && self.pressure_gradient_in_use() == PressureGradientForm::EqualHeights;
        if !needed || !lock().is_empty() {
            return lock();
        }
        // (the transports before the rates, as `update_vertical_velocity`
        // locks them)
        let mut transport = self
            .transport_scratch
            .lock()
            .expect("Failed to lock transport_scratch");
        self.with_thin_columns_at_rest(state, false, |state| {
            self.configure_transport(&mut transport);
            transport.compute(
                state,
                None,
                &self.mesh,
                &self.ops,
                &self.geom,
                &self.sigma,
                &self.bathymetry,
                &self.boundaries,
                &Exterior3D::default(),
                self.min_column_depth,
                Blocks::All(state.n_elements),
            );
        });
        let mut rates = lock();
        rates.resize(state.n_elements, 0.0);
        self.net_vertical_rates_of(state, &transport, &mut rates);
        rates
    }

    /// [`LayerTransport::net_vertical_rates_into`] of `state`'s own
    /// transports `transport`.
    fn net_vertical_rates_of(
        &self,
        state: &Solution3D,
        transport: &LayerTransport,
        rates: &mut [f64],
    ) {
        let (eta, bed) = (&state.eta.data, &self.bathymetry.data);
        let own = &self
            .barotropic_bathymetry()
            .unwrap_or(&self.bathymetry)
            .data;
        transport.net_vertical_rates_into(
            &self.ops,
            &self.geom,
            |idx| eta[idx] - bed[idx],
            |idx| eta[idx] - own[idx],
            self.subcell_depth(),
            rates,
        );
    }

    /// Drop the rates of [`Self::net_vertical_rates`]: the next bound of the
    /// step takes them from its state (a resume, whose state is not the one
    /// they were taken at).
    pub fn forget_net_vertical_rates(&self) {
        self.net_vertical_rates
            .lock()
            .expect("Failed to lock net_vertical_rates")
            .clear();
    }

    /// `Σ_l A_l(u)` of `state` into `scratch` (the columns advected with
    /// their own layer transports, thin columns at rest as in the stages),
    /// and the transports, without a barotropic flux, into `transport`.
    fn layer_advection(
        &self,
        state: &Solution3D,
        transport: &mut LayerTransport,
        scratch: &mut SlowForcingScratch,
    ) {
        let SlowForcingScratch {
            advection_u,
            advection_v,
            upwinding,
            advection_of,
            ..
        } = scratch;
        self.with_thin_columns_at_rest(state, false, |state| {
            self.configure_transport(transport);
            transport.compute(
                state,
                None,
                &self.mesh,
                &self.ops,
                &self.geom,
                &self.sigma,
                &self.bathymetry,
                &self.boundaries,
                &Exterior3D::default(),
                self.min_column_depth,
                Blocks::All(state.n_elements),
            );
            advection_u.fill(0.0);
            advection_v.fill(0.0);
            apply_momentum_transport_3d(
                advection_u,
                advection_v,
                &state.u,
                &state.v,
                transport,
                &self.mesh,
                &self.ops,
                &self.geom,
                &self.boundaries,
                None,
                self.momentum_advection_form,
                self.momentum_vertical_advection,
                Blocks::All(state.n_elements),
            );
            layer_upwinding(
                transport,
                [&state.u, &state.v],
                self.barotropic_bathymetry().map(|_| self.sigma.d_sigma()),
                &self.mesh,
                &self.ops,
                upwinding,
            );
        });
        *advection_of = Some(flow_fingerprint(state));
    }
}

impl<EOS, MIX, BC> Hydrostatic3D<EOS, MIX, BC>
where
    EOS: EquationOfState,
    MIX: VerticalMixing,
    BC: SWEBoundaryCondition2D,
{
    /// The depth (m) below which a column puts its element on the 2D
    /// kernel's subcells (`SWE2DRhsConfig::subcells`: in a 3D model
    /// [`Self::SUBCELL_DEPTH_RATIO`] thin depths; `f64::NEG_INFINITY` if the
    /// 2D module has no subcells). Such an element moves its layers through
    /// the subcell interfaces, a column of it thin or not, so the force goes
    /// along those and not the pairs of its nodes, and the step's bound is
    /// theirs
    /// ([`crate::solver::rhs::subcells::on_subcells`]).
    pub fn subcell_depth(&self) -> f64 {
        self.swe_physics
            .rhs_config()
            .subcells()
            .map_or(f64::NEG_INFINITY, |(depth, _)| depth)
    }

    /// The bed of the depth-mean flow, the 2D module's, where it is not the
    /// layers' ([`Self::bathymetry`]); `None` where the two are one. The
    /// module docs of [`crate::time::mode_split`], "Two beds", say what the
    /// pair shares.
    pub fn barotropic_bathymetry(&self) -> Option<&Bathymetry2D> {
        let own = self.swe_physics.bathymetry.as_deref()?;
        let one = std::ptr::eq(own, &*self.bathymetry) || own.data == self.bathymetry.data;
        (!one).then_some(own)
    }

    /// [`domain_fingerprint_3d`] of this physics' mesh, beds and levels:
    /// what a restart holds and has to match.
    pub fn domain_fingerprint(&self) -> u64 {
        domain_fingerprint_3d(
            &self.mesh,
            &self.bathymetry.data,
            self.barotropic_bathymetry().map(|b| &b.data[..]),
            &self.sigma,
        )
    }
}

impl<EOS, MIX, BC> ModeSplitPhysics for Hydrostatic3D<EOS, MIX, BC>
where
    EOS: EquationOfState,
    MIX: VerticalMixing,
    SWEPhysics2D<BC>: PhysicsModule<SWESolution2D>,
    BC: Clone + Send + Sync + SWEBoundaryCondition2D,
{
    type Barotropic = SWEPhysics2D<BC>;

    fn barotropic(&self) -> &SWEPhysics2D<BC> {
        &self.swe_physics
    }

    fn sigma(&self) -> &SigmaGrid {
        &self.sigma
    }

    fn bathymetry(&self) -> &Bathymetry2D {
        &self.bathymetry
    }

    fn barotropic_bathymetry(&self) -> Option<&Bathymetry2D> {
        self.barotropic_bathymetry()
    }

    fn rivers(&self) -> Option<&RiverSources> {
        self.rivers.as_deref()
    }

    fn momentum_rhs_into(&self, state: &Solution3D, t: f64, out: &mut Solution3D) {
        self.compute_momentum_rhs_into(state, t, out);
    }

    fn stage_momentum_rhs_into(
        &self,
        state: &Solution3D,
        stage: StageElements,
        out: &mut Solution3D,
    ) {
        self.momentum_rhs(state, stage, out, true);
    }

    fn transport_rhs_into(
        &self,
        state: &Solution3D,
        stage: StageElements,
        barotropic: BarotropicFlux,
        out: &mut Solution3D,
    ) {
        self.compute_transport_rhs_into(state, stage, barotropic, out);
    }

    /// `G = D·⟨R_PGF+Cor(u)⟩ + Σ_l A_l(u) − A(ū) − D·R_Cor(ū) + (τ_s − τ_b)/ρ₀
    /// − r·(u_b − ū)`, zero in thin columns (see the module docs), with the
    /// surface stress at `t`, less the share of the layers' upwinding in
    /// `Σ_l A_l(u) − A(ū)` that a step `dt` cannot carry
    /// ([`relieve_mean_flow_damping`]).
    fn slow_forcing_into(
        &self,
        state: &Solution3D,
        rhs: &Solution3D,
        t: f64,
        dt: f64,
        g: &mut SWESolution2D,
    ) {
        let (ne, nn, nl) = (state.n_elements, state.n_nodes, state.n_levels);
        let mut guard = self
            .slow_forcing_scratch
            .lock()
            .expect("Failed to lock slow_forcing_scratch");
        let scratch = guard.get_or_insert_with(|| SlowForcingScratch::new(ne, &self.ops, nl));
        let mut transport_guard = self
            .transport_scratch
            .lock()
            .expect("Failed to lock transport_scratch");
        let transport = &mut *transport_guard;
        // Σ_l A_l(u), unless the last `update_vertical_velocity` left this
        // state's
        if scratch.advection_of != Some(flow_fingerprint(state)) {
            self.layer_advection(state, transport, scratch);
        }
        let SlowForcingScratch {
            advection_u,
            advection_v,
            upwinding,
            bar,
            bar_rhs,
            bar_transport,
            bar_sigma,
            ..
        } = scratch;

        // A(ū) + D·R_Cor(ū): the mean flow as one layer, thin columns at rest
        bar.eta.copy_from(&state.eta);
        for (idx, (u, v)) in bar.u.iter_mut().zip(&mut bar.v).enumerate() {
            (*u, *v) = if self.is_thin(state, idx) {
                (0.0, 0.0)
            } else {
                (state.ubar.data[idx], state.vbar.data[idx])
            };
        }
        bar_transport.metric = self.metric_form();
        bar_transport.compute(
            bar,
            None,
            &self.mesh,
            &self.ops,
            &self.geom,
            bar_sigma,
            &self.bathymetry,
            &self.boundaries,
            &Exterior3D::default(),
            self.min_column_depth,
            Blocks::All(ne),
        );
        bar_rhs.u.fill(0.0);
        bar_rhs.v.fill(0.0);
        apply_coriolis_3d(
            bar_rhs,
            bar,
            &self.mesh,
            &self.ops,
            &self.coriolis,
            Blocks::All(ne),
        );
        for ((u, v), (&eta, &b)) in bar_rhs
            .u
            .iter_mut()
            .zip(&mut bar_rhs.v)
            .zip(state.eta.data.iter().zip(&self.bathymetry.data))
        {
            *u *= eta - b;
            *v *= eta - b;
        }
        apply_momentum_transport_3d(
            &mut bar_rhs.u,
            &mut bar_rhs.v,
            &bar.u,
            &bar.v,
            bar_transport,
            &self.mesh,
            &self.ops,
            &self.geom,
            &self.boundaries,
            None,
            self.momentum_advection_form,
            self.momentum_vertical_advection,
            Blocks::All(ne),
        );

        let [tau_sx, tau_sy] = self.forcing.surface_stress;
        let [tau_bx, tau_by] = self.forcing.bottom_stress;
        let own_bed = self.barotropic_bathymetry();

        g.data[SWE_VAR_H].fill(0.0);
        let [_, g_hu, g_hv] = &mut g.data;
        let (advection_u, advection_v, bar_rhs): (&[f64], &[f64], &Solution3D) =
            (advection_u, advection_v, bar_rhs);
        self.surface_stress_at(t, |field| {
            for_each_block(
                ne,
                [&mut g_hu[..ne * nn], &mut g_hv[..ne * nn]],
                || Pooled::take(|r: &Vec<f64>| r.len() == nl, || vec![0.0; nl]),
                |rates, k, [g_hu, g_hv]| {
                    let bed = self.bathymetry.element(ElementIndex::new(k));
                    for (i, &b) in bed.iter().enumerate() {
                        let idx = k * nn + i;
                        let depth = state.eta.data[idx] - b;
                        // The pass's share, on a bed of its own
                        let share =
                            Self::two_beds(own_bed, depth, state.eta.data[idx], idx).exchange;
                        // Thin columns: their depth mean is the 2D module's alone
                        if depth.min(share * depth) < self.min_column_depth {
                            g_hu[i] = 0.0;
                            g_hv[i] = 0.0;
                            continue;
                        }
                        let columns = idx * nl..(idx + 1) * nl;
                        let mean_u = self.sigma.depth_average(&rhs.u[columns.clone()]);
                        let mean_v = self.sigma.depth_average(&rhs.v[columns.clone()]);
                        let advection_x: f64 = advection_u[columns.clone()].iter().sum();
                        let advection_y: f64 = advection_v[columns].iter().sum();
                        let (field_x, field_y) =
                            field.map_or((0.0, 0.0), |[x, y]| (x[idx], y[idx]));
                        let stress_x = (tau_sx + field_x - tau_bx) / self.rho0;
                        let stress_y = (tau_sy + field_y - tau_by) / self.rho0;
                        // The shear part of the bottom drag; the pass applies −r·ū
                        let (drag_x, drag_y) = match &self.bottom_drag {
                            Some(drag) => {
                                let r = share * self.drag_rate(drag, own_bed, state, idx);
                                (
                                    r * (state.u[idx * nl] - state.ubar.data[idx]),
                                    r * (state.v[idx * nl] - state.vbar.data[idx]),
                                )
                            }
                            None => (0.0, 0.0),
                        };
                        let exchange_x = depth * mean_u + advection_x - bar_rhs.u[idx];
                        let exchange_y = depth * mean_v + advection_y - bar_rhs.v[idx];
                        g_hu[i] = share * exchange_x + stress_x - drag_x;
                        g_hv[i] = share * exchange_y + stress_y - drag_y;
                    }
                    // The shear part of the cage drag, −D Σ_l Δσ_l λ_l (u_l − ū);
                    // the pass applies −Λ̄ū
                    if let Some(cages) = &self.cage_drag {
                        for_each_caged_node(cages, k, nn, |i, entries| {
                            let idx = k * nn + i;
                            let depth = state.eta.data[idx] - bed[i];
                            let two = Self::two_beds(own_bed, depth, state.eta.data[idx], idx);
                            if depth.min(two.exchange * depth) < self.min_column_depth {
                                return;
                            }
                            let (ubar, vbar) = (state.ubar.data[idx], state.vbar.data[idx]);
                            let (mut drag_x, mut drag_y) = (0.0, 0.0);
                            self.cage_rates_into(entries, own_bed, state, idx, rates);
                            for (l, (&ds, rate)) in
                                self.sigma.d_sigma().iter().zip(&**rates).enumerate()
                            {
                                drag_x += ds * rate * (state.u[idx * nl + l] - ubar);
                                drag_y += ds * rate * (state.v[idx * nl + l] - vbar);
                            }
                            let share = two.exchange * two.layer_drag;
                            g_hu[i] -= share * depth * drag_x;
                            g_hv[i] -= share * depth * drag_y;
                        });
                    }
                },
            )
        });
        // The layers' upwinding as far as a step `dt` of the extrapolated
        // `G` carries its damping of the mean flow
        relieve_mean_flow_damping(
            [&mut g_hu[..ne * nn], &mut g_hv[..ne * nn]],
            upwinding,
            [&bar.u, &bar.v],
            |idx| {
                // (as above: none in thin columns)
                let eta = state.eta.data[idx];
                let depth = eta - self.bathymetry.data[idx];
                let share = Self::two_beds(own_bed, depth, eta, idx).exchange;
                if depth.min(share * depth) < self.min_column_depth {
                    0.0
                } else {
                    share
                }
            },
            |idx| state.eta.data[idx] - self.bathymetry.data[idx],
            dt,
            &self.mesh,
            &self.ops,
            &self.geom,
        );
    }

    /// `r = C_d|u_b|` of every column from the bottom-layer velocity (the
    /// depth mean in thin columns), if a drag is set.
    fn bottom_drag_into(&self, state: &Solution3D, _t: f64, rate: &mut [f64]) -> bool {
        let Some(drag) = &self.bottom_drag else {
            return false;
        };
        let own_bed = self.barotropic_bathymetry();
        for (idx, r) in rate.iter_mut().enumerate() {
            *r = self.drag_rate(drag, own_bed, state, idx);
        }
        true
    }

    /// `λ_l` of every layer under a cage (zero elsewhere), if cages are set.
    fn layer_drag_into(&self, state: &Solution3D, _t: f64, rate: &mut [f64]) -> bool {
        let Some(cages) = &self.cage_drag else {
            return false;
        };
        let (nn, nl) = (state.n_nodes, state.n_levels);
        let own_bed = self.barotropic_bathymetry();
        rate.fill(0.0);
        for k in 0..state.n_elements {
            for_each_caged_node(cages, k, nn, |i, entries| {
                let idx = k * nn + i;
                let rates = &mut rate[idx * nl..(idx + 1) * nl];
                self.cage_rates_into(entries, own_bed, state, idx, rates);
                if own_bed.is_some() {
                    let eta = state.eta.data[idx];
                    let depth = eta - self.bathymetry.data[idx];
                    let share = Self::two_beds(own_bed, depth, eta, idx).layer_drag;
                    rates.iter_mut().for_each(|r| *r *= share);
                }
            });
        }
        true
    }

    /// The implicit part of `Ω` of the last [`Self::transport_rhs_into`],
    /// if any ([`Self::with_implicit_vertical_advection`]).
    fn implicit_vertical_advection(&self, stage: &mut Solution3D, elements: Blocks, dt: &[f64]) {
        if self.implicit_vertical_advection.is_none() {
            return;
        }
        let split = self
            .implicit_split
            .lock()
            .expect("Failed to lock implicit_split");
        if split.columns == 0 {
            return;
        }
        let omega_tracers = if split.tracers {
            &split.omega_tracers
        } else {
            &split.omega
        };
        apply_implicit_vertical_fluxes(
            stage,
            [&split.omega, omega_tracers],
            self.sigma.d_sigma(),
            &split.d_sigma_w,
            &self.bathymetry,
            elements,
            dt,
        );
    }

    fn initial_turbulence(&self) -> Option<[f64; 2]> {
        self.mixing.initial_turbulence()
    }

    fn min_column_depth(&self) -> f64 {
        self.min_column_depth
    }

    /// The vertical diffusion with the surface stress and fluxes at the
    /// middle of the step, `t + dt/2` (the fluxes over the surface layer at
    /// `t`).
    fn vertical_implicit(
        &self,
        state: &mut Solution3D,
        elements: Blocks,
        t: f64,
        dt: f64,
        drag: StepDrag<'_>,
    ) {
        let fluxes = self.surface_fluxes_at(state, t + 0.5 * dt, elements);
        let tracers =
            fluxes.as_deref().map(
                |[_, _, nonsolar, shortwave, freshwater]| SurfaceTracerFluxes {
                    nonsolar,
                    shortwave,
                    freshwater,
                    water: self.shortwave_absorption,
                },
            );
        self.surface_stress_at(t + 0.5 * dt, |field| {
            apply_vertical_diffusion(
                state,
                &self.sigma,
                &self.bathymetry,
                dt,
                &self.mixing,
                &self.forcing,
                SurfaceFields {
                    stress: field,
                    roughness: self.surface_roughness.as_deref(),
                    tracers,
                    thin_bed: self.thin_column_bed,
                },
                self.g,
                self.rho0,
                self.min_column_depth,
                drag,
                elements,
            )
        });
        let bed = &self.bathymetry.data;
        thin_columns_to_depth_mean(state, bed, self.min_column_depth, elements);
    }

    fn end_density(&self, state: &mut Solution3D, elements: Blocks) {
        self.eos.update_density_on(state, elements);
    }

    /// Tracer limiters, then the density of the limited tracers.
    fn post_stage(&self, state: &mut Solution3D, elements: Blocks) {
        if !self.apply_tracer_limiters(state, elements).changed() {
            self.eos.update_density_on(state, elements);
        }
    }

    /// The transport's face neighbours (with BR1 viscosity, their corners
    /// too), then the Kuzmin limiter's vertex patches.
    fn stage_stencils(&self) -> Vec<RhsStencil> {
        let rhs = if self.horizontal_viscosity.is_zero() {
            RhsStencil::Faces
        } else {
            RhsStencil::FacesAndCorners
        };
        match self.tracer_limiter.limiter_type {
            TracerLimiterType3D::HorizontalKuzmin { .. } => vec![rhs, RhsStencil::VertexPatches],
            TracerLimiterType3D::None | TracerLimiterType3D::Bounds => vec![rhs],
        }
    }

    /// The thin columns at rest, as every 3D kernel sees them (so the
    /// stage's RHS need not copy the state to mask them,
    /// [`Self::with_thin_columns_at_rest`]); their values into `stash`.
    fn mask_stage(&self, state: &mut Solution3D, elements: Blocks, stash: &mut StageStash) {
        let (bed, thin) = (&self.bathymetry.data, self.min_column_depth);
        // As `Self::is_thin`
        stash.mask(state, elements, |idx, eta| eta - bed[idx] < thin);
    }
}

/// Zero the momentum tendencies `rhs.u`, `rhs.v` in the thin columns of
/// `elements`, those shallower than `min_column_depth` under `eta` over
/// `bed` (`[element][node]`): a thin column carries no shear, and the
/// splitter adds the depth-mean rate ([`Hydrostatic3D::with_min_column_depth`]).
pub fn zero_thin_momentum(
    rhs: &mut Solution3D,
    eta: &[f64],
    bed: &[f64],
    min_column_depth: f64,
    elements: Blocks,
) {
    let (nn, nl) = (rhs.n_nodes, rhs.n_levels);
    for idx in elements.iter().flat_map(|k| k * nn..(k + 1) * nn) {
        if eta[idx] - bed[idx] < min_column_depth {
            rhs.u[idx * nl..(idx + 1) * nl].fill(0.0);
            rhs.v[idx * nl..(idx + 1) * nl].fill(0.0);
        }
    }
}

/// Every layer of the thin columns of `elements` (as in
/// [`zero_thin_momentum`]) to the depth mean `ū`, `v̄`: a thin column
/// carries no shear (the end of [`Hydrostatic3D`]'s vertical step).
pub fn thin_columns_to_depth_mean(
    state: &mut Solution3D,
    bed: &[f64],
    min_column_depth: f64,
    elements: Blocks,
) {
    let (nn, nl) = (state.n_nodes, state.n_levels);
    for idx in elements.iter().flat_map(|k| k * nn..(k + 1) * nn) {
        if state.eta.data[idx] - bed[idx] < min_column_depth {
            state.u[idx * nl..(idx + 1) * nl].fill(state.ubar.data[idx]);
            state.v[idx * nl..(idx + 1) * nl].fill(state.vbar.data[idx]);
        }
    }
}

/// Buffers of [`Hydrostatic3D`]'s slow forcing.
struct SlowForcingScratch {
    /// `A_l(u)` of every layer, `[element][node][level]`.
    advection_u: Vec<f64>,
    advection_v: Vec<f64>,
    /// The layers' upwinding in it at every face node ([`layer_upwinding`]).
    upwinding: Vec<LayerUpwinding>,
    /// The [`flow_fingerprint`] of the state they are of, if any.
    advection_of: Option<u64>,
    /// One layer carrying `ū`, and its advection + Coriolis tendency
    /// (inventory form).
    bar: Solution3D,
    bar_rhs: Solution3D,
    bar_transport: LayerTransport,
    bar_sigma: SigmaGrid,
}

impl SlowForcingScratch {
    fn new(n_elements: usize, ops: &DGOperators2D, n_levels: usize) -> Self {
        let nn = ops.n_nodes;
        Self {
            advection_u: vec![0.0; n_elements * nn * n_levels],
            advection_v: vec![0.0; n_elements * nn * n_levels],
            upwinding: vec![LayerUpwinding::default(); n_elements * 4 * ops.n_face_nodes],
            advection_of: None,
            bar: Solution3D::new(n_elements, nn, 1),
            bar_rhs: Solution3D::new(n_elements, nn, 1),
            bar_transport: LayerTransport::new(n_elements, ops, 1),
            bar_sigma: SigmaGrid::uniform(1),
        }
    }
}

/// A fingerprint of what the layer transports and the momentum advection
/// of `state` read: `η`, `ū`, `v̄`, `u` and `v`. Each element's values are
/// hashed in a chain of bijections, so a change of one value always changes
/// it (other changes collide with a chance of about 2⁻⁶⁴); the elements'
/// hashes are summed, so it does not depend on the thread count.
fn flow_fingerprint(state: &Solution3D) -> u64 {
    let (nn, nl) = (state.n_nodes, state.n_levels);
    let [hash] = reduce_blocks::<u64, _, _, 0>(
        state.n_elements,
        [],
        || (),
        |_, k, []| {
            let nodes = k * nn..(k + 1) * nn;
            let levels = k * nn * nl..(k + 1) * nn * nl;
            let mut h = (k as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
            for &x in [
                &state.eta.data[nodes.clone()],
                &state.ubar.data[nodes.clone()],
                &state.vbar.data[nodes],
                &state.u[levels.clone()],
                &state.v[levels],
            ]
            .into_iter()
            .flatten()
            {
                h = (h.rotate_left(5) ^ x.to_bits()).wrapping_mul(0x517c_c1b7_2722_0a95);
            }
            [h]
        },
        || [0],
        |[a], [b]| [a.wrapping_add(b)],
    );
    hash
}
