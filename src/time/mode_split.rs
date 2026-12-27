//! Mode-split time integration for 3D ocean models.
//!
//! Separates the fast barotropic (2D) mode from the slow baroclinic (3D) mode.
//!
//! # Method
//!
//! One baroclinic step `tⁿ → tⁿ⁺¹ = tⁿ + Δt` (Shchepetkin & McWilliams 2005, with
//! SSP-RK3 in place of their forward-backward barotropic stepping):
//!
//! 1. **Slow forcing.** The horizontal 3D momentum tendency `R₃D` at `tⁿ`
//!    ([`ModeSplitPhysics::momentum_rhs_into`]) and, from it, the slow forcing
//!    `Gⁿ` of the barotropic transport ([`ModeSplitPhysics::slow_forcing_into`]).
//!    The pass uses the average of `G` over the step, extrapolated from
//!    `Gⁿ, Gⁿ⁻¹, Gⁿ⁻²` (AB3 with variable steps; [`step_average_weights`]).
//! 2. **One barotropic pass.** The 2D shallow-water module steps the transport
//!    `(h, hu, hv)` plus `G` with SSP-RK3 substeps of `Δt/n_bt` over
//!    `[tⁿ, tⁿ + M*·Δt/n_bt]`, `M* ≈ 1.3·n_bt`. `n_bt` follows from the 2D CFL
//!    every step. The substep states are averaged with the power-law weights of
//!    [`BarotropicFilter`], centred on `tⁿ⁺¹`; the average `(η̄, D̄ū)` is the new
//!    barotropic state, with `ū = D̄ū / D̄`. The fluxes of every RK stage are
//!    accumulated with the secondary weights into the transport that moved
//!    `η` over the step, `η̄ − ηⁿ = −Δt·∇·DU_avg2` ([`BarotropicTransport`]).
//!    Rivers ([`ModeSplitPhysics::rivers`]) add their discharge to every
//!    stage and are averaged the same way, `+ Δt·Q̄/A_k` in their elements
//!    (see [`crate::source::river`]). After the 2D RHS, each stage's work
//!    (`+ G`, the combination, the drag, the sums) is one element-block
//!    pass.
//! 3. **3D stages.** SSP-RK3 (or SSP-RK(4,3),
//!    [`ModeSplitIntegrator::with_baroclinic_scheme`]) on the 3D fields, with
//!    the velocity and the tracers stepped as inventories `H_z u`, `H_z C` and
//!    divided by the new `H_z` at the end of the step. `η, ū, v̄` get the
//!    constant rates of the pass, `(η̄ − ηⁿ)/Δt` etc.; a consistent Runge–Kutta
//!    scheme reproduces a constant-rate solution exactly, so each stage sees
//!    the barotropic state linearly interpolated to its stage time. In every stage the column sum of the momentum
//!    tendency is replaced by the constant rate of the barotropic transport,
//!    `(D̄ūⁿ⁺¹ − Dⁿūⁿ)/Δt`, shared out by `Δσ_l`, so the depth mean of `u` is
//!    `ūⁿ⁺¹` at the end. Stage 1 reuses the `R₃D` of step 1. The terms that
//!    move with the layer volume fluxes
//!    ([`ModeSplitPhysics::transport_rhs_into`]: momentum and tracer
//!    advection) get the pass's `DU_avg2` and `∂η/∂t`, so that the layers
//!    carry exactly the water the free surface moved: constancy and
//!    conservation of the tracers and of the layer momentum (see
//!    [`crate::solver::rhs::transport_3d`]). The turbulence of a prognostic
//!    closure (`Solution3D::tke`, `gls`, at the w-points) is carried the
//!    same way, as inventories over the w-cells
//!    ([`crate::solver::rhs::w_cell_thicknesses`]).
//! 4. **Implicit vertical terms** (diffusion with the surface and bottom
//!    stresses), then the depth mean of `u` is reset to `ū`.
//!
//! A bottom drag `τ_b/ρ₀ = r·u_b` ([`ModeSplitPhysics::bottom_drag_into`])
//! is linearised with `r` frozen at `tⁿ`. Its depth-mean part `−r·ū` is
//! applied point-implicitly in every barotropic RK stage, like the 2D
//! friction, so no `r·Δt/D` destabilises it; `G` carries the part of the
//! vertical shear, `−r·(u_b − ū)`, and the vertical diffusion takes
//! `r·u_bⁿ⁺¹` as its bottom flux. A drag within the column (net cages,
//! `−λ_l u_l` on layer `l`, [`ModeSplitPhysics::layer_drag_into`]) is
//! treated the same way: `−Λ̄ ū` with `Λ̄ = Σ_l Δσ_l λ_l` in the pass,
//! `−D Σ_l Δσ_l λ_l (u_l − ū)` in `G`, `−λ_l u_lⁿ⁺¹` in the vertical solve.
//!
//! The 2D positivity limiter and wet/dry treatment run after every barotropic
//! RK stage (and on the filtered state, since the filter has small negative
//! weights), and stiff 2D damping (implicit friction) is applied per stage, as
//! in [`crate::simulation::Simulation`].
//!
//! # Local time steps of the 3D stages
//!
//! With [`ModeSplitIntegrator::with_baroclinic_levels`] the step above is a
//! coarse one, and step 3 runs on [`MultirateStepper::schedule`]: every
//! element takes `2^ℓ` substeps of its own, each stage of an element at its
//! own stage time and with its RHS read from its neighbours' values of the
//! same finest substep (the coupling of [`crate::time::multirate`]). Steps 1
//! and 2 stay once per coarse step; their constant rates (`η`, `ū`, `v̄`,
//! `DU_avg2`) hold at every element's stage times, so its layers carry the
//! water its free surface moves (constancy) and every face's flux is the
//! same from both sides (conservation). Every substep ends with step 4 over
//! its own length (the depth mean back to `ū`), then the limiters
//! ([`ModeSplitPhysics::post_stage`]). One level is the step above, bit for
//! bit.
//!
//! What `G` holds of the flow itself is extrapolated over the coarse step,
//! however short the elements' own are: the exchange of the depth mean with
//! the shear, and the damping of the depth mean where the layers cross a
//! face both ways. The first bounds the coarse step
//! ([`crate::physics::TimeStepLimits::slow_forcing`]), the second is cut to
//! what the step carries
//! ([`crate::solver::rhs::relieve_mean_flow_damping`]).
//!
//! # Division of labour
//!
//! The 2D module owns the depth-mean flow: the barotropic pressure gradient
//! (with the DG face coupling of `η`), advection of `ū`, Coriolis on `ū` and
//! its own bottom friction (none when the 3D model has a bottom drag, whose
//! depth-mean part the splitter applies). `G` carries only what depends on
//! the vertical structure: the baroclinic pressure gradient, the momentum
//! dispersion of the vertical shear and the surface/bottom stresses of the 3D
//! columns (see [`crate::physics::Hydrostatic3D`]).
//!
//! # Two beds
//!
//! σ-levels need a bed without cliffs and a tide needs the one that is there,
//! and no single bed is both (`docs/conveyance.md`). The split does not ask for
//! one: the 2D module may lie on a bed `B` of its own
//! ([`ModeSplitPhysics::barotropic_bathymetry`]) while the layers lie on `B′`
//! ([`ModeSplitPhysics::bathymetry`]). With `D = η − B` and `D′ = η − B′` the
//! two share the level `η` and the transport `U`:
//!
//! - **One volume.** Neither bed moves, so `∂η/∂t + ∇·U = 0` is the continuity
//!   of both: the layers carry `DU_avg2` as over one bed, with their volume,
//!   their tracers and constancy kept as exactly. Their depth mean is
//!   `ū = U/D′`; the pass's speed is `U/D`.
//! - **One energy.** The layers hand the pass accelerations, not forces: with
//!   `F` what they exchange with the depth mean (the baroclinic pressure and
//!   the dispersion of the shear, integrated over `D′`) and `κ = D/D′`, the
//!   pass takes `κF`. Its kinetic energy being `U²/2D`, that does the work
//!   `(U/D)·κF = ū·F`, which is what the layers give up. `F` itself would do
//!   `1/κ` times it, and the difference is energy from nowhere: a
//!   stratification at rest over two beds then grows waves.
//! - **One drag, on the pass's own speed.** A bed drags on `U/D`, `1/κ` times
//!   the layers' speed. With `r = C_d|u_b|` (or a cage's rate) as the layers'
//!   speeds give it, they are braked at `r′ = min(1, κ⁻³) r`, the shear's
//!   part `−r′(u_b − ū)` goes to the pass as every exchange does, and the
//!   depth mean's part is `max(κ, κ⁻²) r′ū`. Without shear this is the 2D
//!   friction `C_d|U/D|U/D`; with any shear it takes
//!   `r′(u_b² + (max(1, κ⁻³) − 1) ū²) ≥ 0` out of the two together. What else
//!   goes by a speed goes by the pass's too: the tilt of a cage's net.
//! - **One upwinding.** The pass upwinds its own speed, and so dissipates
//!   `1/κ²` of what the layers' upwinding of `ū` does. `G` takes back for it
//!   what the two together dissipate, no more: all of it without shear, less
//!   the more the layers differ
//!   ([`crate::solver::rhs::relieve_mean_flow_damping`], "Over two beds").
//! - The surface stress acts on the water whatever its depth: not scaled.
//!
//! [`TwoBeds`] holds these factors. Without a stratification and without
//! shear `G` is the surface stress, and the depth-mean flow is that of the 2D
//! module on `B`, whatever `B′` is. The layers' speeds are `κ` times the
//! pass's: too fast where their bed is the shallower one, too slow where it
//! is the deeper. The two beds must fall dry at the same nodes: equal where
//! either is a shore (`Bathymetry2D::share_shores`).
//!
//! # Backends
//!
//! [`ModeSplitIntegrator::step`] is the step's control, written once: the
//! substeps and the filter, the slow forcing's AB3 weights, the 3D stages'
//! schedule and which buffer each stage reads and writes. The work on the
//! fields is the model's ([`SplitModel`]), section by section, in its own
//! buffers: every [`ModeSplitPhysics`] does it in the CPU's ([`CpuWork`]),
//! a device (`gpu/`'s CUDA model, P2.7) in its own.
//!
//! # Accuracy and known gaps (TODO P4.1)
//!
//! - The slow coupling is third order (AB3 step average of `G`).
//! - The filter adds almost no damping to resolved barotropic motion
//!   (≈ 0.03 % amplitude per period at 50 baroclinic steps per period; see
//!   [`BarotropicFilter`]). Strictly this term is first order, with a
//!   constant ≈ 1e-3 of the usual one.

use crate::mesh::Mesh2D;
use crate::mesh::data::Bathymetry2D;
use crate::operators::{DGOperators2D, GeometricFactors2D};
use crate::physics::PhysicsModule;
use crate::profiling;
use crate::solver::core::blocks::{Blocks, for_each_block, reduce_blocks, update_with};
use crate::solver::core::disjoint::DisjointChunks;
use crate::solver::rhs::ElementMassFluxes;
use crate::solver::rhs::ElementRhsMassThen;
use crate::solver::rhs::subcells::subcell_interfaces;
use crate::solver::rhs::{
    BarotropicFlux, MergedCells, MetricForm, StepWater, from_inventory, subcell_divergence_element,
    to_inventory,
    transport_3d::{dry_inventories, from_inventory_after, inventory_of},
    transport_divergence_element, w_cell_thicknesses,
};
use crate::solver::state::Solution3D;
use crate::solver::state::{SWE_VAR_H, SWE_VAR_HU, SWE_VAR_HV};
use crate::solver::{DGSolution2D, SWESolution2D};
use crate::source::{RiverInflow, RiverSources};
use crate::time::multirate::{
    ElementStage, LocalTimeStepping, Multirate, MultiratePass, MultirateStats, MultirateStepper,
    RhsStencil, StagePlan,
};
use crate::time::{IntegratorInfo, ONE_THIRD, SSPRK3, SspScheme, TWO_THIRDS};
use crate::types::ElementIndex;
use crate::vertical::SigmaGrid;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Fewest barotropic substeps per baroclinic step. Below four the filter
/// weights cannot be centred on `tⁿ⁺¹`.
pub const MIN_BAROTROPIC_SUBSTEPS: usize = 4;

/// Most barotropic substeps per baroclinic step before the step is taken as
/// blown up (a real run needs tens to hundreds).
const MAX_BAROTROPIC_SUBSTEPS: usize = 1_000_000;

/// Relative residual of `η̄ − ηⁿ = −Δt∇·DU_avg2` above which an element is
/// treated as balanced only as a whole (round-off is ≈ 1e-13): its nodal
/// residual is water moved between its nodes, which takes its tracers with
/// it ([`crate::solver::rhs::LayerTransport::add_volume_sources`]).
const NODAL_IDENTITY_TOLERANCE: f64 = 1e-9;

/// ... and whose depth change over the step (relative to the element's
/// deepest column) is above round-off: a fluid at rest has a round-off
/// transport, whose relative residual is O(1).
const DEPTH_ROUND_OFF: f64 = 1e-12;

/// Relative error of a column's water, `|∂η/∂t + ∇·DU_avg2|·Δt / D`, above
/// which an element is treated as balanced only as a whole: a tracer's
/// constancy error at that node. Without it, a film at a wetting front (a
/// millimetre of water) turns the round-off of a subcell element's residual
/// into ≈ 1e-6 of its tracers.
const CONSTANCY_TOLERANCE: f64 = 1e-12;

/// Depth (m) below which a column counts as this deep for
/// [`CONSTANCY_TOLERANCE`] (its tracers are not defined below it, see
/// [`crate::solver::rhs::from_inventory`]).
const MIN_COLUMN_VOLUME_DEPTH: f64 = 1e-6;

/// The fast-mode module: a 2D shallow-water RHS in transport form that can
/// also report the numerical mass flux at every element face.
pub trait BarotropicPhysics: PhysicsModule<SWESolution2D> {
    /// [`PhysicsModule::compute_rhs_into`], also writing the mass component
    /// of `F*` at every element face node along its outward normal into
    /// `face_mass`, and the mass flux through every subcell interface of the
    /// wet/dry subcell elements into `subcell_mass` (NaN in other elements;
    /// layouts of [`crate::solver::compute_rhs_swe_2d_mass_fluxes_into`]).
    fn compute_rhs_mass_fluxes_into(
        &self,
        state: &SWESolution2D,
        time: f64,
        out: &mut SWESolution2D,
        face_mass: &mut [f64],
        subcell_mass: &mut [f64],
    );

    /// The volume form of the mass equation's divergence: the barotropic
    /// transport's divergence and the 3D layer continuity must be the same
    /// operator as the 2D module's (they differ on general quadrilaterals).
    fn metric_form(&self) -> MetricForm;

    /// Overwrite `out` (`[element][node]`) with the volume sources `S_h`
    /// (m/s) that [`Self::compute_rhs_mass_fluxes_into`] adds at `state` and
    /// `time` besides the fluxes' divergence (a relaxation of the level in a
    /// nesting band or sponge), and return whether there are any; `false`,
    /// leaving `out` alone, without such sources.
    fn mass_sources_into(&self, _state: &SWESolution2D, _time: f64, _out: &mut [f64]) -> bool {
        false
    }

    /// Whether [`Self::finish_stage_element`] can stand in for the
    /// whole-state damping and post-processing (element-local limiters).
    fn finishes_by_element(&self) -> bool;

    /// [`PhysicsModule::implicit_damping`] of a stage value over `dt` with
    /// rates frozen at the stage's input `from`, of element `k` alone (its
    /// rows), bit for bit what the whole-state operation gives it.
    fn damp_element(&self, k: usize, stage: [&mut [f64]; 3], from: [&[f64]; 3], dt: f64);

    /// [`PhysicsModule::post_process`] of element `k` alone (its rows), bit
    /// for bit what the whole-state operation gives it. Returns the
    /// negative-depth clips, for [`Self::record_clips`].
    fn post_process_element(&self, k: usize, rows: [&mut [f64]; 3]) -> usize;

    /// [`Self::damp_element`], then [`Self::post_process_element`].
    fn finish_stage_element(
        &self,
        k: usize,
        mut stage: [&mut [f64]; 3],
        from: [&[f64]; 3],
        dt: f64,
    ) -> usize {
        let [h, hu, hv] = &mut stage;
        self.damp_element(k, [&mut **h, &mut **hu, &mut **hv], from, dt);
        self.post_process_element(k, stage)
    }

    /// [`Self::compute_rhs_mass_fluxes_into`] for the listed (distinct)
    /// elements only, element k at `time_of(k)`, each followed in the same
    /// pass by `then(k, its rows of out, its mass fluxes)`: the barotropic
    /// pass with local time stepping
    /// ([`ModeSplitIntegrator::with_barotropic_levels`]). Needs
    /// [`PhysicsModule::local_time_stepping`].
    fn stage_subset_then(
        &self,
        input: &SWESolution2D,
        elements: &[u32],
        time_of: &(dyn Fn(usize) -> f64 + Sync),
        out: &mut SWESolution2D,
        then: ElementRhsMassThen,
    );

    /// [`Self::mass_sources_into`] of element `k` alone: its sources into
    /// `out` (its `n_nodes` values), and whether there are any (`false` may
    /// also mean that the element's are all zero).
    fn mass_source_element(
        &self,
        _state: &SWESolution2D,
        _k: usize,
        _time: f64,
        _out: &mut [f64],
    ) -> bool {
        false
    }

    /// Count `clips` from [`Self::finish_stage_element`] as
    /// [`PhysicsModule::post_process`] counts its own.
    fn record_clips(&self, clips: usize);
}

/// The barotropic transport of one baroclinic step: the fluxes that moved the
/// free surface, integrated over the barotropic pass with the filter's
/// secondary weights (`DU_avg2` of Shchepetkin & McWilliams 2005).
///
/// With the substep states averaged with primary weights `w_m`, and substep
/// `j` advancing `h` by `−Δt_bt Σ_s b_s ∇·F_{j,s}` (SSP-RK3 stages
/// `b = (1/6, 1/6, 2/3)`),
///
/// ```text
///     η̄ − ηⁿ = −Δt ∇·DU_avg2,    DU_avg2 = (1/n_bt) Σ_j W_j Σ_s b_s F_{j,s},
///     W_j = Σ_{m ≥ j} w_m.
/// ```
///
/// The DG divergence is linear in the nodal `(hu, hv)` and the face mass flux
/// `F*_h`, so both are accumulated ([`Self::divergence_into`]). The identity is
/// exact to round-off for the flux-differencing form. In
/// `WetDry` elements with a shallow node the volume term is a subcell
/// finite-volume update; its interface mass fluxes are accumulated too
/// ([`Self::subcell`]), and where every stage of the pass took the subcells
/// the identity holds in their form ([`subcell_divergence_element`]). Two
/// cases only keep the element balance `∫ (η̄ − ηⁿ) = −Δt ∮ F*_h`, not the
/// nodal identity:
/// - elements that switched between the volume term and the subcells during
///   the pass;
/// - elements the positivity limiter or wet/dry correction changed (they
///   keep the element mean).
///
/// The rivers of the 3D model ([`ModeSplitPhysics::rivers`]) add their
/// discharge to every stage and are averaged the same way, into
/// [`Self::discharge`], so that with them
/// `η̄ − ηⁿ = −Δt·∇·DU_avg2 + Δt·Σ Q̄/A_k` (see [`crate::source::river`]).
/// The 2D module's own volume sources (a nesting band relaxing the level,
/// [`BarotropicPhysics::mass_sources_into`]) are averaged the same way, into
/// [`Self::mass_source`], and add `Δt·S̄_h` to the identity.
pub struct BarotropicTransport {
    /// Nodal transport `hu` (m²/s).
    pub hu: DGSolution2D,
    /// Nodal transport `hv` (m²/s).
    pub hv: DGSolution2D,
    /// Mass flux out of every element face node (m²/s), laid out as
    /// `(k · 4 + face) · n_face_nodes + fi`.
    pub face: Vec<f64>,
    /// Mass flux through every subcell interface of the wet/dry subcell
    /// elements, `k · n_sub + slot` ([`crate::solver::rhs::subcells`]); NaN
    /// in the elements where some stage of the pass took the
    /// flux-differencing volume term.
    pub subcell: Vec<f64>,
    /// Discharge of every river averaged with the same weights (m³/s).
    pub discharge: Vec<f64>,
    /// The 2D module's own volume source `S_h` at every node, averaged with
    /// the same weights (m/s; zero without such sources).
    pub mass_source: DGSolution2D,
}

impl BarotropicTransport {
    /// Zero, for `n_elements` elements of `n_nodes` nodes, `n_face_values`
    /// face-node and `n_subcell_values` subcell-interface fluxes in all
    /// ([`crate::solver::rhs::face_mass_len`],
    /// [`crate::solver::rhs::subcell_mass_len`]) and `n_rivers` rivers.
    pub fn new(
        n_elements: usize,
        n_nodes: usize,
        n_face_values: usize,
        n_subcell_values: usize,
        n_rivers: usize,
    ) -> Self {
        Self {
            hu: DGSolution2D::new(n_elements, n_nodes),
            hv: DGSolution2D::new(n_elements, n_nodes),
            face: vec![0.0; n_face_values],
            subcell: vec![0.0; n_subcell_values],
            discharge: vec![0.0; n_rivers],
            mass_source: DGSolution2D::new(n_elements, n_nodes),
        }
    }

    fn clear(&mut self) {
        self.hu.fill(0.0);
        self.hv.fill(0.0);
        self.face.fill(0.0);
        self.subcell.fill(0.0);
        self.discharge.fill(0.0);
        self.mass_source.fill(0.0);
    }

    /// The subcell interface fluxes of element `k` if every stage of the pass
    /// moved its mass on the subcells, else `None`.
    pub fn subcells_of(&self, k: usize, n_1d: usize) -> Option<&[f64]> {
        let n_sub = subcell_interfaces(n_1d);
        let fluxes = &self.subcell[k * n_sub..(k + 1) * n_sub];
        fluxes.iter().all(|f| f.is_finite()).then_some(fluxes)
    }

    /// The divergence of the transport, in the 2D kernel's form: the strong
    /// form with its volume term in `metric`'s form (the 2D module's,
    /// [`BarotropicPhysics::metric_form`]; conservatively
    /// `J⁻¹[Dr·(J∇r·q) + Ds·(J∇s·q)] − J⁻¹ Σ_f LIFT_f sJ_f (q·n − F*_h)` with
    /// `q = (hu, hv)`), or in the subcell elements of the pass the subcell
    /// form ([`subcell_divergence_element`]).
    pub fn divergence_into(
        &self,
        ops: &DGOperators2D,
        geom: &GeometricFactors2D,
        metric: MetricForm,
        out: &mut DGSolution2D,
    ) {
        let (nn, nfn) = (ops.n_nodes, ops.n_face_nodes);
        for k in 0..out.n_elements {
            let (hu, hv) = (
                &self.hu.data[k * nn..(k + 1) * nn],
                &self.hv.data[k * nn..(k + 1) * nn],
            );
            let face = &self.face[k * 4 * nfn..(k + 1) * 4 * nfn];
            let div = &mut out.data[k * nn..(k + 1) * nn];
            match self.subcells_of(k, ops.n_1d) {
                Some(subcells) => {
                    subcell_divergence_element(ops, geom, k, hu, hv, subcells, face, div)
                }
                None => transport_divergence_element(ops, geom, metric, k, hu, hv, face, div),
            }
        }
    }
}

/// The 3D model as the mode splitter sees it.
pub trait ModeSplitPhysics {
    /// The 2D shallow-water module of the fast mode, in transport form.
    type Barotropic: BarotropicPhysics;

    /// The fast-mode module.
    fn barotropic(&self) -> &Self::Barotropic;

    /// Vertical grid (for depth averages).
    fn sigma(&self) -> &SigmaGrid;

    /// Bed elevation `B`; the depth is `η − B`.
    fn bathymetry(&self) -> &Bathymetry2D;

    /// The 2D module's bed where it is not [`Self::bathymetry`], the layers';
    /// `None` (the default) where the two are one. See the module docs, "Two
    /// beds", for what [`Self::slow_forcing_into`] then owes the pass; the
    /// splitter does the rest.
    fn barotropic_bathymetry(&self) -> Option<&Bathymetry2D> {
        None
    }

    /// The rivers, with their levels set, if any. The splitter adds them to
    /// every barotropic stage (they must not also be a source of the 2D
    /// module) and hands their step-mean discharge to the 3D stages in
    /// [`BarotropicFlux::rivers`] (see [`crate::source::river`]).
    fn rivers(&self) -> Option<&RiverSources> {
        None
    }

    /// Overwrite `out.u` and `out.v` with the explicit velocity tendency of
    /// `state` (`∂u/∂t`, m/s²): everything but the terms that move with the
    /// layer volume fluxes. The slow forcing is built from it. Other fields
    /// of `out` are overwritten by [`Self::transport_rhs_into`] or the
    /// splitter.
    fn momentum_rhs_into(&self, state: &Solution3D, t: f64, out: &mut Solution3D);

    /// [`Self::momentum_rhs_into`] in a 3D stage, on the elements of
    /// `stage` at their stage times (the other elements' rows of `out` are
    /// left alone; they may read their neighbours' values): every term
    /// evaluated again. The first stage of a step reuses the step start's
    /// [`Self::momentum_rhs_into`] (the slow forcing's) instead.
    fn stage_momentum_rhs_into(
        &self,
        state: &Solution3D,
        stage: StageElements,
        out: &mut Solution3D,
    );

    /// Add the inventory tendency `∂(H_z u)/∂t` of the momentum terms that
    /// move with the layer volume fluxes (advection) to `out.u` and `out.v`,
    /// which the splitter has turned into inventory tendencies, and overwrite
    /// `out.temp` and `out.salt` with the tracers' inventory tendencies
    /// `∂(H_z C)/∂t`, and `out.tke` and `out.gls` (sized like `state`'s, empty
    /// without a prognostic closure) with the turbulence's over the w-cells,
    /// `∂(H_w φ)/∂t` (zero to leave it to the columns). The layer fluxes are
    /// corrected to the barotropic transport of the step, `barotropic` (see
    /// [`crate::solver::rhs::transport_3d`]). `state` holds velocities and
    /// concentrations. On the elements of `stage` at their stage times, as
    /// [`Self::stage_momentum_rhs_into`].
    fn transport_rhs_into(
        &self,
        state: &Solution3D,
        stage: StageElements,
        barotropic: BarotropicFlux,
        out: &mut Solution3D,
    );

    /// Overwrite `g` with the slow forcing of the barotropic transport at time
    /// `t`: `(0, G_hu, G_hv)` in m²/s², from `state` and its explicit
    /// velocity tendency `rhs` ([`Self::momentum_rhs_into`]; the advection,
    /// which needs layer transports, is the implementation's to add). `dt` is
    /// the step that starts at `t`: the splitter extrapolates `G` over it
    /// (AB3), so a damping of the mean flow in `G` must have a rate below
    /// `6/(11 dt)`.
    ///
    /// `G` must hold exactly the depth-integrated terms that the 2D module does
    /// not compute itself, so that nothing is counted twice.
    fn slow_forcing_into(
        &self,
        state: &Solution3D,
        rhs: &Solution3D,
        t: f64,
        dt: f64,
        g: &mut SWESolution2D,
    );

    /// Bottom drag of the step: overwrite `rate` (one entry per column,
    /// `[element][node]`) with the linear rate `r` (m/s) of the bottom stress,
    /// `τ_b/ρ₀ = r·u_b`, from `state` at `t`, and return `true`; `false` (the
    /// default) for none.
    ///
    /// The splitter freezes `r` over the step. It applies `−r·ū` to the depth
    /// mean in the barotropic pass, point-implicitly, and hands the rates to
    /// [`Self::vertical_implicit`]. [`Self::slow_forcing_into`] must add the
    /// rest of the drag on the depth mean, `−r·(u_b − ū)`.
    fn bottom_drag_into(&self, _state: &Solution3D, _t: f64, _rate: &mut [f64]) -> bool {
        false
    }

    /// Drag within the water column (net cages, see
    /// [`crate::physics::cage_drag`]): overwrite `rate` (one entry per layer,
    /// `[element][node][level]`) with the linear rates `λ_l` (1/s) of the
    /// momentum sink `−λ_l u_l` from `state` at `t`, and return `true`;
    /// `false` (the default) for none.
    ///
    /// The splitter freezes `λ` over the step. It applies `−Λ̄ ū`,
    /// `Λ̄ = Σ_l Δσ_l λ_l`, to the depth mean in the barotropic pass,
    /// point-implicitly, and hands the rates to [`Self::vertical_implicit`].
    /// [`Self::slow_forcing_into`] must add the rest of the drag on the
    /// depth mean, `−D Σ_l Δσ_l λ_l (u_l − ū)`.
    fn layer_drag_into(&self, _state: &Solution3D, _t: f64, _rate: &mut [f64]) -> bool {
        false
    }

    /// The initial `[k, ψ]` of a turbulence closure with prognostic
    /// turbulence (`Solution3D::tke`, `gls`), `None` (the default) without
    /// one. [`Self::vertical_implicit`] allocates the turbulence at its
    /// first call; a step on local time steps allocates it at its start.
    fn initial_turbulence(&self) -> Option<[f64; 2]> {
        None
    }

    /// Implicit vertical terms over `[t, t + dt]` in the columns of
    /// `elements`: vertical diffusion, with the surface and bottom stresses
    /// as its boundary fluxes, the bottom drag `r·u_b` at the new time if
    /// `drag.bottom` holds the rates `r` of [`Self::bottom_drag_into`], and
    /// the layer drag `λ_l u_l` at the new time if `drag.layers` holds the
    /// rates of [`Self::layer_drag_into`]. With local time stepping, every
    /// substep of an element ends with them.
    fn vertical_implicit(
        &self,
        state: &mut Solution3D,
        elements: Blocks,
        t: f64,
        dt: f64,
        drag: StepDrag<'_>,
    );

    /// Advect the stage value `stage` (inventories, as the stages carry
    /// them, with the stage's `η`) over `dt` with the implicit part of the
    /// vertical flux of the last [`Self::transport_rhs_into`], if any: after
    /// every 3D stage `u⁽ⁱ⁾ = Σ_k α_ik u⁽ᵏ⁾ + β_i Δt L(u⁽ⁱ⁻¹⁾)`, with
    /// `dt[k] = β_i Δt_k` for element k (see
    /// [`crate::physics::implicit_advection`]), on the `elements` of that
    /// call. By default nothing.
    fn implicit_vertical_advection(&self, _stage: &mut Solution3D, _elements: Blocks, _dt: &[f64]) {
    }

    /// The depth (m) below which a column is thin: it carries its share of
    /// the barotropic fluxes only, and where more water leaves its cell in
    /// a stage than it holds, the splitter carries it with its neighbours
    /// ([`crate::solver::rhs::MergedCells`]). By default none is.
    fn min_column_depth(&self) -> f64 {
        0.0
    }

    /// Runs on the 3D stage values a later stage's RHS reads (with the
    /// tracers as concentrations): limiters, density. Not on the last
    /// stage's, the step's end state, which the vertical terms change
    /// after it: the caller post-processes that (`Hydrostatic3D::
    /// post_process` limits it), and the splitter takes only its density
    /// ([`Self::end_density`]). It may change `temp`, `salt` and `rho`
    /// only: the splitter writes back the tracers' inventories, and the next
    /// RHS reads the density from the values, but the other fields'
    /// inventories stay as the stage combination made them. On `elements`;
    /// a limiter may read the values of the elements around them (with
    /// local time stepping, at their own current stage, see
    /// [`Self::stage_stencils`]).
    fn post_stage(&self, state: &mut Solution3D, elements: Blocks);

    /// The density of the last stage's values (the step's end state, with
    /// the tracers as concentrations), unlimited: the vertical terms read
    /// it ([`Self::vertical_implicit`]: the mixing's buoyancy frequency). It
    /// may change `rho` only, on `elements`.
    fn end_density(&self, state: &mut Solution3D, elements: Blocks);

    /// The elements a 3D stage value of an element reads, in turn: the
    /// stage RHS's (face neighbours, and their corners with a viscous flux
    /// that reads the neighbours' gradients), then [`Self::post_stage`]'s.
    /// Local time stepping spreads each stage's rate over them.
    fn stage_stencils(&self) -> Vec<RhsStencil> {
        vec![RhsStencil::Faces]
    }

    /// Change a stage's values (velocities and concentrations) where no
    /// stage RHS would see the difference, to spare the RHS work (thin
    /// columns at rest, as the kernels see them), keeping what was there in
    /// `stash` ([`StageStash::mask`]; the splitter restores it,
    /// [`StageStash::restore_into`]). On the columns of `elements`. By
    /// default nothing.
    fn mask_stage(&self, _state: &mut Solution3D, _elements: Blocks, _stash: &mut StageStash) {}
}

/// The values [`ModeSplitPhysics::mask_stage`] changed in one stage buffer:
/// per column `[element][node]`, whether it is masked, and its `u` and `v`
/// (`n_levels` each), `ū` and `v̄` from before.
#[derive(Debug, Default)]
pub struct StageStash {
    masked: Vec<bool>,
    u: Vec<f64>,
    v: Vec<f64>,
    ubar: Vec<f64>,
    vbar: Vec<f64>,
}

impl StageStash {
    /// Put the columns of `elements` that `thin(idx, η)` accepts (a column
    /// `[element][node]` and its surface elevation) at rest in `state`: keep
    /// their `u`, `v`, `ū` and `v̄`, mark them masked and set them to zero.
    /// The columns must not be masked already ([`Self::forget`] first).
    pub fn mask(
        &mut self,
        state: &mut Solution3D,
        elements: Blocks,
        thin: impl Fn(usize, f64) -> bool + Sync + Send,
    ) {
        let (n, nn, nl) = (state.eta.data.len(), state.n_nodes, state.n_levels);
        if self.masked.len() != n {
            self.masked = vec![false; n];
            self.ubar = vec![0.0; n];
            self.vbar = vec![0.0; n];
            self.u = vec![0.0; n * nl];
            self.v = vec![0.0; n * nl];
        }
        let eta: &[f64] = &state.eta.data;
        for_each_block(
            elements,
            [&mut self.masked[..]],
            || (),
            |_, k, [masked]| {
                for (i, masked) in masked.iter_mut().enumerate() {
                    let idx = k * nn + i;
                    if thin(idx, eta[idx]) {
                        *masked = true;
                    }
                }
            },
        );
        let masked: &[bool] = &self.masked;
        // Each field with its copy: the kept values, then at rest
        for (field, kept, len) in [
            (&mut state.u[..], &mut self.u[..], nl),
            (&mut state.v[..], &mut self.v[..], nl),
            (&mut state.ubar.data[..], &mut self.ubar[..], 1),
            (&mut state.vbar.data[..], &mut self.vbar[..], 1),
        ] {
            for_each_block(
                elements,
                [field, kept],
                || (),
                |_, k, [field, kept]| {
                    let masked = &masked[k * nn..(k + 1) * nn];
                    if !masked.contains(&true) {
                        return;
                    }
                    let columns = field.chunks_exact_mut(len).zip(kept.chunks_exact_mut(len));
                    for ((field, kept), _) in columns.zip(masked).filter(|&(_, &masked)| masked) {
                        kept.copy_from_slice(field);
                        field.fill(0.0);
                    }
                },
            );
        }
    }

    /// The kept values of the masked columns of `elements` into `state`
    /// (which has the η they were masked at): undo
    /// [`ModeSplitPhysics::mask_stage`] there, or give another buffer the
    /// unmasked values.
    pub fn restore_into(&self, state: &mut Solution3D, elements: Blocks) {
        if self.masked.is_empty() {
            return;
        }
        let nn = state.n_nodes;
        for (field, kept) in [
            (&mut state.u[..], &self.u[..]),
            (&mut state.v[..], &self.v[..]),
            (&mut state.ubar.data[..], &self.ubar[..]),
            (&mut state.vbar.data[..], &self.vbar[..]),
        ] {
            for_each_block(
                elements,
                [field],
                || (),
                |_, k, [field]| self.restore_element(k, nn, kept, field),
            );
        }
    }

    /// [`Self::restore_into`] for element `k`'s block `field` of one of the
    /// kept fields, `kept` (`[element][node][…]`, `nn` nodes an element).
    fn restore_element(&self, k: usize, nn: usize, kept: &[f64], field: &mut [f64]) {
        let masked = &self.masked[k * nn..(k + 1) * nn];
        if !masked.contains(&true) {
            return;
        }
        let len = field.len() / nn;
        let kept = &kept[k * nn * len..(k + 1) * nn * len];
        let columns = field.chunks_exact_mut(len).zip(kept.chunks_exact(len));
        for ((field, kept), _) in columns.zip(masked).filter(|&(_, &masked)| masked) {
            field.copy_from_slice(kept);
        }
    }

    /// Element `k`'s block `out` of inventory field `field` (0: `u`,
    /// 1: `v`) with its masked columns restored, as [`Self::restore_into`]
    /// does; nothing for the fields that are never masked.
    pub fn restore_velocity(&self, field: usize, k: usize, nn: usize, out: &mut [f64]) {
        if self.masked.is_empty() {
            return;
        }
        match field {
            0 => self.restore_element(k, nn, &self.u, out),
            1 => self.restore_element(k, nn, &self.v, out),
            _ => {}
        }
    }

    /// Mark the columns of `elements` unmasked (before masking them anew).
    pub fn forget(&mut self, elements: Blocks) {
        if self.masked.is_empty() {
            return;
        }
        let nn = self.masked.len() / elements.n().max(1);
        for k in elements.iter() {
            self.masked[k * nn..(k + 1) * nn].fill(false);
        }
    }

    /// Whether column `idx` is masked.
    pub fn is_masked(&self, idx: usize) -> bool {
        self.masked.get(idx).copied().unwrap_or(false)
    }
}

/// The elements one 3D stage evaluation is for, and their stage times.
#[derive(Clone, Copy, Debug)]
pub struct StageElements<'a> {
    /// The elements whose tendencies are wanted.
    pub elements: Blocks<'a>,
    /// Their stage times.
    pub time: StageTime<'a>,
}

impl<'a> StageElements<'a> {
    /// Every element of `n` at time `t`.
    pub fn all(n: usize, t: f64) -> Self {
        Self {
            elements: Blocks::All(n),
            time: StageTime::Uniform(t),
        }
    }
}

/// The stage time of the elements of a [`StageElements`].
#[derive(Clone, Copy, Debug)]
pub enum StageTime<'a> {
    /// One time for all (s).
    Uniform(f64),
    /// Each element's (s), `[element]`.
    PerElement(&'a [f64]),
}

impl StageTime<'_> {
    /// Element `k`'s stage time.
    #[inline]
    pub fn at(&self, k: usize) -> f64 {
        match *self {
            Self::Uniform(t) => t,
            Self::PerElement(times) => times[k],
        }
    }
}

/// The linearised drags of one baroclinic step, frozen at `tⁿ`
/// ([`ModeSplitPhysics::bottom_drag_into`],
/// [`ModeSplitPhysics::layer_drag_into`]).
#[derive(Clone, Copy, Debug, Default)]
pub struct StepDrag<'a> {
    /// Bottom-drag rate `r` (m/s) of every column, `[element][node]`:
    /// `τ_b/ρ₀ = r·u_b`.
    pub bottom: Option<&'a [f64]>,
    /// Drag rate `λ_l` (1/s) of every layer, `[element][node][level]`:
    /// `∂u_l/∂t = −λ_l u_l`.
    pub layers: Option<&'a [f64]>,
}

impl<'a> StepDrag<'a> {
    /// No drag.
    pub const NONE: Self = Self {
        bottom: None,
        layers: None,
    };

    /// A bottom drag only.
    pub fn bottom(rate: &'a [f64]) -> Self {
        Self {
            bottom: Some(rate),
            layers: None,
        }
    }

    /// A layer drag only.
    pub fn layers(rate: &'a [f64]) -> Self {
        Self {
            bottom: None,
            layers: Some(rate),
        }
    }
}

/// Which drags a step has ([`SplitModel::drag_rates`]; their rates are the
/// model's, frozen over the step).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DragKinds {
    /// A bottom drag ([`ModeSplitPhysics::bottom_drag_into`]).
    pub bottom: bool,
    /// A drag within the column ([`ModeSplitPhysics::layer_drag_into`]).
    pub layers: bool,
}

/// How many 3D stage buffers of each kind a step takes
/// ([`SplitModel::start_stages`]): the stages' inventories, their values
/// (the substep start's and every stage's) and, with several levels, the
/// substeps' results.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageSlots {
    pub inventories: usize,
    pub values: usize,
    /// Whether the substeps' results are a buffer of their own (several
    /// levels; at one level the last stage is the step's result).
    pub acc: bool,
}

/// One barotropic pass as the splitter sets it up
/// ([`SplitModel::barotropic_pass`]).
#[derive(Clone, Copy, Debug)]
pub struct SplitPass<'a> {
    /// The filter: `n_bt` substeps per baroclinic step, the window's weights.
    pub filter: &'a BarotropicFilter,
    /// The substeps' scheme.
    pub scheme: SspScheme,
    /// The pass's start `tⁿ` and its (coarse) substep `Δt/n_bt` (s).
    pub t: f64,
    pub dt_bt: f64,
    /// On the local time steps of [`SplitModel::assign_pass_levels`].
    pub local: bool,
    /// The step's drags, whose depth-mean parts the pass applies.
    pub drag: DragKinds,
}

/// A 3D stage's RHS as the splitter sets it up
/// ([`SplitModel::stage_transport`]).
#[derive(Clone, Copy, Debug)]
pub struct StageRhs<'a> {
    /// The stage's input inventories: the state's (`None`, a step's first
    /// stage) or a stage's slot.
    pub input: Option<usize>,
    /// The values slot of the RHS argument.
    pub values: usize,
    /// The elements and their stage times.
    pub on: StageElements<'a>,
    /// The baroclinic step (s) and every element's forward-Euler step in it.
    pub dt: f64,
    pub euler_dt: &'a [f64],
}

/// Where [`SplitModel::vertical_terms`] acts: the state (at the step's end)
/// or a values slot (a substep ending within the step).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Columns {
    State,
    Values(usize),
}

/// A 3D model as [`ModeSplitIntegrator::step`] steps it, on some backend:
/// every [`ModeSplitPhysics`] on the CPU, or a device's (`gpu/`'s CUDA
/// model, P2.7).
///
/// The step's control is the splitter's, written once: the substeps and
/// the filter, the slow forcing's AB3 weights, the 3D stages' schedule
/// (local time steps included) and which buffer each stage reads and
/// writes. Every operation on fields is the model's, in its own buffers
/// ([`Self::Work`]), which the splitter addresses by slot. The methods are
/// called in the order of the [module docs](self)' sections, with the slot
/// numbers of [`StageSlots`].
pub trait SplitModel {
    /// The 3D state between steps (velocities and concentrations).
    type State;
    /// The splitter's buffers on this backend (sized on the first step).
    type Work: SplitWork;

    /// Elements of the mesh.
    fn n_elements(&self) -> usize;

    /// The splitter's buffers for `state`.
    fn new_work(&self, state: &Self::State) -> Self::Work;

    /// A prognostic closure's turbulence at its initial values where
    /// `state` has none yet: the first step on local time steps of the 3D
    /// stages, whose closure would otherwise allocate it within the step.
    fn start_turbulence(&self, state: &mut Self::State);

    /// (1) The drags' rates of the step at `state` and `t`, frozen over it,
    /// and which there are.
    fn drag_rates(&self, state: &Self::State, t: f64, work: &mut Self::Work) -> DragKinds;

    /// (1) The momentum tendency `R₃D` of `state` at `t` (kept for the first
    /// 3D stage), and from it the slow forcing `G(t)` of the step `dt` as the
    /// newest of the last three, which move one back to make room.
    fn slow_forcing(&self, state: &Self::State, t: f64, dt: f64, work: &mut Self::Work);

    /// (1) The step average of `G`: `Σ_j weights[j]·G_j` over the newest
    /// `weights.len()`, summed from zero in that order.
    fn average_slow_forcing(&self, work: &mut Self::Work, weights: &[f64]);

    /// (1) The barotropic transport `(η − B, (η − B)ū, (η − B)v̄)` of `state`,
    /// the pass's start.
    fn to_transport(&self, state: &Self::State, work: &mut Self::Work);

    /// (2) The pass's levels of local time stepping, up to `levels` of
    /// `scheme`'s substeps at the CFL number `cfl`, from the transport's
    /// element steps, and the coarse substep (at most `dt_cap`); `None`
    /// where the 2D module has no element-local steps (the pass then takes
    /// global substeps).
    fn assign_pass_levels(
        &self,
        work: &mut Self::Work,
        levels: usize,
        scheme: SspScheme,
        cfl: f64,
        dt_cap: f64,
    ) -> Option<f64>;

    /// (2) The global substep the transport allows at the CFL number `cfl`
    /// in `scheme`.
    fn pass_step(&self, work: &Self::Work, cfl: f64, scheme: SspScheme) -> f64;

    /// (2) The filtered barotropic pass ([`barotropic_pass`],
    /// [`barotropic_pass_local`]): its average, post-processed by the 2D
    /// module (the filter's early weights are negative), and `DU_avg2`.
    fn barotropic_pass(&self, work: &mut Self::Work, pass: SplitPass<'_>);

    /// (2–3) What follows the pass: the constant barotropic rates of the
    /// step `dt` from `state`, the divergence of `DU_avg2`, the elements it
    /// balances only as a whole and the water no flux carried.
    fn after_pass(&self, state: &Self::State, dt: f64, work: &mut Self::Work);

    /// (3) The thin cells carried with their neighbours through the step
    /// ([`MergedCells`]) from what the pass moved, every element's
    /// forward-Euler step in the stages `euler_dt`; their tracers' means
    /// and density in `state`.
    fn merge_cells(
        &self,
        state: &mut Self::State,
        dt: f64,
        euler_dt: &[f64],
        work: &mut Self::Work,
    );

    /// (3) The stage buffers sized for `slots`; the values the substeps'
    /// first RHS reads in values slot `start` (the state's, masked), the
    /// state's fields to inventories, and what passes through the flushed
    /// elements in the start's values.
    fn start_stages(
        &self,
        state: &mut Self::State,
        work: &mut Self::Work,
        slots: StageSlots,
        start: usize,
    );

    /// (3) A stage's velocity tendency into the work's rate, from values slot
    /// `values` on `on`; at a step's first stage (`reuse_at = Some(tⁿ)`)
    /// the elements at `tⁿ` take `R₃D` of [`Self::slow_forcing`].
    fn stage_momentum(
        &self,
        work: &mut Self::Work,
        values: usize,
        on: StageElements<'_>,
        reuse_at: Option<f64>,
    );

    /// (3) The rest of a stage's RHS: the velocity tendency to inventories
    /// under the input's `η`, the transport's terms, the column sums of the
    /// momentum set to the barotropic transport's rate, and the barotropic
    /// rates.
    fn stage_transport(&self, state: &Self::State, work: &mut Self::Work, rhs: StageRhs<'_>);

    /// (3) Inventory slot `out = a·state + b·input + c·rate` per element
    /// (`plan`), the input the state's (`None`) or a slot's.
    fn combine_stage(
        &self,
        state: &Self::State,
        work: &mut Self::Work,
        input: Option<usize>,
        out: usize,
        elements: Blocks<'_>,
        plan: &StagePlan<'_>,
    );

    /// (3) The implicit part of the vertical advection on inventory slot
    /// `out`, element k over `dt[k]`.
    fn implicit_advection(
        &self,
        work: &mut Self::Work,
        out: usize,
        elements: Blocks<'_>,
        dt: &[f64],
    );

    /// (3) Values slot `write` from inventory slot `inventories` and values
    /// slot `read` (`read_write`; the same slot: in place), limited (but at
    /// the stage's `end`), with their density; the limited tracers and the
    /// dry nodes' last values back into the inventories; masked for the
    /// next RHS.
    fn stage_values(
        &self,
        work: &mut Self::Work,
        inventories: usize,
        read_write: (usize, usize),
        elements: Blocks<'_>,
        end: bool,
    );

    /// (3) Inventory slot `last` into the substeps' results (several
    /// levels).
    fn accumulate_stage(
        &self,
        work: &mut Self::Work,
        last: usize,
        elements: Blocks<'_>,
        plan: &StagePlan<'_>,
    );

    /// (3) The substeps of `elements` end: their result (inventory slot
    /// `result`, or the substeps' results) into the state.
    fn finish_substep(
        &self,
        state: &mut Self::State,
        work: &mut Self::Work,
        result: Option<usize>,
        elements: Blocks<'_>,
    );

    /// (3) A substep ending within the step: values slot `start` from the
    /// state's inventories (the last values of slot `last`;
    /// `last_start = (last, start)`), with their density.
    fn substep_values(
        &self,
        state: &Self::State,
        work: &mut Self::Work,
        last_start: (usize, usize),
        elements: Blocks<'_>,
    );

    /// (3–4) The implicit vertical terms of `columns` over `[t, t + dt]` on
    /// `elements`, with the step's drags.
    #[allow(clippy::too_many_arguments)]
    fn vertical_terms(
        &self,
        columns: Columns,
        state: &mut Self::State,
        work: &mut Self::Work,
        elements: Blocks<'_>,
        t: f64,
        dt: f64,
        drag: DragKinds,
    );

    /// (3) A substep ending within the step, after its vertical terms: the
    /// depth means of values slot `start` back to `ū`, `v̄`, limited, its
    /// inventories the state's, masked for the next substep's RHS.
    fn restart_substep(
        &self,
        state: &mut Self::State,
        work: &mut Self::Work,
        start: usize,
        elements: Blocks<'_>,
    );

    /// (3) The step's end: the last stage's values (slot `last`) unmasked,
    /// their density the state's, the filtered barotropic state, the
    /// inventories back to velocities and concentrations.
    fn end_step(&self, state: &mut Self::State, work: &mut Self::Work, last: usize);

    /// (4) The depth means of `u`, `v` back to `ū`, `v̄` after the vertical
    /// terms.
    fn restore_depth_means(&self, state: &mut Self::State, work: &mut Self::Work);
}

/// What the splitter asks of a [`SplitModel::Work`] between steps.
pub trait SplitWork {
    /// The cells merged and those kept, summed over the steps so far
    /// ([`ModeSplitIntegrator::merged_cells`]).
    fn merged_cells(&self) -> [usize; 2];

    /// The barotropic pass's local time stepping's work counts, if it has
    /// run on it.
    fn barotropic_multirate_stats(&self) -> Option<MultirateStats>;

    /// The newest `n` slow forcings `G`, newest first, on the host (what a
    /// restart holds).
    fn slow_forcing(&self, n: usize) -> Vec<SWESolution2D>;

    /// Take `g` (newest first) as the newest slow forcings.
    fn restore_slow_forcing(&mut self, g: Vec<SWESolution2D>);
}

/// Weights `w_j` such that `Σ w_j G(t_j)` is the average over `[tⁿ, tⁿ + Δt]`
/// of the polynomial through the stored values of `G`.
///
/// `tau[j] = t_j − tⁿ` for the newest first (`tau[0] = 0`), one to three
/// entries: constant, linear, or quadratic (Adams–Bashforth 1–3 with variable
/// steps). For a constant step and three values this is AB3,
/// `(23, −16, 5)/12`.
pub fn step_average_weights(tau: &[f64], dt: f64) -> [f64; 3] {
    assert!(
        (1..=3).contains(&tau.len()),
        "one to three past values, got {}",
        tau.len()
    );
    // Mean over x ∈ [0, dt] of Π (x − a) over the given roots
    let mean = |roots: &[f64]| match *roots {
        [] => 1.0,
        [a] => 0.5 * dt - a,
        [a, b] => dt * dt / 3.0 - 0.5 * (a + b) * dt + a * b,
        _ => unreachable!(),
    };
    let mut w = [0.0; 3];
    let mut roots = [0.0; 2];
    for j in 0..tau.len() {
        let mut n = 0;
        let mut denominator = 1.0;
        for (m, &tm) in tau.iter().enumerate() {
            if m != j {
                roots[n] = tm;
                n += 1;
                denominator *= tau[j] - tm;
            }
        }
        w[j] = mean(&roots[..n]) / denominator;
    }
    w
}

/// The start times of the last (up to) three baroclinic steps, newest
/// first: the splitter's side of the slow forcing's history (its `G` are
/// the model's, [`SplitModel::slow_forcing`]).
#[derive(Clone, Debug)]
struct ForcingTimes {
    t: [f64; 3],
    len: usize,
    /// Start time of the next step if the run continues, for detecting restarts.
    next_t: f64,
}

impl ForcingTimes {
    fn new() -> Self {
        Self {
            t: [0.0; 3],
            len: 0,
            next_t: f64::NAN,
        }
    }

    /// Make room for `G(t)`, the newest (the model moves its `G` back with
    /// these times). The history restarts when `t` does not continue the
    /// previous step.
    fn push(&mut self, t: f64, dt: f64) {
        if self.len > 0 && (t - self.next_t).abs() > 1e-9 * dt {
            self.len = 0;
        }
        self.t.rotate_right(1);
        self.t[0] = t;
        self.len = (self.len + 1).min(3);
    }

    /// Continue from the times of `record` (see
    /// [`ModeSplitIntegrator::restore_slow_forcing`]).
    fn restore(&mut self, record: &SlowForcingRecord) {
        let len = record.g.len();
        assert!(
            len <= 3 && record.t.len() == len,
            "a slow-forcing record holds up to three G with their times, got {len} G and {} times",
            record.t.len()
        );
        self.t[..len].copy_from_slice(&record.t);
        self.len = len;
        self.next_t = record.next_t;
    }

    /// The weights of the step average of `G` over `[t, t + dt]`, of the
    /// newest `n` (`w[..n]`): the past values that reach back far enough
    /// for the step, the `j`-th only if it is at least `j·dt/2` old. A step
    /// much longer than the history's spacing (a resume with local time
    /// steps, 8× the restart's steps) would extrapolate the quadratic far
    /// past its points, with weights of 18, −29 and 13 against AB3's 1.9,
    /// −1.3 and 0.4; it takes fewer points until the history has the new
    /// spacing. Steps that change by less than half keep all three.
    fn step_average(&mut self, dt: f64) -> ([f64; 3], usize) {
        let mut tau = [0.0; 3];
        for (tau_j, t_j) in tau.iter_mut().zip(&self.t[..self.len]) {
            *tau_j = t_j - self.t[0];
        }
        let n = (1..self.len)
            .take_while(|&j| -tau[j] >= 0.5 * j as f64 * dt)
            .count()
            + 1;
        let w = step_average_weights(&tau[..n], dt);
        self.next_t = self.t[0] + dt;
        (w, n)
    }
}

/// The slow forcing `G` of the last (up to three) baroclinic steps and their
/// start times, newest first: what [`ModeSplitIntegrator`] carries from one
/// step to the next (its AB3 step average), and so what a restart must hold
/// besides the state (see [`crate::io::Restart3D`]).
#[derive(Clone)]
pub struct SlowForcingRecord {
    /// `G` of each step (`h` component zero), newest first.
    pub g: Vec<SWESolution2D>,
    /// The steps' start times (s), newest first.
    pub t: Vec<f64>,
    /// Start time (s) of the step that continues the run: a step starting
    /// elsewhere restarts the history. NaN before the first step.
    pub next_t: f64,
}

impl SlowForcingRecord {
    /// No history: the next step starts the AB3 average afresh, as the first
    /// step of a run does.
    pub fn empty() -> Self {
        Self {
            g: Vec::new(),
            t: Vec::new(),
            next_t: f64::NAN,
        }
    }
}

/// Method for coupling barotropic and baroclinic modes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SplitMethod {
    /// Depth-integrated 3D tendency as forcing of one filtered barotropic pass.
    GTerm,
}

/// Primary weights of the barotropic time filter.
///
/// The power-law shape of Shchepetkin & McWilliams (2005, §2.3; ROMS
/// `set_weights.F`, `POWER_LAW`):
///
/// ```text
///     A(τ) = τ^p (1 − τ^q) − r·τ,   p = 2, q = 4, r = 0.284,   τ = m·s
/// ```
///
/// for substeps `m = 1 … M*`, where `M*` is the last positive weight. The weights
/// are normalised to sum to one, and the scale `s` is iterated until their
/// centroid is exactly `n_bt` (time `tⁿ⁺¹`). The window is `M* ≈ 1.3·n_bt`
/// substeps long.
///
/// The `−r·τ` term makes the first few weights slightly negative and brings the
/// second moment about `tⁿ⁺¹` close to zero. For a wave of frequency `ω` the
/// filter's amplitude response is `|Σ w_m e^{iω(t_m − tⁿ⁺¹)}| ≈ 1 − ω²μ₂/2`, and
/// the barotropic state is restarted from the filtered value every step, so
/// `μ₂` sets the damping of resolved barotropic motion. At 50 baroclinic steps
/// per period:
///
/// | Window | μ₂ / Δt² | amplitude lost per period |
/// |---|---|---|
/// | Hann over `2Δt` (the previous filter) | 0.131 | 5.0 % |
/// | power law, `r = 0` | 0.084 | 3.2 % |
/// | power law, `r = 0.284` | ≈ 0.001 | 0.03 % |
///
/// `μ₂` stays positive, so no frequency is amplified (`r = 0.3` would amplify).
#[derive(Clone, Debug)]
pub struct BarotropicFilter {
    n_bt: usize,
    weights: Vec<f64>,
    /// `W_j = Σ_{m ≥ j} w_m`, the weight of substep `j`'s fluxes in the
    /// filtered state.
    secondary: Vec<f64>,
}

impl BarotropicFilter {
    const R: f64 = 0.284;

    /// Weights for `n_bt` substeps per baroclinic step (`n_bt ≥ 4`).
    pub fn new(n_bt: usize) -> Self {
        assert!(
            n_bt >= MIN_BAROTROPIC_SUBSTEPS,
            "the barotropic filter needs at least {MIN_BAROTROPIC_SUBSTEPS} substeps per \
             baroclinic step, got {n_bt}"
        );
        let n = n_bt as f64;
        let shape = |x: f64| x * x * (1.0 - x.powi(4)) - Self::R * x;

        let mut weights = Vec::with_capacity(2 * n_bt);
        let mut scale = 0.6 / n;
        for _ in 0..200 {
            // A(x) < 0 for x ≥ 1, so the last positive weight has m·s < 1
            let m_max = (1.0 / scale).floor() as usize;
            weights.clear();
            weights.extend((1..=m_max).map(|m| shape(m as f64 * scale)));
            while weights.last().is_some_and(|&w| w <= 0.0) {
                weights.pop();
            }
            let sum: f64 = weights.iter().sum();
            weights.iter_mut().for_each(|w| *w /= sum);
            let centroid = Self::centroid(&weights);
            if (centroid - n).abs() <= 1e-13 * n {
                break;
            }
            scale *= centroid / n;
        }
        let mut secondary = weights.clone();
        for m in (0..secondary.len().saturating_sub(1)).rev() {
            secondary[m] += secondary[m + 1];
        }
        Self {
            n_bt,
            weights,
            secondary,
        }
    }

    /// Substeps per baroclinic step (`Δt/Δt_bt`).
    pub fn n_bt(&self) -> usize {
        self.n_bt
    }

    /// The window's length in baroclinic steps, `M*/n_bt`: the pass runs to
    /// `tⁿ + reach·Δt`, past `tⁿ⁺¹` (at most
    /// [`ModeSplitIntegrator::FORCING_REACH`]).
    pub fn reach(&self) -> f64 {
        self.weights.len() as f64 / self.n_bt as f64
    }

    /// Weight of the state after substep `m`, stored at index `m − 1`. The
    /// window length `M*` is `weights().len()`.
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// Secondary weight `W_j = Σ_{m ≥ j} w_m` of substep `j`, at index `j − 1`.
    pub fn secondary_weights(&self) -> &[f64] {
        &self.secondary
    }

    fn centroid(weights: &[f64]) -> f64 {
        weights
            .iter()
            .enumerate()
            .map(|(i, w)| (i + 1) as f64 * w)
            .sum()
    }
}

/// The barotropic pass on local time steps
/// ([`ModeSplitIntegrator::with_barotropic_levels`], [`barotropic_pass_local`]):
/// the levels and the stage buffers of [`MultirateStepper::schedule`].
pub struct LocalPass {
    scheme: SspScheme,
    max_levels: usize,
    stepper: MultirateStepper<SWESolution2D>,
    /// The elements' time steps of the current pass
    element_dt: Vec<f64>,
    /// The stage values the next stages read (all stages but the last)
    values: Vec<SWESolution2D>,
    /// The last stage's value, and the substeps' results
    last: SWESolution2D,
    acc: SWESolution2D,
    /// Each river's DU_avg2 term of one stage pass (its element's)
    river_terms: Mutex<Vec<f64>>,
}

/// One coarse substep of the barotropic pass on local time steps.
#[derive(Clone, Copy)]
struct CoarseStep<'a> {
    t: f64,
    dt: f64,
    /// The filter's secondary weight `W_m` of the substep.
    w_secondary: f64,
    n_bt: usize,
    scheme: SspScheme,
    forcing: &'a SWESolution2D,
    drag: PassDrag<'a>,
    rivers: Option<&'a RiverSources>,
}

/// Phase timers of the multirate pass's stages.
const STAGE_SCOPES: [&str; 4] = [
    "bt lts: stage 1",
    "bt lts: stage 2",
    "bt lts: stage 3",
    "bt lts: stage 4",
];

/// Most nodes of an element ([`BarotropicPhysics::mass_source_element`]'s
/// buffer): order 8.
const MAX_ELEMENT_NODES: usize = 81;

impl LocalPass {
    /// Up to `max_levels` levels of `scheme`'s substeps, stage buffers like
    /// `like`, `n_rivers` rivers.
    pub fn new(
        max_levels: usize,
        scheme: SspScheme,
        like: &SWESolution2D,
        n_rivers: usize,
    ) -> Self {
        Self {
            scheme,
            max_levels,
            stepper: MultirateStepper::new(max_levels, scheme),
            element_dt: Vec::new(),
            values: vec![like.clone(); scheme.n_stages() - 1],
            last: like.clone(),
            acc: like.clone(),
            river_terms: Mutex::new(vec![0.0; n_rivers]),
        }
    }

    /// The levels of the pass's elements from their steps at `q` under
    /// `local` at the barotropic CFL number `cfl`, and the coarse substep,
    /// at most `dt_cap`: from the element steps alone, so the module's own
    /// bound on a coarse step has nothing to add, and whole-element stage
    /// rates (the pass finishes its stages itself and counts no line-local
    /// breaks: TODO P2.5).
    pub fn assign_levels(
        &mut self,
        local: &dyn LocalTimeStepping<SWESolution2D>,
        mesh: &Mesh2D,
        q: &SWESolution2D,
        cfl: f64,
        dt_cap: f64,
    ) -> f64 {
        self.element_dt.resize(mesh.n_elements, 0.0);
        local.element_dt(q, cfl, self.scheme, &mut self.element_dt);
        self.stepper.assign_levels_from(
            &self.element_dt,
            mesh,
            &[local.stencil()],
            Some(dt_cap),
            None,
        )
    }

    /// The levels, the stage rates and the work counts.
    pub fn stepper(&self) -> &MultirateStepper<SWESolution2D> {
        &self.stepper
    }

    /// One coarse substep of `q`, with its stages' terms summed into
    /// `transport`; returns the negative-depth clips.
    ///
    /// Element k's stage s, evaluated at finest substeps whose RHS rate is
    /// `r = rates(s)[k]`, stands for `2^(L − r)` of the `2^L` finest
    /// substeps: its transport enters DU_avg2 with `W_m b_s / (n_bt 2^r)`,
    /// the share of the baroclinic step it moves the element's water over
    /// (`b_s` the base scheme's weight). An element's change over the coarse
    /// substep is `Δt Σ_s b_s 2^(−r) Σ F_s` over its evaluations, so the sums
    /// keep the nodal identity; and a face's flux at a finest substep is the
    /// same from both sides (see [`crate::time::multirate`]), so the sums
    /// agree across every face.
    fn coarse_step<B: BarotropicPhysics>(
        &mut self,
        barotropic: &B,
        q: &mut SWESolution2D,
        step: CoarseStep<'_>,
        transport: &mut BarotropicTransport,
    ) -> usize {
        let stages = barotropic_stages(step.scheme);
        let n_stages = stages.len();
        let (ne, nn) = (q.n_elements, q.n_nodes);
        assert!(nn <= MAX_ELEMENT_NODES, "{nn} nodes per element");
        let n_face = transport.face.len() / ne.max(1);
        let n_sub = transport.subcell.len() / ne.max(1);
        let clips = AtomicUsize::new(0);
        let Self {
            stepper,
            values,
            last,
            acc,
            river_terms,
            ..
        } = self;
        let schedule: &MultirateStepper<SWESolution2D> = stepper;
        schedule.schedule(step.t, step.dt, |pass| match pass {
            MultiratePass::Stage {
                stage: s,
                elements,
                plan,
            } => {
                let base: &SWESolution2D = q;
                let (done, rest) = values.split_at_mut(s);
                let input: &SWESolution2D = if s == 0 { base } else { &done[s - 1] };
                let out: &mut SWESolution2D = if s + 1 < n_stages {
                    &mut rest[0]
                } else {
                    &mut *last
                };
                let (b_s, rates) = (stages[s].weight, schedule.rates(s));
                let [acc_h, acc_hu, acc_hv] = &mut acc.data;
                let acc_rows = [
                    DisjointChunks::new(acc_h, nn),
                    DisjointChunks::new(acc_hu, nn),
                    DisjointChunks::new(acc_hv, nn),
                ];
                let sums = [
                    DisjointChunks::new(&mut transport.hu.data, nn),
                    DisjointChunks::new(&mut transport.hv.data, nn),
                    DisjointChunks::new(&mut transport.mass_source.data, nn),
                ];
                let face_sums =
                    (n_face > 0).then(|| DisjointChunks::new(&mut transport.face, n_face));
                let subcell_sums =
                    (n_sub > 0).then(|| DisjointChunks::new(&mut transport.subcell, n_sub));
                river_terms
                    .get_mut()
                    .unwrap_or_else(|e| e.into_inner())
                    .fill(0.0);
                let shared_terms: &Mutex<Vec<f64>> = river_terms;
                let then = |k: usize, [h, hu, hv]: [&mut [f64]; 3], mass: ElementMassFluxes<'_>| {
                    let stage = plan.at(k);
                    let nodes = k * nn..(k + 1) * nn;
                    let c = step.w_secondary * b_s / (step.n_bt as f64 * (1u64 << rates[k]) as f64);
                    if let Some(rivers) = step.rivers {
                        for &i in rivers.in_element(k) {
                            let discharge = rivers.discharge(i, stage.time);
                            for (h, s) in h.iter_mut().zip(rivers.share(i)) {
                                *h += discharge * s;
                            }
                            shared_terms.lock().unwrap_or_else(|e| e.into_inner())[i] =
                                c * discharge;
                        }
                    }
                    // The stage value, as `SSPRK3`/`SSPRK43` combine it, from
                    // the rate RHS + G (in the rows, which become the value)
                    for (var, row) in [&mut *h, &mut *hu, &mut *hv].into_iter().enumerate() {
                        let start = &base.data[var][nodes.clone()];
                        let x = &input.data[var][nodes.clone()];
                        let forcing = &step.forcing.data[var][nodes.clone()];
                        for i in 0..nn {
                            let f = row[i] + forcing[i];
                            let mut v = if stage.a != 0.0 {
                                stage.a * start[i]
                            } else {
                                0.0
                            };
                            if stage.b != 0.0 {
                                v += stage.b * x[i];
                            }
                            if stage.c != 0.0 {
                                v += stage.c * f;
                            }
                            row[i] = v;
                        }
                    }
                    step.drag.damp(k, nn, h, hu, hv, stage.c);
                    // SAFETY: the elements of a pass are distinct, so each
                    // element's rows once
                    let [sum_hu, sum_hv, sum_mass] = sums.each_ref().map(|s| unsafe { s.chunk(k) });
                    for (sum, var) in [(sum_hu, SWE_VAR_HU), (sum_hv, SWE_VAR_HV)] {
                        for (a, &b) in sum.iter_mut().zip(&input.data[var][nodes.clone()]) {
                            *a += c * b;
                        }
                    }
                    if let Some(face_sums) = &face_sums {
                        let sum = unsafe { face_sums.chunk(k) };
                        for (a, &b) in sum.iter_mut().zip(mass.face) {
                            *a += c * b;
                        }
                    }
                    if let Some(subcell_sums) = &subcell_sums {
                        // NaN (a stage without subcells) stays NaN
                        let sum = unsafe { subcell_sums.chunk(k) };
                        for (a, &b) in sum.iter_mut().zip(mass.subcell) {
                            *a += c * b;
                        }
                    }
                    let mut source = [0.0; MAX_ELEMENT_NODES];
                    if barotropic.mass_source_element(input, k, stage.time, &mut source[..nn]) {
                        for (a, &b) in sum_mass.iter_mut().zip(&source[..nn]) {
                            *a += c * b;
                        }
                    }
                    let from = [0, 1, 2].map(|var| &input.data[var][nodes.clone()]);
                    match stage.accumulate {
                        None => {
                            let clipped =
                                barotropic.finish_stage_element(k, [h, hu, hv], from, stage.c);
                            if clipped > 0 {
                                clips.fetch_add(clipped, Ordering::Relaxed);
                            }
                        }
                        Some((w, keep)) => {
                            barotropic.damp_element(
                                k,
                                [&mut *h, &mut *hu, &mut *hv],
                                from,
                                stage.c,
                            );
                            let sum = acc_rows.each_ref().map(|r| unsafe { r.chunk(k) });
                            for (sum, row) in sum.into_iter().zip([&*h, &*hu, &*hv]) {
                                for (s, &v) in sum.iter_mut().zip(row.iter()) {
                                    *s = if keep != 0.0 {
                                        w * v + keep * *s
                                    } else {
                                        w * v
                                    };
                                }
                            }
                        }
                    }
                };
                profiling::scope(STAGE_SCOPES[s.min(3)], || {
                    barotropic.stage_subset_then(input, elements, &|k| plan.at(k).time, out, &then)
                });
                let terms = river_terms.get_mut().unwrap_or_else(|e| e.into_inner());
                for (mean, &term) in transport.discharge.iter_mut().zip(terms.iter()) {
                    *mean += term;
                }
            }
            MultiratePass::Finish { elements, .. } => {
                let finish_scope = profiling::start();
                let [h, hu, hv] = &mut q.data;
                let rows = [
                    DisjointChunks::new(h, nn),
                    DisjointChunks::new(hu, nn),
                    DisjointChunks::new(hv, nn),
                ];
                let acc: &SWESolution2D = acc;
                let finish = |&k: &u32| {
                    let k = k as usize;
                    // SAFETY: the listed elements are distinct
                    let mut rows = rows.each_ref().map(|r| unsafe { r.chunk(k) });
                    for (var, row) in rows.iter_mut().enumerate() {
                        row.copy_from_slice(&acc.data[var][k * nn..(k + 1) * nn]);
                    }
                    barotropic.post_process_element(k, rows)
                };
                #[cfg(feature = "parallel")]
                let clipped: usize = if elements.len() >= 64 {
                    use rayon::prelude::*;
                    elements.par_iter().map(finish).sum()
                } else {
                    elements.iter().map(finish).sum()
                };
                #[cfg(not(feature = "parallel"))]
                let clipped: usize = elements.iter().map(finish).sum();
                if clipped > 0 {
                    clips.fetch_add(clipped, Ordering::Relaxed);
                }
                profiling::stop("bt lts: finish", finish_scope);
            }
        });
        stepper.count_step(step.dt);
        clips.into_inner()
    }
}

/// The CPU's field buffers of a step, sized on the first step and reused
/// afterwards.
struct Buffers {
    /// Horizontal momentum tendency `R₃D` at `tⁿ`, reused as the first 3D stage.
    rhs_n: Solution3D,
    /// Elements where the pass kept only the element balance: their nodal
    /// residual is water moved between their nodes.
    pooled: Vec<bool>,
    /// σ-thicknesses of the w-cells, for the turbulence's inventories.
    d_sigma_w: Vec<f64>,
    /// `∇·DU_avg2` of the step.
    transport_divergence: DGSolution2D,
    /// Barotropic transport during the pass.
    q: SWESolution2D,
    /// The rest of a pass's work on global substeps.
    work: PassWork,
    /// Filtered transport.
    q_avg: SWESolution2D,
    /// Step-averaged slow forcing `G` of the transport (zero for `h`).
    forcing: SWESolution2D,
    /// `G` of the last three steps, newest first, for the step average
    /// (their times are the splitter's).
    history: [SWESolution2D; 3],
    /// DU_avg2 of the last step.
    transport: BarotropicTransport,
    /// Depth means of the u/v tendency (or of u/v after diffusion).
    mean_u: DGSolution2D,
    mean_v: DGSolution2D,
    /// Constant barotropic rates over the step: of `η`, `ū`, `v̄`, and of
    /// the transport `Dū`, `Dv̄`.
    rate_eta: DGSolution2D,
    rate_ubar: DGSolution2D,
    rate_vbar: DGSolution2D,
    rate_hu: DGSolution2D,
    rate_hv: DGSolution2D,
    /// Bottom-drag rate `r` of every column, frozen over the step.
    drag_rate: Vec<f64>,
    /// The pass's rate where the 2D module has a bed of its own
    /// ([`TwoBeds`]; sized on the first step with two beds).
    pass_drag_rate: Vec<f64>,
    /// Layer-drag rate `λ_l` of every layer, frozen over the step (sized on
    /// the first step with a layer drag).
    layer_drag_rate: Vec<f64>,
    /// Its column mean `Λ̄ = Σ_l Δσ_l λ_l`.
    column_drag_rate: Vec<f64>,
    /// The water of every column that no flux of the pass carried (m/s):
    /// `∂η/∂t + ∇·DU_avg2` less the rivers'.
    column_source: Vec<f64>,
    /// The thin cells that lose more than their water in a stage, with the
    /// neighbours they are carried with through the step.
    merged: MergedCells,
}

impl Buffers {
    fn new(state: &Solution3D, ops: &DGOperators2D, n_rivers: usize) -> Self {
        let (ne, nn) = (state.n_elements, state.n_nodes);
        let n_face_values = ne * 4 * ops.n_face_nodes;
        let n_subcell_values = ne * subcell_interfaces(ops.n_1d);
        Self {
            rhs_n: Solution3D::new(ne, nn, state.n_levels),
            pooled: vec![false; ne],
            d_sigma_w: vec![0.0; state.n_levels + 1],
            transport_divergence: DGSolution2D::new(ne, nn),
            q: SWESolution2D::new(ne, nn),
            work: PassWork::new(ne, ops),
            q_avg: SWESolution2D::new(ne, nn),
            forcing: SWESolution2D::new(ne, nn),
            history: std::array::from_fn(|_| SWESolution2D::new(ne, nn)),
            transport: BarotropicTransport::new(ne, nn, n_face_values, n_subcell_values, n_rivers),
            mean_u: DGSolution2D::new(ne, nn),
            mean_v: DGSolution2D::new(ne, nn),
            rate_eta: DGSolution2D::new(ne, nn),
            rate_ubar: DGSolution2D::new(ne, nn),
            rate_vbar: DGSolution2D::new(ne, nn),
            rate_hu: DGSolution2D::new(ne, nn),
            rate_hv: DGSolution2D::new(ne, nn),
            drag_rate: vec![0.0; ne * nn],
            pass_drag_rate: Vec::new(),
            layer_drag_rate: Vec::new(),
            column_drag_rate: Vec::new(),
            column_source: vec![0.0; ne * nn],
            merged: MergedCells::new(ne, nn),
        }
    }
}

/// A 3D stage's values (velocities and concentrations) with what
/// [`ModeSplitPhysics::mask_stage`] took from them.
struct StageValues {
    values: Solution3D,
    stash: StageStash,
}

/// The CPU's buffers of the 3D stages, by slot ([`StageSlots`]). With
/// several levels every stage's inventories and values stay alive through
/// the step (a stage reads its neighbours' at their own current stage). At
/// one level a stage reads only the one before: two inventory slots in turn
/// and one values buffer, updated in place, as much as global steps ever
/// needed.
struct StageBuffers {
    slots: StageSlots,
    /// The stages' inventories (their combinations).
    inventories: Vec<Solution3D>,
    /// The values (velocities, concentrations) of the substep starts and of
    /// the stages: the RHS arguments.
    values: Vec<StageValues>,
    /// The substeps' results, the mean of their last stages (inventories;
    /// empty at one level, where the last stage is the result).
    acc: Solution3D,
    /// One stage's RHS.
    rate: Solution3D,
}

impl StageBuffers {
    fn new(state: &Solution3D, slots: StageSlots) -> Self {
        let (ne, nn, nl) = (state.n_elements, state.n_nodes, state.n_levels);
        // The combinations carry no diagnostics; the values the density
        // (the RHS reads it there) and the eddy coefficients (the vertical
        // terms of a substep's end write them)
        let inventories = || {
            let mut s = Solution3D::new(ne, nn, nl);
            for field in diagnostics(&mut s) {
                *field = Vec::new();
            }
            s
        };
        let values = || {
            let mut values = Solution3D::new(ne, nn, nl);
            values.w = Vec::new();
            StageValues {
                values,
                stash: StageStash::default(),
            }
        };
        Self {
            slots,
            inventories: (0..slots.inventories).map(|_| inventories()).collect(),
            values: (0..slots.values).map(|_| values()).collect(),
            acc: if slots.acc {
                inventories()
            } else {
                Solution3D::new(0, nn, nl)
            },
            rate: inventories(),
        }
    }

    /// Size every buffer's turbulence like `state`'s.
    fn fit(&mut self, state: &Solution3D) {
        let (n_tke, n_gls) = (state.tke.len(), state.gls.len());
        let Self {
            slots,
            inventories,
            values,
            acc,
            rate,
        } = self;
        let buffers = inventories
            .iter_mut()
            .chain(values.iter_mut().map(|v| &mut v.values))
            .chain([rate])
            .chain(slots.acc.then_some(acc));
        for buffer in buffers {
            buffer.tke.resize(n_tke, 0.0);
            buffer.gls.resize(n_gls, 0.0);
        }
    }
}

/// The 3D stages' schedule (section 3 of [`ModeSplitIntegrator::step`]):
/// every element steps its own substeps over the levels of `stepper` (one
/// level: the global step); which buffer slot each stage reads and writes;
/// every element's steps.
struct Schedule3D {
    stepper: MultirateStepper<Solution3D>,
    /// Whether the levels were assigned for the next step
    /// ([`ModeSplitIntegrator::assign_baroclinic_levels`]).
    assigned: bool,
    /// One level only (global steps).
    one_level: bool,
    /// Per element: its stage time in the current pass, its forward-Euler
    /// step, and every stage's `βΔt_ℓ`.
    time: Vec<f64>,
    euler_dt: Vec<f64>,
    implicit_dt: Vec<Vec<f64>>,
    /// The elements of one level whose substeps end.
    group: Vec<u32>,
}

impl Schedule3D {
    fn new(scheme: SspScheme, max_levels: usize) -> Self {
        Self {
            stepper: MultirateStepper::new(max_levels, scheme).with_longest_coarse_step(true),
            assigned: false,
            one_level: max_levels == 0,
            time: Vec::new(),
            euler_dt: Vec::new(),
            implicit_dt: vec![Vec::new(); scheme.n_stages()],
            group: Vec::new(),
        }
    }

    /// The buffers a step of `n_stages` stages takes.
    fn slots(&self, n_stages: usize) -> StageSlots {
        if self.one_level {
            StageSlots {
                inventories: 2,
                values: 1,
                acc: false,
            }
        } else {
            StageSlots {
                inventories: n_stages,
                values: n_stages + 1,
                acc: true,
            }
        }
    }

    /// The inventory slot of stage `stage`'s combination.
    fn inventory_slot(&self, stage: usize) -> usize {
        if self.one_level { stage % 2 } else { stage }
    }

    /// The values slot of stage `stage`'s values (`None`: the substep
    /// start's).
    fn values_slot(&self, stage: Option<usize>) -> usize {
        match stage {
            _ if self.one_level => 0,
            None => 0,
            Some(stage) => stage + 1,
        }
    }

    /// Each of the `n_elements` elements' steps over the coarse step `dt`
    /// in `scheme`: its forward-Euler step and every stage's `βΔt_ℓ`.
    fn set_steps(&mut self, n_elements: usize, dt: f64, scheme: SspScheme) {
        self.time.resize(n_elements, 0.0);
        self.euler_dt.resize(n_elements, 0.0);
        for dt_s in &mut self.implicit_dt {
            dt_s.resize(n_elements, 0.0);
        }
        for (k, &level) in self.stepper.levels().iter().enumerate() {
            let dt_l = dt / (1u64 << level) as f64;
            self.euler_dt[k] = dt_l / scheme.ssp_coefficient();
            for (dt_s, stage) in self.implicit_dt.iter_mut().zip(scheme.stages()) {
                dt_s[k] = stage.beta * dt_l;
            }
        }
    }
}

/// The CPU's buffers of [`ModeSplitIntegrator`]: the [`SplitModel::Work`]
/// of every [`ModeSplitPhysics`].
pub struct CpuWork {
    buffers: Buffers,
    /// The 3D stages' (sized at a step's start, [`SplitModel::start_stages`])
    stages: Option<StageBuffers>,
    /// The barotropic pass on local time steps, once it has run on them
    local: Option<LocalPass>,
    /// The elements of a first stage that do not start at `tⁿ`
    fresh: Vec<u32>,
}

impl CpuWork {
    fn stages_mut(&mut self) -> &mut StageBuffers {
        stages_of(&mut self.stages)
    }
}

/// The stage buffers, once [`SplitModel::start_stages`] has sized them.
fn stages_of(stages: &mut Option<StageBuffers>) -> &mut StageBuffers {
    stages
        .as_mut()
        .expect("the stages' buffers are sized at the step's start (start_stages)")
}

impl SplitWork for CpuWork {
    fn merged_cells(&self) -> [usize; 2] {
        self.buffers.merged.counts()
    }

    fn barotropic_multirate_stats(&self) -> Option<MultirateStats> {
        self.local.as_ref().map(|local| local.stepper.stats())
    }

    fn slow_forcing(&self, n: usize) -> Vec<SWESolution2D> {
        self.buffers.history[..n].to_vec()
    }

    fn restore_slow_forcing(&mut self, g: Vec<SWESolution2D>) {
        for (slot, g) in self.buffers.history.iter_mut().zip(g) {
            assert!(
                g.n_elements == slot.n_elements && g.n_nodes == slot.n_nodes,
                "the slow-forcing record is of another mesh"
            );
            *slot = g;
        }
    }
}

/// `items[read]` and `items[write]` (distinct).
fn read_write<T>(items: &mut [T], read: usize, write: usize) -> (&T, &mut T) {
    assert_ne!(read, write, "a stage reads and writes distinct buffers");
    if read < write {
        let (low, high) = items.split_at_mut(write);
        (&low[read], &mut high[0])
    } else {
        let (low, high) = items.split_at_mut(read);
        (&high[0], &mut low[write])
    }
}

/// `list` among `n` elements, all of them as [`Blocks::All`].
fn blocks_of(n: usize, list: &[u32]) -> Blocks<'_> {
    if list.len() == n {
        Blocks::All(n)
    } else {
        Blocks::list(n, list)
    }
}

/// `to = from` on the rows of `elements` (a field `[element][…]`).
fn copy_rows(to: &mut [f64], from: &[f64], elements: Blocks) {
    copy_rows_where(to, from, elements, |_| true);
}

/// [`copy_rows`] on the elements `keep` accepts.
fn copy_rows_where(
    to: &mut [f64],
    from: &[f64],
    elements: Blocks,
    keep: impl Fn(usize) -> bool + Sync,
) {
    if to.is_empty() {
        return;
    }
    let len = to.len() / elements.n();
    for_each_block(
        elements,
        [to],
        || (),
        |_, k, [row]| {
            if keep(k) {
                row.copy_from_slice(&from[k * len..(k + 1) * len]);
            }
        },
    );
}

/// `η`, `ū`, `v̄` of `from` into `to` on `elements`.
fn copy_barotropic_rows(from: &Solution3D, to: &mut Solution3D, elements: Blocks) {
    copy_rows(&mut to.eta.data, &from.eta.data, elements);
    copy_rows(&mut to.ubar.data, &from.ubar.data, elements);
    copy_rows(&mut to.vbar.data, &from.vbar.data, elements);
}

/// The fields a 3D stage combines: the inventories, then `η`, `ū`, `v̄`.
fn stage_fields(s: &Solution3D) -> [&[f64]; 9] {
    [
        &s.u,
        &s.v,
        &s.temp,
        &s.salt,
        &s.tke,
        &s.gls,
        &s.eta.data,
        &s.ubar.data,
        &s.vbar.data,
    ]
}

/// [`stage_fields`], mutably.
fn stage_fields_mut(s: &mut Solution3D) -> [&mut [f64]; 9] {
    [
        &mut s.u,
        &mut s.v,
        &mut s.temp,
        &mut s.salt,
        &mut s.tke,
        &mut s.gls,
        &mut s.eta.data,
        &mut s.ubar.data,
        &mut s.vbar.data,
    ]
}

/// The [`stage_fields`] of `from` into `to` on `elements`.
fn copy_stage_rows(to: &mut Solution3D, from: &Solution3D, elements: Blocks) {
    for (to, from) in stage_fields_mut(to).into_iter().zip(stage_fields(from)) {
        copy_rows(to, from, elements);
    }
}

/// `a·base + b·input + c·rate`, summed in that order with zero terms left out
/// and a unit weight not multiplied: the bits of `Integrable::combine`'s
/// `copy`, `scale`, `axpy` sequence for each SSP stage (`base` or `input`
/// as its base). A stage weighs the start or its input (`a` or `b` not
/// zero; NaN otherwise). A device's stage combination calls it.
#[inline]
pub fn shu_osher(base: f64, input: f64, rate: f64, a: f64, b: f64, c: f64) -> f64 {
    let weighted = |w: f64, x: f64| if w == 1.0 { x } else { w * x };
    let sum = match (a != 0.0, b != 0.0) {
        (true, true) => weighted(a, base) + b * input,
        (true, false) => weighted(a, base),
        (false, true) => weighted(b, input),
        (false, false) => f64::NAN,
    };
    if c != 0.0 { sum + c * rate } else { sum }
}

/// Every element k of `elements`'s stage `plan.at(k)` of the [`stage_fields`]:
/// `out = a·base + b·input + c·rate`.
fn combine_stage(
    out: &mut Solution3D,
    base: &Solution3D,
    input: &Solution3D,
    rate: &Solution3D,
    elements: Blocks,
    plan: &StagePlan<'_>,
) {
    let (base, input, rate) = (stage_fields(base), stage_fields(input), stage_fields(rate));
    for_each_block(
        elements,
        stage_fields_mut(out),
        || (),
        |_, k, rows| {
            let ElementStage { a, b, c, .. } = plan.at(k);
            for (field, row) in rows.into_iter().enumerate() {
                let len = row.len();
                let range = k * len..(k + 1) * len;
                let values = base[field][range.clone()]
                    .iter()
                    .zip(&input[field][range.clone()])
                    .zip(&rate[field][range]);
                for (out, ((&x, &y), &f)) in row.iter_mut().zip(values) {
                    *out = shu_osher(x, y, f, a, b, c);
                }
            }
        },
    );
}

/// The last stage `last` of every element k of `elements` into its
/// substep's sum: `acc ← w·last + keep·acc` for `plan.at(k).accumulate =
/// Some((w, keep))`.
fn accumulate_stage(
    acc: &mut Solution3D,
    last: &Solution3D,
    elements: Blocks,
    plan: &StagePlan<'_>,
) {
    let last = stage_fields(last);
    for_each_block(
        elements,
        stage_fields_mut(acc),
        || (),
        |_, k, rows| {
            let (w, keep) = plan.at(k).accumulate.expect("the last stage accumulates");
            for (field, row) in rows.into_iter().enumerate() {
                let len = row.len();
                for (s, &v) in row.iter_mut().zip(&last[field][k * len..(k + 1) * len]) {
                    *s = if keep != 0.0 {
                        w * v + keep * *s
                    } else {
                        w * v
                    };
                }
            }
        },
    );
}

/// Mode-split time integrator: one filtered barotropic pass per baroclinic
/// SSP-RK3 or SSP-RK(4,3) step (see the module docs), on the buffers `W` of
/// its model's backend ([`SplitModel`]): the CPU's ([`CpuWork`], every
/// [`ModeSplitPhysics`]) unless set otherwise ([`Self::on`]).
pub struct ModeSplitIntegrator<W = CpuWork> {
    /// Coupling method.
    pub split_method: SplitMethod,
    barotropic_cfl: f64,
    /// The SSP scheme of the barotropic substeps.
    barotropic_scheme: SspScheme,
    /// The SSP scheme of the 3D stages.
    baroclinic_scheme: SspScheme,
    min_substeps: usize,
    /// Most levels of local time stepping in the barotropic pass (0: global
    /// substeps), see [`Self::with_barotropic_levels`].
    barotropic_levels: usize,
    /// ... and of the 3D stages, see [`Self::with_baroclinic_levels`].
    baroclinic_levels: usize,
    filter: Option<BarotropicFilter>,
    /// The start times of the slow forcing's history (its `G` are the
    /// work's).
    forcing_times: ForcingTimes,
    schedule: Option<Schedule3D>,
    work: Option<W>,
    /// A history to continue from, applied at the next step (see
    /// [`Self::restore_slow_forcing`]).
    restored_slow_forcing: Option<SlowForcingRecord>,
}

impl Default for ModeSplitIntegrator {
    fn default() -> Self {
        Self::new()
    }
}

impl ModeSplitIntegrator {
    /// Barotropic CFL used unless set with [`Self::with_barotropic_cfl`].
    pub const DEFAULT_BAROTROPIC_CFL: f64 = 0.5;

    /// How far a step reads its forcing, in steps: the barotropic pass of the
    /// step from `tⁿ` runs the filter's whole window and evaluates boundaries
    /// and surface forcing up to `tⁿ + FORCING_REACH·Δt`
    /// ([`BarotropicFilter::reach`]: 4/3 at 6 substeps, → 1.32). A run to
    /// `t_end` with steps up to `Δt` needs its forcing to
    /// `t_end + (FORCING_REACH − 1)·Δt`.
    pub const FORCING_REACH: f64 = 4.0 / 3.0;

    /// Integrator with the default barotropic CFL and at least
    /// [`MIN_BAROTROPIC_SUBSTEPS`] substeps per step, on the CPU (on
    /// another backend: [`Self::on`]).
    pub fn new() -> Self {
        Self {
            split_method: SplitMethod::GTerm,
            barotropic_cfl: Self::DEFAULT_BAROTROPIC_CFL,
            barotropic_scheme: SspScheme::Rk3,
            baroclinic_scheme: SspScheme::Rk3,
            min_substeps: MIN_BAROTROPIC_SUBSTEPS,
            barotropic_levels: 0,
            baroclinic_levels: 0,
            filter: None,
            forcing_times: ForcingTimes::new(),
            schedule: None,
            work: None,
            restored_slow_forcing: None,
        }
    }

    /// The barotropic transport (DU_avg2) of the last step, if any.
    pub fn barotropic_transport(&self) -> Option<&BarotropicTransport> {
        self.work.as_ref().map(|work| &work.buffers.transport)
    }
}

impl<W: SplitWork> ModeSplitIntegrator<W> {
    /// This integrator, set up as it is, on another backend's buffers `V`
    /// (a device's [`SplitModel::Work`]); before its first step.
    pub fn on<V: SplitWork>(self) -> ModeSplitIntegrator<V> {
        assert!(
            self.work.is_none() && self.filter.is_none(),
            "an integrator changes its backend before its first step"
        );
        ModeSplitIntegrator {
            split_method: self.split_method,
            barotropic_cfl: self.barotropic_cfl,
            barotropic_scheme: self.barotropic_scheme,
            baroclinic_scheme: self.baroclinic_scheme,
            min_substeps: self.min_substeps,
            barotropic_levels: self.barotropic_levels,
            baroclinic_levels: self.baroclinic_levels,
            filter: None,
            forcing_times: self.forcing_times,
            schedule: self.schedule,
            work: None,
            restored_slow_forcing: self.restored_slow_forcing,
        }
    }

    /// CFL number of the barotropic substeps, capped by the 2D module's
    /// forward-Euler bounds (e.g. its wet/dry positivity bound, see
    /// [`PhysicsModule::compute_dt_ssp`]).
    pub fn with_barotropic_cfl(mut self, cfl: f64) -> Self {
        assert!(cfl > 0.0, "barotropic CFL must be positive, got {cfl}");
        self.barotropic_cfl = cfl;
        self
    }

    /// Step the barotropic substeps with `scheme` (SSP-RK3 by default).
    ///
    /// Where the 2D module's forward-Euler bounds set the substep (the
    /// wet/dry positivity bound of shoreline elements, see
    /// [`PhysicsModule::compute_dt_ssp`]), [`SspScheme::Rk43`]'s SSP
    /// coefficient of 2 doubles it for 4/3 of the RHS work per substep.
    pub fn with_barotropic_scheme(mut self, scheme: SspScheme) -> Self {
        self.barotropic_scheme = scheme;
        self
    }

    /// Step the 3D stages with `scheme` (SSP-RK3 by default).
    ///
    /// [`SspScheme::Rk43`] pays only with the 3D CFL number raised with it
    /// (`Simulation3D::with_cfl`), for 4/3 of the 3D work per step. Where a
    /// forward-Euler bound sets the 3D step it doubles: the positivity of the
    /// subcell finite volumes of shoreline elements (the smallest GLL
    /// subcell of a P2 element is a sixth of it: Courant 1/6 along an axis)
    /// and the explicit vertical advection, whose bound and implicit split
    /// take the stages' longest forward-Euler step
    /// (`BarotropicFlux::euler_dt`, `Δt/2`). Where only linear stability
    /// does (horizontal advection in the DG elements), its region is
    /// 1.34–1.42× SSP-RK3's at P1–P3 (Fourier analysis of upwind DGSEM), less
    /// than the 4/3 of work. The Coriolis bound and `dt_max` are not scaled
    /// by the CFL number.
    pub fn with_baroclinic_scheme(mut self, scheme: SspScheme) -> Self {
        self.baroclinic_scheme = scheme;
        self.schedule = None;
        self
    }

    /// The SSP scheme of the 3D stages.
    pub fn baroclinic_scheme(&self) -> SspScheme {
        self.baroclinic_scheme
    }

    /// Step the barotropic pass with local time stepping
    /// ([`MultirateStepper`], on the barotropic scheme): every element takes
    /// `2^ℓ` substeps of its own per substep of the pass, `ℓ ≤ max_levels`,
    /// so the few elements with the smallest stable step (steep shores, a
    /// farm's small elements) no longer set the substep of all. 0 (the
    /// default) takes global substeps.
    ///
    /// The filter and DU_avg2 work on the coarse substeps, at least
    /// [`Self::with_min_substeps`] of them per baroclinic step (fewer levels
    /// are used where the coarse substep would be longer). Each element's
    /// RHS evaluations enter DU_avg2 with the share of the coarse substep
    /// they stand for, so the barotropic transport moves the free surface
    /// as the pass did, node by node, and is the same on both sides of every
    /// face (see [`BarotropicTransport`]). One level is the global pass, bit
    /// for bit. Needs a 2D module with element-local operations
    /// ([`PhysicsModule::local_time_stepping`]); without them the pass takes
    /// global substeps.
    pub fn with_barotropic_levels(mut self, max_levels: usize) -> Self {
        assert!(
            max_levels <= Multirate::<SSPRK3>::MAX_LEVELS,
            "at most {} levels",
            Multirate::<SSPRK3>::MAX_LEVELS
        );
        self.barotropic_levels = max_levels;
        self
    }

    /// Work counts of the barotropic pass's local time stepping so far
    /// (`None` before its first step, or without it).
    pub fn barotropic_multirate_stats(&self) -> Option<MultirateStats> {
        self.work
            .as_ref()
            .and_then(SplitWork::barotropic_multirate_stats)
    }

    /// Step the 3D stages with local time stepping ([`MultirateStepper`],
    /// on the baroclinic scheme): every element takes `2^ℓ` substeps of its
    /// own per (coarse) baroclinic step, `ℓ ≤ max_levels`, so the elements
    /// with the smallest stable 3D step (a farm's small elements, fast
    /// shallow channels) no longer set the step of all. 0 (the default)
    /// takes global steps.
    ///
    /// Everything but the stages stays once per coarse step: the slow
    /// forcing, the drags, the barotropic pass and its filter, the vertical
    /// implicit terms. Within the step `η`, `ū`, `v̄` and `DU_avg2` change at
    /// constant rates, so an element's stages see them at its own stage
    /// times and its layers carry exactly the water its free surface moves:
    /// constancy and conservation hold across levels as at one (see
    /// [`MultirateStepper`] for the coupling of the substeps). A substep that
    /// ends within the step is limited ([`ModeSplitPhysics::post_stage`])
    /// before the next reads it. Before every [`Self::step`], take the levels
    /// and the coarse step from [`Self::assign_baroclinic_levels`].
    pub fn with_baroclinic_levels(mut self, max_levels: usize) -> Self {
        assert!(
            max_levels <= Multirate::<SSPRK3>::MAX_LEVELS,
            "at most {} levels",
            Multirate::<SSPRK3>::MAX_LEVELS
        );
        self.baroclinic_levels = max_levels;
        self.schedule = None;
        self
    }

    /// Most levels of the 3D stages' local time stepping (0: global steps).
    pub fn baroclinic_levels(&self) -> usize {
        self.baroclinic_levels
    }

    /// Assign the 3D stages' levels for the next [`Self::step`] from every
    /// element's stable step `element_dt` on `mesh`, with the rates of each
    /// stage spread over what a stage value reads, `stencils`
    /// ([`ModeSplitPhysics::stage_stencils`]), and return the coarse step:
    /// `2^L` times the smallest element step, at most the largest one and
    /// `dt_cap` (see [`MultirateStepper::assign_levels_from`]).
    ///
    /// The coarse step is the longest these allow, with its own levels
    /// ([`MultirateStepper::with_longest_coarse_step`]): a 3D run's cap is
    /// often below most elements' steps (the internal waves allow minutes
    /// offshore), and they then step at the cap, not at a power of two
    /// times the smallest step. With `landing`, the time left to a time the
    /// run must reach, it is that time over the fewest equal steps, with
    /// the levels of that step. A step taken shorter than the one returned
    /// shrinks all levels with it.
    pub fn assign_baroclinic_levels(
        &mut self,
        element_dt: &[f64],
        mesh: &Mesh2D,
        stencils: &[RhsStencil],
        dt_cap: Option<f64>,
        landing: Option<f64>,
    ) -> f64 {
        assert!(
            self.baroclinic_levels > 0,
            "local time stepping of the 3D stages is off (with_baroclinic_levels)"
        );
        let (scheme, levels) = (self.baroclinic_scheme, self.baroclinic_levels);
        let schedule = self
            .schedule
            .get_or_insert_with(|| Schedule3D::new(scheme, levels));
        schedule.assigned = true;
        schedule
            .stepper
            .assign_levels_from(element_dt, mesh, stencils, dt_cap, landing)
    }

    /// The coarse step the elements (and the cap) allowed at the last
    /// [`Self::assign_baroclinic_levels`], before it was fitted to a landing.
    pub fn stable_baroclinic_step(&self) -> Option<f64> {
        self.schedule.as_ref().map(|s| s.stepper.stable_step())
    }

    /// Work counts of the 3D stages' local time stepping so far (`None`
    /// before its first step, or without it).
    pub fn baroclinic_multirate_stats(&self) -> Option<MultirateStats> {
        (self.baroclinic_levels > 0)
            .then(|| self.schedule.as_ref().map(|s| s.stepper.stats()))
            .flatten()
    }

    /// Use at least `n` barotropic substeps per baroclinic step, even when the
    /// 2D CFL allows fewer (`n ≥ 4`).
    pub fn with_min_substeps(mut self, n: usize) -> Self {
        assert!(
            n >= MIN_BAROTROPIC_SUBSTEPS,
            "at least {MIN_BAROTROPIC_SUBSTEPS} barotropic substeps are needed, got {n}"
        );
        self.min_substeps = n;
        self
    }

    /// The slow forcing the next step's AB3 average continues from (empty
    /// before the first step): with the state, what a restart needs to
    /// continue the run bit for bit.
    pub fn slow_forcing_record(&self) -> SlowForcingRecord {
        match (&self.restored_slow_forcing, &self.work) {
            (Some(record), _) => record.clone(),
            (None, Some(work)) => {
                let times = &self.forcing_times;
                SlowForcingRecord {
                    g: work.slow_forcing(times.len),
                    t: times.t[..times.len].to_vec(),
                    next_t: times.next_t,
                }
            }
            (None, None) => SlowForcingRecord::empty(),
        }
    }

    /// Continue the AB3 average of `G` from `record` (from
    /// [`Self::slow_forcing_record`] of the run being resumed) at the next
    /// step, in place of whatever history this integrator has.
    pub fn restore_slow_forcing(&mut self, record: SlowForcingRecord) {
        self.restored_slow_forcing = Some(record);
    }

    /// The thin cells carried with their neighbours because more water
    /// left them in a stage than they held, and the cells of the groups
    /// that kept their values because even their whole element did not hold
    /// it (the one case in which a tracer's inventory is not kept), summed
    /// over the steps so far ([`crate::solver::rhs::MergedCells`]).
    pub fn merged_cells(&self) -> [usize; 2] {
        self.work.as_ref().map_or([0; 2], SplitWork::merged_cells)
    }

    /// The backend's buffers, once a step has made them (a run's
    /// `post_process` on a backend that keeps its modules there).
    pub fn work_mut(&mut self) -> Option<&mut W> {
        self.work.as_mut()
    }

    /// The backend's buffers, once a step has made them.
    pub fn work(&self) -> Option<&W> {
        self.work.as_ref()
    }

    /// The backend's buffers, made for `state` if no step has made them yet
    /// (a step's bound on a backend that keeps its modules there), as
    /// [`Self::step`] makes them: after the turbulence, on local time steps
    /// of the 3D stages.
    pub fn work_for<M: SplitModel<Work = W>>(&mut self, model: &M, state: &mut M::State) -> &mut W {
        if self.work.is_none() && self.baroclinic_levels > 0 {
            model.start_turbulence(state);
        }
        self.work.get_or_insert_with(|| model.new_work(state))
    }

    /// Barotropic substeps per baroclinic step used by the last step (0 before
    /// the first step).
    pub fn last_substeps(&self) -> usize {
        self.filter.as_ref().map_or(0, BarotropicFilter::n_bt)
    }

    /// Perform one baroclinic (3D) time step of `state` from `t` to `t + dt`
    /// (see the module docs; `model` does each section's work on its own
    /// buffers, [`SplitModel`]).
    pub fn step<M: SplitModel<Work = W>>(
        &mut self,
        state: &mut M::State,
        model: &M,
        dt: f64,
        t: f64,
    ) {
        let ne = model.n_elements();
        let (scheme, levels) = (self.baroclinic_scheme, self.baroclinic_levels);
        // A prognostic closure's turbulence, from the first step on local
        // time steps. The closure allocates it at its first call, the end of
        // a substep: with several levels that is inside the step, for the
        // elements of one level, after the stages' buffers were sized
        // without it (a run from rest then read an empty tendency). One
        // level keeps the closure's own first call, and its bits.
        if levels > 0 {
            model.start_turbulence(state);
        }
        let work = self.work.get_or_insert_with(|| model.new_work(state));
        if let Some(record) = self.restored_slow_forcing.take() {
            self.forcing_times.restore(&record);
            work.restore_slow_forcing(record.g);
        }

        // 1. Slow forcing: Gⁿ from R₃D at tⁿ, averaged over the step (AB3);
        // the drag rates of the step
        let drag = model.drag_rates(state, t, work);
        let times = &mut self.forcing_times;
        profiling::scope("split: slow forcing", || {
            times.push(t, dt);
            model.slow_forcing(state, t, dt, work)
        });
        let (weights, n_weights) = times.step_average(dt);
        model.average_slow_forcing(work, &weights[..n_weights]);
        model.to_transport(state, work);

        // 2. One filtered barotropic pass, on local time steps if asked for
        // (the levels of the step's start state, as the global substep is)
        let (cfl, pass_scheme) = (self.barotropic_cfl, self.barotropic_scheme);
        // Its coarse step: at most Δt over the fewest substeps
        let dt_cap = dt / self.min_substeps as f64;
        let dt_coarse = (self.barotropic_levels > 0)
            .then(|| {
                model.assign_pass_levels(work, self.barotropic_levels, pass_scheme, cfl, dt_cap)
            })
            .flatten();
        let dt_bt_max = dt_coarse.unwrap_or_else(|| model.pass_step(work, cfl, pass_scheme));
        assert!(
            dt_bt_max > 0.0,
            "barotropic time step {dt_bt_max} is not positive"
        );
        // At the cap, Δt over it is the fewest substeps but for its rounding
        let substeps = if dt_bt_max >= dt_cap {
            self.min_substeps as f64
        } else {
            (dt / dt_bt_max).ceil()
        };
        // A blown-up state (wave speeds of 1e100 m/s) would ask for more
        // substeps than memory holds ("capacity overflow" in the filter)
        assert!(
            substeps <= MAX_BAROTROPIC_SUBSTEPS as f64,
            "{substeps:.3e} barotropic substeps for a {dt} s step (barotropic step \
             {dt_bt_max:.3e} s): the state has blown up"
        );
        let n_bt = substeps as usize;
        if self.filter.as_ref().is_none_or(|f| f.n_bt() != n_bt) {
            self.filter = Some(BarotropicFilter::new(n_bt));
        }
        let filter = self.filter.as_ref().expect("filter was just set");
        let pass = profiling::start();
        model.barotropic_pass(
            work,
            SplitPass {
                filter,
                scheme: pass_scheme,
                t,
                dt_bt: dt / n_bt as f64,
                local: dt_coarse.is_some(),
                drag,
            },
        );
        profiling::stop("split: barotropic pass", pass);
        // Constant barotropic rates over the step, and what the pass moved
        model.after_pass(state, dt, work);

        // 3. 3D stages with the barotropic state prescribed, the velocity and
        // the tracers as inventories H_z·u, H_z·C (the stage's η sets H_z)
        let schedule = self
            .schedule
            .get_or_insert_with(|| Schedule3D::new(scheme, levels));
        if levels == 0 {
            schedule.stepper.assign_one_level(ne);
        } else {
            assert!(
                std::mem::take(&mut schedule.assigned),
                "assign_baroclinic_levels before every step with local time stepping"
            );
        }
        // Each element's steps over the coarse step: its forward-Euler step
        // and every stage's βΔt_ℓ
        schedule.set_steps(ne, dt, scheme);
        // The thin cells that lose more than their water in a stage are
        // carried with their neighbours, as one cell from the step's start
        model.merge_cells(state, dt, &schedule.euler_dt, work);
        let n_stages = scheme.n_stages();
        let inventory_slot: Vec<usize> =
            (0..n_stages).map(|s| schedule.inventory_slot(s)).collect();
        let values_slot: Vec<usize> = (0..=n_stages)
            .map(|s| schedule.values_slot(s.checked_sub(1)))
            .collect();
        let start_slot = values_slot[0];
        let last_values = values_slot[n_stages];
        let last_inventories = inventory_slot[n_stages - 1];
        // The values the substeps' first RHS reads: the step's start, masked
        model.start_stages(state, work, schedule.slots(n_stages), start_slot);
        let Schedule3D {
            stepper,
            one_level,
            time,
            euler_dt,
            implicit_dt,
            group,
            ..
        } = schedule;
        let (one_level, euler_dt): (bool, &[f64]) = (*one_level, euler_dt);
        let substeps = 1usize << stepper.finest_level();
        let mut finished = 0;
        let stage_time = profiling::start();
        stepper.schedule(t, dt, |pass| match pass {
            MultiratePass::Stage {
                stage: s,
                elements: list,
                plan,
            } => {
                let elements = blocks_of(ne, list);
                for &k in list {
                    time[k as usize] = plan.at(k as usize).time;
                }
                let time: &[f64] = time;
                let on = StageElements {
                    elements,
                    time: StageTime::PerElement(time),
                };
                let end = s + 1 == n_stages;
                // The RHS argument's inventories (the substep start's in
                // the first stage) and this stage's
                let input = s.checked_sub(1).map(|previous| inventory_slot[previous]);
                let out = inventory_slot[s];
                let (read, write) = (values_slot[s], values_slot[s + 1]);
                // The RHS: R₃D, reused where a substep starts at tⁿ in the
                // first stage, as velocity tendencies
                profiling::scope("3d: momentum rhs", || {
                    model.stage_momentum(work, read, on, (s == 0).then_some(t))
                });
                // Velocity tendencies → inventory tendencies, then the
                // advection's
                let rhs = StageRhs {
                    input,
                    values: read,
                    on,
                    dt,
                    euler_dt,
                };
                model.stage_transport(state, work, rhs);
                profiling::scope("3d: rk combination", || {
                    model.combine_stage(state, work, input, out, elements, plan)
                });
                // The implicit part of the vertical advection, on the
                // stage's inventories and thicknesses
                profiling::scope("3d: implicit vertical advection", || {
                    model.implicit_advection(work, out, elements, &implicit_dt[s])
                });
                model.stage_values(work, out, (read, write), elements, end);
                if end && !one_level {
                    model.accumulate_stage(work, out, elements, plan);
                }
            }
            MultiratePass::Finish { elements: list, .. } => {
                let elements = blocks_of(ne, list);
                // At one level the last stage is the step's result
                model.finish_substep(state, work, one_level.then_some(last_inventories), elements);
                finished += 1;
                // A substep ending within the step ends as the step does:
                // its values (the last stage's where there is no water),
                // the implicit vertical terms over the substep, the depth
                // mean back to ū, limited; the next substep's start
                if finished < substeps {
                    let t_end = t + finished as f64 * dt / substeps as f64;
                    model.substep_values(state, work, (last_values, start_slot), elements);
                    let levels = stepper.levels();
                    for level in 0..=stepper.finest_level() {
                        group.clear();
                        group.extend(
                            list.iter()
                                .filter(|&&k| levels[k as usize] as usize == level),
                        );
                        if group.is_empty() {
                            continue;
                        }
                        let dt_l = dt / (1u64 << level) as f64;
                        profiling::scope("split: vertical implicit", || {
                            let columns = Columns::Values(start_slot);
                            let on = blocks_of(ne, group);
                            model.vertical_terms(columns, state, work, on, t_end - dt_l, dt_l, drag)
                        });
                    }
                    model.restart_substep(state, work, start_slot, elements);
                }
            }
        });
        stepper.count_step(dt);
        profiling::stop("split: 3D stages", stage_time);
        // The last stage's values unmasked, their density the state's; the
        // filtered barotropic state; the inventories back to velocities
        // and concentrations with the new H_z
        model.end_step(state, work, last_values);

        // 4. The implicit vertical terms change the depth mean through the
        // surface and bottom stresses, which G has already given to the
        // barotropic mode: reset it to ū.
        profiling::scope("split: vertical implicit", || {
            if stepper.finest_level() == 0 {
                let all = Blocks::All(ne);
                return model.vertical_terms(Columns::State, state, work, all, t, dt, drag);
            }
            // Each element over its last substep
            let levels = stepper.levels();
            for level in 0..=stepper.finest_level() {
                group.clear();
                group.extend((0..ne as u32).filter(|&k| levels[k as usize] as usize == level));
                if !group.is_empty() {
                    let dt_l = dt / (1u64 << level) as f64;
                    let on = blocks_of(ne, group);
                    model.vertical_terms(
                        Columns::State,
                        state,
                        work,
                        on,
                        t + dt - dt_l,
                        dt_l,
                        drag,
                    );
                }
            }
        });
        model.restore_depth_means(state, work);
    }
}

/// What the CPU's conversions between a step's values and inventories read:
/// the σ-thicknesses of each field's cells, the bed, the step's merged
/// cells.
struct Conversions<'a> {
    /// Of the layers and of the w-cells
    cells: [&'a [f64]; 2],
    bathymetry: &'a Bathymetry2D,
    geom: &'a GeometricFactors2D,
    merged: &'a MergedCells,
}

impl<'a> Conversions<'a> {
    fn of<P: ModeSplitPhysics>(physics: &'a P, buffers: &'a Buffers) -> Self {
        Self {
            cells: [physics.sigma().d_sigma(), &buffers.d_sigma_w],
            bathymetry: physics.bathymetry(),
            geom: physics.barotropic().geometry(),
            merged: &buffers.merged,
        }
    }

    /// The σ-thicknesses of the cells of inventory field `field`.
    fn cells_of(&self, field: usize) -> &'a [f64] {
        self.cells[usize::from(field >= N_LAYER_FIELDS)]
    }

    /// The tracers and the turbulence of a group of cells are one cell's;
    /// the momentum is each node's own (a thin column's is the depth
    /// mean's).
    fn merged_of(&self, field: usize) -> Option<&'a MergedCells> {
        (field >= N_MOMENTUM_FIELDS).then_some(self.merged)
    }

    /// Inventories of `s` → velocities and concentrations in `out`'s
    /// inventory fields (which hold the last values, kept where there is no
    /// water), on `elements`.
    fn to_values(&self, s: &Solution3D, out: &mut Solution3D, elements: Blocks, end: bool) {
        let eta = &s.eta.data;
        let fields = inventory_fields(s)
            .into_iter()
            .zip(inventory_fields_mut(out));
        for (field, (q, out)) in fields.enumerate() {
            if !q.is_empty() {
                let (cells, merged) = (self.cells_of(field), self.merged_of(field));
                from_inventory(
                    q,
                    eta,
                    cells,
                    self.bathymetry,
                    self.geom,
                    merged,
                    out,
                    elements,
                    end,
                );
            }
        }
    }

    /// Every inventory field of `s` to inventories under its `η`, on
    /// `elements`.
    fn to_inventories(&self, s: &mut Solution3D, elements: Blocks) {
        let Solution3D {
            eta,
            u,
            v,
            temp,
            salt,
            tke,
            gls,
            ..
        } = s;
        for (field, q) in [u, v, temp, salt, tke, gls].into_iter().enumerate() {
            if !q.is_empty() {
                to_inventory(
                    q,
                    &eta.data,
                    self.cells_of(field),
                    self.bathymetry,
                    elements,
                );
            }
        }
    }

    /// The values of the inventories `inv` in `out`, unmasked, on
    /// `elements`. Where there is no water a value is the last one: the RHS
    /// argument's, unmasked (`from`'s, or `out`'s own in place). `out`'s
    /// density is left to the caller (`post_stage` and `end_density` both
    /// set it on all of `elements`).
    fn values_of(
        &self,
        inv: &Solution3D,
        out: &mut StageValues,
        from: Option<&StageValues>,
        elements: Blocks,
    ) {
        let StageValues { values, stash } = out;
        let Some(from) = from else {
            stash.restore_into(values, elements);
            copy_barotropic_rows(inv, values, elements);
            self.to_values(inv, values, elements, false);
            return;
        };
        // Each field in one pass, element by element: the last values
        // (copied, the masked columns' velocities restored), then the
        // conversion. `ū` and `v̄` are the inventories' own
        let (eta, nn) = (&inv.eta.data, inv.n_nodes);
        let fields = inventory_fields(inv)
            .into_iter()
            .zip(inventory_fields(&from.values))
            .zip(inventory_fields_mut(values));
        for (field, ((q, last), out)) in fields.enumerate() {
            if q.is_empty() {
                continue;
            }
            let len = last.len() / inv.n_elements;
            let last = |k: usize, out_k: &mut [f64]| {
                out_k.copy_from_slice(&last[k * len..(k + 1) * len]);
                from.stash.restore_velocity(field, k, nn, out_k);
            };
            let (cells, merged) = (self.cells_of(field), self.merged_of(field));
            from_inventory_after(
                q,
                eta,
                cells,
                self.bathymetry,
                self.geom,
                merged,
                out,
                elements,
                false,
                last,
            );
        }
        copy_barotropic_rows(inv, values, elements);
    }

    /// A stage's values from its inventories `inv` (the combination's,
    /// after the implicit vertical advection) and its RHS argument's values
    /// `from`, then limited (`post_stage`; only the density at the step's
    /// end, `end_density`, which the caller post-processes), their tracers
    /// back into `inv`, and masked for the next RHS.
    fn stage_values<P: ModeSplitPhysics>(
        &self,
        physics: &P,
        inv: &mut Solution3D,
        out: &mut StageValues,
        from: Option<&StageValues>,
        elements: Blocks,
        end: bool,
    ) {
        let convert = profiling::start();
        self.values_of(inv, out, from, elements);
        let StageValues { values, stash } = out;
        profiling::stop("3d: hook conversions", convert);
        if end {
            profiling::scope("3d: density", || physics.end_density(values, elements));
        } else {
            profiling::scope("3d: post_stage", || physics.post_stage(values, elements));
        }
        let convert = profiling::start();
        // (not a flushed element's, whose values are not its inventory's)
        for (q, c) in [(&mut inv.temp, &values.temp), (&mut inv.salt, &values.salt)] {
            let cells = self.cells[0];
            let merged = Some(self.merged);
            inventory_of(
                q,
                c,
                &inv.eta.data,
                cells,
                self.bathymetry,
                merged,
                elements,
            );
        }
        // Where a node has (almost) no water its value is the last one:
        // its inventory is that value's, as for T and S, so that it wets
        // from it
        let Solution3D {
            eta,
            u,
            v,
            tke,
            gls,
            ..
        } = &mut *inv;
        for (field, q, c) in [
            (0, u, &values.u),
            (1, v, &values.v),
            (4, tke, &values.tke),
            (5, gls, &values.gls),
        ] {
            if !q.is_empty() {
                let (cells, merged) = (self.cells_of(field), self.merged_of(field));
                dry_inventories(q, c, &eta.data, cells, self.bathymetry, merged, elements);
            }
        }
        stash.forget(elements);
        physics.mask_stage(values, elements, stash);
        profiling::stop("3d: hook conversions", convert);
    }
}

/// The CPU's step: every [`ModeSplitPhysics`] on [`CpuWork`], each section
/// as the module docs describe it.
impl<P: ModeSplitPhysics> SplitModel for P {
    type State = Solution3D;
    type Work = CpuWork;

    fn n_elements(&self) -> usize {
        self.barotropic().mesh().n_elements
    }

    fn new_work(&self, state: &Solution3D) -> CpuWork {
        let n_rivers = self.rivers().map_or(0, RiverSources::len);
        CpuWork {
            buffers: Buffers::new(state, self.barotropic().operators(), n_rivers),
            stages: None,
            local: None,
            fresh: Vec::new(),
        }
    }

    fn start_turbulence(&self, state: &mut Solution3D) {
        if let Some([k0, psi0]) = self.initial_turbulence() {
            let n_w = state.n_elements * state.n_nodes * (state.n_levels + 1);
            if state.tke.len() != n_w {
                state.tke = vec![k0; n_w];
                state.gls = vec![psi0; n_w];
            }
        }
    }

    fn drag_rates(&self, state: &Solution3D, t: f64, work: &mut CpuWork) -> DragKinds {
        let b = &mut work.buffers;
        let bottom = self.bottom_drag_into(state, t, &mut b.drag_rate);
        let n_layer_values = state.u.len();
        if b.layer_drag_rate.len() != n_layer_values {
            b.layer_drag_rate.resize(n_layer_values, 0.0);
        }
        let layers = self.layer_drag_into(state, t, &mut b.layer_drag_rate);
        if layers {
            b.column_drag_rate.resize(state.eta.data.len(), 0.0);
            column_drag_rates(
                self.sigma().d_sigma(),
                &b.layer_drag_rate,
                &mut b.column_drag_rate,
            );
        }
        if let (true, Some(own)) = (bottom || layers, self.barotropic_bathymetry()) {
            // The pass's own: −(rate) U/D for the bed, −(rate) U for the column
            b.pass_drag_rate.resize(state.eta.data.len(), 0.0);
            let bed = &self.bathymetry().data;
            for (idx, &eta) in state.eta.data.iter().enumerate() {
                let two = TwoBeds::new(eta - bed[idx], eta - own.data[idx]);
                if bottom {
                    b.pass_drag_rate[idx] = two.pass_drag * two.exchange * b.drag_rate[idx];
                }
                if layers {
                    b.column_drag_rate[idx] *= two.pass_drag;
                }
            }
        }
        DragKinds { bottom, layers }
    }

    fn slow_forcing(&self, state: &Solution3D, t: f64, dt: f64, work: &mut CpuWork) {
        let Buffers { rhs_n, history, .. } = &mut work.buffers;
        history.rotate_right(1);
        profiling::scope("3d: momentum rhs", || {
            self.momentum_rhs_into(state, t, rhs_n)
        });
        profiling::scope("split: G", || {
            self.slow_forcing_into(state, rhs_n, t, dt, &mut history[0])
        });
    }

    fn average_slow_forcing(&self, work: &mut CpuWork, weights: &[f64]) {
        let Buffers {
            forcing, history, ..
        } = &mut work.buffers;
        forcing.fill(0.0);
        for (g, &w) in history.iter().zip(weights) {
            forcing.axpy(w, g);
        }
    }

    fn to_transport(&self, state: &Solution3D, work: &mut CpuWork) {
        let q = &mut work.buffers.q;
        to_transport(state, self.bathymetry(), q);
        if let Some(own) = self.barotropic_bathymetry() {
            // The layers' transport and level over the 2D module's depth
            for ((h, &eta), &bed) in q.data[SWE_VAR_H]
                .iter_mut()
                .zip(&state.eta.data)
                .zip(&own.data)
            {
                *h = eta - bed;
            }
        }
    }

    fn assign_pass_levels(
        &self,
        work: &mut CpuWork,
        levels: usize,
        scheme: SspScheme,
        cfl: f64,
        dt_cap: f64,
    ) -> Option<f64> {
        let barotropic = self.barotropic();
        let local = barotropic
            .local_time_stepping()
            .filter(|local| local.is_element_local())?;
        let n_rivers = self.rivers().map_or(0, RiverSources::len);
        let CpuWork {
            buffers,
            local: pass,
            ..
        } = work;
        let q = &buffers.q;
        if pass
            .as_ref()
            .is_none_or(|pass| pass.max_levels != levels || pass.scheme != scheme)
        {
            *pass = Some(LocalPass::new(levels, scheme, q, n_rivers));
        }
        let pass = pass.as_mut().expect("the pass was just set");
        Some(pass.assign_levels(local, barotropic.mesh(), q, cfl, dt_cap))
    }

    fn pass_step(&self, work: &CpuWork, cfl: f64, scheme: SspScheme) -> f64 {
        self.barotropic()
            .compute_dt_ssp(&work.buffers.q, cfl, Some(scheme))
    }

    fn barotropic_pass(&self, work: &mut CpuWork, pass: SplitPass<'_>) {
        let barotropic = self.barotropic();
        let rivers = self.rivers();
        let CpuWork { buffers, local, .. } = work;
        let Buffers {
            q,
            work: pass_work,
            q_avg,
            forcing,
            transport,
            drag_rate,
            pass_drag_rate,
            column_drag_rate,
            ..
        } = buffers;
        let own_bed = self.barotropic_bathymetry();
        assert_eq!(
            transport.discharge.len(),
            rivers.map_or(0, RiverSources::len),
            "the number of rivers changed between steps"
        );
        let drag_rate = match own_bed {
            Some(_) => pass_drag_rate,
            None => drag_rate,
        };
        let drag = PassDrag {
            bottom: pass.drag.bottom.then_some(&drag_rate[..]),
            column: pass.drag.layers.then_some(&column_drag_rate[..]),
        };
        let inputs = PassInputs {
            filter: pass.filter,
            scheme: pass.scheme,
            t: pass.t,
            dt_bt: pass.dt_bt,
            forcing,
            drag,
            rivers,
        };
        if pass.local {
            let local = local
                .as_mut()
                .expect("the pass's levels are assigned (assign_pass_levels)");
            barotropic_pass_local(barotropic, inputs, local, q, q_avg, transport);
        } else {
            barotropic_pass(barotropic, inputs, pass_work, q, q_avg, transport);
        }
        // The early weights are negative: restore positivity of the average
        barotropic.post_process(q_avg);
        if let Some(own) = own_bed {
            // The rest of the step has the layers' depth (a shore's, where the
            // beds are equal, to the bit)
            let beds = own.data.iter().zip(&self.bathymetry().data);
            for (h, (&bed, &layers)) in q_avg.data[SWE_VAR_H].iter_mut().zip(beds) {
                if bed != layers {
                    *h = (*h + bed - layers).max(0.0);
                }
            }
        }
    }

    fn after_pass(&self, state: &Solution3D, dt: f64, work: &mut CpuWork) {
        let (barotropic, bathymetry) = (self.barotropic(), self.bathymetry());
        let Buffers {
            q_avg,
            rate_eta,
            rate_ubar,
            rate_vbar,
            rate_hu,
            rate_hv,
            transport,
            transport_divergence,
            column_source,
            pooled,
            d_sigma_w,
            ..
        } = &mut work.buffers;
        // Constant barotropic rates over the step
        barotropic_rates(
            state,
            bathymetry,
            q_avg,
            dt,
            [rate_eta, rate_ubar, rate_vbar, rate_hu, rate_hv],
        );
        let river_inflow = self.rivers().map(|rivers| RiverInflow {
            rivers,
            discharge: &transport.discharge,
        });
        // Elements where the pass broke the nodal identity ∂η/∂t = −∇·DU_avg2
        // (WetDry subcells, positivity limiter): their nodal residual is
        // water moved between their nodes
        transport.divergence_into(
            barotropic.operators(),
            barotropic.geometry(),
            barotropic.metric_form(),
            transport_divergence,
        );
        pooled_elements(
            &state.eta.data,
            bathymetry,
            rate_eta,
            transport_divergence,
            transport,
            river_inflow,
            dt,
            column_source,
            pooled,
        );
        w_cell_thicknesses(self.sigma().d_sigma(), d_sigma_w);
    }

    fn merge_cells(&self, state: &mut Solution3D, dt: f64, euler_dt: &[f64], work: &mut CpuWork) {
        let barotropic = self.barotropic();
        let (bathymetry, geom) = (self.bathymetry(), barotropic.geometry());
        let Buffers {
            merged,
            rate_eta,
            transport,
            column_source,
            d_sigma_w,
            ..
        } = &mut work.buffers;
        merged.find(&StepWater {
            mesh: barotropic.mesh(),
            ops: barotropic.operators(),
            geom,
            bathymetry,
            eta: &state.eta.data,
            eta_rate: &rate_eta.data,
            dt,
            euler_dt,
            face: &transport.face,
            subcell: &transport.subcell,
            source: column_source,
            thin_depth: self.min_column_depth(),
        });
        if merged.elements().is_empty() {
            return;
        }
        let cells = [self.sigma().d_sigma(), &d_sigma_w[..]];
        let Solution3D {
            eta,
            temp,
            salt,
            tke,
            gls,
            ..
        } = &mut *state;
        let fields = [temp, salt, tke, gls].into_iter().enumerate();
        for (slot, field) in fields.filter(|(_, field)| !field.is_empty()) {
            let cells = cells[usize::from(N_MOMENTUM_FIELDS + slot >= N_LAYER_FIELDS)];
            merged.start(field, cells, &eta.data, bathymetry, geom);
        }
        // Their density, which the stages read
        self.end_density(state, blocks_of(state.n_elements, merged.elements()));
    }

    fn start_stages(
        &self,
        state: &mut Solution3D,
        work: &mut CpuWork,
        slots: StageSlots,
        start: usize,
    ) {
        let CpuWork {
            buffers, stages, ..
        } = work;
        if stages.as_ref().is_none_or(|stages| stages.slots != slots) {
            *stages = Some(StageBuffers::new(state, slots));
        }
        let stages = stages_of(stages);
        stages.fit(state);
        let conversions = Conversions::of(self, buffers);
        let all = Blocks::All(state.n_elements);
        // The values the substeps' first RHS reads: the step's start, masked
        // (`ModeSplitPhysics::mask_stage`)
        {
            let StageValues { values, stash } = &mut stages.values[start];
            copy_barotropic_rows(state, values, all);
            for (to, from) in inventory_fields_mut(values)
                .into_iter()
                .zip(inventory_fields(state))
            {
                copy_field(to, from);
            }
            copy_field(&mut values.rho, &state.rho);
            stash.forget(all);
            self.mask_stage(values, all, stash);
        }
        conversions.to_inventories(state, all);
        // What a flushed element's nodes show to the first stage: what
        // passes through it
        let merged = conversions.merged;
        if !merged.elements().is_empty() {
            let StageValues { values, .. } = &mut stages.values[start];
            let fields = inventory_fields(state)
                .into_iter()
                .zip(inventory_fields_mut(values))
                .enumerate()
                .skip(N_MOMENTUM_FIELDS);
            for (field, (q, out)) in fields {
                if !q.is_empty() {
                    let (cells, eta) = (conversions.cells_of(field), &state.eta.data);
                    let (bathymetry, geom) = (conversions.bathymetry, conversions.geom);
                    merged.pass_through(q, eta, cells, bathymetry, geom, out, all, false);
                }
            }
        }
    }

    fn stage_momentum(
        &self,
        work: &mut CpuWork,
        values: usize,
        on: StageElements<'_>,
        reuse_at: Option<f64>,
    ) {
        let CpuWork {
            buffers,
            stages,
            fresh,
            ..
        } = work;
        let StageBuffers {
            values: all_values,
            rate,
            ..
        } = stages_of(stages);
        let input = &all_values[values].values;
        let Some(t) = reuse_at else {
            return self.stage_momentum_rhs_into(input, on, rate);
        };
        let (elements, time) = (on.elements, on.time);
        let rhs_n = &buffers.rhs_n;
        copy_rows_where(&mut rate.u, &rhs_n.u, elements, |k| time.at(k) == t);
        copy_rows_where(&mut rate.v, &rhs_n.v, elements, |k| time.at(k) == t);
        fresh.clear();
        fresh.extend(
            elements
                .iter()
                .filter(|&k| time.at(k) != t)
                .map(|k| k as u32),
        );
        if !fresh.is_empty() {
            let on = StageElements {
                elements: blocks_of(elements.n(), fresh),
                ..on
            };
            self.stage_momentum_rhs_into(input, on, rate);
        }
    }

    fn stage_transport(&self, state: &Solution3D, work: &mut CpuWork, rhs: StageRhs<'_>) {
        let (sigma, bathymetry) = (self.sigma(), self.bathymetry());
        let CpuWork {
            buffers, stages, ..
        } = work;
        let StageBuffers {
            inventories,
            values,
            rate,
            ..
        } = stages_of(stages);
        let input = match rhs.input {
            None => state,
            Some(slot) => &inventories[slot],
        };
        let elements = rhs.on.elements;
        let convert = profiling::start();
        to_inventory(
            &mut rate.u,
            &input.eta.data,
            sigma.d_sigma(),
            bathymetry,
            elements,
        );
        to_inventory(
            &mut rate.v,
            &input.eta.data,
            sigma.d_sigma(),
            bathymetry,
            elements,
        );
        profiling::stop("3d: rhs conversions", convert);
        let Buffers {
            transport,
            rate_eta,
            rate_ubar,
            rate_vbar,
            rate_hu,
            rate_hv,
            pooled,
            ..
        } = &*buffers;
        let flux = BarotropicFlux {
            dt: rhs.dt,
            euler_dt: rhs.euler_dt,
            hu: &transport.hu.data,
            hv: &transport.hv.data,
            face: &transport.face,
            subcell: &transport.subcell,
            eta_rate: &rate_eta.data,
            rivers: self.rivers().map(|rivers| RiverInflow {
                rivers,
                discharge: &transport.discharge,
            }),
            pooled,
        };
        let input_values = &values[rhs.values].values;
        profiling::scope("3d: transport rhs", || {
            self.transport_rhs_into(input_values, rhs.on, flux, rate)
        });
        let tail = profiling::start();
        set_column_sums(sigma, &mut rate.u, rate_hu, elements);
        set_column_sums(sigma, &mut rate.v, rate_hv, elements);
        copy_rows(&mut rate.eta.data, &rate_eta.data, elements);
        copy_rows(&mut rate.ubar.data, &rate_ubar.data, elements);
        copy_rows(&mut rate.vbar.data, &rate_vbar.data, elements);
        profiling::stop("3d: rhs tail", tail);
    }

    fn combine_stage(
        &self,
        state: &Solution3D,
        work: &mut CpuWork,
        input: Option<usize>,
        out: usize,
        elements: Blocks<'_>,
        plan: &StagePlan<'_>,
    ) {
        let StageBuffers {
            inventories, rate, ..
        } = work.stages_mut();
        match input {
            None => combine_stage(&mut inventories[out], state, state, rate, elements, plan),
            Some(input) => {
                let (input, out) = read_write(inventories, input, out);
                combine_stage(out, state, input, rate, elements, plan);
            }
        }
    }

    fn implicit_advection(&self, work: &mut CpuWork, out: usize, elements: Blocks<'_>, dt: &[f64]) {
        let stage = &mut work.stages_mut().inventories[out];
        self.implicit_vertical_advection(stage, elements, dt);
    }

    fn stage_values(
        &self,
        work: &mut CpuWork,
        inventories: usize,
        (read, write): (usize, usize),
        elements: Blocks<'_>,
        end: bool,
    ) {
        let CpuWork {
            buffers, stages, ..
        } = work;
        let conversions = Conversions::of(self, buffers);
        let StageBuffers {
            inventories: all,
            values,
            ..
        } = stages_of(stages);
        let inv = &mut all[inventories];
        if read == write {
            conversions.stage_values(self, inv, &mut values[write], None, elements, end);
        } else {
            let (from, to) = read_write(values, read, write);
            conversions.stage_values(self, inv, to, Some(from), elements, end);
        }
    }

    fn accumulate_stage(
        &self,
        work: &mut CpuWork,
        last: usize,
        elements: Blocks<'_>,
        plan: &StagePlan<'_>,
    ) {
        let StageBuffers {
            inventories, acc, ..
        } = work.stages_mut();
        accumulate_stage(acc, &inventories[last], elements, plan);
    }

    fn finish_substep(
        &self,
        state: &mut Solution3D,
        work: &mut CpuWork,
        result: Option<usize>,
        elements: Blocks<'_>,
    ) {
        let StageBuffers {
            inventories, acc, ..
        } = work.stages_mut();
        let result = match result {
            Some(slot) => &inventories[slot],
            None => &*acc,
        };
        copy_stage_rows(state, result, elements);
    }

    fn substep_values(
        &self,
        state: &Solution3D,
        work: &mut CpuWork,
        (last, start): (usize, usize),
        elements: Blocks<'_>,
    ) {
        let CpuWork {
            buffers, stages, ..
        } = work;
        let conversions = Conversions::of(self, buffers);
        let (from, to) = read_write(&mut stages_of(stages).values, last, start);
        let convert = profiling::start();
        conversions.values_of(state, to, Some(from), elements);
        profiling::stop("3d: hook conversions", convert);
        self.end_density(&mut to.values, elements);
    }

    fn vertical_terms(
        &self,
        columns: Columns,
        state: &mut Solution3D,
        work: &mut CpuWork,
        elements: Blocks<'_>,
        t: f64,
        dt: f64,
        drag: DragKinds,
    ) {
        let CpuWork {
            buffers, stages, ..
        } = work;
        let drag = StepDrag {
            bottom: drag.bottom.then_some(&buffers.drag_rate[..]),
            layers: drag.layers.then_some(&buffers.layer_drag_rate[..]),
        };
        match columns {
            Columns::State => self.vertical_implicit(state, elements, t, dt, drag),
            Columns::Values(slot) => {
                let values = &mut stages_of(stages).values[slot].values;
                self.vertical_implicit(values, elements, t, dt, drag);
            }
        }
    }

    fn restart_substep(
        &self,
        state: &mut Solution3D,
        work: &mut CpuWork,
        start: usize,
        elements: Blocks<'_>,
    ) {
        let CpuWork {
            buffers, stages, ..
        } = work;
        let conversions = Conversions::of(self, buffers);
        let StageValues { values, stash } = &mut stages_of(stages).values[start];
        reset_depth_means(self.sigma(), values, elements);
        self.post_stage(values, elements);
        let convert = profiling::start();
        let Solution3D {
            eta,
            u,
            v,
            temp,
            salt,
            tke,
            gls,
            ..
        } = &mut *state;
        let fields = [u, v, temp, salt, tke, gls]
            .into_iter()
            .zip(inventory_fields(values));
        for (field, (q, c)) in fields.enumerate() {
            if !q.is_empty() {
                let (cells, merged) = (conversions.cells_of(field), conversions.merged_of(field));
                let bathymetry = conversions.bathymetry;
                inventory_of(q, c, &eta.data, cells, bathymetry, merged, elements);
            }
        }
        stash.forget(elements);
        self.mask_stage(values, elements, stash);
        profiling::stop("3d: hook conversions", convert);
    }

    fn end_step(&self, state: &mut Solution3D, work: &mut CpuWork, last: usize) {
        let CpuWork {
            buffers, stages, ..
        } = work;
        let conversions = Conversions::of(self, buffers);
        let all = Blocks::All(state.n_elements);
        // The last stage's values unmasked (the final conversion keeps them
        // where there is no water), and their density the state's
        let StageValues {
            values: concentrations,
            stash,
        } = &mut stages_of(stages).values[last];
        stash.restore_into(concentrations, all);
        stash.forget(all);
        std::mem::swap(&mut state.rho, &mut concentrations.rho);

        // The RK combination of the constant rates reproduces the filtered
        // state only up to round-off, which can leave a dry node a hair below
        // its bed (η < B) and the next pass with a negative depth. Take it
        // exactly: for h̄ ≥ 0, (h̄ + B) − B ≥ 0 in floating point.
        let q_avg = &buffers.q_avg;
        for k in 0..state.n_elements {
            let bed = self.bathymetry().element(ElementIndex::new(k));
            for (i, &b) in bed.iter().enumerate() {
                let idx = k * state.n_nodes + i;
                let (eta, ubar, vbar) = filtered_barotropic_state(q_avg, idx, b);
                state.eta.data[idx] = eta;
                state.ubar.data[idx] = ubar;
                state.vbar.data[idx] = vbar;
            }
        }
        // Inventories back to velocities and concentrations, with the new H_z
        // (the last values where there is no water are the last stage's)
        profiling::scope("split: final conversion", || {
            conversions.to_values(state, concentrations, all, true);
            for (x, y) in inventory_fields_mut(state)
                .into_iter()
                .zip(inventory_fields_mut(concentrations))
            {
                std::mem::swap(x, y);
            }
        });
    }

    fn restore_depth_means(&self, state: &mut Solution3D, work: &mut CpuWork) {
        let sigma = self.sigma();
        let Buffers { mean_u, mean_v, .. } = &mut work.buffers;
        depth_average(sigma, &state.u, mean_u);
        depth_average(sigma, &state.v, mean_v);
        shift_columns(&mut state.u, state.n_levels, mean_u, &state.ubar);
        shift_columns(&mut state.v, state.n_levels, mean_v, &state.vbar);
    }
}

/// A buffer of the barotropic pass: the substep's start `qⁿ` (and its end
/// `qⁿ⁺¹`, written in place), or one of the two stage values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slot {
    Q,
    U1,
    U2,
}

/// How a barotropic stage combines its rate `L(x)` with the substep's
/// values (Shu–Osher form), each in the order of operations of its scheme's
/// [`TimeIntegrator`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Combination {
    /// `x + β·Δt·L(x)`.
    Advance,
    /// SSP-RK3's second stage, `¾qⁿ + ¼x + ¼Δt·L(x)`.
    Rk3Second,
    /// SSP-RK3's third stage, `⅓qⁿ + ⅔x + ⅔Δt·L(x)`, written over `qⁿ`.
    Rk3Third,
    /// SSP-RK(4,3)'s third stage, `⅔qⁿ + ⅓x + ⅙Δt·L(x)`.
    Rk43Third,
}

/// A stage of a barotropic substep: SSP-RK3
///
/// ```text
/// u₁   = qⁿ + Δt·L(qⁿ)
/// u₂   = ¾qⁿ + ¼u₁ + ¼Δt·L(u₁)
/// qⁿ⁺¹ = ⅓qⁿ + ⅔u₂ + ⅔Δt·L(u₂)
/// ```
///
/// or SSP-RK(4,3) ([`SspScheme::Rk43`], the third stage value kept in `u₁`)
///
/// ```text
/// u₁   = qⁿ + ½Δt·L(qⁿ)
/// u₂   = u₁ + ½Δt·L(u₁)
/// u₁  ← ⅔qⁿ + ⅓u₂ + ⅙Δt·L(u₂)
/// qⁿ⁺¹ = u₁ + ½Δt·L(u₁)
/// ```
#[derive(Clone, Copy, Debug)]
pub struct RkStage {
    /// The value the stage's rate is evaluated at.
    pub x: Slot,
    /// The value it writes.
    pub target: Slot,
    pub combination: Combination,
    /// Stage time, as a fraction of the substep.
    pub time: f64,
    /// Weight of the stage's RHS in the substep (Butcher form, e.g.
    /// `qⁿ⁺¹ = qⁿ + Δt(k₁ + k₂ + 4k₃)/6` for SSP-RK3): the weight of its
    /// fluxes in the transport.
    pub weight: f64,
    /// Length of the stage's forward-Euler step `β`, as a fraction of the
    /// substep: the step of its point-implicit damping.
    pub dt_fraction: f64,
}

/// The three stages of [`SSPRK3`], in order.
const SSP_RK3_STAGES: [RkStage; 3] = [
    RkStage {
        x: Slot::Q,
        target: Slot::U1,
        combination: Combination::Advance,
        time: 0.0,
        weight: 1.0 / 6.0,
        dt_fraction: 1.0,
    },
    RkStage {
        x: Slot::U1,
        target: Slot::U2,
        combination: Combination::Rk3Second,
        time: 1.0,
        weight: 1.0 / 6.0,
        dt_fraction: 0.25,
    },
    RkStage {
        x: Slot::U2,
        target: Slot::Q,
        combination: Combination::Rk3Third,
        time: 0.5,
        weight: TWO_THIRDS,
        dt_fraction: TWO_THIRDS,
    },
];

/// The four stages of [`SSPRK43`], in order.
const SSP_RK43_STAGES: [RkStage; 4] = [
    RkStage {
        x: Slot::Q,
        target: Slot::U1,
        combination: Combination::Advance,
        time: 0.0,
        // (half a step through the third stage's weight of `u₂`, as the
        // state takes it: `ONE_THIRD` is not `fl(⅓)`)
        weight: 0.5 * ONE_THIRD,
        dt_fraction: 0.5,
    },
    RkStage {
        x: Slot::U1,
        target: Slot::U2,
        combination: Combination::Advance,
        time: 0.5,
        weight: 0.5 * ONE_THIRD,
        dt_fraction: 0.5,
    },
    RkStage {
        x: Slot::U2,
        target: Slot::U1,
        combination: Combination::Rk43Third,
        time: 1.0,
        weight: 1.0 / 6.0,
        dt_fraction: 1.0 / 6.0,
    },
    RkStage {
        x: Slot::U1,
        target: Slot::Q,
        combination: Combination::Advance,
        time: 0.5,
        weight: 0.5,
        dt_fraction: 0.5,
    },
];

/// The barotropic stages of `scheme`, in order.
pub fn barotropic_stages(scheme: SspScheme) -> &'static [RkStage] {
    match scheme {
        SspScheme::Rk3 => &SSP_RK3_STAGES,
        SspScheme::Rk43 => &SSP_RK43_STAGES,
    }
}

/// The stage's input `x`, its target and `qⁿ` (for the combinations that
/// read it) among the pass's buffers.
fn stage_buffers<'a>(
    stage: &RkStage,
    q: &'a mut SWESolution2D,
    u1: &'a mut SWESolution2D,
    u2: &'a mut SWESolution2D,
) -> (
    &'a SWESolution2D,
    &'a mut SWESolution2D,
    Option<&'a SWESolution2D>,
) {
    match (stage.x, stage.target) {
        (Slot::Q, Slot::U1) => (&*q, u1, None),
        (Slot::U1, Slot::U2) => (&*u1, u2, Some(&*q)),
        (Slot::U2, Slot::Q) => (&*u2, q, None),
        (Slot::U2, Slot::U1) => (&*u2, u1, Some(&*q)),
        (Slot::U1, Slot::Q) => (&*u1, q, None),
        (x, target) => unreachable!("no barotropic stage writes {target:?} from {x:?}"),
    }
}

/// The depth-mean part of the 3D model's drags, frozen over the step, as
/// the barotropic pass applies it ([`barotropic_pass`]).
#[derive(Clone, Copy, Debug, Default)]
pub struct PassDrag<'a> {
    /// The bottom-drag rate `r` (m/s) of every column, `[element][node]`.
    pub bottom: Option<&'a [f64]>,
    /// The column mean `Λ̄` (1/s) of the layer drag of every column
    /// ([`column_drag_rates`]).
    pub column: Option<&'a [f64]>,
}

impl PassDrag<'_> {
    /// The point-implicit factor of `∂(hu, hv)/∂t = −ρ·(hu, hv)`, `ρ = r/h +
    /// Λ̄`, over `dt` at a node of depth `h > 0`, with the bottom-drag rate
    /// `bottom` (`r`, m/s; 0 for none) and the column mean `column` (`Λ̄`,
    /// 1/s; 0 for none): `1/(1 + dt·ρ) = h/(h + dt(r + Λ̄h))`, one division
    /// where `1/(1 + dt(r/h + Λ̄))` takes two (a GPU's few FP64 units feel
    /// each). `None` where nothing drags. The CPU's pass and the device's
    /// (`gpu/src/pass.rs`) both take it.
    #[inline(always)]
    pub fn factor(h: f64, bottom: f64, column: f64, dt: f64) -> Option<f64> {
        let drag = bottom + column * h;
        if drag > 0.0 {
            Some(h / (h + dt * drag))
        } else {
            None
        }
    }

    /// `∂(hu, hv)/∂t = −ρ·(hu, hv)` with `ρ = r/h + Λ̄` over `dt`,
    /// point-implicitly with the new depth, on element `k`'s rows (`nn`
    /// nodes): `(hu, hv) ← (hu, hv)/(1 + dt·ρ)` ([`Self::factor`]), which
    /// only ever shrinks the transport.
    #[inline]
    fn damp(&self, k: usize, nn: usize, h: &[f64], hu: &mut [f64], hv: &mut [f64], dt: f64) {
        if self.bottom.is_none() && self.column.is_none() {
            return;
        }
        let columns = h.iter().zip(hu.iter_mut()).zip(hv.iter_mut());
        for (i, ((&h, hu), hv)) in columns.enumerate() {
            if h <= 0.0 {
                continue;
            }
            let idx = k * nn + i;
            let bottom = self.bottom.map_or(0.0, |r| r[idx]);
            let column = self.column.map_or(0.0, |c| c[idx]);
            if let Some(factor) = Self::factor(h, bottom, column, dt) {
                *hu *= factor;
                *hv *= factor;
            }
        }
    }
}

/// The rates of a barotropic stage: the 2D module's RHS (with the rivers),
/// the slow forcing `G` added to it, the face mass fluxes of the RHS, and
/// the drag.
#[derive(Clone, Copy)]
struct StageRates<'a> {
    rhs: &'a SWESolution2D,
    forcing: &'a SWESolution2D,
    face_mass: &'a [f64],
    subcell_mass: &'a [f64],
    drag: PassDrag<'a>,
}

/// What a barotropic stage adds to the pass's sums: its start value's
/// transport and its face fluxes with weight `transport` to DU_avg2, and,
/// at the first stage of a substep, its start value (the state after the
/// previous substep) with the filter's weight `average` to the average.
#[derive(Clone, Copy)]
struct PassWeights {
    transport: f64,
    average: Option<f64>,
}

/// One SSP-RK3 stage of a barotropic substep of `dt` from the stage's start
/// value `x` (and `qⁿ`, `start`, for the second stage), in one element-block
/// pass:
/// - the stage combination with the rate `L(x) = RHS + G` into `target`, as
///   [`SSPRK3`] evaluates it, bit for bit; the third stage writes `qⁿ⁺¹`
///   over `qⁿ` (`target` holds `qⁿ`);
/// - the depth-mean part of the drags, `∂(hu, hv)/∂t = −ρ·(hu, hv)` with
///   `ρ = r/h + Λ̄`, point-implicitly with the new depth: `(hu, hv) ←
///   (hu, hv)/(1 + dt_s·ρ)`, `dt_s` the stage's forward-Euler step (it only
///   ever shrinks the transport);
/// - the stage's contributions to DU_avg2 and to the filtered average
///   ([`PassWeights`]);
/// - then `finish(k, rows, x's rows, dt_s)` of every element's new value (the
///   2D module's damping and post-processing,
///   [`BarotropicPhysics::finish_stage_element`]), whose clips it returns.
///
/// One pass instead of a serial sweep per operation: the 2D state is
/// streamed once per stage, on every thread.
#[allow(clippy::type_complexity)]
fn barotropic_stage(
    stage: RkStage,
    x: &SWESolution2D,
    start: Option<&SWESolution2D>,
    rates: StageRates<'_>,
    dt: f64,
    weights: PassWeights,
    target: &mut SWESolution2D,
    transport: &mut BarotropicTransport,
    average: &mut SWESolution2D,
    finish: Option<&(dyn Fn(usize, [&mut [f64]; 3], [&[f64]; 3], f64) -> usize + Sync)>,
) -> usize {
    let (ne, nn) = (x.n_elements, x.n_nodes);
    let n_face = rates.face_mass.len() / ne.max(1);
    let n_sub = rates.subcell_mass.len() / ne.max(1);
    let dt_stage = stage.dt_fraction * dt;
    let [h, hu, hv] = &mut target.data;
    let [avg_h, avg_hu, avg_hv] = &mut average.data;
    let outputs = [
        &mut h[..],
        hu,
        hv,
        &mut transport.hu.data[..],
        &mut transport.hv.data[..],
        &mut transport.face[..],
        &mut transport.subcell[..],
        avg_h,
        avg_hu,
        avg_hv,
    ];
    reduce_blocks(
        ne,
        outputs,
        || (),
        |_,
         k,
         [
            h,
            hu,
            hv,
            tr_hu,
            tr_hv,
            tr_face,
            tr_subcell,
            avg_h,
            avg_hu,
            avg_hv,
        ]| {
            let nodes = k * nn..(k + 1) * nn;
            for (var, new) in [&mut *h, &mut *hu, &mut *hv].into_iter().enumerate() {
                let x = &x.data[var][nodes.clone()];
                let rhs = &rates.rhs.data[var][nodes.clone()];
                let forcing = &rates.forcing.data[var][nodes.clone()];
                let rate = |i: usize| rhs[i] + forcing[i];
                match stage.combination {
                    Combination::Advance => {
                        let step = stage.dt_fraction * dt;
                        for (i, (new, &x)) in new.iter_mut().zip(x).enumerate() {
                            *new = x + step * rate(i);
                        }
                    }
                    Combination::Rk3Second => {
                        let start = start.expect("the second stage combines with qⁿ");
                        let start = &start.data[var][nodes.clone()];
                        for (i, (new, (&x, &q))) in
                            new.iter_mut().zip(x.iter().zip(start)).enumerate()
                        {
                            *new = q * 0.75 + 0.25 * x + 0.25 * dt * rate(i);
                        }
                    }
                    Combination::Rk3Third => {
                        for (i, (new, &x)) in new.iter_mut().zip(x).enumerate() {
                            *new = *new * ONE_THIRD + TWO_THIRDS * x + TWO_THIRDS * dt * rate(i);
                        }
                    }
                    Combination::Rk43Third => {
                        let start = start.expect("the third stage combines with qⁿ");
                        let start = &start.data[var][nodes.clone()];
                        let step = stage.dt_fraction * dt;
                        for (i, (new, (&x, &q))) in
                            new.iter_mut().zip(x.iter().zip(start)).enumerate()
                        {
                            *new = q * TWO_THIRDS + ONE_THIRD * x + step * rate(i);
                        }
                    }
                }
            }
            rates.drag.damp(k, nn, h, hu, hv, dt_stage);
            let c = weights.transport;
            for (sum, var) in [(tr_hu, SWE_VAR_HU), (tr_hv, SWE_VAR_HV)] {
                for (a, &b) in sum.iter_mut().zip(&x.data[var][nodes.clone()]) {
                    *a += c * b;
                }
            }
            let faces = &rates.face_mass[k * n_face..(k + 1) * n_face];
            for (a, &b) in tr_face.iter_mut().zip(faces) {
                *a += c * b;
            }
            // NaN (a stage without subcells) stays NaN
            let subcells = &rates.subcell_mass[k * n_sub..(k + 1) * n_sub];
            for (a, &b) in tr_subcell.iter_mut().zip(subcells) {
                *a += c * b;
            }
            if let Some(w) = weights.average {
                for (var, sum) in [avg_h, avg_hu, avg_hv].into_iter().enumerate() {
                    for (a, &b) in sum.iter_mut().zip(&x.data[var][nodes.clone()]) {
                        *a += w * b;
                    }
                }
            }
            finish.map_or(0, |finish| {
                let from = [0, 1, 2].map(|var| &x.data[var][nodes.clone()]);
                finish(k, [h, hu, hv], from, dt_stage)
            })
        },
        || 0,
        |a, b| a + b,
    )
}

/// What a barotropic pass takes, on global substeps ([`barotropic_pass`]) or
/// local time steps ([`barotropic_pass_local`]).
#[derive(Clone, Copy)]
pub struct PassInputs<'a> {
    /// The filter: `n_bt` substeps per baroclinic step, the window's
    /// weights.
    pub filter: &'a BarotropicFilter,
    /// The substeps' scheme.
    pub scheme: SspScheme,
    /// The pass's start `tⁿ` (s).
    pub t: f64,
    /// The substep `Δt/n_bt` (s).
    pub dt_bt: f64,
    /// The step average of the slow forcing, `(0, G_hu, G_hv)` (m²/s²).
    pub forcing: &'a SWESolution2D,
    /// The depth-mean part of the drags.
    pub drag: PassDrag<'a>,
    /// The 3D model's rivers, if any.
    pub rivers: Option<&'a RiverSources>,
}

/// The work buffers of a barotropic pass on global substeps
/// ([`barotropic_pass`]): its first two stage values, a stage's 2D RHS and
/// its face and subcell mass fluxes and volume sources.
pub struct PassWork {
    u1: SWESolution2D,
    u2: SWESolution2D,
    k_2d: SWESolution2D,
    face_mass: Vec<f64>,
    subcell_mass: Vec<f64>,
    stage_mass_source: Vec<f64>,
}

impl PassWork {
    /// For `n_elements` elements of `ops`.
    pub fn new(n_elements: usize, ops: &DGOperators2D) -> Self {
        let (ne, nn) = (n_elements, ops.n_nodes);
        Self {
            u1: SWESolution2D::new(ne, nn),
            u2: SWESolution2D::new(ne, nn),
            k_2d: SWESolution2D::new(ne, nn),
            face_mass: vec![0.0; ne * 4 * ops.n_face_nodes],
            subcell_mass: vec![0.0; ne * subcell_interfaces(ops.n_1d)],
            stage_mass_source: vec![0.0; ne * nn],
        }
    }
}

/// Step 2 of [`ModeSplitIntegrator::step`] on global substeps: the filtered
/// barotropic pass from the transport `q` at `pass.t`, the filter's
/// `weights().len()` substeps of `pass.dt_bt` in `pass.scheme`. Every stage
/// takes the 2D module's rate with its face and subcell mass fluxes and its
/// volume sources, adds the rivers' discharge to it, and runs
/// [`barotropic_stage`]: the combination with `G`, the drags' depth-mean
/// part, the sums, the 2D module's damping and post-processing. `q` ends as
/// the last substep's state, `q_avg` as the filtered average (without the
/// 2D module's post-processing, which the caller applies) and `transport`
/// as the step's barotropic transport ([`BarotropicTransport`]), both
/// summed from zero.
pub fn barotropic_pass<B: BarotropicPhysics>(
    barotropic: &B,
    pass: PassInputs<'_>,
    work: &mut PassWork,
    q: &mut SWESolution2D,
    q_avg: &mut SWESolution2D,
    transport: &mut BarotropicTransport,
) {
    let PassInputs {
        filter,
        scheme,
        t,
        dt_bt,
        forcing,
        drag,
        rivers,
    } = pass;
    let PassWork {
        u1,
        u2,
        k_2d,
        face_mass,
        subcell_mass,
        stage_mass_source,
    } = work;
    let (n_bt, nn) = (filter.n_bt(), q.n_nodes);
    q_avg.fill(0.0);
    transport.clear();
    // The filter's weight of the state the next substep starts from
    let mut pending_weight = None;
    for (m, &w_secondary) in filter.secondary_weights().iter().enumerate() {
        let t_m = t + m as f64 * dt_bt;
        for &stage in barotropic_stages(scheme) {
            let time = t_m + stage.time * dt_bt;
            // The stage's start value `x`, the value it writes, and `qⁿ`
            // for the combinations that read it. SSP-RK3's third stage
            // writes `qⁿ⁺¹` in place, reading each node's `qⁿ` before
            let (x, target, start) = stage_buffers(&stage, q, u1, u2);
            profiling::scope("bt: rhs", || {
                barotropic.compute_rhs_mass_fluxes_into(x, time, k_2d, face_mass, subcell_mass)
            });
            let c = w_secondary * stage.weight / n_bt as f64;
            if barotropic.mass_sources_into(x, time, stage_mass_source) {
                for (mean, &s) in transport
                    .mass_source
                    .data
                    .iter_mut()
                    .zip(&*stage_mass_source)
                {
                    *mean += c * s;
                }
            }
            if let Some(rivers) = rivers {
                for (i, mean) in transport.discharge.iter_mut().enumerate() {
                    let discharge = rivers.discharge(i, time);
                    let k = rivers.element(i).as_usize();
                    for (h, s) in k_2d.data[SWE_VAR_H][k * nn..(k + 1) * nn]
                        .iter_mut()
                        .zip(rivers.share(i))
                    {
                        *h += discharge * s;
                    }
                    *mean += c * discharge;
                }
            }
            let rates = StageRates {
                rhs: k_2d,
                forcing,
                face_mass,
                subcell_mass,
                drag,
            };
            let weights = PassWeights {
                transport: c,
                average: pending_weight.take(),
            };
            let finish = |k: usize, rows: [&mut [f64]; 3], from: [&[f64]; 3], dt: f64| {
                barotropic.finish_stage_element(k, rows, from, dt)
            };
            let by_element = barotropic.finishes_by_element();
            let clips = profiling::scope("bt: fused stage", || {
                barotropic_stage(
                    stage,
                    x,
                    start,
                    rates,
                    dt_bt,
                    weights,
                    target,
                    transport,
                    q_avg,
                    by_element.then_some(&finish as _),
                )
            });
            if by_element {
                barotropic.record_clips(clips);
            } else {
                barotropic.implicit_damping(target, x, stage.dt_fraction * dt_bt);
                barotropic.post_process(target);
            }
        }
        pending_weight = Some(filter.weights()[m]);
    }
    if let Some(w) = pending_weight {
        q_avg.axpy(w, q);
    }
}

/// Step 2 of [`ModeSplitIntegrator::step`] on local time steps: the
/// filtered barotropic pass from the transport `q` at `pass.t`, the filter's
/// `weights().len()` coarse substeps of `pass.dt_bt`, each a
/// [`MultirateStepper::schedule`] of `local`'s levels
/// ([`LocalPass::assign_levels`]). Element k's stage s, whose RHS follows
/// level `r = rates(s)[k]`, enters `DU_avg2` with `W_m b_s / (n_bt 2^r)`.
/// `q`, `q_avg` and `transport` end as [`barotropic_pass`] leaves them.
pub fn barotropic_pass_local<B: BarotropicPhysics>(
    barotropic: &B,
    pass: PassInputs<'_>,
    local: &mut LocalPass,
    q: &mut SWESolution2D,
    q_avg: &mut SWESolution2D,
    transport: &mut BarotropicTransport,
) {
    let PassInputs {
        filter,
        scheme,
        t,
        dt_bt,
        forcing,
        drag,
        rivers,
    } = pass;
    q_avg.fill(0.0);
    transport.clear();
    let mut clips = 0;
    for (m, &w_secondary) in filter.secondary_weights().iter().enumerate() {
        let step = CoarseStep {
            t: t + m as f64 * dt_bt,
            dt: dt_bt,
            w_secondary,
            n_bt: filter.n_bt(),
            scheme,
            forcing,
            drag,
            rivers,
        };
        clips += profiling::scope("bt: multirate substep", || {
            local.coarse_step(barotropic, q, step, transport)
        });
        q_avg.axpy(filter.weights()[m], q);
    }
    barotropic.record_clips(clips);
}

/// `(η, ū, v̄)` of the filtered transport `[h, hu, hv]` at a node, over bed
/// `b` (`ū = 0` where the filtered depth is not positive).
pub fn filtered_state([h, hu, hv]: [f64; 3], b: f64) -> (f64, f64, f64) {
    if h > 0.0 {
        let inv_h = 1.0 / h;
        (h + b, hu * inv_h, hv * inv_h)
    } else {
        (h + b, 0.0, 0.0)
    }
}

/// [`filtered_state`] at node `idx` of `q_avg`.
fn filtered_barotropic_state(q_avg: &SWESolution2D, idx: usize, b: f64) -> (f64, f64, f64) {
    filtered_state(node_transport(q_avg, idx), b)
}

/// `[h, hu, hv]` at node `idx` of `q`.
fn node_transport(q: &SWESolution2D, idx: usize) -> [f64; 3] {
    [
        q.data[SWE_VAR_H][idx],
        q.data[SWE_VAR_HU][idx],
        q.data[SWE_VAR_HV][idx],
    ]
}

/// The constant barotropic rates of a step `dt` at one node, from `ηⁿ`,
/// `ūⁿ`, `v̄ⁿ` (`start`) to the filtered transport `filtered` over the bed
/// `b` ([`filtered_state`]): of `η`, `ū`, `v̄`, and of the transport `Dū`,
/// `Dv̄`.
pub fn barotropic_node_rates(start: [f64; 3], filtered: [f64; 3], b: f64, dt: f64) -> [f64; 5] {
    let (eta, ubar, vbar) = filtered_state(filtered, b);
    let [eta_n, ubar_n, vbar_n] = start;
    let (depth, depth_n) = (eta - b, eta_n - b);
    [
        (eta - eta_n) / dt,
        (ubar - ubar_n) / dt,
        (vbar - vbar_n) / dt,
        (depth * ubar - depth_n * ubar_n) / dt,
        (depth * vbar - depth_n * vbar_n) / dt,
    ]
}

/// [`barotropic_node_rates`] of every node, from `state`'s `η`, `ū`, `v̄`
/// to the filtered transport `q_avg` over a step `dt`, into `rates` (of
/// `η`, `ū`, `v̄`, `Dū`, `Dv̄`).
pub fn barotropic_rates(
    state: &Solution3D,
    bathymetry: &Bathymetry2D,
    q_avg: &SWESolution2D,
    dt: f64,
    mut rates: [&mut DGSolution2D; 5],
) {
    for k in 0..state.n_elements {
        let bed = bathymetry.element(ElementIndex::new(k));
        for (i, &b) in bed.iter().enumerate() {
            let idx = k * state.n_nodes + i;
            let start = [
                state.eta.data[idx],
                state.ubar.data[idx],
                state.vbar.data[idx],
            ];
            let node = barotropic_node_rates(start, node_transport(q_avg, idx), b, dt);
            for (rate, r) in rates.iter_mut().zip(node) {
                rate.data[idx] = r;
            }
        }
    }
}

/// The column mean `Λ̄ = Σ_l Δσ_l λ_l` of the layer-drag rates `rates`
/// (`[element][node][level]`, `d_sigma.len()` levels) of every column, into
/// `out` (`[element][node]`): the layer drag's depth-mean part, which the
/// barotropic pass applies ([`PassDrag::column`]).
pub fn column_drag_rates(d_sigma: &[f64], rates: &[f64], out: &mut [f64]) {
    for (mean, rates) in out.iter_mut().zip(rates.chunks_exact(d_sigma.len())) {
        *mean = rates.iter().zip(d_sigma).map(|(r, ds)| r * ds).sum();
    }
}

/// One element's part of [`pooled_elements`], of its `n_nodes` nodes: from
/// `node(i)`, node `i`'s `[∂η/∂t, ∇·DU_avg2, S̄_h, ηⁿ, B]` (the rate over
/// the step, the divergence of the pass's transport, the 2D module's mean
/// volume source, the level at the step's start and the bed) and
/// `source(i)`, the rivers' volume rate there (m/s), each column's water
/// that no flux of the pass carried to `column_source(i, value)`; whether
/// the pass balanced the element only as a whole.
pub fn pooled_element(
    n_nodes: usize,
    node: impl Fn(usize) -> [f64; 5],
    source: impl Fn(usize) -> f64,
    dt: f64,
    mut column_source: impl FnMut(usize, f64),
) -> bool {
    let (mut residual, mut scale, mut depth) = (0.0_f64, 0.0_f64, 0.0_f64);
    // The largest relative change of a column's volume that its layers
    // would not carry (a tracer's constancy error there)
    let mut constancy = 0.0_f64;
    for i in 0..n_nodes {
        let [rate, div, mass, eta, b] = node(i);
        let source = source(i);
        column_source(i, rate + div - source);
        let r = (rate + div - source - mass).abs();
        residual = residual.max(r);
        scale = scale
            .max(rate.abs())
            .max(div.abs())
            .max(source)
            .max(mass.abs());
        depth = depth.max(eta - b);
        constancy = constancy.max(r * dt / (eta - b).max(MIN_COLUMN_VOLUME_DEPTH));
    }
    // Relative to the flow, and not round-off of a fluid at rest; or large
    // against a thin column's own water (a film at a wetting front, whose
    // tracers it would otherwise skew)
    (residual > NODAL_IDENTITY_TOLERANCE * scale && residual * dt > DEPTH_ROUND_OFF * depth)
        || constancy > CONSTANCY_TOLERANCE
}

/// The elements where the pass broke the nodal identity
/// `∂η/∂t = −∇·DU_avg2` (`WetDry` subcells, the positivity limiter), whose
/// nodal residual is water moved between their nodes, into `pooled`; and the
/// water of every column that no flux of the pass carried,
/// `∂η/∂t + ∇·DU_avg2` less the rivers', into `column_source` (m/s): from
/// `eta` (`ηⁿ`), the rate `rate_eta` of the step `dt`, the divergence
/// `divergence` of the pass's transport and its mean volume sources
/// `transport.mass_source`, and the rivers ([`pooled_element`]).
#[allow(clippy::too_many_arguments)]
pub fn pooled_elements(
    eta: &[f64],
    bathymetry: &Bathymetry2D,
    rate_eta: &DGSolution2D,
    divergence: &DGSolution2D,
    transport: &BarotropicTransport,
    rivers: Option<RiverInflow<'_>>,
    dt: f64,
    column_source: &mut [f64],
    pooled: &mut [bool],
) {
    let nn = rate_eta.n_nodes;
    for (k, mark) in pooled.iter_mut().enumerate() {
        let bed = bathymetry.element(ElementIndex::new(k));
        let node = |i: usize| {
            let idx = k * nn + i;
            [
                rate_eta.data[idx],
                divergence.data[idx],
                transport.mass_source.data[idx],
                eta[idx],
                bed[i],
            ]
        };
        *mark = pooled_element(
            nn,
            node,
            |i| rivers.map_or(0.0, |r| r.volume_rate(k, i)),
            dt,
            |i, s| column_source[k * nn + i] = s,
        );
    }
}

/// What the layers and the pass of a column on two beds owe each other
/// (module docs, "Two beds"), by `κ = D/D′`, the pass's depth over the
/// layers'. All 1 over one bed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwoBeds {
    /// `κ`: the pass's share of a force between the depth mean and the shear
    /// (per area)
    pub exchange: f64,
    /// `min(1, κ⁻³)`: what the layers' drag rates are taken at
    pub layer_drag: f64,
    /// `max(κ, κ⁻²)`: the pass's drag on the depth mean over the layers'
    /// (per area; so the rates `1/s` of a column's drag, too)
    pub pass_drag: f64,
}

impl TwoBeds {
    /// One bed under both.
    pub const ONE: Self = Self {
        exchange: 1.0,
        layer_drag: 1.0,
        pass_drag: 1.0,
    };

    /// For a column `layers` deep on the layers' bed and `own` deep on the
    /// 2D module's. A pass that is dry over the layers takes nothing from
    /// them (`κ = 0`), and their drag is their own; [`Self::ONE`] without
    /// layers.
    #[inline]
    pub fn new(layers: f64, own: f64) -> Self {
        if layers <= 0.0 {
            return Self::ONE;
        }
        if own <= 0.0 {
            return Self {
                exchange: 0.0,
                ..Self::ONE
            };
        }
        let k = own / layers;
        let inverse_square = 1.0 / (k * k);
        Self {
            exchange: k,
            layer_drag: (inverse_square / k).min(1.0),
            pass_drag: k.max(inverse_square),
        }
    }
}

/// Barotropic transport `(h, hu, hv)` of `state` with `h = η − B`.
pub fn to_transport(state: &Solution3D, bathymetry: &Bathymetry2D, q: &mut SWESolution2D) {
    for k in 0..state.n_elements {
        let bed = bathymetry.element(ElementIndex::new(k));
        for (i, &b) in bed.iter().enumerate() {
            let idx = k * state.n_nodes + i;
            let h = state.eta.data[idx] - b;
            q.data[SWE_VAR_H][idx] = h;
            q.data[SWE_VAR_HU][idx] = h * state.ubar.data[idx];
            q.data[SWE_VAR_HV][idx] = h * state.vbar.data[idx];
        }
    }
}

/// Depth average of every column of a 3D field.
fn depth_average(sigma: &SigmaGrid, field: &[f64], out: &mut DGSolution2D) {
    let (nl, nn) = (sigma.n_levels(), out.n_nodes);
    for_each_block(
        out.n_elements,
        [&mut out.data[..]],
        || (),
        |_, k, [means]| {
            let columns = &field[k * nn * nl..(k + 1) * nn * nl];
            for (mean, column) in means.iter_mut().zip(columns.chunks_exact(nl)) {
                *mean = sigma.depth_average(column);
            }
        },
    );
}

/// Replace the sum of every column of an inventory tendency by `rate`,
/// sharing the difference out by the layer fractions `Δσ_l`.
fn set_column_sums(sigma: &SigmaGrid, field: &mut [f64], rate: &DGSolution2D, elements: Blocks) {
    let (d_sigma, nn) = (sigma.d_sigma(), rate.n_nodes);
    for_each_block(
        elements,
        [field],
        || (),
        |_, k, [columns]| {
            let rates = &rate.data[k * nn..(k + 1) * nn];
            for (column, &r) in columns.chunks_exact_mut(d_sigma.len()).zip(rates) {
                let difference = r - column.iter().sum::<f64>();
                for (x, &ds) in column.iter_mut().zip(d_sigma) {
                    *x += ds * difference;
                }
            }
        },
    );
}

/// The fields of a [`Solution3D`] that no 3D stage reads from the stage
/// values, so the stages do not carry them: `w` (Ω for output and the time
/// step, made after the step), `rho` (the stage values' density is the
/// stage hook's, of its limited tracers) and the eddy coefficients (the
/// vertical diffusion's, after the stages).
fn diagnostics(state: &mut Solution3D) -> [&mut Vec<f64>; 4] {
    [
        &mut state.w,
        &mut state.rho,
        &mut state.eddy_viscosity,
        &mut state.eddy_diffusivity,
    ]
}

/// `to = from`, in parallel when the lengths agree.
fn copy_field(to: &mut Vec<f64>, from: &[f64]) {
    if to.len() == from.len() {
        update_with(to, from, |x, y| *x = y);
    } else {
        to.clear();
        to.extend_from_slice(from);
    }
}

/// The fields a 3D step carries as inventories `H φ`: `u, v, temp, salt`
/// over the layers, then the turbulence `tke, gls` over the w-cells (empty
/// without a prognostic closure).
fn inventory_fields(state: &Solution3D) -> [&Vec<f64>; 6] {
    [
        &state.u,
        &state.v,
        &state.temp,
        &state.salt,
        &state.tke,
        &state.gls,
    ]
}

/// [`inventory_fields`], mutably.
fn inventory_fields_mut(state: &mut Solution3D) -> [&mut Vec<f64>; 6] {
    [
        &mut state.u,
        &mut state.v,
        &mut state.temp,
        &mut state.salt,
        &mut state.tke,
        &mut state.gls,
    ]
}

/// How many of [`inventory_fields`] live on the layers.
const N_LAYER_FIELDS: usize = 4;
/// The first inventory fields are the momentum's (`u`, `v`).
const N_MOMENTUM_FIELDS: usize = 2;

/// Shift the columns of `elements` of `state.u` and `state.v` uniformly so
/// that their depth means are `ū` and `v̄` (as [`depth_average`] and
/// [`shift_columns`] do for every column).
fn reset_depth_means(sigma: &SigmaGrid, state: &mut Solution3D, elements: Blocks) {
    let (nn, nl) = (state.n_nodes, state.n_levels);
    let Solution3D {
        u, v, ubar, vbar, ..
    } = state;
    for_each_block(
        elements,
        [&mut u[..], &mut v[..]],
        || (),
        |_, k, [u, v]| {
            let nodes = k * nn..(k + 1) * nn;
            for (field, means) in [
                (u, &ubar.data[nodes.clone()]),
                (v, &vbar.data[nodes.clone()]),
            ] {
                for (column, &target) in field.chunks_exact_mut(nl).zip(means) {
                    let shift = target - sigma.depth_average(column);
                    column.iter_mut().for_each(|x| *x += shift);
                }
            }
        },
    );
}

/// Shift every column uniformly so its depth mean goes from `from` to `to`.
/// The σ-layer fractions sum to one, so a uniform shift changes the depth mean
/// by exactly the shift.
fn shift_columns(field: &mut [f64], n_levels: usize, from: &DGSolution2D, to: &DGSolution2D) {
    let nn = from.n_nodes;
    for_each_block(
        from.n_elements,
        [field],
        || (),
        |_, k, [columns]| {
            let nodes = k * nn..(k + 1) * nn;
            let shifts = from.data[nodes.clone()].iter().zip(&to.data[nodes]);
            for (column, (&a, &b)) in columns.chunks_exact_mut(n_levels).zip(shifts) {
                let shift = b - a;
                column.iter_mut().for_each(|x| *x += shift);
            }
        },
    );
}

impl<W: Send + Sync> IntegratorInfo for ModeSplitIntegrator<W> {
    fn name(&self) -> &'static str {
        match self.baroclinic_scheme {
            SspScheme::Rk3 => "mode-split-filtered-ssprk3",
            SspScheme::Rk43 => "mode-split-filtered-ssprk43",
        }
    }

    /// Second order: the slow coupling is third order (AB3) and the 3D stages
    /// see the barotropic state interpolated linearly. The filter's residual
    /// barotropic damping is formally first order but ≈ 1e-3 times smaller
    /// than a plain average's (see [`BarotropicFilter`]).
    fn order(&self) -> usize {
        2
    }

    fn n_stages(&self) -> usize {
        self.baroclinic_scheme.stages().len()
    }

    fn is_ssp(&self) -> bool {
        false
    }

    fn stage_times(&self, dt: f64) -> Vec<f64> {
        self.baroclinic_scheme.stage_times(dt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::time::Integrable;
    use crate::time::{StageWorkspace, TimeIntegrator};

    /// The pass's drag factor with its one division is the point-implicit
    /// `1/(1 + dt(r/h + Λ̄))` to round-off, from films to deep columns and
    /// weak to stiff drags, at most 1 and positive; nothing drags without
    /// a rate.
    #[test]
    fn the_pass_drag_factor_is_the_point_implicit_one() {
        for h in [1e-6, 0.05, 1.0, 30.0, 400.0] {
            for (bottom, column) in [(2.5e-3, 0.0), (0.0, 1e-4), (3e-2, 5e-3), (1e-9, 0.0)] {
                for dt in [0.5, 7.0, 120.0] {
                    let factor = PassDrag::factor(h, bottom, column, dt).expect("a drag");
                    let two_divisions = 1.0 / (1.0 + dt * (bottom / h + column));
                    assert!(
                        (factor - two_divisions).abs() <= 4.0 * f64::EPSILON * two_divisions,
                        "h {h}, r {bottom}, Λ {column}, dt {dt}: {factor} against {two_divisions}"
                    );
                    assert!(factor > 0.0 && factor <= 1.0);
                }
            }
            assert_eq!(PassDrag::factor(h, 0.0, 0.0, 60.0), None);
        }
    }

    /// The drag over two beds ([`TwoBeds`]) takes energy out of every column,
    /// however sheared, and without shear it is the 2D friction on the
    /// pass's own speed, `C_d|U/D|U/D`. For `D/D′` from 1/20 to 20 and depth
    /// means `ū` against shears `u_b − ū` in any direction, from e⁻⁴ to e⁴ of
    /// it: what the pass loses, `U/D` times its force, and the shear, `u_b −
    /// ū` times the layers', is
    /// `r′(u_b² + (max(1, κ⁻³) − 1) ū²)`.
    ///
    /// The layers at `r` itself and the pass at `κ⁻² r` on both parts (the
    /// unsheared drag's factor, the control) add energy.
    #[test]
    fn the_drag_over_two_beds_never_adds_energy() {
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut random = |lo: f64, hi: f64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            lo + (hi - lo) * (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let dot = |a: [f64; 2], b: [f64; 2]| a[0] * b[0] + a[1] * b[1];
        let cd = 2.5e-3;
        let mut control = 0.0_f64;
        for _ in 0..10_000 {
            let (layers, ln) = (random(1.0, 300.0), 20.0_f64.ln());
            let k = random(-ln, ln).exp();
            let two = TwoBeds::new(layers, k * layers);
            let mean = [random(-1.0, 1.0), random(-1.0, 1.0)];
            let size = random(-4.0, 4.0).exp();
            let shear = [size * random(-1.0, 1.0), size * random(-1.0, 1.0)];
            let bottom = [mean[0] + shear[0], mean[1] + shear[1]];
            let rate = cd * dot(bottom, bottom).sqrt();

            let r = two.layer_drag * rate;
            let pass = [0, 1].map(|i| two.exchange * r * shear[i] + two.pass_drag * r * mean[i]);
            let loss = dot(mean, pass) / k + r * dot(bottom, shear);
            let more = (k.powi(-3).max(1.0) - 1.0) * dot(mean, mean);
            let expected = r * (dot(bottom, bottom) + more);
            let scale = r * (dot(mean, mean) * k.powi(-3).max(1.0) + dot(shear, shear));
            assert!(
                (loss - expected).abs() < 1e-12 * scale && loss > 0.0,
                "D/D′ {k}: {loss:.3e} against {expected:.3e}"
            );
            let unscaled = [0, 1].map(|i| rate * (shear[i] + mean[i]) / (k * k));
            let loss = dot(mean, unscaled) / k + rate * dot(bottom, shear);
            control = control.min(loss / (rate * dot(bottom, bottom)));

            // Without shear, on the pass's speed
            let speed = [mean[0] / k, mean[1] / k];
            let r = two.layer_drag * cd * dot(mean, mean).sqrt();
            for i in 0..2 {
                let friction = cd * dot(speed, speed).sqrt() * speed[i];
                let drag = two.pass_drag * r * mean[i];
                assert!(
                    (drag - friction).abs() <= 1e-12 * friction.abs(),
                    "D/D′ {k}"
                );
            }
        }
        assert!(control < -1.0, "the control takes energy: {control}");
        for (layers, own) in [(7.0, 7.0), (0.0, 3.0), (-1.0, -2.0)] {
            assert_eq!(TwoBeds::new(layers, own), TwoBeds::ONE);
        }
        // A pass that is dry over the layers takes nothing, as one that is
        // nearly dry takes nearly nothing
        for own in [0.0, -0.5] {
            assert_eq!(TwoBeds::new(3.0, own).exchange, 0.0);
            assert_eq!(TwoBeds::new(3.0, own).layer_drag, 1.0);
        }
    }

    /// A stage stash puts the columns it is told at rest and gives them
    /// back, on all elements and on a list, the other columns untouched.
    #[test]
    fn a_stage_stash_masks_columns_and_restores_them() {
        let (ne, nn, nl) = (4, 3, 2);
        let mut state = Solution3D::new(ne, nn, nl);
        for (i, eta) in state.eta.data.iter_mut().enumerate() {
            *eta = 0.25 * i as f64;
        }
        for i in 0..ne * nn {
            state.ubar.data[i] = 10.0 + i as f64;
            state.vbar.data[i] = 20.0 + i as f64;
        }
        for i in 0..ne * nn * nl {
            state.u[i] = 1.0 + i as f64;
            state.v[i] = -1.0 - i as f64;
        }
        let fields = |s: &Solution3D| {
            (
                s.u.clone(),
                s.v.clone(),
                s.ubar.data.clone(),
                s.vbar.data.clone(),
            )
        };
        let original = fields(&state);
        // Every other column, told by its index and its surface
        let thin = |idx: usize, eta: f64| {
            assert_eq!(eta, 0.25 * idx as f64);
            idx % 2 == 1
        };
        let mut stash = StageStash::default();
        // Nothing kept yet
        stash.restore_into(&mut state, Blocks::All(ne));
        stash.forget(Blocks::All(ne));
        assert_eq!(fields(&state), original);

        let listed = [1u32, 2];
        for elements in [Blocks::list(ne, &listed), Blocks::All(ne)] {
            let masked = |idx: usize| idx % 2 == 1 && elements.iter().any(|k| k == idx / nn);
            stash.mask(&mut state, elements, thin);
            for idx in 0..ne * nn {
                assert_eq!(stash.is_masked(idx), masked(idx), "column {idx}");
                let keep = if masked(idx) { 0.0 } else { 1.0 };
                assert_eq!(state.ubar.data[idx], keep * original.2[idx]);
                assert_eq!(state.vbar.data[idx], keep * original.3[idx]);
                for i in idx * nl..(idx + 1) * nl {
                    assert_eq!(state.u[i], keep * original.0[i]);
                    assert_eq!(state.v[i], keep * original.1[i]);
                }
            }
            // Into another buffer: the masked columns' values, nothing else
            let mut other = Solution3D::new(ne, nn, nl);
            stash.restore_into(&mut other, Blocks::All(ne));
            for idx in 0..ne * nn {
                let kept = if masked(idx) { 1.0 } else { 0.0 };
                assert_eq!(other.ubar.data[idx], kept * original.2[idx]);
                for i in idx * nl..(idx + 1) * nl {
                    assert_eq!(other.u[i], kept * original.0[i]);
                    assert_eq!(other.v[i], kept * original.1[i]);
                }
            }
            // One element's block of a velocity; no other field is kept
            let k = 2;
            let mut block = vec![-7.0; nn * nl];
            stash.restore_velocity(1, k, nn, &mut block);
            for (i, &got) in block.iter().enumerate() {
                let idx = k * nn + i / nl;
                let expected = if masked(idx) {
                    original.1[k * nn * nl + i]
                } else {
                    -7.0
                };
                assert_eq!(got, expected);
            }
            let before = block.clone();
            stash.restore_velocity(2, k, nn, &mut block);
            assert_eq!(block, before);

            stash.restore_into(&mut state, elements);
            assert_eq!(fields(&state), original);
            stash.forget(elements);
            assert!((0..ne * nn).all(|idx| !stash.is_masked(idx)));
        }
    }

    /// Moments of the filter about `tⁿ⁺¹`, in units of the baroclinic step.
    fn central_moment(filter: &BarotropicFilter, k: i32) -> f64 {
        let n = filter.n_bt() as f64;
        filter
            .weights()
            .iter()
            .enumerate()
            .map(|(i, w)| w * (((i + 1) as f64 - n) / n).powi(k))
            .sum()
    }

    /// `|Σ w_m e^{iω(t_m − tⁿ⁺¹)}|` at `ω·Δt = omega_dt`.
    fn response(filter: &BarotropicFilter, omega_dt: f64) -> f64 {
        let n = filter.n_bt() as f64;
        let (re, im) = filter
            .weights()
            .iter()
            .enumerate()
            .fold((0.0, 0.0), |(re, im), (i, w)| {
                let phase = omega_dt * ((i + 1) as f64 - n) / n;
                (re + w * phase.cos(), im + w * phase.sin())
            });
        (re * re + im * im).sqrt()
    }

    #[test]
    fn reports_coupled_split_accuracy_not_slow_integrator_accuracy() {
        let integrator = ModeSplitIntegrator::new();

        assert_eq!(integrator.name(), "mode-split-filtered-ssprk3");
        assert_eq!(integrator.order(), 2);
        assert_eq!(integrator.n_stages(), 3);
        assert!(!integrator.is_ssp());
        assert_eq!(integrator.last_substeps(), 0);
    }

    #[test]
    #[should_panic(expected = "at least 4 barotropic substeps")]
    fn rejects_too_few_barotropic_substeps() {
        let _ = ModeSplitIntegrator::new().with_min_substeps(3);
    }

    /// The filter must be normalised and centred on `tⁿ⁺¹` (P0.6: a filter
    /// that is off-centre biases the slow trend; an unnormalised one blows up),
    /// and its window must end within `2Δt`.
    #[test]
    fn filter_is_normalised_and_centred_on_the_baroclinic_endpoint() {
        for n_bt in MIN_BAROTROPIC_SUBSTEPS..=200 {
            let filter = BarotropicFilter::new(n_bt);
            let w = filter.weights();
            let sum: f64 = w.iter().sum();
            assert!((sum - 1.0).abs() < 1e-13, "n_bt {n_bt}: Σw = {sum}");
            let centred = central_moment(&filter, 1);
            assert!(
                centred.abs() < 1e-6,
                "n_bt {n_bt}: centroid off tⁿ⁺¹ by {centred} Δt"
            );
            assert!(
                w.len() > n_bt && w.len() <= 2 * n_bt,
                "n_bt {n_bt}: window of {} substeps",
                w.len()
            );
        }
    }

    /// A run's forcing must cover `FORCING_REACH` steps past its last step's
    /// start (a 72 h run on a 72 h parent read 0.62 s past the parent's last
    /// snapshot in its last step's window and panicked, 2026-10-17).
    #[test]
    fn the_filter_window_stays_within_the_forcing_reach() {
        let mut largest: f64 = 0.0;
        for n_bt in MIN_BAROTROPIC_SUBSTEPS..=2000 {
            let reach = BarotropicFilter::new(n_bt).reach();
            assert!(
                reach <= ModeSplitIntegrator::FORCING_REACH + 1e-12,
                "n_bt {n_bt}: the window reaches {reach} steps"
            );
            largest = largest.max(reach);
        }
        assert!((largest - ModeSplitIntegrator::FORCING_REACH).abs() < 1e-12);
    }

    /// A constant-rate barotropic signal is reproduced exactly at `tⁿ⁺¹`: the
    /// value at the centroid, not at the end of the window.
    #[test]
    fn filter_reproduces_a_linear_signal_at_the_endpoint() {
        let n_bt = 12;
        let filter = BarotropicFilter::new(n_bt);
        let dt = 30.0;
        let rate = 0.7;
        let filtered: f64 = filter
            .weights()
            .iter()
            .enumerate()
            .map(|(i, w)| w * rate * (i + 1) as f64 * dt / n_bt as f64)
            .sum();
        assert!((filtered - rate * dt).abs() < 1e-9 * rate * dt);
    }

    /// Resolved barotropic motion is neither amplified nor noticeably damped,
    /// and the filter still damps what the baroclinic step cannot resolve.
    #[test]
    fn filter_barely_damps_resolved_waves_and_never_amplifies() {
        for n_bt in [4, 5, 6, 10, 20, 30, 60, 120] {
            let filter = BarotropicFilter::new(n_bt);
            // Second moment positive (no amplification) and small (little damping)
            let mu2 = central_moment(&filter, 2);
            assert!(mu2 > 0.0 && mu2 < 0.02, "n_bt {n_bt}: μ₂ = {mu2}");

            for j in 0..=400 {
                let omega_dt = std::f64::consts::PI * j as f64 / 400.0;
                let r = response(&filter, omega_dt);
                assert!(r <= 1.0 + 1e-12, "n_bt {n_bt}: |R({omega_dt})| = {r}");
            }

            // 50 baroclinic steps per period: < 0.7 % amplitude per period
            let per_step = response(&filter, 2.0 * std::f64::consts::PI / 50.0);
            let per_period = 1.0 - per_step.powi(50);
            assert!(
                per_period < 7e-3,
                "n_bt {n_bt}: {:.3} % lost per period",
                100.0 * per_period
            );
        }
        // n_bt ≥ 10: < 0.1 % per period
        let per_step = response(
            &BarotropicFilter::new(30),
            2.0 * std::f64::consts::PI / 50.0,
        );
        assert!(1.0 - per_step.powi(50) < 1e-3);
    }

    /// AB3 for a constant step; exact step averages of quadratics for any
    /// steps; the lower orders at the start of a run.
    #[test]
    fn step_average_weights_integrate_polynomials_exactly() {
        let dt = 7.0;
        let w = step_average_weights(&[0.0, -dt, -2.0 * dt], dt);
        for (wj, ab3) in w.iter().zip([23.0, -16.0, 5.0]) {
            assert!((wj - ab3 / 12.0).abs() < 1e-14, "{w:?}");
        }
        let w = step_average_weights(&[0.0, -dt], dt);
        assert!((w[0] - 1.5).abs() < 1e-14 && (w[1] + 0.5).abs() < 1e-14);
        assert_eq!(step_average_weights(&[0.0], dt), [1.0, 0.0, 0.0]);

        // Variable steps: the step average of any quadratic is exact
        let tau = [0.0, -3.0, -11.0];
        let dt = 5.0;
        let w = step_average_weights(&tau, dt);
        let p = |x: f64| 2.0 - 0.3 * x + 0.07 * x * x;
        let exact = (2.0 * dt - 0.15 * dt * dt + 0.07 * dt.powi(3) / 3.0) / dt;
        let approx: f64 = tau.iter().zip(&w).map(|(t, w)| w * p(*t)).sum();
        assert!((approx - exact).abs() < 1e-12, "{approx} vs {exact}");
    }

    /// The fused barotropic stages ([`barotropic_stage`]) give, bit for bit,
    /// what [`SSPRK3`] with the drag as relaxation and separate sweeps for
    /// `+ G`, the transport and the filtered average give: over two substeps
    /// of a nonlinear rate, with a bottom and a layer drag and a dry node.
    #[test]
    fn fused_barotropic_stages_match_ssp_rk3_bit_for_bit() {
        fused_stages_match_the_integrator(SspScheme::Rk3, &SSPRK3);
    }

    /// The same for SSP-RK(4,3) ([`SSPRK43`], `with_barotropic_scheme`).
    #[test]
    fn fused_barotropic_stages_match_ssp_rk43_bit_for_bit() {
        fused_stages_match_the_integrator(SspScheme::Rk43, &crate::time::SSPRK43);
    }

    fn fused_stages_match_the_integrator(
        scheme: SspScheme,
        integrator: &impl TimeIntegrator<SWESolution2D>,
    ) {
        let stages = barotropic_stages(scheme);
        let (ne, nn, n_face) = (3, 4, 8);
        let value = |seed: usize| ((seed as f64 * 0.618_034).fract() - 0.3) * 2.0;
        let mut q0 = SWESolution2D::new(ne, nn);
        let mut g = SWESolution2D::new(ne, nn);
        for var in 0..3 {
            for i in 0..ne * nn {
                q0.data[var][i] = value(7 * i + var) + if var == SWE_VAR_H { 1.0 } else { 0.0 };
                if var != SWE_VAR_H {
                    g.data[var][i] = 0.1 * value(11 * i + var);
                }
            }
        }
        q0.data[SWE_VAR_H][5] = 0.0;
        let bottom: Vec<f64> = (0..ne * nn).map(|i| 0.01 * value(3 * i).abs()).collect();
        let column: Vec<f64> = (0..ne * nn).map(|i| 1e-3 * value(5 * i).abs()).collect();
        let drag = PassDrag {
            bottom: Some(&bottom),
            column: Some(&column),
        };
        // A nonlinear 2D "RHS" and face fluxes depending on the state
        let rhs = |s: &SWESolution2D, time: f64, out: &mut SWESolution2D, face: &mut [f64]| {
            for var in 0..3 {
                for i in 0..ne * nn {
                    let x = s.data[var][i];
                    out.data[var][i] =
                        -0.3 * x * s.data[SWE_VAR_H][i] + 0.05 * (time + i as f64).sin();
                }
            }
            for (j, f) in face.iter_mut().enumerate() {
                *f = s.data[SWE_VAR_HU][j % (ne * nn)] - 0.5 * s.data[SWE_VAR_H][j % (ne * nn)];
            }
        };
        let (dt, w_avg, w_secondary) = (0.7, [0.4, 0.6], [1.0, 0.6]);

        // Reference: SSPRK3 with each operation as its own sweep
        let mut q = q0.clone();
        let mut avg = SWESolution2D::new(ne, nn);
        let mut transport = BarotropicTransport::new(ne, nn, ne * n_face, 0, 0);
        let mut face = vec![0.0; ne * n_face];
        let mut workspace = StageWorkspace::new();
        let damp = |s: &mut SWESolution2D, dt: f64| {
            let [h, hu, hv] = &mut s.data;
            for (idx, ((&h, hu), hv)) in h.iter().zip(hu.iter_mut()).zip(hv.iter_mut()).enumerate()
            {
                if h > 0.0
                    && let Some(factor) = PassDrag::factor(h, bottom[idx], column[idx], dt)
                {
                    *hu *= factor;
                    *hv *= factor;
                }
            }
        };
        for m in 0..2 {
            let mut stage = 0;
            integrator.step_with_relaxation(
                &mut q,
                dt,
                m as f64 * dt,
                |s, time, out| {
                    rhs(s, time, out, &mut face);
                    out.axpy(1.0, &g);
                    let c = w_secondary[m] * stages[stage].weight;
                    let sums = [
                        (&mut transport.hu.data[..], &s.data[SWE_VAR_HU][..]),
                        (&mut transport.hv.data[..], &s.data[SWE_VAR_HV][..]),
                        (&mut transport.face[..], &face[..]),
                    ];
                    for (sum, values) in sums {
                        for (a, b) in sum.iter_mut().zip(values) {
                            *a += c * b;
                        }
                    }
                    stage += 1;
                },
                |s, _, dt_stage| damp(s, dt_stage),
                |_| {},
                &mut workspace,
            );
            avg.axpy(w_avg[m], &q);
        }

        // Fused
        let mut q_fused = q0.clone();
        let (mut u1, mut u2, mut k) = (q0.clone(), q0.clone(), q0.clone());
        let mut avg_fused = SWESolution2D::new(ne, nn);
        let mut transport_fused = BarotropicTransport::new(ne, nn, ne * n_face, 0, 0);
        let mut pending = None;
        for m in 0..2 {
            for &stage in stages {
                let (x, target, start) = stage_buffers(&stage, &mut q_fused, &mut u1, &mut u2);
                rhs(x, m as f64 * dt + stage.time * dt, &mut k, &mut face);
                let rates = StageRates {
                    rhs: &k,
                    forcing: &g,
                    face_mass: &face,
                    subcell_mass: &[],
                    drag,
                };
                let weights = PassWeights {
                    transport: w_secondary[m] * stage.weight,
                    average: pending.take(),
                };
                barotropic_stage(
                    stage,
                    x,
                    start,
                    rates,
                    dt,
                    weights,
                    target,
                    &mut transport_fused,
                    &mut avg_fused,
                    None,
                );
            }
            pending = Some(w_avg[m]);
        }
        avg_fused.axpy(pending.unwrap(), &q_fused);

        let bits = |s: &[f64]| s.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for var in 0..3 {
            assert_eq!(
                bits(&q.data[var]),
                bits(&q_fused.data[var]),
                "state, var {var}"
            );
            assert_eq!(
                bits(&avg.data[var]),
                bits(&avg_fused.data[var]),
                "average, var {var}"
            );
        }
        assert_eq!(bits(&transport.hu.data), bits(&transport_fused.hu.data));
        assert_eq!(bits(&transport.hv.data), bits(&transport_fused.hv.data));
        assert_eq!(bits(&transport.face), bits(&transport_fused.face));
    }

    /// Phase of the prescribed forcing, so that `G′(0) ≠ 0` and the
    /// lower-order starting steps show.
    const PHASE: f64 = 1.0;

    /// A uniform ocean at rest, forced by a prescribed slow forcing
    /// `G = A cos(ωt + φ)` of the x-transport and nothing else.
    struct Forced {
        swe: crate::physics::SWEPhysics2D<crate::boundary::Reflective2D>,
        sigma: SigmaGrid,
        bathymetry: Bathymetry2D,
        omega: f64,
        amplitude: f64,
    }

    impl Forced {
        fn new(omega: f64, amplitude: f64) -> (Self, Solution3D) {
            use crate::boundary::Reflective2D;
            use crate::equations::ShallowWater2D;
            use crate::mesh::Mesh2DBuilder;
            use crate::operators::{DGOperators2D, GeometricFactors2D};
            use crate::physics::PhysicsBuilder;
            use std::sync::Arc;

            let mesh = Arc::new(
                Mesh2DBuilder::new(0.0, 20e3, 0.0, 20e3)
                    .with_resolution(2, 2)
                    .fully_periodic()
                    .build(),
            );
            let ops = Arc::new(DGOperators2D::new(1));
            let geom = Arc::new(GeometricFactors2D::compute(&mesh, &ops));
            let bathymetry = Bathymetry2D::constant(mesh.n_elements, ops.n_nodes, -10.0);
            let swe = PhysicsBuilder::swe_2d(
                mesh.clone(),
                ops.clone(),
                geom,
                ShallowWater2D::new(9.81),
                Reflective2D::default(),
            )
            .with_bathymetry(Arc::new(bathymetry.clone()))
            .build();
            let state = Solution3D::new(mesh.n_elements, ops.n_nodes, 2);
            let physics = Self {
                swe,
                sigma: SigmaGrid::uniform(2),
                bathymetry,
                omega,
                amplitude,
            };
            (physics, state)
        }

        /// A beach: the bed rises from −2 m to +2 m along a 1 km channel,
        /// water sloshing up it from `η = 0.3 cos(πx/L)`, with the `WetDry`
        /// formulation, its positivity limiter and wet/dry correction. No
        /// slow forcing.
        fn beach() -> (Self, Solution3D) {
            use crate::boundary::Reflective2D;
            use crate::equations::ShallowWater2D;
            use crate::mesh::Mesh2D;
            use crate::operators::{DGOperators2D, GeometricFactors2D};
            use crate::physics::PhysicsBuilder;
            use std::sync::Arc;

            let length = 1000.0;
            let mesh = Arc::new(Mesh2D::uniform_rectangle(0.0, length, 0.0, 100.0, 10, 1));
            let ops = Arc::new(DGOperators2D::new(2));
            let geom = Arc::new(GeometricFactors2D::compute(&mesh, &ops));
            let bathymetry =
                Bathymetry2D::from_function(&mesh, &ops, &geom, |x, _| -2.0 + 4.0 * x / length);
            let mut eta = Vec::with_capacity(mesh.n_elements * ops.n_nodes);
            for k in 0..mesh.n_elements {
                for i in 0..ops.n_nodes {
                    let [x, _] = mesh.reference_to_physical(
                        ElementIndex::new(k),
                        ops.nodes_r[i],
                        ops.nodes_s[i],
                    );
                    let b = bathymetry.get(ElementIndex::new(k), i);
                    eta.push((0.3 * (std::f64::consts::PI * x / length).cos()).max(b));
                }
            }
            let swe = PhysicsBuilder::swe_2d(
                mesh.clone(),
                ops.clone(),
                geom,
                ShallowWater2D::new(9.81),
                Reflective2D::default(),
            )
            .with_bathymetry(Arc::new(bathymetry.clone()))
            .with_wet_dry_correction(true)
            .build();
            let mut state = Solution3D::new(mesh.n_elements, ops.n_nodes, 2);
            state.eta.data = eta;
            let physics = Self {
                swe,
                sigma: SigmaGrid::uniform(2),
                bathymetry,
                omega: 0.0,
                amplitude: 0.0,
            };
            (physics, state)
        }
    }

    impl ModeSplitPhysics for Forced {
        type Barotropic = crate::physics::SWEPhysics2D<crate::boundary::Reflective2D>;

        fn barotropic(&self) -> &Self::Barotropic {
            &self.swe
        }

        fn sigma(&self) -> &SigmaGrid {
            &self.sigma
        }

        fn bathymetry(&self) -> &Bathymetry2D {
            &self.bathymetry
        }

        fn momentum_rhs_into(&self, _state: &Solution3D, _t: f64, out: &mut Solution3D) {
            out.scale(0.0);
        }

        fn stage_momentum_rhs_into(
            &self,
            _state: &Solution3D,
            _stage: StageElements,
            out: &mut Solution3D,
        ) {
            out.u.fill(0.0);
            out.v.fill(0.0);
        }

        fn transport_rhs_into(
            &self,
            _state: &Solution3D,
            _stage: StageElements,
            _barotropic: BarotropicFlux,
            out: &mut Solution3D,
        ) {
            out.temp.fill(0.0);
            out.salt.fill(0.0);
        }

        fn slow_forcing_into(
            &self,
            _state: &Solution3D,
            _rhs: &Solution3D,
            t: f64,
            _dt: f64,
            g: &mut SWESolution2D,
        ) {
            g.fill(0.0);
            g.data[SWE_VAR_HU].fill(self.amplitude * (self.omega * t + PHASE).cos());
        }

        fn vertical_implicit(
            &self,
            _state: &mut Solution3D,
            _elements: Blocks,
            _t: f64,
            _dt: f64,
            _drag: StepDrag<'_>,
        ) {
        }

        fn post_stage(&self, _state: &mut Solution3D, _elements: Blocks) {}
        fn end_density(&self, _state: &mut Solution3D, _elements: Blocks) {}
    }

    /// TODO P4.1 gate: the slow forcing is integrated to second order. The
    /// AB3 step averages are third order; the two starting steps (constant,
    /// then linear) leave a second-order error. Before, `G` was frozen at
    /// `tⁿ`: first order. The transport is linear in time within each
    /// barotropic pass, so the filter is exact here and only the time
    /// integration of `G` is measured.
    #[test]
    fn slow_forcing_is_integrated_to_second_order() {
        let omega = 2.0 * std::f64::consts::PI / 86_400.0;
        let amplitude = 1e-4;
        let t_end = 86_400.0;
        let errors: Vec<f64> = [3600.0, 1800.0, 900.0, 450.0]
            .iter()
            .map(|&dt| {
                let (physics, mut state) = Forced::new(omega, amplitude);
                let mut integrator = ModeSplitIntegrator::new();
                let steps = (t_end / dt) as usize;
                for n in 0..steps {
                    integrator.step(&mut state, &physics, dt, n as f64 * dt);
                }
                let exact = amplitude * ((omega * t_end + PHASE).sin() - PHASE.sin()) / omega;
                state
                    .ubar
                    .data
                    .iter()
                    .map(|u| (10.0 * u - exact).abs())
                    .fold(0.0, f64::max)
                    / (amplitude / omega)
            })
            .collect();
        // Measured 3.6e-2, 8.0e-3, 1.9e-3, 4.6e-4 of A/ω: ratios 4.5 → 4.1
        for pair in errors.windows(2) {
            let order = (pair[0] / pair[1]).log2();
            assert!(order > 1.9, "order {order:.2} (errors {errors:?})");
        }
        assert!(errors[3] < 1e-3, "errors {errors:?}");
    }

    /// TODO P4.1 gate (PR 3): with wetting and drying the transport still
    /// balances every element, `∫_K (η̄ − ηⁿ) = −Δt ∮_K F*_h`, although dry
    /// elements use subcell finite volumes and the positivity limiter and
    /// wet/dry correction change nodal depths (they keep element means).
    /// With global substeps and on local time steps (several levels: the
    /// beach's depth sets them).
    #[test]
    fn barotropic_transport_balances_every_element_with_wetting_and_drying() {
        for levels in [0, 3] {
            barotropic_transport_balances_every_element_on(levels);
        }
    }

    fn barotropic_transport_balances_every_element_on(levels: usize) {
        let (physics, mut state) = Forced::beach();
        let ops = physics.swe.operators().clone();
        let geom = physics.swe.geometry().clone();
        let h_dry = crate::solver::WetDryConfig::DEFAULT_H_DRY;
        let mut integrator = ModeSplitIntegrator::new().with_barotropic_levels(levels);
        let mut div = DGSolution2D::new(state.n_elements, state.n_nodes);
        // Longer with levels: the coarse substep, at most Δt/4, must leave room
        // for them
        let dt = if levels > 0 { 40.0 } else { 10.0 };

        let element_integral = |field: &[f64], k: usize| -> f64 {
            geom.integrate_element(k, &field[k * ops.n_nodes..(k + 1) * ops.n_nodes])
        };
        let mut shoreline_elements = 0;
        for n in 0..10 {
            let eta0 = state.eta.data.clone();
            integrator.step(&mut state, &physics, dt, n as f64 * dt);
            integrator
                .barotropic_transport()
                .expect("after a step")
                .divergence_into(&ops, &geom, physics.swe.metric_form(), &mut div);

            let change: Vec<f64> = state
                .eta
                .data
                .iter()
                .zip(&eta0)
                .map(|(a, b)| a - b)
                .collect();
            let scale = (0..state.n_elements)
                .map(|k| element_integral(&change, k).abs())
                .fold(0.0, f64::max);
            for k in 0..state.n_elements {
                let residual = element_integral(&change, k) + dt * element_integral(&div.data, k);
                assert!(
                    residual.abs() < 1e-12 * scale,
                    "{levels} levels, step {n}, element {k}: ∫(η̄ − ηⁿ) + Δt∮F* = {residual:.2e}                      (scale {scale:.2e})"
                );
                let bed = physics.bathymetry.element(ElementIndex::new(k));
                let eta = &state.eta.data[k * ops.n_nodes..(k + 1) * ops.n_nodes];
                if eta.iter().zip(bed).any(|(e, b)| e - b < h_dry)
                    && eta.iter().zip(bed).any(|(e, b)| e - b > 0.1)
                {
                    shoreline_elements += 1;
                }
            }
        }
        assert!(
            shoreline_elements > 0,
            "test regime: no element straddled the shoreline"
        );
        assert_eq!(physics.swe.negative_depth_clips(), 0, "{levels} levels");
        if levels > 0 {
            let stats = integrator
                .barotropic_multirate_stats()
                .expect("local time steps");
            assert!(stats.finest_level >= 1, "test regime: {stats:?}");
        }
    }
}
