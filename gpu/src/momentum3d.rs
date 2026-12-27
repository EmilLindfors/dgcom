//! The 3D momentum gate (P2.7 Phase 4.2, `notes/gpu.md`): the reference
//! stratification at the columns' levels and the elements' displacements
//! about it, then the baroclinic pressure gradient in the σ-pairs form with
//! Coriolis ([`Baroclinic3D::reference`], [`Baroclinic3D::momentum`]) and
//! the horizontal viscosity of the shear ([`Viscosity3D::apply`]) on the
//! GPU, against dgcom's `ReferenceFields::fill`, `set_displacements`,
//! `compute_momentum_rhs_3d` and `apply_horizontal_viscosity_3d` on the CPU,
//! value for value, on the transport gate's fixtures: periodic and walled, a
//! walled beach with flats, films and dry columns (the subcell interfaces'
//! depth-mean force, thin columns without shear), a channel open at both
//! ends; about a reference profile (evenly spaced and linear, cubic,
//! unevenly spaced), without one (the anomaly about ρ₀ as a monotone
//! Hermite cubic), with a balanced reference state; in both metric forms;
//! f- and β-planes; a constant viscosity and Smagorinsky's; the pairs at
//! equal heights (the routes, `PressureGradientForm::EqualHeights`) on the
//! wet fixtures and the beach. Mutants it must catch, and timed at Chiloé's
//! size (96,000 P2 elements × 20 levels).

use std::sync::Arc;
use std::time::Instant;

use cuda_core::DeviceBuffer;
use dgcom::equations::ShallowWater2D;
use dgcom::physics::{EquationOfState, LinearEOS};
use dgcom::solver::Blocks;
use dgcom::solver::rhs::subcells::{interface_depths, line_node, subcell_slot};
use dgcom::solver::rhs::{
    BalancedReference, Boundaries3D, Exterior3D, ExtrapolationTracerBC3D, HorizontalViscosity3D,
    MassFluxHead, MetricForm, MomentumAdvectionForm, PressureGradientForm, ReferenceFields,
    Rhs3DConfig, ShorePairing, UNBOUNDED, VerticalAdvection, ViscosityScratch3D,
    apply_horizontal_viscosity_3d, compute_momentum_rhs_3d,
};
use dgcom::solver::state::Solution3D;
use dgcom::source::CoriolisSource2D;

use crate::baroclinic::Baroclinic3D;
use crate::gate::{self, Bar};
use crate::listed::On;
use crate::swe2d::{Gpu, Heads, N1, NN, ORDER};
use crate::three_d::Statics3D;
use crate::transport3d::{Fixture, G, LEVELS, RHO0, Shape, agreement, report, report_reference};
use crate::viscosity::Viscosity3D;

/// No viscosity.
const INVISCID: HorizontalViscosity3D = HorizontalViscosity3D {
    background: 0.0,
    smagorinsky: 0.0,
};

/// One fixture of the gate: its shape, the volume terms' metric form, the
/// Coriolis parameter, whether a balanced reference state is set, and the
/// viscosity of the shear.
#[derive(Clone, Copy)]
struct Case {
    label: &'static str,
    shape: Shape,
    metric: MetricForm,
    /// β (1/(m s)) about f₀ = 1.3e-4 at y = 0: zero for an f-plane
    beta: f64,
    balanced: bool,
    viscosity: HorizontalViscosity3D,
    /// The pairs at equal heights (`PressureGradientForm::EqualHeights`),
    /// else along the σ-levels
    routes: bool,
    /// With the routes: a shore element's own interfaces along them too
    /// (`ReferenceFields::shore_routes`)
    shore: bool,
    /// The shore elements' depth-mean force with the depths the 2D kernel
    /// leaves at their interfaces (`ShorePairing::InterfaceDepths`, the
    /// first-order shore flux), else with the columns' own
    depths: bool,
}

impl Case {
    fn form(&self) -> PressureGradientForm {
        if self.routes {
            PressureGradientForm::EqualHeights
        } else {
            PressureGradientForm::SigmaPairs
        }
    }

    fn pairing(&self) -> ShorePairing {
        if self.depths {
            ShorePairing::InterfaceDepths {
                h_min: ShallowWater2D::new(G).h_min.meters(),
            }
        } else {
            ShorePairing::ColumnTransports
        }
    }

    fn coriolis(&self) -> CoriolisSource2D {
        if self.beta == 0.0 {
            CoriolisSource2D::f_plane(1.3e-4)
        } else {
            CoriolisSource2D::beta_plane(1.3e-4, self.beta, 0.0)
        }
    }
}

/// The CPU's balanced reference state of `fx` (its own stratification).
fn balanced(fx: &Fixture, metric: MetricForm) -> BalancedReference {
    BalancedReference::new(
        &fx.state,
        &fx.mesh,
        &fx.bathymetry,
        None,
        &fx.sigma,
        &fx.ops,
        &fx.geom,
        G,
        RHO0,
        RHO0,
        fx.min_column_depth,
        fx.subcell_depth,
        metric,
        fx.fields.as_ref(),
    )
}

/// The CPU's `compute_momentum_rhs_3d` of `state` (`fields` its reference
/// at its levels), the pairs' pressures differenced in `form`: the velocity
/// tendencies.
#[allow(clippy::too_many_arguments)]
fn cpu_momentum(
    fx: &Fixture,
    state: &Solution3D,
    fields: Option<&ReferenceFields>,
    metric: MetricForm,
    form: PressureGradientForm,
    coriolis: &CoriolisSource2D,
    balanced: Option<&BalancedReference>,
    rhs: &mut Solution3D,
) {
    let head = None;
    cpu_momentum_headed(
        fx, state, fields, metric, form, coriolis, balanced, head, rhs,
    );
}

/// [`cpu_momentum`], which also writes the head of the barotropic pass's
/// mass flux into `head` (a step's slow state).
#[allow(clippy::too_many_arguments)]
fn cpu_momentum_headed(
    fx: &Fixture,
    state: &Solution3D,
    fields: Option<&ReferenceFields>,
    metric: MetricForm,
    form: PressureGradientForm,
    coriolis: &CoriolisSource2D,
    balanced: Option<&BalancedReference>,
    head: Option<&MassFluxHead>,
    rhs: &mut Solution3D,
) {
    let bc = ExtrapolationTracerBC3D;
    let config = Rhs3DConfig {
        mesh: &fx.mesh,
        ops: &fx.ops,
        geom: &fx.geom,
        bathymetry: &fx.bathymetry,
        flow_bed: None,
        sigma: &fx.sigma,
        coriolis,
        temp_bc: &bc,
        salt_bc: &bc,
        boundaries: &fx.boundaries,
        exterior: Exterior3D::default(),
        g: G,
        rho0: RHO0,
        min_column_depth: fx.min_column_depth,
        subcell_depth: fx.subcell_depth,
        vertical_advection: VerticalAdvection::LimitedAkima,
        momentum_advection_form: MomentumAdvectionForm::Split,
        momentum_vertical_advection: VerticalAdvection::Centred,
        pressure_gradient: form,
        balanced_reference: balanced,
        reference: fields,
        mass_flux_head: head,
        metric,
        tracer_range: [UNBOUNDED; 2],
        elements: Blocks::All(fx.n_elements()),
    };
    compute_momentum_rhs_3d(rhs, state, &config);
}

/// The CPU's `apply_horizontal_viscosity_3d` of `state` added to `rhs_u`,
/// `rhs_v`, on `fx`'s boundaries.
fn cpu_viscosity(
    fx: &Fixture,
    state: &Solution3D,
    viscosity: HorizontalViscosity3D,
    scratch: &mut ViscosityScratch3D,
    rhs_u: &mut [f64],
    rhs_v: &mut [f64],
) {
    apply_horizontal_viscosity_3d(
        rhs_u,
        rhs_v,
        state,
        viscosity,
        &fx.mesh,
        &fx.ops,
        &fx.geom,
        &fx.bathymetry,
        &fx.sigma,
        &fx.boundaries,
        fx.min_column_depth,
        scratch,
        Blocks::All(fx.n_elements()),
    );
}

/// The state's fields on the device.
struct Device {
    eta: DeviceBuffer<f64>,
    rho: DeviceBuffer<f64>,
    u: DeviceBuffer<f64>,
    v: DeviceBuffer<f64>,
    rhs_u: DeviceBuffer<f64>,
    rhs_v: DeviceBuffer<f64>,
}

impl Device {
    fn upload(gpu: &Gpu, state: &Solution3D) -> Result<Self, Box<dyn std::error::Error>> {
        let up = |v: &[f64]| DeviceBuffer::from_host(&gpu.stream, v);
        let n = state.u.len();
        Ok(Self {
            eta: up(&state.eta.data)?,
            rho: up(&state.rho)?,
            u: up(&state.u)?,
            v: up(&state.v)?,
            rhs_u: DeviceBuffer::zeroed(&gpu.stream, n)?,
            rhs_v: DeviceBuffer::zeroed(&gpu.stream, n)?,
        })
    }

    /// The reference and the momentum terms by `baroclinic`.
    fn momentum(
        &mut self,
        baroclinic: &mut Baroclinic3D,
        statics: &Statics3D,
    ) -> Result<(), Box<dyn std::error::Error>> {
        baroclinic.reference(statics, &self.eta, &self.rho)?;
        baroclinic.momentum(
            statics,
            &self.eta,
            &self.rho,
            &self.u,
            &self.v,
            &mut self.rhs_u,
            &mut self.rhs_v,
            On::ALL,
        )
    }

    /// The viscosity's tendencies alone by `viscosity` (on zero tendencies),
    /// into `rhs_u`, `rhs_v`.
    fn viscosity(
        &mut self,
        gpu: &Gpu,
        viscosity: &mut Viscosity3D,
        statics: &Statics3D,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.zero(gpu)?;
        viscosity.apply(
            statics,
            &self.eta,
            &self.u,
            &self.v,
            &mut self.rhs_u,
            &mut self.rhs_v,
            On::ALL,
        )
    }

    fn zero(&mut self, gpu: &Gpu) -> Result<(), Box<dyn std::error::Error>> {
        let n = self.u.len();
        self.rhs_u = DeviceBuffer::zeroed(&gpu.stream, n)?;
        self.rhs_v = DeviceBuffer::zeroed(&gpu.stream, n)?;
        Ok(())
    }
}

/// How many of `cpu`'s u values the device's `values` differ from; prints
/// the mutant's line. Whether the gate catches it.
fn report_mutant(
    gpu: &Gpu,
    what: &str,
    cpu: &[f64],
    device: &Device,
) -> Result<bool, Box<dyn std::error::Error>> {
    let values = device.rhs_u.to_host_vec(&gpu.stream)?;
    let a = agreement(cpu, &values);
    let (caught, verdict) = gate::mutant(a.caught(), a.identical < a.len);
    println!(
        "    mutant ({what}): u {} of {} differ, by up to {:.1e}{verdict}",
        a.len - a.identical,
        a.len,
        a.worst_rel,
    );
    Ok(caught)
}

/// One case on both: every output compared, and the mutants. Whether all
/// are the same to the bit (and every mutant caught).
fn gate(
    gpu: &Arc<Gpu>,
    case: Case,
    shallow_lines: bool,
) -> Result<bool, Box<dyn std::error::Error>> {
    let mut fx = Fixture::new(case.shape);
    let pairing = case.pairing();
    if let Some(fields) = &mut fx.fields {
        fields.shore_routes = case.shore;
        fields.shore = pairing;
        fields.shallow_lines = shallow_lines;
    }
    let ne = fx.n_elements();
    let coriolis = case.coriolis();
    let below = |depth: f64| {
        (0..ne)
            .filter(|&k| {
                (k * NN..(k + 1) * NN)
                    .any(|idx| fx.state.eta.data[idx] - fx.bathymetry.data[idx] < depth)
            })
            .count()
    };
    let (thin, subcells) = (below(fx.min_column_depth), below(fx.subcell_depth));
    println!(
        "{}: {ne} P{ORDER} elements ({thin} with a thin column, {} on the subcells without one) \
         × {LEVELS} levels, {:?} metric, {}{}{}",
        case.label,
        subcells - thin,
        case.metric,
        match (&fx.profile, case.balanced, case.routes) {
            (Some(_), _, true) => "about a reference profile, the pairs at equal heights",
            (Some(_), _, false) => "about a reference profile",
            (None, true, _) => "about ρ₀, with a balanced reference state",
            (None, false, _) => "about ρ₀",
        },
        match (case.shore, case.depths) {
            (true, true) =>
                ", the shore elements' own interfaces along their routes, with the \
                 interfaces' depths",
            (true, false) => ", the shore elements' own interfaces along their routes",
            (false, true) => ", the shore elements' force with the interfaces' depths",
            (false, false) => "",
        },
        match case.viscosity {
            v if v.is_zero() => String::new(),
            v => format!(
                ", the shear's viscosity ν₀ {} m²/s, C_s {}",
                v.background, v.smagorinsky
            ),
        }
    );
    let balanced = case.balanced.then(|| balanced(&fx, case.metric));
    let mut rhs = Solution3D::new(ne, NN, LEVELS);
    let head = MassFluxHead::new(&fx.mesh, &fx.ops);
    cpu_momentum_headed(
        &fx,
        &fx.state,
        fx.fields.as_ref(),
        case.metric,
        case.form(),
        &coriolis,
        balanced.as_ref(),
        Some(&head),
        &mut rhs,
    );
    let mut statics = fx.statics_in(gpu, case.metric)?;
    // (every module of this gate with the case's pairing)
    let module = |statics: &Statics3D,
                  coriolis: &CoriolisSource2D,
                  balanced: Option<&BalancedReference>,
                  form: PressureGradientForm| {
        fx.baroclinic_with(gpu, statics, coriolis, balanced, form, pairing)
    };
    let mut baroclinic = module(&statics, &coriolis, balanced.as_ref(), case.form())?;
    baroclinic.shore_routes = case.shore;
    baroclinic.shallow_lines = shallow_lines;
    let mut device = Device::upload(gpu, &fx.state)?;
    device.momentum(&mut baroclinic, &statics)?;
    let mut same = true;
    if let Some(fields) = &fx.fields {
        same &= report_reference(gpu, fields, &baroclinic, true)?;
    }
    same &= report(gpu, "pgf + coriolis u", &rhs.u, &device.rhs_u)?;
    same &= report(gpu, "pgf + coriolis v", &rhs.v, &device.rhs_v)?;
    // The head of the barotropic pass's mass flux, which the CPU writes
    // with the force (`MassFluxHead`): across the faces between elements
    // and, about a reference, a shore element's own interfaces
    let [faces, subcells] = Heads::host(&head, ne);
    let mut heads = Heads::zeroed(gpu, ne)?;
    baroclinic.mass_flux_heads(&statics, &device.eta, &device.rho, &mut heads)?;
    same &= report(gpu, "head, faces", &faces, &heads.faces)?;
    same &= report(gpu, "head, subcells", &subcells, &heads.subcells)?;
    let with = |values: &[f64]| values.iter().filter(|&&v| v != 0.0).count();
    println!(
        "      ({} face nodes and {} subcell interfaces with a head, up to {:.1e} m)",
        with(&faces),
        with(&subcells),
        faces
            .iter()
            .chain(&subcells)
            .fold(0.0_f64, |m, v| m.max(v.abs())),
    );
    {
        // The heads without this state's pressures and interface sums (a
        // module that took its reference alone)
        let mut other = module(&statics, &coriolis, balanced.as_ref(), case.form())?;
        other.reference(&statics, &device.eta, &device.rho)?;
        let mut heads = Heads::zeroed(gpu, ne)?;
        other.mass_flux_heads(&statics, &device.eta, &device.rho, &mut heads)?;
        let of_faces = agreement(&faces, &heads.faces.to_host_vec(&gpu.stream)?);
        let of_subcells = agreement(&subcells, &heads.subcells.to_host_vec(&gpu.stream)?);
        let (caught, verdict) = gate::mutant(
            of_faces.caught() && (of_subcells.caught() || with(&subcells) == 0),
            of_faces.identical < of_faces.len || of_subcells.identical < of_subcells.len,
        );
        println!(
            "    mutant (the heads without the columns' pressures): {} faces' and {} subcell              interfaces' differ{verdict}",
            of_faces.len - of_faces.identical,
            of_subcells.len - of_subcells.identical,
        );
        same &= caught;
    }

    // The mutants: the gate must catch each
    if shallow_lines {
        baroclinic.shallow_lines = false;
        device.momentum(&mut baroclinic, &statics)?;
        same &= report_mutant(gpu, "interface force on the deep lines", &rhs.u, &device)?;
        baroclinic.shallow_lines = true;
        device.momentum(&mut baroclinic, &statics)?;
    }
    if case.shore {
        // A shore element's own interfaces along the σ-levels: the force
        // and the heads there
        baroclinic.shore_routes = false;
        device.momentum(&mut baroclinic, &statics)?;
        let mut heads = Heads::zeroed(gpu, ne)?;
        baroclinic.mass_flux_heads(&statics, &device.eta, &device.rho, &mut heads)?;
        let of_heads = agreement(&subcells, &heads.subcells.to_host_vec(&gpu.stream)?);
        let (caught, verdict) = gate::mutant(of_heads.caught(), of_heads.identical < of_heads.len);
        println!(
            "    mutant (the shore elements' own interfaces along the σ-levels, not along \
             their routes): {} subcell interfaces' heads differ{verdict}",
            of_heads.len - of_heads.identical,
        );
        same &= caught;
        same &= report_mutant(
            gpu,
            "the shore elements' own interfaces along the σ-levels, not along their routes",
            &rhs.u,
            &device,
        )?;
        baroclinic.shore_routes = true;
        device.momentum(&mut baroclinic, &statics)?;
    }
    if case.routes {
        // The pairs along the σ-levels (and how far the routes act: on the
        // CPU alone)
        let mut sigma_pairs = module(
            &statics,
            &coriolis,
            balanced.as_ref(),
            PressureGradientForm::SigmaPairs,
        )?;
        sigma_pairs.shallow_lines = shallow_lines;
        device.momentum(&mut sigma_pairs, &statics)?;
        same &= report_mutant(
            gpu,
            "the pairs along the σ-levels, not at equal heights",
            &rhs.u,
            &device,
        )?;
    }
    if case.depths {
        // What the shares are here: the interfaces between two columns
        // that are not thin of the elements on the subcells, and how many
        // carry less than their column's depth
        let (mut interfaces, mut under, mut least) = (0, 0, 1.0_f64);
        let (eta, bed) = (&fx.state.eta.data, &fx.bathymetry.data);
        let depth = |idx: usize| eta[idx] - bed[idx];
        let ShorePairing::InterfaceDepths { h_min } = pairing else {
            unreachable!("the case's pairing")
        };
        let mut carried = [[0.0; 2]; crate::three_d::NSUB];
        for k in 0..ne {
            let shore = fx.subcell_depth.max(fx.min_column_depth);
            if !(k * NN..(k + 1) * NN).any(|idx| depth(idx) < shore) {
                continue;
            }
            interface_depths(
                &fx.mesh,
                &fx.ops,
                &fx.geom,
                k,
                eta,
                bed,
                h_min,
                &mut carried,
            );
            for dir in 0..2 {
                for line in 0..N1 {
                    for a in 0..N1 - 1 {
                        let ends = [a, a + 1].map(|a| k * NN + line_node(N1, dir, line, a));
                        if ends.iter().any(|&idx| depth(idx) < fx.min_column_depth) {
                            continue;
                        }
                        interfaces += 1;
                        let shares = carried[subcell_slot(N1, dir, line, a)];
                        let smaller = (shares[0] / depth(ends[0])).min(shares[1] / depth(ends[1]));
                        under += usize::from(smaller < 1.0);
                        least = least.min(smaller);
                    }
                }
            }
        }
        println!(
            "      ({interfaces} interfaces with their depths, {under} of them under a column's \
             own, the least share {least:.3})"
        );
        // The columns' own depths in the force (`ShorePairing::ColumnTransports`)
        let mut columns = fx.baroclinic_with(
            gpu,
            &statics,
            &coriolis,
            balanced.as_ref(),
            case.form(),
            ShorePairing::ColumnTransports,
        )?;
        columns.shore_routes = case.shore;
        columns.shallow_lines = shallow_lines;
        device.momentum(&mut columns, &statics)?;
        same &= report_mutant(
            gpu,
            "the columns' own depths in the shore elements' force, not the interfaces'",
            &rhs.u,
            &device,
        )?;
        // The end subcells flat, as at a boundary: no outer slope neighbour
        let none = vec![crate::three_d::NO_OUTER; ne * 4 * N1];
        let kept = std::mem::replace(
            &mut statics.outer,
            DeviceBuffer::from_host(&gpu.stream, &none)?,
        );
        device.momentum(&mut baroclinic, &statics)?;
        same &= report_mutant(
            gpu,
            "the end subcells without their outer slope neighbours",
            &rhs.u,
            &device,
        )?;
        statics.outer = kept;
        device.momentum(&mut baroclinic, &statics)?;
    }
    if let Some(fields) = &mut baroclinic.fields {
        // No displacement term (the momentum without a new reference)
        let kept = std::mem::replace(
            &mut fields.displacement,
            DeviceBuffer::zeroed(&gpu.stream, ne)?,
        );
        baroclinic.momentum(
            &statics,
            &device.eta,
            &device.rho,
            &device.u,
            &device.v,
            &mut device.rhs_u,
            &mut device.rhs_v,
            On::ALL,
        )?;
        same &= report_mutant(gpu, "no displacement term", &rhs.u, &device)?;
        if let Some(fields) = &mut baroclinic.fields {
            fields.displacement = kept;
        }
    }
    if fx.profile.is_some() && thin > 0 {
        // No force along the subcell interfaces, and their depth means' alone
        baroclinic.pressures(&statics, &device.eta, &device.rho, On::ALL)?;
        let st = &gpu.stream;
        let nl = statics.n_levels;
        let means = baroclinic.sub_mean.to_host_vec(st)?;
        let by_level: Vec<f64> = means.iter().flat_map(|&m| vec![m; nl]).collect();
        let none = vec![0.0; means.len()];
        for (what, means, by_level) in [
            (
                "no force along the subcell interfaces",
                &none,
                &vec![0.0; by_level.len()],
            ),
            (
                "the subcell interfaces' depth-mean force, not each level's",
                &means,
                &by_level,
            ),
        ] {
            baroclinic.sub_mean.copy_from_host(st, means)?;
            baroclinic.sub_dp.copy_from_host(st, by_level)?;
            baroclinic.gradient(
                &statics,
                &device.eta,
                &device.rho,
                &device.u,
                &device.v,
                &mut device.rhs_u,
                &mut device.rhs_v,
                On::ALL,
            )?;
            same &= report_mutant(gpu, what, &rhs.u, &device)?;
        }
    }
    if case.beta != 0.0 {
        let mut f_plane = module(
            &statics,
            &CoriolisSource2D::f_plane(1.3e-4),
            balanced.as_ref(),
            case.form(),
        )?;
        f_plane.shallow_lines = shallow_lines;
        device.momentum(&mut f_plane, &statics)?;
        same &= report_mutant(gpu, "an f-plane, not the β-plane", &rhs.u, &device)?;
    }
    if case.balanced {
        let mut without = module(&statics, &coriolis, None, case.form())?;
        device.momentum(&mut without, &statics)?;
        same &= report_mutant(gpu, "no balanced reference state", &rhs.u, &device)?;
    }

    // The viscosity of the shear: alone, then after the force, as
    // `Hydrostatic3D::momentum_rhs` adds it
    let viscosity = case.viscosity;
    if !viscosity.is_zero() {
        let n = ne * NN * LEVELS;
        let mut scratch = ViscosityScratch3D::new(ne, &fx.ops);
        let (mut alone_u, mut alone_v) = (vec![0.0; n], vec![0.0; n]);
        cpu_viscosity(
            &fx,
            &fx.state,
            viscosity,
            &mut scratch,
            &mut alone_u,
            &mut alone_v,
        );
        let mut full = Solution3D::new(ne, NN, LEVELS);
        cpu_momentum(
            &fx,
            &fx.state,
            fx.fields.as_ref(),
            case.metric,
            case.form(),
            &coriolis,
            balanced.as_ref(),
            &mut full,
        );
        cpu_viscosity(
            &fx,
            &fx.state,
            viscosity,
            &mut scratch,
            &mut full.u,
            &mut full.v,
        );
        let new = |statics: &Statics3D| {
            Viscosity3D::new(
                gpu,
                statics,
                &fx.ops,
                &fx.geom,
                viscosity,
                fx.min_column_depth,
            )
        };
        let mut device_viscosity = new(&statics)?;
        device.viscosity(gpu, &mut device_viscosity, &statics)?;
        same &= report(gpu, "viscosity u", &alone_u, &device.rhs_u)?;
        same &= report(gpu, "viscosity v", &alone_v, &device.rhs_v)?;
        device.momentum(&mut baroclinic, &statics)?;
        device_viscosity.apply(
            &statics,
            &device.eta,
            &device.u,
            &device.v,
            &mut device.rhs_u,
            &mut device.rhs_v,
            On::ALL,
        )?;
        same &= report(gpu, "momentum u", &full.u, &device.rhs_u)?;
        same &= report(gpu, "momentum v", &full.v, &device.rhs_v)?;

        // Its mutants, on the viscosity alone
        let layers = |device: &mut Device, v: &mut Viscosity3D| {
            v.layers(
                &statics,
                &device.u,
                &device.v,
                &mut device.rhs_u,
                &mut device.rhs_v,
                On::ALL,
            )
        };
        device.zero(gpu)?;
        device_viscosity.means(&statics, &device.eta, &device.u, &device.v)?;
        device_viscosity.mean = DeviceBuffer::zeroed(&gpu.stream, ne * NN)?;
        layers(&mut device, &mut device_viscosity)?;
        same &= report_mutant(gpu, "viscosity of u, not of the shear", &alone_u, &device)?;
        if viscosity.smagorinsky > 0.0 {
            device.zero(gpu)?;
            device_viscosity.means(&statics, &device.eta, &device.u, &device.v)?;
            device_viscosity.mean_gradient = DeviceBuffer::zeroed(&gpu.stream, ne * NN)?;
            layers(&mut device, &mut device_viscosity)?;
            same &= report_mutant(gpu, "the strain without the mean's", &alone_u, &device)?;
        }
        if !case.shape.periodic {
            // The walls as open faces: copied, not mirrored, and no stress
            let open = Statics3D::upload(
                gpu,
                &fx.mesh,
                &fx.ops,
                &fx.geom,
                &fx.bathymetry,
                &fx.sigma,
                &Boundaries3D::with_walls([]),
                case.metric,
            )?;
            let mut through = new(&open)?;
            device.viscosity(gpu, &mut through, &open)?;
            same &= report_mutant(gpu, "walls as open faces", &alone_u, &device)?;
        }
    }
    // The metric form acts on the jittered fixtures (on the CPU alone)
    if case.shape.jitter > 0.0 {
        let other = match case.metric {
            MetricForm::Averaged => MetricForm::Conservative,
            MetricForm::Conservative => MetricForm::Averaged,
        };
        let mut rhs_other = Solution3D::new(ne, NN, LEVELS);
        cpu_momentum(
            &fx,
            &fx.state,
            fx.fields.as_ref(),
            other,
            case.form(),
            &coriolis,
            balanced.as_ref(),
            &mut rhs_other,
        );
        let a = agreement(&rhs.u, &rhs_other.u);
        println!(
            "    the metric form acts (CPU, {other:?}): u {} of {} differ",
            a.len - a.identical,
            a.len
        );
    }
    println!("  {}", gate::verdict(case.label, same));
    Ok(same)
}

/// Time the CPU and the GPU on `shape` (a reference, a β-plane, the averaged
/// metric, the case runner's Smagorinsky viscosity of the shear), per
/// element and level, by part: the reference at a stage's levels with the
/// displacements, the force with Coriolis, the viscosity. Every evaluation
/// is at another free surface (two alternating), so that the reference is
/// filled every time, as at every stage.
fn time(
    gpu: &Arc<Gpu>,
    label: &str,
    shape: Shape,
    form: PressureGradientForm,
    iterations: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    if !gpu.is_a_card() {
        return Ok(());
    }
    let fx = Fixture::new(shape);
    let ne = fx.n_elements();
    let points = (ne * LEVELS) as f64;
    let coriolis = CoriolisSource2D::beta_plane(1.3e-4, 2e-11, 0.0);
    let metric = MetricForm::Averaged;
    let eos = LinearEOS::default();
    let profile = fx.profile.as_ref().expect("a reference");
    // A second state, its free surface 1 mm higher
    let mut raised = fx.state.clone();
    raised.eta.data.iter_mut().for_each(|e| *e += 1e-3);
    let states = [&fx.state, &raised];
    let all = Blocks::All(ne);
    let viscosity = HorizontalViscosity3D::smagorinsky(0.1);
    let mut scratch = ViscosityScratch3D::new(ne, &fx.ops);
    let mut fields = ReferenceFields::default();
    let mut rhs = Solution3D::new(ne, NN, LEVELS);
    let mut cpu_parts = [0.0; 3];
    for it in 0..iterations + 2 {
        let state = states[it % 2];
        let t0 = Instant::now();
        fields.fill(
            profile,
            |t, s| eos.compute_density(t, s, 0.0),
            |t, s| eos.density_partials(t, s),
            state,
            &fx.bathymetry,
            &fx.sigma,
            all,
        );
        fields.set_displacements(
            state,
            &fx.geom,
            &fx.bathymetry,
            &fx.sigma,
            fx.min_column_depth,
            all,
        );
        let t1 = Instant::now();
        cpu_momentum(
            &fx,
            state,
            Some(&fields),
            metric,
            form,
            &coriolis,
            None,
            &mut rhs,
        );
        let t2 = Instant::now();
        cpu_viscosity(&fx, state, viscosity, &mut scratch, &mut rhs.u, &mut rhs.v);
        let t3 = Instant::now();
        if it >= 2 {
            cpu_parts[0] += (t1 - t0).as_secs_f64();
            cpu_parts[1] += (t2 - t1).as_secs_f64();
            cpu_parts[2] += (t3 - t2).as_secs_f64();
        }
    }
    println!(
        "timing, {label}: {ne} P{ORDER} elements × {LEVELS} levels ({:.1} M points), \
         {iterations} evaluations",
        (ne * NN * LEVELS) as f64 / 1e6
    );
    let statics = fx.statics_in(gpu, metric)?;
    let mut baroclinic = fx.baroclinic_in(gpu, &statics, &coriolis, None, form)?;
    let mut device_viscosity = Viscosity3D::new(
        gpu,
        &statics,
        &fx.ops,
        &fx.geom,
        viscosity,
        fx.min_column_depth,
    )?;
    let mut devices = [
        Device::upload(gpu, &fx.state)?,
        Device::upload(gpu, &raised)?,
    ];
    let gpu_iterations = 5 * iterations;
    let mut gpu_parts = [0.0; 3];
    for it in 0..gpu_iterations + 2 {
        let d = &mut devices[it % 2];
        gpu.stream.synchronize()?;
        let t0 = Instant::now();
        baroclinic.reference(&statics, &d.eta, &d.rho)?;
        gpu.stream.synchronize()?;
        let t1 = Instant::now();
        baroclinic.momentum(
            &statics,
            &d.eta,
            &d.rho,
            &d.u,
            &d.v,
            &mut d.rhs_u,
            &mut d.rhs_v,
            On::ALL,
        )?;
        gpu.stream.synchronize()?;
        let t2 = Instant::now();
        device_viscosity.apply(
            &statics,
            &d.eta,
            &d.u,
            &d.v,
            &mut d.rhs_u,
            &mut d.rhs_v,
            On::ALL,
        )?;
        gpu.stream.synchronize()?;
        let t3 = Instant::now();
        if it >= 2 {
            gpu_parts[0] += (t1 - t0).as_secs_f64();
            gpu_parts[1] += (t2 - t1).as_secs_f64();
            gpu_parts[2] += (t3 - t2).as_secs_f64();
        }
    }
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let per = |total: f64, count: usize| total * 1e9 / (count as f64 * points);
    println!("  per element and level (CPU {threads} threads | GPU, ×):");
    let names = [
        "reference at the levels, displacements",
        match form {
            PressureGradientForm::EqualHeights => "pressure gradient at equal heights, Coriolis",
            _ => "pressure gradient, Coriolis",
        },
        "viscosity of the shear (Smagorinsky 0.1)",
    ];
    let (mut cpu_all, mut gpu_all) = (0.0, 0.0);
    for ((name, c), g) in names.iter().zip(cpu_parts).zip(gpu_parts) {
        let (c, g) = (per(c, iterations), per(g, gpu_iterations));
        cpu_all += c;
        gpu_all += g;
        println!("    {name:<40} {c:7.2} ns | {g:6.2} ns ({:.1}×)", c / g);
    }
    println!(
        "    {:<40} {cpu_all:7.2} ns | {gpu_all:6.2} ns ({:.1}×); per stage {:.1} ms | {:.2} ms",
        "all",
        cpu_all / gpu_all,
        cpu_all * points / 1e6,
        gpu_all * points / 1e6
    );
    Ok(())
}

pub fn run(gpu: &Arc<Gpu>) -> Result<(), Box<dyn std::error::Error>> {
    println!(
        "== The 3D momentum terms: the reference, the pressure gradient, Coriolis, the viscosity (Phase 4.2) =="
    );
    // As the transport's: 1.5e-8 with contraction, the mutants ≥ 2e-5
    gate::start("momentum3d", Bar::within(1e-7));
    let wet = Shape::WET;
    let cases = [
        Case {
            label: "periodic, parallelograms, reference",
            shape: Shape {
                reference: true,
                ..wet
            },
            metric: MetricForm::Averaged,
            beta: 0.0,
            balanced: false,
            viscosity: INVISCID,
            routes: false,
            shore: false,
            depths: false,
        },
        Case {
            label: "periodic, jittered, stretched, reference",
            shape: Shape {
                jitter: 0.15,
                stretched: true,
                reference: true,
                ..wet
            },
            metric: MetricForm::Averaged,
            beta: 2e-11,
            balanced: false,
            viscosity: HorizontalViscosity3D {
                background: 0.1,
                smagorinsky: 0.1,
            },
            routes: false,
            shore: false,
            depths: false,
        },
        Case {
            label: "walled, jittered, reference, conservative metric",
            shape: Shape {
                jitter: 0.15,
                periodic: false,
                reference: true,
                ..wet
            },
            metric: MetricForm::Conservative,
            beta: 2e-11,
            balanced: false,
            viscosity: HorizontalViscosity3D::constant(5.0),
            routes: false,
            shore: false,
            depths: false,
        },
        Case {
            label: "walled, jittered, stretched, no reference",
            shape: Shape {
                jitter: 0.15,
                periodic: false,
                stretched: true,
                ..wet
            },
            metric: MetricForm::Averaged,
            beta: 0.0,
            balanced: false,
            viscosity: HorizontalViscosity3D::smagorinsky(0.1),
            routes: false,
            shore: false,
            depths: false,
        },
        Case {
            label: "walled, jittered, no reference, balanced reference state",
            shape: Shape {
                jitter: 0.15,
                periodic: false,
                ..wet
            },
            metric: MetricForm::Conservative,
            beta: 2e-11,
            balanced: true,
            viscosity: INVISCID,
            routes: false,
            shore: false,
            depths: false,
        },
        Case {
            label: "beach, parallelograms, reference",
            shape: Shape::BEACH,
            metric: MetricForm::Averaged,
            beta: 0.0,
            balanced: false,
            viscosity: HorizontalViscosity3D::smagorinsky(0.1),
            routes: false,
            shore: false,
            depths: false,
        },
        Case {
            label: "beach, jittered, stretched, reference",
            shape: Shape {
                jitter: 0.2,
                stretched: true,
                ..Shape::BEACH
            },
            metric: MetricForm::Averaged,
            beta: 2e-11,
            balanced: false,
            viscosity: HorizontalViscosity3D {
                background: 0.1,
                smagorinsky: 0.1,
            },
            routes: false,
            shore: false,
            depths: false,
        },
        Case {
            label: "beach, jittered, no reference",
            shape: Shape {
                jitter: 0.2,
                reference: false,
                ..Shape::BEACH
            },
            metric: MetricForm::Averaged,
            beta: 0.0,
            balanced: false,
            viscosity: HorizontalViscosity3D::constant(2.0),
            routes: false,
            shore: false,
            depths: false,
        },
        Case {
            label: "channel, open ends, jittered, stretched, reference",
            shape: Shape::CHANNEL,
            metric: MetricForm::Averaged,
            beta: 2e-11,
            balanced: false,
            viscosity: HorizontalViscosity3D::smagorinsky(0.1),
            routes: false,
            shore: false,
            depths: false,
        },
        Case {
            label: "periodic, parallelograms, reference, at equal heights",
            shape: Shape {
                reference: true,
                ..wet
            },
            metric: MetricForm::Averaged,
            beta: 0.0,
            balanced: false,
            viscosity: INVISCID,
            routes: true,
            shore: false,
            depths: false,
        },
        Case {
            label: "walled, jittered, stretched, reference, at equal heights",
            shape: Shape {
                jitter: 0.15,
                periodic: false,
                stretched: true,
                reference: true,
                ..wet
            },
            metric: MetricForm::Averaged,
            beta: 2e-11,
            balanced: false,
            viscosity: INVISCID,
            routes: true,
            shore: false,
            depths: false,
        },
        Case {
            label: "walled, jittered, reference, conservative metric, at equal heights",
            shape: Shape {
                jitter: 0.15,
                periodic: false,
                reference: true,
                ..wet
            },
            metric: MetricForm::Conservative,
            beta: 0.0,
            balanced: false,
            viscosity: INVISCID,
            routes: true,
            shore: false,
            depths: false,
        },
        Case {
            label: "beach, jittered, stretched, reference, at equal heights",
            shape: Shape {
                jitter: 0.2,
                stretched: true,
                ..Shape::BEACH
            },
            metric: MetricForm::Averaged,
            beta: 0.0,
            balanced: false,
            viscosity: INVISCID,
            routes: true,
            shore: false,
            depths: false,
        },
        Case {
            label: "beach, jittered, stretched, reference, at equal heights, the shore routes",
            shape: Shape {
                jitter: 0.2,
                stretched: true,
                ..Shape::BEACH
            },
            metric: MetricForm::Averaged,
            beta: 2e-11,
            balanced: false,
            viscosity: INVISCID,
            routes: true,
            shore: true,
            depths: false,
        },
        Case {
            label: "beach, parallelograms, reference, at equal heights, the shore routes",
            shape: Shape::BEACH,
            metric: MetricForm::Conservative,
            beta: 0.0,
            balanced: false,
            viscosity: INVISCID,
            routes: true,
            shore: true,
            depths: false,
        },
        Case {
            label: "beach, jittered, stretched, reference, the interfaces' depths",
            shape: Shape {
                jitter: 0.2,
                stretched: true,
                ..Shape::BEACH
            },
            metric: MetricForm::Averaged,
            beta: 2e-11,
            balanced: false,
            viscosity: INVISCID,
            routes: false,
            shore: false,
            depths: true,
        },
        Case {
            label: "beach, parallelograms, reference, conservative metric, the interfaces' depths",
            shape: Shape::BEACH,
            metric: MetricForm::Conservative,
            beta: 0.0,
            balanced: false,
            viscosity: INVISCID,
            routes: false,
            shore: false,
            depths: true,
        },
        Case {
            label: "beach, jittered, stretched, reference, at equal heights, the shore routes, \
                    the interfaces' depths",
            shape: Shape {
                jitter: 0.2,
                stretched: true,
                ..Shape::BEACH
            },
            metric: MetricForm::Averaged,
            beta: 0.0,
            balanced: false,
            viscosity: INVISCID,
            routes: true,
            shore: true,
            depths: true,
        },
    ];
    let mut failed = Vec::new();
    for case in cases {
        if !gate(gpu, case, false)? {
            failed.push(case.label);
        }
        if case.depths {
            println!("  with shallow lines:");
            if !gate(gpu, case, true)? {
                failed.push(case.label);
            }
        }
    }
    let chiloe = Shape {
        nx: 320,
        ny: 300,
        jitter: 0.15,
        stretched: true,
        reference: true,
        ..wet
    };
    time(gpu, "wet", chiloe, PressureGradientForm::SigmaPairs, 10)?;
    time(
        gpu,
        "wet, the pairs at equal heights",
        chiloe,
        PressureGradientForm::EqualHeights,
        10,
    )?;
    if !failed.is_empty() {
        println!("(failed: {})", failed.join("; "));
    }
    Ok(())
}
