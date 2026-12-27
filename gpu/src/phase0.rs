//! The RHS gate: the split-form RHS on the GPU ([`GpuSWE2D`]) against
//! `compute_rhs_swe_2d_parallel_into` on the CPU, node for node, and timed:
//! the fully wet `EntropyStable` on periodic beds (Phase 0), and `WetDry` on
//! a drying beach with walls (Phase 1).

use std::sync::Arc;
use std::time::Instant;

use dgcom::SWEState2D;
use dgcom::boundary::Reflective2D;
use dgcom::compute_rhs_swe_2d_parallel_into;
use dgcom::equations::ShallowWater2D;
use dgcom::mesh::{Bathymetry2D, BoundaryTag, ElementFace, Mesh2D};
use dgcom::operators::{DGOperators2D, GeometricFactors2D};
use dgcom::physics::{PhysicsBuilder, PhysicsModule, SWEPhysics2D};
use dgcom::solver::{
    SHALLOW_LINE_DEPTH_FACTOR, SWE2DRhsConfig, SWEFormulation2D, SWESolution2D, StandardLimiter2D,
    SubcellReconstruction, WetDryConfig,
};
use dgcom::source::{CoriolisSource2D, ManningFriction2D};
use dgcom::time::Integrable;
use dgcom::types::ElementIndex;

use crate::gate::{self, Bar};
use crate::swe2d::{DeviceState, Formulation, Gpu, GpuSWE2D, NN, ORDER};

const G: f64 = 9.81;

/// Deterministic pseudo-random numbers in [0, 1) (64-bit LCG).
pub(crate) struct Lcg(pub(crate) u64);

impl Lcg {
    pub(crate) fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Element size (m).
pub(crate) const DX: f64 = 100.0;

/// An `nx × ny` mesh of 100 m quadrilaterals, doubly periodic or walled,
/// its interior vertices moved by up to `jitter · DX` (0: parallelograms
/// throughout).
pub(crate) fn quad_mesh(nx: usize, ny: usize, jitter: f64, periodic: bool) -> Mesh2D {
    let mut rng = Lcg(20_261_115);
    let mut vertices = Vec::with_capacity((nx + 1) * (ny + 1));
    for j in 0..=ny {
        for i in 0..=nx {
            let (mut x, mut y) = (i as f64 * DX, j as f64 * DX);
            if i > 0 && i < nx && j > 0 && j < ny {
                x += jitter * DX * (2.0 * rng.next() - 1.0);
                y += jitter * DX * (2.0 * rng.next() - 1.0);
            }
            vertices.push([x, y]);
        }
    }
    let elements = (0..ny)
        .flat_map(|j| {
            (0..nx).map(move |i| {
                let v0 = j * (nx + 1) + i;
                [v0, v0 + 1, v0 + nx + 2, v0 + nx + 1]
            })
        })
        .collect();
    let pairs: Vec<_> = if !periodic {
        Vec::new()
    } else {
        (0..ny)
            .map(|j| {
                (
                    ElementFace::new(j * nx + nx - 1, 1),
                    ElementFace::new(j * nx, 3),
                )
            })
            .chain((0..nx).map(|i| {
                (
                    ElementFace::new((ny - 1) * nx + i, 2),
                    ElementFace::new(i, 0),
                )
            }))
            .collect()
    };
    Mesh2D::from_quads(vertices, elements, &pairs, |_| BoundaryTag::Wall)
        .expect("a structured grid is a valid quad mesh")
}

/// A mesh with its operators, geometry, bed, state and formulation.
pub struct Case {
    pub mesh: Arc<Mesh2D>,
    pub ops: Arc<DGOperators2D>,
    pub geom: Arc<GeometricFactors2D>,
    pub bathymetry: Arc<Bathymetry2D>,
    pub equation: ShallowWater2D,
    pub q: SWESolution2D,
    pub formulation: Formulation,
    /// Manning's n of the bed friction, if any
    pub manning: Option<f64>,
    /// The Coriolis force
    pub coriolis: CoriolisSource2D,
}

/// The wet/dry depth of the beach (`WetDryConfig::DEFAULT_H_DRY`).
const H_DRY: f64 = 1e-3;

impl Case {
    /// A doubly periodic mesh, a smooth bed 12–28 m deep and a smooth wet
    /// state on it: `EntropyStable`.
    pub fn new(nx: usize, ny: usize, jitter: f64) -> Self {
        let mesh = quad_mesh(nx, ny, jitter, true);
        let ops = DGOperators2D::new(ORDER);
        let geom = GeometricFactors2D::compute(&mesh, &ops);
        let (kx, ky) = (
            std::f64::consts::TAU / (nx as f64 * DX),
            std::f64::consts::TAU / (ny as f64 * DX),
        );
        let bathymetry = Bathymetry2D::from_function(&mesh, &ops, &geom, |x, y| {
            -20.0 - 8.0 * (kx * x).sin() * (ky * y).cos()
        });
        let mut q = SWESolution2D::new(mesh.n_elements, NN);
        for k in 0..mesh.n_elements {
            let ki = ElementIndex::new(k);
            for i in 0..NN {
                let [x, y] = mesh.reference_to_physical(ki, ops.nodes_r[i], ops.nodes_s[i]);
                let eta = 0.3 * (2.0 * kx * x).cos() * (ky * y).sin();
                let h = eta - bathymetry.get(ki, i);
                let (u, v) = (0.6 * (ky * y).sin(), 0.4 * (kx * x).cos());
                q.set_state(ki, i, SWEState2D::new(h, h * u, h * v));
            }
        }
        Self {
            mesh: Arc::new(mesh),
            ops: Arc::new(ops),
            geom: Arc::new(geom),
            bathymetry: Arc::new(bathymetry),
            equation: ShallowWater2D::new(G),
            q,
            formulation: Formulation::EntropyStable,
            manning: None,
            // An f-plane
            coriolis: CoriolisSource2D::f_plane_at_latitude(63.5),
        }
    }

    /// A walled drying beach: a bed from −8 m to +2 m along x with bumps, a
    /// wavy surface and flow towards the shore, which dries a band along the
    /// shoreline; with `films`, films (≤ 0.2 mm) and dry nodes scattered over
    /// all of it too (5 % each, most elements on the subcells): `WetDry`.
    pub fn beach(nx: usize, ny: usize, jitter: f64, films: bool) -> Self {
        let mesh = quad_mesh(nx, ny, jitter, false);
        let ops = DGOperators2D::new(ORDER);
        let geom = GeometricFactors2D::compute(&mesh, &ops);
        let lx = nx as f64 * DX;
        let bathymetry = Bathymetry2D::from_function(&mesh, &ops, &geom, |x, y| {
            -8.0 + 10.0 * x / lx + 0.6 * (0.01 * y).sin() * (0.004 * x).cos()
        });
        let mut rng = Lcg(11);
        let mut q = SWESolution2D::new(mesh.n_elements, NN);
        for k in 0..mesh.n_elements {
            let ki = ElementIndex::new(k);
            for i in 0..NN {
                let [x, y] = mesh.reference_to_physical(ki, ops.nodes_r[i], ops.nodes_s[i]);
                let eta = 0.1 + 0.25 * (0.003 * x + 0.002 * y).sin();
                let b = bathymetry.get(ki, i);
                let r = rng.next();
                let h = if films && r < 0.05 {
                    0.0
                } else if films && r < 0.1 {
                    2e-4 * rng.next()
                } else {
                    (eta - b).max(0.0)
                };
                let u = 0.8 * (1.0 + 0.5 * (0.01 * y).sin()) + 0.3 * (rng.next() - 0.5);
                let v = 0.3 * (0.005 * x).cos() + 0.2 * (rng.next() - 0.5);
                q.set_state(ki, i, SWEState2D::new(h, h * u, h * v));
            }
        }
        Self {
            mesh: Arc::new(mesh),
            ops: Arc::new(ops),
            geom: Arc::new(geom),
            bathymetry: Arc::new(bathymetry),
            equation: ShallowWater2D::new(G),
            q,
            formulation: Formulation::WetDry {
                subcell_depth: H_DRY,
                h_dry: H_DRY,
                reconstruction: SubcellReconstruction::State,
            },
            manning: Some(0.025),
            // A β-plane: f of each node's y
            coriolis: CoriolisSource2D::beta_plane_at_latitude(63.5, 0.5 * ny as f64 * DX),
        }
    }

    /// The CPU's RHS configuration of this case, its walls `wall`.
    pub fn rhs_config<'a>(&'a self, wall: &'a Reflective2D) -> SWE2DRhsConfig<'a, Reflective2D> {
        let config = SWE2DRhsConfig::new(&self.equation, wall)
            .with_bathymetry(&self.bathymetry)
            .with_source_terms(&self.coriolis);
        match self.formulation {
            Formulation::EntropyStable => config.with_formulation(SWEFormulation2D::EntropyStable),
            Formulation::WetDry {
                subcell_depth,
                h_dry,
                reconstruction,
            } => config
                .with_formulation(SWEFormulation2D::WetDry)
                .with_dry_threshold(h_dry)
                .with_subcell_depth(subcell_depth)
                .with_subcell_reconstruction(reconstruction),
        }
    }

    /// This case with subcells that reconstruct the bed alone
    /// (`SubcellReconstruction::Bed`, a 3D model's first-order shore flux).
    pub fn with_bed_subcells(mut self) -> Self {
        if let Formulation::WetDry { reconstruction, .. } = &mut self.formulation {
            *reconstruction = SubcellReconstruction::Bed;
        }
        self
    }

    /// This case with the subcells of a 2D run by default: the state's, on
    /// the lines with a shallow node (`StateOnShallowLines`).
    pub fn with_default_subcells(mut self) -> Self {
        if let Formulation::WetDry {
            subcell_depth,
            h_dry,
            reconstruction,
        } = &mut self.formulation
        {
            *subcell_depth = SHALLOW_LINE_DEPTH_FACTOR * *h_dry;
            *reconstruction = SubcellReconstruction::default();
        }
        self
    }

    /// Bed-only subcells, and flux differencing on the lines that reach
    /// `depth` at every node.
    pub fn with_shallow_lines(mut self, depth: f64) -> Self {
        if let Formulation::WetDry {
            subcell_depth,
            reconstruction,
            ..
        } = &mut self.formulation
        {
            *subcell_depth = depth;
            *reconstruction = SubcellReconstruction::BedOnShallowLines;
        }
        self
    }

    pub fn n_elements(&self) -> usize {
        self.mesh.n_elements
    }

    /// Elements on the subcells (a node shallower than the subcell depth).
    pub fn subcell_elements(&self) -> usize {
        let Formulation::WetDry { subcell_depth, .. } = self.formulation else {
            return 0;
        };
        self.q.data[0]
            .chunks(NN)
            .filter(|h| h.iter().any(|&h| h < subcell_depth))
            .count()
    }

    pub fn affine_elements(&self) -> usize {
        (0..self.n_elements())
            .filter(|&k| self.geom.element_geometry(k).affine)
            .count()
    }

    /// The GPU physics module of this case: its CPU module `twin`
    /// ([`Self::cpu_physics`]) as a device runs it.
    pub fn gpu_physics<'a>(
        &self,
        gpu: &Arc<Gpu>,
        twin: &'a SWEPhysics2D<Reflective2D>,
    ) -> GpuSWE2D<'a> {
        let form = twin.device_form().expect("a device form");
        GpuSWE2D::from_form(gpu, &form).expect("GPU physics")
    }

    /// The CPU physics module of this case, as the case runner builds it
    /// (`swe_builder`: the positivity limiter and `WetDryConfig::default()`
    /// for wetting and drying, Manning friction point-implicit).
    pub fn cpu_physics(&self) -> SWEPhysics2D<Reflective2D> {
        let mut builder = PhysicsBuilder::swe_2d(
            self.mesh.clone(),
            self.ops.clone(),
            self.geom.clone(),
            self.equation.clone(),
            Reflective2D::new(),
        )
        .with_bathymetry(self.bathymetry.clone())
        .with_source(self.coriolis);
        builder = match self.formulation {
            Formulation::EntropyStable => builder.with_formulation(SWEFormulation2D::EntropyStable),
            Formulation::WetDry { .. } => builder
                .with_limiter(StandardLimiter2D::Positivity(WetDryConfig::DEFAULT_H_DRY))
                .with_wet_dry(WetDryConfig::default()),
        };
        if let Some(n) = self.manning {
            builder = builder.with_implicit_friction(ManningFriction2D::new(G, n));
        }
        let mut physics = builder.build();
        if let Formulation::WetDry {
            subcell_depth,
            reconstruction,
            ..
        } = self.formulation
        {
            physics.subcell_depth = Some(subcell_depth);
            physics.subcell_reconstruction = reconstruction;
        }
        physics
    }
}

/// The CPU kernel the gates compare against.
pub fn cpu_kernel() -> &'static str {
    if cfg!(feature = "simd") {
        "batched (simd)"
    } else {
        "scalar"
    }
}

/// Distance in units in the last place between two finite f64.
pub(crate) fn ulps(a: f64, b: f64) -> u64 {
    let key = |x: f64| {
        let bits = x.to_bits() as i64;
        if bits < 0 { i64::MIN - bits } else { bits }
    };
    key(a).abs_diff(key(b))
}

/// Agreement of two states: nodes identical in all three fields, the largest
/// difference in ulp and relative to each field's largest value.
pub fn agreement(cpu: &SWESolution2D, gpu: &SWESolution2D) -> (usize, u64, f64) {
    let n_nodes = cpu.data[0].len();
    let identical = (0..n_nodes)
        .filter(|&n| (0..3).all(|v| cpu.data[v][n].to_bits() == gpu.data[v][n].to_bits()))
        .count();
    let (mut worst_ulps, mut worst_rel) = (0u64, 0.0f64);
    for v in 0..3 {
        let scale = cpu.data[v].iter().fold(0.0f64, |m, x| m.max(x.abs()));
        for n in 0..n_nodes {
            let (c, g) = (cpu.data[v][n], gpu.data[v][n]);
            assert!(
                g.is_finite(),
                "non-finite GPU value at node {n}, variable {v}"
            );
            worst_ulps = worst_ulps.max(ulps(c, g));
            worst_rel = worst_rel.max((c - g).abs() / scale);
        }
    }
    (identical, worst_ulps, worst_rel)
}

/// Whether the running gate holds a 2D state against the CPU's
/// (`gate::holds`): every node's bits, or every value within its tolerance
/// of its field's largest.
pub(crate) fn holds(identical: usize, nodes: usize, worst_rel: f64) -> bool {
    gate::holds(
        identical,
        usize::from(worst_rel.is_nan() || worst_rel > gate::tolerance()),
        nodes,
    )
}

/// One case on both: agreement and, if `iterations > 0`, the time per
/// element evaluation.
fn run_case(
    label: &str,
    case: &Case,
    gpu: &Arc<Gpu>,
    iterations: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let wall = Reflective2D::new();
    let config = case.rhs_config(&wall);
    let n_el = case.n_elements();
    let rhs_cpu = |out: &mut SWESolution2D| {
        compute_rhs_swe_2d_parallel_into(
            &case.q, &case.mesh, &case.ops, &case.geom, &config, 0.0, out,
        )
    };

    let mut cpu = SWESolution2D::new(n_el, NN);
    rhs_cpu(&mut cpu);

    let twin = case.cpu_physics();
    let physics = case.gpu_physics(gpu, &twin);
    let state = DeviceState::upload(gpu, &case.q);
    let mut out = state.zeros_like();
    physics.compute_rhs_into(&state, 0.0, &mut out);
    let (identical, worst_ulps, worst_rel) = agreement(&cpu, &out.download());
    println!(
        "{label}: {n_el} P{ORDER} elements ({} affine), {identical} of {} nodes bit-identical \
         to the {} CPU kernel, largest difference {worst_ulps} ulp, {worst_rel:.1e} of the \
         field's largest: {}",
        case.affine_elements(),
        n_el * NN,
        cpu_kernel(),
        gate::verdict(label, holds(identical, n_el * NN, worst_rel))
    );

    if iterations > 0 {
        for _ in 0..3 {
            rhs_cpu(&mut cpu);
        }
        let start = Instant::now();
        for _ in 0..iterations {
            rhs_cpu(&mut cpu);
        }
        let cpu_ns = start.elapsed().as_secs_f64() * 1e9 / (iterations * n_el) as f64;

        for _ in 0..3 {
            physics.compute_rhs_into(&state, 0.0, &mut out);
        }
        gpu.stream.synchronize()?;
        let gpu_iterations = 5 * iterations;
        let start = Instant::now();
        for _ in 0..gpu_iterations {
            physics.compute_rhs_into(&state, 0.0, &mut out);
        }
        gpu.stream.synchronize()?;
        let gpu_ns = start.elapsed().as_secs_f64() * 1e9 / (gpu_iterations * n_el) as f64;
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        println!(
            "  per element evaluation: CPU {cpu_ns:.1} ns ({threads} threads), GPU {gpu_ns:.1} ns \
             ({:.2}x)",
            cpu_ns / gpu_ns
        );
    }
    Ok(())
}

/// The device with `mutant`'s reconstruction against the CPU with `case`'s.
fn bed_mutant(
    what: &str,
    case: &Case,
    mutant: &Case,
    gpu: &Arc<Gpu>,
) -> Result<(), Box<dyn std::error::Error>> {
    let wall = Reflective2D::new();
    let config = case.rhs_config(&wall);
    let n_el = case.n_elements();
    let mut cpu = SWESolution2D::new(n_el, NN);
    compute_rhs_swe_2d_parallel_into(
        &case.q, &case.mesh, &case.ops, &case.geom, &config, 0.0, &mut cpu,
    );
    let twin = mutant.cpu_physics();
    let physics = mutant.gpu_physics(gpu, &twin);
    let state = DeviceState::upload(gpu, &case.q);
    let mut out = state.zeros_like();
    physics.compute_rhs_into(&state, 0.0, &mut out);
    let (identical, _, worst_rel) = agreement(&cpu, &out.download());
    let n = n_el * NN;
    let (caught, verdict) = gate::mutant(!holds(identical, n, worst_rel), identical < n);
    println!(
        "  mutant ({what}): {} of {n} nodes \
         differ, by up to {worst_rel:.1e} of the field's largest{verdict}",
        n - identical
    );
    if !caught {
        return Err("phase0: the mutant of the subcells' reconstruction went uncaught".into());
    }
    Ok(())
}

pub fn run(gpu: &Arc<Gpu>) -> Result<(), Box<dyn std::error::Error>> {
    println!("== The RHS: EntropyStable, periodic ==");
    gate::start("phase0", Bar::MIRRORED);
    run_case("parallelograms", &Case::new(48, 40, 0.0), gpu, 0)?;
    run_case("jittered", &Case::new(48, 40, 0.15), gpu, 0)?;
    if gpu.is_a_card() {
        run_case("jittered, timing", &Case::new(320, 300, 0.15), gpu, 20)?;
        run_case("parallelograms, timing", &Case::new(320, 300, 0.0), gpu, 20)?;
    }
    println!("== The RHS: WetDry, a drying beach with walls ==");
    run_case(
        "films, parallelograms",
        &Case::beach(36, 20, 0.0, true),
        gpu,
        0,
    )?;
    run_case("films, jittered", &Case::beach(36, 20, 0.2, true), gpu, 0)?;
    let default = Case::beach(36, 20, 0.2, true).with_default_subcells();
    run_case(
        "films, jittered, a 2D run's shallow lines",
        &default,
        gpu,
        0,
    )?;
    bed_mutant(
        "a 2D run's subcells on every line of the shore elements",
        &default,
        &Case::beach(36, 20, 0.2, true),
        gpu,
    )?;
    // The subcells that reconstruct the bed alone (a 3D model's first-order
    // shore flux), and as a mutant the state's reconstruction against them
    let bed = Case::beach(36, 20, 0.2, true).with_bed_subcells();
    run_case("films, jittered, the subcells' bed alone", &bed, gpu, 0)?;
    bed_mutant(
        "the subcells reconstruct the state, not the bed alone",
        &bed,
        &Case::beach(36, 20, 0.2, true),
        gpu,
    )?;
    // The 3D pass at a thin depth of 1 m also puts fully wet elements on
    // subcells, whose interfaces between wet nodes get the low-Froude
    // momentum correction.
    let mut shoal = bed;
    if let Formulation::WetDry { subcell_depth, .. } = &mut shoal.formulation {
        *subcell_depth = 2.0;
    }
    run_case("wet shoal and dry nodes, bed alone", &shoal, gpu, 0)?;
    let lines = Case::beach(36, 20, 0.2, true).with_shallow_lines(2.0);
    run_case(
        "wet shoal and dry nodes, shallow lines, jittered",
        &lines,
        gpu,
        0,
    )?;
    bed_mutant(
        "subcells on every line of the shore elements",
        &lines,
        &shoal,
        gpu,
    )?;
    run_case(
        "wet shoal and dry nodes, shallow lines, parallelograms",
        &Case::beach(36, 20, 0.0, true).with_shallow_lines(2.0),
        gpu,
        0,
    )?;
    if gpu.is_a_card() {
        run_case(
            "films, jittered, timing",
            &Case::beach(320, 300, 0.2, true),
            gpu,
            20,
        )?;
        run_case(
            "shoreline, jittered, timing",
            &Case::beach(320, 300, 0.2, false),
            gpu,
            20,
        )?;
    }
    Ok(())
}
