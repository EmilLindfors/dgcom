//! Wetting/drying and bottom-friction tests for the 2D SWE (TODO P1.2, P1.7).
//!
//! All runs use the production path, `Simulation` + `SSPRK3` + `SWEPhysics2D`,
//! with the wet/dry defaults: the `WetDry` split form with subcell finite volumes
//! in partially dry elements, positivity limiting towards h ≥ 0,
//! Kurganov–Petrova desingularization, point-implicit thin-layer relaxation
//! and the positivity CFL cap.
//!
//! Before P1.2 (a collocated form, `main` at 521ca1a): the shoreline lake
//! at rest reached the 20 m/s velocity cap at P1 and P3 and 5.6 m/s at P2, with
//! 0.13–0.57 m surface errors; Thacker's L1 depth error was 9.2 % (P2, 20²).

use std::f64::consts::PI;
use std::sync::Arc;

use dgcom::boundary::Reflective2D;
use dgcom::equations::ShallowWater2D;
use dgcom::mesh::{Bathymetry2D, Mesh2D};
use dgcom::operators::{DGOperators2D, GeometricFactors2D};
use dgcom::physics::{PhysicsBuilder, PhysicsModule, SWEPhysics2DBuilder};
use dgcom::simulation::Simulation;
use dgcom::solver::{
    KuzminParameter2D, LINEAR_CFL_SAFETY, POSITIVITY_RELAXATION_SAFETY, PositivityBound,
    SWEFormulation2D, SWESolution2D, SWEState2D, StandardLimiter2D, SubcellReconstruction,
    WetDryConfig, element_dt_swe_2d, linear_cfl_subcells_swe_2d, positivity_cfl_swe_2d,
};
use dgcom::source::{ManningFriction2D, SpatiallyVaryingManning2D};
use dgcom::time::{SSPRK3, SspScheme};
use dgcom::types::{Depth, ElementIndex};

const G: f64 = 9.81;

struct Setup {
    mesh: Arc<Mesh2D>,
    ops: Arc<DGOperators2D>,
    geom: Arc<GeometricFactors2D>,
}

impl Setup {
    fn new(mesh: Mesh2D, order: usize) -> Self {
        let ops = Arc::new(DGOperators2D::new(order));
        let geom = Arc::new(GeometricFactors2D::compute(&mesh, &ops));
        Self {
            mesh: Arc::new(mesh),
            ops,
            geom,
        }
    }

    fn builder(&self) -> SWEPhysics2DBuilder<Reflective2D> {
        PhysicsBuilder::swe_2d(
            self.mesh.clone(),
            self.ops.clone(),
            self.geom.clone(),
            ShallowWater2D::new(G),
            Reflective2D::new(),
        )
    }

    /// Wet/dry physics over bathymetry `bed` with the positivity limiter and
    /// the wet/dry treatment.
    fn wet_dry_over(
        &self,
        h_dry: f64,
        bed: impl Fn(f64, f64) -> f64,
    ) -> SWEPhysics2DBuilder<Reflective2D> {
        let bathymetry = Bathymetry2D::from_function(&self.mesh, &self.ops, &self.geom, bed);
        self.builder()
            .with_bathymetry(Arc::new(bathymetry))
            .with_limiter(StandardLimiter2D::Positivity(h_dry))
            .with_wet_dry(WetDryConfig::new(Depth::new(h_dry), G))
    }

    fn node_xy(&self, k: ElementIndex, i: usize) -> (f64, f64) {
        let [x, y] = self
            .mesh
            .reference_to_physical(k, self.ops.nodes_r[i], self.ops.nodes_s[i]);
        (x, y)
    }

    fn nodes(&self) -> impl Iterator<Item = (ElementIndex, usize)> + '_ {
        ElementIndex::iter(self.mesh.n_elements)
            .flat_map(|k| (0..self.ops.n_nodes).map(move |i| (k, i)))
    }

    fn fill(&self, f: impl Fn(f64, f64) -> SWEState2D) -> SWESolution2D {
        let mut q = SWESolution2D::new(self.mesh.n_elements, self.ops.n_nodes);
        for (k, i) in self.nodes() {
            let (x, y) = self.node_xy(k, i);
            q.set_state(k, i, f(x, y));
        }
        q
    }

    /// ∫ f(q, x, y) dA with the GLL quadrature
    fn integrate(&self, q: &SWESolution2D, f: impl Fn(SWEState2D, f64, f64) -> f64) -> f64 {
        self.nodes()
            .map(|(k, i)| {
                let (x, y) = self.node_xy(k, i);
                self.ops.weights[i]
                    * self.geom.jacobian(k.as_usize(), i)
                    * f(q.get_state(k, i), x, y)
            })
            .sum()
    }

    fn mass(&self, q: &SWESolution2D) -> f64 {
        self.integrate(q, |s, _, _| s.h)
    }
}

/// Largest |u| over nodes deeper than `h_floor`.
fn max_speed(q: &SWESolution2D, h_floor: f64) -> f64 {
    let [h, hu, hv] = &q.data;
    (0..h.len())
        .filter(|&j| h[j] > h_floor)
        .map(|j| hu[j].hypot(hv[j]) / h[j])
        .fold(0.0, f64::max)
}

fn min_depth(q: &SWESolution2D) -> f64 {
    q.h_data().iter().copied().fold(f64::INFINITY, f64::min)
}

// ---------------------------------------------------------------------------
// Dam break onto a dry bed
// ---------------------------------------------------------------------------

/// Ritter (1892): depth h0 for x < x0 and a dry bed beyond, released at t = 0.
fn ritter(x: f64, t: f64, h0: f64, x0: f64) -> (f64, f64) {
    let c0 = (G * h0).sqrt();
    let xi = (x - x0) / t;
    if xi <= -c0 {
        (h0, 0.0)
    } else if xi >= 2.0 * c0 {
        (0.0, 0.0)
    } else {
        ((2.0 * c0 - xi).powi(2) / (9.0 * G), 2.0 / 3.0 * (xi + c0))
    }
}

/// Relative L1 depth error against Ritter's solution on an n × 2 mesh (P2,
/// Kuzmin + positivity limiter), checking mass, positivity and speeds.
fn dam_break_error(n: usize) -> f64 {
    let (h0, x0, t_end) = (1.0, 50.0, 5.0);
    let c0 = (G * h0).sqrt();
    let setup = Setup::new(Mesh2D::uniform_rectangle(0.0, 100.0, 0.0, 4.0, n, 2), 2);
    let physics = setup
        .builder()
        .with_limiter(StandardLimiter2D::KuzminWithPositivity {
            kuzmin: KuzminParameter2D::strict(),
            h_min: WetDryConfig::DEFAULT_H_DRY,
        })
        .with_wet_dry(WetDryConfig::default())
        .build();
    let mut q = setup.fill(|x, _| SWEState2D::new(if x < x0 { h0 } else { 0.0 }, 0.0, 0.0));
    let mass0 = setup.mass(&q);

    let (mut lowest, mut fastest) = (f64::INFINITY, 0.0_f64);
    // CFL 1 is capped at the positivity bound
    let sim = Simulation::new(physics, SSPRK3).with_cfl(1.0);
    let result = sim.run_with_callback(&mut q, 0.0, t_end, |q, _| {
        lowest = lowest.min(min_depth(q));
        fastest = fastest.max(max_speed(q, 0.0));
    });
    assert!(result.success, "{result:?}");

    let tag = format!("n = {n}");
    let mass_drift = (setup.mass(&q) - mass0).abs() / mass0;
    assert!(mass_drift < 1e-13, "{tag}: mass drift {mass_drift:e}");
    assert!(lowest >= 0.0, "{tag}: negative depth {lowest:e}");
    assert_eq!(sim.physics().negative_depth_clips(), 0, "{tag}");
    // The front moves at 2c0 = 6.3 m/s; nothing may outrun it
    assert!(fastest < 2.0 * c0, "{tag}: |u| reached {fastest:.2} m/s");

    setup.integrate(&q, |s, x, _| (s.h - ritter(x, t_end, h0, x0).0).abs()) / mass0
}

#[test]
fn dam_break_onto_dry_bed_matches_ritter() {
    // First order: a strict Kuzmin limiter at the dry front and the
    // rarefaction corners, and subcell finite volumes in the front elements
    let (coarse, fine) = (dam_break_error(50), dam_break_error(100));
    let rate = (coarse / fine).log2();
    println!("dam break L1(h)/mass: n=50 {coarse:.3e}, n=100 {fine:.3e}");
    assert!(fine < 0.02, "L1 error {fine:.3e}");
    assert!(rate > 0.8, "rate {rate:.2}");
}

// ---------------------------------------------------------------------------
// Thacker's planar surface in a paraboloid
// ---------------------------------------------------------------------------

/// Thacker (1981) planar oscillation in a paraboloid, SWASHES parameters
/// (Delestre et al. 2013): the wet disc slides around the bowl with period
/// 2π/ω, so the shoreline wets and dries everywhere.
struct Thacker {
    a: f64,
    h0: f64,
    eta: f64,
    l: f64,
}

impl Thacker {
    const SWASHES: Self = Self {
        a: 1.0,
        h0: 0.1,
        eta: 0.5,
        l: 4.0,
    };

    fn omega(&self) -> f64 {
        (2.0 * G * self.h0).sqrt() / self.a
    }

    fn bed(&self, x: f64, y: f64) -> f64 {
        let r2 = (x - 0.5 * self.l).powi(2) + (y - 0.5 * self.l).powi(2);
        -self.h0 * (1.0 - r2 / (self.a * self.a))
    }

    fn exact(&self, x: f64, y: f64, t: f64) -> SWEState2D {
        let w = self.omega();
        let (xc, yc) = (x - 0.5 * self.l, y - 0.5 * self.l);
        let surface = self.eta * self.h0 / (self.a * self.a)
            * (2.0 * xc * (w * t).cos() + 2.0 * yc * (w * t).sin() - self.eta);
        let h = surface - self.bed(x, y);
        if h > 0.0 {
            let (u, v) = (-self.eta * w * (w * t).sin(), self.eta * w * (w * t).cos());
            SWEState2D::from_primitives(h, u, v)
        } else {
            SWEState2D::zero()
        }
    }
}

/// Thacker's case over one period on an n × n P2 mesh; returns the relative
/// L1 depth error and the largest speed where h > 1 cm (a tenth of the depth).
///
/// The dry threshold is 1e-5 m = 1e-4 of the 0.1 m bowl depth: the 1 mm
/// field-scale default is 1 % of this laboratory case and dominates its
/// error.
fn thacker_one_period(n: usize) -> (f64, f64) {
    thacker_one_period_with(n, SubcellReconstruction::default(), None)
}

/// [`thacker_one_period`] with a choice of reconstruction and subcell depth.
fn thacker_one_period_with(
    n: usize,
    reconstruction: SubcellReconstruction,
    subcell_depth: Option<f64>,
) -> (f64, f64) {
    let case = Thacker::SWASHES;
    let period = 2.0 * PI / case.omega();
    let setup = Setup::new(Mesh2D::uniform_rectangle(0.0, case.l, 0.0, case.l, n, n), 2);
    let mut physics = setup.wet_dry_over(1e-5, |x, y| case.bed(x, y)).build();
    physics.subcell_reconstruction = reconstruction;
    physics.subcell_depth = subcell_depth;

    let mut q = setup.fill(|x, y| case.exact(x, y, 0.0));
    let mass0 = setup.mass(&q);
    let mut lowest = f64::INFINITY;
    let sim = Simulation::new(physics, SSPRK3).with_cfl(1.0);
    let result = sim.run_with_callback(&mut q, 0.0, period, |q, _| {
        lowest = lowest.min(min_depth(q));
    });
    assert!(result.success, "{result:?}");

    let exact = |x, y| case.exact(x, y, period);
    let exact_mass = setup.integrate(&q, |_, x, y| exact(x, y).h);
    let depth_error = setup.integrate(&q, |s, x, y| (s.h - exact(x, y).h).abs()) / exact_mass;
    let speed = max_speed(&q, 1e-2);
    let mass_drift = (setup.mass(&q) - mass0).abs() / mass0;
    println!(
        "Thacker P2 {n}²: L1(h) {depth_error:.3e}, max |u| {speed:.2} (exact {:.2}), mass drift {mass_drift:.1e}",
        case.eta * case.omega()
    );

    assert!(mass_drift < 1e-12, "mass drift {mass_drift:e}");
    assert!(lowest >= 0.0, "negative depth {lowest:e}");
    assert_eq!(sim.physics().negative_depth_clips(), 0);
    (depth_error, speed)
}

/// Errors at two resolutions must be below `bound` and converge faster than
/// first order; speeds where h > 1 cm stay near the exact 0.70 m/s.
#[test]
fn thacker_planar_oscillation_converges() {
    // Measured: 5.2 % / 1.8 % at 16² / 32² (rate 1.55); with the subcells on
    // every line of an element the shoreline crosses 5.7 % / 1.7 %, and
    // 4.4 % / 1.2 % at 20² / 40². With first-order subcells (no
    // reconstruction) this was 22.6 % / 7.3 %. Max |u| where h > 1 cm:
    // 0.87 m/s at 32².
    let (coarse, _) = thacker_one_period(16);
    let (fine, speed) = thacker_one_period(32);
    let rate = (coarse / fine).log2();
    assert!(fine < 0.02, "L1 depth error {fine:.3e}");
    assert!(rate > 1.5, "rate {rate:.2}");
    assert!(speed < 1.0, "max |u| {speed:.2} m/s");
}

/// The subcells that reconstruct the bed alone (`SubcellReconstruction::Bed`,
/// which the barotropic pass of a 3D model takes with
/// `Hydrostatic3D::with_first_order_shore_flux`) on the same case: every
/// element the moving shoreline crosses is first order in the free surface
/// and the velocity there. No depth is negative or clipped and the mass
/// holds (asserted in `thacker_one_period_with`); the error is what the
/// first order costs. Measured: 10.4 % / 2.75 % at 16² / 32² (rate 1.9)
/// against the state's 5.75 % / 1.75 % (with no reconstruction at all it was
/// 22.6 % / 7.3 %: the bed is still reconstructed here), and a largest speed
/// of 0.83 m/s where h > 1 cm (exact 0.70; the state's 0.98).
#[test]
fn thacker_planar_oscillation_with_bed_only_subcells() {
    let bed = SubcellReconstruction::Bed;
    let (coarse, _) = thacker_one_period_with(16, bed, None);
    let (fine, speed) = thacker_one_period_with(32, bed, None);
    let rate = (coarse / fine).log2();
    println!("bed-only subcells: L1 depth error {coarse:.3e} → {fine:.3e}, rate {rate:.2}");
    assert!(fine < 0.035, "L1 depth error {fine:.3e}");
    assert!(rate > 1.5, "rate {rate:.2}");
    assert!(speed < 1.0, "max |u| {speed:.2} m/s");
}

/// Extend the subcells to a fifth of the bowl depth. As the shore moves,
/// fully wet elements with reduced momentum damping become partially dry
/// and switch back to full HLL, then flood again. With full HLL throughout
/// (fd62207) the errors were 5.87% and 2.14% at 32² and 64², rate 1.46.
#[test]
fn thacker_planar_oscillation_with_fully_wet_shore_elements() {
    let run = |n| thacker_one_period_with(n, SubcellReconstruction::Bed, Some(0.02));
    let (coarse, _) = run(32);
    let (fine, speed) = run(64);
    let rate = (coarse / fine).log2();
    println!("wet shore elements: L1 depth error {coarse:.3e} → {fine:.3e}, rate {rate:.2}");
    assert!(coarse < 0.06, "32² L1 depth error {coarse:.3e}");
    assert!(fine < 0.023, "64² L1 depth error {fine:.3e}");
    assert!(rate > 1.3, "rate {rate:.2}");
    assert!(speed < 1.0, "max |u| {speed:.2} m/s");
}

/// The same bowl and subcell depth with the bed-only subcells on the lines
/// with a shallow node alone (`SubcellReconstruction::BedOnShallowLines`):
/// in an element the shoreline crosses, the lines whose nodes all hold the
/// subcell depth of water keep the flux differencing beside its dry nodes,
/// and a line turns to the subcells as a node of it falls under that depth.
/// No depth is negative or clipped and the mass holds (asserted in
/// `thacker_one_period_with`).
#[test]
fn thacker_planar_oscillation_with_shallow_lines() {
    let run = |n| thacker_one_period_with(n, SubcellReconstruction::BedOnShallowLines, Some(0.02));
    let (coarse, _) = run(32);
    let (fine, speed) = run(64);
    let rate = (coarse / fine).log2();
    println!("shallow lines: L1 depth error {coarse:.3e} → {fine:.3e}, rate {rate:.2}");
    assert!(coarse < 0.06, "32² L1 depth error {coarse:.3e}");
    assert!(fine < 0.023, "64² L1 depth error {fine:.3e}");
    assert!(rate > 1.3, "rate {rate:.2}");
    assert!(speed < 1.0, "max |u| {speed:.2} m/s");
}

// ---------------------------------------------------------------------------
// Lake at rest with a shoreline
// ---------------------------------------------------------------------------

/// Plane beach B = −1 + x/50 on [0, 100] m, shoreline at x = 50, η = 0.
fn beach(x: f64, _y: f64) -> f64 {
    -1.0 + x / 50.0
}

fn run_beach_at_rest(order: usize, t_end: f64) -> (Setup, SWESolution2D) {
    let setup = Setup::new(
        Mesh2D::uniform_rectangle(0.0, 100.0, 0.0, 10.0, 23, 2),
        order,
    );
    let physics = setup
        .wet_dry_over(WetDryConfig::DEFAULT_H_DRY, beach)
        .build();
    let mut q = setup.fill(|x, y| SWEState2D::new((-beach(x, y)).max(0.0), 0.0, 0.0));
    let sim = Simulation::new(physics, SSPRK3).with_cfl(1.0);
    assert!(sim.run(&mut q, 0.0, t_end).success);
    assert_eq!(sim.physics().negative_depth_clips(), 0);
    (setup, q)
}

/// Largest surface error |η| over nodes deeper than 1 cm, and over the
/// offshore part x < 30 m.
fn beach_errors(setup: &Setup, q: &SWESolution2D) -> (f64, f64) {
    let (mut near, mut offshore) = (0.0_f64, 0.0_f64);
    for (k, i) in setup.nodes() {
        let (x, y) = setup.node_xy(k, i);
        let s = q.get_state(k, i);
        let eta = (s.h + beach(x, y)).abs();
        if s.h > 1e-2 {
            near = near.max(eta);
        }
        if x < 30.0 {
            offshore = offshore.max(eta);
        }
    }
    (near, offshore)
}

#[test]
fn lake_at_rest_with_shoreline_is_exact() {
    // P1.7 gate. WetDry: subcell finite volumes with hydrostatic
    // reconstruction in the shoreline elements
    for order in 1..=4 {
        let (setup, q) = run_beach_at_rest(order, 100.0);
        let speed = max_speed(&q, 0.0);
        let (near, _) = beach_errors(&setup, &q);
        assert!(
            speed < 1e-10 && near < 1e-10,
            "P{order}: |u| {speed:.2e}, |η| {near:.2e}"
        );
    }
}

// ---------------------------------------------------------------------------
// A pond walled in by land
// ---------------------------------------------------------------------------

/// One wet node 25 m deep at `pond`, the ground at `sill` everywhere else, on
/// a 3 × 3 P2 mesh of 100 m elements; the water starts level at 0, the pond's
/// with 1 m/s along x, and there is no friction. Returns the pond's largest
/// speed after `t_end`.
fn walled_pond_speed(pond: (f64, f64), sill: f64, t_end: f64) -> f64 {
    let setup = Setup::new(Mesh2D::uniform_rectangle(0.0, 300.0, 0.0, 300.0, 3, 3), 2);
    let bed = move |x: f64, y: f64| {
        if (x - pond.0).hypot(y - pond.1) < 1.0 {
            -25.0
        } else {
            sill
        }
    };
    let physics = setup.wet_dry_over(WetDryConfig::DEFAULT_H_DRY, bed).build();
    let mut q = setup.fill(|x, y| {
        let h = (-bed(x, y)).max(0.0);
        SWEState2D::from_primitives(h, if h > 20.0 { 1.0 } else { 0.0 }, 0.0)
    });
    let mass0 = setup.mass(&q);
    let sim = Simulation::new(physics, SSPRK3).with_cfl(1.0);
    assert!(sim.run(&mut q, 0.0, t_end).success);
    assert_eq!(sim.physics().negative_depth_clips(), 0);
    let drift = (setup.mass(&q) - mass0).abs() / mass0;
    assert!(drift < 1e-12, "mass drift {drift:e}");
    let speeds = q.h_data().iter().zip(q.hu_data()).zip(q.hv_data());
    speeds
        .filter(|((h, _), _)| **h > 20.0)
        .fold(0.0, |most, ((h, hu), hv)| most.max(hu.hypot(*hv) / h))
}

#[test]
fn a_walled_pond_stops_its_current() {
    // A node walled in by higher dry nodes moves no water, so the land must
    // stop its velocity. The pond at an element's centre, at a mid-edge node
    // (two copies) and at a vertex (four)
    let speeds = [(150.0, 150.0), (150.0, 200.0), (200.0, 200.0)].map(|pond| {
        let speed = walled_pond_speed(pond, 2.0, 600.0);
        println!("pond at {pond:?}: |u| {speed:.3e} m/s after 600 s");
        (pond, speed)
    });
    for (pond, speed) in speeds {
        assert!(speed < 1e-2, "pond at {pond:?}: |u| = {speed:.3e} m/s");
    }
}

/// The same pit with its rim 5 cm under water: next to none of its column can
/// pass, so the rim must stop it as land does (`closed_share`). With the wall
/// at dry sills alone it kept 0.97 m/s for 600 s at an element's centre and
/// 0.28 at a mid-edge node, and on the Frøya coastline a 5 m node behind such
/// a sill reached 8 m/s on the rising tide.
#[test]
fn a_pit_behind_a_covered_sill_stops_its_current() {
    for pond in [(150.0, 150.0), (150.0, 200.0), (200.0, 200.0)] {
        let speed = walled_pond_speed(pond, -0.05, 60.0);
        println!("pit at {pond:?}: |u| {speed:.3e} m/s after 60 s");
        assert!(speed < 0.2, "pit at {pond:?}: |u| = {speed:.3e} m/s");
    }
}

/// A pit whose two walls are in two elements: 17 m of water on an element
/// face against the coast, land beyond it on one side and a sill 1.2 m under
/// water on the other. Neither element's line sees both walls, and the water
/// ran round between the node's two copies: a standing eddy as wide as they
/// are, 1.6 m/s for hours at every low water in Bodø's scored day, with a
/// jump of 0.5 m in the surface. Its bed, on a mesh of 100 m elements, and
/// its state there.
#[test]
fn a_pit_on_an_element_face_holds_no_eddy() {
    let setup = Setup::new(Mesh2D::uniform_rectangle(0.0, 300.0, 0.0, 300.0, 3, 3), 2);
    // By 50 m, from the south, eastwards
    const BED: [[f64; 7]; 7] = [
        [-30.0; 7],
        [-28.0; 7],
        [-25.7; 7],
        [-19.6, -19.9, -20.0, -19.8, -19.9, -19.2, -23.2],
        [4.8, 2.0, -19.0, -19.0, -19.0, -19.1, -23.2],
        [4.6, 2.9, -0.2, -12.0, -17.1, 2.0, 3.8],
        [4.8, 3.3, 3.1, -1.7, -17.1, 2.9, 4.0],
    ];
    let bed = |x: f64, y: f64| BED[(y / 50.0).round() as usize][(x / 50.0).round() as usize];
    let physics = setup
        .wet_dry_over(WetDryConfig::DEFAULT_H_DRY, bed)
        .with_implicit_friction(ManningFriction2D::new(G, 0.025))
        .build();
    let still = |x: f64, y: f64| SWEState2D::from_primitives((-0.5 - bed(x, y)).max(0.0), 0.0, 0.0);
    let mut q = setup.fill(still);
    let el = |i: usize| ElementIndex::new(6 + i);
    for (k, at, u, v) in [
        (el(1), 8, -1.0, -0.2),
        (el(1), 7, -1.5, 0.0),
        (el(1), 5, -0.2, -0.35),
        (el(1), 4, -0.2, -0.1),
        (el(2), 6, -0.6, 0.0),
        (el(2), 3, 0.15, 0.75),
    ] {
        let h = q.get_state(k, at).h;
        q.set_state(k, at, SWEState2D::from_primitives(h, u, v));
    }
    let sim = Simulation::new(physics, SSPRK3).with_cfl(1.0);
    // 1.79 m/s after ten minutes and 1.76 after forty with the copies open
    assert!(sim.run(&mut q, 0.0, 600.0).success);
    let speed = max_speed(&q, 0.5);
    println!("pit on an element face: |u| {speed:.3e} m/s after 600 s");
    assert!(speed < 0.05, "|u| = {speed:.3e} m/s");
}

/// Water 0.25 m deep at the landward end of a level shelf, the shelf dry
/// beyond it and the sea 0.5 m below: beds every 50 m of +4, +4, −0.28,
/// −0.28 (the shelf), −1.3 and −6 m on, 100 m P2 elements, the film's node
/// `shift` nodes from an element face. Returns the depth left there after
/// `t_end`.
fn film_on_a_shelf(shift: usize, t_end: f64) -> f64 {
    let setup = Setup::new(Mesh2D::uniform_rectangle(0.0, 1000.0, 0.0, 100.0, 10, 1), 2);
    let film = 100.0 + 50.0 * shift as f64;
    let bed = move |x: f64, _y: f64| match ((x - film) / 50.0).round() as i64 {
        ..0 => 4.0,
        0 | 1 => -0.28,
        2 => -1.3,
        _ => -6.0,
    };
    let physics = setup.wet_dry_over(WetDryConfig::DEFAULT_H_DRY, bed);
    let physics = physics
        .with_implicit_friction(ManningFriction2D::new(G, 0.025))
        .build();
    let mut q = setup.fill(|x, y| {
        let level = if (x - film).abs() < 1.0 { -0.03 } else { -0.8 };
        SWEState2D::from_primitives((level - bed(x, y)).max(0.0), 0.0, 0.0)
    });
    let mass0 = setup.mass(&q);
    let sim = Simulation::new(physics, SSPRK3).with_cfl(1.0);
    assert!(sim.run(&mut q, 0.0, t_end).success);
    let drift = (setup.mass(&q) - mass0).abs() / mass0;
    assert!(drift < 1e-12, "mass drift {drift:e}");
    let on_film = |&(k, i): &(ElementIndex, usize)| (setup.node_xy(k, i).0 - film).abs() < 1.0;
    let depths = setup.nodes().filter(on_film);
    depths.fold(0.0, |most, (k, i)| q.get_state(k, i).h.max(most))
}

/// The sea at 0.8 m beside a node with its bed at 0.14 m, dry at the start,
/// 1.7 m of water on the node before it and 16 m on the one before that:
/// 100 m P2 elements with nodes every 50 m, the dry node `shift` nodes from
/// an element face, land beyond it. Returns how far below the sea its level is
/// after `t_end`, and the largest speed.
fn dry_node_below_the_sea(shift: usize, t_end: f64) -> (f64, f64) {
    let setup = Setup::new(Mesh2D::uniform_rectangle(0.0, 1000.0, 0.0, 100.0, 10, 1), 2);
    let node = 500.0 + 50.0 * shift as f64;
    let bed = move |x: f64, _y: f64| match ((x - node) / 50.0).round() as i64 {
        ..-1 => -15.0,
        -1 => -0.9,
        0 => 0.14,
        _ => 4.0,
    };
    let physics = setup.wet_dry_over(WetDryConfig::DEFAULT_H_DRY, bed);
    let physics = physics
        .with_implicit_friction(ManningFriction2D::new(G, 0.025))
        .build();
    let at_node = |x: f64| (x - node).abs() < 1.0;
    let mut q = setup.fill(|x, y| {
        let h = if at_node(x) {
            0.0
        } else {
            (0.8 - bed(x, y)).max(0.0)
        };
        SWEState2D::from_primitives(h, 0.0, 0.0)
    });
    let sim = Simulation::new(physics, SSPRK3).with_cfl(1.0);
    assert!(sim.run(&mut q, 0.0, t_end).success);
    // The least level at the node, below the sea's at the far wall
    let level = |at: &dyn Fn(f64) -> bool| {
        let nodes = setup.nodes();
        let nodes = nodes.map(|(k, i)| (setup.node_xy(k, i), q.get_state(k, i).h));
        nodes
            .filter(|&((x, _), _)| at(x))
            .fold(f64::INFINITY, |least, ((x, y), h)| least.min(h + bed(x, y)))
    };
    let below = level(&|x| x < 1.0) - level(&at_node);
    (below, max_speed(&q, 0.05))
}

/// The depth of the node before it was limited to nothing at the interface
/// between the two: the node stayed dry (Frøya's element 48 had one for
/// hours, 0.7 m below the tide).
#[test]
fn a_dry_node_below_the_sea_floods_over_a_steep_bed() {
    for shift in 0..2 {
        let (below, speed) = dry_node_below_the_sea(shift, 1800.0);
        println!("dry node {shift} from a face: {below:.4} m below the sea, |u| {speed:.3} m/s");
        // (0.66 m where it stays dry; the basin still rocks by centimetres)
        assert!(
            below.abs() < 0.1,
            "node {shift}: {below:.3} m below the sea"
        );
        assert!(speed < 0.1, "node {shift}: |u| = {speed:.3} m/s");
    }
}

/// The film's front reaches the dry shelf and the interface between them must
/// stay open on level ground. It closed once the shelf's next node held the
/// dry threshold's 1 mm: these films stood at 0.25–0.40 m and 1.3–2.3 m/s for
/// an hour, and one on the Frøya coastline at 0.24 m and 0.9 m/s through the
/// ebb. On meshes four and eight times finer 0.02 m are left after 20 minutes.
#[test]
fn a_film_runs_off_a_shelf() {
    for shift in 0..2 {
        let depth = film_on_a_shelf(shift, 1200.0);
        println!("shelf from node {shift} on: {depth:.4} m left after 20 min");
        assert!(
            depth < 0.06,
            "shelf from node {shift} on: {depth:.4} m left"
        );
    }
}

// ---------------------------------------------------------------------------
// Bottom friction
// ---------------------------------------------------------------------------

#[test]
fn implicit_manning_friction_is_stable_where_explicit_flips() {
    // Uniform 1 m/s flow in 1 cm of water on a periodic flat domain: the flux
    // divergence vanishes and only friction acts, d|u|/dt = −a|u|² with
    // a = g n²/h^{4/3} = 2.85 /m. At Δt = 1 s, Δt·a|u| = 2.85 is beyond
    // SSP-RK3's stability interval (2.51).
    let (h, u0, manning_n, dt) = (0.01_f64, 1.0, 0.025, 1.0);
    let a = G * manning_n * manning_n / h.powf(4.0 / 3.0);
    let setup = Setup::new(Mesh2D::uniform_periodic(0.0, 1000.0, 0.0, 1000.0, 2, 2), 2);
    let initial = setup.fill(|_, _| SWEState2D::from_primitives(h, u0, 0.0));
    let velocity = |q: &SWESolution2D| q.hu_data()[0] / q.h_data()[0];

    // Explicit source term: the momentum changes sign in the first step
    let explicit = setup
        .builder()
        .with_source(ManningFriction2D::new(G, manning_n))
        .build();
    let mut q = initial.clone();
    Simulation::new(explicit, SSPRK3)
        .with_dt_max(dt)
        .run(&mut q, 0.0, dt);
    assert!(
        velocity(&q) < 0.0,
        "explicit friction kept u = {}",
        velocity(&q)
    );

    // Point-implicit: positive, monotone, and close to the exact decay
    let implicit = setup
        .builder()
        .with_implicit_friction(ManningFriction2D::new(G, manning_n))
        .build();
    let sim = Simulation::new(implicit, SSPRK3).with_dt_max(dt);
    let mut q = initial.clone();
    let mut previous = u0;
    for step in 1..=10 {
        sim.run(&mut q, 0.0, dt);
        let u = velocity(&q);
        let exact = u0 / (1.0 + a * u0 * step as f64 * dt);
        assert!(u > 0.0 && u < previous, "step {step}: {previous} -> {u}");
        // First order in Δt·Λ ≈ 3 here: 32 % above the exact value after one
        // step, 13 % after ten
        let ratio = u / exact;
        assert!(
            (1.0..1.35).contains(&ratio),
            "step {step}: u = {u}, exact {exact}"
        );
        previous = u;
        // Still uniform, and the depth is untouched
        assert!(q.h_data().iter().all(|&hq| (hq - h).abs() < 1e-15));
        assert!(
            q.hu_data()
                .iter()
                .all(|&m| (m - q.hu_data()[0]).abs() < 1e-15)
        );
    }
}

#[test]
fn implicit_friction_converges_to_exact_decay() {
    // Same setup, t = 2 s: the relaxed friction is first-order accurate
    let (h, u0, manning_n, t_end) = (0.01_f64, 1.0, 0.025, 2.0);
    let a = G * manning_n * manning_n / h.powf(4.0 / 3.0);
    let exact = u0 / (1.0 + a * u0 * t_end);
    let setup = Setup::new(Mesh2D::uniform_periodic(0.0, 1000.0, 0.0, 1000.0, 2, 2), 1);
    let error = |dt: f64| {
        let physics = setup
            .builder()
            .with_implicit_friction(ManningFriction2D::new(G, manning_n))
            .build();
        let mut q = setup.fill(|_, _| SWEState2D::from_primitives(h, u0, 0.0));
        Simulation::new(physics, SSPRK3)
            .with_dt_max(dt)
            .run(&mut q, 0.0, t_end);
        (q.hu_data()[0] / h - exact).abs()
    };
    let (coarse, fine) = (error(0.02), error(0.01));
    let rate = (coarse / fine).log2();
    assert!(
        fine < 2e-3 && rate > 0.9,
        "errors {coarse:.2e}, {fine:.2e}, rate {rate:.2}"
    );
}

/// A spatially varying Manning field that happens to be uniform runs bit for
/// bit like `ManningFriction2D`, point-implicitly and as an explicit source,
/// in a sheared flow over a bed (so fluxes, bed and friction all act).
#[test]
fn spatially_varying_manning_runs_like_uniform_manning() {
    let manning_n = 0.03;
    let setup = Setup::new(Mesh2D::uniform_periodic(0.0, 100.0, 0.0, 100.0, 4, 4), 2);
    let w = 2.0 * PI / 100.0;
    let bed = move |x: f64, y: f64| -2.0 + 0.3 * (w * x).sin() * (w * y).cos();
    let initial =
        setup.fill(|x, y| SWEState2D::from_primitives(2.0 - bed(x, y), 0.4 * (w * y).cos(), 0.1));
    let field = || SpatiallyVaryingManning2D::new(G, &setup.mesh, &setup.ops, |_, _| manning_n);
    let run = |physics| {
        let mut q = initial.clone();
        Simulation::new(physics, SSPRK3)
            .with_dt_max(0.2)
            .run(&mut q, 0.0, 20.0);
        q
    };
    let over_bed = || {
        setup
            .builder()
            .with_bathymetry(Arc::new(Bathymetry2D::from_function(
                &setup.mesh,
                &setup.ops,
                &setup.geom,
                bed,
            )))
            .with_formulation(SWEFormulation2D::EntropyStable)
    };

    let uniform = run(over_bed()
        .with_implicit_friction(ManningFriction2D::new(G, manning_n))
        .build());
    let varying = run(over_bed().with_implicit_friction(field()).build());
    assert_eq!(uniform.data, varying.data, "implicit");
    // Friction did act: Λ ≈ 6e-4 /s over 20 s takes ≈ 1 % off the
    // frictionless momentum. (Σ hu itself is ≈ 0 by symmetry, so compare
    // magnitudes.)
    let frictionless = run(over_bed().build());
    let momentum = |q: &SWESolution2D| {
        q.hu_data()
            .iter()
            .zip(q.hv_data())
            .map(|(qx, qy)| (qx * qx + qy * qy).sqrt())
            .sum::<f64>()
    };
    let ratio = momentum(&uniform) / momentum(&frictionless);
    assert!((0.98..0.995).contains(&ratio), "momentum ratio {ratio}");

    let uniform = run(over_bed()
        .with_source(ManningFriction2D::new(G, manning_n))
        .build());
    let varying = run(over_bed().with_source(field()).build());
    assert_eq!(uniform.data, varying.data, "explicit");
}

#[test]
#[should_panic(expected = "different mesh or order")]
fn spatially_varying_manning_from_another_mesh_is_rejected() {
    let setup = Setup::new(Mesh2D::uniform_periodic(0.0, 100.0, 0.0, 100.0, 4, 4), 2);
    let other = Mesh2D::uniform_periodic(0.0, 100.0, 0.0, 100.0, 2, 2);
    let friction = SpatiallyVaryingManning2D::new(G, &other, &setup.ops, |_, _| 0.03);
    let mut q = setup.fill(|_, _| SWEState2D::from_primitives(1.0, 0.1, 0.0));
    Simulation::new(
        setup.builder().with_implicit_friction(friction).build(),
        SSPRK3,
    )
    .with_dt_max(0.1)
    .run(&mut q, 0.0, 0.1);
}

// ---------------------------------------------------------------------------
// Positivity CFL
// ---------------------------------------------------------------------------

/// The Zhang–Shu positivity bound caps the step where an element may run
/// dry, relaxed by the element's water on its interior nodes
/// (`PositivityBound`), here 0.9 · 9/5 at P2 where every node is wet, and up
/// to the subcells' stability limit on shorelines.
#[test]
fn simulation_caps_cfl_at_positivity_bound() {
    let setup = Setup::new(Mesh2D::uniform_rectangle(0.0, 10.0, 0.0, 10.0, 4, 4), 2);
    // Time of the first step, from the callback (called at t_start, then
    // after every step)
    let first_dt = |physics, q0: &SWESolution2D| {
        let mut times = Vec::new();
        let mut q = q0.clone();
        Simulation::new(physics, SSPRK3)
            .with_cfl(1.0)
            .run_with_callback(&mut q, 0.0, 1e3, |_, t| {
                if times.len() < 2 {
                    times.push(t);
                }
            });
        times[1] - times[0]
    };

    let wet_state = setup.fill(|x, _| SWEState2D::new(1.0 + 0.1 * x, 0.0, 0.0));
    let wet = setup.builder().build();
    let expected_wet = wet.compute_dt(&wet_state, 1.0);
    assert_eq!(first_dt(wet, &wet_state), expected_wet);

    // Wet everywhere: the linear depth has the same mean on the boundary
    // nodes as over the element, so ρ is the weight ratio, 1/(1 − (2/3)²)
    let wet_dry = || setup.builder().with_wet_dry_correction(true).build();
    let bound = wet_dry().compute_dt(&wet_state, positivity_cfl_swe_2d(2));
    let relaxed = first_dt(wet_dry(), &wet_state);
    let rho = relaxed / bound;
    assert!(
        (rho - POSITIVITY_RELAXATION_SAFETY * 9.0 / 5.0).abs() < 1e-12,
        "relaxed by {rho}"
    );
    assert!(relaxed < expected_wet);

    // A shoreline in every element (a dry node on each element's west face):
    // ρ is the weight ratio again (the depth is linear), but the subcells'
    // stability limit caps it, 0.9 · 0.65 against 0.9 · 9/5 · 5/12
    let shore_state = setup.fill(|x, _| SWEState2D::new(0.4 * (x % 2.5), 0.0, 0.0));
    let shore = first_dt(wet_dry(), &shore_state);
    let subcells = LINEAR_CFL_SAFETY * linear_cfl_subcells_swe_2d(2, SspScheme::Rk3).unwrap();
    assert!(subcells < POSITIVITY_RELAXATION_SAFETY * 9.0 / 5.0 * positivity_cfl_swe_2d(2));
    let bound = wet_dry().compute_dt(&shore_state, subcells);
    assert!(shore <= bound, "{shore} > {bound}");
    assert!(shore > 0.9 * bound, "{shore} against {bound}");
}

/// One wet element draining at 3 m/s into dry neighbours, its water piled on
/// its boundary nodes (so ρ = M/M_∂ < W/W_∂), keeps a non-negative mean under
/// a forward-Euler step at the relaxed step without the safety margin (ρ
/// times the plain Zhang–Shu step). Measured: the mean falls by 25 %
/// (N = 2, ρ = 1.11) to 21 % (N = 4, ρ = 1.43) against 22 % and 15 % at the
/// plain bound, so the bound, relaxed or not, is far from sharp here.
#[test]
fn relaxed_positivity_bound_keeps_the_mean_non_negative() {
    for order in 2..=4 {
        let setup = Setup::new(Mesh2D::uniform_rectangle(0.0, 3.0, 0.0, 3.0, 3, 3), order);
        let h_dry = WetDryConfig::DEFAULT_H_DRY;
        let physics = setup
            .builder()
            .with_limiter(StandardLimiter2D::Positivity(h_dry))
            .with_wet_dry(WetDryConfig::new(Depth::new(h_dry), G))
            .build();
        let inside = |x: f64, y: f64| (1.0..=2.0).contains(&x) && (1.0..=2.0).contains(&y);
        let edge = |z: f64| (z - 1.0).abs() < 1e-12 || (z - 2.0).abs() < 1e-12;
        let q0 = setup.fill(|x, y| {
            if !inside(x, y) {
                return SWEState2D::new(0.0, 0.0, 0.0);
            }
            // 2 m on the boundary nodes, 0.2 m inside, 3 m/s outwards
            let h = if edge(x) || edge(y) { 2.0 } else { 0.2 };
            let out =
                |z: f64| 3.0 * (z - 1.5).signum() * f64::from(u8::from((z - 1.5).abs() > 0.4));
            SWEState2D::from_primitives(h, out(x), out(y))
        });
        let centre = ElementIndex::iter(setup.mesh.n_elements)
            .find(|&k| {
                let [x, y] = setup.mesh.reference_to_physical(k, 0.0, 0.0);
                inside(x, y)
            })
            .unwrap();

        // Element steps with ρ = min(M/M_∂, W/W_∂), no margin and no linear
        // cap, against the plain bound
        let pos = positivity_cfl_swe_2d(order);
        let element_dt = |bound: Option<PositivityBound>| {
            let mut dt = vec![0.0; setup.mesh.n_elements];
            element_dt_swe_2d(
                &q0,
                &setup.mesh,
                &setup.ops,
                &setup.geom,
                &ShallowWater2D::new(G),
                order,
                f64::INFINITY,
                bound,
                &mut dt,
            );
            dt[centre.as_usize()]
        };
        let plain = element_dt(Some(PositivityBound {
            cfl: pos,
            max_cfl: pos,
            max_cfl_subcells: pos,
            h_dry,
        }));
        let relaxed = element_dt(Some(PositivityBound {
            cfl: pos,
            max_cfl: f64::INFINITY,
            max_cfl_subcells: f64::INFINITY,
            h_dry,
        })) / POSITIVITY_RELAXATION_SAFETY;
        let rho = relaxed / plain;
        assert!(rho > 1.05, "N = {order}: ρ = {rho}");

        let mut rhs = q0.clone();
        physics.compute_rhs_into(&q0, 0.0, &mut rhs);
        let mean = |dt: f64| {
            let h: Vec<f64> = (0..setup.ops.n_nodes)
                .map(|i| q0.get_state(centre, i).h + dt * rhs.get_state(centre, i).h)
                .collect();
            setup.geom.integrate_element(centre.as_usize(), &h)
        };
        let mean0 = mean(0.0);
        let (at_plain, at_relaxed) = (mean(plain), mean(relaxed));
        println!(
            "N = {order}: ρ = {rho:.3}, mean {mean0:.4} → {at_plain:.4} (plain), {at_relaxed:.4} (relaxed)"
        );
        assert!(at_relaxed >= -1e-12 * mean0, "N = {order}: {at_relaxed}");
        assert!(at_relaxed < at_plain, "the element should drain");
    }
}
