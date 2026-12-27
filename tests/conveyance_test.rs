//! What a bed carries, by the solver: the judge of `mesh::conveyance_depth`
//! and of the beds that keep it (`docs/conveyance.md`).
//!
//! A doubly periodic sea over an egg carton of log-depths,
//! `ln h = ln 20 + 1.5 sin(κx) sin(κy)` (4.5–90 m, 600 m from shoal to shoal),
//! at rest until a uniform slope of the surface rises and falls. The bed is
//! its own dual: exchange depth and resistance about 20 m and it is itself,
//! half a period along. So it carries exactly what a flat bed of 20 m would
//! (Keller 1964), though its mean depth is 26.25 m.

use std::sync::Arc;

use dgcom::boundary::Reflective2D;
use dgcom::equations::ShallowWater2D;
use dgcom::mesh::{Bathymetry2D, BedKeeps, ElementSlopeBound, Mesh2D};
use dgcom::operators::{DGOperators2D, GeometricFactors2D};
use dgcom::physics::PhysicsBuilder;
use dgcom::simulation::Simulation;
use dgcom::solver::{SWESolution2D, SWEState2D};
use dgcom::source::{SourceContext2D, SourceTerm2D};
use dgcom::time::SSPRK3;

const G: f64 = 9.81;
/// From shoal to shoal (m)
const PERIOD: f64 = 600.0;
/// The depth the bed carries as (m)
const CONVEYANCE: f64 = 20.0;
const RELIEF: f64 = 1.5;
/// The bed's mean depth (m), `20 ⟨exp(1.5 sin sin)⟩`
const MEAN_DEPTH: f64 = 26.25;

fn bed(x: f64, y: f64) -> f64 {
    let wave = |x: f64| (std::f64::consts::TAU * x / PERIOD).sin();
    -CONVEYANCE * (RELIEF * wave(x) * wave(y)).exp()
}

/// A slope of the surface that rises from nothing and falls back over
/// `DURATION`, weak enough (the water moves 4 cm) for the linear balance.
struct Pulse;

const SLOPE: f64 = 1e-7;
const DURATION: f64 = 600.0;

impl SourceTerm2D for Pulse {
    fn evaluate(&self, ctx: &SourceContext2D) -> SWEState2D {
        let slope = SLOPE * (std::f64::consts::PI * ctx.time / DURATION).sin().powi(2);
        SWEState2D::new(0.0, G * ctx.state.h * slope, 0.0)
    }

    fn name(&self) -> &'static str {
        "a pulse of the surface's slope"
    }
}

/// A square periodic sea of `n × n` P2 elements, `side` m long.
struct Sea {
    mesh: Arc<Mesh2D>,
    ops: Arc<DGOperators2D>,
    geom: Arc<GeometricFactors2D>,
}

impl Sea {
    fn new(side: f64, n: usize) -> Self {
        let mesh = Mesh2D::uniform_periodic(0.0, side, 0.0, side, n, n);
        let ops = DGOperators2D::new(2);
        let geom = GeometricFactors2D::compute(&mesh, &ops);
        Self {
            mesh: Arc::new(mesh),
            ops: Arc::new(ops),
            geom: Arc::new(geom),
        }
    }

    fn mean(&self, field: &[f64]) -> f64 {
        let area: f64 = self.geom.mass.iter().sum();
        field
            .iter()
            .zip(&self.geom.mass)
            .map(|(f, m)| f * m)
            .sum::<f64>()
            / area
    }

    /// The depth `bathymetry` carries as: the mean transport after the pulse
    /// over what the pulse gives each metre of a flat bed.
    fn carries_as(&self, bathymetry: &Bathymetry2D) -> f64 {
        let physics = PhysicsBuilder::swe_2d(
            self.mesh.clone(),
            self.ops.clone(),
            self.geom.clone(),
            ShallowWater2D::new(G),
            Reflective2D::new(),
        )
        .with_bathymetry(Arc::new(bathymetry.clone()))
        .with_source(Pulse)
        .build();
        let mut state = SWESolution2D::new(self.mesh.n_elements, self.ops.n_nodes);
        for (h, b) in state.data[0].iter_mut().zip(&bathymetry.data) {
            *h = -b;
        }
        let result = Simulation::new(physics, SSPRK3).run(&mut state, 0.0, DURATION);
        assert!(result.success, "{result:?}");
        self.mean(&state.data[1]) / (G * SLOPE * 0.5 * DURATION)
    }

    fn mean_depth(&self, bathymetry: &Bathymetry2D) -> f64 {
        -self.mean(&bathymetry.data)
    }
}

fn assert_close(what: &str, value: f64, expected: f64, tolerance: f64) {
    assert!(
        (value / expected - 1.0).abs() < tolerance,
        "{what}: {value:.3} m, not {expected:.3} m"
    );
}

/// On elements that resolve the shoals the solver finds the theorem's depth,
/// which is nowhere near the mean depth. A bound on the elements' slopes that
/// keeps the volume makes the same water carry a fifth more; one that keeps
/// the conveyance makes less water carry the same.
#[test]
fn a_bed_that_is_its_own_dual_carries_as_its_geometric_mean() {
    let sea = Sea::new(PERIOD, 10);
    let (mesh, ops, geom) = (&sea.mesh, &sea.ops, &sea.geom);
    let bound = ElementSlopeBound {
        r_max: 0.15,
        free_depth: 2.0,
    };
    let resolved = Bathymetry2D::project(mesh, ops, geom, bed, |_| 15.0);
    let bounded = |keeps: BedKeeps| {
        let mut bed = resolved.clone();
        let report = bed.smooth_element_slopes(mesh, ops, geom, bound, 1.0, keeps);
        assert!(report.elements_before > mesh.n_elements / 2, "{report:?}");
        assert_eq!(report.elements_after, 0, "{report:?}");
        bed
    };
    let measure = |name: &str, bed: &Bathymetry2D| {
        let (depth, carries) = (sea.mean_depth(bed), sea.carries_as(bed));
        println!("{name}: mean depth {depth:.2} m, carries as {carries:.2} m");
        (depth, carries)
    };

    let (depth, carries) = measure("resolved", &resolved);
    assert_close("the bed's mean depth", depth, MEAN_DEPTH, 1e-3);
    assert_close("it carries as", carries, CONVEYANCE, 5e-3);

    let (depth, carries) = measure("slopes bounded, volume kept", &bounded(BedKeeps::Volume));
    assert_close("the volume kept", depth, MEAN_DEPTH, 1e-3);
    assert!(carries > 1.2 * CONVEYANCE, "carries as {carries} m");

    let conveyance = bounded(BedKeeps::Conveyance);
    let (depth, carries) = measure("slopes bounded, conveyance kept", &conveyance);
    assert!(depth < 0.85 * MEAN_DEPTH, "mean depth {depth} m");
    assert_close("the conveyance kept", carries, CONVEYANCE, 1e-2);
}

/// On elements three shoals wide a bed with its volume kept is the mean depth
/// and carries 31 % too much. With its conveyance kept it carries what the
/// resolved one does.
#[test]
fn an_unresolved_bed_carries_its_volume_or_its_conveyance() {
    let sea = Sea::new(9.0 * PERIOD, 3);
    let (mesh, ops, geom) = (&sea.mesh, &sea.ops, &sea.geom);
    let volume = Bathymetry2D::project(mesh, ops, geom, bed, |_| 25.0);
    let mut conveyance = volume.clone();
    conveyance.restore_conveyance(mesh, ops, geom, bed, |_| 25.0);
    for (kept, bed, expected) in [
        ("volume", &volume, MEAN_DEPTH),
        ("conveyance", &conveyance, CONVEYANCE),
    ] {
        let carries = sea.carries_as(bed);
        println!("{kept} kept: carries as {carries:.2} m");
        assert_close(kept, carries, expected, 5e-3);
    }
}
