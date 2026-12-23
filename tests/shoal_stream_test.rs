//! A tidal stream over a field of shoals on a mesh that does not resolve
//! them: the judge of the dissipation on the shore elements that the Frøya
//! skerries asked for (`notes/geometry-mesh.md`, "What the saved
//! fields say"; `notes/2d-numerics.md`, "The velocity's jump").
//!
//! A doubly periodic sea of 12 × 6 km, 40 m deep, with 24 shoals of 350 m
//! that rise to 0.7 m under the surface (or to islands of 1 m), under the
//! uniform surface slope of an M2 tide and Manning's friction. On elements of
//! 750 m at P2 a shoal is half an element wide, as a skerry of the Frøya bed
//! is, and with the 3D model's subcell depth of 2 m a fifth of the elements
//! are on the subcells. The answer is the same model's on elements a quarter
//! of that size, where the shoals are resolved.

use std::sync::Arc;

use dgcom::boundary::Reflective2D;
use dgcom::equations::ShallowWater2D;
use dgcom::mesh::{Bathymetry2D, Mesh2D};
use dgcom::operators::{DGOperators2D, GeometricFactors2D};
use dgcom::physics::{
    BottomDrag3D, ConstantMixing, Forcing, Hydrostatic3D, LinearEOS, PhysicsBuilder,
    SWEPhysics2DBuilder,
};
use dgcom::simulation::{Simulation, Simulation3D};
use dgcom::solver::state::Solution3D;
use dgcom::solver::{
    SWEFormulation2D, SWESolution2D, SWEState2D, StandardLimiter2D, SubcellReconstruction,
    WetDryConfig,
};
use dgcom::source::{CoriolisSource2D, ManningFriction2D, SourceContext2D, SourceTerm2D};
use dgcom::time::{ModeSplitIntegrator, SSPRK3};
use dgcom::types::Depth;
use dgcom::vertical::{SigmaGrid, UniformStretching};

const G: f64 = 9.81;
const M2: f64 = 1.405e-4;
const LX: f64 = 12_000.0;
const LY: f64 = 6_000.0;
const DEEP: f64 = 40.0;
const SHOAL: f64 = 350.0;

/// The acceleration of a tide's surface slope, uniform over the sea.
struct TidalSlope(f64);

impl SourceTerm2D for TidalSlope {
    fn evaluate(&self, ctx: &SourceContext2D) -> SWEState2D {
        let slope = self.0 * (M2 * ctx.time).cos();
        SWEState2D::new(0.0, ctx.state.h * slope, 0.0)
    }

    fn name(&self) -> &'static str {
        "tidal slope"
    }
}

/// The `i`-th number of Halton's sequence in `base`.
fn halton(mut i: usize, base: usize) -> f64 {
    let (mut digit, mut x) = (1.0, 0.0);
    while i > 0 {
        digit /= base as f64;
        x += digit * (i % base) as f64;
        i /= base;
    }
    x
}

/// The bed: 24 Gaussian shoals at Halton's points, periodic, their tops at
/// `top` m.
fn bed(x: f64, y: f64, top: f64) -> f64 {
    let rise = (1..=24)
        .map(|s| {
            let across = |d: f64, l: f64| d.abs().min(l - d.abs());
            let dx = across(x - LX * halton(s, 2), LX);
            let dy = across(y - LY * halton(s, 3), LY);
            (-(dx * dx + dy * dy) / (2.0 * SHOAL * SHOAL)).exp()
        })
        .fold(0.0, f64::max);
    -DEEP + (DEEP + top) * rise
}

#[derive(Debug)]
struct Stream {
    /// The sea's transport over `DEEP`, m/s
    transport: f64,
    /// The mean speed (transport over volume) of the 750 m elements with a P2
    /// node less than 2 m deep, and of the others
    shoals: f64,
    open: f64,
}

/// The sea on `rows` rows of square P2 elements over its 6 km, its shoals'
/// tops at `top` m.
struct Sea {
    mesh: Arc<Mesh2D>,
    ops: Arc<DGOperators2D>,
    geom: Arc<GeometricFactors2D>,
    bathymetry: Arc<Bathymetry2D>,
    /// Whether the 750 m element an element lies in has a shoal
    on_shoal: Vec<bool>,
}

impl Sea {
    fn new(rows: usize, top: f64) -> Self {
        let mesh = Mesh2D::uniform_periodic(0.0, LX, 0.0, LY, 2 * rows, rows);
        let ops = DGOperators2D::new(2);
        let geom = GeometricFactors2D::compute(&mesh, &ops);
        let bathymetry = Bathymetry2D::from_function(&mesh, &ops, &geom, |x, y| bed(x, y, top));
        let side = LY / 8.0;
        let on_shoal: Vec<bool> = (0..mesh.n_elements)
            .map(|k| {
                let coarse = |i: usize| (i * 8 / rows) as f64;
                let (x, y) = (coarse(k % (2 * rows)), coarse(k / (2 * rows)));
                (0..9).any(|a| {
                    let at = |i: f64, node: usize| (i + 0.5 * node as f64) * side;
                    bed(at(x, a % 3), at(y, a / 3), top) > -2.0
                })
            })
            .collect();
        let shoals = on_shoal.iter().filter(|&&s| s).count();
        assert!(shoals > 0 && shoals < mesh.n_elements);
        Self {
            mesh: Arc::new(mesh),
            ops: Arc::new(ops),
            geom: Arc::new(geom),
            bathymetry: Arc::new(bathymetry),
            on_shoal,
        }
    }

    /// The 2D model of the sea under the tide's slope, without friction.
    fn model(&self) -> SWEPhysics2DBuilder<Reflective2D> {
        let h_dry = 0.01;
        PhysicsBuilder::swe_2d(
            self.mesh.clone(),
            self.ops.clone(),
            self.geom.clone(),
            ShallowWater2D::new(G),
            Reflective2D::new(),
        )
        .with_bathymetry(self.bathymetry.clone())
        .with_formulation(SWEFormulation2D::WetDry)
        .with_limiter(StandardLimiter2D::Positivity(h_dry))
        .with_wet_dry(WetDryConfig::new(Depth::new(h_dry), G))
        .with_source(TidalSlope(4e-5))
    }

    /// The stream of a state, from its node's `(h, hu, hv)`.
    fn stream(&self, node: impl Fn(usize) -> [f64; 3]) -> Stream {
        let nn = self.ops.n_nodes;
        let (mut transport, mut speed) = (0.0, [0.0; 2]);
        for (k, &shoal) in self.on_shoal.iter().enumerate() {
            let mut sum = [0.0; 3];
            for i in 0..nn {
                let m = self.geom.node_mass(k, i);
                for (sum, value) in sum.iter_mut().zip(node(k * nn + i)) {
                    *sum += m * value;
                }
            }
            transport += sum[1] / (LX * LY * DEEP);
            speed[shoal as usize] += sum[1].hypot(sum[2]) / sum[0];
        }
        let shoals = self.on_shoal.iter().filter(|&&s| s).count();
        Stream {
            transport,
            shoals: speed[1] / shoals as f64,
            open: speed[0] / (self.on_shoal.len() - shoals) as f64,
        }
    }
}

/// The time mean of a stream over the second half of a run to `end`.
struct Mean {
    end: f64,
    last: f64,
    stream: Stream,
}

impl Mean {
    fn new(end: f64) -> Self {
        let stream = Stream {
            transport: 0.0,
            shoals: 0.0,
            open: 0.0,
        };
        Self {
            end,
            last: 0.0,
            stream,
        }
    }

    fn add(&mut self, t: f64, now: impl FnOnce() -> Stream) {
        let share = (t - self.last) / (0.5 * self.end);
        self.last = t;
        if t > 0.5 * self.end {
            let now = now();
            self.stream.transport += share * now.transport;
            self.stream.shoals += share * now.shoals;
            self.stream.open += share * now.open;
        }
    }
}

/// The stream over `hours` from rest, its time means over their second half:
/// `rows` rows of elements, those with a node shallower than `subcell_depth`
/// on subcells of `reconstruction`.
fn stream(
    rows: usize,
    reconstruction: SubcellReconstruction,
    subcell_depth: Option<f64>,
    top: f64,
    hours: f64,
) -> Stream {
    let sea = Sea::new(rows, top);
    let mut physics = sea
        .model()
        .with_implicit_friction(ManningFriction2D::new(G, 0.025))
        .build();
    physics.subcell_reconstruction = reconstruction;
    physics.subcell_depth = subcell_depth;

    let mut q = SWESolution2D::new(sea.mesh.n_elements, sea.ops.n_nodes);
    for (h, b) in q.data[0].iter_mut().zip(&sea.bathymetry.data) {
        *h = (-b).max(0.0);
    }
    let mut mean = Mean::new(3600.0 * hours);
    let sim = Simulation::new(physics, SSPRK3).with_cfl(1.0);
    let result = sim.run_with_callback(&mut q, 0.0, mean.end, |q, t| {
        mean.add(t, || {
            sea.stream(|n| [q.data[0][n], q.data[1][n], q.data[2][n]])
        });
    });
    assert!(result.success, "{result:?}");
    println!(
        "{rows} rows, {reconstruction:?}, subcells under {subcell_depth:?} m, tops at {top} m: {:.4?}",
        mean.stream
    );
    mean.stream
}

/// [`stream`] on 750 m elements in the 3D model: uniform water on six
/// levels at the runs' thin depth of 1 m, so subcells under 2 m, with the
/// first-order shore flux or the default.
fn stream_3d(first_order_shore_flux: bool, top: f64, hours: f64) -> Stream {
    let sea = Sea::new(8, top);
    let sigma = Arc::new(SigmaGrid::new(6, UniformStretching));
    let mut state = Solution3D::new(sea.mesh.n_elements, sea.ops.n_nodes, 6);
    for (eta, b) in state.eta.data.iter_mut().zip(&sea.bathymetry.data) {
        *eta = b.max(0.0);
    }
    let physics = Hydrostatic3D::new(
        sea.mesh.clone(),
        sea.ops.clone(),
        sea.geom.clone(),
        sigma,
        sea.bathymetry.clone(),
        Arc::new(CoriolisSource2D::f_plane(0.0)),
        LinearEOS::default(),
        ConstantMixing::new(1e-2, 1e-2),
        sea.model().build(),
        Forcing {
            surface_stress: [0.0, 0.0],
            bottom_stress: [0.0, 0.0],
            surface_heat_flux: 0.0,
        },
        G,
        1025.0,
    )
    .with_bottom_drag(BottomDrag3D::quadratic(2.5e-3))
    .with_min_column_depth(1.0)
    .with_first_order_shore_flux(first_order_shore_flux);
    physics.update_density(&mut state);
    let mut mean = Mean::new(3600.0 * hours);
    let mut sim = Simulation3D::new(physics, ModeSplitIntegrator::new())
        .with_cfl(0.5)
        .with_dt_max(60.0)
        .with_callback_interval(300.0);
    let result = sim.run_with_callback(&mut state, 0.0, mean.end, |q, t| {
        mean.add(t, || {
            sea.stream(|n| {
                let h = (q.eta.data[n] - sea.bathymetry.data[n]).max(0.0);
                [h, h * q.ubar.data[n], h * q.vbar.data[n]]
            })
        });
    });
    assert!(result.success, "{result:?}");
    println!(
        "3D, first-order shore flux {first_order_shore_flux}, tops at {top} m: {:.4?}",
        mean.stream
    );
    mean.stream
}

/// Hours the gate runs: the stream is building towards its peak.
const HOURS: f64 = 2.0;

/// The tops of the shoals, and the resolved answer over them
/// ([`print_the_resolved_stream`]).
const SEAS: [(f64, Stream); 2] = [
    (
        -0.7,
        Stream {
            transport: 0.128,
            shoals: 0.187,
            open: 0.175,
        },
    ),
    (
        1.0,
        Stream {
            transport: 0.124,
            shoals: 0.179,
            open: 0.171,
        },
    ),
];

/// On 750 m elements the first-order subcells of the 3D model's shore flux
/// ([`SubcellReconstruction::Bed`], under 2 m) carry the stream as the 2D
/// model does that has the DGSEM volume term wherever there is water: 0.85
/// or more of its transport, 0.7 or more of its speed over the shoals.
///
/// Measured 2026-12-23, transport / speed over the shoals (tops at −0.7 and
/// 1 m), against the resolved 0.128 / 0.187 and 0.124 / 0.179 m/s:
///
/// | | m/s |
/// |---|---|
/// | 2D (DGSEM) | 0.112 / 0.140, 0.077 / 0.082 |
/// | first-order subcells | 0.101 / 0.116, 0.088 / 0.104 |
/// | ... with HLL between them | 0.058 / 0.035, 0.036 / 0.022 |
#[test]
fn a_stream_over_shoals_keeps_its_speed_on_the_first_order_subcells() {
    use SubcellReconstruction::{Bed, State};
    for (top, resolved) in SEAS {
        let open_water = stream(8, State, None, top, HOURS);
        let shore = stream(8, Bed, Some(2.0), top, HOURS);
        assert!(
            shore.transport > 0.85 * open_water.transport && shore.transport < resolved.transport,
            "tops at {top} m: {:.4} m/s on the subcells, {:.4} without, {:.4} resolved",
            shore.transport,
            open_water.transport,
            resolved.transport
        );
        assert!(
            shore.shoals > 0.7 * open_water.shoals && shore.shoals < resolved.shoals,
            "tops at {top} m, over the shoals: {:.4} m/s on the subcells, {:.4} without, \
             {:.4} resolved",
            shore.shoals,
            open_water.shoals,
            resolved.shoals
        );
    }
}

/// The same in the 3D model, whose barotropic pass runs those subcells: with
/// [`Hydrostatic3D::with_first_order_shore_flux`] uniform water keeps 0.75 or
/// more of the 2D model's transport and 0.7 or more of its speed over the
/// shoals, and more of both than with the default subcells, whose slopes are
/// limited.
///
/// Measured 2026-12-23, transport / speed over the shoals (m/s, tops at −0.7
/// and 1 m): 0.097 / 0.111, 0.093 / 0.109; with HLL between the subcells
/// 0.057 / 0.034, 0.039 / 0.023; the default 0.074 / 0.060, 0.056 / 0.045.
#[test]
fn a_3d_stream_over_shoals_keeps_its_speed_with_the_first_order_shore_flux() {
    for (top, _) in SEAS {
        let open_water = stream(8, SubcellReconstruction::State, None, top, HOURS);
        let default = stream_3d(false, top, HOURS);
        let shore = stream_3d(true, top, HOURS);
        assert!(
            shore.transport > (0.75 * open_water.transport).max(default.transport)
                && shore.shoals > (0.7 * open_water.shoals).max(default.shoals),
            "tops at {top} m: {shore:?}, the default {default:?}, in 2D {open_water:?}"
        );
    }
}

/// The subcells with limited slopes, and the resolved answer on 375 and 188 m
/// elements (`--ignored`, in release).
#[test]
#[ignore = "measurement"]
fn print_the_resolved_stream() {
    for (top, _) in SEAS {
        stream(8, SubcellReconstruction::State, Some(2.0), top, HOURS);
        for rows in [16, 32] {
            stream(rows, SubcellReconstruction::State, None, top, HOURS);
        }
    }
}
