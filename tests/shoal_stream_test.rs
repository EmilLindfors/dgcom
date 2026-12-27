//! A tidal stream over a field of shoals on a mesh that does not resolve
//! them: the judge of the velocity's dissipation at the element faces and on
//! the shore elements (`notes/2d-numerics.md`, "The shear at the element
//! faces").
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
    SWEPhysics2DBuilder, ShoreScheme,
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

/// The largest speed (m/s) in more than 0.5 m of water, and in the films
/// over the dry depth, and how far (m) a film of 5 mm or more has stood above
/// the highest level of those deeper waters, of a coast whose skerries flood
/// and fall dry: a
/// closed basin of 12 × 6 km on 128 P2 elements, 15 m deep on average over a
/// random bed (its power falls as `k^−3.2` to 1 km waves), rocked by a slope
/// that moves the water at its ends by ±1.5 m every 3 h, for 6 h.
/// `subcell_depth` as [`stream`]'s.
fn drying_coast(subcell_depth: Option<f64>) -> (f64, f64, f64) {
    use dgcom::source::SourceContext2D;
    use std::f64::consts::TAU;
    struct Rocking;
    impl SourceTerm2D for Rocking {
        fn evaluate(&self, ctx: &SourceContext2D) -> SWEState2D {
            let slope = G * 1.5 / 6000.0 * (TAU * ctx.time / 10_800.0).sin();
            SWEState2D::new(0.0, ctx.state.h * slope, 0.0)
        }

        fn name(&self) -> &'static str {
            "rocking"
        }
    }

    let mut seed = 1_u64;
    let mut random = || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) as f64 / (1_u64 << 31) as f64
    };
    let mut waves = Vec::new();
    for i in 0..=24 {
        for j in -12..=12 {
            let (i, j) = (f64::from(i), f64::from(j));
            let k = (0.5 * i).hypot(j);
            if (1.0..=12.0).contains(&k) {
                let amplitude = k.powf(-1.6) * (2.0 * random() - 1.0);
                waves.push([TAU * i / LX, TAU * j / LY, amplitude, TAU * random()]);
            }
        }
    }
    let power: f64 = waves.iter().map(|w| 0.5 * w[2] * w[2]).sum();
    let bed = |x: f64, y: f64| {
        let wave = |w: &[f64; 4]| w[2] * (w[0] * x + w[1] * y + w[3]).cos();
        -15.0 + 14.0 / power.sqrt() * waves.iter().map(wave).sum::<f64>()
    };

    let mesh = Arc::new(Mesh2D::uniform_rectangle(0.0, LX, 0.0, LY, 16, 8));
    let ops = Arc::new(DGOperators2D::new(2));
    let geom = Arc::new(GeometricFactors2D::compute(&mesh, &ops));
    let bathymetry = Arc::new(Bathymetry2D::from_function(&mesh, &ops, &geom, bed));
    let h_dry = WetDryConfig::DEFAULT_H_DRY;
    let mut physics = PhysicsBuilder::swe_2d(
        mesh.clone(),
        ops.clone(),
        geom,
        ShallowWater2D::new(G),
        Reflective2D::new(),
    )
    .with_bathymetry(bathymetry.clone())
    .with_formulation(SWEFormulation2D::WetDry)
    .with_limiter(StandardLimiter2D::Positivity(h_dry))
    .with_wet_dry(WetDryConfig::default())
    .with_source(Rocking)
    .with_implicit_friction(ManningFriction2D::new(G, 0.025))
    .build();
    physics.subcell_depth = subcell_depth;

    let mut q = SWESolution2D::new(mesh.n_elements, ops.n_nodes);
    for (h, b) in q.data[0].iter_mut().zip(&bathymetry.data) {
        *h = (-b).max(0.0);
    }
    let shores = q.data[0]
        .chunks_exact(ops.n_nodes)
        .filter(|h| h.contains(&0.0) && h.iter().any(|&h| h > 0.0))
        .count();
    assert!(shores > 30, "test regime: {shores} elements on a shoreline");
    let (mut water, mut film) = (0.0_f64, 0.0_f64);
    let (mut tide, mut highest_film) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    let sim = Simulation::new(physics, SSPRK3).with_cfl(1.0);
    let result = sim.run_with_callback(&mut q, 0.0, 6.0 * 3600.0, |q, _| {
        for ((h, hu), hv) in q.data[0].iter().zip(&q.data[1]).zip(&q.data[2]) {
            if *h > h_dry {
                let speed = hu.hypot(*hv) / h;
                let largest = if *h > 0.5 { &mut water } else { &mut film };
                *largest = largest.max(speed);
            }
        }
        for (h, b) in q.data[0].iter().zip(&bathymetry.data) {
            if *h > 0.5 {
                tide = tide.max(h + b);
            } else if *h > 5.0 * h_dry {
                highest_film = highest_film.max(h + b);
            }
        }
    });
    assert!(result.success, "{result:?}");
    assert_eq!(sim.physics().negative_depth_clips(), 0);
    let above = highest_film - tide;
    println!(
        "subcells under {subcell_depth:?} m: {water:.2} m/s, {film:.2} in the films, \
         which reach {above:.2} m above the tide's {tide:.2}"
    );
    (water, film, above)
}

/// [`stream`] on 750 m elements in the 3D model: uniform water on six
/// levels at the runs' thin depth of 1 m, so subcells under 2 m.
fn stream_3d(scheme: ShoreScheme, top: f64, hours: f64) -> Stream {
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
    .with_shore_scheme(scheme);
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
    println!("3D, {scheme:?}, tops at {top} m: {:.4?}", mean.stream);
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

/// On 750 m elements the 2D model carries 0.94 of the resolved transport
/// over shoals under the surface and 0.91 over islands. HLL at the element
/// faces, which damps the stream's shear at the speed of the surface waves,
/// left 0.87 and 0.62, and subcells on every line of an element with a dry
/// node 0.78 over islands.
///
/// Measured 2026-12-23, transport / speed over the shoals (m/s, tops at −0.7
/// and 1 m): 0.120 / 0.149, 0.112 / 0.136 (0.096 / 0.091 with every line on the
/// subcells; on 375 m elements 0.123 / 0.173 for 0.114 / 0.136); with HLL
/// 0.112 / 0.140, 0.077 / 0.082; resolved 0.128 / 0.187, 0.124 / 0.179.
#[test]
fn a_stream_over_shoals_keeps_its_speed() {
    for ((top, resolved), least) in SEAS.into_iter().zip([0.9, 0.85]) {
        let stream = stream(8, SubcellReconstruction::default(), None, top, HOURS);
        let share = stream.transport / resolved.transport;
        assert!(
            share > least && share < 1.0,
            "tops at {top} m: {share:.3} of the resolved transport"
        );
    }
}

/// Beside its dry nodes a shore element keeps the flux differencing only on
/// lines whose nodes hold 50 times the dry depth
/// (`SHALLOW_LINE_DEPTH_FACTOR`), and a rough coast that floods and dries
/// keeps its speeds: 2.00 m/s at the most, 0.89 in the films (2026-12-24;
/// 1.86 and 0.59 while the subcells tilted a dry node's bed, below).
/// With every line that has no dry node on the flux differencing, films of
/// millimetres beside deep water run away with it: 9.8 m/s, and the 20 m/s of
/// the velocity cap in the films.
///
/// And no film stands above the tide. While the subcells tilted a dry node's
/// bed down to the water beside it, 3 cm stood on a node at +2.83 m, 1.24 m
/// above the highest tide (until 2026-12-24).
#[test]
fn a_drying_coast_keeps_its_films_slow_and_under_the_tide() {
    let (water, film, above) = drying_coast(None);
    assert!(water < 2.5 && film < 2.0, "{water:.2} m/s, films {film:.2}");
    assert!(above < 0.1, "a film {above:.2} m above the tide");
    let (water, film, _) = drying_coast(Some(WetDryConfig::DEFAULT_H_DRY));
    assert!(
        water > 5.0 && film > 5.0,
        "test regime: the films no longer run away ({water:.2} m/s, films {film:.2})"
    );
}

/// The same in the 3D model (uniform water; its shore elements reach to 2 m):
/// 0.95 and 0.91 of the resolved transport with the default,
/// `ShoreScheme::ShallowLines`, as in the 2D model; 0.76 and 0.65 with
/// `State`, the default until 2026-12-27, and 0.85 and 0.78 with
/// `FirstOrder`, whose subcells are on every line of such an element (0.67
/// for 0.78 while a dry node put full HLL on all of its element's).
///
/// Measured 2026-12-27, transport / speed over the shoals (m/s, tops at −0.7
/// and 1 m): 0.122 / 0.150 and 0.113 / 0.134; `State` 0.097 / 0.063 and
/// 0.081 / 0.049; `FirstOrder` 0.109 / 0.104 and 0.097 / 0.092. (HLL at the
/// element faces, until 2026-12-23: 0.074 / 0.060 and 0.056 / 0.045 with
/// `State`.)
#[test]
fn a_3d_stream_over_shoals_keeps_its_speed() {
    for (top, resolved) in SEAS {
        for (scheme, least) in [
            (ShoreScheme::ShallowLines, 0.88),
            (ShoreScheme::State, 0.62),
            (ShoreScheme::FirstOrder, 0.55),
        ] {
            let stream = stream_3d(scheme, top, HOURS);
            let share = stream.transport / resolved.transport;
            assert!(
                share > least && share < 1.0,
                "tops at {top} m, {scheme:?}: {share:.3} of the resolved transport"
            );
        }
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
            stream(rows, SubcellReconstruction::default(), None, top, HOURS);
        }
    }
}
