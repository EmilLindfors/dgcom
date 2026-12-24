//! Cost of a 2D run's step, at several orders of the same resolution.
//!
//! A sea sloping up to a beach at its east end, an M2 tide entering at the
//! west, rotation and bed friction, with wetting and drying: the physics of a
//! case's 2D run (`dgcom run`), on the runs' path (`Simulation`,
//! `SWEPhysics2D`). The kernel alone is `benches/split_form_bench.rs`'s, the
//! 3D step `examples/profile_3d.rs`'s.
//!
//! ```text
//! cargo run --release --no-default-features --features parallel,simd --example profile_2d -- \
//!     km=10 resolution=50 orders=1,2,3,4 steps=100
//! ```
//!
//! `resolution` is the mean node spacing (m; an element of order `N` is `N`
//! times as wide) and `km` the side of the square box: every order has the
//! same resolution, and the lower ones store more nodes for it (an element
//! keeps its own copy of those on its faces: 4 per distinct node at P1, 2.25
//! at P2, 1.8 at P3). `RAYON_NUM_THREADS` sets the threads; with
//! `DG_PROFILE=1` in the environment the kernels' own timers are listed after
//! (`dgcom::profiling`).

use std::error::Error;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Instant;

use dgcom::boundary::{CharacteristicOBC, HarmonicTide, MultiBoundaryCondition2D, Reflective2D};
use dgcom::equations::ShallowWater2D;
use dgcom::mesh::{Bathymetry2D, BoundaryTag, Mesh2D};
use dgcom::operators::{DGOperators2D, GeometricFactors2D};
use dgcom::physics::PhysicsBuilder;
use dgcom::simulation::Simulation;
use dgcom::solver::{
    LINEAR_CFL_SAFETY, SWESolution2D, SWEState2D, StandardLimiter2D, WetDryConfig,
    linear_cfl_swe_2d,
};
use dgcom::source::{CoriolisSource2D, ManningFriction2D};
use dgcom::time::{SSPRK43, SspScheme};
use dgcom::types::ElementIndex;

#[path = "common/arguments.rs"]
mod arguments;

const G: f64 = 9.81;
/// Steps before the clock starts.
const WARM_UP: usize = 5;

fn main() -> Result<(), Box<dyn Error>> {
    let args = arguments::Arguments::from_env();
    let km: f64 = value(&args, "km", 10.0)?;
    let resolution: f64 = value(&args, "resolution", 50.0)?;
    let steps: usize = value(&args, "steps", 100)?;
    let orders = args
        .get("orders")
        .map_or("1,2,3,4", String::as_str)
        .split(',')
        .map(usize::from_str)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("orders: {e}"))?;
    args.refuse_unread()?;

    #[cfg(feature = "parallel")]
    let threads = rayon::current_num_threads();
    #[cfg(not(feature = "parallel"))]
    let threads = 1;
    println!(
        "{km} km box, nodes {resolution} m apart, {steps} SSP-RK(4,3) steps on {threads} \
         thread(s){}",
        if cfg!(feature = "simd") { ", SIMD" } else { "" }
    );
    println!(
        "{:>5} {:>9} {:>9} {:>8} {:>9} {:>14} {:>16}",
        "order", "elements", "nodes", "dt (s)", "ms/step", "ns/node/stage", "model s / wall s"
    );
    for order in orders {
        profile(order, 1000.0 * km, resolution, steps)?;
    }
    if dgcom::profiling::enabled() {
        print!("{}", dgcom::profiling::report());
    }
    Ok(())
}

/// The value of `key`, or its default.
fn value<T: FromStr>(args: &arguments::Arguments, key: &str, default: T) -> Result<T, String>
where
    T::Err: std::fmt::Display,
{
    args.get(key).map_or(Ok(default), |v| {
        v.parse().map_err(|e| format!("{key}={v}: {e}"))
    })
}

/// Time `steps` steps at `order` and print its row.
fn profile(order: usize, side: f64, resolution: f64, steps: usize) -> Result<(), Box<dyn Error>> {
    let n = ((side / (resolution * order as f64)).round() as usize).max(2);
    let mut mesh = Mesh2D::uniform_rectangle_with_bc(0.0, side, 0.0, side, n, n, BoundaryTag::Wall);
    for edge in mesh.edges.iter_mut().filter(|e| e.is_boundary()) {
        let (a, b) = edge.vertices;
        if mesh.vertices[a][0] == 0.0 && mesh.vertices[b][0] == 0.0 {
            edge.boundary_tag = Some(BoundaryTag::Open);
        }
    }
    let ops = DGOperators2D::new(order);
    let geom = GeometricFactors2D::compute(&mesh, &ops);
    // 50 m deep at the mouth, 2 m of land at the head
    let bed = Bathymetry2D::from_function(&mesh, &ops, &geom, |x, _| -50.0 + 52.0 * x / side);

    let mut q = SWESolution2D::new(mesh.n_elements, ops.n_nodes);
    for k in ElementIndex::iter(mesh.n_elements) {
        for i in 0..ops.n_nodes {
            let depth = (-bed.get(k, i)).max(0.0);
            q.set_state(k, i, SWEState2D::new(depth, 0.0, 0.0));
        }
    }
    let (elements, nodes) = (mesh.n_elements, mesh.n_elements * ops.n_nodes);

    let (wall, tide) = (
        Reflective2D::new(),
        CharacteristicOBC::new(HarmonicTide::m2(0.5, 0.0)),
    );
    let bc = MultiBoundaryCondition2D::new(&wall).with_open(&tide);
    let physics = PhysicsBuilder::swe_2d(
        Arc::new(mesh),
        Arc::new(ops),
        Arc::new(geom),
        ShallowWater2D::new(G),
        bc,
    )
    .with_bathymetry(Arc::new(bed))
    .with_limiter(StandardLimiter2D::Positivity(WetDryConfig::DEFAULT_H_DRY))
    .with_wet_dry(WetDryConfig::default())
    .with_source(CoriolisSource2D::f_plane(1.26e-4))
    .with_implicit_friction(ManningFriction2D::new(G, 0.025))
    .build();
    let cfl = linear_cfl_swe_2d(order, SspScheme::Rk43).map_or(1.0, |c| LINEAR_CFL_SAFETY * c);
    let sim = Simulation::new(physics, SSPRK43)
        .with_cfl(cfl)
        .with_max_steps(WARM_UP + steps);
    // Timed from the end of the warm-up, which allocates the stages and
    // faults the state's pages in
    let (mut calls, mut start) = (0, None);
    let result = sim.run_with_callback(&mut q, 0.0, f64::MAX, |_, t| {
        // (the first call is the start's)
        if calls == WARM_UP {
            start = Some((Instant::now(), t));
        }
        calls += 1;
    });
    let (from, t0) = start.ok_or("no steps")?;
    let wall = from.elapsed().as_secs_f64();
    if result.n_steps < WARM_UP + steps {
        return Err(result.error.unwrap_or_default().into());
    }

    let per_step = wall / steps as f64;
    let model = result.final_time - t0;
    println!(
        "{:>5} {elements:>9} {nodes:>9} {:>8.3} {:>9.2} {:>14.1} {:>16.0}",
        format!("P{order}"),
        model / steps as f64,
        1e3 * per_step,
        1e9 * per_step / (4 * nodes) as f64,
        model / wall,
    );
    Ok(())
}
