//! Integration tests for 2D Shallow Water Equations solver.
//!
//! These tests verify:
//! - Lake-at-rest (well-balanced property)
//! - Mass conservation
//! - Dam break evolution
//! - Coriolis effects

use dgcom::mesh::Bathymetry2D;
use dgcom::time::{SSPRK3, TimeIntegrator};
use dgcom::types::ElementIndex;
use dgcom::{
    DGOperators2D, GeometricFactors2D, Mesh2D, Reflective2D, SWE2DRhsConfig, SWEFluxType2D,
    SWESolution2D, SWEState2D, ShallowWater2D, compute_dt_swe_2d, compute_rhs_swe_2d,
};

fn k(idx: usize) -> ElementIndex {
    ElementIndex::new(idx)
}

const G: f64 = 10.0;

/// Lake at rest over a steep, nodal bed (TODO P1.7): a fjord sill and
/// continental-slope profile from 30 m to 400 m over 10 km, plus bumps, so
/// the bed is far from linear inside the elements. The split forms
/// (`EntropyStable`, `WetDry`) must keep η = 0, u = 0 to round-off at P1–P4
/// with walls, serial and parallel. The collocated `Standard` form with
/// hydrostatic reconstruction is balanced only for beds of degree ≤ p/2 and
/// serves as the negative control. (This test used a flat bottom.)
#[test]
fn test_lake_at_rest() {
    use dgcom::mesh::Bathymetry2D;
    use dgcom::solver::SWEFormulation2D;
    use dgcom::source::BathymetrySource2D;

    let bed = |x: f64, y: f64| {
        let slope = 0.5 * (1.0 + ((x - 5_000.0) / 1_200.0).tanh()); // 0 → 1 across the slope
        -30.0 - 370.0 * slope + 20.0 * (x / 700.0).sin() * (y / 900.0).cos()
    };
    let equation = ShallowWater2D::new(G);
    let bc = Reflective2D::new();
    let bathy_source = BathymetrySource2D::new(G);

    for order in 1..=4 {
        let mesh = Mesh2D::uniform_rectangle(0.0, 10_000.0, 0.0, 4_000.0, 10, 4);
        let ops = DGOperators2D::new(order);
        let geom = GeometricFactors2D::compute(&mesh, &ops);
        let bathymetry = Bathymetry2D::from_function(&mesh, &ops, &geom, bed);
        let (depths, _) = bathymetry
            .data
            .iter()
            .fold((f64::INFINITY, 0.0), |(lo, hi): (f64, f64), &b| {
                (lo.min(-b), hi.max(-b))
            });
        assert!(depths < 40.0, "shallowest {depths}");
        let mut q = SWESolution2D::new(mesh.n_elements, ops.n_nodes);
        for ki in 0..mesh.n_elements {
            for i in 0..ops.n_nodes {
                let h = -bathymetry.get(k(ki), i);
                q.set_state(k(ki), i, SWEState2D::new(h, 0.0, 0.0));
            }
        }
        let rates = |config: &SWE2DRhsConfig<Reflective2D>| {
            let serial = compute_rhs_swe_2d(&q, &mesh, &ops, &geom, config, 0.0);
            #[cfg(feature = "parallel")]
            {
                let parallel =
                    dgcom::compute_rhs_swe_2d_parallel(&q, &mesh, &ops, &geom, config, 0.0);
                assert_eq!(serial.data, parallel.data, "p={order}: serial ≠ parallel");
            }
            let max = |v: &[f64]| v.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            (
                max(serial.h_data()),
                max(serial.hu_data()).max(max(serial.hv_data())),
            )
        };

        for formulation in [SWEFormulation2D::EntropyStable, SWEFormulation2D::WetDry] {
            let config = SWE2DRhsConfig::new(&equation, &bc)
                .with_coriolis(false)
                .with_formulation(formulation)
                .with_bathymetry(&bathymetry);
            let (dh, dm) = rates(&config);
            // d(hu)/dt of 1e-10 m²/s² is 2.5e-13 m/s² of spurious
            // acceleration in 400 m of water
            assert!(
                dh < 1e-12 && dm < 1e-10,
                "p={order}, {formulation:?}: max |dh/dt| = {dh:.2e}, max |d(hu)/dt| = {dm:.2e}"
            );
        }

        // Negative control: the collocated form is not balanced on this bed
        let config = SWE2DRhsConfig::new(&equation, &bc)
            .with_coriolis(false)
            .with_bathymetry(&bathymetry)
            .with_source_terms(&bathy_source)
            .with_well_balanced(true);
        let (_, dm) = rates(&config);
        assert!(dm > 1e-4, "p={order}, Standard: max |d(hu)/dt| = {dm:.2e}");
    }
}

/// Test lake-at-rest with perturbation.
///
/// Verifies that small perturbations evolve correctly.
#[test]
fn test_lake_at_rest_perturbation() {
    let mesh = Mesh2D::uniform_periodic(0.0, 10.0, 0.0, 10.0, 8, 8);
    let ops = DGOperators2D::new(2);
    let geom = GeometricFactors2D::compute(&mesh, &ops);
    let equation = ShallowWater2D::new(G);
    let bc = Reflective2D::new();
    let config = SWE2DRhsConfig::new(&equation, &bc).with_coriolis(false);

    // Initialize: h = 2.0 + perturbation
    let mut q = SWESolution2D::new(mesh.n_elements, ops.n_nodes);
    q.set_from_functions(
        &mesh,
        &ops,
        |x, y| {
            2.0 + 0.1
                * (2.0 * std::f64::consts::PI * x / 10.0).sin()
                * (2.0 * std::f64::consts::PI * y / 10.0).sin()
        },
        |_, _| 0.0,
        |_, _| 0.0,
    );

    let initial_mass = q.integrate_depth(&ops, &geom);

    // Take a few time steps
    let cfl = 0.3;
    let mut time = 0.0;
    for _ in 0..10 {
        let dt = compute_dt_swe_2d(&q, &mesh, &geom, &equation, ops.order, cfl);
        SSPRK3.step(&mut q, dt, time, |q, t| {
            compute_rhs_swe_2d(q, &mesh, &ops, &geom, &config, t)
        });
        time += dt;
    }

    // Check mass conservation
    let final_mass = q.integrate_depth(&ops, &geom);
    let mass_error = ((final_mass - initial_mass) / initial_mass).abs();
    assert!(
        mass_error < 1e-12,
        "Mass should be conserved: error = {:.2e}",
        mass_error
    );

    // Check no negative depths
    assert!(!q.has_negative_depth(), "Depth should remain positive");
}

/// Test mass conservation for smooth initial condition.
///
/// Uses a smooth initial condition to test conservation properties
/// without the complications of discontinuities.
#[test]
fn test_mass_conservation_smooth() {
    let mesh = Mesh2D::uniform_periodic(0.0, 10.0, 0.0, 10.0, 8, 8);
    let ops = DGOperators2D::new(2);
    let geom = GeometricFactors2D::compute(&mesh, &ops);
    let equation = ShallowWater2D::new(G);
    let bc = Reflective2D::new();
    let config = SWE2DRhsConfig::new(&equation, &bc).with_coriolis(false);

    // Smooth Gaussian bump initial condition
    let mut q = SWESolution2D::new(mesh.n_elements, ops.n_nodes);
    q.set_from_functions(
        &mesh,
        &ops,
        |x, y| {
            let cx = 5.0;
            let cy = 5.0;
            let dist_sq = (x - cx).powi(2) + (y - cy).powi(2);
            2.0 + 0.5 * (-dist_sq / 2.0).exp()
        },
        |_, _| 0.0,
        |_, _| 0.0,
    );

    let initial_mass = q.integrate_depth(&ops, &geom);
    let initial_x_momentum = q.integrate_x_momentum(&ops, &geom);
    let initial_y_momentum = q.integrate_y_momentum(&ops, &geom);

    // Run simulation for a short time
    let cfl = 0.2;
    let mut time = 0.0;
    let end_time = 0.5;
    while time < end_time {
        let dt = compute_dt_swe_2d(&q, &mesh, &geom, &equation, ops.order, cfl);
        let dt = dt.min(end_time - time);
        SSPRK3.step(&mut q, dt, time, |q, t| {
            compute_rhs_swe_2d(q, &mesh, &ops, &geom, &config, t)
        });
        time += dt;

        // Early termination if solution has issues
        if q.max_abs() > 100.0 || q.has_negative_depth() {
            panic!(
                "Solution unstable at t = {}: max = {}, min_h = {}",
                time,
                q.max_abs(),
                q.min_depth()
            );
        }
    }

    // Check mass conservation (should be exact for periodic)
    let final_mass = q.integrate_depth(&ops, &geom);
    let mass_error = ((final_mass - initial_mass) / initial_mass).abs();
    assert!(
        mass_error < 1e-11,
        "Mass should be conserved: error = {:.2e}",
        mass_error
    );

    // Check x-momentum conservation (should be conserved for periodic without Coriolis)
    let final_x_momentum = q.integrate_x_momentum(&ops, &geom);
    let x_mom_error = (final_x_momentum - initial_x_momentum).abs();
    assert!(
        x_mom_error < 1e-10,
        "X-momentum should be conserved: error = {:.2e}",
        x_mom_error
    );

    // Check y-momentum conservation
    let final_y_momentum = q.integrate_y_momentum(&ops, &geom);
    let y_mom_error = (final_y_momentum - initial_y_momentum).abs();
    assert!(
        y_mom_error < 1e-10,
        "Y-momentum should be conserved: error = {:.2e}",
        y_mom_error
    );
}

/// Test circular dam break.
///
/// A circular dam break tests radial symmetry and 2D behavior.
#[test]
fn test_circular_dam_break() {
    let mesh = Mesh2D::uniform_periodic(0.0, 10.0, 0.0, 10.0, 8, 8);
    let ops = DGOperators2D::new(2);
    let geom = GeometricFactors2D::compute(&mesh, &ops);
    let equation = ShallowWater2D::new(G);
    let bc = Reflective2D::new();
    let config = SWE2DRhsConfig::new(&equation, &bc).with_coriolis(false);

    // Circular dam: higher water in center
    let cx = 5.0;
    let cy = 5.0;
    let r = 2.0;
    let mut q = SWESolution2D::new(mesh.n_elements, ops.n_nodes);
    q.set_from_functions(
        &mesh,
        &ops,
        |x, y| {
            let dist = ((x - cx).powi(2) + (y - cy).powi(2)).sqrt();
            if dist < r { 3.0 } else { 1.0 }
        },
        |_, _| 0.0,
        |_, _| 0.0,
    );

    let initial_mass = q.integrate_depth(&ops, &geom);

    // Run simulation
    let cfl = 0.2;
    let mut time = 0.0;
    let end_time = 0.3;
    while time < end_time {
        let dt = compute_dt_swe_2d(&q, &mesh, &geom, &equation, ops.order, cfl);
        let dt = dt.min(end_time - time);
        SSPRK3.step(&mut q, dt, time, |q, t| {
            compute_rhs_swe_2d(q, &mesh, &ops, &geom, &config, t)
        });
        time += dt;

        // Early termination if solution blows up
        if q.max_abs() > 100.0 {
            panic!("Solution blew up at t = {}", time);
        }
    }

    // Check mass conservation
    let final_mass = q.integrate_depth(&ops, &geom);
    let mass_error = ((final_mass - initial_mass) / initial_mass).abs();
    assert!(
        mass_error < 1e-11,
        "Mass should be conserved: error = {:.2e}",
        mass_error
    );

    // Check no negative depths
    assert!(
        !q.has_negative_depth(),
        "Depth should remain positive, min = {}",
        q.min_depth()
    );
}

/// Test Coriolis effect on uniform flow.
///
/// Verifies that Coriolis source term is computed correctly
/// by checking that it deflects flow as expected.
#[test]
fn test_coriolis_effect() {
    // Small domain for simplicity
    let mesh = Mesh2D::uniform_periodic(0.0, 10.0, 0.0, 10.0, 4, 4);
    let ops = DGOperators2D::new(2);
    let geom = GeometricFactors2D::compute(&mesh, &ops);

    // Norwegian coast Coriolis
    let f = 1.2e-4;
    let equation = ShallowWater2D::with_coriolis(G, f);
    let bc = Reflective2D::new();

    // Uniform flow in x-direction: should be deflected to the right (positive y)
    let h = 10.0;
    let u = 1.0;
    let v = 0.0;

    let mut q = SWESolution2D::new(mesh.n_elements, ops.n_nodes);
    q.set_from_functions(&mesh, &ops, |_, _| h, |_, _| u, |_, _| v);

    // Compute RHS with Coriolis
    let config_with = SWE2DRhsConfig::new(&equation, &bc).with_coriolis(true);
    let rhs_with = compute_rhs_swe_2d(&q, &mesh, &ops, &geom, &config_with, 0.0);

    // Compute RHS without Coriolis
    let config_without = SWE2DRhsConfig::new(&equation, &bc).with_coriolis(false);
    let rhs_without = compute_rhs_swe_2d(&q, &mesh, &ops, &geom, &config_without, 0.0);

    // The difference should be the Coriolis source term
    // d(hu)/dt += f * hv = f * h * v = 0 (since v = 0)
    // d(hv)/dt -= f * hu = -f * h * u = -1.2e-4 * 10 * 1 = -1.2e-3
    let expected_hv_source = -f * h * u;

    // Check that the hv difference is approximately the expected source
    let diff_hv = rhs_with.get_var(k(0), 0, 2) - rhs_without.get_var(k(0), 0, 2);
    assert!(
        (diff_hv - expected_hv_source).abs() < 1e-8,
        "Coriolis hv source: got {:.2e}, expected {:.2e}",
        diff_hv,
        expected_hv_source
    );

    // Run a few time steps and verify momentum changes direction
    let mut q_with = q.clone();
    let cfl = 0.3;
    let mut time = 0.0;
    let end_time = 100.0; // Need long enough for Coriolis to have visible effect
    while time < end_time {
        let dt = compute_dt_swe_2d(&q_with, &mesh, &geom, &equation, ops.order, cfl);
        let dt = dt.min(end_time - time);
        SSPRK3.step(&mut q_with, dt, time, |q, t| {
            compute_rhs_swe_2d(q, &mesh, &ops, &geom, &config_with, t)
        });
        time += dt;
    }

    // After evolving, should have developed v-momentum (rightward deflection)
    let final_y_momentum = q_with.integrate_y_momentum(&ops, &geom);
    // Coriolis should have deflected momentum to negative v (in Northern Hemisphere)
    assert!(
        final_y_momentum < -1e-6,
        "Coriolis should deflect x-momentum to negative v: got y-momentum = {:.2e}",
        final_y_momentum
    );
}

/// Test different flux types give similar results for smooth solutions.
#[test]
fn test_flux_type_comparison() {
    let mesh = Mesh2D::uniform_periodic(0.0, 10.0, 0.0, 10.0, 4, 4);
    let ops = DGOperators2D::new(2);
    let geom = GeometricFactors2D::compute(&mesh, &ops);
    let equation = ShallowWater2D::new(G);
    let bc = Reflective2D::new();

    // Smooth initial condition
    let create_ic = || {
        let mut q = SWESolution2D::new(mesh.n_elements, ops.n_nodes);
        q.set_from_functions(
            &mesh,
            &ops,
            |x, y| {
                2.0 + 0.2
                    * (2.0 * std::f64::consts::PI * x / 10.0).sin()
                    * (2.0 * std::f64::consts::PI * y / 10.0).sin()
            },
            |_, _| 0.0,
            |_, _| 0.0,
        );
        q
    };

    let flux_types = [
        SWEFluxType2D::Roe,
        SWEFluxType2D::HLL,
        SWEFluxType2D::Rusanov,
    ];

    // Run a few steps with each flux type
    let end_time = 0.1;
    let cfl = 0.2;
    let mut final_masses = Vec::new();
    let mut final_max_h = Vec::new();

    for flux_type in &flux_types {
        let mut q = create_ic();
        let config = SWE2DRhsConfig::new(&equation, &bc)
            .with_flux_type(*flux_type)
            .with_coriolis(false);

        let mut time = 0.0;
        while time < end_time {
            let dt = compute_dt_swe_2d(&q, &mesh, &geom, &equation, ops.order, cfl);
            let dt = dt.min(end_time - time);
            SSPRK3.step(&mut q, dt, time, |q, t| {
                compute_rhs_swe_2d(q, &mesh, &ops, &geom, &config, t)
            });
            time += dt;
        }

        final_masses.push(q.integrate_depth(&ops, &geom));
        final_max_h.push(q.max_depth());
    }

    // All flux types should conserve mass
    let initial_mass = create_ic().integrate_depth(&ops, &geom);
    for (i, &mass) in final_masses.iter().enumerate() {
        let error = ((mass - initial_mass) / initial_mass).abs();
        assert!(
            error < 1e-12,
            "{:?} flux: mass error = {:.2e}",
            flux_types[i],
            error
        );
    }

    // Results should be similar for smooth solution
    let max_diff = final_max_h.iter().fold(0.0_f64, |acc, &h| {
        final_max_h
            .iter()
            .fold(acc, |inner, &h2| inner.max((h - h2).abs()))
    });
    assert!(
        max_diff < 0.1,
        "Different flux types should give similar results for smooth solutions: diff = {}",
        max_diff
    );
}

/// Test reflective boundary conditions.
#[test]
fn test_reflective_boundary() {
    let mesh = Mesh2D::uniform_rectangle(0.0, 10.0, 0.0, 10.0, 4, 4);
    let ops = DGOperators2D::new(2);
    let geom = GeometricFactors2D::compute(&mesh, &ops);
    let equation = ShallowWater2D::new(G);
    let bc = Reflective2D::new();
    let config = SWE2DRhsConfig::new(&equation, &bc).with_coriolis(false);

    // Wave hitting wall
    let mut q = SWESolution2D::new(mesh.n_elements, ops.n_nodes);
    q.set_from_functions(
        &mesh,
        &ops,
        |x, _y| {
            // Gaussian bump near left boundary
            let x0 = 2.0;
            2.0 + 0.5 * (-(x - x0).powi(2) / 1.0).exp()
        },
        |x, _y| {
            // Moving right
            let x0 = 2.0;
            0.5 * (-(x - x0).powi(2) / 1.0).exp()
        },
        |_, _| 0.0,
    );

    let initial_mass = q.integrate_depth(&ops, &geom);

    // Run simulation
    let cfl = 0.2;
    let mut time = 0.0;
    let end_time = 2.0;
    while time < end_time {
        let dt = compute_dt_swe_2d(&q, &mesh, &geom, &equation, ops.order, cfl);
        let dt = dt.min(end_time - time);
        SSPRK3.step(&mut q, dt, time, |q, t| {
            compute_rhs_swe_2d(q, &mesh, &ops, &geom, &config, t)
        });
        time += dt;

        // Check stability
        if q.max_abs() > 100.0 || q.has_negative_depth() {
            panic!(
                "Solution unstable at t = {}: max = {}, min_h = {}",
                time,
                q.max_abs(),
                q.min_depth()
            );
        }
    }

    // Mass should be approximately conserved (some error due to wall reflection)
    let final_mass = q.integrate_depth(&ops, &geom);
    let mass_error = ((final_mass - initial_mass) / initial_mass).abs();
    assert!(
        mass_error < 1e-6,
        "Mass should be approximately conserved: error = {:.2e}",
        mass_error
    );
}

/// Multi-day tidal run on the production path (TODO P1.7): three days of
/// M2 through an open boundary into a 40 × 20 km basin that shoals from
/// 200 m at the mouth to 20 m at the head, with Coriolis, point-implicit
/// Manning friction and the split-form operator (`Simulation` + `SSPRK3` +
/// `SWEPhysics2D`).
///
/// After a 3 h ramp and a day of spin-up the response must be periodic:
/// the basin volume and the surface at the head repeat from one tidal cycle
/// to the next (no secular drift of mass, mean level or amplitude), and the
/// head amplitude is the forcing's (the basin is 3 % of a tidal wavelength
/// long, so the tide is nearly uniform across it). Measured: cycle to cycle
/// the volume changes by 5e-7 m of basin-mean surface and the head surface
/// by 1.4e-6 m; the head amplitude is 0.498 m for 0.5 m forced.
#[test]
fn test_multi_day_tidal_run() {
    use std::sync::Arc;

    use dgcom::boundary::{
        CharacteristicOBC, HarmonicTide, MultiBoundaryCondition2D, TidalConstituent,
    };
    use dgcom::mesh::BoundaryTag;
    use dgcom::physics::PhysicsBuilder;
    use dgcom::simulation::Simulation;
    use dgcom::solver::SWEFormulation2D;
    use dgcom::source::{CoriolisSource2D, ManningFriction2D};

    let (lx, ly, amplitude) = (40_000.0, 20_000.0, 0.5);
    let period = TidalConstituent::m2(amplitude, 0.0).period;
    let bed = move |x: f64, y: f64| {
        -(20.0 + 180.0 * (1.0 - x / lx)) - 10.0 * (std::f64::consts::PI * y / ly).sin()
    };
    let mesh = Arc::new(Mesh2D::uniform_rectangle_with_sides(
        0.0,
        lx,
        0.0,
        ly,
        8,
        4,
        [
            BoundaryTag::Wall,
            BoundaryTag::Wall,
            BoundaryTag::Wall,
            BoundaryTag::Open,
        ],
    ));
    let ops = Arc::new(DGOperators2D::new(2));
    let geom = Arc::new(GeometricFactors2D::compute(&mesh, &ops));
    let bathymetry = Arc::new(Bathymetry2D::from_function(&mesh, &ops, &geom, bed));

    let wall = Reflective2D::new();
    let sea = CharacteristicOBC::new(HarmonicTide::m2(amplitude, 0.0).with_ramp_up(3.0 * 3600.0));
    let physics = PhysicsBuilder::swe_2d(
        mesh.clone(),
        ops.clone(),
        geom.clone(),
        ShallowWater2D::new(G),
        MultiBoundaryCondition2D::new(&wall).with_open(&sea),
    )
    .with_bathymetry(bathymetry.clone())
    .with_formulation(SWEFormulation2D::EntropyStable)
    .with_implicit_friction(ManningFriction2D::new(G, 0.025))
    .with_source(CoriolisSource2D::f_plane(1.2e-4))
    .build();

    let mut q = SWESolution2D::new(mesh.n_elements, ops.n_nodes);
    for ki in 0..mesh.n_elements {
        for i in 0..ops.n_nodes {
            q.set_state(
                k(ki),
                i,
                SWEState2D::new(-bathymetry.get(k(ki), i), 0.0, 0.0),
            );
        }
    }

    // Every hour of the tidal cycle (24 samples per period): the basin's
    // volume and the mean surface of the head column of elements
    let samples_per_period = 24;
    let head: Vec<usize> = (0..mesh.n_elements)
        .filter(|&ki| {
            mesh.element_vertices(k(ki))
                .iter()
                .all(|v| v[0] >= lx - 5_000.0 - 1e-6)
        })
        .collect();
    let mut volume = Vec::new();
    let mut head_eta = Vec::new();
    let mut max_speed: f64 = 0.0;
    let end = 3.0 * 86_400.0;
    Simulation::new(physics, SSPRK3)
        .with_callback_interval(period / samples_per_period as f64)
        .run_with_callback(&mut q, 0.0, end, |q, _| {
            let (mut v, mut eta, mut area) = (0.0, 0.0, 0.0);
            for ki in 0..mesh.n_elements {
                for i in 0..ops.n_nodes {
                    let weight = ops.weights[i] * geom.det_j[ki * ops.n_nodes + i];
                    let state = q.get_state(k(ki), i);
                    v += weight * state.h;
                    max_speed = max_speed.max(state.hu.hypot(state.hv) / state.h);
                    if head.contains(&ki) {
                        eta += weight * (state.h + bathymetry.get(k(ki), i));
                        area += weight;
                    }
                }
            }
            volume.push(v);
            head_eta.push(eta / area);
        });
    assert!(q.h_data().iter().all(|h| h.is_finite() && *h > 0.0));
    assert!(max_speed < 0.5, "max speed {max_speed:.3} m/s");

    // Compare the last full cycle with the one before (volume in metres of
    // basin-mean surface)
    let n = samples_per_period;
    let last = volume.len() - n..volume.len();
    let before = volume.len() - 2 * n..volume.len() - n;
    let area = lx * ly;
    let volume_change = last
        .clone()
        .zip(before.clone())
        .map(|(a, b)| ((volume[a] - volume[b]) / area).abs())
        .fold(0.0_f64, f64::max);
    let head_change = last
        .clone()
        .zip(before)
        .map(|(a, b)| (head_eta[a] - head_eta[b]).abs())
        .fold(0.0_f64, f64::max);
    let range = |r: std::ops::Range<usize>| {
        let (lo, hi) = r.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), i| {
            (lo.min(head_eta[i]), hi.max(head_eta[i]))
        });
        (0.5 * (hi - lo), 0.5 * (hi + lo))
    };
    let (head_amplitude, head_mean) = range(last);
    assert!(
        volume_change < 1e-5 && head_change < 2e-5,
        "not periodic: volume changed by {volume_change:.2e} m, head η by {head_change:.2e} m"
    );
    assert!(
        (0.98..1.02).contains(&(head_amplitude / amplitude)),
        "head amplitude {head_amplitude:.4} m against {amplitude} m forced"
    );
    assert!(head_mean.abs() < 1e-3, "head mean level {head_mean:.3e} m");
}

/// A hundred wave-crossing times (316 s, thousands of steps) on a periodic
/// domain, on the runs' path (`Simulation` + `SWEPhysics2D` with wetting and
/// drying): mass and both components of the momentum are kept to round-off,
/// the depth stays positive and no wave outgrows the start's energy. For a
/// run over days of model time see `test_multi_day_tidal_run`.
#[test]
fn a_long_run_conserves_mass_and_momentum() {
    use std::f64::consts::TAU;
    use std::sync::Arc;

    use dgcom::physics::PhysicsBuilder;
    use dgcom::simulation::Simulation;
    use dgcom::solver::{StandardLimiter2D, WetDryConfig};

    let l = 10.0;
    for order in [1, 2] {
        let mesh = Arc::new(Mesh2D::uniform_periodic(0.0, l, 0.0, l, 4, 4));
        let ops = Arc::new(DGOperators2D::new(order));
        let geom = Arc::new(GeometricFactors2D::compute(&mesh, &ops));
        let bed = Arc::new(Bathymetry2D::flat(mesh.n_elements, ops.n_nodes));
        let physics = PhysicsBuilder::swe_2d(
            mesh.clone(),
            ops.clone(),
            geom.clone(),
            ShallowWater2D::new(G),
            Reflective2D::new(), // Never called on a periodic mesh
        )
        .with_bathymetry(bed)
        .with_limiter(StandardLimiter2D::Positivity(WetDryConfig::DEFAULT_H_DRY))
        .with_wet_dry(WetDryConfig::default())
        .build();

        // Waves in both directions on a current across the grid's
        let mut q = SWESolution2D::new(mesh.n_elements, ops.n_nodes);
        q.set_from_functions(
            &mesh,
            &ops,
            |x, y| 1.0 + 0.05 * (TAU * x / l).sin() * (TAU * y / l).cos(),
            |x, _| 0.1 + 0.02 * (TAU * x / l).cos(),
            |_, y| -0.05 + 0.02 * (TAU * y / l).sin(),
        );
        let totals = |q: &SWESolution2D| {
            [
                q.integrate_depth(&ops, &geom),
                q.integrate_x_momentum(&ops, &geom),
                q.integrate_y_momentum(&ops, &geom),
            ]
        };
        let start = totals(&q);
        let crossing = l / G.sqrt();
        let result = Simulation::new(physics, SSPRK3)
            .with_cfl(0.3)
            .with_callback_interval(crossing)
            .run_with_callback(&mut q, 0.0, 100.0 * crossing, |q, t| {
                for (now, start) in totals(q).iter().zip(start) {
                    let drift = ((now - start) / start).abs();
                    assert!(drift < 1e-11, "P{order}, t = {t:.0} s: {start} to {now}");
                }
                assert!(!q.has_negative_depth(), "P{order}, t = {t:.0} s");
                let highest = q.max_depth();
                assert!(highest < 1.1, "P{order}, t = {t:.0} s: {highest} m deep");
            });
        assert!(result.success, "P{order}: {:?}", result.error);
        assert!(result.n_steps > 1000, "P{order}: {} steps", result.n_steps);
    }
}
