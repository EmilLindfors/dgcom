//! The models a case hands to a tool of one's own (`CaseFile::with_model_3d`,
//! `rest_model_3d`, `wave_model`): what the diagnostics of `examples/` step is
//! what `dgcom run` steps.
//!
//! 1. The 3D model stepped by a tool ends where the case's run does, bit for
//!    bit.
//! 2. The same case at rest inside walls stays at rest, whatever its open
//!    boundary would have brought in, and with its depth-mean flow on a bed of
//!    its own.
//! 3. The wave model starts from the case's sea, and a case without the
//!    section asked for is refused.

use std::path::Path;

use dgcom::case::{CaseError, CaseFile, CaseModel3D};
use dgcom::io::SnapshotReader;
use dgcom::physics::ConstantMixing;
use dgcom::simulation::Simulation3D;
use dgcom::solver::state::Solution3D;

/// The shipped 3D example with fewer levels, `hours` long, its output in
/// `dir`: a tide through the channel's mouth over a stratified, sloping bed
/// with flats at the head.
fn channel(dir: &Path, hours: f64) -> CaseFile {
    channel_with(dir, hours, &[])
}

/// [`channel`] with `more` overrides.
fn channel_with(dir: &Path, hours: f64, more: &[&str]) -> CaseFile {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/cases/tidal_channel/three_d.toml"
    );
    let mut overrides = vec![
        format!("run.duration_hours={hours}"),
        format!("output.directory={:?}", dir.display().to_string()),
        "three_d.levels=8".to_string(),
        // (at its strongest from the start)
        "boundary.0.tide.ramp_hours=0.1".to_string(),
    ];
    overrides.extend(more.iter().map(|o| o.to_string()));
    CaseFile::read(Path::new(path), &overrides).unwrap()
}

fn largest(values: &[f64]) -> f64 {
    values.iter().fold(0.0, |m, v| m.max(v.abs()))
}

#[test]
fn a_tool_steps_the_model_the_case_runs() {
    let dir = tempfile::tempdir().unwrap();
    let case = channel(dir.path(), 0.5);
    let report = case.run(&mut |_| {}).unwrap();

    let section = case.case.three_d.clone().unwrap();
    let domain = case.build_domain().unwrap();
    let (state, steps): (Solution3D, usize) = case
        .with_model_3d(&domain, section.gls_mixing(), |model| {
            let CaseModel3D {
                physics,
                integrator,
                start: mut state,
                ..
            } = model;
            let result = Simulation3D::new(physics, integrator)
                .with_cfl(section.cfl())
                .with_dt_max(section.dt_max_s)
                .with_landing_interval(1800.0)
                .run(&mut state, 0.0, 1800.0);
            assert!(result.success, "{:?}", result.error);
            Ok((state, result.n_steps))
        })
        .unwrap();
    assert_eq!(steps, report.n_steps);

    // The snapshot holds the run's end in f32
    let mut snapshot = SnapshotReader::open(dir.path().join("tidal_channel_3d.dgsnap")).unwrap();
    let last = snapshot.times().unwrap().len() - 1;
    let frame = snapshot.read_frame(last).unwrap();
    let single = |x: &[f64]| x.iter().map(|&v| v as f32).collect::<Vec<f32>>();
    assert!(largest(&state.eta.data) > 0.05, "the tide came in");
    assert_eq!(frame.eta, single(&state.eta.data));
    assert_eq!(frame.u, single(&state.ubar.data));
    assert_eq!(frame.v, single(&state.vbar.data));
}

/// The pressure gradient's reference is the state itself, so nothing moves
/// but by round-off: the walls keep the tide out, and nothing else of the
/// case's forcing acts.
#[test]
fn a_case_at_rest_inside_walls_stays_at_rest() {
    let dir = tempfile::tempdir().unwrap();
    stays_at_rest(&channel(dir.path(), 1.0), false);
}

/// ... and over two beds: the layers' bed takes a slope bound that the
/// channel's shallower half is beyond, the depth-mean flow's does not.
#[test]
fn a_case_at_rest_over_two_beds_stays_at_rest() {
    let dir = tempfile::tempdir().unwrap();
    let bound = "bathymetry.slopes_3d={ r_max = 0.02, free_depth_m = 5.0, layers_only = true }";
    stays_at_rest(&channel_with(dir.path(), 1.0, &[bound]), true);
}

fn stays_at_rest(case: &CaseFile, two_beds: bool) {
    let section = case.case.three_d.clone().unwrap();
    let domain = case.build_domain().unwrap();
    let apart = domain.flow_bed.as_ref().map(|own| {
        (own.data.iter().zip(&domain.bathymetry.data))
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()))
    });
    assert_eq!(
        apart.is_some_and(|m| m > 0.1),
        two_beds,
        "{apart:?} m apart"
    );
    // (no diffusion of T and S, which would move the state off the reference)
    let model = case
        .rest_model_3d(&domain, ConstantMixing::new(1e-3, 0.0))
        .unwrap();
    assert!(
        model.notes.iter().any(|n| n.contains("walls all round")),
        "{:?}",
        model.notes
    );
    let mut state = model.start.clone();
    let result = Simulation3D::new(model.physics, model.integrator)
        .with_cfl(section.cfl())
        .with_dt_max(section.dt_max_s)
        .run(&mut state, 0.0, 3600.0);
    assert!(result.success, "{:?}", result.error);
    let speed = largest(&state.u).max(largest(&state.v));
    // (η of a dry node is its bed, 2 m up at the head)
    let eta = (state.eta.data.iter().zip(&model.start.eta.data))
        .fold(0.0_f64, |m, (now, start)| m.max((now - start).abs()));
    println!(
        "at rest inside walls, beds {apart:?} m apart, {} steps: |u| ≤ {speed:.1e} m/s, \
         |Δη| ≤ {eta:.1e} m",
        result.n_steps
    );
    assert!(speed < 1e-10 && eta < 1e-10, "|u| {speed}, |Δη| {eta}");
    assert!(
        largest(&model.start.temp) > 8.0,
        "the reference stratification"
    );
}

#[test]
fn the_wave_model_starts_from_the_cases_sea() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("case.toml");
    std::fs::write(
        &path,
        r#"
        [run]
        duration_hours = 1.0
        [mesh]
        order = 1
        [mesh.rectangle]
        x_m = [0.0, 6000.0]
        y_m = [0.0, 6000.0]
        nx = 3
        ny = 3
        west = "open"
        [bathymetry]
        depth_m = 30.0
        [[boundary]]
        tag = "open"
        still = {}
        [waves]
        exchange_minutes = 10.0
        frequencies = 12
        directions = 12
        [waves.sea]
        hs_m = 1.5
        tp_s = 8.0
        from_deg = 270.0
        [output]
        interval_minutes = 10.0
        "#,
    )
    .unwrap();
    let case = CaseFile::read(&path, &[]).unwrap();
    let domain = case.build_domain().unwrap();
    let waves = case.wave_model(&domain).unwrap();
    assert!(waves.boundary.is_none(), "no parent model");
    assert!(waves.cfl > 0.0);
    let sea = waves.model.grid.parameters(&waves.start);
    assert!((sea.hs - 1.5).abs() < 0.05, "H_s {}", sea.hs);

    // Each model is refused where the case has no section for it
    let refused = |e: CaseError, what: &str| {
        let text = e.to_string();
        assert!(text.contains(&format!("the case has no {what}")), "{text}");
    };
    refused(
        case.rest_model_3d(&domain, ConstantMixing::new(1e-3, 0.0))
            .err()
            .unwrap(),
        "[three_d]",
    );
    let calm = channel(dir.path(), 1.0);
    let domain = calm.build_domain().unwrap();
    refused(calm.wave_model(&domain).err().unwrap(), "[waves]");
}
