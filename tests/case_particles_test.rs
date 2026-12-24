//! Gates for a case's particles (`[particles]`, `dgcom track`, TODO F.2).
//!
//! 1. In a snapshot file of a uniform current every particle crosses the zone
//!    downstream, for its width over the speed, and leaves by the open
//!    boundary; none reaches the zone upstream.
//! 2. In a 3D file of a sheared current particles at a depth move with the
//!    current of that depth, those of the depth mean with the mean.
//! 3. A case run tracks its particles at its end, and tracking its files
//!    again gives the same bytes; another diffusivity needs no new run.
//! 4. What could not be tracked after the run is refused before it, and the
//!    shipped example's particles are not.

use std::path::Path;

use dgcom::case::{Case, CaseFile, TrackReport};
use dgcom::io::{ParticleFileReader, SOLUTION_3D_FIELDS, SnapshotLayout, SnapshotWriter};
use dgcom::mesh::{BoundaryTag, Mesh2D};
use dgcom::operators::DGOperators2D;
use dgcom::particles::ParticleStatus;
use dgcom::vertical::{SigmaGrid, UniformStretching};

const EXAMPLE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/cases/tidal_channel/case.toml");
const DEPTH: f64 = 20.0;

/// A case `flow` in `dir`, with `particles` and its zones below the header.
fn case(dir: &Path, three_d: &str, particles: &str) -> CaseFile {
    let text = format!(
        "[run]\nname = \"flow\"\nduration_hours = 3.0\n\
         [mesh.rectangle]\nx_m = [0.0, 2000.0]\ny_m = [0.0, 500.0]\nnx = 20\nny = 5\n\
         [bathymetry]\ndepth_m = {DEPTH}\n{three_d}\n\
         [output]\ndirectory = \"out\"\n[particles]\n{particles}"
    );
    let case = Case::parse(&text, false, &[]).unwrap();
    case.validate().unwrap();
    CaseFile {
        case,
        base_dir: dir.to_path_buf(),
    }
}

/// Write the case's snapshot file as a run would have: a frame every 10 min
/// for 3 h of a steady current along x on still water, its depth mean `mean`
/// and, with levels, `at(σ)` on each.
fn write_flow(dir: &Path, mean: f64, layers: Option<(&SigmaGrid, &dyn Fn(f64) -> f64)>) {
    // Open in the east; walls elsewhere
    let wall = BoundaryTag::Wall;
    let sides = [wall, BoundaryTag::Open, wall, wall];
    let mesh = Mesh2D::uniform_rectangle_with_sides(0.0, 2000.0, 0.0, 500.0, 20, 5, sides);
    let ops = DGOperators2D::new(2);
    let n = mesh.n_elements * ops.n_nodes;
    std::fs::create_dir_all(dir.join("out")).unwrap();
    let mut writer = SnapshotWriter::create_with(
        dir.join("out/flow.dgsnap"),
        &mesh,
        &ops,
        &vec![-DEPTH; n],
        None,
        &[],
        1e-3,
        SnapshotLayout {
            surface: &[],
            levels: layers.map(|(sigma, _)| (sigma, &SOLUTION_3D_FIELDS[..])),
        },
    )
    .unwrap();
    let (zero, u) = (vec![0.0f32; n], vec![mean as f32; n]);
    let layered: Vec<Vec<f32>> = layers.map_or(Vec::new(), |(sigma, at)| {
        let column: Vec<f32> = sigma.sigma_rho().iter().map(|&s| at(s) as f32).collect();
        let still = vec![0.0; n * column.len()];
        vec![column.repeat(n), still.clone(), still.clone(), still]
    });
    let layered: Vec<&[f32]> = layered.iter().map(Vec::as_slice).collect();
    for frame in 0..=18 {
        let t = 600.0 * frame as f64;
        writer
            .write_fields(t, &zero, &u, &zero, &[], &layered)
            .unwrap();
    }
}

const ZONES: &str = r#"
    [[particles.zone]]
    name = "site"
    x_m = 200.0
    y_m = 250.0
    radius_m = 30.0

    [[particles.zone]]
    name = "downstream"
    polygon_m = [[550.0, 200.0], [650.0, 200.0], [650.0, 300.0], [550.0, 300.0]]
    release = false

    [[particles.zone]]
    name = "upstream"
    x_m = 80.0
    y_m = 250.0
    radius_m = 50.0
    release = false
"#;

#[test]
fn particles_cross_the_zone_downstream_of_their_site() {
    let dir = tempfile::tempdir().unwrap();
    let speed = 0.25;
    write_flow(dir.path(), speed, None);
    // The first release between two frames, the second on one
    let file = case(
        dir.path(),
        "",
        &format!(
            "diffusivity_m2_s = 0.0\nper_zone = 40\nseeds = 2\nreleases = 2\n\
             start_hours = 0.1\nrelease_every_hours = 0.4\n{ZONES}"
        ),
    );
    let report = file.track().unwrap();
    let released = [360.0, 1800.0];
    assert!(
        std::iter::zip(&report.released_s, released).all(|(a, b)| (a - b).abs() < 1e-9),
        "{:?}",
        report.released_s
    );
    assert_eq!(report.particles.len(), 40 * 2 * 2);
    assert_eq!(report.fates(), [0.0, 0.0, 1.0]);
    let exited = ParticleStatus::Exited(Some(BoundaryTag::Open));
    assert!(report.particles.iter().all(|p| p.status() == exited));
    // 100 m of the polygon at 0.25 m/s, to one 10 s step
    for (i, _) in report.particles.iter().enumerate() {
        let contacts = report.contacts.particle_contacts(i);
        assert_eq!(contacts.len(), 1, "only downstream: {contacts:?}");
        assert_eq!(contacts[0].zone, 1);
        assert!((contacts[0].exposure - 100.0 / speed).abs() <= 10.0 + 1e-6);
        let first = contacts[0].first * speed;
        assert!((320.0 - 2.5..=380.0 + 2.5).contains(&first), "{first} m");
    }

    // One zone releases, so no other does
    assert_eq!(report.reached_another(0), (0.0, 0.0));

    // The connectivity: per seed, release and receiver
    let path = dir.path().join("out/connectivity.csv");
    let csv = std::fs::read_to_string(&path).unwrap();
    let rows: Vec<Vec<&str>> = csv.lines().map(|l| l.split(',').collect()).collect();
    assert_eq!(rows.len(), 1 + 2 * 2 * 3);
    assert_eq!(
        rows[0][3..8],
        ["source", "receiver", "released", "reached", "share"]
    );
    for row in &rows[1..] {
        let reached = if row[4] == "downstream" {
            ["40", "1"]
        } else {
            ["0", "0"]
        };
        assert_eq!([row[3], row[5]], ["site", "40"]);
        assert_eq!(row[6..8], reached, "{row:?}");
    }

    // The viewer's file: the first seed's particles at every frame after the
    // first release, moved with the current
    let mut frames = ParticleFileReader::open(dir.path().join("out/flow.dgpart")).unwrap();
    assert_eq!(frames.kinds, ["site", "downstream", "upstream"]);
    assert_eq!(frames.n_frames(), 18);
    let (a, b) = (frames.read_frame(0).unwrap(), frames.read_frame(3).unwrap());
    assert_eq!((a.t, a.len(), b.t, b.len()), (600.0, 40, 2400.0, 80));
    for i in 0..40 {
        assert!((b.xy[i][0] - a.xy[i][0] - 450.0).abs() < 1e-2);
        assert!((b.xy[i][1] - a.xy[i][1]).abs() < 1e-2);
        assert_eq!((b.born[i], b.born[40 + i], b.z[i]), (360.0, 1800.0, 0.0));
    }

    // Again: the same bytes
    let first = [csv.into_bytes(), read(dir.path(), "out/flow.dgpart")];
    file.track().unwrap();
    let again = ["out/connectivity.csv", "out/flow.dgpart"].map(|f| read(dir.path(), f));
    assert!(first == again);
}

fn read(dir: &Path, file: &str) -> Vec<u8> {
    std::fs::read(dir.join(file)).unwrap()
}

/// How far the particles of `report` moved along x in an hour from their
/// release at 0 h, from the viewer's file.
fn displacement(dir: &Path, report: &TrackReport) -> f64 {
    let mut frames = ParticleFileReader::open(dir.join("out/flow.dgpart")).unwrap();
    assert_eq!(report.released_s, [0.0]);
    let (a, b) = (frames.read_frame(0).unwrap(), frames.read_frame(6).unwrap());
    assert_eq!((a.t, b.t), (0.0, 3600.0));
    let moved = |i: usize| f64::from(b.xy[i][0]) - f64::from(a.xy[i][0]);
    let mean = (0..a.len()).map(moved).sum::<f64>() / a.len() as f64;
    assert!((0..a.len()).all(|i| (moved(i) - mean).abs() < 1e-2));
    mean
}

#[test]
fn particles_of_a_3d_run_move_with_the_current_at_their_depth() {
    let dir = tempfile::tempdir().unwrap();
    let sigma = SigmaGrid::new(10, UniformStretching);
    // Linear in σ, so linear between the layer centres is exact
    let at = |sigma: f64| 0.3 + 0.2 * sigma;
    write_flow(dir.path(), 0.07, Some((&sigma, &at)));
    let track = |depth: &str| {
        let file = case(
            dir.path(),
            "[three_d]\nlevels = 10\nprofile = [[0.0, 10.0, 34.0]]",
            &format!(
                "diffusivity_m2_s = 0.0\nper_zone = 20\nseeds = 1\nreleases = 1\n\
                 start_hours = 0.0\n{depth}\n{ZONES}"
            ),
        );
        displacement(dir.path(), &file.track().unwrap()) / 3600.0
    };
    for (depth, expected) in [
        ("", 0.07),                                  // the file's depth mean
        ("depth_m = 0.0", at(sigma.sigma_rho()[9])), // held above the top centre
        ("depth_m = 5.0", at(-0.25)),
        ("depth_m = 30.0", at(sigma.sigma_rho()[0])), // below the bed: the lowest layer
    ] {
        let speed = track(depth);
        assert!((speed - expected).abs() < 1e-5, "{depth}: {speed} m/s");
    }
}

/// The example, shortened to `hours`, with its output in `dir`, a site at its
/// mouth and one across the current from it, and `extra` overrides.
fn example(dir: &Path, hours: f64, extra: &[&str]) -> CaseFile {
    let mut overrides = vec![
        format!("run.duration_hours={hours}"),
        format!("output.directory={:?}", dir.display().to_string()),
        "output.interval_minutes=10.0".to_string(),
        "mesh.rectangle.nx=20".to_string(),
        "mesh.rectangle.ny=2".to_string(),
        "restart.interval_hours=1.0".to_string(),
        "particles={ diffusivity_m2_s = 1.0, per_zone = 50, releases = 2, seeds = 2, \
         start_hours = 0.5, release_every_hours = 0.75, step_seconds = 60.0, zone = [\
         { name = \"mouth\", x_m = 3000.0, y_m = 2000.0, radius_m = 300.0 }, \
         { name = \"abreast\", x_m = 3000.0, y_m = 2700.0, radius_m = 200.0 }] }"
            .to_string(),
    ];
    overrides.extend(extra.iter().map(|s| s.to_string()));
    CaseFile::read(Path::new(EXAMPLE), &overrides).unwrap()
}

#[test]
fn a_case_run_tracks_its_particles_and_tracks_them_again() {
    let dir = tempfile::tempdir().unwrap();
    let files = ["connectivity.csv", "tidal_channel.dgpart"];
    let written = |dir: &Path| files.map(|f| read(dir, f));
    let report = example(dir.path(), 3.0, &[]).run(&mut |_| {}).unwrap();
    let particles = report.particles.expect("the case has particles");
    assert_eq!(particles.particles.len(), 2 * 50 * 2 * 2);
    assert_eq!(particles.end_s, 3.0 * 3600.0);
    let by_run = written(dir.path());
    example(dir.path(), 3.0, &[]).track().unwrap();
    assert!(by_run == written(dir.path()), "track repeats the run's");

    // Two zones: any other than the one is the other
    let ensemble = particles.ensemble(None);
    let (any, spread) = particles.reached_another(0);
    assert!((any - ensemble.mean(0, 1)).abs() < 1e-15);
    assert!((spread - ensemble.spread(0, 1)).abs() < 1e-15);

    // A stronger walk on the same flow: more get across it
    let reach = |report: &TrackReport| report.ensemble(None).mean(0, 1);
    let strong = example(dir.path(), 3.0, &["particles.diffusivity_m2_s=30.0"]);
    let strong = strong.track().unwrap();
    assert!(
        reach(&strong) > reach(&particles) + 0.1,
        "{} against {}",
        reach(&strong),
        reach(&particles)
    );

    // Stopped and resumed, with other particles meanwhile: the file goes on,
    // and so do its particles
    let stopped = tempfile::tempdir().unwrap();
    let other = "particles.per_zone=10";
    example(stopped.path(), 2.5, &[other])
        .run(&mut |_| {})
        .unwrap();
    let restart = stopped.path().join("tidal_channel.restart");
    let from = format!("restart.from={:?}", restart.display().to_string());
    example(stopped.path(), 3.0, &[&from])
        .run(&mut |_| {})
        .unwrap();
    assert!(
        by_run == written(stopped.path()),
        "resumed as uninterrupted"
    );
}

/// The shipped example's commented `[particles]`, uncommented, builds.
#[test]
fn the_examples_particles_are_a_valid_case() {
    let dir = tempfile::tempdir().unwrap();
    let text = std::fs::read_to_string(EXAMPLE).unwrap();
    assert!(text.contains("\n#[particles]\n"));
    // Prose has a space after its #
    let uncommented: String = text
        .lines()
        .map(|line| match line.strip_prefix('#') {
            Some(key) if !key.starts_with(' ') => format!("{key}\n"),
            _ => format!("{line}\n"),
        })
        .collect();
    let path = dir.path().join("case.toml");
    std::fs::write(&path, uncommented).unwrap();
    let domain = CaseFile::read(&path, &[]).unwrap().build_domain().unwrap();
    let says = |n: &String| n.starts_with("particles: 200 from each of 2 zones (of 2) at 6.00, ");
    assert!(domain.notes.iter().any(says), "{:?}", domain.notes);
}

#[test]
fn particles_that_could_not_be_tracked_are_refused_before_the_run() {
    let dir = tempfile::tempdir().unwrap();
    let refused = |over: &str| {
        let overrides = [
            format!("output.directory={:?}", dir.path().display().to_string()),
            "particles={ diffusivity_m2_s = 0.1, start_hours = 1.0, zone = [\
             { name = \"a\", x_m = 3000.0, y_m = 2000.0, radius_m = 300.0 }] }"
                .to_string(),
            over.to_string(),
        ];
        CaseFile::read(Path::new(EXAMPLE), &overrides)
            .and_then(|file| file.build_domain())
            .err()
            .map_or(String::new(), |e| e.to_string())
    };
    assert_eq!(refused("run.duration_hours=25.0"), "");
    for (over, says) in [
        ("run.duration_hours=10.0", "not before the run's end"),
        ("output.snapshot=false", "output.snapshot = false"),
        ("particles.depth_m=2.0", "depth-mean current only"),
        ("particles.seeds=0", "seeds must be positive"),
        ("particles.diffusivity_m2_s=-1.0", "must be ≥ 0"),
        ("particles.zone=[]", "nothing releases particles"),
        (
            "particles.zone.0.release=false",
            "nothing releases particles",
        ),
        ("particles.zone.0.name=\"a,b\"", "without commas"),
        ("particles.zone.0.lon=8.0", "x_m and y_m, or lon and lat"),
        ("particles.zone.0.polygon_m=[[0.0,0.0]]", "either a circle"),
        // The channel's head above mean sea level, and beyond the mesh
        ("particles.zone.0.x_m=39000.0", "no water in the mesh"),
        ("particles.zone.0.x_m=-5000.0", "no water in the mesh"),
    ] {
        let error = refused(over);
        assert!(error.contains(says), "{over}: {error:?}");
    }
    // A finished run whose file does not cover the releases
    write_flow(dir.path(), 0.1, None);
    let late = case(
        dir.path(),
        "",
        &format!("diffusivity_m2_s = 0.0\nstart_hours = 2.9\nreleases = 1\n{ZONES}"),
    );
    late.track().unwrap();
    let mut longer = late.clone();
    longer.case.run.duration_hours = 9.0;
    longer.case.particles.as_mut().unwrap().start_hours = Some(4.0);
    let error = longer.track().unwrap_err().to_string();
    assert!(error.contains("are at 0.00 to 3.00 h"), "{error}");
}
