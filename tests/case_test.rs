//! Gate tests for case files (`dgcom::case`, TODO P8.1).
//!
//! 1. The shipped example, `cases/tidal_channel/case.toml`, runs (shortened)
//!    and writes the case it ran, which reads back the same.
//! 2. A tide forced through a case's open boundary into a frictionless
//!    channel closed at its head forms the standing wave of linear theory:
//!    amplitude ∝ cos k(L − x), the whole channel in phase.
//! 3. A case whose mesh and boundaries disagree, or whose station lies
//!    outside the mesh, is refused before it runs.

use std::f64::consts::PI;
use std::path::Path;

use dgcom::case::{Case, CaseError, CaseFile, Domain, StationSeries};
use dgcom::mesh::BedKeeps;
use dgcom::source::NetCage;
use dgcom::tides::constituent_period;

const EXAMPLE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/cases/tidal_channel/case.toml");

/// The example, shortened, with its output in `dir`.
fn example(dir: &Path, hours: f64) -> CaseFile {
    let overrides = [
        format!("run.duration_hours={hours}"),
        format!("output.directory={:?}", dir.display().to_string()),
    ];
    CaseFile::read(Path::new(EXAMPLE), &overrides).unwrap()
}

#[test]
fn the_example_case_runs_and_records_what_it_ran() {
    let dir = tempfile::tempdir().unwrap();
    let file = example(dir.path(), 2.0);
    let report = file.run(&mut |_| {}).unwrap();
    assert!((report.final_time_s - 7200.0).abs() < 1e-6);
    assert_eq!(report.stations.len(), 3);
    for s in &report.stations {
        // 0, 30, 60, 90, 120 minutes
        assert_eq!(s.time_s.len(), 5, "{}: {:?}", s.name, s.time_s);
        assert!(s.eta_m.iter().chain(&s.u_m_s).all(|v| v.is_finite()));
    }
    let mouth = &report.stations[0];
    assert!(
        mouth.eta_m.last().unwrap().abs() > 0.1,
        "the tide reached the mouth: {:?}",
        mouth.eta_m
    );
    let resolved = std::fs::read_to_string(dir.path().join("case.resolved.toml")).unwrap();
    assert_eq!(
        Case::parse(&resolved, false, &[]).unwrap(),
        file.case.resolved()
    );
    // It names the build that ran it, as the snapshot does
    let build = dgcom::provenance::describe();
    assert_eq!(resolved.lines().next(), Some(format!("# {build}").as_str()));
    let csv = std::fs::read_to_string(dir.path().join("stations.csv")).unwrap();
    assert_eq!(csv.lines().count(), 1 + 3 * 5);
    let snapshot =
        dgcom::io::SnapshotReader::open(dir.path().join("tidal_channel.dgsnap")).unwrap();
    let header = snapshot.header();
    assert_eq!(header.metadata("build"), Some(build.as_str()));
    assert_eq!(header.metadata("title"), Some("tidal_channel"));
    // Its stations where they are sampled, for the viewer; unplaced, no projection
    let stations: Vec<&str> = header
        .metadata
        .iter()
        .filter(|(k, _)| k == "station")
        .map(|(_, v)| v.as_str())
        .collect();
    assert_eq!(stations.len(), 3, "{stations:?}");
    assert!(stations[0].starts_with(&format!("{},", report.stations[0].name)));
    assert_eq!(header.metadata("projection"), None);
}

/// Every file in `dir` (recursively), by its path under `dir`, with its bytes.
fn files_in(dir: &Path) -> std::collections::BTreeMap<String, Vec<u8>> {
    let mut files = std::collections::BTreeMap::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for entry in std::fs::read_dir(&d).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                stack.push(path);
            } else {
                let name = path.strip_prefix(dir).unwrap().display().to_string();
                files.insert(name, std::fs::read(&path).unwrap());
            }
        }
    }
    files
}

/// The records of `a` and `b` equal bit for bit.
fn assert_same_records(a: &[StationSeries], b: &[StationSeries]) {
    assert_eq!(a.len(), b.len());
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for (a, b) in a.iter().zip(b) {
        assert_eq!(a.name, b.name);
        for (field, x, y) in [
            ("time", &a.time_s, &b.time_s),
            ("eta", &a.eta_m, &b.eta_m),
            ("u", &a.u_m_s, &b.u_m_s),
            ("v", &a.v_m_s, &b.v_m_s),
            ("depth", &a.depth_m, &b.depth_m),
        ] {
            assert_eq!(bits(x), bits(y), "{} {field}", a.name);
        }
    }
}

/// `[restart]`: the example with local time stepping, stopped at 1.25 h
/// after its restart at 1 h and resumed from it, ends as the uninterrupted
/// run does, bit for bit: the stations' records and `stations.csv`, the
/// snapshot file (the stopped run's frames after 1 h dropped and the file
/// continued) and the VTK frames. A resume whose case differs is refused,
/// naming the key, unless `restart.changes` names it; an option given at
/// its default is no change.
#[test]
fn a_resumed_case_run_ends_bit_for_bit_where_the_uninterrupted_one_does() {
    let case = |dir: &Path, hours: f64, extra: &[&str]| {
        let mut overrides = vec![
            format!("run.duration_hours={hours}"),
            format!("output.directory={:?}", dir.display().to_string()),
            "output.interval_minutes=15.0".to_string(),
            "output.station_interval_minutes=5.0".to_string(),
            "output.vtk=true".to_string(),
            "numerics.local_time_stepping_levels=2".to_string(),
            "restart.interval_hours=0.5".to_string(),
        ];
        overrides.extend(extra.iter().map(|s| s.to_string()));
        CaseFile::read(Path::new(EXAMPLE), &overrides).unwrap()
    };
    let whole = tempfile::tempdir().unwrap();
    let uninterrupted = case(whole.path(), 2.0, &[]).run(&mut |_| {}).unwrap();
    assert!(
        uninterrupted
            .notes
            .iter()
            .any(|n| n.starts_with("restarts every 0.5 h: 4 written")),
        "{:?}",
        uninterrupted.notes
    );

    // Stopped at 1.25 h: its last restart is at 1 h. A copy for the branch
    // below (the resumed run replaces the file with its own)
    let stopped = tempfile::tempdir().unwrap();
    case(stopped.path(), 1.25, &[]).run(&mut |_| {}).unwrap();
    let restart = stopped.path().join("tidal_channel.restart");
    let from = format!("restart.from={:?}", restart.display().to_string());
    let kept = tempfile::tempdir().unwrap();
    let at_1h = kept.path().join("at_1h.restart");
    std::fs::copy(&restart, &at_1h).unwrap();

    // Another viscosity is refused, by name
    let err = case(stopped.path(), 2.0, &[&from, "physics.viscosity_m2_s=1.0"])
        .run(&mut |_| {})
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("physics.viscosity_m2_s = 1.0 (the restart's run: 0.0)"),
        "{err}"
    );

    // Resumed in place, with the viscosity given at its default
    let resumed = case(stopped.path(), 2.0, &[&from, "physics.viscosity_m2_s=0.0"])
        .run(&mut |_| {})
        .unwrap();
    assert!(
        resumed.notes[0].starts_with("resumed from ") && resumed.notes[0].contains("at 1.00 h"),
        "{:?}",
        resumed.notes
    );
    assert_same_records(&uninterrupted.stations, &resumed.stations);
    assert_eq!(
        uninterrupted.volume_m3.0.to_bits(),
        resumed.volume_m3.0.to_bits()
    );
    assert_eq!(
        uninterrupted.volume_m3.1.to_bits(),
        resumed.volume_m3.1.to_bits()
    );
    let (a, b) = (files_in(whole.path()), files_in(stopped.path()));
    let outputs = |files: &std::collections::BTreeMap<String, Vec<u8>>| {
        files
            .keys()
            .filter(|k| !k.ends_with(".restart") && !k.ends_with(".toml"))
            .cloned()
            .collect::<Vec<_>>()
    };
    assert_eq!(outputs(&a), outputs(&b));
    // 9 VTK frames at 0, 15, …, 120 minutes, a snapshot file, stations.csv
    // and station_points.csv
    assert_eq!(outputs(&a).len(), 12, "{:?}", outputs(&a));
    for name in outputs(&a) {
        assert!(a[&name] == b[&name], "{name} differs");
    }

    // A branch run that changes the viscosity on purpose, into another
    // directory: its snapshot starts at the restart. It may have a gauge the
    // restart's run had not, which the run does not read
    let gauge = kept.path().join("gauge.txt");
    std::fs::write(&gauge, "1749945600 0.0\n1749949200 0.1\n").unwrap();
    let branch = tempfile::tempdir().unwrap();
    let changed = case(
        branch.path(),
        1.5,
        &[
            &format!("restart.from={:?}", at_1h.display().to_string()),
            "physics.viscosity_m2_s=1.0",
            "restart.changes=[\"physics.viscosity_m2_s\"]",
            &format!("output.station.0.gauge={:?}", gauge.display().to_string()),
        ],
    )
    .run(&mut |_| {})
    .unwrap();
    assert_eq!(changed.stations[0].time_s.first(), Some(&0.0));
    assert_eq!(changed.stations[0].time_s.len(), 19);
    let mut snapshot =
        dgcom::io::SnapshotReader::open(branch.path().join("tidal_channel.dgsnap")).unwrap();
    assert_eq!(snapshot.times().unwrap(), vec![3600.0, 4500.0, 5400.0]);
}

/// `[restart]` in 3D: a channel's M2 tide, stopped at 36 minutes after its
/// restart at the 30-minute field output and resumed from it, ends as the
/// uninterrupted run does, bit for bit: its stations (interpolated between
/// steps across the restart) and its snapshot file. The restarts fall on the
/// first field output at or after each quarter hour (20, 30, 50 and 60
/// minutes), where the steps land. So does a run whose depth-mean flow is on
/// a bed of its own (`[bathymetry.slopes_3d] layers_only`), and one that
/// asks for that over a bed within the slope bound, where the two are one:
/// it is then the run without (regression 2026-12-25: its restart was
/// refused, as another domain's).
#[test]
fn a_resumed_3d_case_run_ends_bit_for_bit_where_the_uninterrupted_one_does() {
    let case = |dir: &Path, bathymetry: &str, minutes: f64, extra: &[&str]| {
        let path = dir.join("case.toml");
        std::fs::write(
            &path,
            format!(
                r#"
                [run]
                name = "channel"
                duration_hours = {:?}

                [mesh.rectangle]
                x_m = [0.0, 10000.0]
                y_m = [0.0, 2000.0]
                nx = 10
                ny = 2
                west = "open"

                [bathymetry]
                {bathymetry}

                [[boundary]]
                tag = "open"
                [boundary.tide]
                ramp_hours = 0.25
                constituents = [{{ name = "M2", amplitude_m = 0.5 }}]

                [three_d]
                levels = 6
                dt_max_s = 47.0
                profile = [[-6.0, 14.0, 32.0], [-14.0, 10.0, 34.0]]

                [output]
                directory = "out"
                interval_minutes = 10.0
                station_interval_minutes = 5.0

                [[output.station]]
                name = "head"
                x_m = 9500.0
                y_m = 1000.0

                [restart]
                interval_hours = 0.25
                "#,
                minutes / 60.0
            ),
        )
        .unwrap();
        CaseFile::read(
            &path,
            &extra.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
        )
        .unwrap()
    };
    // 120 m at the mouth to 20 m at the head, more than the bound's 5 %
    // within an element
    let sloping = "ramp = { from_m = [0.0, 0.0], to_m = [10000.0, 0.0], depth_m = [120.0, 20.0] }\n\
                   slopes_3d = { r_max = 0.05, free_depth_m = 5.0, layers_only = true }";
    let runs = [
        ("depth_m = 20.0", false),
        ("depth_m = 20.0\nslopes_3d = { layers_only = true }", false),
        (sloping, true),
    ]
    .map(|(bed, two_beds)| {
        let whole = tempfile::tempdir().unwrap();
        let file = case(whole.path(), bed, 60.0, &[]);
        let domain = file.build_domain().unwrap();
        let apart = |own: &dgcom::mesh::Bathymetry2D| own.data != domain.bathymetry.data;
        assert_eq!(domain.flow_bed.as_ref().is_some_and(|b| apart(b)), two_beds);
        let uninterrupted = file.run_on(&domain, &mut |_| {}).unwrap();
        assert!(
            uninterrupted
                .notes
                .iter()
                .any(|n| n.starts_with("restarts every 0.25 h: 4 written, the last at 1.00 h")),
            "{:?}",
            uninterrupted.notes
        );
        let stopped = tempfile::tempdir().unwrap();
        case(stopped.path(), bed, 36.0, &[])
            .run(&mut |_| {})
            .unwrap();
        let restart = stopped.path().join("out").join("channel.restart");
        assert_eq!(dgcom::io::Restart3D::read(&restart).unwrap().time, 1800.0);
        let from = format!("restart.from={:?}", restart.display().to_string());
        let resumed = case(stopped.path(), bed, 60.0, &[&from])
            .run(&mut |_| {})
            .unwrap();
        assert_eq!(uninterrupted.stations[0].time_s.len(), 13);
        assert_same_records(&uninterrupted.stations, &resumed.stations);
        for name in ["channel.dgsnap", "stations.csv"] {
            let read = |dir: &Path| std::fs::read(dir.join("out").join(name)).unwrap();
            assert!(read(whole.path()) == read(stopped.path()), "{name} differs");
        }
        uninterrupted
    });
    assert_same_records(&runs[0].stations, &runs[1].stations);
}

/// `dgcom mesh`: the example's mesh goes to Gmsh with its boundary tags
/// and to VTK with the bed and each element's step at rest, and the step it
/// reports is the one the run takes first, with and without local time
/// stepping (the run starts at rest).
#[test]
fn the_mesh_is_written_with_the_step_the_run_takes() {
    for levels in [0, 2] {
        let dir = tempfile::tempdir().unwrap();
        let overrides = [
            "run.duration_hours=0.25".to_string(),
            format!("numerics.local_time_stepping_levels={levels}"),
            format!("output.directory={:?}", dir.path().display().to_string()),
        ];
        let file = CaseFile::read(Path::new(EXAMPLE), &overrides).unwrap();
        let domain = file.build_domain().unwrap();
        let report = file.write_mesh(&domain).unwrap();
        let mesh_dir = dir.path().join("mesh");
        assert_eq!(
            report.files,
            [
                mesh_dir.join("tidal_channel.msh"),
                mesh_dir.join("tidal_channel.vtu")
            ]
        );
        let back = dgcom::mesh::read_gmsh_mesh(&report.files[0]).unwrap();
        assert_eq!(back.n_elements, domain.mesh.n_elements);
        let tags = |m: &dgcom::Mesh2D| {
            let mut t: Vec<String> = m
                .edges
                .iter()
                .filter_map(|e| e.boundary_tag.as_ref().map(|t| format!("{t:?}")))
                .collect();
            t.sort();
            t
        };
        assert_eq!(tags(&back), tags(&domain.mesh));
        let vtu = std::fs::read_to_string(&report.files[1]).unwrap();
        for field in ["bed_m", "depth_at_rest_m", "diameter_m", "dt_s"] {
            assert!(vtu.contains(&format!("Name=\"{field}\"")), "{field}");
        }
        assert_eq!(vtu.contains("Name=\"lts_level\""), levels > 0);
        let n_levels: usize = report.elements_per_level.iter().sum();
        assert_eq!(
            n_levels,
            if levels > 0 {
                domain.mesh.n_elements
            } else {
                0
            }
        );

        let step = report.step_s.unwrap();
        let (lo, hi) = report.element_dt_s.unwrap();
        assert!(lo <= step && lo < hi, "{lo} {step} {hi}");
        let run = file.run_on(&domain, &mut |_| {}).unwrap();
        // The tide ramps up from rest, so the first step is the longest
        assert_eq!(run.dt_range_s.1, step, "levels {levels}");
    }
}

/// Stations every 10 minutes with the fields every 30: the stations are
/// recorded every 10 minutes, the snapshot every 30, and the run is the
/// one that writes everything every 10 minutes, value for value (its steps
/// land on the station times).
#[test]
fn stations_can_be_recorded_more_often_than_the_fields() {
    let run = |overrides: &[&str]| {
        let dir = tempfile::tempdir().unwrap();
        let mut all = vec![
            "run.duration_hours=2.0".to_string(),
            format!("output.directory={:?}", dir.path().display().to_string()),
        ];
        all.extend(overrides.iter().map(|s| s.to_string()));
        let file = CaseFile::read(Path::new(EXAMPLE), &all).unwrap();
        let report = file.run(&mut |_| {}).unwrap();
        let frames = dgcom::io::SnapshotReader::open(dir.path().join("tidal_channel.dgsnap"))
            .unwrap()
            .n_frames()
            .unwrap();
        (report, frames)
    };
    let (split, split_frames) = run(&["output.station_interval_minutes=10.0"]);
    let (every, every_frames) = run(&["output.interval_minutes=10.0"]);
    assert_eq!((split_frames, every_frames), (5, 13));
    for (a, b) in split.stations.iter().zip(&every.stations) {
        assert_eq!(a.time_s.len(), 13, "{}", a.name);
        assert_eq!(
            (&a.time_s, &a.eta_m, &a.u_m_s),
            (&b.time_s, &b.eta_m, &b.u_m_s)
        );
    }
    assert_eq!(split.n_steps, every.n_steps);

    let dir = tempfile::tempdir().unwrap();
    let err = CaseFile::read(
        Path::new(EXAMPLE),
        &[
            "output.station_interval_minutes=20.0".to_string(),
            format!("output.directory={:?}", dir.path().display().to_string()),
        ],
    )
    .err()
    .unwrap()
    .to_string();
    assert!(err.contains("whole multiple"), "{err}");
}

/// A station is scored against its gauge after the spin-up (by default the
/// tide's 2 h ramp): here a gauge that read the station's own surface 10 cm
/// high through the run, and a pure M2 for a month on either side. The
/// skill against it is a bias of −10 cm with nothing else, over the hourly
/// samples from 2 h to the end (15 h: 13 h, a period of M2 at least, or no
/// constant is fitted), and both score files are written.
#[test]
fn a_station_is_scored_against_its_gauge() {
    let hours = 15.0;
    let (gauged, plain) = gauged_example(hours);
    let mouth = &plain.stations[0];
    let (file, dir) = (&gauged.file, &gauged.output);
    assert_eq!(file.case.spinup_hours(), 2.0);
    let report = file.run(&mut |_| {}).unwrap();
    // The gauge changes nothing in the run
    assert_eq!(report.stations[0].eta_m, mouth.eta_m);
    let g = report.stations[0].gauge.as_ref().unwrap();
    let v = g.vs_observations.as_ref().unwrap();
    println!(
        "mouth vs its gauge: bias {:+.4} m, centred {:.1e} m, r {:.6}, {} samples; vs prediction {:?}",
        v.bias,
        v.centred_rmse,
        v.correlation,
        v.n,
        g.vs_prediction.as_ref().map(|p| p.centred_rmse)
    );
    assert_eq!(v.n, 14, "hours 2 to 15");
    assert!((v.bias + 0.1).abs() < 1e-9 && v.centred_rmse < 1e-9);
    assert!((v.correlation - 1.0).abs() < 1e-9);
    assert!(g.vs_prediction.is_ok());
    assert!(report.stations[1].gauge.is_none());
    let names: Vec<_> = g.constituents.iter().map(|c| c.name).collect();
    assert!(names.contains(&"M2"), "{names:?}");

    let skill = std::fs::read_to_string(dir.path().join("gauge_skill.csv")).unwrap();
    assert_eq!(skill.lines().count(), 3, "{skill}");
    assert!(
        skill
            .lines()
            .nth(1)
            .unwrap()
            .starts_with("mouth,run,observations,14,")
    );
    let constants = std::fs::read_to_string(dir.path().join("gauge_constituents.csv")).unwrap();
    assert_eq!(constants.lines().count(), 1 + names.len(), "{constants}");
    // Its current, half-hourly over the same hours, is the record's turned
    // by 20°: nothing else differs, and `|e^{iα} − 1| = 2 sin(α/2)` of it is
    // the difference, of the series as of each constituent
    let c = report.stations[0].current.as_ref().unwrap();
    let v = c.run.comparison.vs_observations.as_ref().unwrap();
    println!("mouth vs its current record: {v:?}");
    assert_eq!(v.n, 27);
    assert!((v.veering_deg - 20.0).abs() < 1e-9 && (v.correlation - 1.0).abs() < 1e-12);
    let turned = 2.0 * 10.0_f64.to_radians().sin();
    assert!((v.rms_difference / v.rms_reference - turned).abs() < 1e-9);
    assert!(v.rms_reference > 0.1 && v.speed_rmse < 1e-12);
    assert!(c.parent.is_none() && report.stations[1].current.is_none());
    let m2 = &c.run.comparison.ellipses[0];
    assert_eq!(m2.model.name, "M2");
    assert!(m2.complex_difference() < 0.5 * m2.record.major, "{m2:?}");

    // One day, scored on its hours 3 to 15 (the run's end)
    assert_eq!(g.daily.len(), 1);
    assert_eq!(g.daily[0].n, 13);
    assert!((g.daily[0].bias + 0.1).abs() < 1e-9 && g.daily[0].centred_rmse < 1e-9);
    let daily = std::fs::read_to_string(dir.path().join("gauge_daily.csv")).unwrap();
    assert!(
        daily
            .lines()
            .nth(1)
            .unwrap()
            .starts_with("mouth,run,2025-06-15,13,"),
        "{daily}"
    );
}

/// The example's case for `hours`, its mouth station scored against a gauge
/// (the run's own surface 10 cm high at its output hours, a pure M2 for a
/// month on either side) and a current record (the run's own current turned
/// 20° clockwise), writing to a directory of its own; and the run
/// without either.
struct GaugedExample {
    file: CaseFile,
    /// The records and the run without them
    inputs: tempfile::TempDir,
    /// The case's output directory
    output: tempfile::TempDir,
}

impl GaugedExample {
    /// The case read with `overrides` besides the records'.
    fn read(&self, overrides: &[&str]) -> Result<CaseFile, dgcom::case::CaseError> {
        let mut all = vec![
            format!("run.duration_hours={}", self.file.case.run.duration_hours),
            format!(
                "output.directory={:?}",
                self.output.path().display().to_string()
            ),
            format!(
                "output.station.0.gauge={:?}",
                self.file.case.output.stations[0]
                    .gauge
                    .as_ref()
                    .unwrap()
                    .display()
                    .to_string()
            ),
            current_of(self.inputs.path()),
        ];
        all.extend(overrides.iter().map(|o| o.to_string()));
        CaseFile::read(Path::new(EXAMPLE), &all)
    }
}

/// The override that scores the mouth's current against the record in
/// `inputs`.
fn current_of(inputs: &Path) -> String {
    let path = inputs.join("current.txt");
    format!("output.station.0.current={:?}", path.display().to_string())
}

fn gauged_example(hours: f64) -> (GaugedExample, dgcom::case::RunReport) {
    let inputs = tempfile::tempdir().unwrap();
    let plain = example(inputs.path(), hours).run(&mut |_| {}).unwrap();
    let mouth = &plain.stations[0];

    // 2025-06-15T00:00:00Z, the example's run.start
    let start_unix = 1_749_945_600.0;
    let mut record = String::from(
        "# station: mouth\n# longitude: 8.5\n# latitude: 63.5\n# columns: time(s) water_level(m)\n",
    );
    for h in -720..=744 {
        let t = 3600.0 * f64::from(h);
        let level = match mouth.time_s.iter().position(|&s| (s - t).abs() < 1e-6) {
            Some(i) => mouth.eta_m[i] + 0.1,
            None => 0.8 * (2.0 * std::f64::consts::PI * t / (12.420_601 * 3600.0)).cos(),
        };
        record += &format!("{} {level}\n", start_unix + t);
    }
    let gauge = inputs.path().join("gauge.txt");
    std::fs::write(&gauge, record).unwrap();
    let (sin, cos) = 20.0_f64.to_radians().sin_cos();
    let mut record = String::new();
    for (i, t) in mouth.time_s.iter().enumerate() {
        let (u, v) = (mouth.u_m_s[i], mouth.v_m_s[i]);
        let turned = (u * cos + v * sin, v * cos - u * sin);
        record += &format!("{} {} {}\n", start_unix + t, turned.0, turned.1);
    }
    std::fs::write(inputs.path().join("current.txt"), record).unwrap();

    let output = tempfile::tempdir().unwrap();
    let file = CaseFile::read(
        Path::new(EXAMPLE),
        &[
            format!("run.duration_hours={hours}"),
            format!("output.directory={:?}", output.path().display().to_string()),
            format!("output.station.0.gauge={:?}", gauge.display().to_string()),
            current_of(inputs.path()),
        ],
    )
    .unwrap();
    let gauged = GaugedExample {
        file,
        inputs,
        output,
    };
    (gauged, plain)
}

/// `dgcom score`: a finished run is scored again from its `stations.csv`
/// without the run, and its score files come back byte for byte (the
/// records read back to the bit). From a later spin-up it scores fewer
/// samples; a case whose start, boundary or stations differ from the run's is
/// refused, one whose physics differ is not (the score does not read them).
#[test]
fn a_finished_run_is_scored_again_from_its_station_records() {
    let (gauged, _) = gauged_example(15.0);
    let (file, dir) = (&gauged.file, gauged.output.path());
    let report = file.run(&mut |_| {}).unwrap();
    let files = [
        "gauge_skill.csv",
        "gauge_constituents.csv",
        "gauge_daily.csv",
        "current_skill.csv",
        "current_constituents.csv",
        "current_statistics.csv",
    ];
    let read = |name: &str| std::fs::read_to_string(dir.join(name)).unwrap();
    let ran: Vec<String> = files.iter().map(|f| read(f)).collect();
    for f in files {
        std::fs::remove_file(dir.join(f)).unwrap();
    }

    let again = file.score().unwrap();
    println!("{}", again.notes.join("\n"));
    let scored: Vec<String> = files.iter().map(|f| read(f)).collect();
    assert_eq!(scored, ran);
    assert_eq!(again.stations[0].eta_m, report.stations[0].eta_m);
    assert!(again.stations[1].gauge.is_none());
    assert!(again.notes.iter().any(|n| n.starts_with("the run in ")));

    // From 4 h on: 12 hourly samples to 15 h, not 14
    let later = gauged.read(&["output.spinup_hours=4.0"]).unwrap();
    let v = later.score().unwrap().stations[0]
        .gauge
        .as_ref()
        .unwrap()
        .vs_observations
        .clone()
        .unwrap();
    assert_eq!(v.n, 12);

    // The parent model's series at the gauge, a month of it (the gauge's
    // pure M2 with 0.8 m of S2 beside it, an hour apart), given after the
    // run: scored in the run's window and day by day over its record
    let series = gauged.inputs.path().join("parent.txt");
    let start_unix = 1_749_945_600.0;
    let wave = |t: f64, hours: f64| (2.0 * PI * t / (3600.0 * hours)).cos();
    let mut text = String::new();
    for h in -360..=360 {
        let t = 3600.0 * f64::from(h);
        let level = 0.8 * wave(t, 12.420_601) + 0.05 * wave(t, 12.0) - 0.3;
        text += &format!("{} {level}\n", start_unix + t);
    }
    std::fs::write(&series, text).unwrap();
    let given = format!(
        "output.station.0.gauge_parent={:?}",
        series.display().to_string()
    );
    let with_parent = gauged.read(&[&given]).unwrap().score().unwrap();
    let g = with_parent.stations[0].gauge.as_ref().unwrap();
    // Not nested, so nothing was forced with it
    assert_eq!(g.parents.len(), 1);
    let p = &g.parents[0];
    assert_eq!(p.surface, dgcom::analysis::ParentSurface::Own);
    assert_eq!(p.vs_observations.as_ref().unwrap().n, 14);
    // The run's own times: every half hour from 2 h to 15 h
    assert_eq!(p.model_vs_parent.as_ref().unwrap().n, 27);
    assert_eq!(p.daily.len(), 30);
    // The run's day, whose gauge is the channel's own tide and not the pure
    // M2 the parent has, is the parent's worst
    assert_eq!(p.on_days_of(&g.daily).len(), 1);
    assert_eq!(p.rank(g.daily[0].day_unix), Some(30));
    let skill = read("gauge_skill.csv");
    for (row, start) in [
        "mouth,run,observations,14,",
        "mouth,run,tidal_prediction,",
        "mouth,parent,observations,14,",
        "mouth,run,parent,27,",
    ]
    .iter()
    .enumerate()
    {
        assert!(
            skill.lines().nth(row + 1).unwrap().starts_with(start),
            "{skill}"
        );
    }
    assert_eq!(read("gauge_daily.csv").lines().count(), 1 + 1 + 30);
    // ... and the run's own scores are what they were
    assert_eq!(
        skill.lines().take(3).collect::<Vec<_>>(),
        ran[0].lines().collect::<Vec<_>>()
    );
    // A parent at a station without a gauge is a mistake
    let err = gauged
        .read(&["output.station.1.gauge_parent=\"p.txt\""])
        .err()
        .unwrap()
        .to_string();
    assert!(err.contains("gauge_parent"), "{err}");

    // Not the run of this case: what the score reads differs
    for (set, key) in [
        (
            "boundary.0.tide.ramp_hours=3.0",
            "boundary.0.tide.ramp_hours",
        ),
        ("output.station.1.x_m=21000.0", "output.station.1.x_m"),
        ("run.start=\"2025-06-16T00:00:00Z\"", "run.start"),
    ] {
        let err = gauged
            .read(&[set])
            .unwrap()
            .score()
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("cannot score the run") && err.contains(key),
            "{err}"
        );
    }
    // What it does not read may differ
    gauged
        .read(&["physics.friction.manning=0.03"])
        .unwrap()
        .score()
        .unwrap();
}

/// A 3D channel 10 km long, stratified by a `[three_d] profile` (a 4 °C
/// pycnocline at 10 m), at rest for two hours: its bed from `depths` (m,
/// mouth and head), its west end open to still water or closed. The largest
/// depth-mean speed and surface over the outputs, the run, and its output
/// directory.
fn stratified_channel(
    depths: [f64; 2],
    open: bool,
) -> (f64, f64, dgcom::case::RunReport, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("case.toml");
    let (west, boundary) = if open {
        (
            "west = \"open\"",
            "[[boundary]]\ntag = \"open\"\nstill = {}",
        )
    } else {
        ("", "")
    };
    std::fs::write(
        &path,
        format!(
            r#"
            [run]
            duration_hours = 2.0

            [mesh.rectangle]
            x_m = [0.0, 10000.0]
            y_m = [0.0, 2000.0]
            nx = 10
            ny = 2
            {west}

            [bathymetry.ramp]
            from_m = [0.0, 1000.0]
            to_m = [10000.0, 1000.0]
            depth_m = {depths:?}

            [physics]
            coriolis = {{ latitude = 63.5 }}

            {boundary}

            [three_d]
            levels = 8
            profile = [[-6.0, 14.0, 32.0], [-14.0, 10.0, 34.0]]

            [output]
            directory = "out"
            interval_minutes = 30.0

            [[output.station]]
            name = "head"
            x_m = 9500.0
            y_m = 1000.0
            "#
        ),
    )
    .unwrap();
    let file = CaseFile::read(&path, &[]).unwrap();
    let (mut speed, mut eta) = (0.0_f64, 0.0_f64);
    let report = file
        .run(&mut |p| {
            speed = speed.max(p.max_speed);
            eta = eta.max(p.eta_range.0.abs()).max(p.eta_range.1.abs());
        })
        .unwrap();
    (speed, eta, report, dir)
}

/// A stratified 3D basin at rest stays at rest: closed and 20 m deep, to
/// round-off, and the run writes its 3D snapshots and the station. Over a
/// slope (30 to 10 m) with its mouth open to still water the depth mean
/// drifts at under 1 μm/s in two hours (2e-7 m/s measured; closed, as
/// much: not the band). The drift comes with the mixing: the flat basin
/// mixes too and stays at rest, while over the slope the stratification
/// diffuses differently in columns of different depth. That is a real
/// horizontal density gradient (the diffusion-driven slope flow of Phillips
/// 1970 and Wunsch 1970), and the profile's departure from the pressure
/// gradient's reference brings back part of its σ error; this bounds both.
#[test]
fn a_stratified_basin_at_rest_stays_at_rest_in_3d() {
    let (speed, eta, report, dir) = stratified_channel([20.0, 20.0], false);
    println!(
        "3D basin at rest, closed and flat, 2 h: |ū| ≤ {speed:.1e} m/s, |η| ≤ {eta:.1e} m in {} steps; {:?}",
        report.n_steps, report.notes
    );
    assert!(speed < 1e-12 && eta < 1e-12, "|ū| {speed}, |η| {eta}");
    assert!(report.notes.iter().any(|n| n.contains("three_d.profile")));
    let head = &report.stations[0];
    assert_eq!(head.time_s, vec![0.0, 1800.0, 3600.0, 5400.0, 7200.0]);
    assert!(head.eta_m.iter().all(|e| e.abs() < 1e-12));
    let mut snapshot =
        dgcom::io::SnapshotReader::open(dir.path().join("out").join("case.dgsnap")).unwrap();
    assert_eq!(snapshot.header().n_levels(), 8, "a 3D snapshot");
    assert_eq!(
        snapshot.times().unwrap(),
        vec![0.0, 1800.0, 3600.0, 5400.0, 7200.0]
    );

    let (speed, eta, report, _dir) = stratified_channel([30.0, 10.0], true);
    println!(
        "3D channel at rest over a slope, open, 2 h: |ū| ≤ {speed:.1e} m/s, |η| ≤ {eta:.1e} m; {:?}",
        report.notes
    );
    assert!(speed < 1e-6 && eta < 1e-5, "|ū| {speed}, |η| {eta}");
    assert!(
        report
            .notes
            .iter()
            .any(|n| n.contains("relaxed to the stratification at rest"))
    );
}

/// The shipped 3D example (`cases/tidal_channel/three_d.toml`, shortened)
/// runs, and every progress line carries the range of T and S in the
/// columns at least the thin depth deep and in the thinner ones, dry nodes
/// included. The thin ones' lies within what the others have had (TODO
/// P4.5: a thin column takes no surface flux and its transport makes no new
/// extreme), so the next run shows a defect there without a script.
#[test]
fn the_3d_example_reports_its_tracer_ranges() {
    let dir = tempfile::tempdir().unwrap();
    let example = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/cases/tidal_channel/three_d.toml"
    );
    let overrides = [
        "run.duration_hours=2".to_string(),
        format!("output.directory={:?}", dir.path().display().to_string()),
    ];
    let file = CaseFile::read(Path::new(example), &overrides).unwrap();
    // The others' range so far, [T, S], from the start's range of every
    // column (the land starts at the profile's surface values)
    let mut had = [(f64::INFINITY, f64::NEG_INFINITY); 2];
    let (mut lines, mut last) = (0, String::new());
    let report = file
        .run(&mut |p| {
            let ranges = p.tracers.expect("a 3D run reports its tracers");
            let resolved = ranges.resolved.expect("columns that are not thin");
            let thin = ranges.thin.expect("thin columns: the flats");
            for ((had, resolved), thin) in had.iter_mut().zip(resolved).zip(thin) {
                *had = (had.0.min(resolved.0), had.1.max(resolved.1));
                if p.time_s == 0.0 {
                    *had = (had.0.min(thin.0), had.1.max(thin.1));
                }
                assert!(
                    thin.0 >= had.0 - 1e-9 && thin.1 <= had.1 + 1e-9,
                    "{:.2} h: thin columns at {thin:?} beside {had:?}",
                    p.time_s / 3600.0
                );
            }
            lines += 1;
            last = ranges.to_string();
        })
        .unwrap();
    assert_eq!(lines, 5, "a line every half hour");
    assert!(report.notes.iter().any(|n| n.contains("three_d.profile")));
    // `T 8.31 to 12.00 °C (thin 11.86 to 12.00), S 32.00 to 34.35 (thin …)`
    assert!(
        last.starts_with("T 8.") && last.contains(" °C (thin 11.") && last.contains("), S 3"),
        "{last}"
    );
}

/// A 3D run's stations are recorded at their times, between its steps by
/// linear interpolation: with the fields hourly (the steps land on them)
/// and the stations every 10 minutes, the series is the one of the run whose
/// steps land on every 10 minutes, to the interpolation's error after the
/// tide's ramp (2.2e-6 m in η; Δt²/8·|η''| ≈ 2.6e-6 m at 47 s), up to 2e-4 m
/// in the ramp's transients.
#[test]
fn a_3d_runs_stations_are_recorded_at_their_times() {
    // An M2 tide into a 3D channel; the fields at `field_minutes`, the
    // stations every 10 minutes
    let run = |field_minutes: f64| {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("case.toml");
        std::fs::write(
            &path,
            format!(
                r#"
                [run]
                duration_hours = 2.0

                [mesh.rectangle]
                x_m = [0.0, 10000.0]
                y_m = [0.0, 2000.0]
                nx = 10
                ny = 2
                west = "open"

                [bathymetry]
                depth_m = 20.0

                [[boundary]]
                tag = "open"
                [boundary.tide]
                ramp_hours = 0.5
                constituents = [{{ name = "M2", amplitude_m = 0.5 }}]

                [three_d]
                levels = 6
                dt_max_s = 47.0
                profile = [[-6.0, 14.0, 32.0], [-14.0, 10.0, 34.0]]

                [output]
                directory = "out"
                interval_minutes = {field_minutes:?}
                station_interval_minutes = 10.0

                [[output.station]]
                name = "head"
                x_m = 9500.0
                y_m = 1000.0
                "#
            ),
        )
        .unwrap();
        let report = CaseFile::read(&path, &[])
            .unwrap()
            .run(&mut |_| {})
            .unwrap();
        (report, dir)
    };
    let (between, _dir) = run(60.0);
    let (landed, _dir2) = run(10.0);
    let (a, b) = (&between.stations[0], &landed.stations[0]);
    let times: Vec<f64> = (0..=12).map(|i| 600.0 * f64::from(i)).collect();
    assert_eq!(a.time_s, times);
    assert_eq!(b.time_s, times);
    let largest = |x: &[f64], y: &[f64]| {
        x.iter()
            .zip(y)
            .map(|(p, q)| (p - q).abs())
            .fold(0.0_f64, f64::max)
    };
    let (d_eta, d_u) = (largest(&a.eta_m, &b.eta_m), largest(&a.u_m_s, &b.u_m_s));
    let range = a.eta_m.iter().fold(0.0_f64, |m, e| m.max(e.abs()));
    println!(
        "3D stations between steps against on them: |Δη| ≤ {d_eta:.1e} m, |Δu| ≤ {d_u:.1e} m/s \
         (|η| ≤ {range:.3} m; steps {} and {})",
        between.n_steps, landed.n_steps
    );
    assert!(range > 0.3, "the tide reached the head: {range}");
    for i in 0..a.eta_m.len() {
        println!(
            "  {:5.0} s: Δη {:+.2e} m, Δu {:+.2e} m/s",
            a.time_s[i],
            a.eta_m[i] - b.eta_m[i],
            a.u_m_s[i] - b.u_m_s[i]
        );
    }
    assert!(d_eta < 1e-3 && d_u < 1e-4, "|Δη| {d_eta}, |Δu| {d_u}");
    // On the hours both runs land, and differ by their other steps only
    for i in [6, 12] {
        assert!((a.eta_m[i] - b.eta_m[i]).abs() < 1e-6, "{}", a.time_s[i]);
    }
    // After the ramp's transients, the interpolation's error on the tide:
    // Δt²/8·|η''| = 47²/8 · 0.48 · ω_M2² ≈ 2.6e-6 m
    let tide = largest(&a.eta_m[5..], &b.eta_m[5..]);
    assert!(tide < 5e-6, "|Δη| {tide} after the ramp");
}

/// A 3D channel over `bed` (keys of `[bathymetry]`), filling with the flood
/// from its open end, in `dir`: its case file, with a current meter's record of
/// still water 2 m down at the station `rig` (`still.txt`), and one 19 m down
/// (`deep.txt`).
fn channel_with_a_current_meter(dir: &Path, bed: &str) -> std::path::PathBuf {
    let path = dir.join("case.toml");
    std::fs::write(
        &path,
        format!(
            r#"
        [run]
        start = "2025-06-15T00:00:00Z"
        duration_hours = 1.0

        [mesh]
        order = 1
        [mesh.rectangle]
        x_m = [0.0, 10000.0]
        y_m = [0.0, 2000.0]
        nx = 10
        ny = 2
        west = "open"

        [bathymetry]
        {bed}

        [[boundary]]
        tag = "open"
        [boundary.tide]
        ramp_hours = 0.5
        constituents = [{{ name = "M2", amplitude_m = 1.0, phase_deg = 270.0 }}]

        [three_d]
        levels = 6
        profile = [[-10.0, 8.0, 34.0]]

        [output]
        directory = "out"
        interval_minutes = 10.0
        spinup_hours = 0.0

        [[output.station]]
        name = "rig"
        x_m = 2100.0
        y_m = 900.0
        current = "still.txt"
        "#
        ),
    )
    .unwrap();
    for depth in [2, 19] {
        let mut record = format!("# depth: {depth}\n");
        for i in 0..=6 {
            record += &format!("{} 0 0\n", 1_749_945_600 + 600 * i);
        }
        let name = if depth == 2 { "still.txt" } else { "deep.txt" };
        std::fs::write(dir.join(name), record).unwrap();
    }
    path
}

/// A 3D run scores a current at its record's depth from its own snapshots at
/// its end, and `dgcom score` finds the same files byte for byte: against a
/// record of still water the difference is the run's own current there, the
/// flood that fills the channel from rest, which the bed's friction slows
/// from below: faster than its depth mean 2 m down and slower 19 m down. The
/// record may be given after the run.
#[test]
fn a_3d_run_scores_its_current_at_the_records_depth() {
    let dir = tempfile::tempdir().unwrap();
    let path = channel_with_a_current_meter(dir.path(), "depth_m = 20.0");
    let read = |overrides: &[String]| CaseFile::read(&path, overrides).unwrap();
    let report = read(&[]).run(&mut |_| {}).unwrap();
    let current = |s: &dgcom::case::StationSeries| {
        let run = s.current.clone().unwrap().run;
        let v = run.comparison.vs_observations.unwrap();
        println!("{}: {v:?}", run.level);
        assert_eq!(v.n, 7, "every 10 minutes of the hour");
        (run.level, v.bias[0])
    };
    let (level, upper) = current(&report.stations[0]);
    assert_eq!(level, dgcom::case::CurrentLevel::At(2.0));

    let files = || {
        [
            "current_skill.csv",
            "current_constituents.csv",
            "current_statistics.csv",
        ]
        .map(|f| std::fs::read_to_string(dir.path().join("out").join(f)).unwrap())
    };
    let ran = files();
    let again = read(&[]).score().unwrap();
    assert_eq!(files(), ran);
    assert_eq!(current(&again.stations[0]), (level, upper));

    let deep = read(&["output.station.0.current=\"deep.txt\"".to_string()])
        .score()
        .unwrap();
    let (_, lower) = current(&deep.stations[0]);
    let s = &report.stations[0];
    let mean = s.u_m_s.iter().sum::<f64>() / 7.0;
    println!("east: {upper:.4} m/s at 2 m, {lower:.4} at 19 m, depth mean {mean:.4}");
    assert!(mean > 0.05 && upper > 1.02 * mean && lower < 0.98 * mean);
}

/// Over two beds (`[bathymetry.slopes_3d] layers_only`) the current at a
/// record's depth is the layers', whose speed is the flow's times the ratio of
/// the two depths. The run says so, with the ratio, and `dgcom score` again.
#[test]
fn a_current_scored_over_two_beds_is_said_to_be_the_layers() {
    let dir = tempfile::tempdir().unwrap();
    // 60 m at the mouth to 10 m at the head, more than the bound's 5 % within
    // an element: the layers' bed is not the flow's
    let bed = "ramp = { from_m = [0.0, 0.0], to_m = [10000.0, 0.0], depth_m = [60.0, 10.0] }\n\
               slopes_3d = { r_max = 0.05, free_depth_m = 5.0, layers_only = true }";
    let path = channel_with_a_current_meter(dir.path(), bed);
    let read = || CaseFile::read(&path, &[]).unwrap();
    let said = |notes: &[String]| -> f64 {
        let says = "(bathymetry.slopes_3d.layers_only): the current scored is the layers', about ";
        let note = notes.iter().find(|n| n.contains(says));
        let note = note.unwrap_or_else(|| panic!("{notes:?}"));
        let (_, ratio) = note.split_once(says).unwrap();
        ratio.split(' ').next().unwrap().parse().unwrap()
    };
    let report = read().run(&mut |_| {}).unwrap();
    let ratio = said(&report.notes);
    let s = &report.stations[0];
    let scored = s.current.as_ref().unwrap().run.comparison.clone();
    let layer = scored.vs_observations.unwrap().bias[0];
    let mean = s.u_m_s.iter().sum::<f64>() / s.u_m_s.len() as f64;
    println!("east: {layer:.4} m/s 2 m down, {mean:.4} the flow's depth mean, ratio {ratio}");
    assert!((ratio - 1.0).abs() > 0.05, "the beds are apart: {ratio}");
    // (2 m down the bed's friction leaves it up to a few % faster)
    let of_the_ratio = layer / (ratio * mean);
    assert!((1.0..1.1).contains(&of_the_ratio), "{of_the_ratio}");
    assert_eq!(said(&read().score().unwrap().notes), ratio);
}

/// A parent wave model's H_s at its points is linear in time between its
/// records and held beyond them.
#[test]
fn a_parent_wave_models_hs_is_linear_in_time() {
    let parent = dgcom::case::ParentWavePoints {
        lon_lat: vec![[8.0, 63.0], [8.1, 63.0]],
        positions: vec![[0.0, 0.0], [1000.0, 0.0]],
        times: vec![0.0, 3600.0, 7200.0],
        // [time][point]
        hs: vec![1.0, 2.0, 3.0, 2.0, 1.0, 4.0],
    };
    assert_eq!(parent.hs_at(0, -100.0), 1.0);
    assert_eq!(parent.hs_at(0, 1800.0), 2.0);
    assert_eq!(parent.hs_at(1, 1800.0), 2.0);
    assert_eq!(parent.hs_at(1, 5400.0), 3.0);
    assert_eq!(parent.hs_at(0, 9000.0), 1.0);
}

/// A swell through the open end of a deep channel, coupled to the run: a
/// JONSWAP sea of 1 m, 8 s from the west fills the 30 m channel, 6 km long
/// and 10 km wide, at the start and comes in through the boundary. Without
/// wind, in water about as deep as a third of its wavelength, the sea keeps
/// its height: a station mid-channel reads H_s 0.98 m after the hour, T_p
/// 7.9 s, from 270°. The coupled run stays near rest, and the snapshots
/// carry the sea state.
///
/// The channel is wide because its side walls take the waves that run into
/// them, as a coast does: 2 km wide, the spread sea fell to 0.68 m mid-way
/// and 0.66 m at the head (2026-11-08), while the largest H_s, at the
/// boundary, stayed 1.0 m.
#[test]
fn a_swell_through_a_deep_channel_keeps_its_height() {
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
        y_m = [-4000.0, 6000.0]
        nx = 12
        ny = 20
        west = "open"

        [bathymetry]
        depth_m = 30.0

        [physics]
        friction = { manning = 0.025 }

        [[boundary]]
        tag = "open"
        still = {}

        [waves]
        exchange_minutes = 10.0
        frequencies = 12
        directions = 12
        [waves.sea]
        hs_m = 1.0
        tp_s = 8.0
        from_deg = 270.0

        [output]
        directory = "out"
        interval_minutes = 10.0

        [[output.station]]
        name = "mid"
        x_m = 3000.0
        y_m = 1000.0
        "#,
    )
    .unwrap();
    let file = CaseFile::read(&path, &[]).unwrap();
    let mut hs = Vec::new();
    let mut speed = 0.0_f64;
    let report = file
        .run(&mut |p| {
            hs.push(p.max_hs.unwrap());
            speed = speed.max(p.max_speed);
        })
        .unwrap();
    println!(
        "swell, 1 h: largest H_s {:?} m, |ū| ≤ {speed:.2e} m/s; {:?}",
        hs, report.notes
    );
    assert_eq!(hs.len(), 7, "0 to 60 min");
    assert!(
        hs.iter().all(|&h| (0.9..=1.02).contains(&h)),
        "the swell keeps its height: {hs:?}"
    );
    assert!(speed < 0.05, "the run stays near rest: {speed}");
    assert!(report.notes.iter().any(|n| n.contains("6 exchanges")));
    let mut snapshot =
        dgcom::io::SnapshotReader::open(dir.path().join("out").join("case.dgsnap")).unwrap();
    let frame = snapshot.read_frame(6).unwrap();
    assert_eq!(frame.surface.len(), 7, "the sea state's fields");
    let hs_field = &frame.surface[0];
    let largest = hs_field.iter().fold(0.0_f32, |m, &h| m.max(h));
    assert!(
        (largest as f64 - hs[6]).abs() < 1e-6,
        "{largest} against {}",
        hs[6]
    );

    // The station's sea state, in its series and its CSV
    let mid = &report.stations[0];
    println!(
        "mid: H_s {:?} m, T_p {:?} s, from {:?}°",
        mid.hs_m, mid.tp_s, mid.wave_from_deg
    );
    assert_eq!(mid.hs_m.len(), 7);
    assert!(
        mid.hs_m.iter().all(|h| (0.97..=1.01).contains(h)),
        "{:?}",
        mid.hs_m
    );
    assert!(
        mid.tp_s.iter().all(|t| (t - 8.0).abs() < 0.2),
        "{:?}",
        mid.tp_s
    );
    assert!(
        mid.wave_from_deg.iter().all(|d| (d - 270.0).abs() < 0.5),
        "{:?}",
        mid.wave_from_deg
    );
    let csv = std::fs::read_to_string(dir.path().join("out").join("stations.csv")).unwrap();
    assert!(csv.starts_with("station,time_s,eta_m,u_m_s,v_m_s,depth_m,hs_m,tp_s,wave_from_deg\n"));
    assert_eq!(csv.lines().nth(1).unwrap().split(',').count(), 9);
}

/// A farm in a tidal channel: three cages of 25 m radius across the middle
/// of a placed 10 km channel, 20 m deep, with an M2 tide coming in at one
/// end and running out through still water at the other. Their drag slows
/// the current through the farm, and with `drag_share = 0` the run is the
/// channel's without a farm, value for value. The cages, from the run's
/// snapshot file, are zones of its particles beside one given by its
/// position on the globe.
#[test]
fn a_farms_cages_slow_the_current_through_it() {
    use dgcom::io::{CoordinateProjection, LocalProjection};
    let dir = tempfile::tempdir().unwrap();
    let projection = LocalProjection::new(ORIGIN.0, ORIGIN.1);
    let mut site = String::from("site 1 TEST\n");
    for y in [600.0, 1000.0, 1400.0] {
        let (lat, lon) = projection.xy_to_geo(5000.0, y);
        site += &format!("cage {lon} {lat} 25 15\n");
    }
    std::fs::write(dir.path().join("site.txt"), site).unwrap();
    let case = |farm: &str| {
        let text = format!(
            r#"
            [run]
            duration_hours = 3.0

            [mesh]
            origin = {{ lat = {}, lon = {} }}
            [mesh.rectangle]
            x_m = [0.0, 10000.0]
            y_m = [0.0, 2000.0]
            nx = 40
            ny = 8
            west = "open"
            east = "tidal"

            [bathymetry]
            depth_m = 20.0

            [physics]
            friction = {{ manning = 0.025 }}

            [[boundary]]
            tag = "open"
            [boundary.tide]
            ramp_hours = 1.0
            constituents = [{{ name = "M2", amplitude_m = 1.0 }}]

            [[boundary]]
            tag = "tidal"
            still = {{}}

            [output]
            directory = "out"
            interval_minutes = 10.0

            [[output.station]]
            name = "farm"
            x_m = 5000.0
            y_m = 1000.0

            {farm}
            "#,
            ORIGIN.0, ORIGIN.1
        );
        let path = dir.path().join("case.toml");
        std::fs::write(&path, text).unwrap();
        let file = CaseFile::read(&path, &[]).unwrap();
        let domain = file.build_domain().unwrap();
        let report = file.run_on(&domain, &mut |_| {}).unwrap();
        let particles = report.particles;
        let station = report.stations.into_iter().next().unwrap();
        (domain, station, particles)
    };
    let (_, open, _) = case("");
    let (_, none, _) = case("[farm]\nsite = \"site.txt\"\ndrag_share = 0.0");
    let (lat, lon) = projection.xy_to_geo(5500.0, 1000.0);
    let (domain, caged, particles) = case(&format!(
        "[farm]\nsite = \"site.txt\"\n\
         [particles]\ndiffusivity_m2_s = 0.1\nper_zone = 10\nstart_hours = 1.0\n\
         releases = 1\nseeds = 2\n\
         [[particles.zone]]\nname = \"neighbour\"\nlat = {lat}\nlon = {lon}\n\
         radius_m = 50.0\nrelease = false"
    ));
    let notes = &domain.notes;
    assert!(notes.iter().any(|n| n.contains("3 cages")), "{notes:?}");
    // The snapshot carries the cages, the station and the projection for the viewer
    let snapshot =
        dgcom::io::SnapshotReader::open(dir.path().join("out").join("case.dgsnap")).unwrap();
    let header = snapshot.header();
    // ... each with its still net's depth and drag
    let still = |cages: &[NetCage]| {
        let still = cages.iter().map(|c| {
            let circle = c.footprint.circle().unwrap();
            (circle, c.net_depth, c.still_drag_per_length())
        });
        still.collect::<Vec<_>>()
    };
    assert_eq!(still(&header.cages()), still(&domain.cages));
    assert_eq!(domain.cages.len(), 3);
    let particles = particles.expect("the case has particles");
    let names: Vec<&str> = particles.zones.iter().map(|z| z.name.as_str()).collect();
    assert_eq!(names, ["cage 1", "cage 2", "cage 3", "neighbour"]);
    assert_eq!(particles.particles.len(), 3 * 10 * 2);
    let at = [
        ([5000.0, 600.0], 25.0),
        ([5000.0, 1000.0], 25.0),
        ([5000.0, 1400.0], 25.0),
        ([5500.0, 1000.0], 50.0),
    ];
    for (zone, ([x, y], r)) in particles.zones.iter().zip(at) {
        let (center, radius) = zone.zone.footprint.circle().unwrap();
        assert!(
            (center[0] - x).hypot(center[1] - y) < 1.0 && radius == r,
            "{zone:?}"
        );
    }
    assert_eq!(header.metadata("station"), Some("farm,5000.0,1000.0"));
    assert_eq!(
        header.metadata("projection"),
        Some(format!("local,{},{}", ORIGIN.0, ORIGIN.1).as_str())
    );
    assert_eq!((&none.eta_m, &none.u_m_s), (&open.eta_m, &open.u_m_s));
    let mean_speed = |s: &StationSeries| {
        s.u_m_s
            .iter()
            .zip(&s.v_m_s)
            .map(|(u, v)| u.hypot(*v))
            .sum::<f64>()
            / s.u_m_s.len() as f64
    };
    let (slow, fast) = (mean_speed(&caged), mean_speed(&open));
    println!("farm: mean speed through it {slow:.4} m/s with the cages, {fast:.4} without");
    assert!(slow < 0.95 * fast, "{slow} against {fast}");
}

/// Amplitude and phase (rad) of the M2 fit to `s` from time `from` on.
fn m2_fit(s: &StationSeries, from: f64) -> (f64, f64) {
    let omega = 2.0 * PI / constituent_period("M2").unwrap();
    // Least squares for η = a cos ωt + b sin ωt + c
    let mut m = [[0.0; 3]; 3];
    let mut r = [0.0; 3];
    for (&t, &eta) in s.time_s.iter().zip(&s.eta_m).filter(|(t, _)| **t >= from) {
        let basis = [(omega * t).cos(), (omega * t).sin(), 1.0];
        for i in 0..3 {
            r[i] += basis[i] * eta;
            for j in 0..3 {
                m[i][j] += basis[i] * basis[j];
            }
        }
    }
    // Gaussian elimination on the 3 × 3 normal equations
    for p in 0..3 {
        for row in p + 1..3 {
            let f = m[row][p] / m[p][p];
            for col in p..3 {
                m[row][col] -= f * m[p][col];
            }
            r[row] -= f * r[p];
        }
    }
    let mut x = [0.0; 3];
    for p in (0..3).rev() {
        let tail: f64 = (p + 1..3).map(|c| m[p][c] * x[c]).sum();
        x[p] = (r[p] - tail) / m[p][p];
    }
    (x[0].hypot(x[1]), x[1].atan2(x[0]))
}

/// The M2 amplitude at the mouth and the head station, and their phase
/// difference (degrees), of a tide of `amplitude` forced with
/// `boundary.velocity = velocity` into a frictionless channel `length` long
/// and `depth` deep, closed at its head.
fn standing_wave(
    velocity: &str,
    length: f64,
    depth: f64,
    amplitude: f64,
    x: [f64; 2],
) -> (f64, f64, f64) {
    let dir = tempfile::tempdir().unwrap();
    let text = format!(
        r#"
        [run]
        duration_hours = 62.0

        [mesh.rectangle]
        x_m = [0.0, {length}]
        y_m = [0.0, 2000.0]
        nx = 30
        ny = 1
        west = "open"

        [bathymetry]
        depth_m = {depth}

        [physics]
        wetting_drying = false

        [[boundary]]
        tag = "open"
        velocity = "{velocity}"
        tide = {{ constituents = [{{ name = "M2", amplitude_m = {amplitude} }}], ramp_hours = 3.0 }}

        [output]
        directory = {dir:?}
        interval_minutes = 20.0
        snapshot = false

        [[output.station]]
        name = "mouth"
        x_m = {x0}
        y_m = 1000.0

        [[output.station]]
        name = "head"
        x_m = {x1}
        y_m = 1000.0
        "#,
        dir = dir.path().display().to_string(),
        x0 = x[0],
        x1 = x[1],
    );
    let case = Case::parse(&text, false, &[]).unwrap();
    case.validate().unwrap();
    let file = CaseFile {
        case,
        base_dir: dir.path().to_path_buf(),
    };
    let report = file.run(&mut |_| {}).unwrap();
    // The last two M2 periods, after five of spin-up
    let from = 62.0 * 3600.0 - 2.0 * constituent_period("M2").unwrap();
    let (a_mouth, phase_mouth) = m2_fit(&report.stations[0], from);
    let (a_head, phase_head) = m2_fit(&report.stations[1], from);
    (a_mouth, a_head, (phase_head - phase_mouth).to_degrees())
}

/// Linear theory: a wave entering at amplitude `a_in` and reflected at the
/// head stands as `2 a_in cos k(L − x)`; the at-rest boundary admits half
/// the given amplitude (`a_in = A/2`), the incoming-wave one all of it.
#[test]
fn a_tide_through_a_case_boundary_forms_the_standing_wave_of_theory() {
    let (length, depth, amplitude) = (60_000.0, 10.0, 0.1);
    let x = [3_000.0, 59_000.0];
    let k = 2.0 * PI / constituent_period("M2").unwrap() / (9.81_f64 * depth).sqrt();
    let shape = |x: f64| (k * (length - x)).cos();
    for (velocity, a_in) in [("at_rest", 0.5 * amplitude), ("incoming_wave", amplitude)] {
        let (a_mouth, a_head, lag) = standing_wave(velocity, length, depth, amplitude, x);
        let (mouth, head) = (2.0 * a_in * shape(x[0]), 2.0 * a_in * shape(x[1]));
        println!(
            "standing wave, {velocity}: mouth {a_mouth:.4} m (theory {mouth:.4}), \
             head {a_head:.4} m (theory {head:.4}), phase difference {lag:.2}°"
        );
        for (model, theory) in [(a_mouth, mouth), (a_head, head)] {
            assert!(
                (model / theory - 1.0).abs() < 0.02,
                "{velocity}: {model} m against {theory} m"
            );
        }
        assert!(lag.abs() < 3.0, "{velocity}: head and mouth {lag}° apart");
    }
}

/// The example with `edit` applied to its text, as a case file in `dir`.
fn edited_example(dir: &Path, edit: impl Fn(String) -> String) -> Result<CaseFile, CaseError> {
    let text = edit(std::fs::read_to_string(EXAMPLE).unwrap());
    let path = dir.join("case.toml");
    std::fs::write(&path, text).unwrap();
    CaseFile::read(&path, &[])
}

#[test]
fn open_faces_without_a_boundary_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let file = edited_example(dir.path(), |t| {
        t.replace("west = \"open\"", "west = \"open\"\nnorth = \"tidal\"")
    })
    .unwrap();
    let err = file.build_domain().err().unwrap().to_string();
    assert!(
        err.contains("Tidal") && err.contains("[[boundary]]"),
        "{err}"
    );
}

#[test]
fn a_boundary_for_faces_the_mesh_lacks_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let file = edited_example(dir.path(), |t| {
        format!(
            "{t}
[[boundary]]
tag = \"river\"
still = {{}}
"
        )
    })
    .unwrap();
    let err = file.build_domain().err().unwrap().to_string();
    assert!(err.contains("river"), "{err}");
}

#[test]
fn a_station_outside_the_mesh_is_refused_before_the_run() {
    let dir = tempfile::tempdir().unwrap();
    let file = edited_example(dir.path(), |t| {
        t.replace("x_m = 34000.0", "x_m = 50000.0")
            .replace("duration_hours = 25.0", "duration_hours = 1000.0")
    })
    .unwrap();
    let err = file.run(&mut |_| {}).err().unwrap().to_string();
    assert!(err.contains("head") && err.contains("outside"), "{err}");
}

// ---------------------------------------------------------------------------
// Placed meshes and bed rasters
// ---------------------------------------------------------------------------

/// Write a geographic (EPSG:4326) Float32 GeoTIFF of `width` × `height`
/// pixels over `[west, south, east, north]`, pixel (row, col) holding
/// `elevation(lon, lat)` at its centre.
fn write_raster(
    path: &Path,
    [west, south, east, north]: [f64; 4],
    (width, height): (u32, u32),
    elevation: impl Fn(f64, f64) -> f64,
) {
    use tiff::encoder::{TiffEncoder, colortype::Gray32Float};
    use tiff::tags::Tag;
    let (dlon, dlat) = (
        (east - west) / f64::from(width),
        (north - south) / f64::from(height),
    );
    let data: Vec<f32> = (0..height)
        .flat_map(|row| (0..width).map(move |col| (row, col)))
        .map(|(row, col)| {
            let lon = west + (f64::from(col) + 0.5) * dlon;
            let lat = north - (f64::from(row) + 0.5) * dlat;
            elevation(lon, lat) as f32
        })
        .collect();
    let mut encoder = TiffEncoder::new(std::fs::File::create(path).unwrap()).unwrap();
    let mut image = encoder.new_image::<Gray32Float>(width, height).unwrap();
    let scale = [dlon, dlat, 0.0];
    let tiepoint = [0.0, 0.0, 0.0, west, north, 0.0];
    // Geographic model, PixelIsArea, WGS 84
    let keys: [u16; 16] = [1, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, 1, 2048, 0, 1, 4326];
    let e = image.encoder();
    e.write_tag(Tag::ModelPixelScaleTag, &scale[..]).unwrap();
    e.write_tag(Tag::ModelTiepointTag, &tiepoint[..]).unwrap();
    e.write_tag(Tag::GeoKeyDirectoryTag, &keys[..]).unwrap();
    image.write_data(&data).unwrap();
}

const BAY: [f64; 4] = [8.0, 63.5, 8.2, 63.6];

/// A bay over `BAY`: 20 m deep at its west side, shoaling eastwards to land
/// beyond 8.133°E (up to +10 m), with a round island near its middle.
fn bay_elevation(lon: f64, lat: f64) -> f64 {
    let island = ((lon - 8.07) * 0.445).hypot(lat - 63.55) < 0.006;
    if island {
        3.0
    } else {
        -20.0 + 30.0 * (lon - 8.0) / 0.2
    }
}

/// A case on the bay raster in `dir`, with `extra` appended.
fn bay_case(dir: &Path, extra: &str) -> Result<CaseFile, CaseError> {
    write_raster(&dir.join("bay.tif"), BAY, (60, 30), bay_elevation);
    let text = format!(
        r#"
        [run]
        duration_hours = 1.0

        [mesh.geographic]
        bbox = {BAY:?}
        nx = 12
        ny = 8

        [bathymetry.raster]
        file = "bay.tif"
        kind = "topobathy"
        sea_datum = "mean_sea_level"

        [physics]
        coriolis = "beta_plane"
        friction = {{ manning = 0.025 }}

        [[boundary]]
        tag = "open"
        still = {{}}

        [output]
        directory = "out"
        interval_minutes = 15.0

        [[output.station]]
        name = "bay"
        lon = 8.05
        lat = 63.53
        {extra}
        "#
    );
    let path = dir.join("case.toml");
    std::fs::write(&path, text).unwrap();
    CaseFile::read(&path, &[])
}

/// Largest speed and surface departure over a run's outputs.
fn rest_departure(file: &CaseFile) -> (f64, f64, usize) {
    let domain = file.build_domain().unwrap();
    let (mut speed, mut eta) = (0.0_f64, 0.0_f64);
    let report = file
        .run_on(&domain, &mut |p| {
            speed = speed.max(p.max_speed);
            eta = eta.max(p.eta_range.0.abs()).max(p.eta_range.1.abs());
        })
        .unwrap();
    assert!(report.stations[0].eta_m.iter().all(|e| e.abs() < 1e-9));
    (speed, eta, domain.mesh.n_elements)
}

/// A lake at rest over a raster bed with land, shores that are partly dry,
/// an island and open sides holds still water to round-off: the bed reaches
/// the nodes, the land is dropped and the coastline walled without upsetting
/// the well-balanced wet/dry scheme; with local time stepping too.
#[test]
fn a_placed_raster_bay_at_rest_stays_at_rest() {
    let dir = tempfile::tempdir().unwrap();
    let file = bay_case(dir.path(), "").unwrap();
    let domain = file.build_domain().unwrap();
    assert!(
        domain.mesh.n_elements < 12 * 8,
        "the land east of 8.133°E is dropped: {} elements",
        domain.mesh.n_elements
    );
    assert!(domain.bathymetry.max() > 0.0, "shore nodes on land remain");
    let (speed, eta, _) = rest_departure(&file);
    println!("bay at rest: |u| ≤ {speed:.2e} m/s, |η| ≤ {eta:.2e} m");
    assert!(speed < 1e-9 && eta < 1e-9, "|u| {speed}, |η| {eta}");

    let dir = tempfile::tempdir().unwrap();
    let file = bay_case(
        dir.path(),
        "\n[numerics]\nlocal_time_stepping_levels = 2\nintegrator = \"ssp_rk3\"\n",
    )
    .unwrap();
    let (speed, eta, _) = rest_departure(&file);
    println!("bay at rest, local time stepping: |u| ≤ {speed:.2e} m/s, |η| ≤ {eta:.2e} m");
    assert!(speed < 1e-9 && eta < 1e-9, "|u| {speed}, |η| {eta}");
}

/// `sea_datum` lowers a topobathy raster's sea to mean sea level: the deep
/// bed by exactly the offset, given or the case's lowest water, and the bay
/// still holds still water. The raster's coast stays, but a shore element's
/// projected bed mixes its sea and land pixels, so more of them have a node
/// below mean sea level and are kept.
///
/// Regression (P1.6): a case that left the datum out ran in a sea 1.4–1.7 m
/// too shallow without a word. A topobathy raster must state it; a
/// `"bathymetry"` raster's depths are below mean sea level already and
/// refuse the key.
#[test]
fn a_topobathy_sea_in_chart_datum_is_lowered_to_mean_sea_level() {
    let dir = tempfile::tempdir().unwrap();
    let plain = bay_case(dir.path(), "").unwrap().build_domain().unwrap();
    let path = dir.path().join("case.toml");
    let read = |sets: &[&str]| {
        let sets: Vec<String> = sets.iter().map(|s| s.to_string()).collect();
        CaseFile::read(&path, &sets)
    };
    let below = "bathymetry.raster.sea_datum={ below_mean_m = 1.5 }";
    let lowest = "bathymetry.raster.sea_datum=lowest_water";
    let levels = "bathymetry.water_levels_m=[-1.5, 2.0]";
    for sets in [&[below][..], &[lowest, levels]] {
        let file = read(sets).unwrap();
        let lowered = file.build_domain().unwrap();
        println!(
            "elements kept: {} plain, {} lowered",
            plain.mesh.n_elements, lowered.mesh.n_elements
        );
        assert!(lowered.mesh.n_elements >= plain.mesh.n_elements);
        assert!(
            (lowered.bathymetry.min() - (plain.bathymetry.min() - 1.5)).abs() < 1e-9,
            "{} against {}",
            lowered.bathymetry.min(),
            plain.bathymetry.min()
        );
        assert!(
            lowered
                .notes
                .iter()
                .any(|n| n.starts_with("sea part lowered by 1.5 m")),
            "{:?}",
            lowered.notes
        );
        let (speed, eta, _) = rest_departure(&file);
        assert!(speed < 1e-9 && eta < 1e-9, "|u| {speed}, |η| {eta}");
    }

    let refused = |sets: &[&str]| read(sets).err().unwrap().to_string();
    // No level and no tide to take the lowest water from
    let err = refused(&[lowest]);
    assert!(err.contains("bathymetry.raster.sea_datum makes"), "{err}");
    let err = refused(&["bathymetry.raster.sea_datum={ below_mean_m = -1.5 }"]);
    assert!(err.contains("below mean sea level (m, ≥ 0)"), "{err}");
    let err = refused(&["bathymetry.raster.kind=bathymetry"]);
    assert!(
        err.contains("sea_datum is for a \"topobathy\" raster"),
        "{err}"
    );
    let text = std::fs::read_to_string(&path).unwrap();
    std::fs::write(&path, text.replace("sea_datum = \"mean_sea_level\"\n", "")).unwrap();
    let err = refused(&[]);
    assert!(
        err.contains("bathymetry.raster.sea_datum is needed"),
        "{err}"
    );
}

/// `[bathymetry.raster.fine_land]`: a finer model of the land whose coast
/// lies east of the bay's (8.16°E against 8.133) opens water where the bay's
/// raster has land, and the bay stays at rest; it is for a "topobathy"
/// raster only (the values: `io::bed_raster`'s unit tests).
#[test]
fn a_fine_land_model_moves_the_coast_and_the_bay_stays_at_rest() {
    let dir = tempfile::tempdir().unwrap();
    let plain = bay_case(dir.path(), "").unwrap().build_domain().unwrap();
    // Lidar land east of 8.16°E (a flat 0 over the sea) over the bay's south
    write_raster(
        &dir.path().join("fine.tif"),
        [8.08, 63.5, 8.2, 63.56],
        (120, 60),
        |lon, _| if lon > 8.16 { 2.0 } else { 0.0 },
    );
    let extra = "[bathymetry.raster.fine_land]\nfile = \"fine.tif\"";
    let file = bay_case(dir.path(), extra).unwrap();
    let fine = file.build_domain().unwrap();
    assert!(
        fine.notes.iter().any(|n| n.starts_with("fine land")),
        "{:?}",
        fine.notes
    );
    assert!(
        fine.mesh.n_elements > plain.mesh.n_elements,
        "water east of the bay's coast: {} elements against {}",
        fine.mesh.n_elements,
        plain.mesh.n_elements
    );
    let (speed, eta, _) = rest_departure(&file);
    assert!(speed < 1e-9 && eta < 1e-9, "|u| {speed}, |η| {eta}");

    let path = dir.path().join("case.toml");
    std::fs::write(
        &path,
        std::fs::read_to_string(&path)
            .unwrap()
            .replace("kind = \"topobathy\"", "kind = \"bathymetry\"")
            .replace("sea_datum = \"mean_sea_level\"\n", ""),
    )
    .unwrap();
    let err = CaseFile::read(&path, &[]).err().unwrap().to_string();
    assert!(
        err.contains("fine_land is for a \"topobathy\" raster"),
        "{err}"
    );
}

/// `[bathymetry.raster.soundings]` deepens the bay near a station that
/// measures 30 m where the raster has 15.5, the bay still holds still
/// water, and a station is never exact: `noise_m` must be positive.
#[test]
fn soundings_correct_a_raster_bed_and_it_stays_at_rest() {
    let dir = tempfile::tempdir().unwrap();
    let plain = bay_case(dir.path(), "").unwrap().build_domain().unwrap();
    std::fs::write(
        dir.path().join("survey.csv"),
        "# one station, and one on the island\nlon,lat,depth_m\n8.03,63.57,30\n8.07,63.55,40\n",
    )
    .unwrap();
    // ... in two files, each with its own columns
    std::fs::write(
        dir.path().join("chart.csv"),
        "kind,depth_m,lat,lon\nshoal,12,60.0,8.03\n",
    )
    .unwrap();
    let table = "\n[bathymetry.raster.soundings]\nfiles = [\"survey.csv\", \"chart.csv\"]\n\
                 range_m = 1500\nnoise_m = 1\n";
    let file = bay_case(dir.path(), table).unwrap();
    let sounded = file.build_domain().unwrap();
    println!(
        "deepest bed: {:.2} m plain, {:.2} m sounded",
        plain.bathymetry.min(),
        sounded.bathymetry.min()
    );
    assert!(sounded.bathymetry.min() < plain.bathymetry.min() - 3.0);
    let note = sounded
        .notes
        .iter()
        .find(|n| n.starts_with("soundings "))
        .unwrap_or_else(|| panic!("{:?}", sounded.notes));
    println!("{note}");
    assert!(
        note.contains("1 of 3 stations on the raster's sea (1 off it, 1 on its land)")
            && note.contains("depth +14.5 m"),
        "{note}"
    );
    // The bed says how far it is from each file's stations, as the raster
    // lies on the mesh and as the run steps on it: the station's 30 m is
    // finer than the 1.2 km elements, and nothing treats this bed
    let at = |what: &str, file: &str| {
        let line = sounded
            .notes
            .iter()
            .find(|n| n.starts_with(what) && n.contains(file))
            .unwrap_or_else(|| panic!("{:?}", sounded.notes));
        println!("{line}");
        line.split_once("stations").unwrap().1.to_string()
    };
    let survey = at("the raster on the mesh", "survey.csv");
    assert!(survey.contains("(0 off it, 1 on its land)"), "{survey}");
    assert_eq!(survey, at("the run's bed", "survey.csv"));
    assert!(at("the run's bed", "chart.csv").contains("(1 off it, 0 on its land)"));
    let (speed, eta, _) = rest_departure(&file);
    assert!(speed < 1e-9 && eta < 1e-9, "|u| {speed}, |η| {eta}");

    let path = dir.path().join("case.toml");
    let err = CaseFile::read(&path, &["bathymetry.raster.soundings.noise_m=0".into()])
        .err()
        .unwrap()
        .to_string();
    assert!(err.contains("noise_m must be positive"), "{err}");
}

#[test]
fn a_raster_that_misses_the_mesh_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let file = bay_case(dir.path(), "").unwrap();
    // The same raster, somewhere else
    write_raster(
        &dir.path().join("bay.tif"),
        [10.0, 60.0, 10.2, 60.1],
        (60, 30),
        bay_elevation,
    );
    let err = file.build_domain().err().unwrap().to_string();
    assert!(err.contains("covers"), "{err}");
}

#[test]
fn a_station_on_dropped_land_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let file = bay_case(
        dir.path(),
        "\n[[output.station]]\nname = \"inland\"\nlon = 8.19\nlat = 63.55\n",
    )
    .unwrap();
    let err = file.run(&mut |_| {}).err().unwrap().to_string();
    assert!(err.contains("inland") && err.contains("dropped"), "{err}");
}

/// A gauge on a quay is on land in the mesh: it samples the nearest element
/// in open water (at least 3 m deep), whose surface is the water's, and
/// with `open_water_depth_m = 0` it is refused where it is.
#[test]
fn a_gauge_on_land_beside_the_water_is_moved_into_open_water() {
    let quay = "\n[[output.station]]\nname = \"quay\"\nlon = 8.14\nlat = 63.53\n";
    let dir = tempfile::tempdir().unwrap();
    let file = bay_case(dir.path(), quay).unwrap();
    let domain = file.build_domain().unwrap();
    let moved = &domain.stations[1];
    println!(
        "quay: surface sampled {:.0} m from its position, current {:.0} m",
        moved.level_offset_m, moved.current_offset_m
    );
    assert!(
        moved.level_offset_m > 1000.0 && moved.level_offset_m < 3000.0,
        "{}",
        moved.level_offset_m
    );
    // The current is where the bed is 3 m deep, no farther than the nearest
    // element that deep everywhere
    assert!(
        moved.current_offset_m > 0.0 && moved.current_offset_m <= moved.level_offset_m,
        "{}",
        moved.current_offset_m
    );
    let current_bed = moved
        .current
        .evaluate(domain.bathymetry.element(moved.current.element()));
    assert!(current_bed <= -3.0, "{current_bed}");
    let bay = &domain.stations[0];
    assert_eq!(
        (bay.level_offset_m, bay.current_offset_m),
        (0.0, 0.0),
        "the bay's is in open water"
    );
    assert!(
        domain.notes.iter().any(|n| n.contains("\"quay\" sampled")),
        "{:?}",
        domain.notes
    );
    let report = file.run_on(&domain, &mut |_| {}).unwrap();
    assert!(report.stations[1].eta_m.iter().all(|e| e.abs() < 1e-9));
    assert!(report.stations[1].depth_m.iter().all(|&h| h >= 3.0 - 1e-6));
    // Where each station sampled, with the offset and the bed's depth
    let points = std::fs::read_to_string(file.output_dir().join("station_points.csv")).unwrap();
    let rows: Vec<Vec<&str>> = points
        .lines()
        .skip(1)
        .map(|l| l.split(',').collect())
        .collect();
    assert_eq!(rows.len(), 4, "{points}");
    let quay_current = rows
        .iter()
        .find(|r| r[0] == "quay" && r[1] == "current")
        .unwrap();
    let offset: f64 = quay_current[6].parse().unwrap();
    let depth: f64 = quay_current[7].parse().unwrap();
    assert!(
        (offset - moved.current_offset_m).abs() < 0.01 && depth >= 3.0 - 1e-3,
        "{points}"
    );

    let dir = tempfile::tempdir().unwrap();
    let file = bay_case(dir.path(), &format!("{quay}open_water_depth_m = 0\n")).unwrap();
    let err = file.build_domain().err().unwrap().to_string();
    assert!(err.contains("quay") && err.contains("dropped"), "{err}");
}

// ---------------------------------------------------------------------------
// Tidal atlases
// ---------------------------------------------------------------------------

/// Where the placed channels below lie: x = y = 0 here.
const ORIGIN: (f64, f64) = (63.7, 8.5);

/// An atlas of the level only, with `constituents` (name, amplitude, lag)
/// at points (x, y) of the placed mesh.
fn write_atlas(path: &Path, points: &[(f64, f64)], constituents: &[(&str, f64, f64)]) {
    use dgcom::io::{CoordinateProjection, LocalProjection};
    let projection = LocalProjection::new(ORIGIN.0, ORIGIN.1);
    let mut text = String::from("# test atlas\n# lon lat depth name eta_amp eta_lag\n");
    for &(x, y) in points {
        let (lat, lon) = projection.xy_to_geo(x, y);
        for (name, amp, lag) in constituents {
            text += &format!("{lon:.8} {lat:.8} 10.0 {name} {amp} {lag}\n");
        }
    }
    std::fs::write(path, text).unwrap();
}

/// A placed channel 30 km long, 2 km wide and 10 m deep, open at its west
/// end, with the given boundary entry; its stations' records over 6 h.
fn placed_channel(dir: &Path, boundary: &str) -> Result<Vec<StationSeries>, CaseError> {
    Ok(placed_channel_case(dir, boundary)?
        .run(&mut |_| {})?
        .stations)
}

/// The case of `placed_channel`.
fn placed_channel_case(dir: &Path, boundary: &str) -> Result<CaseFile, CaseError> {
    let text = format!(
        r#"
        [run]
        start = "2025-06-15T00:00:00Z"
        duration_hours = 6.0

        [mesh]
        origin = {{ lat = {}, lon = {} }}

        [mesh.rectangle]
        x_m = [0.0, 30000.0]
        y_m = [0.0, 2000.0]
        nx = 15
        ny = 1
        west = "open"

        [bathymetry]
        depth_m = 10.0

        [[boundary]]
        tag = "open"
        {boundary}

        [output]
        directory = "out"
        interval_minutes = 30.0
        snapshot = false

        [[output.station]]
        name = "mouth"
        x_m = 1000.0
        y_m = 1000.0

        [[output.station]]
        name = "head"
        x_m = 29000.0
        y_m = 1000.0
        "#,
        ORIGIN.0, ORIGIN.1
    );
    let path = dir.join("case.toml");
    std::fs::write(&path, text).unwrap();
    CaseFile::read(&path, &[])
}

/// A domain knows the constituents its boundaries carry, which a station's
/// record is fitted with (`score_gauges`): a `tide`'s own, an atlas's, and
/// with `correction = "minors"` the six the correction adds. A gauge's fit
/// infers the minor semidiurnals whatever the run; the model's must only
/// where the run has them, or a month's N2 beats ±20 % in one of the two.
#[test]
fn a_domain_knows_the_constituents_its_boundaries_carry() {
    let carried = |boundary: &str, atlas: &[(&str, f64, f64)]| {
        let dir = tempfile::tempdir().unwrap();
        let points: Vec<(f64, f64)> = (0..=4).map(|i| (0.0, 500.0 * i as f64)).collect();
        write_atlas(&dir.path().join("atlas.txt"), &points, atlas);
        placed_channel_case(dir.path(), boundary)
            .unwrap()
            .build_domain()
            .unwrap()
            .tide_constituents
    };
    let majors = [
        ("M2", 0.3, 40.0),
        ("S2", 0.1, 75.0),
        ("N2", 0.06, 20.0),
        ("K1", 0.05, 200.0),
    ];
    assert_eq!(
        carried(
            "tide = { constituents = [{ name = \"m2\", amplitude_m = 0.3 }] }",
            &majors
        ),
        ["M2"]
    );
    assert_eq!(
        carried("atlas = { file = \"atlas.txt\" }", &majors),
        ["M2", "S2", "N2", "K1"]
    );
    let with_minors = carried(
        "atlas = { file = \"atlas.txt\", correction = \"minors\" }",
        &majors,
    );
    assert_eq!(
        with_minors,
        [
            "M2", "S2", "N2", "K1", "2N2", "MU2", "NU2", "LDA2", "L2", "T2"
        ]
    );
    // In the order a record is fitted in, with the overtides a model makes
    assert_eq!(
        dgcom::analysis::HarmonicAnalysis::station_candidates(&with_minors),
        [
            "M2", "S2", "K1", "N2", "M4", "MS4", "MN4", "M6", "NU2", "MU2", "2N2", "L2", "LDA2",
            "T2"
        ]
    );
}

/// An atlas holding one tide at every point gives the boundary the same
/// tide as `tide` with those constants: both are nodal-corrected from
/// `run.start`, with the lags as Greenwich lags.
#[test]
fn a_uniform_atlas_forces_the_same_tide_as_its_harmonic_constants() {
    let constituents = [("M2", 0.3, 40.0), ("S2", 0.1, 75.0), ("K1", 0.05, 200.0)];
    let dir = tempfile::tempdir().unwrap();
    let points: Vec<(f64, f64)> = (0..=4).map(|i| (0.0, 500.0 * i as f64)).collect();
    write_atlas(&dir.path().join("atlas.txt"), &points, &constituents);
    let atlas = placed_channel(dir.path(), "atlas = { file = \"atlas.txt\" }").unwrap();

    let dir = tempfile::tempdir().unwrap();
    let list: Vec<String> = constituents
        .iter()
        .map(|(n, a, g)| format!("{{ name = \"{n}\", amplitude_m = {a}, phase_deg = {g} }}"))
        .collect();
    let tide = placed_channel(
        dir.path(),
        &format!("tide = {{ constituents = [{}] }}", list.join(", ")),
    )
    .unwrap();

    let mut largest = 0.0_f64;
    for (a, t) in atlas.iter().zip(&tide) {
        for (ea, et) in a.eta_m.iter().zip(&t.eta_m) {
            largest = largest.max((ea - et).abs());
        }
    }
    let range = tide[1].eta_m.iter().fold(0.0_f64, |m, e| m.max(e.abs()));
    println!(
        "atlas against harmonic tide: largest difference {largest:.2e} m (|η| up to {range:.3} m)"
    );
    assert!(range > 0.1, "the tide reached the head: {range}");
    assert!(largest < 1e-9, "{largest} m");
}

/// Open faces farther than `coverage_m` from the atlas become walls, up to
/// `max_closed` of them; beyond, the case is refused.
#[test]
fn an_atlas_walls_the_open_faces_it_does_not_cover() {
    let dir = tempfile::tempdir().unwrap();
    // Points along the lower quarter of the mouth only
    let points: Vec<(f64, f64)> = (0..=2).map(|i| (0.0, 250.0 * i as f64)).collect();
    write_atlas(&dir.path().join("atlas.txt"), &points, &[("M2", 0.3, 40.0)]);
    let text = |max_closed: f64| {
        format!(
            r#"
            [run]
            start = "2025-06-15T00:00:00Z"
            duration_hours = 1.0

            [mesh]
            origin = {{ lat = {}, lon = {} }}

            [mesh.rectangle]
            x_m = [0.0, 8000.0]
            y_m = [0.0, 8000.0]
            nx = 4
            ny = 8
            west = "open"

            [bathymetry]
            depth_m = 10.0

            [[boundary]]
            tag = "open"
            atlas = {{ file = "atlas.txt", coverage_m = 1500.0, max_closed = {max_closed} }}
            "#,
            ORIGIN.0, ORIGIN.1
        )
    };
    let path = dir.path().join("case.toml");
    std::fs::write(&path, text(0.05)).unwrap();
    let err = CaseFile::read(&path, &[])
        .unwrap()
        .build_domain()
        .err()
        .unwrap();
    assert!(err.to_string().contains("max_closed"), "{err}");

    std::fs::write(&path, text(0.9)).unwrap();
    let domain = CaseFile::read(&path, &[]).unwrap().build_domain().unwrap();
    let open = (0..domain.mesh.n_elements)
        .flat_map(|k| (0..4).map(move |f| (k, f)))
        .filter(|&(k, f)| {
            domain
                .mesh
                .boundary_tag(dgcom::types::ElementIndex::new(k), f)
                == Some(dgcom::mesh::BoundaryTag::Open)
        })
        .count();
    // The faces of 1 km along the mouth whose nodes lie within 1.5 km of a
    // point at y ≤ 500 m: y ∈ [0, 2000] m
    assert_eq!(open, 2, "{:?}", domain.notes);
    // The share closed is by length
    assert!(
        domain
            .notes
            .iter()
            .any(|n| n.contains("6 of 8") && n.contains("(6.0 of 8.0 km, 75.0 %)")),
        "{:?}",
        domain.notes
    );
}

/// A year's hourly gauge record (2025) of M2 and S2 (amplitudes, lags) at
/// (x, y) of the placed mesh, in the format of `scripts/kartverket_gauge.sh`.
/// A year separates every constituent of the gauge fit but T2 from S2 (a
/// year and six hours), so the record has the T2 that the fit infers, and
/// none is inferred at a ratio the record lacks.
fn write_gauge(path: &Path, (x, y): (f64, f64), m2: (f64, f64), s2: (f64, f64)) {
    use dgcom::io::{CoordinateProjection, LocalProjection};
    use dgcom::time::ModelClock;
    let (lat, lon) = LocalProjection::new(ORIGIN.0, ORIGIN.1).xy_to_geo(x, y);
    // Greenwich lags need V₀ + u, which the clock gives
    let clock = ModelClock::parse("2025-01-01T00:00:00Z").unwrap();
    let mut text = format!(
        "# station: Test\n# id: TST\n# latitude: {lat}\n# longitude: {lon}\n# datum: MSL\n# units: m\n\
         # columns: datetime water_level(m)\n"
    );
    const DAYS: [u32; 12] = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    let t2 = dgcom::tides::AdmittanceInference::new("T2", "M2", "S2")
        .infer(m2, s2)
        .unwrap();
    for hour in 0..365 * 24 {
        let t = 3600.0 * f64::from(hour);
        let level: f64 = [("M2", m2), ("S2", s2), ("T2", t2)]
            .iter()
            .map(|&(name, (amp, lag))| {
                let drift = clock.nodal_drift(name).unwrap().at(t);
                let omega = 2.0 * PI / constituent_period(name).unwrap();
                drift.f * amp * (omega * t + drift.phase_offset_rad() - f64::to_radians(lag)).cos()
            })
            .sum();
        let (mut day, h) = (hour / 24, hour % 24);
        let mut month = 0;
        while day >= DAYS[month] {
            day -= DAYS[month];
            month += 1;
        }
        text += &format!(
            "2025-{:02}-{:02}T{h:02}:00:00Z {level:.5}\n",
            month + 1,
            day + 1
        );
    }
    std::fs::write(path, text).unwrap();
}

/// An atlas corrected at a gauge takes the gauge's M2 and S2 where its
/// source is the gauge's, and keeps its structure: the gain is the gauge's
/// constant over the source's.
#[test]
fn an_atlas_is_corrected_at_a_gauge() {
    let dir = tempfile::tempdir().unwrap();
    let mouth: Vec<(f64, f64)> = (0..=4).map(|i| (0.0, 500.0 * i as f64)).collect();
    // The boundary atlas and the source at the gauge, both from "the model":
    // M2 0.3 m, 40°; S2 0.1 m, 75°
    let model = [("M2", 0.3, 40.0), ("S2", 0.1, 75.0)];
    write_atlas(&dir.path().join("atlas.txt"), &mouth, &model);
    write_atlas(&dir.path().join("source.txt"), &[(5000.0, 1000.0)], &model);
    // The gauge sees M2 1.2× and 10° later, S2 0.9× and 5° earlier
    write_gauge(
        &dir.path().join("gauge.txt"),
        (5200.0, 1000.0),
        (0.36, 50.0),
        (0.09, 70.0),
    );
    let boundary = r#"[boundary.atlas]
        file = "atlas.txt"
        [boundary.atlas.gauge]
        record = "gauge.txt"
        source = "source.txt"
        gains = ["M2", "S2"]
        ratios = []"#;
    std::fs::write(dir.path().join("case.toml"), "").unwrap();
    // `placed_channel` runs it; read its notes from a domain build first
    let records = placed_channel(dir.path(), boundary).unwrap();
    let file = CaseFile::read(&dir.path().join("case.toml"), &[]).unwrap();
    let notes = file.build_domain().unwrap().notes.join("\n");
    println!("{notes}");
    // "M2 × 1.199, lag +10.0°": the gain and lag the domain's log records
    let gain = |name: &str| -> (f64, f64) {
        let rest = notes.split(&format!("{name} × ")).nth(1).expect(name);
        let (gain, rest) = rest.split_once(", lag ").unwrap();
        let lag = rest.split('°').next().unwrap();
        (gain.parse().unwrap(), lag.parse().unwrap())
    };
    // The fit's nodal treatment over the year costs about 0.1 %
    for (name, expected) in [("M2", (1.2, 10.0)), ("S2", (0.9, -5.0))] {
        let (g, lag) = gain(name);
        assert!(
            (g / expected.0 - 1.0).abs() < 0.003 && (lag - expected.1).abs() < 0.2,
            "{name}: × {g}, {lag}° against × {}, {}°",
            expected.0,
            expected.1
        );
    }
    assert!(records[1].eta_m.iter().any(|e| e.abs() > 0.2));

    // A source with no point near the gauge is refused
    write_atlas(&dir.path().join("source.txt"), &[(20000.0, 1000.0)], &model);
    let err = CaseFile::read(&dir.path().join("case.toml"), &[])
        .unwrap()
        .build_domain()
        .err()
        .unwrap();
    assert!(err.to_string().contains("no point within"), "{err}");
}

/// Every case file in `cases/` reads and validates in this build: a key
/// renamed or a rule added (P8.12's `water_levels_m`) must reach those that
/// need data no test has.
#[test]
fn the_shipped_cases_read() {
    let cases = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/cases"));
    let mut read = 0;
    for coast in std::fs::read_dir(cases).unwrap() {
        let coast = coast.unwrap().path();
        if !coast.is_dir() {
            continue;
        }
        for file in std::fs::read_dir(&coast).unwrap() {
            let file = file.unwrap().path();
            if file.extension().is_some_and(|e| e == "toml") {
                match CaseFile::read(&file, &[]) {
                    Ok(_) => {}
                    // It stops there in a build without NetCDF
                    Err(e)
                        if !cfg!(feature = "netcdf")
                            && e.to_string().contains("built with the `netcdf` feature") => {}
                    Err(e) => panic!("{}: {e}", file.display()),
                }
                read += 1;
            }
        }
    }
    assert!(read >= 20, "{read} case files in {}", cases.display());
}

// ---------------------------------------------------------------------------
// The bed treatments of a case: wall land, the 3D bed
// ---------------------------------------------------------------------------

/// A fjord over `BAY`, south to north: a 25 m shelf, a 60 m basin, a strip
/// of shore at +0.5 m (dry at mean sea level, wet at high water) and land
/// at +3 m with a dip to +0.5 m in it, a pond at high water.
fn fjord_elevation(lon: f64, lat: f64) -> f64 {
    let dip = ((lon - 8.1) / 0.012).hypot((lat - 63.585) / 0.006) < 1.0;
    match lat {
        _ if dip => 0.5,
        l if l < 63.53 => -25.0,
        l if l < 63.56 => -60.0,
        l if l < 63.57 => 0.5,
        _ => 3.0,
    }
}

/// A case on the fjord raster in `dir`, sampled at the nodes, its land
/// kept, with `bathymetry` appended to its `[bathymetry]`.
fn fjord_case(dir: &Path, bathymetry: &str) -> CaseFile {
    let bathymetry = &format!("water_levels_m = [-1.43, 2.0]\n{bathymetry}");
    let friction = "[physics]\nfriction = { manning = 0.025 }";
    raster_case(dir, fjord_elevation, bathymetry, friction)
}

/// A case on a raster of `elevation` over `BAY` in `dir`, sampled at the
/// nodes, its land kept, with `bathymetry` appended to its `[bathymetry]`
/// and `sections` (such as `[physics]` or `[three_d]`) to the file. Its tide
/// is ±1.4 m.
fn raster_case(
    dir: &Path,
    elevation: fn(f64, f64) -> f64,
    bathymetry: &str,
    sections: &str,
) -> CaseFile {
    write_raster(&dir.join("fjord.tif"), BAY, (200, 100), elevation);
    let text = format!(
        r#"
        [run]
        duration_hours = 1.0

        [mesh]
        drop_land = false
        [mesh.geographic]
        bbox = {BAY:?}
        nx = 12
        ny = 8

        [bathymetry]
        {bathymetry}
        [bathymetry.raster]
        file = "fjord.tif"
        kind = "topobathy"
        sea_datum = "mean_sea_level"
        sampling = "point"

        [[boundary]]
        tag = "open"
        [boundary.tide]
        constituents = [
            {{ name = "M2", amplitude_m = 1.0 }},
            {{ name = "S2", amplitude_m = 0.4 }},
        ]

        {sections}
        "#
    );
    let path = dir.join("case.toml");
    std::fs::write(&path, text).unwrap();
    CaseFile::read(&path, &[]).unwrap()
}

/// Regression (the refined Frøya mesh, 2026-11-09): a 3D run on a raster
/// bed takes `[bathymetry.slopes_3d]`'s defaults when the case leaves it
/// out, and reports how many elements its bed has over the σ-levels' slope
/// bound, with a warning when the bed was left as it is. Frøya's river case
/// left it out and resolved cliffs (a 1.1 m node beside 75–84 m ones) whose
/// σ-level currents reached 21 m/s and blew the run up, with nothing in the
/// log to say why; its plain r_x0 (0.97, and 0.90 treated) would not have
/// told the beds apart.
#[test]
fn a_3d_run_on_a_raster_bed_takes_the_3d_bed_by_default() {
    // A 2 m shelf against a 60 m basin: the bound allows max(19, R·2) =
    // 19 m beside the shelf, so the basin is 41 m too deep
    fn cliff(_lon: f64, lat: f64) -> f64 {
        match lat {
            l if l < 63.53 => -2.0,
            l if l < 63.57 => -60.0,
            _ => 3.0,
        }
    }
    let three_d = "[three_d]\nlevels = 6\nprofile = [[-6.0, 14.0, 32.0], [-14.0, 10.0, 34.0]]";
    let notes = |bathymetry: &str, sections: &str| {
        let dir = tempfile::tempdir().unwrap();
        raster_case(dir.path(), cliff, bathymetry, sections)
            .build_domain()
            .unwrap()
            .notes
    };
    let has = |notes: &[String], text: &str| notes.iter().any(|n| n.contains(text));
    let within = "3D bed: every element within the σ-levels' slope bound";
    let by_default = "3D bed: [bathymetry.slopes_3d]'s defaults";

    // Left out, a 3D run smooths the bed and says so
    let default = notes("", three_d);
    assert!(has(&default, by_default), "{default:?}");
    assert!(has(&default, "smoothed for 3D"), "{default:?}");
    assert!(has(&default, within), "{default:?}");
    // ... for the case's own tide
    assert!(
        has(&default, "made for water from -1.4 to +1.4 m, the tide's"),
        "{default:?}"
    );
    assert!(
        has(&default, "cliff shores raised to land (+1.4 m)")
            && has(&default, "tidal ponds between -1.4 and +1.4 m"),
        "{default:?}"
    );
    assert!(!has(&default, "warning: σ-levels"), "{default:?}");

    // Switched off, the bed is over the bound and the run is warned
    let steep = notes("slopes_3d = false", three_d);
    assert!(!has(&steep, "smoothed for 3D"), "{steep:?}");
    let report = steep
        .iter()
        .find(|n| n.starts_with("3D bed: "))
        .unwrap_or_else(|| panic!("no slope report: {steep:?}"));
    assert!(
        report.contains("elements over the σ-levels' slope bound"),
        "{report}"
    );
    assert!(report.contains("the largest 41.0 m too deep"), "{report}");
    assert!(
        has(
            &steep,
            "warning: σ-levels across these slopes drive spurious currents that can blow the run \
             up; leave out `slopes_3d = false`"
        ),
        "{steep:?}"
    );

    // Written out, the case's own bed, without the default's note
    let written = notes("[bathymetry.slopes_3d]", three_d);
    assert!(has(&written, within), "{written:?}");
    assert!(!has(&written, by_default), "{written:?}");

    // A 2D run is not a σ-level model: its bed is the raster's
    let flat = notes("", "");
    assert!(!has(&flat, "3D bed"), "{flat:?}");
    assert!(!has(&flat, "smoothed for 3D"), "{flat:?}");
}

/// `[bathymetry] keeps = "conveyance"` acts where the elements cannot hold
/// the raster and where `slopes_3d` bounds its slopes, and says what it cost.
#[test]
fn a_case_can_keep_its_beds_conveyance() {
    // Shoals and holes a third of an element wide, evenly about 20 m in the
    // logarithm of the depth (6–66 m): 20 m is what they carry as, 24 m
    // their mean depth. A 200 m deep south gives the slope bound work
    fn shoals(lon: f64, lat: f64) -> f64 {
        let [west, south, east, north] = BAY;
        let waves = |x: f64, n: f64| (std::f64::consts::TAU * n * x).sin();
        let (x, y) = (
            (lon - west) / (east - west),
            (lat - south) / (north - south),
        );
        let relief = (1.2 * waves(x, 36.0) * waves(y, 24.0)).exp();
        -relief * if y < 0.5 { 200.0 } else { 20.0 }
    }
    let domain = |bathymetry: &str| {
        let dir = tempfile::tempdir().unwrap();
        raster_case(dir.path(), shoals, bathymetry, "");
        let projected = ["bathymetry.raster.sampling=\"projected\"".to_string()];
        CaseFile::read(&dir.path().join("case.toml"), &projected)
            .unwrap()
            .build_domain()
            .unwrap()
    };
    // The mean depth, and that of ln h, over the elements within the shoals
    let shoal_water = |d: &Domain| {
        let n = d.ops.n_nodes;
        let depths: Vec<f64> = (0..d.mesh.n_elements)
            .filter(|k| k / 12 >= 6 && k / 12 < 8)
            .flat_map(|k| d.bathymetry.data[k * n..][..n].iter().map(|b| -b))
            .collect();
        depths.iter().sum::<f64>() / depths.len() as f64
    };
    let has = |d: &Domain, text: &str| d.notes.iter().any(|n| n.contains(text));

    let volume = domain("");
    let conveyance = domain("keeps = \"conveyance\"");
    let (v, c) = (shoal_water(&volume), shoal_water(&conveyance));
    println!("the shoals' depth: volume kept {v:.2} m, conveyance kept {c:.2} m");
    assert!((23.0..25.0).contains(&v), "{v}");
    assert!((19.0..22.0).contains(&c), "{c}");
    assert!(!has(&volume, "conveyance"), "{:?}", volume.notes);
    let says = "the raster's conveyance kept";
    assert!(has(&conveyance, says), "{:?}", conveyance.notes);

    // The slope bound by itself, without the cliffs and the ponds
    let slopes = "[bathymetry.slopes_3d]\nraise_cliffs = false\nfill_ponds = false";
    let volume_3d = domain(slopes);
    let conveyance_3d = domain(&format!("keeps = \"conveyance\"\n{slopes}"));
    let change = |before: &Domain, after: &Domain, f: fn(f64) -> f64| -> f64 {
        let total = |d: &Domain| -> f64 {
            let bed = d.bathymetry.data.iter().zip(&d.geom.mass);
            bed.map(|(b, m)| m * f(-b)).sum()
        };
        total(after) / total(before) - 1.0
    };
    let says = "their volume ×1.00, geometric mean depth ×1.";
    assert!(has(&volume_3d, says), "{:?}", volume_3d.notes);
    assert!(change(&volume, &volume_3d, |h| h).abs() < 1e-12);
    assert!(change(&volume, &volume_3d, f64::ln) > 0.05);
    let says = "the least within the bound";
    assert!(!has(&volume_3d, says), "{:?}", volume_3d.notes);
    assert!(has(&conveyance_3d, says), "{:?}", conveyance_3d.notes);
    println!(
        "conveyance kept, slopes bounded: volume {:+.3}, ln h {:+.3}",
        change(&conveyance, &conveyance_3d, |h| h),
        change(&conveyance, &conveyance_3d, f64::ln)
    );

    // On two beds the flow's (this 2D run's) keeps the raster's conveyance,
    // and the layers' the volume of that bed
    let two = domain(&format!(
        "keeps = \"conveyance\"\n{slopes}\nlayers_only = true"
    ));
    assert_eq!(two.bathymetry.data, conveyance.bathymetry.data);
    assert!(has(&two, "their volume ×1.00"), "{:?}", two.notes);
    assert!(!has(&two, "the least within the bound"), "{:?}", two.notes);
}

/// `[bathymetry.slopes_3d]` is the library's
/// element slopes, cliff shores and tidal ponds, in its order, each
/// followed by the isolated wet nodes raised, on the raster's bed.
#[test]
fn the_3d_bed_is_the_librarys_in_the_examples_order() {
    let dir = tempfile::tempdir().unwrap();
    let plain = fjord_case(dir.path(), "").build_domain().unwrap();
    let (mesh, ops, geom) = (&plain.mesh, &plain.ops, &plain.geom);
    let mut bed = (*plain.bathymetry).clone();
    let s = bed.smooth_element_slopes(
        mesh,
        ops,
        geom,
        dgcom::mesh::ElementSlopeBound::for_pycnocline(19.0),
        0.1,
        BedKeeps::Volume,
    );
    let c = bed.raise_cliff_shores(mesh, ops, geom, 20.0, 0.1, 2.0, 2.0);
    bed.raise_isolated_wet_nodes(mesh, ops, geom, 0.0);
    let p = bed.fill_tidal_ponds(mesh, ops, geom, -1.43, 2.0, ops.n_nodes);
    bed.raise_isolated_wet_nodes(mesh, ops, geom, 0.0);
    println!(
        "fjord: {} nodes smoothed, {} cliff shore nodes raised, {} ponds ({} nodes) filled",
        s.changed, c.nodes, p.ponds, p.nodes
    );
    assert!(
        s.changed > 0 && c.nodes > 0 && p.nodes > 0,
        "every step acts on the fjord"
    );

    let dir = tempfile::tempdir().unwrap();
    let treated = fjord_case(dir.path(), "[bathymetry.slopes_3d]")
        .build_domain()
        .unwrap();
    assert_eq!(treated.mesh.n_elements, mesh.n_elements);
    assert_eq!(treated.bathymetry.data, bed.data);
    for step in ["smoothed for 3D", "cliff shores", "tidal ponds"] {
        assert!(
            treated.notes.iter().any(|n| n.contains(step)),
            "{step}: {:?}",
            treated.notes
        );
    }

    // Each step can be left out
    let dir = tempfile::tempdir().unwrap();
    let smoothed = fjord_case(
        dir.path(),
        "[bathymetry.slopes_3d]\nraise_cliffs = false\nfill_ponds = false",
    )
    .build_domain()
    .unwrap();
    let mut only = (*plain.bathymetry).clone();
    only.smooth_element_slopes(
        mesh,
        ops,
        geom,
        dgcom::mesh::ElementSlopeBound::for_pycnocline(19.0),
        0.1,
        BedKeeps::Volume,
    );
    assert_eq!(smoothed.bathymetry.data, only.data);
}

/// `[bathymetry.slopes_3d] layers_only`: a 3D run's layers lie on the bed
/// they lie on without it, and their depth-mean flow on the raster's, with
/// the layers' shores and at least `flow_depth` of water elsewhere. A 2D run
/// of the case takes the flow's bed, and land is dropped from both alike.
#[test]
fn the_slope_bound_can_be_the_layers_only() {
    // The fjord with a rock 1 m under water on the shelf, at one node: a
    // resolved column, so the slope bound sinks it
    fn elevation(lon: f64, lat: f64) -> f64 {
        let rock = ((lon - 8.05) / 0.008).hypot((lat - 63.515) / 0.004) < 1.0;
        if rock {
            -1.0
        } else {
            fjord_elevation(lon, lat)
        }
    }
    let three_d = "[three_d]\nlevels = 4\nthin_depth_m = 0.5\n\
                   profile = [[-6.0, 14.0, 32.0], [-14.0, 10.0, 34.0]]";
    let domain = |bathymetry: &str, sections: &str, overrides: &[String]| {
        let dir = tempfile::tempdir().unwrap();
        raster_case(dir.path(), elevation, bathymetry, sections);
        CaseFile::read(&dir.path().join("case.toml"), overrides)
            .unwrap()
            .build_domain()
            .unwrap()
    };
    let bounded = "[bathymetry.slopes_3d]\nthin_depth_m = 0.5";
    let two_beds = format!("{bounded}\nlayers_only = true");
    let untreated = domain("slopes_3d = false", three_d, &[]);
    let one = domain(bounded, three_d, &[]);
    let two = domain(&two_beds, three_d, &[]);
    assert!(one.flow_bed.is_none() && untreated.flow_bed.is_none());
    assert_eq!(two.bathymetry.data, one.bathymetry.data, "the layers' bed");
    let own = two.flow_bed.as_ref().expect("a bed of the flow's own");
    // Two thin depths under the tide's lowest water
    let depth = 1.0 + 1.4;
    let (mut kept, mut lowered, mut shores) = (0, 0, 0);
    for ((&b, &layers), &raster) in own
        .data
        .iter()
        .zip(&one.bathymetry.data)
        .zip(&untreated.bathymetry.data)
    {
        if layers > -depth {
            assert_eq!(b, layers, "a shore of the layers");
            shores += 1;
        } else {
            assert_eq!(b, raster.min(-depth), "the raster's {raster} m");
            lowered += usize::from(raster > -depth);
            kept += usize::from(raster <= -depth && b != layers);
        }
    }
    println!("fjord: {kept} nodes keep the raster's bed, {lowered} lowered, {shores} shores");
    assert!(kept > 0 && lowered > 0 && shores > 0, "every rule acts");
    assert!(std::ptr::eq(two.depth_mean_bed().as_ref(), own.as_ref()));
    let says = "their depth-mean flow keeps the bed as it was before";
    assert!(
        two.notes.iter().any(|n| n.contains(says)),
        "{:?}",
        two.notes
    );

    // The 2D twin
    let twin = domain(&two_beds, "", &[]);
    assert!(twin.flow_bed.is_none());
    assert_eq!(twin.bathymetry.data, own.data, "the 2D run's bed");

    // Both beds on the elements that are left
    let dropped = domain(&two_beds, three_d, &["mesh.drop_land=true".to_string()]);
    let (n, nn) = (dropped.mesh.n_elements, dropped.ops.n_nodes);
    assert!(n < two.mesh.n_elements, "land is dropped");
    let wet = |bed: &dgcom::mesh::Bathymetry2D| -> Vec<f64> {
        let elements = bed.data.chunks(nn).zip(one.bathymetry.data.chunks(nn));
        elements
            .filter(|(_, layers)| layers.iter().any(|&b| b < 0.0))
            .flat_map(|(own, _)| own.to_vec())
            .collect()
    };
    assert_eq!(dropped.bathymetry.data, wet(&two.bathymetry));
    assert_eq!(dropped.flow_bed.unwrap().data, wet(own));
}

/// `lower_wall_land`: a channel whose
/// bed rises to +1 m at its north wall has the wall's land lowered to the
/// water beside it, before anything else is done to the bed.
#[test]
fn wall_land_is_lowered_to_the_water_beside_it() {
    let case = |extra: &str| {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("case.toml");
        std::fs::write(
            &path,
            format!(
                r#"
                [run]
                duration_hours = 1.0
                [mesh]
                drop_land = false
                [mesh.rectangle]
                x_m = [0.0, 4000.0]
                y_m = [0.0, 1000.0]
                nx = 4
                ny = 2
                [bathymetry]
                ramp = {{ from_m = [0.0, 0.0], to_m = [0.0, 1000.0], depth_m = [20.0, -1.0] }}
                {extra}
                "#
            ),
        )
        .unwrap();
        CaseFile::read(&path, &[]).unwrap().build_domain().unwrap()
    };
    let plain = case("");
    let lowered = case("lower_wall_land = true\nwater_levels_m = [-2.0, 2.0]");
    let mut bed = (*plain.bathymetry).clone();
    let w = bed.lower_wall_land(&plain.mesh, &plain.ops, &plain.geom, -2.0);
    assert!(w.changed > 0 && w.volume > 0.0, "{w:?}");
    assert_eq!(lowered.bathymetry.data, bed.data);
    assert!(
        lowered.bathymetry.max() < 0.0,
        "the wall's land is under water: {}",
        lowered.bathymetry.max()
    );
    assert!(
        lowered
            .notes
            .iter()
            .any(|n| n.contains("wall land lowered"))
    );
}

// ---------------------------------------------------------------------------
// Nesting in a parent model (NetCDF)
// ---------------------------------------------------------------------------

/// 2025-06-15 00:00 UTC, the placed channels' `run.start`, in Unix seconds.
#[cfg(feature = "netcdf")]
const START_UNIX: f64 = 1_749_945_600.0;

/// A parent model's output on a regular longitude/latitude grid over x in
/// `x_m` and y in [-10, 12] km of the placed mesh: hourly from `run.start`
/// for `hours`, ζ = `zeta(t)` (s after the start) and the current at rest
/// everywhere, `depth_m` deep.
#[cfg(feature = "netcdf")]
fn write_parent(path: &Path, x_m: [f64; 2], hours: usize, zeta: impl Fn(f64) -> f64, depth_m: f64) {
    use dgcom::io::{CoordinateProjection, LocalProjection};
    let projection = LocalProjection::new(ORIGIN.0, ORIGIN.1);
    let (lat0, lon0) = projection.xy_to_geo(x_m[0], -10_000.0);
    let (lat1, lon1) = projection.xy_to_geo(x_m[1], 12_000.0);
    let n = 12;
    let axis = |a: f64, b: f64| -> Vec<f64> {
        (0..n)
            .map(|i| a + (b - a) * i as f64 / (n - 1) as f64)
            .collect()
    };
    let mut file = netcdf::create(path).unwrap();
    file.add_dimension("time", hours + 1).unwrap();
    file.add_dimension("lat", n).unwrap();
    file.add_dimension("lon", n).unwrap();
    let mut var = file.add_variable::<f64>("lat", &["lat"]).unwrap();
    var.put_values(&axis(lat0, lat1), ..).unwrap();
    let mut var = file.add_variable::<f64>("lon", &["lon"]).unwrap();
    var.put_values(&axis(lon0, lon1), ..).unwrap();
    let mut var = file.add_variable::<f64>("time", &["time"]).unwrap();
    var.put_attribute("units", "seconds since 1970-01-01 00:00:00")
        .unwrap();
    let times: Vec<f64> = (0..=hours)
        .map(|h| START_UNIX + 3600.0 * h as f64)
        .collect();
    var.put_values(&times, ..).unwrap();
    let mut var = file.add_variable::<f32>("h", &["lat", "lon"]).unwrap();
    var.put_values(&vec![depth_m as f32; n * n], ..).unwrap();
    let field = |value: &dyn Fn(f64) -> f64| -> Vec<f32> {
        (0..=hours)
            .flat_map(|h| vec![value(3600.0 * h as f64) as f32; n * n])
            .collect()
    };
    let rest = |_: f64| 0.0;
    let fields: [(&str, &dyn Fn(f64) -> f64); 3] = [
        ("zeta", &zeta),
        ("ubar_eastward", &rest),
        ("vbar_northward", &rest),
    ];
    for (name, value) in fields {
        let mut var = file
            .add_variable::<f32>(name, &["time", "lat", "lon"])
            .unwrap();
        var.put_values(&field(value), ..).unwrap();
    }
}

/// A placed channel 10 km long, 2 km wide and 10 m deep, nested at its west
/// end with `nesting` (a `[boundary.nesting]` body), run for `hours`.
#[cfg(feature = "netcdf")]
fn nested_channel(dir: &Path, nesting: &str, hours: f64) -> CaseFile {
    let text = format!(
        r#"
        [run]
        start = "2025-06-15T00:00:00Z"
        duration_hours = {hours}

        [mesh]
        origin = {{ lat = {}, lon = {} }}

        [mesh.rectangle]
        x_m = [0.0, 10000.0]
        y_m = [0.0, 2000.0]
        nx = 10
        ny = 2
        west = "open"

        [bathymetry]
        depth_m = 10.0

        [physics]
        friction = {{ manning = 0.025 }}

        [[boundary]]
        tag = "open"
        [boundary.nesting]
        {nesting}

        [output]
        directory = "out"
        interval_minutes = 30.0
        snapshot = false

        [[output.station]]
        name = "head"
        x_m = 9500.0
        y_m = 1000.0
        "#,
        ORIGIN.0, ORIGIN.1
    );
    let path = dir.join("case.toml");
    std::fs::write(&path, text).unwrap();
    CaseFile::read(&path, &[]).unwrap()
}

/// The channel fills to the parent's level less its mean: `level_m`, else
/// minus the mean level `Z0` of the parent's atlas. Without either, the
/// parent's own mean needs a month of record, and a few hours are refused.
#[cfg(feature = "netcdf")]
#[test]
fn a_nested_channel_fills_to_its_parents_level_less_its_mean() {
    let dir = tempfile::tempdir().unwrap();
    write_parent(
        &dir.path().join("parent.nc"),
        [-10_000.0, 25_000.0],
        8,
        |_| 0.3,
        10.0,
    );
    let mouth: Vec<(f64, f64)> = (0..=4).map(|i| (0.0, 500.0 * i as f64)).collect();
    write_atlas(
        &dir.path().join("atlas.txt"),
        &mouth,
        &[("Z0", 0.1, 0.0), ("M2", 0.0, 0.0)],
    );
    // A slow ramp next to the channel's quarter-wave period (≈ 1.1 h)
    for datum in ["level_m = -0.1", "atlas = \"atlas.txt\""] {
        let file = nested_channel(
            dir.path(),
            &format!("file = \"parent.nc\"\nramp_hours = 2.0\n{datum}"),
            5.0,
        );
        let report = file.run(&mut |_| {}).unwrap();
        let head = &report.stations[0].eta_m;
        let last = head[head.len() - 1];
        println!("{datum}: η at the head {last:.4} m");
        assert!((last - 0.2).abs() < 0.01, "{datum}: η {last} m");
        let filled = report.volume_m3.1 - report.volume_m3.0;
        assert!(
            (filled / (0.2 * 10_000.0 * 2_000.0) - 1.0).abs() < 0.05,
            "{filled} m³"
        );
    }
    let err = nested_channel(dir.path(), "file = \"parent.nc\"", 1.0)
        .build_domain()
        .err()
        .unwrap();
    assert!(err.to_string().contains("days"), "{err}");
}

/// A nested run is scored against its parent as well as its gauge: the
/// parent's own ζ, and as the run was given it, which is the surface the
/// nesting puts at the boundary (its level taken off and its tide corrected
/// from theory). `dgcom score` finds the same, byte for byte, and scores the
/// gauge alone once the parent's file is gone.
///
/// The parent has a tide and no current, so a run leaves it by the current
/// that fills the channel: `u = ω a L/h` at the mouth of a channel of length
/// `L ≪ c/ω`, which the characteristic condition with the parent at rest
/// takes from the level as `u √(h/g) = a ω L/c`, a quarter period late. Under
/// 2 % of the tide in 3 km of 100 m, and 14 % in 10 km of 10 m: the score
/// against the parent tells the two apart, whatever the gauge says.
#[cfg(feature = "netcdf")]
#[test]
fn a_nested_run_is_scored_against_its_parent_and_its_parent_against_the_gauge() {
    use dgcom::analysis::{AnalysisError, ParentSurface, SkillScore};
    use dgcom::boundary::ParentSeries2D;

    let dir = tempfile::tempdir().unwrap();
    let hours = 14;
    let omega = 2.0 * PI / (12.420_601 * 3600.0);
    let m2 = |t: f64| (omega * t).cos();
    for (file, depth) in [("parent.nc", 100.0), ("shallow.nc", 10.0)] {
        let level = |t: f64| 0.3 + 0.4 * m2(t);
        write_parent(
            &dir.path().join(file),
            [-10_000.0, 25_000.0],
            hours,
            level,
            depth,
        );
    }
    let mouth: Vec<(f64, f64)> = (0..=4).map(|i| (0.0, 500.0 * i as f64)).collect();
    write_atlas(
        &dir.path().join("atlas.txt"),
        &mouth,
        &[
            ("Z0", 0.3, 0.0),
            ("M2", 0.4, 0.0),
            ("S2", 0.3, 20.0),
            ("N2", 0.1, 40.0),
            ("K1", 0.3, 60.0),
        ],
    );
    // The gauge reads the parent's tide 10 % larger, every 10 minutes
    let mut record = String::from("# station: head\n# longitude: 8.5\n# latitude: 63.5\n");
    for i in 0..=6 * hours {
        let t = 600.0 * i as f64;
        record += &format!("{} {}\n", START_UNIX + t, 0.44 * m2(t));
    }
    std::fs::write(dir.path().join("gauge.txt"), record).unwrap();
    // ... and a current meter beside it 3 cm/s east: the parent is at rest
    let mut record = String::from("# depth: 5\n");
    for i in 0..=6 * hours {
        record += &format!("{} 0.03 0\n", START_UNIX + 600.0 * i as f64);
    }
    std::fs::write(dir.path().join("current.txt"), record).unwrap();
    nested_channel(
        dir.path(),
        "file = \"parent.nc\"\nramp_hours = 2.0\nband_km = 1.0\n\
         atlas = \"atlas.txt\"\ncorrection = \"theory\"",
        hours as f64,
    );
    let read = |x: f64, extra: &[&str]| {
        let mut overrides = vec![
            "output.station.0.gauge=\"gauge.txt\"".to_string(),
            "output.station.0.current=\"current.txt\"".into(),
            "output.spinup_hours=4.0".into(),
            "output.interval_minutes=10.0".into(),
            format!("output.station.0.x_m={x:?}"),
        ];
        overrides.extend(extra.iter().map(|s| s.to_string()));
        CaseFile::read(&dir.path().join("case.toml"), &overrides).unwrap()
    };
    let deep = [
        "mesh.rectangle.x_m=[0.0, 3000.0]",
        "mesh.rectangle.nx=3",
        "bathymetry.depth_m=100.0",
    ];

    // At the boundary: what the nesting puts there, output by output
    let domain = read(0.0, &deep).build_domain().unwrap();
    let [own, forced] = domain.stations[0]
        .records
        .gauge
        .as_ref()
        .unwrap()
        .parents
        .as_slice()
    else {
        panic!("the parent's own surface and as forced");
    };
    assert_eq!(
        (own.surface, forced.surface),
        (ParentSurface::Own, ParentSurface::AsForced)
    );
    let (_, nest) = &domain.parents[0];
    let given = nest.slot_series(nest.slot_of(None, (0.0, 1000.0)));
    assert_eq!(forced.series().len(), given.len());
    let mut correction: f64 = 0.0;
    for ((ours, q), own) in forced
        .series()
        .values()
        .iter()
        .zip(given)
        .zip(own.series().values())
    {
        let theirs = f64::from(q[0]) + nest.reference_level();
        assert!((ours - theirs).abs() < 1e-6, "{ours} {theirs}");
        correction = correction.max((ours - (own - 0.3)).abs());
    }
    assert!(correction > 0.1, "the tide is corrected by {correction} m");

    // At the head: the run against both
    let score = |s: &Result<SkillScore, AnalysisError>| s.clone().unwrap();
    let run = |file: &CaseFile| {
        let report = file.run(&mut |_| {}).unwrap();
        let g = report.stations[0].gauge.as_ref().unwrap();
        let [own, forced] = g.parents.as_slice() else {
            panic!("two surfaces");
        };
        for p in [own, forced] {
            println!(
                "{}: vs gauge {:?}; run vs it {:?}",
                p.surface.name(),
                p.vs_observations,
                p.model_vs_parent
            );
        }
        (
            score(&own.vs_observations),
            score(&own.model_vs_parent),
            score(&forced.model_vs_parent),
        )
    };
    let file = read(2800.0, &deep);
    let (parent, from_own, from_forced) = run(&file);
    // Hours 4 to 14 every 10 minutes
    assert_eq!(parent.n, 61);
    let error: Vec<f64> = (24..=84).map(|i| -0.04 * m2(600.0 * i as f64)).collect();
    let mean = error.iter().sum::<f64>() / 61.0;
    let centred = (error.iter().map(|e| (e - mean).powi(2)).sum::<f64>() / 61.0).sqrt();
    assert!((parent.bias - (0.3 + mean)).abs() < 1e-3, "{parent:?}");
    assert!(
        (parent.centred_rmse - centred).abs() < 1e-3,
        "{parent:?} {centred}"
    );
    assert!(
        from_forced.centred_rmse < 0.01 && from_forced.bias.abs() < 0.01,
        "{from_forced:?}"
    );
    assert!(from_own.centred_rmse > 0.03, "{from_own:?}");

    // Scored again without the run, and then without the parent's file
    let out = dir.path().join("out");
    let files = || {
        [
            "gauge_skill.csv",
            "gauge_constituents.csv",
            "gauge_daily.csv",
            "current_skill.csv",
            "current_statistics.csv",
        ]
        .map(|f| std::fs::read_to_string(out.join(f)).unwrap())
    };
    let ran = files();
    // A 2D run's current and its parent's (hourly) are the depth mean; the
    // parent, at rest, is as far from the record as the record is fast
    for row in [
        "head,run,mean,observations,5,61,",
        "head,parent,mean,observations,5,11,0.03",
        "head,run,mean,parent,mean,11,",
    ] {
        assert!(ran[3].contains(row), "{row}: {}", ran[3]);
    }
    for row in [
        "head,run,mean,61,",
        "head,parent,mean,11,0,0,0,0,0,1,1,0,0,",
    ] {
        assert!(ran[4].contains(row), "{row}: {}", ran[4]);
    }
    for row in [
        "head,parent,observations,61,",
        "head,run,parent,61,",
        "head,parent_as_forced,observations,61,",
        "head,run,parent_as_forced,61,",
    ] {
        assert!(ran[0].contains(row), "{row}: {}", ran[0]);
    }
    file.score().unwrap();
    assert_eq!(files(), ran);
    std::fs::remove_file(dir.path().join("parent.nc")).unwrap();
    let alone = file.score().unwrap();
    assert!(alone.stations[0].gauge.as_ref().unwrap().parents.is_empty());
    assert!(
        alone
            .notes
            .iter()
            .any(|n| n.contains("no parent to compare")),
        "{:?}",
        alone.notes
    );
    assert_eq!(
        files()[0].lines().collect::<Vec<_>>(),
        ran[0].lines().take(3).collect::<Vec<_>>()
    );

    // The channel that leaves its parent, without the correction: a ω L/c in
    // quadrature with the tide
    let shallow = read(
        9500.0,
        &[
            "boundary.0.nesting.file=\"shallow.nc\"",
            "boundary.0.nesting.correction=\"none\"",
            "output.directory=\"left\"",
        ],
    );
    let (_, from_own, from_forced) = run(&shallow);
    let c = (9.81f64 * 10.0).sqrt();
    let leaves: Vec<f64> = (24..=84)
        .map(|i| 0.4 * omega * 10_000.0 / c * (omega * 600.0 * i as f64).sin())
        .collect();
    let mean = leaves.iter().sum::<f64>() / 61.0;
    let expected = (leaves.iter().map(|e| (e - mean).powi(2)).sum::<f64>() / 61.0).sqrt();
    println!("leaves its parent by {expected:.4} m in linear theory");
    assert!(
        (from_forced.centred_rmse / expected - 1.0).abs() < 0.15,
        "{from_forced:?} {expected}"
    );
    // Without a correction the two surfaces differ by the level alone
    assert!((from_own.centred_rmse - from_forced.centred_rmse).abs() < 1e-6);
    assert!((from_forced.bias - from_own.bias - 0.3).abs() < 1e-6);
}

/// A parent with no water near the open faces walls them, up to
/// `max_closed`; past it, the case is refused. A run longer than the
/// parent's record is refused before it starts.
#[cfg(feature = "netcdf")]
#[test]
fn a_parent_that_misses_the_boundary_or_the_run_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    // Cut for a domain 5 km further east: nothing within 2 km of the mouth
    write_parent(
        &dir.path().join("east.nc"),
        [5_000.0, 25_000.0],
        8,
        |_| 0.3,
        10.0,
    );
    let err = nested_channel(dir.path(), "file = \"east.nc\"\nlevel_m = 0.0", 1.0)
        .build_domain()
        .err()
        .unwrap();
    assert!(err.to_string().contains("max_closed"), "{err}");

    write_parent(
        &dir.path().join("short.nc"),
        [-10_000.0, 25_000.0],
        2,
        |_| 0.3,
        10.0,
    );
    let file = nested_channel(dir.path(), "file = \"short.nc\"\nlevel_m = 0.0", 3.0);
    let err = file.build_domain().err().unwrap();
    println!("{err}");
    assert!(err.to_string().contains("short.nc"), "{err}");
    nested_channel(dir.path(), "file = \"short.nc\"\nlevel_m = 0.0", 2.0)
        .build_domain()
        .unwrap();
}

/// The bed is blended to the parent's across the band: the parent's depth
/// on the boundary, the case's own beyond the band, and in between a
/// weight that falls with the distance. `blend_bed = false` keeps it.
#[cfg(feature = "netcdf")]
#[test]
fn the_bed_is_blended_to_the_parents_across_the_band() {
    use dgcom::mesh::{Bathymetry2D, ElementSlopeBound};

    let dir = tempfile::tempdir().unwrap();
    write_parent(
        &dir.path().join("parent.nc"),
        [-10_000.0, 25_000.0],
        4,
        |_| 0.0,
        20.0,
    );
    let nesting = "file = \"parent.nc\"\nlevel_m = 0.0\nband_km = 3.0";
    let domain = nested_channel(dir.path(), nesting, 1.0)
        .build_domain()
        .unwrap();
    let positions = domain.node_positions();
    let (mut at_mouth, mut beyond, mut between) = (Vec::new(), Vec::new(), Vec::new());
    for (&[x, _], &b) in positions.iter().zip(&domain.bathymetry.data) {
        match x {
            x if x < 1.0 => at_mouth.push(b),
            x if x > 3_001.0 => beyond.push(b),
            x if (1_400.0..1_600.0).contains(&x) => between.push(b),
            _ => {}
        }
    }
    assert!(
        at_mouth.iter().all(|&b| (b + 20.0).abs() < 1e-9),
        "{at_mouth:?}"
    );
    assert!(beyond.iter().all(|&b| b == -10.0), "{beyond:?}");
    assert!(
        between.iter().all(|&b| b < -10.5 && b > -19.5),
        "{between:?}"
    );

    let kept = nested_channel(dir.path(), &format!("{nesting}\nblend_bed = false"), 1.0)
        .build_domain()
        .unwrap();
    assert!(kept.bathymetry.data.iter().all(|&b| b == -10.0));

    // With a bed of the depth-mean flow's own, that one too (the flat channel
    // is within the slope bound: the two beds are equal; the parent brings the
    // tide, so the case states the water its beds are made for)
    let two_beds = [
        "bathymetry.water_levels_m=[-0.5, 0.5]",
        "bathymetry.slopes_3d.layers_only=true",
        "three_d.levels=4",
        "three_d.profile=[[-6.0, 14.0, 32.0], [-14.0, 10.0, 34.0]]",
    ]
    .map(String::from);
    let path = dir.path().join("case.toml");
    nested_channel(dir.path(), nesting, 1.0);
    // (a 3D run's friction is its bottom drag)
    let text = std::fs::read_to_string(&path).unwrap();
    std::fs::write(&path, text.replace("friction = { manning = 0.025 }", "")).unwrap();
    let two = CaseFile::read(&path, &two_beds)
        .unwrap()
        .build_domain()
        .unwrap();
    assert_eq!(two.bathymetry.data, domain.bathymetry.data);
    assert_eq!(two.flow_bed.unwrap().data, domain.bathymetry.data);

    // A bed made for σ-layers is within their slope bound after the blend
    // too: a parent 100 m deep over the 10 m channel falls 15 m an element,
    // out of the bound where the channel is shallow
    write_parent(
        &dir.path().join("parent.nc"),
        [-10_000.0, 25_000.0],
        4,
        |_| 0.0,
        100.0,
    );
    let steep = |set: &str| {
        let mut keys = two_beds.to_vec();
        keys[1] = set.into();
        let domain = CaseFile::read(&path, &keys)
            .unwrap()
            .build_domain()
            .unwrap();
        let bound = ElementSlopeBound::for_pycnocline(19.0);
        let over = |bed: &Bathymetry2D| {
            bed.element_slope_excess(&domain.mesh, &domain.ops, &domain.geom, bound, 1.0)
                .iter()
                .filter(|&&e| e > bound.tolerance())
                .count()
        };
        let layers = over(&domain.bathymetry);
        let own = domain.flow_bed.as_ref().map(|b| over(b));
        println!("{set}: {layers} elements over the bound, the flow's own bed {own:?}");
        (layers, own, domain.bathymetry.data.clone())
    };
    let (blended, _, as_blended) = steep("bathymetry.slopes_3d=false");
    assert!(blended > 0);
    let (layers, _, bounded) = steep("bathymetry.slopes_3d.r_max=0.15");
    assert_eq!(layers, 0);
    let (layers, own, of_the_layers) = steep("bathymetry.slopes_3d.layers_only=true");
    assert_eq!((layers, own), (0, Some(blended)));
    assert_eq!(of_the_layers, bounded);
    assert_ne!(as_blended, bounded);
}

// ---------------------------------------------------------------------------
// The atmosphere (NetCDF)
// ---------------------------------------------------------------------------

/// Hourly weather from `run.start` for `hours` on a regular
/// longitude/latitude grid over the placed channel: a uniform 10 m wind of
/// `u10` m/s towards the east and a uniform sea-level pressure `msl_pa`.
#[cfg(feature = "netcdf")]
fn write_weather(path: &Path, hours: usize, u10: f64, msl_pa: f64) {
    use dgcom::io::{CoordinateProjection, LocalProjection};
    let projection = LocalProjection::new(ORIGIN.0, ORIGIN.1);
    let (lat0, lon0) = projection.xy_to_geo(-10_000.0, -10_000.0);
    let (lat1, lon1) = projection.xy_to_geo(20_000.0, 12_000.0);
    let n = 8;
    let axis = |a: f64, b: f64| -> Vec<f64> {
        (0..n)
            .map(|i| a + (b - a) * i as f64 / (n - 1) as f64)
            .collect()
    };
    let mut file = netcdf::create(path).unwrap();
    file.add_dimension("time", hours + 1).unwrap();
    file.add_dimension("lat", n).unwrap();
    file.add_dimension("lon", n).unwrap();
    let mut var = file.add_variable::<f64>("lat", &["lat"]).unwrap();
    var.put_values(&axis(lat0, lat1), ..).unwrap();
    let mut var = file.add_variable::<f64>("lon", &["lon"]).unwrap();
    var.put_values(&axis(lon0, lon1), ..).unwrap();
    let mut var = file.add_variable::<f64>("time", &["time"]).unwrap();
    var.put_attribute("units", "seconds since 1970-01-01 00:00:00")
        .unwrap();
    let times: Vec<f64> = (0..=hours)
        .map(|h| START_UNIX + 3600.0 * h as f64)
        .collect();
    var.put_values(&times, ..).unwrap();
    let field = |value: f64| vec![value as f32; (hours + 1) * n * n];
    for (name, value, units) in [
        ("u10", u10, "m s-1"),
        ("v10", 0.0, "m s-1"),
        ("msl", msl_pa, "Pa"),
    ] {
        let mut var = file
            .add_variable::<f32>(name, &["time", "lat", "lon"])
            .unwrap();
        var.put_attribute("units", units).unwrap();
        var.put_values(&field(value), ..).unwrap();
    }
}

/// A placed channel 10 km long, 2 km wide and 10 m deep, still water at its
/// open west end (`boundary` appended to its `[[boundary]]`), under the
/// weather of `weather.nc` for `hours`, with stations at its mouth and head.
#[cfg(feature = "netcdf")]
fn weathered_channel(dir: &Path, boundary: &str, hours: f64) -> Vec<StationSeries> {
    let text = format!(
        r#"
        [run]
        start = "2025-06-15T00:00:00Z"
        duration_hours = {hours}

        [mesh]
        origin = {{ lat = {}, lon = {} }}

        [mesh.rectangle]
        x_m = [0.0, 10000.0]
        y_m = [0.0, 2000.0]
        nx = 10
        ny = 2
        west = "open"

        [bathymetry]
        depth_m = 10.0

        [physics]
        friction = {{ manning = 0.025 }}

        [[boundary]]
        tag = "open"
        still = {{}}
        {boundary}

        [atmosphere]
        files = ["weather.nc"]

        [output]
        directory = "out"
        interval_minutes = 30.0
        snapshot = false

        [[output.station]]
        name = "mouth"
        x_m = 500.0
        y_m = 1000.0

        [[output.station]]
        name = "head"
        x_m = 9500.0
        y_m = 1000.0
        "#,
        ORIGIN.0, ORIGIN.1
    );
    let path = dir.join("case.toml");
    std::fs::write(&path, text).unwrap();
    CaseFile::read(&path, &[])
        .unwrap()
        .run(&mut |_| {})
        .unwrap()
        .stations
}

/// Under a uniform low the open boundary takes the inverse-barometer level
/// and the channel settles to it, −Δp/(ρg); with `inverse_barometer = 0`
/// the boundary holds mean sea level, and a uniform pressure, which has no
/// gradient, moves nothing.
#[cfg(feature = "netcdf")]
#[test]
fn a_low_lowers_the_channel_to_its_inverse_barometer_level() {
    let dir = tempfile::tempdir().unwrap();
    let dp = 1000.0;
    write_weather(&dir.path().join("weather.nc"), 13, 0.0, 101_325.0 + dp);
    let ib = -dp / (1025.0 * 9.81);
    let full = weathered_channel(dir.path(), "", 12.0);
    let half = weathered_channel(dir.path(), "inverse_barometer = 0.5", 12.0);
    let none = weathered_channel(dir.path(), "inverse_barometer = 0.0", 12.0);
    let last = |s: &[StationSeries]| *s[1].eta_m.last().unwrap();
    println!(
        "head after 12 h under +10 hPa: {:.5} m (theory {ib:.5}), half {:.5}, none {:.2e}",
        last(&full),
        last(&half),
        last(&none)
    );
    assert!(
        (last(&full) - ib).abs() < 0.005 * ib.abs(),
        "{}",
        last(&full)
    );
    assert!(
        (last(&half) - 0.5 * ib).abs() < 0.005 * ib.abs(),
        "{}",
        last(&half)
    );
    assert!(last(&none).abs() < 1e-9, "{}", last(&none));
}

/// A uniform wind towards the closed head sets the sea up against it: at
/// rest, the slope balances the stress, ∂η/∂x = τ/(ρ g h), so the head
/// stands τ L/(ρ g h) above the mouth (L the 9 km between the stations).
#[cfg(feature = "netcdf")]
#[test]
fn a_wind_sets_the_channel_up_against_its_head() {
    use dgcom::source::{DragCoefficient, RHO_AIR, RHO_WATER};
    let dir = tempfile::tempdir().unwrap();
    let wind = 10.0;
    write_weather(&dir.path().join("weather.nc"), 25, wind, 101_325.0);
    let stations = weathered_channel(dir.path(), "", 24.0);
    let tau = RHO_AIR * DragCoefficient::LargePond.compute(wind) * wind * wind;
    let theory = tau * 9000.0 / (RHO_WATER * 9.81 * 10.0);
    let setup = stations[1].eta_m.last().unwrap() - stations[0].eta_m.last().unwrap();
    println!("set-up over 9 km under {wind} m/s: {setup:.5} m (theory {theory:.5})");
    assert!(
        (setup - theory).abs() < 0.01 * theory,
        "{setup} against {theory}"
    );
}

/// `[rivers]`: a river of 10 m³/s into a closed 3D basin adds its volume,
/// 10 m³/s × 1 h, to round-off (3e-11 of it); a second, 5 km off the basin,
/// is left out (more than `snap_km` from the mesh's water) and listed.
#[cfg(feature = "netcdf")]
#[test]
fn a_rivers_water_fills_a_closed_3d_basin() {
    use dgcom::io::{CoordinateProjection, LocalProjection, RiverForcing, RiverMouth};
    let dir = tempfile::tempdir().unwrap();
    let projection = LocalProjection::new(ORIGIN.0, ORIGIN.1);
    let mouth = |id: i64, x: f64, y: f64| {
        let (lat, lon) = projection.xy_to_geo(x, y);
        RiverMouth {
            id,
            lon,
            lat,
            inland: None,
        }
    };
    // Constant over two days around the run
    let day = 86_400.0;
    RiverForcing::new(
        vec![mouth(1, 230.0, 170.0), mouth(2, 6000.0, 0.0)],
        vec![START_UNIX - day, START_UNIX + day],
        vec![10.0, 3.0, 10.0, 3.0],
        vec![5.0, 5.0, 5.0, 5.0],
        vec![0.0, 0.0, 0.0, 0.0],
    )
    .unwrap()
    .write(dir.path().join("rivers.nc"))
    .unwrap();
    let path = dir.path().join("case.toml");
    std::fs::write(
        &path,
        format!(
            r#"
            [run]
            duration_hours = 1.0
            start = "2025-06-15T00:00:00Z"

            [mesh]
            origin = {{ lat = {}, lon = {} }}
            [mesh.rectangle]
            x_m = [-1000.0, 1000.0]
            y_m = [-1000.0, 1000.0]
            nx = 4
            ny = 4

            [bathymetry]
            depth_m = 20.0

            [three_d]
            levels = 6
            profile = [[-6.0, 14.0, 32.0], [-14.0, 10.0, 34.0]]

            [rivers]
            file = "rivers.nc"

            [output]
            directory = "out"
            interval_minutes = 30.0
            "#,
            ORIGIN.0, ORIGIN.1
        ),
    )
    .unwrap();
    let report = CaseFile::read(&path, &[])
        .unwrap()
        .run(&mut |_| {})
        .unwrap();
    let (start, end) = report.volume_m3;
    let gained = end - start;
    println!(
        "a river into a closed basin, 1 h: {gained:.6} m³ gained of 36000 in {} steps; {:?}",
        report.n_steps, report.notes
    );
    assert!((gained - 36_000.0).abs() < 1e-9 * 36_000.0, "{gained} m³");
    let file = CaseFile::read(&path, &[]).unwrap();
    let domain = file.build_domain().unwrap();
    assert_eq!(domain.rivers.as_ref().map(|r| r.len()), Some(1));
    assert!(
        domain.notes.iter().any(|n| n.starts_with("rivers: 1 of 2")
            && n.contains("(10.0 of 13.0 m³/s over the run)")
            && n.contains("1 left out")),
        "{:?}",
        domain.notes
    );
    assert!(domain.notes.iter().any(|n| n.contains("left out: river 2")));
}

/// A 3D run handed to a device: ordinal, span, CFL number, cap, landing
/// interval, levels of the 3D stages.
type Seen3D = (usize, (f64, f64), f64, f64, f64, usize);

/// What [`Recorder`] saw of a run handed to a device.
#[derive(Debug, Default)]
struct Recorded {
    ordinal: usize,
    formulation: Option<dgcom::solver::SWEFormulation2D>,
    subcells: Option<(f64, f64)>,
    wet_dry: bool,
    manning_n: Option<f64>,
    coriolis_f: Option<f64>,
    /// The nesting's relaxation bands' rates
    relaxation_rates: Vec<f64>,
    walls: usize,
    /// Each open boundary's elevation-only velocity, and its external
    /// state at 3 h
    opens: Vec<(
        dgcom::boundary::ElevationOnly,
        dgcom::boundary::ExternalState,
    )>,
    /// Each open boundary forced node by node by atlas tides: its
    /// constituents and nodes, whether it has a velocity and its largest
    /// transport ratio
    tides: Vec<(usize, usize, bool, Option<f64>)>,
    /// Open boundaries nested in a parent
    parents: usize,
    span: (f64, f64),
    /// Local time stepping's levels, the line-local depth and the
    /// positivity bound's h_dry
    levels: usize,
    line_local_depth: Option<f64>,
    positivity_h_dry: Option<f64>,
    /// A 3D run: its ordinal, span, 3D CFL number, cap and landing
    /// interval, the integrator's levels of the 3D stages
    three_d: Option<Seen3D>,
}

/// A device that records the run it is handed (`CaseDevice`) and refuses
/// to step it: the case runner's hook without a GPU.
#[derive(Default)]
struct Recorder(std::cell::RefCell<Recorded>);

impl dgcom::case::CaseDevice for Recorder {
    fn run_2d(
        &self,
        ordinal: usize,
        form: &dgcom::physics::SWEDeviceForm2D<'_>,
        _q: &mut dgcom::solver::SWESolution2D,
        run: &dgcom::case::DeviceRun<'_>,
        _callback: &mut dyn FnMut(&dgcom::solver::SWESolution2D, f64),
    ) -> Result<dgcom::case::DeviceRunReport, String> {
        use dgcom::boundary::{DeviceBoundary2D, DeviceExternal2D};
        use dgcom::source::{DeviceFriction2D, DeviceSource2D};
        let mut seen = self.0.borrow_mut();
        seen.ordinal = ordinal;
        seen.formulation = Some(form.formulation);
        seen.subcells = form.subcells;
        seen.wet_dry = form.wet_dry.is_some();
        seen.manning_n = form.friction.as_ref().map(|f| match f {
            DeviceFriction2D::Manning(m) => m.manning_n,
        });
        for source in &form.sources {
            match source {
                DeviceSource2D::Coriolis(c) => seen.coriolis_f = Some(c.f0),
                DeviceSource2D::NestingRelaxation { rate, .. } => seen.relaxation_rates.push(*rate),
                DeviceSource2D::Atmosphere(_) => {}
            }
        }
        for (_, boundary) in &form.boundaries {
            match boundary {
                DeviceBoundary2D::Wall { .. } => seen.walls += 1,
                DeviceBoundary2D::Characteristic {
                    external: DeviceExternal2D::Uniform(provider),
                    elevation_only,
                    ..
                } => seen.opens.push((
                    *elevation_only,
                    provider.uniform_state(10_800.0).expect("uniform"),
                )),
                DeviceBoundary2D::Characteristic {
                    external: DeviceExternal2D::Parent(_),
                    ..
                } => seen.parents += 1,
                DeviceBoundary2D::Characteristic {
                    external: DeviceExternal2D::Tides(tides),
                    ..
                } => seen.tides.push((
                    tides.n_constituents(),
                    tides.n_nodes(),
                    tides.has_velocity(),
                    tides.max_transport_ratio(),
                )),
            }
        }
        seen.span = run.span;
        seen.levels = run.levels;
        seen.line_local_depth = form.line_local_depth;
        seen.positivity_h_dry = form.positivity_h_dry;
        Err("the recorder does not step".into())
    }

    fn run_3d(
        &self,
        ordinal: usize,
        _physics: &dgcom::physics::Hydrostatic3D<
            dgcom::physics::LinearEOS,
            dgcom::physics::GlsMixing,
            dgcom::boundary::MultiBoundaryCondition2D<'_>,
        >,
        integrator: dgcom::time::ModeSplitIntegrator,
        _state: &mut dgcom::solver::state::Solution3D,
        run: &dgcom::case::DeviceRun3D,
        _callback: &mut dgcom::case::DeviceCallback3D<'_>,
    ) -> Result<dgcom::case::DeviceRunReport3D, String> {
        self.0.borrow_mut().three_d = Some((
            ordinal,
            run.span,
            run.cfl,
            run.dt_max,
            run.landing_interval,
            integrator.baroclinic_levels(),
        ));
        Err("the recorder does not step".into())
    }
}

/// A 3D case on a device is handed to its `run_3d` with the case's
/// settings: the 3D CFL number, the cap, the steps landing on the field
/// outputs, the span.
#[test]
fn a_3d_device_run_is_handed_its_settings() {
    let dir = tempfile::tempdir().unwrap();
    let three_d = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/cases/tidal_channel/three_d.toml"
    );
    let overrides = [
        "run.duration_hours=1.0".to_string(),
        format!("output.directory={:?}", dir.path().display().to_string()),
        "compute.device=cuda:2".to_string(),
        "three_d.dt_max_s=45".to_string(),
    ];
    let file = CaseFile::read(Path::new(three_d), &overrides).unwrap();
    let domain = file.build_domain().unwrap();
    let recorder = Recorder::default();
    let stopped = file
        .run_on_with(&domain, Some(&recorder), &mut |_| {})
        .unwrap_err();
    assert!(
        matches!(&stopped, CaseError::Invalid(e) if e.contains("the recorder does not step")),
        "{stopped}"
    );
    let seen = recorder.0.into_inner();
    // SSP-RK(4,3)'s CFL number 4, the outputs every 30 minutes
    assert_eq!(seen.three_d, Some((2, (0.0, 3600.0), 4.0, 45.0, 1800.0, 0)));
}

/// `[compute] device`: the runner hands a device the case's physics as data
/// (`SWEPhysics2D::device_form`: a harmonic tide as a uniform state, an
/// atlas as its tides per node) and its local time stepping, refuses a
/// device case without a device, and refuses what a device does not run,
/// naming it.
#[test]
fn a_device_run_is_handed_the_cases_physics_as_data() {
    let dir = tempfile::tempdir().unwrap();
    let on = |overrides: &[&str]| {
        let mut all = vec![
            "run.duration_hours=1.0".to_string(),
            format!("output.directory={:?}", dir.path().display().to_string()),
        ];
        all.extend(overrides.iter().map(|o| o.to_string()));
        CaseFile::read(Path::new(EXAMPLE), &all).unwrap()
    };
    let file = on(&["compute.device=cuda:1"]);
    let domain = file.build_domain().unwrap();

    // Without a device: refused
    let refused = file.run_on(&domain, &mut |_| {}).unwrap_err().to_string();
    assert!(refused.contains("computes on the CPU only"), "{refused}");

    // With one: handed the physics, which the recorder refuses to step
    let recorder = Recorder::default();
    let stopped = file
        .run_on_with(&domain, Some(&recorder), &mut |_| {})
        .unwrap_err();
    assert!(
        matches!(&stopped, CaseError::Run(e) if e.contains("the recorder does not step")),
        "{stopped}"
    );
    let seen = recorder.0.into_inner();
    assert_eq!(seen.ordinal, 1);
    assert_eq!(
        seen.formulation,
        Some(dgcom::solver::SWEFormulation2D::WetDry)
    );
    let h_dry = dgcom::solver::WetDryConfig::DEFAULT_H_DRY;
    let subcell_depth = dgcom::solver::SHALLOW_LINE_DEPTH_FACTOR * h_dry;
    assert_eq!(seen.subcells, Some((subcell_depth, h_dry)));
    assert!(seen.wet_dry);
    assert_eq!(seen.manning_n, Some(0.025));
    assert_eq!(
        seen.coriolis_f,
        Some(dgcom::source::coriolis_parameter(63.5))
    );
    assert_eq!(seen.walls, 1);
    // The tide (M2 and S2 after their 2 h ramp), elevation only, at rest
    let [(velocity, tide)] = seen.opens[..] else {
        panic!("one open boundary: {:?}", seen.opens);
    };
    assert_eq!(velocity, dgcom::boundary::ElevationOnly::AtRest);
    assert!(tide.velocity.is_none() && tide.eta.abs() > 0.1 && tide.eta.abs() < 1.35);
    assert_eq!(seen.span, (0.0, 3600.0));
    // Global steps; the wet/dry run's line-local depth and positivity bound
    assert_eq!(seen.levels, 0);
    assert_eq!(seen.line_local_depth, Some(subcell_depth));
    assert_eq!(seen.positivity_h_dry, Some(h_dry));

    // Local time stepping: handed its levels
    let file = on(&[
        "compute.device=cuda",
        "numerics.local_time_stepping_levels=2",
    ]);
    let domain = file.build_domain().unwrap();
    let recorder = Recorder::default();
    file.run_on_with(&domain, Some(&recorder), &mut |_| {})
        .unwrap_err();
    assert_eq!(recorder.0.into_inner().levels, 2);

    // An atlas forces the device's boundary node by node: the example's
    // atlas, 5 constituents and 6 minors inferred, at the mouth's 4 faces
    // of 3 nodes, its current scaled by at most 1.5
    let file = CaseFile::read(
        Path::new(EXAMPLE).with_file_name("atlas.toml").as_path(),
        &[
            "run.duration_hours=1.0".into(),
            "compute.device=cuda".into(),
            format!("output.directory={:?}", dir.path().display().to_string()),
        ],
    )
    .unwrap();
    let domain = file.build_domain().unwrap();
    let recorder = Recorder::default();
    file.run_on_with(&domain, Some(&recorder), &mut |_| {})
        .unwrap_err();
    let seen = recorder.0.into_inner();
    assert!(seen.opens.is_empty());
    assert_eq!(seen.tides, [(11, 12, true, Some(1.5))]);

    // What a device does not run yet is refused, named, before the run
    let file = on(&["compute.device=cuda", "physics.viscosity_m2_s=1.0"]);
    let domain = file.build_domain().unwrap();
    let refused = file
        .run_on_with(&domain, Some(&Recorder::default()), &mut |_| {})
        .unwrap_err()
        .to_string();
    assert!(
        refused.contains("compute.device = \"cuda:0\" does not run horizontal viscosity"),
        "{refused}"
    );
}

/// `[compute] device` reads `"cpu"`, `"cuda"` and `"cuda:N"`, and writes back
/// what it read.
#[test]
fn the_compute_device_reads_and_writes_back() {
    use dgcom::case::ComputeDevice;
    let text = std::fs::read_to_string(EXAMPLE).unwrap();
    for (value, device) in [
        ("cpu", ComputeDevice::Cpu),
        ("cuda", ComputeDevice::Cuda(0)),
        ("cuda:2", ComputeDevice::Cuda(2)),
    ] {
        let case = Case::parse(&text, false, &[format!("compute.device={value}")]).unwrap();
        assert_eq!(case.compute.device, device);
        let again = Case::parse(&case.to_toml(), false, &[]).unwrap();
        assert_eq!(again.compute.device, device);
    }
    assert_eq!(
        Case::parse(&text, false, &[]).unwrap().compute.device,
        ComputeDevice::Cpu
    );
    for wrong in ["gpu", "cuda:x"] {
        let e = Case::parse(&text, false, &[format!("compute.device={wrong}")]).unwrap_err();
        assert!(e.contains("compute.device"), "{wrong}: {e}");
    }
}

/// `[boundary.series]`: a box open on every side, driven by a steady
/// current from a series file (UTC times on `run.start`'s clock), carries
/// that current through its middle once the ramp is over, and the level
/// stays at the series' level.
#[test]
fn a_series_drives_its_current_through_an_open_box() {
    let dir = tempfile::tempdir().unwrap();
    let series = dir.path().join("current.txt");
    std::fs::write(
        &series,
        "# time eta_m u_m_s v_m_s\n\
         2025-08-22T00:00:00Z 0.05 0.20 -0.10\n\
         2025-08-22T06:00:00Z 0.05 0.20 -0.10\n",
    )
    .unwrap();
    let case = dir.path().join("case.toml");
    std::fs::write(
        &case,
        format!(
            r#"
[run]
name = "box"
start = "2025-08-22T00:00:00Z"
duration_hours = 1.0

[mesh]
order = 2
[mesh.rectangle]
x_m = [0.0, 600.0]
y_m = [0.0, 300.0]
nx = 12
ny = 6
west = "open"
east = "open"
south = "open"
north = "open"

[bathymetry]
depth_m = 20.0

[[boundary]]
tag = "open"
[boundary.series]
file = {series:?}
ramp_hours = 0.25

[output]
interval_minutes = 15.0

[[output.station]]
name = "middle"
x_m = 300.0
y_m = 150.0
"#,
            series = series.display().to_string()
        ),
    )
    .unwrap();
    let report = CaseFile::read(&case, &[])
        .unwrap()
        .run(&mut |_| {})
        .unwrap();
    let middle = &report.stations[0];
    let last = middle.time_s.len() - 1;
    let (eta, u, v) = (middle.eta_m[last], middle.u_m_s[last], middle.v_m_s[last]);
    assert!((u - 0.20).abs() < 2e-3, "u = {u}");
    assert!((v + 0.10).abs() < 2e-3, "v = {v}");
    assert!((eta - 0.05).abs() < 2e-3, "η = {eta}");
    // Ramped from rest: nothing at the start
    assert!(middle.u_m_s[0].abs() < 1e-9, "{:?}", middle.u_m_s);
}
