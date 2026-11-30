//! Gate tests for nesting a run in a dgcom run on another mesh
//! (`[boundary.run]`, `dgcom::boundary::RunParent`).
//!
//! The fixture (`scripts/gmsh_fixtures.py nest`): a 2400 × 1200 m channel
//! with an island that takes 43 % of its width, a current reversing through
//! it every 15 minutes (the parent run, 80 m quads), and a 700 m box in the
//! island's lee on a mesh of its own (35 m quads, another projection origin,
//! a start 20 minutes later). The box's west side runs through the island,
//! so its two open stretches there lie in the passages beside the island,
//! where the current is fastest, as the faces of a farm's pen box lie
//! beside the island next to the farm.
//!
//! 1. Nested in the parent run the box follows it: the level's spread
//!    across the box and the speed in the passages are the parent's. Driven
//!    by the parent's level and current at one point, the same at every
//!    face (`[boundary.series]`, what a parent model's cell gives a box
//!    smaller than it), they are not.
//! 2. A 3D box on another σ-grid and a deeper bed takes the parent's
//!    profile at its own layer depths across its band.

use std::path::{Path, PathBuf};

use dgcom::boundary::{
    ColumnContext3D, ParentColumn, ParentColumns3D, RunChild, RunNestOptions, RunParent,
};
use dgcom::case::{CaseFile, RunReport, StationSeries};
use dgcom::io::{CoordinateProjection, LocalProjection, SnapshotReader};
use dgcom::mesh::{BoundaryTag, Mesh2D, PointLocator2D};
use dgcom::operators::{DGOperators2D, MeshTransfer2D};
use dgcom::source::SpongeProfile;
use dgcom::types::ElementIndex;
use dgcom::vertical::SigmaGrid;

const MESHES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/gmsh");

/// Where the channel's mesh lies on the Earth, and the box's centre in the
/// channel's coordinates (m): the box's own origin.
const CHANNEL_ORIGIN: (f64, f64) = (63.0, 8.0);
const BOX_CENTRE: (f64, f64) = (1350.0, 560.0);

/// The box starts this long after the channel (minutes), and the reversing
/// current's period (minutes).
const BOX_DELAY: f64 = 20.0;
const PERIOD: f64 = 30.0;

/// Points of the channel (its coordinates, m): in the two passages beside
/// the island just inside the box's west side, in the island's lee, and the
/// box's centre.
const POINTS: [(&str, f64, f64); 4] = [
    ("north", 1060.0, 870.0),
    ("south", 1060.0, 250.0),
    ("lee", 1250.0, 560.0),
    ("centre", 1350.0, 560.0),
];

fn stations(projection: &LocalProjection) -> String {
    POINTS
        .iter()
        .map(|&(name, x, y)| {
            let (lat, lon) = projection.xy_to_geo(x, y);
            format!(
                "[[output.station]]\nname = {name:?}\nlat = {lat:?}\nlon = {lon:?}\n\
                 open_water_depth_m = 0.0\n"
            )
        })
        .collect()
}

/// `minutes` after midnight of the fixture's day, as a UTC date.
fn utc(minutes: f64) -> String {
    let s = (60.0 * minutes).round() as u64;
    format!("2025-08-24T{:02}:{:02}:{:02}Z", s / 3600, s / 60 % 60, s % 60)
}

/// The channel's run: the reversing current through it for 70 minutes, a
/// frame every `frame_minutes`.
fn channel(dir: &Path, frame_minutes: f64) -> (RunReport, PathBuf) {
    let projection = LocalProjection::new(CHANNEL_ORIGIN.0, CHANNEL_ORIGIN.1);
    let series: String = (0..=160)
        .map(|i| {
            let minutes = 0.5 * f64::from(i);
            let u = 0.25 * (std::f64::consts::TAU * minutes / PERIOD).sin();
            format!("{} 0.0 {u:.6} 0.0\n", utc(minutes))
        })
        .collect();
    std::fs::write(dir.join("current.txt"), series).unwrap();
    let case = dir.join("channel.toml");
    std::fs::write(
        &case,
        format!(
            r#"
[run]
name = "channel"
start = "{start}"
duration_hours = {hours:?}

[mesh]
order = 2
gmsh = {mesh:?}
origin = {{ lat = {lat:?}, lon = {lon:?} }}

[bathymetry]
depth_m = 4.0

[physics]
friction = {{ manning = 0.03 }}

[[boundary]]
tag = "open"
[boundary.series]
file = "current.txt"
ramp_hours = 0.1

[output]
directory = "channel"
interval_minutes = {frame_minutes:?}
station_interval_minutes = 1.0

{stations}
"#,
            start = utc(0.0),
            mesh = format!("{MESHES}/nest_channel.msh"),
            hours = 70.0 / 60.0,
            lat = CHANNEL_ORIGIN.0,
            lon = CHANNEL_ORIGIN.1,
            stations = stations(&projection),
        ),
    )
    .unwrap();
    let report = CaseFile::read(&case, &[])
        .unwrap()
        .run(&mut |_| {})
        .unwrap();
    (report, dir.join("channel").join("channel.dgsnap"))
}

/// The box's run over 45 minutes from `BOX_DELAY` after the channel's
/// start, its open faces as `boundary` gives them: its report, its
/// snapshot file and its domain's notes.
fn boxed(dir: &Path, name: &str, boundary: &str) -> (RunReport, PathBuf, Vec<String>) {
    let channel = LocalProjection::new(CHANNEL_ORIGIN.0, CHANNEL_ORIGIN.1);
    let (lat, lon) = channel.xy_to_geo(BOX_CENTRE.0, BOX_CENTRE.1);
    let case = dir.join(format!("{name}.toml"));
    std::fs::write(
        &case,
        format!(
            r#"
[run]
name = "box"
start = "{start}"
duration_hours = 0.75

[mesh]
order = 2
gmsh = {mesh:?}
origin = {{ lat = {lat:?}, lon = {lon:?} }}

[bathymetry]
depth_m = 4.0

[physics]
friction = {{ manning = 0.03 }}

[[boundary]]
tag = "open"
{boundary}

[output]
directory = "{name}"
interval_minutes = 4.0
station_interval_minutes = 1.0

{stations}
"#,
            start = utc(BOX_DELAY),
            mesh = format!("{MESHES}/nest_box.msh"),
            stations = stations(&channel),
        ),
    )
    .unwrap();
    let file = CaseFile::read(&case, &[]).unwrap();
    let domain = file.build_domain().unwrap();
    let report = file.run_on(&domain, &mut |_| {}).unwrap();
    (report, dir.join(name).join("box.dgsnap"), domain.notes)
}

/// The largest |difference| in speed (m/s) between the box's record at
/// `name` and the channel's at the same instants, from `from` minutes of
/// the box's time on, and the channel's largest speed there.
fn speed_gap(channel: &[StationSeries], boxed: &[StationSeries], name: &str, from: f64) -> (f64, f64) {
    let find = |s: &[StationSeries]| s.iter().find(|s| s.name == name).unwrap().clone();
    let (c, b) = (find(channel), find(boxed));
    let (mut gap, mut largest, mut n) = (0.0_f64, 0.0_f64, 0);
    for (i, &t) in b.time_s.iter().enumerate() {
        if t < 60.0 * from - 1e-6 {
            continue;
        }
        let at = t + 60.0 * BOX_DELAY;
        let j = c
            .time_s
            .iter()
            .position(|&x| (x - at).abs() < 1e-6)
            .unwrap_or_else(|| panic!("the channel has no record at {at} s"));
        gap = gap.max((b.u_m_s[i] - c.u_m_s[j]).hypot(b.v_m_s[i] - c.v_m_s[j]));
        largest = largest.max(c.u_m_s[j].hypot(c.v_m_s[j]));
        n += 1;
    }
    assert!(n >= 20, "{n} common records at {name}");
    (gap, largest)
}

/// The box's mesh in the channel's coordinates.
fn box_in_channel(header: &dgcom::io::SnapshotHeader) -> Mesh2D {
    let channel = LocalProjection::new(CHANNEL_ORIGIN.0, CHANNEL_ORIGIN.1);
    let own = header.projection().expect("the box is placed");
    let mut mesh = header.mesh.clone();
    for v in &mut mesh.vertices {
        let (lat, lon) = own.xy_to_geo(v[0], v[1]);
        let (x, y) = channel.geo_to_xy(lat, lon);
        *v = [x, y];
    }
    mesh
}

/// What the level does across the box.
struct Levels {
    /// The largest spread (max − min of η over the box's nodes) of the
    /// channel's run over the box's frames, and of the box's run
    channel_spread: f64,
    box_spread: f64,
    /// The largest |difference| between the two spreads at one frame
    spread_gap: f64,
    /// The largest |η_box − η_channel| at a node, and of the speed
    eta_gap: f64,
    speed_gap: f64,
}

/// The box's frames from `from` minutes of its time on against the
/// channel's run at the box's nodes (the channel's polynomial there) at the
/// same instants.
fn levels(channel: &Path, boxed: &Path, from: f64) -> Levels {
    let mut channel = SnapshotReader::open(channel).unwrap();
    let mut boxed = SnapshotReader::open(boxed).unwrap();
    let (ch, bh) = (channel.header().clone(), boxed.header().clone());
    let (c_ops, b_ops) = (DGOperators2D::new(ch.order), DGOperators2D::new(bh.order));
    let transfer = MeshTransfer2D::new(&ch.mesh, &c_ops, &box_in_channel(&bh), &b_ops);
    let channel_times = channel.times().unwrap();
    let mut out = Levels {
        channel_spread: 0.0,
        box_spread: 0.0,
        spread_gap: 0.0,
        eta_gap: 0.0,
        speed_gap: 0.0,
    };
    let spread = |eta: &[f64]| {
        let (min, max) = eta
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &e| {
                (a.min(e), b.max(e))
            });
        max - min
    };
    let wide = |f: &[f32]| f.iter().map(|&x| f64::from(x)).collect::<Vec<f64>>();
    let mut n = 0;
    for (i, t) in boxed.times().unwrap().into_iter().enumerate() {
        if t < 60.0 * from - 1e-6 {
            continue;
        }
        let at = t + 60.0 * BOX_DELAY;
        let Some(j) = channel_times.iter().position(|&x| (x - at).abs() < 1e-6) else {
            continue;
        };
        let (b, c) = (boxed.read_frame(i).unwrap(), channel.read_frame(j).unwrap());
        let (eta_c, u_c, v_c) = (
            transfer.apply(&wide(&c.eta)),
            transfer.apply(&wide(&c.u)),
            transfer.apply(&wide(&c.v)),
        );
        let eta_b = wide(&b.eta);
        let (sc, sb) = (spread(&eta_c), spread(&eta_b));
        out.channel_spread = out.channel_spread.max(sc);
        out.box_spread = out.box_spread.max(sb);
        out.spread_gap = out.spread_gap.max((sb - sc).abs());
        for p in 0..eta_b.len() {
            out.eta_gap = out.eta_gap.max((eta_b[p] - eta_c[p]).abs());
            let (du, dv) = (f64::from(b.u[p]) - u_c[p], f64::from(b.v[p]) - v_c[p]);
            out.speed_gap = out.speed_gap.max(du.hypot(dv));
        }
        n += 1;
    }
    assert!(n >= 4, "{n} common frames");
    out
}

/// A box nested in a run of the channel on another mesh follows it beside
/// the island; under the channel's state at one point, the same at every
/// face, it does not.
#[test]
fn a_box_nested_in_a_run_on_another_mesh_follows_it_beside_an_island() {
    let dir = tempfile::tempdir().unwrap();
    let (channel_run, channel_snapshot) = channel(dir.path(), 2.0);

    // Nested in the channel's run
    let nested = format!(
        "[boundary.run]\nfile = {:?}\nband_km = 0.1\nband_minutes = 5.0\nramp_hours = 0.1",
        channel_snapshot.display().to_string()
    );
    let (nested_run, nested_snapshot, notes) = boxed(dir.path(), "nested", &nested);

    // Under the channel's record at the box's centre, at every face
    let centre = channel_run
        .stations
        .iter()
        .find(|s| s.name == "centre")
        .unwrap();
    let series: String = (0..centre.time_s.len())
        .map(|i| {
            format!(
                "{} {:.6} {:.6} {:.6}\n",
                utc(centre.time_s[i] / 60.0),
                centre.eta_m[i],
                centre.u_m_s[i],
                centre.v_m_s[i]
            )
        })
        .collect();
    std::fs::write(dir.path().join("centre.txt"), series).unwrap();
    let uniform = "[boundary.series]\nfile = \"centre.txt\"\nramp_hours = 0.1";
    let (uniform_run, uniform_snapshot, _) = boxed(dir.path(), "uniform", uniform);

    // Judged from 15 minutes on: the ramp's 6 and the box's flushing
    let from = 15.0;
    let report = |name: &str, run: &RunReport, snapshot: &Path| {
        let l = levels(&channel_snapshot, snapshot, from);
        let gaps: Vec<(f64, f64)> = ["north", "south", "lee"]
            .iter()
            .map(|p| speed_gap(&channel_run.stations, &run.stations, p, from))
            .collect();
        println!(
            "{name}: level spread across the box {:.1} mm (the channel's {:.1}), apart by at \
             most {:.1} mm; nodes |Δη| ≤ {:.1} mm, |Δu| ≤ {:.3} m/s; speed beside the island \
             north {:.3} of {:.3} m/s off, south {:.3} of {:.3}, lee {:.3} of {:.3}",
            1e3 * l.box_spread,
            1e3 * l.channel_spread,
            1e3 * l.spread_gap,
            1e3 * l.eta_gap,
            l.speed_gap,
            gaps[0].0,
            gaps[0].1,
            gaps[1].0,
            gaps[1].1,
            gaps[2].0,
            gaps[2].1,
        );
        (l, gaps)
    };
    let (nested_levels, nested_gaps) = report("nested in the run", &nested_run, &nested_snapshot);
    let (uniform_levels, uniform_gaps) =
        report("one point's series", &uniform_run, &uniform_snapshot);
    for note in notes.iter().filter(|n| n.starts_with("nested in the run")) {
        println!("  {note}");
    }
    // The box's time 0 is 20 minutes of the channel's
    assert!(
        notes
            .iter()
            .any(|n| n.starts_with("nested in the run's snapshots") && n.contains("+0.333 h")),
        "{notes:?}"
    );
    // Nested (2026-11-30): the speeds in the passages 0.051 and 0.034 m/s
    // off the channel's 0.536 and 0.471 (10 and 7 %: the island's tips on
    // 35 m quads against 80 m ones), the lee 0.004 of 0.110, the spread
    // 14 mm off the channel's 87. The bars: 15 % of the passages' speed, a
    // fifth of the lee's, a quarter of the spread
    let [north, south, lee] = nested_gaps[..] else {
        unreachable!()
    };
    assert!(
        north.0 < 0.15 * north.1 && south.0 < 0.15 * south.1 && lee.0 < 0.2 * lee.1,
        "{nested_gaps:?}"
    );
    assert!(
        nested_levels.spread_gap < 0.25 * nested_levels.channel_spread,
        "{} against {}",
        nested_levels.spread_gap,
        nested_levels.channel_spread
    );
    // One point's series: 0.343 and 0.313 m/s off (64 and 66 %), the lee
    // 0.065 of 0.110, the spread 34 mm for the channel's 87
    assert!(
        uniform_gaps[0].0 > 0.5 * north.1 && uniform_gaps[1].0 > 0.5 * south.1,
        "{uniform_gaps:?}"
    );
    assert!(
        uniform_levels.spread_gap > 0.5 * uniform_levels.channel_spread,
        "{} against {}",
        uniform_levels.spread_gap,
        uniform_levels.channel_spread
    );
}
