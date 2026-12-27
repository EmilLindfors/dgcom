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
//! 2. Started from the parent run's state (`boundary.run.start = "run"`)
//!    the box follows it from the first minutes, where a start from rest
//!    under a ramp is still spinning up.
//! 3. A 3D box on another σ-grid and a deeper bed takes the parent's
//!    profile at its own layer depths across its band.

use std::path::{Path, PathBuf};

use dgcom::boundary::{ColumnContext3D, ParentColumn, ParentColumns3D};
use dgcom::case::{CaseFile, RunReport, StationSeries};
use dgcom::io::{CoordinateProjection, LocalProjection, SnapshotReader};
use dgcom::mesh::Mesh2D;
use dgcom::operators::{DGOperators2D, MeshTransfer2D};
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
    format!(
        "2025-08-24T{:02}:{:02}:{:02}Z",
        s / 3600,
        s / 60 % 60,
        s % 60
    )
}

/// The channel's run: the reversing current through it for 70 minutes, the
/// whole state every `field_minutes` and the region around the box
/// (`channel_box.dgsnap`) every `frame_minutes`.
fn channel(dir: &Path, frame_minutes: f64, field_minutes: f64) -> (RunReport, PathBuf) {
    let projection = LocalProjection::new(CHANNEL_ORIGIN.0, CHANNEL_ORIGIN.1);
    let (south, west) = projection.xy_to_geo(BOX_CENTRE.0 - 500.0, BOX_CENTRE.1 - 500.0);
    let (north, east) = projection.xy_to_geo(BOX_CENTRE.0 + 500.0, BOX_CENTRE.1 + 500.0);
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
interval_minutes = {field_minutes:?}
station_interval_minutes = 1.0

# The box and 150 m around it, in a file of its own
[[output.region]]
name = "box"
bbox = [{west:?}, {south:?}, {east:?}, {north:?}]
interval_minutes = {frame_minutes:?}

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
fn speed_gap(
    channel: &[StationSeries],
    boxed: &[StationSeries],
    name: &str,
    from: f64,
) -> (f64, f64) {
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
    let (channel_run, channel_snapshot) = channel(dir.path(), 2.0, 2.0);

    // Nested in the channel's run
    let nested = format!(
        "[boundary.run]\nfile = {:?}\nband_km = 0.1\nband_minutes = 5.0\nramp_hours = 0.1",
        channel_snapshot.display().to_string()
    );
    let (nested_run, nested_snapshot, notes) = boxed(dir.path(), "nested", &nested);

    // Nested in the channel's region file (`[[output.region]]`: the
    // elements around the box only): the same run, bit for bit
    let region = channel_snapshot.with_file_name("channel_box.dgsnap");
    let whole_elements = SnapshotReader::open(&channel_snapshot)
        .unwrap()
        .header()
        .mesh
        .n_elements;
    let region_elements = SnapshotReader::open(&region)
        .unwrap()
        .header()
        .mesh
        .n_elements;
    assert!(
        region_elements > 100 && 2 * region_elements < whole_elements,
        "{region_elements} of {whole_elements} elements in the region"
    );
    let in_region = nested.replace("channel.dgsnap", "channel_box.dgsnap");
    let (region_run, _, _) = boxed(dir.path(), "in_region", &in_region);
    for (a, b) in nested_run.stations.iter().zip(&region_run.stations) {
        let bits = |s: &StationSeries| -> Vec<u64> {
            s.eta_m
                .iter()
                .chain(&s.u_m_s)
                .chain(&s.v_m_s)
                .map(|v| v.to_bits())
                .collect()
        };
        assert_eq!(bits(a), bits(b), "station {} nested in the region", a.name);
    }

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

/// Started from the channel's state the box follows it from the start: over
/// minutes 2 to 12 it is as close as the box started from rest under a
/// 6-minute ramp is after a quarter of an hour, where that box is still
/// spinning up.
#[test]
fn a_box_started_from_its_parent_run_follows_it_from_the_first_minutes() {
    let dir = tempfile::tempdir().unwrap();
    // The whole state every 4 minutes, the region around the box every 2:
    // the box nests in the region's file, on whose frames the channel's
    // steps land
    let (channel_run, channel_snapshot) = channel(dir.path(), 2.0, 4.0);
    let region = channel_snapshot.with_file_name("channel_box.dgsnap");
    let frames = |path: &Path| SnapshotReader::open(path).unwrap().times().unwrap();
    assert_eq!(frames(&channel_snapshot).len(), 18, "0, 4, …, 68 minutes");
    let region_times = frames(&region);
    assert_eq!(region_times.len(), 36, "0, 2, …, 70 minutes");
    assert!(
        region_times
            .windows(2)
            .all(|w| (w[1] - w[0] - 120.0).abs() < 1e-6),
        "{region_times:?}"
    );
    let nest = |extra: &str| {
        format!(
            "[boundary.run]\nfile = {:?}\nband_km = 0.1\nband_minutes = 5.0\n{extra}",
            region.display().to_string()
        )
    };
    let (from_run, _, notes) = boxed(dir.path(), "from_run", &nest("start = \"run\""));
    assert!(
        notes
            .iter()
            .any(|n| n.starts_with("starts from the run's state at 0.000 h")),
        "{notes:?}"
    );
    let (from_rest, _, _) = boxed(dir.path(), "from_rest", &nest("ramp_hours = 0.1"));
    // The largest speed gap in the two passages over minutes 2 to 12
    let early = |run: &RunReport| {
        ["north", "south"]
            .iter()
            .map(|p| {
                let s = |s: &[StationSeries]| s.iter().find(|s| s.name == *p).unwrap().clone();
                let (c, b) = (s(&channel_run.stations), s(&run.stations));
                (2..=12)
                    .map(|minute| {
                        let t = 60.0 * f64::from(minute);
                        let i = b.time_s.iter().position(|&x| (x - t).abs() < 1e-6).unwrap();
                        let at = t + 60.0 * BOX_DELAY;
                        let j = c
                            .time_s
                            .iter()
                            .position(|&x| (x - at).abs() < 1e-6)
                            .unwrap();
                        (b.u_m_s[i] - c.u_m_s[j]).hypot(b.v_m_s[i] - c.v_m_s[j])
                    })
                    .fold(0.0, f64::max)
            })
            .fold(0.0, f64::max)
    };
    let (run_gap, rest_gap) = (early(&from_run), early(&from_rest));
    let late = ["north", "south"]
        .iter()
        .map(|p| speed_gap(&channel_run.stations, &from_run.stations, p, 15.0).0)
        .fold(0.0, f64::max);
    println!(
        "speed in the passages against the channel's over minutes 2-12: started from the run \
         {run_gap:.3} m/s off, from rest under a ramp {rest_gap:.3}; from the run after 15 \
         minutes {late:.3}"
    );
    assert!(rest_gap > 2.0 * run_gap, "{rest_gap} against {run_gap}");
    assert!(run_gap < 0.09 && late < 0.08, "{run_gap}, {late}");
}

/// The profile `values` at layer centres `centres` (m below the surface,
/// from the bed up) at depth `d`: linear between the centres, held beyond.
fn at_depth(centres: &[f64], values: &[f64], d: f64) -> f64 {
    let n = centres.len();
    if d >= centres[0] {
        return values[0];
    }
    if d <= centres[n - 1] {
        return values[n - 1];
    }
    let j = (0..n - 1)
        .find(|&j| centres[j] >= d && d >= centres[j + 1])
        .unwrap();
    let w = (centres[j] - d) / (centres[j] - centres[j + 1]);
    values[j] + w * (values[j + 1] - values[j])
}

/// The run of a stratified channel's tide (as `case_patch_test`'s) in `dir`,
/// 20 m deep, and the snapshots of its inner half, a frame every minute.
fn stratified_channel(dir: &Path) -> (RunReport, PathBuf) {
    let channel = LocalProjection::new(CHANNEL_ORIGIN.0, CHANNEL_ORIGIN.1);
    let parent_case = dir.join("parent.toml");
    std::fs::write(
        &parent_case,
        format!(
            r#"
[run]
name = "parent"
start = "{start}"
duration_hours = 1.0

[mesh]
origin = {{ lat = {lat:?}, lon = {lon:?} }}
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
ramp_hours = 0.25
constituents = [{{ name = "M2", amplitude_m = 0.5 }}]

[three_d]
levels = 6
dt_max_s = 47.0
profile = [[-6.0, 14.0, 32.0], [-14.0, 10.0, 34.0]]

[output]
directory = "parent"
interval_minutes = 5.0

# The box's part of the channel every minute, in a file of its own: the 3D
# steps land on its frames
[[output.region]]
name = "box"
bbox = [{west:?}, {south:?}, {east:?}, {north:?}]
interval_minutes = 1.0

[[output.station]]
name = "head"
x_m = 8500.0
y_m = 1000.0
"#,
            start = utc(0.0),
            lat = CHANNEL_ORIGIN.0,
            lon = CHANNEL_ORIGIN.1,
            south = channel.xy_to_geo(5100.0, -100.0).0,
            west = channel.xy_to_geo(5100.0, -100.0).1,
            north = channel.xy_to_geo(10100.0, 2100.0).0,
            east = channel.xy_to_geo(10100.0, 2100.0).1,
        ),
    )
    .unwrap();
    let report = CaseFile::read(&parent_case, &[])
        .unwrap()
        .run(&mut |_| {})
        .unwrap();
    (report, dir.join("parent").join("parent_box.dgsnap"))
}

/// The channel of [`stratified_channel`] from 6.2 to 9.3 km, on 7 × 3
/// elements about its own origin and 10 levels, over the bed `bathymetry`
/// (the section's lines): a case in `dir` that nests in the run of
/// `snapshot` and starts from it at 30 minutes, for `minutes`.
fn box_in_stratified_channel(
    dir: &Path,
    snapshot: &Path,
    bathymetry: &str,
    minutes: f64,
) -> CaseFile {
    let channel = LocalProjection::new(CHANNEL_ORIGIN.0, CHANNEL_ORIGIN.1);
    let (lat, lon) = channel.xy_to_geo(7750.0, 1000.0);
    let (head_lat, head_lon) = channel.xy_to_geo(8500.0, 1000.0);
    let box_case = dir.join("box.toml");
    std::fs::write(
        &box_case,
        format!(
            r#"
[run]
name = "box"
start = "{start}"
duration_hours = {hours:?}

[mesh]
origin = {{ lat = {lat:?}, lon = {lon:?} }}
[mesh.rectangle]
x_m = [-1550.0, 1550.0]
y_m = [-1000.0, 1000.0]
nx = 7
ny = 3
west = "open"
east = "open"

[bathymetry]
{bathymetry}

[[boundary]]
tag = "open"
[boundary.run]
file = {snapshot:?}
band_km = 0.6
band_minutes = 5.0
start = "run"

[three_d]
levels = 10
stretching = {{ theta_b = 2.0 }}
dt_max_s = 47.0
profile = [[-6.0, 14.0, 32.0], [-14.0, 10.0, 34.0]]

[output]
directory = "box"
interval_minutes = 5.0

[[output.station]]
name = "head"
lat = {head_lat:?}
lon = {head_lon:?}
"#,
            start = utc(30.0),
            hours = minutes / 60.0,
            snapshot = snapshot.display().to_string(),
        ),
    )
    .unwrap();
    CaseFile::read(&box_case, &[]).unwrap()
}

/// A 3D box nested in a 3D run on another mesh, σ-grid (10 levels against
/// 6, another stretching) and bed (30 m against 20) takes, across its band,
/// the run's u, v, T and S at its own layer depths: the run's polynomial at
/// the node on each of the run's levels, linear in time between its frames,
/// then linear in depth between the run's layer centres, the bottom layer's
/// value below them (and below the run's bed). And it follows the run's
/// tide inside.
#[test]
fn a_3d_box_takes_its_parent_runs_columns_at_its_own_layer_depths() {
    let dir = tempfile::tempdir().unwrap();
    let channel = LocalProjection::new(CHANNEL_ORIGIN.0, CHANNEL_ORIGIN.1);
    let (parent, snapshot) = stratified_channel(dir.path());
    // The region's file: 5 of the channel's 10 columns of elements, a frame
    // every minute
    {
        let mut region = SnapshotReader::open(&snapshot).unwrap();
        assert_eq!(region.header().mesh.n_elements, 10);
        assert_eq!(region.header().n_levels(), 6);
        let times = region.times().unwrap();
        assert_eq!(times.len(), 61);
        assert!(times.windows(2).all(|w| (w[1] - w[0] - 60.0).abs() < 1e-6));
    }

    // The box: over a bed 10 m deeper than the channel's
    let file = box_in_stratified_channel(dir.path(), &snapshot, "depth_m = 30.0", 30.0);
    let domain = file.build_domain().unwrap();
    let nested = domain.run_parent.as_ref().expect("nested in the run");
    assert_eq!(nested.summary().levels, 6);
    assert!(!nested.summary().same_mesh);

    // The run's frames at 34 and 35 minutes of its time, at the box's nodes
    let mut reader = SnapshotReader::open(&snapshot).unwrap();
    let header = reader.header().clone();
    let levels = header.levels.as_ref().unwrap();
    let run_sigma = levels.sigma.sigma_rho().to_vec();
    let fields = ["u", "v", "temp", "salt"].map(|f| levels.field(f).unwrap());
    let (p_ops, ops) = (DGOperators2D::new(header.order), &*domain.ops);
    let mut box_mesh = (*domain.mesh).clone();
    let own = domain.projection.unwrap();
    for v in &mut box_mesh.vertices {
        let (lat, lon) = own.xy_to_geo(v[0], v[1]);
        let (x, y) = channel.geo_to_xy(lat, lon);
        *v = [x, y];
    }
    let transfer = MeshTransfer2D::new(&header.mesh, &p_ops, &box_mesh, ops);
    let times = reader.times().unwrap();
    let mut frame_at = |minute: f64| {
        let i = times
            .iter()
            .position(|&t| (t - 60.0 * minute).abs() < 1e-6)
            .unwrap();
        reader.read_frame(i).unwrap()
    };
    let (a, b) = (frame_at(34.0), frame_at(35.0));
    // At 4 min 24 s of the box's time: 0.4 of the way between the frames
    let (t, w) = (264.0, 0.4);
    let wide = |f: &[f32]| f.iter().map(|&x| f64::from(x)).collect::<Vec<f64>>();
    let blend = |fa: &[f32], fb: &[f32]| -> Vec<f64> {
        let (xa, xb) = (transfer.apply(&wide(fa)), transfer.apply(&wide(fb)));
        xa.iter()
            .zip(&xb)
            .map(|(a, b)| (1.0 - w) * a + w * b)
            .collect()
    };
    let eta_run = blend(&a.eta, &b.eta);
    // Each field on each of the run's levels, at the box's nodes
    let nl_run = run_sigma.len();
    let level = |field: usize, l: usize| -> Vec<f64> {
        let pick = |frame: &dgcom::io::SnapshotFrame| -> Vec<f32> {
            frame.layers[field]
                .iter()
                .skip(l)
                .step_by(nl_run)
                .copied()
                .collect()
        };
        blend(&pick(&a), &pick(&b))
    };
    let on_levels: Vec<Vec<Vec<f64>>> = fields
        .iter()
        .map(|&f| (0..nl_run).map(|l| level(f, l)).collect())
        .collect();

    // The box's σ-grid, as its case builds it
    let sigma = SigmaGrid::new(
        10,
        dgcom::vertical::ROMSVstretching4 {
            theta_b: 2.0,
            ..Default::default()
        },
    );
    let nn = ops.n_nodes;
    let (mut checked, mut below, mut largest) = (0, 0, 0.0_f64);
    let (mut u, mut v, mut temp, mut salt) = ([0.0; 10], [0.0; 10], [0.0; 10], [0.0; 10]);
    for node in 0..domain.mesh.n_elements * nn {
        let (k, i) = (node / nn, node % nn);
        let [x, y] =
            domain
                .mesh
                .reference_to_physical(ElementIndex::new(k), ops.nodes_r[i], ops.nodes_s[i]);
        // The box's own surface, another than the run's
        let (bed, eta) = (-30.0, 0.07);
        let ctx = ColumnContext3D {
            time: t,
            node,
            position: (x, y),
            bed,
            eta,
        };
        let out = ParentColumn {
            u: &mut u,
            v: &mut v,
            temp: &mut temp,
            salt: &mut salt,
        };
        if !nested.column(&ctx, &sigma, out) {
            continue;
        }
        checked += 1;
        let run_depth = eta_run[node] + 20.0;
        let centres: Vec<f64> = run_sigma.iter().map(|s| -s * run_depth).collect();
        for (l, &s) in sigma.sigma_rho().iter().enumerate() {
            let d = -s * (eta - bed);
            below += usize::from(d > run_depth);
            for (got, field) in [u[l], v[l], temp[l], salt[l]].iter().zip(&on_levels) {
                let profile: Vec<f64> = field.iter().map(|level| level[node]).collect();
                largest = largest.max((got - at_depth(&centres, &profile, d)).abs());
            }
        }
    }
    println!(
        "{checked} band columns of the box against the run's profile at their layer depths \
         ({below} layers below the run's bed): the largest difference {largest:.2e}"
    );
    assert!(checked >= 60, "{checked} columns");
    assert!(below > 0, "no layer below the run's bed");
    // The frames are f32: 2e-6 of 34
    assert!(largest < 2e-5, "{largest}");
    // The stratification comes through: 14 °C above 6 m, 10 °C below 14 m
    assert!(temp[9] > 13.5 && temp[0] < 10.5, "{temp:?}");

    // The box's run follows the run's tide at the head
    let report = file.run_on(&domain, &mut |_| {}).unwrap();

    // It started from the run's state (`start = "run"`): its first frame is
    // the run's η and ū at its nodes, the run's T and S at its own layer
    // depths, and a velocity profile whose depth mean is ū
    let run_start = frame_at(30.0);
    let (eta0, ubar0) = (
        transfer.apply(&wide(&run_start.eta)),
        transfer.apply(&wide(&run_start.u)),
    );
    let column0 = |field: usize, node: usize| -> Vec<f64> {
        (0..nl_run)
            .map(|l| {
                let level: Vec<f32> = run_start.layers[field]
                    .iter()
                    .skip(l)
                    .step_by(nl_run)
                    .copied()
                    .collect();
                transfer.value_at(node, &wide(&level))
            })
            .collect()
    };
    let mut box_file = SnapshotReader::open(dir.path().join("box").join("box.dgsnap")).unwrap();
    let box_levels = box_file.header().levels.clone().unwrap();
    let first = box_file.read_frame(0).unwrap();
    assert_eq!(first.t, 0.0);
    let (b_u, b_temp, b_salt) = (
        &first.layers[box_levels.field("u").unwrap()],
        &first.layers[box_levels.field("temp").unwrap()],
        &first.layers[box_levels.field("salt").unwrap()],
    );
    let mut worst = [0.0_f64; 4];
    for node in (0..domain.mesh.n_elements * nn).step_by(7) {
        worst[0] = worst[0].max((f64::from(first.eta[node]) - eta0[node]).abs());
        worst[1] = worst[1].max((f64::from(first.u[node]) - ubar0[node]).abs());
        let run_depth = eta0[node] + 20.0;
        let centres: Vec<f64> = run_sigma.iter().map(|s| -s * run_depth).collect();
        let (temp_run, salt_run) = (column0(fields[2], node), column0(fields[3], node));
        let column: Vec<f64> = (0..10).map(|l| f64::from(b_u[node * 10 + l])).collect();
        worst[2] = worst[2]
            .max((box_levels.sigma.depth_average(&column) - f64::from(first.u[node])).abs());
        for (l, &s) in sigma.sigma_rho().iter().enumerate() {
            let d = -s * (eta0[node] + 30.0);
            for (got, profile) in [(b_temp, &temp_run), (b_salt, &salt_run)] {
                worst[3] = worst[3]
                    .max((f64::from(got[node * 10 + l]) - at_depth(&centres, profile, d)).abs());
            }
        }
    }
    println!(
        "the box's first frame against the run's state at its nodes: η {:.1e} m, ū {:.1e} m/s, \
         the profile's depth mean against ū {:.1e} m/s, T and S {:.1e}",
        worst[0], worst[1], worst[2], worst[3]
    );
    assert!(worst.iter().all(|&w| w < 1e-4), "{worst:?}");
    assert!(
        report.notes.iter().any(
            |n| n.starts_with("started from the parent run's η, ū, v̄ at")
                && n.contains("their mean profile the reference")
        ),
        "{:?}",
        report.notes
    );
    assert!(
        report
            .notes
            .iter()
            .any(|n| n.starts_with("open faces: nested in the run's u, v, T, S at this grid's")),
        "{:?}",
        report.notes
    );
    let (run_head, box_head) = (&parent.stations[0], &report.stations[0]);
    let (mut eta_gap, mut speed_gap, mut n) = (0.0_f64, 0.0_f64, 0);
    for (i, &t) in box_head.time_s.iter().enumerate() {
        let at = t + 1800.0;
        let Some(j) = run_head.time_s.iter().position(|&x| (x - at).abs() < 1e-6) else {
            continue;
        };
        eta_gap = eta_gap.max((box_head.eta_m[i] - run_head.eta_m[j]).abs());
        speed_gap = speed_gap.max(
            (box_head.u_m_s[i] - run_head.u_m_s[j]).hypot(box_head.v_m_s[i] - run_head.v_m_s[j]),
        );
        n += 1;
    }
    println!(
        "the box's head against the run's over its half hour ({n} records): |Δη| ≤ {:.1} mm, \
         |Δū| ≤ {:.1} mm/s",
        1e3 * eta_gap,
        1e3 * speed_gap
    );
    assert!(n >= 6, "{n} records");
    // 0.9 mm and 0.3 mm/s (2026-11-30)
    assert!(eta_gap < 5e-3 && speed_gap < 5e-3, "{eta_gap}, {speed_gap}");
}

/// A box whose depth-mean flow has a bed of its own (`[bathymetry.slopes_3d]
/// layers_only`) starts with its parent run's current as the flow's: the
/// layers, on another bed, carry the same transport `u (η − B)`, at another
/// speed (regression 2026-12-25: they took the speed, so the flow started
/// at `D′/D` of the parent's).
#[test]
fn a_3d_box_over_two_beds_starts_with_its_parent_runs_current() {
    let dir = tempfile::tempdir().unwrap();
    let (_, snapshot) = stratified_channel(dir.path());
    // 120 m at the west side to 20 m at the east, 7 m up and down within an
    // element: the layers' bed keeps 5 % of its depth. (The run brings the
    // tide, so the case has none of its own to take the bed's levels from)
    let bed = "ramp = { from_m = [-1550.0, 0.0], to_m = [1550.0, 0.0], depth_m = [120.0, 20.0] }\n\
               water_levels_m = [-0.5, 0.5]\n\
               slopes_3d = { r_max = 0.05, free_depth_m = 5.0, layers_only = true }";
    let file = box_in_stratified_channel(dir.path(), &snapshot, bed, 2.0);
    let domain = file.build_domain().unwrap();
    let own = &domain.flow_bed.as_ref().expect("two beds").data;
    file.run_on(&domain, &mut |_| {}).unwrap();

    let mut run = SnapshotReader::open(&snapshot).unwrap();
    let mut boxed = SnapshotReader::open(dir.path().join("box").join("box.dgsnap")).unwrap();
    let (run_header, header) = (run.header().clone(), boxed.header().clone());
    assert_eq!(header.bathymetry, domain.bathymetry.data, "the layers' bed");
    let at_box = MeshTransfer2D::new(
        &run_header.mesh,
        &DGOperators2D::new(run_header.order),
        &box_in_channel(&header),
        &domain.ops,
    );
    let i = run.times().unwrap().iter().position(|&t| t == 1800.0);
    let start = run.read_frame(i.expect("a frame at 30 minutes")).unwrap();
    let wide = |f: &[f32]| f.iter().map(|&x| f64::from(x)).collect::<Vec<f64>>();
    let (eta, u) = (
        at_box.apply(&wide(&start.eta)),
        at_box.apply(&wide(&start.u)),
    );
    let first = boxed.read_frame(0).unwrap();
    let levels = header.levels.as_ref().unwrap();
    let layers = &first.layers[levels.field("u").unwrap()];
    let nl = header.n_levels();
    // The flow's current against the run's, the layers' against it, and the
    // layers' own mean against their depth mean (m/s)
    let (mut flow, mut layers_off, mut mean_off) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (node, (&b, &b_own)) in header.bathymetry.iter().zip(own).enumerate() {
        let ubar = f64::from(first.u[node]);
        let transport = ubar * (eta[node] - b);
        flow = flow.max((transport / (eta[node] - b_own) - u[node]).abs());
        layers_off = layers_off.max((ubar - u[node]).abs());
        let column: Vec<f64> = (0..nl).map(|l| f64::from(layers[node * nl + l])).collect();
        mean_off = mean_off.max((levels.sigma.depth_average(&column) - ubar).abs());
    }
    println!(
        "the box's first frame over two beds: its flow's current {flow:.1e} m/s off the run's, \
         its layers' {layers_off:.1e}, their profile's depth mean {mean_off:.1e} off theirs"
    );
    // 1.5e-10, 1.5e-10 and 9.2e-4 m/s (2026-12-25)
    assert!(flow < 1e-8 && mean_off < 1e-8, "{flow}, {mean_off}");
    assert!(layers_off > 3e-4, "the beds differ: {layers_off}");
}

/// Where the two runs do not overlap. A parent with a shore (its bed rising
/// out of the water to the east, a frame of a field that is linear in x, y
/// and t) and a box that reaches over that shore and 57 m beyond the
/// parent's mesh, on its own projection and a clock 40 s later:
///
/// - over the parent's wet elements a node takes the parent's polynomial
///   at its position and time (through both projections and both clocks);
/// - over an element with a dry node, that element's nearest wet node;
/// - over a dry element, and beyond the mesh (the nearest point of it, a
///   dry one here), the level of the nearest node that has water, at rest;
/// - farther from the mesh than the gap allowed, an error; and a box that
///   is not placed cannot nest in a run that is.
#[test]
fn a_node_outside_its_parents_water_takes_the_nearest_water() {
    use dgcom::boundary::{RunChild, RunNestOptions, RunParent, RunParentError};
    use dgcom::io::SnapshotWriter;
    use dgcom::mesh::BoundaryTag;
    use dgcom::source::SpongeProfile;
    use dgcom::time::ModelClock;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("parent.dgsnap");
    // The parent: 5 × 2 elements of 100 m at P1; the bed −10 m to x = 300,
    // then rising 12 m per 100 m: +2 at 400 (dry), +14 at 500
    let p_ops = DGOperators2D::new(1);
    let p_mesh = Mesh2D::uniform_rectangle(0.0, 500.0, 0.0, 200.0, 5, 2);
    let p_nodes: Vec<[f64; 2]> = (0..p_mesh.n_elements * p_ops.n_nodes)
        .map(|p| {
            let (k, i) = (p / p_ops.n_nodes, p % p_ops.n_nodes);
            p_mesh.reference_to_physical(ElementIndex::new(k), p_ops.nodes_r[i], p_ops.nodes_s[i])
        })
        .collect();
    let bed_at = |x: f64| -10.0 + 0.12 * (x - 300.0).max(0.0);
    let p_bed: Vec<f64> = p_nodes.iter().map(|&[x, _]| bed_at(x)).collect();
    let eta = |x: f64, t: f64| 0.5 + 1e-3 * x + 1e-3 * t;
    let u = |y: f64, t: f64| 0.2 + 1e-3 * y + 1e-3 * t;
    let p_clock = ModelClock::parse("2025-08-24T00:00:00Z").unwrap();
    let p_projection = LocalProjection::new(63.0, 8.0);
    let mut writer = SnapshotWriter::create(
        &path,
        &p_mesh,
        &p_ops,
        &p_bed,
        Some(&p_clock),
        &[("projection", "local,63,8")],
        0.05,
    )
    .unwrap();
    for t in [0.0, 100.0] {
        let wet = |x: f64| eta(x, t) - bed_at(x) > 0.05;
        let field = |f: &dyn Fn(f64, f64) -> f64| -> Vec<f32> {
            p_nodes.iter().map(|&[x, y]| f(x, y) as f32).collect()
        };
        writer
            .write_fields(
                t,
                &field(&|x, _| if wet(x) { eta(x, t) } else { bed_at(x) }),
                &field(&|x, y| if wet(x) { u(y, t) } else { 0.0 }),
                &field(&|x, _| if wet(x) { -0.1 } else { 0.0 }),
                &[],
                &[],
            )
            .unwrap();
    }
    drop(writer);

    // The box: 8 × 4 elements of 50 × 40 m at P2 about the parent's
    // (257, 100), open all round: the parent's x from 157 to 557
    let ops = DGOperators2D::new(2);
    let mesh =
        Mesh2D::uniform_rectangle_with_bc(-100.0, 300.0, -80.0, 80.0, 8, 4, BoundaryTag::Open);
    let (lat, lon) = p_projection.xy_to_geo(257.0, 100.0);
    let projection = LocalProjection::new(lat, lon);
    let clock = ModelClock::new(p_clock.unix(40.0));
    let bed = vec![-10.0; mesh.n_elements * ops.n_nodes];
    let child = RunChild {
        mesh: &mesh,
        ops: &ops,
        bed: &bed,
        flow_bed: None,
        whole_elements: None,
        projection: Some(projection),
        clock: Some(clock),
    };
    let options = |max_gap: f64| RunNestOptions {
        band: (0.0, SpongeProfile::Cosine),
        max_gap,
        ..RunNestOptions::default()
    };
    let nested = RunParent::new(
        &path,
        &child,
        &[BoundaryTag::Open],
        &options(60.0),
        (0.0, 50.0),
    )
    .unwrap();
    let summary = *nested.summary();
    assert!(!summary.same_mesh);
    assert_eq!(summary.time_shift, 40.0);
    assert_eq!(
        (summary.frames, summary.first, summary.last),
        (2, -40.0, 60.0)
    );
    assert!(
        summary.outside > 0 && (summary.largest_gap - 57.0).abs() < 0.1,
        "{summary:?}"
    );
    assert!(summary.partly_dry > 0 && summary.dry > 0, "{summary:?}");

    // At 10 s of the box's time, 50 s of the parent's
    let (t, t_parent) = (10.0, 50.0);
    let (mut wet, mut partly, mut dry) = (0, 0, 0);
    for node in 0..mesh.n_elements * ops.n_nodes {
        let Some((got_eta, (got_u, got_v))) = nested.state_at(node, t, -10.0) else {
            continue;
        };
        let (k, i) = (node / ops.n_nodes, node % ops.n_nodes);
        let [xc, yc] =
            mesh.reference_to_physical(ElementIndex::new(k), ops.nodes_r[i], ops.nodes_s[i]);
        let (lat, lon) = projection.xy_to_geo(xc, yc);
        let (x, y) = p_projection.geo_to_xy(lat, lon);
        // The parent's element columns end at 100, 200, …: the box's nodes
        // lie 7 m off them
        let expected = if x < 300.0 {
            wet += 1;
            (eta(x, t_parent), u(y, t_parent), -0.1)
        } else if x < 400.0 {
            // The element's wet nodes are at x = 300: the nearer in y
            partly += 1;
            let corner = if y.rem_euclid(100.0) < 50.0 {
                y.div_euclid(100.0) * 100.0
            } else {
                y.div_euclid(100.0) * 100.0 + 100.0
            };
            (eta(300.0, t_parent), u(corner, t_parent), -0.1)
        } else {
            // Dry, or beyond the mesh: the nearest node with water is one
            // of the partly dry elements' (the level at x = 300), at rest
            dry += 1;
            (eta(300.0, t_parent), 0.0, 0.0)
        };
        let off = (got_eta - expected.0)
            .abs()
            .max((got_u - expected.1).abs())
            .max((got_v - expected.2).abs());
        assert!(
            off < 2e-6,
            "at the parent's ({x:.1}, {y:.1}): ({got_eta}, {got_u}, {got_v}) against {expected:?}"
        );
    }
    assert!(wet > 20 && partly > 8 && dry > 20, "{wet}, {partly}, {dry}");

    // 57 m beyond the mesh is too far for a gap of 50 m
    let too_far = RunParent::new(
        &path,
        &child,
        &[BoundaryTag::Open],
        &options(50.0),
        (0.0, 50.0),
    );
    assert!(
        matches!(too_far, Err(RunParentError::Outside { gap, .. }) if (gap - 57.0).abs() < 0.1),
        "{:?}",
        too_far.err()
    );
    // A box that is not placed, in a run that is
    let unplaced = RunChild {
        projection: None,
        ..child
    };
    let refused = RunParent::new(
        &path,
        &unplaced,
        &[BoundaryTag::Open],
        &options(60.0),
        (0.0, 50.0),
    );
    assert!(
        matches!(refused, Err(RunParentError::Placement(_))),
        "{:?}",
        refused.err()
    );
    // A box with a start time in a run without a clock, on another mesh
    let unclocked = dir.path().join("unclocked.dgsnap");
    let mut writer = SnapshotWriter::create(
        &unclocked,
        &p_mesh,
        &p_ops,
        &p_bed,
        None,
        &[("projection", "local,63,8")],
        0.05,
    )
    .unwrap();
    let still = vec![0.0_f32; p_nodes.len()];
    writer
        .write_fields(0.0, &still, &still, &still, &[], &[])
        .unwrap();
    writer
        .write_fields(100.0, &still, &still, &still, &[], &[])
        .unwrap();
    drop(writer);
    let no_clock = RunParent::new(
        &unclocked,
        &child,
        &[BoundaryTag::Open],
        &options(60.0),
        (0.0, 50.0),
    );
    assert!(
        matches!(no_clock, Err(RunParentError::Clock(_))),
        "{:?}",
        no_clock.err()
    );

    // Transport scaling: over a box bed twice as deep as the parent's 10 m
    // the parent's current is halved (η and the bed's 10 m against 20 m), by
    // at most the factor given
    let scaled = |factor: f64| {
        let options = RunNestOptions {
            transport_scaling: Some(factor),
            ..options(60.0)
        };
        RunParent::new(&path, &child, &[BoundaryTag::Open], &options, (0.0, 50.0)).unwrap()
    };
    let node = (0..mesh.n_elements * ops.n_nodes)
        .find(|&node| {
            let (k, i) = (node / ops.n_nodes, node % ops.n_nodes);
            let [xc, _] =
                mesh.reference_to_physical(ElementIndex::new(k), ops.nodes_r[i], ops.nodes_s[i]);
            nested.state_at(node, t, -10.0).is_some() && xc + 257.0 < 290.0
        })
        .expect("a face node over the parent's flat bed");
    let (eta_p, (u_p, v_p)) = nested.state_at(node, t, -20.0).unwrap();
    let (_, (u_3, _)) = scaled(3.0).state_at(node, t, -20.0).unwrap();
    let (_, (u_1, v_1)) = scaled(1.25).state_at(node, t, -20.0).unwrap();
    let ratio = (eta_p + 10.0) / (eta_p + 20.0);
    assert!(
        (u_3 - ratio * u_p).abs() < 1e-12,
        "{u_3} against {ratio} × {u_p}"
    );
    assert!((u_1 - u_p / 1.25).abs() < 1e-12 && (v_1 - v_p / 1.25).abs() < 1e-12);

    // On the parent's own mesh (a cut-out: here all of it) the velocity is
    // the parent's as it is, over any bed; scaled by the factor asked for
    // (regression 2026-12-25: that was dropped there); and the transport
    // whatever the factor for a child whose depth-mean flow has a bed of
    // its own, 2D or 3D
    let own_mesh =
        Mesh2D::uniform_rectangle_with_bc(0.0, 500.0, 0.0, 200.0, 5, 2, BoundaryTag::Open);
    let whole: Vec<usize> = (0..p_mesh.n_elements).collect();
    let deep = vec![-50.0; p_bed.len()];
    let cut_out = |scaling: Option<f64>, flow_bed: Option<&[f64]>| {
        let child = RunChild {
            mesh: &own_mesh,
            ops: &p_ops,
            bed: &deep,
            flow_bed,
            whole_elements: Some(&whole),
            projection: Some(p_projection),
            clock: Some(p_clock),
        };
        let options = RunNestOptions {
            transport_scaling: scaling,
            ..options(0.0)
        };
        let nested =
            RunParent::new(&path, &child, &[BoundaryTag::Open], &options, (0.0, 90.0)).unwrap();
        assert!(nested.summary().same_mesh);
        // (the corner at the origin, over the parent's 10 m)
        let (eta, velocity) = nested.state_at(0, 0.0, -50.0).unwrap();
        (eta, velocity.0, nested.summary().depth_ratios)
    };
    let (eta_0, u_0, ratios) = cut_out(None, None);
    assert!(
        (u_0 - u(0.0, 0.0)).abs() < 1e-7 && ratios.is_none(),
        "{u_0}"
    );
    let ratio = (eta_0 + 10.0) / (eta_0 + 50.0);
    let (_, u_scaled, ratios) = cut_out(Some(3.0), None);
    assert!((u_scaled - u_0 / 3.0).abs() < 1e-12, "{u_scaled}");
    assert_eq!(ratios, Some((0.2, 0.2, 0.2)));
    for scaling in [None, Some(3.0)] {
        let (_, u_two, _) = cut_out(scaling, Some(&deep));
        assert!(
            (u_two - ratio * u_0).abs() < 1e-12,
            "{u_two} against {ratio} × {u_0}"
        );
    }

    // The parent's frames end at 60 s of the box's time
    let late = RunParent::new(
        &path,
        &child,
        &[BoundaryTag::Open],
        &options(60.0),
        (0.0, 90.0),
    );
    assert!(
        matches!(late, Err(RunParentError::Window { .. })),
        "{:?}",
        late.err()
    );
}
