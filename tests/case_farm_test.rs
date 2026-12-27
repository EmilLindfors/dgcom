//! Gates for a farm's report (`[farm.report]`, `dgcom farm`, TODO F.1): three
//! cages across a tidal channel, from the snapshots of case runs with their
//! drag, without it and with a tenth of it.
//!
//! 1. The drag on the farm is the cages' by hand in the current there, the
//!    wake is a slower current down-stream, and the control's is about its
//!    share of it. The numbers are the same from a region's file, and a branch
//!    of the open run is compared from its restart on.
//! 2. In 3D the layers within the nets' depth are slowed more than the one
//!    below them, and the force is the layers'.
//! 3. On its moorings the farm gives down-current, and the lines up-current
//!    carry it.
//! 4. Runs that cannot be compared are refused, naming why, and so are
//!    moorings in a 3D run whose layers lie on another bed than its
//!    depth-mean flow.

use std::fs;
use std::path::Path;

use dgcom::case::{CaseFile, FarmReport};
use dgcom::io::{CoordinateProjection, LocalProjection};
use dgcom::source::{RHO_WATER, net_reach};

const ORIGIN: (f64, f64) = (63.7, 8.5);
const NET_DEPTH: f64 = 15.0;

/// Write the site file: three cages across the channel at `x` (m), in a frame
/// of 400 m cells with a line along the channel from each of its plates and
/// one to the side from each of its corners.
fn write_site(dir: &Path, x: f64) {
    let projection = LocalProjection::new(ORIGIN.0, ORIGIN.1);
    let mut site = String::from("site 1 TEST\n");
    for y in [600.0, 1000.0, 1400.0] {
        let (lat, lon) = projection.xy_to_geo(x, y);
        site += &format!("cage {lon} {lat} 25 {NET_DEPTH}\n");
    }
    let at = |x: f64, y: f64| {
        let (lat, lon) = projection.xy_to_geo(x, y);
        format!("{lon} {lat}")
    };
    for (dx, y) in [
        (-200.0, 400.0),
        (200.0, 400.0),
        (200.0, 1600.0),
        (-200.0, 1600.0),
    ] {
        site += &format!("boundary {}\n", at(x + dx, y));
    }
    for (side, dx) in [("W", -1.0), ("E", 1.0)] {
        for (i, y) in [400.0, 800.0, 1200.0, 1600.0].into_iter().enumerate() {
            let (top, bottom) = (at(x + dx * 200.0, y), at(x + dx * 450.0, y));
            site += &format!("mooring {top} {bottom} farm depth=20 id={side}{i}\n");
        }
    }
    for (side, y, dy) in [("S", 400.0, -250.0), ("N", 1600.0, 250.0)] {
        for (i, dx) in [-200.0, 200.0].into_iter().enumerate() {
            let (top, bottom) = (at(x + dx, y), at(x + dx, y + dy));
            site += &format!("mooring {top} {bottom} farm depth=20 id={side}{i}\n");
        }
    }
    fs::write(dir.join("site.txt"), site).unwrap();
}

/// Write the case: a 10 × 2 km channel, 20 m deep, whose tide comes in at one
/// end, and its farm, of which the three runs differ in the drag alone.
fn write_case(dir: &Path, hours: f64, [nx, ny]: [usize; 2], rest: &str) {
    write_site(dir, 5000.0);
    let projection = LocalProjection::new(ORIGIN.0, ORIGIN.1);
    let (south, west) = projection.xy_to_geo(3000.0, -100.0);
    let (north, east) = projection.xy_to_geo(7000.0, 2100.0);
    let text = format!(
        r#"
        [run]
        name = "channel"
        duration_hours = {hours}
        [mesh]
        origin = {{ lat = {}, lon = {} }}
        [mesh.rectangle]
        x_m = [0.0, 10000.0]
        y_m = [0.0, 2000.0]
        nx = {nx}
        ny = {ny}
        west = "open"
        east = "tidal"
        [bathymetry]
        depth_m = 20.0
        [[boundary]]
        tag = "open"
        [boundary.tide]
        ramp_hours = 0.5
        constituents = [{{ name = "M2", amplitude_m = 1.0 }}]
        [[boundary]]
        tag = "tidal"
        still = {{}}
        [farm]
        site = "site.txt"
        cone_depth_m = 6.0
        sinker_kg_per_m = 20.0
        cage_spacing_m = 400.0
        [farm.report]
        open = "open"
        control = "control"
        [output]
        directory = "cages"
        interval_minutes = 10.0
        spinup_hours = 0.5
        [[output.region]]
        name = "farm"
        bbox = [{west}, {south}, {east}, {north}]
        interval_minutes = 5.0
        {rest}
        "#,
        ORIGIN.0, ORIGIN.1
    );
    fs::write(dir.join("case.toml"), text).unwrap();
}

fn case(dir: &Path, sets: &[&str]) -> CaseFile {
    let sets: Vec<String> = sets.iter().map(|s| s.to_string()).collect();
    CaseFile::read(&dir.join("case.toml"), &sets).unwrap()
}

fn run(dir: &Path, sets: &[&str]) {
    let file = case(dir, sets);
    let domain = file.build_domain().unwrap();
    file.run_on(&domain, &mut |_| {}).unwrap();
}

fn report(dir: &Path, sets: &[&str]) -> FarmReport {
    case(dir, sets).farm_report().unwrap()
}

/// The three runs, each into the directory of its name.
fn run_three(dir: &Path) {
    run(dir, &["farm.drag_share=0", "output.directory=open"]);
    run(dir, &["farm.drag_share=0.1", "output.directory=control"]);
    run(dir, &[]);
}

/// `[farm.moorings]` given after the run: the farm gives down-current, by
/// more the harder it is pulled, the lines up-current take the drag and the
/// files have every line.
fn a_moored_farm_leans_on_its_lines_up_current(dir: &Path) {
    assert!(report(dir, &[]).moorings.is_none());
    assert!(!dir.join("cages/farm_moorings.csv").exists());
    let r = report(
        dir,
        &[
            "farm.moorings.pretension_kn=15",
            "farm.moorings.frame_depth_m=5",
            "farm.moorings.chain_m=20",
        ],
    );
    let loads = r.moorings.as_ref().unwrap();
    let ids: Vec<&str> = loads.moorings.lines().iter().map(|l| &l.id[..]).collect();
    let along = ["W0", "W1", "W2", "W3", "E0", "E1", "E2", "E3"];
    assert_eq!(
        (&ids[..8], &ids[8..]),
        (&along[..], &["S0", "S1", "N0", "N1"][..])
    );
    assert!(
        loads
            .rest
            .anchor
            .iter()
            .all(|t| (t[1] / 15e3 - 1.0).abs() < 0.05)
    );
    let mut pulled: Vec<(f64, f64)> = Vec::new();
    for (k, state) in loads.states.iter().enumerate() {
        let force = r.cages.record.force(k)[0];
        let ([x, y], _) = state.farm_offset();
        if force.abs() < 2e3 {
            continue;
        }
        assert!(
            x * force > 0.0 && y.abs() < 0.2 * x.abs(),
            "{force} {x} {y}"
        );
        pulled.push((force.abs(), x.abs()));
        let side = |lines: std::ops::Range<usize>| -> f64 {
            state.anchor[lines].iter().map(|t| t[1]).sum()
        };
        // Lines along the channel: the sides' difference is the drag, but for
        // their slope of 15 m in 250
        let (west, east) = (side(0..4), side(4..8));
        assert!(
            ((west - east) / force - 1.0).abs() < 0.03,
            "{west} {east} {force}"
        );
    }
    pulled.sort_by(|a, b| a.0.total_cmp(&b.0));
    assert!(
        pulled.len() > 8 && pulled.windows(2).all(|w| w[0].1 < w[1].1),
        "{pulled:?}"
    );
    let read = |name: &str| fs::read_to_string(dir.join("cages").join(name)).unwrap();
    let (lines, series) = (read("farm_moorings.csv"), read("farm_mooring_series.csv"));
    assert_eq!((lines.lines().count(), series.lines().count()), (13, 20));
    assert!(lines.lines().all(|l| l.split(',').count() == 12), "{lines}");
    assert!(series.lines().all(|l| l.split(',').count() == 6 + 12));

    assert!(loads.design.is_empty() && !dir.join("cages/farm_mooring_design.csv").exists());

    a_design_current_is_held_as_the_runs_own(dir);

    let refused = |sets: &[&str]| case(dir, sets).farm_report().err().unwrap().to_string();
    let e = refused(&["farm.moorings.chain_m=300"]);
    assert!(e.contains("no longer than its chain"), "{e}");
    let site = fs::read_to_string(dir.join("site.txt")).unwrap();
    for (changed, why) in [
        // A certificate of the older format: the main lines alone, no depths
        (site.replacen(" depth=20", "", 1), "line W0 has no depth"),
        // One that counts more lines than it lists
        (
            format!("{site}missing_lines 5\n"),
            "lists 12 lines on the farm and counts 5 more",
        ),
        // Another mooring than a frame
        (
            site.replacen("id=W0", "id=W0 system=catenary", 1),
            "another mooring than a frame (Catenary)",
        ),
    ] {
        fs::write(dir.join("site.txt"), changed).unwrap();
        let e = refused(&["farm.moorings.chain_m=20"]);
        assert!(e.contains(why), "{e}");
    }
    fs::write(dir.join("site.txt"), site).unwrap();
}

/// `design_currents`: each cage takes the drag of the one current by hand,
/// the lines against it carry it, and the file has a row for each.
fn a_design_current_is_held_as_the_runs_own(dir: &Path) {
    let currents = [(90.0_f64, 0.6), (0.0, 0.3)];
    let list = currents.map(|(to, u)| format!("{{ toward_deg = {to}, speed_m_s = {u} }}"));
    let r = report(
        dir,
        &[
            "farm.moorings.frame_depth_m=5",
            "farm.moorings.chain_m=20",
            &format!("farm.moorings.design_currents=[{}]", list.join(", ")),
        ],
    );
    let loads = r.moorings.as_ref().unwrap();
    let cages = case(dir, &[]).build_domain().unwrap().cages;
    assert_eq!(loads.design.len(), 2);
    for (load, (to, u)) in loads.design.iter().zip(currents) {
        let by_hand: f64 = cages
            .iter()
            .map(|c| {
                let netting =
                    c.drag_per_length * net_reach(c.give, u * u) + c.tangential_drag_per_length;
                let area = std::f64::consts::PI * 25.0_f64.powi(2);
                0.5 * RHO_WATER * netting * (NET_DEPTH + 3.0) * area * u * u
            })
            .sum();
        let (east, north) = to.to_radians().sin_cos();
        let along = load.force[0] * east + load.force[1] * north;
        assert!((along / by_hand - 1.0).abs() < 0.01, "{along} {by_hand}");
        let line = |i: usize| load.state.anchor[i][1];
        // West lines (0–3) against east (4–7); south (8, 9) against north
        let (against, with): (f64, f64) = if to == 90.0 {
            ((0..4).map(line).sum(), (4..8).map(line).sum())
        } else {
            ((8..10).map(line).sum(), (10..12).map(line).sum())
        };
        // All of it but the little that the lines across the current take
        let carried = (against - with) / along;
        assert!((0.95..1.02).contains(&carried), "{to}: {carried}");
        let (i, share) = loads.moorings.most_loaded(&load.state);
        assert!(if to == 90.0 {
            i < 4
        } else {
            (8..10).contains(&i)
        });
        assert!((share - line(i) / 500e3).abs() < 1e-12);
    }
    let text = fs::read_to_string(dir.join("cages/farm_mooring_design.csv")).unwrap();
    let rows: Vec<&str> = text.lines().collect();
    assert_eq!(rows.len(), 3);
    assert!(rows.iter().all(|l| l.split(',').count() == 4 + 5 + 12));
    assert!(rows[1].starts_with("90.0,0.600,") && rows[2].starts_with("0.0,0.300,"));
}

#[test]
fn a_farms_report_finds_its_drag_and_its_wake() {
    let dir = tempfile::tempdir().unwrap();
    let dir = dir.path();
    write_case(
        dir,
        3.0,
        [40, 8],
        "[physics]\nfriction = { manning = 0.025 }\n\
         [restart]\ninterval_hours = 1.0\nkeep = true",
    );
    run_three(dir);
    let whole = report(dir, &[]);
    let r = &whole;

    // 0.5 to 3 h, for that holds no whole M2 period
    assert_eq!(r.window_s, [1800.0, 10800.0]);
    let (cages, control, open) = (&r.cages, r.control.as_ref(), r.open.as_ref());
    let (control, open) = (control.unwrap(), open.unwrap());
    assert!((control.drag_share - 0.1).abs() < 1e-9);
    assert_eq!(cages.record.times().len(), 19);

    // The drag, by hand: ½ ρ C_d a V |u| u of three cages of 25 m radius in
    // the current at the centre, V down to where it lifts the nets
    let farm = case(dir, &[]).build_domain().unwrap().cages;
    for (run, share, within) in [(cages, 1.0, 0.3), (control, 0.1, 0.03)] {
        let mut largest = 0.0_f64;
        for (k, u) in run.record.centre().iter().enumerate() {
            let f = run.record.force(k);
            let per_speed = farm.iter().map(|c| {
                let area = std::f64::consts::PI * 25.0_f64.powi(2);
                let reach = net_reach(c.give, u[0] * u[0] + u[1] * u[1]);
                let netting = c.drag_per_length * reach + c.tangential_drag_per_length;
                0.5 * share * RHO_WATER * netting * (NET_DEPTH + 3.0) * area
            });
            let by_hand = per_speed.sum::<f64>() * u[0].hypot(u[1]) * u[0];
            if u[0].abs() > 0.02 {
                largest = largest.max((f[0] / by_hand - 1.0).abs());
            }
        }
        // The three stand abreast in one current, but for what the farm does
        // to it: the middle cage's is the slowest
        println!("drag, {share} of it: within {largest:.3} of the centre's current's");
        assert!(largest < within, "{largest}");
        assert!(run.current.mean_drag > 0.0 && run.current.max_drag.0 > run.current.mean_drag);
    }
    assert!((0..19).all(|k| open.record.force(k) == [0.0, 0.0]));
    // How far down the nets hang, on average and in the strongest current at
    // the cage
    for (&[mean, least], &speed) in cages
        .current
        .net_reach
        .iter()
        .zip(&cages.current.cage_speeds)
    {
        let at = |u: f64| net_reach(farm[0].give, u * u);
        println!("nets at {mean:.3} of their depth, at the least {least:.3}");
        assert!(least < mean && mean < 1.0 && least < at(speed));
        assert!(least > at(1.1 * cages.current.max_speed), "{least}");
    }

    // The current runs along the channel, and is slower behind the farm
    let along = r.tide.axis[0].abs();
    assert!(along > 0.999, "{:?}", r.tide.axis);
    let (wake, floor) = (cages.wake.as_ref().unwrap(), control.wake.as_ref().unwrap());
    assert!(open.wake.is_none());
    let d = (0..2)
        .max_by(|&a, &b| r.tide.share[a].total_cmp(&r.tide.share[b]))
        .unwrap();
    let at = |distance: f64| {
        let j = dgcom::analysis::RAY_M.iter().position(|&x| x == distance);
        [wake.along[d][j.unwrap()], floor.along[d][j.unwrap()]]
    };
    let [behind, behind_floor] = at(200.0);
    let [ahead, _] = at(-400.0);
    println!("deficit 200 m behind {behind:.4} (control {behind_floor:.4}), ahead {ahead:.4}");
    assert!(
        behind > 0.05 && behind > 1.5 * ahead.abs(),
        "{behind} {ahead}"
    );
    let share = behind_floor / behind;
    assert!((0.08..0.2).contains(&share), "the control's share {share}");
    assert!(cages.current.mean_speed < control.current.mean_speed);
    assert!(control.current.mean_speed < open.current.mean_speed);

    // The files the map script and a plot read
    let read = |name: &str| fs::read_to_string(dir.join("cages").join(name)).unwrap();
    let map = read("farm_wake.csv");
    let header = map.lines().next().unwrap();
    for column in [
        "residual_u_open",
        "residual_v_cages",
        "speed_control",
        ",deficit_90",
        ",deficit_270",
        "floor_deficit_90",
    ] {
        assert!(header.contains(column), "{column}: {header}");
    }
    let columns = header.split(',').count();
    assert_eq!(map.lines().count(), 1 + r.grid.n_points());
    assert!(map.lines().all(|l| l.split(',').count() == columns));
    let series = read("farm_series.csv");
    assert_eq!(series.lines().count(), 1 + 19);
    let columns = series.lines().next().unwrap().split(',').count();
    assert!(series.lines().all(|l| l.split(',').count() == columns));
    let nets = read("farm_cages.csv");
    assert_eq!(nets.lines().count(), 1 + 3);
    assert!(nets.lines().all(|l| l.split(',').count() == 5), "{nets}");

    // The region's file has the same elements at the farm, twice as often
    let region = report(
        dir,
        &["farm.report.region=farm", "farm.report.window_m=900"],
    );
    assert_eq!(region.cages.record.times().len(), 37);
    for (k, &t) in cages.record.times().iter().enumerate() {
        let j = region.cages.record.times().iter().position(|&s| s == t);
        let j = j.unwrap();
        assert_eq!(region.cages.record.centre()[j], cages.record.centre()[k]);
        let (a, b) = (region.cages.record.force(j), cages.record.force(k));
        assert!(
            (a[0] - b[0]).abs() < 1e-6 * b[0].abs() + 1e-9,
            "{a:?} {b:?}"
        );
    }

    a_moored_farm_leans_on_its_lines_up_current(dir);

    // A branch from the open run's state at 1 h: compared from there on, with
    // the open run it left
    run(
        dir,
        &[
            "output.directory=branch",
            "restart.from=open/channel_001.00h.restart",
            "restart.changes=[\"farm\"]",
        ],
    );
    let branch = report(dir, &["output.directory=branch", "output.spinup_hours=1.5"]);
    let times = branch.cages.record.times();
    assert!(times[0] >= 3600.0 && *times.last().unwrap() == 10800.0);
    assert_eq!(branch.window_s, [5400.0, 10800.0]);
    let last = |r: &FarmReport| *r.cages.record.centre().last().unwrap();
    // Two hours on the branch has the caged run's current again
    let (a, b) = (last(&branch), last(&whole));
    assert!((a[0] - b[0]).abs() < 0.02, "{a:?} {b:?}");
    assert!(
        !branch
            .notes
            .iter()
            .any(|n| n.contains("in more than the farm")),
        "{:?}",
        branch.notes
    );
}

#[test]
fn a_farm_in_3d_slows_the_layers_its_nets_reach() {
    let dir = tempfile::tempdir().unwrap();
    let dir = dir.path();
    write_case(
        dir,
        1.5,
        [20, 4],
        "[three_d]\nlevels = 5\nprofile = [[0.0, 10.0, 34.0]]",
    );
    run_three(dir);
    let r = report(dir, &[]);
    let (cages, open) = (&r.cages.current, &r.open.as_ref().unwrap().current);
    let control = &r.control.as_ref().unwrap().current;
    assert_eq!(cages.layers.len(), 5);
    let ratio = |part: usize| cages.net_speeds[part] / open.net_speeds[part];
    println!(
        "within the nets {:.3} of the open run's speed, below {:.3}; drag {:.1} kN, control {:.1}",
        ratio(0),
        ratio(1),
        cages.mean_drag / 1e3,
        control.mean_drag / 1e3
    );
    // The 500 m elements spread a cage's drag, so not by much: 1.2 % within
    // the nets, 0.1 % below them
    assert!(ratio(0) < 0.99 && ratio(1) > ratio(0) + 0.005);
    let share = control.mean_drag / cages.mean_drag;
    assert!((0.1..0.15).contains(&share), "{share}");

    // Its depth-mean flow on a bed of its own (`layers_only`): the snapshots
    // have the layers' currents, so the report says so and holds no farm on
    // its lines in them
    let moored = "farm.moorings.chain_m=20";
    let says = "bathymetry.slopes_3d.layers_only";
    let alone = ["farm.report={}", "output.directory=two_beds"];
    let one_bed = report(dir, &["farm.report={}", moored]);
    assert!(one_bed.moorings.is_some());
    assert!(!one_bed.notes.iter().any(|n| n.contains(says)));
    run(
        dir,
        &[
            "output.directory=two_beds",
            "run.duration_hours=1.0",
            "bathymetry.slopes_3d.layers_only=true",
        ],
    );
    let two_beds = report(dir, &alone);
    assert!(two_beds.notes.iter().any(|n| n.contains(says)));
    let refused = case(dir, &[alone[0], alone[1], moored]).farm_report();
    let refused = refused.err().unwrap().to_string();
    assert!(
        refused.starts_with("farm.moorings: ") && refused.contains(says),
        "{refused}"
    );
}

#[test]
fn runs_that_do_not_compare_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let dir = dir.path();
    write_case(dir, 1.0, [20, 4], "");
    let refused = |sets: &[&str], says: &str| {
        let error = match case(dir, sets).farm_report() {
            Ok(_) => panic!("{sets:?} was reported"),
            Err(e) => e.to_string(),
        };
        assert!(error.contains(says), "{sets:?}: {error}");
    };
    refused(&[], "case.resolved.toml");
    run(dir, &[]);
    refused(&[], "open");
    run(dir, &["farm.drag_share=0", "output.directory=open"]);
    run(
        dir,
        &[
            "farm.drag_share=0",
            "output.directory=other_mesh",
            "mesh.rectangle.nx=25",
        ],
    );
    run(
        dir,
        &[
            "farm.drag_share=0",
            "output.directory=other_bed",
            "bathymetry.depth_m=21",
        ],
    );
    run(
        dir,
        &[
            "farm.drag_share=0",
            "output.directory=rough",
            "physics.friction={manning=0.03}",
        ],
    );
    refused(&[], "control");
    let no_control = "farm.report={open=\"open\"}";
    assert!(report(dir, &[no_control]).control.is_none());
    // Nor is an open run needed for the current and the drag
    let alone = report(dir, &["farm.report={}"]);
    assert!(alone.open.is_none() && alone.cages.wake.is_none());
    assert!(alone.cages.current.mean_drag > 0.0);

    refused(&["farm.report={open=\"other_mesh\"}"], "another mesh");
    refused(&["farm.report={open=\"other_bed\"}"], "another bed");
    refused(&["farm.report={open=\"cages\"}"], "has cages");
    refused(
        &["farm.report={open=\"open\", control=\"open\"}"],
        "has no cages",
    );
    refused(&["output.directory=open"], "not the case's");
    refused(
        &["output.directory=open", "farm.drag_share=0"],
        "has no cages",
    );
    refused(&["farm.solidity=0.3", no_control], "farm.solidity");
    refused(
        &["output.spinup_hours=0.95", no_control],
        "after the spin-up",
    );
    // Another friction in the open run is said, not refused
    let rough = report(dir, &["farm.report={open=\"rough\"}"]);
    let said = |r: &FarmReport| {
        r.notes
            .iter()
            .any(|n| n.contains("in more than the farm") && n.contains("friction"))
    };
    assert!(said(&rough), "{:?}", rough.notes);
    assert!(!said(&report(dir, &[no_control])));

    // The site file has changed since the run
    write_site(dir, 5010.0);
    refused(&[no_control], "the site file has changed");

    for (sets, says) in [
        ("farm.report={control=\"control\"}", "give open"),
        ("farm.report={region=\"fjord\"}", "fjord"),
        ("farm.report={spacing_m=0}", "spacing_m"),
        ("farm.report={spacing_m=1}", "300 points"),
    ] {
        let error = CaseFile::read(&dir.join("case.toml"), &[sets.to_string()])
            .expect_err(sets)
            .to_string();
        assert!(error.contains(says), "{sets}: {error}");
    }
}
