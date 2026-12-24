//! `dgcom farm`: a fish farm's current, the drag on it and its wake, from
//! finished runs' snapshots (TODO F.1).
//!
//! The run is the case's, with its cages. What the cages change is its
//! difference from the *open* run, the same case with `farm.drag_share = 0`,
//! and how much of that is the runs' divergence is the *control*'s, the same
//! case with a small share of the drag (`analysis::FarmWake`). The three are
//! runs like any other, made whenever and wherever: one after another, on a
//! device, resumed, or as branches of the open run from one of its restarts
//! (`restart.changes = ["farm"]`). They are compared on the frames they have
//! in common.
//!
//! The runs' cases should differ in nothing but `farm.drag_share`; what else
//! differs is noted, not refused, for a farm in a box nested in a run of its
//! own (`[boundary.run]`) has a parent with the farm and one without.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use super::restart::{self, RunCase};
use crate::analysis::{
    FarmCurrent, FarmFrame, FarmGrid, FarmRecord, FarmTide, FarmWake, mean_weights,
};
use crate::case::{CaseError, CaseFile, FarmReportSection};
use crate::io::{SnapshotFrame, SnapshotHeader, SnapshotReader};
use crate::operators::{DGOperators2D, GeometricFactors2D};
use crate::source::{CageDrag2D, NetCage};
use crate::tides::constituent_period;
use crate::types::ElementIndex;
use crate::vertical::SigmaGrid;

/// Two runs' frames are the same time within this (s).
const SAME_TIME: f64 = 1e-3;

/// Keys that two runs of a farm may differ in without a word: the farm, how
/// long the run is and what it writes.
const MAY_DIFFER: &[&str] = &[
    "farm",
    "run.name",
    "run.duration_hours",
    "output",
    "particles",
    "restart",
];

/// One of a farm's runs in a [`FarmReport`].
#[derive(Clone, Debug)]
pub struct FarmRun {
    /// Its cages' drag over that of the report's run (1: the run itself, 0:
    /// the open run)
    pub drag_share: f64,
    /// Its current at the farm, frame by frame
    pub record: FarmRecord,
    /// ... and over the window
    pub current: FarmCurrent,
    /// What its cages change; `None` for the open run and without one
    pub wake: Option<FarmWake>,
}

/// A farm's report ([`CaseFile::farm_report`]).
pub struct FarmReport {
    /// Where the runs were sampled, and the cages
    pub grid: FarmGrid,
    /// The window of the means (s): the last whole number of M2 periods after
    /// the spin-up, or all of it if there is not one
    pub window_s: [f64; 2],
    /// The directions of the tide at the farm (the open run's, if any)
    pub tide: FarmTide,
    /// The case's run
    pub cages: FarmRun,
    /// The run without the cages
    pub open: Option<FarmRun>,
    /// The run with a share of their drag
    pub control: Option<FarmRun>,
    /// Wall-clock time (s)
    pub wall_time_s: f64,
    /// What was read and done, line by line
    pub notes: Vec<String>,
}

impl FarmReport {
    /// The runs with their names in the files, those with cages first.
    pub fn runs(&self) -> impl Iterator<Item = (&'static str, &FarmRun)> {
        [
            ("cages", Some(&self.cages)),
            ("control", self.control.as_ref()),
            ("open", self.open.as_ref()),
        ]
        .into_iter()
        .filter_map(|(name, run)| Some((name, run?)))
    }

    /// `farm_wake.csv`: per grid point (m from the farm's centre), each run's
    /// residual current and mean speed, and with an open run each other run's
    /// deficit in either direction of the tide, by its heading (a control's
    /// as `floor_deficit_`).
    fn wake_csv(&self) -> String {
        let mut text = String::from("x_m,y_m");
        for (name, _) in self.runs() {
            let _ = write!(text, ",residual_u_{name},residual_v_{name},speed_{name}");
        }
        for (name, run) in self.runs() {
            if run.wake.is_some() {
                let floor = if name == "control" { "floor_" } else { "" };
                for heading in self.tide.headings {
                    let _ = write!(text, ",{floor}deficit_{heading:.0}");
                }
            }
        }
        text.push('\n');
        for i in 0..self.grid.n_points() {
            let [x, y] = self.grid.from_centre(self.grid.point(i));
            let _ = write!(text, "{x:.1},{y:.1}");
            for (_, run) in self.runs() {
                let [u, v] = run.current.grid_residual[i];
                let _ = write!(text, ",{u:.5},{v:.5},{:.4}", run.current.grid_speed[i]);
            }
            for wake in self.runs().filter_map(|(_, run)| run.wake.as_ref()) {
                let [a, b] = wake.map[i];
                let _ = write!(text, ",{a:.4},{b:.4}");
            }
            text.push('\n');
        }
        text
    }

    /// `farm_series.csv`: per frame, each run's depth-mean current at the
    /// farm's centre, the force on its cages and its departure from the open
    /// run near the farm and beyond.
    fn series_csv(&self) -> String {
        let mut text = String::from("time_h");
        for (name, run) in self.runs() {
            let _ = write!(text, ",u_{name},v_{name}");
            if run.drag_share > 0.0 {
                let _ = write!(text, ",force_x_n_{name},force_y_n_{name}");
            }
            if run.wake.is_some() {
                let _ = write!(text, ",departure_near_{name},departure_far_{name}");
            }
        }
        text.push('\n');
        for (k, t) in self.cages.record.times().iter().enumerate() {
            let _ = write!(text, "{:.6}", t / 3600.0);
            for (_, run) in self.runs() {
                let [u, v] = run.record.centre()[k];
                let _ = write!(text, ",{u:.5},{v:.5}");
                if run.drag_share > 0.0 {
                    let [x, y] = run.record.force()[k];
                    let _ = write!(text, ",{x:.1},{y:.1}");
                }
                if let Some(wake) = &run.wake {
                    let [near, far] = wake.departure[k];
                    let _ = write!(text, ",{near:.5},{far:.5}");
                }
            }
            text.push('\n');
        }
        text
    }

    /// `farm_cages.csv`: each cage's centre (m from the farm's) and radius.
    fn cages_csv(&self) -> String {
        let mut text = String::from("x_m,y_m,radius_m\n");
        for &(c, r) in self.grid.circles() {
            let [x, y] = self.grid.from_centre(c);
            let _ = writeln!(text, "{x:.1},{y:.1},{r:.1}");
        }
        text
    }
}

/// A finished run's snapshot file, and the case it ran.
struct Finished {
    path: PathBuf,
    reader: SnapshotReader,
    header: SnapshotHeader,
    times: Vec<f64>,
    case: RunCase,
}

impl Finished {
    /// The run in `dir`: its whole state's file, or its region's.
    fn open(
        dir: &Path,
        region: Option<&str>,
        what: &str,
        notes: &mut Vec<String>,
    ) -> Result<Self, CaseError> {
        let case = RunCase::read(dir)?;
        let name = case.text("run.name").unwrap_or("case");
        let path = dir.join(match region {
            Some(region) => format!("{name}_{region}.dgsnap"),
            None => format!("{name}.dgsnap"),
        });
        let io = |e: &dyn std::fmt::Display| CaseError::Io(format!("{}: {e}", path.display()));
        let mut reader = SnapshotReader::open(&path).map_err(|e| io(&e))?;
        let header = reader.header().clone();
        let times = reader.times().map_err(|e| io(&e))?;
        if let Some(i) = (1..times.len()).find(|&i| times[i] <= times[i - 1]) {
            return Err(io(&format!("frame {i} is not after the one before it")));
        }
        notes.push(format!("{what}: {} ({})", path.display(), case.build));
        Ok(Self {
            path,
            reader,
            header,
            times,
            case,
        })
    }

    /// The largest drag of its cages, per length.
    fn drag(&self) -> f64 {
        let cages = self.header.cages();
        cages.iter().map(|c| c.drag_per_length).fold(0.0, f64::max)
    }

    /// Refuse a run on another mesh, bed or σ-grid than `other`'s.
    fn check_same_grid(&self, other: &Self) -> Result<(), CaseError> {
        let (a, b) = (&self.header, &other.header);
        let vertices = |h: &SnapshotHeader| {
            ElementIndex::iter(h.mesh.n_elements)
                .map(|k| h.mesh.element_vertices(k))
                .collect::<Vec<_>>()
        };
        let levels = |h: &SnapshotHeader| h.levels.as_ref().map(|l| l.sigma.sigma_w().to_vec());
        let differs = if a.order != b.order || vertices(a) != vertices(b) {
            "mesh"
        } else if a.bathymetry != b.bathymetry {
            "bed"
        } else if levels(a) != levels(b) {
            "σ-levels"
        } else {
            return Ok(());
        };
        Err(CaseError::Invalid(format!(
            "{} has another {differs} than {}: the runs must differ in the cages' drag alone",
            self.path.display(),
            other.path.display()
        )))
    }

    /// Its current at the farm in the frames at `times`, with the force on
    /// `cages`.
    fn record(
        &mut self,
        grid: &FarmGrid,
        times: &[f64],
        cages: Option<(&CageDrag2D, &GeometricFactors2D)>,
    ) -> Result<FarmRecord, CaseError> {
        let one_layer = SigmaGrid::uniform(1);
        let layers = match &self.header.levels {
            None => None,
            Some(levels) => match (levels.field("u"), levels.field("v")) {
                (Some(u), Some(v)) => Some((&levels.sigma, [u, v])),
                _ => {
                    return Err(CaseError::Io(format!(
                        "{}: no layered velocity",
                        self.path.display()
                    )));
                }
            },
        };
        let mut record = FarmRecord::default();
        let mut frame = SnapshotFrame::default();
        for &t in times {
            let i = self.times.partition_point(|&s| s < t - SAME_TIME);
            self.reader
                .read_frame_into(i, &mut frame)
                .map_err(|e| CaseError::Io(format!("{}: {e}", self.path.display())))?;
            let mean: [&[f32]; 2] = [&frame.u, &frame.v];
            let (sigma, velocity) = match layers {
                Some((sigma, uv)) => (sigma, uv.map(|f| &frame.layers[f][..])),
                None => (&one_layer, mean),
            };
            let frame = FarmFrame {
                t,
                eta: &frame.eta,
                bed: &self.header.bathymetry,
                mean,
                sigma,
                layers: velocity,
            };
            record.sample(grid, &frame, cages);
        }
        Ok(record)
    }
}

impl CaseFile {
    /// The report on the case's farm (`[farm]`, `[farm.report]`) from the
    /// snapshots of its finished run in [`Self::output_dir`] and, for the
    /// wake, of the open run: the current at the farm, the drag on it, and
    /// what the cages change of the current. It writes `farm_wake.csv`,
    /// `farm_series.csv` and `farm_cages.csv` beside the run's files.
    ///
    /// The run's farm (its `case.resolved.toml`) must be this case's; the
    /// window starts at this case's spin-up (`output.spinup_hours`).
    pub fn farm_report(&self) -> Result<FarmReport, CaseError> {
        let start = Instant::now();
        let invalid = |m: String| Err(CaseError::Invalid(m));
        let Some(farm) = &self.case.farm else {
            return invalid("the case has no [farm] to report on".into());
        };
        let spec = farm.report.clone().unwrap_or_default();
        let region = spec.region.as_deref();
        let dir = self.output_dir();
        let mut notes = Vec::new();
        let mut run = Finished::open(&dir, region, "the run", &mut notes)?;
        let ours = restart::flatten_resolved(&self.case);
        let of_the_farm =
            |key: &str| restart::covers("farm", key) && !restart::covers("farm.report", key);
        let differ = run.case.differences(&ours, of_the_farm, "that run's");
        if !differ.is_empty() {
            return invalid(format!(
                "the farm of the run in {} is not the case's: {}",
                dir.display(),
                differ.join("; ")
            ));
        }
        if farm.drag_share == 0.0 {
            return invalid(format!(
                "farm.drag_share = 0: the run in {} has no cages. Give the case of the run with \
                 them, and this one as farm.report.open",
                dir.display()
            ));
        }
        let cages = self.run_cages(&run)?;
        let mut other = |path: &Option<PathBuf>, what: &str| -> Result<_, CaseError> {
            let Some(path) = path else { return Ok(None) };
            let other = Finished::open(&self.resolve(path), region, what, &mut notes)?;
            other.check_same_grid(&run)?;
            let the_same = |key: &str| !MAY_DIFFER.iter().any(|p| restart::covers(p, key));
            let differ = other
                .case
                .differences(&run.case.keys, the_same, "that run's");
            if !differ.is_empty() {
                notes.push(format!(
                    "{what} differs from the run in more than the farm: {}",
                    differ.join("; ")
                ));
            }
            Ok(Some(other))
        };
        let open = other(&spec.open, "the open run")?;
        let control = other(&spec.control, "the control")?;
        if let Some(open) = open.as_ref().filter(|r| r.drag() > 0.0) {
            return invalid(format!(
                "farm.report.open: the run of {} has cages: it must have farm.drag_share = 0",
                open.path.display()
            ));
        }
        let share = control.as_ref().map(|c| c.drag() / run.drag());
        if let Some(control) = control.as_ref().filter(|r| r.drag() == 0.0) {
            return invalid(format!(
                "farm.report.control: the run of {} has no cages: it must have a share of their \
                 drag (farm.drag_share = 0.1)",
                control.path.display()
            ));
        }

        let others = || [&open, &control].into_iter().flatten();
        let times = common_times(&run.times, others().map(|r| &r.times[..]));
        let window = window(&times, 3600.0 * self.case.spinup_hours()).ok_or_else(|| {
            CaseError::Invalid(format!(
                "the runs have {} frames in common, fewer than two of them after the spin-up of \
                 {:.2} h (output.spinup_hours)",
                times.len(),
                self.case.spinup_hours()
            ))
        })?;
        if let Some(most) = others()
            .chain([&run])
            .map(|r| r.times.len())
            .max()
            .filter(|&n| n > times.len())
        {
            notes.push(format!(
                "{} frames are in all the runs, of {most} in the longest",
                times.len()
            ));
        }

        let ops = DGOperators2D::new(run.header.order);
        let mesh = &run.header.mesh;
        let geom = GeometricFactors2D::compute(mesh, &ops);
        let grid =
            FarmGrid::new(mesh, &ops, &cages, spec.window_m, spec.spacing_m).ok_or_else(|| {
                CaseError::Invalid(format!("{}: the farm is not in it", run.path.display()))
            })?;
        notes.push(describe(&grid, &run.header, &spec));
        let weights = mean_weights(&times, window);
        let drag = CageDrag2D::new(mesh, &ops, &cages);
        let control_drag = share.map(|share| {
            let cages: Vec<NetCage> = cages
                .into_iter()
                .map(|c| c.with_drag_share(share))
                .collect();
            CageDrag2D::new(mesh, &ops, &cages)
        });
        let record = run.record(&grid, &times, Some((&drag, &geom)))?;
        let open = open
            .map(|mut open| open.record(&grid, &times, None))
            .transpose()?;
        let control = control
            .map(|mut run| run.record(&grid, &times, control_drag.as_ref().map(|d| (d, &geom))))
            .transpose()?;

        let tide = FarmTide::of(&grid, open.as_ref().unwrap_or(&record), &weights);
        let open = open.map(|record| FarmRun {
            drag_share: 0.0,
            current: FarmCurrent::over(&grid, &record, &weights),
            record,
            wake: None,
        });
        let against_open = |record: FarmRecord, drag_share: f64| {
            let current = FarmCurrent::over(&grid, &record, &weights);
            let wake = open.as_ref().map(|open| {
                let runs = [(&open.record, &open.current), (&record, &current)];
                FarmWake::between(&grid, runs, &tide, &weights)
            });
            FarmRun {
                drag_share,
                record,
                current,
                wake,
            }
        };
        let cages = against_open(record, 1.0);
        let control = control
            .zip(share)
            .map(|(record, share)| against_open(record, share));
        let mut report = FarmReport {
            grid,
            window_s: window,
            tide,
            cages,
            open,
            control,
            wall_time_s: 0.0,
            notes,
        };
        for (name, text) in [
            ("farm_wake.csv", report.wake_csv()),
            ("farm_series.csv", report.series_csv()),
            ("farm_cages.csv", report.cages_csv()),
        ] {
            let path = dir.join(name);
            fs::write(&path, text)
                .map_err(|e| CaseError::Io(format!("{}: {e}", path.display())))?;
        }
        report.wall_time_s = start.elapsed().as_secs_f64();
        Ok(report)
    }

    /// The cages of `run`, whose farm is this case's: laid out as the run did
    /// it, for its file has their place and not the band their drag sits on;
    /// refused if the file's are elsewhere (another site file since).
    fn run_cages(&self, run: &Finished) -> Result<Vec<NetCage>, CaseError> {
        let farm = self.case.farm.as_ref().expect("a farm case");
        let projection = run
            .header
            .projection()
            .ok_or_else(|| CaseError::Io(format!("{}: no projection in it", run.path.display())))?;
        let cages = self.farm_cages(farm, &projection)?.1;
        let written = run.header.cages();
        let same = |a: &NetCage, b: &NetCage| {
            let place = |c: &NetCage| c.footprint.circle().expect("round cages");
            let ((p, r), (q, s)) = (place(a), place(b));
            let close = |a: f64, b: f64| (a - b).abs() <= 1e-6 * a.abs().max(b.abs());
            (p[0] - q[0]).hypot(p[1] - q[1]) < 0.1
                && close(r, s)
                && close(a.net_depth, b.net_depth)
                && close(a.drag_per_length, b.drag_per_length)
        };
        if cages.len() == written.len() && cages.iter().zip(&written).all(|(a, b)| same(a, b)) {
            return Ok(cages);
        }
        Err(CaseError::Invalid(format!(
            "the {} cages of {} are not the {} of {}: the site file has changed since the run",
            written.len(),
            run.path.display(),
            cages.len(),
            self.resolve(&farm.site).display()
        )))
    }
}

/// The times of `times` that every one of `others` has too.
fn common_times<'a>(times: &[f64], others: impl Iterator<Item = &'a [f64]>) -> Vec<f64> {
    let mut common = times.to_vec();
    for other in others {
        common.retain(|&t| {
            let i = other.partition_point(|&s| s < t - SAME_TIME);
            other.get(i).is_some_and(|&s| s <= t + SAME_TIME)
        });
    }
    common
}

/// The last whole number of M2 periods of `times` after `spinup` (s), or all
/// of it after the spin-up if there is not one; `None` with fewer than two
/// frames there.
fn window(times: &[f64], spinup: f64) -> Option<[f64; 2]> {
    let after = times.partition_point(|&t| t < spinup - SAME_TIME);
    let (first, last) = match times.get(after..)? {
        [first, .., last] => (*first, *last),
        _ => return None,
    };
    let m2 = constituent_period("M2").expect("M2 is known");
    let periods = ((last - first) / m2).floor();
    Some(if periods >= 1.0 {
        [last - periods * m2, last]
    } else {
        [first, last]
    })
}

/// The farm on the mesh and the grid it is sampled on, for the notes.
fn describe(grid: &FarmGrid, header: &SnapshotHeader, spec: &FarmReportSection) -> String {
    let n = header.bathymetry.len() / header.mesh.n_elements;
    let depths: Vec<String> = grid
        .cage_probes()
        .iter()
        .map(|p| {
            let first = p.element().as_usize() * n;
            format!("{:.0}", -p.evaluate(&header.bathymetry[first..first + n]))
        })
        .collect();
    // The elements with a vertex over the farm, and their edges
    let (mut count, mut shortest, mut longest) = (0, f64::INFINITY, 0.0_f64);
    let radius = grid.farm_radius();
    for k in ElementIndex::iter(header.mesh.n_elements) {
        let v = header.mesh.element_vertices(k);
        let over = |&p: &[f64; 2]| {
            let [x, y] = grid.from_centre(p);
            x.hypot(y) <= radius
        };
        if !v.iter().any(over) {
            continue;
        }
        count += 1;
        for i in 0..4 {
            let (a, b) = (v[i], v[(i + 1) % 4]);
            let edge = (b[0] - a[0]).hypot(b[1] - a[1]);
            shortest = shortest.min(edge);
            longest = longest.max(edge);
        }
    }
    let edges = if count > 0 {
        format!(", with edges of {shortest:.0} to {longest:.0} m")
    } else {
        String::new()
    };
    format!(
        "{} cages within {radius:.0} m of the farm's centre, over a bed {} m deep; {count} \
         elements have a vertex there{edges}; sampled every {} m out to {} m",
        depths.len(),
        depths.join(", "),
        spec.spacing_m,
        spec.window_m
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_runs_share_their_frames_and_whole_tides() {
        let hours = |from: usize, to: usize, step: usize| -> Vec<f64> {
            (from..=to)
                .step_by(step)
                .map(|h| 3600.0 * h as f64)
                .collect()
        };
        // A branch from 6 h, every hour, and an open run every two
        let (run, open) = (hours(6, 40, 1), hours(0, 38, 2));
        let common = common_times(&run, [&open[..]].into_iter());
        assert_eq!(common, hours(6, 38, 2));
        assert_eq!(common_times(&run, std::iter::empty()), run);
        let off: Vec<f64> = open.iter().map(|t| t + 1e-5).collect();
        assert_eq!(common_times(&run, [&off[..]].into_iter()), common);

        let m2 = constituent_period("M2").unwrap();
        // 38 − 8 h hold two periods, 38 − 14 h one, 38 − 30 h none
        let end = 38.0 * 3600.0;
        for (spinup, start) in [
            (8.0, end - 2.0 * m2),
            (13.0, end - m2),
            (29.0, 30.0 * 3600.0),
        ] {
            assert_eq!(window(&common, spinup * 3600.0), Some([start, end]));
        }
        assert_eq!(window(&common, 37.0 * 3600.0), None);
        assert_eq!(window(&[], 0.0), None);
    }
}
