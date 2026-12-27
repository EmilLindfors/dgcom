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
use std::path::PathBuf;
use std::time::Instant;

use super::finished::Finished;
use super::restart;
use crate::analysis::{
    AnchorLine, FarmCurrent, FarmFrame, FarmGrid, FarmMoorings, FarmRecord, FarmTide, FarmWake,
    MooringError, MooringLoads, MooringState, heading, mean_weights,
};
use crate::case::{CaseError, CaseFile, FarmReportSection, MooringsSection};
use crate::io::{
    CoordinateProjection, FarmSite, LocalProjection, MooringKind, MooringSystem, SnapshotFrame,
    SnapshotHeader,
};
use crate::mesh::PointLocator2D;
use crate::operators::{DGOperators2D, GeometricFactors2D};
use crate::physics::cage_drag::force_on_cages;
use crate::solver::{Probe2D, WetDryConfig};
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
    /// The farm on its moorings in the run's current (`[farm.moorings]`)
    pub moorings: Option<MooringLoads>,
    /// The weights of the frames in the means over the window
    pub weights: Vec<f64>,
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
                    let [x, y] = run.record.force(k);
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

    /// `farm_cages.csv`: each cage's centre (m from the farm's) and radius,
    /// and the share of its still depth its net reaches in the run's current,
    /// on average and at the least.
    fn cages_csv(&self) -> String {
        let mut text = String::from("x_m,y_m,radius_m,net_reach_mean,net_reach_least\n");
        let nets = &self.cages.current.net_reach;
        for (&(c, r), [mean, least]) in self.grid.circles().iter().zip(nets) {
            let [x, y] = self.grid.from_centre(c);
            let _ = writeln!(text, "{x:.1},{y:.1},{r:.1},{mean:.3},{least:.3}");
        }
        text
    }

    /// `farm_moorings.csv`: per anchor line its ends (m from the farm's
    /// centre), the depth of its bottom, its length without tension, and its
    /// tension at the top (kN) in still water, on average and at the most,
    /// with the largest share of its breaking load.
    fn moorings_csv(&self, loads: &MooringLoads) -> String {
        let mut text = String::from(
            "line,top_x_m,top_y_m,bottom_x_m,bottom_y_m,depth_m,length_m,still_kn,mean_kn,\
             largest_kn,largest_at_h,share_of_breaking\n",
        );
        let times = self.cages.record.times();
        let lines = loads.moorings.lines().iter().zip(loads.moorings.lengths());
        for (i, (line, length)) in lines.enumerate() {
            let load = loads.line(i, &self.weights);
            let [x, y] = self.grid.from_centre(line.top);
            let [p, q] = self.grid.from_centre(line.bottom);
            let _ = writeln!(
                text,
                "{},{x:.1},{y:.1},{p:.1},{q:.1},{:.1},{length:.2},{:.2},{:.2},{:.2},{:.3},{:.3}",
                line.id,
                line.depth,
                load.rest / 1e3,
                load.mean / 1e3,
                load.largest.0 / 1e3,
                times[load.largest.1] / 3600.0,
                load.utilization
            );
        }
        text
    }

    /// `farm_mooring_design.csv`: per design current, where it runs to and its
    /// speed, its force on the farm (kN), the largest share of its breaking
    /// load that an anchor line carries, and what the series has per frame.
    fn mooring_design_csv(&self, loads: &MooringLoads) -> String {
        let mut text = String::from("toward_deg,speed_m_s,force_kn,share_of_breaking");
        text.push_str(MOORING_COLUMNS);
        push_line_names(&mut text, loads);
        for load in &loads.design {
            let [u, v] = load.current;
            let _ = write!(
                text,
                "{:.1},{:.3},{:.1},{:.3}",
                heading(load.current),
                u.hypot(v),
                load.force[0].hypot(load.force[1]) / 1e3,
                loads.moorings.most_loaded(&load.state).1
            );
            push_state(&mut text, &load.state);
        }
        text
    }

    /// `farm_mooring_series.csv`: per frame the cages' mean offset from still
    /// water and the farthest one's, the largest tension of a frame rope and
    /// of a bridle, and the tension at the top of each anchor line (kN).
    fn mooring_series_csv(&self, loads: &MooringLoads) -> String {
        let mut text = String::from("time_h");
        text.push_str(MOORING_COLUMNS);
        push_line_names(&mut text, loads);
        for (t, state) in self.cages.record.times().iter().zip(&loads.states) {
            let _ = write!(text, "{:.6}", t / 3600.0);
            push_state(&mut text, state);
        }
        text
    }
}

/// What [`push_state`] writes, before the lines.
const MOORING_COLUMNS: &str = ",offset_x_m,offset_y_m,farthest_m,frame_kn,bridle_kn";

/// The anchor lines' names, and the end of the header.
fn push_line_names(text: &mut String, loads: &MooringLoads) {
    for line in loads.moorings.lines() {
        let _ = write!(text, ",{}", line.id);
    }
    text.push('\n');
}

/// A state's [`MOORING_COLUMNS`], its anchor lines' tensions at their tops
/// (kN), and the end of the row.
fn push_state(text: &mut String, state: &MooringState) {
    let ([x, y], far) = state.farm_offset();
    let _ = write!(
        text,
        ",{x:.3},{y:.3},{far:.3},{:.2},{:.2}",
        state.frame / 1e3,
        state.bridle / 1e3
    );
    for [_, top] in &state.anchor {
        let _ = write!(text, ",{:.2}", top / 1e3);
    }
    text.push('\n');
}

impl Finished {
    /// The largest drag of its cages, per length.
    fn drag(&self) -> f64 {
        let cages = self.header.cages();
        cages.iter().map(|c| c.drag_per_length).fold(0.0, f64::max)
    }

    /// Whether it is a 3D run whose depth-mean flow has a bed of its own
    /// (`[bathymetry.slopes_3d] layers_only`): its snapshots' bed and
    /// velocities are the layers'.
    fn layers_on_their_own_bed(&self) -> bool {
        let key = self.case.keys.get("bathymetry.slopes_3d.layers_only");
        self.header.levels.is_some() && key.and_then(|v| v.as_bool()) == Some(true)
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
        cages: Option<(&[CageDrag2D], &GeometricFactors2D)>,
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
    /// what the cages change of the current; with `[farm.moorings]` also the
    /// tension of its anchor lines in it. It writes `farm_wake.csv`,
    /// `farm_series.csv`, `farm_cages.csv` and with moorings
    /// `farm_moorings.csv`, `farm_mooring_series.csv` and, given currents of
    /// its own, `farm_mooring_design.csv` beside the run's files.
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
        let opened = |what: &str, run: &Finished| {
            format!("{what}: {} ({})", run.path.display(), run.case.build)
        };
        let mut run = Finished::open(&dir, region)?;
        notes.push(opened("the run", &run));
        let ours = restart::flatten_resolved(&self.case);
        // What the run's cages are, not what is made of them afterwards
        let of_the_farm = |key: &str| {
            let after = ["farm.report", "farm.moorings"];
            restart::covers("farm", key) && !after.iter().any(|p| restart::covers(p, key))
        };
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
        if run.layers_on_their_own_bed() {
            if farm.moorings.is_some() {
                return invalid(format!(
                    "farm.moorings: the depth-mean flow of the 3D run in {} had a bed of its own \
                     (bathymetry.slopes_3d.layers_only). Its snapshots have the layers' currents, \
                     which are not the flow's where the two beds differ, and the loads on the lines \
                     go as their square: take the run's current from a run without it",
                    dir.display()
                ));
            }
            notes.push(
                "the currents are the layers', and the drag goes as their square: where the bed of \
                 the depth-mean flow (bathymetry.slopes_3d.layers_only) is another than theirs, \
                 they are the flow's times the ratio of the two depths"
                    .into(),
            );
        }
        let (site, projection, cages) = self.run_cages(&run)?;
        let mut other = |path: &Option<PathBuf>, what: &str| -> Result<_, CaseError> {
            let Some(path) = path else { return Ok(None) };
            let other = Finished::open(&self.resolve(path), region)?;
            notes.push(opened(what, &other));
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
        // Each cage by itself, for the force on it
        let drag = |share: f64| -> Vec<CageDrag2D> {
            let each = cages.iter().map(|c| c.clone().with_drag_share(share));
            each.map(|cage| CageDrag2D::new(mesh, &ops, &[cage]))
                .collect()
        };
        let (drag, control_drag) = (drag(1.0), share.map(drag));
        let moorings = farm
            .moorings
            .as_ref()
            .map(|spec| {
                let locator = PointLocator2D::new(mesh);
                let bed = |p: [f64; 2]| {
                    let probe = Probe2D::at(&locator, &ops, p)?;
                    Some(probe.evaluate_field(&run.header.bathymetry))
                };
                let spacing = farm.cage_spacing_m;
                moored(&site, &projection, spacing, grid.circles(), spec, bed)
            })
            .transpose()?;
        let record = run.record(&grid, &times, Some((&drag, &geom)))?;
        let designs = farm.moorings.iter().flat_map(|m| &m.design_currents);
        let moorings = moorings
            .map(|m| -> Result<_, MooringError> {
                let design = designs
                    .map(|c| {
                        let (u, bed) = (c.velocity(), &run.header.bathymetry);
                        let one = SigmaGrid::uniform(1);
                        let force = |cage: &CageDrag2D| {
                            let dry = WetDryConfig::DEFAULT_H_DRY;
                            force_on_cages(cage, &geom, &one, dry, |i| -bed[i], |_, _| u)
                        };
                        m.in_current(u, &drag.iter().map(force).collect::<Vec<_>>())
                    })
                    .collect::<Result<_, _>>()?;
                let frames = record.times().iter().enumerate();
                let frames = frames.map(|(k, &t)| (t, record.cage_force(k), record.surface(k)));
                Ok(MooringLoads {
                    design,
                    ..MooringLoads::over(m, frames)?
                })
            })
            .transpose()
            .map_err(|e| CaseError::Invalid(e.to_string()))?;
        let open = open
            .map(|mut open| open.record(&grid, &times, None))
            .transpose()?;
        let control = control
            .map(|mut run| {
                run.record(
                    &grid,
                    &times,
                    control_drag.as_ref().map(|d| (&d[..], &geom)),
                )
            })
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
            moorings,
            weights,
            wall_time_s: 0.0,
            notes,
        };
        let mut files = vec![
            ("farm_wake.csv", report.wake_csv()),
            ("farm_series.csv", report.series_csv()),
            ("farm_cages.csv", report.cages_csv()),
        ];
        if let Some(loads) = &report.moorings {
            files.push(("farm_moorings.csv", report.moorings_csv(loads)));
            files.push(("farm_mooring_series.csv", report.mooring_series_csv(loads)));
            if !loads.design.is_empty() {
                files.push(("farm_mooring_design.csv", report.mooring_design_csv(loads)));
            }
        }
        for (name, text) in files {
            let path = dir.join(name);
            fs::write(&path, text)
                .map_err(|e| CaseError::Io(format!("{}: {e}", path.display())))?;
        }
        report.wall_time_s = start.elapsed().as_secs_f64();
        Ok(report)
    }

    /// The site of `run`'s farm, which is this case's, the run's projection
    /// and its cages: laid out as the run did it, for its file has their
    /// place and not the band their drag sits on; refused if the file's are
    /// elsewhere (another site file since).
    fn run_cages(
        &self,
        run: &Finished,
    ) -> Result<(FarmSite, LocalProjection, Vec<NetCage>), CaseError> {
        let farm = self.case.farm.as_ref().expect("a farm case");
        let projection = run
            .header
            .projection()
            .ok_or_else(|| CaseError::Io(format!("{}: no projection in it", run.path.display())))?;
        let (site, cages) = self.farm_cages(farm, &projection)?;
        let written = run.header.cages();
        let same = |a: &NetCage, b: &NetCage| {
            let place = |c: &NetCage| c.footprint.circle().expect("round cages");
            let ((p, r), (q, s)) = (place(a), place(b));
            let close = |a: f64, b: f64| (a - b).abs() <= 1e-6 * a.abs().max(b.abs());
            (p[0] - q[0]).hypot(p[1] - q[1]) < 0.1
                && close(r, s)
                && close(a.net_depth, b.net_depth)
                && close(a.still_drag_per_length(), b.still_drag_per_length())
        };
        if cages.len() == written.len() && cages.iter().zip(&written).all(|(a, b)| same(a, b)) {
            return Ok((site, projection, cages));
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

/// The cages (`circles`) of `site` on the anchor lines of its certificate,
/// made as `spec`, over the run's `bed` (its height at a point on the mesh).
fn moored(
    site: &FarmSite,
    projection: &LocalProjection,
    spacing: f64,
    circles: &[([f64; 2], f64)],
    spec: &MooringsSection,
    bed: impl Fn([f64; 2]) -> Option<f64>,
) -> Result<FarmMoorings, CaseError> {
    let invalid = |m: String| CaseError::Invalid(format!("farm.moorings: {m}"));
    let farm = || site.moorings.iter().filter(|m| m.kind == MooringKind::Farm);
    if let Some(system) = farm()
        .filter_map(|m| m.system)
        .find(|&s| s != MooringSystem::Frame)
    {
        return Err(invalid(format!(
            "the certificate has another mooring than a frame ({system:?}), and a frame with a ring \
             in each cell is all that is modelled"
        )));
    }
    if site.missing_lines > 0 {
        return Err(invalid(format!(
            "the certificate lists {} lines on the farm and counts {} more: write them into the \
             site file, or take its `missing_lines` out to hold the farm on those it has",
            farm().count(),
            site.missing_lines
        )));
    }
    let frame = site
        .frame_cells(projection, spacing)
        .ok_or_else(|| invalid("the site file has no frame (`boundary` lines)".into()))?;
    let xy = |[lon, lat]: [f64; 2]| {
        let (x, y) = projection.geo_to_xy(lat, lon);
        [x, y]
    };
    let lines = farm()
        .enumerate()
        .map(|(i, m)| {
            let id = m.id.clone().unwrap_or_else(|| (i + 1).to_string());
            // Four of Kattholmen's lines let it drift 160 m in 0.2 m/s
            let depth = m.depth.ok_or_else(|| {
                invalid(format!(
                    "anchor line {id} has no depth in the site file: a certificate of the older \
                     format, which reports the main lines alone, and they do not hold the farm; \
                     write the site's lines into the file, each with its `depth=`"
                ))
            })?;
            Ok(AnchorLine {
                id,
                top: xy(m.from),
                bottom: xy(m.to),
                depth,
            })
        })
        .collect::<Result<Vec<_>, CaseError>>()?;
    FarmMoorings::new(&frame, circles, lines, spec.build(), bed).map_err(|e| invalid(e.to_string()))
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
