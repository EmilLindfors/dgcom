//! The stations' scores: each `[[output.station]]`'s surface against its tide
//! gauge and its current against its measured record, with the parent model
//! beside the run, as a run writes them at its end and `dgcom score` again.
//!
//! # Where in the water
//!
//! `stations.csv` has the depth mean of the current, all a 2D run has. A
//! record is at a depth, so a 3D run's current is read at that depth from the
//! frames of its snapshot file ([`Levels`]): they hold every layer, for any
//! depth a record turns out to have, also after the run. They are hourly by
//! default, which the fits and the paired samples take as they are
//! ([`CurrentTimeSeries::paired_by_time`]).
//!
//! Where a 3D run's depth-mean flow has a bed of its own (`[bathymetry.slopes_3d]
//! layers_only`), its layers have `D/D′` times the flow's speed, `D` deep for
//! the flow and `D′` for them. The current at a depth is the layers' as they
//! are, and the notes give the ratio.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use super::finished::Finished;
use super::restart::RunCase;
use super::{CaseError, StationSeries};
use crate::analysis::{
    AnalysisError, CurrentComparison, CurrentPoint, CurrentSkill, CurrentStatistics,
    CurrentTimeSeries, DailySkill, GaugeComparison, HarmonicAnalysis, SkillScore, TimeSeries,
};
use crate::case::domain::current_point;
use crate::case::schema::Station;
use crate::case::{CaseFile, CurrentLevel, StationCurrent, StationRecords, mesh_position};
use crate::io::{SnapshotFrame, east_axis};
use crate::mesh::{Bathymetry2D, PointLocator2D};
use crate::operators::DGOperators2D;
use crate::solver::WaterColumn;
use crate::time::ModelClock;
use crate::types::ElementIndex;

/// The name of the run's own series in the score files, beside its parent's.
const RUN: &str = "run";

/// One model's current against a station's record ([`CurrentScore`]).
#[derive(Clone, Debug)]
pub struct ScoredCurrent {
    /// Where in the water it is
    pub level: CurrentLevel,
    pub comparison: CurrentComparison,
}

/// A station's current against its measured record.
#[derive(Clone, Debug)]
pub struct CurrentScore {
    /// Where in the water the record is
    pub level: CurrentLevel,
    /// The statistics of the whole record
    pub record: Option<CurrentStatistics>,
    /// The run
    pub run: ScoredCurrent,
    /// The parent model there over the run's scored time, if the run has one
    pub parent: Option<ScoredCurrent>,
    /// The run against its parent
    pub run_vs_parent: Option<Result<CurrentSkill, AnalysisError>>,
}

impl CurrentScore {
    /// The models scored, with their names in the score files.
    pub fn models(&self) -> impl Iterator<Item = (&'static str, &ScoredCurrent)> {
        std::iter::once((RUN, &self.run)).chain(self.parent.iter().map(|p| ("parent", p)))
    }
}

impl CaseFile {
    /// Score each of `stations` against its `records` (one per station) from
    /// `output.spinup_hours` on, and write the score files into the output
    /// directory, where the run's snapshots are. The models' records are
    /// fitted with the constituents that the boundaries carry (`carried`,
    /// `Domain::tide_constituents`).
    pub(super) fn score_stations(
        &self,
        carried: &[&'static str],
        records: &[&StationRecords],
        stations: &mut [StationSeries],
        notes: &mut Vec<String>,
    ) -> Result<(), CaseError> {
        if records.iter().all(|r| r.is_empty()) {
            return Ok(());
        }
        let clock = self
            .case
            .clock()?
            .expect("validated: a record needs run.start");
        let spinup = 3600.0 * self.case.spinup_hours();
        let candidates = HarmonicAnalysis::station_candidates(carried);
        let dir = self.output_dir();

        for (series, records) in stations.iter_mut().zip(records) {
            let Some(gauge) = &records.gauge else {
                continue;
            };
            let first = series.time_s.partition_point(|&t| t < spinup - 1e-6);
            let times: Vec<f64> = series.time_s[first..]
                .iter()
                .map(|&t| clock.unix(t))
                .collect();
            let model = TimeSeries::new(&times, &series.eta_m[first..]);
            series.gauge = Some(GaugeComparison::compute(
                &model,
                &gauge.record,
                &candidates,
                &gauge.parents,
            ));
        }
        if records.iter().any(|r| r.gauge.is_some()) {
            write_gauge_scores(&dir, stations)?;
        }

        // The run's snapshots, opened for the first record at a depth: none
        // for a 2D run, or why there are none
        let mut levels: Option<Result<Option<Levels>, String>> = None;
        for (series, records) in stations.iter_mut().zip(records) {
            let Some(current) = &records.current else {
                continue;
            };
            let s = self
                .case
                .output
                .stations
                .iter()
                .find(|s| s.name == series.name)
                .expect("a series is of a station of the case");
            let (level, run) = match current.level() {
                CurrentLevel::At(depth) => {
                    let levels = levels.get_or_insert_with(|| Levels::open(&dir));
                    self.run_current_at(depth, s, series, levels, notes)
                }
                CurrentLevel::DepthMean => (CurrentLevel::DepthMean, depth_mean(series)),
            };
            let [ex, ey] = self.east_at(s);
            // From the mesh's axes to east and north, from the spin-up on
            // (a station that falls dry has no current)
            let scored: Vec<CurrentPoint> = run
                .data
                .iter()
                .filter(|p| p.time >= spinup - 1e-6 && p.u.is_finite() && p.v.is_finite())
                .map(|p| {
                    CurrentPoint::new(clock.unix(p.time), p.u * ex + p.v * ey, p.v * ex - p.u * ey)
                })
                .collect();
            let run = CurrentTimeSeries {
                data: scored,
                ..run
            };
            series.current = Some(score_current(level, &run, current, &candidates));
        }
        if records.iter().any(|r| r.current.is_some()) {
            write_current_scores(&dir, stations)?;
        }
        Ok(())
    }

    /// The run's current at station `s`, `depth` below mean sea level (model
    /// times, along the mesh's axes), and where it is: from the snapshots
    /// (`levels`) of a 3D run, else the depth mean of the station's records,
    /// and why in the notes.
    fn run_current_at(
        &self,
        depth: f64,
        s: &Station,
        series: &StationSeries,
        levels: &mut Result<Option<Levels>, String>,
        notes: &mut Vec<String>,
    ) -> (CurrentLevel, CurrentTimeSeries) {
        let projection = self.case.projection();
        let p = mesh_position(projection.as_ref(), s.x_m, s.y_m, s.lon, s.lat);
        let spinup = 3600.0 * self.case.spinup_hours();
        let interval = 60.0 * self.case.output.interval_minutes;
        let why = match levels {
            Ok(Some(levels)) => match levels.current(s, p, depth, series) {
                Ok((current, of_it)) => {
                    let of_it = of_it.into_iter();
                    notes.extend(of_it.map(|n| format!("station {:?}: {n}", s.name)));
                    // (a run resumed in another directory)
                    let wanted = series.time_s.first().map(|&t| t.max(spinup));
                    let first = current.data.first().map(|p| p.time);
                    if let Some((_, t)) = wanted.zip(first).filter(|(w, t)| *t > w + interval) {
                        notes.push(format!(
                            "station {:?}: its current is scored from {:.2} h, where the \
                             snapshots start",
                            s.name,
                            t / 3600.0
                        ));
                    }
                    return (CurrentLevel::At(depth), current);
                }
                Err(e) => e,
            },
            Ok(None) => "a 2D run has no other".into(),
            Err(e) => e.clone(),
        };
        notes.push(format!(
            "station {:?}: the run's depth-mean current is scored against a record {depth} m \
             down: {why}",
            s.name
        ));
        (CurrentLevel::DepthMean, depth_mean(series))
    }

    /// East at station `s` in the mesh's axes (the x axis on an unplaced
    /// mesh).
    fn east_at(&self, s: &Station) -> [f64; 2] {
        self.case.projection().map_or([1.0, 0.0], |projection| {
            let ([lon, lat], _) = self.station_position(s);
            east_axis(&projection, lat, lon).into()
        })
    }
}

/// The depth-mean current of a station's records (model times, along the
/// mesh's axes).
fn depth_mean(series: &StationSeries) -> CurrentTimeSeries {
    CurrentTimeSeries::new(&series.time_s, &series.u_m_s, &series.v_m_s)
}

/// `run` (Unix times, east and north, the spin-up cut) at `level` against the
/// station's record, and its parent over the same time.
fn score_current(
    level: CurrentLevel,
    run: &CurrentTimeSeries,
    current: &StationCurrent,
    candidates: &[&'static str],
) -> CurrentScore {
    let record = &current.record;
    let span = run.data.first().zip(run.data.last());
    let parent = current.parent.as_ref().zip(span).map(|(parent, (a, b))| {
        let series = parent.series.between(a.time, b.time);
        let carried = HarmonicAnalysis::station_candidates(&HarmonicAnalysis::MAJOR);
        let scored = ScoredCurrent {
            level: parent.level,
            comparison: CurrentComparison::compute(&series, record, &carried),
        };
        (scored, CurrentSkill::compute(run, &series))
    });
    let (parent, run_vs_parent) = parent.unzip();
    CurrentScore {
        level: current.level(),
        record: CurrentStatistics::of(&record.observed, record.fit.as_ref().ok()),
        run: ScoredCurrent {
            level,
            comparison: CurrentComparison::compute(run, record, candidates),
        },
        parent,
        run_vs_parent,
    }
}

/// A finished 3D run's snapshots, for its current at a depth.
struct Levels {
    run: Finished,
    ops: DGOperators2D,
    bathymetry: Bathymetry2D,
    /// The layered fields u and v
    velocity: [usize; 2],
    /// Its depth-mean flow has a bed of its own, not `bathymetry`
    two_beds: bool,
}

impl Levels {
    /// The snapshots of the run in `dir`; `None` for a 2D run.
    fn open(dir: &Path) -> Result<Option<Self>, String> {
        let case = RunCase::read(dir).map_err(|e| e.to_string())?;
        if !case.keys.keys().any(|k| k.starts_with("three_d.")) {
            return Ok(None);
        }
        let mut run = Finished::open(dir, None).map_err(|e| e.to_string())?;
        let field = |name| run.header.levels.as_ref().and_then(|l| l.field(name));
        let (Some(u), Some(v)) = (field("u"), field("v")) else {
            return Err(format!("{}: no layered velocity", run.path.display()));
        };
        let ops = DGOperators2D::new(run.header.order);
        // (the bed alone: a probe does not read its gradient)
        let mut bathymetry = Bathymetry2D::flat(run.header.mesh.n_elements, ops.n_nodes);
        bathymetry.data = std::mem::take(&mut run.header.bathymetry);
        let two_beds = run.case.keys.get("bathymetry.slopes_3d.layers_only");
        Ok(Some(Self {
            two_beds: two_beds.and_then(|v| v.as_bool()) == Some(true),
            run,
            ops,
            bathymetry,
            velocity: [u, v],
        }))
    }

    /// The current `depth` metres below mean sea level at station `s` at `p`,
    /// frame by frame (model times, along the mesh's axes), where the run's
    /// station records `series` sample it; and notes, if the run's bed is
    /// above that depth, and of the two depths where the layers are not on
    /// the depth-mean flow's bed.
    ///
    /// The depth is a level: a moored meter stays where it is while the
    /// surface rises and falls, so it is `depth + η` below the surface.
    fn current(
        &mut self,
        s: &Station,
        p: [f64; 2],
        depth: f64,
        series: &StationSeries,
    ) -> Result<(CurrentTimeSeries, Vec<String>), String> {
        let Finished {
            path,
            reader,
            header,
            times,
            ..
        } = &mut self.run;
        let locator = PointLocator2D::new(&header.mesh);
        let (probe, _) = current_point(&locator, &self.ops, &self.bathymetry, s, p)
            .ok_or_else(|| format!("{}: the station is not in it", path.display()))?;
        let sigma = &header.levels.as_ref().expect("3D").sigma;
        let k = probe.element();
        let bed = self.bathymetry.element(k);
        let [u, v] = self.velocity;
        let mut frame = SnapshotFrame::default();
        let mut below_the_bed = false;
        let mut depths = Vec::with_capacity(times.len());
        let mut data = Vec::with_capacity(times.len());
        for i in 0..times.len() {
            reader
                .read_element_into(i, k, &mut frame)
                .map_err(|e| format!("{}: {e}", path.display()))?;
            // (the frame has the one element)
            let one = ElementIndex::new(0);
            let column = WaterColumn::new(one, probe.weights(), &frame.eta, bed, sigma);
            let water = column.depth();
            if water.is_nan() || water <= 0.0 {
                continue;
            }
            let down = depth + column.surface();
            below_the_bed |= down > water;
            depths.push(water);
            let fields = [&frame.layers[u][..], &frame.layers[v][..]];
            let [u, v] = column.velocity_at_sigma(fields, -(down / water).clamp(0.0, 1.0));
            data.push(CurrentPoint::new(frame.t, u, v));
        }
        let mut notes = Vec::new();
        if below_the_bed {
            notes.push(format!(
                "its record is {depth} m down, below the run's bed there at {:.1} m: the lowest \
                 layer is scored",
                -probe.evaluate(bed)
            ));
        }
        if self.two_beds {
            let mean = |x: &[f64]| x.iter().sum::<f64>() / x.len() as f64;
            let (layers, flow) = (mean(&depths), mean(&series.depth_m));
            notes.push(format!(
                "its layers lie on {layers:.1} m of water and their depth-mean flow on {flow:.1} m \
                 (bathymetry.slopes_3d.layers_only): the current scored is the layers', about \
                 {:.2} times the flow's",
                flow / layers
            ));
        }
        let mut current = CurrentTimeSeries::new(&[], &[], &[]);
        current.data = data;
        Ok((current, notes))
    }
}

/// Write the score files `(name, text)` in `dir`.
fn write_files<const N: usize>(dir: &Path, files: [(&str, String); N]) -> Result<(), CaseError> {
    for (name, text) in files {
        let path = dir.join(name);
        fs::write(&path, text).map_err(|e| CaseError::Io(format!("{}: {e}", path.display())))?;
    }
    Ok(())
}

/// `current_skill.csv` (each station's current and its parent's against the
/// record and the record's tidal prediction, the run's against its parent's),
/// `current_constituents.csv` (their tidal ellipses against the record's) and
/// `current_statistics.csv` (what a site survey prints and the speed's
/// distribution, [`CurrentStatistics`]: of the run and its parent, of the
/// observations at the run's samples, and of the whole record) in `dir`.
fn write_current_scores(dir: &Path, stations: &[StationSeries]) -> Result<(), CaseError> {
    let mut skill = String::from(
        "station,series,depth_m,reference,reference_depth_m,samples,rms_difference_m_s,rms_reference_m_s,bias_east_m_s,bias_north_m_s,speed_rmse_m_s,speed_bias_m_s,correlation,veering_deg\n",
    );
    let mut constants = String::from(
        "station,series,constituent,major_m_s,minor_m_s,inclination_deg,lag_deg,inferred,record_major_m_s,record_minor_m_s,record_inclination_deg,record_lag_deg,abs_dw_m_s\n",
    );
    let mut statistics = String::from(
        "station,series,depth_m,samples,mean_speed_m_s,median_speed_m_s,p90_speed_m_s,p99_speed_m_s,max_speed_m_s,share_under_1_cm_s,share_under_3_cm_s,residual_east_m_s,residual_north_m_s,tidal_share\n",
    );
    for s in stations {
        let Some(score) = &s.current else { continue };
        let mut write_skill =
            |(series, level): (&str, CurrentLevel),
             (reference, at): (&str, CurrentLevel),
             result: &Result<CurrentSkill, AnalysisError>| {
                let Ok(v) = result else { return };
                let _ = writeln!(
                    skill,
                    "{},{series},{},{reference},{},{},{},{},{},{},{},{},{},{}",
                    s.name,
                    level.column(),
                    at.column(),
                    v.n,
                    v.rms_difference,
                    v.rms_reference,
                    v.bias[0],
                    v.bias[1],
                    v.speed_rmse,
                    v.speed_bias,
                    v.correlation,
                    v.veering_deg
                );
            };
        for (name, model) in score.models() {
            let (of, c) = ((name, model.level), &model.comparison);
            write_skill(of, ("observations", score.level), &c.vs_observations);
            write_skill(of, ("tidal_prediction", score.level), &c.vs_prediction);
        }
        if let (Some(parent), Some(v)) = (&score.parent, &score.run_vs_parent) {
            write_skill((RUN, score.run.level), ("parent", parent.level), v);
        }
        for (name, model) in score.models() {
            for e in &model.comparison.ellipses {
                let (m, r) = (e.model, e.record);
                let _ = writeln!(
                    constants,
                    "{},{name},{},{},{},{},{},{},{},{},{},{},{}",
                    s.name,
                    m.name,
                    m.major,
                    m.minor,
                    m.inclination_deg,
                    m.lag_deg,
                    m.inferred,
                    r.major,
                    r.minor,
                    r.inclination_deg,
                    r.lag_deg,
                    e.complex_difference()
                );
            }
        }
        let mut write_statistics =
            |series: &str, level: CurrentLevel, of: &Option<CurrentStatistics>| {
                let Some(v) = of else { return };
                let _ = writeln!(
                    statistics,
                    "{},{series},{},{},{},{},{},{},{},{},{},{},{},{}",
                    s.name,
                    level.column(),
                    v.n,
                    v.mean_speed,
                    v.median_speed,
                    v.p90_speed,
                    v.p99_speed,
                    v.max_speed,
                    v.under_1_cm_s,
                    v.under_3_cm_s,
                    v.residual[0],
                    v.residual[1],
                    v.tidal_share.map_or(String::new(), |r| r.to_string())
                );
            };
        for (name, model) in score.models() {
            write_statistics(name, model.level, &model.comparison.model);
        }
        write_statistics("observations", score.level, &score.run.comparison.record);
        write_statistics("whole_record", score.level, &score.record);
    }
    write_files(
        dir,
        [
            ("current_skill.csv", skill),
            ("current_constituents.csv", constants),
            ("current_statistics.csv", statistics),
        ],
    )
}

/// `gauge_skill.csv` (each gauged station's surface and its parent model's
/// against the observations, the run's against the gauge's tidal prediction
/// and against the parent), `gauge_constituents.csv` (its reference
/// constants against the gauge's) and `gauge_daily.csv` (each day's skill
/// against the observations over its hours 3–24, `DailySkill`: the run's
/// days, and all those of the parent's record) in `dir`.
fn write_gauge_scores(dir: &Path, stations: &[StationSeries]) -> Result<(), CaseError> {
    let mut skill = String::from(
        "station,series,reference,samples,rmse_m,centred_rmse_m,bias_m,correlation,std_series_m,std_reference_m\n",
    );
    let mut constants = String::from(
        "station,constituent,model_amplitude_m,model_lag_deg,inferred,gauge_amplitude_m,gauge_lag_deg,amplitude_ratio,lag_difference_deg,abs_dz_m\n",
    );
    let mut daily = String::from("station,series,day,samples,centred_rmse_m,bias_m\n");
    for s in stations {
        let Some(g) = &s.gauge else { continue };
        let mut write_days = |series: &str, days: &[DailySkill]| {
            for d in days {
                let day = ModelClock::new(d.day_unix).format(0.0);
                let _ = writeln!(
                    daily,
                    "{},{series},{},{},{},{}",
                    s.name,
                    &day[..10],
                    d.n,
                    d.centred_rmse,
                    d.bias
                );
            }
        };
        let mut write_skill =
            |series: &str, reference: &str, score: &Result<SkillScore, AnalysisError>| {
                if let Ok(v) = score {
                    let _ = writeln!(
                        skill,
                        "{},{series},{reference},{},{},{},{},{},{},{}",
                        s.name,
                        v.n,
                        v.rmse,
                        v.centred_rmse,
                        v.bias,
                        v.correlation,
                        v.std.0,
                        v.std.1
                    );
                }
            };
        write_skill(RUN, "observations", &g.vs_observations);
        write_skill(RUN, "tidal_prediction", &g.vs_prediction);
        write_days(RUN, &g.daily);
        for p in &g.parents {
            let parent = p.surface.name();
            write_skill(parent, "observations", &p.vs_observations);
            write_skill(RUN, parent, &p.model_vs_parent);
            write_days(parent, &p.daily);
        }
        let Ok(model) = &g.model_fit else { continue };
        for c in &g.constituents {
            let inferred = model.get(c.name).is_some_and(|m| m.inferred);
            let _ = writeln!(
                constants,
                "{},{},{},{},{inferred},{},{},{},{},{}",
                s.name,
                c.name,
                c.model_amplitude,
                c.model_phase.to_degrees(),
                c.obs_amplitude,
                c.obs_phase.to_degrees(),
                c.amplitude_ratio,
                c.phase_error_degrees(),
                c.complex_difference()
            );
        }
    }
    write_files(
        dir,
        [
            ("gauge_skill.csv", skill),
            ("gauge_constituents.csv", constants),
            ("gauge_daily.csv", daily),
        ],
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::case::ParentCurrent;
    use crate::case::station_records::ParentFiles;
    use crate::io::SnapshotWriter;
    use crate::mesh::Mesh2D;
    use crate::tides::constituent_period;
    use crate::vertical::SigmaGrid;
    use std::f64::consts::TAU;

    const DEPTH: f64 = 40.0;
    const LEVELS: usize = 10;

    /// The sheared tide of the tests, `z` (m) from mean sea level: 0.3 m/s at
    /// the surface and 0.01 less a metre along x, and a tenth of it across a
    /// quarter of a period later, under a 1 m tide.
    fn eta(t: f64) -> f64 {
        (TAU * t / constituent_period("M2").unwrap()).cos()
    }
    fn velocity(t: f64, z: f64) -> [f64; 2] {
        let phase = TAU * t / constituent_period("M2").unwrap();
        let speed = 0.3 + 0.01 * z;
        [speed * phase.cos(), 0.1 * speed * phase.sin()]
    }

    /// The case of three meters in 40 m of water, at 5 m, at 62 m (under the
    /// bed) and of the depth mean, in `dir` with their records every 10
    /// minutes of its 72 h, and the hourly snapshots of a run that has the
    /// same current.
    fn moored(dir: &Path) -> CaseFile {
        // The lowest layer's centre
        let lowest = |t: f64| eta(t) - (DEPTH + eta(t)) * (1.0 - 0.5 / LEVELS as f64);
        let middle = |t: f64| 0.5 * (eta(t) - DEPTH);
        let start = 1_749_945_600.0;
        for (name, header, z) in [
            ("5m.txt", "# depth: 5\n", &(|_| -5.0) as &dyn Fn(f64) -> f64),
            ("62m.txt", "# depth: 62\n", &lowest),
            ("mean.txt", "# units: m/s\n", &middle),
        ] {
            let mut text = header.to_string();
            for i in 0..=6 * 72 {
                let t = 600.0 * f64::from(i);
                let [u, v] = velocity(t, z(t));
                text += &format!("{} {u} {v}\n", start + t);
            }
            fs::write(dir.join(name), text).unwrap();
        }
        let station = |name: &str, file: &str| {
            format!(
                "[[output.station]]\nname = {name:?}\nlon = 8.52\nlat = 63.509\n\
                 current = {file:?}\n"
            )
        };
        let case = format!(
            r#"
            [run]
            name = "rig"
            start = "2025-06-15T00:00:00Z"
            duration_hours = 72.0
            [mesh]
            origin = {{ lat = 63.5, lon = 8.5 }}
            [mesh.rectangle]
            x_m = [0.0, 4000.0]
            y_m = [0.0, 2000.0]
            nx = 4
            ny = 2
            [bathymetry]
            depth_m = {DEPTH:?}
            [three_d]
            levels = {LEVELS}
            profile = [[-10.0, 8.0, 34.0]]
            [output]
            directory = "."
            spinup_hours = 12.0
            {}{}{}
            "#,
            station("upper", "5m.txt"),
            station("lower", "62m.txt"),
            station("mean", "mean.txt"),
        );
        let path = dir.join("case.toml");
        fs::write(&path, case).unwrap();
        let file = CaseFile::read(&path, &[]).unwrap();
        let resolved = format!("# this build\n{}", file.case.resolved().to_toml());
        fs::write(dir.join("case.resolved.toml"), resolved).unwrap();

        let mesh = Mesh2D::uniform_rectangle(0.0, 4000.0, 0.0, 2000.0, 4, 2);
        let ops = DGOperators2D::new(2);
        let n = mesh.n_elements * ops.n_nodes;
        let sigma = SigmaGrid::uniform(LEVELS);
        let path = dir.join("rig.dgsnap");
        let bed = vec![-DEPTH; n];
        let mut snapshots =
            SnapshotWriter::create_3d(&path, &mesh, &ops, &bed, &sigma, None, &[]).unwrap();
        for hour in 0..=72 {
            let t = 3600.0 * f64::from(hour);
            let layers: Vec<[f64; 2]> = (0..n)
                .flat_map(|_| sigma.sigma_rho())
                .map(|s| velocity(t, eta(t) + (DEPTH + eta(t)) * s))
                .collect();
            let field = |c: usize| layers.iter().map(|u| u[c] as f32).collect::<Vec<_>>();
            let mean = velocity(t, middle(t)).map(|u| vec![u as f32; n]);
            let still = vec![0.0; n * LEVELS];
            snapshots
                .write_fields(
                    t,
                    &vec![eta(t) as f32; n],
                    &mean[0],
                    &mean[1],
                    &[],
                    &[&field(0), &field(1), &still, &still],
                )
                .unwrap();
        }
        file
    }

    /// The stations' own records: the depth mean, every half hour.
    fn series(file: &CaseFile) -> Vec<StationSeries> {
        let of = |s: &Station| {
            let time_s: Vec<f64> = (0..=144).map(|i| 1800.0 * f64::from(i)).collect();
            let mean = |c: usize| {
                let at = |&t: &f64| velocity(t, 0.5 * (eta(t) - DEPTH))[c];
                time_s.iter().map(at).collect()
            };
            StationSeries {
                name: s.name.clone(),
                u_m_s: mean(0),
                v_m_s: mean(1),
                time_s,
                ..Default::default()
            }
        };
        file.case.output.stations.iter().map(of).collect()
    }

    /// A 3D run's current is taken at the level of the meter, which stays
    /// while the surface moves 2 m: against a record of its own sheared
    /// current it has no error but the snapshots' `f32`, 5 m down, in the
    /// lowest layer for a meter under its bed, and as the depth mean. Taken
    /// 5 m below the surface it would be up to 1 cm/s off, as the depth mean
    /// 15.
    /// A parent with half the current is scored beside it.
    #[test]
    fn a_3d_runs_current_is_scored_at_its_records_level() {
        let dir = tempfile::tempdir().unwrap();
        let file = moored(dir.path());
        let mut notes = Vec::new();
        let mut parents = ParentFiles::of(&file.case);
        let mut records: Vec<StationRecords> = file
            .case
            .output
            .stations
            .iter()
            .map(|s| file.station_records(s, &mut parents, &mut notes).unwrap())
            .collect();
        let upper = records[0].current.as_mut().unwrap();
        assert!(upper.parent.is_none());
        let mut half = upper.record.observed.clone();
        half.data.retain(|p| p.time % 3600.0 == 0.0);
        for p in &mut half.data {
            (p.u, p.v) = (0.5 * p.u, 0.5 * p.v);
        }
        upper.parent = Some(ParentCurrent {
            level: CurrentLevel::At(5.0),
            series: half,
        });
        let records: Vec<_> = records.iter().collect();
        let score = |notes: &mut Vec<String>| {
            let mut stations = series(&file);
            file.score_stations(&["M2"], &records, &mut stations, notes)
                .unwrap();
            stations
        };

        let stations = score(&mut notes);
        println!("{}", notes.join("\n"));
        let scores: Vec<&CurrentScore> = stations
            .iter()
            .map(|s| s.current.as_ref().unwrap())
            .collect();
        // Hourly frames from 12 h to 72 h; the mean's records are half-hourly
        for (s, (level, n)) in scores.iter().zip([
            (CurrentLevel::At(5.0), 61),
            (CurrentLevel::At(62.0), 61),
            (CurrentLevel::DepthMean, 121),
        ]) {
            assert_eq!((s.level, s.run.level), (level, level));
            let c = &s.run.comparison;
            let v = c.vs_observations.as_ref().unwrap();
            println!("{level}: {v:?}");
            assert_eq!(v.n, n);
            assert!(v.rms_difference < 1e-7, "{v:?}");
            assert!((v.correlation - 1.0).abs() < 1e-12 && v.veering_deg.abs() < 1e-4);
            assert!(c.ellipses.iter().any(|e| e.model.name == "M2"));
        }
        let below: Vec<&String> = notes
            .iter()
            .filter(|n| n.contains("below the run's bed"))
            .collect();
        assert_eq!(below.len(), 1);
        assert!(
            below[0].contains("\"lower\"") && below[0].contains("40.0 m"),
            "{below:?}"
        );

        let parent = scores[0].parent.as_ref().unwrap();
        let v = parent.comparison.vs_observations.as_ref().unwrap();
        assert_eq!(v.n, 61, "over the run's scored time");
        assert!((v.rms_difference - 0.5 * v.rms_reference).abs() < 1e-7);
        let v = scores[0].run_vs_parent.as_ref().unwrap().as_ref().unwrap();
        assert!((v.rms_difference - v.rms_reference).abs() < 1e-6);

        // The files' rows
        let read = |name: &str| fs::read_to_string(dir.path().join(name)).unwrap();
        for (file, rows) in [
            (
                "current_skill.csv",
                &[
                    "upper,run,5,observations,5,61,",
                    "upper,run,5,tidal_prediction,5,61,",
                    "upper,parent,5,observations,5,61,",
                    "upper,parent,5,tidal_prediction,5,61,",
                    "upper,run,5,parent,5,61,",
                    "lower,run,62,observations,62,61,",
                    "lower,run,62,tidal_prediction,62,61,",
                    "mean,run,mean,observations,mean,121,",
                    "mean,run,mean,tidal_prediction,mean,121,",
                ][..],
            ),
            (
                "current_statistics.csv",
                &[
                    "upper,run,5,61,",
                    "upper,parent,5,61,",
                    "upper,observations,5,61,",
                    "upper,whole_record,5,433,",
                    "lower,run,62,61,",
                    "lower,observations,62,61,",
                    "lower,whole_record,62,433,",
                    "mean,run,mean,121,",
                    "mean,observations,mean,121,",
                    "mean,whole_record,mean,433,",
                ][..],
            ),
        ] {
            let text = read(file);
            let lines: Vec<&str> = text.lines().skip(1).collect();
            assert_eq!(lines.len(), rows.len(), "{text}");
            for (line, row) in lines.iter().zip(rows) {
                assert!(line.starts_with(row), "{line}: {row}");
            }
            let columns = text.lines().next().unwrap().split(',').count();
            assert!(
                lines.iter().all(|l| l.split(',').count() == columns),
                "{text}"
            );
        }
        assert!(read("current_constituents.csv").contains("\nupper,run,M2,"));

        // With snapshots that an earlier run left there, this one has the
        // depth mean, 15 cm/s from the current at 5 m at its strongest, and
        // says so
        let resolved = dir.path().join("case.resolved.toml");
        let text = fs::read_to_string(&resolved).unwrap();
        assert!(text.contains("snapshot = true"), "{text}");
        fs::write(
            &resolved,
            text.replace("snapshot = true", "snapshot = false"),
        )
        .unwrap();
        let mut notes = Vec::new();
        let stations = score(&mut notes);
        let upper = &stations[0].current.as_ref().unwrap().run;
        assert_eq!(upper.level, CurrentLevel::DepthMean);
        let v = upper.comparison.vs_observations.as_ref().unwrap();
        assert!((0.09..0.12).contains(&v.rms_difference), "{v:?}");
        assert_eq!(notes.len(), 2, "{notes:?}");
        assert!(
            notes
                .iter()
                .all(|n| n.contains("depth-mean") && n.contains("rig.dgsnap"))
        );
    }
}
