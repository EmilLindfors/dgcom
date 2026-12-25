//! What a `[[output.station]]`'s current is scored against: a measured
//! record, and the parent model's current there.
//!
//! A current meter measures at a depth, an ADCP in bins; a 2D run has the
//! depth mean alone. So each series says where in the water it is
//! ([`CurrentLevel`]): a 3D run's and its parent's are taken at the record's
//! depth, a 2D run's and its parent's are the depth mean whatever the
//! record's depth. The parent beside the run says what the finer mesh is
//! worth: whether the run is nearer to the record than what it was nested
//! in.

use std::fmt;

use super::schema::Station;
use super::station_records::{ParentFiles, ParentThere};
use super::{CaseError, CaseFile};
use crate::analysis::{CurrentRecord, CurrentTimeSeries};
use crate::io::{CoordinateProjection, TimeStencil, read_adcp_file};

/// Where in the water a current is taken.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CurrentLevel {
    /// The mean over the water's depth
    DepthMean,
    /// This far below mean sea level (m)
    At(f64),
}

impl CurrentLevel {
    /// The level of a record whose station has `depth`.
    pub fn of(depth: Option<f64>) -> Self {
        depth.map_or(Self::DepthMean, Self::At)
    }

    /// Its value in the score files' `depth_m` columns.
    pub(super) fn column(self) -> String {
        match self {
            Self::DepthMean => "mean".into(),
            Self::At(d) => d.to_string(),
        }
    }
}

impl fmt::Display for CurrentLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DepthMean => write!(f, "depth mean"),
            Self::At(d) => write!(f, "{d} m down"),
        }
    }
}

/// What a station's current is scored against.
#[derive(Clone, Debug)]
pub struct StationCurrent {
    /// The measured record, read and fitted
    pub record: CurrentRecord,
    /// The parent model's current there, if the case has a parent with one
    pub parent: Option<ParentCurrent>,
}

impl StationCurrent {
    /// Where in the water the record was measured.
    pub fn level(&self) -> CurrentLevel {
        CurrentLevel::of(self.record.station.depth)
    }
}

/// A parent model's current at a station (Unix times, east and north).
#[derive(Clone, Debug)]
pub struct ParentCurrent {
    /// Where in the water it is
    pub level: CurrentLevel,
    pub series: CurrentTimeSeries,
}

impl CaseFile {
    /// The record station `s`'s current is scored against; `None` if it has
    /// no `current`.
    pub(super) fn station_current(
        &self,
        s: &Station,
        parents: &mut ParentFiles,
        notes: &mut Vec<String>,
    ) -> Result<Option<StationCurrent>, CaseError> {
        let Some(file) = &s.current else {
            return Ok(None);
        };
        let path = self.resolve(file);
        let file =
            read_adcp_file(&path).map_err(|e| CaseError::Io(format!("{}: {e}", path.display())))?;
        let mut station = file.station;
        station.name.clone_from(&s.name);
        let record = CurrentRecord::new(station, &file.time_series);
        let level = CurrentLevel::of(record.station.depth);
        notes.push(format!(
            "station {:?}: current record of {:.1} days, {level}, {}",
            s.name,
            record.days(),
            match &record.fit {
                Ok(fit) => format!("{} constituents fitted", fit.ellipses.len()),
                Err(e) => format!("no fit ({e}): skill against the observations only"),
            }
        ));
        if let Some(d) = self.record_offset(s, &record).filter(|d| *d > 50.0) {
            notes.push(format!(
                "station {:?}: {d:.0} m from where its current record says it was measured",
                s.name
            ));
        }
        let nestings: Vec<_> = self.nestings().collect();
        let there = nestings
            .iter()
            .find_map(|n| self.parent_at(s, n, parents, notes));
        let parent = there.and_then(|there| {
            let parent = parent_current(&there, record.station.depth);
            notes.push(match &parent {
                Some(p) => format!(
                    "station {:?}: the parent's current there from {}, {:.1} days, {}{}",
                    s.name,
                    there.path.display(),
                    p.series.duration() / 86_400.0,
                    p.level,
                    there.sampled()
                ),
                None => format!(
                    "station {:?}: no parent to compare: {} has no current",
                    s.name,
                    there.path.display()
                ),
            });
            parent
        });
        Ok(Some(StationCurrent { record, parent }))
    }

    /// How far station `s` is from the position in its current record's
    /// header (m), if the mesh is placed and the header has one.
    fn record_offset(&self, s: &Station, record: &CurrentRecord) -> Option<f64> {
        let projection = self.case.projection()?;
        let (_, (x, y)) = self.station_position(s);
        let (x0, y0) = projection.geo_to_xy(record.station.latitude, record.station.longitude);
        let d = (x - x0).hypot(y - y0);
        d.is_finite().then_some(d)
    }
}

/// The parent's current `there`: `depth` metres down if it was read with its
/// profiles (its deepest value below its own bed), else its depth mean;
/// `None` if its file has no current.
fn parent_current(there: &ParentThere, depth: Option<f64>) -> Option<ParentCurrent> {
    let (reader, stencil) = (&there.reader, &there.stencil);
    let space = || stencil.idx.iter().map(|&k| k as usize).zip(stencil.w);
    let at = |t: usize| TimeStencil {
        idx: [t, 0, 0, 0],
        w: [1.0, 0.0, 0.0, 0.0],
        len: 1,
    };
    let steps = 0..reader.n_times();
    let (level, velocity): (_, Vec<[f64; 2]>) = match (depth, reader.velocity_profiles()) {
        (Some(depth), Some((u, v))) => {
            // (its bed where its levels are fractions of the water)
            let bed = reader.depth().map_or(f64::INFINITY, |h| {
                space()
                    .filter(|&(_, w)| w > 0.0)
                    .map(|(k, w)| w * h[k])
                    .sum()
            });
            let sample = |t: usize| {
                [u, v].map(|field| {
                    let mut out = [f64::NAN];
                    field.sample(&at(t), stencil, &[depth], bed, &mut out);
                    out[0]
                })
            };
            (CurrentLevel::At(depth), steps.map(sample).collect())
        }
        _ => {
            let (u, v) = (reader.u()?, reader.v()?);
            let sample = |t: usize| [u, v].map(|field| field.interpolate(&at(t), space()));
            (CurrentLevel::DepthMean, steps.map(sample).collect())
        }
    };
    let (u, v): (Vec<f64>, Vec<f64>) = velocity.iter().map(|&[u, v]| (u, v)).unzip();
    let mut series = CurrentTimeSeries::new(reader.times(), &u, &v).with_name("the parent");
    series.data.retain(|p| p.u.is_finite() && p.v.is_finite());
    (!series.is_empty()).then_some(ParentCurrent { level, series })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::{
        FieldSeries, GeoGrid, OceanModelReader, ProfileLevels, ProfileSeries, Stencil,
    };
    use std::sync::Arc;

    /// A parent's current at a depth is its profile's there, linear between
    /// its levels and the lowest value below them; without profiles, or for a
    /// depth-mean record, its depth mean. An output with nothing there is
    /// left out.
    #[test]
    fn a_parents_current_is_taken_at_the_records_depth() {
        let grid = GeoGrid::regular(vec![8.0, 8.1], vec![63.0, 63.1]).unwrap();
        let times = vec![0.0, 3600.0, 7200.0];
        let mean = |x: f32| FieldSeries::new(4, vec![x; 12]);
        let plain = OceanModelReader::new(grid, times)
            .unwrap()
            .with_depth(vec![30.0; 4])
            .with_velocity(mean(0.2), mean(-0.1), "test");
        // [time][point][level]: 0.3 at the surface, 0.2 at 10 m, 0 at 20 m,
        // growing with time; no value at the last output
        let profile = |scale: f32| {
            let data = (0..3).flat_map(|t| {
                let grown = if t == 2 {
                    f32::NAN
                } else {
                    scale * (1.0 + t as f32)
                };
                (0..4).flat_map(move |_| [0.3, 0.2, 0.0].map(|u| grown * u))
            });
            ProfileSeries::new(
                4,
                ProfileLevels::Depth(vec![0.0, 10.0, 20.0]),
                data.collect(),
            )
        };
        let layered = plain
            .clone()
            .with_profiles(Some((profile(1.0), profile(-0.5))), None, None);
        let there = |reader: OceanModelReader| ParentThere {
            path: "parent.nc".into(),
            stencil: Stencil::point(1),
            reader: Arc::new(reader),
            distance: None,
        };

        let near = |a: Vec<f64>, b: &[f64]| {
            assert_eq!(a.len(), b.len(), "{a:?}");
            assert!(a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-7), "{a:?}");
        };
        let at = |depth| parent_current(&there(layered.clone()), depth).unwrap();
        let five = at(Some(5.0));
        assert_eq!(five.level, CurrentLevel::At(5.0));
        assert_eq!(five.series.times(), [0.0, 3600.0]);
        near(five.series.u_values(), &[0.25, 0.5]);
        near(five.series.v_values(), &[-0.125, -0.25]);
        near(at(Some(25.0)).series.u_values(), &[0.0, 0.0]);
        for parent in [
            at(None),
            parent_current(&there(plain.clone()), Some(5.0)).unwrap(),
        ] {
            assert_eq!(parent.level, CurrentLevel::DepthMean);
            near(parent.series.u_values(), &[0.2; 3]);
            near(parent.series.v_values(), &[-0.1; 3]);
        }
        let level_only = OceanModelReader::new(plain.grid().clone(), vec![0.0])
            .unwrap()
            .with_ssh(FieldSeries::new(4, vec![0.0; 4]));
        assert!(parent_current(&there(level_only), Some(5.0)).is_none());
    }
}
