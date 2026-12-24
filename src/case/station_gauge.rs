//! What a `[[output.station]]` is scored against: its tide gauge, and the
//! parent model there.
//!
//! A nested run's score at a gauge is mostly its parent's
//! ([`crate::analysis::ParentComparison`]), so each gauged station of a
//! nested case gets the parent's surface at the gauge too: its own ζ, and as
//! the run was given it, on the run's datum and with the tide corrected as
//! the nesting corrects it. The parent is the first `[boundary.nesting]`
//! file with water at the gauge, or the station's `gauge_parent`: the
//! parent's series there over a longer time (`scripts/norkyst_gauge_series.py`),
//! which a short file cut for one run cannot give. It needs no mesh, so
//! `dgcom score` finds the same as the run did.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::domain::{read_atlas, read_parent};
use super::schema::{Nesting, Station};
use super::{CaseError, CaseFile, mesh_position};
use crate::analysis::{GaugeRecord, ParentRecord, ParentSurface, TideGaugeStation};
use crate::io::{
    CoordinateProjection, OceanModelReader, TideGaugeFile, TimeStencil, read_tide_gauge_file,
};

/// What a station's surface is scored against.
#[derive(Clone, Debug)]
pub struct StationGauge {
    /// The tide gauge's record, read and fitted
    pub record: GaugeRecord,
    /// The parent model's surface at the gauge: none if the case has no
    /// parent there
    pub parents: Vec<ParentRecord>,
}

/// The parent models' files read so far, so that no station reads one again.
#[derive(Default)]
pub(super) struct ParentFiles(HashMap<PathBuf, Result<Arc<OceanModelReader>, String>>);

impl ParentFiles {
    /// `reader` is the file at `path`.
    pub(super) fn insert(&mut self, path: PathBuf, reader: Arc<OceanModelReader>) {
        self.0.insert(path, Ok(reader));
    }

    fn read(&mut self, path: &Path) -> Result<Arc<OceanModelReader>, String> {
        self.0
            .entry(path.to_path_buf())
            .or_insert_with(|| {
                read_parent(path, false)
                    .map(Arc::new)
                    .map_err(|e| e.to_string())
            })
            .clone()
    }
}

/// A tide gauge file, with its path in the error.
fn read_record(path: &Path) -> Result<TideGaugeFile, CaseError> {
    read_tide_gauge_file(path).map_err(|e| CaseError::Io(format!("{}: {e}", path.display())))
}

impl CaseFile {
    /// What station `s` is scored against, read and fitted; `None` if it has
    /// no `gauge`. `parents` holds the parents' files read so far.
    pub(super) fn station_gauge(
        &self,
        s: &Station,
        parents: &mut ParentFiles,
        notes: &mut Vec<String>,
    ) -> Result<Option<StationGauge>, CaseError> {
        let Some(file) = &s.gauge else {
            return Ok(None);
        };
        let file = read_record(&self.resolve(file))?;
        let station = file.station.clone().unwrap_or_else(|| {
            TideGaugeStation::new(
                s.name.clone(),
                s.lon.unwrap_or(f64::NAN),
                s.lat.unwrap_or(f64::NAN),
            )
        });
        let record = GaugeRecord::new(station, file.time_series.times(), file.time_series.values());
        notes.push(format!(
            "station {:?}: gauge record of {:.0} days, {}",
            s.name,
            record.days(),
            match &record.fit {
                Ok(fit) => format!(
                    "{} constituents fitted (R² {:.4})",
                    fit.constants.len(),
                    fit.r_squared
                ),
                Err(e) => format!("no fit ({e}): skill against the observations only"),
            }
        ));
        let parents = self.station_parents(s, parents, notes)?;
        Ok(Some(StationGauge { record, parents }))
    }

    /// The parent model's surface at station `s` ([`ParentSurface`]), if the
    /// case has one there.
    fn station_parents(
        &self,
        s: &Station,
        files: &mut ParentFiles,
        notes: &mut Vec<String>,
    ) -> Result<Vec<ParentRecord>, CaseError> {
        let nestings: Vec<&Nesting> = self
            .case
            .boundaries
            .iter()
            .filter_map(|b| b.nesting.as_ref())
            .collect();
        let (own, nesting) = match &s.gauge_parent {
            Some(file) => {
                let path = self.resolve(file);
                let series = read_record(&path)?.time_series;
                let own = ParentRecord::new(ParentSurface::Own, series.times(), series.values());
                notes.push(format!(
                    "station {:?}: the parent there from {}, {:.0} days",
                    s.name,
                    path.display(),
                    own.series().duration() / 86_400.0
                ));
                (own, nestings.first().copied())
            }
            None => {
                let sampled = nestings
                    .iter()
                    .find_map(|n| Some((self.parent_at(s, n, files, notes)?, Some(*n))));
                match sampled {
                    Some(found) => found,
                    None => return Ok(Vec::new()),
                }
            }
        };
        let forced = match nesting {
            Some(nesting) => Some(self.parent_as_forced(s, nesting, &own, notes)?),
            None => None,
        };
        Ok(std::iter::once(own).chain(forced).collect())
    }

    /// ζ of the parent of `nesting` at station `s`; `None`, and why in the
    /// notes, where it has no water within the station's `max_offset_m` or
    /// its file is not to be had (a finished run is scored without it).
    fn parent_at(
        &self,
        s: &Station,
        nesting: &Nesting,
        files: &mut ParentFiles,
        notes: &mut Vec<String>,
    ) -> Option<ParentRecord> {
        let path = self.resolve(&nesting.file);
        let mut not_compared = |why: String| {
            notes.push(format!("station {:?}: no parent to compare: {why}", s.name));
            None
        };
        let reader = match files.read(&path) {
            Ok(reader) => reader,
            Err(e) => return not_compared(e),
        };
        let ([lon, lat], _) = self.station_position(s);
        let reach = s.max_offset_m;
        let Some((stencil, distance)) = reader.stencil_or_nearest(lon, lat, reach) else {
            return not_compared(format!(
                "{} has no water within {reach} m of it",
                path.display()
            ));
        };
        let ssh = reader.ssh()?;
        let zeta: Vec<f64> = (0..reader.n_times())
            .map(|t| {
                let at = TimeStencil {
                    idx: [t, 0, 0, 0],
                    w: [1.0, 0.0, 0.0, 0.0],
                    len: 1,
                };
                let space = stencil.idx.iter().map(|&k| k as usize).zip(stencil.w);
                ssh.interpolate(&at, space)
            })
            .collect();
        let own = ParentRecord::new(ParentSurface::Own, reader.times(), &zeta);
        notes.push(format!(
            "station {:?}: the parent there from {}, {:.1} days{}",
            s.name,
            path.display(),
            own.series().duration() / 86_400.0,
            distance.map_or(String::new(), |d| format!(
                ", at its nearest wet point {d:.0} m away"
            ))
        ));
        Some(own)
    }

    /// `own` as a run nested by `nesting` is given it at station `s`: shifted
    /// to the run's datum, its tide corrected. The ramp is left out (the
    /// scores start after it), and without `level_m` and an atlas the level
    /// is the parent's mean at the gauge, where the nesting takes its mean
    /// over the boundary.
    fn parent_as_forced(
        &self,
        s: &Station,
        nesting: &Nesting,
        own: &ParentRecord,
        notes: &mut Vec<String>,
    ) -> Result<ParentRecord, CaseError> {
        let clock = self
            .case
            .clock()?
            .expect("validated: a gauge needs a start");
        let atlas = match &nesting.atlas {
            Some(file) => {
                let path = self.resolve(file);
                Some((read_atlas(&path)?, path))
            }
            None => None,
        };
        let level = nesting
            .level_m
            .or_else(|| Some(-atlas.as_ref()?.0.mean_level()?))
            .unwrap_or_else(|| {
                let values = own.series().values();
                -values.iter().sum::<f64>() / values.len().max(1) as f64
            });
        let correction = match &atlas {
            Some((raw, path)) => self.parent_tide_correction(nesting, raw, path)?,
            None => None,
        };
        let Some((correction, _)) = correction else {
            return Ok(own.changed(ParentSurface::AsForced, |_, zeta| zeta + level));
        };
        let ([lon, lat], xy) = self.station_position(s);
        let projection = self.case.projection().expect("validated: placed");
        let tide = correction
            .tides_at(&[xy], &projection, &clock, f64::INFINITY)
            .map_err(|e| CaseError::Invalid(format!("station {:?}: {e}", s.name)))?;
        if let Some((_, distance)) = correction.nearest(lon, lat) {
            notes.push(format!(
                "station {:?}: the parent as forced has the boundary's tide correction, from \
                 the atlas's points nearest to the station ({:.1} km)",
                s.name,
                distance / 1000.0
            ));
        }
        Ok(own.changed(ParentSurface::AsForced, |time, zeta| {
            zeta + level + tide.evaluate(0, clock.model_time(time)).0
        }))
    }

    /// Longitude and latitude of station `s` of a placed case, and its
    /// position on the mesh.
    fn station_position(&self, s: &Station) -> ([f64; 2], (f64, f64)) {
        let projection = self.case.projection().expect("validated: placed");
        let [x, y] = mesh_position(Some(&projection), s.x_m, s.y_m, s.lon, s.lat);
        let geographic = match (s.lon, s.lat) {
            (Some(lon), Some(lat)) => [lon, lat],
            _ => {
                let (lat, lon) = projection.xy_to_geo(x, y);
                [lon, lat]
            }
        };
        (geographic, (x, y))
    }
}
