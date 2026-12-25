//! What a `[[output.station]]`'s surface is scored against: its tide gauge,
//! and the parent model there.
//!
//! A nested run's score at a gauge is mostly its parent's
//! ([`crate::analysis::ParentComparison`]), so each gauged station of a
//! nested case gets the parent's surface at the gauge too: its own ζ, and as
//! the run was given it, on the run's datum and with the tide corrected as
//! the nesting corrects it. The parent is the first `[boundary.nesting]`
//! file with water at the gauge, or the station's `gauge_parent`: the
//! parent's series there over a longer time (`scripts/norkyst_gauge_series.py`),
//! which a short file cut for one run cannot give.

use std::path::Path;

use super::domain::read_atlas;
use super::schema::{Nesting, Station};
use super::station_records::ParentFiles;
use super::{CaseError, CaseFile};
use crate::analysis::{GaugeRecord, ParentRecord, ParentSurface, TideGaugeStation};
use crate::io::{TideGaugeFile, TimeStencil, read_tide_gauge_file};

/// What a station's surface is scored against.
#[derive(Clone, Debug)]
pub struct StationGauge {
    /// The tide gauge's record, read and fitted
    pub record: GaugeRecord,
    /// The parent model's surface at the gauge: none if the case has no
    /// parent there
    pub parents: Vec<ParentRecord>,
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
        let nestings: Vec<&Nesting> = self.nestings().collect();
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
                    .find_map(|n| Some((self.parent_surface(s, n, files, notes)?, Some(*n))));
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

    /// ζ of the parent of `nesting` at station `s` ([`Self::parent_at`]).
    fn parent_surface(
        &self,
        s: &Station,
        nesting: &Nesting,
        files: &mut ParentFiles,
        notes: &mut Vec<String>,
    ) -> Option<ParentRecord> {
        let there = self.parent_at(s, nesting, files, notes)?;
        let (reader, stencil) = (&there.reader, &there.stencil);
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
            there.path.display(),
            own.series().duration() / 86_400.0,
            there.sampled()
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
}
