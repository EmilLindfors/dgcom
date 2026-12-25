//! What a `[[output.station]]` is scored against: a tide gauge's record of
//! its surface (`case::station_gauge`), a measured record of its current
//! (`case::station_current`), and the parent model there beside each.
//!
//! None of it needs the mesh, so `dgcom score` finds the same as the run did.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::domain::read_parent;
use super::schema::{Case, Nesting, Station};
use super::station_current::StationCurrent;
use super::station_gauge::StationGauge;
use super::{CaseError, CaseFile, mesh_position};
use crate::io::{CoordinateProjection, OceanModelReader, Stencil};

/// The records a station is scored against, read and fitted.
#[derive(Clone, Debug, Default)]
pub struct StationRecords {
    /// Of its surface (`gauge`)
    pub gauge: Option<StationGauge>,
    /// Of its current (`current`)
    pub current: Option<StationCurrent>,
}

impl StationRecords {
    /// Whether the station has nothing to be scored against.
    pub fn is_empty(&self) -> bool {
        self.gauge.is_none() && self.current.is_none()
    }
}

/// The parent models' files read so far, so that no station reads one again.
pub(super) struct ParentFiles {
    /// Whether they are read with their profiles: a 3D run's current is
    /// compared at its record's depth
    profiles: bool,
    read: HashMap<PathBuf, Result<Arc<OceanModelReader>, String>>,
}

impl ParentFiles {
    /// For the stations of `case`.
    pub(super) fn of(case: &Case) -> Self {
        Self {
            profiles: case.three_d.is_some()
                && case.output.stations.iter().any(|s| s.current.is_some()),
            read: HashMap::new(),
        }
    }

    /// `reader` is the file at `path` (with its profiles in a 3D run).
    pub(super) fn insert(&mut self, path: PathBuf, reader: Arc<OceanModelReader>) {
        self.read.insert(path, Ok(reader));
    }

    fn read(&mut self, path: &Path) -> Result<Arc<OceanModelReader>, String> {
        let profiles = self.profiles;
        self.read
            .entry(path.to_path_buf())
            .or_insert_with(|| {
                read_parent(path, profiles)
                    .map(Arc::new)
                    .map_err(|e| e.to_string())
            })
            .clone()
    }
}

/// A parent model at a station.
pub(super) struct ParentThere {
    /// Its file
    pub path: PathBuf,
    pub reader: Arc<OceanModelReader>,
    /// Its wet points around the station, or the nearest
    pub stencil: Stencil,
    /// ... which is this far away (m), if the station is in a cell without
    pub distance: Option<f64>,
}

impl ParentThere {
    /// Where it was sampled, for the notes: nothing at the station itself.
    pub fn sampled(&self) -> String {
        self.distance.map_or(String::new(), |d| {
            format!(", at its nearest wet point {d:.0} m away")
        })
    }
}

impl CaseFile {
    /// What station `s` is scored against; nothing without a `gauge` and a
    /// `current`. `parents` holds the parents' files read so far.
    pub(super) fn station_records(
        &self,
        s: &Station,
        parents: &mut ParentFiles,
        notes: &mut Vec<String>,
    ) -> Result<StationRecords, CaseError> {
        Ok(StationRecords {
            gauge: self.station_gauge(s, parents, notes)?,
            current: self.station_current(s, parents, notes)?,
        })
    }

    /// The parents the case's boundaries nest in.
    pub(super) fn nestings(&self) -> impl Iterator<Item = &Nesting> {
        self.case
            .boundaries
            .iter()
            .filter_map(|b| b.nesting.as_ref())
    }

    /// The parent of `nesting` at station `s`; `None`, and why in the notes,
    /// where it has no water within the station's `max_offset_m` or its file
    /// is not to be had (a finished run is scored without it).
    pub(super) fn parent_at(
        &self,
        s: &Station,
        nesting: &Nesting,
        files: &mut ParentFiles,
        notes: &mut Vec<String>,
    ) -> Option<ParentThere> {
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
        match reader.stencil_or_nearest(lon, lat, reach) {
            Some((stencil, distance)) => Some(ParentThere {
                path,
                reader,
                stencil,
                distance,
            }),
            None => not_compared(format!(
                "{} has no water within {reach} m of it",
                path.display()
            )),
        }
    }

    /// Longitude and latitude of station `s` of a placed case, and its
    /// position on the mesh.
    pub(super) fn station_position(&self, s: &Station) -> ([f64; 2], (f64, f64)) {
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
