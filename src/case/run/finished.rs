//! A finished run's output directory: the case it ran and its snapshots.

use std::path::{Path, PathBuf};

use super::CaseError;
use super::restart::RunCase;
use crate::io::{SnapshotHeader, SnapshotReader};

/// A finished run's snapshot file, and the case it ran.
pub(super) struct Finished {
    pub path: PathBuf,
    pub reader: SnapshotReader,
    pub header: SnapshotHeader,
    pub times: Vec<f64>,
    pub case: RunCase,
}

impl Finished {
    /// The run in `dir`: its whole state's file, or its region's. A whole
    /// file that the run did not write (`output.snapshot = false`) is an
    /// earlier run's, and refused.
    pub fn open(dir: &Path, region: Option<&str>) -> Result<Self, CaseError> {
        let case = RunCase::read(dir)?;
        let name = case.text("run.name").unwrap_or("case");
        let path = dir.join(match region {
            Some(region) => format!("{name}_{region}.dgsnap"),
            None => format!("{name}.dgsnap"),
        });
        let io = |e: &dyn std::fmt::Display| CaseError::Io(format!("{}: {e}", path.display()));
        let written = case.keys.get("output.snapshot").and_then(|v| v.as_bool());
        if region.is_none() && written == Some(false) {
            return Err(io(&"the run did not write it (output.snapshot = false)"));
        }
        let mut reader = SnapshotReader::open(&path).map_err(|e| io(&e))?;
        let header = reader.header().clone();
        let times = reader.times().map_err(|e| io(&e))?;
        if let Some(i) = (1..times.len()).find(|&i| times[i] <= times[i - 1]) {
            return Err(io(&format!("frame {i} is not after the one before it")));
        }
        Ok(Self {
            path,
            reader,
            header,
            times,
            case,
        })
    }
}
