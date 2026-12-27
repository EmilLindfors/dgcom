//! A case run's restarts (`[restart]`): when they are written, what a case
//! run keeps in them beside the state, and the check of a resumed run's case
//! against the one that wrote the restart.
//!
//! A restart's driver data holds:
//! - `text.case`: the resolved case of the run that wrote it, as
//!   `case.resolved.toml` (with its build line);
//! - `metadata`: `build` ([`crate::provenance::describe`]) and each station's
//!   name (`station.<j>`);
//! - `extra.station.<j>.<field>`: each station's records so far
//!   ([`StationSeries`]'s fields);
//! - `extra.output.counters`: the VTK frames written and the volume at the
//!   start.
//!
//! On resume the case must resolve as the restart's does, key for key, but
//! for [`RESUME_MAY_CHANGE`] and `restart.changes`: comparing the resolved
//! cases, not the files as given, sees a default changed between two builds
//! and takes an option left out as its default.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use super::StationSeries;
use crate::case::{Case, CaseError, CaseFile};
use crate::io::{DriverData, RestartError};

/// The keys any resume may change, each with the keys under it: when the run
/// stops, what it writes and how often, its time stepping, its restarts, and
/// what is made of its snapshots afterwards (the particles, the farm's
/// report).
/// The stations may not (their records continue).
pub(super) const RESUME_MAY_CHANGE: &[&str] = &[
    "run.duration_hours",
    "output.directory",
    "output.interval_minutes",
    "output.station_interval_minutes",
    "output.spinup_hours",
    "output.snapshot",
    "output.vtk",
    "output.netcdf",
    "output.region",
    "numerics",
    "three_d.scheme",
    "three_d.cfl",
    "three_d.dt_max_s",
    "three_d.levels_lts",
    "three_d.barotropic_scheme",
    "three_d.barotropic_cfl",
    "three_d.barotropic_levels",
    "particles",
    "farm.report",
    "farm.moorings",
    "restart",
];

/// What a run did whose resolved case lacks a key that this build writes
/// always, where that is not the key's default now: `(key, value)`. Taken as
/// the default, a default changed between the two builds would go unseen.
const BEFORE_THE_KEY: &[(&str, &str)] = &[("three_d.shore_scheme", "state")];

/// The keys of a 3D run's σ-levels, which no restart may change: its columns
/// are read level by level. (A resumed run's are held by its domain's
/// fingerprint; a patch has another domain than the whole run.) `theta_s` and
/// `theta_b` of `[three_d]` itself are in the cases of runs made before
/// 2026-12-25, on levels refined at the surface alone.
const SIGMA_LEVELS: &[&str] = &[
    "three_d.levels",
    "three_d.theta_s",
    "three_d.theta_b",
    "three_d.stretching",
];

/// A restart a run resumes from: its file, its time and the driver's data
/// (the state goes to the run).
pub(super) struct Resumed {
    pub path: PathBuf,
    pub time: f64,
    pub driver: DriverData,
}

impl Resumed {
    /// What the log says of it.
    pub fn note(&self) -> String {
        format!(
            "resumed from {} at {:.2} h, written by {}",
            self.path.display(),
            self.time / 3600.0,
            self.driver.metadata("build").unwrap_or("an unknown build")
        )
    }
}

impl CaseFile {
    /// The restart this run resumes from (`restart.from`), if any.
    pub(crate) fn resume_path(&self) -> Option<PathBuf> {
        let from = self.case.restart.as_ref()?.from.as_ref()?;
        Some(self.resolve(from))
    }

    /// Refuse a restart to start this case's patch from unless the whole
    /// run wrote it: its case this one without `[mesh.patch]` (beyond
    /// [`RESUME_MAY_CHANGE`] and `restart.changes`), at the mesh's order
    /// (`n_nodes` nodes per element) and on the case's σ-levels, whatever
    /// `restart.changes` names.
    pub(super) fn check_seed(
        &self,
        path: &Path,
        driver: &DriverData,
        n_nodes: usize,
        domain: &crate::case::Domain,
    ) -> Result<(), CaseError> {
        if n_nodes != domain.ops.n_nodes {
            return Err(CaseError::Invalid(format!(
                "cannot start the patch from {}: {n_nodes} nodes per element, the case {}",
                path.display(),
                domain.ops.n_nodes
            )));
        }
        self.check_against(path, driver, &["mesh.patch"])?;
        let theirs = RunCase::parse(driver.text("case").unwrap_or_default())?;
        let differ = theirs.differences(
            &flatten_resolved(&self.case),
            |key| SIGMA_LEVELS.iter().any(|p| covers(p, key)),
            "the whole run",
        );
        if !differ.is_empty() {
            return Err(CaseError::Invalid(format!(
                "cannot start the patch from {}: its σ-levels are not the case's ({}), and \
                 columns are not moved to other levels. Start the patch at time 0 instead",
                path.display(),
                differ.join("; ")
            )));
        }
        Ok(())
    }

    /// Refuse a restart written by a run whose resolved case differs from
    /// this one's beyond [`RESUME_MAY_CHANGE`] and `restart.changes`.
    pub(super) fn check_resumed(&self, path: &Path, driver: &DriverData) -> Result<(), CaseError> {
        self.check_against(path, driver, &[])
    }

    /// [`Self::check_resumed`] with the keys `also` free as well.
    fn check_against(
        &self,
        path: &Path,
        driver: &DriverData,
        also: &[&str],
    ) -> Result<(), CaseError> {
        let refuse = |why: String| {
            Err(CaseError::Invalid(format!(
                "cannot resume from {}: {why}",
                path.display()
            )))
        };
        let Some(text) = driver.text("case") else {
            return refuse("it was not written by a case run (it holds no case)".into());
        };
        let theirs = RunCase::parse(text)?;
        let changes = self
            .case
            .restart
            .as_ref()
            .map_or(&[][..], |r| r.changes.as_slice());
        let free = |key: &str| {
            RESUME_MAY_CHANGE
                .iter()
                .copied()
                .chain(also.iter().copied())
                .chain(changes.iter().map(String::as_str))
                .any(|p| covers(p, key))
                || super::score::is_scored_against(key)
        };
        let differ = theirs.differences(
            &flatten_resolved(&self.case),
            |key| !free(key),
            "the restart's run",
        );
        if differ.is_empty() {
            return Ok(());
        }
        refuse(format!(
            "its run's case differs: {}. Give them as it did, or name the keys this run \
             changes on purpose in restart.changes{}",
            differ.join("; "),
            theirs.unread.map_or(String::new(), |why| format!(
                " (its case does not read in this build, {why}, and is compared as written)"
            ))
        ))
    }
}

/// What the log says of a patch started from the whole run's restart.
pub(super) fn seed_note(path: &Path, time: f64, driver: &DriverData) -> String {
    format!(
        "patch started from the whole run's restart {} at {:.2} h (its elements' state; \
         outputs of its own from there), written by {}",
        path.display(),
        time / 3600.0,
        driver.metadata("build").unwrap_or("an unknown build")
    )
}

/// Whether `prefix` is `key` or a table above it (`boundary` covers
/// `boundary.0.tag`).
pub(super) fn covers(prefix: &str, key: &str) -> bool {
    key == prefix || key.strip_prefix(prefix).is_some_and(|r| r.starts_with('.'))
}

/// `case` resolved, as `key.path → value` ([`flatten`]).
pub(super) fn flatten_resolved(case: &Case) -> BTreeMap<String, toml::Value> {
    let value = toml::Value::try_from(case.resolved()).expect("a case serializes to TOML");
    flatten(&value)
}

/// The keys where the flattened cases `ours` and `theirs` differ, of those
/// `considered`, each as `key = ours's value (label: theirs's)`.
pub(super) fn differences(
    ours: &BTreeMap<String, toml::Value>,
    theirs: &BTreeMap<String, toml::Value>,
    considered: impl Fn(&str) -> bool,
    label: &str,
) -> Vec<String> {
    let shown = |v: Option<&toml::Value>| v.map_or("(none)".to_string(), |v| v.to_string());
    ours.keys()
        .chain(theirs.keys())
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .filter(|key| considered(key) && ours.get(*key) != theirs.get(*key))
        .map(|key| {
            format!(
                "{key} = {} ({label}: {})",
                shown(ours.get(key)),
                shown(theirs.get(key))
            )
        })
        .collect()
}

/// A case's TOML as `key.path → value`, tables and arrays of tables by their
/// keys and indices (`boundary.0.tag`), other arrays whole.
pub(super) fn flatten(value: &toml::Value) -> BTreeMap<String, toml::Value> {
    fn walk(prefix: &str, value: &toml::Value, out: &mut BTreeMap<String, toml::Value>) {
        let join = |key: &str| match prefix {
            "" => key.to_string(),
            _ => format!("{prefix}.{key}"),
        };
        match value {
            toml::Value::Table(table) => {
                for (key, v) in table {
                    walk(&join(key), v, out);
                }
            }
            toml::Value::Array(items)
                if !items.is_empty() && items.iter().all(|v| v.is_table()) =>
            {
                for (i, v) in items.iter().enumerate() {
                    walk(&join(&i.to_string()), v, out);
                }
            }
            v => {
                out.insert(prefix.to_string(), v.clone());
            }
        }
    }
    let mut out = BTreeMap::new();
    walk("", value, &mut out);
    out
}

/// The case a finished run ran, from its output directory.
pub(super) struct RunCase {
    /// `key.path → value` ([`flatten`]), as this build resolves it, or as
    /// written if it no longer reads in this build
    pub keys: BTreeMap<String, toml::Value>,
    /// Why it does not read, if so: it is compared in the keys it has, for a
    /// key new in this build is a default it did not know
    pub unread: Option<String>,
    /// The build that ran it
    pub build: String,
}

impl RunCase {
    /// The case of the run in `dir` (its `case.resolved.toml`).
    pub fn read(dir: &Path) -> Result<Self, CaseError> {
        let path = dir.join("case.resolved.toml");
        let text = std::fs::read_to_string(&path).map_err(|e| {
            CaseError::Io(format!(
                "{}: {e} (a case run's output directory holds the case it ran)",
                path.display()
            ))
        })?;
        Self::parse(&text).map_err(|e| CaseError::Parse(format!("{}: {e}", path.display())))
    }

    /// The case `text` a run wrote: `case.resolved.toml`, or a restart's.
    /// It holds every key its build knew, but for those left out at their
    /// default ([`BEFORE_THE_KEY`]).
    fn parse(text: &str) -> Result<Self, CaseError> {
        let build = text.lines().next().and_then(|l| l.strip_prefix("# "));
        let build = build.unwrap_or("an unknown build").to_string();
        let (keys, unread) = match Case::parse(text, false, &[]) {
            Ok(case) => {
                let mut keys = flatten_resolved(&case);
                let written = flatten(&as_written(text)?);
                for &(key, value) in BEFORE_THE_KEY {
                    if !written.contains_key(key)
                        && let Some(now) = keys.get_mut(key)
                    {
                        *now = value.into();
                    }
                }
                (keys, None)
            }
            Err(e) => {
                let value = as_written(text)?;
                // What is wrong is the last line, after where: "unknown field
                // `x`", without the list of those it could be
                let why = e.lines().rfind(|l| !l.trim().is_empty());
                let why = why.unwrap_or_default().split(", expected").next();
                let why = why.unwrap_or_default().to_string();
                (flatten(&value), Some(why))
            }
        };
        Ok(Self {
            keys,
            unread,
            build,
        })
    }

    /// The text at `key`.
    pub fn text(&self, key: &str) -> Option<&str> {
        self.keys.get(key)?.as_str()
    }

    /// Where `ours` differs from this run's case, named `label`, in the keys
    /// `considered` ([`differences`]).
    pub fn differences(
        &self,
        ours: &BTreeMap<String, toml::Value>,
        considered: impl Fn(&str) -> bool,
        label: &str,
    ) -> Vec<String> {
        let known = |key: &str| self.unread.is_none() || self.keys.contains_key(key);
        let considered = |key: &str| considered(key) && known(key);
        differences(ours, &self.keys, considered, label)
    }
}

/// A run's case file as the TOML it is.
fn as_written(text: &str) -> Result<toml::Value, CaseError> {
    toml::from_str(text).map_err(|e| CaseError::Parse(e.to_string()))
}

/// The driver's data of a case run's restart (see the module docs).
pub(super) fn driver_data(
    file: &CaseFile,
    stations: &[StationSeries],
    vtk_frames: usize,
    volume_start: f64,
) -> DriverData {
    let mut driver = DriverData::default();
    let build = crate::provenance::describe();
    driver.set_metadata("build", build.as_str());
    driver.set_text(
        "case",
        format!("# {build}\n{}", file.case.resolved().to_toml()),
    );
    driver.set_extra("output.counters", vec![vtk_frames as f64, volume_start]);
    for (j, s) in stations.iter().enumerate() {
        driver.set_metadata(&format!("station.{j}"), s.name.as_str());
        for (field, values) in station_fields(s) {
            driver.set_extra(&format!("station.{j}.{field}"), values.clone());
        }
    }
    driver
}

/// The VTK frames written and the volume at the start, from a restart's
/// driver data.
pub(super) fn counters(driver: &DriverData) -> Result<(usize, f64), CaseError> {
    match driver.extra("output.counters") {
        Some(&[frames, volume]) => Ok((frames as usize, volume)),
        _ => Err(CaseError::Invalid(
            "the restart has no output.counters".into(),
        )),
    }
}

fn station_fields(s: &StationSeries) -> [(&'static str, &Vec<f64>); 8] {
    [
        ("time_s", &s.time_s),
        ("eta_m", &s.eta_m),
        ("u_m_s", &s.u_m_s),
        ("v_m_s", &s.v_m_s),
        ("depth_m", &s.depth_m),
        ("hs_m", &s.hs_m),
        ("tp_s", &s.tp_s),
        ("wave_from_deg", &s.wave_from_deg),
    ]
}

/// Continue `stations`' records from a restart's driver data, which must
/// have the same stations.
pub(super) fn restore_stations(
    stations: &mut [StationSeries],
    driver: &DriverData,
) -> Result<(), CaseError> {
    let invalid = |m: String| CaseError::Invalid(format!("the restart's stations: {m}"));
    for (j, s) in stations.iter_mut().enumerate() {
        let theirs = driver.metadata(&format!("station.{j}"));
        if theirs != Some(s.name.as_str()) {
            return Err(invalid(format!(
                "station {j} is {}, the restart's {}",
                s.name,
                theirs.unwrap_or("(none)")
            )));
        }
        let record = |field: &str| {
            driver
                .extra(&format!("station.{j}.{field}"))
                .map(<[f64]>::to_vec)
                .ok_or_else(|| invalid(format!("no station.{j}.{field}")))
        };
        s.time_s = record("time_s")?;
        s.eta_m = record("eta_m")?;
        s.u_m_s = record("u_m_s")?;
        s.v_m_s = record("v_m_s")?;
        s.depth_m = record("depth_m")?;
        s.hs_m = record("hs_m")?;
        s.tp_s = record("tp_s")?;
        s.wave_from_deg = record("wave_from_deg")?;
    }
    if driver
        .metadata(&format!("station.{}", stations.len()))
        .is_some()
    {
        return Err(invalid("it has more stations than this run".into()));
    }
    Ok(())
}

/// When and where a run writes its restarts (`[restart]`): at the first
/// output at or after every multiple of the interval, to
/// `<output>/<name>.restart`, or with `keep` to
/// `<output>/<name>_<hours>h.restart` per time.
pub(super) struct RestartSchedule {
    dir: PathBuf,
    name: String,
    keep: bool,
    interval: f64,
    next: f64,
    /// The restarts written: their times and files
    pub written: Vec<(f64, PathBuf)>,
}

impl RestartSchedule {
    /// The schedule of `file`'s run from `t_start` (s); `None` without
    /// `restart.interval_hours`.
    pub fn new(file: &CaseFile, t_start: f64) -> Option<Self> {
        let r = file.case.restart.as_ref()?;
        let interval = 3600.0 * r.interval_hours?;
        Some(Self {
            dir: file.output_dir(),
            name: file.case.run.name.clone(),
            keep: r.keep,
            interval,
            next: ((t_start / interval + 1e-9).floor() + 1.0) * interval,
            written: Vec::new(),
        })
    }

    /// Whether a restart is due at `t`.
    pub fn due(&self, t: f64) -> bool {
        t >= self.next - 1e-6
    }

    fn path(&self, t: f64) -> PathBuf {
        match self.keep {
            true => self
                .dir
                .join(format!("{}_{:06.2}h.restart", self.name, t / 3600.0)),
            false => self.dir.join(format!("{}.restart", self.name)),
        }
    }

    /// Write `write`'s restart for time `t` and move on to the next
    /// multiple.
    pub fn write(
        &mut self,
        t: f64,
        write: impl FnOnce(&Path) -> Result<(), RestartError>,
    ) -> Result<(), CaseError> {
        let path = self.path(t);
        write(&path).map_err(|e| CaseError::Io(format!("{}: {e}", path.display())))?;
        self.written.push((t, path));
        while self.next <= t + 1e-6 {
            self.next += self.interval;
        }
        Ok(())
    }

    /// What the log says of the restarts written.
    pub fn note(&self) -> String {
        match self.written.last() {
            None => format!("restarts every {} h: none written", self.interval / 3600.0),
            Some((t, path)) => format!(
                "restarts every {} h: {} written, the last at {:.2} h to {}",
                self.interval / 3600.0,
                self.written.len(),
                t / 3600.0,
                path.display()
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Regression (P8.12, `water_levels_m` in place of three keys that every
    /// run wrote): a restart whose case this build no longer reads was
    /// refused outright, and with it the hours of the run behind it. It is
    /// compared as written, so that the keys it had and this build has not
    /// are named, and `restart.changes` lets them go.
    #[test]
    fn a_restart_of_a_case_with_keys_since_removed_is_compared_as_written() {
        const CASE: &str = "[run]\nduration_hours = 1.0\n[mesh.rectangle]\n\
            x_m = [0.0, 1000.0]\ny_m = [0.0, 100.0]\nnx = 4\nny = 1\n\
            [bathymetry]\ndepth_m = 10.0\n";
        let ours = |changes: &str| CaseFile {
            case: Case::parse(&format!("{CASE}[restart]\n{changes}\n"), false, &[]).unwrap(),
            base_dir: PathBuf::new(),
        };
        let written = ours("").case.resolved().to_toml();
        let old = written.replace("depth_m = 10.0", "depth_m = 10.0\nwall_low_water_m = -2.0");
        assert_ne!(old, written);
        let resume = |file: &CaseFile, text: &str| {
            let mut driver = DriverData::default();
            driver.set_text("case", format!("# a build\n{text}"));
            file.check_resumed(Path::new("a.restart"), &driver)
                .map_err(|e| e.to_string())
        };
        resume(&ours(""), &written).unwrap();
        let err = resume(&ours(""), &old).unwrap_err();
        assert!(
            err.contains("bathymetry.wall_low_water_m = (none) (the restart's run: -2.0)"),
            "{err}"
        );
        assert!(
            err.contains("does not read in this build, unknown field `wall_low_water_m`,"),
            "{err}"
        );
        let on_purpose = ours("changes = [\"bathymetry.wall_low_water_m\"]");
        resume(&on_purpose, &old).unwrap();
        // What it had otherwise is still held against it
        let deeper = old.replace("depth_m = 10.0", "depth_m = 12.0");
        let err = resume(&on_purpose, &deeper).unwrap_err();
        assert!(err.contains("bathymetry.depth_m = 10.0"), "{err}");
    }

    /// The shore's scheme of a 3D run changed its default on 2026-12-27, and
    /// a run before that wrote no key for it: its restart is refused, naming
    /// the scheme it had, unless the case gives that one or says the change
    /// is meant.
    #[test]
    fn a_restart_from_before_the_shore_scheme_had_a_key_is_the_old_schemes() {
        let ours = |shore: &str, changes: &str| CaseFile {
            case: Case::parse(
                &format!(
                    "[run]\nduration_hours = 1.0\n[mesh.rectangle]\n\
                     x_m = [0.0, 1000.0]\ny_m = [0.0, 100.0]\nnx = 4\nny = 1\n\
                     [bathymetry]\ndepth_m = 10.0\n[three_d]\nlevels = 10\n{shore}\n\
                     profile = [[0.0, 10.0, 34.0]]\n[restart]\n{changes}\n"
                ),
                false,
                &[],
            )
            .unwrap(),
            base_dir: PathBuf::new(),
        };
        let resume = |file: &CaseFile, text: &str| {
            let mut driver = DriverData::default();
            driver.set_text("case", format!("# a build\n{text}"));
            file.check_resumed(Path::new("a.restart"), &driver)
                .map_err(|e| e.to_string())
        };
        let written = ours("", "").case.resolved().to_toml();
        resume(&ours("", ""), &written).unwrap();
        let old = written.replace("shore_scheme = \"shallow_lines\"\n", "");
        assert_ne!(old, written);
        let err = resume(&ours("", ""), &old).unwrap_err();
        assert!(
            err.contains("three_d.shore_scheme = \"shallow_lines\" (the restart's run: \"state\")"),
            "{err}"
        );
        resume(&ours("shore_scheme = \"state\"", ""), &old).unwrap();
        resume(&ours("", "changes = [\"three_d.shore_scheme\"]"), &old).unwrap();
        // A 2D run has no such key
        let mut flat = ours("", "");
        flat.case.three_d = None;
        let written = flat.case.resolved().to_toml();
        assert!(!written.contains("shore_scheme"));
        resume(&flat, &written).unwrap();
    }
}
