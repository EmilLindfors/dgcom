//! Case files: a whole run described in TOML (or JSON), so any coastal
//! domain runs without writing Rust (`dgcom run case.toml`, TODO P8).
//!
//! A case names the mesh, the bed, the physics, the open boundaries, the
//! time stepping and the output ([`Case`]; every key is documented in
//! [`schema`], and `cases/tidal_channel/case.toml` is a complete example).
//! The schema is strict: an unknown or misspelt key is an error, not
//! ignored, and each default is defined once, in the schema. The run writes
//! the case it ran, with every default filled in, to
//! `case.resolved.toml` in its output directory.
//!
//! Paths in a case file are relative to the file's directory.
//!
//! What a case can hold so far (P8.1, 2D):
//! - a rectangle, a Gmsh mesh, or a longitude/latitude box, placed on the
//!   Earth or not, with the land dropped;
//! - a uniform, linear or GeoTIFF bed, smoothed to a slope factor or for a
//!   3D model (element slopes, cliff shores, tidal ponds), the land at its
//!   walls lowered;
//! - Coriolis (f-plane or beta plane), Manning or quadratic-drag friction,
//!   viscosity, wetting and drying;
//! - still-water, harmonic-tide and tidal-atlas open boundaries, a level
//!   and current from a time series (a parent's cell or a current meter,
//!   `[boundary.series]`), nesting in a parent ocean model (NetCDF, with
//!   the `netcdf` feature), and nesting in another dgcom run on any mesh
//!   (`[boundary.run]`, started from its state if asked);
//! - a weather model's wind and pressure, with the inverse-barometer level
//!   at the open boundaries (NetCDF);
//! - snapshot (the whole state, and regions of it in files of their own
//!   at their own interval, `[[output.region]]`), VTK, NetCDF and station
//!   output, the stations scored against tide gauges and against the parent
//!   model there ([`StationGauge`]), and scored again from a finished run's
//!   records without the run (`dgcom score`, [`CaseFile::score`]);
//! - a 3D run (`[three_d]`): σ-layers under the depth mean, started from
//!   and nested in a parent's columns or a profile, with rivers (`[rivers]`);
//! - spectral waves coupled to the 2D run (`[waves]`), on its mesh or their
//!   own, from a JONSWAP sea or a parent wave model's spectra;
//! - a fish farm's net cages dragging on the flow (`[farm]`), over each
//!   cage's footprint or, at pen scale, on a band astride its net; and from
//!   finished runs with and without them the farm's current, the drag on it
//!   and its wake (`dgcom farm`, [`CaseFile::farm_report`]);
//! - restarts, and runs resumed from them bit for bit (`[restart]`), the
//!   resumed case checked against the restart's;
//! - a run on a cut-out of the mesh (`[mesh.patch]`, [`Patch`]): around an
//!   element or a point, or a longitude/latitude box, its cut walled or
//!   open, started from rest or from the whole run's restart;
//! - particles released in the farm's cages or other zones, tracked in the
//!   finished run's snapshots, and the zones' connectivity (`[particles]`,
//!   [`ParticlesSection`]; again without the run by `dgcom track`,
//!   [`CaseFile::track`]);
//! - the models of a case for a tool of one's own: the 3D one as the run
//!   steps it ([`CaseFile::with_model_3d`]) or at rest inside walls
//!   ([`CaseFile::rest_model_3d`]), and the wave one
//!   ([`CaseFile::wave_model`]). `examples/diagnose_3d.rs`,
//!   `examples/profile_2d.rs` and `examples/profile_waves.rs` are such tools.

pub mod cli;
mod domain;
mod particles;
mod patch;
mod run;
pub mod schema;
mod station_current;
mod station_gauge;
mod station_records;

use std::path::{Path, PathBuf};

use crate::io::{CoordinateProjection, LocalProjection};

pub use domain::{Domain, ParentWavePoints, StationProbe, WaveDomain};
pub use particles::{TrackReport, TrackedZone};
pub use patch::DomainPatch;
pub use run::{
    CaseDevice, CaseModel3D, CaseWaves, CurrentScore, DeviceCallback3D, DeviceRun, DeviceRun3D,
    DeviceRunReport, DeviceRunReport3D, FarmReport, FarmRun, MeshReport, Progress, RunReport,
    ScoreReport, ScoredCurrent, StateView3D, StationSeries,
};
pub use schema::*;
pub use station_current::{CurrentLevel, ParentCurrent, StationCurrent};
pub use station_gauge::StationGauge;
pub use station_records::StationRecords;

/// The mesh position of a validated case's point: `x` and `y` (m), or
/// longitude and latitude through the placed mesh's `projection`.
fn mesh_position(
    projection: Option<&LocalProjection>,
    x: Option<f64>,
    y: Option<f64>,
    lon: Option<f64>,
    lat: Option<f64>,
) -> [f64; 2] {
    match (x, y, lon, lat) {
        (Some(x), Some(y), _, _) => [x, y],
        (_, _, Some(lon), Some(lat)) => {
            let (x, y) = projection.expect("validated: placed").geo_to_xy(lat, lon);
            [x, y]
        }
        _ => unreachable!("validated"),
    }
}

/// What can go wrong with a case.
#[derive(Debug, thiserror::Error)]
pub enum CaseError {
    /// The case file could not be read or an output not written.
    #[error("{0}")]
    Io(String),
    /// The case file is not valid TOML or JSON, or not a case.
    #[error("{0}")]
    Parse(String),
    /// The case is well-formed but inconsistent (see [`Case::validate`]).
    #[error("{0}")]
    Invalid(String),
    /// The run failed.
    #[error("{0}")]
    Run(String),
}

/// A case read from a file, with the directory its paths are relative to.
#[derive(Clone, Debug)]
pub struct CaseFile {
    /// The case.
    pub case: Case,
    /// The directory of the case file.
    pub base_dir: PathBuf,
}

impl CaseFile {
    /// Read and validate `path` (`.json` as JSON, anything else as TOML),
    /// after applying `overrides`: `key.path=value` with a TOML value
    /// (`numerics.cfl=0.5`, `run.name="test"`; a bare word is a string).
    pub fn read(path: &Path, overrides: &[String]) -> Result<Self, CaseError> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| CaseError::Io(format!("{}: {e}", path.display())))?;
        let json = path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("json"));
        let case = Case::parse(&text, json, overrides)
            .map_err(|e| CaseError::Parse(format!("{}: {e}", path.display())))?;
        case.validate()?;
        let base_dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."))
            .to_path_buf();
        Ok(Self { case, base_dir })
    }

    /// The output directory: `output.directory`, else `output/<run.name>`
    /// (a patch's `output/<run.name>/patch_…`, [`Patch::label`]), relative to
    /// the case file.
    pub fn output_dir(&self) -> PathBuf {
        let dir = self.case.output.directory.clone().unwrap_or_else(|| {
            let whole = Path::new("output").join(&self.case.run.name);
            // A patch inside the whole run's folder, never over its files
            match &self.case.mesh.patch {
                Some(p) => whole.join(p.label()),
                None => whole,
            }
        });
        self.base_dir.join(dir)
    }

    /// A path from the case file, relative to its directory.
    pub fn resolve(&self, path: &Path) -> PathBuf {
        self.base_dir.join(path)
    }
}

impl Case {
    /// A case from TOML (or JSON) text with `overrides` applied (see
    /// [`CaseFile::read`]); not yet validated.
    pub fn parse(text: &str, json: bool, overrides: &[String]) -> Result<Self, String> {
        if overrides.is_empty() {
            // Straight from the text, so errors carry their line
            return if json {
                serde_json::from_str(text).map_err(|e| e.to_string())
            } else {
                toml::from_str(text).map_err(|e| e.to_string())
            };
        }
        let mut table = if json {
            let value: serde_json::Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
            match toml::Value::try_from(value).map_err(|e| e.to_string())? {
                toml::Value::Table(table) => table,
                _ => return Err("a case file is a table (an object in JSON)".into()),
            }
        } else {
            toml::from_str::<toml::Table>(text).map_err(|e| e.to_string())?
        };
        for o in overrides {
            apply_override(&mut table, o)?;
        }
        toml::Value::Table(table)
            .try_into()
            .map_err(|e: toml::de::Error| e.to_string())
    }

    /// This case as TOML, with every default written out.
    pub fn to_toml(&self) -> String {
        toml::to_string(self).expect("a case serializes to TOML")
    }
}

/// Set `key.path=value` in `table`, creating tables on the way. A number
/// after an array of tables picks its entry: `boundary.0.ramp_hours` is the
/// first `[[boundary]]`'s.
fn apply_override(table: &mut toml::Table, assignment: &str) -> Result<(), String> {
    let (path, value) = assignment
        .split_once('=')
        .ok_or_else(|| format!("override {assignment:?} is not key.path=value"))?;
    let (path, value) = (path.trim(), value.trim());
    // A TOML value, else the text as a string
    let value = toml::from_str::<toml::Table>(&format!("v = {value}"))
        .ok()
        .and_then(|mut t| t.remove("v"))
        .unwrap_or_else(|| toml::Value::String(value.to_string()));
    let keys: Vec<&str> = path.split('.').collect();
    let (last, parents) = keys.split_last().expect("split yields one key at least");
    let mut current = table;
    let mut parents = parents.iter().peekable();
    while let Some(key) = parents.next() {
        let entry = current
            .entry(key.to_string())
            .or_insert_with(|| toml::Value::Table(toml::Table::new()));
        let entry = match entry {
            toml::Value::Array(entries) => {
                let index = parents
                    .next()
                    .and_then(|i| i.parse::<usize>().ok())
                    .ok_or_else(|| {
                        format!("override {path:?}: {key} is a list; pick an entry, {key}.0")
                    })?;
                let n = entries.len();
                entries.get_mut(index).ok_or_else(|| {
                    format!(
                        "override {path:?}: {key} has {n} entries, not {}",
                        index + 1
                    )
                })?
            }
            entry => entry,
        };
        current = entry
            .as_table_mut()
            .ok_or_else(|| format!("override {path:?}: {key} is not a table"))?;
    }
    current.insert(last.to_string(), value);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::BedKeeps;

    const MINIMAL: &str = r#"
        [run]
        duration_hours = 1.0

        [mesh.rectangle]
        x_m = [0.0, 1000.0]
        y_m = [0.0, 100.0]
        nx = 4
        ny = 1

        [bathymetry]
        depth_m = 10.0
    "#;

    fn parse(text: &str) -> Result<Case, String> {
        Case::parse(text, false, &[])
    }

    #[test]
    fn a_minimal_case_takes_the_defaults() {
        let case = parse(MINIMAL).unwrap();
        case.validate().unwrap();
        assert_eq!(case.run.name, "case");
        assert_eq!(case.mesh.order, 2);
        assert_eq!(case.physics.gravity, 9.81);
        assert!(case.physics.wetting_drying);
        assert_eq!(case.numerics.cfl, None);
        assert_eq!(case.numerics.integrator, Integrator::SspRk43);
        assert!((case.numerics.cfl_at(2) - 0.9 * 1.51).abs() < 1e-12);
        assert!(case.mesh.drop_land);
        assert_eq!(case.output.interval_minutes, 60.0);
        assert_eq!(case.mesh.rectangle.as_ref().unwrap().west, SideTag::Wall);
    }

    #[test]
    fn an_unknown_key_is_an_error_with_its_line() {
        let text = MINIMAL.replace("nx = 4", "nx = 4\n        nz = 3");
        let err = parse(&text).unwrap_err();
        assert!(err.contains("nz"), "{err}");
        assert!(err.contains("line"), "{err}");
    }

    #[test]
    fn an_unknown_section_is_an_error() {
        let err = parse(&format!("{MINIMAL}\n[phyiscs]\ngravity = 9.8\n")).unwrap_err();
        assert!(err.contains("phyiscs"), "{err}");
    }

    #[test]
    fn the_mesh_needs_exactly_one_source() {
        let text = format!("{MINIMAL}\n[mesh]\ngmsh = \"a.msh\"\n");
        let mut case = parse(&text).unwrap();
        assert!(case.mesh.rectangle.is_some() && case.mesh.gmsh.is_some());
        case.mesh.gmsh = None;
        case.mesh.rectangle = None;
        assert!(matches!(case.validate(), Err(CaseError::Invalid(_))));
    }

    /// `[mesh.patch]`: one region, a radius with a point and none with a
    /// box, lon/lat only on a placed mesh, not in the waves' own mesh; its
    /// output goes inside the whole run's folder.
    #[test]
    fn a_patch_needs_one_region_and_lon_lat_a_placed_mesh() {
        let with = |patch: &str| format!("{MINIMAL}\n[mesh.patch]\n{patch}\n");
        let refused = |patch: &str, what: &str| {
            let err = match parse(&with(patch)) {
                Err(e) => e,
                Ok(case) => case.validate().unwrap_err().to_string(),
            };
            assert!(err.contains(what), "{patch}: {err}");
        };
        refused("radius_km = 1.0", "exactly one of");
        refused(
            "element = 1\ncenter = { lat = 63.7, lon = 8.5 }\nradius_km = 1.0",
            "exactly one of",
        );
        refused("element = 1", "radius_km must be positive");
        refused(
            "element = 1\nradius_km = -1.0",
            "radius_km must be positive",
        );
        refused("bbox = [8.0, 63.0, 9.0, 64.0]\nradius_km = 1.0", "not bbox");
        refused("bbox = [9.0, 63.0, 8.0, 64.0]", "west, south, east, north");
        refused(
            "center = { lat = 63.7, lon = 8.5 }\nradius_km = 1.0",
            "placed",
        );
        refused("element = 1\nradius_km = 1.0\nfaces = \"sea\"", "sea");
        let case = parse(&with("element = 1\nradius_km = 0.5")).unwrap();
        case.validate().unwrap();
        assert_eq!(case.mesh.patch.as_ref().unwrap().faces, SideTag::Open);
        let placed = with("center = { lat = 63.7, lon = 8.5 }\nradius_km = 1.0").replace(
            "[bathymetry]",
            "[mesh.origin]\nlat = 63.7\nlon = 8.5\n\n[bathymetry]",
        );
        let case = parse(&placed).unwrap();
        case.validate().unwrap();
        let file = CaseFile {
            case,
            base_dir: PathBuf::from("cases"),
        };
        assert_eq!(
            file.output_dir(),
            Path::new("cases/output/case/patch_63.7000N_8.5000E_1km")
        );
    }

    #[test]
    fn an_unknown_constituent_is_an_error() {
        let text = format!(
            "{MINIMAL}\n[[boundary]]\ntag = \"open\"\ntide = {{ constituents = [{{ name = \"X9\", amplitude_m = 1.0 }}] }}\n"
        );
        let err = parse(&text).unwrap().validate().unwrap_err();
        assert!(err.to_string().contains("X9"), "{err}");
    }

    #[test]
    fn a_boundary_needs_exactly_one_external_state() {
        let text = format!("{MINIMAL}\n[[boundary]]\ntag = \"open\"\n");
        assert!(parse(&text).unwrap().validate().is_err());
        let text = format!("{MINIMAL}\n[[boundary]]\ntag = \"open\"\nstill = {{}}\n");
        parse(&text).unwrap().validate().unwrap();
    }

    #[test]
    fn overrides_set_values_and_create_tables() {
        let overrides = [
            "numerics.cfl=0.5".to_string(),
            "run.name=sweep".to_string(),
            "physics.coriolis.latitude = 60".to_string(),
        ];
        let case = Case::parse(MINIMAL, false, &overrides).unwrap();
        assert_eq!(case.numerics.cfl, Some(0.5));
        assert_eq!(case.run.name, "sweep");
        assert_eq!(case.physics.coriolis, Some(Coriolis::Latitude(60.0)));
        let err = Case::parse(MINIMAL, false, &["numerics.cfll=0.5".into()]).unwrap_err();
        assert!(err.contains("cfll"), "{err}");

        // An entry of an array of tables, by its index
        let two = format!(
            "{}\n[[output.station]]\nname = \"a\"\nx_m = 1.0\ny_m = 1.0\n\
             [[output.station]]\nname = \"b\"\nx_m = 2.0\ny_m = 2.0\n",
            MINIMAL.replace("ny = 1", "ny = 1\n        west = \"open\"")
        );
        let case = Case::parse(&two, false, &["output.station.1.x_m=5.0".into()]).unwrap();
        assert_eq!(
            (case.output.stations[0].x_m, case.output.stations[1].x_m),
            (Some(1.0), Some(5.0))
        );
        for (bad, says) in [
            ("output.station.2.x_m=5.0", "has 2 entries"),
            ("output.station.x_m=5.0", "pick an entry"),
        ] {
            let err = Case::parse(&two, false, &[bad.into()]).unwrap_err();
            assert!(err.contains(says), "{bad}: {err}");
        }
    }

    #[test]
    fn the_resolved_case_reads_back_the_same() {
        let text = format!(
            "{MINIMAL}\n[physics]\nfriction = {{ manning = 0.025 }}\n\n[[boundary]]\ntag = \"tidal\"\n\
             tide = {{ constituents = [{{ name = \"M2\", amplitude_m = 1.0, phase_deg = 30.0 }}] }}\n\n\
             [[output.station]]\nname = \"a\"\nx_m = 500.0\ny_m = 50.0\n"
        );
        let case = parse(&text).unwrap();
        let text = case.to_toml();
        assert_eq!(parse(&text).unwrap(), case, "{text}");
        // The resolved case states the CFL number it computed
        let resolved = case.resolved();
        assert_eq!(resolved.numerics.cfl, Some(case.numerics.cfl_at(2)));
        assert_eq!(parse(&resolved.to_toml()).unwrap(), resolved);
    }

    /// What a run writes as `case.resolved.toml` runs again as written, for
    /// every case here: a 3D one was refused for the `[numerics]` it had been
    /// given (the CFL number of a 2D run, which a 3D run does not take).
    #[test]
    fn every_case_runs_again_as_resolved() {
        fn cases_in(dir: &Path, found: &mut Vec<PathBuf>) {
            for entry in std::fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    cases_in(&path, found);
                } else if path.extension().is_some_and(|e| e == "toml") {
                    found.push(path);
                }
            }
        }
        let mut files = Vec::new();
        cases_in(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("cases"),
            &mut files,
        );
        let mut in_3d = 0;
        for file in &files {
            let name = file.display();
            let text = std::fs::read_to_string(file).unwrap();
            let case = parse(&text).unwrap_or_else(|e| panic!("{name}: {e}"));
            // (Without the `netcdf` feature a case that needs it is refused,
            // and so is its resolved form)
            let verdict = |case: &Case| case.validate().map_err(|e| e.to_string());
            assert!(
                verdict(&case).is_ok() || !cfg!(feature = "netcdf"),
                "{name}"
            );
            let resolved = case.resolved();
            let text = resolved.to_toml();
            let again = parse(&text).unwrap_or_else(|e| panic!("{name}, resolved: {e}"));
            assert_eq!(verdict(&again), verdict(&case), "{name}, resolved");
            assert_eq!(again, resolved, "{name}");
            assert_eq!(again.resolved(), resolved, "{name}");
            assert_eq!(
                text.contains("[numerics]"),
                case.three_d.is_none(),
                "{name}"
            );
            if case.three_d.is_some() {
                in_3d += 1;
                // As an older build wrote it (a restart holds the text)
                let older = format!("{text}\n[numerics]\nintegrator = \"ssp_rk43\"\ncfl = 1.359\n");
                assert_eq!(parse(&older).unwrap().resolved(), resolved, "{name}");
            }
        }
        assert!(files.len() > 10 && in_3d > 3, "{} cases", files.len());
    }

    #[test]
    fn json_reads_the_same_schema() {
        let case = parse(MINIMAL).unwrap();
        let json = serde_json::to_string(&case).unwrap();
        assert_eq!(Case::parse(&json, true, &[]).unwrap(), case);
        let with = Case::parse(&json, true, &["numerics.cfl=0.25".into()]).unwrap();
        assert_eq!(with.numerics.cfl, Some(0.25));
    }

    /// What needs the mesh placed on the Earth is refused without it, and
    /// accepted with `mesh.origin`.
    #[test]
    fn rasters_beta_planes_and_lon_lat_stations_need_a_placed_mesh() {
        let raster = MINIMAL.replace(
            "depth_m = 10.0",
            "raster = { file = \"bed.tif\", kind = \"topobathy\", \
             sea_datum = \"mean_sea_level\" }",
        );
        let beta = format!(
            "{MINIMAL}
[physics]
coriolis = \"beta_plane\"
"
        );
        let station = format!(
            "{MINIMAL}
[[output.station]]
name = \"a\"
lon = 8.5
lat = 63.7
"
        );
        for text in [&raster, &beta, &station] {
            let err = parse(text).unwrap().validate().unwrap_err().to_string();
            assert!(err.contains("placed"), "{err}");
            let placed = text.replace(
                "[bathymetry]",
                "[mesh.origin]
lat = 63.7
lon = 8.5

[bathymetry]",
            );
            parse(&placed).unwrap().validate().unwrap();
        }
    }

    /// `Case::coriolis_source` is where the 2D and 3D runs get their
    /// Coriolis term: none without the key, the f-plane of a value or a
    /// latitude, and the β-plane about the placement's latitude, in both
    /// hemispheres (f₀ < 0 and β > 0 at Chiloé).
    #[test]
    fn the_coriolis_term_follows_the_placement_in_both_hemispheres() {
        use crate::case::schema::GeoPoint;
        use crate::source::coriolis_parameter;
        assert!(parse(MINIMAL).unwrap().coriolis_source().is_none());
        let with = |origin: (f64, f64), coriolis: &str| {
            let text = MINIMAL.replace(
                "[bathymetry]",
                &format!(
                    "[mesh.origin]
lat = {}
lon = {}

[physics]
coriolis = {coriolis}

[bathymetry]",
                    origin.0, origin.1
                ),
            );
            let case = parse(&text).unwrap();
            case.validate().unwrap();
            case.coriolis_source().unwrap()
        };
        let f = with((63.7, 8.5), "{ f_plane = 1.2e-4 }");
        assert_eq!((f.f0, f.beta), (1.2e-4, 0.0));
        let f = with((63.7, 8.5), "{ latitude = -42.5 }");
        assert_eq!((f.f0, f.beta), (coriolis_parameter(-42.5), 0.0));
        let north = with((63.7, 8.5), "\"beta_plane\"");
        assert_eq!(north.f0, coriolis_parameter(63.7));
        assert!(north.f0 > 0.0 && north.beta > 0.0 && north.y0 == 0.0);
        let south = with((-42.75, -73.8), "\"beta_plane\"");
        assert_eq!(south.f0, coriolis_parameter(-42.75));
        assert!(south.f0 < 0.0 && south.beta > 0.0);

        let point = |lat, lon| GeoPoint { lat, lon }.hemispheres();
        assert_eq!(point(-42.75, -73.8), "42.7500°S 73.8000°W");
        assert_eq!(point(63.7, 8.5), "63.7000°N 8.5000°E");
    }

    #[test]
    fn a_geographic_mesh_is_placed_about_its_centre() {
        let text = MINIMAL.replace(
            "[mesh.rectangle]
        x_m = [0.0, 1000.0]
        y_m = [0.0, 100.0]",
            "[mesh.geographic]
        bbox = [8.0, 63.6, 9.2, 64.0]",
        );
        let case = parse(&text).unwrap();
        case.validate().unwrap();
        let c = case.projection_center().unwrap();
        assert!((c.lat - 63.8).abs() < 1e-12 && (c.lon - 8.6).abs() < 1e-12);
        let both = text.replace(
            "[bathymetry]",
            "[mesh.origin]
lat = 63.7
lon = 8.5

[bathymetry]",
        );
        assert!(parse(&both).unwrap().validate().is_err());
        let backwards = text.replace("[8.0, 63.6, 9.2, 64.0]", "[9.2, 63.6, 8.0, 64.0]");
        assert!(parse(&backwards).unwrap().validate().is_err());
    }

    #[test]
    fn an_atlas_needs_a_placed_mesh_and_a_start() {
        let boundary = "
[[boundary]]
tag = \"open\"
atlas = { file = \"a.txt\" }
";
        let open = MINIMAL.replace(
            "ny = 1",
            "ny = 1
        west = \"open\"",
        );
        let placed = open.replace(
            "[bathymetry]",
            "[mesh.origin]
lat = 63.7
lon = 8.5

[bathymetry]",
        );
        let started = |t: &str| {
            t.replace(
                "duration_hours = 1.0",
                "duration_hours = 1.0
        start = \"2025-06-15T00:00:00Z\"",
            )
        };
        for (text, needs) in [
            (format!("{}{boundary}", started(&open)), "placed"),
            (format!("{placed}{boundary}"), "run.start"),
        ] {
            let err = parse(&text).unwrap().validate().unwrap_err().to_string();
            assert!(err.contains(needs), "{err}");
        }
        parse(&format!("{}{boundary}", started(&placed)))
            .unwrap()
            .validate()
            .unwrap();
        let both = format!(
            "{}{boundary}still = {{}}
",
            started(&placed)
        );
        assert!(parse(&both).unwrap().validate().is_err());
    }

    #[test]
    fn nesting_needs_a_placed_mesh_a_start_and_an_atlas_to_correct() {
        let open = MINIMAL.replace(
            "ny = 1",
            "ny = 1
        west = \"open\"",
        );
        let placed = open.replace(
            "[bathymetry]",
            "[mesh.origin]
lat = 63.7
lon = 8.5

[bathymetry]",
        );
        let started = |t: &str| {
            t.replace(
                "duration_hours = 1.0",
                "duration_hours = 1.0
        start = \"2025-06-15T00:00:00Z\"",
            )
        };
        let nested = |extra: &str| {
            format!(
                "
[[boundary]]
tag = \"open\"
[boundary.nesting]
file = \"parent.nc\"
{extra}
"
            )
        };
        for (text, needs) in [
            (format!("{}{}", started(&open), nested("")), "placed"),
            (format!("{placed}{}", nested("")), "run.start"),
            (
                format!("{}{}", started(&placed), nested("correction = \"theory\"")),
                "atlas",
            ),
            (
                format!(
                    "{}{}",
                    started(&placed),
                    nested("[boundary.nesting.gauge]\nrecord = \"g.txt\"\nsource = \"s.txt\"")
                ),
                "atlas",
            ),
            (
                format!("{}{}", started(&placed), nested("transport_scaling = 0.5")),
                "transport_scaling",
            ),
            (
                format!("{}{}", started(&placed), nested("band_minutes = 0")),
                "band_minutes",
            ),
            (
                format!("{}{}", started(&placed), nested("band_km = -1")),
                "band_km",
            ),
            (
                format!(
                    "{}{}",
                    started(&placed),
                    nested(
                        "atlas = \"a.txt\"\ncorrection = \"theory\"\n[boundary.nesting.gauge]\nrecord = \"g.txt\"\nsource = \"s.txt\""
                    )
                ),
                "not both",
            ),
        ] {
            let err = parse(&text).unwrap().validate().unwrap_err().to_string();
            assert!(err.contains(needs), "{needs}: {err}");
        }
        let case = parse(&format!(
            "{}{}",
            started(&placed),
            nested("atlas = \"a.txt\"\ncorrection = \"theory\"")
        ))
        .unwrap();
        case.validate().unwrap();
        let n = case.boundaries[0].nesting.as_ref().unwrap();
        assert_eq!(
            (n.band_km, n.band_minutes, n.blend_bed, n.ramp_hours),
            (3.0, 30.0, true, 1.0)
        );
        assert_eq!((n.transport_scaling, n.max_closed), (3.0, 0.05));
        // One external state per boundary
        let both = format!("{}{}", started(&placed), nested(""))
            .replace("[boundary.nesting]", "still = {}\n[boundary.nesting]");
        let err = parse(&both).unwrap().validate().unwrap_err().to_string();
        assert!(err.contains("exactly one"), "{err}");
    }

    #[test]
    fn the_3d_bed_takes_its_defaults_and_checks_its_values() {
        let with = |extra: &str| {
            let levels = "depth_m = 10.0\nwater_levels_m = [-1.5, 2.0]";
            let case = MINIMAL.replace("depth_m = 10.0", levels);
            format!("{case}\n[bathymetry.slopes_3d]\n{extra}\n")
        };
        let case = parse(&with("")).unwrap();
        case.validate().unwrap();
        let b = &case.bathymetry;
        assert!(!b.lower_wall_land);
        assert_eq!(b.water_levels_m, Some([-1.5, 2.0]));
        let BedFor3D::On(s) = &b.slopes_3d else {
            panic!("{:?}", b.slopes_3d)
        };
        assert_eq!(*s, Slopes3D::default());
        assert_eq!(
            (s.r_max, s.free_depth_m, s.thin_depth_m),
            (0.15, 19.0, None)
        );
        assert_eq!(
            s.thin_depth(None),
            0.1,
            "Hydrostatic3D's default without [three_d]"
        );
        assert_eq!(
            s.bound(),
            crate::mesh::ElementSlopeBound::for_pycnocline(19.0)
        );
        assert!(s.raise_cliffs && s.fill_ponds && !s.layers_only);
        assert_eq!(s.cliff_depth_m, 20.0);
        for (extra, needs) in [
            ("r_max = 1.0", "r_max"),
            ("r_max = 0.0", "r_max"),
            ("free_depth_m = -1.0", "free_depth_m"),
            ("thin_depth_m = 0.0", "thin_depth_m"),
            ("cliff_depth_m = 0.05", "cliff_depth_m"),
        ] {
            let err = parse(&with(extra))
                .unwrap()
                .validate()
                .unwrap_err()
                .to_string();
            assert!(err.contains(needs), "{needs}: {err}");
        }
        // The depth-mean flow's own bed: two thin depths under the lowest
        // water
        let two = parse(&with("layers_only = true")).unwrap();
        two.validate().unwrap();
        let BedFor3D::On(s) = &two.bathymetry.slopes_3d else {
            panic!("{:?}", two.bathymetry.slopes_3d)
        };
        assert!(s.layers_only);
        // ... of the columns the run resolves, or of the table's own where
        // those are the deeper (regression 2026-12-25: a table's shallower
        // thin depth put the flow's shoals on the 2D kernel's subcells)
        let flow_depth = |table: &str, thin: f64, low: f64| {
            let case = parse(&format!(
                "{}\n[three_d]\nlevels = 4\nthin_depth_m = {thin}\n",
                with(&format!("layers_only = true\n{table}"))
            ))
            .unwrap();
            let s = case.bathymetry.slopes_3d_for(true).unwrap();
            s.flow_depth(case.three_d.as_ref(), low)
        };
        for (table, thin, low, depth) in [
            ("", 1.0, -1.43, 3.43),
            ("thin_depth_m = 0.1", 1.0, -1.43, 3.43),
            ("thin_depth_m = 2.0", 1.0, -1.43, 5.43),
            ("", 1.0, 0.5, 2.0),
        ] {
            let got = flow_depth(table, thin, low);
            assert!((got - depth).abs() < 1e-12, "{table}, {low} m: {got} m");
        }
        assert!((s.flow_depth(None, -1.43) - 1.63).abs() < 1e-12);
        // A switched-off step is not checked
        parse(&with("raise_cliffs = false\ncliff_depth_m = 0.05"))
            .unwrap()
            .validate()
            .unwrap();
    }

    /// Regression (#219, P8.12): a bed treated between the lowest and the
    /// highest water took one coast's tide where the case had none. The
    /// levels are the case's, given or its tide's, or an error that names
    /// the key and what needs it.
    #[test]
    fn a_bed_treated_between_water_levels_needs_them_or_a_tide() {
        let with = |bathymetry: &str, boundary: &str| {
            let bed = format!("depth_m = 10.0\n{bathymetry}");
            let case = MINIMAL.replace("depth_m = 10.0", &bed);
            let open = "ny = 1\nwest = \"open\"";
            let case = case.replace("ny = 1", open);
            parse(&format!(
                "{case}\n[[boundary]]\ntag = \"open\"\n{boundary}\n"
            ))
            .unwrap()
            .validate()
            .map_err(|e| e.to_string())
        };
        let still = "still = {}";
        let tide = |a: f64| {
            format!("tide = {{ constituents = [{{ name = \"M2\", amplitude_m = {a:?} }}] }}")
        };
        for (treatment, named) in [
            ("lower_wall_land = true", "bathymetry.lower_wall_land makes"),
            (
                "slopes_3d = true",
                "bathymetry.slopes_3d.raise_cliffs and bathymetry.slopes_3d.fill_ponds make ",
            ),
            (
                "slopes_3d = { raise_cliffs = false }",
                "needed: bathymetry.slopes_3d.fill_ponds makes",
            ),
            (
                "slopes_3d = { raise_cliffs = false, fill_ponds = false, layers_only = true }",
                "needed: bathymetry.slopes_3d.layers_only makes",
            ),
        ] {
            for boundary in [still, &tide(0.0)] {
                let err = with(treatment, boundary).unwrap_err();
                assert!(err.contains("water_levels_m = [lowest, highest]"), "{err}");
                assert!(err.contains(named), "{named}: {err}");
            }
            with(treatment, &tide(1.0)).unwrap();
            with(&format!("{treatment}\nwater_levels_m = [-1, 1]"), still).unwrap();
        }
        // Nothing uses them
        with("", still).unwrap();
        let slopes_only = "slopes_3d = { raise_cliffs = false, fill_ponds = false }";
        with(slopes_only, still).unwrap();
        for levels in ["[2.0, 2.0]", "[2.0, -1.0]", "[-inf, 1.0]", "[-1.0, nan]"] {
            let err = with(&format!("water_levels_m = {levels}"), still).unwrap_err();
            assert!(err.contains("bathymetry.water_levels_m must be"), "{err}");
        }
    }

    /// `[bathymetry] keeps`: the volume unless the case says otherwise, and
    /// written back only then
    #[test]
    fn a_bed_keeps_its_volume_unless_the_case_asks_for_its_conveyance() {
        let with = |line: &str| MINIMAL.replace("depth_m = 10.0", &format!("depth_m = 10.0{line}"));
        let bed = |line: &str| parse(&with(line)).unwrap().bathymetry;
        assert_eq!(bed("").keeps, BedKeeps::Volume);
        assert_eq!(bed("\nkeeps = \"volume\"").keeps, BedKeeps::Volume);
        let conveyance = bed("\nkeeps = \"conveyance\"");
        assert_eq!(conveyance.keeps, BedKeeps::Conveyance);
        assert!(!toml::to_string(&bed("")).unwrap().contains("keeps"));
        let written = toml::to_string(&conveyance).unwrap();
        assert!(written.contains("keeps = \"conveyance\""), "{written}");
        assert!(parse(&with("\nkeeps = \"transport\"")).is_err());
    }

    /// `slopes_3d` left out, `false`, `true` or a table, and what a run
    /// takes from each (a raster bed's 3D default is in `tests/case_test.rs`)
    #[test]
    fn the_3d_bed_is_switched_by_slopes_3d() {
        let with =
            |line: &str| MINIMAL.replace("depth_m = 10.0", &format!("depth_m = 10.0\n{line}"));
        let bed = |text: &str| parse(text).unwrap().bathymetry;
        let left_out = bed(MINIMAL);
        assert_eq!(left_out.slopes_3d, BedFor3D::Default);
        // An analytic bed is the case's own, in 3D too
        assert_eq!(left_out.slopes_3d_for(true), None);
        assert_eq!(left_out.slopes_3d_for(false), None);
        let off = bed(&with("slopes_3d = false"));
        assert_eq!(off.slopes_3d, BedFor3D::Off);
        assert_eq!(off.slopes_3d_for(true), None);
        let on = bed(&with("slopes_3d = true"));
        assert_eq!(on.slopes_3d, BedFor3D::On(Slopes3D::default()));
        assert_eq!(on.slopes_3d_for(false), Some(Slopes3D::default()));
        let table = bed(&with("slopes_3d = { r_max = 0.2 }"));
        assert_eq!(
            table.slopes_3d_for(true).map(|s| s.r_max),
            Some(0.2),
            "an inline table"
        );
        // A misspelt key is named, not lost in an untagged enum's error
        let err = parse(&with("slopes_3d = { rmax = 0.2 }"))
            .unwrap_err()
            .to_string();
        assert!(err.contains("rmax"), "{err}");
        let err = parse(&with("slopes_3d = 1")).unwrap_err().to_string();
        assert!(err.contains("`false`, `true` or a"), "{err}");
        // The resolved case writes what was set and leaves the default out
        let two_beds = bed(&with("slopes_3d = { layers_only = true }"));
        for (b, says) in [(&table, false), (&two_beds, true)] {
            assert_eq!(toml::to_string(b).unwrap().contains("layers_only"), says);
        }
        for b in [left_out, off, table, two_beds] {
            let text = toml::to_string(&b).unwrap();
            let back: BathymetrySection = toml::from_str(&text).unwrap();
            assert_eq!(back, b, "{text}");
        }
    }

    #[test]
    fn stations_sample_in_open_water_by_default() {
        let with = |extra: &str| {
            format!("{MINIMAL}\n[[output.station]]\nname = \"s\"\nx_m = 500.0\ny_m = 50.0\n{extra}")
        };
        let case = parse(&with("")).unwrap();
        case.validate().unwrap();
        let s = &case.output.stations[0];
        assert_eq!((s.open_water_depth_m, s.max_offset_m), (3.0, 3000.0));
        for extra in ["open_water_depth_m = -1.0", "max_offset_m = inf"] {
            let err = parse(&with(extra)).unwrap().validate().unwrap_err();
            assert!(err.to_string().contains(&extra[..10]), "{err}");
        }
    }

    #[test]
    fn the_atmosphere_needs_a_placed_mesh_and_a_start() {
        let open = MINIMAL.replace("ny = 1", "ny = 1\n        west = \"open\"");
        let placed = open.replace(
            "[bathymetry]",
            "[mesh.origin]\nlat = 63.7\nlon = 8.5\n\n[bathymetry]",
        );
        let started = placed.replace(
            "duration_hours = 1.0",
            "duration_hours = 1.0\n        start = \"2025-06-15T00:00:00Z\"",
        );
        let weather = |extra: &str| format!("\n[atmosphere]\nfiles = [\"met.nc\"]\n{extra}\n");
        let boundary =
            |extra: &str| format!("\n[[boundary]]\ntag = \"open\"\nstill = {{}}\n{extra}\n");
        let check = |text: String| parse(&text).unwrap().validate().map_err(|e| e.to_string());
        for (text, says) in [
            (format!("{open}{}{}", boundary(""), weather("")), "placed"),
            (
                format!("{placed}{}{}", boundary(""), weather("")),
                "run.start",
            ),
            (
                format!("{started}{}{}", boundary(""), weather("ramp_hours = -1.0")),
                "ramp_hours",
            ),
            (
                format!(
                    "{started}{}{}",
                    boundary(""),
                    weather("wind = false\npressure = false")
                ),
                "neither",
            ),
            (
                format!("{started}{}", boundary("inverse_barometer = 0.5")),
                "[atmosphere]",
            ),
            (
                format!(
                    "{started}{}{}",
                    boundary("inverse_barometer = 0.5"),
                    weather("pressure = false")
                ),
                "pressure",
            ),
            (
                format!(
                    "{started}{}{}",
                    boundary("inverse_barometer = 3.0"),
                    weather("")
                ),
                "0–2",
            ),
        ] {
            let err = check(text).unwrap_err();
            assert!(err.contains(says), "{says}: {err}");
        }
        let text = format!("{started}{}{}", boundary(""), weather(""));
        let case = parse(&text).unwrap();
        let a = case.atmosphere.as_ref().unwrap();
        assert_eq!((a.ramp_hours, a.wind, a.pressure), (1.0, true, true));
        // The full response at a still or tidal boundary, none at a nested one
        assert_eq!(case.boundaries[0].inverse_barometer_fraction(), 1.0);
        let mut nested = case.boundaries[0].clone();
        nested.still = None;
        nested.nesting = parse(
            "[run]\nduration_hours = 1.0\n[mesh.rectangle]\nx_m = [0.0, 1.0]\ny_m = [0.0, 1.0]\n\
             nx = 1\nny = 1\n[bathymetry]\ndepth_m = 1.0\n[[boundary]]\ntag = \"open\"\n\
             [boundary.nesting]\nfile = \"p.nc\"\n",
        )
        .unwrap()
        .boundaries[0]
            .nesting
            .clone();
        assert_eq!(nested.inverse_barometer_fraction(), 0.0);
        if cfg!(feature = "netcdf") {
            case.validate().unwrap();
        } else {
            let err = case.validate().unwrap_err().to_string();
            assert!(err.contains("netcdf"), "{err}");
        }
    }

    #[test]
    fn gauge_scores_start_when_the_forcing_is_fully_on() {
        let open = MINIMAL.replace("ny = 1", "ny = 1\n        west = \"open\"");
        let tide = |ramp: f64| {
            format!(
                "{open}\n[[boundary]]\ntag = \"open\"\n[boundary.tide]\nramp_hours = {ramp}\n\
                 constituents = [{{ name = \"M2\", amplitude_m = 1.0 }}]\n\
                 [[output.station]]\nname = \"s\"\nx_m = 500.0\ny_m = 50.0\n\
                 gauge = \"g.txt\"\n"
            )
        };
        // A gauge's record is in UTC, and so is a current's
        for text in [tide(2.0), tide(2.0).replace("gauge =", "current =")] {
            let err = parse(&text).unwrap().validate().unwrap_err();
            assert!(err.to_string().contains("run.start"), "{err}");
        }
        let started = |text: String| {
            text.replace(
                "duration_hours = 1.0",
                "duration_hours = 1.0\n        start = \"2025-06-15T00:00:00Z\"",
            )
        };
        let case = parse(&started(tide(2.0))).unwrap();
        case.validate().unwrap();
        assert_eq!(case.spinup_hours(), 2.0, "the tide's ramp");
        let set = parse(&started(tide(2.0)).replace(
            "[[output.station]]",
            "[output]\nspinup_hours = 5.0\n[[output.station]]",
        ))
        .unwrap();
        assert_eq!(set.spinup_hours(), 5.0);
        let bad = parse(&started(tide(2.0)).replace(
            "[[output.station]]",
            "[output]\nspinup_hours = -1.0\n[[output.station]]",
        ))
        .unwrap();
        assert!(
            bad.validate()
                .unwrap_err()
                .to_string()
                .contains("spinup_hours")
        );
        // Still water has no ramp
        assert_eq!(parse(MINIMAL).unwrap().spinup_hours(), 0.0);
    }

    #[test]
    fn a_3d_run_takes_the_examples_defaults_and_refuses_what_it_replaces() {
        let profile = "profile = [[0.0, 12.0, 32.0], [-20.0, 8.0, 34.0]]";
        let three_d = |extra: &str| format!("{MINIMAL}\n[three_d]\nlevels = 10\n{extra}\n");
        let case = parse(&three_d(profile)).unwrap();
        case.validate().unwrap();
        let d = case.three_d.as_ref().unwrap();
        let grid = d.stretching;
        assert_eq!(
            (grid.theta_s, grid.theta_b, grid.hc_over_h, d.thin_depth_m),
            (5.0, 3.0, 0.08, 1.0)
        );
        assert_eq!((d.cfl(), d.dt_max_s, d.barotropic_cfl), (4.0, 60.0, 2.0));
        assert_eq!((d.barotropic_levels, d.levels_lts), (2, 0));
        assert_eq!(
            (d.mixing, d.bottom_roughness_m),
            (Mixing3D::KEpsilon, 0.003)
        );
        assert_eq!(
            parse(&three_d(&format!("{profile}\nscheme = \"ssp_rk3\"")))
                .unwrap()
                .three_d
                .unwrap()
                .cfl(),
            2.0
        );
        // The profile: linear between its points, held beyond
        assert_eq!(d.profile_at(5.0), Some((12.0, 32.0)));
        assert_eq!(d.profile_at(-10.0), Some((10.0, 33.0)));
        assert_eq!(d.profile_at(-50.0), Some((8.0, 34.0)));
        // A 3D step reads its forcing a third of its longest step past the end
        assert_eq!(case.forcing_end_s(), 3600.0 + 20.0);
        // The bed's thin depth is the 3D model's
        let with_slopes = parse(
            &three_d(profile).replace("depth_m = 10.0", "depth_m = 10.0\n[bathymetry.slopes_3d]"),
        )
        .unwrap();
        let slopes = with_slopes.bathymetry.slopes_3d_for(true).unwrap();
        assert_eq!(slopes.thin_depth(with_slopes.three_d.as_ref()), 1.0);
        // The switches of a bed that is not smoothed (TODO P1.3): off by
        // default, and not written back when off
        assert!(!d.equal_heights);
        let written = toml::to_string(&case).unwrap();
        assert!(!written.contains("equal_heights"));
        let at_heights = parse(&three_d(&format!("{profile}\nequal_heights = true"))).unwrap();
        at_heights.validate().unwrap();
        assert!(at_heights.three_d.as_ref().unwrap().equal_heights);
        // The shore's scheme is written back always: a restart's case that
        // has none was run with the scheme before it had a name
        assert_eq!(d.shore_scheme, Shore3D::ShallowLines);
        assert!(written.contains("shore_scheme = \"shallow_lines\""));
        for (name, scheme) in [
            ("shallow_lines", Shore3D::ShallowLines),
            ("first_order", Shore3D::FirstOrder),
            ("state", Shore3D::State),
        ] {
            let case = parse(&three_d(&format!("{profile}\nshore_scheme = \"{name}\""))).unwrap();
            case.validate().unwrap();
            assert_eq!(case.three_d.as_ref().unwrap().shore_scheme, scheme);
        }
        // The levels are refined at the bed too
        let lowest = |case: &Case| {
            let grid = case.three_d.as_ref().unwrap().sigma_grid();
            1.0 + grid.sigma_w()[1]
        };
        let stretched = |keys: &str| {
            parse(&three_d(&format!(
                "{profile}\n[three_d.stretching]\n{keys}"
            )))
            .unwrap()
        };
        assert!(lowest(&case) < 0.15);
        assert_eq!(stretched(""), case);
        assert!(lowest(&stretched("theta_b = 0.0")) > 0.35);
        let resolved = case.resolved().to_toml();
        assert!(resolved.contains("hc_over_h = 0.08"), "{resolved}");
        assert_eq!(parse(&resolved).unwrap(), case.resolved());

        for (text, says) in [
            (
                three_d(profile).replace("levels = 10", "levels = 1"),
                "levels",
            ),
            (three_d(""), "profile"),
            (
                three_d("profile = [[-20.0, 8.0, 34.0], [0.0, 12.0, 32.0]]"),
                "top down",
            ),
            (
                three_d(&format!("{profile}\n[three_d.stretching]\ntheta_b = 4.0")),
                "stretching.theta_b must be between 0 and 3",
            ),
            (three_d(&format!("{profile}\njerlov = \"IX\"")), "jerlov"),
            (
                three_d(profile).replace(
                    "[bathymetry]",
                    "[physics]\nfriction = { manning = 0.025 }\n[bathymetry]",
                ),
                "friction",
            ),
            (
                format!("{}\n[numerics]\ncfl = 0.5\n", three_d(profile)),
                "[numerics]",
            ),
            (
                format!("{}\n[output]\nvtk = true\n", three_d(profile)),
                "2D only",
            ),
            (
                three_d(&format!("{profile}\nequal_heights = true")).replace(
                    "[bathymetry]",
                    "[physics]\nwetting_drying = false\n[bathymetry]",
                ),
                "equal_heights needs",
            ),
        ] {
            let err = parse(&text).unwrap().validate().unwrap_err().to_string();
            assert!(err.contains(says), "{says}: {err}");
        }
    }

    #[test]
    fn rivers_take_the_examples_defaults_and_need_a_placed_3d_run() {
        let profile = "profile = [[0.0, 12.0, 32.0], [-20.0, 8.0, 34.0]]";
        let unplaced = MINIMAL.replace(
            "duration_hours = 1.0",
            "duration_hours = 1.0\n        start = \"2025-06-15T00:00:00Z\"",
        );
        let placed = unplaced.replace(
            "[mesh.rectangle]",
            "[mesh]\n        origin = { lat = 63.9, lon = 8.6 }\n        [mesh.rectangle]",
        );
        let with = |base: &str, rivers: &str| {
            format!(
                "{base}\n[three_d]\nlevels = 10\n{profile}\n[rivers]\nfile = \"rivers.nc\"\n\
                 {rivers}\n"
            )
        };
        let case = parse(&with(&placed, "")).unwrap();
        let r = case.rivers.as_ref().unwrap();
        assert_eq!((r.snap_km, r.profile.as_str()), (2.0, "tapered:3"));
        if cfg!(feature = "netcdf") {
            case.validate().unwrap();
        }
        for (text, says) in [
            (with(&placed, "snap_km = -1.0"), "snap_km"),
            (with(&placed, "profile = \"bottom:3\""), "profile"),
            (with(&placed, "profile = \"fraction:2\""), "profile"),
            (with(&unplaced, ""), "placed mesh"),
            (
                with(&placed.replace("start = ", "# start = "), ""),
                "run.start",
            ),
            (
                with(&placed, "").replace(&format!("[three_d]\nlevels = 10\n{profile}\n"), ""),
                "[three_d]",
            ),
        ] {
            let err = parse(&text).unwrap().validate().unwrap_err().to_string();
            assert!(err.contains(says), "{says}: {err}");
        }
    }

    #[test]
    fn waves_take_the_examples_defaults_and_their_checks() {
        let open = MINIMAL.replace("ny = 1", "ny = 1\n        west = \"open\"");
        let with = |extra: &str| {
            format!(
                "{open}\n[[boundary]]\ntag = \"open\"\nstill = {{}}\n[output]\ninterval_minutes = \
                 10.0\n[waves]\nexchange_minutes = 10.0\n{extra}\n"
            )
        };
        let sea = "[waves.sea]\nhs_m = 1.0\ntp_s = 6.0\nfrom_deg = 270.0";
        let case = parse(&with(sea)).unwrap();
        case.validate().unwrap();
        let w = case.waves.as_ref().unwrap();
        assert_eq!((w.frequencies, w.directions), (25, 36));
        assert!(w.implicit && w.absorbing_land && w.depth_limit);
        assert_eq!(w.force, WaveForce::Dissipation);
        // WAM's integration by default, SWAN's on request
        assert_eq!(
            w.integration(),
            (WaveIntegration::Implicit, Some(WaveLimiter::Rate), 4, 1.0)
        );
        let swan = parse(&with(&format!("sources = \"swan\"\n{sea}"))).unwrap();
        assert_eq!(
            swan.waves.unwrap().integration(),
            (WaveIntegration::Frozen, None, 1, 0.5)
        );
        for (text, says) in [
            (with(""), "exactly one"),
            (
                with(&format!("{sea}\n[waves.spectra]\nfile = \"s.nc\"")),
                "exactly one",
            ),
            (
                with(sea).replace("exchange_minutes = 10.0", "exchange_minutes = 15.0"),
                "whole multiple",
            ),
            (with(&format!("frequencies = 2\n{sea}")), "frequencies"),
            (
                with(&format!(
                    "{sea}\n[waves.mesh]\norigin = {{ lat = 63.0, lon = 8.0 }}\ngmsh = \"w.msh\""
                )),
                "origin",
            ),
            (
                with(&format!("{sea}\n[waves.mesh]\norder = 1")),
                "waves.mesh",
            ),
            (
                with(&format!("{sea}\n[waves.spectra]\nfile = \"s.nc\"")).replace(sea, ""),
                "placed",
            ),
            (
                format!(
                    "{}\n[three_d]\nlevels = 4\nprofile = [[0.0, 10.0, 34.0]]\n",
                    with(sea)
                ),
                "three_d",
            ),
        ] {
            let err = parse(&text).unwrap().validate().unwrap_err().to_string();
            assert!(err.contains(says), "{says}: {err}");
        }
    }

    #[test]
    fn a_farm_takes_a_ring_frames_defaults_and_needs_a_placed_mesh() {
        let farm = |extra: &str| format!("\n[farm]\nsite = \"site.txt\"\n{extra}\n");
        let placed = MINIMAL.replace(
            "[bathymetry]",
            "[mesh.origin]\nlat = 63.7\nlon = 8.5\n\n[bathymetry]",
        );
        let case = parse(&format!("{placed}{}", farm(""))).unwrap();
        case.validate().unwrap();
        let f = case.farm.as_ref().unwrap();
        let ring = crate::io::CageGrid::RING_160M;
        assert_eq!(
            (
                f.cage_spacing_m,
                f.cage_radius_m,
                f.net_depth_m,
                f.solidity,
                f.drag_share
            ),
            (
                ring.spacing,
                ring.radius,
                ring.net.depth,
                ring.net.solidity,
                1.0
            )
        );
        assert_eq!(f.grid(), ring);
        let stiff = parse(&format!("{placed}{}", farm("sinker_kg_per_m = inf"))).unwrap();
        stiff.validate().unwrap();
        for (text, says) in [
            (format!("{MINIMAL}{}", farm("")), "placed"),
            (
                format!("{placed}{}", farm("sinker_kg_per_m = 0.0")),
                "sinker_kg_per_m",
            ),
            (
                format!("{placed}{}", farm("cone_depth_m = -1.0")),
                "cone_depth_m",
            ),
            (format!("{placed}{}", farm("solidity = 1.0")), "solidity"),
            (
                format!("{placed}{}", farm("drag_share = -0.1")),
                "drag_share",
            ),
            (
                format!("{placed}{}", farm("net_depth_m = 0.0")),
                "net_depth_m",
            ),
            (
                format!("{placed}{}", farm("net_band_m = 0.0")),
                "net_band_m",
            ),
            (
                format!("{placed}{}", farm("net_band_m = 51.0")),
                "net_band_m",
            ),
        ] {
            let err = parse(&text).unwrap().validate().unwrap_err().to_string();
            assert!(err.contains(says), "{says}: {err}");
        }
    }

    /// `[farm.moorings]`: its table alone takes the defaults, and what no farm
    /// hangs in is refused by name.
    #[test]
    fn a_farms_moorings_take_typical_ropes() {
        let with = |moorings: &str| {
            let placed = MINIMAL.replace(
                "[bathymetry]",
                "[mesh.origin]\nlat = 63.7\nlon = 8.5\n\n[bathymetry]",
            );
            format!("{placed}\n[farm]\nsite = \"site.txt\"\n[farm.moorings]\n{moorings}\n")
        };
        let build = |text: &str| {
            let case = parse(&with(text)).unwrap();
            case.validate().unwrap();
            case.farm.unwrap().moorings.unwrap().build()
        };
        let typical = build("");
        assert_eq!((typical.pretension, typical.bridles), (20e3, 2));
        let own = build(
            "pretension_kn = 30.0\nchain_m = 0.0\n\
             anchor_rope = { breaking_kn = 800.0, stiffness_kn = 6e3, kg_per_m = -0.1 }",
        );
        assert_eq!((own.pretension, own.chain_length), (30e3, 0.0));
        assert_eq!(
            (own.anchor_rope.breaking, own.anchor_rope.stiffness),
            (800e3, 6e6)
        );
        assert!((own.anchor_rope.weight + 0.981).abs() < 1e-12);
        assert_eq!(own.frame_rope.stiffness, typical.frame_rope.stiffness);
        for (text, says) in [
            ("pretension_kn = 0.0", "farm.moorings.pretension_kn"),
            ("frame_depth_m = -1.0", "frame_depth_m"),
            ("chain_m = -1.0", "chain_m"),
            ("bridles = 0", "bridles"),
            (
                "design_currents = [{ toward_deg = 0.0, speed_m_s = 60.0 }]",
                "60 m/s toward 0° is no current",
            ),
            (
                "bridle = { breaking_kn = 300.0, stiffness_kn = 0.0 }",
                "bridle.stiffness_kn",
            ),
            (
                "chain = { breaking_kn = 7e2, stiffness_kn = 7e4, kg_per_m = inf }",
                "chain.kg_per_m",
            ),
        ] {
            let err = parse(&with(text))
                .unwrap()
                .validate()
                .unwrap_err()
                .to_string();
            assert!(err.contains(says), "{says}: {err}");
        }
    }

    /// `[farm] net_band_m`: pen scale puts each net's drag on a band astride
    /// it, `NetCage::circular_wall`.
    #[test]
    fn a_net_band_puts_the_drag_on_the_net() {
        let text = MINIMAL.replace(
            "[bathymetry]",
            "[mesh.origin]\nlat = 63.7\nlon = 8.5\n\n[bathymetry]",
        ) + "\n[farm]\nsite = \"site.txt\"\nnet_band_m = 3.0\n";
        let case = parse(&text).unwrap();
        case.validate().unwrap();
        let grid = case.farm.as_ref().unwrap().grid();
        assert_eq!(grid.net_band, Some(3.0));
        assert_eq!(parse(MINIMAL).unwrap().farm, None);
    }

    /// `[boundary.series]`: one of the external states, its ramp not
    /// negative.
    #[test]
    fn a_series_is_one_external_state() {
        let with = |b: &str| format!("{MINIMAL}\n[[boundary]]\ntag = \"open\"\n{b}\n");
        let case = parse(&with("[boundary.series]\nfile = \"current.txt\"")).unwrap();
        let series = case.boundaries[0].series.as_ref().unwrap();
        assert_eq!(series.ramp_hours, 1.0);
        assert_eq!(case.spinup_hours(), 1.0);
        for (text, says) in [
            (
                with("still = {}\n[boundary.series]\nfile = \"current.txt\""),
                "exactly one",
            ),
            (
                with("[boundary.series]\nfile = \"current.txt\"\nramp_hours = -1.0"),
                "ramp_hours",
            ),
        ] {
            let err = match parse(&text) {
                Err(e) => e,
                Ok(case) => case.validate().unwrap_err().to_string(),
            };
            assert!(err.contains(says), "{says}: {err}");
        }
    }

    /// `[boundary.run]`: nested in a dgcom run. One of the external states;
    /// its defaults; a start from the run needs no ramp; every entry names
    /// the same run. A patch in its whole run is the same nesting on every
    /// open face.
    #[test]
    fn a_run_is_one_external_state() {
        let with = |b: &str| format!("{MINIMAL}\n[[boundary]]\ntag = \"open\"\n{b}\n");
        let case = parse(&with("[boundary.run]\nfile = \"parent.dgsnap\"")).unwrap();
        case.validate().unwrap();
        let run = case.boundaries[0].run.as_ref().unwrap();
        assert_eq!((run.band_km, run.band_minutes), (1.0, 30.0));
        assert_eq!((run.transport_scaling, run.max_gap_km), (1.0, 1.0));
        assert_eq!((run.start, run.ramp()), (RunStart::Rest, 1.0));
        assert_eq!(case.spinup_hours(), 1.0);
        assert_eq!(case.boundaries[0].inverse_barometer_fraction(), 0.0);
        let nest = case.run_nesting().unwrap();
        assert_eq!(nest.tags, Some(vec![SideTag::Open]));
        assert!(!nest.from_run);

        let from_run = "[boundary.run]\nfile = \"parent.dgsnap\"\nstart = \"run\"";
        let case = parse(&with(from_run)).unwrap();
        let nest = case.run_nesting().unwrap();
        assert!(nest.from_run);
        assert_eq!(nest.ramp_hours, 0.0);
        assert_eq!(case.spinup_hours(), 0.0);

        // A patch in its whole run: every open face, on the run's own mesh
        let patch = format!(
            "{MINIMAL}\n[mesh.patch]\nelement = 1\nradius_km = 0.3\nwhole_run = \"whole.dgsnap\"\n"
        );
        let nest = parse(&patch).unwrap().run_nesting().unwrap();
        assert_eq!((nest.tags, nest.band_km), (None, 1.0));
        assert_eq!(parse(MINIMAL).unwrap().run_nesting(), None);

        let other = "\n[[boundary]]\ntag = \"tidal\"\n[boundary.run]\nfile = \"other.dgsnap\"";
        for (text, says) in [
            (
                with("still = {}\n[boundary.run]\nfile = \"parent.dgsnap\""),
                "exactly one",
            ),
            (
                with("[boundary.run]\nfile = \"parent.dgsnap\"\ntransport_scaling = 0.5"),
                "transport_scaling",
            ),
            (
                with("[boundary.run]\nfile = \"parent.dgsnap\"\nramp_hours = -1.0"),
                "ramp_hours",
            ),
            (
                with(&format!("[boundary.run]\nfile = \"parent.dgsnap\"{other}")),
                "must be the same",
            ),
            // The weather's level is checked on a nested boundary as on any
            (
                with("inverse_barometer = 0.5\n[boundary.run]\nfile = \"parent.dgsnap\""),
                "inverse_barometer needs [atmosphere]",
            ),
            // A 3D case's band has one parent
            (
                with("[boundary.run]\nfile = \"parent.dgsnap\"")
                    + "[[boundary]]\ntag = \"tidal\"\nstill = {}\n[three_d]\nlevels = 4\n\
                       profile = [[0.0, 10.0, 34.0]]\n",
                "nests every [[boundary]]",
            ),
        ] {
            let err = match parse(&text) {
                Err(e) => e,
                Ok(case) => case.validate().unwrap_err().to_string(),
            };
            assert!(err.contains(says), "{says}: {err}");
        }
    }

    /// `[[output.region]]`: a named box with an interval that divides the
    /// fields', on a placed mesh; the run lands on the finest interval.
    #[test]
    fn a_region_has_a_name_a_box_and_an_interval_that_divides_the_fields() {
        let placed = MINIMAL.replace(
            "[mesh.rectangle]",
            "[mesh]\norigin = { lat = 63.0, lon = 8.0 }\n[mesh.rectangle]",
        );
        let with = |name: &str, interval: f64| {
            format!(
                "{placed}\n[output]\ninterval_minutes = 60.0\nstation_interval_minutes = 10.0\n\
                 [[output.region]]\nname = {name:?}\nbbox = [7.9, 62.9, 8.1, 63.1]\n\
                 interval_minutes = {interval:?}\n"
            )
        };
        let case = parse(&with("pen", 2.0)).unwrap();
        case.validate().unwrap();
        assert_eq!(case.output.frame_interval(), 2.0);
        assert_eq!(case.output.landing_interval(), 2.0);
        assert_eq!(parse(MINIMAL).unwrap().output.landing_interval(), 60.0);
        for (text, says) in [
            (with("a pen", 2.0), "letters, digits"),
            (with("pen", 7.0), "whole multiple"),
            (with("pen", 120.0), "whole multiple"),
            (with("pen", 4.0), "of one another"),
            // Two regions whose intervals do not divide one another: the
            // steps would land on the finer one's frames only
            (
                with("pen", 2.0)
                    + "[[output.region]]\nname = \"farm\"\nbbox = [7.9, 62.9, 8.1, 63.1]\n\
                       interval_minutes = 3.0\n",
                "finest region",
            ),
            (
                with("pen", 2.0).replace("[7.9, 62.9, 8.1, 63.1]", "[8.1, 62.9, 7.9, 63.1]"),
                "west, south, east, north",
            ),
            (
                with("pen", 2.0).replace("[mesh]\norigin = { lat = 63.0, lon = 8.0 }\n", ""),
                "placed mesh",
            ),
        ] {
            let err = parse(&text).unwrap().validate().unwrap_err().to_string();
            assert!(err.contains(says), "{says}: {err}");
        }
    }

    #[test]
    fn local_time_stepping_has_at_most_sixteen_levels() {
        let ok = format!(
            "{MINIMAL}
[numerics]
local_time_stepping_levels = 16
"
        );
        parse(&ok).unwrap().validate().unwrap();
        let err = parse(&ok.replace("= 16", "= 17"))
            .unwrap()
            .validate()
            .unwrap_err();
        assert!(err.to_string().contains("16"), "{err}");
    }

    #[test]
    fn a_ramp_is_linear_between_its_ends_and_constant_beyond() {
        let ramp = Ramp {
            from_m: [0.0, 0.0],
            to_m: [100.0, 0.0],
            depth_m: [20.0, 0.0],
        };
        assert_eq!(ramp.depth(-50.0, 7.0), 20.0);
        assert_eq!(ramp.depth(25.0, 3.0), 15.0);
        assert_eq!(ramp.depth(500.0, 0.0), 0.0);
    }
}
