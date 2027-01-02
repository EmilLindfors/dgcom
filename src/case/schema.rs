//! The case-file schema: plain `serde` structs, strict about unknown keys.
//!
//! Every section and key is documented on its field below, and
//! `cases/tidal_channel/case.toml` is a complete example. Lengths are in
//! metres, times in the unit their key names (`duration_hours`,
//! `interval_minutes`), and each default is stated once, here, in the
//! `default_*` functions.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use super::CaseError;
use crate::io::LocalProjection;
use crate::mesh::{BedKeeps, BoundaryTag};
use crate::solver::{LINEAR_CFL_SAFETY, linear_cfl_swe_2d};
use crate::source::{CoriolisSource2D, coriolis_parameter};
use crate::tides::{canonical_name, constituent_period};
use crate::time::ModelClock;
use crate::time::{IntegratorInfo, Multirate, StandardIntegrator};
use crate::vertical::{ROMSVstretching4, SigmaGrid};

/// A complete case: what to run, on which domain, forced how, written where.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    /// Name, length and start of the run.
    pub run: RunSection,
    /// The horizontal mesh and the polynomial order.
    pub mesh: MeshSection,
    /// The bed.
    pub bathymetry: BathymetrySection,
    /// Gravity, rotation, friction, viscosity, wetting and drying.
    #[serde(default)]
    pub physics: PhysicsSection,
    /// The state at time 0.
    #[serde(default)]
    pub initial: InitialSection,
    /// The open boundaries, one `[[boundary]]` per boundary tag; faces with
    /// no entry are walls, and an open tag without one is an error.
    #[serde(default, rename = "boundary", skip_serializing_if = "Vec::is_empty")]
    pub boundaries: Vec<BoundarySection>,
    /// A weather model's wind and pressure (default: none).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub atmosphere: Option<AtmosphereSection>,
    /// A 3D run: σ-levels, mode splitting, vertical mixing (default: 2D).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub three_d: Option<ThreeDSection>,
    /// Spectral waves coupled to the 2D run (default: none).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub waves: Option<WavesSection>,
    /// A fish farm's net cages, dragging on the flow (default: none).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub farm: Option<FarmSection>,
    /// Rivers flowing into a 3D run (default: none).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rivers: Option<RiversSection>,
    /// Particles released in the finished run's current, and which zones they
    /// reach (default: none).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub particles: Option<ParticlesSection>,
    /// Time stepping of a 2D run (a 3D run's is `[three_d]`'s).
    #[serde(default, skip_serializing_if = "NumericsSection::is_default")]
    pub numerics: NumericsSection,
    /// Where the run computes (default: the CPU).
    #[serde(default)]
    pub compute: ComputeSection,
    /// What is written, and where.
    #[serde(default)]
    pub output: OutputSection,
    /// Restart files, and resuming from one (default: neither).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub restart: Option<RestartSection>,
}

/// `[run]`
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunSection {
    /// Name of the run, used for output file names (default `"case"`).
    #[serde(default = "default_name")]
    pub name: String,
    /// UTC instant of model time 0, e.g. `"2025-06-15T00:00:00Z"`. With it,
    /// tidal phases are Greenwich phase lags and the nodal corrections
    /// apply; without it, phases are relative to time 0.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start: Option<String>,
    /// Length of the run (hours).
    pub duration_hours: f64,
}

/// `[mesh]`: exactly one of `rectangle`, `gmsh` and `geographic`.
///
/// A mesh is in metres. It is placed on the Earth by a local projection
/// (a transverse Mercator about a point, [`crate::io::LocalProjection`]):
/// about `geographic`'s centre, or about `origin` for a rectangle or a Gmsh
/// mesh. A placed mesh can take a bed raster, stations by longitude and
/// latitude, and the beta plane.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeshSection {
    /// Polynomial order of the elements (default 2).
    #[serde(default = "default_order")]
    pub order: usize,
    /// A rectangle of `nx` × `ny` equal quadrilaterals.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rectangle: Option<Rectangle>,
    /// A quadrilateral Gmsh mesh (MSH 4.1 or 2.2), in metres. Boundary
    /// lines take their tag from their physical group's name (`open`,
    /// `tidal`, `river`; walls otherwise): see `docs/gmsh-meshes.md`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gmsh: Option<PathBuf>,
    /// A longitude/latitude box meshed as a rectangle in the projection
    /// about its centre, with open sides.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geographic: Option<Geographic>,
    /// Where the point x = y = 0 of a rectangle or Gmsh mesh lies on the
    /// Earth (default: not placed).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<GeoPoint>,
    /// Drop the elements with no node below mean sea level; their faces to
    /// the kept elements become walls (default true). Land that floods at
    /// high water needs `false`.
    #[serde(default = "default_true")]
    pub drop_land: bool,
    /// Run on a cut-out of the mesh only (default: the whole mesh).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub patch: Option<Patch>,
}

/// `[mesh.patch]`: the run on a cut-out of its mesh, for experiments that
/// need minutes where the whole domain needs hours (a local growth, a
/// blow-up, a scheme's switch at a farm site).
///
/// The whole mesh and bed are built first, as the whole run builds them
/// (the raster, the smoothing, the 3D bed, the land dropped), and the patch
/// is cut from them: its elements, their numbering's order and their bed
/// are the whole run's, bit for bit. Then the case is built on the patch as
/// on any mesh: the faces to the dropped elements take `faces`' tag (an
/// open boundary nests in the case's parent there, and blends its bed
/// across its band, unless `blend_bed = false`), a `[[boundary]]` whose
/// faces were all cut away is left out, and the stations and rivers are
/// placed on the whole mesh and kept if they fall in the patch.
///
/// `--resume` with a restart of the whole run starts the patch from its
/// state: the patch's elements' state, at the restart's time, with outputs
/// of its own. Without `output.directory` a patch writes to a folder of its
/// own inside the whole run's (`output/<name>/patch_…`), so it never
/// overwrites the whole run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Patch {
    /// Around this element of the whole mesh: its index as the runs report
    /// it and `dgcom mesh` writes it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub element: Option<usize>,
    /// Around this point (a placed mesh): the element holding it, or the
    /// nearest one by its centre.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub center: Option<GeoPoint>,
    /// With `element` or `center`: the elements whose centre is within this
    /// distance (km) of the element's centre or of the point, connected to
    /// its element through each other, so another arm of water the circle
    /// crosses is left out.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radius_km: Option<f64>,
    /// Or the elements whose centre is in this box, `[west, south, east,
    /// north]` (degrees; a placed mesh).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bbox: Option<[f64; 4]>,
    /// What the faces to the dropped elements become (default `"open"`, the
    /// case's open boundary; `"wall"` for a closed basin).
    #[serde(default = "default_patch_faces")]
    pub faces: SideTag,
    /// Nest the patch in the whole run's own output instead of the case's
    /// boundaries: the whole run's snapshot file (`<name>.dgsnap`, with its
    /// frames over the patch's run), whose state every open face of the
    /// patch takes (at a cut face the dropped neighbour's, the trace the
    /// whole run's flux saw) and the band inside them relaxes to
    /// ([`crate::boundary::RunParent`]). The patch then replays the whole
    /// run, from its start or from its restart: the snapshots' interval
    /// bounds what it resolves at the cut (a few minutes for a tide).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub whole_run: Option<PathBuf>,
    /// With `whole_run`: the band's width inside the open faces (km,
    /// default 1; 0 for the faces' own nodes only).
    #[serde(default = "default_patch_band_km")]
    pub band_km: f64,
    /// With `whole_run`: the band's relaxation time at the faces (minutes,
    /// default 30).
    #[serde(default = "default_band_minutes")]
    pub band_minutes: f64,
}

impl Patch {
    /// The patch's own output folder's name, from its region.
    pub fn label(&self) -> String {
        let region = match (self.element, self.center, self.bbox, self.radius_km) {
            (Some(k), _, _, Some(r)) => format!("patch_e{k}_{r}km"),
            (_, Some(c), _, Some(r)) => {
                let h = |v: f64, pos: char, neg: char| {
                    format!("{:.4}{}", v.abs(), if v < 0.0 { neg } else { pos })
                };
                format!("patch_{}_{}_{r}km", h(c.lat, 'N', 'S'), h(c.lon, 'E', 'W'))
            }
            (_, _, Some([w, s, e, n]), _) => format!("patch_{w}_{s}_{e}_{n}"),
            _ => "patch".into(),
        };
        match self.whole_run {
            Some(_) => format!("{region}_in_run"),
            None => region,
        }
    }

    fn validate(&self, placed: bool) -> Result<(), CaseError> {
        let invalid = |msg: String| Err(CaseError::Invalid(msg));
        match (self.element, self.center, self.bbox) {
            (Some(_), None, None) | (None, Some(_), None) => match self.radius_km {
                Some(r) if positive(r) => {}
                r => {
                    return invalid(format!(
                        "mesh.patch.radius_km must be positive with element or center, not {r:?}"
                    ));
                }
            },
            (None, None, Some([w, s, e, n])) => {
                if self.radius_km.is_some() {
                    return invalid(
                        "mesh.patch.radius_km goes with element or center, not bbox".into(),
                    );
                }
                if !(w < e && s < n && (-90.0..=90.0).contains(&s) && (-90.0..=90.0).contains(&n)) {
                    return invalid(format!(
                        "mesh.patch.bbox must be [west, south, east, north], not {:?}",
                        [w, s, e, n]
                    ));
                }
            }
            _ => {
                return invalid(
                    "[mesh.patch] needs exactly one of `element`, `center` and `bbox`".into(),
                );
            }
        }
        if let Some(c) = self.center
            && !((-90.0..=90.0).contains(&c.lat) && c.lon.is_finite())
        {
            return invalid(format!("mesh.patch.center {c:?} is not on the Earth"));
        }
        if self.whole_run.is_some() && self.faces == SideTag::Wall {
            return invalid(
                "mesh.patch.whole_run nests the patch's open faces: faces = \"wall\" has none"
                    .into(),
            );
        }
        if !(self.band_km >= 0.0 && self.band_km.is_finite()) || !positive(self.band_minutes) {
            return invalid(format!(
                "mesh.patch.band_km must be ≥ 0 and band_minutes positive, not {} and {}",
                self.band_km, self.band_minutes
            ));
        }
        if (self.center.is_some() || self.bbox.is_some()) && !placed {
            return invalid(
                "mesh.patch.center and bbox need a placed mesh (mesh.geographic, or \
                 mesh.origin); mesh.patch.element does not"
                    .into(),
            );
        }
        Ok(())
    }
}

impl MeshSection {
    /// Check the mesh's order and its one source, `name` in the messages.
    pub(crate) fn validate_shape(&self, name: &str) -> Result<(), CaseError> {
        let invalid = |msg: String| Err(CaseError::Invalid(msg));
        if !ORDERS.contains(&self.order) {
            return invalid(format!(
                "{name}.order must be {}–{}, not {}",
                ORDERS.start(),
                ORDERS.end(),
                self.order
            ));
        }
        let m = self;
        match (&m.rectangle, &m.gmsh, &m.geographic) {
            (Some(r), None, None) => {
                if !(r.x_m[1] > r.x_m[0] && r.y_m[1] > r.y_m[0]) {
                    return invalid(format!(
                        "{name}.rectangle needs x_m[0] < x_m[1] and y_m[0] < y_m[1], not {:?} and {:?}",
                        r.x_m, r.y_m
                    ));
                }
                if r.nx == 0 || r.ny == 0 {
                    return invalid(format!("{name}.rectangle needs nx and ny of at least 1"));
                }
            }
            (None, Some(_), None) => {}
            (None, None, Some(g)) => {
                let [w, s, e, n] = g.bbox;
                if !(w < e && s < n && (-90.0..=90.0).contains(&s) && (-90.0..=90.0).contains(&n)) {
                    return invalid(format!(
                        "{name}.geographic.bbox must be [west, south, east, north], not {:?}",
                        g.bbox
                    ));
                }
                if g.nx == 0 || g.ny == 0 {
                    return invalid(format!("{name}.geographic needs nx and ny of at least 1"));
                }
                if m.origin.is_some() {
                    return invalid(
                        "mesh.origin places a rectangle or Gmsh mesh; a geographic mesh is \
                         placed about its box's centre"
                            .into(),
                    );
                }
            }
            _ => {
                return invalid(format!(
                    "[{name}] needs exactly one of `rectangle`, `gmsh` and `geographic`"
                ));
            }
        }
        Ok(())
    }
}

/// `[mesh.geographic]`
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Geographic {
    /// `[west, south, east, north]` (degrees)
    pub bbox: [f64; 4],
    /// Elements along x (east)
    pub nx: usize,
    /// Elements along y (north)
    pub ny: usize,
}

impl Geographic {
    /// The box's centre.
    pub fn center(&self) -> GeoPoint {
        let [w, s, e, n] = self.bbox;
        GeoPoint {
            lat: 0.5 * (s + n),
            lon: 0.5 * (w + e),
        }
    }
}

/// A point on the Earth: `{ lat = 63.8, lon = 8.6 }` (degrees).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeoPoint {
    /// Latitude (degrees north)
    pub lat: f64,
    /// Longitude (degrees east)
    pub lon: f64,
}

impl GeoPoint {
    /// The point with its hemispheres named, for a log line: `42.7500°S
    /// 73.8000°W` (a negative "°N" is easy to misread, and to copy).
    pub fn hemispheres(&self) -> String {
        format!(
            "{:.4}°{} {:.4}°{}",
            self.lat.abs(),
            if self.lat < 0.0 { 'S' } else { 'N' },
            self.lon.abs(),
            if self.lon < 0.0 { 'W' } else { 'E' },
        )
    }
}

/// `[mesh.rectangle]`
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rectangle {
    /// `[x0, x1]` (m)
    pub x_m: [f64; 2],
    /// `[y0, y1]` (m)
    pub y_m: [f64; 2],
    /// Elements along x
    pub nx: usize,
    /// Elements along y
    pub ny: usize,
    /// The side at `y = y0` (default `"wall"`).
    #[serde(default)]
    pub south: SideTag,
    /// The side at `x = x1` (default `"wall"`).
    #[serde(default)]
    pub east: SideTag,
    /// The side at `y = y1` (default `"wall"`).
    #[serde(default)]
    pub north: SideTag,
    /// The side at `x = x0` (default `"wall"`).
    #[serde(default)]
    pub west: SideTag,
}

/// A boundary tag in a case file.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SideTag {
    /// A solid wall (no flow through it).
    #[default]
    Wall,
    /// An open boundary.
    Open,
    /// An open boundary for tidal forcing (Gmsh `tidal`).
    Tidal,
    /// An open boundary for a river (Gmsh `river`).
    River,
}

impl SideTag {
    /// Its name in a case file.
    pub fn name(self) -> &'static str {
        match self {
            Self::Wall => "wall",
            Self::Open => "open",
            Self::Tidal => "tidal",
            Self::River => "river",
        }
    }

    /// The mesh's tag.
    pub fn boundary_tag(self) -> BoundaryTag {
        match self {
            Self::Wall => BoundaryTag::Wall,
            Self::Open => BoundaryTag::Open,
            Self::Tidal => BoundaryTag::TidalForcing,
            Self::River => BoundaryTag::River,
        }
    }

    /// The case-file name of a mesh tag, if a case file can name it.
    pub fn from_boundary_tag(tag: BoundaryTag) -> Option<Self> {
        match tag {
            BoundaryTag::Wall => Some(Self::Wall),
            BoundaryTag::Open => Some(Self::Open),
            BoundaryTag::TidalForcing => Some(Self::Tidal),
            BoundaryTag::River => Some(Self::River),
            _ => None,
        }
    }
}

/// `[bathymetry]`: exactly one of `depth_m` and `ramp`. Depths are
/// positive below mean sea level and negative on land, which then wets and
/// dries.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BathymetrySection {
    /// One depth everywhere (m).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub depth_m: Option<f64>,
    /// A depth varying linearly along a line.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ramp: Option<Ramp>,
    /// A GeoTIFF of bed elevations on longitude/latitude (needs a placed
    /// mesh).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raster: Option<Raster>,
    /// What the bed keeps where the elements cannot hold the raster
    /// (`sampling = "projected"`) and where `smooth_rx0` and `slopes_3d`
    /// bound its slopes: `"volume"` (default), the water's, or
    /// `"conveyance"`, what it carries under a given slope of the surface: as
    /// projected its data's (`Bathymetry2D::restore_conveyance`), and within a
    /// slope bound the bed on which a tide changes least
    /// (`docs/conveyance.md`). A bed that keeps the volume carries too much
    /// over skerries: at 500–750 m, 7–24 % as projected and 34–94 % after
    /// `slopes_3d`. Where that bound is the layers' only
    /// ([`Slopes3D::layers_only`]) it keeps the volume all the same: the tide
    /// is on the bed as projected.
    #[serde(default, skip_serializing_if = "is_volume")]
    pub keeps: BedKeeps,
    /// Smooth the bed to a slope factor r_x0 = |ΔH|/(H₁ + H₂) of at most
    /// this between neighbouring nodes at least `rx0_min_depth_m` deep,
    /// keeping what `keeps` says (default: no smoothing).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smooth_rx0: Option<f64>,
    /// The shallowest depth `smooth_rx0` acts at (m, default 3).
    #[serde(default = "default_rx0_min_depth")]
    pub rx0_min_depth_m: f64,
    /// Lower the land at the walls of elements that are otherwise water to
    /// the water beside it (`Bathymetry2D::lower_wall_land`; default false).
    /// A simplified coastline leaves a strip of the raster's land in front
    /// of its walls, a fraction of a node spacing wide, that keeps the
    /// element partly dry at every water level. Only elements wet off their
    /// walls below the lowest of `water_levels_m` are lowered, so that they
    /// stay wet through the tide.
    #[serde(default)]
    pub lower_wall_land: bool,
    /// The coast's lowest and highest water `[lowest, highest]` (m above
    /// mean sea level), which the bed is made for: `lower_wall_land` and
    /// `slopes_3d` read them.
    ///
    /// Default: the tide at the open boundaries, the sum of its amplitudes
    /// about mean sea level, which bounds the astronomical tide there
    /// (`boundary.tide`, `boundary.atlas` and `boundary.nesting.atlas` as
    /// the run forces with them, the largest of them, rounded up to the
    /// centimetre). A bed that needs the levels in a case without such a
    /// tide is an error. Set them where the sea inside goes beyond the tide
    /// at the boundary: a basin that amplifies it, a storm surge.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub water_levels_m: Option<[f64; 2]>,
    /// The bed for a 3D model ([`Slopes3D`]). Smooths the bed, keeping what
    /// `keeps` says, until no element's depth range lets a σ-level cross the
    /// pycnocline between two of its nodes, then raises cliff shores to land
    /// and fills tidal ponds. A 3D run on a raster bed takes it by default
    /// ([`BedFor3D`]); a 2D run on this bed shows what the 3D bed does to
    /// the tide.
    #[serde(default, skip_serializing_if = "BedFor3D::is_default")]
    pub slopes_3d: BedFor3D,
}

fn is_volume(keeps: &BedKeeps) -> bool {
    *keeps == BedKeeps::Volume
}

impl BathymetrySection {
    /// The 3D bed a run takes, 3D (`three_d`) or not: `[bathymetry.slopes_3d]`
    /// as written; its defaults for a 3D run on a raster bed when it is left
    /// out; otherwise none.
    pub fn slopes_3d_for(&self, three_d: bool) -> Option<Slopes3D> {
        match &self.slopes_3d {
            BedFor3D::Default if three_d && self.raster.is_some() => Some(Slopes3D::default()),
            BedFor3D::Default | BedFor3D::Off => None,
            BedFor3D::On(spec) => Some(spec.clone()),
        }
    }

    /// The keys that make the bed for the lowest and the highest water
    /// (`water_levels_m`) in a run, 3D (`three_d`) or not.
    pub fn uses_water_levels(&self, three_d: bool) -> Vec<&'static str> {
        let slopes = self.slopes_3d_for(three_d);
        let on = |set: fn(&Slopes3D) -> bool| slopes.as_ref().is_some_and(set);
        let datum = self.raster.as_ref().and_then(|r| r.sea_datum);
        [
            (datum == Some(SeaDatum::LowestWater), "raster.sea_datum"),
            (self.lower_wall_land, "lower_wall_land"),
            (on(|s| s.raise_cliffs), "slopes_3d.raise_cliffs"),
            (on(|s| s.fill_ponds), "slopes_3d.fill_ponds"),
            (on(|s| s.layers_only), "slopes_3d.layers_only"),
        ]
        .into_iter()
        .filter_map(|(used, key)| used.then_some(key))
        .collect()
    }
}

/// `[bathymetry] slopes_3d`: whether the bed is smoothed for σ-levels.
///
/// A raster bed resolves underwater cliffs that σ-levels cannot cross: the
/// refined Frøya mesh, with a 1.2 m node beside 75–80 m ones, grew σ-level
/// currents of 21 m/s from rest within 400 s and blew up at `cfl_3d = 4`
/// (TODO P1.6, 2026-11-09). So a 3D run on a raster bed takes
/// [`Slopes3D`]'s defaults unless the case says otherwise.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum BedFor3D {
    /// Left out: [`Slopes3D`]'s defaults for a 3D run on a raster bed, the
    /// bed as it is for a 2D run or an analytic bed.
    #[default]
    Default,
    /// `slopes_3d = false`: the bed as it is, in 3D too.
    Off,
    /// `[bathymetry.slopes_3d]` (or `slopes_3d = true`, its defaults), in
    /// 2D as in 3D.
    On(Slopes3D),
}

impl BedFor3D {
    fn is_default(&self) -> bool {
        *self == Self::Default
    }
}

impl Serialize for BedFor3D {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            // Skipped (`is_default`); a unit where a field cannot be skipped
            Self::Default => serializer.serialize_unit(),
            Self::Off => serializer.serialize_bool(false),
            Self::On(spec) => spec.serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for BedFor3D {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Setting;
        impl<'de> serde::de::Visitor<'de> for Setting {
            type Value = BedFor3D;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("`false`, `true` or a [bathymetry.slopes_3d] table")
            }

            fn visit_bool<E: serde::de::Error>(self, on: bool) -> Result<BedFor3D, E> {
                Ok(if on {
                    BedFor3D::On(Slopes3D::default())
                } else {
                    BedFor3D::Off
                })
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(self, map: A) -> Result<BedFor3D, A::Error> {
                Slopes3D::deserialize(serde::de::value::MapAccessDeserializer::new(map))
                    .map(BedFor3D::On)
            }
        }
        deserializer.deserialize_any(Setting)
    }
}

/// `[bathymetry.slopes_3d]`: the bed a σ-coordinate model needs (TODO
/// P1.3, `notes/3d-validation.md`), after the bed rasters and `smooth_rx0`.
///
/// 1. Within an element, the slope factor r_x0 between two columns at least
///    `thin_depth_m` deep is at most `r_max` wherever the deeper one is below
///    `free_depth_m` (`Bathymetry2D::smooth_element_slopes`). The shores are
///    the wetting and drying's and do not move.
/// 2. With `raise_cliffs`, the shore nodes of elements with a node deeper
///    than `cliff_depth_m`, which a tide would make resolved columns beside
///    the deep ones, are raised to land at the highest water
///    (`Bathymetry2D::raise_cliff_shores`).
/// 3. With `fill_ponds`, the tidal ponds of at most one element's nodes at
///    levels from the lowest water to the highest (nodes the open water does
///    not reach along the grid lines) are filled to their sills
///    (`Bathymetry2D::fill_tidal_ponds`).
///
/// The lowest and highest water are `[bathymetry] water_levels_m`, the
/// case's own tide by default. The two depths are not a coast's but the
/// scheme's, calibrated under a summer pycnocline between 11 and 19 m
/// ([`crate::mesh::ElementSlopeBound`]): set `free_depth_m` to the bottom of
/// another pycnocline, and `cliff_depth_m` just below it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Slopes3D {
    /// Largest slope factor within an element (default 0.15).
    #[serde(default = "default_slopes_r_max")]
    pub r_max: f64,
    /// Depth above which an element's depth range is free (m, default 19:
    /// the pycnocline's bottom).
    #[serde(default = "default_free_depth")]
    pub free_depth_m: f64,
    /// Columns shallower than this are thin (m): the shores, left alone.
    /// Default: `[three_d] thin_depth_m`, so the bed is smoothed for the
    /// columns the 3D model resolves, else 0.1 (`Hydrostatic3D`'s default).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thin_depth_m: Option<f64>,
    /// Raise the shore nodes of cliff elements to land (default true).
    #[serde(default = "default_true")]
    pub raise_cliffs: bool,
    /// An element with a node deeper than this is a cliff (m, default 20).
    #[serde(default = "default_cliff_depth")]
    pub cliff_depth_m: f64,
    /// Fill the tidal ponds (default true).
    #[serde(default = "default_true")]
    pub fill_ponds: bool,
    /// This bed is the layers' only, and the depth-mean flow of a 3D run
    /// keeps the bed as it was (default false): no bed within the bound
    /// carries a skerry coast's tide, and the split does not ask for one
    /// (`docs/conveyance.md`, "Two beds"). The two share their shores, and
    /// where the layers are resolved the flow's bed is at least
    /// [`Self::flow_depth`] deep. A 2D run takes the flow's bed. Not on the
    /// GPU yet.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub layers_only: bool,
}

/// `[bathymetry.slopes_3d]` with every key left out.
impl Default for Slopes3D {
    fn default() -> Self {
        Self {
            r_max: default_slopes_r_max(),
            free_depth_m: default_free_depth(),
            thin_depth_m: None,
            raise_cliffs: true,
            cliff_depth_m: default_cliff_depth(),
            fill_ponds: true,
            layers_only: false,
        }
    }
}

impl Slopes3D {
    /// The library's bound.
    pub fn bound(&self) -> crate::mesh::ElementSlopeBound {
        crate::mesh::ElementSlopeBound {
            r_max: self.r_max,
            free_depth: self.free_depth_m,
        }
    }

    /// The thin depth (m), `three_d`'s by default (see `thin_depth_m`).
    pub fn thin_depth(&self, three_d: Option<&ThreeDSection>) -> f64 {
        self.thin_depth_m
            .or(three_d.map(|d| d.thin_depth_m))
            .unwrap_or_else(default_thin_depth)
    }

    /// The least depth (m under mean sea level) of the depth-mean flow's own
    /// bed over resolved layers ([`Self::layers_only`]): at the lowest water
    /// `low` (m above mean sea level, `[bathymetry] water_levels_m`) it is
    /// still off the 2D kernel's subcells, which take an element with a node
    /// shallower than two of the run's thin depths (`three_d.thin_depth_m`;
    /// this table's own, where that is the larger). At a level two thin
    /// depths lower still its shoals are dry under the layers.
    pub fn flow_depth(&self, three_d: Option<&ThreeDSection>, low: f64) -> f64 {
        let thin = three_d.map_or(0.0, |d| d.thin_depth_m);
        let thin = self.thin_depth(three_d).max(thin);
        crate::physics::hydrostatic_3d::SUBCELL_DEPTH_RATIO * thin + (-low).max(0.0)
    }

    fn validate(&self, thin_depth: f64) -> Result<(), CaseError> {
        let invalid = |m: String| Err(CaseError::Invalid(format!("bathymetry.slopes_3d.{m}")));
        if !(self.r_max > 0.0 && self.r_max < 1.0) {
            return invalid(format!("r_max must lie in (0, 1), not {}", self.r_max));
        }
        if !(non_negative(self.free_depth_m) && self.free_depth_m.is_finite()) {
            return invalid(format!(
                "free_depth_m must be ≥ 0, not {}",
                self.free_depth_m
            ));
        }
        if !(positive(thin_depth) && thin_depth.is_finite()) {
            return invalid(format!("thin_depth_m must be positive, not {thin_depth}"));
        }
        if self.raise_cliffs && !(self.cliff_depth_m.is_finite() && self.cliff_depth_m > thin_depth)
        {
            return invalid(format!(
                "cliff_depth_m must be deeper than thin_depth_m ({thin_depth} m), not {}",
                self.cliff_depth_m
            ));
        }
        Ok(())
    }
}

/// `[bathymetry.raster]`: a GeoTIFF of bed elevation (m, negative under
/// water) on a longitude/latitude grid. A raster bed also has its isolated
/// wet nodes (water one node wide, which the mesh does not resolve) raised
/// to the lowest of their neighbours.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Raster {
    /// The GeoTIFF.
    pub file: PathBuf,
    /// What its pixels hold (default `"bathymetry"`).
    #[serde(default)]
    pub kind: RasterKind,
    /// For `"bathymetry"`: a shapefile of land polygons (e.g. GSHHS) for
    /// the land mask, at 4 × 4 cells per pixel (default: land where the
    /// raster is dry or has no data).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coastline: Option<PathBuf>,
    /// The bed of land (m above mean sea level, default 5): the elevation of
    /// a `"bathymetry"` raster's land, the cap of a `"topobathy"` raster's.
    #[serde(default = "default_land_elevation")]
    pub land_elevation_m: f64,
    /// For `"topobathy"`: fill the pixels that are exactly 0 from their
    /// surroundings, where the raster marks missing depths with the water
    /// surface (Kartverket's topobathy model does; default false).
    #[serde(default)]
    pub fill_zero_holes: bool,
    /// For `"topobathy"`, which must say: the level its sea part's depths
    /// are below. The sea is lowered to mean sea level from there
    /// (`BedRaster::lower_sea_to_mean_sea_level`, by half of it in the
    /// shallowest band, so the coast stays).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sea_datum: Option<SeaDatum>,
    /// How the raster reaches the nodes (default `"projected"`).
    #[serde(default)]
    pub sampling: Sampling,
    /// The window `[west, south, east, north]` (degrees) the raster is cut
    /// to before it is filled and sampled (default: a geographic mesh's
    /// box, else the mesh's extent with a 2 % margin). The filled holes
    /// depend on the cut (TODO P1.6), so a case reproducing a run cut to
    /// another box states it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crop: Option<[f64; 4]>,
    /// Measured depths to correct the raster's sea to, after its holes are
    /// filled and its datum moved.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub soundings: Option<Soundings>,
    /// For `"topobathy"`: a finer model of the land near the coast, whose
    /// coast and land replace the raster's where it reaches, last.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fine_land: Option<FineLandModel>,
}

/// `[bathymetry.raster.fine_land]`: a finer elevation model of the land
/// over part of the raster, Kartverket's 1 m level of the topobathy service
/// (`scripts/kartverket_topobathy.sh` at cells of 40 m or less: lidar land
/// heights, a flat 0 over the sea). Where it reaches, its 0 m line is the
/// coast and its heights the land (capped at `land_elevation_m`); its water
/// takes the raster's sea bed, run on under the raster's land to its coast
/// (`BedRaster::with_fine_land`). Its own depths are not used. A mesh made
/// for it takes its coast from it too (`scripts/gmsh_coastline_mesh.py
/// fine_land=`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FineLandModel {
    /// The GeoTIFF (longitude/latitude, elevations in m).
    pub file: PathBuf,
}

/// `[bathymetry.raster.soundings]`: measured depths at points (a survey's
/// stations, a sea chart's contours; `io::read_soundings_file`'s CSV of
/// `lon`, `lat`, `depth_m` below mean sea level), which correct the raster's
/// sea within `range_m` of them by simple kriging of their residuals
/// (`BedRaster::correct_to_soundings`). Beyond the range the raster stands,
/// and the coast does not move.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Soundings {
    /// The CSV files, their points taken together.
    pub files: Vec<PathBuf>,
    /// How far a station's residual reaches (m): the range of the spherical
    /// covariance, where the residuals stop being correlated. 250 m for the
    /// depths of farms' surveys and mooring lines (`scripts/farm_survey_depths.py`):
    /// farther than that a survey under the cages makes the slopes round
    /// them worse than the raster has them. The chart's contours
    /// (`scripts/chart_soundings.py`) lie close enough for any reach from
    /// 150 to 600 m (`notes/inputs-forcing.md` P1.6).
    pub range_m: f64,
    /// A station's own error (m, standard deviation): its position, the tide
    /// when it was sounded and the bed's slope inside a pixel. The farms'
    /// stations under 25 m apart differ by 3.2 m RMS at Frøya.
    pub noise_m: f64,
}

/// What a raster's pixels hold.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RasterKind {
    /// Depths below mean sea level; dry and no-data pixels are land.
    #[default]
    Bathymetry,
    /// A complete elevation model, land heights included (no pixel may
    /// lack data).
    Topobathy,
}

/// `sea_datum = "mean_sea_level"`, `sea_datum = "lowest_water"` or
/// `sea_datum = { below_mean_m = 1.434 }`: the level a `"topobathy"`
/// raster's depths are below.
///
/// An elevation model may be made of land heights and a chart's depths, and
/// need not say so. Kartverket's holds its depths in chart datum, the lowest
/// astronomical tide, 1.4–1.7 m below mean sea level at Frøya and Bodø; the
/// key used to be mean sea level where a case left it out, and every case
/// of both ran in a sea that much too shallow (`notes/inputs-forcing.md`
/// P1.6; `scripts/topobathy_datum_check.py` compares a raster with a
/// chart's soundings).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SeaDatum {
    /// Mean sea level (GEBCO's grid).
    MeanSeaLevel,
    /// The lowest water of the case (`bathymetry.water_levels_m`, else the
    /// tide's at its boundaries, the amplitudes summed): a chart datum at
    /// the lowest astronomical tide, on a coast without a benchmark. The sum
    /// is 1.41 m at Frøya and 1.81 m at Bodø, where the benchmarks have 1.43
    /// and 1.69 m.
    LowestWater,
    /// This far below mean sea level (m), from a tide gauge's benchmarks.
    BelowMeanM(f64),
}

/// How a raster reaches the nodes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Sampling {
    /// The L2 projection onto each element's polynomials, at the raster's
    /// resolution: an element's mean bed is the raster's
    /// (`[bathymetry] keeps` puts its conveyance in place of its volume).
    #[default]
    Projected,
    /// The raster's value at each node.
    Point,
}

/// `[bathymetry.ramp]`: the depth goes linearly from `depth_m[0]` at
/// `from_m` to `depth_m[1]` at `to_m`, along the line between them, and is
/// constant beyond either end.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Ramp {
    /// Start point `[x, y]` (m)
    pub from_m: [f64; 2],
    /// End point `[x, y]` (m)
    pub to_m: [f64; 2],
    /// Depths at the start and the end (m)
    pub depth_m: [f64; 2],
}

impl Ramp {
    /// Depth at `(x, y)` (m).
    pub fn depth(&self, x: f64, y: f64) -> f64 {
        let [x0, y0] = self.from_m;
        let (dx, dy) = (self.to_m[0] - x0, self.to_m[1] - y0);
        let s = (((x - x0) * dx + (y - y0) * dy) / (dx * dx + dy * dy)).clamp(0.0, 1.0);
        self.depth_m[0] + s * (self.depth_m[1] - self.depth_m[0])
    }
}

/// `[physics]`
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhysicsSection {
    /// Gravitational acceleration (m/s², default 9.81).
    #[serde(default = "default_gravity")]
    pub gravity: f64,
    /// Rotation (default none).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coriolis: Option<Coriolis>,
    /// Bed friction (default none), applied point-implicitly.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub friction: Option<Friction>,
    /// Constant horizontal eddy viscosity (m²/s, default 0).
    #[serde(default)]
    pub viscosity_m2_s: f64,
    /// Smagorinsky coefficient of the horizontal viscosity (default 0: off).
    #[serde(default)]
    pub smagorinsky: f64,
    /// Wetting and drying: the positivity-preserving wet/dry scheme
    /// (default true). Off, the depth must stay positive everywhere.
    #[serde(default = "default_true")]
    pub wetting_drying: bool,
}

impl Default for PhysicsSection {
    fn default() -> Self {
        Self {
            gravity: default_gravity(),
            coriolis: None,
            friction: None,
            viscosity_m2_s: 0.0,
            smagorinsky: 0.0,
            wetting_drying: true,
        }
    }
}

/// `coriolis = { f_plane = 1.2e-4 }`, `coriolis = { latitude = 63.5 }` or
/// `coriolis = "beta_plane"`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Coriolis {
    /// A constant Coriolis parameter f (s⁻¹).
    FPlane(f64),
    /// The f-plane at a latitude (degrees north): f = 2Ω sin φ.
    Latitude(f64),
    /// f = f₀ + β y about the latitude of the mesh's projection centre
    /// (needs a placed mesh).
    BetaPlane,
}

/// `friction = { manning = 0.025 }` or `friction = { drag_coefficient = 0.0025 }`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Friction {
    /// Manning's n (s/m^{1/3}).
    Manning(f64),
    /// A constant quadratic drag coefficient C_D (τ_b = ρ C_D |u| u).
    DragCoefficient(f64),
}

/// `[initial]`
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InitialSection {
    /// Still water at this surface elevation (m, default 0).
    #[serde(default)]
    pub eta_m: f64,
}

/// `[[boundary]]`: the condition on the faces of one tag; exactly one of
/// `still`, `tide`, `series`, `atlas`, `nesting` and `run`. Every open boundary is a characteristic (Flather-type)
/// condition: it lets outgoing waves leave and takes the external state
/// given here for the incoming one.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BoundarySection {
    /// The faces it applies to: `"open"`, `"tidal"` or `"river"`.
    pub tag: SideTag,
    /// Still water outside: a radiation condition.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub still: Option<Still>,
    /// A tide, the same along the whole boundary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tide: Option<Tide>,
    /// A level and depth-mean current from a time series, the same along
    /// the whole boundary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub series: Option<Series>,
    /// A tide varying along the boundary, from a tidal atlas (needs a
    /// placed mesh and `run.start`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub atlas: Option<Atlas>,
    /// Nested in a parent ocean model: its level and depth-mean current at
    /// the boundary (needs a placed mesh and `run.start`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nesting: Option<Nesting>,
    /// Nested in another dgcom run: its level and depth-mean current at the
    /// boundary and across a band, and in 3D its columns, from its snapshot
    /// file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run: Option<RunNest>,
    /// The external velocity where the external state is a level only
    /// (`still`, `tide`, or an atlas or parent without currents; default
    /// `"at_rest"`).
    #[serde(default)]
    pub velocity: BoundaryVelocity,
    /// With `[atmosphere]`'s pressure, the fraction of the inverse-barometer
    /// level `−(p − p_ref)/(ρg)` added to the external level (0–2; default
    /// 1, the full response that `still`, `tide` and `atlas` lack, and 0 for
    /// `nesting`, a parent that carries its own). Without it the boundary
    /// pins the sea to the wrong level under a low and drives a current
    /// through itself. NorKyst-800's ζ carries ≈ 0.22 of the static
    /// response (`notes/norkyst-issues.md` §6), so a fraction may fit a
    /// nested boundary best.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inverse_barometer: Option<f64>,
}

impl BoundarySection {
    /// The fraction of the inverse-barometer level the boundary adds (see
    /// `inverse_barometer`).
    pub fn inverse_barometer_fraction(&self) -> f64 {
        self.inverse_barometer
            .unwrap_or(if self.nesting.is_some() || self.run.is_some() {
                0.0
            } else {
                1.0
            })
    }

    /// Whether the boundary has a tide in harmonic constants: a `tide`, an
    /// `atlas`, or a parent's.
    pub fn has_tide(&self) -> bool {
        self.tide.as_ref().is_some_and(|t| t.amplitude_sum() > 0.0)
            || self.atlas.is_some()
            || self.nesting.as_ref().is_some_and(|n| n.atlas.is_some())
    }
}

/// `[atmosphere]`: the 10 m wind and the sea-level pressure of a weather
/// model (MET Nordic, MEPS, AROME-Arctic or ERA5 NetCDF, e.g. from
/// `met_forcing_subset`; [`crate::source::GriddedAtmosphere2D`] on an
/// [`crate::io::AtmosphereReader`]; needs a placed mesh, `run.start` and the
/// `netcdf` feature). The wind stress takes Large & Pond's (1981) drag; the
/// pressure gradient acts on the whole column, and the open boundaries add
/// the inverse-barometer level (`[[boundary]] inverse_barometer`). Both
/// ramp up from zero, with the inverse barometer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AtmosphereSection {
    /// The weather files, joined in time (consecutive forecast runs or
    /// analysis hours). They must cover the mesh and the run.
    pub files: Vec<PathBuf>,
    /// Ramp-up from zero (hours, default 1).
    #[serde(default = "default_ramp_hours")]
    pub ramp_hours: f64,
    /// The wind stress (default true).
    #[serde(default = "default_true")]
    pub wind: bool,
    /// The pressure gradient (default true).
    #[serde(default = "default_true")]
    pub pressure: bool,
}

/// `[three_d]`: a 3D run (`crate::physics::Hydrostatic3D` in a
/// `crate::simulation::Simulation3D`, TODO P4): the 2D module of `[physics]`
/// for the depth mean, with `levels` σ-layers of velocity, temperature and
/// salinity under it, coupled by mode splitting
/// (`crate::time::ModeSplitIntegrator`: barotropic substeps in each 3D
/// stage).
///
/// - **Vertical grid:** σ-levels refined at the surface and the bed
///   (`[three_d.stretching]`, `crate::vertical::ROMSVstretching4`): the
///   lowest of 20 is 5 % of the depth at the defaults, the top one 0.5 %.
/// - **Physics:** GLS turbulence closure (`mixing`), a linear equation of
///   state, a log-layer bottom drag over `bottom_roughness_m` (which replaces
///   `[physics] friction`), the shear's Smagorinsky viscosity, the pressure
///   gradient about the initial mean profile, a Kuzmin limiter on the
///   tracers, and the vertical advection beyond an explicit Courant number
///   taken implicitly.
/// - **Wetting and drying:** columns shallower than `thin_depth_m` carry no
///   shear (`Hydrostatic3D::with_min_column_depth`).
/// - **Start:** at rest at mean sea level. A nested boundary whose parent
///   has profiles gives the initial T, S and shear (about a depth mean at
///   rest) where it covers, and their stable mean profile elsewhere and
///   below its bed; without one, `profile` gives T and S everywhere.
/// - **Open boundaries:** the 3D fields relax across a band to the parent's
///   columns (nesting: its `band_km` and `band_minutes`), else to the
///   initial state at rest (`band_km`, `band_minutes` here).
/// - **Weather:** `[atmosphere]`'s wind stress acts on the columns and its
///   pressure on the depth mean; with `heat` and a weather file that has the
///   heat budget, COARE 3.5 surface fluxes, shortwave absorbed as Jerlov
///   water `jerlov`.
/// - **Rivers:** `[rivers]`, volume sources with their water's T and S.
///
/// Output: snapshots (`<name>.dgsnap`, 3D) at their times exactly (the steps
/// land on them), and the stations at theirs from the depth mean, between two
/// steps by linear interpolation (so the station times do not move the
/// steps); VTK and NetCDF are 2D only for now.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ThreeDSection {
    /// σ-layers (at least 2).
    pub levels: usize,
    /// `[three_d.stretching]`: how the σ-levels are refined at the surface
    /// and the bed.
    #[serde(default)]
    pub stretching: StretchingSection,
    /// Columns shallower than this are thin (m, default 1).
    #[serde(default = "default_thin_depth_3d")]
    pub thin_depth_m: f64,
    /// GLS closure: `"k_epsilon"` (default), `"k_omega"` or `"generic"`.
    #[serde(default)]
    pub mixing: Mixing3D,
    /// Roughness length of the log-layer bottom drag (m, default 0.003).
    #[serde(default = "default_roughness")]
    pub bottom_roughness_m: f64,
    /// Smagorinsky coefficient of the shear's horizontal viscosity where
    /// `[physics]` sets no viscosity (default 0.1); with one, the shear takes
    /// `[physics]`'s as the depth mean does.
    #[serde(default = "default_shear_smagorinsky")]
    pub shear_smagorinsky: f64,
    /// Stages of the 3D step (default `"ssp_rk43"`).
    #[serde(default)]
    pub scheme: Integrator,
    /// CFL number of the 3D step (default 4 for `ssp_rk43`, 2 for
    /// `ssp_rk3`: SSP-RK(4,3)'s stages hold twice the step where a
    /// forward-Euler bound sets it).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cfl: Option<f64>,
    /// Longest 3D step (s, default 60): it bounds how far past the end the
    /// last step reads its forcing. With `levels_lts` the cap of the outer
    /// step, which the currents' shear bounds as well
    /// ([`crate::physics::slow_forcing_limit`]).
    #[serde(default = "default_dt_max_3d")]
    pub dt_max_s: f64,
    /// Local time stepping levels of the 3D stages (default 0: global).
    #[serde(default)]
    pub levels_lts: usize,
    /// Stages of the barotropic substeps (default `"ssp_rk43"`).
    #[serde(default)]
    pub barotropic_scheme: Integrator,
    /// CFL number of the barotropic substeps (default 2).
    #[serde(default = "default_barotropic_cfl")]
    pub barotropic_cfl: f64,
    /// Local time stepping levels of the barotropic substeps (default 2).
    #[serde(default = "default_barotropic_levels")]
    pub barotropic_levels: usize,
    /// Width of the open boundaries' band where no parent is nested (km,
    /// default 3).
    #[serde(default = "default_band_km")]
    pub band_km: f64,
    /// Its relaxation time (minutes, default 30).
    #[serde(default = "default_band_minutes")]
    pub band_minutes: f64,
    /// The initial T (°C) and S at heights `z` (m, negative below mean sea
    /// level), `[[z, T, S], ...]` from the top down, linear between them and
    /// held beyond: where no parent covers.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub profile: Vec<[f64; 3]>,
    /// Surface heat and freshwater fluxes from `[atmosphere]` where its
    /// file has the heat budget (default true).
    #[serde(default = "default_true")]
    pub heat: bool,
    /// Jerlov water type of the shortwave absorption (default `"III"`,
    /// turbid coastal water).
    #[serde(default = "default_jerlov")]
    pub jerlov: String,
    /// How the depth-mean flow crosses a shore element, one with a column
    /// shallower than twice the thin depth (default `"shallow_lines"`: first
    /// order in the departure from rest on the GLL lines with such a column,
    /// and the open water's scheme on the others). The other two are there
    /// for comparison and carry less water along the shores. The GPU runs
    /// all three.
    #[serde(default)]
    pub shore_scheme: Shore3D,
    /// The scheme at equal heights, for a bed that is not smoothed
    /// (`Hydrostatic3D::with_equal_heights`; default false): the
    /// stratification's force and the tracers' advection between the nodes
    /// of an element along routes at equal heights instead of along the
    /// σ-levels (on a shore element's own interfaces too; the routes'
    /// climbs in the tracers' vertical scheme), the barotropic mass flux's
    /// head and a thin column's interfaces at equal heights. A bed with
    /// shores that is not smoothed needs a `shore_scheme` other than
    /// `"state"` as well. Needs `[physics] wetting_drying`.
    /// The GPU runs it too.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub equal_heights: bool,
}

/// `[three_d.stretching]`: ROMS's `Vstretching = 4`
/// ([`crate::vertical::ROMSVstretching4`]). At the defaults the lowest of 20
/// layers is 5 % of the depth and the top one 0.5 %.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StretchingSection {
    /// Surface refinement, 0 to 10 (default 5).
    pub theta_s: f64,
    /// Bed refinement, 0 to 3 (default 3).
    pub theta_b: f64,
    /// ROMS's critical depth over the depth: the linear part, which keeps
    /// the top layers from thinning quadratically (default 0.08).
    pub hc_over_h: f64,
}

impl Default for StretchingSection {
    fn default() -> Self {
        let ROMSVstretching4 {
            theta_s,
            theta_b,
            hc_over_h,
        } = ROMSVstretching4::default();
        Self {
            theta_s,
            theta_b,
            hc_over_h,
        }
    }
}

/// `[three_d] mixing`: the GLS closure (Umlauf & Burchard 2003).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mixing3D {
    /// k–ε
    #[default]
    KEpsilon,
    /// k–ω
    KOmega,
    /// Umlauf & Burchard's generic length scale
    Generic,
}

/// `[three_d] shore_scheme` ([`crate::physics::ShoreScheme`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Shore3D {
    /// First order in the departure from rest on the lines with a shallow
    /// node, flux differencing on the others.
    #[default]
    ShallowLines,
    /// First order in the departure from rest on every line of the element.
    FirstOrder,
    /// Limited slopes of the free surface and the velocity on every line:
    /// the scheme of the runs before 2026-12-27.
    State,
}

impl Shore3D {
    pub(crate) fn scheme(self) -> crate::physics::ShoreScheme {
        use crate::physics::ShoreScheme;
        match self {
            Self::ShallowLines => ShoreScheme::ShallowLines,
            Self::FirstOrder => ShoreScheme::FirstOrder,
            Self::State => ShoreScheme::State,
        }
    }
}

impl ThreeDSection {
    /// The σ-grid: `levels` layers, refined as `stretching` says.
    pub fn sigma_grid(&self) -> SigmaGrid {
        let r = self.stretching;
        SigmaGrid::new(
            self.levels,
            ROMSVstretching4::new(r.theta_s, r.theta_b, r.hc_over_h),
        )
    }

    /// The CFL number of the 3D step.
    pub fn cfl(&self) -> f64 {
        self.cfl.unwrap_or(match self.scheme {
            Integrator::SspRk43 => 4.0,
            Integrator::SspRk3 => 2.0,
        })
    }

    /// T and S at height `z` from `profile`, linear between its points and
    /// held beyond them; `None` without one.
    pub fn profile_at(&self, z: f64) -> Option<(f64, f64)> {
        let p = &self.profile;
        let (first, last) = (p.first()?, p.last()?);
        if z >= first[0] {
            return Some((first[1], first[2]));
        }
        if z <= last[0] {
            return Some((last[1], last[2]));
        }
        let i = p.windows(2).position(|w| z <= w[0][0] && z >= w[1][0])?;
        let (a, b) = (p[i], p[i + 1]);
        let w = (a[0] - z) / (a[0] - b[0]);
        Some((a[1] + w * (b[1] - a[1]), a[2] + w * (b[2] - a[2])))
    }

    /// `profile` as a reference stratification (its points, linear between
    /// them and held beyond, as [`Self::profile_at`]); `None` without one.
    pub fn reference_profile(&self) -> Option<crate::solver::TracerReferenceProfile> {
        if self.profile.is_empty() {
            return None;
        }
        // From the bottom up
        let column = |j: usize| {
            self.profile
                .iter()
                .rev()
                .map(|p| p[j])
                .collect::<Vec<f64>>()
        };
        Some(crate::solver::TracerReferenceProfile::new(
            column(0),
            column(1),
            column(2),
        ))
    }

    fn validate(&self) -> Result<(), CaseError> {
        let invalid = |m: String| Err(CaseError::Invalid(format!("three_d.{m}")));
        if self.levels < 2 {
            return invalid(format!("levels must be at least 2, not {}", self.levels));
        }
        for (key, value) in [
            ("thin_depth_m", self.thin_depth_m),
            ("bottom_roughness_m", self.bottom_roughness_m),
            ("dt_max_s", self.dt_max_s),
            ("barotropic_cfl", self.barotropic_cfl),
            ("cfl", self.cfl()),
            ("band_minutes", self.band_minutes),
        ] {
            if !(positive(value) && value.is_finite()) {
                return invalid(format!("{key} must be positive, not {value}"));
            }
        }
        for (key, value) in [
            ("shear_smagorinsky", self.shear_smagorinsky),
            ("band_km", self.band_km),
        ] {
            if !(non_negative(value) && value.is_finite()) {
                return invalid(format!("{key} must be ≥ 0, not {value}"));
            }
        }
        let r = self.stretching;
        for (key, value, most) in [
            ("theta_s", r.theta_s, 10.0),
            ("theta_b", r.theta_b, 3.0),
            ("hc_over_h", r.hc_over_h, f64::MAX),
        ] {
            if !(0.0..=most).contains(&value) {
                let bound = if most < f64::MAX {
                    format!("between 0 and {most}")
                } else {
                    "≥ 0".into()
                };
                return invalid(format!("stretching.{key} must be {bound}, not {value}"));
            }
        }
        if self.levels_lts > 16 || self.barotropic_levels > 16 {
            return invalid("levels_lts and barotropic_levels are at most 16".into());
        }
        if self.profile.windows(2).any(|w| w[0][0] <= w[1][0])
            || self.profile.iter().flatten().any(|v| !v.is_finite())
        {
            return invalid("profile needs finite [z, T, S] points from the top down".into());
        }
        if let Err(e) = self.jerlov.parse::<crate::physics::JerlovWater>() {
            return invalid(format!("jerlov: {e}"));
        }
        Ok(())
    }
}

/// `[waves]`: a spectral wave model (`crate::waves::WaveModel2D`, TODO F.4)
/// coupled two-way to the 2D run every `exchange_minutes`
/// (`crate::waves::CoupledWaves2D`, `Simulation::run_with_exchange`): the
/// waves take the run's water level and current, and give it their force
/// (linear in time across each interval) and their bed stress's enhancement
/// of its friction, both ramped up over `ramp_hours`.
///
/// - **Spectrum:** `frequencies` × `directions` components over
///   `f_min_hz`–`f_max_hz`.
/// - **Mesh:** the run's, or `[waves.mesh]` of its own (the `[mesh]`
///   schema, in the run's projection; the case's `[bathymetry]` on it).
/// - **Sources:** SWAN's physics (Komen, the DIA, JONSWAP friction,
///   Battjes–Janssen), integrated as WAM does (`sources = "wam"`: implicit in
///   the DIA's diagonal, Hersbach & Janssen's growth limiter, 4 propagation
///   steps per source step, CFL 1) or as SWAN does (`"swan"`: frozen rates,
///   the per-step limiter, every step, CFL 0.5); `integration`, `limiter`,
///   `substeps` and `cfl` set either part alone.
/// - **The sea:** `[waves.sea]`, a JONSWAP sea through the open boundaries
///   and everywhere at the start, or `[waves.spectra]`, a parent wave
///   model's spectra on the open boundary (MET Norway's MyWave WAM,
///   `met_wave_subset`; needs a placed mesh, `run.start` and NetCDF) and its
///   mean everywhere at the start.
/// - **Wind:** `[atmosphere]`'s per wave node, else the parent spectra's,
///   else none.
///
/// Snapshots carry the sea state at every node (H_s, T_p, direction, …),
/// linear in time between the exchanges.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WavesSection {
    /// Minutes between exchanges with the run: a whole multiple of the
    /// run's output and station intervals.
    pub exchange_minutes: f64,
    /// Frequencies of the spectrum (default 25).
    #[serde(default = "default_wave_frequencies")]
    pub frequencies: usize,
    /// Directions of the spectrum (default 36).
    #[serde(default = "default_wave_directions")]
    pub directions: usize,
    /// Lowest frequency (Hz, default 0.04).
    #[serde(default = "default_wave_f_min")]
    pub f_min_hz: f64,
    /// Highest frequency (Hz, default 0.5).
    #[serde(default = "default_wave_f_max")]
    pub f_max_hz: f64,
    /// The waves' own mesh (default: the run's).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh: Option<MeshSection>,
    /// How the sources are integrated (default `"wam"`).
    #[serde(default)]
    pub sources: WaveSources,
    /// `"frozen"` or `"implicit"` rates (default: as `sources`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub integration: Option<WaveIntegration>,
    /// Growth limiter: `"ris"`, `"rate"` or `"rate_both_signs"` (default:
    /// as `sources`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limiter: Option<WaveLimiter>,
    /// Propagation steps per source step (default: 4 for `wam`, 1 for
    /// `swan`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub substeps: Option<usize>,
    /// CFL number of the propagation (default: 1 for `wam`, 0.5 for
    /// `swan`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cfl: Option<f64>,
    /// Dry land takes the waves, as the coast does (default true); false
    /// treats it as water of the minimum depth.
    #[serde(default = "default_true")]
    pub absorbing_land: bool,
    /// Scale each node's spectrum to breaking's `H_rms ≤ γ d` after every
    /// step (default true).
    #[serde(default = "default_true")]
    pub depth_limit: bool,
    /// The waves' force on the run (default `"dissipation"`: the momentum
    /// their sinks take, Dingemans et al. 1987; `"stress"`: the radiation
    /// stress's divergence).
    #[serde(default)]
    pub force: WaveForce,
    /// Cap on the refraction's turning rate (rad/s, default none).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turning_rad_s: Option<f64>,
    /// Refraction and frequency shifting stepped implicitly (default true:
    /// otherwise the currents over the shallows set the waves' step by
    /// frequency shifting, 0.6 s against the geographic 7 s at 1 km).
    #[serde(default = "default_true")]
    pub implicit: bool,
    /// Ramp-up of the waves' force and bed stress (hours, default 1).
    #[serde(default = "default_ramp_hours")]
    pub ramp_hours: f64,
    /// A JONSWAP sea through the open boundaries.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sea: Option<WaveSea>,
    /// A parent wave model's spectra on the open boundary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spectra: Option<WaveSpectra>,
}

/// `[waves] sources`
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WaveSources {
    /// As WAM integrates them
    #[default]
    Wam,
    /// As SWAN integrates them
    Swan,
}

/// `[waves] integration`
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WaveIntegration {
    /// The rates at the step's start
    Frozen,
    /// Implicit in the DIA's diagonal
    Implicit,
}

/// `[waves] limiter`
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WaveLimiter {
    /// SWAN's per-step limiter (Ris)
    Ris,
    /// Hersbach & Janssen's, proportional to the step
    Rate,
    /// The same on the losses too, as ecWAM
    RateBothSigns,
}

/// `[waves] force`
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WaveForce {
    /// The momentum the waves' sinks take
    #[default]
    Dissipation,
    /// The radiation stress's divergence
    Stress,
}

/// `[waves.sea]`: a JONSWAP spectrum (peak enhancement 3.3, cos^4
/// spreading).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WaveSea {
    /// Significant wave height (m)
    pub hs_m: f64,
    /// Peak period (s)
    pub tp_s: f64,
    /// The direction the waves come from (degrees clockwise from north)
    pub from_deg: f64,
}

/// `[waves.spectra]`: a parent wave model's spectra at its points
/// (`io::WaveSpectraFile`, e.g. from `met_wave_subset`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WaveSpectra {
    /// The file
    pub file: PathBuf,
    /// Each open-boundary node takes the inverse-distance mean of this many
    /// nearest points (default 2).
    #[serde(default = "default_wave_neighbours")]
    pub neighbours: usize,
}

impl WavesSection {
    /// The source integration, its limiter, substeps and CFL number.
    pub fn integration(&self) -> (WaveIntegration, Option<WaveLimiter>, usize, f64) {
        let wam = self.sources == WaveSources::Wam;
        (
            self.integration.unwrap_or(if wam {
                WaveIntegration::Implicit
            } else {
                WaveIntegration::Frozen
            }),
            match self.limiter {
                Some(WaveLimiter::Ris) => None,
                Some(other) => Some(other),
                None if wam => Some(WaveLimiter::Rate),
                None => None,
            },
            self.substeps.unwrap_or(if wam { 4 } else { 1 }),
            self.cfl.unwrap_or(if wam { 1.0 } else { 0.5 }),
        )
    }

    fn validate(&self, case: &Case) -> Result<(), CaseError> {
        let invalid = |m: String| Err(CaseError::Invalid(format!("waves.{m}")));
        let o = &case.output;
        let callback = o.landing_interval();
        let ratio = self.exchange_minutes / callback;
        if !(positive(self.exchange_minutes)
            && ratio.round() >= 1.0
            && (ratio - ratio.round()).abs() <= 1e-9 * ratio)
        {
            return invalid(format!(
                "exchange_minutes ({}) must be a whole multiple of the outputs' {callback} min",
                self.exchange_minutes
            ));
        }
        if self.frequencies < 3 || self.directions < 4 {
            return invalid("needs at least 3 frequencies and 4 directions".into());
        }
        if !(positive(self.f_min_hz) && self.f_min_hz < self.f_max_hz && self.f_max_hz.is_finite())
        {
            return invalid("needs 0 < f_min_hz < f_max_hz".into());
        }
        if self.substeps == Some(0) {
            return invalid("substeps must be at least 1".into());
        }
        if let Some(cfl) = self.cfl
            && !(positive(cfl) && cfl.is_finite())
        {
            return invalid(format!("cfl must be positive, not {cfl}"));
        }
        if let Some(r) = self.turning_rad_s
            && !(positive(r) && r.is_finite())
        {
            return invalid(format!("turning_rad_s must be positive, not {r}"));
        }
        if !(non_negative(self.ramp_hours) && self.ramp_hours.is_finite()) {
            return invalid(format!("ramp_hours must be ≥ 0, not {}", self.ramp_hours));
        }
        match (&self.sea, &self.spectra) {
            (Some(sea), None) => {
                if !(positive(sea.hs_m) && positive(sea.tp_s) && sea.from_deg.is_finite()) {
                    return invalid("sea needs a positive hs_m and tp_s, and from_deg".into());
                }
            }
            (None, Some(spectra)) => {
                if !case.placed() || case.run.start.is_none() {
                    return invalid(
                        "spectra needs a placed mesh and run.start (the parent's points are on \
                         the Earth, its times in UTC)"
                            .into(),
                    );
                }
                if spectra.neighbours == 0 {
                    return invalid("spectra.neighbours must be at least 1".into());
                }
            }
            _ => return invalid("needs exactly one of [waves.sea] and [waves.spectra]".into()),
        }
        if let Some(m) = &self.mesh {
            if m.origin.is_some() {
                return invalid(
                    "mesh.origin: the waves' mesh is in the run's projection (the run's origin)"
                        .into(),
                );
            }
            if m.geographic.is_some() && !case.placed() {
                return invalid("mesh.geographic needs the run's mesh placed".into());
            }
        }
        if case.three_d.is_some() {
            return invalid("couples to a 2D run; [three_d] has no waves yet".into());
        }
        Ok(())
    }
}

/// `[rivers]`: rivers flowing into a 3D run as volume sources with their
/// water's temperature and salinity (`crate::source::RiverSources`,
/// `Hydrostatic3D::with_rivers`), from a river file
/// (`crate::io::RiverForcing`: NorKyst-800's NVE rivers as
/// `examples/norkyst_river_subset.rs` cuts them out, daily, linear in time
/// and held beyond the file). Each river enters the element of its mouth
/// if it is under water, or else the nearest element under water from up to
/// `snap_km` away (a mouth on the coast or on land never pours onto the
/// land); rivers farther off are left out and listed, as are mouths
/// beyond a boundary nested in a parent (`[boundary.nesting]`: outside the
/// domain, the parent's water, which has its own rivers, carries them in). The water enters the element's
/// nodes by their depth, and the layers over `profile`.
///
/// Needs `[three_d]` (the 2D module has no rivers), a placed mesh,
/// `run.start` and the `netcdf` feature; the file must cover the run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RiversSection {
    /// The river file
    pub file: PathBuf,
    /// How far a mouth may move to the mesh's water (km, default 2)
    #[serde(default = "default_river_snap_km")]
    pub snap_km: f64,
    /// How the water enters the layers (default `"tapered:3"`, NorKyst's
    /// own, falling linearly to zero 3 m down): `"tapered:D"`, `"top:D"`
    /// (the top D metres uniformly), `"fraction:F"` (the top fraction F of
    /// the column) or `"uniform"` (the whole column)
    #[serde(default = "default_river_profile")]
    pub profile: String,
}

impl RiversSection {
    fn validate(&self, case: &Case) -> Result<(), CaseError> {
        let invalid = |m: String| Err(CaseError::Invalid(format!("[rivers]: {m}")));
        if case.three_d.is_none() {
            return invalid("rivers enter a 3D run: add [three_d]".into());
        }
        if !case.placed() {
            return invalid("needs a placed mesh: mesh.geographic, or mesh.origin".into());
        }
        if case.run.start.is_none() {
            return invalid("needs run.start, the river file's instant of time 0".into());
        }
        if !(non_negative(self.snap_km) && self.snap_km.is_finite()) {
            return invalid(format!("snap_km must be ≥ 0, not {}", self.snap_km));
        }
        if let Err(e) = self.profile.parse::<crate::source::RiverProfile>() {
            return invalid(format!("profile: {e}"));
        }
        Ok(())
    }
}

/// `[farm]`: a fish farm's net cages (TODO F.1), laid out from a
/// Fiskeridirektoratet site file (`io::read_farm_site_file`,
/// `FarmSite::cage_layout`: the `cage` lines, else the frame divided into
/// cells of `cage_spacing_m` with a cage in each) and dragging on the flow
/// through their nets (`CageDrag2D`; needs a placed mesh): on the depth mean
/// in 2D, on the layers the nets reach in 3D. The defaults are a 160 m ring
/// frame's (`CageGrid::RING_160M`).
///
/// A current lifts a net and so lessens its drag: `sinker_kg_per_m` says what
/// holds it down. The default is a typical figure, and it sets how a farm
/// drags above about 0.3 m/s; give the site's own where it is known.
///
/// `drag_share` scales the drag: 0 runs the same case without the cages,
/// a small share (0.1) a control run, so a farm's effect is the
/// difference between runs of one case (`--set farm.drag_share=0`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FarmSection {
    /// The site file
    pub site: PathBuf,
    /// Cell size of the frame (m, default 90), about: the site's anchor
    /// lines say how many cells it has where they are all in the file
    /// (`FarmSite::frame_cells`)
    #[serde(default = "default_cage_spacing")]
    pub cage_spacing_m: f64,
    /// Cage radius unless the file gives one (m, default 25.5)
    #[serde(default = "default_cage_radius")]
    pub cage_radius_m: f64,
    /// Depth of the nets' walls unless the file gives one (m, default 20)
    #[serde(default = "default_net_depth")]
    pub net_depth_m: f64,
    /// How far the tip of a net's cone hangs below its wall (m, default 12;
    /// 0: a flat bottom)
    #[serde(default = "default_cone_depth")]
    pub cone_depth_m: f64,
    /// What holds a net down against the current, which lifts it and with it
    /// lessens its drag (`NetBuild`): the weight in water of the sinker tube,
    /// with the weight under the cone, per metre of the net's circumference
    /// (kg/m, default 60; `inf`: a net that keeps its still shape). A
    /// builder's or the farm's own figure: tubes of 40 to 100 are usual.
    #[serde(default = "default_sinker")]
    pub sinker_kg_per_m: f64,
    /// Net solidity, the share of the net's area that is twine (default
    /// 0.25)
    #[serde(default = "default_solidity")]
    pub solidity: f64,
    /// Share of the cages' drag (default 1; 0: no cages)
    #[serde(default = "default_drag_share")]
    pub drag_share: f64,
    /// Pen scale: the drag on a band this wide (m) astride each net instead
    /// of over the cage's footprint (`NetCage::circular_wall`), for a mesh
    /// that resolves the water inside a cage. A band of two to three nodes
    /// (default: none, the footprint form).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub net_band_m: Option<f64>,
    /// `[farm.report]`: what `dgcom farm` compares the finished run with,
    /// and where.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub report: Option<FarmReportSection>,
    /// `[farm.moorings]`: with it `dgcom farm` holds the farm on its anchor
    /// lines in the run's current, and reports their tension.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moorings: Option<MooringsSection>,
}

/// `[farm.moorings]`: what the farm hangs in, for the tension of its anchor
/// lines in the run's current (`dgcom farm`, `analysis::FarmMoorings`; TODO
/// F.1). The run itself does not read it: the farm moves by metres, which the
/// current does not see.
///
/// Where the lines run is in the site file, from the installation's
/// certificate if that is in NYTEK's current format; an older one reports the
/// main lines alone, without depths, and is refused, as is one with another
/// mooring than a frame, or with fewer lines than it counts. What the lines
/// are made of no public source has. The defaults are typical figures for
/// 160 m rings in cells of 90 to 100 m (chain of 30 mm, ropes of 56 mm to the
/// anchors, 64 mm in the frame and 44 mm in the bridles, of a polypropylene
/// and polyethylene mix); give the site's own where they are known. The
/// equilibrium is static, without waves: it is no mooring analysis
/// under NS 9415.
///
/// The outputs, in the run's directory:
/// - `farm_moorings.csv`: per anchor line its ends, its length and its
///   tension in still water, on average and at the most;
/// - `farm_mooring_series.csv`: per frame how far the cages have moved, and
///   the tension at the top of every line;
/// - `farm_mooring_design.csv`: the same in each of `design_currents`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct MooringsSection {
    /// Tension at the top of each anchor line in still water (kN, default 20):
    /// the lines are as long as it takes, some more and some less where they
    /// would otherwise pull the farm off its place
    pub pretension_kn: f64,
    /// Depth of the frame's ropes and plates (m, default 8)
    pub frame_depth_m: f64,
    /// Lift of the buoy over each plate, drawn under (kN, default 15)
    pub buoy_lift_kn: f64,
    /// Length of the chain at the bottom end of each anchor line (m, default
    /// 27.5; 0: none)
    pub chain_m: f64,
    /// Bridles from each corner of a cell to its cage (default 2)
    pub bridles: usize,
    /// The chain
    pub chain: RopeSection,
    /// The anchor lines' rope
    pub anchor_rope: RopeSection,
    /// The frame's ropes
    pub frame_rope: RopeSection,
    /// The bridles
    pub bridle: RopeSection,
    /// Currents to hold the farm in besides the run's (default none): a site
    /// survey's largest in 10 or 50 years, say, by direction. Each is one
    /// current over the whole farm and the nets' whole depth, with no cage in
    /// another's lee, in still water at mean sea level, and without waves.
    ///
    /// ```text
    /// design_currents = [
    ///     { toward_deg = 0.0, speed_m_s = 0.62 },
    ///     { toward_deg = 45.0, speed_m_s = 0.85 },
    /// ]
    /// ```
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub design_currents: Vec<DesignCurrent>,
}

/// One of `farm.moorings.design_currents`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DesignCurrent {
    /// Where it runs to (degrees clockwise from north)
    pub toward_deg: f64,
    /// Its speed (m/s)
    pub speed_m_s: f64,
}

impl DesignCurrent {
    /// East and north (m/s).
    pub fn velocity(&self) -> [f64; 2] {
        let (east, north) = self.toward_deg.to_radians().sin_cos();
        [self.speed_m_s * east, self.speed_m_s * north]
    }
}

/// A rope or chain of `[farm.moorings]`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RopeSection {
    /// Its breaking load (kN)
    pub breaking_kn: f64,
    /// Its stiffness: the tension over the share it stretches (kN)
    pub stiffness_kn: f64,
    /// Its weight in water (kg/m, default 0; negative if it floats)
    #[serde(default)]
    pub kg_per_m: f64,
}

impl RopeSection {
    const fn new(breaking_kn: f64, stiffness_kn: f64, kg_per_m: f64) -> Self {
        Self {
            breaking_kn,
            stiffness_kn,
            kg_per_m,
        }
    }

    fn rope(&self) -> crate::analysis::Rope {
        crate::analysis::Rope {
            breaking: 1e3 * self.breaking_kn,
            stiffness: 1e3 * self.stiffness_kn,
            weight: 9.81 * self.kg_per_m,
        }
    }
}

impl Default for MooringsSection {
    fn default() -> Self {
        Self {
            pretension_kn: 20.0,
            frame_depth_m: 8.0,
            buoy_lift_kn: 15.0,
            chain_m: 27.5,
            bridles: 2,
            chain: RopeSection::new(700.0, 77e3, 15.6),
            anchor_rope: RopeSection::new(500.0, 3e3, 0.0),
            frame_rope: RopeSection::new(700.0, 4e3, 0.0),
            bridle: RopeSection::new(300.0, 2e3, 0.0),
            design_currents: Vec::new(),
        }
    }
}

impl MooringsSection {
    /// What the lines are made of.
    pub fn build(&self) -> crate::analysis::MooringBuild {
        crate::analysis::MooringBuild {
            anchor_rope: self.anchor_rope.rope(),
            chain: self.chain.rope(),
            chain_length: self.chain_m,
            frame_rope: self.frame_rope.rope(),
            bridle: self.bridle.rope(),
            bridles: self.bridles,
            pretension: 1e3 * self.pretension_kn,
            frame_depth: self.frame_depth_m,
            buoy_lift: 1e3 * self.buoy_lift_kn,
        }
    }

    fn validate(&self) -> Result<(), CaseError> {
        let invalid = |m: String| Err(CaseError::Invalid(format!("farm.moorings.{m}")));
        let ropes = [
            ("chain", &self.chain),
            ("anchor_rope", &self.anchor_rope),
            ("frame_rope", &self.frame_rope),
            ("bridle", &self.bridle),
        ];
        let of_ropes = ropes.iter().flat_map(|(name, r)| {
            [
                (format!("{name}.breaking_kn"), r.breaking_kn),
                (format!("{name}.stiffness_kn"), r.stiffness_kn),
            ]
        });
        let own = [
            ("pretension_kn", self.pretension_kn),
            ("frame_depth_m", self.frame_depth_m),
            ("buoy_lift_kn", self.buoy_lift_kn),
        ];
        for (key, value) in own
            .map(|(k, v)| (k.to_string(), v))
            .into_iter()
            .chain(of_ropes)
        {
            if !(positive(value) && value.is_finite()) {
                return invalid(format!("{key} must be positive, not {value}"));
            }
        }
        if !(non_negative(self.chain_m) && self.chain_m.is_finite()) {
            return invalid(format!("chain_m must be ≥ 0, not {}", self.chain_m));
        }
        if let Some((name, r)) = ropes.iter().find(|(_, r)| !r.kg_per_m.is_finite()) {
            return invalid(format!(
                "{name}.kg_per_m must be finite, not {}",
                r.kg_per_m
            ));
        }
        // A speed that no coast has is cm/s, or a direction in its place
        let odd = |c: &&DesignCurrent| {
            !(positive(c.speed_m_s) && c.speed_m_s <= 5.0 && c.toward_deg.is_finite())
        };
        if let Some(c) = self.design_currents.iter().find(odd) {
            return invalid(format!(
                "design_currents: {} m/s toward {}° is no current (0 to 5 m/s)",
                c.speed_m_s, c.toward_deg
            ));
        }
        if !(1..=6).contains(&self.bridles) {
            return invalid(format!("bridles must be 1 to 6, not {}", self.bridles));
        }
        Ok(())
    }
}

/// `[farm.report]`: the farm's report (`dgcom farm`, `CaseFile::farm_report`),
/// from finished runs' snapshots, in seconds to minutes and without a run
/// (TODO F.1). The run itself does not read it.
///
/// Of the case's run alone the report has the current at the farm (its speed,
/// principal axis and residual), each layer's speed at the cages and the drag
/// on the farm. With `open`, the same case run without the cages, it has what
/// they change: the wake along the current and over the area around, the
/// residual current, and how far the two runs have parted. Where the flow
/// sheds eddies they part whatever the farm does; `control`, the same case
/// with a small share of the drag, shows how much of the numbers is that.
///
/// ```text
/// dgcom run  farm.toml --set farm.drag_share=0   --set output.directory=out/open
/// dgcom run  farm.toml --set farm.drag_share=0.1 --set output.directory=out/control
/// dgcom run  farm.toml
/// dgcom farm farm.toml
/// ```
///
/// The means are over the last whole M2 periods after `output.spinup_hours`,
/// linear between the frames; frames 10 minutes apart (`interval_minutes`, or
/// a region's) follow a tide and the nets' drag well, hourly ones roughly. The
/// outputs, in the run's directory:
/// - `farm_wake.csv`: per point of the grid each run's residual current and
///   mean speed, and the speed's deficit in either direction of the tide
///   (`scripts/farm_wake_map.py` draws it);
/// - `farm_series.csv`: per frame the current at the farm's centre, the force
///   on the farm and the runs' departure from the open one;
/// - `farm_cages.csv`: the cages, and how far down the current lets their nets
///   hang.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FarmReportSection {
    /// The output directory of the run without the cages
    /// (`farm.drag_share = 0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub open: Option<PathBuf>,
    /// The output directory of the run with a share of their drag
    /// (`farm.drag_share = 0.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub control: Option<PathBuf>,
    /// Read the runs' `[[output.region]]` of this name in place of their
    /// whole state: its frames are often closer in time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region: Option<String>,
    /// The current is sampled this far east, west, north and south of the
    /// farm's centre (m, default 1500) ...
    #[serde(default = "default_farm_window")]
    pub window_m: f64,
    /// ... every so far (m, default 20).
    #[serde(default = "default_farm_grid_spacing")]
    pub spacing_m: f64,
}

impl Default for FarmReportSection {
    fn default() -> Self {
        Self {
            open: None,
            control: None,
            region: None,
            window_m: default_farm_window(),
            spacing_m: default_farm_grid_spacing(),
        }
    }
}

impl FarmReportSection {
    fn validate(&self, regions: &[OutputRegion]) -> Result<(), CaseError> {
        let invalid = |m: String| Err(CaseError::Invalid(format!("farm.report.{m}")));
        let (window, spacing) = (self.window_m, self.spacing_m);
        if !(positive(spacing) && window >= spacing && window.is_finite()) {
            return invalid(format!(
                "spacing_m must be positive and at most window_m, not {spacing} and {window}"
            ));
        }
        // The grid is held for every frame of every run
        if window / spacing > 300.0 {
            return invalid(format!(
                "spacing_m: {spacing} m is more than 300 points to {window} m; take a smaller \
                 window_m, or a wider spacing"
            ));
        }
        if self.control.is_some() && self.open.is_none() {
            return invalid("control is compared with the run without the cages: give open".into());
        }
        if let Some(name) = &self.region
            && !regions.iter().any(|r| &r.name == name)
        {
            return invalid(format!("region: no [[output.region]] is named {name:?}"));
        }
        Ok(())
    }
}

impl FarmSection {
    /// The site's frame and cages.
    pub fn grid(&self) -> crate::io::CageGrid {
        crate::io::CageGrid {
            spacing: self.cage_spacing_m,
            radius: self.cage_radius_m,
            net: crate::source::NetBuild {
                depth: self.net_depth_m,
                cone: self.cone_depth_m,
                solidity: self.solidity,
                sinker: self.sinker_kg_per_m,
            },
            net_band: self.net_band_m,
        }
    }

    fn validate(&self, placed: bool, regions: &[OutputRegion]) -> Result<(), CaseError> {
        let invalid = |m: String| Err(CaseError::Invalid(format!("farm.{m}")));
        if let Some(report) = &self.report {
            report.validate(regions)?;
        }
        if let Some(moorings) = &self.moorings {
            moorings.validate()?;
        }
        if !placed {
            return invalid(
                "site: a site file is on the Earth, which needs a placed mesh: mesh.geographic, \
                 or mesh.origin"
                    .into(),
            );
        }
        for (key, value) in [
            ("cage_spacing_m", self.cage_spacing_m),
            ("cage_radius_m", self.cage_radius_m),
            ("net_depth_m", self.net_depth_m),
        ] {
            if !(positive(value) && value.is_finite()) {
                return invalid(format!("{key} must be positive, not {value}"));
            }
        }
        if !(non_negative(self.cone_depth_m) && self.cone_depth_m.is_finite()) {
            return invalid(format!(
                "cone_depth_m must be ≥ 0, not {}",
                self.cone_depth_m
            ));
        }
        if !positive(self.sinker_kg_per_m) {
            return invalid(format!(
                "sinker_kg_per_m must be positive (inf: a net that keeps its shape), not {}",
                self.sinker_kg_per_m
            ));
        }
        if !(self.solidity > 0.0 && self.solidity < 1.0) {
            return invalid(format!(
                "solidity must lie in (0, 1), not {}",
                self.solidity
            ));
        }
        if !(non_negative(self.drag_share) && self.drag_share.is_finite()) {
            return invalid(format!("drag_share must be ≥ 0, not {}", self.drag_share));
        }
        if let Some(width) = self.net_band_m
            && !(positive(width) && width < 2.0 * self.cage_radius_m)
        {
            return invalid(format!(
                "net_band_m must lie between 0 and the cage's diameter, not {width}"
            ));
        }
        Ok(())
    }
}

/// `[particles]`: particles released in zones (the farm's cages, sites' areas)
/// and moved by the run's current, and which zones they come into contact
/// with (TODO F.2).
///
/// They are tracked at the end of the run in its own snapshot file, and again
/// from it by `dgcom track` (`CaseFile::track`), with another diffusivity,
/// release or zone (`--set particles.diffusivity_m2_s=1`), in seconds to
/// minutes and without the run. The current is linear in time between the
/// file's frames (`output.interval_minutes`): the depth mean, or a 3D run's
/// at `depth_m` below the surface (`SnapshotVelocity2D`). On it comes a random
/// walk of the horizontal diffusivity, with the drift that keeps a tracer
/// mixed through the depth mixed (`ParticleTracker2D`). Coasts reflect, the
/// open boundary lets particles out, and water shallower than
/// `stranding_depth_m` holds them until it deepens.
///
/// Every releasing zone releases `per_zone` particles at each release and in
/// each seed, spread evenly over its water; the seeds differ in the walk and
/// in where the particles start, so their spread is the numbers' sampling
/// error in the one flow. The outputs, in the run's directory:
/// - `connectivity.csv`: per seed, release and pair of zones the share of the
///   source's particles that came into contact with the receiver, their mean
///   exposure and the median age at first contact;
/// - `<run.name>.dgpart`: the first seed's particles at every frame, which
///   the viewer replays with the snapshots.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParticlesSection {
    /// Horizontal diffusivity K of the random walk (m²/s). It has no default:
    /// it moves the connectivity of neighbouring sites more than the layout
    /// does (`notes/particles.md`), so it is the case's to choose. Okubo's
    /// (1971) diagram gives 0.01 m²/s at 30 m and 0.04 at 100 m.
    pub diffusivity_m2_s: f64,
    /// Move with the current this far below the surface (m; a 3D run's), as a
    /// drogued drifter or a larva that keeps its depth does (default: the
    /// depth-mean current).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub depth_m: Option<f64>,
    /// Particles per releasing zone, release and seed (default 200).
    #[serde(default = "default_particles_per_zone")]
    pub per_zone: usize,
    /// Time of the first release (h, default `output.spinup_hours`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_hours: Option<f64>,
    /// Number of releases (default 4).
    #[serde(default = "default_particle_releases")]
    pub releases: usize,
    /// Time between releases (h, default a quarter of M2's period, 3.105: four
    /// releases cover the tide's phases).
    #[serde(default = "default_release_every")]
    pub release_every_hours: f64,
    /// Independent repetitions of every release (default 4).
    #[serde(default = "default_particle_seeds")]
    pub seeds: usize,
    /// Longest tracking step (s, default 10). In a step a particle must move
    /// much less than a zone's width, or it passes zones unseen.
    #[serde(default = "default_particle_step")]
    pub step_seconds: f64,
    /// Particles in water shallower than this (m, default 0.05) strand, and
    /// float again when it is deeper; 0: never.
    #[serde(default = "default_particle_stranding")]
    pub stranding_depth_m: f64,
    /// Whether each of `[farm]`'s cages is a zone, `cage 1`, `cage 2`, …
    /// (default true): its circle, down to the net's depth where the
    /// particles have one.
    #[serde(default = "default_true")]
    pub cages: bool,
    /// Further zones.
    #[serde(default, rename = "zone", skip_serializing_if = "Vec::is_empty")]
    pub zones: Vec<ParticleZone>,
}

/// `[[particles.zone]]`: a circle (`radius_m` about `x_m` and `y_m`, or `lon`
/// and `lat` on a placed mesh) or a polygon (`polygon_m` or `polygon_lonlat`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParticleZone {
    /// Its name in `connectivity.csv`.
    pub name: String,
    /// The circle's centre, x (m), with `y_m`
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x_m: Option<f64>,
    /// y (m)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub y_m: Option<f64>,
    /// The circle's centre, longitude (degrees east), with `lat`
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lon: Option<f64>,
    /// Latitude (degrees north)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lat: Option<f64>,
    /// The circle's radius (m)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radius_m: Option<f64>,
    /// The polygon's vertices `[x, y]` (m), in either order
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub polygon_m: Option<Vec<[f64; 2]>>,
    /// The polygon's vertices `[lon, lat]` (degrees), on a placed mesh
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub polygon_lonlat: Option<Vec<[f64; 2]>>,
    /// Whether it releases particles (default true); if not it only receives.
    #[serde(default = "default_true")]
    pub release: bool,
    /// How far beyond the zone (m) a particle released inside it must have
    /// been before being in it again counts as contact (default: the radius
    /// of a circle of its area, as for the cages), so that the walk stepping
    /// out and back in at its edge does not.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub return_distance_m: Option<f64>,
}

impl ParticlesSection {
    /// The times of the releases (s), the first at `start_hours`, else at
    /// `spinup_hours`.
    pub fn release_times(&self, spinup_hours: f64) -> Vec<f64> {
        let start = self.start_hours.unwrap_or(spinup_hours);
        (0..self.releases)
            .map(|i| 3600.0 * (start + i as f64 * self.release_every_hours))
            .collect()
    }

    fn validate(&self, case: &Case) -> Result<(), CaseError> {
        let invalid = |m: String| Err(CaseError::Invalid(format!("particles.{m}")));
        for (key, value) in [
            ("diffusivity_m2_s", self.diffusivity_m2_s),
            ("stranding_depth_m", self.stranding_depth_m),
            ("depth_m", self.depth_m.unwrap_or(0.0)),
            ("start_hours", self.start_hours.unwrap_or(0.0)),
        ] {
            if !(non_negative(value) && value.is_finite()) {
                return invalid(format!("{key} must be ≥ 0, not {value}"));
            }
        }
        for (key, value) in [
            ("release_every_hours", self.release_every_hours),
            ("step_seconds", self.step_seconds),
            ("per_zone", self.per_zone as f64),
            ("releases", self.releases as f64),
            ("seeds", self.seeds as f64),
        ] {
            if !(positive(value) && value.is_finite()) {
                return invalid(format!("{key} must be positive, not {value}"));
            }
        }
        if self.depth_m.is_some() && case.three_d.is_none() {
            return invalid(
                "depth_m: a 2D run has the depth-mean current only (a 3D run is [three_d])".into(),
            );
        }
        if !case.output.snapshot {
            return invalid(
                "the particles are tracked in the run's snapshots, which output.snapshot = false \
                 leaves out"
                    .into(),
            );
        }
        let last = self.release_times(case.spinup_hours()).pop().unwrap_or(0.0) / 3600.0;
        if last >= case.run.duration_hours {
            return invalid(format!(
                "the last of {} releases is at {last:.2} h, not before the run's end ({} h)",
                self.releases, case.run.duration_hours
            ));
        }
        let cages = self.cages && case.farm.is_some();
        if !cages && !self.zones.iter().any(|z| z.release) {
            return invalid(
                "zone: nothing releases particles: a [[particles.zone]], or [farm]'s cages".into(),
            );
        }
        for (i, zone) in self.zones.iter().enumerate() {
            zone.validate(case.placed())?;
            if self.zones[..i].iter().any(|z| z.name == zone.name) {
                return invalid(format!("zone: two zones named {:?}", zone.name));
            }
        }
        Ok(())
    }
}

impl ParticleZone {
    fn validate(&self, placed: bool) -> Result<(), CaseError> {
        let invalid = |m: String| {
            Err(CaseError::Invalid(format!(
                "particles.zone {:?}: {m}",
                self.name
            )))
        };
        if self.name.trim().is_empty() || self.name.contains([',', '"', '\n']) {
            return invalid("a name without commas, quotes or line breaks".into());
        }
        let on_mesh = self.x_m.is_some() || self.y_m.is_some();
        let on_earth = self.lon.is_some() || self.lat.is_some();
        let circle = on_mesh || on_earth || self.radius_m.is_some();
        let shapes = [
            circle,
            self.polygon_m.is_some(),
            self.polygon_lonlat.is_some(),
        ];
        if shapes.into_iter().filter(|&s| s).count() != 1 {
            return invalid(
                "either a circle (radius_m about x_m and y_m, or lon and lat) or a polygon \
                 (polygon_m, or polygon_lonlat)"
                    .into(),
            );
        }
        if circle {
            let whole = matches!((self.x_m, self.y_m), (Some(_), Some(_))) && !on_earth
                || matches!((self.lon, self.lat), (Some(_), Some(_))) && !on_mesh;
            if !whole {
                return invalid("a circle's centre is x_m and y_m, or lon and lat".into());
            }
            if !self.radius_m.is_some_and(|r| positive(r) && r.is_finite()) {
                return invalid("a circle needs a positive radius_m".into());
            }
        }
        if (on_earth || self.polygon_lonlat.is_some()) && !placed {
            return invalid(
                "longitudes and latitudes need a placed mesh: mesh.geographic, or mesh.origin"
                    .into(),
            );
        }
        if let Some(vertices) = self.polygon_m.as_ref().or(self.polygon_lonlat.as_ref()) {
            let area = crate::mesh::Footprint::Polygon(vertices.clone()).area();
            if vertices.len() < 3 || !(positive(area) && area.is_finite()) {
                return invalid("a polygon needs three vertices and an area".into());
            }
        }
        if let Some(d) = self.return_distance_m
            && !(non_negative(d) && d.is_finite())
        {
            return invalid(format!("return_distance_m must be ≥ 0, not {d}"));
        }
        Ok(())
    }
}

/// `[boundary.nesting]`: one-way nesting in a parent ocean model
/// ([`crate::boundary::OceanModelState`]). The boundary takes the parent's
/// ζ, ū and v̄ (its tides, coastal current and wind-driven flow), interpolated
/// in space and cubically in time, ramped up from rest. The velocity is
/// scaled to carry the parent's transport over this mesh's bed. A band
/// inside the boundary relaxes the state towards the parent, and the bed is
/// blended to the parent's across it.
///
/// The parent's ζ has no geodetic datum, so its mean comes off: `level_m`
/// if given, else minus the mean level `Z0` of `atlas` (the parent's own
/// harmonic fit over a month), else minus the parent file's own mean over
/// the boundary, which must then be a month long.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Nesting {
    /// The parent's output: NetCDF with ζ, ū and v̄ on a longitude/latitude
    /// grid (`norkyst_nesting_subset`; needs the `netcdf` feature).
    pub file: PathBuf,
    /// Width of the relaxation band inside the boundary (km, default 3; 0
    /// for none, and then no bed blending either).
    #[serde(default = "default_band_km")]
    pub band_km: f64,
    /// Relaxation timescale at the boundary (minutes, default 30). The
    /// relaxation is explicit: keep it well above the time step.
    #[serde(default = "default_band_minutes")]
    pub band_minutes: f64,
    /// Blend the bed to the parent's across the band (default true), so the
    /// two carry the same transport at the boundary.
    #[serde(default = "default_true")]
    pub blend_bed: bool,
    /// The blending leaves the elements with a node shallower than this
    /// alone (m, default 2): the parent's grid has no shores.
    #[serde(default = "default_blend_shore_depth")]
    pub blend_shore_depth_m: f64,
    /// Largest factor the transport scaling may change the parent's
    /// velocity by (default 3; 1 keeps the parent's velocity).
    #[serde(default = "default_transport_ratio")]
    pub transport_scaling: f64,
    /// Largest share of the tag's open boundary, by length, that may become
    /// walls where the parent has no water (default 0.05); more is an
    /// error, since a parent cut for another domain would close the
    /// boundary.
    #[serde(default = "default_max_closed")]
    pub max_closed: f64,
    /// The parent is ramped up from rest over this time (hours, default 1).
    #[serde(default = "default_ramp_hours")]
    pub ramp_hours: f64,
    /// Added to the parent's ζ (m; default: from `atlas`, or the parent's
    /// own mean).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level_m: Option<f64>,
    /// The parent's own tidal atlas (`norkyst_boundary_tides`): its `Z0`
    /// sets the datum, and it is what `correction` or `gauge` corrects.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub atlas: Option<PathBuf>,
    /// Largest distance from a nested node to a point of `atlas` (m, default
    /// 5000, plus the band's width).
    #[serde(default = "default_coverage_m")]
    pub atlas_coverage_m: f64,
    /// Correct the parent's tide (default `"none"`): the parent gets
    /// (corrected atlas − atlas) added, which keeps its residual flow.
    ///
    /// A correction mends a parent's own faults, so the default is none:
    /// it is the parent's property, not the coast's. For NorKyst-800, whose
    /// tide forcing lacks K2's nodal factor and the minor semidiurnals,
    /// `"theory"` lowered the monthly error of its tide at 68 of 75
    /// gauge-months out of sample (15 Norwegian gauges, April–September 2026
    /// without June, median 6.1 → 5.3 cm; `notes/validation.md` P3.4), so a
    /// NorKyst nest without a gauge correction should state it. A parent
    /// that carries K2 and the minors would be made worse by it.
    #[serde(default)]
    pub correction: AtlasCorrection,
    /// Correct the parent's tide at a tide gauge instead (default: no
    /// gauge).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gauge: Option<GaugeCorrection>,
}

/// The velocity outside an open boundary whose external state is a level
/// only (`boundary.velocity`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoundaryVelocity {
    /// Water at rest outside. The boundary's level equals the given one only
    /// at an antinode of a standing tide; a wave entering from outside
    /// arrives at half the given amplitude.
    #[default]
    AtRest,
    /// A wave entering from still water: a progressive tide arrives at the
    /// given amplitude, and outgoing waves still leave.
    IncomingWave,
}

/// `[boundary.run]`: one-way nesting in another dgcom run
/// ([`crate::boundary::RunParent`]), as ROMS nests a child offline: a
/// farm-scale run that resolves the islands drives a pen-scale box inside
/// it. The boundary takes the run's η, ū and v̄ from its snapshot file
/// (`<name>.dgsnap`), a band inside it relaxes to them, and a 3D run's
/// band relaxes its shear, T and S to the run's columns at its own layer
/// depths. The run may be on another mesh, order, projection, start time,
/// σ-grid and bed: positions go through longitude and latitude (both
/// placed, or neither), times through UTC (both with `run.start`, or the
/// same model time), and the run's DG polynomial is evaluated at this
/// mesh's nodes, linear in time between its frames. Its frames must cover
/// this run, often enough for what crosses the boundary (a few minutes for
/// a tide). See `docs/nesting-in-a-run.md`.
///
/// On a `[mesh.patch]` of the run's own mesh it is the patch's replay
/// (`mesh.patch.whole_run`): the run's own nodes, no interpolation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunNest {
    /// The parent run's snapshot file.
    pub file: PathBuf,
    /// Width of the relaxation band inside the boundary (km, default 1; 0
    /// for the boundary's own nodes only).
    #[serde(default = "default_patch_band_km")]
    pub band_km: f64,
    /// Relaxation timescale at the boundary (minutes, default 30).
    #[serde(default = "default_band_minutes")]
    pub band_minutes: f64,
    /// Largest factor by which the run's velocity is scaled to carry its
    /// transport over this mesh's bed (default 1: the run's velocity as it
    /// is, right where both beds come from the same inputs).
    #[serde(default = "default_run_transport")]
    pub transport_scaling: f64,
    /// A node of this mesh may lie this far outside the run's mesh (km,
    /// default 1: the coastlines of two meshes differ); it takes the
    /// nearest point of the run's mesh.
    #[serde(default = "default_run_gap")]
    pub max_gap_km: f64,
    /// What this run starts from (default `"rest"`): `"run"` starts it from
    /// the parent run's state at its start time, interpolated onto this
    /// mesh (η, ū, v̄; in 3D from a 3D parent also u, v, T and S at this
    /// grid's layer depths), as ROMS initializes a child from its parent.
    #[serde(default)]
    pub start: RunStart,
    /// Ramp the run's level and current up from rest over this time (hours;
    /// default 1 from rest, 0 from the run's state).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ramp_hours: Option<f64>,
}

/// What a run nested in another starts from (`boundary.run.start`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunStart {
    /// Still water at `initial.eta_m` (and a 3D run's own start), the
    /// parent ramped up.
    #[default]
    Rest,
    /// The parent run's state at the start time.
    Run,
}

impl RunNest {
    /// The ramp from rest (hours): `ramp_hours`, or 1 from rest and 0 from
    /// the run's state.
    pub fn ramp(&self) -> f64 {
        self.ramp_hours.unwrap_or(match self.start {
            RunStart::Rest => 1.0,
            RunStart::Run => 0.0,
        })
    }
}

fn default_run_transport() -> f64 {
    1.0
}

fn default_run_gap() -> f64 {
    1.0
}

impl RunNest {
    fn validate(&self) -> Result<(), CaseError> {
        let invalid = |msg: String| Err(CaseError::Invalid(format!("boundary.run.{msg}")));
        if !(self.band_km >= 0.0 && self.band_km.is_finite()) || !positive(self.band_minutes) {
            return invalid(format!(
                "band_km must be ≥ 0 and band_minutes positive, not {} and {}",
                self.band_km, self.band_minutes
            ));
        }
        if !(self.transport_scaling >= 1.0 && self.transport_scaling.is_finite()) {
            return invalid(format!(
                "transport_scaling is the largest factor, ≥ 1, not {}",
                self.transport_scaling
            ));
        }
        if !(self.max_gap_km >= 0.0 && self.max_gap_km.is_finite()) {
            return invalid(format!("max_gap_km must be ≥ 0, not {}", self.max_gap_km));
        }
        if !(self.ramp() >= 0.0 && self.ramp().is_finite()) {
            return invalid(format!("ramp_hours must be ≥ 0, not {}", self.ramp()));
        }
        Ok(())
    }
}

/// How a case nests in another dgcom run: a patch in its whole run
/// (`mesh.patch.whole_run`), or its `[boundary.run]` entries
/// ([`Case::run_nesting`]).
#[derive(Clone, Debug, PartialEq)]
pub struct RunNesting {
    /// The parent run's snapshot file, as the case gives it.
    pub file: PathBuf,
    /// The band inside the nested faces (km) and its timescale (minutes).
    pub band_km: f64,
    pub band_minutes: f64,
    /// The largest transport-scaling factor (1: none).
    pub transport_scaling: f64,
    /// The largest distance of a node from the run's mesh (km).
    pub max_gap_km: f64,
    /// The ramp from rest (hours).
    pub ramp_hours: f64,
    /// Whether the run starts from the parent run's state.
    pub from_run: bool,
    /// The tags nested; `None` for every open face (a patch in its whole
    /// run, which must be a run on the patch's own mesh).
    pub tags: Option<Vec<SideTag>>,
}

/// `[boundary.series]`: a level and depth-mean current at one point over
/// time, the external state of the whole boundary
/// ([`crate::boundary::ParentTimeSeries`]; the file's format:
/// [`crate::io::read_timeseries_file`]: `time eta_m u_m_s v_m_s` per line,
/// the time a UTC date (needs `run.start`), seconds or hours of model time,
/// the current east and north on a placed mesh). A parent model's cell
/// (`scripts/norkyst_point_series.py`) or a current meter's depth means: for
/// a box smaller than its parent's cell, such as a farm pen's, where the
/// parent's current is uniform over the box. It carries a current, so
/// `velocity` does not apply.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Series {
    /// The series file.
    pub file: PathBuf,
    /// Ramp from rest (hours, default 1).
    #[serde(default = "default_series_ramp")]
    pub ramp_hours: f64,
}

fn default_series_ramp() -> f64 {
    1.0
}

/// `still = { eta_m = 0.0 }`
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Still {
    /// Surface elevation outside (m, default 0).
    #[serde(default)]
    pub eta_m: f64,
}

/// `[boundary.tide]`
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tide {
    /// The constituents.
    pub constituents: Vec<Constituent>,
    /// Mean level (m, default 0).
    #[serde(default)]
    pub mean_m: f64,
    /// The tide is ramped up from 0 over this time (hours, default 1).
    #[serde(default = "default_ramp_hours")]
    pub ramp_hours: f64,
}

impl Tide {
    /// The sum of the amplitudes (m): how far the tide reaches above and
    /// below `mean_m` when its constituents peak together.
    pub fn amplitude_sum(&self) -> f64 {
        self.constituents.iter().map(|c| c.amplitude_m.abs()).sum()
    }
}

/// `[boundary.atlas]`: harmonic constants of the level, and of the
/// depth-mean current if it has them, at points along the boundary (the
/// text format of `examples/norkyst_boundary_tides.rs`: lines of
/// `lon lat depth name eta_amp eta_lag [u_amp u_lag v_amp v_lag]`, lags in
/// degrees Greenwich, `Z0` the mean level). Each boundary node takes the
/// constants of the atlas near it, with the nodal corrections of
/// `run.start`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Atlas {
    /// The atlas file.
    pub file: PathBuf,
    /// Largest distance from a boundary node to an atlas point (m, default
    /// 5000). Open faces farther away become walls: water the atlas's
    /// source does not resolve has no tide to force.
    #[serde(default = "default_coverage_m")]
    pub coverage_m: f64,
    /// Largest share of the tag's open boundary, by length, that may become
    /// walls for lack of coverage (default 0.05); more is an error, since an
    /// atlas made for another domain would close the boundary.
    #[serde(default = "default_max_closed")]
    pub max_closed: f64,
    /// Correct the atlas before use (default `"none"`).
    #[serde(default)]
    pub correction: AtlasCorrection,
    /// Correct the atlas at a tide gauge instead (default: no gauge).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gauge: Option<GaugeCorrection>,
    /// Scale the atlas velocity to carry its source's transport over this
    /// mesh's bed, by at most this factor (default: no scaling).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transport_scaling: Option<f64>,
    /// The tide is ramped up from 0 over this time (hours, default 1).
    #[serde(default = "default_ramp_hours")]
    pub ramp_hours: f64,
}

/// `[boundary.atlas.gauge]`: correct the atlas at a tide gauge
/// ([`crate::boundary::TidalAtlas::correct_at_gauge`]). The gauge's whole
/// record is fitted ([`crate::analysis::HarmonicAnalysis::fit_gauge_record`]).
/// `gains` are scaled by the gauge's constant over the atlas source's at
/// the gauge, which keeps the source's spatial structure and fixes it at
/// the gauge. `ratios` are then re-inferred from their neighbours with the
/// gauge's ratios.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GaugeCorrection {
    /// The gauge's record, with its position in the header (the format of
    /// `scripts/kartverket_gauge.sh`).
    pub record: PathBuf,
    /// The atlas's source at the gauge: an atlas from the same model with a
    /// point near the gauge (`norkyst_boundary_tides points=…`).
    pub source: PathBuf,
    /// Largest distance from the gauge to that point (m, default 3000).
    #[serde(default = "default_max_offset_m")]
    pub max_offset_m: f64,
    /// Constituents scaled at the gauge (default K1, O1, S2).
    #[serde(default = "default_gains")]
    pub gains: Vec<String>,
    /// Constituents re-inferred with the gauge's ratios, of P1, K2, N2 and
    /// Q1 (default N2, Q1, P1, K2).
    #[serde(default = "default_ratios")]
    pub ratios: Vec<String>,
}

/// A correction of a tidal atlas before use.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AtlasCorrection {
    /// The atlas as it is.
    #[default]
    None,
    /// K2 and P1 at their equilibrium ratios to S2 and K1, and the minor
    /// semidiurnals 2N2, μ2, ν2, λ2 and L2 by admittance
    /// ([`crate::boundary::TidalAtlas::infer_from_theory`]): no gauge needed.
    /// Needs M2, S2, N2 and K1 in the atlas.
    Theory,
    /// The minor semidiurnals the atlas lacks (of 2N2, μ2, ν2, λ2, L2, T2)
    /// added by admittance, and what it carries kept
    /// ([`crate::boundary::TidalAtlas::infer_missing_minors`]): for a global
    /// tide model's atlas (TPXO, FES), whose own prediction adds them. Needs
    /// M2, S2 and N2 in the atlas.
    Minors,
}

/// One constituent: `{ name = "M2", amplitude_m = 1.0, phase_deg = 0.0 }`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Constituent {
    /// Its name (M2, S2, N2, K2, K1, O1, P1, Q1, M4, …).
    pub name: String,
    /// Amplitude (m)
    pub amplitude_m: f64,
    /// Phase lag (degrees, default 0): the Greenwich phase lag with
    /// `run.start`, else the lag relative to time 0.
    #[serde(default)]
    pub phase_deg: f64,
}

/// `[numerics]`
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NumericsSection {
    /// The time stepper (default `"ssp_rk43"`).
    #[serde(default)]
    pub integrator: Integrator,
    /// CFL number of the step (default: 0.9 times the linear stability
    /// limit of the order and the stepper, e.g. 1.36 for order 2 with
    /// SSP-RK(4,3); 1 beyond order 4). The wet/dry positivity bound
    /// shortens the step further where it binds. The resolved case
    /// (`case.resolved.toml`) states the value used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cfl: Option<f64>,
    /// Upper bound of the time step (s, default none).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dt_max_s: Option<f64>,
    /// Local time stepping: each element steps at its own power-of-two
    /// fraction of the step, over up to this many levels (default 0: one
    /// step for all; at most 16).
    #[serde(default)]
    pub local_time_stepping_levels: usize,
}

/// `[compute]`
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComputeSection {
    /// The device the 2D run steps on: `"cpu"` (the default), or a CUDA GPU,
    /// `"cuda"` (the first) or `"cuda:N"` (`notes/gpu.md`). A GPU needs a
    /// build with a device backend (`gpu/`'s `dgcom-gpu`), runs P2 meshes
    /// and global time steps, and refuses physics it does not run yet,
    /// naming it (`SWEPhysics2D::device_form`).
    #[serde(default)]
    pub device: ComputeDevice,
}

/// Where a run computes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub enum ComputeDevice {
    /// The CPU's threads
    #[default]
    Cpu,
    /// The CUDA GPU of this ordinal
    Cuda(usize),
}

impl std::fmt::Display for ComputeDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cpu => write!(f, "cpu"),
            Self::Cuda(ordinal) => write!(f, "cuda:{ordinal}"),
        }
    }
}

impl TryFrom<String> for ComputeDevice {
    type Error = String;

    fn try_from(s: String) -> Result<Self, String> {
        let ordinal = |n: &str| {
            n.parse()
                .map_err(|_| format!("compute.device: no CUDA ordinal in {s:?}"))
        };
        match s.as_str() {
            "cpu" => Ok(Self::Cpu),
            "cuda" => Ok(Self::Cuda(0)),
            _ => match s.strip_prefix("cuda:") {
                Some(n) => ordinal(n).map(Self::Cuda),
                None => Err(format!(
                    "compute.device must be \"cpu\", \"cuda\" or \"cuda:N\", not {s:?}"
                )),
            },
        }
    }
}

impl From<ComputeDevice> for String {
    fn from(device: ComputeDevice) -> Self {
        device.to_string()
    }
}

/// The time stepper.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Integrator {
    /// SSP-RK(4,3): four stages, about twice SSP-RK3's step under the
    /// wet/dry positivity bound.
    #[default]
    SspRk43,
    /// SSP-RK3 (Shu–Osher): three stages.
    SspRk3,
}

impl Integrator {
    /// The crate's stepper.
    pub fn standard(self) -> StandardIntegrator {
        match self {
            Self::SspRk43 => StandardIntegrator::SSPRK43,
            Self::SspRk3 => StandardIntegrator::SSPRK3,
        }
    }
}

impl NumericsSection {
    fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// The CFL number: `cfl`, else its default at polynomial order `order`.
    pub fn cfl_at(&self, order: usize) -> f64 {
        self.cfl.unwrap_or_else(|| {
            let scheme = self
                .integrator
                .standard()
                .ssp_scheme()
                .expect("an SSP stepper");
            linear_cfl_swe_2d(order, scheme).map_or(1.0, |limit| LINEAR_CFL_SAFETY * limit)
        })
    }
}

/// `[output]`
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutputSection {
    /// Directory for the output, relative to the case file (default
    /// `output/<run.name>`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub directory: Option<PathBuf>,
    /// Time between outputs of the fields (snapshot, VTK, NetCDF; minutes,
    /// default 60).
    #[serde(default = "default_interval_minutes")]
    pub interval_minutes: f64,
    /// Time between station records (minutes, default `interval_minutes`).
    /// One of the two intervals must be a whole multiple of the other. The
    /// run's steps land on both (as ROMS's `NSTA` and `NHIS`), so the
    /// intervals are part of the run, to round-off.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub station_interval_minutes: Option<f64>,
    /// When the stations' scores start (hours; default: the longest ramp of
    /// the forcing, when it is fully on).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spinup_hours: Option<f64>,
    /// The whole state in the viewer's snapshot format,
    /// `<name>.dgsnap` (default true).
    #[serde(default = "default_true")]
    pub snapshot: bool,
    /// One VTK file per output, `vtk/<name>_NNNN.vtu`, for ParaView
    /// (default false).
    #[serde(default)]
    pub vtk: bool,
    /// CF NetCDF, `<name>.nc` (default false; needs the `netcdf` feature).
    #[serde(default)]
    pub netcdf: bool,
    /// Points where the surface and the current are recorded every
    /// `station_interval_minutes`, into `stations.csv`.
    #[serde(default, rename = "station", skip_serializing_if = "Vec::is_empty")]
    pub stations: Vec<Station>,
    /// Regions written to snapshot files of their own, more often than the
    /// whole state.
    #[serde(default, rename = "region", skip_serializing_if = "Vec::is_empty")]
    pub regions: Vec<OutputRegion>,
}

/// `[[output.region]]`: the state of the elements in a box, in a snapshot
/// file of its own, `<run.name>_<name>.dgsnap`
/// ([`crate::io::RegionSnapshotWriter`]), at an interval of its own. For
/// the frames a nested box needs of its parent run (`[boundary.run]`): a
/// frame every minute or two of the elements around the box, where the
/// whole 3D state so often is gigabytes per model hour. The run's steps
/// land on its frames.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutputRegion {
    /// Its name in the file's name: letters, digits, `-` and `_`.
    pub name: String,
    /// The elements whose centre is in this box, `[west, south, east,
    /// north]` (degrees; a placed mesh).
    pub bbox: [f64; 4],
    /// Time between its frames (minutes); `output.interval_minutes` must be
    /// a whole multiple of it, and it of the finest region's.
    pub interval_minutes: f64,
}

impl OutputSection {
    /// Time between station records (minutes).
    pub fn station_interval(&self) -> f64 {
        self.station_interval_minutes
            .unwrap_or(self.interval_minutes)
    }

    /// The finest interval of the fields' frames, the whole state's and the
    /// regions' (minutes): a 3D run's steps land on it.
    pub fn frame_interval(&self) -> f64 {
        self.regions
            .iter()
            .map(|r| r.interval_minutes)
            .fold(self.interval_minutes, f64::min)
    }

    /// The finest of the output intervals (minutes): a 2D run's steps land
    /// on it.
    pub fn landing_interval(&self) -> f64 {
        self.frame_interval().min(self.station_interval())
    }
}

impl Default for OutputSection {
    fn default() -> Self {
        Self {
            directory: None,
            interval_minutes: default_interval_minutes(),
            station_interval_minutes: None,
            spinup_hours: None,
            snapshot: true,
            vtk: false,
            netcdf: false,
            stations: Vec::new(),
            regions: Vec::new(),
        }
    }
}

/// `[restart]`: restart files, and a run resumed from one.
///
/// A restart holds the run at a time between two steps: its state (a 3D
/// run's with the mode splitter's history, [`crate::io::Restart3D`]), the
/// stations' records so far, the output counters, and the resolved case
/// (`case.resolved.toml`) of the run that wrote it. A run resumed from one
/// goes on from its time as the run that wrote it would have, bit for bit:
/// - its case must resolve as the restart's did, but for what a resume may
///   change anyway (`run.duration_hours`, `[output]` but its stations,
///   `[numerics]`, the 3D time stepping, `[restart]`) and the keys it names
///   in `changes`, so a changed option or default is not missed;
/// - the snapshot file is continued (its frames after the restart's time are
///   dropped), `stations.csv` and the VTK frames go on, and the NetCDF file
///   is a new one, `<name>_from_<hours>h.nc`.
///
/// A run with `[waves]` has no restarts yet (the spectra are not kept).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RestartSection {
    /// Write a restart every this many model hours (default: none), at the
    /// first output time at or after each multiple (a 3D run's field
    /// outputs, where its steps land), to `<output>/<name>.restart`, each
    /// replacing the last in one rename.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interval_hours: Option<f64>,
    /// Keep every restart, as `<output>/<name>_<hours>h.restart` (default
    /// false), e.g. to branch experiments from a spun-up state.
    #[serde(default)]
    pub keep: bool,
    /// Resume from this restart file (relative to the case file; `dgcom run
    /// --resume <file>` sets it).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from: Option<PathBuf>,
    /// Keys of the case this resume changes on purpose, beyond those any
    /// resume may change: e.g. `["farm"]` for a branch run that adds cages
    /// to a spun-up open run. A key covers the keys under it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub changes: Vec<String>,
}

/// `[[output.station]]`
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Station {
    /// Its name in `stations.csv`.
    pub name: String,
    /// x (m), with `y_m`; or `lon` and `lat` on a placed mesh.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x_m: Option<f64>,
    /// y (m)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub y_m: Option<f64>,
    /// Longitude (degrees east)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lon: Option<f64>,
    /// Latitude (degrees north)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lat: Option<f64>,
    /// Sample in open water (m, default 3). The surface: at the station if
    /// every node of its element is at least this deep below mean sea level,
    /// else at the nearest point of such an element within `max_offset_m`
    /// (`Probe2D::in_open_water`); a tide gauge at the shore is often in an
    /// element that is partly land, whose surface mixes in the land's bed.
    /// The current, the depth and the sea state: at the station if the bed
    /// is this deep there, else at the nearest point where it is
    /// (`Probe2D::nearest_at_depth`), which does not move with the mesh and
    /// the order. `station_points.csv` lists both points. 0 samples at the
    /// station as it is.
    #[serde(default = "default_open_water_depth")]
    pub open_water_depth_m: f64,
    /// How far a station may be moved into open water (m, default 3000).
    #[serde(default = "default_max_offset")]
    pub max_offset_m: f64,
    /// A tide gauge's record to score the station's surface against after
    /// `output.spinup_hours` (the format of `scripts/kartverket_gauge.sh`;
    /// needs `run.start`): the skill against the observations and the
    /// gauge's tidal prediction, and the reference constants against the
    /// gauge's (`GaugeComparison`), into `gauge_skill.csv` and
    /// `gauge_constituents.csv`. The station's record is fitted with the
    /// constituents the boundaries carry and the overtides
    /// (`Domain::tide_constituents`), those it cannot resolve inferred at
    /// the gauge's ratios; a record shorter than M2's period (12.4 h after
    /// the spin-up) gets the skill and no constants. In a nested case the
    /// parent is scored there too, by itself and as the run's reference
    /// (`ParentComparison`): the first `[boundary.nesting]` file with water
    /// within `max_offset_m` of the gauge.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gauge: Option<PathBuf>,
    /// The parent model's own surface at the gauge, instead of the nesting
    /// file's (the gauge's format; `scripts/norkyst_gauge_series.py`): over a
    /// month or more it shows whether the run's days are among the parent's
    /// good or bad ones, which a file cut for the run cannot.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gauge_parent: Option<PathBuf>,
    /// A measured record to score the station's current against after
    /// `output.spinup_hours`: a current meter's or one ADCP bin's, with its
    /// `depth` (m below mean sea level) in the header, or a depth mean
    /// without one (the format of [`crate::io::read_adcp_file`]; needs
    /// `run.start`). A station has one record: a mooring with meters at 5 and
    /// 15 m is two stations. The skill against the observations and their
    /// tide, the tidal ellipses against the record's, and the statistics that
    /// a site survey prints with the speed's distribution (median, 90 and
    /// 99 %; [`crate::analysis::CurrentComparison`]) go into
    /// `current_skill.csv`, `current_constituents.csv` and
    /// `current_statistics.csv`.
    ///
    /// A 3D run is scored at the record's depth, from the frames of its
    /// snapshots (`output.snapshot`, every `interval_minutes`): a mooring's
    /// meter stays at its level while the surface rises and falls, and one
    /// deeper than the run's bed there is held against the lowest layer. A
    /// 2D run has the depth mean alone, from `stations.csv`. In a nested
    /// case the parent's current is scored beside the run's: at the same
    /// depth in a 3D run, its depth mean in a 2D one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub current: Option<PathBuf>,
}

fn default_open_water_depth() -> f64 {
    3.0
}
fn default_max_offset() -> f64 {
    3000.0
}

fn default_name() -> String {
    "case".to_string()
}
fn default_order() -> usize {
    2
}
fn default_gravity() -> f64 {
    9.81
}
fn default_true() -> bool {
    true
}
fn default_patch_faces() -> SideTag {
    SideTag::Open
}
fn default_patch_band_km() -> f64 {
    1.0
}
fn default_band_km() -> f64 {
    3.0
}
fn default_band_minutes() -> f64 {
    30.0
}
fn default_blend_shore_depth() -> f64 {
    2.0
}
fn default_transport_ratio() -> f64 {
    3.0
}
fn default_ramp_hours() -> f64 {
    1.0
}
fn default_max_offset_m() -> f64 {
    3000.0
}
fn default_gains() -> Vec<String> {
    ["K1", "O1", "S2"].map(String::from).to_vec()
}
fn default_ratios() -> Vec<String> {
    ["N2", "Q1", "P1", "K2"].map(String::from).to_vec()
}
fn default_coverage_m() -> f64 {
    5000.0
}
fn default_max_closed() -> f64 {
    0.05
}
fn default_rx0_min_depth() -> f64 {
    3.0
}
fn default_slopes_r_max() -> f64 {
    0.15
}
fn default_free_depth() -> f64 {
    19.0
}
fn default_cage_spacing() -> f64 {
    crate::io::CageGrid::RING_160M.spacing
}
fn default_cage_radius() -> f64 {
    crate::io::CageGrid::RING_160M.radius
}
fn default_net_depth() -> f64 {
    crate::io::CageGrid::RING_160M.net.depth
}
fn default_cone_depth() -> f64 {
    crate::io::CageGrid::RING_160M.net.cone
}
fn default_sinker() -> f64 {
    crate::io::CageGrid::RING_160M.net.sinker
}
fn default_solidity() -> f64 {
    crate::io::CageGrid::RING_160M.net.solidity
}
fn default_drag_share() -> f64 {
    1.0
}
fn default_farm_window() -> f64 {
    1500.0
}
fn default_farm_grid_spacing() -> f64 {
    20.0
}
fn default_particles_per_zone() -> usize {
    200
}
fn default_particle_releases() -> usize {
    4
}
fn default_release_every() -> f64 {
    crate::boundary::TidalConstituent::m2(1.0, 0.0).period / 4.0 / 3600.0
}
fn default_particle_seeds() -> usize {
    4
}
fn default_particle_step() -> f64 {
    10.0
}
fn default_particle_stranding() -> f64 {
    0.05
}
fn default_wave_frequencies() -> usize {
    25
}
fn default_wave_directions() -> usize {
    36
}
fn default_wave_f_min() -> f64 {
    0.04
}
fn default_wave_f_max() -> f64 {
    0.5
}
fn default_wave_neighbours() -> usize {
    2
}
fn default_thin_depth_3d() -> f64 {
    1.0
}
fn default_roughness() -> f64 {
    0.003
}
fn default_shear_smagorinsky() -> f64 {
    0.1
}
fn default_dt_max_3d() -> f64 {
    60.0
}
fn default_barotropic_cfl() -> f64 {
    2.0
}
fn default_barotropic_levels() -> usize {
    2
}
fn default_jerlov() -> String {
    "III".to_string()
}
fn default_river_snap_km() -> f64 {
    2.0
}
fn default_river_profile() -> String {
    "tapered:3".to_string()
}
fn default_thin_depth() -> f64 {
    0.1 // `Hydrostatic3D::DEFAULT_MIN_COLUMN_DEPTH`
}
fn default_cliff_depth() -> f64 {
    20.0
}
fn default_land_elevation() -> f64 {
    5.0
}
fn default_interval_minutes() -> f64 {
    60.0
}

/// Whether `x` is positive (NaN is not).
fn positive(x: f64) -> bool {
    x > 0.0
}

/// Whether `x` is 0 or more (false for NaN).
fn non_negative(x: f64) -> bool {
    x >= 0.0
}

/// Polynomial orders the case layer accepts.
const ORDERS: std::ops::RangeInclusive<usize> = 1..=8;

impl Nesting {
    /// Check the section's values.
    fn validate(&self) -> Result<(), CaseError> {
        let invalid = |msg: &str| Err(CaseError::Invalid(format!("boundary.nesting.{msg}")));
        if !(non_negative(self.band_km) && self.band_km.is_finite()) {
            return invalid("band_km must be ≥ 0");
        }
        if !positive(self.band_minutes) {
            return invalid("band_minutes must be positive");
        }
        if !non_negative(self.blend_shore_depth_m) {
            return invalid("blend_shore_depth_m must be ≥ 0");
        }
        if !(self.transport_scaling >= 1.0 && self.transport_scaling.is_finite()) {
            return invalid("transport_scaling must be ≥ 1");
        }
        if !(0.0..=1.0).contains(&self.max_closed) {
            return invalid("max_closed must be in [0, 1]");
        }
        if !non_negative(self.ramp_hours) {
            return invalid("ramp_hours must be ≥ 0");
        }
        if self.level_m.is_some_and(|level| !level.is_finite()) {
            return invalid("level_m must be finite");
        }
        if !positive(self.atlas_coverage_m) {
            return invalid("atlas_coverage_m must be positive");
        }
        if self.atlas.is_none()
            && (self.correction != AtlasCorrection::None || self.gauge.is_some())
        {
            return Err(CaseError::Invalid(
                "boundary.nesting: correcting the parent's tide needs its tidal atlas (`atlas`)"
                    .into(),
            ));
        }
        validate_gauge("boundary.nesting", self.correction, self.gauge.as_ref())
    }
}

/// Check a tide correction of `section` (`boundary.atlas` or
/// `boundary.nesting`): `correction` or `gauge`, and the gauge's terms.
fn validate_gauge(
    section: &str,
    correction: AtlasCorrection,
    gauge: Option<&GaugeCorrection>,
) -> Result<(), CaseError> {
    let Some(gauge) = gauge else {
        return Ok(());
    };
    let invalid = |msg: String| Err(CaseError::Invalid(msg));
    if correction != AtlasCorrection::None {
        return invalid(format!(
            "{section}: a gauge correction or `correction`, not both"
        ));
    }
    if !positive(gauge.max_offset_m) {
        return invalid(format!("{section}.gauge.max_offset_m must be positive"));
    }
    for name in &gauge.gains {
        if canonical_name(name).is_none() {
            return invalid(format!(
                "{section}.gauge.gains: unknown constituent {name:?}"
            ));
        }
    }
    for name in &gauge.ratios {
        if !["P1", "K2", "N2", "Q1"].contains(&name.as_str()) {
            return invalid(format!(
                "{section}.gauge.ratios: {name:?} is not P1, K2, N2 or Q1"
            ));
        }
    }
    Ok(())
}

impl Case {
    /// Check what the types cannot: one choice where the schema offers
    /// several, positive sizes and times, known constituents.
    pub fn validate(&self) -> Result<(), CaseError> {
        let invalid = |msg: String| Err(CaseError::Invalid(msg));
        if !positive(self.run.duration_hours) {
            return invalid(format!(
                "run.duration_hours must be positive, not {}",
                self.run.duration_hours
            ));
        }
        self.clock()?;
        self.mesh.validate_shape("mesh")?;
        let m = &self.mesh;
        if let Some(o) = m.origin
            && !((-90.0..=90.0).contains(&o.lat) && o.lon.is_finite())
        {
            return invalid(format!("mesh.origin {o:?} is not on the Earth"));
        }
        let placed = self.placed();
        if let Some(p) = &m.patch {
            p.validate(placed)?;
        }
        let b = &self.bathymetry;
        match (&b.depth_m, &b.ramp, &b.raster) {
            (Some(d), None, None) if d.is_finite() => {}
            (Some(d), None, None) => return invalid(format!("bathymetry.depth_m is {d}")),
            (None, Some(r), None) => {
                if r.from_m == r.to_m {
                    return invalid("bathymetry.ramp needs from_m and to_m apart".into());
                }
            }
            (None, None, Some(r)) => {
                if let Some([w, s, e, n]) = r.crop
                    && !(w < e && s < n)
                {
                    return invalid(format!(
                        "bathymetry.raster.crop must be [west, south, east, north], not {:?}",
                        r.crop
                    ));
                }
                if !placed {
                    return invalid(
                        "bathymetry.raster needs a placed mesh: mesh.geographic, or mesh.origin"
                            .into(),
                    );
                }
                if !positive(r.land_elevation_m) {
                    return invalid(format!(
                        "bathymetry.raster.land_elevation_m must be positive, not {}",
                        r.land_elevation_m
                    ));
                }
                if r.kind == RasterKind::Topobathy && r.coastline.is_some() {
                    return invalid(
                        "bathymetry.raster.coastline is for a \"bathymetry\" raster; a \
                         \"topobathy\" raster has its own land"
                            .into(),
                    );
                }
                if r.kind == RasterKind::Bathymetry && r.fill_zero_holes {
                    return invalid(
                        "bathymetry.raster.fill_zero_holes is for a \"topobathy\" raster".into(),
                    );
                }
                match (r.kind, r.sea_datum) {
                    (RasterKind::Bathymetry, Some(_)) => {
                        return invalid(
                            "bathymetry.raster.sea_datum is for a \"topobathy\" raster; a \
                             \"bathymetry\" raster's depths are below mean sea level"
                                .into(),
                        );
                    }
                    (RasterKind::Topobathy, None) => {
                        return invalid(
                            "bathymetry.raster.sea_datum is needed: the level a \"topobathy\" \
                             raster's depths are below, \"mean_sea_level\", \"lowest_water\" (a \
                             chart datum at the lowest tide) or { below_mean_m = … }"
                                .into(),
                        );
                    }
                    (_, Some(SeaDatum::BelowMeanM(d))) if !(d.is_finite() && d >= 0.0) => {
                        return invalid(format!(
                            "bathymetry.raster.sea_datum.below_mean_m is how far the datum lies \
                             below mean sea level (m, ≥ 0), not {d}"
                        ));
                    }
                    _ => {}
                }
                if r.kind == RasterKind::Bathymetry && r.fine_land.is_some() {
                    return invalid(
                        "bathymetry.raster.fine_land is for a \"topobathy\" raster; a \
                         \"bathymetry\" raster takes its coast from `coastline`"
                            .into(),
                    );
                }
                if let Some(s) = &r.soundings {
                    if s.files.is_empty() {
                        return invalid("bathymetry.raster.soundings.files names no file".into());
                    }
                    if !positive(s.range_m) {
                        return invalid(format!(
                            "bathymetry.raster.soundings.range_m must be positive, not {}",
                            s.range_m
                        ));
                    }
                    if !positive(s.noise_m) {
                        return invalid(format!(
                            "bathymetry.raster.soundings.noise_m must be positive (a station \
                             is never exact), not {}",
                            s.noise_m
                        ));
                    }
                }
            }
            _ => {
                return invalid(
                    "[bathymetry] needs exactly one of `depth_m`, `ramp` and `raster`".into(),
                );
            }
        }
        if let Some(r) = b.smooth_rx0
            && !positive(r)
        {
            return invalid(format!("bathymetry.smooth_rx0 must be positive, not {r}"));
        }
        if b.rx0_min_depth_m < 0.0 {
            return invalid("bathymetry.rx0_min_depth_m must be ≥ 0".into());
        }
        if let Some(s) = b.slopes_3d_for(self.three_d.is_some()) {
            s.validate(s.thin_depth(self.three_d.as_ref()))?;
        }
        match b.water_levels_m {
            Some([low, high]) => {
                if !(low.is_finite() && high.is_finite() && low < high) {
                    return invalid(format!(
                        "bathymetry.water_levels_m must be [lowest, highest] (m above mean sea \
                         level), not [{low}, {high}]"
                    ));
                }
            }
            None => {
                let uses = b.uses_water_levels(self.three_d.is_some());
                if !uses.is_empty() && !self.boundaries.iter().any(BoundarySection::has_tide) {
                    return invalid(format!(
                        "bathymetry.water_levels_m = [lowest, highest] (m above mean sea level) \
                         is needed: bathymetry.{} make{} the bed for the lowest and the \
                         highest water, and no [[boundary]] has a tide to take them from \
                         (`tide`, `atlas` or `nesting.atlas`)",
                        uses.join(" and bathymetry."),
                        if uses.len() == 1 { "s" } else { "" }
                    ));
                }
            }
        }
        if let Some(a) = &self.atmosphere {
            if !self.placed() {
                return invalid(
                    "[atmosphere] needs a placed mesh: mesh.geographic, or mesh.origin".into(),
                );
            }
            if self.run.start.is_none() {
                return invalid(
                    "[atmosphere] needs run.start, the weather's instant of time 0".into(),
                );
            }
            if a.files.is_empty() {
                return invalid("atmosphere.files needs at least one file".into());
            }
            if !(non_negative(a.ramp_hours) && a.ramp_hours.is_finite()) {
                return invalid(format!(
                    "atmosphere.ramp_hours must be ≥ 0, not {}",
                    a.ramp_hours
                ));
            }
            if !a.wind && !a.pressure {
                return invalid(
                    "[atmosphere] with neither wind nor pressure forces nothing".into(),
                );
            }
        }
        let p = &self.physics;
        if !positive(p.gravity) {
            return invalid(format!(
                "physics.gravity must be positive, not {}",
                p.gravity
            ));
        }
        if p.viscosity_m2_s < 0.0 || p.smagorinsky < 0.0 {
            return invalid("physics.viscosity_m2_s and physics.smagorinsky must be ≥ 0".into());
        }
        match p.friction {
            Some(Friction::Manning(n)) if !positive(n) => {
                return invalid(format!(
                    "physics.friction.manning must be positive, not {n}"
                ));
            }
            Some(Friction::DragCoefficient(c)) if !positive(c) => {
                return invalid(format!(
                    "physics.friction.drag_coefficient must be positive, not {c}"
                ));
            }
            _ => {}
        }
        match p.coriolis {
            Some(Coriolis::Latitude(lat)) if !(-90.0..=90.0).contains(&lat) => {
                return invalid(format!(
                    "physics.coriolis.latitude must be in [-90, 90], not {lat}"
                ));
            }
            Some(Coriolis::BetaPlane) if !placed => {
                return invalid(
                    "physics.coriolis = \"beta_plane\" needs a placed mesh: mesh.geographic, \
                     or mesh.origin"
                        .into(),
                );
            }
            _ => {}
        }
        let mut tags = Vec::new();
        for b in &self.boundaries {
            if b.tag == SideTag::Wall {
                return invalid(
                    "[[boundary]] is for open boundaries; faces without one are walls already"
                        .into(),
                );
            }
            if tags.contains(&b.tag) {
                return invalid(format!("two [[boundary]] entries for tag {:?}", b.tag));
            }
            tags.push(b.tag);
            if let Some(run) = &b.run {
                let alone = b.still.is_none()
                    && b.tide.is_none()
                    && b.atlas.is_none()
                    && b.nesting.is_none()
                    && b.series.is_none();
                if !alone {
                    return invalid(format!(
                        "[[boundary]] {:?} needs exactly one of `still`, `tide`, `series`, \
                         `atlas`, `nesting` and `run`",
                        b.tag.name()
                    ));
                }
                run.validate()?;
                let first = self.boundaries.iter().find_map(|b| b.run.as_ref());
                if first != Some(run) {
                    return invalid(
                        "the [boundary.run] entries of a case must be the same: one parent run \
                         for every nested boundary"
                            .into(),
                    );
                }
                // A 3D run's band has one parent: its columns come from the
                // run at every open face, or from none
                if self.three_d.is_some() && self.boundaries.iter().any(|b| b.run.is_none()) {
                    return invalid(
                        "a 3D case nested in a run ([boundary.run]) nests every [[boundary]] \
                         in it: its band takes one parent's columns"
                            .into(),
                    );
                }
            }
            match (&b.still, &b.tide, &b.atlas, &b.nesting, &b.series) {
                _ if b.run.is_some() => {}
                (Some(_), None, None, None, None) => {}
                (None, None, None, None, Some(series)) => {
                    if !(series.ramp_hours >= 0.0 && series.ramp_hours.is_finite()) {
                        return invalid("boundary.series.ramp_hours must be ≥ 0".into());
                    }
                }
                (None, None, Some(atlas), None, None) => {
                    if !placed {
                        return invalid(format!(
                            "[[boundary]] {:?}: an atlas needs a placed mesh: mesh.geographic, \
                             or mesh.origin",
                            b.tag.name()
                        ));
                    }
                    if self.run.start.is_none() {
                        return invalid(format!(
                            "[[boundary]] {:?}: an atlas's phases are Greenwich lags, which \
                             need run.start",
                            b.tag.name()
                        ));
                    }
                    if !positive(atlas.coverage_m) {
                        return invalid("boundary.atlas.coverage_m must be positive".into());
                    }
                    if !(0.0..=1.0).contains(&atlas.max_closed) {
                        return invalid("boundary.atlas.max_closed must be in [0, 1]".into());
                    }
                    if let Some(r) = atlas.transport_scaling
                        && !positive(r)
                    {
                        return invalid("boundary.atlas.transport_scaling must be positive".into());
                    }
                    if atlas.ramp_hours < 0.0 {
                        return invalid("boundary.atlas.ramp_hours must be ≥ 0".into());
                    }
                    validate_gauge("boundary.atlas", atlas.correction, atlas.gauge.as_ref())?;
                }
                (None, None, None, Some(nesting), None) => {
                    if !placed {
                        return invalid(format!(
                            "[[boundary]] {:?}: nesting needs a placed mesh: mesh.geographic, \
                             or mesh.origin",
                            b.tag.name()
                        ));
                    }
                    if self.run.start.is_none() {
                        return invalid(format!(
                            "[[boundary]] {:?}: nesting needs run.start, the parent's instant \
                             of time 0",
                            b.tag.name()
                        ));
                    }
                    nesting.validate()?;
                }
                (None, Some(tide), None, None, None) => {
                    if tide.constituents.is_empty() {
                        return invalid("boundary.tide needs at least one constituent".into());
                    }
                    if tide.ramp_hours < 0.0 {
                        return invalid("boundary.tide.ramp_hours must be ≥ 0".into());
                    }
                    for c in &tide.constituents {
                        let known = canonical_name(&c.name).and_then(constituent_period);
                        if known.is_none() {
                            return invalid(format!("unknown tidal constituent {:?}", c.name));
                        }
                    }
                }
                _ => {
                    return invalid(format!(
                        "[[boundary]] {:?} needs exactly one of `still`, `tide`, `series`, \
                         `atlas`, `nesting` and `run`",
                        b.tag.name()
                    ));
                }
            }
            if let Some(f) = b.inverse_barometer {
                if !(0.0..=2.0).contains(&f) {
                    return invalid(format!(
                        "[[boundary]] {:?}: inverse_barometer is a fraction of the response, \
                         0–2, not {f}",
                        b.tag.name()
                    ));
                }
                if !self.atmosphere.as_ref().is_some_and(|a| a.pressure) {
                    return invalid(format!(
                        "[[boundary]] {:?}: inverse_barometer needs [atmosphere] with its \
                         pressure",
                        b.tag.name()
                    ));
                }
            }
        }
        if let Some(cfl) = self.numerics.cfl
            && !positive(cfl)
        {
            return invalid(format!("numerics.cfl must be positive, not {cfl}"));
        }
        if self.numerics.local_time_stepping_levels > Multirate::<StandardIntegrator>::MAX_LEVELS {
            return invalid(format!(
                "numerics.local_time_stepping_levels must be at most {}, not {}",
                Multirate::<StandardIntegrator>::MAX_LEVELS,
                self.numerics.local_time_stepping_levels
            ));
        }
        if let Some(dt) = self.numerics.dt_max_s
            && !positive(dt)
        {
            return invalid(format!("numerics.dt_max_s must be positive, not {dt}"));
        }
        let o = &self.output;
        if !positive(o.interval_minutes) {
            return invalid(format!(
                "output.interval_minutes must be positive, not {}",
                o.interval_minutes
            ));
        }
        if let Some(s) = o.station_interval_minutes {
            if !(positive(s) && s.is_finite()) {
                return invalid(format!(
                    "output.station_interval_minutes must be positive, not {s}"
                ));
            }
            let (fine, coarse) = (s.min(o.interval_minutes), s.max(o.interval_minutes));
            let ratio = coarse / fine;
            if (ratio - ratio.round()).abs() > 1e-9 * ratio {
                return invalid(format!(
                    "output.interval_minutes ({}) and station_interval_minutes ({s}): one \
                     must be a whole multiple of the other",
                    o.interval_minutes
                ));
            }
        }
        for (i, r) in o.regions.iter().enumerate() {
            let named = !r.name.is_empty()
                && r.name
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_');
            if !named || o.regions[..i].iter().any(|other| other.name == r.name) {
                return invalid(format!(
                    "output.region name {:?}: letters, digits, - and _, each name once",
                    r.name
                ));
            }
            let [w, s, e, n] = r.bbox;
            if !(w < e && s < n && (-90.0..=90.0).contains(&s) && (-90.0..=90.0).contains(&n)) {
                return invalid(format!(
                    "output.region {:?}: bbox must be [west, south, east, north], not {:?}",
                    r.name, r.bbox
                ));
            }
            if !placed {
                return invalid(format!(
                    "output.region {:?}: a bbox needs a placed mesh: mesh.geographic, or \
                     mesh.origin",
                    r.name
                ));
            }
            // Whole multiples: the fields' interval of the region's, every
            // region's of the finest region's (the steps land on that one),
            // and in 2D, where the steps land on the stations' records too,
            // the region's and the stations' of one another
            let whole = |coarse: f64, fine: f64| {
                let ratio = coarse / fine;
                ratio.round() >= 1.0 && (ratio - ratio.round()).abs() <= 1e-9 * ratio
            };
            let station = o.station_interval();
            let finest = o.frame_interval();
            if !(positive(r.interval_minutes)
                && r.interval_minutes.is_finite()
                && whole(o.interval_minutes, r.interval_minutes)
                && whole(r.interval_minutes, finest)
                && (self.three_d.is_some()
                    || whole(station, r.interval_minutes)
                    || whole(r.interval_minutes, station)))
            {
                return invalid(format!(
                    "output.region {:?}: output.interval_minutes ({}) must be a whole multiple \
                     of its interval_minutes ({}), that of the finest region's ({finest}), and \
                     in a 2D run its and the stations' ({station}) of one another",
                    r.name, o.interval_minutes, r.interval_minutes
                ));
            }
        }
        if o.netcdf && !cfg!(feature = "netcdf") {
            return invalid(
                "output.netcdf needs dgcom built with the `netcdf` feature (on by default)".into(),
            );
        }
        let mut names = Vec::new();
        for s in &o.stations {
            if names.contains(&&s.name) {
                return invalid(format!("two stations named {:?}", s.name));
            }
            names.push(&s.name);
            match (s.x_m, s.y_m, s.lon, s.lat) {
                (Some(_), Some(_), None, None) => {}
                (None, None, Some(_), Some(_)) if placed => {}
                (None, None, Some(_), Some(_)) => {
                    return invalid(format!(
                        "station {:?} is given by lon and lat, which needs a placed mesh: \
                         mesh.geographic, or mesh.origin",
                        s.name
                    ));
                }
                _ => {
                    return invalid(format!(
                        "station {:?} needs x_m and y_m, or lon and lat",
                        s.name
                    ));
                }
            }
            for (key, value) in [
                ("open_water_depth_m", s.open_water_depth_m),
                ("max_offset_m", s.max_offset_m),
            ] {
                if !(non_negative(value) && value.is_finite()) {
                    return invalid(format!(
                        "station {:?}: {key} must be ≥ 0, not {value}",
                        s.name
                    ));
                }
            }
            if s.gauge_parent.is_some() && s.gauge.is_none() {
                return invalid(format!(
                    "station {:?}: gauge_parent is the parent model at the station's gauge, \
                     which it does not have",
                    s.name
                ));
            }
            for (what, record) in [("gauge", &s.gauge), ("current", &s.current)] {
                if record.is_some() && self.run.start.is_none() {
                    return invalid(format!(
                        "station {:?}: a {what}'s record is in UTC, which needs run.start",
                        s.name
                    ));
                }
            }
        }
        if let Some(h) = o.spinup_hours
            && !(non_negative(h) && h.is_finite())
        {
            return invalid(format!("output.spinup_hours must be ≥ 0, not {h}"));
        }
        if let Some(d) = &self.three_d {
            d.validate()?;
            if d.equal_heights && !self.physics.wetting_drying {
                return invalid(
                    "[three_d] equal_heights needs [physics] wetting_drying (the mass flux's \
                     head is the wetting and drying kernel's)"
                        .into(),
                );
            }
            if self.physics.friction.is_some() {
                return invalid(
                    "[three_d] has its own bottom drag (three_d.bottom_roughness_m): drop \
                     physics.friction"
                        .into(),
                );
            }
            let nested = self
                .boundaries
                .iter()
                .filter(|b| b.nesting.is_some())
                .count();
            if nested > 0 && nested < self.boundaries.len() {
                return invalid(
                    "[three_d] nests all its open boundaries in one parent or none".into(),
                );
            }
            if nested > 1 {
                return invalid("[three_d] nests in one parent: one nested [[boundary]]".into());
            }
            let n = &self.numerics;
            if n.integrator != Integrator::default()
                || n.cfl.is_some()
                || n.dt_max_s.is_some()
                || n.local_time_stepping_levels > 0
            {
                return invalid(
                    "[numerics] steps a 2D run; a 3D run's steps are [three_d]'s (scheme, cfl, \
                     dt_max_s, levels_lts, barotropic_*)"
                        .into(),
                );
            }
            if nested == 0 && d.profile.is_empty() {
                return invalid(
                    "[three_d] without a nested parent needs `profile`, the initial T and S".into(),
                );
            }
            if o.vtk || o.netcdf {
                return invalid(
                    "[three_d] writes snapshots and stations; output.vtk and output.netcdf are \
                     2D only for now"
                        .into(),
                );
            }
        }
        if let Some(f) = &self.farm {
            f.validate(self.placed(), &o.regions)?;
        }
        if let Some(r) = &self.rivers {
            r.validate(self)?;
        }
        if let Some(p) = &self.particles {
            p.validate(self)?;
        }
        if let Some(r) = &self.restart {
            if let Some(h) = r.interval_hours
                && !(positive(h) && h.is_finite())
            {
                return invalid(format!("restart.interval_hours must be positive, not {h}"));
            }
            if self.waves.is_some() && (r.interval_hours.is_some() || r.from.is_some()) {
                return invalid(
                    "[restart] does not keep the waves' spectra: a run with [waves] cannot \
                     write or resume restarts yet"
                        .into(),
                );
            }
        }
        if let Some(w) = &self.waves {
            w.validate(self)?;
            if let Some(m) = &w.mesh {
                m.validate_shape("waves.mesh")?;
                if m.patch.is_some() || self.mesh.patch.is_some() {
                    return invalid(
                        "a patch cuts the run's mesh only: [mesh.patch] with a [waves.mesh] of \
                         their own is not supported, and waves.mesh takes no patch"
                            .into(),
                    );
                }
            }
        }
        // Last, so that a build without NetCDF still checks the rest
        if self.waves.as_ref().is_some_and(|w| w.spectra.is_some()) && !cfg!(feature = "netcdf") {
            return invalid(
                "[waves.spectra] needs dgcom built with the `netcdf` feature (on by default)"
                    .into(),
            );
        }
        if self.atmosphere.is_some() && !cfg!(feature = "netcdf") {
            return invalid(
                "[atmosphere] needs dgcom built with the `netcdf` feature (on by default)".into(),
            );
        }
        if self.rivers.is_some() && !cfg!(feature = "netcdf") {
            return invalid(
                "[rivers] needs dgcom built with the `netcdf` feature (on by default)".into(),
            );
        }
        Ok(())
    }

    /// Whether the mesh is placed on the Earth (`mesh.geographic` or
    /// `mesh.origin`).
    pub fn placed(&self) -> bool {
        self.mesh.geographic.is_some() || self.mesh.origin.is_some()
    }

    /// The centre of the projection that places the mesh (at x = y = 0), if
    /// it is placed.
    pub fn projection_center(&self) -> Option<GeoPoint> {
        match (&self.mesh.geographic, self.mesh.origin) {
            (Some(g), _) => Some(g.center()),
            (None, origin) => origin,
        }
    }

    /// The Coriolis term of `physics.coriolis`, if the case has one: the 2D
    /// and 3D runs both take it from here. A β-plane is about the projection
    /// centre's latitude, which lies at y = 0.
    pub fn coriolis_source(&self) -> Option<CoriolisSource2D> {
        Some(match self.physics.coriolis? {
            Coriolis::FPlane(f) => CoriolisSource2D::f_plane(f),
            Coriolis::Latitude(lat) => CoriolisSource2D::f_plane(coriolis_parameter(lat)),
            Coriolis::BetaPlane => {
                let center = self.projection_center().expect("validated: placed");
                CoriolisSource2D::beta_plane_at_latitude(center.lat, 0.0)
            }
        })
    }

    /// The projection that places the mesh, if it is placed.
    pub fn projection(&self) -> Option<LocalProjection> {
        self.projection_center()
            .map(|c| LocalProjection::new(c.lat, c.lon))
    }

    /// This case with every default stated, as `case.resolved.toml` records
    /// it: the CFL numbers computed from the order and steppers. It runs
    /// again as written: a 3D run's steps are `[three_d]`'s, so it has no
    /// `[numerics]`.
    pub fn resolved(&self) -> Self {
        let mut case = self.clone();
        match &mut case.three_d {
            Some(d) => {
                d.cfl = Some(d.cfl());
                case.numerics = NumericsSection::default();
            }
            None => case.numerics.cfl = Some(self.numerics.cfl_at(self.mesh.order)),
        }
        case
    }

    /// How the case nests in another dgcom run, if it does: a patch in its
    /// whole run (`mesh.patch.whole_run`, every open face), else the
    /// `[boundary.run]` entries (their tags).
    pub fn run_nesting(&self) -> Option<RunNesting> {
        if let Some(patch) = &self.mesh.patch
            && let Some(file) = &patch.whole_run
        {
            return Some(RunNesting {
                file: file.clone(),
                band_km: patch.band_km,
                band_minutes: patch.band_minutes,
                transport_scaling: 1.0,
                max_gap_km: 0.0,
                ramp_hours: 0.0,
                from_run: false,
                tags: None,
            });
        }
        let run = self.boundaries.iter().find_map(|b| b.run.as_ref())?;
        Some(RunNesting {
            file: run.file.clone(),
            band_km: run.band_km,
            band_minutes: run.band_minutes,
            transport_scaling: run.transport_scaling,
            max_gap_km: run.max_gap_km,
            ramp_hours: run.ramp(),
            from_run: run.start == RunStart::Run,
            tags: Some(
                self.boundaries
                    .iter()
                    .filter(|b| b.run.is_some())
                    .map(|b| b.tag)
                    .collect(),
            ),
        })
    }

    /// When the gauge scores start (hours): `output.spinup_hours`, else the
    /// longest ramp of the open boundaries and the atmosphere.
    pub fn spinup_hours(&self) -> f64 {
        self.output.spinup_hours.unwrap_or_else(|| {
            let boundaries = self.boundaries.iter().filter_map(|b| {
                b.tide
                    .as_ref()
                    .map(|t| t.ramp_hours)
                    .or(b.atlas.as_ref().map(|a| a.ramp_hours))
                    .or(b.nesting.as_ref().map(|n| n.ramp_hours))
                    .or(b.series.as_ref().map(|s| s.ramp_hours))
                    .or(b.run.as_ref().map(|r| r.ramp()))
            });
            let atmosphere = self.atmosphere.as_ref().map(|a| a.ramp_hours);
            boundaries.chain(atmosphere).fold(0.0, f64::max)
        })
    }

    /// The last time the run reads its forcing (s): the end, and for a 3D
    /// run a third of its longest step past it (a 3D step's barotropic pass
    /// reads `ModeSplitIntegrator::FORCING_REACH` of the step).
    pub fn forcing_end_s(&self) -> f64 {
        let t_end = 3600.0 * self.run.duration_hours;
        match &self.three_d {
            Some(d) => t_end + (crate::time::ModeSplitIntegrator::FORCING_REACH - 1.0) * d.dt_max_s,
            None => t_end,
        }
    }

    /// The run's clock, from `run.start`.
    pub fn clock(&self) -> Result<Option<ModelClock>, CaseError> {
        self.run
            .start
            .as_deref()
            .map(|s| {
                ModelClock::parse(s)
                    .map_err(|e| CaseError::Invalid(format!("run.start {s:?}: {e}")))
            })
            .transpose()
    }
}
