//! dg-viz: a 3D view of a dgcom simulation while it runs.
//!
//! The solver runs on its own thread ([`solver`]) and sends a snapshot of η and the
//! depth-averaged current every `--interval` seconds of model time; the viewer plays
//! them back ([`playback`]) as the water surface over the bed ([`surface`]), coloured by
//! current speed or elevation, with depth contours on the bed ([`contours`]), current
//! arrows ([`arrows`]), the land and sea around a domain on a real coast ([`terrain`]),
//! the farm's net cages riding the surface ([`cages`]) and particles released from
//! the cages, tracked with the flow ([`particles`]). R switches to the photo view
//! ([`photo`]): the sea as a camera would see it, wind waves riding the model's
//! current, the sky and the sun reflected in them, the bed through the water.
//!
//! Scenarios ([`scenario`]): the farm fjord of `examples/local_time_stepping_farm.rs`,
//! Frøya–Smøla–Hitra on the coastline mesh with NorKyst-800 boundary tides, as
//! `examples/froya_real_data.rs` runs it (its data files in `../data/`), or the
//! stratified farm channel of `examples/farm_3d.rs` or the farm fjord in 3D: there
//! the water shows the depth-mean current or any σ-layer's ([`layers`]), a sheet
//! at the strongest stratification of every column shows the pycnocline, halocline or thermocline ([`stratification`]), and lice larvae, faeces
//! and feed are tracked in 3D ([`cloud_3d`]). A 3D run's water can be coloured by
//! the salinity or temperature of any layer, and a case's rivers are marked where
//! their water enters ([`rivers`]): a river's fresh water mixing into the sea.
//!
//! ```bash
//! cd viz && cargo run --release -- [options]
//! ```
//!
//! Without options (or with `--menu`) the viewer opens its start menu ([`menu`]): the
//! scenarios to run and the saved runs under `../output` to replay, with the common
//! options (`--menu --screenshot PATH` saves the menu's window and ends; `--menu
//! --script FILE` presses keys and saves the window as [`script`] says). The menu, a
//! run being built and the run are screens of one window ([`screen`]): M in the
//! viewer (Run → Back to the list of runs) stops the run and shows the list again,
//! Run → Restart builds the run anew, and a snapshot file or a folder of VTU frames
//! dropped on the window replays it. A run started from the command line comes back
//! to the menu the same way.
//!
//! Options (defaults in brackets):
//! - `--scenario fjord|fjord3d|froya|channel` [fjord, given any other option]. Frøya reads
//!   `../data/froya_coast.msh` (from `scripts/gmsh_coastline_mesh.py`),
//!   `../data/froya_topobathy.tif` and `../data/froya_boundary_tides.txt`;
//!   the close-up (F) is the Mausund tide gauge, and it has no cages or particles.
//!   Its run is ≈ 30× faster than real time on 12 threads, so play it back at
//!   `--rate 30` or below to keep up with the solver.
//!   The channel runs in 3D, from rest with the tide ramped up over an hour; its
//!   particles start at once, three kinds per cage. `fjord3d` runs the fjord farm in
//!   3D the same way: its M2 through the open boundary, a brackish surface layer and a
//!   summer thermocline, T and S relaxing to them along the open boundary.
//! - `--replay FILE|DIR` play back a run instead of running the solver ([`replay`]),
//!   shown linear in time between its frames; the rate defaults to an hour per
//!   second, and the status shows the run's UTC date when the run has a clock.
//!   - A snapshot file (`froya_real_data snapshot_minutes=N` writes
//!     `<output>/froya.dgsnap`) carries its mesh and bed: no scenario is built, and
//!     the close-up is its first station. Its frames are read as they are shown, so
//!     a run of any length (15 days of 10-minute frames are ≈ 3 GB at Frøya) plays
//!     and seeks without `--memory`, and the trace has every frame.
//!   - A directory of VTU frames, the `froya_NNNN.vtu` of `examples/froya_real_data.rs`
//!     with `mesh=data/froya_coast.msh`, e.g. `--replay ../output/froya_15d_k1o1`. The
//!     scenario (Frøya unless `--scenario` says otherwise) must be built as the run
//!     was: the frames' nodes and bed are checked against it. Frames are read in
//!     parallel on `--threads`; the clock comes from the run's `run.log`.
//! - `--save-snapshot FILE` write the snapshots shown to a snapshot file (with the
//!   mesh, bed, cages and, in 3D, the σ-grid and u, v, T on every level): a live run as
//!   it runs, or the frames of a `--replay` as they are read (a tenth of VTU frames'
//!   size). `--replay FILE` replays it later without the scenario's data.
//! - `--terrain FILE[,FILE...]|none` elevation models (longitude/latitude GeoTIFFs of
//!   bed elevations with land heights, `scripts/kartverket_topobathy.sh`) drawn around
//!   and under the domain ([`terrain`]): the land, and the sea bed beyond the model
//!   under a still sea. The first is the base, the others finer patches over it (the
//!   1 m level around a farm, e.g. `../data/kattholmen_topobathy_2m.tif`). Only for a
//!   domain on a real coast, placed by its projection (Frøya, or a snapshot file with
//!   `projection=` metadata) [`../data/froya_topobathy.tif` if present]. `--terrain-margin F` how far around the mesh, in mesh extents [0.25];
//!   `--origin LAT,LON` the point the mesh's local projection is about, for snapshot
//!   files written before they carried it (`froya_real_data`: its `bbox=` centre,
//!   63.8,8.6 by default)
//! - `--site FILE` a fish farm site (`scripts/fiskeridir_site.sh`, e.g.
//!   `../data/sites/14042.txt`) on the map ([`site`]): its frame, moorings, feed raft
//!   and cages, the cages dragging on the flow of a live run. Repeat it for more sites;
//!   the close-up (F) then frames the first. Needs the domain's projection, as
//!   `--terrain` does
//! - `--station NAME` the station of a replayed run that is its point of interest (the
//!   close-up and the trace) [the first]
//! - `--pin X,Y` pin the point at mesh coordinates X, Y (km) at the start, as a click
//!   on it does ([`inspect`]: hover any point for its readout, click to pin one, Esc
//!   to let go)
//! - `--pen X,Y` the net pen of a 3D replay with cages whose water the pen panel
//!   shows (E, under the trace; [`pen`]): the cage nearest mesh coordinates X, Y (km)
//!   [the point of interest's, e.g. `--station pen`]; `--pen-open FILE` the same case
//!   run without the farm (`farm.drag_share = 0`), its water beside the pen's
//! - `--place NAME,X,Y` a named place the number keys frame (1 to 9, in the order:
//!   the run's stations, the `--site`s, then these), at mesh coordinates X, Y in km
//!   as the solver's logs print them; repeat it for more
//! - `--gauge FILE` a tide-gauge record (`scripts/kartverket_gauge.sh` format, e.g.
//!   `../data/tide_gauges/mausund_obs.txt`) drawn against the model's surface at the
//!   close-up point in the trace (top right, G; [`trace`]); it needs the run's clock,
//!   so a replay's or a `--start`-dated run's
//! - `--sigma N` σ-levels of a 3D run [16; 12 for `fjord3d`]; `--start TIME` the UTC
//!   instant of model time 0, for the larvae's daylight [2025-06-15T00:00:00Z]; `--lice
//!   ladim|johnsen|passive` the larvae's behaviour (`dgcom::particles::SalmonLice`)
//!   [ladim]; `--sheet density|salinity|temperature|off` what the stratification
//!   sheet follows at the start ([`stratification`]) [density]; `--layer
//!   mean|surface|bed|N` the current the water shows at the start (N: σ-layer from the
//!   bed, 0) [mean]
//! - `--mesh PATH` Gmsh mesh [`../tests/data/gmsh/fjord_farm.msh`; for `fjord3d`
//!   `fjord_farm_3d.msh`, 40 m quads at the farm; or Frøya's]
//! - `--order N` polynomial order [2; 1 for `fjord3d`]; `--levels N` local time
//!   stepping levels, 0 for global SSP-RK3 (2D only) [8]
//! - `--hours H` model hours to run [25]; `--interval S` model seconds between
//!   snapshots [60]; `--threads N` solver threads [all but two cores]
//! - `--memory MB` snapshots kept, oldest dropped first (a live run, or VTU frames)
//!   [2048]
//! - `--rate R` model seconds shown per second [60; 3600 in a replay]
//! - `--vz Z` vertical exaggeration [3]; `--scale-max V` fix the top of the starting
//!   colouring's scale (m/s for the speed, m for η's half-width and H_s, s for T_p)
//!   instead of letting it follow the field in round steps
//! - `--colour speed|elevation|hs|tp|dissipation|salinity|temperature` what the
//!   water's colour shows at the start (C cycles it; hs, tp and dissipation are a
//!   run's waves: a snapshot file of a coupled wave run, `froya_real_data
//!   wave_coupling=`; salinity and temperature a 3D run's, of the shown layer or the
//!   depth mean: a river's fresh water mixing into the sea) [speed]. `--range LO,HI`
//!   fix both ends of a starting salinity's or temperature's scale instead of
//!   letting them follow the field's range
//! - `--water-alpha A` opacity of the translucent water, 0.05–0.95 [0.4]; lower shows
//!   more of the bed (its depth scale is in the legend), higher more of the colouring
//! - `--mesh-of FILE` the mesh of another run's snapshot file drawn over this run's
//!   (X shows the mesh: the elements' edges on the water, [`mesh_lines`]), in orange,
//!   each placed through its own projection: the parent run of a nested box
//!   (`[boundary.run]`) under the box's own mesh, to compare their coasts and their
//!   resolution where the box's faces lie. The mesh is then shown from the start
//! - `--ramp S` seconds over which the tide ramps up from rest; 0 switches it on at
//!   once, and the start-up surge then leaves a drag wake at the farm that outlasts
//!   the tidal current there [3600]
//! - `--drag on|off` whether the nets drag on the flow (drawn either way) [on]
//! - `--particles N` particles released in each cage every `--release S` model seconds
//!   [20, 60] (in 3D, of each kind); 0 for none. `--kh K` horizontal diffusivity of
//!   their random walk (m²/s) [0.1]
//! - `--view farm|domain|N` starting framing: the close-up (the farm, or the gauge),
//!   the whole domain, or the Nth named place (its number key) [farm]
//! - `--eye X,Y,HEIGHT,BEARING,TILT` start from a photographer's view instead: standing
//!   over mesh point X, Y (km), HEIGHT m above mean sea level, looking toward the
//!   compass BEARING and TILT degrees down (the photo view's status prints the view's
//!   own; with `--vz 1` the heights are true)
//! - `--minimap on|off` the map of the whole domain in a corner ([`minimap`]) [on]
//! - `--photo on|off` start in the photo view [off]; `--wind SPEED,FROM` its wind, in
//!   m/s at 10 m and the compass degrees it blows from [6,225]; `--fetch KM` the open
//!   water upwind of the view, which sets how developed its sea is [10]
//! - `--show keys|run|view|colour|overlays|photo|help` open the keys' help or a menu
//!   of the menu bar at the start ([`menubar`]), e.g. for a `--screenshot`
//! - `--frame-times N` time N frames once the shown time reaches `--at` (as a
//!   screenshot waits), without vsync, print the frame times' mean, median and 95th
//!   percentile, and end: the cost of a view (the minimap, the photo view) on this
//!   machine's GPU
//! - `--screenshot PATH` save a frame once the shown time reaches `--at S` (model
//!   seconds; default the end of the run) and quit: for checking a change headlessly.
//! - `--record DIR` render a video's frames to `DIR/frame_NNNNN.png` on a fixed clock
//!   and quit ([`record`]): `--camera FILE` the camera path (keys of video time,
//!   model time and view; without it the view stays and the model time runs from
//!   `--at` at `--rate`), `--fps N` [30], `--ui off|legend|on` [legend], `--size WxH`
//!   the frames' pixels [1920x1080]. `ffmpeg -framerate 30 -i DIR/frame_%05d.png …`
//!   makes the video.
//!
//! The menu bar along the top ([`menubar`]) does by mouse what the keys do, F1 (or H,
//! or ?) lists the keys with what each shows now; both read one table of actions
//! ([`actions`]).

mod actions;
mod arrows;
mod cages;
mod camera;
mod cloud_3d;
mod colormap;
mod contours;
mod field;
mod hud;
mod inspect;
mod layers;
mod loading;
mod menu;
mod menubar;
mod mesh_lines;
mod minimap;
mod particles;
mod pen;
mod photo;
mod playback;
mod plot;
mod record;
mod replay;
mod rivers;
mod scenario;
mod screen;
mod script;
mod site;
mod solver;
mod stratification;
mod surface;
mod terrain;
mod trace;

/// The viewer's font: Fira Mono (SIL Open Font License 1.1, `assets/fonts/OFL.txt`),
/// whole, where Bevy bundles a subset without Norwegian letters.
const FONT: &[u8] = include_bytes!("../assets/fonts/FiraMono-Regular.ttf");

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use bevy::camera::visibility::RenderLayers;
use bevy::prelude::*;
use bevy::render::view::screenshot::{Screenshot, ScreenshotCaptured, save_to_disk};
use dgcom::mesh::PointLocator2D;
use dgcom::time::ModelClock;

use arrows::{Arrows, ArrowsPlugin};
use cages::{CageLayout, CagesPlugin};
use camera::{CameraPlugin, OrbitCamera, Views};
use contours::ContoursPlugin;
use field::{Field, Frame, Nodes, Probe, ShownLayer};
use hud::{HudPlugin, RunClock, Title};
use layers::{LayersPlugin, Levels};
use loading::LoadingPlugin;
use particles::{Lice, ParticleConfig, ParticlesPlugin, Periodic};
use photo::{Photo, PhotoPlugin};
use playback::{Playback, PlaybackPlugin, SolverChannel, SolverState, Source};
use replay::Replay;
use scenario::Scenario;
use screen::{RUN, RunResources, Screen, ScreenPlugin, Viewing};
use site::{SiteDrawing, SitePlugin, Sites};
use solver::SolverConfig;
use stratification::{SheetShows, Stratification, StratificationPlugin};
use surface::{ColourBy, Colouring, SurfacePlugin, WaterOpacity};
use terrain::{Terrain, TerrainPlugin};
use trace::{Trace, TracePlugin};

struct Args {
    scenario: Option<String>,
    replay: Option<PathBuf>,
    save_snapshot: Option<PathBuf>,
    gauge: Option<PathBuf>,
    terrain: Option<String>,
    terrain_margin: f64,
    sites: Vec<PathBuf>,
    /// Named places (`--place NAME,X_KM,Y_KM`), in mesh metres
    places: Vec<(String, [f64; 2])>,
    /// A point pinned at the start (`--pin X_KM,Y_KM`), in mesh metres
    pin: Option<[f64; 2]>,
    /// `--pen X_KM,Y_KM`: the pen nearest it, in mesh metres
    pen: Option<[f64; 2]>,
    /// `--pen-open FILE`: the same run without the farm
    pen_open: Option<PathBuf>,
    /// `--mesh-of FILE`: another run's snapshot file, its mesh drawn with this run's
    mesh_of: Option<PathBuf>,
    /// `--station NAME`: the station that is the point of interest
    station: Option<String>,
    origin: Option<String>,
    mesh: Option<PathBuf>,
    /// `--order`, `--sigma`: else the scenario's defaults
    order: Option<usize>,
    levels: usize,
    hours: f64,
    interval: f64,
    threads: usize,
    memory_mb: usize,
    rate: Option<f64>,
    vz: f32,
    scale_max: Option<f32>,
    range: Option<[f32; 2]>,
    colour: ColourBy,
    water_alpha: f32,
    drag: bool,
    ramp: Option<f64>,
    particles: ParticleConfig,
    view: String,
    screenshot: Option<String>,
    at: Option<f64>,
    /// `--frame-times N`: time N frames without vsync, print them and end
    frame_times: Option<usize>,
    sigma: Option<usize>,
    start: String,
    sheet: SheetShows,
    layer: String,
    photo: Photo,
    minimap: bool,
    /// `--show`: the help or a menu open at the start
    show: actions::Shown,
    /// `--eye`: mesh point (m), height (m), bearing and tilt (degrees)
    eye: Option<([f64; 2], f32, f32, f32)>,
    /// `--record DIR`: a video's frames ([`record`])
    record: Option<PathBuf>,
    camera: Option<PathBuf>,
    fps: f64,
    ui: record::Ui,
    /// `--size WxH`: the recorded frames' pixels
    size: (u32, u32),
}

impl Args {
    /// The options `given` (the command line's, or the menu's for a run it starts).
    fn parse(given: &[String]) -> Result<Self, String> {
        let mut args = Self {
            scenario: None,
            replay: None,
            save_snapshot: None,
            gauge: None,
            terrain: None,
            terrain_margin: 0.25,
            sites: Vec::new(),
            places: Vec::new(),
            pin: None,
            pen: None,
            pen_open: None,
            mesh_of: None,
            station: None,
            origin: None,
            mesh: None,
            order: None,
            levels: 8,
            hours: 25.0,
            interval: 60.0,
            threads: std::thread::available_parallelism()
                .map_or(1, |n| n.get().saturating_sub(2).max(1)),
            memory_mb: 2048,
            rate: None,
            vz: 3.0,
            scale_max: None,
            range: None,
            colour: ColourBy::Speed,
            water_alpha: WaterOpacity::default().0,
            drag: true,
            ramp: None,
            particles: ParticleConfig {
                per_release: 20,
                release_every: 60.0,
                kh: 0.1,
                lice: Lice::Ladim,
            },
            view: "farm".into(),
            screenshot: None,
            at: None,
            frame_times: None,
            record: None,
            camera: None,
            fps: 30.0,
            ui: record::Ui::Legend,
            size: (1920, 1080),
            sigma: None,
            start: "2025-06-15T00:00:00Z".into(),
            sheet: SheetShows::Density,
            layer: "mean".into(),
            minimap: true,
            show: actions::Shown::default(),
            photo: Photo {
                on: false,
                wind_speed: 6.0,
                wind_from: 225.0,
                fetch: 10e3,
                place: None,
            },
            eye: None,
        };
        let mut it = given.iter().cloned();
        while let Some(flag) = it.next() {
            let value = it.next().ok_or_else(|| format!("{flag} needs a value"))?;
            match flag.as_str() {
                "--scenario" => args.scenario = Some(value),
                "--replay" => args.replay = Some(value.into()),
                "--gauge" => args.gauge = Some(value.into()),
                "--terrain" => args.terrain = Some(value),
                "--terrain-margin" => args.terrain_margin = num(&flag, &value)?,
                "--site" => args.sites.push(value.into()),
                "--place" => args.places.push(place(&value)?),
                "--station" => args.station = Some(value),
                "--pin" => {
                    let (_, at) = place(&format!("pin,{value}"))
                        .map_err(|_| format!("--pin takes X,Y (km), not {value}"))?;
                    args.pin = Some(at);
                }
                "--pen" => {
                    let (_, at) = place(&format!("pen,{value}"))
                        .map_err(|_| format!("--pen takes X,Y (km), not {value}"))?;
                    args.pen = Some(at);
                }
                "--pen-open" => args.pen_open = Some(value.into()),
                "--mesh-of" => args.mesh_of = Some(value.into()),
                "--origin" => args.origin = Some(value),
                "--save-snapshot" => args.save_snapshot = Some(value.into()),
                "--mesh" => args.mesh = Some(value.into()),
                "--order" => args.order = Some(num(&flag, &value)?),
                "--levels" => args.levels = num(&flag, &value)?,
                "--hours" => args.hours = num(&flag, &value)?,
                "--interval" => args.interval = num(&flag, &value)?,
                "--threads" => args.threads = num(&flag, &value)?,
                "--memory" => args.memory_mb = num(&flag, &value)?,
                "--rate" => args.rate = Some(num(&flag, &value)?),
                "--vz" => args.vz = num(&flag, &value)?,
                "--colour" | "--color" => {
                    args.colour = ColourBy::parse(&value).ok_or_else(|| {
                        format!(
                            "--colour takes speed, elevation, hs, tp, dissipation, salinity                              or temperature, not {value}"
                        )
                    })?;
                }
                "--scale-max" => args.scale_max = Some(num(&flag, &value)?),
                "--range" => {
                    let ends: Vec<f32> = value
                        .split(',')
                        .map(|v| num(&flag, v.trim()))
                        .collect::<Result<_, _>>()?;
                    match ends.as_slice() {
                        &[lo, hi] if lo < hi => args.range = Some([lo, hi]),
                        _ => return Err(format!("--range takes LO,HI with LO < HI, not {value}")),
                    }
                }
                "--water-alpha" => {
                    args.water_alpha = num(&flag, &value)?;
                    if !(0.0..=1.0).contains(&args.water_alpha) {
                        return Err(format!("--water-alpha takes 0 to 1, not {value}"));
                    }
                }
                "--ramp" => args.ramp = Some(num(&flag, &value)?),
                "--drag" => {
                    args.drag = match value.as_str() {
                        "on" => true,
                        "off" => false,
                        _ => return Err(format!("--drag takes on or off, not {value}")),
                    }
                }
                "--particles" => args.particles.per_release = num(&flag, &value)?,
                "--release" => args.particles.release_every = num(&flag, &value)?,
                "--kh" => args.particles.kh = num(&flag, &value)?,
                "--lice" => {
                    args.particles.lice = match value.as_str() {
                        "ladim" => Lice::Ladim,
                        "johnsen" => Lice::Johnsen,
                        "passive" => Lice::Passive,
                        _ => {
                            return Err(format!(
                                "--lice takes ladim, johnsen or passive, not {value}"
                            ));
                        }
                    }
                }
                "--sigma" => args.sigma = Some(num(&flag, &value)?),
                "--start" => args.start = value,
                "--sheet" => {
                    args.sheet = match value.as_str() {
                        "density" => SheetShows::Density,
                        "salinity" => SheetShows::Salinity,
                        "temperature" => SheetShows::Temperature,
                        "off" => SheetShows::Off,
                        _ => {
                            return Err(format!(
                                "--sheet takes density, salinity, temperature or off, not {value}"
                            ));
                        }
                    }
                }
                "--layer" => args.layer = value,
                "--minimap" => {
                    args.minimap = match value.as_str() {
                        "on" => true,
                        "off" => false,
                        _ => return Err(format!("--minimap takes on or off, not {value}")),
                    }
                }
                "--photo" => {
                    args.photo.on = match value.as_str() {
                        "on" => true,
                        "off" => false,
                        _ => return Err(format!("--photo takes on or off, not {value}")),
                    }
                }
                "--wind" => {
                    let bad = || format!("--wind takes SPEED,FROM (m/s, degrees), not {value}");
                    let (speed, from) = value.split_once(',').ok_or_else(bad)?;
                    args.photo.wind_speed = speed.trim().parse().map_err(|_| bad())?;
                    args.photo.wind_from = from.trim().parse().map_err(|_| bad())?;
                    if args.photo.wind_speed < 0.0 {
                        return Err(bad());
                    }
                }
                "--show" => {
                    args.show = actions::Shown::parse(&value).ok_or_else(|| {
                        format!(
                            "--show takes keys, run, view, colour, overlays, photo or help, \
                             not {value}"
                        )
                    })?;
                }
                "--eye" => args.eye = Some(eye(&value)?),
                "--fetch" => args.photo.fetch = 1e3 * num::<f32>(&flag, &value)?,
                "--view" => args.view = value,
                "--screenshot" => args.screenshot = Some(value),
                "--at" => args.at = Some(num(&flag, &value)?),
                "--frame-times" => args.frame_times = Some(num(&flag, &value)?),
                "--record" => args.record = Some(value.into()),
                "--camera" => args.camera = Some(value.into()),
                "--fps" => {
                    args.fps = num(&flag, &value)?;
                    if args.fps.is_nan() || args.fps <= 0.0 {
                        return Err(format!("--fps takes a positive number, not {value}"));
                    }
                }
                "--ui" => args.ui = value.parse()?,
                "--size" => {
                    let bad = || format!("--size takes WxH in pixels, not {value}");
                    let (w, h) = value.split_once('x').ok_or_else(bad)?;
                    args.size = (w.parse().map_err(|_| bad())?, h.parse().map_err(|_| bad())?);
                }
                _ => {
                    return Err(format!(
                        "unknown option {flag} (see the docs at the top of viz/src/main.rs)"
                    ));
                }
            }
        }
        Ok(args)
    }
}

fn num<T: std::str::FromStr>(flag: &str, value: &str) -> Result<T, String> {
    value
        .parse()
        .map_err(|_| format!("bad value for {flag}: {value}"))
}

/// Why a run could not be built or started, and the exit code it gives on the
/// command line (2 for a bad option, 1 for a file that cannot be read or written).
#[derive(Debug)]
pub struct Failed {
    pub message: String,
    pub code: u8,
}

fn fail(code: u8, message: impl Into<String>) -> Failed {
    Failed {
        message: message.into(),
        code,
    }
}

/// `--screenshot`: the frame to save, how many frames since the shown time reached it,
/// and whether the file is written.
#[derive(Resource)]
struct Capture {
    path: Option<String>,
    at: f64,
    frames: Option<u32>,
    /// When the shown time reached `at`
    reached: Option<std::time::Instant>,
    requested: bool,
    saved: bool,
}

/// `X,Y,HEIGHT,BEARING,TILT` (X, Y in km of mesh coordinates) as a photographer's view.
fn eye(value: &str) -> Result<([f64; 2], f32, f32, f32), String> {
    let bad = || format!("--eye takes X,Y,HEIGHT,BEARING,TILT (km, km, m, °, °), not {value}");
    let parts: Vec<f64> = value
        .split(',')
        .map(|s| s.trim().parse().map_err(|_| bad()))
        .collect::<Result<_, _>>()?;
    match parts[..] {
        [x, y, height, bearing, tilt] => Ok((
            [1e3 * x, 1e3 * y],
            height as f32,
            bearing as f32,
            tilt as f32,
        )),
        _ => Err(bad()),
    }
}

/// `NAME,X,Y` (X, Y in km of mesh coordinates) as a named place in metres.
fn place(value: &str) -> Result<(String, [f64; 2]), String> {
    let bad = || format!("--place takes NAME,X,Y (km), not {value}");
    let mut parts = value.rsplitn(3, ',');
    let y: f64 = parts
        .next()
        .and_then(|s| s.trim().parse().ok())
        .ok_or_else(bad)?;
    let x: f64 = parts
        .next()
        .and_then(|s| s.trim().parse().ok())
        .ok_or_else(bad)?;
    let name = parts
        .next()
        .map(str::trim)
        .filter(|n| !n.is_empty())
        .ok_or_else(bad)?;
    Ok((name.to_string(), [1e3 * x, 1e3 * y]))
}

/// Fira Mono in full in place of Bevy's default subset, which has no ø, æ, å.
fn install_font(app: &mut App) {
    app.world_mut()
        .resource_mut::<Assets<Font>>()
        .insert(AssetId::default(), Font::from_bytes(FONT.to_vec()))
        .expect("the default font's handle");
}

/// The options a run was started with, for Run → Restart.
#[derive(Resource)]
pub struct RunArgs(pub Vec<String>);

/// A run, built ([`Run::build`], which may take a while and runs off the main thread
/// from the menu) and not yet shown: everything the viewer's plugins read, and what
/// feeds them, started by [`Run::start`].
pub struct Run {
    given: Vec<String>,
    args: Args,
    scenario: Scenario,
    replay: Option<Replay>,
    frame: Frame,
    nodes: Nodes,
    cages: CageLayout,
    river_marks: rivers::RiverMarks,
    mesh_lines: mesh_lines::MeshLines,
    arrows: Arrows,
    views: Views,
    start: OrbitCamera,
    shown: ShownLayer,
    periodic: Periodic,
    levels: Option<Levels>,
    trace: Trace,
    /// The pen panel's, for a 3D replay of a snapshot file with cages
    pen: Option<pen::Pen>,
    inspector: inspect::Inspector,
    terrain: Option<Terrain>,
    sites: Option<Sites>,
    run_clock: Option<ModelClock>,
    /// The mesh's bounds (m)
    bounds: ([f64; 2], [f64; 2]),
}

impl Run {
    /// Build the run the options `given` ask for, under the dgcom checkout `repo`.
    pub fn build(given: Vec<String>, repo: &Path) -> Result<Self, Failed> {
        let args = Args::parse(&given).map_err(|e| fail(2, e))?;
        // A snapshot file holds its own domain; VTU frames are of a Frøya run unless
        // told otherwise
        let snapshot_file = args.replay.as_deref().filter(|p| p.is_file());
        let (mut scenario, replay) = if let Some(path) = snapshot_file {
            let (replay, scenario) = Replay::snapshot(path)
                .map_err(|e| fail(1, format!("cannot replay {}: {e}", path.display())))?;
            (scenario, Some(replay))
        } else {
            let scenario_name = args.scenario.clone().unwrap_or_else(|| {
                if args.replay.is_some() {
                    "froya"
                } else {
                    "fjord"
                }
                .into()
            });
            // The 3D fjord at P1 on 12 levels, ≈ 4× cheaper than P2 on 16
            let (order, sigma) = match scenario_name.as_str() {
                "fjord3d" => (args.order.unwrap_or(1), args.sigma.unwrap_or(12)),
                _ => (args.order.unwrap_or(2), args.sigma.unwrap_or(16)),
            };
            let clock = || {
                ModelClock::parse(&args.start)
                    .map_err(|e| fail(2, format!("--start {}: {e}", args.start)))
            };
            let built = match scenario_name.as_str() {
                "fjord" => {
                    let mesh = args
                        .mesh
                        .clone()
                        .unwrap_or_else(|| repo.join("tests/data/gmsh/fjord_farm.msh"));
                    Scenario::fjord_farm(&mesh, order)
                }
                "froya" => {
                    let data = repo.join("data");
                    let mesh = args
                        .mesh
                        .clone()
                        .unwrap_or_else(|| data.join("froya_coast.msh"));
                    println!(
                        "Building Frøya from {} (the bed projection takes a while)...",
                        data.display()
                    );
                    Scenario::froya(
                        &mesh,
                        &data.join("froya_topobathy.tif"),
                        &data.join("froya_boundary_tides.txt"),
                        order,
                    )
                }
                "channel" => Ok(Scenario::farm_channel(order, sigma, clock()?)),
                "fjord3d" => {
                    let mesh = args
                        .mesh
                        .clone()
                        .unwrap_or_else(|| repo.join("tests/data/gmsh/fjord_farm_3d.msh"));
                    Scenario::fjord_farm_3d(&mesh, order, sigma, clock()?)
                }
                other => {
                    return Err(fail(
                        2,
                        format!("unknown scenario {other}: fjord, fjord3d, froya or channel"),
                    ));
                }
            };
            let mut scenario = built
                .map_err(|e| fail(1, format!("cannot build the {scenario_name} scenario: {e}")))?;
            let replay = match args.replay.as_deref() {
                None => None,
                Some(dir) => Some(
                    Replay::vtu(dir, &mut scenario)
                        .map_err(|e| fail(1, format!("cannot replay {}: {e}", dir.display())))?,
                ),
            };
            (scenario, replay)
        };
        if let Some(origin) = &args.origin {
            scenario.projection = Some(
                scenario::parse_projection(&format!("local,{origin}")).ok_or_else(|| {
                    fail(
                        2,
                        format!("--origin takes LAT,LON in degrees, not {origin}"),
                    )
                })?,
            );
        }
        if let Some(name) = &args.station {
            scenario.farm = station(&scenario.places, name).map_err(|e| fail(2, e))?;
        }
        // The gauge trace stays at the scenario's point of interest when a site takes
        // the close-up
        let gauge_point = scenario.farm;
        // The scenario's own framing, for its stations and `--place`s
        let place_framing = scenario.close_up;
        // Fish farm sites: their cages join the scenario's, the close-up frames the first
        let mut sites = Vec::new();
        let mut site_places = Vec::new();
        for path in &args.sites {
            let Some(projection) = scenario.projection else {
                return Err(fail(
                    2,
                    format!(
                        "--site {}: the domain has no projection (--origin LAT,LON)",
                        path.display()
                    ),
                ));
            };
            let site = dgcom::io::read_farm_site_file(path)
                .map_err(|e| fail(1, format!("cannot read the site {}: {e}", path.display())))?;
            let cages = site::site_cages(&site, &projection, &scenario.cages);
            println!(
                "Site {} {}: {} cages added",
                site.number,
                site.name,
                cages.len()
            );
            if sites.is_empty() {
                scenario.farm = site::site_centre(&site, &projection);
                scenario.close_up = scenario::CloseUp {
                    distance: 700.0,
                    yaw: 0.7,
                    pitch: 0.45,
                    arrow_spacing: 25.0,
                    arrow_radius: 600.0,
                };
            }
            scenario.cages.extend(cages);
            site_places.push((site.name.clone(), site::site_centre(&site, &projection)));
            sites.push(site);
        }
        if let Some(ramp) = args.ramp {
            scenario.forcing.ramp = ramp;
        }
        if !sites.is_empty() {
            let names: Vec<&str> = sites.iter().map(|s| s.name.as_str()).collect();
            scenario.name = format!("{} + {}", scenario.name, names.join(", "));
        }

        let (lo, hi) = scenario.mesh.vertices.iter().fold(
            ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]),
            |(lo, hi), v| {
                (
                    [lo[0].min(v[0]), lo[1].min(v[1])],
                    [hi[0].max(v[0]), hi[1].max(v[1])],
                )
            },
        );
        let frame = Frame {
            origin: [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])],
            vz: args.vz,
        };
        let nodes = Nodes::new(&scenario, &frame);
        let locator = PointLocator2D::new(&scenario.mesh);
        let cages = CageLayout(
            scenario
                .cages
                .iter()
                .map(|cage| {
                    let (c0, c1) = cage.footprint.bounding_box();
                    let centre = [0.5 * (c0[0] + c1[0]), 0.5 * (c0[1] + c1[1])];
                    (cage.clone(), Probe::at(&locator, &scenario, centre))
                })
                .collect(),
        );
        // The mesh view, with another run's mesh if asked for
        let mesh_lines =
            mesh_lines::MeshLines::new(&scenario, &frame, (lo, hi), args.mesh_of.as_deref())
                .map_err(|e| fail(2, e))?;
        // Where the run's rivers enter
        let river_marks = rivers::RiverMarks(
            scenario
                .rivers
                .iter()
                .map(|(_, at)| rivers::RiverMark {
                    at: *at,
                    probe: Probe::at(&locator, &scenario, *at),
                })
                .collect(),
        );
        // The land and sea around a domain on a real coast
        let terrain_paths: Option<Vec<PathBuf>> = match args.terrain.as_deref() {
            Some("none") => None,
            Some(list) => Some(list.split(',').map(PathBuf::from).collect()),
            None => Some(vec![repo.join("data/froya_topobathy.tif")]).filter(|p| p[0].is_file()),
        };
        let terrain = match (terrain_paths, &scenario.projection) {
            (Some(paths), Some(projection)) => {
                let started = std::time::Instant::now();
                let built = Terrain::build(
                    &paths,
                    projection,
                    args.terrain_margin,
                    &scenario,
                    &nodes,
                    &locator,
                    &frame,
                );
                match built {
                    Ok(terrain) => {
                        let grids: Vec<String> = terrain
                            .grids()
                            .iter()
                            .map(|([nx, ny], dx)| format!("{nx} x {ny} at {dx:.1} m"))
                            .collect();
                        println!(
                            "Terrain: {}, built in {:.1} s",
                            grids.join(" + "),
                            started.elapsed().as_secs_f64()
                        );
                        Some(terrain)
                    }
                    Err(e) => {
                        eprintln!("no terrain: {e}");
                        None
                    }
                }
            }
            (Some(_), None) if args.terrain.is_some() => {
                eprintln!("no terrain: the domain has no projection (--origin LAT,LON)");
                None
            }
            _ => None,
        };
        let sites = scenario.projection.map(|projection| {
            Sites(
                sites
                    .iter()
                    .map(|site| SiteDrawing::new(site, &projection, &scenario, &nodes, &locator))
                    .collect(),
            )
        });
        let arrows = Arrows::new(
            &locator,
            &scenario,
            48,
            scenario.close_up.arrow_spacing,
            scenario.close_up.arrow_radius,
        );

        let extent = (hi[0] - lo[0]).max(hi[1] - lo[1]) as f32;
        // A place framed as `close_up` frames the point of interest
        let framed = |at: [f64; 2], close_up: &scenario::CloseUp| OrbitCamera {
            focus: frame.world(at, 0.0),
            yaw: close_up.yaw,
            pitch: close_up.pitch,
            distance: close_up.distance,
        };
        // A river mouth from 2 km, looking steeply down on its plume
        let river_framing = scenario::CloseUp {
            distance: 2000.0,
            pitch: 1.1,
            ..place_framing
        };
        // The run's stations, its rivers and the `--place`s as the scenario frames
        // its point of interest, the sites as the farm close-up
        let places = scenario
            .places
            .iter()
            .map(|(name, at)| (name.clone(), framed(*at, &place_framing)))
            .chain(
                scenario
                    .rivers
                    .iter()
                    .map(|(name, at)| (name.clone(), framed(*at, &river_framing))),
            )
            .chain(
                site_places
                    .iter()
                    .map(|(name, at)| (name.clone(), framed(*at, &scenario.close_up))),
            )
            .chain(
                args.places
                    .iter()
                    .map(|(name, at)| (name.clone(), framed(*at, &place_framing))),
            )
            .collect();
        let views = Views {
            farm: framed(scenario.farm, &scenario.close_up),
            places,
            domain: OrbitCamera {
                focus: Vec3::ZERO,
                yaw: domain_yaw(hi[0] - lo[0], hi[1] - lo[1]),
                pitch: 0.7,
                distance: 0.85 * extent,
            },
        };
        let start = match args.eye {
            Some((at, height, bearing, tilt)) => photo::eye_view(&frame, at, height, bearing, tilt),
            None => match args.view.as_str() {
                "farm" => views.farm,
                "domain" => views.domain,
                n => match n
                    .parse::<usize>()
                    .ok()
                    .and_then(|n| views.places.get(n.wrapping_sub(1)))
                {
                    Some((_, view)) => *view,
                    None => {
                        return Err(fail(
                            2,
                            format!(
                                "--view takes farm, domain or a place's number (1 to {}), \
                                 not {n}",
                                views.places.len()
                            ),
                        ));
                    }
                },
            },
        };

        // The water column of a 3D run: its levels
        let levels = scenario.three_d.as_ref().map(|three_d| {
            let farm = Probe::at(&locator, &scenario, scenario.farm);
            let bed: Vec<f32> = scenario.bathymetry.data.iter().map(|&b| b as f32).collect();
            Levels {
                sigma: three_d
                    .sigma
                    .sigma_rho()
                    .iter()
                    .map(|&s| s as f32)
                    .collect(),
                d_sigma: three_d.sigma.d_sigma().iter().map(|&s| s as f32).collect(),
                depth: farm.map_or(0.0, |p| -p.eval(&bed)),
            }
        });
        let top = scenario
            .three_d
            .as_ref()
            .map_or(0, |three_d| three_d.sigma.n_levels() - 1);
        let shown = match args.layer.as_str() {
            "mean" => ShownLayer::DepthMean,
            "surface" => ShownLayer::Level(top),
            "bed" => ShownLayer::Level(0),
            n => match n.parse::<usize>() {
                Ok(l) if l <= top => ShownLayer::Level(l),
                _ => {
                    return Err(fail(
                        2,
                        format!("--layer takes mean, surface, bed or 0 to {top}, not {n}"),
                    ));
                }
            },
        };
        let periodic = Periodic(scenario.periodic.map(|p| p.map(|x| x as f32)));

        // The model times the gauge trace covers, and the run's clock
        let (span, run_clock) = match &replay {
            Some(replay) => ([replay.t_first, replay.t_last], replay.clock),
            None => ([0.0, args.hours * 3600.0], scenario.clock),
        };
        let gauge = match &args.gauge {
            None => None,
            Some(path) => {
                let file = dgcom::io::read_tide_gauge_file(path).map_err(|e| {
                    fail(1, format!("cannot read the gauge {}: {e}", path.display()))
                })?;
                let name = file.station.as_ref().map_or_else(
                    || {
                        path.file_stem()
                            .unwrap_or_default()
                            .to_string_lossy()
                            .into_owned()
                    },
                    |s| s.name.clone(),
                );
                let series = &file.time_series;
                let record = series
                    .times()
                    .iter()
                    .copied()
                    .zip(series.values().iter().copied())
                    .collect();
                Some((name, record))
            }
        };
        if gauge.is_some() && run_clock.is_none() {
            eprintln!("--gauge needs the run's clock: the gauge is not drawn");
        }
        let mut trace = Trace::new(&scenario, &locator, gauge_point, span, gauge, run_clock);
        // VTU frames are hourly: the run's own record of the point, if it wrote one
        if let (Some(dir), None, Some(clock), Some(projection)) = (
            args.replay.as_deref().filter(|p| p.is_dir()),
            snapshot_file,
            run_clock,
            scenario.projection,
        ) && let Some((name, record)) = replay::station_record(dir, gauge_point, &projection)
        {
            println!(
                "Trace: the run's record at {name}, {} samples",
                record.len()
            );
            trace = trace.with_record(&record, clock);
        }
        let mut inspector = inspect::Inspector::new(
            scenario.mesh.clone(),
            scenario.ops.clone(),
            scenario.projection,
            &scenario.bathymetry.data,
            scenario.three_d.as_ref().map(|three_d| {
                three_d
                    .sigma
                    .sigma_rho()
                    .iter()
                    .map(|&s| s as f32)
                    .collect()
            }),
        );
        if let Some(at) = args.pin {
            inspector.pin(at);
        }
        // One pen's water over the run: a 3D replay of a snapshot file with cages
        let pen = snapshot_file.and_then(|path| {
            pen::Pen::new(
                &scenario,
                path,
                args.pen_open.clone(),
                args.pen.unwrap_or(gauge_point),
            )
        });
        if args.pen_open.is_some() && pen.is_none() {
            return Err(fail(
                2,
                "--pen-open needs a 3D replay of a snapshot file with cages".to_string(),
            ));
        }
        drop(locator);
        Ok(Self {
            given,
            args,
            scenario,
            replay,
            frame,
            nodes,
            cages,
            river_marks,
            mesh_lines,
            arrows,
            views,
            start,
            shown,
            periodic,
            levels,
            trace,
            pen,
            inspector,
            terrain,
            sites,
            run_clock,
            bounds: (lo, hi),
        })
    }

    /// Start the run's solver or replay and hand the run to the viewer: its
    /// resources. The viewer's plugins spawn its entities on entering
    /// [`Screen::Viewer`].
    pub fn start(self, world: &mut World) -> Result<(), Failed> {
        let Self {
            given,
            args,
            mut scenario,
            replay,
            frame,
            nodes,
            cages,
            river_marks,
            mesh_lines,
            arrows,
            views,
            start,
            shown,
            periodic,
            levels,
            trace,
            pen,
            inspector,
            terrain,
            sites,
            run_clock,
            bounds: (lo, hi),
        } = self;
        // A snapshot file is read on demand: its frame times, and where to ask for frames
        let mut on_demand = None;
        let (channel, source, t_end, interval, rate) = match replay {
            Some(mut replay) => {
                let shown_name = args
                    .replay
                    .as_ref()
                    .and_then(|d| d.file_name())
                    .map_or(String::new(), |n| n.to_string_lossy().into_owned());
                println!(
                    "Replaying {} frames of {}, {} s apart, t = {} to {} s",
                    replay.frames(),
                    args.replay
                        .as_ref()
                        .map_or(String::new(), |p| p.display().to_string()),
                    replay.interval,
                    replay.t_first,
                    replay.t_last
                );
                if let Some(path) = &args.save_snapshot {
                    replay
                        .save_to(path, &scenario)
                        .map_err(|e| fail(1, format!("cannot write {}: {e}", path.display())))?;
                    println!("Saving the frames to {}", path.display());
                }
                let title = scenario
                    .name
                    .split(':')
                    .next()
                    .unwrap_or_default()
                    .to_string();
                scenario.name = match replay.clock {
                    Some(clock) => {
                        format!("{title}: replay from {} UTC", &clock.format(0.0)[..16])
                    }
                    None => format!("{title}: replay"),
                };
                let source = Source::Replay {
                    name: shown_name,
                    frames: replay.frames(),
                    t_last: replay.t_last,
                };
                let (t_end, interval) = (replay.t_last, replay.interval);
                let messages = match replay::serve(replay, trace.probe().cloned()) {
                    Ok(served) => {
                        on_demand = Some((served.times, served.requests));
                        served.messages
                    }
                    Err(replay) => replay::spawn(*replay, args.threads),
                };
                let channel = SolverChannel {
                    messages: Mutex::new(messages),
                    stop: None,
                };
                (
                    channel,
                    source,
                    t_end,
                    interval,
                    args.rate.unwrap_or(3600.0),
                )
            }
            None => {
                // A live run saved as it runs
                let save = match &args.save_snapshot {
                    Some(path) => {
                        if let Some(dir) = path.parent() {
                            let _ = std::fs::create_dir_all(dir);
                        }
                        let sink = replay::SnapshotSink::create(
                            path,
                            &scenario,
                            scenario.clock.as_ref(),
                            args.particles.per_release > 0,
                            false,
                        )
                        .map_err(|e| fail(1, format!("cannot write {}: {e}", path.display())))?;
                        println!("Saving the run to {}", path.display());
                        Some(sink)
                    }
                    None => None,
                };
                let t_end = args.hours * 3600.0;
                let (messages, stop) = solver::spawn(
                    &scenario,
                    SolverConfig {
                        t_end,
                        interval: args.interval,
                        levels: args.levels,
                        threads: args.threads,
                        drag: args.drag,
                        particles: args.particles,
                    },
                    save,
                );
                let channel = SolverChannel {
                    messages: Mutex::new(messages),
                    stop: Some(stop),
                };
                (
                    channel,
                    Source::Solver,
                    t_end,
                    args.interval,
                    args.rate.unwrap_or(60.0),
                )
            }
        };
        println!(
            "{}: {} elements (P{}), {} nodes; {} + {} current arrows",
            scenario.name,
            scenario.mesh.n_elements,
            scenario.ops.order,
            nodes.len(),
            arrows.count().0,
            arrows.count().1
        );
        let mut playback = Playback::new(rate, interval, args.memory_mb << 20);
        if let Some((times, requests)) = on_demand {
            playback = playback.read_on_demand(times, requests);
        }

        world.insert_resource(RunArgs(given));
        world.insert_resource(ClearColor(Color::srgb(0.05, 0.065, 0.08)));
        world.insert_resource(GlobalAmbientLight {
            color: Color::srgb(0.75, 0.85, 1.0),
            brightness: 350.0,
            ..default()
        });
        world.insert_resource(frame);
        world.insert_resource(nodes);
        world.insert_resource(cages);
        world.insert_resource(river_marks);
        world.insert_resource(mesh_lines);
        world.insert_resource(arrows);
        world.insert_resource(actions::Actions::new(&views));
        world.insert_resource(args.show);
        world.insert_resource(views);
        world.insert_resource(Field::default());
        world.insert_resource(shown);
        world.insert_resource(periodic);
        world.insert_resource(Colouring::new(args.scale_max, args.range, args.colour));
        // The maps of a field of their own read on opaque water, not mixed with the
        // bed's colours
        world.insert_resource(if args.colour.is_map() {
            surface::SurfaceStyle::Opaque
        } else {
            surface::SurfaceStyle::Translucent
        });
        world.insert_resource(WaterOpacity(args.water_alpha));
        world.insert_resource(Title(scenario.name.clone()));
        world.insert_resource(Photo {
            // The real sun stands over the domain's centre
            place: scenario.projection.map(|p| {
                let [x, y] = frame.origin;
                let (lat, lon) = dgcom::io::CoordinateProjection::xy_to_geo(&p, x, y);
                [lat, lon]
            }),
            ..args.photo.clone()
        });
        world.insert_resource(trace);
        if let Some(pen) = pen {
            world.insert_resource(pen);
        }
        world.insert_resource(inspector);
        world.insert_resource(playback);
        world.insert_resource(channel);
        world.insert_resource(source);
        world.insert_resource(minimap::Minimap::new(
            frame.world(lo, 0.0).xz().min(frame.world(hi, 0.0).xz()),
            frame.world(lo, 0.0).xz().max(frame.world(hi, 0.0).xz()),
            args.minimap,
        ));
        world.insert_resource(Capture {
            path: args.screenshot,
            at: args.at.unwrap_or(t_end),
            frames: None,
            reached: None,
            requested: false,
            saved: false,
        });
        if let Some(dir) = &args.record {
            std::fs::create_dir_all(dir)
                .map_err(|e| fail(1, format!("--record {}: {e}", dir.display())))?;
            let drive = match &args.camera {
                Some(file) => {
                    let text = std::fs::read_to_string(file)
                        .map_err(|e| fail(1, format!("--camera {}: {e}", file.display())))?;
                    let keys = record::parse(&text).map_err(|e| fail(2, e))?;
                    record::Drive::Path(record::CameraPath::new(&keys, &frame))
                }
                None => {
                    let start = args.at.unwrap_or(0.0);
                    record::Drive::Clock {
                        start,
                        rate,
                        seconds: ((t_end - start) / rate).max(0.0),
                    }
                }
            };
            world.insert_resource(record::Recording::new(
                dir.clone(),
                args.fps,
                drive,
                args.ui,
            ));
        }
        world.insert_resource(FrameTimes {
            wanted: args.frame_times.unwrap_or(0),
            at: args.at.unwrap_or(t_end),
            samples: Vec::new(),
        });
        if let Some(clock) = run_clock {
            world.insert_resource(RunClock(clock));
        }
        if let Some(terrain) = terrain {
            world.insert_resource(terrain);
        }
        if let Some(sites) = sites {
            world.insert_resource(sites);
        }
        if let Some(levels) = levels {
            world.insert_resource(levels);
            world.insert_resource(Stratification::new(args.sheet));
        }
        world.insert_resource(StartView(start));
        Ok(())
    }
}

/// The view a run starts from.
#[derive(Resource)]
struct StartView(OrbitCamera);

/// The run's camera and sun, once the screen before it (and its camera) is gone.
fn spawn_view(mut commands: Commands, start: Res<StartView>) {
    let start = start.0;
    commands.spawn((
        RUN,
        Camera3d::default(),
        // The HUD's, not the minimap's
        IsDefaultUiCamera,
        RenderLayers::from_layers(&[0, minimap::MAIN_ONLY]),
        Projection::Perspective(PerspectiveProjection {
            near: 1.0,
            far: 400_000.0,
            ..default()
        }),
        start.transform(),
        start,
    ));
    // Sun from the south-west, 35° up.
    commands.spawn((
        RUN,
        DirectionalLight {
            illuminance: 9_000.0,
            shadow_maps_enabled: false,
            ..default()
        },
        Transform::from_xyz(-1.0, 1.0, 1.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
}

fn main() -> AppExit {
    let repo = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/.."));
    // `viz/..` resolved, without Windows' verbatim `\\?\` prefix
    let repo = match std::fs::canonicalize(&repo) {
        Ok(path) => match path.to_str().and_then(|p| p.strip_prefix(r"\\?\")) {
            Some(plain) => PathBuf::from(plain),
            None => path,
        },
        Err(_) => repo,
    };
    let given: Vec<String> = std::env::args().skip(1).collect();
    // The menu: alone, saving its window, or following a script
    enum MenuWith {
        Nothing,
        Screenshot(PathBuf),
        Script(PathBuf),
    }
    let menu_with = match given.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        [] | ["--menu"] => Some(MenuWith::Nothing),
        ["--menu", "--screenshot", path] => Some(MenuWith::Screenshot(path.into())),
        ["--menu", "--script", path] => Some(MenuWith::Script(path.into())),
        _ => None,
    };
    // A run from the command line is built before the window opens, so that a bad
    // option ends at once with its exit code
    let run = match menu_with {
        Some(_) => None,
        None => match Run::build(given, &repo) {
            Ok(run) => Some(run),
            Err(e) => {
                eprintln!("{}", e.message);
                return AppExit::from_code(e.code);
            }
        },
    };
    let timed = run.as_ref().is_some_and(|r| r.args.frame_times.is_some());
    // A recording's window has the frames' pixels, laid out as the usual 1600 × 900
    let recorded = run
        .as_ref()
        .and_then(|r| r.args.record.is_some().then_some(r.args.size));
    let resolution = match recorded {
        Some((w, h)) => {
            bevy::window::WindowResolution::new(w, h).with_scale_factor_override(w as f32 / 1600.0)
        }
        None => (1600, 900).into(),
    };

    let mut app = App::new();
    app.add_plugins(DefaultPlugins.set(WindowPlugin {
        primary_window: Some(Window {
            title: "dg-viz".into(),
            resolution,
            // Timed and recorded frames are not held to the display's rate
            present_mode: if timed || recorded.is_some() {
                bevy::window::PresentMode::AutoNoVsync
            } else {
                bevy::window::PresentMode::default()
            },
            ..default()
        }),
        ..default()
    }))
    .insert_resource(ClearColor(Color::srgb(0.05, 0.065, 0.08)))
    .insert_resource(loading::Repo(repo.clone()))
    .insert_resource(menu::Menu::new(repo))
    .add_plugins((
        ScreenPlugin,
        menu::MenuPlugin,
        LoadingPlugin,
        actions::ActionsPlugin,
        menubar::MenubarPlugin,
    ))
    .add_plugins((
        PlaybackPlugin,
        SurfacePlugin,
        ContoursPlugin,
        CagesPlugin,
        ArrowsPlugin,
        ParticlesPlugin,
        CameraPlugin,
        minimap::MinimapPlugin,
        HudPlugin,
        TracePlugin,
        TerrainPlugin,
        SitePlugin,
        inspect::InspectPlugin,
        PhotoPlugin,
        LayersPlugin,
    ))
    .add_plugins((
        StratificationPlugin,
        pen::PenPlugin,
        record::RecordPlugin,
        rivers::RiversPlugin,
        mesh_lines::MeshLinesPlugin,
    ))
    .run_resource::<RunArgs>()
    .run_resource::<Frame>()
    .run_resource::<Nodes>()
    .run_resource::<Views>()
    .run_resource::<Field>()
    .run_resource::<ShownLayer>()
    .run_resource::<Capture>()
    .run_resource::<FrameTimes>()
    .run_resource::<StartView>()
    .add_systems(OnEnter(Screen::Viewer), spawn_view)
    .add_systems(
        Update,
        (
            field::interpolate,
            capture.after(field::interpolate),
            back_to_menu,
            jump,
        )
            .in_set(Viewing),
    )
    .add_systems(Last, (frame_times, playback::settle).in_set(Viewing));
    match run {
        Some(run) => {
            app.insert_state(Screen::Viewer);
            if let Err(e) = run.start(app.world_mut()) {
                eprintln!("{}", e.message);
                return AppExit::from_code(e.code);
            }
        }
        None => {
            app.init_state::<Screen>();
            match menu_with {
                Some(MenuWith::Screenshot(path)) => menu::screenshot(&mut app, path),
                Some(MenuWith::Script(path)) => {
                    if let Err(e) = script::run(&mut app, &path) {
                        eprintln!("{e}");
                        return AppExit::from_code(2);
                    }
                }
                _ => {}
            }
        }
    }
    install_font(&mut app);
    app.run()
}

/// M (or Run → Back to the list of runs): stop the run and show the list of runs;
/// Run → Restart builds the run anew from its options; Run → Quit ends.
fn back_to_menu(
    mut acts: MessageReader<actions::Act>,
    title: Res<Title>,
    given: Res<RunArgs>,
    mut menu: ResMut<menu::Menu>,
    mut commands: Commands,
    mut next: ResMut<NextState<Screen>>,
    mut exit: MessageWriter<AppExit>,
) {
    use actions::{Act, Action};
    for &Act(action) in acts.read() {
        match action {
            Action::Menu => {
                menu.say(format!("Back from {}.", title.0), false);
                next.set(Screen::Menu);
            }
            Action::Restart => {
                commands.insert_resource(loading::Launch {
                    args: given.0.clone(),
                    title: title.0.clone(),
                });
                next.set(Screen::Loading);
            }
            Action::Quit => {
                exit.write(AppExit::Success);
            }
            _ => {}
        }
    }
}

/// F, O and 1 to 9 (or the View menu): the close-up, the whole domain, a named place.
fn jump(
    mut acts: MessageReader<actions::Act>,
    views: Res<Views>,
    mut cameras: Query<&mut OrbitCamera>,
) {
    use actions::{Act, Action};
    let Ok(mut orbit) = cameras.single_mut() else {
        return;
    };
    for &Act(action) in acts.read() {
        let to = match action {
            Action::CloseUp => Some(views.farm),
            Action::Overview => Some(views.domain),
            Action::Place(i) => views.places.get(i).map(|(_, view)| *view),
            _ => None,
        };
        if let Some(to) = to {
            *orbit = to;
        }
    }
}

/// `--frame-times`: how many frames to time, from when, and their times so far (s).
#[derive(Resource)]
struct FrameTimes {
    wanted: usize,
    at: f64,
    samples: Vec<f32>,
}

/// Frames to let pass before timing, for the meshes and pipelines to reach the GPU.
const WARM_UP: usize = 60;

/// Times `--frame-times` frames once the shown time reaches `--at` (paused there), then
/// prints their mean, median and 95th percentile (ms) and ends.
fn frame_times(
    time: Res<Time<Real>>,
    field: Res<Field>,
    mut playback: ResMut<Playback>,
    mut times: ResMut<FrameTimes>,
    mut exit: MessageWriter<AppExit>,
) {
    if times.wanted == 0 || field.t.is_none_or(|t| t < times.at - 1.0) {
        return;
    }
    playback.paused = true;
    times.samples.push(time.delta_secs());
    if times.samples.len() < WARM_UP + times.wanted {
        return;
    }
    let mut ms: Vec<f32> = times.samples[WARM_UP..].iter().map(|s| 1e3 * s).collect();
    ms.sort_by(f32::total_cmp);
    let mean = ms.iter().sum::<f32>() / ms.len() as f32;
    println!(
        "frame times over {} frames: mean {mean:.2} ms, median {:.2} ms, p95 {:.2} ms",
        ms.len(),
        ms[ms.len() / 2],
        ms[(ms.len() * 95 / 100).min(ms.len() - 1)]
    );
    times.wanted = 0;
    exit.write(AppExit::Success);
}

fn capture(
    mut commands: Commands,
    mut capture: ResMut<Capture>,
    mut playback: ResMut<Playback>,
    field: Res<Field>,
    mut exit: MessageWriter<AppExit>,
) {
    let Some(path) = capture.path.clone() else {
        return;
    };
    let saved = capture.saved;
    // The render pipelines compile in the background: a replay, which starts at
    // once, reaches its time before they are ready and would be saved black
    let settled = capture
        .reached
        .is_some_and(|at| at.elapsed() >= std::time::Duration::from_secs(5));
    match capture.frames {
        None => {
            let ended = !matches!(playback.solver, SolverState::Running)
                && !playback.growing()
                && playback.newest().is_some_and(|t| playback.t >= t);
            if field.t.is_some_and(|t| t >= capture.at) || (field.t.is_some() && ended) {
                playback.paused = true;
                capture.frames = Some(0);
                capture.reached = Some(std::time::Instant::now());
            }
        }
        Some(n) => {
            let n = n + 1;
            capture.frames = Some(n);
            // A few frames and seconds for the meshes and the pipelines to reach the
            // GPU, then until the file is written: a large mesh's frame can take
            // longer to read back than a fixed count of frames allowed ("sending on
            // a closed channel")
            if n >= 10 && settled && !capture.requested {
                capture.requested = true;
                commands
                    .spawn(Screenshot::primary_window())
                    .observe(save_to_disk(path))
                    .observe(|_: On<ScreenshotCaptured>, mut capture: ResMut<Capture>| {
                        capture.saved = true;
                    });
            } else if saved {
                exit.write(AppExit::Success);
            } else if n == 3000 {
                eprintln!("--screenshot: no frame came back from the GPU in 3000 frames");
                exit.write(AppExit::from_code(1));
            }
        }
    }
}

/// The whole domain's heading (the orbit camera's yaw): from the south-south-east,
/// and from the west-south-west for a domain much taller than wide (Chile's coast),
/// so its long side lies along the screen's.
fn domain_yaw(width: f64, height: f64) -> f32 {
    if height > 1.3 * width {
        0.35 - std::f32::consts::FRAC_PI_2
    } else {
        0.35
    }
}

/// The station `name` (any case) among a run's `places`.
fn station(places: &[(String, [f64; 2])], name: &str) -> Result<[f64; 2], String> {
    places
        .iter()
        .find(|(n, _)| n.eq_ignore_ascii_case(name))
        .map(|(_, at)| *at)
        .ok_or_else(|| {
            let names: Vec<_> = places.iter().map(|(n, _)| n.as_str()).collect();
            format!(
                "--station {name}: the run's stations are {}",
                names.join(", ")
            )
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_station_is_found_by_its_name() {
        let places = vec![
            ("Puerto Montt".to_string(), [1.0, 2.0]),
            ("Ancud".to_string(), [3.0, 4.0]),
        ];
        assert_eq!(station(&places, "ancud"), Ok([3.0, 4.0]));
        assert!(
            station(&places, "Castro")
                .unwrap_err()
                .contains("Puerto Montt, Ancud")
        );
    }

    #[test]
    fn a_tall_domain_is_seen_from_its_long_side() {
        assert_eq!(domain_yaw(150e3, 120e3), 0.35);
        assert!(domain_yaw(288e3, 589e3) < -1.0);
    }

    #[test]
    fn a_place_is_named_in_km() {
        assert_eq!(
            place("pinnacle, 10.6,-13.8").unwrap(),
            ("pinnacle".to_string(), [10_600.0, -13_800.0])
        );
        // The name may hold commas; the last two fields are the point
        assert_eq!(place("Hitra, south,1,2").unwrap().0, "Hitra, south");
        assert!(place("10.6,-13.8").is_err());
        assert!(place("pinnacle,x,-13.8").is_err());
    }
}
