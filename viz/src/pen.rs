//! One net pen's water over the run (E; bottom right): the inflow
//! through its net, the pen's flushing time, and the mean speed inside the net
//! and in the ring 1.5–2.5 R around it, over the whole run and as profiles over
//! depth at the shown time. With `--pen-open RUN`, the same case run without the
//! farm (`farm.drag_share = 0`), the same water without cages beside them: the
//! pen's own reduction, where the ring takes in the neighbouring pens' wakes.
//!
//! `dgcom::analysis::NetExchange` computes them (as `examples/pen_exchange.rs`
//! prints them). A thread of its own reads every frame of the snapshot file (and
//! of the open run's), so the series has the whole run while the playback holds a
//! few frames; a file a run is still writing is followed. The panel is a 3D
//! replay's of a snapshot file with cages: the pen is the cage nearest `--pen X,Y`
//! (km) or the point of interest (`--station pen`). A `--record --ui legend`
//! video keeps the panel ([`crate::record::Kept`]).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use bevy::asset::RenderAssetUsages;
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
use bevy::text::FontSize;
use dgcom::analysis::{LayeredVelocity, NetExchange, PenWater};
use dgcom::io::{SnapshotFrame, SnapshotReader};
use dgcom::source::NetCage;

use crate::actions::{Act, Action};
use crate::playback::Playback;
use crate::plot::Canvas;
use crate::scenario::Scenario;
use crate::screen::{RUN, RunResources, Screen, Viewing};

/// The over-the-run plots in pixels (drawn at half this size on screen).
const WIDTH: usize = 1200;
const SPEEDS_HEIGHT: usize = 280;
const FLUSHING_HEIGHT: usize = 140;
/// The profile plot in pixels (drawn at half this size).
const PROFILE_WIDTH: usize = 600;
const PROFILE_HEIGHT: usize = 300;
/// The flushing time's axis ends here (min).
const FLUSHING_CAP: f64 = 60.0;
/// Seconds between redraws of the series while samples arrive (the profile
/// and the figures follow the shown time at once: a recording's frames too).
const REDRAW: f32 = 0.25;
/// How often the reading thread looks for frames a run has appended.
const FOLLOW: Duration = Duration::from_secs(1);
/// The inside and the ring are sampled every this many metres.
const SPACING: f64 = 2.0;

const INSIDE: [u8; 3] = [255, 181, 71];
const AROUND: [u8; 3] = [88, 166, 255];
const OPEN: [u8; 3] = [199, 146, 234];
const FLUSHING: [u8; 3] = [47, 198, 168];

/// A sample's value on a plot, and its colour.
type Line = (fn(&Sample) -> Option<f64>, [u8; 3]);

/// One frame's pen water, and the same water's without the farm.
struct Sample {
    t: f64,
    water: PenWater,
    open: Option<PenWater>,
}

/// What the reading thread sends.
enum Message {
    Sample(Box<Sample>),
    Failed(String),
}

#[derive(Resource)]
pub struct Pen {
    title: String,
    net_depth: f64,
    depths: Vec<f64>,
    has_open: bool,
    samples: Vec<Sample>,
    messages: Mutex<Receiver<Message>>,
    stop: Arc<AtomicBool>,
    dirty: bool,
    /// Whether the panel is shown (E)
    pub on: bool,
}

impl Drop for Pen {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

impl Pen {
    /// The pen of `scenario`'s cages nearest `at` (m, mesh coordinates) in the
    /// snapshot file `path`, with the same case run without the farm `open`;
    /// `None` without a 3D run or a circular cage.
    pub fn new(
        scenario: &Scenario,
        path: &Path,
        open: Option<PathBuf>,
        at: [f64; 2],
    ) -> Option<Self> {
        let three_d = scenario.three_d.as_ref()?;
        let (centre, radius, net_depth) = nearest_pen(&scenario.cages, at)?;
        let net = NetExchange::new(
            &scenario.mesh,
            &scenario.ops,
            &three_d.sigma,
            centre,
            radius,
            net_depth,
            SPACING,
        );
        let depths = net.depths().to_vec();
        let (tx, rx) = channel();
        let stop = Arc::new(AtomicBool::new(false));
        let has_open = open.is_some();
        let reading = (path.to_path_buf(), open, stop.clone());
        std::thread::Builder::new()
            .name("dg-viz pen".into())
            .spawn(move || read(net, reading, tx))
            .expect("spawn the pen's thread");
        let place = match scenario.projection {
            Some(p) => {
                let (lat, lon) =
                    dgcom::io::CoordinateProjection::xy_to_geo(&p, centre[0], centre[1]);
                format!("{lat:.5}°N {lon:.5}°E")
            }
            None => format!("({:.2}, {:.2}) km", centre[0] / 1e3, centre[1] / 1e3),
        };
        Some(Self {
            title: format!(
                "pen at {place}: R {radius:.1} m, net {net_depth:.0} m, {:.0} m³ (E)",
                std::f64::consts::PI * radius * radius * net_depth
            ),
            net_depth,
            depths,
            has_open,
            samples: Vec::new(),
            messages: Mutex::new(rx),
            stop,
            dirty: true,
            on: true,
        })
    }

    /// The sample nearest the model time `t`.
    fn at(&self, t: f64) -> Option<&Sample> {
        self.samples
            .iter()
            .min_by(|a, b| (a.t - t).abs().total_cmp(&(b.t - t).abs()))
    }
}

/// The circular cage of `cages` nearest `at`: centre, radius, net depth.
fn nearest_pen(cages: &[NetCage], at: [f64; 2]) -> Option<([f64; 2], f64, f64)> {
    cages
        .iter()
        .filter_map(|c| {
            c.footprint
                .circle()
                .map(|(centre, r)| (centre, r, c.net_depth))
        })
        .filter(|&(_, _, d)| d > 0.0)
        .min_by(|a, b| {
            let d = |c: &([f64; 2], f64, f64)| (c.0[0] - at[0]).hypot(c.0[1] - at[1]);
            d(a).total_cmp(&d(b))
        })
}

/// A run's snapshot file being read for the pen.
struct File {
    reader: SnapshotReader,
    frame: SnapshotFrame,
    fields: [usize; 2],
}

impl File {
    fn open(path: &Path) -> Result<Self, String> {
        let reader = SnapshotReader::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let levels = reader
            .header()
            .levels
            .as_ref()
            .ok_or_else(|| format!("{}: not a 3D run", path.display()))?;
        let field = |name: &str| {
            levels
                .field(name)
                .ok_or_else(|| format!("{}: no layered {name}", path.display()))
        };
        let fields = [field("u")?, field("v")?];
        Ok(Self {
            reader,
            frame: SnapshotFrame::default(),
            fields,
        })
    }

    fn water(&mut self, i: usize, net: &NetExchange) -> Result<PenWater, String> {
        self.reader
            .read_frame_into(i, &mut self.frame)
            .map_err(|e| format!("frame {i}: {e}"))?;
        Ok(net.evaluate(LayeredVelocity {
            eta: &self.frame.eta,
            bed: &self.reader.header().bathymetry,
            u: &self.frame.layers[self.fields[0]],
            v: &self.frame.layers[self.fields[1]],
        }))
    }
}

/// The reading thread: every frame's pen water, then the frames appended.
fn read(
    net: NetExchange,
    (path, open, stop): (PathBuf, Option<PathBuf>, Arc<AtomicBool>),
    tx: Sender<Message>,
) {
    let failed = |tx: &Sender<Message>, e: String| {
        let _ = tx.send(Message::Failed(e));
    };
    let mut run = match File::open(&path) {
        Ok(f) => f,
        Err(e) => return failed(&tx, e),
    };
    let mut open = match open.as_deref().map(File::open).transpose() {
        Ok(Some(o)) => {
            let (a, b) = (run.reader.header(), o.reader.header());
            if a.mesh.n_elements != b.mesh.n_elements
                || a.order != b.order
                || a.n_levels() != b.n_levels()
            {
                return failed(&tx, "--pen-open: not the same mesh and levels".into());
            }
            Some(o)
        }
        Ok(None) => None,
        Err(e) => return failed(&tx, e),
    };
    let mut open_times: Vec<f64> = Vec::new();
    let mut next = 0;
    while !stop.load(Ordering::Relaxed) {
        let n = run.reader.n_frames().unwrap_or(next);
        if next == n {
            std::thread::sleep(FOLLOW);
            continue;
        }
        let t = match run.reader.time(next) {
            Ok(t) => t,
            Err(e) => return failed(&tx, format!("frame {next}: {e}")),
        };
        let water = match run.water(next, &net) {
            Ok(w) => w,
            Err(e) => return failed(&tx, e),
        };
        // The open run's frame at this time, if it has one yet
        let open_water = match &mut open {
            Some(o) => {
                if open_times.last().is_none_or(|&last| last < t) {
                    open_times = o.reader.times().unwrap_or_default();
                }
                match open_times.iter().position(|&to| (to - t).abs() < 1.0) {
                    Some(i) => match o.water(i, &net) {
                        Ok(w) => Some(w),
                        Err(e) => return failed(&tx, format!("--pen-open: {e}")),
                    },
                    None => None,
                }
            }
            None => None,
        };
        let sample = Sample {
            t,
            water,
            open: open_water,
        };
        if tx.send(Message::Sample(Box::new(sample))).is_err() {
            return;
        }
        next += 1;
    }
}

#[derive(Component)]
struct Panel;

#[derive(Component, Clone, Copy, PartialEq, Eq)]
enum Plot {
    Speeds,
    Flushing,
    Profile,
}

#[derive(Component)]
struct Marker;

#[derive(Component)]
enum Label {
    Title,
    Figures,
    Speeds,
    Flushing,
    Profile,
}

/// The plots' images.
#[derive(Resource)]
struct Images {
    speeds: Handle<Image>,
    flushing: Handle<Image>,
    profile: Handle<Image>,
}

pub struct PenPlugin;

impl Plugin for PenPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(OnEnter(Screen::Viewer), spawn)
            .add_systems(Update, (receive, draw, marker, toggle).in_set(Viewing))
            .run_resource::<Pen>()
            .run_resource::<Images>();
    }
}

fn font(size: f32) -> TextFont {
    TextFont {
        font_size: FontSize::Px(size),
        ..default()
    }
}

fn image(images: &mut Assets<Image>, width: usize, height: usize) -> Handle<Image> {
    images.add(Image::new_fill(
        Extent3d {
            width: width as u32,
            height: height as u32,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        &[0; 4],
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    ))
}

fn spawn(mut commands: Commands, pen: Option<Res<Pen>>, mut images: ResMut<Assets<Image>>) {
    let Some(pen) = pen else {
        return;
    };
    let handles = Images {
        speeds: image(&mut images, WIDTH, SPEEDS_HEIGHT),
        flushing: image(&mut images, WIDTH, FLUSHING_HEIGHT),
        profile: image(&mut images, PROFILE_WIDTH, PROFILE_HEIGHT),
    };
    let shadow = TextShadow {
        offset: Vec2::splat(1.5),
        color: Color::srgba(0.0, 0.0, 0.0, 0.85),
    };
    let label = |which: Label, text: &str| (which, Text::new(text), font(11.0), shadow);
    let plot = |parent: &mut ChildSpawnerCommands,
                which: Plot,
                handle: Handle<Image>,
                size: [usize; 2],
                time: bool| {
        parent
            .spawn((
                Node {
                    width: Val::Px((size[0] / 2) as f32),
                    height: Val::Px((size[1] / 2) as f32),
                    ..default()
                },
                BackgroundColor(Color::srgba(0.0, 0.0, 0.0, 0.35)),
            ))
            .with_children(|p| {
                p.spawn((
                    which,
                    ImageNode::new(handle),
                    Node {
                        width: Val::Percent(100.0),
                        height: Val::Percent(100.0),
                        ..default()
                    },
                ));
                if time {
                    p.spawn((
                        Marker,
                        Node {
                            position_type: PositionType::Absolute,
                            left: Val::Percent(0.0),
                            width: Val::Px(2.0),
                            height: Val::Percent(100.0),
                            ..default()
                        },
                        BackgroundColor(Color::srgba(1.0, 0.9, 0.3, 0.9)),
                    ));
                }
            });
    };
    let speeds_legend = legend(pen.has_open, None);
    commands
        .spawn((
            RUN,
            Panel,
            crate::record::Kept,
            Node {
                position_type: PositionType::Absolute,
                right: Val::Px(14.0),
                bottom: Val::Px(14.0),
                width: Val::Px((WIDTH / 2) as f32 + 12.0),
                flex_direction: FlexDirection::Column,
                row_gap: Val::Px(3.0),
                padding: UiRect::all(Val::Px(6.0)),
                ..default()
            },
            BackgroundColor(Color::srgba(0.0, 0.0, 0.0, 0.5)),
        ))
        .with_children(|panel| {
            panel.spawn((
                Label::Title,
                Text::new(pen.title.clone()),
                font(13.0),
                shadow,
            ));
            panel.spawn((
                Label::Figures,
                Text::new("reading the run…"),
                font(13.0),
                shadow,
            ));
            panel.spawn(label(Label::Speeds, &speeds_legend));
            plot(
                panel,
                Plot::Speeds,
                handles.speeds.clone(),
                [WIDTH, SPEEDS_HEIGHT],
                true,
            );
            panel.spawn(label(Label::Flushing, "flushing time of the pen (min)"));
            plot(
                panel,
                Plot::Flushing,
                handles.flushing.clone(),
                [WIDTH, FLUSHING_HEIGHT],
                true,
            );
            panel.spawn(label(Label::Profile, "speed with depth now"));
            plot(
                panel,
                Plot::Profile,
                handles.profile.clone(),
                [PROFILE_WIDTH, PROFILE_HEIGHT],
                false,
            );
        });
    commands.insert_resource(handles);
}

/// Takes the samples the reading thread sent.
fn receive(pen: Option<ResMut<Pen>>) {
    let Some(mut pen) = pen else {
        return;
    };
    let pen = &mut *pen;
    let messages = pen.messages.get_mut().expect("the pen's channel");
    while let Ok(message) = messages.try_recv() {
        match message {
            Message::Sample(s) => pen.samples.push(*s),
            Message::Failed(e) => {
                warn!("pen: {e}");
                pen.title = format!("{} — {e}", pen.title);
            }
        }
        pen.dirty = true;
    }
}

/// The speeds plot's legend, with its axis top (m/s) once drawn.
fn legend(has_open: bool, top: Option<f64>) -> String {
    let lines = if has_open {
        "inside (amber), around 1.5–2.5 R (blue), no farm (violet)"
    } else {
        "inside (amber), around 1.5–2.5 R (blue)"
    };
    match top {
        Some(top) => format!("speed {lines}; 0 to {} m/s", round(top)),
        None => format!("speed {lines}"),
    }
}

/// An axis top as written: no binary tails (0.6, not 0.6000000000000001).
fn round(v: f64) -> String {
    let s = format!("{v:.3}");
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

/// A round axis top over `v`.
fn nice(v: f64) -> f64 {
    let m = 10f64.powf(v.max(1e-6).log10().floor());
    [1.0, 2.0, 4.0, 5.0, 6.0, 8.0, 10.0]
        .into_iter()
        .map(|k| k * m)
        .find(|&k| k >= v)
        .unwrap_or(10.0 * m)
}

#[allow(clippy::too_many_arguments)]
fn draw(
    time: Res<Time<Real>>,
    mut since: Local<f32>,
    mut shown_t: Local<f64>,
    pen: Option<ResMut<Pen>>,
    playback: Res<Playback>,
    handles: Option<Res<Images>>,
    clock: Option<Res<crate::hud::RunClock>>,
    mut images: ResMut<Assets<Image>>,
    mut labels: Query<(&Label, &mut Text)>,
) {
    let (Some(mut pen), Some(handles)) = (pen, handles) else {
        return;
    };
    *since += time.delta_secs();
    let moved = (playback.t - *shown_t).abs() > 1.0;
    let redraw_series = pen.dirty && *since >= REDRAW;
    if !(redraw_series || moved) || pen.samples.is_empty() {
        return;
    }
    if redraw_series {
        *since = 0.0;
        pen.dirty = false;
    }
    *shown_t = playback.t;
    let samples = &pen.samples;
    let span = [
        samples[0].t,
        samples[samples.len() - 1].t.max(samples[0].t + 1.0),
    ];
    let x_of =
        |t: f64, width: usize| ((t - span[0]) / (span[1] - span[0])) as f32 * (width - 1) as f32;

    if redraw_series {
        // Speeds over the run
        let top = nice(
            samples
                .iter()
                .flat_map(|s| {
                    [s.water.speed_inside, s.water.speed_around]
                        .into_iter()
                        .chain(s.open.as_ref().map(|o| o.speed_inside))
                })
                .filter(|v| v.is_finite())
                .fold(0.05, f64::max),
        );
        let mut canvas = Canvas::new(WIDTH, SPEEDS_HEIGHT);
        let y_of = |v: f64| ((1.0 - v / top) * (SPEEDS_HEIGHT - 1) as f64) as f32;
        let lines: [Line; 3] = [
            (|s| s.open.as_ref().map(|o| o.speed_inside), OPEN),
            (|s| Some(s.water.speed_around), AROUND),
            (|s| Some(s.water.speed_inside), INSIDE),
        ];
        for (value, colour) in lines {
            polyline(
                &mut canvas,
                samples,
                |s| value(s).map(|v| (x_of(s.t, WIDTH), y_of(v))),
                colour,
                3.0,
            );
        }
        set(&mut images, &handles.speeds, canvas);
        // Flushing time, cut at the cap
        let mut canvas = Canvas::new(WIDTH, FLUSHING_HEIGHT);
        let y_of = |m: f64| {
            ((1.0 - m.min(FLUSHING_CAP) / FLUSHING_CAP) * (FLUSHING_HEIGHT - 1) as f64) as f32
        };
        for minutes in [10.0, 30.0] {
            canvas.dashed_row(y_of(minutes) as usize, [0, WIDTH], [120, 120, 120], 0.5);
        }
        polyline(
            &mut canvas,
            samples,
            |s| {
                s.water
                    .flushing_time
                    .is_finite()
                    .then(|| (x_of(s.t, WIDTH), y_of(s.water.flushing_time / 60.0)))
            },
            FLUSHING,
            3.0,
        );
        set(&mut images, &handles.flushing, canvas);
        for (label, mut text) in &mut labels {
            let s = match label {
                Label::Flushing => format!(
                    "flushing time of the pen (min; lines at 10 and 30, cut at {FLUSHING_CAP:.0})"
                ),
                Label::Speeds => legend(pen.has_open, Some(top)),
                _ => continue,
            };
            if text.0 != s {
                text.0 = s;
            }
        }
    }

    // The profile and the figures at the shown time
    let Some(now) = pen.at(playback.t) else {
        return;
    };
    let depth_max = pen.depths.last().copied().unwrap_or(1.0).max(1.0);
    let profiles: Vec<(&[f64], [u8; 3])> = [
        Some((now.water.profile_around.as_slice(), AROUND)),
        now.open
            .as_ref()
            .map(|o| (o.profile_inside.as_slice(), OPEN)),
        Some((now.water.profile_inside.as_slice(), INSIDE)),
    ]
    .into_iter()
    .flatten()
    .collect();
    let top = nice(
        profiles
            .iter()
            .flat_map(|(p, _)| p.iter().copied())
            .filter(|v| v.is_finite())
            .fold(0.05, f64::max),
    );
    let mut canvas = Canvas::new(PROFILE_WIDTH, PROFILE_HEIGHT);
    let to_px = |speed: f64, depth: f64| {
        (
            (speed / top) as f32 * (PROFILE_WIDTH - 1) as f32,
            (depth / depth_max) as f32 * (PROFILE_HEIGHT - 1) as f32,
        )
    };
    canvas.dashed_row(
        to_px(0.0, pen.net_depth).1 as usize,
        [0, PROFILE_WIDTH],
        [150, 150, 150],
        0.6,
    );
    for (profile, colour) in profiles {
        for (pair, depths) in profile.windows(2).zip(pen.depths.windows(2)) {
            if pair[0].is_finite() && pair[1].is_finite() {
                canvas.segment(
                    to_px(pair[0], depths[0]),
                    to_px(pair[1], depths[1]),
                    colour,
                    3.0,
                );
            }
        }
    }
    set(&mut images, &handles.profile, canvas);
    let w = &now.water;
    let flushing = if w.flushing_time.is_finite() {
        match w.flushing_time / 60.0 {
            m if m < 10.0 => format!("{m:.1} min"),
            m => format!("{m:.0} min"),
        }
    } else {
        "none".into()
    };
    let when = match &clock {
        Some(c) => format!("{} UTC", &c.0.format(now.t)[11..16]),
        None => format!("{:.1} h", now.t / 3600.0),
    };
    let mut figures = format!(
        "{when} · inside {:.3} · around {:.3} m/s · in {:.0} m³/s · flushing {flushing}",
        w.speed_inside, w.speed_around, w.inflow
    );
    if let Some(o) = &now.open {
        figures += &format!(
            "\nwithout the farm: {:.3} m/s, inflow {:.0} m³/s; inside at {:.2} of it",
            o.speed_inside,
            o.inflow,
            w.speed_inside / o.speed_inside
        );
    }
    for (label, mut text) in &mut labels {
        let s = match label {
            Label::Figures => figures.clone(),
            Label::Profile => format!(
                "speed with depth now: 0 to {} m/s across, 0 to {depth_max:.0} m down \
                 (dashed: the net's bottom)",
                round(top)
            ),
            _ => continue,
        };
        if text.0 != s {
            text.0 = s;
        }
    }
}

fn set(images: &mut Assets<Image>, handle: &Handle<Image>, canvas: Canvas) {
    if let Some(mut image) = images.get_mut(handle) {
        image.data = Some(canvas.rgba);
    }
}

/// The samples' values as segments, broken where one has none.
fn polyline(
    canvas: &mut Canvas,
    samples: &[Sample],
    point: impl Fn(&Sample) -> Option<(f32, f32)>,
    colour: [u8; 3],
    width: f32,
) {
    for pair in samples.windows(2) {
        if let (Some(a), Some(b)) = (point(&pair[0]), point(&pair[1])) {
            canvas.segment(a, b, colour, width);
        }
    }
}

/// Keeps the markers at the shown time.
fn marker(
    playback: Res<Playback>,
    pen: Option<Res<Pen>>,
    mut nodes: Query<&mut Node, With<Marker>>,
) {
    let Some(pen) = pen else {
        return;
    };
    if !(playback.changed || pen.is_changed()) || pen.samples.is_empty() {
        return;
    }
    let (t0, t1) = (pen.samples[0].t, pen.samples[pen.samples.len() - 1].t);
    let f = ((playback.t - t0) / (t1 - t0).max(1e-9)).clamp(0.0, 1.0);
    for mut node in &mut nodes {
        node.left = Val::Percent(100.0 * f as f32);
    }
}

fn toggle(
    mut acts: MessageReader<Act>,
    pen: Option<ResMut<Pen>>,
    mut panel: Query<&mut Visibility, With<Panel>>,
) {
    let Some(mut pen) = pen else {
        return;
    };
    for _ in acts.read().filter(|a| a.0 == Action::Pen) {
        pen.on = !pen.on;
        for mut v in &mut panel {
            *v = if pen.on {
                Visibility::Inherited
            } else {
                Visibility::Hidden
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dgcom::source::NetBuild;

    #[test]
    fn the_pen_is_the_circular_cage_nearest_the_point() {
        let cages = [
            NetCage::circular([0.0, 0.0], 25.0, NetBuild::stiff(20.0, 0.25)),
            NetCage::circular_wall([100.0, 0.0], 25.5, NetBuild::stiff(15.0, 0.25), 3.0),
            NetCage::new(
                dgcom::mesh::Footprint::Polygon(vec![
                    [90.0, 90.0],
                    [95.0, 90.0],
                    [95.0, 95.0],
                ]),
                10.0,
                0.1,
            ),
        ];
        assert_eq!(
            nearest_pen(&cages, [80.0, 10.0]),
            Some(([100.0, 0.0], 25.5, 15.0))
        );
        assert_eq!(
            nearest_pen(&cages, [92.0, 92.0]),
            Some(([100.0, 0.0], 25.5, 15.0))
        );
        assert_eq!(nearest_pen(&cages[2..], [0.0, 0.0]), None);
    }

    #[test]
    fn the_axis_tops_are_round() {
        assert_eq!(nice(0.43), 0.5);
        assert_eq!(nice(0.051), 0.06);
        assert_eq!(nice(1.2), 2.0);
        assert_eq!(round(nice(0.55)), "0.6");
        assert_eq!(round(2.0), "2");
    }
}
