//! A fish farm's current, the drag on it and its wake, from the frames of
//! finished runs (TODO F.1; `dgcom farm`, [`crate::case::CaseFile::farm_report`]).
//!
//! A run is sampled frame by frame ([`FarmRecord::sample`]) on a [`FarmGrid`]:
//! the depth-mean current on a square grid of points around the farm, at its
//! centre and at each cage's, every layer's speed at the cages, and the force
//! on the nets ([`force_on_cages`]). [`FarmCurrent`] is what one run says of
//! its farm; [`FarmWake`] is what the cages change, from the same case run
//! with and without them (the *open* run).
//!
//! # Means over the tide
//!
//! A residual is the mean over whole tidal periods, and the frames rarely
//! divide one. Every quantity is taken linear in time between its frames and
//! averaged over exactly the window ([`mean_weights`]): a tide of amplitude
//! `U` whose period the window is a multiple of leaves nothing but the
//! curvature the frames miss, where the plain mean of the frames in the window
//! leaves up to `U` times the frames' interval over the window.
//!
//! # The wake
//!
//! The relative speed deficit is `1 − ⟨|u|⟩/⟨|u_open|⟩`, the ratio of the mean
//! speeds and not the mean of the ratios, which slack water blows up. It is
//! taken for each direction of the tide apart (along the open current's
//! principal axis at the farm's centre, or against it), on the grid and along
//! the ray through the farm's centre with the open current of each frame.
//!
//! Where the flow sheds eddies the cages' disturbance grows until the two runs
//! no longer share them, and their difference measures that divergence as well
//! as the farm. [`FarmWake::departure`] shows when; a third run at a small
//! share of the drag (a *control*, whose departure is mostly divergence) gives
//! the noise floor of every number here (`notes/farm.md`, the ν sweep).

use crate::mesh::{Mesh2D, PointLocator2D};
use crate::operators::{DGOperators2D, GeometricFactors2D};
use crate::physics::cage_drag::{force_on_cages, net_fraction, net_reach_in};
use crate::solver::{Probe2D, WetDryConfig};
use crate::source::{CageDrag2D, NetCage};
use crate::vertical::SigmaGrid;

/// Below this speed (m/s) of the open current at the farm's centre a frame is
/// slack water, of neither direction.
pub const SLACK_SPEED: f64 = 0.02;
/// Below this speed (m/s) of the open current a point has no deficit in that
/// frame.
const POINT_MIN_SPEED: f64 = 0.01;
/// Distances (m) from the farm's centre along the current where the deficit is
/// taken (negative: up-current).
pub const RAY_M: [f64; 15] = [
    -400.0, -200.0, -100.0, 0.0, 50.0, 100.0, 150.0, 200.0, 300.0, 400.0, 600.0, 800.0, 1000.0,
    1200.0, 1400.0,
];
/// The deficits whose area is taken.
pub const WAKE_LEVELS: [f64; 3] = [0.05, 0.1, 0.2];
/// The departure from the open run is taken within this distance (m) of the
/// farm's centre and beyond it.
pub const NEAR_M: f64 = 500.0;
/// The residual's change is taken within these distances (m) of the farm's
/// centre.
pub const RESIDUAL_RADII_M: [f64; 3] = [250.0, 500.0, 1000.0];

/// Speed of a velocity (m/s).
fn speed([u, v]: [f64; 2]) -> f64 {
    u.hypot(v)
}

/// The direction the vector `[east, north]` points to (degrees clockwise from
/// north).
pub fn heading([east, north]: [f64; 2]) -> f64 {
    east.atan2(north).to_degrees().rem_euclid(360.0)
}

/// A sampled velocity in `f64`.
fn wide(v: [f32; 2]) -> [f64; 2] {
    v.map(f64::from)
}

/// The weights of a mean over `[from, to]` of a record linear between its
/// ascending `times`: they sum to 1, and a frame outside the window has one
/// if the window starts or ends between it and the next. Zero where the
/// record does not reach the window.
pub fn mean_weights(times: &[f64], [from, to]: [f64; 2]) -> Vec<f64> {
    let mut weights = vec![0.0; times.len()];
    for i in 1..times.len() {
        let (a, b) = (times[i - 1], times[i]);
        let (lo, hi) = (a.max(from), b.min(to));
        if hi > lo {
            // The two frames' hat functions are linear: the midpoint is exact
            let middle = 0.5 * (lo + hi);
            weights[i - 1] += (hi - lo) * (b - middle) / (b - a);
            weights[i] += (hi - lo) * (middle - a) / (b - a);
        }
    }
    let sum: f64 = weights.iter().sum();
    if sum > 0.0 {
        weights.iter_mut().for_each(|w| *w /= sum);
    }
    weights
}

/// Where the runs are sampled: a square grid of points around a farm, its
/// centre and its cages' centres.
pub struct FarmGrid {
    cages: Vec<NetCage>,
    /// Centre and radius of each cage
    circles: Vec<([f64; 2], f64)>,
    centre: [f64; 2],
    spacing: f64,
    /// `n × n` points from `origin`, row by row (`None` outside the mesh)
    n: usize,
    origin: [f64; 2],
    probes: Vec<Option<Probe2D>>,
    centre_probe: Probe2D,
    cage_probes: Vec<Probe2D>,
}

impl FarmGrid {
    /// Points every `spacing` m within `half_width` m east, west, north and
    /// south of the centre of `cages` on `mesh`. `None` if there are no round
    /// cages (circles or rings), or the farm is not on the mesh.
    pub fn new(
        mesh: &Mesh2D,
        ops: &DGOperators2D,
        cages: &[NetCage],
        half_width: f64,
        spacing: f64,
    ) -> Option<Self> {
        let circles: Vec<([f64; 2], f64)> = cages
            .iter()
            .map(|c| c.footprint.circle())
            .collect::<Option<_>>()?;
        if circles.is_empty() {
            return None;
        }
        let count = circles.len() as f64;
        let centre = [0, 1].map(|d| circles.iter().map(|(c, _)| c[d]).sum::<f64>() / count);
        let locator = PointLocator2D::new(mesh);
        let probe = |p: [f64; 2]| Probe2D::at(&locator, ops, p);
        let centre_probe = probe(centre)?;
        let cage_probes = circles
            .iter()
            .map(|(c, _)| probe(*c))
            .collect::<Option<_>>()?;
        // The farm's centre is the middle point
        let half = (half_width / spacing).round().max(1.0) as usize;
        let n = 2 * half + 1;
        let origin = centre.map(|c| c - half as f64 * spacing);
        let mut grid = Self {
            cages: cages.to_vec(),
            circles,
            centre,
            spacing,
            n,
            origin,
            probes: Vec::new(),
            centre_probe,
            cage_probes,
        };
        grid.probes = (0..n * n).map(|i| probe(grid.point(i))).collect();
        Some(grid)
    }

    /// The cages.
    pub fn cages(&self) -> &[NetCage] {
        &self.cages
    }

    /// Centre and radius (m) of each cage.
    pub fn circles(&self) -> &[([f64; 2], f64)] {
        &self.circles
    }

    /// The mean of the cages' centres.
    pub fn centre(&self) -> [f64; 2] {
        self.centre
    }

    /// Radius (m) of the disc about the centre that holds every cage.
    pub fn farm_radius(&self) -> f64 {
        self.circles
            .iter()
            .map(|&(c, r)| speed(self.from_centre(c)) + r)
            .fold(0.0, f64::max)
    }

    /// The probe at each cage's centre.
    pub fn cage_probes(&self) -> &[Probe2D] {
        &self.cage_probes
    }

    /// Number of grid points.
    pub fn n_points(&self) -> usize {
        self.probes.len()
    }

    /// Position of grid point `i` (m).
    pub fn point(&self, i: usize) -> [f64; 2] {
        [
            self.origin[0] + (i % self.n) as f64 * self.spacing,
            self.origin[1] + (i / self.n) as f64 * self.spacing,
        ]
    }

    /// `p` from the farm's centre (m).
    pub fn from_centre(&self, p: [f64; 2]) -> [f64; 2] {
        [p[0] - self.centre[0], p[1] - self.centre[1]]
    }

    /// How far the farm reaches down a current of direction `d` (a unit
    /// vector) from its centre (m).
    fn edge(&self, d: [f64; 2]) -> f64 {
        self.circles
            .iter()
            .map(|&(c, r)| {
                let [x, y] = self.from_centre(c);
                x * d[0] + y * d[1] + r
            })
            .fold(f64::NEG_INFINITY, f64::max)
    }

    /// One frame's `field` on the grid at `p`, bilinear between the four
    /// points round it; `None` unless all four are wet.
    fn at(&self, field: &[[f32; 2]], p: [f64; 2]) -> Option<[f64; 2]> {
        let [fx, fy] = [0, 1].map(|d| (p[d] - self.origin[d]) / self.spacing);
        if fx < 0.0 || fy < 0.0 {
            return None;
        }
        // The last row and column belong to the cells before them
        let cell = |f: f64| (f.floor() as usize).min(self.n - 2);
        let (i, j) = (cell(fx), cell(fy));
        let (a, b) = (fx - i as f64, fy - j as f64);
        if a > 1.0 || b > 1.0 {
            return None;
        }
        let mut out = [0.0; 2];
        for (dj, wj) in [(0, 1.0 - b), (1, b)] {
            for (di, wi) in [(0, 1.0 - a), (1, a)] {
                let value = wide(field[(j + dj) * self.n + i + di]);
                if value[0].is_nan() {
                    return None;
                }
                out[0] += wi * wj * value[0];
                out[1] += wi * wj * value[1];
            }
        }
        Some(out)
    }
}

/// One frame of a run: the surface over the bed, a value per node, and the
/// layers' velocity on `sigma`, `[node][level]`. A 2D run's is one layer
/// ([`SigmaGrid::uniform`]`(1)`) of its depth mean.
#[derive(Clone, Copy)]
pub struct FarmFrame<'a> {
    /// Model time (s)
    pub t: f64,
    /// Surface elevation at every node (m)
    pub eta: &'a [f32],
    /// Bed elevation at every node (m)
    pub bed: &'a [f64],
    /// The depth-mean velocity at every node (m/s)
    pub mean: [&'a [f32]; 2],
    /// The σ-levels
    pub sigma: &'a SigmaGrid,
    /// The layers' velocity (m/s)
    pub layers: [&'a [f32]; 2],
}

/// What a run's frames say of the farm, frame after frame.
#[derive(Clone, Debug, Default)]
pub struct FarmRecord {
    /// The frames' times (s)
    times: Vec<f64>,
    /// The depth-mean current on the grid, `[time × point]`, NaN where dry
    /// or outside the mesh
    grid: Vec<[f32; 2]>,
    /// The depth-mean current at the farm's centre (0 if dry)
    centre: Vec<[f64; 2]>,
    /// The water's surface there (m; 0 if dry)
    surface: Vec<f64>,
    /// The force on each cage (N), `[time × cage]`
    force: Vec<[f64; 2]>,
    /// σ at the layers' centres
    sigma: Vec<f64>,
    /// The depth-mean speed at each cage's centre, `[time × cage]`
    cage_speed: Vec<f64>,
    /// The depth of the water there (0 if dry)
    cage_depth: Vec<f64>,
    /// Each layer's speed there, `[time × cage × level]`
    layer_speed: Vec<f64>,
    /// There, the water within the net's depth and below it: its height (m)
    /// and the integral of the speed over it, `[time × cage]`
    nets: Vec<[[f64; 2]; 2]>,
    /// The share of its still depth each net reaches in the current there
    /// ([`net_reach_in`]), `[time × cage]`; 1 where dry
    reach: Vec<f64>,
}

impl FarmRecord {
    /// Record `frame` on `grid`, with the force on each cage by its own
    /// `drag` on the run's mesh, in the grid's order (`None` for a run without
    /// any).
    pub fn sample(
        &mut self,
        grid: &FarmGrid,
        frame: &FarmFrame,
        drag: Option<(&[CageDrag2D], &GeometricFactors2D)>,
    ) {
        let h_dry = WetDryConfig::DEFAULT_H_DRY;
        let FarmFrame {
            eta, bed, sigma, ..
        } = *frame;
        // The depth and the depth-mean current at a probe, if wet
        let mean = |probe: &Probe2D| {
            let column = probe.column(eta, bed, sigma);
            (column.depth() > h_dry).then(|| column.depth_mean_velocity(frame.mean))
        };
        self.times.push(frame.t);
        self.grid.extend(grid.probes.iter().map(|probe| {
            probe
                .as_ref()
                .and_then(mean)
                .map_or([f32::NAN; 2], |u| u.map(|u| u as f32))
        }));
        let centre = mean(&grid.centre_probe);
        self.centre.push(centre.unwrap_or([0.0; 2]));
        let probe = &grid.centre_probe;
        self.surface.push(centre.map_or(0.0, |_| {
            probe.column(eta, bed, sigma).depth() + probe.evaluate_field(bed)
        }));

        self.sigma = sigma.sigma_rho().to_vec();
        for (probe, cage) in grid.cage_probes.iter().zip(&grid.cages) {
            let column = probe.column(eta, bed, sigma);
            let depth = if column.depth() > h_dry {
                column.depth()
            } else {
                0.0
            };
            self.cage_depth.push(depth);
            self.cage_speed.push(mean(probe).map_or(0.0, speed));
            let mut nets = [[0.0; 2]; 2];
            for (l, &ds) in sigma.d_sigma().iter().enumerate() {
                if depth == 0.0 {
                    self.layer_speed.push(0.0);
                    continue;
                }
                let s = speed(column.layer_velocity(frame.layers, l));
                self.layer_speed.push(s);
                let inside = net_fraction(sigma, l, cage.net_depth, depth);
                for (part, share) in nets.iter_mut().zip([inside, 1.0 - inside]) {
                    part[0] += share * ds * depth;
                    part[1] += share * ds * depth * s;
                }
            }
            self.nets.push(nets);
            self.reach.push(if depth > 0.0 {
                net_reach_in(
                    cage.give,
                    cage.drag_depth,
                    [sigma.sigma_w(), sigma.d_sigma()],
                    depth,
                    |l| column.layer_velocity(frame.layers, l),
                )
            } else {
                1.0
            });
        }

        let depth = |i: usize| f64::from(eta[i]) - bed[i];
        let nl = sigma.n_levels();
        let velocity = |i: usize, l: usize| frame.layers.map(|u| f64::from(u[i * nl + l]));
        match drag {
            None => self.force.extend(grid.cages.iter().map(|_| [0.0; 2])),
            Some((cages, geom)) => self.force.extend(
                cages
                    .iter()
                    .map(|cage| force_on_cages(cage, geom, sigma, h_dry, depth, velocity)),
            ),
        }
    }

    /// The frames' times (s).
    pub fn times(&self) -> &[f64] {
        &self.times
    }

    /// The depth-mean current at the farm's centre in each frame (m/s).
    pub fn centre(&self) -> &[[f64; 2]] {
        &self.centre
    }

    /// The water's surface there in frame `k` (m).
    pub fn surface(&self, k: usize) -> f64 {
        self.surface[k]
    }

    /// The force on each cage in frame `k` (N).
    pub fn cage_force(&self, k: usize) -> &[[f64; 2]] {
        let n = self.force.len() / self.times.len();
        &self.force[k * n..(k + 1) * n]
    }

    /// The force on the farm in frame `k` (N).
    pub fn force(&self, k: usize) -> [f64; 2] {
        let cages = self.cage_force(k).iter();
        cages.fold([0.0; 2], |sum, f| [sum[0] + f[0], sum[1] + f[1]])
    }

    /// Frame `k` on the grid.
    fn frame(&self, k: usize) -> &[[f32; 2]] {
        let n = self.grid.len() / self.times.len();
        &self.grid[k * n..(k + 1) * n]
    }
}

/// The frames with a weight in `weights`, and it.
fn weighted(weights: &[f64]) -> impl Iterator<Item = (usize, f64)> {
    let of = weights.iter().copied().enumerate();
    of.filter(|&(_, w)| w > 0.0)
}

/// A run's current at the farm and the drag on it over a window of time: its
/// means are those of [`mean_weights`], its largest values the frames'.
#[derive(Clone, Debug)]
pub struct FarmCurrent {
    /// Mean speed of the depth-mean current at the farm's centre (m/s)
    pub mean_speed: f64,
    /// Its largest speed (m/s)
    pub max_speed: f64,
    /// The residual (mean) current there (m/s)
    pub residual: [f64; 2],
    /// Mean speed at each cage's centre (m/s, depth mean)
    pub cage_speeds: Vec<f64>,
    /// Over the cages, per layer from the bed up: the mean depth of the
    /// layer's centre (m) and its mean speed (m/s); one layer in 2D
    pub layers: Vec<[f64; 2]>,
    /// The mean speed of the water at the cages' centres within their nets'
    /// depth and below it (m/s; NaN where the nets reach the bed)
    pub net_speeds: [f64; 2],
    /// The share of its still depth each net reaches in the current at its
    /// cage's centre, on average and at the least; the volume it keeps is
    /// that or up to a tenth less (`crate::source::NetBuild`)
    pub net_reach: Vec<[f64; 2]>,
    /// Mean size of the force on the farm (N)
    pub mean_drag: f64,
    /// Its largest size (N), and when (s)
    pub max_drag: (f64, f64),
    /// The residual current at each grid point (m/s), NaN where a frame was
    /// dry
    pub grid_residual: Vec<[f64; 2]>,
    /// The mean speed at each grid point (m/s), likewise
    pub grid_speed: Vec<f64>,
}

impl FarmCurrent {
    /// `record` on `grid` over the window of `weights` ([`mean_weights`] of
    /// its times).
    pub fn over(grid: &FarmGrid, record: &FarmRecord, weights: &[f64]) -> Self {
        let mean = |value: &dyn Fn(usize) -> f64| -> f64 {
            weighted(weights).map(|(k, w)| w * value(k)).sum()
        };
        let largest = |value: &dyn Fn(usize) -> f64| {
            weighted(weights)
                .map(|(k, _)| (value(k), record.times[k]))
                .fold((0.0, f64::NAN), |a, b| if b.0 > a.0 { b } else { a })
        };
        let (n_cages, n_levels) = (grid.cages.len(), record.sigma.len());

        let mut layers = vec![[0.0; 3]; n_levels];
        let mut nets = [[0.0; 2]; 2];
        for (k, w) in weighted(weights) {
            for at in k * n_cages..(k + 1) * n_cages {
                let depth = record.cage_depth[at];
                if depth == 0.0 {
                    continue;
                }
                for (l, sums) in layers.iter_mut().enumerate() {
                    sums[0] += w * -record.sigma[l] * depth;
                    sums[1] += w * record.layer_speed[at * n_levels + l];
                    sums[2] += w;
                }
                for (sums, part) in nets.iter_mut().zip(record.nets[at]) {
                    sums[0] += w * part[0];
                    sums[1] += w * part[1];
                }
            }
        }

        let mut grid_residual = vec![[0.0; 2]; grid.n_points()];
        let mut grid_speed = vec![0.0; grid.n_points()];
        for (k, w) in weighted(weights) {
            let sums = grid_residual.iter_mut().zip(&mut grid_speed);
            for ((mean, mean_speed), &u) in sums.zip(record.frame(k)) {
                let u = wide(u);
                mean[0] += w * u[0];
                mean[1] += w * u[1];
                *mean_speed += w * speed(u);
            }
        }
        Self {
            mean_speed: mean(&|k| speed(record.centre[k])),
            max_speed: largest(&|k| speed(record.centre[k])).0,
            residual: [0, 1].map(|d| mean(&|k| record.centre[k][d])),
            cage_speeds: (0..n_cages)
                .map(|c| mean(&|k| record.cage_speed[k * n_cages + c]))
                .collect(),
            layers: layers.iter().map(|s| [s[0] / s[2], s[1] / s[2]]).collect(),
            // Below 1 mm on average the nets reach the bed
            net_speeds: nets.map(|[height, sum]| {
                if height > 1e-3 {
                    sum / height
                } else {
                    f64::NAN
                }
            }),
            net_reach: (0..n_cages)
                .map(|c| {
                    let reach = |k: usize| record.reach[k * n_cages + c];
                    let frames = weighted(weights).map(|(k, _)| reach(k));
                    [mean(&reach), frames.fold(1.0, f64::min)]
                })
                .collect(),
            mean_drag: mean(&|k| speed(record.force(k))),
            max_drag: largest(&|k| speed(record.force(k))),
            grid_residual,
            grid_speed,
        }
    }
}

/// The tide's two directions at a farm's centre: along the principal axis of
/// the current there, and against it.
#[derive(Clone, Debug)]
pub struct FarmTide {
    /// The principal axis (a unit vector, east or due north)
    pub axis: [f64; 2],
    /// The current's standard deviation along the axis and across it (m/s)
    pub deviation: [f64; 2],
    /// Per direction, the mean direction of the current ([`heading`]; the
    /// axis's own without a frame)
    pub headings: [f64; 2],
    /// Per direction, its share of the window's time; the rest is slack water
    /// ([`SLACK_SPEED`])
    pub share: [f64; 2],
    /// Per direction, how far the farm reaches down-current from its centre (m)
    pub edge: [f64; 2],
    /// Each frame's direction (0 along the axis, 1 against it) and the unit
    /// vector of its current; `None` at slack water and outside the window
    frames: Vec<Option<(usize, [f64; 2])>>,
}

impl FarmTide {
    /// The directions of `record`'s current at the centre of `grid` over the
    /// window of `weights`.
    pub fn of(grid: &FarmGrid, record: &FarmRecord, weights: &[f64]) -> Self {
        let sum = |value: &dyn Fn([f64; 2]) -> f64| -> f64 {
            weighted(weights)
                .map(|(k, w)| w * value(record.centre[k]))
                .sum()
        };
        let mean = [sum(&|u| u[0]), sum(&|u| u[1])];
        let covariance = |a: usize, b: usize| sum(&|u| (u[a] - mean[a]) * (u[b] - mean[b]));
        let (uu, vv, uv) = (covariance(0, 0), covariance(1, 1), covariance(0, 1));
        let angle = 0.5 * (2.0 * uv).atan2(uu - vv);
        let axis = [angle.cos(), angle.sin()];
        let half_width = (0.5 * (uu - vv)).hypot(uv);
        let deviation = [half_width, -half_width].map(|h| (0.5 * (uu + vv) + h).max(0.0).sqrt());

        let mut tide = Self {
            axis,
            deviation,
            headings: [heading(axis), heading(axis.map(|a| -a))],
            share: [0.0; 2],
            edge: [0.0; 2],
            frames: vec![None; weights.len()],
        };
        let mut direction = [[0.0; 2]; 2];
        for (k, w) in weighted(weights) {
            let u = record.centre[k];
            let s = speed(u);
            if s < SLACK_SPEED {
                continue;
            }
            let d = u.map(|u| u / s);
            let class = usize::from(d[0] * axis[0] + d[1] * axis[1] < 0.0);
            tide.frames[k] = Some((class, d));
            tide.share[class] += w;
            tide.edge[class] += w * grid.edge(d);
            direction[class][0] += w * d[0];
            direction[class][1] += w * d[1];
        }
        for class in 0..2 {
            if tide.share[class] > 0.0 {
                tide.edge[class] /= tide.share[class];
                tide.headings[class] = heading(direction[class]);
            }
        }
        tide
    }
}

/// How far the residual current moved within a distance of the farm.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResidualChange {
    /// The distance from the farm's centre (m)
    pub radius: f64,
    /// The mean speed of the open run's residual there (m/s)
    pub open: f64,
    /// The mean size of the change (m/s)
    pub mean: f64,
    /// The largest change (m/s), and where from the farm's centre (m)
    pub largest: (f64, [f64; 2]),
}

/// What a run's cages change of the current: the run against the same case
/// without cages (see the module docs).
#[derive(Clone, Debug)]
pub struct FarmWake {
    /// Per direction of the tide, the deficit at each distance of [`RAY_M`]
    /// along the current through the farm's centre (NaN without frames)
    pub along: [[f64; RAY_M.len()]; 2],
    /// Per direction, the mean area (m²) where a frame's deficit is above
    /// each of [`WAKE_LEVELS`]
    pub area: [[f64; WAKE_LEVELS.len()]; 2],
    /// Per grid point and direction, the deficit (NaN without frames)
    pub map: Vec<[f64; 2]>,
    /// Per frame, in the window or not, the RMS of the difference of the two
    /// runs' currents over that of the open one's current over the window, at
    /// the grid points within [`NEAR_M`] of the farm's centre and beyond it
    /// (NaN without points). Over the frame's own current it would jump at
    /// slack water, where the runs differ no more than before.
    pub departure: Vec<[f64; 2]>,
    /// The residual's change within each of [`RESIDUAL_RADII_M`]
    pub residual: Vec<ResidualChange>,
}

/// The relative deficit of the summed speeds `[open, with]`.
fn deficit([open, with]: [f64; 2]) -> f64 {
    if open > 0.0 {
        1.0 - with / open
    } else {
        f64::NAN
    }
}

impl FarmWake {
    /// `run` against `open` on `grid`, both of the same frames (as many, at
    /// the same times), over the window of `weights`, whose directions are
    /// `tide` (the open run's).
    ///
    /// # Panics
    /// If the two have not as many frames.
    pub fn between(
        grid: &FarmGrid,
        [open, run]: [(&FarmRecord, &FarmCurrent); 2],
        tide: &FarmTide,
        weights: &[f64],
    ) -> Self {
        let ((open, open_current), (run, current)) = (open, run);
        assert_eq!(open.times.len(), run.times.len(), "the runs' frames");
        let cell = grid.spacing * grid.spacing;
        let mut along = [[[0.0; 2]; RAY_M.len()]; 2];
        let mut area = [[0.0; WAKE_LEVELS.len()]; 2];
        let mut map = vec![[[0.0; 2]; 2]; grid.n_points()];
        for (k, w) in weighted(weights) {
            let Some((class, d)) = tide.frames[k] else {
                continue;
            };
            let (a, b) = (open.frame(k), run.frame(k));
            for (sums, distance) in along[class].iter_mut().zip(RAY_M) {
                let p = [0, 1].map(|i| grid.centre[i] + distance * d[i]);
                if let (Some(a), Some(b)) = (grid.at(a, p), grid.at(b, p))
                    && speed(a) >= POINT_MIN_SPEED
                {
                    sums[0] += w * speed(a);
                    sums[1] += w * speed(b);
                }
            }
            for ((&a, &b), sums) in a.iter().zip(b).zip(&mut map) {
                let (a, b) = (speed(wide(a)), speed(wide(b)));
                if a.is_nan() || b.is_nan() || a < POINT_MIN_SPEED {
                    continue;
                }
                for (area, level) in area[class].iter_mut().zip(WAKE_LEVELS) {
                    if 1.0 - b / a > level {
                        *area += w * cell;
                    }
                }
                sums[class][0] += w * a;
                sums[class][1] += w * b;
            }
        }
        for (area, share) in area.iter_mut().zip(tide.share) {
            area.iter_mut()
                .for_each(|a| *a /= if share > 0.0 { share } else { 1.0 });
        }
        Self {
            along: along.map(|ray| ray.map(deficit)),
            area,
            map: map.iter().map(|sums| sums.map(deficit)).collect(),
            departure: departures(grid, open, run, weights),
            residual: residual_changes(grid, &open_current.grid_residual, &current.grid_residual),
        }
    }
}

/// [`FarmWake::departure`].
fn departures(
    grid: &FarmGrid,
    open: &FarmRecord,
    run: &FarmRecord,
    weights: &[f64],
) -> Vec<[f64; 2]> {
    let far: Vec<bool> = (0..grid.n_points())
        .map(|i| speed(grid.from_centre(grid.point(i))) > NEAR_M)
        .collect();
    // Near and far, the means over the points wet in both runs of |u − u_open|²
    // and |u_open|²
    let squares = |k: usize| {
        let mut sums = [[0.0; 3]; 2];
        for ((&a, &b), &far) in open.frame(k).iter().zip(run.frame(k)).zip(&far) {
            let (a, b) = (wide(a), wide(b));
            if a[0].is_nan() || b[0].is_nan() {
                continue;
            }
            let zone = &mut sums[usize::from(far)];
            zone[0] += (b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2);
            zone[1] += a[0] * a[0] + a[1] * a[1];
            zone[2] += 1.0;
        }
        sums.map(|[difference, open, count]| [difference / count, open / count])
    };
    let frames: Vec<_> = (0..open.times.len()).map(squares).collect();
    let current = [0, 1].map(|zone| {
        weighted(weights)
            .map(|(k, w)| w * frames[k][zone][1])
            .sum::<f64>()
    });
    frames
        .iter()
        .map(|zones| [0, 1].map(|zone| (zones[zone][0] / current[zone]).sqrt()))
        .collect()
}

/// [`FarmWake::residual`]: the change from the residual `open` to `run` at the
/// grid points that were wet in both throughout.
fn residual_changes(grid: &FarmGrid, open: &[[f64; 2]], run: &[[f64; 2]]) -> Vec<ResidualChange> {
    let mut changes = Vec::new();
    for radius in RESIDUAL_RADII_M {
        let (mut count, mut open_sum, mut sum) = (0.0, 0.0, 0.0);
        let mut largest = (0.0, [0.0; 2]);
        for (i, (a, b)) in open.iter().zip(run).enumerate() {
            let at = grid.from_centre(grid.point(i));
            let change = speed([b[0] - a[0], b[1] - a[1]]);
            if change.is_nan() || speed(at) > radius {
                continue;
            }
            count += 1.0;
            open_sum += speed(*a);
            sum += change;
            if change > largest.0 {
                largest = (change, at);
            }
        }
        if count > 0.0 {
            changes.push(ResidualChange {
                radius,
                open: open_sum / count,
                mean: sum / count,
                largest,
            });
        }
    }
    changes
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::Footprint;
    use crate::source::RHO_WATER;
    use std::f64::consts::{PI, TAU};

    const PERIOD: f64 = 12.42 * 3600.0;

    /// The mean over whole periods of a tide, whose frames do not divide
    /// them, is its residual; the frames' plain mean is not.
    #[test]
    fn the_mean_over_whole_periods_leaves_no_tide() {
        let times: Vec<f64> = (0..=31).map(|h| 3600.0 * f64::from(h)).collect();
        let u = |t: f64| 0.03 + 0.5 * (TAU * t / PERIOD + 1.0).sin();
        // One period, from between two frames to between two others
        let window = [6.3 * 3600.0, 6.3 * 3600.0 + PERIOD];
        let w = mean_weights(&times, window);
        assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-14);
        assert!(w[5] == 0.0 && w[6] > 0.0 && w[19] > 0.0 && w[20] == 0.0);
        let mean: f64 = w.iter().zip(&times).map(|(w, &t)| w * u(t)).sum();
        assert!((mean - 0.03).abs() < 5e-4, "{mean}");
        let inside: Vec<f64> = times
            .iter()
            .filter(|&&t| t >= window[0] && t <= window[1])
            .map(|&t| u(t))
            .collect();
        let plain = inside.iter().sum::<f64>() / inside.len() as f64;
        assert!((plain - 0.03).abs() > 5e-3, "{plain}");
        // A linear record exactly, over any window
        let w = mean_weights(&times, [1000.0, 9000.0]);
        let mean: f64 = w.iter().zip(&times).map(|(w, t)| w * t).sum();
        assert!((mean - 5000.0).abs() < 1e-9, "{mean}");
        assert_eq!(mean_weights(&times, [2e6, 3e6]), vec![0.0; 32]);
    }

    /// A 3 km box of flat bed with two cages north and south of (1500, 1500).
    struct Sea {
        mesh: Mesh2D,
        ops: DGOperators2D,
        geom: GeometricFactors2D,
        grid: FarmGrid,
        cages: Vec<NetCage>,
    }

    const DEPTH: f64 = 30.0;
    const NET: f64 = 12.0;
    const DRAG: f64 = 0.02;
    const RADIUS: f64 = 25.0;

    impl Sea {
        fn new() -> Self {
            let mesh = Mesh2D::uniform_rectangle(0.0, 3000.0, 0.0, 3000.0, 30, 30);
            let ops = DGOperators2D::new(2);
            let geom = GeometricFactors2D::compute(&mesh, &ops);
            let cages: Vec<NetCage> = [1460.0, 1540.0]
                .map(|y| {
                    let center = [1500.0, y];
                    let circle = Footprint::Circle {
                        center,
                        radius: RADIUS,
                    };
                    NetCage::new(circle, NET, DRAG)
                })
                .to_vec();
            let grid = FarmGrid::new(&mesh, &ops, &cages, 1200.0, 25.0).unwrap();
            Self {
                mesh,
                ops,
                geom,
                grid,
                cages,
            }
        }

        /// The record of the current `u(x, y, t, σ)` on `levels` layers, a
        /// frame every 15 minutes of `hours`.
        fn record(
            &self,
            hours: usize,
            levels: usize,
            u: impl Fn([f64; 2], f64, f64) -> [f64; 2],
        ) -> FarmRecord {
            let sigma = SigmaGrid::uniform(levels);
            let drag: Vec<CageDrag2D> = self
                .cages
                .iter()
                .map(|c| CageDrag2D::new(&self.mesh, &self.ops, std::slice::from_ref(c)))
                .collect();
            let nodes: Vec<[f64; 2]> = crate::types::ElementIndex::iter(self.mesh.n_elements)
                .flat_map(|k| {
                    let ops = &self.ops;
                    let mesh = &self.mesh;
                    (0..ops.n_nodes)
                        .map(move |i| mesh.reference_to_physical(k, ops.nodes_r[i], ops.nodes_s[i]))
                })
                .collect();
            let bed = vec![-DEPTH; nodes.len()];
            let eta = vec![0.0f32; nodes.len()];
            let mut record = FarmRecord::default();
            for frame in 0..=4 * hours {
                let t = 900.0 * frame as f64;
                let mut layers = [Vec::new(), Vec::new()];
                let mut mean = [Vec::new(), Vec::new()];
                for &p in &nodes {
                    let mut sums = [0.0; 2];
                    for (&s, &ds) in sigma.sigma_rho().iter().zip(sigma.d_sigma()) {
                        let u = u(p, t, s);
                        for d in 0..2 {
                            layers[d].push(u[d] as f32);
                            sums[d] += ds * u[d];
                        }
                    }
                    for d in 0..2 {
                        mean[d].push(sums[d] as f32);
                    }
                }
                let frame = FarmFrame {
                    t,
                    eta: &eta,
                    bed: &bed,
                    mean: [&mean[0], &mean[1]],
                    sigma: &sigma,
                    layers: [&layers[0], &layers[1]],
                };
                record.sample(&self.grid, &frame, Some((&drag, &self.geom)));
            }
            record
        }
    }

    /// The tide along `d` at `t`, over a steady current across it.
    fn tide(t: f64) -> f64 {
        0.4 * (TAU * t / PERIOD).sin()
    }

    /// A tide along an axis whose run with cages has a band of water slower
    /// by a known share on the axis' line through the farm: the report gives
    /// the axis, both directions of the tide, the share on the ray and on the
    /// map, the band's area, the residual's change and the departure.
    #[test]
    fn a_known_wake_is_found_in_both_directions_of_the_tide() {
        let sea = Sea::new();
        let angle = 30.0_f64.to_radians();
        let d = [angle.cos(), angle.sin()];
        let across = |p: [f64; 2]| -(p[0] - 1500.0) * d[1] + (p[1] - 1500.0) * d[0];
        let along = |p: [f64; 2]| (p[0] - 1500.0) * d[0] + (p[1] - 1500.0) * d[1];
        let residual = 0.02;
        let open = |_: [f64; 2], t: f64, _: f64| d.map(|d| d * (tide(t) + residual));
        // A band 400 m wide of water 15 % slower, smooth at its edges for the
        // polynomials, from the farm's centre 600 m either way
        let shape = |p: [f64; 2]| {
            let side = |x: f64, half: f64| 0.5 * (1.0 - ((x.abs() - half) / 40.0).tanh());
            side(across(p), 200.0) * side(along(p), 600.0)
        };
        let caged =
            |p: [f64; 2], t: f64, s: f64| open(p, t, s).map(|u| u * (1.0 - 0.15 * shape(p)));
        let (open, caged) = (sea.record(13, 1, open), sea.record(13, 1, caged));
        let window = [1000.0, 1000.0 + PERIOD];
        let w = mean_weights(open.times(), window);
        let tide = FarmTide::of(&sea.grid, &open, &w);
        assert!((heading(tide.axis) - 60.0).abs() < 1e-4, "{:?}", tide.axis);
        assert!((tide.headings[0] - 60.0).abs() < 1e-4);
        assert!((tide.headings[1] - 240.0).abs() < 1e-4);
        assert!((tide.deviation[0] - 0.4 / 2f64.sqrt()).abs() < 1e-3);
        assert!(tide.deviation[1] < 1e-4, "{:?}", tide.deviation);
        // The farm reaches 40 sin 30° + 25 m down either current
        for edge in tide.edge {
            assert!((edge - (40.0 * angle.sin() + RADIUS)).abs() < 1e-4);
        }
        assert!(tide.share[0] > tide.share[1] && tide.share.iter().sum::<f64>() < 1.0);

        let current = |r| FarmCurrent::over(&sea.grid, r, &w);
        let (a, b) = (current(&open), current(&caged));
        assert!((a.residual[0] - residual * d[0]).abs() < 1e-5);
        assert!((a.residual[1] - residual * d[1]).abs() < 1e-5);
        assert!((b.mean_speed / a.mean_speed - 0.85).abs() < 1e-3);
        let wake = FarmWake::between(&sea.grid, [(&open, &a), (&caged, &b)], &tide, &w);
        let farthest = RAY_M.iter().position(|&x| x == 1000.0).unwrap();
        for ray in &wake.along {
            for (x, deficit) in RAY_M.iter().zip(ray) {
                if x.abs() <= 400.0 {
                    assert!((deficit - 0.15).abs() < 2e-3, "{x} m: {deficit}");
                }
            }
            assert!(ray[farthest].abs() < 1e-3);
            assert!(ray[RAY_M.len() - 1].is_nan(), "beyond the grid");
        }
        // Deficits over 5 and 10 %: the band where the shape is above a third
        // and two thirds; none over 20 %
        for area in wake.area {
            for (area, level) in area.iter().zip([1.0_f64 / 3.0, 2.0 / 3.0]) {
                let reach = 40.0 * (1.0 - 2.0 * level).atanh();
                let expect = 4.0 * (200.0 + reach) * (600.0 + reach);
                assert!((area / expect - 1.0).abs() < 0.03, "{area} for {expect}");
            }
            assert_eq!(area[2], 0.0);
        }
        let middle = sea.grid.n_points() / 2;
        assert_eq!(sea.grid.from_centre(sea.grid.point(middle)), [0.0; 2]);
        assert!(wake.map[middle].iter().all(|m| (m - 0.15).abs() < 1e-3));
        let near = &wake.residual[0];
        assert!((near.open - residual).abs() < 1e-5, "{near:?}");
        assert!((near.largest.0 - 0.15 * residual).abs() < 1e-4, "{near:?}");
        // As the tide's own speed over its RMS in the window, nothing at
        // slack water, and less beyond the band than in it
        let rms = weighted(&w).map(|(k, w)| w * speed(open.centre[k]).powi(2));
        let rms = rms.sum::<f64>().sqrt();
        let share = wake.departure[12][0] / (speed(open.centre[12]) / rms);
        assert!((0.05..0.15).contains(&share), "{share}");
        for ([near, far], &u) in wake.departure.iter().zip(&open.centre) {
            assert!((near - share * speed(u) / rms).abs() < 1e-6, "{near}");
            assert!(far <= near, "{near} {far}");
        }
        // A run against itself has no wake
        let none = FarmWake::between(&sea.grid, [(&open, &a), (&open, &a)], &tide, &w);
        assert_eq!(none.along[0][0], 0.0);
        assert_eq!(none.area, [[0.0; 3]; 2]);
        assert!(none.departure.iter().all(|d| *d == [0.0; 2]));
    }

    /// The force on the farm and the speeds inside the nets and below them in
    /// a sheared current on layers, and in its depth mean.
    #[test]
    fn a_sheared_current_loads_the_nets_layer_by_layer() {
        let sea = Sea::new();
        // 0.5 m/s in the upper half (15 m) and 0.1 below, eastward
        let sheared = |_: [f64; 2], _: f64, s: f64| [if s > -0.5 { 0.5 } else { 0.1 }, 0.0];
        let record = sea.record(1, 10, sheared);
        let w = mean_weights(record.times(), [0.0, 3600.0]);
        let current = FarmCurrent::over(&sea.grid, &record, &w);
        let area = 2.0 * PI * RADIUS * RADIUS;
        let force = |u: f64| 0.5 * RHO_WATER * DRAG * area * NET * u * u;
        assert!((current.mean_drag / force(0.5) - 1.0).abs() < 1e-3);
        assert!((current.max_drag.0 / force(0.5) - 1.0).abs() < 1e-3);
        // The nets end at 12 m, the fast water at 15
        let [inside, below] = current.net_speeds;
        assert!((inside - 0.5).abs() < 1e-6, "{inside}");
        let expect = (3.0 * 0.5 + 15.0 * 0.1) / 18.0;
        assert!((below - expect).abs() < 1e-6, "{below} for {expect}");
        assert_eq!(current.layers.len(), 10);
        assert!((current.layers[9][0] - 1.5).abs() < 1e-9);
        assert!((current.layers[9][1] - 0.5).abs() < 1e-6);
        assert!((current.layers[0][1] - 0.1).abs() < 1e-6);
        // The depth mean, 0.3 m/s, is a 2D run's
        assert!((current.mean_speed - 0.3).abs() < 1e-6);
        let mean = sea.record(1, 1, |_, _, _| [0.3, 0.0]);
        let current = FarmCurrent::over(&sea.grid, &mean, &w);
        assert!((current.mean_drag / force(0.3) - 1.0).abs() < 1e-3);
        assert!(current.net_speeds.iter().all(|s| (s - 0.3).abs() < 1e-6));
    }
}
