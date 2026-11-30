//! A 3D run's water around one net pen, on a regular grid for viewing: the
//! velocity, vertical velocity and temperature in a box around the pen at
//! every frame, the currents over the whole farm at a few depths, and the
//! net's exchange with the water around it (inflow through the net, the
//! flushing time of the pen's volume).
//!
//! ```text
//! cargo run --release --example pen_fields -- <run dir | run.dgsnap> \
//!     [pen=lon,lat] [half=60] [dx=3] [dz=1.5] [depth=30] \
//!     [farm_half=400] [farm_dx=8] [farm_depths=3,12] [series=<file>] [open=<run dir>] \
//!     [out=<dir>/pen_fields]
//! ```
//!
//! The pen is the snapshot's cage (`cage=` metadata, as a case run writes
//! them) nearest `pen` (default: the first). The fields are the element
//! polynomials evaluated at the grid's points (`Probe2D`), linear between the
//! layer centres in the vertical, at depths below the moving surface (the
//! net rides it). Points below the bed, outside the mesh or on land are
//! masked. The vertical velocity is not in the snapshot (the hydrostatic
//! model's `w` is diagnostic): it is rebuilt from continuity on the grid,
//! `∂w/∂z = −(∂u/∂x + ∂v/∂y)` by central differences, integrated up from the
//! bed's `w = u·∇B`, a picture of the up- and downwelling rather than a
//! measurement.
//!
//! The net's exchange per frame, on the cylinder of the net (radius `R`,
//! surface to the net depth, 128 × 1 m panels): the inflow `Q_in =
//! ∫ max(0, −u·n) dA` (m³/s), the flushing time `V/Q_in` of the pen's
//! volume `πR²d`, the mean speed inside the net and in the ring from 1.5 to
//! 2.5 R around it. `series` (a `[boundary.series]` file) adds the parent's
//! depth-mean current at the frames' times, the open water the farm sits in.
//! `open` (the same case run with `farm.drag_share = 0`, on the same mesh and
//! output times) adds the same water without the farm: the inflow through
//! the net's cylinder and the mean speed inside it there, so the pen's own
//! reduction is inside over the same place without cages, not only inside
//! over around (which the neighbouring pens' wakes reach).
//!
//! Written: `<out>.json` (the grids, the times, the cages, the exchange
//! series, the quantisation) and `<out>.bin` (the beds as f32, then per frame
//! the pen box's u, v, w and T and the farm's u, v per depth as bytes; layout
//! in the JSON). `viz/pen/index.html` shows them.

use std::collections::HashMap;
use std::error::Error;
use std::f64::consts::PI;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use dgcom::io::{
    CoordinateProjection, LocalProjection, SnapshotFrame, SnapshotHeader, SnapshotReader,
    read_timeseries_file,
};
use dgcom::mesh::PointLocator2D;
use dgcom::operators::DGOperators2D;
use dgcom::solver::Probe2D;

/// Velocities are stored as `i8` in steps of this (m/s): ±0.76 m/s
const UV_STEP: f64 = 0.006;
/// Vertical velocity in steps of this (m/s): ±2.5 cm/s
const W_STEP: f64 = 0.0002;
/// The byte of a masked point
const MASKED: i8 = i8::MIN;

/// A grid point's column: its probe, or none outside the mesh.
struct Column {
    probe: Option<Probe2D>,
}

/// One frame's fields evaluated at a column.
struct Sampler<'a> {
    header: &'a SnapshotHeader,
    nn: usize,
    nl: usize,
    /// Layer centres' depths per unit column depth, from the surface down
    unit_depths: Vec<f64>,
    fields: [usize; 4],
    element: Vec<f64>,
}

impl Sampler<'_> {
    /// `(column depth, [u, v, T] at each of `depths`)`, `None` per depth below
    /// the bed; `None` on land or outside the mesh.
    fn column(
        &mut self,
        frame: &SnapshotFrame,
        column: &Column,
        depths: &[f64],
    ) -> Option<(f64, Vec<Option<[f64; 3]>>)> {
        let probe = column.probe.as_ref()?;
        let k = probe.element().as_usize();
        let nodes = k * self.nn..(k + 1) * self.nn;
        for (e, j) in self.element.iter_mut().zip(nodes.clone()) {
            *e = f64::from(frame.eta[j]) - self.header.bathymetry[j];
        }
        let column_depth = probe.evaluate(&self.element);
        if column_depth < 0.5 {
            return None;
        }
        let nl = self.nl;
        let mut layer = |field: usize, l: usize| {
            for (e, j) in self.element.iter_mut().zip(nodes.clone()) {
                *e = f64::from(frame.layers[field][j * nl + l]);
            }
            probe.evaluate(&self.element)
        };
        // From the surface down: layer nl − 1 − i at unit_depths[i]
        let mut profile = Vec::with_capacity(nl);
        for l in (0..nl).rev() {
            profile.push([
                layer(self.fields[0], l),
                layer(self.fields[1], l),
                layer(self.fields[2], l),
            ]);
        }
        let at = |i: usize| self.unit_depths[i] * column_depth;
        let values = depths
            .iter()
            .map(|&d| {
                if d > column_depth {
                    return None;
                }
                if d <= at(0) {
                    return Some(profile[0]);
                }
                if d >= at(nl - 1) {
                    return Some(profile[nl - 1]);
                }
                let i = (1..nl).find(|&i| at(i) >= d).unwrap_or(nl - 1);
                let w = ((d - at(i - 1)) / (at(i) - at(i - 1))).clamp(0.0, 1.0);
                let (a, b) = (profile[i - 1], profile[i]);
                Some([0, 1, 2].map(|c| (1.0 - w) * a[c] + w * b[c]))
            })
            .collect();
        Some((column_depth, values))
    }
}

/// A regular horizontal grid of `n[0] × n[1]` columns from `origin` at
/// spacing `dx` (x fastest).
struct Grid {
    origin: [f64; 2],
    n: [usize; 2],
    columns: Vec<Column>,
}

impl Grid {
    fn new(
        locator: &PointLocator2D,
        ops: &DGOperators2D,
        centre: [f64; 2],
        half: f64,
        dx: f64,
    ) -> Self {
        let m = (half / dx).round() as usize;
        let n = [2 * m + 1, 2 * m + 1];
        let origin = [centre[0] - m as f64 * dx, centre[1] - m as f64 * dx];
        let columns = (0..n[1])
            .flat_map(|j| (0..n[0]).map(move |i| (i, j)))
            .map(|(i, j)| {
                let p = [origin[0] + i as f64 * dx, origin[1] + j as f64 * dx];
                Column {
                    probe: Probe2D::at(locator, ops, p),
                }
            })
            .collect();
        Self { origin, n, columns }
    }

    /// The bed elevation at every column (NaN outside the mesh).
    fn bed(&self, header: &SnapshotHeader, nn: usize) -> Vec<f32> {
        self.columns
            .iter()
            .map(|c| match &c.probe {
                Some(p) => {
                    let k = p.element().as_usize();
                    p.evaluate(&header.bathymetry[k * nn..(k + 1) * nn]) as f32
                }
                None => f32::NAN,
            })
            .collect()
    }
}

/// The run's snapshot: `path` itself, or the `.dgsnap` file in the
/// directory `path`.
fn snapshot_in(path: &Path) -> Result<PathBuf, Box<dyn Error>> {
    if path.is_dir() {
        Ok(fs::read_dir(path)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .find(|p| p.extension().is_some_and(|x| x == "dgsnap"))
            .ok_or(format!("no .dgsnap file in {}", path.display()))?)
    } else {
        Ok(path.to_path_buf())
    }
}

/// The net's cylinder: its columns with their outward normals, the panels'
/// depths and area.
struct Net<'a> {
    columns: &'a [(Column, [f64; 2])],
    panel_depths: &'a [f64],
    panel_area: f64,
}

impl Net<'_> {
    /// The inflow through the net in `frame`, `∫ max(0, −u·n) dA` (m³/s).
    fn inflow(&self, sampler: &mut Sampler, frame: &SnapshotFrame) -> f64 {
        let mut inflow = 0.0;
        for (column, normal) in self.columns {
            if let Some((_, values)) = sampler.column(frame, column, self.panel_depths) {
                for [a, b, _] in values.into_iter().flatten() {
                    inflow += (-(a * normal[0] + b * normal[1])).max(0.0) * self.panel_area;
                }
            }
        }
        inflow
    }
}

fn quantise(value: f64, step: f64) -> i8 {
    (value / step).round().clamp(-127.0, 127.0) as i8
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let usage = "usage: pen_fields <run dir | run.dgsnap> [pen=lon,lat] [half=60] [dx=3] [dz=1.5] \
                 [depth=30] [farm_half=400] [farm_dx=8] [farm_depths=3,12] [series=<file>] \
                 [open=<run dir>] [out=<dir>/pen_fields]";
    let input = args
        .iter()
        .find(|a| !a.contains('='))
        .map(PathBuf::from)
        .ok_or(usage)?;
    let options: HashMap<&str, &str> = args.iter().filter_map(|a| a.split_once('=')).collect();
    let number = |key: &str, default: f64| -> Result<f64, Box<dyn Error>> {
        Ok(options.get(key).map_or(Ok(default), |s| s.parse())?)
    };
    let snapshot_path = snapshot_in(&input)?;
    let dir = snapshot_path.parent().unwrap_or(Path::new("."));
    let out = options
        .get("out")
        .map_or_else(|| dir.join("pen_fields"), PathBuf::from);
    let (half, dx, dz, max_depth) = (
        number("half", 60.0)?,
        number("dx", 3.0)?,
        number("dz", 1.5)?,
        number("depth", 30.0)?,
    );
    let (farm_half, farm_dx) = (number("farm_half", 400.0)?, number("farm_dx", 8.0)?);
    let farm_depths: Vec<f64> = options
        .get("farm_depths")
        .unwrap_or(&"3,12")
        .split(',')
        .map(str::parse)
        .collect::<Result<_, _>>()?;

    let mut snapshot = SnapshotReader::open(&snapshot_path)?;
    let header = snapshot.header().clone();
    let levels = header.levels.clone().ok_or("not a 3D snapshot")?;
    let field = |name: &str| levels.field(name).ok_or(format!("no layered field {name}"));
    let fields = [field("u")?, field("v")?, field("temp")?, field("salt")?];
    let clock = header.clock.ok_or("the snapshot has no clock")?;
    let projection = match header
        .metadata("projection")
        .and_then(|p| p.strip_prefix("local,"))
        .and_then(|p| p.split_once(','))
    {
        Some((lat, lon)) => LocalProjection::new(lat.parse()?, lon.parse()?),
        None => return Err("the snapshot has no local projection".into()),
    };
    // The cages: x, y, radius, net depth
    let cages: Vec<[f64; 4]> = header
        .metadata
        .iter()
        .filter(|(k, _)| k == "cage")
        .map(|(_, v)| {
            let f: Vec<f64> = v.split(',').filter_map(|s| s.parse().ok()).collect();
            [f[0], f[1], f[2], f[3]]
        })
        .collect();
    if cages.is_empty() {
        return Err("the snapshot has no cages (`cage=` metadata)".into());
    }
    let target = match options.get("pen") {
        Some(p) => {
            let (lon, lat) = p.split_once(',').ok_or("pen=lon,lat")?;
            let (x, y) = projection.geo_to_xy(lat.parse()?, lon.parse()?);
            [x, y]
        }
        None => [cages[0][0], cages[0][1]],
    };
    let pen = *cages
        .iter()
        .min_by(|a, b| {
            let d = |c: &&[f64; 4]| (c[0] - target[0]).hypot(c[1] - target[1]);
            d(a).total_cmp(&d(b))
        })
        .expect("cages");
    let (radius, net_depth) = (pen[2], pen[3]);
    let farm_centre = [
        cages.iter().map(|c| c[0]).sum::<f64>() / cages.len() as f64,
        cages.iter().map(|c| c[1]).sum::<f64>() / cages.len() as f64,
    ];

    let ops = DGOperators2D::new(header.order);
    let (nn, nl) = (ops.n_nodes, header.n_levels());
    let locator = PointLocator2D::new(&header.mesh);
    let box_grid = Grid::new(&locator, &ops, [pen[0], pen[1]], half, dx);
    let farm_grid = Grid::new(&locator, &ops, farm_centre, farm_half, farm_dx);
    let nz = (max_depth / dz).floor() as usize + 1;
    let depths: Vec<f64> = (0..nz).map(|k| k as f64 * dz).collect();
    // The net's panels: 128 around, 1 m deep
    let n_around = 128;
    let n_down = net_depth.ceil() as usize;
    let panel_depths: Vec<f64> = (0..n_down)
        .map(|k| (k as f64 + 0.5) * net_depth / n_down as f64)
        .collect();
    let panel_area = 2.0 * PI * radius / n_around as f64 * net_depth / n_down as f64;
    let net_columns: Vec<(Column, [f64; 2])> = (0..n_around)
        .map(|a| {
            let phi = 2.0 * PI * (a as f64 + 0.5) / n_around as f64;
            let normal = [phi.cos(), phi.sin()];
            let p = [pen[0] + radius * normal[0], pen[1] + radius * normal[1]];
            (
                Column {
                    probe: Probe2D::at(&locator, &ops, p),
                },
                normal,
            )
        })
        .collect();
    let mut sampler = Sampler {
        header: &header,
        nn,
        nl,
        unit_depths: levels.sigma.sigma_rho().iter().rev().map(|s| -s).collect(),
        fields,
        element: vec![0.0; nn],
    };
    let series = options
        .get("series")
        .map(|p| read_timeseries_file(Path::new(p), Some(&clock)))
        .transpose()?;
    // The same water without the farm: its frames by time
    let mut open = match options.get("open") {
        Some(p) => {
            let mut reader = SnapshotReader::open(&snapshot_in(Path::new(p))?)?;
            let same = reader.header().mesh.n_elements == header.mesh.n_elements
                && reader.header().order == header.order
                && reader.header().n_levels() == nl
                && reader.header().bathymetry == header.bathymetry;
            if !same {
                return Err(format!("open={p}: not the same mesh, order, levels and bed").into());
            }
            let times = reader.times()?;
            Some((reader, times, SnapshotFrame::default()))
        }
        None => None,
    };
    // The grid's columns inside the net, and its depths down to the net's bottom
    let inside_columns: Vec<usize> = (0..box_grid.columns.len())
        .filter(|&c| {
            let (i, j) = (c % box_grid.n[0], c / box_grid.n[0]);
            (box_grid.origin[0] + i as f64 * dx - pen[0])
                .hypot(box_grid.origin[1] + j as f64 * dx - pen[1])
                < radius
        })
        .collect();
    let inside_depths: Vec<f64> = depths.iter().copied().filter(|&d| d <= net_depth).collect();

    let times = snapshot.times()?;
    let mut bin: Vec<u8> = Vec::new();
    let push_f32 = |bin: &mut Vec<u8>, values: &[f32]| {
        for v in values {
            bin.extend_from_slice(&v.to_le_bytes());
        }
    };
    let box_bed = box_grid.bed(&header, nn);
    let farm_bed = farm_grid.bed(&header, nn);
    push_f32(&mut bin, &box_bed);
    push_f32(&mut bin, &farm_bed);
    let static_bytes = bin.len();

    let (nx, ny) = (box_grid.n[0], box_grid.n[1]);
    let n_box = nx * ny * nz;
    let (mut t_min, mut t_max) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut frames_t: Vec<Vec<f64>> = Vec::new();
    let mut records = String::new();
    let mut frame = SnapshotFrame::default();
    let mut json_series: HashMap<&str, Vec<f64>> = HashMap::new();
    for (f, &t) in times.iter().enumerate() {
        snapshot.read_frame_into(f, &mut frame)?;
        // The pen's box: u, v, T at [depth][y][x]
        let mut u = vec![f64::NAN; n_box];
        let mut v = vec![f64::NAN; n_box];
        let mut temp = vec![f64::NAN; n_box];
        let mut column_depth = vec![f64::NAN; nx * ny];
        for (c, column) in box_grid.columns.iter().enumerate() {
            if let Some((depth, values)) = sampler.column(&frame, column, &depths) {
                column_depth[c] = depth;
                for (k, value) in values.into_iter().enumerate() {
                    if let Some([a, b, tt]) = value {
                        let idx = k * nx * ny + c;
                        (u[idx], v[idx], temp[idx]) = (a, b, tt);
                    }
                }
            }
        }
        // w from continuity, up from the bed
        let mut w = vec![f64::NAN; n_box];
        let bed_at = |i: usize, j: usize| f64::from(box_bed[j * nx + i]);
        for j in 1..ny - 1 {
            for i in 1..nx - 1 {
                let c = j * nx + i;
                let Some(bottom) = (0..nz).rev().find(|&k| u[k * nx * ny + c].is_finite()) else {
                    continue;
                };
                let divergence = |k: usize| {
                    let at = |ii: usize, jj: usize, f: &[f64]| f[k * nx * ny + jj * nx + ii];
                    let (ue, uw) = (at(i + 1, j, &u), at(i - 1, j, &u));
                    let (vn, vs) = (at(i, j + 1, &v), at(i, j - 1, &v));
                    let here = (at(i, j, &u), at(i, j, &v));
                    // One-sided where a neighbour is masked
                    let du = match (ue.is_finite(), uw.is_finite()) {
                        (true, true) => (ue - uw) / (2.0 * dx),
                        (true, false) => (ue - here.0) / dx,
                        (false, true) => (here.0 - uw) / dx,
                        _ => 0.0,
                    };
                    let dv = match (vn.is_finite(), vs.is_finite()) {
                        (true, true) => (vn - vs) / (2.0 * dx),
                        (true, false) => (vn - here.1) / dx,
                        (false, true) => (here.1 - vs) / dx,
                        _ => 0.0,
                    };
                    du + dv
                };
                let slope = [
                    (bed_at(i + 1, j) - bed_at(i - 1, j)) / (2.0 * dx),
                    (bed_at(i, j + 1) - bed_at(i, j - 1)) / (2.0 * dx),
                ];
                let ib = bottom * nx * ny + c;
                let mut w_here = if slope[0].is_finite() && slope[1].is_finite() {
                    u[ib] * slope[0] + v[ib] * slope[1]
                } else {
                    0.0
                };
                // From the bed (column depth below the surface) to the
                // deepest point, then up the grid
                let below = (column_depth[c] - depths[bottom]).max(0.0);
                w_here -= divergence(bottom) * below;
                w[ib] = w_here;
                for k in (0..bottom).rev() {
                    w_here -= 0.5 * (divergence(k) + divergence(k + 1)) * dz;
                    w[k * nx * ny + c] = w_here;
                }
            }
        }
        for &tt in temp.iter().filter(|t| t.is_finite()) {
            t_min = t_min.min(tt);
            t_max = t_max.max(tt);
        }
        frames_t.push(temp.clone());
        for (values, step) in [(&u, UV_STEP), (&v, UV_STEP), (&w, W_STEP)] {
            bin.extend(values.iter().map(|&x| {
                (if x.is_finite() {
                    quantise(x, step)
                } else {
                    MASKED
                }) as u8
            }));
        }
        bin.extend(std::iter::repeat_n(0u8, n_box)); // T, filled below
        // The farm's currents at its depths
        let mut farm_u = vec![MASKED; farm_depths.len() * farm_grid.columns.len()];
        let mut farm_v = farm_u.clone();
        let n_farm = farm_grid.columns.len();
        for (c, column) in farm_grid.columns.iter().enumerate() {
            if let Some((_, values)) = sampler.column(&frame, column, &farm_depths) {
                for (k, value) in values.into_iter().enumerate() {
                    if let Some([a, b, _]) = value {
                        farm_u[k * n_farm + c] = quantise(a, UV_STEP);
                        farm_v[k * n_farm + c] = quantise(b, UV_STEP);
                    }
                }
            }
        }
        for k in 0..farm_depths.len() {
            bin.extend(
                farm_u[k * n_farm..(k + 1) * n_farm]
                    .iter()
                    .map(|&x| x as u8),
            );
            bin.extend(
                farm_v[k * n_farm..(k + 1) * n_farm]
                    .iter()
                    .map(|&x| x as u8),
            );
        }

        // The net's exchange
        let net = Net {
            columns: &net_columns,
            panel_depths: &panel_depths,
            panel_area,
        };
        let inflow = net.inflow(&mut sampler, &frame);
        let volume = PI * radius * radius * net_depth;
        let (mut inside, mut n_inside, mut ring, mut n_ring) = (0.0, 0, 0.0, 0);
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let idx = k * nx * ny + j * nx + i;
                    if !u[idx].is_finite() || depths[k] > net_depth {
                        continue;
                    }
                    let r = (box_grid.origin[0] + i as f64 * dx - pen[0])
                        .hypot(box_grid.origin[1] + j as f64 * dx - pen[1]);
                    let speed = u[idx].hypot(v[idx]);
                    if r < radius {
                        inside += speed;
                        n_inside += 1;
                    } else if (1.5 * radius..2.5 * radius).contains(&r) {
                        ring += speed;
                        n_ring += 1;
                    }
                }
            }
        }
        let inside = inside / n_inside.max(1) as f64;
        let ring = ring / n_ring.max(1) as f64;
        let centre = (nx / 2, ny / 2);
        let eta = {
            let column = &box_grid.columns[centre.1 * nx + centre.0];
            column.probe.as_ref().map_or(f64::NAN, |p| {
                let k = p.element().as_usize();
                let e: Vec<f64> = (k * nn..(k + 1) * nn)
                    .map(|j| f64::from(frame.eta[j]))
                    .collect();
                p.evaluate(&e)
            })
        };
        let parent = series.as_ref().map(|s| s.interpolate(t).1);
        // The same water without the farm, at this frame's time
        let without = match &mut open {
            Some((reader, open_times, open_frame)) => {
                match open_times.iter().position(|&to| (to - t).abs() < 1.0) {
                    Some(fo) => {
                        reader.read_frame_into(fo, open_frame)?;
                        let speeds: Vec<f64> = inside_columns
                            .iter()
                            .filter_map(|&c| {
                                sampler.column(open_frame, &box_grid.columns[c], &inside_depths)
                            })
                            .flat_map(|(_, values)| values.into_iter().flatten())
                            .map(|[a, b, _]| a.hypot(b))
                            .collect();
                        let mean = speeds.iter().sum::<f64>() / speeds.len().max(1) as f64;
                        Some((net.inflow(&mut sampler, open_frame), mean))
                    }
                    None => Some((f64::NAN, f64::NAN)),
                }
            }
            None => None,
        };
        let flushing = if inflow > 0.0 {
            volume / inflow / 60.0
        } else {
            f64::INFINITY
        };
        let mut put = |key, value: f64| json_series.entry(key).or_default().push(value);
        put("eta_m", eta);
        put("inflow_m3_s", inflow);
        put("flushing_min", flushing);
        put("speed_inside_m_s", inside);
        put("speed_ring_m_s", ring);
        if let Some([pu, pv]) = parent {
            put("parent_u_m_s", pu);
            put("parent_v_m_s", pv);
        }
        if let Some((open_inflow, open_inside)) = without {
            put("inflow_open_m3_s", open_inflow);
            put("speed_inside_open_m_s", open_inside);
        }
        writeln!(
            records,
            "{:7.2} h  η {eta:+.2} m  inflow {inflow:7.1} m³/s  flushing {flushing:6.1} min  \
             speed inside {inside:.3}, around {ring:.3} m/s{}{}",
            t / 3600.0,
            parent.map_or(String::new(), |[a, b]| format!(
                "  parent {:.3} m/s",
                a.hypot(b)
            )),
            without.map_or(String::new(), |(q, s)| format!(
                "  no farm: inflow {q:7.1} m³/s, inside {s:.3} m/s ({:.2} of it)",
                inside / s
            ))
        )?;
    }
    // Temperatures as bytes over the run's range
    let span = (t_max - t_min).max(1e-6);
    let frame_bytes = 4 * n_box + 2 * farm_depths.len() * farm_grid.columns.len();
    for (f, temp) in frames_t.iter().enumerate() {
        let start = static_bytes + f * frame_bytes + 3 * n_box;
        for (b, &tt) in bin[start..start + n_box].iter_mut().zip(temp) {
            *b = if tt.is_finite() {
                (1.0 + 254.0 * (tt - t_min) / span).round() as u8
            } else {
                0
            };
        }
    }
    fs::write(out.with_extension("bin"), &bin)?;

    let list = |v: &[f64]| {
        let items: Vec<String> = v
            .iter()
            .map(|x| {
                if x.is_finite() {
                    format!("{x:.5}")
                } else {
                    "null".into()
                }
            })
            .collect();
        format!("[{}]", items.join(","))
    };
    let mut keys: Vec<_> = json_series.keys().copied().collect();
    keys.sort_unstable();
    let series_json: Vec<String> = keys
        .iter()
        .map(|k| format!("\"{k}\":{}", list(&json_series[k])))
        .collect();
    let cages_json: Vec<String> = cages
        .iter()
        .map(|c| {
            format!(
                "[{:.2},{:.2},{:.2},{:.2}]",
                c[0] - pen[0],
                c[1] - pen[1],
                c[2],
                c[3]
            )
        })
        .collect();
    let (pen_lat, pen_lon) = projection.xy_to_geo(pen[0], pen[1]);
    let title = header.metadata("title").unwrap_or("run");
    let json = format!(
        "{{\"title\":\"{title}\",\"start_utc\":\"{}\",\"times_s\":{},\
         \"pen\":{{\"x\":{:.2},\"y\":{:.2},\"lon\":{pen_lon:.6},\"lat\":{pen_lat:.6},\"radius\":{radius},\"net_depth\":{net_depth}}},\
         \"cages\":[{}],\
         \"box\":{{\"nx\":{nx},\"ny\":{ny},\"nz\":{nz},\"dx\":{dx},\"dz\":{dz},\"x0\":{:.2},\"y0\":{:.2}}},\
         \"farm\":{{\"nx\":{},\"ny\":{},\"dx\":{farm_dx},\"x0\":{:.2},\"y0\":{:.2},\"depths\":{}}},\
         \"quantisation\":{{\"uv_m_s\":{UV_STEP},\"w_m_s\":{W_STEP},\"masked\":-128,\"temp_min\":{t_min:.4},\"temp_max\":{t_max:.4}}},\
         \"layout\":{{\"static_bytes\":{static_bytes},\"frame_bytes\":{frame_bytes},\
         \"static\":[\"box_bed f32 [ny][nx]\",\"farm_bed f32 [ny][nx]\"],\
         \"frame\":[\"u i8 [nz][ny][nx]\",\"v i8\",\"w i8\",\"temp u8 (0 masked, 1..255 over temp_min..max)\",\"farm u i8 [ny][nx], v i8, per depth\"]}},\
         \"series\":{{{}}}}}",
        clock.format(0.0),
        list(&times),
        pen[0],
        pen[1],
        cages_json.join(","),
        box_grid.origin[0] - pen[0],
        box_grid.origin[1] - pen[1],
        farm_grid.n[0],
        farm_grid.n[1],
        farm_grid.origin[0] - pen[0],
        farm_grid.origin[1] - pen[1],
        list(&farm_depths),
        series_json.join(",")
    );
    fs::write(out.with_extension("json"), json)?;
    print!("{records}");
    println!(
        "pen at ({:.1}, {:.1}) m, R {radius} m, net {net_depth} m; box {nx}×{ny}×{nz} at {dx} m / {dz} m, \
         farm {}×{} at {farm_dx} m; {} frames, {:.1} MB → {}.{{json,bin}}",
        pen[0],
        pen[1],
        farm_grid.n[0],
        farm_grid.n[1],
        times.len(),
        bin.len() as f64 / 1e6,
        out.display()
    );
    Ok(())
}
