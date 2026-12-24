//! A 3D run's currents and surface around each of its net pens, frame by
//! frame: what moves the nets in the farm's picture
//! (`scripts/blender/net_motion.py`, `notes/viz.md` "The farm in Blender").
//!
//! ```text
//! cargo run --release --example pen_currents -- <run dir | run.dgsnap> <out dir> \
//!     [spacing=3] [reach=9] [depth_step=2] [max_depth=] \
//!     [field=SPACING] [field_box=x0,y0,x1,y1] [field_depth=0.5]
//! ```
//!
//! Around every cage of the snapshot (`cage=` metadata, as a case run writes
//! them) a square grid of `spacing` m reaching `reach` m past the net's radius,
//! sampled at depths 0, `depth_step`, … to `max_depth` below the moving
//! surface (default: twice the net's depth, where the cone hangs); the
//! velocity as [`dgcom::solver::WaterColumn`] reads it (each layer's
//! transport over its depth, linear in depth between the centres). Written to
//! `out dir` as NumPy arrays (little-endian `f32`, C order):
//!
//! - `u.npy`, `v.npy`: `[frame][cage][j][i][depth]`, east and north (m/s);
//!   NaN below the bed, outside the mesh and in dry columns;
//! - `eta.npy`: `[frame][cage][j][i]`, the surface (m), NaN where not read;
//! - `currents.json`: the frames' times (s from the run's start), the cages
//!   (centre as lon/lat and in the run's metres, radius, net depth, drag per
//!   unit length), the grid (`spacing`, `half`: `i, j = 0..2·half`, offset
//!   `(i − half, j − half)·spacing` east and north of the centre) and the
//!   depths.
//!
//! With `field=SPACING` it also samples the current near the surface on one
//! grid of `SPACING` m over the whole mesh (or over `field_box=x0,y0,x1,y1`,
//! the run's metres), `field_depth` m under the moving surface (default 0.5:
//! the top layer), for the farm's picture of the flow
//! (`scripts/blender/current_streaks.py`); a run without cages then writes
//! the field alone:
//!
//! - `field_u.npy`, `field_v.npy`: `[frame][j][i]`, east and north (m/s), NaN
//!   outside the mesh, on land and in dry columns; node `(i, j)` is at
//!   `(x0 + i·spacing, y0 + j·spacing)`;
//! - `field.json`: the frames' times, the Unix time of the run's `t = 0` (`epoch_unix`), `x0`, `y0`,
//!   `spacing`, `nx`, `ny`, the depth, and the grid's corners as longitude
//!   and latitude (`origin`, `east` at `i = nx − 1`, `north` at `j = ny − 1`).

use std::collections::HashMap;
use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use dgcom::analysis::LayeredVelocity;
use dgcom::io::{CoordinateProjection, SnapshotFrame, SnapshotReader};
use dgcom::mesh::PointLocator2D;
use dgcom::operators::DGOperators2D;
use dgcom::solver::Probe2D;

/// The run's snapshot: `path` itself, or the `.dgsnap` file in the directory
/// `path`.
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

/// `data` (C order, of `shape`) as a NumPy `.npy` file of little-endian f32.
fn write_npy(path: &Path, shape: &[usize], data: &[f32]) -> Result<(), Box<dyn Error>> {
    assert_eq!(shape.iter().product::<usize>(), data.len());
    let dims: String = shape.iter().map(|n| format!("{n}, ")).collect();
    let mut header = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({dims}), }}");
    // magic (6) + version (2) + length (2) + header, a multiple of 64
    let used = 10 + header.len() + 1;
    header.push_str(&" ".repeat((64 - used % 64) % 64));
    header.push('\n');
    let mut out = std::io::BufWriter::new(fs::File::create(path)?);
    out.write_all(b"\x93NUMPY\x01\x00")?;
    out.write_all(&u16::try_from(header.len())?.to_le_bytes())?;
    out.write_all(header.as_bytes())?;
    for x in data {
        out.write_all(&x.to_le_bytes())?;
    }
    out.flush()?;
    Ok(())
}

/// The grid of `field=`: probes at `(x0 + i·spacing, y0 + j·spacing)`, row
/// by row from the south.
struct SurfaceField {
    x0: f64,
    y0: f64,
    spacing: f64,
    nx: usize,
    ny: usize,
    depth: f64,
    probes: Vec<Option<Probe2D>>,
}

impl SurfaceField {
    fn new(
        locator: &PointLocator2D,
        ops: &DGOperators2D,
        [x0, y0, x1, y1]: [f64; 4],
        spacing: f64,
        depth: f64,
    ) -> Self {
        let nx = ((x1 - x0) / spacing).floor() as usize + 1;
        let ny = ((y1 - y0) / spacing).floor() as usize + 1;
        let probes = (0..ny)
            .flat_map(|j| (0..nx).map(move |i| (i, j)))
            .map(|(i, j)| {
                Probe2D::at(
                    locator,
                    ops,
                    [x0 + i as f64 * spacing, y0 + j as f64 * spacing],
                )
            })
            .collect();
        Self {
            x0,
            y0,
            spacing,
            nx,
            ny,
            depth,
            probes,
        }
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let usage = "usage: pen_currents <run dir | run.dgsnap> <out dir> [spacing=3] [reach=9] \
                 [depth_step=2] [max_depth=] [field=SPACING] [field_box=x0,y0,x1,y1] \
                 [field_depth=0.5]";
    let positional: Vec<&String> = args.iter().filter(|a| !a.contains('=')).collect();
    let (input, out_dir) = match positional[..] {
        [a, b] => (Path::new(a), PathBuf::from(b)),
        _ => return Err(usage.into()),
    };
    let options: HashMap<&str, &str> = args.iter().filter_map(|a| a.split_once('=')).collect();
    let number = |key: &str, default: f64| -> Result<f64, Box<dyn Error>> {
        Ok(options.get(key).map_or(Ok(default), |s| s.parse())?)
    };
    let (spacing, reach, step) = (
        number("spacing", 3.0)?,
        number("reach", 9.0)?,
        number("depth_step", 2.0)?,
    );

    let mut reader = SnapshotReader::open(snapshot_in(input)?)?;
    let header = reader.header().clone();
    let levels = header.levels.clone().ok_or("not a 3D snapshot")?;
    let field = |name: &str| levels.field(name).ok_or(format!("no layered field {name}"));
    let (fu, fv) = (field("u")?, field("v")?);
    let projection = header
        .projection()
        .ok_or("the snapshot has no local projection")?;
    // (centre, radius, net depth, drag per length)
    let cages: Vec<([f64; 2], f64, f64, f64)> = header
        .metadata
        .iter()
        .filter(|(k, _)| k == "cage")
        .filter_map(|(_, v)| {
            let f: Vec<f64> = v.split(',').filter_map(|s| s.parse().ok()).collect();
            (f.len() >= 5).then(|| ([f[0], f[1]], f[2], f[3], f[4]))
        })
        .collect();
    let field_spacing = options.get("field").map(|s| s.parse::<f64>()).transpose()?;
    if cages.is_empty() && field_spacing.is_none() {
        return Err(
            "the snapshot has no cages (`cage=` metadata); `field=` samples it alone".into(),
        );
    }
    let radius = cages.iter().map(|c| c.1).fold(0.0, f64::max);
    let net_depth = cages.iter().map(|c| c.2).fold(0.0, f64::max);
    let max_depth = number("max_depth", 2.0 * net_depth)?;
    let half = ((radius + reach) / spacing).ceil() as usize;
    let side = 2 * half + 1;
    let n_depths = (max_depth / step).floor() as usize + 1;
    let depths: Vec<f64> = (0..n_depths).map(|k| k as f64 * step).collect();

    let ops = DGOperators2D::new(header.order);
    let locator = PointLocator2D::new(&header.mesh);
    // [cage][j][i]
    let probes: Vec<Option<Probe2D>> = cages
        .iter()
        .flat_map(|&(c, ..)| (0..side).flat_map(move |j| (0..side).map(move |i| (c, i, j))))
        .map(|(c, i, j)| {
            let offset = |k: usize| (k as f64 - half as f64) * spacing;
            Probe2D::at(&locator, &ops, [c[0] + offset(i), c[1] + offset(j)])
        })
        .collect();
    let field = match field_spacing {
        Some(spacing) => {
            let bounds = match options.get("field_box") {
                Some(s) => {
                    let b: Vec<f64> = s.split(',').map(str::parse).collect::<Result<_, _>>()?;
                    let [x0, y0, x1, y1] = b[..] else {
                        return Err("field_box=x0,y0,x1,y1".into());
                    };
                    [x0, y0, x1, y1]
                }
                None => header.mesh.vertices.iter().fold(
                    [
                        f64::INFINITY,
                        f64::INFINITY,
                        f64::NEG_INFINITY,
                        f64::NEG_INFINITY,
                    ],
                    |b, p| {
                        [
                            b[0].min(p[0]),
                            b[1].min(p[1]),
                            b[2].max(p[0]),
                            b[3].max(p[1]),
                        ]
                    },
                ),
            };
            Some(SurfaceField::new(
                &locator,
                &ops,
                bounds,
                spacing,
                number("field_depth", 0.5)?,
            ))
        }
        None => None,
    };
    let times = reader.times()?;
    println!(
        "{} cages, a {side}×{side} grid of {spacing} m each, {n_depths} depths to {max_depth} m, \
         {} frames",
        cages.len(),
        times.len()
    );
    if let Some(f) = &field {
        println!(
            "the field: {}×{} nodes of {} m from ({}, {}), {} m down",
            f.nx, f.ny, f.spacing, f.x0, f.y0, f.depth
        );
    }
    let mut field_u = Vec::new();
    let mut field_v = Vec::new();
    if let Some(f) = &field {
        field_u = vec![f32::NAN; times.len() * f.probes.len()];
        field_v = vec![f32::NAN; times.len() * f.probes.len()];
    }

    let n_columns = probes.len();
    let (mut u, mut v) = (
        vec![f32::NAN; times.len() * n_columns * n_depths],
        vec![f32::NAN; times.len() * n_columns * n_depths],
    );
    let mut eta = vec![f32::NAN; times.len() * n_columns];
    let mut frame = SnapshotFrame::default();
    for f in 0..times.len() {
        reader.read_frame_into(f, &mut frame)?;
        let fields = LayeredVelocity {
            eta: &frame.eta,
            bed: &header.bathymetry,
            u: &frame.layers[fu],
            v: &frame.layers[fv],
        };
        for (c, probe) in probes.iter().enumerate() {
            let Some(probe) = probe else { continue };
            let Some(column) = fields.column(probe, &levels.sigma) else {
                continue;
            };
            let at = f * n_columns + c;
            eta[at] = column.surface() as f32;
            for (k, &d) in depths.iter().enumerate() {
                if let Some([a, b]) = column.velocity_at([fields.u, fields.v], d) {
                    u[at * n_depths + k] = a as f32;
                    v[at * n_depths + k] = b as f32;
                }
            }
        }
        if let Some(sf) = &field {
            let n = sf.probes.len();
            for (c, probe) in sf.probes.iter().enumerate() {
                let Some(probe) = probe else { continue };
                let Some(column) = fields.column(probe, &levels.sigma) else {
                    continue;
                };
                if let Some([a, b]) = column.velocity_at([fields.u, fields.v], sf.depth) {
                    field_u[f * n + c] = a as f32;
                    field_v[f * n + c] = b as f32;
                }
            }
        }
    }

    fs::create_dir_all(&out_dir)?;
    let list = |xs: &mut dyn Iterator<Item = String>| xs.collect::<Vec<_>>().join(", ");
    if let Some(sf) = &field {
        let shape = [times.len(), sf.ny, sf.nx];
        write_npy(&out_dir.join("field_u.npy"), &shape, &field_u)?;
        write_npy(&out_dir.join("field_v.npy"), &shape, &field_v)?;
        let corner = |i: usize, j: usize| {
            let (lat, lon) =
                projection.xy_to_geo(sf.x0 + i as f64 * sf.spacing, sf.y0 + j as f64 * sf.spacing);
            format!("[{lon}, {lat}]")
        };
        let epoch = header
            .clock
            .map_or_else(|| "null".into(), |c| format!("{}", c.epoch_unix));
        let json = format!(
            "{{\n  \"times\": [{}],\n  \"epoch_unix\": {epoch},\n  \"x0\": {},\n  \"y0\": {},\n  \
             \"spacing\": {},\n  \"nx\": {},\n  \"ny\": {},\n  \"depth\": {},\n  \
             \"origin\": {},\n  \"east\": {},\n  \"north\": {}\n}}\n",
            list(&mut times.iter().map(|t| format!("{t}"))),
            sf.x0,
            sf.y0,
            sf.spacing,
            sf.nx,
            sf.ny,
            sf.depth,
            corner(0, 0),
            corner(sf.nx - 1, 0),
            corner(0, sf.ny - 1),
        );
        fs::write(out_dir.join("field.json"), json)?;
    }
    if cages.is_empty() {
        println!("written to {}", out_dir.display());
        return Ok(());
    }
    let shape = [times.len(), cages.len(), side, side];
    write_npy(&out_dir.join("eta.npy"), &shape, &eta)?;
    let shape = [times.len(), cages.len(), side, side, n_depths];
    write_npy(&out_dir.join("u.npy"), &shape, &u)?;
    write_npy(&out_dir.join("v.npy"), &shape, &v)?;
    let mut json = String::from("{\n");
    writeln!(
        json,
        "  \"times\": [{}],",
        list(&mut times.iter().map(|t| format!("{t}")))
    )?;
    writeln!(json, "  \"spacing\": {spacing},\n  \"half\": {half},")?;
    writeln!(
        json,
        "  \"depths\": [{}],",
        list(&mut depths.iter().map(|d| format!("{d}")))
    )?;
    let cages_json = list(&mut cages.iter().map(|&(c, radius, net_depth, drag)| {
        let (lat, lon) = projection.xy_to_geo(c[0], c[1]);
        format!(
            "\n    {{\"lon\": {lon}, \"lat\": {lat}, \"x\": {}, \"y\": {}, \"radius\": {radius}, \
             \"net_depth\": {net_depth}, \"drag_per_length\": {drag}}}",
            c[0], c[1]
        )
    }));
    writeln!(json, "  \"cages\": [{cages_json}\n  ]\n}}")?;
    fs::write(out_dir.join("currents.json"), json)?;
    println!("written to {}", out_dir.display());
    Ok(())
}
