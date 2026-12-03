//! A 3D run's currents and surface around each of its net pens, frame by
//! frame: what moves the nets in the farm's picture
//! (`scripts/blender/net_motion.py`, `notes/viz.md` "The farm in Blender").
//!
//! ```text
//! cargo run --release --example pen_currents -- <run dir | run.dgsnap> <out dir> \
//!     [spacing=3] [reach=9] [depth_step=2] [max_depth=]
//! ```
//!
//! Around every cage of the snapshot (`cage=` metadata, as a case run writes
//! them) a square grid of `spacing` m reaching `reach` m past the net's radius,
//! sampled at depths 0, `depth_step`, … to `max_depth` below the moving
//! surface (default: twice the net's depth, where the cone hangs); the
//! velocity as [`dgcom::analysis::VelocityColumn`] reads it (the element
//! polynomial at the layer centres, linear in depth between them). Written to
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

use std::collections::HashMap;
use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use dgcom::analysis::{LayeredVelocity, VelocityColumn};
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

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let usage = "usage: pen_currents <run dir | run.dgsnap> <out dir> [spacing=3] [reach=9] \
                 [depth_step=2] [max_depth=]";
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
    if cages.is_empty() {
        return Err("the snapshot has no cages (`cage=` metadata)".into());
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
    let times = reader.times()?;
    println!(
        "{} cages, a {side}×{side} grid of {spacing} m each, {n_depths} depths to {max_depth} m, \
         {} frames",
        cages.len(),
        times.len()
    );

    let n_columns = probes.len();
    let (mut u, mut v) = (
        vec![f32::NAN; times.len() * n_columns * n_depths],
        vec![f32::NAN; times.len() * n_columns * n_depths],
    );
    let mut eta = vec![f32::NAN; times.len() * n_columns];
    let mut frame = SnapshotFrame::default();
    let mut column = VelocityColumn::new(&levels.sigma);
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
            if !column.read(probe, fields) {
                continue;
            }
            let at = f * n_columns + c;
            eta[at] = column.surface() as f32;
            for (k, &d) in depths.iter().enumerate() {
                if let Some([a, b]) = column.at(d) {
                    u[at * n_depths + k] = a as f32;
                    v[at * n_depths + k] = b as f32;
                }
            }
        }
    }

    fs::create_dir_all(&out_dir)?;
    let shape = [times.len(), cages.len(), side, side];
    write_npy(&out_dir.join("eta.npy"), &shape, &eta)?;
    let shape = [times.len(), cages.len(), side, side, n_depths];
    write_npy(&out_dir.join("u.npy"), &shape, &u)?;
    write_npy(&out_dir.join("v.npy"), &shape, &v)?;
    let list = |xs: &mut dyn Iterator<Item = String>| xs.collect::<Vec<_>>().join(", ");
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
