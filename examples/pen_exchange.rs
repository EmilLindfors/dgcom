//! A net pen's exchange with the water around it over a 3D run, frame by
//! frame ([`dgcom::analysis::NetExchange`]): the inflow through the net, the
//! pen's flushing time, the mean speed inside the net and in the ring 1.5–2.5 R
//! around it. With `open`, the same case run without the farm
//! (`farm.drag_share = 0`, on the same mesh and output times): the inflow
//! through the same cylinder and the speed inside the same circle there, so
//! the pen's own reduction (inside over the same water without cages), not
//! only inside over around (which the neighbouring pens' wakes reach).
//!
//! ```text
//! cargo run --release --example pen_exchange -- <run dir | run.dgsnap> \
//!     [pen=lon,lat] [open=<run dir | run.dgsnap>] [spacing=2] [from_h=1] [to_h=]
//! ```
//!
//! The pen is the snapshot's cage (`cage=` metadata, as a case run writes
//! them) nearest `pen` (default: the first). The summary is over the frames
//! from `from_h` hours (the ramp left out) to `to_h` (default: the last). The viewer shows the same, frame
//! by frame (`dg-viz --replay <run> --station pen --pen-open <open run>`, E).

use std::collections::HashMap;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};

use dgcom::analysis::{LayeredVelocity, NetExchange, PenWater};
use dgcom::io::{
    CoordinateProjection, LocalProjection, SnapshotFrame, SnapshotHeader, SnapshotReader,
};
use dgcom::operators::DGOperators2D;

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

/// A run's frames and the indices of its u and v layers.
struct Run {
    reader: SnapshotReader,
    times: Vec<f64>,
    fields: [usize; 2],
    frame: SnapshotFrame,
}

impl Run {
    fn open(path: &Path) -> Result<Self, Box<dyn Error>> {
        let mut reader = SnapshotReader::open(snapshot_in(path)?)?;
        let levels = reader.header().levels.clone().ok_or("not a 3D snapshot")?;
        let field = |name: &str| levels.field(name).ok_or(format!("no layered field {name}"));
        let fields = [field("u")?, field("v")?];
        Ok(Self {
            times: reader.times()?,
            reader,
            fields,
            frame: SnapshotFrame::default(),
        })
    }

    /// The pen's water in frame `f`.
    fn water(&mut self, f: usize, net: &NetExchange) -> Result<PenWater, Box<dyn Error>> {
        self.reader.read_frame_into(f, &mut self.frame)?;
        Ok(net.evaluate(LayeredVelocity {
            eta: &self.frame.eta,
            bed: &self.reader.header().bathymetry,
            u: &self.frame.layers[self.fields[0]],
            v: &self.frame.layers[self.fields[1]],
        }))
    }
}

/// The cages of a case run's snapshot: centre (m), radius (m), net depth (m).
fn cages(header: &SnapshotHeader) -> Vec<([f64; 2], f64, f64)> {
    header
        .metadata
        .iter()
        .filter(|(k, _)| k == "cage")
        .filter_map(|(_, v)| {
            let f: Vec<f64> = v.split(',').filter_map(|s| s.parse().ok()).collect();
            (f.len() >= 4).then(|| ([f[0], f[1]], f[2], f[3]))
        })
        .collect()
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let usage = "usage: pen_exchange <run dir | run.dgsnap> [pen=lon,lat] \
                 [open=<run dir | run.dgsnap>] [spacing=2] [from_h=1] [to_h=]";
    let input = args.iter().find(|a| !a.contains('=')).ok_or(usage)?;
    let options: HashMap<&str, &str> = args.iter().filter_map(|a| a.split_once('=')).collect();
    let number = |key: &str, default: f64| -> Result<f64, Box<dyn Error>> {
        Ok(options.get(key).map_or(Ok(default), |s| s.parse())?)
    };
    let (spacing, from) = (number("spacing", 2.0)?, 3600.0 * number("from_h", 1.0)?);
    let to = 3600.0 * number("to_h", f64::INFINITY)?;

    let mut run = Run::open(Path::new(input))?;
    let header = run.reader.header().clone();
    let levels = header.levels.clone().ok_or("not a 3D snapshot")?;
    let cages = cages(&header);
    if cages.is_empty() {
        return Err("the snapshot has no cages (`cage=` metadata)".into());
    }
    let target = match options.get("pen") {
        Some(p) => {
            let projection = header
                .metadata("projection")
                .and_then(|p| p.strip_prefix("local,"))
                .and_then(|p| p.split_once(','))
                .ok_or("the snapshot has no local projection for pen=lon,lat")?;
            let projection = LocalProjection::new(projection.0.parse()?, projection.1.parse()?);
            let (lon, lat) = p.split_once(',').ok_or("pen=lon,lat")?;
            let (x, y) = projection.geo_to_xy(lat.parse()?, lon.parse()?);
            [x, y]
        }
        None => cages[0].0,
    };
    let distance = |c: &([f64; 2], f64, f64)| (c.0[0] - target[0]).hypot(c.0[1] - target[1]);
    let &(centre, radius, net_depth) = cages
        .iter()
        .min_by(|a, b| distance(a).total_cmp(&distance(b)))
        .expect("cages");
    let ops = DGOperators2D::new(header.order);
    let net = NetExchange::new(
        &header.mesh,
        &ops,
        &levels.sigma,
        centre,
        radius,
        net_depth,
        spacing,
    );
    let mut open = match options.get("open") {
        Some(p) => {
            let open = Run::open(Path::new(p))?;
            let other = open.reader.header();
            if other.mesh.n_elements != header.mesh.n_elements
                || other.order != header.order
                || other.n_levels() != header.n_levels()
                || other.bathymetry != header.bathymetry
            {
                return Err(format!("open={p}: not the same mesh, order, levels and bed").into());
            }
            Some(open)
        }
        None => None,
    };
    println!(
        "pen at ({:.1}, {:.1}) m, R {radius} m, net {net_depth} m, {:.0} m³{}",
        centre[0],
        centre[1],
        net.volume(),
        if open.is_some() {
            "; no farm: the same water without cages"
        } else {
            ""
        }
    );
    // (inflow, flushing, inside, around, inside without the farm)
    let mut summary: Vec<[f64; 5]> = Vec::new();
    for f in 0..run.times.len() {
        let t = run.times[f];
        let water = run.water(f, &net)?;
        let without = match &mut open {
            Some(open) => match open.times.iter().position(|&to| (to - t).abs() < 1.0) {
                Some(fo) => Some(open.water(fo, &net)?),
                None => None,
            },
            None => None,
        };
        let flushing = water.flushing_time / 60.0;
        print!(
            "{:6.2} h  inflow {:6.1} m³/s  flushing {:6.1} min  inside {:.3}, around {:.3} m/s",
            t / 3600.0,
            water.inflow,
            flushing,
            water.speed_inside,
            water.speed_around
        );
        if let Some(w) = &without {
            print!(
                "  no farm: inflow {:6.1}, inside {:.3} m/s ({:.2})",
                w.inflow,
                w.speed_inside,
                water.speed_inside / w.speed_inside
            );
        }
        println!();
        if (from..=to).contains(&t) {
            summary.push([
                water.inflow,
                flushing,
                water.speed_inside,
                water.speed_around,
                without.map_or(f64::NAN, |w| w.speed_inside),
            ]);
        }
    }
    if summary.is_empty() {
        return Ok(());
    }
    let n = summary.len() as f64;
    let mean = |c: usize| summary.iter().map(|s| s[c]).sum::<f64>() / n;
    let mut flushing: Vec<f64> = summary.iter().map(|s| s[1]).collect();
    flushing.sort_by(f64::total_cmp);
    // Ratios where the water moves (the slack's speeds are noise)
    let ratio = |a: usize, b: usize| {
        let moving: Vec<&[f64; 5]> = summary.iter().filter(|s| s[b] > 0.05).collect();
        let r = moving.iter().map(|s| s[a] / s[b]).sum::<f64>() / moving.len().max(1) as f64;
        (r, moving.len())
    };
    println!(
        "{:.1} to {:.1} h, {} frames: inflow {:.1} m³/s on average; flushing {:.1} min at the \
         median, {:.1} at the fastest; inside {:.3}, around {:.3} m/s on average",
        from / 3600.0,
        summary.last().map_or(0.0, |_| run
            .times
            .iter()
            .copied()
            .filter(|&t| t <= to)
            .fold(0.0, f64::max))
            / 3600.0,
        summary.len(),
        mean(0),
        flushing[flushing.len() / 2],
        flushing[0],
        mean(2),
        mean(3)
    );
    let (around, n_around) = ratio(2, 3);
    println!("inside over around {around:.2} (the {n_around} frames with 5 cm/s around)");
    if open.is_some() {
        let (own, n_own) = ratio(2, 4);
        println!(
            "inside over the same water without the farm {own:.2} (the {n_own} frames with \
             5 cm/s there)"
        );
    }
    Ok(())
}
