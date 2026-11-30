//! A snapshot file with fewer frames: every `every`-th frame of a run's
//! `.dgsnap` between `from_h` and `to_h` hours, in a new file with the same
//! mesh, bed, clock, metadata and fields.
//!
//! For asking how often a parent run must write for a box nested in it
//! (`[boundary.run]`, `docs/nesting-in-a-run.md`): nest the box in the
//! parent's file thinned to every 2nd, 5th, … frame and compare
//! (`nest_check`). Also cuts a window out of a long run's file.
//!
//! ```text
//! cargo run --release --example snapshot_thin -- <in.dgsnap> <out.dgsnap> \
//!     [every=2] [from_h=] [to_h=]
//! ```

use std::collections::HashMap;
use std::error::Error;

use dgcom::io::{SnapshotFrame, SnapshotLayout, SnapshotReader, SnapshotWriter};
use dgcom::operators::DGOperators2D;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let usage = "usage: snapshot_thin <in.dgsnap> <out.dgsnap> [every=2] [from_h=] [to_h=]";
    let mut paths = args.iter().filter(|a| !a.contains('='));
    let (input, output) = (paths.next().ok_or(usage)?, paths.next().ok_or(usage)?);
    let options: HashMap<&str, &str> = args.iter().filter_map(|a| a.split_once('=')).collect();
    let number = |key: &str, default: f64| -> Result<f64, Box<dyn Error>> {
        Ok(options.get(key).map_or(Ok(default), |s| s.parse())?)
    };
    let every = number("every", 2.0)?.max(1.0) as usize;
    let (from, to) = (
        3600.0 * number("from_h", f64::NEG_INFINITY)?,
        3600.0 * number("to_h", f64::INFINITY)?,
    );

    let mut reader = SnapshotReader::open(input)?;
    let header = reader.header().clone();
    let ops = DGOperators2D::new(header.order);
    let metadata: Vec<(&str, &str)> = header
        .metadata
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    let surface: Vec<&str> = header.surface.iter().map(String::as_str).collect();
    let fields: Vec<&str> = header
        .levels
        .iter()
        .flat_map(|l| l.fields.iter().map(String::as_str))
        .collect();
    let mut writer = SnapshotWriter::create_with(
        output,
        &header.mesh,
        &ops,
        &header.bathymetry,
        header.clock.as_ref(),
        &metadata,
        0.0,
        SnapshotLayout {
            surface: &surface,
            levels: header.levels.as_ref().map(|l| (&l.sigma, &fields[..])),
        },
    )?;
    let mut frame = SnapshotFrame::default();
    let (mut kept, mut seen) = (0, 0);
    for (i, t) in reader.times()?.into_iter().enumerate() {
        if t < from - 1e-6 || t > to + 1e-6 {
            continue;
        }
        if seen % every == 0 {
            reader.read_frame_into(i, &mut frame)?;
            let surface: Vec<&[f32]> = frame.surface.iter().map(Vec::as_slice).collect();
            let layers: Vec<&[f32]> = frame.layers.iter().map(Vec::as_slice).collect();
            writer.write_fields(t, &frame.eta, &frame.u, &frame.v, &surface, &layers)?;
            kept += 1;
        }
        seen += 1;
    }
    println!("{kept} of {seen} frames of {input} written to {output}");
    Ok(())
}
