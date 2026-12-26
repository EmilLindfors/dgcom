//! A nested box against its parent run, frame by frame: does the box follow
//! the run it is nested in (`[boundary.run]`, `docs/nesting-in-a-run.md`)?
//!
//! At every frame of the box, the parent run's state at the box's nodes at
//! the same instant (its polynomial there, linear between its frames, as
//! the nesting itself evaluates it: [`dgcom::boundary::RunParent::whole`]),
//! over the nodes at least `depth` deep at mean sea level in both runs:
//!
//! - the level's spread across the box (max − min of η), the box's and the
//!   parent's own;
//! - the largest and the RMS difference in η and in the depth-mean current;
//! - the box's largest depth-mean speed, where, and the parent's there;
//! - with `strip=west,south,east,north` (degrees), the largest speed of
//!   each run in that box (a shore, a sound);
//! - with `points=name:lon,lat;…`, both runs' speed at each point (the
//!   box's node nearest it).
//!
//! ```text
//! cargo run --release --example nest_check -- <box run dir | .dgsnap> <parent .dgsnap> \
//!     [depth=5] [strip=w,s,e,n] [points=name:lon,lat;…] [from_h=0] [to_h=] [away=lon,lat,radius_m] \
//!     [transport=1]
//! ```
//!
//! `transport` is the largest factor by which the parent's velocity is
//! scaled to its transport over the box's bed (`transport_scaling`; 1: the
//! velocity as it is). Give it for a box nested with one, and for a box or
//! a parent on two beds (`[bathymetry.slopes_3d] layers_only`): their
//! snapshots hold the layers' depth means, their tide's transport over the
//! layers' bed, which is not another bed's velocity.
//!
//! `away` leaves the nodes within `radius_m` of a point out of the
//! differences (a pen the box resolves and the parent does not). The
//! summary is over the frames from `from_h` to `to_h` hours of the box's
//! time. Any other run on the box's mesh can take the box's place (a run
//! driven by a series: how far it is from the parent).

use std::collections::HashMap;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};

use dgcom::boundary::{RunChild, RunNestOptions, RunParent, RunParentError, SameMesh};
use dgcom::io::{CoordinateProjection, SnapshotFrame, SnapshotReader};
use dgcom::operators::DGOperators2D;
use dgcom::types::ElementIndex;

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

/// A running largest value and root mean square.
#[derive(Clone, Copy, Default)]
struct Gap {
    largest: f64,
    sum: f64,
    n: usize,
}

impl Gap {
    fn add(&mut self, x: f64) {
        self.largest = self.largest.max(x.abs());
        self.sum += x * x;
        self.n += 1;
    }

    fn rms(&self) -> f64 {
        (self.sum / self.n.max(1) as f64).sqrt()
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let usage = "usage: nest_check <box run dir | .dgsnap> <parent .dgsnap> [depth=5] \
                 [strip=w,s,e,n] [points=name:lon,lat;…] [from_h=0] [to_h=] \
                 [away=lon,lat,radius_m] [transport=1]";
    let mut inputs = args.iter().filter(|a| !a.contains('='));
    let (child_path, parent_path) = (inputs.next().ok_or(usage)?, inputs.next().ok_or(usage)?);
    let options: HashMap<&str, &str> = args.iter().filter_map(|a| a.split_once('=')).collect();
    let number = |key: &str, default: f64| -> Result<f64, Box<dyn Error>> {
        Ok(options.get(key).map_or(Ok(default), |s| s.parse())?)
    };
    let depth = number("depth", 5.0)?;
    let transport = number("transport", 1.0)?;
    let (from, to) = (
        3600.0 * number("from_h", 0.0)?,
        3600.0 * number("to_h", f64::INFINITY)?,
    );
    let numbers = |s: &str| -> Result<Vec<f64>, Box<dyn Error>> {
        Ok(s.split(',')
            .map(|v| v.trim().parse())
            .collect::<Result<_, _>>()?)
    };

    let mut child = SnapshotReader::open(snapshot_in(Path::new(child_path))?)?;
    let header = child.header().clone();
    let parent_path = snapshot_in(Path::new(parent_path))?;
    let ops = DGOperators2D::new(header.order);
    let nn = ops.n_nodes;
    let n = header.n_points();
    let projection = header.projection();
    let positions: Vec<[f64; 2]> = (0..n)
        .map(|p| {
            header.mesh.reference_to_physical(
                ElementIndex::new(p / nn),
                ops.nodes_r[p % nn],
                ops.nodes_s[p % nn],
            )
        })
        .collect();
    let xy = |lon: f64, lat: f64| -> Result<(f64, f64), Box<dyn Error>> {
        let projection = projection
            .as_ref()
            .ok_or("the box's snapshot has no projection for longitudes and latitudes")?;
        Ok(projection.geo_to_xy(lat, lon))
    };
    let run_child = RunChild {
        mesh: &header.mesh,
        ops: &ops,
        bed: &header.bathymetry,
        flow_bed: None,
        whole_elements: None,
        projection,
        clock: header.clock,
    };
    let nest = RunNestOptions {
        same_mesh: SameMesh::IfSo,
        transport_scaling: (transport > 1.0).then_some(transport),
        ..RunNestOptions::default()
    };

    // The nodes of the strip, the points' nodes and the nodes left out
    let strip: Option<Vec<usize>> = match options.get("strip") {
        Some(s) => {
            let b = numbers(s)?;
            let &[w, s, e, north] = &b[..] else {
                return Err("strip=west,south,east,north".into());
            };
            let ((x0, y0), (x1, y1)) = (xy(w, s)?, xy(e, north)?);
            Some(
                (0..n)
                    .filter(|&p| {
                        let [x, y] = positions[p];
                        (x0..=x1).contains(&x) && (y0..=y1).contains(&y)
                    })
                    .collect(),
            )
        }
        None => None,
    };
    let nearest = |x: f64, y: f64| {
        (0..n)
            .min_by(|&a, &b| {
                let d = |p: usize| (positions[p][0] - x).hypot(positions[p][1] - y);
                d(a).total_cmp(&d(b))
            })
            .expect("a mesh has nodes")
    };
    let mut points = Vec::new();
    for item in options
        .get("points")
        .into_iter()
        .flat_map(|s| s.split(';'))
        .filter(|s| !s.trim().is_empty())
    {
        let (name, at) = item.split_once(':').ok_or("points=name:lon,lat;…")?;
        let at = numbers(at)?;
        let (x, y) = xy(at[0], at[1])?;
        points.push((name.trim().to_string(), nearest(x, y)));
    }
    let away = match options.get("away") {
        Some(s) => {
            let a = numbers(s)?;
            let (x, y) = xy(a[0], a[1])?;
            Some((x, y, a[2]))
        }
        None => None,
    };
    let compared = |p: usize| {
        away.is_none_or(|(x, y, r)| (positions[p][0] - x).hypot(positions[p][1] - y) > r)
    };

    print!(
        "#  t_h  spread_box_cm spread_parent_cm  max_deta_cm rms_deta_cm  max_du rms_du  \
         box_max_speed x_m y_m parent_there"
    );
    if strip.is_some() {
        print!("  strip_box strip_parent");
    }
    for (name, _) in &points {
        print!("  {name}_box {name}_parent");
    }
    println!();

    let mut frame = SnapshotFrame::default();
    let (mut worst_spread, mut worst_spread_gap) = ((0.0_f64, 0.0_f64), 0.0_f64);
    let (mut eta_all, mut speed_all) = (Gap::default(), Gap::default());
    let mut fastest = (0.0_f64, 0.0_f64, 0.0_f64);
    let (mut strip_box, mut strip_parent) = (0.0_f64, 0.0_f64);
    let mut point_gaps = vec![(Gap::default(), 0.0_f64, 0.0_f64); points.len()];
    let mut frames = 0;
    for (i, t) in child.times()?.into_iter().enumerate() {
        if t < from - 1e-6 || t > to + 1e-6 {
            continue;
        }
        let parent = match RunParent::whole(&parent_path, &run_child, &nest, t) {
            Ok(parent) => parent,
            // Outside the parent's frames
            Err(RunParentError::Window { .. }) => continue,
            Err(e) => return Err(e.into()),
        };
        child.read_frame_into(i, &mut frame)?;
        let (mut lo_b, mut hi_b) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut lo_p, mut hi_p) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut d_eta, mut d_speed) = (Gap::default(), Gap::default());
        let mut fast = (0.0_f64, 0, 0.0_f64);
        let at = |p: usize| -> Option<(f64, f64, f64, f64, f64, f64)> {
            let bed = header.bathymetry[p];
            let deep = -bed >= depth && parent.still_water_depth(p).is_none_or(|d| d >= depth);
            if !deep {
                return None;
            }
            let (eta, (u, v)) = parent.state_at(p, t, bed)?;
            Some((
                f64::from(frame.eta[p]),
                f64::from(frame.u[p]),
                f64::from(frame.v[p]),
                eta,
                u,
                v,
            ))
        };
        for p in 0..n {
            let Some((eta_b, ub, vb, eta_p, up, vp)) = at(p) else {
                continue;
            };
            (lo_b, hi_b) = (lo_b.min(eta_b), hi_b.max(eta_b));
            (lo_p, hi_p) = (lo_p.min(eta_p), hi_p.max(eta_p));
            let speed = ub.hypot(vb);
            if speed > fast.0 {
                fast = (speed, p, up.hypot(vp));
            }
            if compared(p) {
                d_eta.add(eta_b - eta_p);
                d_speed.add((ub - up).hypot(vb - vp));
                eta_all.add(eta_b - eta_p);
                speed_all.add((ub - up).hypot(vb - vp));
            }
        }
        if d_eta.n == 0 {
            continue;
        }
        frames += 1;
        let (spread_b, spread_p) = (hi_b - lo_b, hi_p - lo_p);
        if spread_b > worst_spread.0 {
            worst_spread = (spread_b, spread_p);
        }
        worst_spread_gap = worst_spread_gap.max((spread_b - spread_p).abs());
        let [x, y] = positions[fast.1];
        if fast.0 > fastest.0 {
            fastest = (fast.0, fast.2, t);
        }
        print!(
            "{:6.3}  {:7.2} {:7.2}  {:7.2} {:6.2}  {:6.3} {:6.3}  {:6.3} {:7.1} {:7.1} {:6.3}",
            t / 3600.0,
            100.0 * spread_b,
            100.0 * spread_p,
            100.0 * d_eta.largest,
            100.0 * d_eta.rms(),
            d_speed.largest,
            d_speed.rms(),
            fast.0,
            x,
            y,
            fast.2
        );
        if let Some(strip) = &strip {
            let (mut b, mut q) = (0.0_f64, 0.0_f64);
            for &p in strip {
                if let Some((_, ub, vb, _, up, vp)) = at(p) {
                    b = b.max(ub.hypot(vb));
                    q = q.max(up.hypot(vp));
                }
            }
            strip_box = strip_box.max(b);
            strip_parent = strip_parent.max(q);
            print!("  {b:6.3} {q:6.3}");
        }
        for ((_, p), gap) in points.iter().zip(&mut point_gaps) {
            match at(*p) {
                Some((_, ub, vb, _, up, vp)) => {
                    gap.0.add((ub - up).hypot(vb - vp));
                    gap.1 = gap.1.max(ub.hypot(vb));
                    gap.2 = gap.2.max(up.hypot(vp));
                    print!("  {:6.3} {:6.3}", ub.hypot(vb), up.hypot(vp));
                }
                None => print!("     nan    nan"),
            }
        }
        println!();
    }
    if frames == 0 {
        return Err("no frame of the box inside the parent's frames and the window".into());
    }
    println!(
        "\n{frames} frames, nodes at least {depth} m deep in both runs:\n\
         \x20 level spread across the box: at most {:.1} cm (the parent's {:.1} cm then); the \
         two spreads apart by at most {:.1} cm\n\
         \x20 η against the parent's: at most {:.1} cm apart, RMS {:.2} cm\n\
         \x20 depth-mean current against the parent's: at most {:.3} m/s apart, RMS {:.3} m/s\n\
         \x20 the box's largest speed {:.3} m/s at {:.2} h (the parent's there {:.3} m/s)",
        100.0 * worst_spread.0,
        100.0 * worst_spread.1,
        100.0 * worst_spread_gap,
        100.0 * eta_all.largest,
        100.0 * eta_all.rms(),
        speed_all.largest,
        speed_all.rms(),
        fastest.0,
        fastest.2 / 3600.0,
        fastest.1
    );
    if strip.is_some() {
        println!(
            "  in the strip: the box's largest speed {strip_box:.3} m/s, the parent's \
             {strip_parent:.3} m/s"
        );
    }
    for ((name, _), (gap, b, q)) in points.iter().zip(&point_gaps) {
        println!(
            "  {name}: the box's largest speed {b:.3} m/s, the parent's {q:.3}; apart by at most \
             {:.3}, RMS {:.3} m/s",
            gap.largest,
            gap.rms()
        );
    }
    Ok(())
}
