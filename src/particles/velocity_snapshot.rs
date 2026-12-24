//! The current of a run's snapshot frames ([`SnapshotFrame`]), linear in time
//! between two of them: particles in a finished run, without the run.
//!
//! With `Δt` between the frames the linear interpolation misses at most
//! `(ωΔt)²/8` of a tide of frequency `ω`: 0.06 % of M2 at 10 min, 0.8 % at
//! half an hour, 3 % at an hour.
//!
//! The particles move with either
//! - the depth-mean current (2D and 3D runs), of a tracer mixed through the
//!   column ([`super::WalkTracer::DepthIntegrated`]); or
//! - the current at a fixed depth below the moving surface (3D runs), of
//!   drogued drifters and of what keeps its depth
//!   ([`super::WalkTracer::Surface`]: a layer as thick everywhere). Where the
//!   water is shallower the particle moves with the lowest layer.
//!
//! A snapshot holds neither the vertical velocity nor the eddy diffusivity, so
//! particles that rise, sink or mix vertically need the running model
//! ([`super::Solution3DVelocity`]).

use super::velocity::{ParticleVelocity2D, time_fraction};
use crate::io::{SnapshotFrame, SnapshotHeader};
use crate::solver::{WaterColumn, WetDryConfig, transport_mean};
use crate::types::ElementIndex;
use crate::vertical::SigmaGrid;

/// The current between two frames of a snapshot file (see the module docs).
#[derive(Clone, Copy)]
pub struct SnapshotVelocity2D<'a> {
    before: &'a SnapshotFrame,
    after: &'a SnapshotFrame,
    bed: &'a [f64],
    /// The depth below the surface, the σ-grid and the layered fields u and v
    /// (`None`: the depth mean)
    layer: Option<(f64, &'a SigmaGrid, [usize; 2])>,
}

impl<'a> SnapshotVelocity2D<'a> {
    /// The current of the file with `header` between its frames `before` and
    /// `after`, held outside them: the depth mean, or `depth` metres below
    /// the surface. `None` for a depth in a file without layered velocities
    /// (a 2D run's).
    pub fn between(
        header: &'a SnapshotHeader,
        before: &'a SnapshotFrame,
        after: &'a SnapshotFrame,
        depth: Option<f64>,
    ) -> Option<Self> {
        let layer = match depth {
            Some(depth) => {
                let levels = header.levels.as_ref()?;
                let fields = [levels.field("u")?, levels.field("v")?];
                Some((depth, &levels.sigma, fields))
            }
            None => None,
        };
        Some(Self {
            before,
            after,
            bed: &header.bathymetry,
            layer,
        })
    }

    /// The water's depth at node `i` of the mesh (m), 0 if dry.
    #[inline]
    fn node_depth(&self, frame: &SnapshotFrame, i: usize) -> f64 {
        (f64::from(frame.eta[i]) - self.bed[i]).max(0.0)
    }

    /// The velocity of one frame at the point, zero where it is dry.
    fn sample(&self, frame: &SnapshotFrame, element: ElementIndex, weights: &[f64]) -> [f64; 2] {
        let first = element.as_usize() * weights.len();
        let (depth, velocity) = match self.layer {
            None => transport_mean(weights, |i| {
                let h = self.node_depth(frame, first + i);
                let [u, v] = [&frame.u, &frame.v].map(|c| f64::from(c[first + i]));
                (h, [h * u, h * v])
            }),
            Some((below, sigma, [u, v])) => {
                let column = WaterColumn::new(element, weights, &frame.eta, self.bed, sigma);
                let depth = column.depth();
                let velocity = if depth > WetDryConfig::DEFAULT_H_DRY {
                    let at = (-below / depth).max(-1.0);
                    column.velocity_at_sigma([&frame.layers[u][..], &frame.layers[v][..]], at)
                } else {
                    [0.0; 2]
                };
                (depth, velocity)
            }
        };
        if depth > WetDryConfig::DEFAULT_H_DRY {
            velocity
        } else {
            [0.0; 2]
        }
    }

    /// `Σ weights · depth` of one frame over the element's nodes.
    fn depth_sum(&self, frame: &SnapshotFrame, element: ElementIndex, weights: &[f64]) -> f64 {
        let first = element.as_usize() * weights.len();
        weights
            .iter()
            .enumerate()
            .map(|(i, w)| w * self.node_depth(frame, first + i))
            .sum()
    }

    /// `f` of the two frames, linear in time at `t`.
    fn at<const N: usize>(&self, t: f64, f: impl Fn(&SnapshotFrame) -> [f64; N]) -> [f64; N] {
        let a = time_fraction(self.before.t, self.after.t, t);
        let before = f(self.before);
        if a == 0.0 {
            return before;
        }
        let after = f(self.after);
        std::array::from_fn(|c| (1.0 - a) * before[c] + a * after[c])
    }
}

impl ParticleVelocity2D for SnapshotVelocity2D<'_> {
    fn velocity(&self, element: ElementIndex, weights: &[f64], t: f64) -> [f64; 2] {
        self.at(t, |frame| self.sample(frame, element, weights))
    }

    fn depth(&self, element: ElementIndex, weights: &[f64], t: f64) -> Option<f64> {
        let [depth] = self.at(t, |frame| [self.depth_sum(frame, element, weights)]);
        Some(depth)
    }

    fn depth_gradient(
        &self,
        element: ElementIndex,
        gradient_weights: [&[f64]; 2],
        t: f64,
    ) -> Option<[f64; 2]> {
        Some(self.at(t, |frame| {
            gradient_weights.map(|g| self.depth_sum(frame, element, g))
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::{SnapshotReader, SnapshotWriter};
    use crate::mesh::Mesh2D;
    use crate::operators::DGOperators2D;
    use crate::particles::SWEVelocity2D;
    use crate::solver::{SWESolution2D, SWEState2D};

    /// Two states written to a snapshot file and read back move a particle as
    /// the states themselves do: the same velocity, depth and depth gradient
    /// at any point and time, to the file's `f32`, over a bed that falls dry.
    #[test]
    fn a_files_current_is_the_states() {
        let mesh = Mesh2D::uniform_rectangle(0.0, 300.0, 0.0, 200.0, 3, 2);
        let ops = DGOperators2D::new(3);
        let nn = ops.n_nodes;
        let n = mesh.n_elements * nn;
        let bed: Vec<f64> = (0..n)
            .map(|i| -8.0 + 9.0 * (0.37 * i as f64).sin())
            .collect();
        let state = |shift: f64| {
            let mut q = SWESolution2D::new(mesh.n_elements, nn);
            for k in ElementIndex::iter(mesh.n_elements) {
                for i in 0..nn {
                    let at = (k.as_usize() * nn + i) as f64;
                    let h = (0.4 * shift - bed[k.as_usize() * nn + i]).max(0.0);
                    let (u, v) = ((0.2 * at + shift).cos(), (0.5 * at - shift).sin());
                    q.set_state(k, i, SWEState2D::new(h, h * u, h * v));
                }
            }
            q
        };
        let (q0, q1) = (state(0.0), state(1.0));
        let h_min = WetDryConfig::DEFAULT_H_DRY;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.dgsnap");
        let mut writer =
            SnapshotWriter::create(&path, &mesh, &ops, &bed, None, &[], h_min).unwrap();
        writer.write_state(100.0, &q0, &[]).unwrap();
        writer.write_state(700.0, &q1, &[]).unwrap();
        let mut reader = SnapshotReader::open(&path).unwrap();
        let frames = [0, 1].map(|i| reader.read_frame(i).unwrap());
        let header = reader.header();
        let of_file = SnapshotVelocity2D::between(header, &frames[0], &frames[1], None).unwrap();
        let of_states = SWEVelocity2D::between(100.0, &q0, 700.0, &q1, h_min);
        assert!(
            SnapshotVelocity2D::between(header, &frames[0], &frames[1], Some(1.0)).is_none(),
            "a 2D file has no layers"
        );
        let mut w = vec![0.0; nn];
        let (mut gx, mut gy) = (w.clone(), w.clone());
        let mut fastest = 0.0_f64;
        for k in ElementIndex::iter(mesh.n_elements) {
            for (r, s) in [(-1.0, 1.0), (0.3, -0.6), (0.0, 0.0), (0.9, 0.8)] {
                ops.interpolation_weights_into(r, s, &mut w);
                ops.interpolation_gradient_weights_into(r, s, &mut gx, &mut gy);
                for t in [0.0, 100.0, 250.0, 700.0, 900.0] {
                    let (a, b) = (of_file.velocity(k, &w, t), of_states.velocity(k, &w, t));
                    let d = |v: &dyn ParticleVelocity2D| v.depth(k, &w, t).unwrap();
                    let g = |v: &dyn ParticleVelocity2D| v.depth_gradient(k, [&gx, &gy], t);
                    let (ga, gb) = (g(&of_file).unwrap(), g(&of_states).unwrap());
                    assert!((d(&of_file) - d(&of_states)).abs() < 1e-5);
                    for c in 0..2 {
                        assert!((a[c] - b[c]).abs() < 1e-5, "{a:?} {b:?}");
                        assert!((ga[c] - gb[c]).abs() < 1e-4, "{ga:?} {gb:?}");
                        fastest = fastest.max(b[c].abs());
                    }
                }
            }
        }
        assert!(fastest > 0.3);
    }
}
