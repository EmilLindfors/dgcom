//! The water a net pen exchanges with the sea around it, from a 3D run's
//! fields (F.5, `notes/farm.md` "Pen scale").
//!
//! For a circular net of radius `R` hanging `d` below the moving surface (the
//! collar floats), at one instant:
//!
//! ```text
//!     Q_in = ∫ max(0, −u·n) dA      over the net's cylinder, n outward,
//!     T_f  = π R² d / Q_in          the flushing time of the pen's volume,
//! ```
//!
//! the inflow through the net (m³/s) and the time it takes to bring in the
//! pen's volume; and the mean speed inside the net (from the surface to `d`)
//! and in a ring from 1.5 to 2.5 R around it, as a whole and as profiles over
//! depth. In steady flow through the net the inflow is the outflow; the
//! flushing time is the residence time of a well-mixed pen.
//!
//! The cylinder is [`N_AROUND`] panels around and 1 m panels down; the inside
//! and the ring are sampled on a square grid of a given spacing, every metre
//! down. A column's velocity is the element polynomial's ([`Probe2D`]) at the
//! layer centres, linear in depth between them and held above the top centre
//! and below the bottom one, at depths below the column's own surface (`z =
//! η + D σ`). Points below the bed, outside the mesh or in a column under
//! [`MIN_COLUMN`] are left out.

use std::f64::consts::PI;

use crate::mesh::{Mesh2D, PointLocator2D};
use crate::operators::DGOperators2D;
use crate::solver::Probe2D;
use crate::vertical::SigmaGrid;

/// Panels around the net's cylinder.
pub const N_AROUND: usize = 128;
/// Columns shallower than this (m) are left out (dry or nearly).
pub const MIN_COLUMN: f64 = 0.5;
/// The profiles' step in depth (m).
pub const PROFILE_STEP: f64 = 1.0;

/// One instant's fields of a 3D run, node by node as a snapshot holds them:
/// the surface `η`, the bed `B` (negative under water) and the layers'
/// velocity east and north, `[node][level]` from the bed up.
#[derive(Clone, Copy, Debug)]
pub struct LayeredVelocity<'a> {
    pub eta: &'a [f32],
    pub bed: &'a [f64],
    pub u: &'a [f32],
    pub v: &'a [f32],
}

/// The pen's water at one instant ([`NetExchange::evaluate`]).
#[derive(Clone, Debug, PartialEq)]
pub struct PenWater {
    /// Inflow through the net, `∫ max(0, −u·n) dA` (m³/s)
    pub inflow: f64,
    /// The pen's volume over the inflow (s); infinite without inflow
    pub flushing_time: f64,
    /// Mean speed inside the net, down to its depth (m/s)
    pub speed_inside: f64,
    /// Mean speed in the ring 1.5–2.5 R around it, down to the net's depth (m/s)
    pub speed_around: f64,
    /// Mean speed inside at each of [`NetExchange::depths`] (m/s), NaN where
    /// no column reaches
    pub profile_inside: Vec<f64>,
    /// The same in the ring around
    pub profile_around: Vec<f64>,
}

/// A net pen's sampling points on a mesh (see the module docs).
#[derive(Clone, Debug)]
pub struct NetExchange {
    centre: [f64; 2],
    radius: f64,
    net_depth: f64,
    /// The cylinder's columns, with their outward normals
    net: Vec<(Probe2D, [f64; 2])>,
    /// The panels' depths (their centres, m below the surface) and area (m²)
    panel_depths: Vec<f64>,
    panel_area: f64,
    inside: Vec<Probe2D>,
    around: Vec<Probe2D>,
    /// The profiles' depths (m below the surface)
    depths: Vec<f64>,
    column: VelocityColumn,
}

impl NetExchange {
    /// The net of radius `radius` and depth `net_depth` (m) centred at
    /// `centre` (m, mesh coordinates) on `mesh` at the order of `ops`, its
    /// layers `sigma`; the inside and the ring sampled every `spacing` m, the
    /// profiles down to 1.5 times the net's depth.
    pub fn new(
        mesh: &Mesh2D,
        ops: &DGOperators2D,
        sigma: &SigmaGrid,
        centre: [f64; 2],
        radius: f64,
        net_depth: f64,
        spacing: f64,
    ) -> Self {
        assert!(
            radius > 0.0 && net_depth > 0.0 && spacing > 0.0,
            "a net needs a positive radius, depth and sampling spacing"
        );
        let locator = PointLocator2D::new(mesh);
        let net = (0..N_AROUND)
            .filter_map(|a| {
                let phi = 2.0 * PI * (a as f64 + 0.5) / N_AROUND as f64;
                let normal = [phi.cos(), phi.sin()];
                let p = [
                    centre[0] + radius * normal[0],
                    centre[1] + radius * normal[1],
                ];
                Probe2D::at(&locator, ops, p).map(|probe| (probe, normal))
            })
            .collect();
        let n_down = net_depth.ceil() as usize;
        let panel_depths = (0..n_down)
            .map(|k| (k as f64 + 0.5) * net_depth / n_down as f64)
            .collect();
        let panel_area = 2.0 * PI * radius / N_AROUND as f64 * net_depth / n_down as f64;
        let reach = 2.5 * radius;
        let m = (reach / spacing).ceil() as i64;
        let (mut inside, mut around) = (Vec::new(), Vec::new());
        for j in -m..=m {
            for i in -m..=m {
                let (dx, dy) = (i as f64 * spacing, j as f64 * spacing);
                let r = dx.hypot(dy);
                let into = if r < radius {
                    &mut inside
                } else if (1.5 * radius..2.5 * radius).contains(&r) {
                    &mut around
                } else {
                    continue;
                };
                if let Some(probe) = Probe2D::at(&locator, ops, [centre[0] + dx, centre[1] + dy]) {
                    into.push(probe);
                }
            }
        }
        let n_depths = (1.5 * net_depth / PROFILE_STEP).floor() as usize + 1;
        Self {
            centre,
            radius,
            net_depth,
            net,
            panel_depths,
            panel_area,
            inside,
            around,
            depths: (0..n_depths).map(|k| k as f64 * PROFILE_STEP).collect(),
            column: VelocityColumn::new(sigma),
        }
    }

    /// The net's centre (m), radius (m) and depth (m).
    pub fn net(&self) -> ([f64; 2], f64, f64) {
        (self.centre, self.radius, self.net_depth)
    }

    /// The pen's volume `π R² d` (m³).
    pub fn volume(&self) -> f64 {
        PI * self.radius * self.radius * self.net_depth
    }

    /// The profiles' depths (m below the surface).
    pub fn depths(&self) -> &[f64] {
        &self.depths
    }

    /// The pen's water in `fields`.
    ///
    /// # Panics
    /// If the fields' lengths do not match the mesh and the layers.
    pub fn evaluate(&self, fields: LayeredVelocity<'_>) -> PenWater {
        let mut column = self.column.clone();

        let mut inflow = 0.0;
        for (probe, normal) in &self.net {
            if column.read(probe, fields) {
                for &d in &self.panel_depths {
                    if let Some([u, v]) = column.at(d) {
                        inflow += (-(u * normal[0] + v * normal[1])).max(0.0) * self.panel_area;
                    }
                }
            }
        }
        let (profile_inside, speed_inside) = self.profile(&self.inside, fields, &mut column);
        let (profile_around, speed_around) = self.profile(&self.around, fields, &mut column);
        PenWater {
            inflow,
            flushing_time: if inflow > 0.0 {
                self.volume() / inflow
            } else {
                f64::INFINITY
            },
            speed_inside,
            speed_around,
            profile_inside,
            profile_around,
        }
    }

    /// The mean speed of `columns` at each profile depth, and over all their
    /// points down to the net's depth.
    fn profile(
        &self,
        columns: &[Probe2D],
        fields: LayeredVelocity<'_>,
        column: &mut VelocityColumn,
    ) -> (Vec<f64>, f64) {
        let mut sums = vec![(0.0, 0usize); self.depths.len()];
        for probe in columns {
            if !column.read(probe, fields) {
                continue;
            }
            for (&d, sum) in self.depths.iter().zip(&mut sums) {
                if let Some([u, v]) = column.at(d) {
                    sum.0 += u.hypot(v);
                    sum.1 += 1;
                }
            }
        }
        let within = self.depths.partition_point(|&d| d <= self.net_depth);
        let (total, n) = sums[..within]
            .iter()
            .fold((0.0, 0), |(s, n), &(a, m)| (s + a, n + m));
        let profile = sums
            .iter()
            .map(|&(s, n)| if n > 0 { s / n as f64 } else { f64::NAN })
            .collect();
        (profile, if n > 0 { total / n as f64 } else { f64::NAN })
    }
}

/// A water column's horizontal velocity over depth at one point of a 3D
/// run's fields: the element polynomial's ([`Probe2D`]) at the layer
/// centres, linear in depth between them and held above the top centre and
/// below the bottom one ([`VelocityColumn::at`]), as [`NetExchange`] samples
/// the net and the water around it.
#[derive(Clone, Debug)]
pub struct VelocityColumn {
    /// The layer centres' depths per unit column depth, from the surface down
    unit_depths: Vec<f64>,
    surface: f64,
    depth: f64,
    /// The layer centres' depths (m), from the surface down
    at: Vec<f64>,
    velocity: Vec<[f64; 2]>,
}

impl VelocityColumn {
    /// A column of the layers `sigma`, not yet read.
    pub fn new(sigma: &SigmaGrid) -> Self {
        let n_levels = sigma.sigma_rho().len();
        Self {
            unit_depths: sigma.sigma_rho().iter().rev().map(|s| -s).collect(),
            surface: 0.0,
            depth: 0.0,
            at: vec![0.0; n_levels],
            velocity: vec![[0.0; 2]; n_levels],
        }
    }

    /// Read the column at `probe` from `fields`; false if it is shallower
    /// than [`MIN_COLUMN`] (or dry), and then the column is not changed.
    ///
    /// # Panics
    /// If the fields' lengths do not match each other and the layers.
    pub fn read(&mut self, probe: &Probe2D, fields: LayeredVelocity<'_>) -> bool {
        let nl = self.unit_depths.len();
        assert_eq!(fields.u.len(), fields.eta.len() * nl, "u is [node][level]");
        assert_eq!(fields.v.len(), fields.u.len(), "v is [node][level]");
        assert_eq!(fields.bed.len(), fields.eta.len(), "a bed per node");
        let w = probe.weights();
        let first = probe.element().as_usize() * w.len();
        let (mut surface, mut depth) = (0.0, 0.0);
        for (i, wi) in w.iter().enumerate() {
            let eta = f64::from(fields.eta[first + i]);
            surface += wi * eta;
            depth += wi * (eta - fields.bed[first + i]);
        }
        // NaN (a dry element's) fails too
        if depth.is_nan() || depth < MIN_COLUMN {
            return false;
        }
        self.surface = surface;
        self.depth = depth;
        for (k, unit) in self.unit_depths.iter().enumerate() {
            // From the surface down: level nl − 1 − k
            let level = nl - 1 - k;
            let mut velocity = [0.0; 2];
            for (i, wi) in w.iter().enumerate() {
                let at = (first + i) * nl + level;
                velocity[0] += wi * f64::from(fields.u[at]);
                velocity[1] += wi * f64::from(fields.v[at]);
            }
            self.at[k] = unit * depth;
            self.velocity[k] = velocity;
        }
        true
    }

    /// The surface `η` (m) of the column last read.
    pub fn surface(&self) -> f64 {
        self.surface
    }

    /// The depth `η − B` (m) of the column last read.
    pub fn depth(&self) -> f64 {
        self.depth
    }

    /// The velocity east and north (m/s) `d` m below the surface of the
    /// column last read, `None` below the bed.
    pub fn at(&self, d: f64) -> Option<[f64; 2]> {
        if d > self.depth {
            return None;
        }
        let n = self.at.len();
        if d <= self.at[0] {
            return Some(self.velocity[0]);
        }
        if d >= self.at[n - 1] {
            return Some(self.velocity[n - 1]);
        }
        let k = self.at.partition_point(|&a| a < d);
        let w = (d - self.at[k - 1]) / (self.at[k] - self.at[k - 1]);
        let (a, b) = (self.velocity[k - 1], self.velocity[k]);
        Some([0, 1].map(|c| (1.0 - w) * a[c] + w * b[c]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vertical::UniformStretching;

    const N_LEVELS: usize = 8;

    struct Setup {
        mesh: Mesh2D,
        ops: DGOperators2D,
        sigma: SigmaGrid,
    }

    impl Setup {
        /// A 300 m square of 10 m P2 elements and uniform levels.
        fn new() -> Self {
            Self {
                mesh: Mesh2D::uniform_rectangle(0.0, 300.0, 0.0, 300.0, 30, 30),
                ops: DGOperators2D::new(2),
                sigma: SigmaGrid::new(N_LEVELS, UniformStretching),
            }
        }

        /// The fields of a flat bed `depth` m deep at rest level, the
        /// velocity a function of the layer `velocity(level)`.
        fn fields(
            &self,
            depth: impl Fn(f64, f64) -> f64,
            velocity: impl Fn(usize) -> [f64; 2],
        ) -> (Vec<f32>, Vec<f64>, Vec<f32>, Vec<f32>) {
            let nn = self.ops.n_nodes;
            let n = self.mesh.n_elements * nn;
            let mut bed = vec![0.0; n];
            for k in 0..self.mesh.n_elements {
                for i in 0..nn {
                    let [x, y] = self.mesh.reference_to_physical(
                        crate::types::ElementIndex::new(k),
                        self.ops.nodes_r[i],
                        self.ops.nodes_s[i],
                    );
                    bed[k * nn + i] = -depth(x, y);
                }
            }
            let (mut u, mut v) = (vec![0.0f32; n * N_LEVELS], vec![0.0f32; n * N_LEVELS]);
            for node in 0..n {
                for l in 0..N_LEVELS {
                    let [a, b] = velocity(l);
                    u[node * N_LEVELS + l] = a as f32;
                    v[node * N_LEVELS + l] = b as f32;
                }
            }
            (vec![0.0; n], bed, u, v)
        }

        fn net(&self, radius: f64, net_depth: f64) -> NetExchange {
            NetExchange::new(
                &self.mesh,
                &self.ops,
                &self.sigma,
                [150.3, 149.1],
                radius,
                net_depth,
                2.0,
            )
        }
    }

    /// A uniform current `U` through the net: the inflow is `U · 2R · d`
    /// (the cylinder's projected area), to the panels' midpoint rule; the
    /// flushing time `πR/(2U)`; every speed and profile `U`.
    #[test]
    fn a_uniform_current_flows_in_through_the_projected_area() {
        let setup = Setup::new();
        let (radius, net_depth, speed) = (25.5, 20.0, 0.3);
        let (eta, bed, u, v) = setup.fields(|_, _| 50.0, |_| [0.6 * speed, -0.8 * speed]);
        let net = setup.net(radius, net_depth);
        let water = net.evaluate(LayeredVelocity {
            eta: &eta,
            bed: &bed,
            u: &u,
            v: &v,
        });
        let exact = speed * 2.0 * radius * net_depth;
        assert!(
            (water.inflow / exact - 1.0).abs() < 1e-3,
            "{} vs {exact}",
            water.inflow
        );
        let flushing = PI * radius / (2.0 * speed);
        assert!((water.flushing_time / flushing - 1.0).abs() < 1e-3);
        let close = |a: f64| (a - speed).abs() < 1e-6;
        assert!(close(water.speed_inside) && close(water.speed_around));
        assert!(water.profile_inside.iter().all(|&s| close(s)));
        assert!(water.profile_around.iter().all(|&s| close(s)));
        assert_eq!(net.depths().len(), 31);
    }

    /// A current sheared linearly over depth is linear between the layer
    /// centres, held above the top one; at rest nothing flows in.
    #[test]
    fn a_sheared_current_is_linear_between_the_layer_centres() {
        let setup = Setup::new();
        let depth = 40.0;
        // Layer l's centre is (l + 0.5)/8 of the depth above the bed
        let speed_at = |height: f64| 0.1 + 0.4 * height / depth;
        let (eta, bed, u, v) = setup.fields(
            |_, _| depth,
            |l| [speed_at((l as f64 + 0.5) / N_LEVELS as f64 * depth), 0.0],
        );
        let net = setup.net(25.5, 20.0);
        let water = net.evaluate(LayeredVelocity {
            eta: &eta,
            bed: &bed,
            u: &u,
            v: &v,
        });
        let top = depth / (2.0 * N_LEVELS as f64);
        for (&d, &s) in net.depths().iter().zip(&water.profile_inside) {
            let expect = speed_at(depth - d.max(top));
            assert!((s - expect).abs() < 1e-6, "{d} m: {s} vs {expect}");
        }
        let (eta, bed, u, v) = setup.fields(|_, _| depth, |_| [0.0, 0.0]);
        let still = net.evaluate(LayeredVelocity {
            eta: &eta,
            bed: &bed,
            u: &u,
            v: &v,
        });
        assert_eq!(still.inflow, 0.0);
        assert_eq!(still.flushing_time, f64::INFINITY);
    }

    /// A column reads the surface and the depth at its point and the layers'
    /// velocity over depth; below its bed there is none, and a column under
    /// [`MIN_COLUMN`] is not read.
    #[test]
    fn a_column_reads_the_surface_the_depth_and_the_layers() {
        let setup = Setup::new();
        let (mut eta, bed, u, v) = setup.fields(|x, _| 20.0 + 0.1 * x, |l| [l as f64, -1.0]);
        eta.fill(0.5);
        let fields = LayeredVelocity {
            eta: &eta,
            bed: &bed,
            u: &u,
            v: &v,
        };
        let locator = PointLocator2D::new(&setup.mesh);
        let probe = Probe2D::at(&locator, &setup.ops, [103.0, 51.0]).expect("in the mesh");
        let mut column = VelocityColumn::new(&setup.sigma);
        assert!(column.read(&probe, fields));
        assert!((column.surface() - 0.5).abs() < 1e-12);
        let depth = 0.5 + 20.0 + 10.3;
        assert!((column.depth() - depth).abs() < 1e-9, "{}", column.depth());
        let near = |a: Option<[f64; 2]>, b: [f64; 2]| {
            a.is_some_and(|a| (a[0] - b[0]).abs() < 1e-9 && (a[1] - b[1]).abs() < 1e-9)
        };
        // The top layer held above its centre, the bottom one below its own
        assert!(near(column.at(0.0), [(N_LEVELS - 1) as f64, -1.0]));
        assert!(near(column.at(depth - 0.01), [0.0, -1.0]));
        // Halfway between the top two centres
        let half = 1.0 / N_LEVELS as f64 * depth;
        assert!(near(column.at(half), [N_LEVELS as f64 - 1.5, -1.0]));
        assert_eq!(column.at(depth + 0.01), None);

        let (eta, bed, u, v) = setup.fields(|_, _| 0.2, |_| [1.0, 0.0]);
        let shallow = LayeredVelocity {
            eta: &eta,
            bed: &bed,
            u: &u,
            v: &v,
        };
        assert!(!column.read(&probe, shallow));
        assert!(
            (column.depth() - depth).abs() < 1e-9,
            "a shallow column leaves it"
        );
    }

    /// Below the bed nothing counts: over a 10 m bed a 20 m net takes in
    /// `U · 2R · 10`, and the profiles end at the bed.
    #[test]
    fn the_bed_cuts_the_net_and_the_profiles() {
        let setup = Setup::new();
        let (radius, speed) = (25.5, 0.2);
        let (eta, bed, u, v) = setup.fields(|_, _| 10.0, |_| [speed, 0.0]);
        let net = setup.net(radius, 20.0);
        let water = net.evaluate(LayeredVelocity {
            eta: &eta,
            bed: &bed,
            u: &u,
            v: &v,
        });
        let exact = speed * 2.0 * radius * 10.0;
        assert!(
            (water.inflow / exact - 1.0).abs() < 1e-3,
            "{}",
            water.inflow
        );
        for (&d, &s) in net.depths().iter().zip(&water.profile_inside) {
            assert_eq!(s.is_nan(), d > 10.0, "{d} m: {s}");
        }
    }
}
