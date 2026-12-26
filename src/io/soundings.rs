//! Measured depths at points, and the field that corrects a raster to them.
//!
//! A bed raster's sea is an interpolation wherever its source had no
//! soundings: Kartverket's 50 m topobathy model is 10–35 m too shallow at
//! every station of Kattholmen's environmental survey, whose nearest chart
//! soundings are 340–460 m away (`notes/inputs-forcing.md` P1.6). Surveys
//! measure the bed at points: a fish farm's MOM-B survey has 10–20+
//! stations under and around its cages. [`crate::io::BedRaster::correct_to_soundings`]
//! moves the raster's sea towards them with the field [`SimpleKriging`]
//! builds here.
//!
//! # The correction
//!
//! At station k the residual is `e_k = B_k − B̃(x_k)`, its measured bed
//! elevation less the raster's. The residuals are taken as samples of a
//! zero-mean random field with the spherical covariance `σ² ρ(d/R)`,
//!
//! ```text
//! ρ(s) = 1 − 3s/2 + s³/2   for s < 1,   0 beyond,
//! ```
//!
//! plus independent noise of variance `τ²` at each station (its position,
//! the tide at the time of sounding, the bed's slope inside a pixel). The
//! simple-kriging estimate, the field's mean given the residuals (Cressie,
//! *Statistics for Spatial Data*, 1993, §3.4.5; Chilès and Delfiner,
//! *Geostatistics*, 2012, §3.3), is
//!
//! ```text
//! ê(x) = Σ_k σ² ρ(|x − x_k|/R) α_k,   (σ² P + τ² I) α = e,   P_kj = ρ(|x_k − x_j|/R).
//! ```
//!
//! It tends to `e_k` at a station as `τ → 0`, shrinks towards 0 where few
//! stations agree under a large noise, and is exactly 0 farther than `R`
//! from every station: there the raster is left as it is. The zero mean is
//! the choice: a survey's bias near its stations says nothing about the bed
//! away from them (farms are placed in deep water). The spherical
//! covariance is the one the farms' residuals show, their semivariance
//! rising nearly linearly with distance. How far it reaches depends on the
//! two beds compared: among Frøya's 682 survey stations, all under or
//! beside the cages, it levels off by about 800 m, but between them and
//! the ends of the farms' mooring lines, on the slopes around, by 100 m. A
//! range fitted to one kind of place carries its residual onto the other:
//! with 800 m the surveys made the bed at the lines worse than the raster
//! has it, with 250 m not (`notes/inputs-forcing.md`).
//!
//! `σ²` is the stations' mean square residual less `τ²` (0 if that is
//! negative: residuals no larger than the noise correct nothing). Stations
//! farther than `R` apart do not interact, so the matrix is sparse. It is
//! symmetric positive definite, no eigenvalue below `τ²` and none above
//! `τ² + n σ²` with `n` the most stations within `R` of one, so conjugate
//! gradients solve it in a number of steps that grows as `√n σ/τ` and not
//! with the stations: a sea chart's contours, 200,000 points in one
//! connected net, take seconds.
//!
//! # File format
//!
//! Farms' surveys and mooring lines come from `scripts/farm_survey_depths.py`,
//! the public sea chart's contours, soundings and shoals from
//! `scripts/chart_soundings.py`; a case takes any number of files.
//!
//! A CSV file with a header row naming its columns; `lon`, `lat` (degrees)
//! and `depth_m` (m below mean sea level, positive under water) are read and
//! the others ignored. Blank lines and lines starting with `#` are skipped.
//! A survey's depths are as sounded, the tide at the time not taken off:
//! that is part of the noise.
//!
//! ```text
//! # Kattholmen, MOM-B 2026-04-21
//! site,report,date,lon,lat,depth_m
//! 14042,25633,2026-04-21,8.67452,63.86931,41.0
//! ```

use std::collections::HashMap;
use std::path::Path;

use crate::io::{CoordinateProjection, LocalProjection};
use crate::mesh::{Bathymetry2D, Mesh2D, PointLocator2D};
use crate::operators::DGOperators2D;

/// A measured depth at a point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sounding {
    /// Longitude (degrees east)
    pub lon: f64,
    /// Latitude (degrees north)
    pub lat: f64,
    /// Depth below mean sea level (m, positive under water)
    pub depth: f64,
}

/// A soundings file that could not be read.
#[derive(Debug, thiserror::Error)]
pub enum SoundingsError {
    /// The file could not be read.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// A line is malformed.
    #[error("line {line}: {message}")]
    Parse {
        /// 1-based line number
        line: usize,
        /// What is wrong with it
        message: String,
    },
}

/// Read a soundings file (see the [module docs](self)).
pub fn read_soundings_file(path: impl AsRef<Path>) -> Result<Vec<Sounding>, SoundingsError> {
    parse_soundings_str(&std::fs::read_to_string(path)?)
}

/// Parse a soundings file's contents (see the [module docs](self)).
pub fn parse_soundings_str(text: &str) -> Result<Vec<Sounding>, SoundingsError> {
    let mut columns: Option<(usize, [usize; 3])> = None;
    let mut soundings = Vec::new();
    for (n, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let error = |message: String| SoundingsError::Parse {
            line: n + 1,
            message,
        };
        let fields: Vec<&str> = line.split(',').map(str::trim).collect();
        let Some((width, [lon, lat, depth])) = columns else {
            let find = |name: &str| {
                fields
                    .iter()
                    .position(|f| *f == name)
                    .ok_or_else(|| error(format!("the header has no `{name}` column")))
            };
            columns = Some((fields.len(), [find("lon")?, find("lat")?, find("depth_m")?]));
            continue;
        };
        if fields.len() != width {
            return Err(error(format!(
                "{} fields where the header has {width}",
                fields.len()
            )));
        }
        let number = |i: usize, name: &str| -> Result<f64, SoundingsError> {
            fields[i]
                .parse::<f64>()
                .ok()
                .filter(|v| v.is_finite())
                .ok_or_else(|| error(format!("`{name}` is not a number: {:?}", fields[i])))
        };
        soundings.push(Sounding {
            lon: number(lon, "lon")?,
            lat: number(lat, "lat")?,
            depth: number(depth, "depth_m")?,
        });
    }
    if columns.is_none() {
        return Err(SoundingsError::Parse {
            line: 0,
            message: "no header row".into(),
        });
    }
    Ok(soundings)
}

/// What [`crate::io::BedRaster::correct_to_soundings`] did.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SoundingCorrection {
    /// The stations given
    pub stations: usize,
    /// Those outside the raster, left out
    pub off_raster: usize,
    /// Those on the raster's land, left out
    pub on_land: usize,
    /// Those used
    pub used: usize,
    /// At each station used, its depth less the raster's before the
    /// correction (m; positive where the raster was too shallow)
    pub deeper_than_raster: Vec<f64>,
    /// The same after it
    pub deeper_than_corrected: Vec<f64>,
    /// The field's standard deviation `σ` (m)
    pub signal: f64,
    /// Pixels moved
    pub pixels: usize,
    /// Pixels held at the shallowest depth a correction lifts to
    pub held: usize,
    /// The largest deepening of a pixel (m)
    pub deepened_by: f64,
    /// The largest shoaling of a pixel (m)
    pub shoaled_by: f64,
}

impl SoundingCorrection {
    /// The median and quartiles of `values` (NaN if empty).
    pub fn quartiles(values: &[f64]) -> [f64; 3] {
        let mut v = values.to_vec();
        v.sort_by(f64::total_cmp);
        let at = |q: f64| {
            if v.is_empty() {
                return f64::NAN;
            }
            let x = q * (v.len() - 1) as f64;
            let (i, t) = (x.floor() as usize, x.fract());
            v[i] + t * (v[(i + 1).min(v.len() - 1)] - v[i])
        };
        [at(0.25), at(0.5), at(0.75)]
    }
}

/// A bed on a mesh against measured depths.
///
/// A corrected raster fits its soundings to the metre; the bed a run steps on
/// is that raster on the mesh's nodes, then smoothed, blended or raised where
/// the case asks for it, and each of these can move it by more than the
/// correction did.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BedAtSoundings {
    /// The stations given
    pub stations: usize,
    /// Those outside the mesh, left out
    pub off_mesh: usize,
    /// Those where the bed is land (at or above mean sea level), left out
    pub on_land: usize,
    /// At each other station, its depth less the bed's there, by the
    /// element's polynomial (m; positive where the bed is too shallow)
    pub deeper_than_bed: Vec<f64>,
}

impl BedAtSoundings {
    /// `bed` on `mesh`, which `projection` places, at the `stations`.
    pub fn new(
        mesh: &Mesh2D,
        ops: &DGOperators2D,
        bed: &Bathymetry2D,
        projection: &LocalProjection,
        stations: &[Sounding],
    ) -> Self {
        let locator = PointLocator2D::new(mesh);
        let mut weights = vec![0.0; ops.n_nodes];
        let mut out = Self {
            stations: stations.len(),
            ..Self::default()
        };
        for station in stations {
            let (x, y) = projection.geo_to_xy(station.lat, station.lon);
            let Some(at) = locator.locate([x, y]) else {
                out.off_mesh += 1;
                continue;
            };
            ops.interpolation_weights_into(at.r, at.s, &mut weights);
            let nodes = bed.element(at.element);
            let z: f64 = nodes.iter().zip(&weights).map(|(z, w)| z * w).sum();
            if z >= 0.0 {
                out.on_land += 1;
            } else {
                out.deeper_than_bed.push(station.depth + z);
            }
        }
        out
    }

    /// The median distance between the measured depth and the bed's (m; NaN
    /// if no station is on the mesh's water).
    pub fn median_misfit(&self) -> f64 {
        let sizes: Vec<f64> = self.deeper_than_bed.iter().map(|d| d.abs()).collect();
        SoundingCorrection::quartiles(&sizes)[1]
    }
}

/// The spherical correlation `ρ(d/R)`: 1 at 0, falling nearly linearly,
/// 0 from `range` on.
pub fn spherical_correlation(distance: f64, range: f64) -> f64 {
    let s = distance / range;
    if s < 1.0 {
        1.0 - s * (1.5 - 0.5 * s * s)
    } else {
        0.0
    }
}

/// The simple-kriging estimate of a zero-mean field from noisy samples,
/// under the spherical covariance (see the [module docs](self)).
#[derive(Clone, Debug)]
pub struct SimpleKriging {
    points: Vec<[f64; 2]>,
    /// `σ² α_k`: each sample's weight on the correlation around it
    weights: Vec<f64>,
    range: f64,
    signal_variance: f64,
}

impl SimpleKriging {
    /// Fit the field to `values` at `points` (m, on one plane), with the
    /// correlation range `range` (m) and the samples' noise `noise` (its
    /// standard deviation, in the values' unit).
    ///
    /// # Panics
    /// If the lengths differ, `range` or `noise` is not positive, or a
    /// value is not finite.
    pub fn new(points: &[[f64; 2]], values: &[f64], range: f64, noise: f64) -> Self {
        assert_eq!(points.len(), values.len(), "one value per point");
        assert!(
            range.is_finite() && range > 0.0,
            "the range is positive, not {range}"
        );
        assert!(
            noise.is_finite() && noise > 0.0,
            "the noise is positive, not {noise}"
        );
        assert!(values.iter().all(|v| v.is_finite()), "values are finite");
        let n = points.len();
        let noise_variance = noise * noise;
        let mean_square = values.iter().map(|v| v * v).sum::<f64>() / n.max(1) as f64;
        let signal_variance = (mean_square - noise_variance).max(0.0);
        let weights = if signal_variance > 0.0 {
            // (P + τ²/σ² I) w = e, with w = σ² α
            Correlations::new(points, range).solve(1.0 + noise_variance / signal_variance, values)
        } else {
            vec![0.0; n]
        };
        Self {
            points: points.to_vec(),
            weights,
            range,
            signal_variance,
        }
    }

    /// The estimate at `point`.
    pub fn estimate(&self, point: [f64; 2]) -> f64 {
        self.terms()
            .map(|(p, w)| {
                w * spherical_correlation((point[0] - p[0]).hypot(point[1] - p[1]), self.range)
            })
            .sum()
    }

    /// Each sample's point and weight: the estimate is the sum of
    /// `weight · ρ(|x − point|/R)` over them, so a caller can spread each
    /// over the points within the range of it alone.
    pub fn terms(&self) -> impl Iterator<Item = ([f64; 2], f64)> + '_ {
        self.points
            .iter()
            .copied()
            .zip(self.weights.iter().copied())
    }

    /// The correlation range (m).
    pub fn range(&self) -> f64 {
        self.range
    }

    /// `σ²`, the field's variance: the samples' mean square less the noise's
    /// variance, or 0.
    pub fn signal_variance(&self) -> f64 {
        self.signal_variance
    }
}

/// The correlations `ρ(|x_i − x_j|/R)` of samples closer than the range: the
/// strict lower triangle, row by row (the diagonal is the caller's).
struct Correlations {
    /// Row `i` is `rows[i]..rows[i + 1]` of the two below
    rows: Vec<usize>,
    columns: Vec<u32>,
    values: Vec<f64>,
}

impl Correlations {
    fn new(points: &[[f64; 2]], range: f64) -> Self {
        // In cells of the range's size, a sample's neighbours lie in its own
        // cell and the eight around it
        let cell = |p: &[f64; 2]| p.map(|x| (x / range).floor() as i64);
        let mut cells: HashMap<[i64; 2], Vec<u32>> = HashMap::new();
        let mut matrix = Self {
            rows: vec![0],
            columns: Vec::new(),
            values: Vec::new(),
        };
        for (i, p) in points.iter().enumerate() {
            let [cx, cy] = cell(p);
            for near in (-1..=1).flat_map(|a| (-1..=1).map(move |b| [cx + a, cy + b])) {
                // The cells hold the samples before this one
                for &j in cells.get(&near).into_iter().flatten() {
                    let q = points[j as usize];
                    let rho = spherical_correlation((p[0] - q[0]).hypot(p[1] - q[1]), range);
                    if rho > 0.0 {
                        matrix.columns.push(j);
                        matrix.values.push(rho);
                    }
                }
            }
            matrix.rows.push(matrix.columns.len());
            let index = u32::try_from(i).expect("fewer than 2³² samples");
            cells.entry([cx, cy]).or_default().push(index);
        }
        matrix
    }

    /// `y = A x`, `A` these correlations with `diagonal` on the diagonal.
    fn apply(&self, diagonal: f64, x: &[f64], y: &mut [f64]) {
        for (y, x) in y.iter_mut().zip(x) {
            *y = diagonal * x;
        }
        for i in 0..x.len() {
            let row = self.rows[i]..self.rows[i + 1];
            let mut sum = 0.0;
            for (&j, a) in self.columns[row.clone()].iter().zip(&self.values[row]) {
                sum += a * x[j as usize];
                y[j as usize] += a * x[i];
            }
            y[i] += sum;
        }
    }

    /// Solve `A x = b` by conjugate gradients (Hestenes and Stiefel 1952) to
    /// a residual of [`Self::TOLERANCE`] of `b`. `A` is positive definite for
    /// a `diagonal` over 1: the spherical covariance is one in the plane.
    fn solve(&self, diagonal: f64, b: &[f64]) -> Vec<f64> {
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        let mut x = vec![0.0; b.len()];
        let mut residual = b.to_vec();
        let mut direction = b.to_vec();
        let mut image = vec![0.0; b.len()];
        let mut square = dot(b, b);
        let enough = Self::TOLERANCE * Self::TOLERANCE * square;
        let mut steps = 0;
        while square > enough {
            assert!(
                steps < Self::MAX_STEPS,
                "the kriging system did not converge in {steps} steps (residual {:.1e} of the \
                 samples'): the noise is too small for samples this close",
                (square / dot(b, b)).sqrt()
            );
            self.apply(diagonal, &direction, &mut image);
            let step = square / dot(&direction, &image);
            for ((x, r), (d, q)) in x
                .iter_mut()
                .zip(&mut residual)
                .zip(direction.iter().zip(&image))
            {
                *x += step * d;
                *r -= step * q;
            }
            let next = dot(&residual, &residual);
            let turn = next / square;
            for (d, r) in direction.iter_mut().zip(&residual) {
                *d = r + turn * *d;
            }
            square = next;
            steps += 1;
        }
        x
    }

    const TOLERANCE: f64 = 1e-10;
    const MAX_STEPS: usize = 20_000;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::operators::GeometricFactors2D;

    /// A sloping bed on the mesh is met by its own depths, a station outside
    /// the mesh or on its land is left out, and a bed raised by 5 m is 5 m
    /// off everywhere.
    #[test]
    fn a_bed_on_a_mesh_is_measured_against_its_soundings() {
        let mesh = Mesh2D::uniform_rectangle(0.0, 2000.0, 0.0, 1000.0, 4, 2);
        let ops = DGOperators2D::new(2);
        let geom = GeometricFactors2D::compute(&mesh, &ops);
        let projection = LocalProjection::new(63.8, 8.6);
        let slope = |x: f64, y: f64| 0.03 * x + 0.01 * y - 50.0;
        let at = |x: f64, y: f64, depth: f64| {
            let (lat, lon) = projection.xy_to_geo(x, y);
            Sounding { lon, lat, depth }
        };
        let stations = [
            at(130.0, 77.0, -slope(130.0, 77.0)),
            at(901.0, 640.0, 3.0 - slope(901.0, 640.0)),
            at(1100.0, 10.0, -1.0 - slope(1100.0, 10.0)),
            at(1950.0, 900.0, 10.0),
            at(-300.0, 10.0, 60.0),
        ];
        let bed = Bathymetry2D::from_function(&mesh, &ops, &geom, slope);
        let r = BedAtSoundings::new(&mesh, &ops, &bed, &projection, &stations);
        assert_eq!((r.stations, r.off_mesh, r.on_land), (5, 1, 1));
        let expected = [0.0, 3.0, -1.0];
        assert_eq!(r.deeper_than_bed.len(), 3);
        for (d, e) in r.deeper_than_bed.iter().zip(expected) {
            assert!((d - e).abs() < 1e-3, "{d} for {e}");
        }
        assert!((r.median_misfit() - 1.0).abs() < 1e-3);
        let raised = Bathymetry2D::from_function(&mesh, &ops, &geom, |x, y| slope(x, y) + 5.0);
        let r = BedAtSoundings::new(&mesh, &ops, &raised, &projection, &stations[..1]);
        assert!((r.median_misfit() - 5.0).abs() < 1e-3);
        assert!(BedAtSoundings::default().median_misfit().is_nan());
    }

    #[test]
    fn a_file_reads_by_its_header() {
        let text = "# a survey\n\nsite,lat,depth_m,lon\n7,63.8,41.5,8.6\n8, 63.9 ,12,8.7\n";
        let s = parse_soundings_str(text).unwrap();
        assert_eq!(
            s,
            vec![
                Sounding {
                    lon: 8.6,
                    lat: 63.8,
                    depth: 41.5
                },
                Sounding {
                    lon: 8.7,
                    lat: 63.9,
                    depth: 12.0
                },
            ]
        );
        let err = |t: &str| parse_soundings_str(t).unwrap_err().to_string();
        assert!(err("lon,lat\n8,63\n").contains("no `depth_m` column"));
        assert!(err("lon,lat,depth_m\n8,63\n").contains("line 2: 2 fields"));
        assert!(err("lon,lat,depth_m\n8,63,deep\n").contains("`depth_m` is not a number"));
        assert!(err("# only\n").contains("no header"));
    }

    #[test]
    fn the_spherical_correlation_falls_to_zero_at_the_range() {
        assert_eq!(spherical_correlation(0.0, 800.0), 1.0);
        assert!((spherical_correlation(400.0, 800.0) - 0.3125).abs() < 1e-15);
        assert_eq!(spherical_correlation(800.0, 800.0), 0.0);
        assert_eq!(spherical_correlation(5000.0, 800.0), 0.0);
    }

    /// With little noise the estimate goes through each sample, and it is 0
    /// beyond the range of every sample.
    #[test]
    fn kriging_honours_the_samples_and_vanishes_beyond_the_range() {
        let points = [[0.0, 0.0], [300.0, 0.0], [0.0, 250.0], [5000.0, 0.0]];
        let values = [-20.0, -12.0, -25.0, 8.0];
        let k = SimpleKriging::new(&points, &values, 800.0, 1e-4);
        for (p, v) in points.iter().zip(values) {
            assert!((k.estimate(*p) - v).abs() < 1e-3, "{}", k.estimate(*p));
        }
        assert_eq!(k.estimate([2500.0, 0.0]), 0.0);
        assert_eq!(k.estimate([0.0, -1100.0]), 0.0);
        // Between the first two, the estimate lies between their values
        let mid = k.estimate([150.0, 0.0]);
        assert!(mid < -12.0 && mid > -25.0, "{mid}");
    }

    /// Two samples at one point that disagree: the estimate there is their
    /// mean, shrunk towards 0 by the noise.
    #[test]
    fn coincident_samples_average_under_noise() {
        let points = [[0.0, 0.0], [0.0, 0.0]];
        let k = SimpleKriging::new(&points, &[10.0, 20.0], 500.0, 2.0);
        // σ² = 250 − 4; the estimate is 2σ²/(2σ² + τ²) · 15
        let s2 = 246.0;
        let expected = 2.0 * s2 / (2.0 * s2 + 4.0) * 15.0;
        assert!((k.estimate([0.0, 0.0]) - expected).abs() < 1e-12);
        assert!((k.signal_variance() - s2).abs() < 1e-12);
    }

    /// A dense survey of one offset gives the offset inside it, between
    /// the stations as at them, and a station off the others' pattern pulls
    /// the field towards it only near itself.
    #[test]
    fn a_dense_survey_of_one_offset_reproduces_it_inside() {
        let mut points = Vec::new();
        for i in 0..7 {
            for j in 0..7 {
                points.push([100.0 * i as f64, 100.0 * j as f64]);
            }
        }
        let mut values = vec![25.0; points.len()];
        let k = SimpleKriging::new(&points, &values, 800.0, 3.0);
        for p in [[300.0, 300.0], [350.0, 350.0], [150.0, 420.0]] {
            let e = k.estimate(p);
            assert!((e - 25.0).abs() < 0.01 * 25.0, "{e} at {p:?}");
        }
        assert_eq!(k.estimate([300.0, 1400.0]), 0.0);
        // One station 10 m off at the centre (index 3·7 + 3)
        values[24] = 35.0;
        let k = SimpleKriging::new(&points, &values, 800.0, 3.0);
        let (at, beside) = (k.estimate([300.0, 300.0]), k.estimate([500.0, 300.0]));
        assert!(at > 30.0 && at < 35.0, "{at}");
        assert!((beside - 25.0).abs() < 0.5, "{beside}");
    }

    /// Residuals smaller than the noise are noise: no correction.
    #[test]
    fn residuals_within_the_noise_correct_nothing() {
        let k = SimpleKriging::new(&[[0.0, 0.0], [50.0, 0.0]], &[1.0, -2.0], 400.0, 3.0);
        assert_eq!(k.signal_variance(), 0.0);
        assert_eq!(k.estimate([0.0, 0.0]), 0.0);
    }

    /// The weights solve the kriging system on a net of contours, every point
    /// of it linked to the others through its neighbours: 3,000 points 25 m
    /// apart on three wavy lines, each residual checked against the sum over
    /// all of them.
    #[test]
    fn a_net_of_contours_is_solved() {
        let (range, noise) = (250.0, 3.0);
        let points: Vec<[f64; 2]> = (0..3000)
            .map(|k| {
                let (line, along) = (k % 3, 25.0 * (k / 3) as f64);
                [
                    along,
                    120.0 * line as f64 + 200.0 * (along / 900.0 + line as f64).sin(),
                ]
            })
            .collect();
        let values: Vec<f64> = points
            .iter()
            .map(|p| 9.0 + 12.0 * (p[0] / 1300.0).sin() + 0.02 * p[1])
            .collect();
        let k = SimpleKriging::new(&points, &values, range, noise);
        let ratio = noise * noise / k.signal_variance();
        let worst = k
            .terms()
            .zip(&values)
            .map(|((p, weight), v)| (k.estimate(p) + ratio * weight - v).abs())
            .fold(0.0, f64::max);
        assert!(worst < 1e-7, "{worst:e}");
        // ... and on the lines the estimate is the samples', to the noise
        let at = k.estimate(points[1501]);
        assert!((at - values[1501]).abs() < 1.0, "{at} {}", values[1501]);
    }

    /// The product with the stored triangle is the full matrix's.
    #[test]
    fn the_correlations_are_symmetric_and_reach_the_next_cell() {
        // Two pairs across a cell's edge and corner, and one point alone
        let points = [
            [99.0, 0.0],
            [101.0, 0.0],
            [-1.0, -1.0],
            [1.0, 1.0],
            [900.0, 0.0],
        ];
        let a = Correlations::new(&points, 100.0);
        for i in 0..5 {
            let mut unit = [0.0; 5];
            unit[i] = 1.0;
            let mut column = [0.0; 5];
            a.apply(1.5, &unit, &mut column);
            for (j, got) in column.iter().enumerate() {
                let (p, q) = (points[i], points[j]);
                let d = (p[0] - q[0]).hypot(p[1] - q[1]);
                let want = if i == j {
                    1.5
                } else {
                    spherical_correlation(d, 100.0)
                };
                assert_eq!(*got, want, "{i} {j}");
            }
        }
    }
}
