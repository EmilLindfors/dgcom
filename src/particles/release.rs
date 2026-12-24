//! Points spread evenly over a footprint, to release particles from.
//!
//! The points are a Kronecker (Weyl) sequence in the footprint's bounding box,
//!
//! ```text
//! x_i = {x_0 + i α},     α = (1/g, 1/g²),   g³ = g + 1  (g = 1.3247…),
//! ```
//!
//! `{·}` the fractional part, with those outside the footprint left out. It is
//! equidistributed (Weyl 1916: 1, α₁ and α₂ are linearly independent over the
//! rationals), and this `α` keeps every beginning of the sequence evenly
//! spread, so any number of points covers any footprint without clumps.
//!
//! The seed draws `x_0` uniformly over the footprint itself. The step from
//! one point in the footprint to the next is then the first return of a
//! rotation, which keeps the uniform distribution (Kac 1947), so every point
//! by itself is uniformly distributed over the footprint. (From an `x_0` in
//! the whole box, as a Cranley–Patterson shift, the first point kept would
//! not be: it lies where the sequence enters the footprint.) Releases with
//! different seeds are independent draws of where the particles start, so the
//! spread across seeds has the release's share in it and not only the random
//! walk's.

use super::tracker::uniform;
use crate::mesh::Footprint;

/// The real root of `g³ = g + 1`.
const PLASTIC: f64 = 1.324_717_957_244_746;

/// `n` points spread evenly over the part of `footprint` where `accept` holds
/// (in the mesh, in the water), the same ones for the same `seed`. `None` if
/// that is less than about 1/1000 of the footprint's bounding box.
pub fn release_points(
    footprint: &Footprint,
    n: usize,
    seed: u64,
    accept: impl Fn([f64; 2]) -> bool,
) -> Option<Vec<[f64; 2]>> {
    let (lo, hi) = footprint.bounding_box();
    let mut state = seed;
    let alpha = [1.0 / PLASTIC, 1.0 / (PLASTIC * PLASTIC)];
    let tries = 1000 * (n + 10);
    let in_box = |x: [f64; 2]| [0, 1].map(|d| lo[d] + (hi[d] - lo[d]) * x[d]);
    let keep = |p: [f64; 2]| footprint.contains(p) && accept(p);
    let first = (0..tries)
        .map(|_| [uniform(&mut state), uniform(&mut state)])
        .find(|&x| keep(in_box(x)))?;
    let points: Vec<[f64; 2]> = (0..tries)
        .map(|i| in_box([0, 1].map(|d| (first[d] + i as f64 * alpha[d]).fract())))
        .filter(|&p| keep(p))
        .take(n)
        .collect();
    (points.len() == n).then_some(points)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Over an L-shaped polygon (three unit squares) each square gets a third
    /// of the points, far closer than independent draws would; another seed
    /// gives other points, the same seed the same.
    #[test]
    fn points_cover_a_footprint_evenly() {
        let l = Footprint::Polygon(vec![
            [0.0, 0.0],
            [2.0, 0.0],
            [2.0, 1.0],
            [1.0, 1.0],
            [1.0, 2.0],
            [0.0, 2.0],
        ]);
        let n = 600;
        let points = release_points(&l, n, 3, |_| true).unwrap();
        assert_eq!(points.len(), n);
        assert!(points.iter().all(|&p| l.contains(p)));
        let in_square = |x0: f64, y0: f64| {
            points
                .iter()
                .filter(|p| (x0..x0 + 1.0).contains(&p[0]) && (y0..y0 + 1.0).contains(&p[1]))
                .count() as f64
        };
        // Independent draws: 200 ± √(600 · 1/3 · 2/3) = 11.5
        for (x0, y0) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)] {
            assert!(
                (in_square(x0, y0) - 200.0).abs() <= 5.0,
                "{}",
                in_square(x0, y0)
            );
        }
        assert_eq!(points, release_points(&l, n, 3, |_| true).unwrap());
        assert_ne!(points, release_points(&l, n, 4, |_| true).unwrap());
    }

    /// Over the seeds each point is uniform over the footprint: the mean and
    /// variance of the first, second and fifth points over 4000 seeds are a
    /// disc's (0 and a²/4 per axis).
    #[test]
    fn every_point_is_uniform_over_the_seeds() {
        let a = 2.0;
        let disc = Footprint::Circle {
            center: [5.0, -1.0],
            radius: a,
        };
        let seeds = 4000;
        let points: Vec<Vec<[f64; 2]>> = (0..seeds)
            .map(|seed| release_points(&disc, 5, seed, |_| true).unwrap())
            .collect();
        // Standard errors: a/2/√n, and √(⟨x⁴⟩ − ⟨x²⟩²)/√n = a²/4/√n with
        // ⟨x⁴⟩ = a⁴/8
        let root = (seeds as f64).sqrt();
        for k in [0, 1, 4] {
            for (d, center) in [5.0, -1.0].into_iter().enumerate() {
                let x = points.iter().map(|p| p[k][d] - center);
                let mean = x.clone().sum::<f64>() / seeds as f64;
                let variance = x.map(|x| x * x).sum::<f64>() / seeds as f64;
                assert!(mean.abs() < 4.0 * 0.5 * a / root, "point {k}: {mean}");
                assert!(
                    (variance - 0.25 * a * a).abs() < 4.0 * 0.25 * a * a / root,
                    "point {k}: {variance}"
                );
            }
        }
    }

    /// Only where the caller accepts, and nothing if that is nowhere.
    #[test]
    fn points_stay_in_the_water() {
        let square = Footprint::Polygon(vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
        let shore = |p: [f64; 2]| p[0] > 0.9;
        let points = release_points(&square, 50, 0, shore).unwrap();
        assert!(points.iter().all(|&p| shore(p)));
        assert!(release_points(&square, 50, 0, |_| false).is_none());
    }
}
