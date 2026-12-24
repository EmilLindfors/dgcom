//! Horizontal areas on the mesh plane: a net cage's footprint
//! ([`crate::source::NetCage`]), the zone of a site that particles are
//! released in and reach ([`crate::particles::ContactZone`]).

/// A horizontal area on the mesh plane (m).
#[derive(Clone, Debug, PartialEq)]
pub enum Footprint {
    /// Disc (the common plastic ring cage)
    Circle {
        /// Centre (m)
        center: [f64; 2],
        /// Radius (m)
        radius: f64,
    },
    /// Simple polygon (a square steel cage, a site's area), vertices in either
    /// order
    Polygon(Vec<[f64; 2]>),
    /// Band of width `width` astride a circle of radius `radius` (the net of
    /// a circular cage, at pen scale): `|r − radius| ≤ width/2`
    Ring {
        /// Centre (m)
        center: [f64; 2],
        /// Radius of the net (m)
        radius: f64,
        /// Width of the band (m), less than the diameter
        width: f64,
    },
}

impl Footprint {
    /// Whether the point `p` lies inside the footprint.
    pub fn contains(&self, [x, y]: [f64; 2]) -> bool {
        match self {
            Self::Circle { center, radius } => {
                let (dx, dy) = (x - center[0], y - center[1]);
                dx * dx + dy * dy <= radius * radius
            }
            Self::Polygon(vertices) => {
                // Even-odd rule
                let mut inside = false;
                let mut j = vertices.len() - 1;
                for (i, &[xi, yi]) in vertices.iter().enumerate() {
                    let [xj, yj] = vertices[j];
                    if (yi > y) != (yj > y) && x < xi + (y - yi) * (xj - xi) / (yj - yi) {
                        inside = !inside;
                    }
                    j = i;
                }
                inside
            }
            Self::Ring {
                center,
                radius,
                width,
            } => ((x - center[0]).hypot(y - center[1]) - radius).abs() <= 0.5 * width,
        }
    }

    /// The net's unit normal at `p`: a ring's radial direction (zero at its
    /// centre); zero for a footprint, which has no net at `p`.
    pub fn normal_at(&self, p: [f64; 2]) -> [f64; 2] {
        match *self {
            Self::Ring { center, .. } => {
                let (dx, dy) = (p[0] - center[0], p[1] - center[1]);
                let r = dx.hypot(dy);
                if r > 0.0 { [dx / r, dy / r] } else { [0.0; 2] }
            }
            Self::Circle { .. } | Self::Polygon(_) => [0.0; 2],
        }
    }

    /// The circle of a circular cage, `(centre, radius)`: a circle's, or the
    /// net's of a ring; `None` for a polygon.
    pub fn circle(&self) -> Option<([f64; 2], f64)> {
        match *self {
            Self::Circle { center, radius } | Self::Ring { center, radius, .. } => {
                Some((center, radius))
            }
            Self::Polygon(_) => None,
        }
    }

    /// Signed distance from `p` to the footprint boundary, negative inside.
    pub fn signed_distance(&self, p: [f64; 2]) -> f64 {
        match self {
            Self::Circle { center, radius } => (p[0] - center[0]).hypot(p[1] - center[1]) - radius,
            Self::Polygon(vertices) => {
                let n = vertices.len();
                let distance = (0..n)
                    .map(|i| segment_distance(p, vertices[i], vertices[(i + 1) % n]))
                    .fold(f64::INFINITY, f64::min);
                if self.contains(p) {
                    -distance
                } else {
                    distance
                }
            }
            Self::Ring {
                center,
                radius,
                width,
            } => ((p[0] - center[0]).hypot(p[1] - center[1]) - radius).abs() - 0.5 * width,
        }
    }

    /// Axis-aligned bounding box `(min, max)`.
    pub fn bounding_box(&self) -> ([f64; 2], [f64; 2]) {
        match self {
            Self::Circle { center, radius } => (
                [center[0] - radius, center[1] - radius],
                [center[0] + radius, center[1] + radius],
            ),
            Self::Ring {
                center,
                radius,
                width,
            } => {
                let r = radius + 0.5 * width;
                (
                    [center[0] - r, center[1] - r],
                    [center[0] + r, center[1] + r],
                )
            }
            Self::Polygon(vertices) => vertices.iter().fold(
                ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]),
                |(lo, hi), &[x, y]| ([lo[0].min(x), lo[1].min(y)], [hi[0].max(x), hi[1].max(y)]),
            ),
        }
    }

    /// Area (m²).
    pub fn area(&self) -> f64 {
        match self {
            Self::Circle { radius, .. } => std::f64::consts::PI * radius * radius,
            Self::Polygon(vertices) => {
                let n = vertices.len();
                let twice: f64 = (0..n)
                    .map(|i| {
                        let ([x0, y0], [x1, y1]) = (vertices[i], vertices[(i + 1) % n]);
                        x0 * y1 - x1 * y0
                    })
                    .sum();
                0.5 * twice.abs()
            }
            Self::Ring { radius, width, .. } => 2.0 * std::f64::consts::PI * radius * width,
        }
    }
}

/// Distance from `p` to the segment `[a, b]`.
fn segment_distance(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let len2 = dx * dx + dy * dy;
    let t = if len2 > 0.0 {
        (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (p[0] - a[0] - t * dx).hypot(p[1] - a[1] - t * dy)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn footprint_geometry() {
        let circle = Footprint::Circle {
            center: [10.0, 5.0],
            radius: 2.0,
        };
        assert!(circle.contains([11.0, 6.0]));
        assert!(!circle.contains([12.0, 7.0]));
        assert_eq!(circle.bounding_box(), ([8.0, 3.0], [12.0, 7.0]));

        // Clockwise square
        let square = Footprint::Polygon(vec![[0.0, 0.0], [0.0, 3.0], [3.0, 3.0], [3.0, 0.0]]);
        assert!(square.contains([1.0, 2.0]));
        assert!(!square.contains([4.0, 1.0]));
        assert!((square.area() - 9.0).abs() < 1e-14);
        assert_eq!(square.bounding_box(), ([0.0, 0.0], [3.0, 3.0]));

        // Signed distance: negative inside, to the nearest edge or vertex
        assert!((circle.signed_distance([10.0, 5.0]) + 2.0).abs() < 1e-15);
        assert!((circle.signed_distance([13.0, 5.0]) - 1.0).abs() < 1e-15);
        assert!((square.signed_distance([1.0, 2.0]) + 1.0).abs() < 1e-15);
        assert!((square.signed_distance([5.0, 1.0]) - 2.0).abs() < 1e-15);
        assert!((square.signed_distance([6.0, 7.0]) - 5.0).abs() < 1e-15);
    }
}
