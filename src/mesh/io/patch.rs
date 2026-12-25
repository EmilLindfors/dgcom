//! A patch of a mesh with its bed, as text: the fixtures of the 3D gates.
//!
//! A cut-out of a real mesh on its real bed is what a defect of the 3D
//! scheme is reproduced on (`tests/data/*.txt`: the elements around one
//! where a run grew at rest). The same text is read by the crate's tests
//! and by the device's long gates (`dgcom-gpu heights`), and written by
//! whatever cuts the patch (`diagnose_3d <case> export=…` on a `[mesh.patch]`).
//!
//! The format, line by line (`#` starts a comment line):
//!
//! ```text
//! # a description
//! vertices N
//! x y                  N lines, metres
//! quads K
//! v0 v1 v2 v3          K lines, vertex indices, counter-clockwise
//! bed M                M nodes per element
//! b ∂b/∂x ∂b/∂y        K·M lines: the bed elevation (m, negative under
//!                      water) and its gradient at each element node
//! ```
//!
//! Every boundary face of the patch is a wall. The numbers are written in
//! Rust's shortest form that reads back to the same bits, so a patch read
//! from its text is the patch that was written.

use std::fmt::{self, Write as _};
use std::str::FromStr;

use super::super::{Bathymetry2D, BoundaryTag, Mesh2D, QuadMeshError};

/// Why [`parse_patch_fixture`] rejected a text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PatchFixtureError {
    /// A line is not what the format has there (or the text ends before it).
    Format {
        /// The line, counted from 1 with the comment lines
        line: usize,
        /// What the format has there
        expected: &'static str,
    },
    /// The vertices and quadrilaterals are not a mesh.
    Mesh(QuadMeshError),
}

impl fmt::Display for PatchFixtureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Format { line, expected } => {
                write!(f, "patch fixture, line {line}: expected {expected}")
            }
            Self::Mesh(error) => write!(f, "patch fixture: {error}"),
        }
    }
}

impl std::error::Error for PatchFixtureError {}

/// The lines of a fixture's text without its comments.
struct Lines<'a> {
    lines: std::iter::Enumerate<std::str::Lines<'a>>,
    /// The number of the last line read (from 1)
    at: usize,
}

impl<'a> Lines<'a> {
    fn next(&mut self, expected: &'static str) -> Result<&'a str, PatchFixtureError> {
        loop {
            match self.lines.next() {
                Some((n, line)) => {
                    self.at = n + 1;
                    if !line.starts_with('#') {
                        return Ok(line);
                    }
                }
                None => {
                    return Err(PatchFixtureError::Format {
                        line: self.at + 1,
                        expected,
                    });
                }
            }
        }
    }

    /// The count of a section's header line, `<section> <count>`.
    fn count(&mut self, section: &'static str) -> Result<usize, PatchFixtureError> {
        let line = self.next(section)?;
        line.split_once(' ')
            .filter(|(name, _)| *name == section)
            .and_then(|(_, count)| count.trim().parse().ok())
            .ok_or(PatchFixtureError::Format {
                line: self.at,
                expected: section,
            })
    }

    /// The `N` numbers of a line.
    fn numbers<T: FromStr + Copy + Default, const N: usize>(
        &mut self,
        expected: &'static str,
    ) -> Result<[T; N], PatchFixtureError> {
        let line = self.next(expected)?;
        let error = PatchFixtureError::Format {
            line: self.at,
            expected,
        };
        let mut words = line.split_whitespace();
        let mut numbers = [T::default(); N];
        for number in &mut numbers {
            *number = words.next().and_then(|w| w.parse().ok()).ok_or(error)?;
        }
        match words.next() {
            None => Ok(numbers),
            Some(_) => Err(error),
        }
    }
}

/// The mesh (walls around) and the bed, with its gradient per element
/// node, of a patch fixture's text (the format: this module's).
pub fn parse_patch_fixture(text: &str) -> Result<(Mesh2D, Bathymetry2D), PatchFixtureError> {
    let mut lines = Lines {
        lines: text.lines().enumerate(),
        at: 0,
    };
    let n_vertices = lines.count("vertices")?;
    let vertices = (0..n_vertices)
        .map(|_| lines.numbers::<f64, 2>("a vertex: x y"))
        .collect::<Result<Vec<_>, _>>()?;
    let n_quads = lines.count("quads")?;
    let quads = (0..n_quads)
        .map(|_| lines.numbers::<usize, 4>("a quadrilateral: four vertex indices"))
        .collect::<Result<Vec<_>, _>>()?;
    let n_nodes = lines.count("bed")?;
    let mesh = Mesh2D::from_quads(vertices, quads, &[], |_| BoundaryTag::Wall)
        .map_err(PatchFixtureError::Mesh)?;
    let mut bathymetry = Bathymetry2D::constant(n_quads, n_nodes, 0.0);
    for idx in 0..n_quads * n_nodes {
        let [bed, dx, dy] = lines.numbers::<f64, 3>("a node's bed: b ∂b/∂x ∂b/∂y")?;
        bathymetry.data[idx] = bed;
        bathymetry.gradient_x[idx] = dx;
        bathymetry.gradient_y[idx] = dy;
    }
    Ok((mesh, bathymetry))
}

/// The text of a patch fixture: `mesh` (its vertices relative to the
/// first; its boundary tags are not kept, a patch has walls around) and
/// `bathymetry` with its gradient, under a comment line with `description`.
/// [`parse_patch_fixture`] reads it back to the same bits.
pub fn patch_fixture_text(description: &str, mesh: &Mesh2D, bathymetry: &Bathymetry2D) -> String {
    let [x0, y0] = mesh.vertices.first().copied().unwrap_or([0.0, 0.0]);
    let mut text = format!("# dgcom patch fixture: {description}\n");
    // (writing to a `String` does not fail)
    let _ = writeln!(text, "vertices {}", mesh.vertices.len());
    for &[x, y] in &mesh.vertices {
        let _ = writeln!(text, "{} {}", x - x0, y - y0);
    }
    let _ = writeln!(text, "quads {}", mesh.elements.len());
    for quad in &mesh.elements {
        let _ = writeln!(text, "{} {} {} {}", quad[0], quad[1], quad[2], quad[3]);
    }
    let _ = writeln!(text, "bed {}", bathymetry.n_nodes);
    for idx in 0..bathymetry.data.len() {
        let _ = writeln!(
            text,
            "{} {} {}",
            bathymetry.data[idx], bathymetry.gradient_x[idx], bathymetry.gradient_y[idx]
        );
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::operators::{DGOperators2D, GeometricFactors2D};

    /// A patch written as text reads back to the same bits: the vertices
    /// (relative to the first), the quadrilaterals, the bed and its
    /// gradient, with walls around.
    #[test]
    fn a_patch_reads_back_to_the_bits_it_was_written_from() {
        let mesh = Mesh2D::uniform_rectangle(123.456, 1023.4, -77.7, 400.1, 3, 2);
        let ops = DGOperators2D::new(2);
        let geom = GeometricFactors2D::compute(&mesh, &ops);
        let bathymetry = Bathymetry2D::from_function(&mesh, &ops, &geom, |x, y| {
            -40.0 + 30.0 * (x / 317.0).sin() * (y / 211.0).cos()
        });
        let text = patch_fixture_text("three by two", &mesh, &bathymetry);
        assert!(text.starts_with("# dgcom patch fixture: three by two\n"));
        let (read, bed) = parse_patch_fixture(&text).expect("its own text");
        let [x0, y0] = mesh.vertices[0];
        let relative: Vec<[f64; 2]> = mesh
            .vertices
            .iter()
            .map(|v| [v[0] - x0, v[1] - y0])
            .collect();
        assert_eq!(read.vertices, relative);
        assert_eq!(read.elements, mesh.elements);
        assert_eq!((bed.n_elements, bed.n_nodes), (6, 9));
        let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&bed.data), bits(&bathymetry.data));
        assert_eq!(bits(&bed.gradient_x), bits(&bathymetry.gradient_x));
        assert_eq!(bits(&bed.gradient_y), bits(&bathymetry.gradient_y));
        assert!(
            read.edges
                .iter()
                .all(|e| e.right.is_some() || e.boundary_tag == Some(BoundaryTag::Wall)),
            "a patch has walls around"
        );
    }

    /// The fixtures of the 3D gates are in the format (`tests/data/`).
    #[test]
    fn the_gates_fixtures_are_patches() {
        for (text, elements) in [
            (
                include_str!("../../../tests/data/froya_shore_patch_2926.txt"),
                52,
            ),
            (
                include_str!("../../../tests/data/froya_shore_patch_9092.txt"),
                12,
            ),
            (
                include_str!("../../../tests/data/froya_terrace_patch.txt"),
                22,
            ),
        ] {
            let (mesh, bed) = parse_patch_fixture(text).expect("a fixture");
            assert_eq!(
                (mesh.n_elements, bed.n_elements, bed.n_nodes),
                (elements, elements, 9)
            );
        }
    }

    /// A text that is not the format is refused with the line it fails at.
    #[test]
    fn a_text_that_is_not_a_patch_is_refused_at_its_line() {
        let good = "# a square\nvertices 4\n0 0\n1 0\n1 1\n0 1\nquads 1\n0 1 2 3\nbed 1\n-5 0 0\n";
        assert!(parse_patch_fixture(good).is_ok());
        let refused = |text: &str| match parse_patch_fixture(text) {
            Err(PatchFixtureError::Format { line, .. }) => line,
            Err(other) => panic!("not refused for its format: {other}"),
            Ok(_) => panic!("read as a patch"),
        };
        // (a vertex with one number, a section under another name, a bed
        // line with a word too many, the bed cut short)
        assert_eq!(refused(&good.replace("1 0\n", "1\n")), 4);
        assert_eq!(refused(&good.replace("quads 1", "elements 1")), 7);
        assert_eq!(refused(&good.replace("-5 0 0", "-5 0 0 0")), 10);
        assert_eq!(refused(&good.replace("-5 0 0\n", "")), 10);
        // ... and vertices that are no mesh
        let twisted = good.replace("0 1 2 3", "0 1 2 7");
        assert!(matches!(
            parse_patch_fixture(&twisted),
            Err(PatchFixtureError::Mesh(_))
        ));
    }
}
