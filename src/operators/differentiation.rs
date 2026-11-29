//! Differentiation matrix for nodal DG.
//!
//! The differentiation matrix D maps nodal values to derivative values,
//! `(du/dr)_i = Σ_j D[i,j] u_j`: `D[i,j] = ℓ_j'(r_i)`, the derivative of
//! the j-th Lagrange basis polynomial of the nodes at node i. Hesthaven &
//! Warburton (2008, §3.2) build it as `V_r V⁻¹` from the Vandermonde
//! matrices; here it is the barycentric form (Kopriva 2009, Alg. 37;
//! Baltensperger & Trummer 2003):
//!
//! ```text
//!     λ_j = 1 / Π_{k≠j} (r_j − r_k)
//!     D[i,j] = (λ_j / λ_i) / (r_i − r_j)      (i ≠ j)
//!     D[i,i] = −Σ_{j≠i} D[i,j]                (the negative sum)
//! ```
//!
//! The same operator, with no inverse matrix in its round-off: on P1 and
//! P2's GLL nodes (−1, 0, 1) every entry is exact in binary
//! (`[[−3/2, 2, −1/2], [−1/2, 0, 1/2], [1/2, −2, 3/2]]`), so a constant has
//! a derivative of exactly zero and summation by parts (`M D + Dᵀ M = B`)
//! holds to the weights' rounding. The 2D operators are its tensor
//! products ([`crate::operators::DGOperators2D`]).
//!
//! For strong form DG with collocation, we also need:
//! D_strong = M^{-1} * Dr^T * M = diag(1/w) * Dr^T * diag(w)

use faer::Mat;

/// The differentiation matrix of the Lagrange basis on `nodes` (distinct),
/// `D[i,j] = ℓ_j'(r_i)`, in barycentric form (see the module docs).
///
/// This matrix gives derivatives at nodes: (du/dr)_i = Σ_j D[i,j] * u_j
pub fn differentiation_matrix(nodes: &[f64]) -> Mat<f64> {
    let n = nodes.len();
    let lambda: Vec<f64> = (0..n)
        .map(|j| {
            1.0 / (0..n)
                .filter(|&k| k != j)
                .map(|k| nodes[j] - nodes[k])
                .product::<f64>()
        })
        .collect();
    let mut d = Mat::zeros(n, n);
    for i in 0..n {
        let mut diagonal = 0.0;
        for j in (0..n).filter(|&j| j != i) {
            let entry = (lambda[j] / lambda[i]) / (nodes[i] - nodes[j]);
            d[(i, j)] = entry;
            diagonal -= entry;
        }
        d[(i, i)] = diagonal;
    }
    d
}

/// Compute the strong form derivative operator D = M^{-1} * Dr^T * M.
///
/// For diagonal mass matrix M = diag(w), this is:
/// D[i,j] = (w_j / w_i) * Dr[j,i]
///
/// This is the correct operator for strong form DG with GLL collocation.
pub fn strong_differentiation_matrix(dr: &Mat<f64>, weights: &[f64]) -> Mat<f64> {
    let n = dr.nrows();
    let mut d = Mat::zeros(n, n);

    for i in 0..n {
        for j in 0..n {
            // D[i,j] = (w_j / w_i) * Dr^T[i,j] = (w_j / w_i) * Dr[j,i]
            d[(i, j)] = (weights[j] / weights[i]) * dr[(j, i)];
        }
    }

    d
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::polynomial::{gauss_lobatto_nodes, gauss_lobatto_weights};

    #[test]
    fn test_differentiation_constant() {
        // Derivative of constant should be zero
        for order in 1..=5 {
            let nodes = gauss_lobatto_nodes(order);
            let dr = differentiation_matrix(&nodes);

            let n = order + 1;
            let constant: Vec<f64> = vec![1.0; n];

            // Compute Dr * constant
            let mut deriv = vec![0.0; n];
            for i in 0..n {
                for j in 0..n {
                    deriv[i] += dr[(i, j)] * constant[j];
                }
            }

            for (i, &d) in deriv.iter().enumerate() {
                assert!(
                    d.abs() < 1e-12,
                    "Derivative of constant should be 0, got {} at node {}",
                    d,
                    i
                );
            }
        }
    }

    #[test]
    fn test_differentiation_linear() {
        // Derivative of x should be 1
        for order in 1..=5 {
            let nodes = gauss_lobatto_nodes(order);
            let dr = differentiation_matrix(&nodes);

            let n = order + 1;
            let linear: Vec<f64> = nodes.clone();

            // Compute Dr * x
            let mut deriv = vec![0.0; n];
            for i in 0..n {
                for j in 0..n {
                    deriv[i] += dr[(i, j)] * linear[j];
                }
            }

            for (i, &d) in deriv.iter().enumerate() {
                assert!(
                    (d - 1.0).abs() < 1e-12,
                    "Derivative of x should be 1, got {} at node {}",
                    d,
                    i
                );
            }
        }
    }

    #[test]
    fn test_differentiation_quadratic() {
        // Derivative of x^2 should be 2x
        for order in 2..=5 {
            let nodes = gauss_lobatto_nodes(order);
            let dr = differentiation_matrix(&nodes);

            let n = order + 1;
            let quadratic: Vec<f64> = nodes.iter().map(|&x| x * x).collect();
            let expected: Vec<f64> = nodes.iter().map(|&x| 2.0 * x).collect();

            // Compute Dr * x^2
            let mut deriv = vec![0.0; n];
            for i in 0..n {
                for j in 0..n {
                    deriv[i] += dr[(i, j)] * quadratic[j];
                }
            }

            for (i, (&d, &e)) in deriv.iter().zip(expected.iter()).enumerate() {
                assert!(
                    (d - e).abs() < 1e-12,
                    "Derivative of x^2 should be 2x: got {} vs {} at node {}",
                    d,
                    e,
                    i
                );
            }
        }
    }

    #[test]
    fn test_differentiation_polynomial_exactness() {
        // Dr should exactly differentiate polynomials up to degree N
        let order = 4;
        let nodes = gauss_lobatto_nodes(order);
        let dr = differentiation_matrix(&nodes);

        let n = order + 1;

        for k in 0..=order {
            // u(x) = x^k
            let u: Vec<f64> = nodes.iter().map(|&x| x.powi(k as i32)).collect();

            // du/dx = k * x^{k-1}
            let du_exact: Vec<f64> = if k == 0 {
                vec![0.0; n]
            } else {
                nodes
                    .iter()
                    .map(|&x| k as f64 * x.powi((k - 1) as i32))
                    .collect()
            };

            // Compute Dr * u
            let mut du = vec![0.0; n];
            for i in 0..n {
                for j in 0..n {
                    du[i] += dr[(i, j)] * u[j];
                }
            }

            for (i, (&d, &e)) in du.iter().zip(du_exact.iter()).enumerate() {
                assert!(
                    (d - e).abs() < 1e-11,
                    "Degree {}: derivative at node {} should be {}, got {}",
                    k,
                    i,
                    e,
                    d
                );
            }
        }
    }

    /// P1's and P2's GLL matrices to the bit, and every row of P2 summing to
    /// exactly zero.
    #[test]
    fn low_orders_are_exact() {
        let d = differentiation_matrix(&gauss_lobatto_nodes(1));
        assert_eq!(
            [d[(0, 0)], d[(0, 1)], d[(1, 0)], d[(1, 1)]],
            [-0.5, 0.5, -0.5, 0.5]
        );
        let d = differentiation_matrix(&gauss_lobatto_nodes(2));
        let exact: [[f64; 3]; 3] = [[-1.5, 2.0, -0.5], [-0.5, 0.0, 0.5], [0.5, -2.0, 1.5]];
        for (i, row) in exact.iter().enumerate() {
            for (j, &e) in row.iter().enumerate() {
                assert_eq!(d[(i, j)].to_bits(), e.to_bits(), "D[{i},{j}]");
            }
            assert_eq!(row.iter().sum::<f64>(), 0.0);
        }
    }

    /// The GLL matrices: interior diagonal entries zero and the corners
    /// `∓N(N+1)/4` (to round-off), antisymmetric under the nodes'
    /// reflection, and summation by parts `w_i D_ij + w_j D_ji = B_ij`.
    #[test]
    fn gll_structure_and_summation_by_parts() {
        for order in 1..=8 {
            let nodes = gauss_lobatto_nodes(order);
            let w = gauss_lobatto_weights(order, &nodes);
            let d = differentiation_matrix(&nodes);
            let n = order + 1;
            let corner = (order * (order + 1)) as f64 / 4.0;
            assert!((d[(0, 0)] + corner).abs() < 1e-12 * corner, "order {order}");
            assert!((d[(order, order)] - corner).abs() < 1e-12 * corner);
            for i in 0..n {
                if i > 0 && i < order {
                    assert!(d[(i, i)].abs() < 1e-13, "order {order}: D[{i},{i}]");
                }
                for j in 0..n {
                    let mirrored = d[(order - i, order - j)];
                    assert!((d[(i, j)] + mirrored).abs() < 1e-13, "order {order}");
                    let b = match (i, j) {
                        (0, 0) => -1.0,
                        (i, j) if i == order && j == order => 1.0,
                        _ => 0.0,
                    };
                    let sbp = w[i] * d[(i, j)] + w[j] * d[(j, i)];
                    assert!((sbp - b).abs() < 1e-13, "order {order}: SBP at ({i}, {j})");
                }
            }
        }
    }
}
