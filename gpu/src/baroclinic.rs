//! The 3D stages' momentum terms on the GPU (P2.7 Phase 4.2, `notes/gpu.md`):
//! the reference stratification at a stage's levels and every element's
//! displacement about it (dgcom's `ReferenceFields::fill`,
//! `ReferenceFields::set_displacements`), the baroclinic pressure gradient in
//! the σ-pairs form (`compute_pressure_gradient`) with Coriolis
//! (`apply_coriolis_3d`), as `compute_momentum_rhs_3d` takes them, and the
//! reference's advection of T and S, the pressure gradient's adjoint
//! (`add_reference_advection`), with the water no transport carried after it
//! as `Hydrostatic3D::compute_transport_rhs_into` adds it.
//!
//! The column and pointwise functions are dgcom's own: the profile's lookup
//! (`ReferenceProfileView::at`), the linear equation of state,
//! `reference_column`, `element_displacement`, `column_pressure`,
//! `sigma_pair_difference`, `pair_coefficients`, `reference_edge`,
//! `taken_back_weight`. The loops over an element's node pairs, subcell
//! interfaces, faces and σ-surfaces mirror `baroclinic.rs` over
//! [`Statics3D`]'s tables. So a build without multiply–add contraction
//! (`--no-fmad`) gives the CPU's bits (`momentum3d.rs` and `transport3d.rs`,
//! the gates).
//!
//! Device forms exist for the σ-pairs form (the default; the constant-depth
//! one is for diagnostics) and the linear equation of state (the case
//! runner's). The kernels take one thread per column (the reference, the
//! pressure integrals), per element (the displacements, the reference
//! advection's totals), per subcell interface (the pressure differences and
//! their column sums) or per element and level (the force, the reference's
//! advection), as `three_d.rs`.

// As `three_d.rs`: the device loops index arrays by the loop variable.
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use std::sync::Arc;

use cuda_core::DeviceBuffer;
use cuda_device::{DisjointSlice, device, kernel, thread};
use cuda_host::cuda_module;
use dgcom::mesh::Mesh2D;
use dgcom::operators::DGOperators2D;
use dgcom::physics::{EquationOfState, LinearEOS};
use dgcom::solver::rhs::baroclinic::{
    BalancedReference, CHORD_FLOOR, ColumnPressure, ColumnReference, ElementReference, PairEnd,
    ReferenceColumn, ShorePairing, column_pressure, element_displacement,
    inverse_layer_thicknesses, pair_coefficients, reference_column, reference_edge,
    sigma_pair_difference, taken_back_weight,
};
use dgcom::solver::rhs::routes::add_climb;
use dgcom::solver::rhs::subcells::{
    deep_lines, is_deep_line, line_interface_depths, line_node, side_at_rest, subcell_slot,
};
use dgcom::solver::rhs::{PressureGradientForm, shear_shares};
use dgcom::solver::{ReferenceProfileView, TracerReferenceProfile};
use dgcom::source::CoriolisSource2D;
use dgcom::types::ElementIndex;
use dgcom::vertical::SigmaGrid;

use crate::listed::{On, listed_index};
use crate::swe2d::{Gpu, Heads, N1, NN, face_node, on_r_line, on_s_line};
use crate::three_d::{
    COLUMN_BLOCK, LEVEL_BLOCK, MAX_LEVELS, NO_OUTER, NSUB, OPEN, PAIRS_PER_NODE, POOLING, SUBCELL,
    Statics3D, Transport3D, WALL, column_interfaces, column_pair, launch, route_hops,
};

/// The end of a pair at level `l` of column `c` (flat): its pressure, its
/// density anomaly (about the reference `density` at its own levels, or
/// `rho_ref` without one: `density` empty), its height, and the reference
/// there, as `Columns::fill` and `ColumnView::end` take them.
#[device]
#[allow(unused_attributes)]
#[inline(always)]
fn pair_end(
    c: usize,
    nl: usize,
    l: usize,
    eta: &[f64],
    bed: &[f64],
    sigma_rho: &[f64],
    rho: &[f64],
    rho_ref: f64,
    density: &[f64],
    stratification: &[f64],
    at_level: &[f64],
) -> PairEnd {
    let (e, b) = (eta[c], bed[c]);
    let depth = e - b;
    let at = c * nl + l;
    let (reference, gamma, anomaly) = if density.is_empty() {
        (0.0, 0.0, rho[at] - rho_ref)
    } else {
        (density[at], stratification[at], rho[at] - density[at])
    };
    PairEnd {
        pressure: at_level[at],
        rho: anomaly,
        z: e + sigma_rho[l] * depth,
        reference,
        stratification: gamma,
    }
}

/// Sum of the two `subcells::node_metric` vectors of a deep line's pair.
/// The pressure gradient and its step bound both use the 2D kernel's metric.
#[device]
#[allow(unused_attributes)]
#[inline(always)]
pub(crate) fn line_metric_sum(
    k: usize,
    dir: usize,
    i: usize,
    j: usize,
    affine: bool,
    contra: &[[f64; 4]],
) -> (f64, f64) {
    let l = contra[k * NN + if affine { 0 } else { i }];
    let r = contra[k * NN + if affine { 0 } else { j }];
    let d = 2 * dir;
    (l[d] + r[d], l[d + 1] + r[d + 1])
}

/// The derivative coefficients of the pair `(i, j)` of element `k`
/// (`pair_derivatives`) from the tables.
#[device]
#[allow(unused_attributes)]
#[inline(always)]
pub(crate) fn pair_at(
    k: usize,
    i: usize,
    j: usize,
    averaged: bool,
    contra: &[[f64; 4]],
    jinv: &[f64],
    dr: &[f64],
    ds: &[f64],
) -> [(f64, f64); 2] {
    let (ci, cj) = (contra[k * NN + i], contra[k * NN + j]);
    pair_coefficients(
        [
            ((ci[0], ci[1]), (ci[2], ci[3])),
            ((cj[0], cj[1]), (cj[2], cj[3])),
        ],
        [jinv[k * NN + i], jinv[k * NN + j]],
        [
            (dr[i * NN + j], ds[i * NN + j]),
            (dr[j * NN + i], ds[j * NN + i]),
        ],
        averaged,
    )
}

/// Half the volume flux of the pair `(i, j)` of element `k` from `i` to `j`
/// on level `l`, with the pressure gradient's own coefficients
/// (`add_reference_advection`): `½ (m_i Dx_ij·Q_i − m_j Dx_ji·Q_j)`.
#[device]
#[allow(unused_attributes)]
#[inline(always)]
fn pair_half_flux(
    k: usize,
    i: usize,
    j: usize,
    l: usize,
    nl: usize,
    averaged: bool,
    contra: &[[f64; 4]],
    jinv: &[f64],
    dr: &[f64],
    ds: &[f64],
    mass: &[f64],
    hu: &[f64],
    hv: &[f64],
) -> f64 {
    let [(dx_ij, dy_ij), (dx_ji, dy_ji)] = pair_at(k, i, j, averaged, contra, jinv, dr, ds);
    let (m_i, m_j) = (mass[k * NN + i], mass[k * NN + j]);
    let (ax, ay) = (m_i * dx_ij, m_i * dy_ij);
    let (bx, by) = (m_j * dx_ji, m_j * dy_ji);
    let (ci, cj) = ((k * NN + i) * nl + l, (k * NN + j) * nl + l);
    0.5 * ((ax * hu[ci] + ay * hv[ci]) - (bx * hu[cj] + by * hv[cj]))
}

/// The height of the centre of layer `m` of column `c`, `η + σ_m D`.
#[device]
#[allow(unused_attributes)]
#[inline(always)]
fn level_height(c: usize, m: usize, sigma_rho: &[f64], eta: &[f64], bed: &[f64]) -> f64 {
    let e = eta[c];
    e + sigma_rho[m] * (e - bed[c])
}

/// The nodes `(i, j)` (of the element) of subcell interface `slot`.
#[device]
#[allow(unused_attributes)]
#[inline(always)]
fn interface_nodes(slot: usize) -> (usize, usize, usize) {
    let a = slot % (N1 - 1);
    let (dir, line) = ((slot / (N1 - 1)) / N1, (slot / (N1 - 1)) % N1);
    (
        line_node(N1, dir, line, a),
        line_node(N1, dir, line, a + 1),
        line,
    )
}

// =============================================================================
// Kernels
// =============================================================================

#[cuda_module]
pub mod kernels_baroclinic {
    use super::*;

    /// `ReferenceFields::fill` of every column, one thread per column: the
    /// reference profile (its samples `heights`, `temp`, `salt`, their slopes
    /// if cubic, else empty; `inverse_spacing` if `even`; `inverse_widths`)
    /// at the column's levels, with the linear equation of state's density
    /// and partials (`eos`: ρ₀, T₀, S₀, α, β), by dgcom's `reference_column`.
    /// A column whose `η` is the one it was last filled at (`filled_at`) is
    /// left as it is, as the CPU leaves an element.
    #[kernel]
    pub fn reference_fields(
        nl: u32,
        n_columns: u32,
        listed: &[u32],
        heights: &[f64],
        temp: &[f64],
        salt: &[f64],
        slopes_t: &[f64],
        slopes_s: &[f64],
        even: u32,
        inverse_spacing: f64,
        inverse_widths: &[f64],
        eos: &[f64],
        eta: &[f64],
        bed: &[f64],
        sigma_rho: &[f64],
        sigma_w: &[f64],
        d_sigma: &[f64],
        inverse_d_sigma: &[f64],
        mut filled_at: DisjointSlice<f64>,
        mut out_t: DisjointSlice<f64>,
        mut out_s: DisjointSlice<f64>,
        mut gradient_t: DisjointSlice<f64>,
        mut gradient_s: DisjointSlice<f64>,
        mut density: DisjointSlice<f64>,
        mut stratification: DisjointSlice<f64>,
        mut residual: DisjointSlice<f64>,
    ) {
        let idx = thread::index_1d().get();
        if idx >= n_columns as usize {
            return;
        }
        let nl = nl as usize;
        // (of the elements `listed`; empty: of every element)
        let idx = listed_index(idx, listed, NN);
        // SAFETY: thread idx alone writes column idx (idx < n_columns, nl
        // levels each).
        unsafe {
            let filled = filled_at.get_unchecked_mut(idx);
            if *filled == eta[idx] {
                return;
            }
            *filled = eta[idx];
            let column = |out: *mut f64| core::slice::from_raw_parts_mut(out.add(idx * nl), nl);
            let view = ReferenceProfileView {
                heights,
                temp,
                salt,
                slopes: if slopes_t.is_empty() {
                    None
                } else {
                    Some([slopes_t, slopes_s])
                },
                inverse_spacing: if even != 0 {
                    Some(inverse_spacing)
                } else {
                    None
                },
                inverse_widths,
            };
            let eos = LinearEOS {
                rho0: eos[0],
                t0: eos[1],
                s0: eos[2],
                alpha: eos[3],
                beta: eos[4],
            };
            reference_column(
                |z| view.at(z),
                |t, s| eos.compute_density(t, s, 0.0),
                |t, s| eos.density_partials(t, s),
                eta[idx],
                bed[idx],
                [&sigma_rho[..nl], &sigma_w[..nl + 1], &d_sigma[..nl]],
                &inverse_d_sigma[..nl],
                ReferenceColumn {
                    tracers: [column(out_t.as_mut_ptr()), column(out_s.as_mut_ptr())],
                    gradients: [
                        column(gradient_t.as_mut_ptr()),
                        column(gradient_s.as_mut_ptr()),
                    ],
                    density: column(density.as_mut_ptr()),
                    stratification: column(stratification.as_mut_ptr()),
                    residual: column(residual.as_mut_ptr()),
                },
            );
        }
    }

    /// `ReferenceFields::set_displacements`, one thread per element: dgcom's
    /// `element_displacement` of the element's columns.
    #[kernel]
    pub fn displacements(
        nl: u32,
        n_elements: u32,
        listed: &[u32],
        min_column_depth: f64,
        eta: &[f64],
        bed: &[f64],
        mass: &[f64],
        rho: &[f64],
        density: &[f64],
        stratification: &[f64],
        residual: &[f64],
        d_sigma: &[f64],
        mut displacement: DisjointSlice<f64>,
    ) {
        let k = thread::index_1d().get();
        if k >= n_elements as usize {
            return;
        }
        let nl = nl as usize;
        // (of the elements `listed`; empty: of every element)
        let k = listed_index(k, listed, 1);
        let (nodes, block) = (k * NN..(k + 1) * NN, k * NN * nl..(k + 1) * NN * nl);
        let kappa = element_displacement(
            &eta[nodes.clone()],
            &bed[nodes.clone()],
            &mass[nodes],
            &rho[block.clone()],
            ElementReference {
                density: &density[block.clone()],
                stratification: &stratification[block.clone()],
                residual: &residual[block],
            },
            &d_sigma[..nl],
            min_column_depth,
        );
        // SAFETY: thread k alone writes element k's displacement.
        unsafe {
            *displacement.get_unchecked_mut(k) = kappa;
        }
    }

    /// The pressure (per `g`) at the levels of every column, one thread per
    /// column: dgcom's `column_pressure` of the density anomaly about the
    /// reference (`density`, `stratification` and the element's
    /// `displacement`; empty for none, then about `rho_ref`), its `at_level`
    /// into `at_level`.
    #[kernel]
    pub fn column_pressures(
        nl: u32,
        n_columns: u32,
        listed: &[u32],
        rho_ref: f64,
        eta: &[f64],
        bed: &[f64],
        rho: &[f64],
        density: &[f64],
        stratification: &[f64],
        displacement: &[f64],
        sigma_rho: &[f64],
        d_sigma: &[f64],
        mut at_level: DisjointSlice<f64>,
    ) {
        let idx = thread::index_1d().get();
        if idx >= n_columns as usize {
            return;
        }
        let nl = nl as usize;
        // (of the elements `listed`; empty: of every element)
        let idx = listed_index(idx, listed, NN);
        let column = idx * nl..(idx + 1) * nl;
        let reference = if density.is_empty() {
            None
        } else {
            Some(ColumnReference {
                density: &density[column.clone()],
                stratification: &stratification[column.clone()],
                displacement: displacement[idx / NN],
            })
        };
        let mut z = [0.0; MAX_LEVELS];
        let mut anomaly = [0.0; MAX_LEVELS];
        let mut slope = [0.0; MAX_LEVELS];
        let mut pressure = [0.0; MAX_LEVELS];
        // SAFETY: thread idx alone writes column idx's levels (idx <
        // n_columns).
        let out =
            unsafe { core::slice::from_raw_parts_mut(at_level.as_mut_ptr().add(idx * nl), nl) };
        column_pressure(
            eta[idx],
            bed[idx],
            &sigma_rho[..nl],
            &d_sigma[..nl],
            &rho[column],
            rho_ref,
            reference,
            ColumnPressure {
                z: &mut z[..nl],
                rho: &mut anomaly[..nl],
                slope: &mut slope[..nl],
                pressure: &mut pressure[..nl],
                at_level: out,
            },
        );
    }

    /// The pressure differences `Δp_l` along every subcell interface between
    /// two columns that are not thin, in an element on the subcells (a
    /// column under `subcell_depth`; `subcell_interface_term`'s; about the
    /// reference, with the element's displacement, or without one:
    /// `density` empty, about `rho_ref`), into `sub_dp`
    /// (`[interface][level]`), and their column sums `Σ_l Δσ_l Δp_l` into
    /// `sub_mean`, one thread per
    /// interface (`k·NSUB + slot`); the others' are left as they are
    /// (nothing reads them). The σ-pairs' differences, or with `routed`
    /// (`ReferenceFields::shore_routes`) each level's along its route, as
    /// the layers' fluxes cross the interface: the σ-pairs
    /// differences of its hops (`pressure_differences` at equal heights).
    #[kernel]
    pub fn subcell_differences(
        nl: u32,
        n: u32,
        routed: u32,
        min_column_depth: f64,
        subcell_depth: f64,
        rho_ref: f64,
        eta: &[f64],
        bed: &[f64],
        rho: &[f64],
        density: &[f64],
        stratification: &[f64],
        displacement: &[f64],
        at_level: &[f64],
        sigma_rho: &[f64],
        d_sigma: &[f64],
        mut sub_dp: DisjointSlice<f64>,
        mut sub_mean: DisjointSlice<f64>,
    ) {
        let t = thread::index_1d().get();
        if t >= n as usize {
            return;
        }
        let nl = nl as usize;
        let (k, slot) = (t / NSUB, t % NSUB);
        let wet = |c: usize| eta[c] - bed[c] >= min_column_depth;
        // `subcells::on_subcells`
        let shallow = |c: usize| eta[c] - bed[c] < subcell_depth;
        if (k * NN..(k + 1) * NN).all(wet) && !(k * NN..(k + 1) * NN).any(shallow) {
            return;
        }
        let (i, j, _) = interface_nodes(slot);
        let (i, j) = (k * NN + i, k * NN + j);
        if !(wet(i) && wet(j)) {
            return;
        }
        let kappa = if density.is_empty() {
            0.0
        } else {
            displacement[k]
        };
        let end = |c: usize, l: usize| {
            pair_end(
                c,
                nl,
                l,
                eta,
                bed,
                sigma_rho,
                rho,
                rho_ref,
                density,
                stratification,
                at_level,
            )
        };
        let mut mean = 0.0;
        for l in 0..nl {
            let dp = if routed == 0 {
                sigma_pair_difference(end(i, l), end(j, l), kappa)
            } else {
                let hops = route_hops(i, j, l, nl, sigma_rho, eta, bed, &mut [l, l]);
                let mut dp = 0.0;
                for h in 0..4 {
                    let (ta, tb, flux) = hops[h];
                    if flux != 0.0 {
                        dp += flux * sigma_pair_difference(end(i, ta), end(j, tb), kappa);
                    }
                }
                dp
            };
            mean += dp * d_sigma[l];
            // SAFETY: thread t alone writes interface t's levels.
            unsafe {
                *sub_dp.get_unchecked_mut(t * nl + l) = dp;
            }
        }
        // SAFETY: thread t alone writes interface t.
        unsafe {
            *sub_mean.get_unchecked_mut(t) = mean;
        }
    }

    /// With the first-order shore flux (`ShorePairing::InterfaceDepths`):
    /// each side's share `h*/D` of its own column's depth in the water its
    /// velocity carries through a subcell interface, `h*` the depth the 2D
    /// kernel's hydrostatic reconstruction leaves there at the free surface
    /// `eta` (dgcom's `interface_depths`, a line at a time:
    /// `line_interface_depths` over the bed-alone subcells, `h_min` the 2D
    /// equation's), for every interface between two columns that are not
    /// thin of an element on the subcells or with a thin column
    /// (`subcell_interface_term` and the bound's `sloping_level_rate` read no
    /// other). One thread per element and GLL line (`k·2N1 + dir·N1 + line`);
    /// the others' shares are left as they are.
    #[kernel]
    pub fn interface_shares(
        n: u32,
        h_min: f64,
        min_column_depth: f64,
        subcell_depth: f64,
        eta: &[f64],
        bed: &[f64],
        w: &[f64],
        xi: &[f64],
        outer: &[u32],
        outer_distance: &[f64],
        mut shares: DisjointSlice<[f64; 2]>,
    ) {
        let t = thread::index_1d().get();
        if t >= n as usize {
            return;
        }
        let (k, j) = (t / (2 * N1), t % (2 * N1));
        let (dir, line) = (j / N1, j % N1);
        let depth = |c: usize| eta[c] - bed[c];
        let wet = |c: usize| depth(c) >= min_column_depth;
        // `subcells::on_subcells`
        let shallow = |c: usize| depth(c) < subcell_depth;
        if (k * NN..(k + 1) * NN).all(wet) && !(k * NN..(k + 1) * NN).any(shallow) {
            return;
        }
        // The GLL weights and nodes as arrays: `line_interface_depths`
        // reads the line's length of them
        let (mut w_a, mut xi_a) = ([0.0; N1], [0.0; N1]);
        let mut nodes = [side_at_rest(eta, bed, k * NN); N1];
        #[unroll]
        for a in 0..N1 {
            w_a[a] = w[a];
            xi_a[a] = xi[a];
            nodes[a] = side_at_rest(eta, bed, k * NN + line_node(N1, dir, line, a));
        }
        // Line ends on faces 3/1 (r-lines) and 0/2 (s-lines); faces 2 and 3
        // list their nodes in reverse
        let (rev, fwd) = (N1 - 1 - line, line);
        let end = |face: usize, fi: usize| {
            let s = (k * 4 + face) * N1 + fi;
            if outer[s] == NO_OUTER {
                None
            } else {
                Some((side_at_rest(eta, bed, outer[s] as usize), outer_distance[s]))
            }
        };
        let ends = if dir == 0 {
            [end(3, rev), end(1, fwd)]
        } else {
            [end(0, fwd), end(2, rev)]
        };
        let mut carried = [[0.0; 2]; N1 - 1];
        line_interface_depths(&w_a, &xi_a, &nodes, ends, h_min, &mut carried);
        #[unroll]
        for a in 0..N1 - 1 {
            let i = k * NN + line_node(N1, dir, line, a);
            let b = k * NN + line_node(N1, dir, line, a + 1);
            if wet(i) && wet(b) {
                // SAFETY: thread (k, dir, line) alone writes its line's
                // interfaces.
                unsafe {
                    *shares.get_unchecked_mut(k * NSUB + subcell_slot(N1, dir, line, a)) =
                        [carried[a][0] / depth(i), carried[a][1] / depth(b)];
                }
            }
        }
    }

    /// The head of the barotropic pass's mass flux across every face node
    /// to another element (`MassFluxHead::set_face` in
    /// `pressure_gradient_element`): the depth mean `Σ_l Δσ_l Δp_l / ρ₀` of
    /// the σ-pairs pressure differences of the two sides' columns (no
    /// displacement term across a face; zero where one of them is thin),
    /// one thread per face node (`(k·4 + f)·N1 + fi`). A boundary face's
    /// are left as they are (zero: nothing writes them).
    #[kernel]
    pub fn face_heads(
        nl: u32,
        n: u32,
        min_column_depth: f64,
        rho0: f64,
        rho_ref: f64,
        eta: &[f64],
        bed: &[f64],
        rho: &[f64],
        density: &[f64],
        stratification: &[f64],
        at_level: &[f64],
        sigma_rho: &[f64],
        d_sigma: &[f64],
        across: &[u32],
        mut heads: DisjointSlice<f64>,
    ) {
        let s = thread::index_1d().get();
        if s >= n as usize {
            return;
        }
        let nb = across[s];
        if nb == WALL || nb == OPEN {
            return;
        }
        let nl = nl as usize;
        let (k, f, fi) = (s / (4 * N1), (s / N1) % 4, s % N1);
        let (own, other) = (k * NN + face_node(f, fi), nb as usize);
        let wet = |c: usize| eta[c] - bed[c] >= min_column_depth;
        let end = |c: usize, l: usize| {
            pair_end(
                c,
                nl,
                l,
                eta,
                bed,
                sigma_rho,
                rho,
                rho_ref,
                density,
                stratification,
                at_level,
            )
        };
        // (`pressure_differences`: none beside a thin column)
        let mean = if wet(own) && wet(other) {
            (0..nl)
                .map(|l| sigma_pair_difference(end(own, l), end(other, l), 0.0) * d_sigma[l])
                .sum::<f64>()
        } else {
            0.0
        };
        // SAFETY: thread s alone writes face node s.
        unsafe {
            *heads.get_unchecked_mut(s) = mean / rho0;
        }
    }

    /// The head of the barotropic pass's mass flux across every subcell
    /// interface (`MassFluxHead::set_subcell` in `subcell_interface_term`,
    /// after `clear_subcells`): the column sum
    /// `sub_mean` of `subcell_differences` over `ρ₀` between two columns that are
    /// not thin of an element on the subcells; zero at every other
    /// interface. One thread per interface (`k·NSUB + slot`).
    #[kernel]
    pub fn subcell_heads(
        n: u32,
        min_column_depth: f64,
        subcell_depth: f64,
        rho0: f64,
        eta: &[f64],
        bed: &[f64],
        sub_mean: &[f64],
        mut heads: DisjointSlice<f64>,
    ) {
        let t = thread::index_1d().get();
        if t >= n as usize {
            return;
        }
        let (k, slot) = (t / NSUB, t % NSUB);
        let wet = |c: usize| eta[c] - bed[c] >= min_column_depth;
        let shallow = |c: usize| eta[c] - bed[c] < subcell_depth;
        let shore = !(k * NN..(k + 1) * NN).all(wet) || (k * NN..(k + 1) * NN).any(shallow);
        let (i, j, _) = interface_nodes(slot);
        let head = if shore && wet(k * NN + i) && wet(k * NN + j) {
            sub_mean[t] / rho0
        } else {
            0.0
        };
        // SAFETY: thread t alone writes interface t.
        unsafe {
            *heads.get_unchecked_mut(t) = head;
        }
    }

    /// `compute_momentum_rhs_3d`'s velocity tendencies, one thread per
    /// element and level (`k·nl + l`): the σ-pairs pressure gradient
    /// (`pressure_gradient_element`: the volume term in an element not on
    /// the subcells (no column under `subcell_depth`), the
    /// subcell interfaces' term in one on them, the lifted
    /// pressure jumps across its faces to other
    /// elements) times `scale` (`−g/ρ₀`), the balanced reference's
    /// correction (empty: none), and Coriolis (`f` per node), overwriting
    /// `rhs_u`, `rhs_v`. Without a reference (`density` empty) the anomaly
    /// is about `rho_ref`.
    ///
    /// With `sub_share` (`interface_shares`; empty: none) the depth-mean
    /// part of the interfaces' term at each node is times its side's share `h*/D` of the interface
    /// (`ShorePairing::InterfaceDepths`). When `line_affine` is present,
    /// the depth mean on a line with no shallow node takes the adjoint of the
    /// pairs' fluxes through its cuts, using the columns' own transports.
    ///
    /// `routed` (`PressureGradientForm::EqualHeights`): the volume term's
    /// pairs at equal heights, each pair's difference the sum over its
    /// route's hops of the σ-pairs differences between the hops' levels
    /// (`pressure_differences`; dgcom's `route_of` in the two columns'
    /// heights, found from the level itself). The faces keep the σ-pairs.
    /// The interfaces use the differences from `subcell_differences`, including
    /// the shore routes when enabled.
    #[kernel]
    pub fn pressure_gradient(
        nl: u32,
        n: u32,
        listed: &[u32],
        min_column_depth: f64,
        subcell_depth: f64,
        routed: u32,
        scale: f64,
        rho_ref: f64,
        eta: &[f64],
        bed: &[f64],
        rho: &[f64],
        density: &[f64],
        stratification: &[f64],
        displacement: &[f64],
        at_level: &[f64],
        sigma_rho: &[f64],
        averaged: &[u32],
        line_affine: &[u32],
        contra: &[[f64; 4]],
        jinv: &[f64],
        dr: &[f64],
        ds: &[f64],
        mass: &[f64],
        w: &[f64],
        sub_metric: &[[f64; 2]],
        fnode: &[[f64; 3]],
        across: &[u32],
        lift: &[f64],
        sub_dp: &[f64],
        sub_mean: &[f64],
        sub_share: &[[f64; 2]],
        balanced_x: &[f64],
        balanced_y: &[f64],
        coriolis: &[f64],
        u: &[f64],
        v: &[f64],
        mut rhs_u: DisjointSlice<f64>,
        mut rhs_v: DisjointSlice<f64>,
    ) {
        let t = thread::index_1d().get();
        if t >= n as usize {
            return;
        }
        let nl = nl as usize;
        let t = listed_index(t, listed, nl);
        let (k, l) = (t / nl, t % nl);
        let reference = !density.is_empty();
        let end_at = |c: usize, level: usize| {
            pair_end(
                c,
                nl,
                level,
                eta,
                bed,
                sigma_rho,
                rho,
                rho_ref,
                density,
                stratification,
                at_level,
            )
        };
        let end = |c: usize| end_at(c, l);
        let wet_at = |c: usize| eta[c] - bed[c] >= min_column_depth;
        let mut wet = [false; NN];
        let mut all_wet = true;
        // `subcells::on_subcells`
        let mut on_subcells = false;
        #[unroll]
        for i in 0..NN {
            wet[i] = wet_at(k * NN + i);
            all_wet &= wet[i];
            on_subcells |= eta[k * NN + i] - bed[k * NN + i] < subcell_depth;
        }
        let mut px = [0.0; NN];
        let mut py = [0.0; NN];
        if all_wet && !on_subcells {
            // `dg_volume_term`: every pair once, `Δp_ji = −Δp_ij`, in the
            // CPU's order; the pairs on a GLL line alone (18 of P2's 36: off
            // the lines `D_r` and `D_s` are zero, `on_r_line`)
            let kappa = if reference { displacement[k] } else { 0.0 };
            let avg = averaged[k] != 0;
            let mut ends = [end(k * NN); NN];
            #[unroll]
            for i in 1..NN {
                ends[i] = end(k * NN + i);
            }
            if routed == 0 {
                // j over all nodes, so that the trip count is constant and
                // the loops unroll
                #[unroll]
                for i in 0..NN {
                    #[unroll]
                    for j in 0..NN {
                        if j > i && (on_r_line(i, j) || on_s_line(i, j)) {
                            let [(dx_ij, dy_ij), (dx_ji, dy_ji)] =
                                pair_at(k, i, j, avg, contra, jinv, dr, ds);
                            let dp = sigma_pair_difference(ends[i], ends[j], kappa);
                            px[i] += dx_ij * dp;
                            py[i] += dy_ij * dp;
                            px[j] -= dx_ji * dp;
                            py[j] -= dy_ji * dp;
                        }
                    }
                }
            } else {
                // The same pairs in the same order, each along its route
                // (loops left as loops: a route's four hops are too much
                // code to unroll eighteen times)
                for i in 0..NN {
                    for j in i + 1..NN {
                        if !(on_r_line(i, j) || on_s_line(i, j)) {
                            continue;
                        }
                        let [(dx_ij, dy_ij), (dx_ji, dy_ji)] =
                            pair_at(k, i, j, avg, contra, jinv, dr, ds);
                        // The route's hops, in `Route::for_each_hop`'s
                        // order: the climbs telescope through each column's
                        // pressures
                        let (ci, cj) = (k * NN + i, k * NN + j);
                        let hops = route_hops(ci, cj, l, nl, sigma_rho, eta, bed, &mut [l, l]);
                        let mut dp = 0.0;
                        for h in 0..4 {
                            let (ta, tb, flux) = hops[h];
                            if flux != 0.0 {
                                dp += flux
                                    * sigma_pair_difference(end_at(ci, ta), end_at(cj, tb), kappa);
                            }
                        }
                        px[i] += dx_ij * dp;
                        py[i] += dy_ij * dp;
                        px[j] -= dx_ji * dp;
                        py[j] -= dy_ji * dp;
                    }
                }
            }
        } else {
            // `subcell_interface_term`: the interfaces between columns that
            // are not thin, in the CPU's order
            let deep = if line_affine.is_empty() {
                0
            } else {
                deep_lines(N1, |i| eta[k * NN + i] - bed[k * NN + i], subcell_depth)
            };
            #[unroll]
            for dir in 0..2 {
                #[unroll]
                for line in 0..N1 {
                    let pairs = is_deep_line(deep, N1, dir, line);
                    #[unroll]
                    for a in 0..N1 - 1 {
                        let (i, j) = (line_node(N1, dir, line, a), line_node(N1, dir, line, a + 1));
                        if wet[i] && wet[j] {
                            let slot = k * NSUB + subcell_slot(N1, dir, line, a);
                            let m = sub_metric[slot];
                            let (dp, mean) = (sub_dp[slot * nl + l], sub_mean[slot]);
                            let depth = |i: usize| eta[k * NN + i] - bed[k * NN + i];
                            let shear = shear_shares(depth(i), depth(j));
                            // What each end's depth-mean velocity carries:
                            // none of it here on a line of pairs (below), the
                            // interface's depth of water with the shares
                            let flow = if pairs {
                                [0.0, 0.0]
                            } else if sub_share.is_empty() {
                                [1.0, 1.0]
                            } else {
                                sub_share[slot]
                            };
                            let fi = 0.5 * w[line] / mass[k * NN + i]
                                * (shear[0] * dp + (flow[0] - shear[0]) * mean);
                            let fj = 0.5 * w[line] / mass[k * NN + j]
                                * (shear[1] * dp + (flow[1] - shear[1]) * mean);
                            px[i] += fi * m[0];
                            py[i] += fi * m[1];
                            px[j] += fj * m[0];
                            py[j] += fj * m[1];
                        }
                    }
                    if pairs {
                        // Each pair works against the sum of the mean
                        // pressure differences of all the cuts it crosses.
                        let mut summed = [0.0; N1];
                        #[unroll]
                        for a in 0..N1 - 1 {
                            let slot = k * NSUB + subcell_slot(N1, dir, line, a);
                            summed[a + 1] = summed[a] + sub_mean[slot];
                        }
                        #[unroll]
                        for a in 0..N1 {
                            let i = line_node(N1, dir, line, a);
                            #[unroll]
                            for b in 0..N1 {
                                if b <= a {
                                    continue;
                                }
                                let j = line_node(N1, dir, line, b);
                                // The first r-line's D_r is D_1d.
                                let through =
                                    w[line] * w[a] * dr[a * NN + b] * (summed[b] - summed[a]);
                                let (x, y) =
                                    line_metric_sum(k, dir, i, j, line_affine[k] != 0, contra);
                                let (mx, my) = (0.5 * x, 0.5 * y);
                                let si = through / mass[k * NN + i];
                                let sj = through / mass[k * NN + j];
                                px[i] += si * mx;
                                py[i] += si * my;
                                px[j] += sj * mx;
                                py[j] += sj * my;
                            }
                        }
                    }
                }
            }
        }
        // The faces to other elements: LIFT (n·(p* − p⁻)), p* − p⁻ = ½Δp,
        // no displacement term across a face; into the face node alone. The
        // LIFT's other entries are zero (`Statics3D::upload` checks it), and
        // a sum from +0 is never −0, so the CPU's ±0 terms there change none
        // of these sums
        #[unroll]
        for f in 0..4 {
            #[unroll]
            for fi in 0..N1 {
                let s = (k * 4 + f) * N1 + fi;
                let nb = across[s];
                let node = face_node(f, fi);
                if nb != WALL && nb != OPEN && wet[node] && wet_at(nb as usize) {
                    let dp = sigma_pair_difference(end(k * NN + node), end(nb as usize), 0.0);
                    let jump = 0.5 * dp;
                    if jump != 0.0 {
                        let g = fnode[s];
                        let (jx, jy) = (g[2] * g[0] * jump, g[2] * g[1] * jump);
                        let lf = lift[(f * NN + node) * N1 + fi];
                        px[node] += lf * jx;
                        py[node] += lf * jy;
                    }
                }
            }
        }
        // SAFETY: thread (k, l) alone writes level l of element k's nodes.
        unsafe {
            #[unroll]
            for i in 0..NN {
                let at = (k * NN + i) * nl + l;
                let mut a = scale * px[i];
                let mut b = scale * py[i];
                if !balanced_x.is_empty() {
                    a += balanced_x[at];
                    b += balanced_y[at];
                }
                let f = coriolis[k * NN + i];
                a += f * v[at];
                b -= f * u[at];
                *rhs_u.get_unchecked_mut(at) = a;
                *rhs_v.get_unchecked_mut(at) = b;
            }
        }
    }

    /// The reference's advection along the routes of an element's wet
    /// pairs or shore interfaces. A thread owning the entire element
    /// computes each route and each tracer's edge once for both ends.
    /// On short lists, one thread per column computes just its end to
    /// expose more parallelism. Both follow the CPU's order at every
    /// cell (pairs, levels, then hops).
    /// The vertical part passes to `reference_edges` in `climbs`, the flux
    /// per unit area between successive levels of each column.
    #[kernel]
    pub fn reference_routes(
        nl: u32,
        n_threads: u32,
        whole_element: u32,
        listed: &[u32],
        shore: u32,
        min_column_depth: f64,
        inverse_floor_t: f64,
        inverse_floor_s: f64,
        kinds: &[u32],
        averaged: &[u32],
        contra: &[[f64; 4]],
        jinv: &[f64],
        dr: &[f64],
        ds: &[f64],
        mass: &[f64],
        w: &[f64],
        eta: &[f64],
        bed: &[f64],
        sigma_rho: &[f64],
        hu: &[f64],
        hv: &[f64],
        sub: &[f64],
        reference_t: &[f64],
        reference_s: &[f64],
        gradient_t: &[f64],
        gradient_s: &[f64],
        temp: &[f64],
        salt: &[f64],
        mut rhs_t: DisjointSlice<f64>,
        mut rhs_s: DisjointSlice<f64>,
        mut climbs: DisjointSlice<f64>,
    ) {
        let t = thread::index_1d().get();
        if t >= n_threads as usize {
            return;
        }
        let whole = whole_element != 0;
        let width = if whole { NN } else { 1 };
        let idx = listed_index(t, listed, NN / width) * width;
        let (k, node) = (idx / NN, idx % NN);
        let nl = nl as usize;
        let size = width * nl;
        let start = idx * nl;
        // SAFETY: Every listed element occurs once. Each thread owns a
        // disjoint range of width columns of both tendencies and climbs.
        let (out_t, out_s, up) = unsafe {
            (
                core::slice::from_raw_parts_mut(rhs_t.as_mut_ptr().add(start), size),
                core::slice::from_raw_parts_mut(rhs_s.as_mut_ptr().add(start), size),
                core::slice::from_raw_parts_mut(climbs.as_mut_ptr().add(start), size),
            )
        };
        for s in 0..size {
            up[s] = 0.0;
        }
        let wet = |c: usize| eta[c] - bed[c] >= min_column_depth;
        let subcell = kinds[k] & SUBCELL != 0;
        if subcell {
            if shore == 0 || nl < 2 {
                return;
            }
        } else {
            for i in 0..NN {
                if !wet(k * NN + i) {
                    return;
                }
            }
        }
        let avg = averaged[k] != 0;
        let count = if subcell {
            if whole { NSUB } else { 4 }
        } else {
            width * PAIRS_PER_NODE
        };
        for pair in 0..count {
            let (i, j, line, slot) = if subcell {
                let slot = if whole {
                    pair
                } else {
                    // Up to two adjacent interfaces along each line.
                    let dir = pair / 2;
                    let (line, interfaces) = column_interfaces(node, dir);
                    let a = interfaces.start + pair % 2;
                    if a >= interfaces.end {
                        continue;
                    }
                    subcell_slot(N1, dir, line, a)
                };
                let (i, j, line) = interface_nodes(slot);
                (i, j, line, slot)
            } else {
                let owner = node + pair / PAIRS_PER_NODE;
                let (i, j) = column_pair(owner, pair % PAIRS_PER_NODE);
                if whole && i != owner {
                    continue;
                }
                (i, j, 0, 0)
            };
            let (ci, cj) = (k * NN + i, k * NN + j);
            if subcell && !(wet(ci) && wet(cj)) {
                continue;
            }
            // The CPU multiplies by the inverse mass on shore interfaces
            // and divides by the mass on the split form's pairs.
            let (mi, mj) = (mass[ci], mass[cj]);
            let (ai, aj) = (1.0 / mi, 1.0 / mj);
            let scale_i = |x: f64| if subcell { x * ai } else { x / mi };
            let scale_j = |x: f64| if subcell { x * aj } else { x / mj };
            let (left, right) = (whole || node == i, whole || node == j);
            let row_i = if whole { i * nl } else { 0 };
            let row_j = if whole { j * nl } else { 0 };
            let mut cursors = [0usize; 2];
            for l in 0..nl {
                let half = if subcell {
                    let flux = 0.5 * w[line] * sub[(k * NSUB + slot) * nl + l];
                    if flux == 0.0 {
                        continue;
                    }
                    flux
                } else {
                    pair_half_flux(k, i, j, l, nl, avg, contra, jinv, dr, ds, mass, hu, hv)
                };
                let hops = route_hops(ci, cj, l, nl, sigma_rho, eta, bed, &mut cursors);
                for h in 0..4 {
                    let (ta, tb, share) = hops[h];
                    if share == 0.0 {
                        continue;
                    }
                    let dz = level_height(cj, tb, sigma_rho, eta, bed)
                        - level_height(ci, ta, sigma_rho, eta, bed);
                    let (p, q) = (ci * nl + ta, cj * nl + tb);
                    let [ti, tj] = reference_edge(
                        share * half,
                        dz,
                        [reference_t[p], reference_t[q]],
                        [gradient_t[p], gradient_t[q]],
                        [temp[p], temp[q]],
                        inverse_floor_t,
                    );
                    let [si, sj] = reference_edge(
                        share * half,
                        dz,
                        [reference_s[p], reference_s[q]],
                        [gradient_s[p], gradient_s[q]],
                        [salt[p], salt[q]],
                        inverse_floor_s,
                    );
                    if left {
                        out_t[row_i + ta] += scale_i(ti);
                        out_s[row_i + ta] += scale_i(si);
                        if ta != tb && h < 2 {
                            add_climb(
                                &mut up[row_i..row_i + nl - 1],
                                l,
                                ta,
                                scale_i(2.0 * share * half),
                            );
                        }
                    }
                    if right {
                        out_t[row_j + tb] += scale_j(tj);
                        out_s[row_j + tb] += scale_j(sj);
                        if ta != tb && h >= 2 {
                            add_climb(
                                &mut up[row_j..row_j + nl - 1],
                                tb,
                                l,
                                scale_j(2.0 * share * half),
                            );
                        }
                    }
                }
            }
        }
    }

    /// `add_reference_advection`'s edges, one thread per element and level
    /// (`k·nl + l`), T and S together: the pairs of the split form in an
    /// element without a thin column that moves its layers by them, or the
    /// subcell interfaces between columns that are not thin in a subcell
    /// element, then the σ-surfaces of every column that is not thin,
    /// added to `rhs_t`, `rhs_s` in the CPU's order; what they make of each
    /// tracer on the level into `made` (`[element][level][tracer]`).
    ///
    /// With `climbs` (not empty: pairs at equal heights,
    /// `LayerTransport::equal_heights`) the pairs' terms are their routes'
    /// hops, which `reference_routes` has added to the cells they join: here only
    /// what the hops of this level's routes make, and the σ-surfaces carry
    /// Ω with the routes' climbs (`climbs`, `[column][level]`, per unit
    /// area). With `shore` (`LayerTransport::shore_routes`) a subcell
    /// element's interfaces are taken the same way.
    #[kernel]
    pub fn reference_edges(
        nl: u32,
        n: u32,
        listed: &[u32],
        shore: u32,
        min_column_depth: f64,
        inverse_floor_t: f64,
        inverse_floor_s: f64,
        kinds: &[u32],
        averaged: &[u32],
        contra: &[[f64; 4]],
        jinv: &[f64],
        dr: &[f64],
        ds: &[f64],
        mass: &[f64],
        w: &[f64],
        eta: &[f64],
        bed: &[f64],
        sigma_rho: &[f64],
        hu: &[f64],
        hv: &[f64],
        sub: &[f64],
        omega: &[f64],
        climbs: &[f64],
        reference_t: &[f64],
        reference_s: &[f64],
        gradient_t: &[f64],
        gradient_s: &[f64],
        temp: &[f64],
        salt: &[f64],
        mut rhs_t: DisjointSlice<f64>,
        mut rhs_s: DisjointSlice<f64>,
        mut made: DisjointSlice<f64>,
    ) {
        let t = thread::index_1d().get();
        if t >= n as usize {
            return;
        }
        let nl = nl as usize;
        let t = listed_index(t, listed, nl);
        let (k, l) = (t / nl, t % nl);
        let routed = !climbs.is_empty();
        let mut e = [0.0; NN];
        let mut depth = [0.0; NN];
        let mut wet = [false; NN];
        let mut all_wet = true;
        let mut out_t = [0.0; NN];
        let mut out_s = [0.0; NN];
        // SAFETY: thread (k, l) alone reads and writes level l of element
        // k's nodes, and its own `made` entries.
        unsafe {
            #[unroll]
            for i in 0..NN {
                let c = k * NN + i;
                e[i] = eta[c];
                depth[i] = eta[c] - bed[c];
                wet[i] = depth[i] >= min_column_depth;
                all_wet &= wet[i];
                out_t[i] = *rhs_t.get_unchecked_mut(c * nl + l);
                out_s[i] = *rhs_s.get_unchecked_mut(c * nl + l);
            }
        }
        // One edge's terms at its ends `i`, `j` (rows `ci`, `cj` of the
        // level), over the ends' masses
        // (with the tracer's share floor, `inverse_floor`)
        let edge = |half: f64,
                    dz: f64,
                    ci: usize,
                    cj: usize,
                    reference: &[f64],
                    gradient: &[f64],
                    tracer: &[f64],
                    inverse_floor: f64| {
            reference_edge(
                half,
                dz,
                [reference[ci], reference[cj]],
                [gradient[ci], gradient[cj]],
                [tracer[ci], tracer[cj]],
                inverse_floor,
            )
        };
        let (mut made_t, mut made_s) = (0.0, 0.0);
        let subcell = kinds[k] & SUBCELL != 0;
        // The nodes' `1/m`, as the CPU divides per edge
        let mut inverse_mass = [0.0; NN];
        #[unroll]
        for i in 0..NN {
            inverse_mass[i] = 1.0 / mass[k * NN + i];
        }
        if !subcell && all_wet && routed {
            // What the hops of this level's routes make of each tracer
            // (their terms at the cells they join are `reference_routes`'):
            // the pairs in the CPU's order, each route's hops in order
            let avg = averaged[k] != 0;
            for i in 0..NN {
                for j in i + 1..NN {
                    if !(on_r_line(i, j) || on_s_line(i, j)) {
                        continue;
                    }
                    let (ci, cj) = (k * NN + i, k * NN + j);
                    let half =
                        pair_half_flux(k, i, j, l, nl, avg, contra, jinv, dr, ds, mass, hu, hv);
                    let hops = route_hops(ci, cj, l, nl, sigma_rho, eta, bed, &mut [l, l]);
                    for h in 0..4 {
                        let (ta, tb, share) = hops[h];
                        if share == 0.0 {
                            continue;
                        }
                        let dz = level_height(cj, tb, sigma_rho, eta, bed)
                            - level_height(ci, ta, sigma_rho, eta, bed);
                        let (p, q) = (ci * nl + ta, cj * nl + tb);
                        let [a, b] = edge(
                            share * half,
                            dz,
                            p,
                            q,
                            reference_t,
                            gradient_t,
                            temp,
                            inverse_floor_t,
                        );
                        made_t += a + b;
                        let [a, b] = edge(
                            share * half,
                            dz,
                            p,
                            q,
                            reference_s,
                            gradient_s,
                            salt,
                            inverse_floor_s,
                        );
                        made_s += a + b;
                    }
                }
            }
        } else if !subcell && all_wet {
            let avg = averaged[k] != 0;
            #[unroll]
            for i in 0..NN {
                #[unroll]
                for j in 0..NN {
                    // Only nodes on one GLL line are a pair: the CPU's test
                    // (`D_r` and `D_s` zero both ways) at compile time
                    if j > i && (on_r_line(i, j) || on_s_line(i, j)) {
                        let [(dx_ij, dy_ij), (dx_ji, dy_ji)] =
                            pair_at(k, i, j, avg, contra, jinv, dr, ds);
                        let (m_i, m_j) = (mass[k * NN + i], mass[k * NN + j]);
                        let (ax, ay) = (m_i * dx_ij, m_i * dy_ij);
                        let (bx, by) = (m_j * dx_ji, m_j * dy_ji);
                        let (d_eta, d_depth) = (e[j] - e[i], depth[j] - depth[i]);
                        let (ci, cj) = ((k * NN + i) * nl + l, (k * NN + j) * nl + l);
                        let half =
                            0.5 * ((ax * hu[ci] + ay * hv[ci]) - (bx * hu[cj] + by * hv[cj]));
                        let dz = d_eta + sigma_rho[l] * d_depth;
                        let (inv_i, inv_j) = (inverse_mass[i], inverse_mass[j]);
                        let [a, b] = edge(
                            half,
                            dz,
                            ci,
                            cj,
                            reference_t,
                            gradient_t,
                            temp,
                            inverse_floor_t,
                        );
                        out_t[i] += a * inv_i;
                        out_t[j] += b * inv_j;
                        made_t += a + b;
                        let [a, b] = edge(
                            half,
                            dz,
                            ci,
                            cj,
                            reference_s,
                            gradient_s,
                            salt,
                            inverse_floor_s,
                        );
                        out_s[i] += a * inv_i;
                        out_s[j] += b * inv_j;
                        made_s += a + b;
                    }
                }
            }
        } else if subcell && shore != 0 && routed && nl >= 2 {
            // What the hops of this level's routes through the element's
            // own interfaces make of each tracer (their terms at the cells
            // they join are `reference_routes`'): the interfaces in the
            // CPU's order, each route's hops in order
            for dir in 0..2 {
                for line in 0..N1 {
                    for a in 0..N1 - 1 {
                        let (i, j) = (line_node(N1, dir, line, a), line_node(N1, dir, line, a + 1));
                        if !(wet[i] && wet[j]) {
                            continue;
                        }
                        let slot = k * NSUB + subcell_slot(N1, dir, line, a);
                        let half = 0.5 * w[line] * sub[slot * nl + l];
                        if half == 0.0 {
                            continue;
                        }
                        let (ci, cj) = (k * NN + i, k * NN + j);
                        let hops = route_hops(ci, cj, l, nl, sigma_rho, eta, bed, &mut [l, l]);
                        for h in 0..4 {
                            let (ta, tb, share) = hops[h];
                            if share == 0.0 {
                                continue;
                            }
                            let dz = level_height(cj, tb, sigma_rho, eta, bed)
                                - level_height(ci, ta, sigma_rho, eta, bed);
                            let (p, q) = (ci * nl + ta, cj * nl + tb);
                            let [a, b] = edge(
                                share * half,
                                dz,
                                p,
                                q,
                                reference_t,
                                gradient_t,
                                temp,
                                inverse_floor_t,
                            );
                            made_t += a + b;
                            let [a, b] = edge(
                                share * half,
                                dz,
                                p,
                                q,
                                reference_s,
                                gradient_s,
                                salt,
                                inverse_floor_s,
                            );
                            made_s += a + b;
                        }
                    }
                }
            }
        } else if subcell {
            #[unroll]
            for dir in 0..2 {
                #[unroll]
                for line in 0..N1 {
                    #[unroll]
                    for a in 0..N1 - 1 {
                        let (i, j) = (line_node(N1, dir, line, a), line_node(N1, dir, line, a + 1));
                        if wet[i] && wet[j] {
                            let slot = k * NSUB + subcell_slot(N1, dir, line, a);
                            let q = sub[slot * nl + l];
                            let (d_eta, d_depth) = (e[j] - e[i], depth[j] - depth[i]);
                            let half = 0.5 * w[line] * q;
                            let dz = d_eta + sigma_rho[l] * d_depth;
                            let (ci, cj) = ((k * NN + i) * nl + l, (k * NN + j) * nl + l);
                            let (inv_i, inv_j) = (inverse_mass[i], inverse_mass[j]);
                            let [a, b] = edge(
                                half,
                                dz,
                                ci,
                                cj,
                                reference_t,
                                gradient_t,
                                temp,
                                inverse_floor_t,
                            );
                            out_t[i] += a * inv_i;
                            out_t[j] += b * inv_j;
                            made_t += a + b;
                            let [a, b] = edge(
                                half,
                                dz,
                                ci,
                                cj,
                                reference_s,
                                gradient_s,
                                salt,
                                inverse_floor_s,
                            );
                            out_s[i] += a * inv_i;
                            out_s[j] += b * inv_j;
                            made_s += a + b;
                        }
                    }
                }
            }
        }
        // The σ-surfaces of every column that is not thin: the one below
        // the level (its upper end), then the one above (its lower end),
        // each through the CPU's zeroed scratch (`0.0 + …`, `… * 1.0`)
        #[unroll]
        for i in 0..NN {
            if wet[i] {
                let c = k * NN + i;
                let (base, row) = (c * (nl + 1), c * nl);
                if l >= 1 {
                    let half = if routed {
                        0.5 * (omega[base + l] + climbs[row + l - 1])
                    } else {
                        0.5 * omega[base + l]
                    };
                    let dz = (sigma_rho[l] - sigma_rho[l - 1]) * depth[i];
                    let (lo, hi) = (row + l - 1, row + l);
                    let [_, b] = edge(
                        half,
                        dz,
                        lo,
                        hi,
                        reference_t,
                        gradient_t,
                        temp,
                        inverse_floor_t,
                    );
                    out_t[i] += 0.0 + b * 1.0;
                    let [_, b] = edge(
                        half,
                        dz,
                        lo,
                        hi,
                        reference_s,
                        gradient_s,
                        salt,
                        inverse_floor_s,
                    );
                    out_s[i] += 0.0 + b * 1.0;
                }
                if l + 1 < nl {
                    let half = if routed {
                        0.5 * (omega[base + l + 1] + climbs[row + l])
                    } else {
                        0.5 * omega[base + l + 1]
                    };
                    let dz = (sigma_rho[l + 1] - sigma_rho[l]) * depth[i];
                    let (lo, hi) = (row + l, row + l + 1);
                    let m = mass[c];
                    let [a, b] = edge(
                        half,
                        dz,
                        lo,
                        hi,
                        reference_t,
                        gradient_t,
                        temp,
                        inverse_floor_t,
                    );
                    out_t[i] += 0.0 + a * 1.0;
                    made_t += m * (0.0 + (a + b));
                    let [a, b] = edge(
                        half,
                        dz,
                        lo,
                        hi,
                        reference_s,
                        gradient_s,
                        salt,
                        inverse_floor_s,
                    );
                    out_s[i] += 0.0 + a * 1.0;
                    made_s += m * (0.0 + (a + b));
                }
            }
        }
        // SAFETY: as above.
        unsafe {
            #[unroll]
            for i in 0..NN {
                let at = (k * NN + i) * nl + l;
                *rhs_t.get_unchecked_mut(at) = out_t[i];
                *rhs_s.get_unchecked_mut(at) = out_s[i];
            }
            *made.get_unchecked_mut(t * 2) = made_t;
            *made.get_unchecked_mut(t * 2 + 1) = made_s;
        }
    }

    /// `add_reference_advection`'s totals, one thread per element: what the
    /// edges made of T and of S over the element (summed over its levels as
    /// the CPU sums them), the weight `N` it is taken back over (dgcom's
    /// `taken_back_weight`) and how, into `totals` (`[element][4]`: T, S,
    /// `N`, 0 for none taken back, 1 in the residual's shape, 2 uniform).
    #[kernel]
    pub fn reference_totals(
        nl: u32,
        n_elements: u32,
        listed: &[u32],
        min_column_depth: f64,
        eta: &[f64],
        bed: &[f64],
        mass: &[f64],
        density: &[f64],
        stratification: &[f64],
        residual: &[f64],
        d_sigma: &[f64],
        made: &[f64],
        mut totals: DisjointSlice<f64>,
    ) {
        let k = thread::index_1d().get();
        if k >= n_elements as usize {
            return;
        }
        let k = listed_index(k, listed, 1);
        let nl = nl as usize;
        let made_t = (0..nl).map(|l| made[(k * nl + l) * 2]).sum::<f64>();
        let made_s = (0..nl).map(|l| made[(k * nl + l) * 2 + 1]).sum::<f64>();
        let (how, weight) = if made_t == 0.0 && made_s == 0.0 {
            (0.0, 0.0)
        } else {
            let (nodes, block) = (k * NN..(k + 1) * NN, k * NN * nl..(k + 1) * NN * nl);
            let (shaped, weight) = taken_back_weight(
                &eta[nodes.clone()],
                &bed[nodes.clone()],
                &mass[nodes],
                ElementReference {
                    density: &density[block.clone()],
                    stratification: &stratification[block.clone()],
                    residual: &residual[block],
                },
                &d_sigma[..nl],
                min_column_depth,
            );
            (if shaped { 1.0 } else { 2.0 }, weight)
        };
        // SAFETY: thread k alone writes element k's totals.
        unsafe {
            *totals.get_unchecked_mut(k * 4) = made_t;
            *totals.get_unchecked_mut(k * 4 + 1) = made_s;
            *totals.get_unchecked_mut(k * 4 + 2) = weight;
            *totals.get_unchecked_mut(k * 4 + 3) = how;
        }
    }

    /// `add_reference_advection`'s correction, one thread per element and
    /// level: the element's tracer error taken back as a displacement of
    /// its stratification, `−H_z Γ g R/N` (`g = 1` uniform) in every column
    /// that is not thin; then, if `volume_source` is not empty and the
    /// element is not pooling, the water no transport carried at T's and
    /// S's own values (`LayerTransport::add_volume_sources`, after the
    /// reference's advection as on the CPU; `pooled_sources` adds the
    /// pooling elements').
    #[kernel]
    pub fn reference_correction(
        nl: u32,
        n: u32,
        listed: &[u32],
        min_column_depth: f64,
        kinds: &[u32],
        eta: &[f64],
        bed: &[f64],
        stratification: &[f64],
        residual: &[f64],
        d_sigma: &[f64],
        totals: &[f64],
        volume_source: &[f64],
        temp: &[f64],
        salt: &[f64],
        mut rhs_t: DisjointSlice<f64>,
        mut rhs_s: DisjointSlice<f64>,
    ) {
        let t = thread::index_1d().get();
        if t >= n as usize {
            return;
        }
        let nl = nl as usize;
        let t = listed_index(t, listed, nl);
        let (k, l) = (t / nl, t % nl);
        let (made_t, made_s, weight, how) = (
            totals[k * 4],
            totals[k * 4 + 1],
            totals[k * 4 + 2],
            totals[k * 4 + 3],
        );
        // None taken back as the CPU returns early (a NaN weight is taken)
        let none_taken = how == 0.0 || weight <= 0.0;
        let sources = !volume_source.is_empty() && kinds[k] & POOLING == 0;
        let ds = d_sigma[l];
        // SAFETY: thread (k, l) alone writes level l of element k's nodes.
        unsafe {
            #[unroll]
            for i in 0..NN {
                let c = k * NN + i;
                let at = c * nl + l;
                let rt = rhs_t.get_unchecked_mut(at);
                let rs = rhs_s.get_unchecked_mut(at);
                let depth = eta[c] - bed[c];
                if !none_taken && depth >= min_column_depth {
                    let share = depth / weight;
                    let gamma = stratification[at].max(0.0);
                    let shape = if how == 1.0 { residual[at] } else { 1.0 };
                    let taken = share * made_t;
                    *rt -= taken * ds * gamma * shape;
                    let taken = share * made_s;
                    *rs -= taken * ds * gamma * shape;
                }
                if sources {
                    let s = volume_source[c];
                    *rt += ds * s * temp[at];
                    *rs += ds * s * salt[at];
                }
            }
        }
    }
}

// =============================================================================
// Host side
// =============================================================================

/// A reference profile's samples on the device (`ReferenceProfileView`'s
/// slices).
pub(crate) struct ProfileDevice {
    pub(crate) heights: DeviceBuffer<f64>,
    pub(crate) temp: DeviceBuffer<f64>,
    pub(crate) salt: DeviceBuffer<f64>,
    /// `[dT/dz, dS/dz]` if cubic, else empty
    pub(crate) slopes: [DeviceBuffer<f64>; 2],
    pub(crate) inverse_spacing: Option<f64>,
    pub(crate) inverse_widths: DeviceBuffer<f64>,
}

impl ProfileDevice {
    pub(crate) fn upload(
        gpu: &Gpu,
        profile: &TracerReferenceProfile,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let stream = &gpu.stream;
        let up = |v: &[f64]| DeviceBuffer::from_host(stream, v);
        let view = profile.view();
        Ok(Self {
            heights: up(view.heights)?,
            temp: up(view.temp)?,
            salt: up(view.salt)?,
            slopes: match view.slopes {
                Some([t, s]) => [up(t)?, up(s)?],
                None => [
                    DeviceBuffer::zeroed(stream, 0)?,
                    DeviceBuffer::zeroed(stream, 0)?,
                ],
            },
            inverse_spacing: view.inverse_spacing,
            inverse_widths: up(view.inverse_widths)?,
        })
    }
}

/// The reference stratification at a stage's levels on the device (dgcom's
/// `ReferenceFields`), `[element][node][level]` but the displacements.
pub struct ReferenceFieldsDevice {
    /// `T̄`, `S̄` at the layer centres
    pub tracers: [DeviceBuffer<f64>; 2],
    /// Their gradients over each layer
    pub gradients: [DeviceBuffer<f64>; 2],
    /// `ρ̄`
    pub density: DeviceBuffer<f64>,
    /// `Γ`
    pub stratification: DeviceBuffer<f64>,
    /// `Γ⁺`'s residual about each column's line in `z`
    pub residual: DeviceBuffer<f64>,
    /// `κ` of every element
    pub displacement: DeviceBuffer<f64>,
    /// The `η` every column was last filled at (NaN before the first)
    filled_at: DeviceBuffer<f64>,
}

/// The 3D momentum terms on the device that do not move with the layer
/// fluxes (the baroclinic pressure gradient and Coriolis), and the
/// reference's advection.
pub struct Baroclinic3D {
    gpu: Arc<Gpu>,
    /// `−g/ρ₀`
    scale: f64,
    rho0: f64,
    min_column_depth: f64,
    /// `Hydrostatic3D::subcell_depth`
    subcell_depth: f64,
    /// The volume term's pairs at equal heights
    /// (`PressureGradientForm::EqualHeights`), else along the σ-levels
    routed: bool,
    /// Minimum active elements for one thread per element in
    /// `reference_routes`. The transport gate exercises both layouts.
    pub(crate) route_element_min: usize,
    /// With the pairs at equal heights: a shore element's own interfaces
    /// too (`ReferenceFields::shore_routes`: the depth-mean force and the
    /// 2D mass flux's head there along the routes; the transport's
    /// `Transport3D::shore_routes` is set with it)
    pub shore_routes: bool,
    /// Keep the 2D pairs on deep lines of shore elements, including in
    /// the depth-mean force and its step bound.
    pub shallow_lines: bool,
    /// One over each tracer's `ReferenceFields::chord_floor` (the
    /// reference's range times `CHORD_FLOOR`; infinite for none)
    inverse_chord_floor: [f64; 2],
    /// The linear equation of state: ρ₀, T₀, S₀, α, β
    eos: DeviceBuffer<f64>,
    profile: Option<ProfileDevice>,
    /// The reference at the levels of the last [`Self::reference`]
    pub fields: Option<ReferenceFieldsDevice>,
    inverse_d_sigma: DeviceBuffer<f64>,
    /// `f` at every node
    coriolis: DeviceBuffer<f64>,
    /// A balanced reference state's correction (`BalancedReference`)
    balanced: Option<[DeviceBuffer<f64>; 2]>,
    /// Every column's pressure at its levels
    at_level: DeviceBuffer<f64>,
    /// The subcell interfaces' column sums of the pressure differences
    pub(crate) sub_mean: DeviceBuffer<f64>,
    /// The pressure differences they are the sums of, `[interface][level]`
    pub(crate) sub_dp: DeviceBuffer<f64>,
    /// The barotropic flux through a shore element's subcell interfaces
    /// that the depth-mean force is the adjoint of (`ReferenceFields::shore`)
    shore: ShorePairing,
    /// With `ShorePairing::InterfaceDepths` about a reference: each side's
    /// share `h*/D` at every subcell interface (`k·NSUB + slot`), of the
    /// free surface of the last [`Self::interface_shares`]; else empty
    sub_share: DeviceBuffer<[f64; 2]>,
    /// What the reference's edges make of T and S, per element and level
    made: DeviceBuffer<f64>,
    totals: DeviceBuffer<f64>,
    /// With the pairs at equal heights: the routes' climbs up every
    /// column's σ-surfaces, per unit area (`[column][level]`); else empty
    climbs: DeviceBuffer<f64>,
    none: DeviceBuffer<f64>,
    /// Every element, as a list
    none_u32: DeviceBuffer<u32>,
}

/// What [`Baroclinic3D::new`] takes of a 3D physics module besides the mesh.
pub struct BaroclinicSetup<'a> {
    pub coriolis: &'a CoriolisSource2D,
    pub eos: LinearEOS,
    /// The reference stratification, if any (`Hydrostatic3D`'s active one)
    pub profile: Option<&'a TracerReferenceProfile>,
    /// A balanced reference state, if any
    pub balanced: Option<&'a BalancedReference>,
    pub g: f64,
    pub rho0: f64,
    pub min_column_depth: f64,
    /// `Hydrostatic3D::subcell_depth`: an element with a column shallower
    /// than this is on the 2D kernel's subcells
    pub subcell_depth: f64,
    /// How the volume term differences a pair's pressures
    /// (`Hydrostatic3D::pressure_gradient_in_use`): the σ-pairs, or the
    /// pairs at equal heights (about a reference)
    pub form: PressureGradientForm,
    /// `Hydrostatic3D::shore_pairing`: the columns' transports, or with the
    /// first-order shore flux the interfaces' depths
    pub shore: ShorePairing,
}

impl Baroclinic3D {
    pub fn new(
        gpu: &Arc<Gpu>,
        statics: &Statics3D,
        mesh: &Mesh2D,
        ops: &DGOperators2D,
        sigma: &SigmaGrid,
        setup: BaroclinicSetup,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let stream = &gpu.stream;
        let up = |v: &[f64]| DeviceBuffer::from_host(stream, v);
        let (ne, nl) = (statics.n_elements, statics.n_levels);
        let n = ne * NN * nl;
        let zeros = |n: usize| DeviceBuffer::<f64>::zeroed(stream, n);
        let eos = setup.eos;
        let routed = match setup.form {
            PressureGradientForm::SigmaPairs => false,
            PressureGradientForm::EqualHeights if setup.profile.is_some() => true,
            PressureGradientForm::EqualHeights => {
                return Err("the pairs at equal heights are about a reference".into());
            }
            PressureGradientForm::ConstantDepth => {
                return Err("the constant-depth pressure gradient has no device form".into());
            }
        };
        let profile = match setup.profile {
            Some(profile) => Some(ProfileDevice::upload(gpu, profile)?),
            None => None,
        };
        let fields = match setup.profile {
            Some(_) => Some(ReferenceFieldsDevice {
                tracers: [zeros(n)?, zeros(n)?],
                gradients: [zeros(n)?, zeros(n)?],
                density: zeros(n)?,
                stratification: zeros(n)?,
                residual: zeros(n)?,
                displacement: zeros(ne)?,
                filled_at: up(&vec![f64::NAN; ne * NN])?,
            }),
            None => None,
        };
        let mut inverse_d_sigma = vec![0.0; nl];
        inverse_layer_thicknesses(sigma.sigma_w(), &mut inverse_d_sigma);
        // f at every node, as `apply_coriolis_3d` takes it
        let mut f = Vec::with_capacity(ne * NN);
        for k in 0..ne {
            let ki = ElementIndex::new(k);
            for i in 0..NN {
                let [_x, y] = mesh.reference_to_physical(ki, ops.nodes_r[i], ops.nodes_s[i]);
                f.push(setup.coriolis.f_at(y));
            }
        }
        let balanced = match setup.balanced {
            Some(b) => Some([up(&b.correction[0])?, up(&b.correction[1])?]),
            None => None,
        };
        Ok(Self {
            gpu: gpu.clone(),
            scale: -setup.g / setup.rho0,
            rho0: setup.rho0,
            min_column_depth: setup.min_column_depth,
            subcell_depth: setup.subcell_depth,
            routed,
            // Two blocks per SM, as in Gpu::spread. Smaller launches use
            // the column layout, including short lists of local steps.
            route_element_min: (2 * COLUMN_BLOCK * gpu.sms) as usize,
            shore_routes: false,
            shallow_lines: false,
            inverse_chord_floor: match setup.profile {
                Some(profile) => profile
                    .view()
                    .ranges()
                    .map(|range| match CHORD_FLOOR * range {
                        floor if floor > 0.0 => 1.0 / floor,
                        _ => f64::INFINITY,
                    }),
                None => [f64::INFINITY; 2],
            },
            eos: up(&[eos.rho0, eos.t0, eos.s0, eos.alpha, eos.beta])?,
            profile,
            fields,
            inverse_d_sigma: up(&inverse_d_sigma)?,
            coriolis: up(&f)?,
            balanced,
            at_level: zeros(n)?,
            sub_mean: zeros(ne * NSUB)?,
            sub_dp: zeros(ne * NSUB * sigma.n_levels())?,
            shore: setup.shore,
            sub_share: DeviceBuffer::zeroed(
                stream,
                match setup.shore {
                    ShorePairing::InterfaceDepths { .. } if setup.profile.is_some() => ne * NSUB,
                    _ => 0,
                },
            )?,
            made: zeros(ne * nl * 2)?,
            totals: zeros(ne * 4)?,
            climbs: zeros(if routed { n } else { 0 })?,
            none: zeros(0)?,
            none_u32: DeviceBuffer::zeroed(stream, 0)?,
        })
    }

    /// The reference at the levels of `eta` (the columns whose `η` moved)
    /// and every element's displacement about it from the density `rho`
    /// (`ReferenceFields::fill`, `ReferenceFields::set_displacements`);
    /// nothing without a reference. Before [`Self::momentum`] and
    /// [`Self::advect_reference`] of a state.
    pub fn reference(
        &mut self,
        statics: &Statics3D,
        eta: &DeviceBuffer<f64>,
        rho: &DeviceBuffer<f64>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.reference_on(statics, eta, rho, On::ALL)
    }

    /// [`Self::reference`] at the columns of the elements of `on` (a pass's
    /// elements with their neighbours, whose columns its faces read); the
    /// others keep what they were last filled with.
    pub fn reference_on(
        &mut self,
        statics: &Statics3D,
        eta: &DeviceBuffer<f64>,
        rho: &DeviceBuffer<f64>,
        on: On<'_>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let (Some(profile), Some(fields)) = (&self.profile, &mut self.fields) else {
            return Ok(());
        };
        let listed = on.listed(&self.none_u32);
        let n_listed = on.count(statics.n_elements);
        let gpu = &self.gpu;
        let (m, st) = (&gpu.module_baroclinic, &gpu.stream);
        let s = statics;
        let nl = s.n_levels as u32;
        let n_columns = n_listed * NN;
        let ReferenceFieldsDevice {
            tracers: [temp, salt],
            gradients: [gradient_t, gradient_s],
            density,
            stratification,
            residual,
            displacement,
            filled_at,
        } = fields;
        // SAFETY: every buffer is sized for this mesh and these levels
        // (`Statics3D::upload`, `Self::new`, the caller's state); no output
        // is an input.
        unsafe {
            m.reference_fields(
                st,
                launch(n_columns, COLUMN_BLOCK),
                nl,
                n_columns as u32,
                listed,
                &profile.heights,
                &profile.temp,
                &profile.salt,
                &profile.slopes[0],
                &profile.slopes[1],
                u32::from(profile.inverse_spacing.is_some()),
                profile.inverse_spacing.unwrap_or(0.0),
                &profile.inverse_widths,
                &self.eos,
                eta,
                &s.bed,
                &s.sigma_rho,
                &s.sigma_w,
                &s.d_sigma,
                &self.inverse_d_sigma,
                filled_at,
                temp,
                salt,
                gradient_t,
                gradient_s,
                density,
                stratification,
                residual,
            )?;
            m.displacements(
                st,
                launch(n_listed, COLUMN_BLOCK),
                nl,
                n_listed as u32,
                listed,
                self.min_column_depth,
                eta,
                &s.bed,
                &s.mass,
                rho,
                density,
                stratification,
                residual,
                &s.d_sigma,
                displacement,
            )?;
        }
        Ok(())
    }

    /// `compute_momentum_rhs_3d` of the state `(eta, rho, u, v)`: `rhs_u`,
    /// `rhs_v` overwritten with the baroclinic pressure gradient (σ-pairs,
    /// about the reference of the last [`Self::reference`] if any, else
    /// about ρ₀), the balanced reference's correction and Coriolis, on the
    /// elements of `on` (the columns' pressures of every element).
    pub fn momentum(
        &mut self,
        statics: &Statics3D,
        eta: &DeviceBuffer<f64>,
        rho: &DeviceBuffer<f64>,
        u: &DeviceBuffer<f64>,
        v: &DeviceBuffer<f64>,
        rhs_u: &mut DeviceBuffer<f64>,
        rhs_v: &mut DeviceBuffer<f64>,
        on: On<'_>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.pressures(statics, eta, rho, on.halo())?;
        self.gradient(statics, eta, rho, u, v, rhs_u, rhs_v, on)
    }

    /// The head of the barotropic pass's mass flux (dgcom's `MassFluxHead`,
    /// which `compute_pressure_gradient` writes at a step's slow state) of
    /// the state `(eta, rho)`, after [`Self::pressures`] of every element
    /// of it: the depth means of the pressure differences the force takes
    /// across the faces between elements and, about a reference, across the
    /// subcell interfaces of the elements on the subcells, over `ρ₀`, into
    /// `heads` (the 2D module's, `GpuSWE2D::heads`).
    pub fn mass_flux_heads(
        &self,
        statics: &Statics3D,
        eta: &DeviceBuffer<f64>,
        rho: &DeviceBuffer<f64>,
        heads: &mut Heads,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let gpu = &self.gpu;
        let (m, st) = (&gpu.module_baroclinic, &gpu.stream);
        let s = statics;
        let [density, stratification, _] = self.reference_buffers();
        let (n_faces, n_sub) = (s.n_elements * 4 * N1, s.n_elements * NSUB);
        // SAFETY: as in `reference`; `heads` holds a value per face node
        // and per subcell interface, none of the inputs.
        unsafe {
            m.face_heads(
                st,
                launch(n_faces, COLUMN_BLOCK),
                s.n_levels as u32,
                n_faces as u32,
                self.min_column_depth,
                self.rho0,
                self.rho0,
                eta,
                &s.bed,
                rho,
                density,
                stratification,
                &self.at_level,
                &s.sigma_rho,
                &s.d_sigma,
                &s.across,
                &mut heads.faces,
            )?;
            m.subcell_heads(
                st,
                launch(n_sub, COLUMN_BLOCK),
                n_sub as u32,
                self.min_column_depth,
                self.subcell_depth,
                self.rho0,
                eta,
                &s.bed,
                &self.sub_mean,
                &mut heads.subcells,
            )?;
        }
        Ok(())
    }

    /// The (element, node, level) arrays the reference's fields, or empty
    /// buffers without one.
    fn reference_buffers(&self) -> [&DeviceBuffer<f64>; 3] {
        match &self.fields {
            Some(f) => [&f.density, &f.stratification, &f.displacement],
            None => [&self.none; 3],
        }
    }

    /// [`Self::momentum`]'s first part: every column's pressure at its
    /// levels, and the subcell interfaces' differences and column sums.
    pub(crate) fn pressures(
        &mut self,
        statics: &Statics3D,
        eta: &DeviceBuffer<f64>,
        rho: &DeviceBuffer<f64>,
        on: On<'_>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let gpu = self.gpu.clone();
        let (m, st) = (&gpu.module_baroclinic, &gpu.stream);
        let s = statics;
        let nl = s.n_levels as u32;
        // The columns of `on`'s elements (a pass's with their neighbours)
        let n_columns = on.count(s.n_elements) * NN;
        let (density, stratification, displacement) = match &self.fields {
            Some(f) => (&f.density, &f.stratification, &f.displacement),
            None => (&self.none, &self.none, &self.none),
        };
        // SAFETY: as in `reference`; the outputs are none of the inputs.
        unsafe {
            m.column_pressures(
                st,
                launch(n_columns, COLUMN_BLOCK),
                nl,
                n_columns as u32,
                on.listed(&self.none_u32),
                self.rho0,
                eta,
                &s.bed,
                rho,
                density,
                stratification,
                displacement,
                &s.sigma_rho,
                &s.d_sigma,
                &mut self.at_level,
            )?;
            let n_sub = s.n_elements * NSUB;
            m.subcell_differences(
                st,
                launch(n_sub, COLUMN_BLOCK),
                nl,
                n_sub as u32,
                u32::from(self.routed && self.shore_routes),
                self.min_column_depth,
                self.subcell_depth,
                self.rho0,
                eta,
                &s.bed,
                rho,
                density,
                stratification,
                displacement,
                &self.at_level,
                &s.sigma_rho,
                &s.d_sigma,
                &mut self.sub_dp,
                &mut self.sub_mean,
            )?;
        }
        self.interface_shares(statics, eta)
    }

    /// With the first-order shore flux about a reference
    /// (`ShorePairing::InterfaceDepths`): each side's share `h*/D` at the
    /// subcell interfaces of the shore elements, at the free surface `eta`
    /// (the `interface_shares` kernel), for [`Self::gradient`] and the
    /// step's bound of that surface ([`Self::shares`]). Nothing otherwise.
    pub(crate) fn interface_shares(
        &mut self,
        statics: &Statics3D,
        eta: &DeviceBuffer<f64>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let ShorePairing::InterfaceDepths { h_min } = self.shore else {
            return Ok(());
        };
        if self.sub_share.is_empty() {
            return Ok(());
        }
        let gpu = self.gpu.clone();
        let (m, st) = (&gpu.module_baroclinic, &gpu.stream);
        let s = statics;
        let n = s.n_elements * 2 * N1;
        // SAFETY: every buffer is sized for this mesh (`Statics3D::upload`,
        // `Self::new`); the shares are none of the inputs.
        unsafe {
            m.interface_shares(
                st,
                launch(n, COLUMN_BLOCK),
                n as u32,
                h_min,
                self.min_column_depth,
                self.subcell_depth,
                eta,
                &s.bed,
                &s.w,
                &s.xi,
                &s.outer,
                &s.outer_distance,
                &mut self.sub_share,
            )?;
        }
        Ok(())
    }

    /// The shares of the last [`Self::interface_shares`]; empty without the
    /// first-order shore flux (a kernel then takes one for every side).
    pub(crate) fn shares(&self) -> &DeviceBuffer<[f64; 2]> {
        &self.sub_share
    }

    /// Empty when every line in a shore element takes the subcells.
    pub(crate) fn line_affine<'a>(&'a self, s: &'a Statics3D) -> &'a DeviceBuffer<u32> {
        if self.shallow_lines {
            &s.affine
        } else {
            &self.none_u32
        }
    }

    /// [`Self::momentum`]'s second part, after [`Self::pressures`]: the
    /// force and Coriolis into `rhs_u`, `rhs_v`.
    pub(crate) fn gradient(
        &self,
        statics: &Statics3D,
        eta: &DeviceBuffer<f64>,
        rho: &DeviceBuffer<f64>,
        u: &DeviceBuffer<f64>,
        v: &DeviceBuffer<f64>,
        rhs_u: &mut DeviceBuffer<f64>,
        rhs_v: &mut DeviceBuffer<f64>,
        on: On<'_>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let gpu = &self.gpu;
        let (m, st) = (&gpu.module_baroclinic, &gpu.stream);
        let s = statics;
        let nl = s.n_levels as u32;
        let [density, stratification, displacement] = self.reference_buffers();
        let none = &self.none;
        let (balanced_x, balanced_y) = match &self.balanced {
            Some([x, y]) => (x, y),
            None => (none, none),
        };
        // SAFETY: as in `reference`; `rhs_u`, `rhs_v` are none of the inputs.
        unsafe {
            let n = on.count(s.n_elements) * s.n_levels;
            m.pressure_gradient(
                st,
                launch(n, LEVEL_BLOCK),
                nl,
                n as u32,
                on.listed(&self.none_u32),
                self.min_column_depth,
                self.subcell_depth,
                u32::from(self.routed),
                self.scale,
                self.rho0,
                eta,
                &s.bed,
                rho,
                density,
                stratification,
                displacement,
                &self.at_level,
                &s.sigma_rho,
                &s.averaged,
                self.line_affine(s),
                &s.contra,
                &s.jinv,
                &s.dr,
                &s.ds,
                &s.mass,
                &s.w,
                &s.sub_metric,
                &s.fnode,
                &s.across,
                &s.lift,
                &self.sub_dp,
                &self.sub_mean,
                &self.sub_share,
                balanced_x,
                balanced_y,
                &self.coriolis,
                u,
                v,
                rhs_u,
                rhs_v,
            )?;
        }
        Ok(())
    }

    /// `add_reference_advection` of T and S (`temp`, `salt`) by `transport`'s
    /// layer transports, at the levels of `eta` (the reference of the last
    /// [`Self::reference`]), added to `rhs_t`, `rhs_s` after their advection
    /// (`Transport3D::advect` without sources); with `sources` then the water
    /// no transport carried, as `Transport3D::advect` adds it with them.
    /// Nothing but the sources without a reference.
    pub fn advect_reference(
        &mut self,
        transport: &Transport3D,
        eta: &DeviceBuffer<f64>,
        temp: &DeviceBuffer<f64>,
        salt: &DeviceBuffer<f64>,
        rhs_t: &mut DeviceBuffer<f64>,
        rhs_s: &mut DeviceBuffer<f64>,
        sources: bool,
        on: On<'_>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let gpu = self.gpu.clone();
        let (m, st) = (&gpu.module_baroclinic, &gpu.stream);
        let s = transport.statics();
        let nl = s.n_levels as u32;
        let n_listed = on.count(s.n_elements);
        let n = n_listed * s.n_levels;
        let listed = on.listed(&self.none_u32);
        let Some(fields) = &self.fields else {
            assert!(
                !sources,
                "without a reference `Transport3D::advect` adds the sources"
            );
            return Ok(());
        };
        // The tracers' transport and the force take the pairs the same way
        assert_eq!(
            transport.routes().is_some(),
            self.routed,
            "the pairs at equal heights: the transport's and the pressure gradient's"
        );
        let shore = u32::from(self.routed && transport.shore_routes);
        // SAFETY: as in `reference`; `rhs_t`, `rhs_s` are none of the
        // inputs.
        unsafe {
            if self.routed {
                let whole = n_listed >= self.route_element_min;
                let threads = if whole { n_listed } else { n_listed * NN };
                m.reference_routes(
                    st,
                    launch(threads, COLUMN_BLOCK),
                    nl,
                    threads as u32,
                    u32::from(whole),
                    listed,
                    shore,
                    self.min_column_depth,
                    self.inverse_chord_floor[0],
                    self.inverse_chord_floor[1],
                    &transport.kinds,
                    &s.averaged,
                    &s.contra,
                    &s.jinv,
                    &s.dr,
                    &s.ds,
                    &s.mass,
                    &s.w,
                    eta,
                    &s.bed,
                    &s.sigma_rho,
                    &transport.hu,
                    &transport.hv,
                    &transport.subcell,
                    &fields.tracers[0],
                    &fields.tracers[1],
                    &fields.gradients[0],
                    &fields.gradients[1],
                    temp,
                    salt,
                    &mut *rhs_t,
                    &mut *rhs_s,
                    &mut self.climbs,
                )?;
            }
            m.reference_edges(
                st,
                launch(n, LEVEL_BLOCK),
                nl,
                n as u32,
                listed,
                shore,
                self.min_column_depth,
                self.inverse_chord_floor[0],
                self.inverse_chord_floor[1],
                &transport.kinds,
                &s.averaged,
                &s.contra,
                &s.jinv,
                &s.dr,
                &s.ds,
                &s.mass,
                &s.w,
                eta,
                &s.bed,
                &s.sigma_rho,
                &transport.hu,
                &transport.hv,
                &transport.subcell,
                &transport.omega,
                &self.climbs,
                &fields.tracers[0],
                &fields.tracers[1],
                &fields.gradients[0],
                &fields.gradients[1],
                temp,
                salt,
                &mut *rhs_t,
                &mut *rhs_s,
                &mut self.made,
            )?;
            m.reference_totals(
                st,
                launch(n_listed, COLUMN_BLOCK),
                nl,
                n_listed as u32,
                listed,
                self.min_column_depth,
                eta,
                &s.bed,
                &s.mass,
                &fields.density,
                &fields.stratification,
                &fields.residual,
                &s.d_sigma,
                &self.made,
                &mut self.totals,
            )?;
            m.reference_correction(
                st,
                launch(n, LEVEL_BLOCK),
                nl,
                n as u32,
                listed,
                self.min_column_depth,
                &transport.kinds,
                eta,
                &s.bed,
                &fields.stratification,
                &fields.residual,
                &s.d_sigma,
                &self.totals,
                if sources {
                    &transport.volume_source
                } else {
                    &self.none
                },
                temp,
                salt,
                &mut *rhs_t,
                &mut *rhs_s,
            )?;
        }
        if sources {
            transport.pooled_sources(rhs_t, temp, false)?;
            transport.pooled_sources(rhs_s, salt, false)?;
        }
        Ok(())
    }
}
