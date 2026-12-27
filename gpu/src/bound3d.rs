//! The 3D step's bound on the GPU (P2.7 Phase 4.5e, `notes/gpu.md`):
//! dgcom's `Hydrostatic3D::time_step_limits` of a device state, so a run
//! needs no copy of the state on the host to take its next step.
//!
//! Each element's rates are dgcom's own functions, called by a thread per
//! element: the advective and vertical ones of its columns
//! (`element_column_rates`, with `math::hypot` for the speeds: the same bits
//! everywhere) and the bound on its sloping levels' frequency
//! (`sloping_level_rate_of` over [`DeviceElement`], the element's view of
//! [`Statics3D`]'s tables). The elements whose bound comes near the step the
//! others allow have their frequency measured (`sloping_level_frequency_of`,
//! a power iteration): they are listed on the device and taken by a fixed
//! grid of warps, a warp an element and a lane a level, every sum over the
//! element's values gathered from the lanes in the CPU's order
//! (`warp_frequency`; at most 32 levels). With the pairs at equal heights the
//! frequency is the routes' own, dgcom's `route_frequency_of` called by a
//! thread per listed element through a scratch in global memory
//! (`route_frequencies`). The static bounds (Coriolis, a viscosity without Smagorinsky) are the host's,
//! once; Smagorinsky's largest viscosity of every element is the device's
//! viscosity module's (`Viscosity3D::largest`). Every per-element step comes
//! to the host, which takes the smallest with its element in the CPU's order
//! (`TimeStepLimit::min`: exact in any order) and the step from them
//! (`TimeStepLimits::step`). So a build without multiply–add contraction
//! (`--no-fmad`) gives the CPU's bits (`bound3d` gate in `step3d.rs`).

// As `three_d.rs`: the device loops index arrays by the loop variable.
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use std::sync::Arc;

use cuda_core::DeviceBuffer;
use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
use cuda_device::{DisjointSlice, device, kernel, thread, warp};
use cuda_host::cuda_module;
use dgcom::boundary::SWEBoundaryCondition2D;
use dgcom::physics::{
    ColumnState, GlsMixing, Hydrostatic3D, LinearEOS, PhysicsModule, SWEPhysics2D, TimeStepLimit,
    TimeStepLimits, element_column_rates, inverse_length, sloping_level_limit,
    sloping_level_step_unmeasured, slow_forcing_limit,
};
use dgcom::solver::SWESolution2D;
use dgcom::solver::rhs::PressureGradientForm;
use dgcom::solver::rhs::baroclinic::{
    ElementReference, SlopingElement, has_residual, route_frequency_of, sloping_level_rate_of,
};
use dgcom::solver::rhs::subcells::{deep_lines, line_node, subcell_slot};
use dgcom::solver::rhs::{viscous_dt, viscous_metric};
use dgcom::time::SspScheme;
use dgcom::types::ElementIndex;

use crate::baroclinic::{Baroclinic3D, ReferenceFieldsDevice, line_metric_sum, pair_at};
use crate::hooks::State3D;
use crate::swe2d::{Gpu, N1, NN};
use crate::three_d::{COLUMN_BLOCK, NSUB, Statics3D, launch};
use crate::viscosity::Viscosity3D;

/// Warps of the frequencies' grid: each takes every this many'th listed
/// element.
const FREQUENCY_WARPS: usize = 256;

/// The lanes of a warp: a measured element's levels, one each, so at most
/// this many.
pub const LANES: usize = 32;

/// Threads of the routes' frequencies' grid: each takes every this many'th
/// listed element, with scratch for one.
const ROUTE_THREADS: usize = 512;

/// `route_frequency_of`'s scratch: numbers per node and level.
const ROUTE_SCRATCH: usize = 8;

/// The pairs `(i, j)`, `i < j`, of an element's nodes: two a lane at most,
/// a bit each of a `u64`.
const PAIRS: usize = NN * (NN - 1) / 2;
const _: () = assert!(PAIRS <= 2 * LANES && PAIRS <= 64);

/// Element `k` as dgcom's sloping-level bounds read it, from [`Statics3D`]'s
/// tables and the state's free surface.
pub struct DeviceElement<'a> {
    pub k: usize,
    pub averaged: bool,
    pub eta: &'a [f64],
    pub bed: &'a [f64],
    pub mass: &'a [f64],
    pub contra: &'a [[f64; 4]],
    pub jinv: &'a [f64],
    pub dr: &'a [f64],
    pub ds: &'a [f64],
    pub weights: &'a [f64],
    pub sub_metric: &'a [[f64; 2]],
    /// On the 2D kernel's subcells (`SlopingElement::on_subcells`)
    pub subcells: bool,
    /// Lines of a shore element on the 2D pairs, and their metric form.
    pub deep: u32,
    pub affine: bool,
    /// Each side's share `h*/D` of its column's depth at every subcell
    /// interface (`k·NSUB + slot`; `Baroclinic3D::interface_shares` of this
    /// free surface: the first-order shore flux), or empty: one
    /// (`SlopingElement::interface_shares`)
    pub shares: &'a [[f64; 2]],
}

impl SlopingElement for DeviceElement<'_> {
    #[inline(always)]
    fn on_subcells(&self) -> bool {
        self.subcells
    }

    #[inline(always)]
    fn deep_lines(&self) -> u32 {
        self.deep
    }

    #[inline(always)]
    fn pair_through(&self, dir: usize, at: usize, a: usize, b: usize) -> (f64, f64) {
        let i = line_node(N1, dir, at, a);
        let j = line_node(N1, dir, at, b);
        let (x, y) = line_metric_sum(self.k, dir, i, j, self.affine, self.contra);
        // D_1d is the first r-line's D_r.
        let through = self.weights[a] * self.dr[a * NN + b];
        (through * 0.5 * x, through * 0.5 * y)
    }

    #[inline(always)]
    fn n_nodes(&self) -> usize {
        NN
    }

    #[inline(always)]
    fn n_1d(&self) -> usize {
        N1
    }

    #[inline(always)]
    fn eta(&self, i: usize) -> f64 {
        self.eta[self.k * NN + i]
    }

    #[inline(always)]
    fn bed(&self, i: usize) -> f64 {
        self.bed[self.k * NN + i]
    }

    #[inline(always)]
    fn node_mass(&self, i: usize) -> f64 {
        self.mass[self.k * NN + i]
    }

    #[inline(always)]
    fn pair(&self, i: usize, j: usize) -> [(f64, f64); 2] {
        pair_at(
            self.k,
            i,
            j,
            self.averaged,
            self.contra,
            self.jinv,
            self.dr,
            self.ds,
        )
    }

    #[inline(always)]
    fn apart(&self, a: usize, b: usize) -> bool {
        self.dr[a * NN + b] == 0.0 && self.ds[a * NN + b] == 0.0
    }

    #[inline(always)]
    fn weight_1d(&self, at: usize) -> f64 {
        self.weights[at]
    }

    /// `CpuElement`'s `carried / depth` of the interface's two nodes, which
    /// `Baroclinic3D::interface_shares` tabled.
    #[inline(always)]
    fn interface_shares(&self, dir: usize, at: usize, a: usize) -> [f64; 2] {
        if self.shares.is_empty() {
            [1.0, 1.0]
        } else {
            self.shares[self.k * NSUB + subcell_slot(N1, dir, at, a)]
        }
    }

    /// `Statics3D::sub_metric` holds `telescoped_interfaces` of each line's
    /// `line_metric`, as `CpuElement` computes them.
    #[inline(always)]
    fn line_interfaces(&self, dir: usize, at: usize, out: &mut [(f64, f64)]) {
        for a in 0..N1 - 1 {
            let m = self.sub_metric[self.k * NSUB + subcell_slot(N1, dir, at, a)];
            out[a + 1] = (m[0], m[1]);
        }
    }
}

// =============================================================================
// Kernels
// =============================================================================

#[cuda_module]
pub mod kernels_bound {
    use super::*;

    /// Every element's advective step `cfl / wave / order_factor`, its
    /// vertical one `1 / vertical` (`element_column_rates`) and the bound on
    /// its sloping levels' frequency (`sloping_level_rate_of` about the
    /// reference's `stratification`; zero without one: `stratification`
    /// empty), one thread per element (`Hydrostatic3D::element_rates`). The
    /// vertical rate is at least the columns' `net_vertical` (`[column]`,
    /// or empty: the water of the tracers' vertical scheme with the routes'
    /// climbs in it, `Transport3D::net_vertical_rates`). A shore element's
    /// bound takes the interfaces' shares `sub_share` of this free surface
    /// (`Baroclinic3D::interface_shares`; empty: the columns' transports).
    #[kernel]
    pub fn bound_rates(
        ne: u32,
        nl: u32,
        cfl: f64,
        order_factor: f64,
        slow_limit: f64,
        g: f64,
        rho0: f64,
        buoyancy: f64,
        min_column_depth: f64,
        subcell_depth: f64,
        eta: &[f64],
        u: &[f64],
        v: &[f64],
        w: &[f64],
        rho: &[f64],
        inverse_lengths: &[f64],
        bed: &[f64],
        mass: &[f64],
        averaged: &[u32],
        line_affine: &[u32],
        contra: &[[f64; 4]],
        jinv: &[f64],
        dr: &[f64],
        ds: &[f64],
        weights: &[f64],
        sub_metric: &[[f64; 2]],
        sub_share: &[[f64; 2]],
        sigma_rho: &[f64],
        d_sigma: &[f64],
        stratification: &[f64],
        net_vertical: &[f64],
        mut advection: DisjointSlice<f64>,
        mut vertical: DisjointSlice<f64>,
        mut sloping: DisjointSlice<f64>,
        mut slow_forcing: DisjointSlice<f64>,
    ) {
        let k = thread::index_1d().get();
        if k >= ne as usize {
            return;
        }
        let nl = nl as usize;
        let (sigma_rho, d_sigma) = (&sigma_rho[..nl], &d_sigma[..nl]);
        let column = |i: usize| {
            let idx = k * NN + i;
            // `Hydrostatic3D::is_thin`
            if eta[idx] - bed[idx] < min_column_depth {
                return None;
            }
            let layers = idx * nl..(idx + 1) * nl;
            Some(ColumnState {
                depth: eta[idx] - bed[idx],
                u: &u[layers.clone()],
                v: &v[layers.clone()],
                w: &w[layers.clone()],
                rho: &rho[layers],
                inverse_length: inverse_lengths[idx],
                // (one bed: `Model3D::new` refuses the flow's own)
                exchange: 1.0,
            })
        };
        let rates = element_column_rates(NN, d_sigma, g, rho0, column);
        let rate = if stratification.is_empty() {
            0.0
        } else {
            // `ReferenceFields::sloping_level_rate`'s shore element
            let shore = subcell_depth.max(min_column_depth);
            let mut subcells = false;
            for i in 0..NN {
                subcells |= eta[k * NN + i] - bed[k * NN + i] < shore;
            }
            let deep = if subcells && !line_affine.is_empty() {
                deep_lines(N1, |i| eta[k * NN + i] - bed[k * NN + i], subcell_depth)
            } else {
                0
            };
            let element = DeviceElement {
                k,
                averaged: averaged[k] != 0,
                eta,
                bed,
                mass,
                contra,
                jinv,
                dr,
                ds,
                weights,
                sub_metric,
                subcells,
                deep,
                affine: deep != 0 && line_affine[k] != 0,
                // (`ReferenceFields::sloping_level_rate` takes them for a
                // shore element alone; the others' are never read)
                shares: sub_share,
            };
            let mut scratch = [0.0; 5 * NN];
            sloping_level_rate_of(
                &element,
                &stratification[k * NN * nl..(k + 1) * NN * nl],
                sigma_rho,
                buoyancy,
                min_column_depth,
                &mut scratch,
            )
        };
        // (the element's is the largest of its columns')
        let mut net = 0.0_f64;
        if !net_vertical.is_empty() {
            for i in 0..NN {
                net = net.max(net_vertical[k * NN + i]);
            }
        }
        // SAFETY: thread k alone writes element k.
        unsafe {
            *advection.get_unchecked_mut(k) = cfl / rates.wave / order_factor;
            *vertical.get_unchecked_mut(k) = 1.0 / rates.vertical.max(net);
            *sloping.get_unchecked_mut(k) = rate;
            *slow_forcing.get_unchecked_mut(k) = slow_limit / rates.shear;
        }
    }

    /// Every element's step on its sloping levels that needs no measured
    /// frequency (`sloping_level_step_unmeasured` of its bound `sloping`,
    /// against the step `needed` of the others, or the element's own of
    /// `needed_each` if that is not empty, the scheme's `limit`); the
    /// others listed in `candidates` (`count[0]` of them, zeroed before; the
    /// list's order the atomics', which no result depends on), their steps
    /// left to [`sloping_frequencies`].
    #[kernel]
    pub fn sloping_steps(
        ne: u32,
        limit: f64,
        needed: f64,
        needed_each: &[f64],
        min_column_depth: f64,
        subcell_depth: f64,
        eta: &[f64],
        bed: &[f64],
        sloping: &[f64],
        count: *mut u32,
        mut candidates: DisjointSlice<u32>,
        mut steps: DisjointSlice<f64>,
    ) {
        let k = thread::index_1d().get();
        if k >= ne as usize {
            return;
        }
        // A thin column, or on the subcells (`Hydrostatic3D::sloping_level_step`)
        let mut thin = false;
        for i in 0..NN {
            let idx = k * NN + i;
            thin |= eta[idx] - bed[idx] < min_column_depth.max(subcell_depth);
        }
        let needed = if needed_each.is_empty() {
            needed
        } else {
            needed_each[k]
        };
        match sloping_level_step_unmeasured(sloping[k], thin, limit, needed) {
            // SAFETY: thread k alone writes element k.
            Some(dt) => unsafe { *steps.get_unchecked_mut(k) = dt },
            None => {
                // SAFETY: `count` points to a u32 that only atomics touch
                // here; every slot it hands out is below `ne`.
                unsafe {
                    let count = DeviceAtomicU32::from_ptr(count);
                    let slot = count.fetch_add(1, AtomicOrdering::Relaxed) as usize;
                    *candidates.get_unchecked_mut(slot) = k as u32;
                }
            }
        }
    }

    /// A pair `(i, j)`, `i < j`, of an element's nodes, as
    /// `sloping_level_frequency_of` forms it: `½√(m_i D_i)` times the pair's
    /// coefficients from `i` and from `j`, and `η_j − η_i`, `D_j − D_i`.
    #[derive(Clone, Copy, Default)]
    pub struct PairTerms {
        ax: f64,
        ay: f64,
        bx: f64,
        by: f64,
        d_eta: f64,
        d_depth: f64,
    }

    /// Pair `p`'s nodes, the pairs `(i, j)`, `i < j`, in the CPU's order.
    #[device]
    #[allow(unused_attributes)]
    #[inline(always)]
    fn pair_nodes(p: usize) -> (usize, usize) {
        let (mut q, mut nodes) = (0, (0, 0));
        for i in 0..NN {
            for j in 0..NN {
                if j > i {
                    if q == p {
                        nodes = (i, j);
                    }
                    q += 1;
                }
            }
        }
        nodes
    }

    /// The terms of pair `(i, j)` of `e`.
    #[inline(always)]
    fn pair_terms(e: &DeviceElement<'_>, i: usize, j: usize) -> PairTerms {
        let depth = |n: usize| e.eta(n) - e.bed(n);
        let [(dx_ij, dy_ij), (dx_ji, dy_ji)] = e.pair(i, j);
        let at_i = 0.5 * (e.node_mass(i) * depth(i)).sqrt();
        let at_j = 0.5 * (e.node_mass(j) * depth(j)).sqrt();
        PairTerms {
            ax: at_i * dx_ij,
            ay: at_i * dy_ij,
            bx: at_j * dx_ji,
            by: at_j * dy_ji,
            d_eta: e.eta(j) - e.eta(i),
            d_depth: depth(j) - depth(i),
        }
    }

    /// Pair `p`'s terms from the lane that holds them (lane `p % 32`, its
    /// `held[p / 32]`).
    #[inline(always)]
    fn shared_terms(held: &[PairTerms; 2], p: usize) -> PairTerms {
        let (h, lane) = (&held[p / LANES], (p % LANES) as u32);
        let from = |v: f64| warp::shuffle_f64_sync(u32::MAX, v, lane);
        PairTerms {
            ax: from(h.ax),
            ay: from(h.ay),
            bx: from(h.bx),
            by: from(h.by),
            d_eta: from(h.d_eta),
            d_depth: from(h.d_depth),
        }
    }

    /// `sum` plus every level's `value` (lane `l`'s, `l < nl`) in level
    /// order: each lane the same bits.
    #[inline(always)]
    fn add_levels(mut sum: f64, value: f64, nl: usize) -> f64 {
        for l in 0..nl {
            sum += warp::shuffle_f64_sync(u32::MAX, value, l as u32);
        }
        sum
    }

    /// `√Σ x²` over an element's values (`x` a lane's nodes at its level),
    /// node by node and level by level within it from −0, as `f64`'s `Sum`
    /// adds them on the CPU.
    #[device]
    #[allow(unused_attributes)]
    #[inline(always)]
    fn warp_norm(x: &[f64; NN], nl: usize) -> f64 {
        let mut sum = -0.0;
        #[unroll]
        for i in 0..NN {
            sum = add_levels(sum, x[i] * x[i], nl);
        }
        sum.sqrt()
    }

    /// One lane's level of an element (a level of `sloping_level_frequency_of`'s
    /// per-element arrays): its nodes' density, stratification, `n/√(m D)`
    /// (`tangent`) and `s n √(m D Δσ)/W` (`taken`), the level's `√Δσ` and
    /// `σ`, and the element's pairs (`valid`, a bit per pair; `held`, the
    /// terms of the pairs this lane holds).
    pub struct LaneLevel {
        density: [f64; NN],
        stratification: [f64; NN],
        tangent: [f64; NN],
        taken: [f64; NN],
        root: f64,
        sigma: f64,
        valid: u64,
        held: [PairTerms; 2],
        nl: usize,
    }

    /// `e √Δσ` of pair `(i, j)` at the lane's level (`error` of
    /// `sloping_level_frequency_of`).
    #[inline(always)]
    fn level_error(v: &LaneLevel, i: usize, j: usize, dz: f64) -> f64 {
        v.root
            * (2.0 * (v.density[j] - v.density[i])
                + (v.stratification[i] + v.stratification[j]) * dz)
    }

    /// `v ← Bᵀ r` of `sloping_level_frequency_of` at the lane's level.
    #[device]
    #[allow(unused_attributes)]
    #[inline(always)]
    fn transpose(v: &LaneLevel, anomaly: &[f64; NN], vx: &mut [f64; NN], vy: &mut [f64; NN]) {
        #[unroll]
        for i in 0..NN {
            vx[i] = 0.0;
            vy[i] = 0.0;
        }
        let mut moved = -0.0;
        #[unroll]
        for i in 0..NN {
            moved = add_levels(moved, v.taken[i] * anomaly[i], v.nl);
        }
        let mut p = 0;
        #[unroll]
        for i in 0..NN {
            #[unroll]
            for j in 0..NN {
                if j <= i {
                    continue;
                }
                let q = p;
                p += 1;
                if v.valid & (1 << q) == 0 {
                    continue;
                }
                let t = shared_terms(&v.held, q);
                let dz = t.d_eta + v.sigma * t.d_depth;
                let w = (v.tangent[i] * anomaly[i] + v.tangent[j] * anomaly[j]) * dz
                    - moved * level_error(v, i, j, dz);
                vx[i] += t.ax * w;
                vy[i] += t.ay * w;
                vx[j] -= t.bx * w;
                vy[j] -= t.by * w;
            }
        }
    }

    /// `r ← B v` of `sloping_level_frequency_of` at the lane's level, and
    /// the sum `made` over the element's pairs and levels.
    #[device]
    #[allow(unused_attributes)]
    #[inline(always)]
    fn forward(v: &LaneLevel, vx: &[f64; NN], vy: &[f64; NN], anomaly: &mut [f64; NN]) -> f64 {
        #[unroll]
        for i in 0..NN {
            anomaly[i] = 0.0;
        }
        let mut made = 0.0;
        let mut p = 0;
        #[unroll]
        for i in 0..NN {
            #[unroll]
            for j in 0..NN {
                if j <= i {
                    continue;
                }
                let q = p;
                p += 1;
                if v.valid & (1 << q) == 0 {
                    continue;
                }
                let t = shared_terms(&v.held, q);
                let half = (t.ax * vx[i] + t.ay * vy[i]) - (t.bx * vx[j] + t.by * vy[j]);
                let dz = t.d_eta + v.sigma * t.d_depth;
                anomaly[i] += v.tangent[i] * dz * half;
                anomaly[j] += v.tangent[j] * dz * half;
                made = add_levels(made, half * level_error(v, i, j, dz), v.nl);
            }
        }
        made
    }

    /// dgcom's `sloping_level_frequency_of` of `e` by a warp, a lane per
    /// level (`lane`'s level `min(lane, nl − 1)`: the lanes past the levels
    /// repeat the last and are no lane's source): each lane holds its
    /// level's per-element values in registers, the pairs' terms are
    /// computed once and shared by the lane holding each, and every sum
    /// over the element's values is gathered from the lanes in the CPU's
    /// order (node by node, level by level within it), so that every lane
    /// has the CPU's bits of it.
    #[device]
    #[allow(unused_attributes)]
    #[inline(always)]
    fn warp_frequency(
        e: &DeviceElement<'_>,
        r: ElementReference<'_>,
        sigma_rho: &[f64],
        d_sigma: &[f64],
        nl: usize,
        lane: usize,
        buoyancy: f64,
        min_column_depth: f64,
    ) -> Option<f64> {
        let depth = |i: usize| e.eta(i) - e.bed(i);
        let mut deep = true;
        #[unroll]
        for i in 0..NN {
            deep &= depth(i) >= min_column_depth;
        }
        if !deep {
            return None;
        }
        let l = lane.min(nl - 1);
        let mut v = LaneLevel {
            density: [0.0; NN],
            stratification: [0.0; NN],
            tangent: [0.0; NN],
            taken: [0.0; NN],
            root: d_sigma[l].sqrt(),
            sigma: sigma_rho[l],
            valid: 0,
            held: [PairTerms::default(); 2],
            nl,
        };
        let mut residual = [0.0; NN];
        #[unroll]
        for i in 0..NN {
            let c = i * nl + l;
            v.density[i] = r.density[c];
            v.stratification[i] = r.stratification[c];
            residual[i] = r.residual[c];
        }
        let (mut weight, mut scale, mut mean_weight) = (0.0, 0.0, 0.0);
        #[unroll]
        for i in 0..NN {
            let volume = e.node_mass(i) * depth(i);
            let gamma = v.stratification[i].max(0.0);
            v.tangent[i] = (buoyancy * gamma / volume).sqrt();
            weight = add_levels(weight, volume * d_sigma[l] * gamma * residual[i], nl);
            scale = add_levels(scale, volume * d_sigma[l] * gamma * gamma, nl);
            mean_weight = add_levels(mean_weight, volume * d_sigma[l] * gamma, nl);
        }
        if mean_weight <= 0.0 {
            return Some(0.0);
        }
        let shaped = has_residual(weight, scale);
        let weight = if shaped { weight } else { mean_weight };
        #[unroll]
        for i in 0..NN {
            let volume = e.node_mass(i) * depth(i);
            let shape = if shaped { residual[i] } else { 1.0 };
            v.taken[i] = shape * v.tangent[i] * volume * v.root / weight;
        }
        // The pairs: which are kept, and the terms of this lane's
        let mut p = 0;
        #[unroll]
        for i in 0..NN {
            #[unroll]
            for j in 0..NN {
                if j <= i {
                    continue;
                }
                if !(e.apart(i, j) && e.apart(j, i)) {
                    v.valid |= 1 << p;
                }
                p += 1;
            }
        }
        for slot in 0..2 {
            let p = slot * LANES + lane;
            if p < PAIRS {
                let (i, j) = pair_nodes(p);
                v.held[slot] = pair_terms(e, i, j);
            }
        }
        // Start from the anomaly n: every stratified row, in phase
        let mut anomaly = [0.0; NN];
        #[unroll]
        for i in 0..NN {
            anomaly[i] = (buoyancy * v.stratification[i].max(0.0)).sqrt();
        }
        let (mut vx, mut vy) = ([0.0; NN], [0.0; NN]);
        transpose(&v, &anomaly, &mut vx, &mut vy);
        let mut frequency = 0.0_f64;
        for iteration in 0..40 {
            // (the squares as products: `powi(2)`'s bits)
            let (norm_x, norm_y) = (warp_norm(&vx, nl), warp_norm(&vy, nl));
            let length = (norm_x * norm_x + norm_y * norm_y).sqrt();
            if length == 0.0 {
                return Some(frequency);
            }
            #[unroll]
            for i in 0..NN {
                vx[i] /= length;
                vy[i] /= length;
            }
            let made = forward(&v, &vx, &vy, &mut anomaly);
            #[unroll]
            for i in 0..NN {
                anomaly[i] -= v.taken[i] * made;
            }
            let last = frequency;
            frequency = warp_norm(&anomaly, nl);
            if iteration >= 2 && (frequency - last).abs() <= 3e-4 * frequency {
                break;
            }
            transpose(&v, &anomaly, &mut vx, &mut vy);
        }
        Some(frequency)
    }

    /// The listed elements' steps `limit / frequency` (dgcom's
    /// `sloping_level_frequency_of` about the reference `density`,
    /// `stratification`, `residual`), a warp per element ([`warp_frequency`]:
    /// a lane per level, at most 32), a fixed grid of `warps` warps taking
    /// every `warps`'th of them. A thread per element ran the power
    /// iteration alone through a scratch in global memory: on Frøya 34 ms a
    /// coarse step for its 17–85 elements.
    #[kernel]
    pub fn sloping_frequencies(
        warps: u32,
        nl: u32,
        limit: f64,
        buoyancy: f64,
        min_column_depth: f64,
        count: &[u32],
        candidates: &[u32],
        eta: &[f64],
        bed: &[f64],
        mass: &[f64],
        averaged: &[u32],
        contra: &[[f64; 4]],
        jinv: &[f64],
        dr: &[f64],
        ds: &[f64],
        weights: &[f64],
        sub_metric: &[[f64; 2]],
        sigma_rho: &[f64],
        d_sigma: &[f64],
        density: &[f64],
        stratification: &[f64],
        residual: &[f64],
        mut steps: DisjointSlice<f64>,
    ) {
        let t = thread::index_1d().get();
        let (in_grid, lane) = (t / LANES, t % LANES);
        let (warps, nl) = (warps as usize, nl as usize);
        let per_element = NN * nl;
        // The element is the warp's: every lane takes the same turns
        let mut c = in_grid;
        while c < count[0] as usize {
            let k = candidates[c] as usize;
            // (a candidate is not on the subcells: `sloping_steps`)
            let element = DeviceElement {
                k,
                averaged: averaged[k] != 0,
                eta,
                bed,
                mass,
                contra,
                jinv,
                dr,
                ds,
                weights,
                sub_metric,
                subcells: false,
                deep: 0,
                affine: false,
                // (no subcell interface is read: none)
                shares: &sub_metric[..0],
            };
            let block = k * per_element..(k + 1) * per_element;
            let frequency = warp_frequency(
                &element,
                ElementReference {
                    density: &density[block.clone()],
                    stratification: &stratification[block.clone()],
                    residual: &residual[block],
                },
                sigma_rho,
                d_sigma,
                nl,
                lane,
                buoyancy,
                min_column_depth,
            );
            if lane == 0 {
                // A listed element has no thin column (`sloping_steps`)
                let dt = match frequency {
                    Some(frequency) => limit / frequency,
                    None => f64::NAN,
                };
                // SAFETY: an element is listed once, and its warp's lane 0
                // alone writes it.
                unsafe { *steps.get_unchecked_mut(k) = dt };
            }
            c += warps;
        }
    }

    /// The listed elements' steps `limit / frequency` with the pairs at
    /// equal heights: the routes' own frequency (dgcom's
    /// `route_frequency_of` about the reference `density`, `stratification`,
    /// `residual`), a fixed grid of `threads` taking every `threads`'th of
    /// them, thread `t` with the scratch from `t·8·NN·nl` of `scratch`: one
    /// thread's serial work an element (the routes' hops and climbs cross
    /// the levels, which a warp's lanes would have to exchange).
    #[kernel]
    pub fn route_frequencies(
        threads: u32,
        nl: u32,
        limit: f64,
        buoyancy: f64,
        min_column_depth: f64,
        count: &[u32],
        candidates: &[u32],
        eta: &[f64],
        bed: &[f64],
        mass: &[f64],
        averaged: &[u32],
        contra: &[[f64; 4]],
        jinv: &[f64],
        dr: &[f64],
        ds: &[f64],
        weights: &[f64],
        sub_metric: &[[f64; 2]],
        sigma_rho: &[f64],
        d_sigma: &[f64],
        density: &[f64],
        stratification: &[f64],
        residual: &[f64],
        scratch: *mut f64,
        mut steps: DisjointSlice<f64>,
    ) {
        let t = thread::index_1d().get();
        let (threads, nl) = (threads as usize, nl as usize);
        if t >= threads {
            return;
        }
        let (sigma_rho, d_sigma) = (&sigma_rho[..nl], &d_sigma[..nl]);
        let per_element = NN * nl;
        let len = ROUTE_SCRATCH * per_element;
        // SAFETY: `scratch` holds `8·NN·nl` numbers for each of `threads`
        // threads; thread t alone touches its own.
        let scratch = unsafe { core::slice::from_raw_parts_mut(scratch.add(t * len), len) };
        let mut c = t;
        while c < count[0] as usize {
            let k = candidates[c] as usize;
            // (a candidate is not on the subcells: `sloping_steps`)
            let element = DeviceElement {
                k,
                averaged: averaged[k] != 0,
                eta,
                bed,
                mass,
                contra,
                jinv,
                dr,
                ds,
                weights,
                sub_metric,
                subcells: false,
                deep: 0,
                affine: false,
                // (no subcell interface is read: none)
                shares: &sub_metric[..0],
            };
            let block = k * per_element..(k + 1) * per_element;
            let frequency = route_frequency_of(
                &element,
                ElementReference {
                    density: &density[block.clone()],
                    stratification: &stratification[block.clone()],
                    residual: &residual[block],
                },
                sigma_rho,
                d_sigma,
                buoyancy,
                min_column_depth,
                scratch,
            );
            // A listed element has no thin column (`sloping_steps`)
            let dt = match frequency {
                Some(frequency) => limit / frequency,
                None => f64::NAN,
            };
            // SAFETY: an element is listed once.
            unsafe { *steps.get_unchecked_mut(k) = dt };
            c += threads;
        }
    }
}

// =============================================================================
// Host side
// =============================================================================

/// The viscosity's bound of [`Bound3D`].
enum ViscosityBound {
    /// None
    Zero,
    /// A background alone: the CPU's, once per Courant number
    Background(Option<(f64, TimeStepLimit)>),
    /// Smagorinsky's: every element's static metric (`viscous_metric`), the
    /// device's largest viscosity per element and level and per element,
    /// and the host's copy
    Smagorinsky {
        metric: Vec<f64>,
        levels: DeviceBuffer<f64>,
        largest: DeviceBuffer<f64>,
        host: Vec<f64>,
    },
}

/// The step's bound of a device state ([`Self::limits`]): its buffers, and
/// what of it is static.
pub struct Bound3D {
    gpu: Arc<Gpu>,
    /// `1/h` at every node (`inverse_length`)
    inverse_lengths: DeviceBuffer<f64>,
    /// Every element's advective and vertical steps, its sloping levels'
    /// bound and step
    advection: DeviceBuffer<f64>,
    vertical: DeviceBuffer<f64>,
    sloping: DeviceBuffer<f64>,
    steps: DeviceBuffer<f64>,
    /// Every element's longest step between two slow forcings
    slow_forcing: DeviceBuffer<f64>,
    /// The elements whose frequency is measured, and how many
    candidates: DeviceBuffer<u32>,
    count: DeviceBuffer<u32>,
    /// With the pairs at equal heights and a reference: the scratch of the
    /// routes' frequencies (`route_frequencies`)
    route_scratch: Option<DeviceBuffer<f64>>,
    /// Coriolis's bound (static), and every element's
    coriolis: TimeStepLimit,
    coriolis_each: Vec<f64>,
    /// Every element's step from its other bounds, which its sloping
    /// levels' step is weighed against (the element steps)
    needed: DeviceBuffer<f64>,
    viscosity: ViscosityBound,
    /// The steps on the host
    host: [Vec<f64>; 4],
}

impl Bound3D {
    /// The bound of `physics` on `statics`' mesh, with or without a
    /// reference (`reference`: the sloping levels' frequencies, a warp's
    /// lane per level, so at most [`LANES`] levels; the routes' own with
    /// the pairs at equal heights, a thread an element).
    pub fn new<BC: SWEBoundaryCondition2D>(
        gpu: &Arc<Gpu>,
        statics: &Statics3D,
        physics: &Hydrostatic3D<LinearEOS, GlsMixing, BC>,
        reference: bool,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let st = &gpu.stream;
        let (ne, nl) = (statics.n_elements, statics.n_levels);
        // (`Hydrostatic3D::pressure_gradient_in_use`: the routes are about
        // a reference)
        let routed = reference && physics.pressure_gradient == PressureGradientForm::EqualHeights;
        if reference && !routed && nl > LANES {
            return Err(format!(
                "{nl} levels: the device measures the sloping levels' frequency on at most {LANES}"
            )
            .into());
        }
        let (mesh, geom) = (&physics.mesh, &physics.geom);
        let lengths: Vec<f64> = (0..ne * NN)
            .map(|idx| inverse_length(geom, idx / NN, idx % NN))
            .collect();
        // `Hydrostatic3D::time_step_limits`' Coriolis bound, element by
        // element
        let coriolis_each: Vec<f64> = (0..ne)
            .map(|k| {
                let f = mesh
                    .element_vertices(ElementIndex::new(k))
                    .iter()
                    .map(|&[_, y]| physics.coriolis.f_at(y).abs())
                    .fold(0.0, f64::max);
                1.0 / f
            })
            .collect();
        let coriolis = smallest(&coriolis_each);
        let nu = physics.horizontal_viscosity;
        let viscosity = if nu.is_zero() {
            ViscosityBound::Zero
        } else if nu.smagorinsky == 0.0 {
            ViscosityBound::Background(None)
        } else {
            ViscosityBound::Smagorinsky {
                metric: (0..ne)
                    .map(|k| viscous_metric(mesh, &physics.ops, geom, k))
                    .collect(),
                levels: DeviceBuffer::zeroed(st, ne * nl)?,
                largest: DeviceBuffer::zeroed(st, ne)?,
                host: vec![0.0; ne],
            }
        };
        let zeros = |n: usize| DeviceBuffer::<f64>::zeroed(st, n);
        Ok(Self {
            gpu: gpu.clone(),
            inverse_lengths: DeviceBuffer::from_host(st, &lengths)?,
            advection: zeros(ne)?,
            vertical: zeros(ne)?,
            sloping: zeros(ne)?,
            steps: zeros(ne)?,
            slow_forcing: zeros(ne)?,
            candidates: DeviceBuffer::zeroed(st, ne)?,
            count: DeviceBuffer::zeroed(st, 1)?,
            route_scratch: if routed {
                Some(zeros(ROUTE_THREADS * ROUTE_SCRATCH * NN * nl)?)
            } else {
                None
            },
            coriolis,
            coriolis_each,
            needed: zeros(ne)?,
            viscosity,
            host: std::array::from_fn(|_| vec![0.0; ne]),
        })
    }

    /// `Hydrostatic3D::time_step_limits` of the device state `s` (its `w`
    /// in `w`; with the routes' climbs in the tracers' vertical scheme its
    /// columns' rates of that water in `net_vertical`,
    /// `Transport3D::net_vertical_rates`) at Courant number `cfl` in
    /// `scheme`: the reference at its levels first (`baroclinic`'s, as a
    /// stage takes it), Smagorinsky's viscosity from `viscosity`; and how
    /// many elements had their sloping levels' frequency measured.
    pub fn limits<BC: SWEBoundaryCondition2D>(
        &mut self,
        statics: &Statics3D,
        physics: &Hydrostatic3D<LinearEOS, GlsMixing, BC>,
        baroclinic: &mut Baroclinic3D,
        viscosity: &mut Viscosity3D,
        s: &State3D,
        (w, net_vertical): (&DeviceBuffer<f64>, Option<&DeviceBuffer<f64>>),
        cfl: f64,
        scheme: SspScheme,
    ) -> Result<(TimeStepLimits, usize), Box<dyn std::error::Error>> {
        let gpu = self.gpu.clone();
        let st = &gpu.stream;
        self.rates(statics, physics, baroclinic, s, (w, net_vertical), cfl)?;
        let viscosity = self.viscosity_limit(statics, physics, viscosity, s, cfl)?;
        let [advection_h, vertical_h, _, slow_h] = &mut self.host;
        self.advection.copy_to_host(st, advection_h)?;
        self.vertical.copy_to_host(st, vertical_h)?;
        self.slow_forcing.copy_to_host(st, slow_h)?;
        let advection = smallest(advection_h);
        let vertical = smallest(vertical_h);
        let mut limits = TimeStepLimits {
            advection,
            vertical,
            coriolis: self.coriolis,
            sloping_levels: TimeStepLimit::NONE,
            viscosity,
            slow_forcing: smallest(slow_h),
        };
        let Some(fields) = baroclinic.fields.as_ref() else {
            return Ok((limits, 0));
        };
        let explicit_vertical = physics.implicit_vertical_advection.is_none();
        let needed = limits.needed(explicit_vertical, scheme);
        let measured = self.sloping(statics, physics, fields, s, scheme, needed, false)?;
        self.steps.copy_to_host(st, &mut self.host[2])?;
        limits.sloping_levels = smallest(&self.host[2]);
        Ok((limits, measured))
    }

    /// `Hydrostatic3D::element_steps_into` of the device state `s` (its `w`
    /// in `w`, its net vertical rates in `net_vertical` as
    /// [`Self::limits`]) into `out`: every element's step for local time
    /// stepping,
    /// from the device's own rates. The advective bound is the least over
    /// the element and its face neighbours; then Coriolis's, the vertical
    /// advection's (at `LOCAL_STEP_IMPLICIT_COURANT` times its explicit
    /// bound where its excess is implicit), the sloping levels' against the
    /// element's own step so far, the viscosity's with the face neighbours'
    /// `ν`: the CPU's arithmetic on the per-element numbers, which come to
    /// the host (four arrays of `ne`, where the CPU's function took the
    /// whole state down). How many frequencies were measured, and the
    /// longest step between two slow forcings.
    pub fn element_steps<BC>(
        &mut self,
        statics: &Statics3D,
        physics: &Hydrostatic3D<LinearEOS, GlsMixing, BC>,
        baroclinic: &mut Baroclinic3D,
        viscosity: &mut Viscosity3D,
        s: &State3D,
        (w, net_vertical): (&DeviceBuffer<f64>, Option<&DeviceBuffer<f64>>),
        cfl: f64,
        scheme: SspScheme,
        out: &mut [f64],
    ) -> Result<(usize, f64), Box<dyn std::error::Error>>
    where
        BC: SWEBoundaryCondition2D + Clone + Send + Sync,
        SWEPhysics2D<BC>: PhysicsModule<SWESolution2D>,
    {
        let gpu = self.gpu.clone();
        let st = &gpu.stream;
        let mesh = &physics.mesh;
        let ne = statics.n_elements;
        assert_eq!(out.len(), ne, "one step per element");
        self.rates(statics, physics, baroclinic, s, (w, net_vertical), cfl)?;
        let [advection_h, vertical_h, _, slow_h] = &mut self.host;
        self.advection.copy_to_host(st, advection_h)?;
        self.vertical.copy_to_host(st, vertical_h)?;
        self.slow_forcing.copy_to_host(st, slow_h)?;
        let slow_forcing = smallest(slow_h).dt;
        // The vertical advection's Courant number: one where it is
        // explicit, a few where its excess is implicit
        let courant = if physics.implicit_vertical_advection.is_none() {
            1.0
        } else {
            Hydrostatic3D::<LinearEOS, GlsMixing, BC>::LOCAL_STEP_IMPLICIT_COURANT
        };
        let ssp = scheme.ssp_coefficient();
        for (k, dt) in out.iter_mut().enumerate() {
            let bound = (0..4)
                .filter_map(|face| mesh.neighbor(ElementIndex::new(k), face))
                .map(|nb| advection_h[nb.element])
                .fold(advection_h[k], f64::min);
            *dt = bound
                .min(self.coriolis_each[k])
                .min(courant * ssp * vertical_h[k]);
        }
        let mut measured = 0;
        if let Some(fields) = baroclinic.fields.as_ref() {
            self.needed.copy_from_host(st, out)?;
            measured = self.sloping(statics, physics, fields, s, scheme, 0.0, true)?;
            self.steps.copy_to_host(st, &mut self.host[2])?;
            for (dt, &sloping) in out.iter_mut().zip(&self.host[2]) {
                *dt = dt.min(sloping);
            }
        }
        // The viscosity's, with the face neighbours' (BR1 couples them in)
        let order = physics.ops.order;
        let neighbours_largest = |largest: &[f64], k: usize| {
            (0..4)
                .filter_map(|face| mesh.neighbor(ElementIndex::new(k), face))
                .map(|nb| largest[nb.element])
                .fold(largest[k], f64::max)
        };
        match &mut self.viscosity {
            ViscosityBound::Zero => {}
            ViscosityBound::Background(_) => {
                let nu = physics.horizontal_viscosity.background;
                for (k, dt) in out.iter_mut().enumerate() {
                    let metric = viscous_metric(mesh, &physics.ops, &physics.geom, k);
                    *dt = dt.min(viscous_dt(nu, metric, order, cfl));
                }
            }
            ViscosityBound::Smagorinsky {
                metric,
                levels,
                largest,
                host,
            } => {
                viscosity.largest(statics, &s.eta, &s.u, &s.v, levels, largest)?;
                largest.copy_to_host(st, host)?;
                for (k, dt) in out.iter_mut().enumerate() {
                    let nu = neighbours_largest(host, k);
                    *dt = dt.min(viscous_dt(nu, metric[k], order, cfl));
                }
            }
        }
        Ok((measured, slow_forcing))
    }

    /// Every element's advective and vertical steps and its sloping levels'
    /// bound (`bound_rates`) into this bound's buffers, the reference at
    /// `s`'s levels first (`baroclinic`'s, as a stage takes it).
    fn rates<BC: SWEBoundaryCondition2D>(
        &mut self,
        statics: &Statics3D,
        physics: &Hydrostatic3D<LinearEOS, GlsMixing, BC>,
        baroclinic: &mut Baroclinic3D,
        s: &State3D,
        (w, net_vertical): (&DeviceBuffer<f64>, Option<&DeviceBuffer<f64>>),
        cfl: f64,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let gpu = self.gpu.clone();
        let (m, st) = (&gpu.module_bound, &gpu.stream);
        let t = statics;
        let (ne, nl) = (t.n_elements, t.n_levels as u32);
        baroclinic.reference(t, &s.eta, &s.rho)?;
        // (with the first-order shore flux: the interfaces' depths at this
        // free surface, as `ReferenceFields::sloping_level_rate` takes them)
        baroclinic.interface_shares(t, &s.eta)?;
        let none = DeviceBuffer::<f64>::zeroed(st, 0)?;
        let fields = baroclinic.fields.as_ref();
        let stratification = fields.map_or(&none, |f| &f.stratification);
        // SAFETY: every buffer is sized for this mesh and these levels
        // (`Statics3D::upload`, `Self::new`, the state); no output is an
        // input.
        unsafe {
            m.bound_rates(
                st,
                launch(ne, COLUMN_BLOCK),
                ne as u32,
                nl,
                cfl,
                (physics.ops.order as f64 + 1.0).powi(2),
                slow_forcing_limit(physics.ops.order),
                physics.g,
                physics.rho0,
                physics.g / physics.rho0,
                physics.min_column_depth,
                physics.subcell_depth(),
                &s.eta,
                &s.u,
                &s.v,
                w,
                &s.rho,
                &self.inverse_lengths,
                &t.bed,
                &t.mass,
                &t.averaged,
                baroclinic.line_affine(t),
                &t.contra,
                &t.jinv,
                &t.dr,
                &t.ds,
                &t.w,
                &t.sub_metric,
                baroclinic.shares(),
                &t.sigma_rho,
                &t.d_sigma,
                stratification,
                net_vertical.unwrap_or(&none),
                &mut self.advection,
                &mut self.vertical,
                &mut self.sloping,
                &mut self.slow_forcing,
            )?;
        }
        Ok(())
    }

    /// Every element's step on its sloping levels into `self.steps`
    /// (`sloping_steps` of the bounds [`Self::rates`] left, then the
    /// measured frequencies of the elements that need one), each against
    /// the step `needed` of the other bounds, or (`each`) against its own in
    /// `self.needed`; how many frequencies were measured.
    fn sloping<BC: SWEBoundaryCondition2D>(
        &mut self,
        statics: &Statics3D,
        physics: &Hydrostatic3D<LinearEOS, GlsMixing, BC>,
        fields: &ReferenceFieldsDevice,
        s: &State3D,
        scheme: SspScheme,
        needed: f64,
        each: bool,
    ) -> Result<usize, Box<dyn std::error::Error>> {
        let gpu = self.gpu.clone();
        let (m, st) = (&gpu.module_bound, &gpu.stream);
        let t = statics;
        let (ne, nl) = (t.n_elements, t.n_levels as u32);
        let buoyancy = physics.g / physics.rho0;
        let mcd = physics.min_column_depth;
        let limit = sloping_level_limit(scheme);
        let none = DeviceBuffer::<f64>::zeroed(st, 0)?;
        let needed_each = if each { &self.needed } else { &none };
        self.count.copy_from_host(st, &[0])?;
        // SAFETY: as above; `count` is a u32 the atomics alone touch, and
        // the frequencies' grid is whole warps (`LANES` divides the block).
        unsafe {
            m.sloping_steps(
                st,
                launch(ne, COLUMN_BLOCK),
                ne as u32,
                limit,
                needed,
                needed_each,
                mcd,
                physics.subcell_depth(),
                &s.eta,
                &t.bed,
                &self.sloping,
                self.count.cu_deviceptr() as *mut u32,
                &mut self.candidates,
                &mut self.steps,
            )?;
        }
        // The measured frequencies: the routes' own with the pairs at equal
        // heights (`Hydrostatic3D::sloping_level_step`), the direct pairs'
        // otherwise
        // SAFETY: as above; `route_scratch` holds `ROUTE_THREADS` threads'
        // (`Self::new`).
        unsafe {
            match &self.route_scratch {
                Some(scratch) => m.route_frequencies(
                    st,
                    launch(ROUTE_THREADS, COLUMN_BLOCK),
                    ROUTE_THREADS as u32,
                    nl,
                    limit,
                    buoyancy,
                    mcd,
                    &self.count,
                    &self.candidates,
                    &s.eta,
                    &t.bed,
                    &t.mass,
                    &t.averaged,
                    &t.contra,
                    &t.jinv,
                    &t.dr,
                    &t.ds,
                    &t.w,
                    &t.sub_metric,
                    &t.sigma_rho,
                    &t.d_sigma,
                    &fields.density,
                    &fields.stratification,
                    &fields.residual,
                    scratch.cu_deviceptr() as *mut f64,
                    &mut self.steps,
                )?,
                None => m.sloping_frequencies(
                    st,
                    launch(FREQUENCY_WARPS * LANES, COLUMN_BLOCK),
                    FREQUENCY_WARPS as u32,
                    nl,
                    limit,
                    buoyancy,
                    mcd,
                    &self.count,
                    &self.candidates,
                    &s.eta,
                    &t.bed,
                    &t.mass,
                    &t.averaged,
                    &t.contra,
                    &t.jinv,
                    &t.dr,
                    &t.ds,
                    &t.w,
                    &t.sub_metric,
                    &t.sigma_rho,
                    &t.d_sigma,
                    &fields.density,
                    &fields.stratification,
                    &fields.residual,
                    &mut self.steps,
                )?,
            }
        }
        Ok(self.count.to_host_vec(st)?[0] as usize)
    }

    /// The viscosity's limit of `Hydrostatic3D::time_step_limits`: the
    /// background's from the CPU's own functions (once per `cfl`), or with
    /// Smagorinsky every element's largest viscosity from the device and
    /// the step from it on the host (`element_dt_viscous_swe_2d`'s
    /// arithmetic, its metric static).
    fn viscosity_limit<BC: SWEBoundaryCondition2D>(
        &mut self,
        statics: &Statics3D,
        physics: &Hydrostatic3D<LinearEOS, GlsMixing, BC>,
        viscosity: &mut Viscosity3D,
        s: &State3D,
        cfl: f64,
    ) -> Result<TimeStepLimit, Box<dyn std::error::Error>> {
        let (mesh, order) = (&physics.mesh, physics.ops.order);
        let ne = statics.n_elements;
        let neighbours_largest = |largest: &[f64], k: usize| {
            (0..4)
                .filter_map(|face| mesh.neighbor(ElementIndex::new(k), face))
                .map(|nb| largest[nb.element])
                .fold(largest[k], f64::max)
        };
        Ok(match &mut self.viscosity {
            ViscosityBound::Zero => TimeStepLimit::NONE,
            ViscosityBound::Background(Some((at, limit))) if *at == cfl => *limit,
            ViscosityBound::Background(cached) => {
                let background = physics.horizontal_viscosity.background;
                let largest = vec![background; ne];
                let limit = (0..ne)
                    .map(|k| TimeStepLimit {
                        dt: viscous_dt(
                            neighbours_largest(&largest, k),
                            viscous_metric(mesh, &physics.ops, &physics.geom, k),
                            order,
                            cfl,
                        ),
                        element: k,
                    })
                    .fold(TimeStepLimit::NONE, TimeStepLimit::min);
                *cached = Some((cfl, limit));
                limit
            }
            ViscosityBound::Smagorinsky {
                metric,
                levels,
                largest,
                host,
            } => {
                viscosity.largest(statics, &s.eta, &s.u, &s.v, levels, largest)?;
                largest.copy_to_host(&self.gpu.stream, host)?;
                (0..ne)
                    .map(|k| TimeStepLimit {
                        dt: viscous_dt(neighbours_largest(host, k), metric[k], order, cfl),
                        element: k,
                    })
                    .fold(TimeStepLimit::NONE, TimeStepLimit::min)
            }
        })
    }
}

/// The smallest of every element's `dts`, with its element (the CPU's
/// `TimeStepLimit::min`: exact in any order).
fn smallest(dts: &[f64]) -> TimeStepLimit {
    dts.iter()
        .enumerate()
        .map(|(element, &dt)| TimeStepLimit { dt, element })
        .fold(TimeStepLimit::NONE, TimeStepLimit::min)
}
