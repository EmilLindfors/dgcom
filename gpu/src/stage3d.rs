//! The 3D stage-values gate (P2.7 Phase 4.3a, `notes/gpu.md`): what the mode
//! splitter does to a stage's inventories to make the values the next
//! stage's RHS reads, with `Hydrostatic3D`'s hooks there ([`StageHooks3D`]),
//! on the GPU against dgcom on the CPU composed in
//! `ModeSplitIntegrator::step`'s order, value for value:
//!
//! - the step's start: the merged cells' groups to their means
//!   (`MergedCells::start`) and their density, the first stage's values
//!   masked (`StageStash::mask`), the inventories (`to_inventory`), the
//!   flushed elements' values passed through (`MergedCells::pass_through`);
//! - a stage from another buffer's values (the slots of local time
//!   stepping: `from_inventory_after` with the last values and their
//!   stash's velocities, the groups, the flushed elements), the case
//!   runner's tracer limiter and the density (`post_stage`; Phase 4.3b,
//!   whose own gate is `limiter3d`), T and S back to inventories
//!   (`inventory_of`), the dry nodes'
//!   inventories (`dry_inventories`), the mask;
//! - a stage in place (global steps), the step's last (`end_density`);
//! - the step's end: the mask undone (`restore_into`), the values of its
//!   inventories (`from_inventory` at the `end`);
//! - the thin columns' momentum tendencies (`zero_thin_momentum`);
//!
//! on walled beaches whose stages are long enough that thin cells merge
//! with their neighbours and films are flushed (`MergedCells::find` on the
//! host, its groups uploaded). Then the nesting band's relaxation of the
//! shear and the tracers (`NestingColumns::relax_shear`, `relax_tracers`,
//! Phase 4.3c) on the channel open at both ends, nested in a parent model
//! that covers part of the band and in a state at rest
//! (`ReferenceColumns`). Mutants it must catch, and timed at Chiloé's size
//! (96,000 P2 elements × 20 levels).

use std::sync::Arc;
use std::time::Instant;

use cuda_core::DeviceBuffer;
use dgcom::boundary::{
    ColumnContext3D, Nesting3D, NestingBand3D, NestingSlots, ParentColumn, ParentColumns3D,
    ReferenceColumns, Supplied,
};
use dgcom::mesh::BoundaryTag;
use dgcom::physics::{EquationOfState, LinearEOS, zero_thin_momentum};
use dgcom::solver::rhs::transport_3d::{dry_inventories, from_inventory_after, inventory_of};
use dgcom::solver::rhs::{
    MergedCells, MergedTables, StepWater, from_inventory, to_inventory, w_cell_thicknesses,
};
use dgcom::solver::state::Solution3D;
use dgcom::solver::{Blocks, TracerLimiter3DConfig, apply_tracer_limiters_3d};
use dgcom::source::SpongeProfile;
use dgcom::time::{StageStash, StageTime};
use dgcom::vertical::{SigmaGrid, depth_average};

use crate::gate::{self, Bar};
use crate::hooks::{Band3D, Merged3D, N_FIELDS, StageHooks3D, StageValues3D, State3D};
use crate::limiter::{Limiter3D, VertexPatches};
use crate::limiter3d::case_runner_config;
use crate::listed::On;
use crate::swe2d::{Gpu, NN, ORDER};
use crate::three_d::Statics3D;
use crate::transport3d::{DT, Fixture, LEVELS, Shape, agreement};

/// What the gate compares, by name, at every point of the pipeline.
pub(crate) type Snapshots = Vec<(String, Vec<f64>)>;

/// The inventory fields' names, in the splitter's order.
const NAMES: [&str; N_FIELDS] = ["u", "v", "T", "S", "k", "psi"];

fn field(s: &Solution3D, which: usize) -> &Vec<f64> {
    match which {
        0 => &s.u,
        1 => &s.v,
        2 => &s.temp,
        3 => &s.salt,
        4 => &s.tke,
        _ => &s.gls,
    }
}

fn field_mut(s: &mut Solution3D, which: usize) -> &mut Vec<f64> {
    match which {
        0 => &mut s.u,
        1 => &mut s.v,
        2 => &mut s.temp,
        3 => &mut s.salt,
        4 => &mut s.tke,
        _ => &mut s.gls,
    }
}

/// `s`'s inventory fields `which` (with the density and `η`, `ū`, `v̄` if
/// `all`) into `out` as `at`'s.
fn take(out: &mut Snapshots, at: &str, s: &Solution3D, which: std::ops::Range<usize>, all: bool) {
    for w in which {
        out.push((format!("{at} {}", NAMES[w]), field(s, w).clone()));
    }
    if all {
        out.push((format!("{at} rho"), s.rho.clone()));
        out.push((format!("{at} eta"), s.eta.data.clone()));
        out.push((format!("{at} ubar"), s.ubar.data.clone()));
        out.push((format!("{at} vbar"), s.vbar.data.clone()));
    }
}

/// The step's start of `fx`: its state, the thin columns carrying their
/// depth means (made up there, the layers' means elsewhere), and the density
/// of an earlier step's end (not of its T and S).
pub(crate) fn start_state(fx: &Fixture) -> Solution3D {
    let mut state = fx.state.clone();
    let (nl, d_sigma) = (LEVELS, fx.sigma.d_sigma());
    for idx in 0..state.eta.data.len() {
        let column = idx * nl..(idx + 1) * nl;
        let depth = state.eta.data[idx] - fx.bathymetry.data[idx];
        if depth < fx.min_column_depth {
            let x = idx as f64;
            let (ub, vb) = (0.3 * (0.37 * x).cos(), 0.2 * (0.53 * x).sin());
            state.ubar.data[idx] = ub;
            state.vbar.data[idx] = vb;
            state.u[column.clone()].fill(ub);
            state.v[column].fill(vb);
        } else {
            state.ubar.data[idx] = depth_average(&state.u[column.clone()], d_sigma);
            state.vbar.data[idx] = depth_average(&state.v[column], d_sigma);
        }
    }
    for (j, r) in state.rho.iter_mut().enumerate() {
        *r += 1e-3 * (0.29 * j as f64).sin();
    }
    state
}

/// A stage's inventories from the ones before (`inv`), as a stage's
/// combination moves them: every value by up to 1 %, `η` by a quarter to
/// three quarters of the step's rise, `ū`, `v̄` by up to 1 cm/s (`seed`
/// varies the pattern).
fn combine(inv: &mut Solution3D, eta_rate: &[f64], seed: f64) {
    for which in 0..N_FIELDS {
        for (t, x) in field_mut(inv, which).iter_mut().enumerate() {
            *x *= 1.0 + 0.01 * (0.731 * t as f64 + seed + which as f64).sin();
        }
    }
    for (idx, e) in inv.eta.data.iter_mut().enumerate() {
        *e += 0.5 * DT * eta_rate[idx] * (1.0 + 0.5 * (seed + 0.17 * idx as f64).sin());
    }
    for (idx, (u, v)) in inv
        .ubar
        .data
        .iter_mut()
        .zip(inv.vbar.data.iter_mut())
        .enumerate()
    {
        *u += 0.01 * (seed + 0.41 * idx as f64).sin();
        *v += 0.01 * (seed + 0.23 * idx as f64).cos();
    }
}

/// A momentum tendency of every layer of `like`'s shape.
fn tendencies(like: &Solution3D) -> Solution3D {
    let mut rhs = like.clone();
    for (t, (u, v)) in rhs.u.iter_mut().zip(rhs.v.iter_mut()).enumerate() {
        *u = 1e-3 * (0.13 * t as f64).sin();
        *v = 1e-3 * (0.17 * t as f64).cos();
    }
    rhs
}

/// The CPU's side: dgcom's functions in the splitter's order.
struct Cpu<'a> {
    fx: &'a Fixture,
    merged: &'a MergedCells,
    eos: LinearEOS,
    /// `post_stage`'s tracer limiter
    limiter: TracerLimiter3DConfig,
    d_sigma_w: Vec<f64>,
}

impl Cpu<'_> {
    fn all(&self) -> Blocks<'static> {
        Blocks::All(self.fx.n_elements())
    }

    fn cells_of(&self, which: usize) -> &[f64] {
        if which < 4 {
            self.fx.sigma.d_sigma()
        } else {
            &self.d_sigma_w
        }
    }

    fn merged_of(&self, which: usize) -> Option<&MergedCells> {
        (which >= 2).then_some(self.merged)
    }

    fn thin(&self) -> impl Fn(usize, f64) -> bool + Sync + Send + '_ {
        let (bed, thin) = (&self.fx.bathymetry.data, self.fx.min_column_depth);
        move |idx, eta| eta - bed[idx] < thin
    }

    /// The splitter's `values_of` of `inv` into `out` (from `from`'s last
    /// values and stash, or in place with `stash`, `out`'s own).
    fn values_of(
        &self,
        inv: &Solution3D,
        out: &mut Solution3D,
        stash: &StageStash,
        from: Option<(&Solution3D, &StageStash)>,
    ) {
        let (fx, all) = (self.fx, self.all());
        match from {
            None => {
                stash.restore_into(out, all);
                self.copy_barotropic(inv, out);
                self.to_values(inv, out, false);
            }
            Some((from, from_stash)) => {
                for which in 0..N_FIELDS {
                    let q = field(inv, which);
                    if q.is_empty() {
                        continue;
                    }
                    let last = field(from, which);
                    let len = last.len() / fx.n_elements();
                    from_inventory_after(
                        q,
                        &inv.eta.data,
                        self.cells_of(which),
                        &fx.bathymetry,
                        &fx.geom,
                        self.merged_of(which),
                        field_mut(out, which),
                        all,
                        false,
                        |k, out_k| {
                            out_k.copy_from_slice(&last[k * len..(k + 1) * len]);
                            from_stash.restore_velocity(which, k, NN, out_k);
                        },
                    );
                }
                self.copy_barotropic(inv, out);
            }
        }
    }

    /// The splitter's `to_values`.
    fn to_values(&self, inv: &Solution3D, out: &mut Solution3D, end: bool) {
        let fx = self.fx;
        for which in 0..N_FIELDS {
            let q = field(inv, which);
            if !q.is_empty() {
                from_inventory(
                    q,
                    &inv.eta.data,
                    self.cells_of(which),
                    &fx.bathymetry,
                    &fx.geom,
                    self.merged_of(which),
                    field_mut(out, which),
                    self.all(),
                    end,
                );
            }
        }
    }

    fn copy_barotropic(&self, from: &Solution3D, to: &mut Solution3D) {
        to.eta.data.copy_from_slice(&from.eta.data);
        to.ubar.data.copy_from_slice(&from.ubar.data);
        to.vbar.data.copy_from_slice(&from.vbar.data);
    }

    /// The splitter's `stage_values` with `Hydrostatic3D`'s hooks: its
    /// `post_stage` (the tracer limiter, then the density), or at the
    /// step's `end` its `end_density`.
    fn stage_values(
        &self,
        inv: &mut Solution3D,
        out: &mut Solution3D,
        stash: &mut StageStash,
        from: Option<(&Solution3D, &StageStash)>,
        end: bool,
    ) {
        let (fx, all) = (self.fx, self.all());
        self.values_of(inv, out, stash, from);
        if !end {
            apply_tracer_limiters_3d(
                out,
                &fx.mesh,
                &fx.ops,
                &fx.geom,
                &fx.bathymetry,
                &fx.sigma,
                &self.limiter,
                fx.min_column_depth,
                all,
            );
        }
        self.eos.update_density_on(out, all);
        let d_sigma = fx.sigma.d_sigma();
        for (q, c) in [(&mut inv.temp, &out.temp), (&mut inv.salt, &out.salt)] {
            let merged = Some(self.merged);
            inventory_of(q, c, &inv.eta.data, d_sigma, &fx.bathymetry, merged, all);
        }
        let Solution3D {
            eta,
            u,
            v,
            tke,
            gls,
            ..
        } = inv;
        for (which, q, c) in [
            (0, u, &out.u),
            (1, v, &out.v),
            (4, tke, &out.tke),
            (5, gls, &out.gls),
        ] {
            if !q.is_empty() {
                let (cells, merged) = (self.cells_of(which), self.merged_of(which));
                dry_inventories(q, c, &eta.data, cells, &fx.bathymetry, merged, all);
            }
        }
        stash.forget(all);
        stash.mask(out, all, self.thin());
    }

    /// The whole pipeline from the step's start `start`.
    fn run(&self, start: &Solution3D) -> Snapshots {
        let (fx, all) = (self.fx, self.all());
        let mut out = Snapshots::new();
        let mut state = start.clone();
        // The step's start: the groups to their means, their density
        if !self.merged.elements().is_empty() {
            let Solution3D {
                eta,
                temp,
                salt,
                tke,
                gls,
                ..
            } = &mut state;
            for (which, f) in [(2, temp), (3, salt), (4, tke), (5, gls)] {
                if !f.is_empty() {
                    let cells = self.cells_of(which);
                    self.merged
                        .start(f, cells, &eta.data, &fx.bathymetry, &fx.geom);
                }
            }
            let list = Blocks::list(fx.n_elements(), self.merged.elements());
            self.eos.update_density_on(&mut state, list);
        }
        take(&mut out, "start", &state, 2..N_FIELDS, true);
        // The first stage's values, masked; the inventories; the flushed
        // elements' values passed through
        let mut v0 = state.clone();
        let mut stash0 = StageStash::default();
        stash0.forget(all);
        stash0.mask(&mut v0, all, self.thin());
        for which in 0..N_FIELDS {
            let f = field_mut(&mut state, which);
            if !f.is_empty() {
                to_inventory(
                    f,
                    &start.eta.data,
                    self.cells_of(which),
                    &fx.bathymetry,
                    all,
                );
            }
        }
        for which in 2..N_FIELDS {
            let q = field(&state, which);
            if !q.is_empty() {
                self.merged.pass_through(
                    q,
                    &state.eta.data,
                    self.cells_of(which),
                    &fx.bathymetry,
                    &fx.geom,
                    field_mut(&mut v0, which),
                    all,
                    false,
                );
            }
        }
        take(&mut out, "first values", &v0, 0..N_FIELDS, true);
        out.push(("first values masked".into(), masked(&stash0, fx)));
        take(&mut out, "inventories", &state, 0..N_FIELDS, false);
        // A stage from another buffer's values
        let mut inv = state;
        combine(&mut inv, &fx.eta_rate, 1.0);
        let mut v1 = start.clone();
        let mut stash1 = StageStash::default();
        self.stage_values(&mut inv, &mut v1, &mut stash1, Some((&v0, &stash0)), false);
        take(&mut out, "stage values", &v1, 0..N_FIELDS, true);
        out.push(("stage values masked".into(), masked(&stash1, fx)));
        take(&mut out, "stage inventories", &inv, 0..N_FIELDS, false);
        // A stage in place, the step's last
        combine(&mut inv, &fx.eta_rate, 2.0);
        let mut stash = std::mem::take(&mut stash1);
        self.stage_values(&mut inv, &mut v1, &mut stash, None, true);
        take(&mut out, "in place values", &v1, 0..N_FIELDS, true);
        out.push(("in place values masked".into(), masked(&stash, fx)));
        take(&mut out, "in place inventories", &inv, 0..N_FIELDS, false);
        // The step's end: unmasked, the values of its inventories
        stash.restore_into(&mut v1, all);
        stash.forget(all);
        combine(&mut inv, &fx.eta_rate, 3.0);
        self.to_values(&inv, &mut v1, true);
        take(&mut out, "end values", &v1, 0..N_FIELDS, false);
        // The thin columns' momentum tendencies
        let mut rhs = tendencies(&inv);
        let bed = &fx.bathymetry.data;
        zero_thin_momentum(&mut rhs, &inv.eta.data, bed, fx.min_column_depth, all);
        take(&mut out, "zero thin", &rhs, 0..2, false);
        out
    }
}

/// `stash`'s masked columns as numbers.
fn masked(stash: &StageStash, fx: &Fixture) -> Vec<f64> {
    (0..fx.n_elements() * NN)
        .map(|idx| f64::from(u8::from(stash.is_masked(idx))))
        .collect()
}

/// The device's mutations of the pipeline (none: the gate's own run).
#[derive(Clone, Copy, Default)]
struct Mutations {
    /// The density of every element at the step's start
    density_everywhere: bool,
    /// The first stage's last values without its stash's velocities
    no_stash: bool,
}

/// The device's side.
struct Device<'a> {
    gpu: &'a Arc<Gpu>,
    fx: &'a Fixture,
    statics: &'a Statics3D,
}

impl Device<'_> {
    fn download(
        &self,
        s: &State3D,
        like: &Solution3D,
    ) -> Result<Solution3D, Box<dyn std::error::Error>> {
        let mut host = like.clone();
        s.download_into(self.gpu, &mut host)?;
        Ok(host)
    }

    fn masked(&self, v: &StageValues3D) -> Result<Vec<f64>, Box<dyn std::error::Error>> {
        let flags = v.stash.masked.to_host_vec(&self.gpu.stream)?;
        Ok(flags.into_iter().map(f64::from).collect())
    }

    /// The whole pipeline from `start` with `hooks` and the groups `merged`.
    fn run(
        &self,
        hooks: &mut StageHooks3D,
        merged: &Merged3D,
        start: &Solution3D,
        mutations: Mutations,
    ) -> Result<Snapshots, Box<dyn std::error::Error>> {
        let (gpu, s, fx) = (self.gpu, self.statics, self.fx);
        let mut out = Snapshots::new();
        let mut state = State3D::upload(gpu, start)?;
        hooks.start(s, merged, &mut state)?;
        if mutations.density_everywhere {
            hooks.density(s, &mut state, On::ALL)?;
        }
        take(
            &mut out,
            "start",
            &self.download(&state, start)?,
            2..N_FIELDS,
            true,
        );
        let mut v0 = hooks.values_like(s, start)?;
        v0.values.copy_from(gpu, &state)?;
        hooks.mask(s, &mut v0, On::ALL)?;
        hooks.to_inventories(s, &mut state)?;
        for which in 2..N_FIELDS {
            let q = state.fields()[which];
            let targets = v0.values.fields_mut();
            hooks.pass_through(
                s,
                merged,
                which,
                q,
                &state.eta,
                &mut *targets[which],
                false,
                On::ALL,
            )?;
        }
        take(
            &mut out,
            "first values",
            &self.download(&v0.values, start)?,
            0..N_FIELDS,
            true,
        );
        out.push(("first values masked".into(), self.masked(&v0)?));
        let host = self.download(&state, start)?;
        take(&mut out, "inventories", &host, 0..N_FIELDS, false);
        // A stage from another buffer's values
        let mut inv_host = host;
        combine(&mut inv_host, &fx.eta_rate, 1.0);
        let mut inv = State3D::upload(gpu, &inv_host)?;
        let mut v1 = hooks.values_like(s, start)?;
        if mutations.no_stash {
            v0.stash.forget(gpu)?;
        }
        hooks.stage_values(s, merged, &mut inv, &mut v1, Some(&v0), false, On::ALL)?;
        take(
            &mut out,
            "stage values",
            &self.download(&v1.values, start)?,
            0..N_FIELDS,
            true,
        );
        out.push(("stage values masked".into(), self.masked(&v1)?));
        let mut inv_host = self.download(&inv, start)?;
        take(&mut out, "stage inventories", &inv_host, 0..N_FIELDS, false);
        // A stage in place, the step's last
        combine(&mut inv_host, &fx.eta_rate, 2.0);
        let mut inv = State3D::upload(gpu, &inv_host)?;
        hooks.stage_values(s, merged, &mut inv, &mut v1, None, true, On::ALL)?;
        take(
            &mut out,
            "in place values",
            &self.download(&v1.values, start)?,
            0..N_FIELDS,
            true,
        );
        out.push(("in place values masked".into(), self.masked(&v1)?));
        let mut inv_host = self.download(&inv, start)?;
        take(
            &mut out,
            "in place inventories",
            &inv_host,
            0..N_FIELDS,
            false,
        );
        // The step's end
        hooks.restore(s, &mut v1)?;
        v1.stash.forget(gpu)?;
        combine(&mut inv_host, &fx.eta_rate, 3.0);
        let inv = State3D::upload(gpu, &inv_host)?;
        hooks.to_values(s, merged, &inv, &mut v1, None, true, On::ALL)?;
        take(
            &mut out,
            "end values",
            &self.download(&v1.values, start)?,
            0..N_FIELDS,
            false,
        );
        // The thin columns' momentum tendencies
        let rhs = tendencies(&inv_host);
        let (mut rhs_u, mut rhs_v) = (
            DeviceBuffer::from_host(&gpu.stream, &rhs.u)?,
            DeviceBuffer::from_host(&gpu.stream, &rhs.v)?,
        );
        hooks.zero_thin_momentum(s, &inv.eta, &mut rhs_u, &mut rhs_v)?;
        out.push(("zero thin u".into(), rhs_u.to_host_vec(&gpu.stream)?));
        out.push(("zero thin v".into(), rhs_v.to_host_vec(&gpu.stream)?));
        Ok(out)
    }
}

/// `device`'s snapshots against `cpu`'s, a line per stage of the pipeline
/// (and per field that the running gate does not hold: its bits, or its
/// tolerance, `gate::holds`; a field of a few counts by `gate::counts_hold`);
/// whether every field the gate judges holds (`gate::judges`: within a
/// tolerance a gate may judge its first step alone).
pub(crate) fn report(cpu: &Snapshots, device: &Snapshots) -> bool {
    assert_eq!(cpu.len(), device.len(), "the snapshots");
    let mut same = true;
    // A stage's name, fields, identical values, values, largest difference
    // and the most values beyond the tolerance in one of its fields (with
    // that field's length)
    type Stage = (String, usize, usize, usize, f64, (usize, usize));
    let mut group: Option<Stage> = None;
    let flush = |g: &Option<Stage>| {
        if let Some((name, fields, identical, len, worst, beyond)) = g {
            if identical == len {
                println!("    {name:<22} {fields} fields, {identical} of {len} bit-identical");
            } else {
                // How near its share of outliers the stage's worst field is
                let beyond = if beyond.0 > 0 && !gate::exact() {
                    format!(
                        " ({:.2} % of a field beyond the tolerance at the most)",
                        100.0 * beyond.0 as f64 / beyond.1 as f64
                    )
                } else {
                    String::new()
                };
                println!(
                    "    {name:<22} {fields} fields, {identical} of {len} bit-identical, the \
                     others within {worst:.1e} of their field's largest{beyond}{}",
                    if gate::judges(name) {
                        ""
                    } else {
                        " (not judged)"
                    }
                );
            }
        }
    };
    for ((name, c), (device_name, g)) in cpu.iter().zip(device) {
        assert_eq!(name, device_name, "the snapshots' order");
        let a = agreement(c, g);
        let stage = name
            .rsplit_once(' ')
            .map_or(name.as_str(), |(stage, _)| stage);
        // A field of counts has no share (`gate::counts_hold`)
        let share = if c.len() <= COUNTS {
            (0, 1)
        } else {
            (a.beyond, a.len)
        };
        match &mut group {
            Some((current, fields, identical, len, worst, beyond)) if current == stage => {
                *fields += 1;
                *identical += a.identical;
                *len += a.len;
                *worst = worst.max(a.worst_rel);
                if share.0 * beyond.1 > beyond.0 * share.1 {
                    *beyond = share;
                }
            }
            _ => {
                flush(&group);
                group = Some((stage.to_string(), 1, a.identical, a.len, a.worst_rel, share));
            }
        }
        let holds = if c.len() <= COUNTS {
            gate::counts_hold(c, g)
        } else {
            a.holds()
        };
        if !holds && gate::judges(name) {
            same = false;
            let at = (0..a.len)
                .find(|&n| c[n].to_bits() != g[n].to_bits())
                .expect("a difference");
            println!(
                "    {name:<22} {} of {} differ ({} beyond the tolerance), by up to {:.1e} of \
                 the field's largest; first at {at}: CPU {:e}, GPU {:e}",
                a.len - a.identical,
                a.len,
                a.beyond,
                a.worst_rel,
                c[at],
                g[at]
            );
        }
    }
    flush(&group);
    same
}

/// A field of at most this many values is a set of counts (cells merged,
/// substeps, levels).
const COUNTS: usize = 8;

/// How many of `cpu`'s values `device`'s differ from, and where most; prints
/// the mutant's line. Whether the gate catches it: a field it judges and
/// does not hold (`gate::mutant`).
pub(crate) fn report_mutant(what: &str, cpu: &Snapshots, device: &Snapshots) -> bool {
    let (mut total, mut worst, mut largest) = (0, (0, ""), 0.0f64);
    let mut beyond = false;
    for ((name, c), (_, g)) in cpu.iter().zip(device) {
        let a = agreement(c, g);
        let differ = a.len - a.identical;
        total += differ;
        largest = largest.max(a.worst_rel);
        if gate::judges(name) {
            beyond |= if c.len() <= COUNTS {
                !gate::counts_hold(c, g)
            } else {
                a.caught()
            };
        }
        if differ > worst.0 {
            worst = (differ, name.as_str());
        }
    }
    let (caught, verdict) = gate::mutant(beyond, total > 0);
    println!(
        "    mutant ({what}): {total} values differ, most in {} ({}), by up to \
         {largest:.1e}{verdict}",
        worst.1, worst.0
    );
    caught
}

/// The groups `tables` with what `edit` changes, uploaded.
fn mutated(
    gpu: &Gpu,
    tables: MergedTables,
    edit: impl FnOnce(&mut MergedTables, &mut Vec<bool>),
) -> Result<Merged3D, Box<dyn std::error::Error>> {
    let mut flushed = tables.flushed.to_vec();
    let mut edited = tables;
    edit(&mut edited, &mut flushed);
    Merged3D::upload(
        gpu,
        MergedTables {
            flushed: &flushed,
            ..edited
        },
    )
}

/// The step's water of `fx`: its pass, and a column source no flux carried.
fn find_groups(fx: &Fixture, start: &Solution3D) -> MergedCells {
    let ne = fx.n_elements();
    let source: Vec<f64> = (0..ne * NN)
        .map(|idx| 2e-5 * (0.61 * idx as f64).sin())
        .collect();
    let mut merged = MergedCells::new(ne, NN);
    merged.find(&StepWater {
        mesh: &fx.mesh,
        ops: &fx.ops,
        geom: &fx.geom,
        bathymetry: &fx.bathymetry,
        eta: &start.eta.data,
        eta_rate: &fx.eta_rate,
        dt: DT,
        euler_dt: &fx.euler_dt,
        face: &fx.bar_face,
        subcell: &fx.subcell,
        source: &source,
        thin_depth: fx.min_column_depth,
    });
    merged
}

/// One fixture on both, and the mutants. Whether all are the same to the
/// bit (and every mutant caught).
fn gate(gpu: &Arc<Gpu>, label: &str, shape: Shape) -> Result<bool, Box<dyn std::error::Error>> {
    let fx = Fixture::new(shape);
    let ne = fx.n_elements();
    let start = start_state(&fx);
    let merged = find_groups(&fx, &start);
    let tables = merged.tables();
    let joined = tables.joined.iter().filter(|&&j| j).count();
    let groups = Merged3D::upload(gpu, tables)?;
    println!(
        "{label}: {ne} P{ORDER} elements × {LEVELS} levels, forward-Euler steps of {} s: {} \
         elements with merged cells ({joined} cells), {} flushed ({} inflows, {} waves)",
        shape.euler_dt,
        tables.elements.len(),
        tables.flushed_elements.len(),
        tables.inflows.len(),
        groups.n_waves()
    );
    let mut d_sigma_w = vec![0.0; LEVELS + 1];
    w_cell_thicknesses(fx.sigma.d_sigma(), &mut d_sigma_w);
    let config = case_runner_config(&fx);
    let cpu = Cpu {
        fx: &fx,
        merged: &merged,
        eos: LinearEOS::default(),
        limiter: config.clone(),
        d_sigma_w,
    }
    .run(&start);
    let statics = fx.statics(gpu)?;
    let unlimited = || StageHooks3D::new(gpu, LinearEOS::default(), fx.min_column_depth);
    let patches = VertexPatches::of(&fx.mesh);
    let limiter = || Limiter3D::new(gpu, &statics, &patches, &config, fx.min_column_depth);
    let mut hooks = unlimited()?.with_limiter(limiter()?);
    let device = Device {
        gpu,
        fx: &fx,
        statics: &statics,
    };
    let mut same = report(
        &cpu,
        &device.run(&mut hooks, &groups, &start, Mutations::default())?,
    );
    // Every part of the pipeline must act: the groups, the flushed elements,
    // the mask
    let mut needed = tables.elements.is_empty() || tables.flushed_elements.is_empty();
    needed |= !cpu
        .iter()
        .any(|(name, v)| name == "first values masked" && v.contains(&1.0));
    if needed {
        println!("    the fixture lacks merged cells, flushed elements or thin columns");
        same = false;
    }

    // The mutants: the gate must catch each
    let none = Merged3D::none(gpu, &statics)?;
    let mut reversed = Merged3D::upload(gpu, tables)?;
    reversed.reverse_waves(gpu)?;
    let runs = [
        ("no merged cells", none, Mutations::default()),
        (
            "the flushed elements' waves in reverse",
            reversed,
            Mutations::default(),
        ),
        (
            "the flushed elements not passed through",
            mutated(gpu, tables, |t, _| {
                t.flushed_elements = &[];
                t.inflows = &[];
            })?,
            Mutations::default(),
        ),
        (
            "the flushed elements as groups, their inventories from their values",
            mutated(gpu, tables, |_, flushed| flushed.fill(false))?,
            Mutations::default(),
        ),
        (
            "the last values without the stash's velocities",
            Merged3D::upload(gpu, tables)?,
            Mutations {
                no_stash: true,
                ..Mutations::default()
            },
        ),
        (
            "the step's start's density on every element",
            Merged3D::upload(gpu, tables)?,
            Mutations {
                density_everywhere: true,
                ..Mutations::default()
            },
        ),
    ];
    for (what, groups, mutations) in runs {
        same &= report_mutant(
            what,
            &cpu,
            &device.run(&mut hooks, &groups, &start, mutations)?,
        );
    }
    same &= report_mutant(
        "the tracers not limited",
        &cpu,
        &device.run(
            &mut unlimited()?,
            &Merged3D::upload(gpu, tables)?,
            &start,
            Mutations::default(),
        )?,
    );
    println!("  {}", gate::verdict(label, same));
    Ok(same)
}

/// Time a stage's values on the CPU and the GPU (`stage_values` from another
/// buffer's values, the groups of `shape`'s step), per element and level.
fn time(
    gpu: &Arc<Gpu>,
    label: &str,
    shape: Shape,
    iterations: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    if !gpu.is_a_card() {
        return Ok(());
    }
    let fx = Fixture::new(shape);
    let ne = fx.n_elements();
    let points = (ne * LEVELS) as f64;
    let start = start_state(&fx);
    let merged = find_groups(&fx, &start);
    let mut d_sigma_w = vec![0.0; LEVELS + 1];
    w_cell_thicknesses(fx.sigma.d_sigma(), &mut d_sigma_w);
    let config = case_runner_config(&fx);
    let cpu = Cpu {
        fx: &fx,
        merged: &merged,
        eos: LinearEOS::default(),
        limiter: config.clone(),
        d_sigma_w,
    };
    let all = Blocks::All(ne);
    // The first stage's values and the inventories, as the step's start
    // makes them
    let mut v0 = start.clone();
    let mut stash0 = StageStash::default();
    stash0.mask(&mut v0, all, cpu.thin());
    let mut inv = start.clone();
    for which in 0..N_FIELDS {
        let f = field_mut(&mut inv, which);
        to_inventory(f, &start.eta.data, cpu.cells_of(which), &fx.bathymetry, all);
    }
    combine(&mut inv, &fx.eta_rate, 1.0);
    let inv_start = inv.clone();
    let mut v1 = start.clone();
    let mut stash1 = StageStash::default();
    let mut cpu_time = 0.0;
    for it in 0..iterations + 1 {
        let t0 = Instant::now();
        cpu.stage_values(&mut inv, &mut v1, &mut stash1, Some((&v0, &stash0)), false);
        if it >= 1 {
            cpu_time += t0.elapsed().as_secs_f64();
        }
    }
    drop(v1);
    let statics = fx.statics(gpu)?;
    let patches = VertexPatches::of(&fx.mesh);
    let limiter = Limiter3D::new(gpu, &statics, &patches, &config, fx.min_column_depth)?;
    let mut hooks =
        StageHooks3D::new(gpu, LinearEOS::default(), fx.min_column_depth)?.with_limiter(limiter);
    let groups = Merged3D::upload(gpu, merged.tables())?;
    println!(
        "timing, {label}: {ne} P{ORDER} elements × {LEVELS} levels ({:.1} M points), {} elements \
         with merged cells, {} flushed ({} waves), {iterations} stages",
        (ne * NN * LEVELS) as f64 / 1e6,
        merged.elements().len(),
        merged.tables().flushed_elements.len(),
        groups.n_waves()
    );
    let mut d_v0 = hooks.values_like(&statics, &start)?;
    hooks.mask(&statics, &mut d_v0, On::ALL)?;
    let mut d_inv = State3D::upload(gpu, &inv_start)?;
    let mut d_v1 = hooks.values_like(&statics, &start)?;
    let gpu_iterations = 5 * iterations;
    gpu.stream.synchronize()?;
    let mut gpu_time = 0.0;
    for it in 0..gpu_iterations + 2 {
        let t0 = Instant::now();
        hooks.stage_values(
            &statics,
            &groups,
            &mut d_inv,
            &mut d_v1,
            Some(&d_v0),
            false,
            On::ALL,
        )?;
        gpu.stream.synchronize()?;
        if it >= 2 {
            gpu_time += t0.elapsed().as_secs_f64();
        }
    }
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let (c, g) = (
        cpu_time * 1e9 / (iterations as f64 * points),
        gpu_time * 1e9 / (gpu_iterations as f64 * points),
    );
    println!(
        "  a stage's values, per element and level: CPU ({threads} threads) {c:.2} ns | GPU \
         {g:.2} ns ({:.1}×); per stage {:.1} ms | {:.2} ms",
        c / g,
        c * points / 1e6,
        g * points / 1e6
    );
    Ok(())
}

/// A parent with a sheared, stratified flow that moves in time, covering
/// the columns south of `cover` (m): the others keep their own.
struct Profile {
    cover: f64,
}

impl ParentColumns3D for Profile {
    fn supplies(&self) -> Supplied {
        Supplied {
            velocity: true,
            tracers: true,
        }
    }

    fn column(&self, ctx: &ColumnContext3D, sigma: &SigmaGrid, out: ParentColumn<'_>) -> bool {
        let (x, y) = ctx.position;
        for (l, &s) in sigma.sigma_rho().iter().enumerate() {
            out.u[l] = 0.2 + 0.15 * s + 1e-4 * ctx.time + 0.01 * (1e-3 * y).sin();
            out.v[l] = -0.08 * s + 0.1 * ctx.eta + 0.02 * (1e-3 * x).cos();
            out.temp[l] = 9.0 + 3.0 * (s + 0.5) + 0.1 * (2e-3 * y).sin();
            out.salt[l] = 33.5 - 1.2 * s;
        }
        y < self.cover
    }
}

/// The nesting band's relaxation (Phase 4.3c) on the open channel nested at
/// both ends in `parent`, as `Hydrostatic3D`'s RHS adds it: the shear's
/// after the momentum terms, then `zero_thin_momentum`; the tracers' after
/// the transport. Columns shallower than 20 m count as thin, so that the
/// band has thin columns. Mutants it must catch. Whether all are the same
/// to the bit (and every mutant caught).
fn band_gate(
    gpu: &Arc<Gpu>,
    label: &str,
    parent: Arc<dyn ParentColumns3D>,
    moves: bool,
) -> Result<bool, Box<dyn std::error::Error>> {
    const THIN: f64 = 20.0;
    const TIME: f64 = 5400.0;
    let fx = Fixture::new(Shape::CHANNEL);
    let ne = fx.n_elements();
    let all = Blocks::All(ne);
    let band = NestingBand3D {
        width: 600.0,
        profile: SpongeProfile::default(),
        velocity_timescale: Some(1800.0),
        tracer_timescale: Some(3600.0),
    };
    let nesting = Nesting3D::new(
        parent,
        &fx.mesh,
        &fx.ops,
        LEVELS,
        &[BoundaryTag::Open],
        &band,
    )
    .map_err(|e| format!("{e:?}"))?;
    let state = &fx.state;
    let bed = &fx.bathymetry.data;
    let is_thin = |idx: usize| state.eta.data[idx] - bed[idx] < THIN;
    // The tendencies before the relaxation
    let mut rhs0 = tendencies(state);
    for (t, (temp, salt)) in rhs0.temp.iter_mut().zip(rhs0.salt.iter_mut()).enumerate() {
        *temp = 1e-4 * (0.11 * t as f64).cos();
        *salt = 1e-4 * (0.07 * t as f64).sin();
    }
    let columns_at = |time: f64| {
        let columns = nesting.columns(
            state,
            &fx.bathymetry,
            &fx.sigma,
            StageTime::Uniform(time),
            all,
            THIN,
        );
        columns.values().map(<[f64]>::to_vec)
    };
    // The CPU
    let mut rhs = rhs0.clone();
    {
        let columns = nesting.columns(
            state,
            &fx.bathymetry,
            &fx.sigma,
            StageTime::Uniform(TIME),
            all,
            THIN,
        );
        columns.relax_shear(state, &fx.sigma, &mut rhs, is_thin);
        zero_thin_momentum(&mut rhs, &state.eta.data, bed, THIN, all);
        columns.relax_tracers(state, &fx.bathymetry, &fx.sigma, &mut rhs, is_thin);
    }
    let names = ["u", "v", "T", "S"];
    let cpu: Snapshots = names
        .iter()
        .zip([&rhs.u, &rhs.v, &rhs.temp, &rhs.salt])
        .map(|(name, v)| (format!("relaxed {name}"), v.clone()))
        .collect();
    let slots = nesting.slots();
    let thin_slots = slots.nodes.iter().filter(|&&n| is_thin(n)).count();
    let relaxed = agreement(&rhs0.temp, &rhs.temp);
    println!(
        "{label}: the channel's {ne} P{ORDER} elements × {LEVELS} levels, a {} m band at both \
         ends: {} slots ({thin_slots} thin), {} of {} T tendencies relaxed",
        band.width,
        slots.nodes.len(),
        relaxed.len - relaxed.identical,
        relaxed.len
    );
    // The device
    let statics = fx.statics(gpu)?;
    let hooks = StageHooks3D::new(gpu, LinearEOS::default(), THIN)?;
    let values = State3D::upload(gpu, state)?;
    let upload = |slots, columns: &[Vec<f64>; 4]| -> Result<Band3D, Box<dyn std::error::Error>> {
        let mut band = Band3D::new(gpu, &statics, slots)?;
        band.set_columns(gpu, columns.each_ref().map(|c| &c[..]))?;
        Ok(band)
    };
    let run =
        |relaxing: &StageHooks3D, band: &Band3D| -> Result<Snapshots, Box<dyn std::error::Error>> {
            let up = |v: &[f64]| DeviceBuffer::from_host(&gpu.stream, v);
            let (mut ru, mut rv) = (up(&rhs0.u)?, up(&rhs0.v)?);
            let (mut rt, mut rs) = (up(&rhs0.temp)?, up(&rhs0.salt)?);
            let s = &statics;
            relaxing.relax_shear(s, band, &values.eta, &values.u, &values.v, &mut ru, &mut rv)?;
            hooks.zero_thin_momentum(s, &values.eta, &mut ru, &mut rv)?;
            relaxing.relax_tracers(
                s,
                band,
                &values.eta,
                &values.temp,
                &values.salt,
                &mut rt,
                &mut rs,
            )?;
            let mut out = Snapshots::new();
            for (name, buffer) in names.iter().zip([&ru, &rv, &rt, &rs]) {
                out.push((format!("relaxed {name}"), buffer.to_host_vec(&gpu.stream)?));
            }
            Ok(out)
        };
    let columns = columns_at(TIME);
    let mut same = report(&cpu, &run(&hooks, &upload(slots, &columns)?)?);
    // The mutants: the gate must catch each
    let unthinned = StageHooks3D::new(gpu, LinearEOS::default(), 0.0)?;
    same &= report_mutant(
        "the thin columns relaxed",
        &cpu,
        &run(&unthinned, &upload(slots, &columns)?)?,
    );
    let swapped = NestingSlots {
        velocity_rate: slots.tracer_rate,
        tracer_rate: slots.velocity_rate,
        ..slots
    };
    same &= report_mutant(
        "the shear's and the tracers' rates swapped",
        &cpu,
        &run(&hooks, &upload(swapped, &columns)?)?,
    );
    if moves {
        let later = columns_at(TIME + 600.0);
        same &= report_mutant(
            "the parent's columns 10 min later",
            &cpu,
            &run(&hooks, &upload(slots, &later)?)?,
        );
    }
    println!("  {}", gate::verdict(label, same));
    Ok(same)
}

pub fn run(gpu: &Arc<Gpu>) -> Result<(), Box<dyn std::error::Error>> {
    println!(
        "== The 3D stage values: conversions, merged cells, the mask, the density (Phase 4.3a) =="
    );
    gate::start("stage3d", Bar::MIRRORED);
    let long = Shape {
        euler_dt: 40.0,
        ..Shape::BEACH
    };
    let cases = [
        ("beach, parallelograms", long),
        (
            "beach, jittered, stretched",
            Shape {
                jitter: 0.2,
                stretched: true,
                ..long
            },
        ),
    ];
    let mut failed = Vec::new();
    for (label, shape) in cases {
        if !gate(gpu, label, shape)? {
            failed.push(label);
        }
    }
    println!("== The nesting band's relaxation of the shear and the tracers (Phase 4.3c) ==");
    // A parent model's columns, and the case runner's state at rest
    // without one (`ReferenceColumns`), here a perturbed start
    let model: Arc<dyn ParentColumns3D> = Arc::new(Profile { cover: 700.0 });
    let mut rest = Fixture::new(Shape::CHANNEL).state;
    for (t, (u, temp)) in rest.u.iter_mut().zip(rest.temp.iter_mut()).enumerate() {
        *u = 0.5 * *u + 0.05;
        *temp += 0.4 * (0.013 * t as f64).sin();
    }
    rest.salt.iter_mut().for_each(|s| *s -= 0.2);
    let bands = [
        ("a parent model, covering part of the band", model, true),
        (
            "the state at rest (ReferenceColumns)",
            Arc::new(ReferenceColumns::from_state(&rest)) as Arc<dyn ParentColumns3D>,
            false,
        ),
    ];
    for (label, parent, moves) in bands {
        if !band_gate(gpu, label, parent, moves)? {
            failed.push(label);
        }
    }
    time(
        gpu,
        "beach",
        Shape {
            nx: 320,
            ny: 300,
            jitter: 0.15,
            stretched: true,
            ..long
        },
        10,
    )?;
    if !failed.is_empty() {
        println!("(failed: {})", failed.join("; "));
    }
    Ok(())
}
