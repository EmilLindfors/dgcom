//! The 3D tracer limiter's gate (P2.7 Phase 4.3b, `notes/gpu.md`): dgcom's
//! `apply_tracer_limiters_3d` on the CPU against [`Limiter3D`] on the GPU,
//! value for value, in three configurations:
//!
//! - the case runner's: the horizontal Kuzmin limiter about the reference
//!   stratification, then the default bounds, conserving;
//! - Kuzmin relaxed (1.5) without a reference, then bounds that cut through
//!   the fixtures' stratification, the out-of-bounds layer means clamped;
//! - those bounds alone, conserving;
//!
//! on the walled beach (thin columns; a cubic reference), the open channel
//! (jittered and stretched; a reference linear between uneven samples) and
//! the doubly periodic wet fixture (vertex patches across the seams; a
//! reference linear between even samples), their tracers as a stage leaves
//! them (every value moved by up to 1 %). Mutants it must catch, and timed
//! at Chiloé's size (96,000 P2 elements × 20 levels). (`stage3d` has the
//! limiter in a stage's values.)
//!
//! And the cells it leaves to the advection (`hold_lone_extrema`): on each
//! of the fixtures with a node, or two side by side, of its elements lowered
//! by half their depth, inventory tendencies without order, with the implicit
//! part of a volume through the σ-surfaces and without, and mutants.

use std::sync::Arc;
use std::time::Instant;

use cuda_core::DeviceBuffer;
use dgcom::solver::rhs::hold_lone_extrema;
use dgcom::solver::state::Solution3D;
use dgcom::solver::{
    Blocks, TracerAveragePolicy3D, TracerBounds, TracerLimiter3DConfig, TracerLimiter3DStats,
    TracerLimiterType3D, TracerReferenceProfile, apply_tracer_limiters_3d,
};

use crate::gate::{self, Bar};
use crate::hooks::State3D;
use crate::limiter::{Limiter3D, VertexPatches};
use crate::listed::On;
use crate::stage3d::{Snapshots, report, report_mutant};
use crate::swe2d::{Gpu, NN, ORDER};
use crate::three_d::{Statics3D, Transport3D};
use crate::transport3d::{Fixture, LEVELS, Shape};

/// The case runner's limiter (`case::run::three_d`): Kuzmin about the
/// fixture's reference stratification, then the default bounds.
pub(crate) fn case_runner_config(fx: &Fixture) -> TracerLimiter3DConfig {
    let config = TracerLimiter3DConfig {
        limiter_type: TracerLimiterType3D::HorizontalKuzmin { relaxation: 1.0 },
        ..TracerLimiter3DConfig::default()
    };
    match &fx.profile {
        Some(profile) => config.with_reference_profile(profile.clone()),
        None => config,
    }
}

/// Bounds that cut through the fixtures' stratification (T 5–11, S
/// 31.5–34.5): layers above or below them, and layers across them.
const NARROW: TracerBounds = TracerBounds {
    t_min: 7.0,
    t_max: 10.0,
    s_min: 32.6,
    s_max: 33.8,
};

/// `fx`'s state with its tracers as a stage leaves them: every value moved
/// by up to 1 % (T) and 0.4 % (S).
fn stage_state(fx: &Fixture) -> Solution3D {
    let mut state = fx.state.clone();
    for (t, (temp, salt)) in state.temp.iter_mut().zip(state.salt.iter_mut()).enumerate() {
        *temp *= 1.0 + 0.01 * (0.731 * t as f64).sin();
        *salt *= 1.0 + 0.004 * (0.377 * t as f64 + 1.0).sin();
    }
    state
}

/// The CPU's limiting of `state` with `config` (and its statistics).
fn on_cpu(
    fx: &Fixture,
    state: &Solution3D,
    config: &TracerLimiter3DConfig,
) -> (Snapshots, TracerLimiter3DStats) {
    let mut limited = state.clone();
    let stats = apply_tracer_limiters_3d(
        &mut limited,
        &fx.mesh,
        &fx.ops,
        &fx.geom,
        &fx.bathymetry,
        &fx.sigma,
        config,
        fx.min_column_depth,
        Blocks::All(fx.n_elements()),
    );
    (snapshots(&limited), stats)
}

fn snapshots(s: &Solution3D) -> Snapshots {
    vec![
        ("limited T".into(), s.temp.clone()),
        ("limited S".into(), s.salt.clone()),
    ]
}

/// The device's limiting of `state` with `config` over `patches`, columns
/// shallower than `thin_depth` left alone.
fn on_device(
    gpu: &Arc<Gpu>,
    statics: &Statics3D,
    patches: &VertexPatches,
    config: &TracerLimiter3DConfig,
    thin_depth: f64,
    state: &Solution3D,
) -> Result<Snapshots, Box<dyn std::error::Error>> {
    let mut limiter = Limiter3D::new(gpu, statics, patches, config, thin_depth)?;
    let mut values = State3D::upload(gpu, state)?;
    limiter.apply(statics, &mut values, On::ALL)?;
    let mut host = state.clone();
    values.download_into(gpu, &mut host)?;
    Ok(snapshots(&host))
}

/// `Hydrostatic3D::hold_lone_extrema` on `shape`'s fixture, CPU against
/// device, on holes at an element's centre, on a face of it or both (no rivers:
/// `step3d` has them). Whether they agree to the bit and every mutant is
/// caught.
fn hold_gate(
    gpu: &Arc<Gpu>,
    label: &str,
    shape: Shape,
) -> Result<bool, Box<dyn std::error::Error>> {
    let mut fx = Fixture::new(shape);
    let (ne, nl) = (fx.n_elements(), LEVELS);
    let state = stage_state(&fx);
    for k in 0..ne {
        let holes: &[usize] = [&[NN / 2][..], &[1], &[NN / 2 - 1, NN / 2], &[]][k % 4];
        for idx in holes.iter().map(|hole| k * NN + hole) {
            let depth = state.eta.data[idx] - fx.bathymetry.data[idx];
            fx.bathymetry.data[idx] -= 0.5 * depth.max(0.0);
        }
    }
    let implicit: Vec<f64> = (0..ne * NN * (nl + 1))
        .map(|n| 1e-4 * (0.53 * n as f64).sin())
        .collect();
    // Tendencies about those of a uniform tracer
    let rates = |field: &[f64], phase: f64| -> Vec<f64> {
        field
            .iter()
            .enumerate()
            .map(|(n, c)| {
                let ds = fx.sigma.d_sigma()[n % nl];
                c * ds * fx.eta_rate[n / nl] + 1e-3 * (0.917 * n as f64 + phase).sin()
            })
            .collect()
    };
    let start = [rates(&state.temp, 0.0), rates(&state.salt, 1.0)];
    let named = |[t, s]: [Vec<f64>; 2]| -> Snapshots {
        vec![("held rate T".into(), t), ("held rate S".into(), s)]
    };
    let on_cpu = |split: bool| {
        let mut held = start.clone();
        let [t, s] = &mut held;
        hold_lone_extrema(
            [t, s],
            &state,
            |k, i, out| {
                let bottom = (k * NN + i) * (nl + 1);
                for (l, (rate, &ds)) in out.iter_mut().zip(fx.sigma.d_sigma()).enumerate() {
                    *rate = ds * fx.eta_rate[k * NN + i];
                    if split {
                        *rate += implicit[bottom + l + 1] - implicit[bottom + l];
                    }
                }
            },
            &fx.euler_dt,
            &fx.mesh,
            &fx.ops,
            &fx.geom,
            &fx.sigma,
            &fx.bathymetry,
            &fx.boundaries,
            fx.min_column_depth,
            Blocks::All(ne),
        );
        held
    };
    let st = &gpu.stream;
    let transport = Transport3D::new(gpu, fx.statics(gpu)?, fx.min_column_depth, None)?;
    let patches = VertexPatches::of(&fx.mesh);
    let values = State3D::upload(gpu, &state)?;
    let eta_rate = DeviceBuffer::from_host(st, &fx.eta_rate)?;
    let euler_dt = DeviceBuffer::from_host(st, &fx.euler_dt)?;
    let short: Vec<f64> = fx.euler_dt.iter().map(|dt| 0.1 * dt).collect();
    let short_dt = DeviceBuffer::from_host(st, &short)?;
    let no_rate = DeviceBuffer::from_host(st, &vec![0.0; ne * NN])?;
    let implicit_omega = DeviceBuffer::from_host(st, &implicit)?;
    // The fixture may have no reference, which the switch needs
    let config = case_runner_config(&fx);
    let config = if config.reference.is_some() {
        config
    } else {
        config.with_reference_profile(Arc::new(TracerReferenceProfile::from_fn(
            -1e3,
            10.0,
            2,
            |_| (8.0, 33.0),
        )))
    };
    let on_device = |config: &TracerLimiter3DConfig,
                     thin: f64,
                     rates: [&DeviceBuffer<f64>; 2],
                     split: bool|
     -> Result<Snapshots, Box<dyn std::error::Error>> {
        let limiter = Limiter3D::new(gpu, transport.statics(), &patches, config, thin)?;
        let mut t = DeviceBuffer::from_host(st, &start[0])?;
        let mut s = DeviceBuffer::from_host(st, &start[1])?;
        limiter.hold_lone_extrema(
            &transport,
            rates,
            split.then_some(&implicit_omega),
            &values,
            [&mut t, &mut s],
            On::ALL,
        )?;
        Ok(named([t.to_host_vec(st)?, s.to_host_vec(st)?]))
    };
    let cpu = on_cpu(true);
    let changed = cpu
        .iter()
        .zip(&start)
        .map(|(held, start)| held.iter().zip(start).filter(|(a, b)| a != b).count())
        .sum::<usize>();
    println!("{label}: the lone cells' extrema held, {changed} of the tendencies changed");
    let cpu = named(cpu);
    let thin = fx.min_column_depth;
    let rates = [&eta_rate, &euler_dt];
    let mut same = changed > 0;
    same &= report(&cpu, &on_device(&config, thin, rates, true)?);
    same &= report(
        &named(on_cpu(false)),
        &on_device(&config, thin, rates, false)?,
    );
    let layers = config.clone().with_columns_at_heights(false);
    for (what, device) in [
        (
            "the layers' thickening without the implicit part",
            on_device(&config, thin, rates, false)?,
        ),
        (
            "the layers' thickening without the free surface's",
            on_device(&config, thin, [&no_rate, &euler_dt], true)?,
        ),
        (
            "the bound over a tenth of the step",
            on_device(&config, thin, [&eta_rate, &short_dt], true)?,
        ),
        (
            "nothing held (the limiter along the layers)",
            on_device(&layers, thin, rates, true)?,
        ),
    ] {
        same &= report_mutant(what, &cpu, &device);
    }
    println!("  {}", gate::verdict(label, same));
    Ok(same)
}

/// `patches` with `edit` applied to each vertex's elements (the union kept).
fn edited_vertex_patches(
    patches: &VertexPatches,
    edit: impl Fn(&[u32]) -> Vec<u32>,
) -> VertexPatches {
    let mut offsets = vec![0];
    let mut elements = Vec::new();
    for w in patches.vertex_offsets.windows(2) {
        elements.extend(edit(&patches.vertex_elements[w[0] as usize..w[1] as usize]));
        offsets.push(elements.len() as u32);
    }
    VertexPatches {
        vertex_offsets: offsets,
        vertex_elements: elements,
        ..patches.clone()
    }
}

/// One fixture in every configuration, and (if `mutants`) the mutants.
/// Whether all are the same to the bit (and every mutant caught).
fn gate(
    gpu: &Arc<Gpu>,
    label: &str,
    shape: Shape,
    mutants: bool,
) -> Result<bool, Box<dyn std::error::Error>> {
    let fx = Fixture::new(shape);
    let ne = fx.n_elements();
    let state = stage_state(&fx);
    let statics = fx.statics(gpu)?;
    let patches = VertexPatches::of(&fx.mesh);
    let n_thin = (0..ne * NN)
        .filter(|&idx| state.eta.data[idx] - fx.bathymetry.data[idx] < fx.min_column_depth)
        .count();
    let reference = match &fx.profile {
        None => "no reference",
        Some(p) if p.slopes().is_some() => "a cubic reference",
        Some(p) if p.view().inverse_spacing.is_some() => "a reference linear between even samples",
        Some(_) => "a reference linear between uneven samples",
    };
    println!(
        "{label}: {ne} P{ORDER} elements × {LEVELS} levels, {n_thin} thin columns, {reference}"
    );
    let case_runner = case_runner_config(&fx);
    let configs = [
        ("the case runner's", case_runner.clone()),
        (
            "Kuzmin 1.5 without a reference, narrow bounds enforced",
            TracerLimiter3DConfig {
                limiter_type: TracerLimiterType3D::HorizontalKuzmin { relaxation: 1.5 },
                bounds: NARROW,
                average_policy: TracerAveragePolicy3D::EnforceBounds,
                ..TracerLimiter3DConfig::default()
            },
        ),
        (
            "narrow bounds alone, conserving",
            TracerLimiter3DConfig::bounds(NARROW),
        ),
        (
            "the case runner's, its columns the layers' means",
            case_runner.clone().with_columns_at_heights(false),
        ),
    ];
    let mut same = true;
    let mut cpus = Vec::new();
    for (name, config) in &configs {
        let (cpu, stats) = on_cpu(&fx, &state, config);
        println!(
            "  {name}: {} T and {} S element layers limited ({} and {} means out of bounds)",
            stats.limited_temperature_cells,
            stats.limited_salinity_cells,
            stats.temperature_average_violations,
            stats.salinity_average_violations
        );
        let device = on_device(gpu, &statics, &patches, config, fx.min_column_depth, &state)?;
        same &= report(&cpu, &device);
        cpus.push(cpu);
    }
    if mutants {
        let run = |config: &TracerLimiter3DConfig, patches: &VertexPatches, thin: f64| {
            on_device(gpu, &statics, patches, config, thin, &state)
        };
        let thin = fx.min_column_depth;
        let relaxed = TracerLimiter3DConfig {
            limiter_type: TracerLimiterType3D::HorizontalKuzmin { relaxation: 1.2 },
            ..case_runner.clone()
        };
        let unreferenced = TracerLimiter3DConfig {
            reference: None,
            ..case_runner.clone()
        };
        let lone = VertexPatches {
            union_offsets: (0..=ne as u32).collect(),
            union_elements: (0..ne as u32).collect(),
            ..patches.clone()
        };
        let short = edited_vertex_patches(&patches, |elements| {
            elements[..elements.len().saturating_sub(1).max(1)].to_vec()
        });
        let mut wide = NARROW;
        wide.t_max += 0.2;
        let mut runs = vec![
            (
                "Kuzmin relaxed 1.2",
                &cpus[0],
                run(&relaxed, &patches, thin)?,
            ),
            (
                "no reference",
                &cpus[0],
                run(&unreferenced, &patches, thin)?,
            ),
            (
                "the union of the vertex patches the element alone",
                &cpus[0],
                run(&case_runner, &lone, thin)?,
            ),
            (
                "each vertex patch without its last element",
                &cpus[0],
                run(&case_runner, &short, thin)?,
            ),
            (
                "the bounds' T max 0.2 higher",
                &cpus[2],
                run(&TracerLimiter3DConfig::bounds(wide), &patches, thin)?,
            ),
            (
                "the out-of-bounds means clamped",
                &cpus[2],
                run(
                    &TracerLimiter3DConfig::bounds(NARROW)
                        .with_average_policy(TracerAveragePolicy3D::EnforceBounds),
                    &patches,
                    thin,
                )?,
            ),
        ];
        if n_thin > 0 {
            runs.push((
                "the thin columns limited",
                &cpus[0],
                run(&case_runner, &patches, 0.0)?,
            ));
        }
        // The columns the layers' means (the CPU's, `cpus[3]`)
        let on_layers = &configs[3].1;
        runs.push((
            "the columns at equal heights, not along the layers",
            &cpus[3],
            run(&case_runner, &patches, thin)?,
        ));
        runs.push((
            "along the layers, each vertex patch without its last element",
            &cpus[3],
            run(on_layers, &short, thin)?,
        ));
        runs.push((
            "along the layers, no reference",
            &cpus[3],
            run(
                &TracerLimiter3DConfig {
                    reference: None,
                    ..on_layers.clone()
                },
                &patches,
                thin,
            )?,
        ));
        if n_thin > 0 {
            runs.push((
                "along the layers, the thin columns limited",
                &cpus[3],
                run(on_layers, &patches, 0.0)?,
            ));
        }
        for (what, cpu, device) in runs {
            same &= report_mutant(what, cpu, &device);
        }
    }
    println!("  {}", gate::verdict(label, same));
    Ok(same)
}

/// Time the case runner's limiter on the CPU and the GPU at `shape`'s size,
/// per element and level, on the fixture's tracers as a stage leaves them
/// and on its own (calmer: a few per cent of the element layers limited),
/// from the same tracers every time.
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
    let stage = stage_state(&fx);
    for (which, state) in [("as a stage leaves them", &stage), ("its own", &fx.state)] {
        time_on(
            gpu,
            &fx,
            &format!("{label}, its tracers {which}"),
            state,
            iterations,
        )?;
    }
    Ok(())
}

fn time_on(
    gpu: &Arc<Gpu>,
    fx: &Fixture,
    label: &str,
    state: &Solution3D,
    iterations: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let ne = fx.n_elements();
    let points = (ne * LEVELS) as f64;
    let config = case_runner_config(fx);
    let mut cpu_state = state.clone();
    let mut cpu_time = 0.0;
    let mut stats = TracerLimiter3DStats::default();
    for it in 0..iterations + 1 {
        cpu_state.temp.copy_from_slice(&state.temp);
        cpu_state.salt.copy_from_slice(&state.salt);
        let t0 = Instant::now();
        stats = apply_tracer_limiters_3d(
            &mut cpu_state,
            &fx.mesh,
            &fx.ops,
            &fx.geom,
            &fx.bathymetry,
            &fx.sigma,
            &config,
            fx.min_column_depth,
            Blocks::All(ne),
        );
        if it >= 1 {
            cpu_time += t0.elapsed().as_secs_f64();
        }
    }
    println!(
        "timing, {label}: {ne} P{ORDER} elements × {LEVELS} levels ({:.1} M points), the case \
         runner's limiter: {} T and {} S of {} element layers limited, {iterations} stages",
        (ne * NN * LEVELS) as f64 / 1e6,
        stats.limited_temperature_cells,
        stats.limited_salinity_cells,
        ne * LEVELS
    );
    let statics = fx.statics(gpu)?;
    let mut limiter = Limiter3D::new(
        gpu,
        &statics,
        &VertexPatches::of(&fx.mesh),
        &config,
        fx.min_column_depth,
    )?;
    let start = State3D::upload(gpu, state)?;
    let mut values = State3D::upload(gpu, state)?;
    let gpu_iterations = 5 * iterations;
    let mut gpu_time = 0.0;
    for it in 0..gpu_iterations + 2 {
        values.copy_from(gpu, &start)?;
        gpu.stream.synchronize()?;
        let t0 = Instant::now();
        limiter.apply(&statics, &mut values, On::ALL)?;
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
        "  the limiter, per element and level: CPU ({threads} threads) {c:.2} ns | GPU {g:.2} ns \
         ({:.1}×); per stage {:.1} ms | {:.2} ms",
        c / g,
        c * points / 1e6,
        g * points / 1e6
    );
    Ok(())
}

pub fn run(gpu: &Arc<Gpu>) -> Result<(), Box<dyn std::error::Error>> {
    println!("== The 3D tracer limiter: Kuzmin about the reference, the bounds (Phase 4.3b) ==");
    gate::start("limiter3d", Bar::MIRRORED);
    let cases = [
        ("beach", Shape::BEACH, true),
        ("channel, jittered, stretched", Shape::CHANNEL, true),
        (
            "wet, doubly periodic",
            Shape {
                reference: true,
                ..Shape::WET
            },
            false,
        ),
        (
            "walled, jittered, stretched, steep",
            Shape {
                jitter: 0.2,
                periodic: false,
                stretched: true,
                reference: true,
                steep: true,
                ..Shape::WET
            },
            true,
        ),
    ];
    let mut failed = Vec::new();
    for (label, shape, mutants) in cases {
        let same = gate(gpu, label, shape, mutants)?;
        if !hold_gate(gpu, label, shape)? || !same {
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
            ..Shape::BEACH
        },
        10,
    )?;
    if !failed.is_empty() {
        println!("(failed: {})", failed.join("; "));
    }
    Ok(())
}
