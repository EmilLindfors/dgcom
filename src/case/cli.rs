//! The `dgcom` command line: run a case file (`src/bin/dgcom.rs` on the
//! CPU; `gpu/`'s `dgcom-gpu` with its CUDA backend for
//! `[compute] device`, [`main`]'s `device`).
//!
//! ```text
//! dgcom run   <case.toml> [--set key.path=value]... [--resume <restart>]
//! dgcom check <case.toml> [--set key.path=value]...
//! dgcom mesh  <case.toml> [--set key.path=value]...
//! dgcom score <case.toml> [--set key.path=value]...
//! dgcom track <case.toml> [--set key.path=value]...
//! dgcom farm  <case.toml> [--set key.path=value]...
//! dgcom --version
//! ```
//!
//! `run` builds the case and runs it, writing to the case's output
//! directory. `check` reads and validates the case, builds its mesh and bed,
//! and prints the case with every default filled in, without running it.
//! `mesh` builds the mesh and bed and writes them to the output directory's
//! `mesh` folder (Gmsh with the boundary tags; VTK with the bed and each
//! element's time step at rest) to inspect before a run. `score` scores the
//! finished run in the output directory against its tide gauges and measured
//! currents again, from its `stations.csv` and snapshots, without the mesh or
//! the run (`CaseFile::score`): after a change to the harmonic fit, over
//! another window (`--set output.spinup_hours=…`), or against a record that
//! came later. A nested run is scored against its parent model there too, and
//! the parent against the records. `track` tracks the case's
//! particles in the finished run's snapshots again (`CaseFile::track`), e.g.
//! with another diffusivity (`--set particles.diffusivity_m2_s=1`), in place
//! of the run's. `farm` reports on the case's fish farm from the finished
//! run's snapshots (`CaseFile::farm_report`): the current there and the drag
//! on the farm, and against the same case run without the cages
//! (`farm.report.open`) its wake.
//! `--set` overrides a key of the case file, e.g. `--set numerics.cfl=0.5`.
//! `--resume` continues a run from one of its restarts (`[restart]`): it
//! sets `restart.from` to the file, relative to the working directory.

use std::path::PathBuf;
use std::process::ExitCode;

use super::{
    CaseDevice, CaseFile, ComputeDevice, Domain, FarmReport, FarmRun, Progress, StationSeries,
    TrackReport,
};
use crate::analysis::{
    AnalysisError, CurrentSkill, CurrentStatistics, DailySkill, FarmWake, MooringLoads,
    MooringState, NEAR_M, ParentComparison, ParentSurface, RAY_M, SLACK_SPEED, SkillScore,
    WAKE_LEVELS, heading,
};

const USAGE: &str = "\
dgcom: the Discontinuous Galerkin Coastal Ocean Model

usage:
  dgcom run   <case.toml> [--set key.path=value]...   run a case
              [--resume <restart>]                  ... from one of its restarts
  dgcom check <case.toml> [--set key.path=value]...   validate a case and print it resolved
  dgcom mesh  <case.toml> [--set key.path=value]...   write the mesh and bed to inspect (Gmsh, VTK)
  dgcom score <case.toml> [--set key.path=value]...   score its finished run again (tide gauges, currents)
  dgcom track <case.toml> [--set key.path=value]...   track its particles in its finished run again
  dgcom farm  <case.toml> [--set key.path=value]...   report on its fish farm from its finished run(s): current, drag, wake
  dgcom --version                                    the build: version and git commit

A case file is TOML (or JSON, by its .json extension); see
cases/tidal_channel/case.toml and the `dgcom::case` documentation.";

/// Run the command line `args` (without the program's name), stepping a
/// case's 2D run on `device` where it asks for one (`[compute] device`);
/// without a device such a case is refused.
pub fn main(args: Vec<String>, device: Option<&dyn CaseDevice>) -> ExitCode {
    match cli(args, device) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn cli(args: Vec<String>, device: Option<&dyn CaseDevice>) -> Result<(), String> {
    let mut args = args.into_iter();
    let command = args.next().ok_or(USAGE)?;
    if matches!(command.as_str(), "-h" | "--help" | "help") {
        println!("{USAGE}");
        return Ok(());
    }
    if matches!(command.as_str(), "-V" | "--version" | "version") {
        println!("{}", crate::provenance::describe());
        return Ok(());
    }
    let mut path = None;
    let mut overrides = Vec::new();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--set" => overrides.push(args.next().ok_or("--set needs key.path=value")?),
            s if s.starts_with("--set=") => overrides.push(s["--set=".len()..].to_string()),
            "--resume" => {
                let file = args.next().ok_or("--resume needs a restart file")?;
                // From the working directory, not the case file's
                let file =
                    std::path::absolute(&file).map_err(|e| format!("--resume {file}: {e}"))?;
                let file = toml::Value::String(file.display().to_string());
                overrides.push(format!("restart.from={file}"));
            }
            s if s.starts_with('-') => return Err(format!("unknown option {s}\n\n{USAGE}")),
            _ if path.is_none() => path = Some(PathBuf::from(arg)),
            _ => return Err(format!("unexpected argument {arg}\n\n{USAGE}")),
        }
    }
    let path = path.ok_or_else(|| format!("{command} needs a case file\n\n{USAGE}"))?;
    let file = CaseFile::read(&path, &overrides).map_err(|e| e.to_string())?;
    match command.as_str() {
        "check" => check(&file),
        "mesh" => mesh(&file),
        "run" => run(&file, device),
        "score" => score(&file),
        "track" => track(&file),
        "farm" => farm(&file),
        other => Err(format!("unknown command {other}\n\n{USAGE}")),
    }
}

/// The domain's summary and what building it did, one line each.
fn describe(file: &CaseFile, domain: &Domain) -> Vec<String> {
    let bed = &domain.bathymetry;
    let mut lines = vec![format!(
        "{} elements of order {} ({} nodes), bed {:.2} to {:.2} m{}",
        domain.mesh.n_elements,
        domain.ops.order,
        domain.mesh.n_elements * domain.ops.n_nodes,
        bed.min(),
        bed.max(),
        match file.case.projection_center() {
            Some(c) => format!(", placed about {}", c.hemispheres()),
            None => String::new(),
        }
    )];
    if let Some(c) = file.case.coriolis_source() {
        lines.push(if c.beta == 0.0 {
            format!("Coriolis f = {:.4e} s⁻¹", c.f0)
        } else {
            format!("Coriolis f = {:.4e} s⁻¹ + {:.3e} m⁻¹ s⁻¹ × y", c.f0, c.beta)
        });
    }
    lines.extend(domain.notes.iter().cloned());
    lines
}

fn check(file: &CaseFile) -> Result<(), String> {
    let domain = file.build_domain().map_err(|e| e.to_string())?;
    for line in describe(file, &domain) {
        eprintln!("  {line}");
    }
    eprintln!("ok: output to {}", file.output_dir().display());
    print!("{}", file.case.resolved().to_toml());
    Ok(())
}

fn mesh(file: &CaseFile) -> Result<(), String> {
    let domain = file.build_domain().map_err(|e| e.to_string())?;
    for line in describe(file, &domain) {
        println!("  {line}");
    }
    let report = file.write_mesh(&domain).map_err(|e| e.to_string())?;
    if let Some((lo, hi)) = report.element_dt_s {
        println!("  element steps at rest {lo:.3} to {hi:.3} s");
    }
    if let Some(dt) = report.step_s {
        println!("  the run's step at rest: {dt:.3} s");
        // Each level's elements, by the step they take
        let levels: Vec<String> = report
            .elements_per_level
            .iter()
            .enumerate()
            .filter(|&(_, &n)| n > 0)
            .map(|(l, n)| format!("{n} at {:.3} s (level {l})", dt / (1u64 << l) as f64))
            .collect();
        if !levels.is_empty() {
            println!("  local time stepping: {}", levels.join(", "));
        }
        if let Some((ideal, levels, scheduled)) = report.lts_work {
            println!(
                "  element evaluations per model second at rest: {scheduled:.0}; {:.2}× the \
                 {ideal:.0} of every element at its own step (levels ×{:.2}, the stage rates' \
                 spreading ×{:.2})",
                scheduled / ideal,
                levels / ideal,
                scheduled / levels
            );
        }
    }
    for path in &report.files {
        println!("wrote {}", path.display());
    }
    Ok(())
}

fn run(file: &CaseFile, device: Option<&dyn CaseDevice>) -> Result<(), String> {
    let case = &file.case;
    println!("{}", crate::provenance::describe());
    println!(
        "dgcom: {} for {} h, output every {} min to {}",
        case.run.name,
        case.run.duration_hours,
        case.output.interval_minutes,
        file.output_dir().display()
    );
    // The heap profile (`--features dhat-heap`) ends at the run's last
    // output, with the run's state still held: its "at end" is what the run
    // holds, its "at t-gmax" the peak (the start, or a resume)
    #[cfg(feature = "dhat-heap")]
    let mut profiler = Some(
        dhat::Profiler::builder()
            .file_name(file.output_dir().join("dhat-heap.json"))
            .trim_backtraces(Some(16))
            .build(),
    );
    let mut report = |p: &Progress| {
        #[cfg(feature = "dhat-heap")]
        if p.time_s >= p.end_s - 1e-6 {
            profiler.take();
        }
        // The water at least `Progress::DEPTH` deep; the films' speed where
        // it is the larger
        let films = if p.max_film_speed > p.max_speed {
            format!(" (films {:.3})", p.max_film_speed)
        } else {
            String::new()
        };
        println!(
            "  {:7.2} h / {:.2} h   η {:+.3} to {:+.3} m   |u| ≤ {:.3} m/s{films}{}{}",
            p.time_s / 3600.0,
            p.end_s / 3600.0,
            p.eta_range.0,
            p.eta_range.1,
            p.max_speed,
            p.max_hs
                .map_or(String::new(), |hs| format!("   H_s ≤ {hs:.2} m")),
            p.tracers
                .map_or(String::new(), |ranges| format!("   {ranges}"))
        );
    };
    let domain = file.build_domain().map_err(|e| e.to_string())?;
    for line in describe(file, &domain) {
        println!("  {line}");
    }
    match &case.three_d {
        Some(d) => println!(
            "  3D: {} levels, {:?} at CFL {}, barotropic {:?} at CFL {}",
            d.levels,
            d.scheme,
            d.cfl(),
            d.barotropic_scheme,
            d.barotropic_cfl
        ),
        None => println!(
            "  {:?}, CFL {:.3}{}",
            case.numerics.integrator,
            case.numerics.cfl_at(case.mesh.order),
            match case.compute.device {
                ComputeDevice::Cpu => String::new(),
                gpu => format!(", on {gpu}"),
            }
        ),
    }
    let done = file
        .run_on_with(&domain, device, &mut report)
        .map_err(|e| e.to_string())?;
    let (v0, v1) = done.volume_m3;
    println!(
        "done: {} steps (dt {:.3}–{:.3} s) in {:.1} s; volume {:.6e} → {:.6e} m³",
        done.n_steps, done.dt_range_s.0, done.dt_range_s.1, done.wall_time_s, v0, v1
    );
    for line in &done.notes {
        println!("  {line}");
    }
    if let Some(peak) = crate::profiling::peak_memory() {
        println!("  memory: at most {}", peak.describe());
    }
    // The phase timers of `DG_PROFILE=1`
    if crate::profiling::enabled() {
        print!("{}", crate::profiling::report());
    }
    print_scores(&done.stations, case.spinup_hours());
    if let Some(particles) = &done.particles {
        print_particles(file, particles);
    }
    Ok(())
}

fn track(file: &CaseFile) -> Result<(), String> {
    println!("{}", crate::provenance::describe());
    let report = file.track().map_err(|e| e.to_string())?;
    print_particles(file, &report);
    Ok(())
}

/// The largest number of zones whose connectivity is printed.
const PRINTED_ZONES: usize = 12;

/// The particles' fates and the zones' connectivity over all the releases,
/// as written to `connectivity.csv`.
fn print_particles(file: &CaseFile, p: &TrackReport) {
    println!(
        "particles ({} in {} releases of {} seeds; connectivity.csv, {}.dgpart), tracked in {:.1} s:",
        p.particles.len(),
        p.released_s.len(),
        p.seeds,
        file.case.run.name,
        p.wall_time_s
    );
    for line in &p.notes {
        println!("  {line}");
    }
    let [active, stranded, out] = p.fates().map(|share| 100.0 * share);
    println!(
        "  at {:.2} h: {active:.1} % in the water, {stranded:.1} % stranded, {out:.1} % out \
         through an open boundary",
        p.end_s / 3600.0
    );
    if p.zones.len() > PRINTED_ZONES {
        println!(
            "  {} zones: their connectivity is in connectivity.csv",
            p.zones.len()
        );
        return;
    }
    // Beside the zones, any other one that releases particles (a cage's
    // larvae at another cage)
    let several = p.zones.iter().filter(|z| z.release).count() > 1;
    let ensemble = p.ensemble(None);
    println!(
        "  % of each zone's particles that came into contact with each zone (its own: came \
         back){}, mean ± spread over the seeds:",
        if several {
            ", and with any other that releases them"
        } else {
            ""
        }
    );
    let percent =
        |(mean, spread): (f64, f64)| format!("{:.1} ± {:.1}", 100.0 * mean, 100.0 * spread);
    let names = p.zones.iter().map(|z| z.name.clone());
    let head = names.chain(several.then(|| "any other".to_string()));
    let mut rows = vec![("from \\ to".to_string(), head.collect::<Vec<_>>())];
    for (i, zone) in p.zones.iter().enumerate().filter(|(_, z)| z.release) {
        let shares = (0..p.zones.len()).map(|j| (ensemble.mean(i, j), ensemble.spread(i, j)));
        let other = several.then(|| p.reached_another(i));
        rows.push((
            zone.name.clone(),
            shares.chain(other).map(percent).collect(),
        ));
    }
    let width = p.zones.iter().map(|z| z.name.chars().count()).max();
    let width = width.unwrap_or(0).max(12);
    for (name, cells) in rows {
        let cells: String = cells.iter().map(|c| format!("  {c:>width$}")).collect();
        println!("    {name:width$}{cells}");
    }
}

fn farm(file: &CaseFile) -> Result<(), String> {
    println!("{}", crate::provenance::describe());
    let report = file.farm_report().map_err(|e| e.to_string())?;
    print_farm(&report);
    Ok(())
}

/// The farm's report; its maps and series are in `farm_wake.csv` and
/// `farm_series.csv`.
fn print_farm(r: &FarmReport) {
    for line in &r.notes {
        println!("  {line}");
    }
    let hours = |t: f64| t / 3600.0;
    let [from, to] = r.window_s;
    let m2 = crate::tides::constituent_period("M2").expect("M2 is known");
    println!(
        "farm over {:.2} to {:.2} h ({:.2} M2 periods), read in {:.1} s:",
        hours(from),
        hours(to),
        (to - from) / m2,
        r.wall_time_s
    );
    let toward = |u: [f64; 2]| format!("{:.4} m/s toward {:.0}°", u[0].hypot(u[1]), heading(u));
    let named = |name: &str, run: &FarmRun| match name {
        "open" => "without the cages".to_string(),
        "control" => format!("control, {:.2} of the drag", run.drag_share),
        _ => "with the cages".to_string(),
    };
    println!("  current at the farm's centre (depth mean):");
    for (name, run) in r.runs() {
        let c = &run.current;
        println!(
            "    {}: mean speed {:.3} m/s, largest {:.3}; residual {}",
            named(name, run),
            c.mean_speed,
            c.max_speed,
            toward(c.residual)
        );
    }
    let axis = r.tide.axis;
    println!(
        "    principal axis {:.0}°/{:.0}°, standard deviation {:.3} m/s along it and {:.3} across",
        heading(axis),
        heading(axis.map(|a| -a)),
        r.tide.deviation[0],
        r.tide.deviation[1]
    );
    for (name, run) in r.runs().filter(|(_, run)| run.drag_share > 0.0) {
        let c = &run.current;
        println!(
            "  drag on the farm, {}: mean {:.1} kN, largest {:.1} kN at {:.2} h",
            named(name, run),
            c.mean_drag / 1e3,
            c.max_drag.0 / 1e3,
            hours(c.max_drag.1)
        );
    }
    let nets = &r.cages.current.net_reach;
    let row = |i: usize| {
        let shares: Vec<String> = nets.iter().map(|n| format!("{:.2}", n[i])).collect();
        shares.join(", ")
    };
    println!(
        "  the nets reach, of their still depth: mean {}; least {}",
        row(0),
        row(1)
    );
    if let Some(loads) = &r.moorings {
        print_farm_moorings(r, loads);
    }
    let Some(open) = &r.open else {
        if r.cages.current.layers.len() > 1 {
            print_farm_layers(r);
        }
        println!("  no wake: farm.report.open names no run without the cages");
        return;
    };
    for (name, run) in r.runs().filter(|(_, run)| run.wake.is_some()) {
        let (with, without) = (&run.current.cage_speeds, &open.current.cage_speeds);
        let ratios: Vec<String> = with
            .iter()
            .zip(without)
            .map(|(a, b)| format!("{:.2}", a / b))
            .collect();
        println!(
            "  mean speed at the cages' centres, {}: {:.2} of that without them ({})",
            named(name, run),
            with.iter().sum::<f64>() / without.iter().sum::<f64>(),
            ratios.join(", ")
        );
    }
    if r.cages.current.layers.len() > 1 {
        print_farm_layers(r);
    }
    print_farm_wake(r);
}

/// The farm's anchor lines in the run's current: the ones that carry most,
/// and how far the farm gives. Every line is in `farm_moorings.csv`.
fn print_farm_moorings(r: &FarmReport, loads: &MooringLoads) {
    let hours = |k: usize| r.cages.record.times()[k] / 3600.0;
    let build = loads.moorings.build();
    let lines = loads.moorings.lines();
    let still = loads.rest.anchor.iter().map(|t| t[1]);
    println!(
        "  moorings: {} anchor lines, {:.0} to {:.0} kN in still water (pretension {:.0}); the \
         {:.1} m of chain, the ropes and the pretension are the case's, not the certificate's",
        lines.len(),
        still.clone().fold(f64::INFINITY, f64::min) / 1e3,
        still.fold(0.0, f64::max) / 1e3,
        build.pretension / 1e3,
        build.chain_length
    );
    let mut most: Vec<_> = (0..lines.len())
        .map(|i| (i, loads.line(i, &r.weights)))
        .collect();
    most.sort_by(|a, b| b.1.largest.0.total_cmp(&a.1.largest.0));
    for (i, load) in most.iter().take(5) {
        let line = &lines[*i];
        let way = [0, 1].map(|d| line.bottom[d] - line.top[d]);
        println!(
            "    line {} toward {:.0}°: largest {:.1} kN at {:.2} h ({:.2} of its breaking load), \
             mean {:.1}",
            line.id,
            heading(way),
            load.largest.0 / 1e3,
            hours(load.largest.1),
            load.utilization,
            load.mean / 1e3
        );
    }
    let in_window = || {
        let all = loads.states.iter().zip(&r.weights).enumerate();
        all.filter(|(_, (_, w))| **w > 0.0)
            .map(|(k, (s, _))| (k, s))
    };
    let largest = |of: &dyn Fn(&MooringState) -> f64| {
        let all = in_window().map(|(k, s)| (of(s), k));
        all.fold((0.0, 0), |a, b| if b.0 > a.0 { b } else { a })
    };
    let (frame, bridle) = (largest(&|s| s.frame), largest(&|s| s.bridle));
    println!(
        "    frame ropes up to {:.1} kN ({:.2} of theirs; {:.1} in still water), bridles up to {:.1} \
         ({:.2}; {:.1})",
        frame.0 / 1e3,
        frame.0 / build.frame_rope.breaking,
        loads.rest.frame / 1e3,
        bridle.0 / 1e3,
        bridle.0 / build.bridle.breaking,
        loads.rest.bridle / 1e3
    );
    let (far, k) = largest(&|s| s.farm_offset().1);
    let mean = loads.states[k].farm_offset().0;
    println!(
        "    the farm gives most at {:.2} h: a cage by {far:.1} m, all by {:.1} m toward {:.0}°",
        hours(k),
        mean[0].hypot(mean[1]),
        heading(mean)
    );
    if !loads.design.is_empty() {
        println!("  in the design currents (one over the whole farm, no cage in a lee, no waves):");
    }
    for load in &loads.design {
        let (i, share) = loads.moorings.most_loaded(&load.state);
        println!(
            "    {:.2} m/s toward {:.0}°: {:.0} kN on the farm; line {} {:.0} kN ({share:.2} of its \
             breaking load), frame ropes {:.0} ({:.2}), bridles {:.0} ({:.2}); a cage by {:.0} m",
            load.current[0].hypot(load.current[1]),
            heading(load.current),
            load.force[0].hypot(load.force[1]) / 1e3,
            lines[i].id,
            load.state.anchor[i][1] / 1e3,
            load.state.frame / 1e3,
            load.state.frame / build.frame_rope.breaking,
            load.state.bridle / 1e3,
            load.state.bridle / build.bridle.breaking,
            load.state.farm_offset().1
        );
    }
}

/// A 3D run's layers at the cages' centres, and the speeds within the nets'
/// depth and below it.
fn print_farm_layers(r: &FarmReport) {
    println!("  layers at the cages' centres, mean speed (m/s) by the depth of their centre:");
    for l in (0..r.cages.current.layers.len()).rev() {
        let cells: Vec<String> = r
            .runs()
            .map(|(name, run)| format!("{name} {:.3}", run.current.layers[l][1]))
            .collect();
        println!(
            "    {:6.1} m   {}",
            r.cages.current.layers[l][0],
            cells.join("   ")
        );
    }
    for (name, run) in r.runs() {
        let [inside, below] = run.current.net_speeds;
        let over = |speed: f64, part: usize| match &r.open {
            Some(open) if run.wake.is_some() => {
                format!(
                    " ({:.2} of the open)",
                    speed / open.current.net_speeds[part]
                )
            }
            _ => String::new(),
        };
        println!(
            "    {name}: {inside:.3} within the nets' depth{}, {}",
            over(inside, 0),
            if below.is_nan() {
                "which reaches the bed".to_string()
            } else {
                format!("{below:.3} below it{}", over(below, 1))
            }
        );
    }
}

/// What the cages change of the current, with the control's numbers beside
/// them.
fn print_farm_wake(r: &FarmReport) {
    let wakes: Vec<(&str, &FarmWake)> = r
        .runs()
        .filter_map(|(name, run)| Some((name, run.wake.as_ref()?)))
        .collect();
    let floor = if r.control.is_some() {
        " (the control's is the noise floor)"
    } else {
        ""
    };

    println!(
        "  departure from the run without the cages: RMS |u − u_open| over the window's RMS \
         |u_open|, within {NEAR_M:.0} m of the centre and beyond{floor}:"
    );
    // About ten rows, evenly over the frames
    let times = r.cages.record.times();
    let every = times.len().div_ceil(10).max(1);
    for k in (0..times.len())
        .rev()
        .step_by(every)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
    {
        let cells: Vec<String> = wakes
            .iter()
            .map(|(name, w)| format!("{name} {:.3} {:.3}", w.departure[k][0], w.departure[k][1]))
            .collect();
        println!("    {:7.2} h   {}", times[k] / 3600.0, cells.join("   "));
    }

    println!(
        "  wake: the deficit 1 − ⟨|u|⟩/⟨|u_open|⟩ (%) along the current through the farm's \
         centre, when it has {SLACK_SPEED} m/s or more there{floor}:"
    );
    let directions: Vec<usize> = (0..2).filter(|&d| r.tide.share[d] > 0.0).collect();
    if directions.is_empty() {
        println!("    none: slack water throughout");
    }
    for &d in &directions {
        println!(
            "    toward {:.0}°: {:.0} % of the time; the farm reaches {:.0} m down-current",
            r.tide.headings[d],
            100.0 * r.tide.share[d],
            r.tide.edge[d]
        );
    }
    let columns = || {
        directions
            .iter()
            .flat_map(|&d| wakes.iter().map(move |w| (d, w)))
    };
    let head: String = columns()
        .map(|(d, (name, _))| format!("{:>14}", format!("{name} {:.0}°", r.tide.headings[d])))
        .collect();
    if !directions.is_empty() {
        println!("    {:>8}{head}", "m");
    }
    for (j, distance) in RAY_M.iter().enumerate() {
        let deficits: Vec<f64> = columns().map(|(d, (_, w))| w.along[d][j]).collect();
        // Beyond the grid or on land
        if deficits.iter().all(|x| x.is_nan()) {
            continue;
        }
        let cells: String = deficits
            .iter()
            .map(|x| {
                if x.is_nan() {
                    format!("{:>14}", "-")
                } else {
                    format!("{:14.1}", 100.0 * x)
                }
            })
            .collect();
        println!("    {distance:8.0}{cells}");
    }
    let levels = WAKE_LEVELS.map(|l| format!("{:.0}", 100.0 * l)).join(" / ");
    for &d in &directions {
        for (name, w) in &wakes {
            println!(
                "    toward {:.0}°, {name}: mean area with a deficit over {levels} %: {} ha",
                r.tide.headings[d],
                w.area[d].map(|a| format!("{:.1}", a / 1e4)).join(" / ")
            );
        }
    }

    println!("  the residual current's change:");
    for (name, w) in &wakes {
        for c in &w.residual {
            let (largest, [x, y]) = c.largest;
            println!(
                "    {name}, within {:.0} m: {:.4} m/s on average, largest {largest:.4} at \
                 ({x:+.0}, {y:+.0}) m, of a residual of {:.4}",
                c.radius, c.mean, c.open
            );
        }
    }
}

fn score(file: &CaseFile) -> Result<(), String> {
    println!("{}", crate::provenance::describe());
    let report = file.score().map_err(|e| e.to_string())?;
    for line in &report.notes {
        println!("  {line}");
    }
    print_scores(&report.stations, file.case.spinup_hours());
    Ok(())
}

/// The stations' scores after `spinup` hours, against their gauges and their
/// measured currents.
fn print_scores(stations: &[StationSeries], spinup: f64) {
    print_gauge_scores(stations, spinup);
    print_current_scores(stations, spinup);
}

/// Each gauged station's scores after `spinup` hours, as written to
/// `gauge_skill.csv`, `gauge_constituents.csv` and `gauge_daily.csv`.
fn print_gauge_scores(stations: &[StationSeries], spinup: f64) {
    for s in stations {
        let Some(g) = &s.gauge else { continue };
        println!(
            "gauge {} after {spinup} h (gauge_skill.csv, gauge_constituents.csv):",
            s.name
        );
        for (what, score) in [
            ("observations", &g.vs_observations),
            ("tidal prediction", &g.vs_prediction),
        ] {
            match score {
                Ok(v) => println!(
                    "  vs {what}: centred RMSE {:.1} cm, bias {:+.1} cm, correlation {:.4} ({} samples)",
                    100.0 * v.centred_rmse,
                    100.0 * v.bias,
                    v.correlation,
                    v.n
                ),
                Err(e) => println!("  vs {what}: not compared ({e})"),
            }
        }
        match &g.model_fit {
            Ok(_) => println!(
                "  reference constants: root sum of squares of |ΔZ| {:.1} cm over {}",
                100.0 * g.rss_difference(),
                g.constituents
                    .iter()
                    .map(|c| c.name)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            Err(e) => println!("  reference constants: not fitted ({e})"),
        }
        if let (Some(lo), Some(hi)) = (
            g.daily.iter().map(|d| d.centred_rmse).reduce(f64::min),
            g.daily.iter().map(|d| d.centred_rmse).reduce(f64::max),
        ) {
            println!(
                "  day by day, hours 3–24 (gauge_daily.csv): RMS of {} days {:.1} cm, {:.1} to {:.1}",
                g.daily.len(),
                100.0 * DailySkill::rms(&g.daily),
                100.0 * lo,
                100.0 * hi
            );
        }
        for p in &g.parents {
            print_parent_scores(p, &g.daily);
        }
    }
}

/// Each station's current against its measured record after `spinup` hours,
/// as written to `current_skill.csv`, `current_constituents.csv` and
/// `current_statistics.csv`.
fn print_current_scores(stations: &[StationSeries], spinup: f64) {
    for s in stations {
        let Some(score) = &s.current else { continue };
        println!(
            "current {} after {spinup} h, record {} (current_skill.csv, \
             current_constituents.csv, current_statistics.csv):",
            s.name, score.level
        );
        let skill = |v: &Result<CurrentSkill, AnalysisError>| match v {
            Ok(v) => format!(
                "RMS difference {:.1} of {:.1} cm/s, speed {:+.1}, correlation {:.3}, turned \
                 {:+.0}° ({} samples)",
                100.0 * v.rms_difference,
                100.0 * v.rms_reference,
                100.0 * v.speed_bias,
                v.correlation,
                v.veering_deg,
                v.n
            ),
            Err(e) => format!("not compared ({e})"),
        };
        for (name, model) in score.models() {
            let c = &model.comparison;
            println!("  the {name} ({}):", model.level);
            println!("    vs observations: {}", skill(&c.vs_observations));
            println!("    vs their tide: {}", skill(&c.vs_prediction));
            match &c.model_fit {
                Ok(_) => {
                    let largest = c
                        .ellipses
                        .iter()
                        .max_by(|a, b| a.record.major.total_cmp(&b.record.major));
                    println!(
                        "    tidal ellipses: root sum of squares of |ΔW| {:.1} cm/s over {}{}",
                        100.0 * c.rss_difference(),
                        c.ellipses.len(),
                        largest.map_or(String::new(), |e| format!(
                            "; {} major axis {:.1} against {:.1} cm/s",
                            e.model.name,
                            100.0 * e.model.major,
                            100.0 * e.record.major
                        ))
                    );
                }
                Err(e) => println!("    tidal ellipses: not fitted ({e})"),
            }
        }
        if let Some(v) = &score.run_vs_parent {
            println!("  the run vs the parent: {}", skill(v));
        }
        let run = &score.run.comparison;
        let mut rows: Vec<(&str, &Option<CurrentStatistics>)> = score
            .models()
            .map(|(n, m)| (n, &m.comparison.model))
            .collect();
        rows.push(("observations", &run.record));
        rows.push(("whole record", &score.record));
        for (name, statistics) in rows {
            let Some(v) = statistics else { continue };
            let [u, w] = v.residual;
            println!(
                "  {name:12}: mean {:.1}, median {:.1}, 90 % {:.1}, 99 % {:.1}, largest {:.1} cm/s \
                 ({} samples); {:.0} % under 1 and {:.0} % under 3 cm/s; residual {:.1} cm/s \
                 toward {:.0}°{}",
                100.0 * v.mean_speed,
                100.0 * v.median_speed,
                100.0 * v.p90_speed,
                100.0 * v.p99_speed,
                100.0 * v.max_speed,
                v.n,
                100.0 * v.under_1_cm_s,
                100.0 * v.under_3_cm_s,
                100.0 * u.hypot(w),
                heading(v.residual),
                v.tidal_share
                    .map_or(String::new(), |r| format!("; {:.0} % tide", 100.0 * r))
            );
        }
    }
}

/// A parent model at a gauge: how far it is from the gauge and the run from
/// it, and what its error was on the run's days (`days`, the run's own daily
/// scores) among all the days of its record.
fn print_parent_scores(p: &ParentComparison, days: &[DailySkill]) {
    let what = match p.surface {
        ParentSurface::Own => "the parent itself",
        ParentSurface::AsForced => "the parent as forced (datum, tide correction)",
    };
    let score = |s: &Result<SkillScore, AnalysisError>| match s {
        Ok(v) => format!(
            "centred RMSE {:.1} cm, bias {:+.1} cm ({} samples)",
            100.0 * v.centred_rmse,
            100.0 * v.bias,
            v.n
        ),
        Err(e) => format!("not compared ({e})"),
    };
    println!("  {what} vs observations: {}", score(&p.vs_observations));
    println!("  the run vs {what}: {}", score(&p.model_vs_parent));
    let there = p.on_days_of(days);
    if there.is_empty() || p.daily.len() == there.len() {
        return;
    }
    let errors = || p.daily.iter().map(|d| 100.0 * d.centred_rmse);
    let on_them = match there.as_slice() {
        [day] => format!(
            "on the run's day {:.1} cm, rank {} of {} from its best",
            100.0 * day.centred_rmse,
            p.rank(day.day_unix).unwrap_or_default(),
            p.daily.len()
        ),
        _ => format!(
            "on the run's {} days {:.1} cm",
            there.len(),
            100.0 * DailySkill::rms(&there)
        ),
    };
    println!(
        "    day by day over its {} days: RMS {:.1} cm, {:.1} to {:.1}; {on_them}",
        p.daily.len(),
        100.0 * DailySkill::rms(&p.daily),
        errors().fold(f64::INFINITY, f64::min),
        errors().fold(0.0, f64::max),
    );
}
