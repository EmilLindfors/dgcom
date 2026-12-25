//! The time loop of every run: [`Simulation`](super::Simulation)'s and
//! [`Simulation3D`](super::Simulation3D)'s.
//!
//! The loop decides when to stop, where steps land and when the callback
//! sees the state; a [`TimeStepper`] is one model's step.
//!
//! # Landing
//!
//! A step never crosses a landing time: the end of the run, the next callback
//! time `t_start + k·callback_interval`, or the next multiple of
//! `landing_interval`. `k` counts, so no drift accumulates, and the time after
//! a landing is the landing time itself, not `t + (target − t)`. A step that
//! would leave a sliver before a landing is stretched to it, by at most
//! [`LANDING_SLACK`] of itself: steps that should land exactly (ten steps of
//! 0.1 to 1.0) accumulate round-off, and the sliver would cost a whole step.

use super::runner::{SimulationConfig, SimulationResult};
use crate::time::multirate::LANDING_SLACK;

/// The length of a step.
#[derive(Clone, Copy, Debug)]
pub(super) struct StepLength {
    /// The longest step the stability bounds and `dt_max` allow
    /// ([`SimulationConfig::capped`]): what a run reports, as a step
    /// shortened to land says nothing about the mesh or the flow.
    pub stable: f64,
    /// The step to take, at most `stable`: shorter where the model spreads
    /// the time left to the landing over equal steps.
    pub step: f64,
}

/// One model's step on the [`run`] loop.
pub(super) trait TimeStepper {
    /// What the run advances.
    type State;

    /// The step from `state`, with `left` to the next landing time.
    fn step_length(
        &mut self,
        state: &mut Self::State,
        config: &SimulationConfig,
        left: f64,
    ) -> StepLength;

    /// Advance `state` from `t` by `dt`, limiters and diagnostics included.
    fn step(&mut self, state: &mut Self::State, t: f64, dt: f64);

    /// What is wrong with `state` after a step to `t`, if a value is not
    /// finite. Every later step would carry it on to the end of the run (the
    /// step bounds skip NaN).
    fn blown_up(&mut self, state: &mut Self::State, t: f64) -> Option<String>;
}

impl SimulationConfig {
    /// `dt`, at most `dt_max`; NaN stays NaN.
    pub(super) fn capped(&self, dt: f64) -> f64 {
        match self.dt_max {
            Some(dt_max) if dt > dt_max => dt_max,
            _ => dt,
        }
    }

    /// The equal step that lands after `left` in the fewest steps of at most
    /// `stable`.
    pub(super) fn equal_step(stable: f64, left: f64) -> f64 {
        left / (left / stable * (1.0 - LANDING_SLACK)).ceil().max(1.0)
    }
}

/// Run `stepper` from `t_start` to `t_end`. The callback sees the state at
/// `t_start` and at every callback time, or after every step without a
/// `callback_interval`.
pub(super) fn run<T: TimeStepper>(
    stepper: &mut T,
    config: &SimulationConfig,
    state: &mut T::State,
    t_start: f64,
    t_end: f64,
    mut callback: impl FnMut(&T::State, f64, &T),
) -> SimulationResult {
    let start_wall = std::time::Instant::now();
    let mut t = t_start;
    let mut n_steps = 0;
    let (mut dt_min, mut dt_max) = (f64::INFINITY, 0.0_f64);
    let mut callbacks_done = 0_u64;

    if config.verbose {
        println!("  t_start = {t_start:.4}, t_end = {t_end:.4}");
    }
    callback(state, t, stepper);

    while t < t_end {
        let failure = |error| SimulationResult::failure(t, n_steps, error);
        if let Some(max_steps) = config.max_steps
            && n_steps >= max_steps
        {
            return failure(format!("Maximum step limit ({max_steps}) reached"));
        }
        if let Some(stopped) = config.stopped(t, n_steps) {
            return stopped;
        }

        let next_callback = config
            .callback_interval
            .map(|interval| t_start + (callbacks_done + 1) as f64 * interval);
        let next_multiple = config
            .landing_interval
            .map(|interval| ((t / interval + LANDING_SLACK).floor() + 1.0) * interval);
        let target = [next_callback, next_multiple]
            .into_iter()
            .flatten()
            .fold(t_end, f64::min);

        let StepLength { stable, step } = stepper.step_length(state, config, target - t);
        if stable.is_nan() || stable <= 0.0 {
            return failure(format!(
                "Time step {stable:e} is not positive: the state has blown up"
            ));
        }
        if let Some(least) = config.dt_min
            && stable < least
        {
            return failure(format!(
                "Time step ({stable:.2e}) below minimum ({least:.2e})"
            ));
        }
        dt_min = dt_min.min(stable);
        dt_max = dt_max.max(stable);

        let landed = t + step * (1.0 + LANDING_SLACK) >= target;
        let dt = if landed { target - t } else { step };
        stepper.step(state, t, dt);
        t = if landed { target } else { t + dt };
        n_steps += 1;

        if let Some(error) = stepper.blown_up(state, t) {
            return SimulationResult::failure(t, n_steps, error);
        }

        match next_callback {
            Some(at) if t < at => {}
            due => {
                callback(state, t, stepper);
                callbacks_done += u64::from(due.is_some());
            }
        }

        if config.verbose && n_steps % 100 == 0 {
            println!("  Step {n_steps}: t = {t:.4}, dt = {dt:.2e}");
        }
    }

    let wall_time = start_wall.elapsed().as_secs_f64();
    if config.verbose {
        println!("Simulation complete:");
        println!("  Steps: {n_steps}");
        println!("  Wall time: {wall_time:.2}s");
        println!("  dt range: [{dt_min:.2e}, {dt_max:.2e}]");
    }
    SimulationResult::success(t, n_steps, dt_min, dt_max, wall_time)
}
