//! A parent model at a tide gauge, beside the model nested in it.
//!
//! A nested model passes its parent's tide on: on the shipped cases within
//! 0.5–0.7 cm (`notes/validation.md` P3.4), so its error at a gauge is mostly
//! the parent's. Two more scores say which of the two a number measures:
//!
//! ```text
//! model − gauge  =  (model − parent)  +  (parent − gauge)
//! ```
//!
//! The model against its parent is what the model does by itself: a run that
//! leaves its parent (a boundary walled by mistake) shows there, whatever its
//! score against the gauge. The parent against the gauge is what the run was
//! given, and over the parent's whole record day by day it says whether the
//! run's days are good or bad ones for the parent: a tide with one wrong
//! constituent is right and wrong in turn over the spring–neap cycle.
//!
//! The parent is compared twice where a run changed it ([`ParentSurface`]).

use super::tide_gauge::{DailySkill, GaugeRecord, SkillScore, StationValidationResult};
use super::{AnalysisError, TimeSeries};
use crate::io::{TimeInterpolation, TimeStencil};

/// Which surface of the parent a [`ParentRecord`] holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParentSurface {
    /// The parent's own ζ. It has no datum, so its bias says nothing.
    Own,
    /// What a nested run was given: ζ shifted to the run's datum, its tide
    /// corrected if the run corrected it. The run is to stay close to this
    /// one.
    AsForced,
}

impl ParentSurface {
    /// Its name in `gauge_skill.csv` and `gauge_daily.csv`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Own => "parent",
            Self::AsForced => "parent_as_forced",
        }
    }
}

/// A parent model's surface at a tide gauge, on the gauge's Unix times.
#[derive(Clone, Debug)]
pub struct ParentRecord {
    /// Which surface
    pub surface: ParentSurface,
    /// The parent's finite outputs
    series: TimeSeries,
    /// The longest time between two outputs that is interpolated across (s)
    max_gap: f64,
}

impl ParentRecord {
    /// The parent's outputs `(times[i], values[i])` (Unix times,
    /// increasing), the non-finite ones left out.
    pub fn new(surface: ParentSurface, times: &[f64], values: &[f64]) -> Self {
        let (times, values): (Vec<f64>, Vec<f64>) = times
            .iter()
            .zip(values)
            .filter(|(_, v)| v.is_finite())
            .map(|(&t, &v)| (t, v))
            .unzip();
        let mut steps: Vec<f64> = times.windows(2).map(|w| w[1] - w[0]).collect();
        steps.sort_by(f64::total_cmp);
        let max_gap = steps
            .get(steps.len() / 2)
            .map_or(0.0, |median| 1.5 * median);
        Self {
            surface,
            series: TimeSeries::from_vecs(times, values),
            max_gap,
        }
    }

    /// The same outputs as `surface`, each changed by `change(time, value)`.
    pub fn changed(&self, surface: ParentSurface, change: impl Fn(f64, f64) -> f64) -> Self {
        let times = self.series.times();
        let values: Vec<f64> = times
            .iter()
            .zip(self.series.values())
            .map(|(&t, &v)| change(t, v))
            .collect();
        Self::new(surface, times, &values)
    }

    /// The finite outputs.
    pub fn series(&self) -> &TimeSeries {
        &self.series
    }

    /// The surface at `time`, cubic between the outputs as the nesting takes
    /// it ([`TimeInterpolation::Cubic`]: hourly output of a tide, linear,
    /// would miss 3 % of M2); `None` outside the record and in a gap (longer
    /// than 1.5 times the usual output interval).
    pub fn at(&self, time: f64) -> Option<f64> {
        let times = self.series.times();
        let next = times.partition_point(|&t| t < time);
        if times.get(next) == Some(&time) {
            return Some(self.series.values()[next]);
        }
        if next == 0 || next == times.len() || times[next] - times[next - 1] > self.max_gap {
            return None;
        }
        let stencil = TimeStencil::new(times, time, TimeInterpolation::Cubic)?;
        Some(
            stencil
                .terms()
                .map(|(i, w)| w * self.series.values()[i])
                .sum(),
        )
    }

    /// The parent and `other` at the times of `other` within `span` that the
    /// parent's record covers.
    fn beside(&self, other: &TimeSeries, span: [f64; 2]) -> (TimeSeries, TimeSeries) {
        let (mut times, mut ours, mut theirs) = (Vec::new(), Vec::new(), Vec::new());
        for (&t, &v) in other.times().iter().zip(other.values()) {
            if (span[0]..=span[1]).contains(&t)
                && let Some(parent) = self.at(t)
            {
                times.push(t);
                ours.push(parent);
                theirs.push(v);
            }
        }
        (
            TimeSeries::new(&times, &ours),
            TimeSeries::from_vecs(times, theirs),
        )
    }
}

/// A parent model at a tide gauge against the gauge, and the model nested in
/// it against the parent there.
#[derive(Clone, Debug)]
pub struct ParentComparison {
    /// Which surface of the parent
    pub surface: ParentSurface,
    /// The parent against the observations in the model's window
    pub vs_observations: Result<SkillScore, AnalysisError>,
    /// The model against the parent, at the model's times
    pub model_vs_parent: Result<SkillScore, AnalysisError>,
    /// The parent against the observations day by day, over all the days
    /// that its record and the gauge's share
    pub daily: Vec<DailySkill>,
}

impl ParentComparison {
    /// Compare `parent` with `gauge`, and `model` (the surface at the gauge,
    /// Unix times, the spin-up already cut) with `parent`.
    pub fn compute(parent: &ParentRecord, model: &TimeSeries, gauge: &GaugeRecord) -> Self {
        let skill = |offset: f64, series: &TimeSeries, reference: &TimeSeries| {
            let station = gauge.station.clone().with_datum_offset(offset);
            StationValidationResult::compute(&station, series, reference)
                .map(|r| SkillScore::of(&r))
        };
        let offset = gauge.station.datum_offset;
        let always = [f64::NEG_INFINITY, f64::INFINITY];
        let window = match model.times() {
            [first, .., last] => [*first, *last],
            _ => [f64::INFINITY, f64::NEG_INFINITY],
        };
        let (ours, observed) = parent.beside(&gauge.observed, window);
        let vs_observations = skill(offset, &ours, &observed);
        let (ours, model) = parent.beside(model, always);
        let model_vs_parent = skill(0.0, &model, &ours);
        let (ours, observed) = parent.beside(&gauge.observed, always);
        Self {
            surface: parent.surface,
            vs_observations,
            model_vs_parent,
            daily: DailySkill::per_day(&ours, &observed, offset),
        }
    }

    /// The parent's scores on the days of `model` (the model's own daily
    /// scores): what it was given on them.
    pub fn on_days_of(&self, model: &[DailySkill]) -> Vec<DailySkill> {
        self.daily
            .iter()
            .filter(|d| model.iter().any(|m| m.day_unix == d.day_unix))
            .copied()
            .collect()
    }

    /// Where the parent's day `day_unix` stands among [`Self::daily`] by its
    /// centred RMSE: 1 for its best day, `daily.len()` for its worst; `None`
    /// for a day it has no score on.
    pub fn rank(&self, day_unix: f64) -> Option<usize> {
        let day = self.daily.iter().find(|d| d.day_unix == day_unix)?;
        let better = |d: &&DailySkill| d.centred_rmse < day.centred_rmse;
        Some(1 + self.daily.iter().filter(better).count())
    }
}

#[cfg(test)]
mod tests {
    use super::super::TideGaugeStation;
    use super::*;
    use std::f64::consts::TAU;

    const DAY: f64 = 86_400.0;
    /// 2026-06-01T00:00:00Z
    const T0: f64 = 1_780_272_000.0;

    fn m2(t: f64) -> f64 {
        (TAU * (t - T0) / 44_714.16).cos()
    }

    fn s2(t: f64) -> f64 {
        (TAU * (t - T0) / 43_200.0).sin()
    }

    fn sampled(days: [f64; 2], step: f64, f: impl Fn(f64) -> f64) -> (Vec<f64>, Vec<f64>) {
        let n = ((days[1] - days[0]) * DAY / step).round() as usize;
        (0..=n)
            .map(|i| T0 + days[0] * DAY + step * i as f64)
            .map(|t| (t, f(t)))
            .unzip()
    }

    /// A gauge of M2 and S2 on the datum of a month; a parent of it hourly,
    /// 0.2 m low, with 10 cm of M2 missing and 10 cm of S2 too much: the two
    /// errors add up and cancel in turn over 14.77 days.
    fn gauge_and_parent() -> (GaugeRecord, ParentRecord) {
        let (t, v) = sampled([0.0, 30.0], 600.0, |t| m2(t) + 0.3 * s2(t));
        let gauge = GaugeRecord::new(TideGaugeStation::new("g", 8.0, 63.0), &t, &v);
        let (t, v) = sampled([0.0, 30.0], 3600.0, |t| 0.9 * m2(t) + 0.4 * s2(t) - 0.2);
        (gauge, ParentRecord::new(ParentSurface::Own, &t, &v))
    }

    /// The model's error splits into its own and its parent's, and the
    /// parent's days over the record show what its day was worth.
    #[test]
    fn a_nested_models_error_is_split_into_its_own_and_its_parents() {
        let (gauge, parent) = gauge_and_parent();
        // As the run was given it: back on the datum, M2 corrected
        let forced = parent.changed(ParentSurface::AsForced, |t, v| v + 0.2 + 0.1 * m2(t));
        // The run: what it was given with 1 cm of its own at M4, from 03:00
        // on 11 June to its end
        let m4 = |t: f64| (TAU * (t - T0) / 22_357.08).cos();
        let given = |t: f64| m2(t) + 0.4 * s2(t);
        let (t, v) = sampled([10.125, 11.0], 600.0, |t| given(t) + 0.01 * m4(t));
        let model = TimeSeries::new(&t, &v);

        let own = ParentComparison::compute(&parent, &model, &gauge);
        let as_forced = ParentComparison::compute(&forced, &model, &gauge);
        let (p, f) = (
            own.vs_observations.as_ref().unwrap(),
            as_forced.vs_observations.as_ref().unwrap(),
        );
        println!("parent {p:?}\nforced {f:?}");
        assert_eq!(p.n, t.len(), "every observation in the run's window");
        assert!((p.bias + 0.2).abs() < 0.03, "{p:?}");
        assert!((f.centred_rmse - 0.1 / 2f64.sqrt()).abs() < 0.005, "{f:?}");
        assert!(f.bias.abs() < 0.03, "{f:?}");
        // The run against what it was given: its own M4 and nothing else
        // (M2's hourly outputs, cubic between them, are within 1e-4)
        let r = as_forced.model_vs_parent.as_ref().unwrap();
        assert_eq!(r.n, t.len());
        assert!(
            (r.centred_rmse - 0.01 / 2f64.sqrt()).abs() < 5e-4 && r.bias.abs() < 2e-3,
            "{r:?}"
        );
        // ... and against the parent's own surface, the correction too
        assert!(own.model_vs_parent.as_ref().unwrap().centred_rmse > 0.06);

        // The parent's error over the record: 10 cm of M2 against 10 cm of
        // S2, out of phase by a cycle in 14.77 days
        assert_eq!(own.daily.len(), 30);
        let errors = || own.daily.iter().map(|d| d.centred_rmse);
        let (lo, hi) = (
            errors().fold(f64::MAX, f64::min),
            errors().fold(0.0, f64::max),
        );
        assert!(lo < 0.02 && (hi - 0.14).abs() < 0.01, "{lo} to {hi}");
        // The run's one day among them
        let days = DailySkill::per_day(&model, &gauge.observed, 0.0);
        let there = own.on_days_of(&days);
        assert_eq!(there.len(), 1);
        assert_eq!(there[0].day_unix, T0 + 10.0 * DAY);
        let rank = own.rank(T0 + 10.0 * DAY).unwrap();
        let better = errors().filter(|&e| e < there[0].centred_rmse).count();
        assert_eq!(rank, better + 1);
        assert_eq!(own.rank(T0 + 40.0 * DAY), None);
        let ranks: Vec<usize> = own
            .daily
            .iter()
            .filter_map(|d| own.rank(d.day_unix))
            .collect();
        assert!(ranks.contains(&1) && ranks.contains(&30));
    }

    /// The gauge's datum offset is the gauge's: it moves the parent's bias
    /// against the observations, and not the model's against the parent.
    #[test]
    fn the_gauges_datum_offset_does_not_enter_the_model_against_its_parent() {
        let (gauge, parent) = gauge_and_parent();
        let (t, v) = sampled([3.0, 5.0], 3600.0, |t| 0.9 * m2(t) + 0.4 * s2(t) - 0.2);
        let model = TimeSeries::new(&t, &v);
        let raised = GaugeRecord {
            station: gauge.station.clone().with_datum_offset(0.5),
            ..gauge.clone()
        };
        let [plain, offset] =
            [&gauge, &raised].map(|g| ParentComparison::compute(&parent, &model, g));
        let bias = |s: &Result<SkillScore, AnalysisError>| s.as_ref().unwrap().bias;
        let moved = bias(&offset.vs_observations) - bias(&plain.vs_observations);
        assert!((moved + 0.5).abs() < 1e-12, "{moved}");
        assert_eq!(bias(&offset.model_vs_parent), 0.0);
        assert!((offset.daily[4].bias - plain.daily[4].bias + 0.5).abs() < 1e-12);
    }

    /// Nothing is interpolated across a gap in the parent's record or
    /// outside it, so a run outside it has no score, not a wrong one.
    #[test]
    fn a_gap_in_the_parents_record_is_not_scored() {
        let (t, mut v) = sampled([0.0, 4.0], 3600.0, m2);
        v[50] = f64::NAN;
        let gap = [t[49], t[51]];
        let parent = ParentRecord::new(ParentSurface::Own, &t, &v);
        assert_eq!(parent.series().len(), 96);
        assert_eq!(parent.at(gap[0]), Some(v[49]));
        for t in [gap[0] + 600.0, t[50], T0 - 1.0, T0 + 4.0 * DAY + 1.0] {
            assert_eq!(parent.at(t), None, "{t}");
        }
        // Beside the gap the cubic goes through the outputs on both sides of
        // it: its error bound max|f⁗|/4! ∏|t − tᵢ| is 2.6 mm at most there
        for step in [600.0, 1800.0, 3000.0] {
            let at = gap[1] + step;
            let nodes: f64 = [t[49], t[51], t[52], t[53]]
                .map(|t| (at - t).abs())
                .iter()
                .product();
            let bound = (TAU / 44_714.16).powi(4) / 24.0 * nodes;
            assert!(bound < 2.6e-3);
            assert!((parent.at(at).unwrap() - m2(at)).abs() < bound);
        }

        let gauge = GaugeRecord::new(TideGaugeStation::new("g", 8.0, 63.0), &t, &{
            let mut all = v.clone();
            all[50] = m2(t[50]);
            all
        });
        let model = |days: [f64; 2]| {
            let (t, v) = sampled(days, 3600.0, m2);
            TimeSeries::new(&t, &v)
        };
        let over = ParentComparison::compute(&parent, &model([2.0, 3.0]), &gauge);
        assert_eq!(over.vs_observations.unwrap().n, 24, "25 hours less the gap");
        assert_eq!(over.model_vs_parent.unwrap().n, 24);
        let after = ParentComparison::compute(&parent, &model([10.0, 11.0]), &gauge);
        assert!(after.vs_observations.is_err() && after.model_vs_parent.is_err());
        assert_eq!(after.daily.len(), 4);

        let empty = ParentRecord::new(ParentSurface::Own, &[], &[]);
        assert_eq!(empty.at(T0), None);
        let one = ParentRecord::new(ParentSurface::Own, &[T0], &[1.0]);
        assert_eq!((one.at(T0), one.at(T0 + 1.0)), (Some(1.0), None));
    }
}
