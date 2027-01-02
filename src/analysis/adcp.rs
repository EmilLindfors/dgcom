//! Measured currents: a current meter's or an ADCP's record, and a model's
//! current against it.
//!
//! [`CurrentComparison`] is to a current what
//! [`GaugeComparison`](super::GaugeComparison) is to a surface:
//!
//! - **The series** ([`CurrentSkill`]): the two velocities paired by time
//!   ([`CurrentTimeSeries::paired_by_time`]), their vector difference, and
//!   Kundu's complex correlation (Kundu 1976, *Ekman veering observed near
//!   the ocean bottom*, J. Phys. Oceanogr. 6), which takes the angle between
//!   them apart from how alike they are.
//! - **The tide** ([`EllipseDifference`]): each constituent's ellipse against
//!   the record's ([`TidalEllipse::complex_difference`]).
//! - **What a site survey prints** ([`CurrentStatistics`]): the mean and the
//!   largest speed, the time in nearly still water, the residual current and
//!   the tide's share. They compare where no series can: a survey's report
//!   has the statistics of its weeks and not the record. With them the
//!   median and the speeds of 90 and 99 % of the time: how strong the current
//!   is depends less on the mesh than when it is so (`notes/farm.md`,
//!   "Viscosity does not settle the hourly current").
//!
//! Velocities are east and north, in m/s; times are Unix seconds.

use super::{AnalysisError, EllipseFit, HarmonicAnalysis, TidalEllipse};

/// Metadata for a current measurement station.
///
/// Stores location, name, and depth information.
#[derive(Clone, Debug)]
pub struct ADCPStation {
    /// Station identifier/name
    pub name: String,
    /// Longitude (degrees East)
    pub longitude: f64,
    /// Latitude (degrees North)
    pub latitude: f64,
    /// Local x-coordinate in model domain (computed from projection)
    pub x: Option<f64>,
    /// Local y-coordinate in model domain (computed from projection)
    pub y: Option<f64>,
    /// Where in the water it measures (m below mean sea level, positive
    /// down); `None` for a depth mean
    pub depth: Option<f64>,
    /// Water depth at station (m)
    pub water_depth: Option<f64>,
    /// Station ID in external database
    pub external_id: Option<String>,
}

impl ADCPStation {
    /// Create a new ADCP station.
    ///
    /// # Arguments
    /// * `name` - Station name/identifier
    /// * `longitude` - Longitude in degrees East
    /// * `latitude` - Latitude in degrees North
    pub fn new(name: impl Into<String>, longitude: f64, latitude: f64) -> Self {
        Self {
            name: name.into(),
            longitude,
            latitude,
            x: None,
            y: None,
            depth: None,
            water_depth: None,
            external_id: None,
        }
    }

    /// Set local model coordinates.
    pub fn with_local_coords(mut self, x: f64, y: f64) -> Self {
        self.x = Some(x);
        self.y = Some(y);
        self
    }

    /// Set the depth it measures at (m below mean sea level).
    pub fn with_depth(mut self, depth: f64) -> Self {
        self.depth = Some(depth);
        self
    }

    /// Set water depth at station.
    pub fn with_water_depth(mut self, water_depth: f64) -> Self {
        self.water_depth = Some(water_depth);
        self
    }

    /// Set external database ID.
    pub fn with_external_id(mut self, id: impl Into<String>) -> Self {
        self.external_id = Some(id.into());
        self
    }

    /// Check if local coordinates are set.
    pub fn has_local_coords(&self) -> bool {
        self.x.is_some() && self.y.is_some()
    }

    /// Get local coordinates (x, y).
    ///
    /// # Panics
    /// Panics if local coordinates are not set.
    pub fn local_coords(&self) -> (f64, f64) {
        (
            self.x.expect("Local x-coordinate not set"),
            self.y.expect("Local y-coordinate not set"),
        )
    }
}

/// A single current measurement point (u, v at time t).
#[derive(Clone, Copy, Debug)]
pub struct CurrentPoint {
    /// Time in seconds
    pub time: f64,
    /// Eastward velocity component (m/s)
    pub u: f64,
    /// Northward velocity component (m/s)
    pub v: f64,
}

impl CurrentPoint {
    /// Create a new current measurement point.
    pub fn new(time: f64, u: f64, v: f64) -> Self {
        Self { time, u, v }
    }

    /// Compute current speed.
    #[inline]
    pub fn speed(&self) -> f64 {
        (self.u * self.u + self.v * self.v).sqrt()
    }

    /// Compute current direction in radians (0 = East, π/2 = North).
    #[inline]
    pub fn direction(&self) -> f64 {
        self.v.atan2(self.u)
    }

    /// Compute current direction in degrees (0 = East, 90 = North).
    #[inline]
    pub fn direction_degrees(&self) -> f64 {
        self.direction().to_degrees()
    }

    /// Compute current direction in oceanographic convention (0 = North, 90 = East).
    #[inline]
    pub fn direction_oceanographic(&self) -> f64 {
        let dir = 90.0 - self.direction_degrees();
        if dir < 0.0 {
            dir + 360.0
        } else if dir >= 360.0 {
            dir - 360.0
        } else {
            dir
        }
    }
}

/// Time series of current velocity measurements.
///
/// Stores (time, u, v) triplets with optional location and name.
#[derive(Clone, Debug)]
pub struct CurrentTimeSeries {
    /// The current data points
    pub data: Vec<CurrentPoint>,
    /// Optional (x, y) location coordinates
    pub location: Option<(f64, f64)>,
    /// Optional name/identifier
    pub name: Option<String>,
}

impl CurrentTimeSeries {
    /// Create a new current time series from parallel arrays.
    ///
    /// # Arguments
    /// * `times` - Time values in seconds
    /// * `u` - Eastward velocity component (m/s)
    /// * `v` - Northward velocity component (m/s)
    ///
    /// # Panics
    /// Panics if arrays have different lengths.
    pub fn new(times: &[f64], u: &[f64], v: &[f64]) -> Self {
        assert_eq!(times.len(), u.len(), "times and u must have same length");
        assert_eq!(times.len(), v.len(), "times and v must have same length");

        let data = times
            .iter()
            .zip(u.iter())
            .zip(v.iter())
            .map(|((&t, &u), &v)| CurrentPoint::new(t, u, v))
            .collect();

        Self {
            data,
            location: None,
            name: None,
        }
    }

    /// Set location coordinates.
    pub fn with_location(mut self, x: f64, y: f64) -> Self {
        self.location = Some((x, y));
        self
    }

    /// Set name/identifier.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Number of data points.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Check if empty.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Duration of the time series (last time - first time).
    pub fn duration(&self) -> f64 {
        if self.data.is_empty() {
            return 0.0;
        }
        self.data.last().unwrap().time - self.data.first().unwrap().time
    }

    /// Get times as a vector.
    pub fn times(&self) -> Vec<f64> {
        self.data.iter().map(|p| p.time).collect()
    }

    /// Get u-component as a vector.
    pub fn u_values(&self) -> Vec<f64> {
        self.data.iter().map(|p| p.u).collect()
    }

    /// Get v-component as a vector.
    pub fn v_values(&self) -> Vec<f64> {
        self.data.iter().map(|p| p.v).collect()
    }

    /// Get speeds as a vector.
    pub fn speeds(&self) -> Vec<f64> {
        self.data.iter().map(|p| p.speed()).collect()
    }

    /// Get directions as a vector (radians, mathematical convention).
    pub fn directions(&self) -> Vec<f64> {
        self.data.iter().map(|p| p.direction()).collect()
    }

    /// Mean u-component.
    pub fn mean_u(&self) -> f64 {
        if self.data.is_empty() {
            return 0.0;
        }
        self.data.iter().map(|p| p.u).sum::<f64>() / self.data.len() as f64
    }

    /// Mean v-component.
    pub fn mean_v(&self) -> f64 {
        if self.data.is_empty() {
            return 0.0;
        }
        self.data.iter().map(|p| p.v).sum::<f64>() / self.data.len() as f64
    }

    /// Mean speed.
    pub fn mean_speed(&self) -> f64 {
        if self.data.is_empty() {
            return 0.0;
        }
        self.data.iter().map(|p| p.speed()).sum::<f64>() / self.data.len() as f64
    }

    /// The usual time between two samples (s): the median, 0 for fewer than
    /// two.
    pub fn step(&self) -> f64 {
        let mut steps: Vec<f64> = self
            .data
            .windows(2)
            .map(|w| w[1].time - w[0].time)
            .collect();
        steps.sort_by(f64::total_cmp);
        steps.get(steps.len() / 2).copied().unwrap_or(0.0)
    }

    /// The samples from `first` to `last` (s, both included).
    pub fn between(&self, first: f64, last: f64) -> Self {
        Self {
            data: self
                .data
                .iter()
                .filter(|p| (first..=last).contains(&p.time))
                .copied()
                .collect(),
            ..self.clone()
        }
    }

    /// The current at `time`, linear between the samples around it if they
    /// are no farther apart than `gap` (s); `None` in a longer gap and
    /// outside the series.
    fn at(&self, time: f64, gap: f64) -> Option<CurrentPoint> {
        let i = self.data.partition_point(|p| p.time < time);
        let b = self.data.get(i)?;
        if b.time == time {
            return Some(*b);
        }
        let a = self.data.get(i.checked_sub(1)?)?;
        (b.time - a.time <= gap).then(|| {
            let w = (time - a.time) / (b.time - a.time);
            CurrentPoint::new(time, a.u + w * (b.u - a.u), a.v + w * (b.v - a.v))
        })
    }

    /// `a` and `b` (sorted times) on one time axis, for [`CurrentSkill`]:
    /// at the samples of the one with the longer [`Self::step`] (`b`'s if
    /// they are equal), the other linearly interpolated between its samples
    /// there. Samples outside the other or in a gap of it, longer than 1.5
    /// times its step, are left out.
    ///
    /// The coarser one's samples, because a line between them is not the
    /// current: hourly output of a tide, interpolated to a meter's ten
    /// minutes, is off by up to 3 % of M2 and 13 % of M4 (`(ωΔt)²/8`).
    pub fn paired_by_time(a: &Self, b: &Self) -> (Self, Self) {
        let onto = |coarse: &Self, fine: &Self| {
            let gap = 1.5 * fine.step();
            let (on, at): (Vec<_>, Vec<_>) = coarse
                .data
                .iter()
                .filter_map(|p| Some((*p, fine.at(p.time, gap)?)))
                .unzip();
            let with = |data, source: &Self| Self {
                data,
                location: source.location,
                name: source.name.clone(),
            };
            (with(on, coarse), with(at, fine))
        };
        if a.step() > b.step() {
            onto(a, b)
        } else {
            let (b, a) = onto(b, a);
            (a, b)
        }
    }
}

/// The skill of a current against a reference over their paired samples
/// ([`CurrentTimeSeries::paired_by_time`]), with `w = u + iv` the one and
/// `w₀` the other.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CurrentSkill {
    /// Paired samples
    pub n: usize,
    /// The vector difference, `√⟨|w − w₀|²⟩` (m/s)
    pub rms_difference: f64,
    /// ... and what it is to be held against, `√⟨|w₀|²⟩` (m/s): a current at
    /// rest has a difference of this
    pub rms_reference: f64,
    /// The mean difference, east and north (m/s)
    pub bias: [f64; 2],
    /// Root-mean-square difference of the speeds (m/s)
    pub speed_rmse: f64,
    /// Mean difference of the speeds (m/s)
    pub speed_bias: f64,
    /// Kundu's complex correlation, `|⟨w₀* w⟩| / √(⟨|w|²⟩ ⟨|w₀|²⟩)`: 1 for a
    /// current that is the reference turned and scaled; 0 if either is at
    /// rest
    pub correlation: f64,
    /// Its angle: how far the current is turned from the reference
    /// (degrees anticlockwise, −180 to 180), each sample weighted with the
    /// speeds
    pub veering_deg: f64,
}

impl CurrentSkill {
    /// The skill of `series` against `reference`.
    ///
    /// # Errors
    /// [`AnalysisError::TooFewPairedSamples`] with fewer than two pairs.
    pub fn compute(
        series: &CurrentTimeSeries,
        reference: &CurrentTimeSeries,
    ) -> Result<Self, AnalysisError> {
        let (series, reference) = CurrentTimeSeries::paired_by_time(series, reference);
        let n = series.len();
        if n < 2 {
            return Err(AnalysisError::TooFewPairedSamples {
                station: reference.name.unwrap_or_else(|| "the current".into()),
            });
        }
        let pairs = || series.data.iter().zip(&reference.data);
        let mean = |f: &dyn Fn(&CurrentPoint, &CurrentPoint) -> f64| {
            pairs().map(|(w, w0)| f(w, w0)).sum::<f64>() / n as f64
        };
        let square = |p: &CurrentPoint| p.u * p.u + p.v * p.v;
        let (own, theirs) = (mean(&|w, _| square(w)), mean(&|_, w0| square(w0)));
        // ⟨w₀* w⟩
        let (re, im) = (
            mean(&|w, w0| w0.u * w.u + w0.v * w.v),
            mean(&|w, w0| w0.u * w.v - w0.v * w.u),
        );
        let scale = (own * theirs).sqrt();
        Ok(Self {
            n,
            rms_difference: mean(&|w, w0| (w.u - w0.u).powi(2) + (w.v - w0.v).powi(2)).sqrt(),
            rms_reference: theirs.sqrt(),
            bias: [mean(&|w, w0| w.u - w0.u), mean(&|w, w0| w.v - w0.v)],
            speed_rmse: mean(&|w, w0| (w.speed() - w0.speed()).powi(2)).sqrt(),
            speed_bias: mean(&|w, w0| w.speed() - w0.speed()),
            correlation: if scale > 0.0 {
                re.hypot(im) / scale
            } else {
                0.0
            },
            veering_deg: im.atan2(re).to_degrees(),
        })
    }
}

/// What a site survey's report prints of a current, and its speed's
/// distribution.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CurrentStatistics {
    /// Samples
    pub n: usize,
    /// Mean speed (m/s)
    pub mean_speed: f64,
    /// Median speed (m/s)
    pub median_speed: f64,
    /// The speed that 90 % of the samples are at or under (m/s)
    pub p90_speed: f64,
    /// ... and 99 %: close to the largest for fewer than some hundred samples
    pub p99_speed: f64,
    /// Largest speed of a sample (m/s)
    pub max_speed: f64,
    /// Share of the samples under 1 cm/s
    pub under_1_cm_s: f64,
    /// Share of the samples under 3 cm/s
    pub under_3_cm_s: f64,
    /// The mean current, east and north (m/s)
    pub residual: [f64; 2],
    /// The tide's share of the current's variance, from its fit
    /// ([`EllipseFit::r_squared`]), if it has one
    pub tidal_share: Option<f64>,
}

impl CurrentStatistics {
    /// The statistics of `series`, whose tide is `fit`; `None` if it is
    /// empty.
    pub fn of(series: &CurrentTimeSeries, fit: Option<&EllipseFit>) -> Option<Self> {
        if series.is_empty() {
            return None;
        }
        let mut speeds = series.speeds();
        speeds.sort_by(f64::total_cmp);
        let under = |v: f64| speeds.iter().filter(|&&s| s < v).count() as f64 / speeds.len() as f64;
        Some(Self {
            n: series.len(),
            mean_speed: series.mean_speed(),
            median_speed: quantile(&speeds, 0.5),
            p90_speed: quantile(&speeds, 0.9),
            p99_speed: quantile(&speeds, 0.99),
            max_speed: speeds.iter().copied().fold(0.0, f64::max),
            under_1_cm_s: under(0.01),
            under_3_cm_s: under(0.03),
            residual: [series.mean_u(), series.mean_v()],
            tidal_share: fit.map(|f| f.r_squared(&series.u_values(), &series.v_values())),
        })
    }
}

/// The value that the share `p` of `sorted` (ascending, not empty) is at or
/// under, linear between the samples: the `k`-th of `n` stands at
/// `p = k/(n − 1)` (Hyndman & Fan 1996, *Sample quantiles in statistical
/// packages*, Am. Stat. 50, definition 7; NumPy's default).
fn quantile(sorted: &[f64], p: f64) -> f64 {
    let at = p * (sorted.len() - 1) as f64;
    let (below, above) = (sorted[at.floor() as usize], sorted[at.ceil() as usize]);
    below + at.fract() * (above - below)
}

/// A measured current: its finite samples (Unix times) and their tidal
/// ellipses over the whole record.
#[derive(Clone, Debug)]
pub struct CurrentRecord {
    /// Where it was measured
    pub station: ADCPStation,
    /// The finite samples
    pub observed: CurrentTimeSeries,
    /// [`HarmonicAnalysis::fit_currents_with_reference`] of them, with the
    /// constituents of a gauge's record
    pub fit: Result<EllipseFit, AnalysisError>,
}

impl CurrentRecord {
    /// `station`'s samples (Unix times, increasing), the non-finite ones
    /// (gaps) left out, and their whole-record fit.
    pub fn new(station: ADCPStation, samples: &CurrentTimeSeries) -> Self {
        let mut observed = samples.clone().with_name(station.name.clone());
        observed.data.retain(|p| p.u.is_finite() && p.v.is_finite());
        let fit = HarmonicAnalysis::fit_currents_with_reference(
            &HarmonicAnalysis::GAUGE_RECORD,
            &observed,
            None,
        );
        Self {
            station,
            observed,
            fit,
        }
    }

    /// Length of the record (days).
    pub fn days(&self) -> f64 {
        self.observed.duration() / 86_400.0
    }
}

/// One constituent's ellipse in a model and in the record.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EllipseDifference {
    /// The model's
    pub model: TidalEllipse,
    /// The record's
    pub record: TidalEllipse,
}

impl EllipseDifference {
    /// The complex difference `|ΔW|` (m/s,
    /// [`TidalEllipse::complex_difference`]).
    pub fn complex_difference(&self) -> f64 {
        self.model.complex_difference(&self.record)
    }
}

/// A model's current against a record: the skill against the observations
/// and against the record's own tide (its whole-record fit, which takes the
/// weather and the eddies out), the tidal ellipses, and the statistics.
#[derive(Clone, Debug)]
pub struct CurrentComparison {
    /// The model's ellipses
    /// ([`HarmonicAnalysis::fit_currents_with_reference`] of the
    /// constituents it carries, with the record's ratios)
    pub model_fit: Result<EllipseFit, AnalysisError>,
    /// Each constituent of the model's fit that the record's has
    pub ellipses: Vec<EllipseDifference>,
    /// Against the observations
    pub vs_observations: Result<CurrentSkill, AnalysisError>,
    /// Against the record's tidal prediction at the model's times
    pub vs_prediction: Result<CurrentSkill, AnalysisError>,
    /// The model's statistics (`None` without a sample)
    pub model: Option<CurrentStatistics>,
    /// The record's over the samples paired with the model's (`None` where
    /// the two do not overlap)
    pub record: Option<CurrentStatistics>,
}

impl CurrentComparison {
    /// Compare `model` (the current at the station, Unix times, the spin-up
    /// already cut) with `record`. `candidates` are the constituents the
    /// model's record carries, in priority order
    /// ([`HarmonicAnalysis::station_candidates`]).
    pub fn compute(
        model: &CurrentTimeSeries,
        record: &CurrentRecord,
        candidates: &[&'static str],
    ) -> Self {
        let record_fit = record.fit.as_ref().ok();
        let model_fit =
            HarmonicAnalysis::fit_currents_with_reference(candidates, model, record_fit);
        let ellipses = match (&model_fit, record_fit) {
            (Ok(m), Some(r)) => m
                .ellipses
                .iter()
                .filter_map(|&model| {
                    let record = *r.get(model.name)?;
                    Some(EllipseDifference { model, record })
                })
                .collect(),
            _ => Vec::new(),
        };
        let vs_prediction = match &record.fit {
            Ok(fit) => {
                let times = model.times();
                let (u, v) = fit.predict(&times);
                CurrentSkill::compute(model, &CurrentTimeSeries::new(&times, &u, &v))
            }
            Err(e) => Err(e.clone()),
        };
        let (_, paired) = CurrentTimeSeries::paired_by_time(model, &record.observed);
        Self {
            ellipses,
            vs_observations: CurrentSkill::compute(model, &record.observed),
            vs_prediction,
            model: CurrentStatistics::of(model, model_fit.as_ref().ok()),
            record: CurrentStatistics::of(&paired, None),
            model_fit,
        }
    }

    /// Root sum of squares of the constituents' `|ΔW|` (m/s).
    pub fn rss_difference(&self) -> f64 {
        self.ellipses
            .iter()
            .map(|e| e.complex_difference().powi(2))
            .sum::<f64>()
            .sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{ReferenceConstant, ReferenceFit};
    use std::f64::consts::PI;

    #[test]
    fn test_adcp_station_creation() {
        let station = ADCPStation::new("Test", 8.5, 63.5)
            .with_depth(20.0)
            .with_water_depth(50.0)
            .with_local_coords(1000.0, 2000.0);

        assert_eq!(station.name, "Test");
        assert_eq!(station.longitude, 8.5);
        assert_eq!(station.latitude, 63.5);
        assert_eq!(station.depth, Some(20.0));
        assert_eq!(station.water_depth, Some(50.0));
        assert!(station.has_local_coords());
        assert_eq!(station.local_coords(), (1000.0, 2000.0));
    }

    #[test]
    fn test_current_point() {
        let p = CurrentPoint::new(0.0, 1.0, 0.0);
        assert!((p.speed() - 1.0).abs() < 1e-10);
        assert!(p.direction().abs() < 1e-10); // 0 = East

        let p2 = CurrentPoint::new(0.0, 0.0, 1.0);
        assert!((p2.speed() - 1.0).abs() < 1e-10);
        assert!((p2.direction() - PI / 2.0).abs() < 1e-10); // π/2 = North

        let p3 = CurrentPoint::new(0.0, 1.0, 1.0);
        assert!((p3.speed() - 2.0_f64.sqrt()).abs() < 1e-10);
        assert!((p3.direction() - PI / 4.0).abs() < 1e-10); // 45°
    }

    #[test]
    fn test_current_time_series() {
        let times = vec![0.0, 3600.0, 7200.0];
        let u = vec![1.0, 0.5, 0.0];
        let v = vec![0.0, 0.5, 1.0];

        let ts = CurrentTimeSeries::new(&times, &u, &v).with_name("Test");

        assert_eq!(ts.len(), 3);
        assert!((ts.duration() - 7200.0).abs() < 1e-10);
        assert!((ts.mean_u() - 0.5).abs() < 1e-10);
        assert!((ts.mean_v() - 0.5).abs() < 1e-10);
    }

    fn five_samples() -> CurrentTimeSeries {
        CurrentTimeSeries::new(
            &[0.0, 1.0, 2.0, 3.0, 4.0],
            &[0.5, 0.3, 0.1, -0.1, 0.2],
            &[0.1, 0.2, 0.3, 0.2, 0.1],
        )
    }

    /// `series` turned by `angle` (degrees anticlockwise) and scaled.
    fn turned(series: &CurrentTimeSeries, angle: f64, scale: f64) -> CurrentTimeSeries {
        let (sin, cos) = angle.to_radians().sin_cos();
        let data = series.data.iter().map(|p| {
            CurrentPoint::new(
                p.time,
                scale * (p.u * cos - p.v * sin),
                scale * (p.u * sin + p.v * cos),
            )
        });
        CurrentTimeSeries {
            data: data.collect(),
            ..series.clone()
        }
    }

    #[test]
    fn a_current_against_itself_has_no_difference() {
        let w = five_samples();
        let s = CurrentSkill::compute(&w, &w).unwrap();
        assert_eq!((s.n, s.rms_difference, s.speed_rmse), (5, 0.0, 0.0));
        assert_eq!((s.bias, s.speed_bias), ([0.0; 2], 0.0));
        assert!((s.correlation - 1.0).abs() < 1e-15 && s.veering_deg == 0.0);
        // √(mean of 0.26, 0.13, 0.10, 0.05, 0.05)
        assert!((s.rms_reference - 0.118_f64.sqrt()).abs() < 1e-15);
    }

    /// A current that is the record turned by an angle and scaled keeps its
    /// correlation, and the veering is the angle, anticlockwise positive.
    #[test]
    fn a_turned_current_veers_by_its_angle() {
        let w = five_samples();
        for (angle, scale) in [(30.0, 1.0), (-75.0, 0.5), (90.0, 2.0)] {
            let s = CurrentSkill::compute(&turned(&w, angle, scale), &w).unwrap();
            assert!((s.correlation - 1.0).abs() < 1e-14, "{s:?}");
            assert!((s.veering_deg - angle).abs() < 1e-12, "{s:?}");
            // |s e^{iα} − 1| of every sample
            let a: f64 = angle.to_radians();
            let factor = (1.0 + scale * scale - 2.0 * scale * a.cos()).sqrt();
            assert!((s.rms_difference - factor * s.rms_reference).abs() < 1e-14);
            let speed = (scale - 1.0) * w.mean_speed();
            assert!((s.speed_bias - speed).abs() < 1e-15);
        }
        // The opposite current: the same speeds, half a turn away
        let s = CurrentSkill::compute(&turned(&w, 180.0, 1.0), &w).unwrap();
        assert!(s.speed_rmse < 1e-15 && (s.veering_deg.abs() - 180.0).abs() < 1e-12);
        // Still water is as far from the record as the record is fast
        let still = CurrentTimeSeries::new(&w.times(), &[0.0; 5], &[0.0; 5]);
        let s = CurrentSkill::compute(&still, &w).unwrap();
        assert_eq!(s.rms_difference, s.rms_reference);
        assert_eq!(s.correlation, 0.0);
    }

    /// The finer series is interpolated to the coarser one's samples, either
    /// way round, inside its span and outside its gaps.
    #[test]
    fn series_pair_at_the_coarser_ones_samples() {
        let hourly = CurrentTimeSeries::new(
            &[0.0, 60.0, 120.0, 180.0, 240.0],
            &[0.0, 1.0, 3.0, 5.0, 7.0],
            &[1.0, 1.0, -1.0, 0.0, 0.0],
        );
        // Every 10 from 5 to 205, without 115 to 135 (a gap of 40)
        let times: Vec<f64> = (0..=20)
            .map(|i| 5.0 + 10.0 * f64::from(i))
            .filter(|t| !(110.0..140.0).contains(t))
            .collect();
        let half: Vec<f64> = times.iter().map(|t| 0.5 * t).collect();
        let fine = CurrentTimeSeries::new(&times, &half, &times);
        assert_eq!((hourly.step(), fine.step()), (60.0, 10.0));
        let (a, b) = CurrentTimeSeries::paired_by_time(&hourly, &fine);
        assert_eq!(a.times(), [60.0, 180.0]);
        assert_eq!(b.times(), a.times());
        assert_eq!(a.u_values(), [1.0, 5.0]);
        assert_eq!((b.u_values(), b.v_values()), (vec![30.0, 90.0], a.times()));
        let (b2, a2) = CurrentTimeSeries::paired_by_time(&fine, &hourly);
        assert_eq!((a2.data.len(), a2.times()), (2, a.times()));
        assert_eq!(b2.u_values(), b.u_values());
        // One pair is no comparison
        let short = hourly.between(60.0, 120.0);
        assert_eq!(short.len(), 2);
        assert!(matches!(
            CurrentSkill::compute(&short, &fine),
            Err(AnalysisError::TooFewPairedSamples { .. })
        ));
    }

    #[test]
    fn statistics_of_a_current() {
        let w = CurrentTimeSeries::new(
            &[0.0, 1.0, 2.0, 3.0],
            &[0.003, 0.0, 0.3, -0.1],
            &[0.004, -0.02, 0.4, 0.0],
        );
        let s = CurrentStatistics::of(&w, None).unwrap();
        assert_eq!((s.n, s.max_speed), (4, 0.5));
        assert!((s.mean_speed - (0.005 + 0.02 + 0.5 + 0.1) / 4.0).abs() < 1e-15);
        assert_eq!((s.under_1_cm_s, s.under_3_cm_s), (0.25, 0.5));
        // 0.005, 0.02, 0.1 and 0.5 stand at 0, 1/3, 2/3 and 1
        for (speed, exact) in [
            (s.median_speed, 0.06),
            (s.p90_speed, 0.1 + 0.7 * 0.4),
            (s.p99_speed, 0.1 + 0.97 * 0.4),
        ] {
            assert!((speed - exact).abs() < 1e-15, "{speed} {exact}");
        }
        assert!((s.residual[0] - 0.203 / 4.0).abs() < 1e-15);
        assert!((s.residual[1] - 0.384 / 4.0).abs() < 1e-15);
        assert!(CurrentStatistics::of(&w.between(9.0, 10.0), None).is_none());
        // One sample is its own distribution
        let one = CurrentStatistics::of(&w.between(2.0, 2.0), None).unwrap();
        assert_eq!(
            [one.median_speed, one.p90_speed, one.p99_speed],
            [one.max_speed; 3]
        );
    }

    /// A tide `A cos ωt` along a line has the speed `|A cos ωt|`, which is
    /// under `A sin(πp/2)` for the share `p` of the time; the tide an hour
    /// late is another series of the same distribution.
    #[test]
    fn a_tides_speeds_have_their_distribution_whenever_they_come() {
        let (a, period, n) = (0.4, 12.42 * 3600.0, 20_000);
        let times: Vec<f64> = (0..n)
            .map(|k| 10.0 * period * k as f64 / n as f64)
            .collect();
        let tide = |late: f64| {
            let w: Vec<f64> = times
                .iter()
                .map(|t| a * (2.0 * PI * (t - late) / period).cos())
                .collect();
            let [u, v] = [0.6, 0.8].map(|d| w.iter().map(|w| d * w).collect::<Vec<_>>());
            CurrentTimeSeries::new(&times, &u, &v)
        };
        let (on_time, late) = (tide(0.0), tide(3600.0));
        for series in [&on_time, &late] {
            let s = CurrentStatistics::of(series, None).unwrap();
            for (p, speed) in [
                (0.5, s.median_speed),
                (0.9, s.p90_speed),
                (0.99, s.p99_speed),
            ] {
                let exact = a * (0.5 * PI * p).sin();
                assert!((speed - exact).abs() < 1e-3 * a, "{p}: {speed} {exact}");
            }
        }
        let skill = CurrentSkill::compute(&late, &on_time).unwrap();
        assert!(skill.speed_rmse > 0.2 * a, "{skill:?}");
    }

    /// East and north of the tides `ellipses` at `times`.
    fn tides(ellipses: &[TidalEllipse], times: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let predict = |pick: fn(&TidalEllipse) -> (f64, f64)| {
            let constants = ellipses.iter().map(|e| {
                let (amplitude, lag_deg) = pick(e);
                ReferenceConstant {
                    name: e.name,
                    amplitude,
                    lag_deg,
                    inferred: false,
                }
            });
            ReferenceFit {
                mean: 0.0,
                constants: constants.collect(),
                r_squared: 1.0,
                residual_rms: 0.0,
            }
            .predict(times)
        };
        (predict(|e| e.components().0), predict(|e| e.components().1))
    }

    /// A month's record of two tides over a mean current with a gap in it,
    /// and a model whose M2 is 20 % weak and turned by 10°: its ellipses are
    /// the record's but for that, `|ΔW|` is `|0.8 e^{iα} − 1|` of M2's, and
    /// S2's is 0.
    #[test]
    fn a_models_ellipses_are_compared_with_the_records() {
        let start = 1_749_945_600.0;
        let m2 = TidalEllipse {
            name: "M2",
            major: 0.3,
            minor: -0.05,
            inclination_deg: 40.0,
            lag_deg: 70.0,
            inferred: false,
        };
        let s2 = TidalEllipse {
            name: "S2",
            major: 0.1,
            minor: 0.02,
            lag_deg: 100.0,
            ..m2
        };
        let weak = TidalEllipse {
            major: 0.24,
            minor: -0.04,
            ..m2.rotated(-10.0)
        };
        let series = |every: f64, m2: TidalEllipse, mean: [f64; 2]| {
            let times: Vec<f64> = (0..=(30.0 * 86_400.0 / every) as usize)
                .map(|i| start + every * i as f64)
                .collect();
            let (u, v) = tides(&[m2, s2], &times);
            let shifted = |x: Vec<f64>, by: f64| x.iter().map(|x| x + by).collect::<Vec<_>>();
            CurrentTimeSeries::new(&times, &shifted(u, mean[0]), &shifted(v, mean[1]))
        };
        let mut observed = series(600.0, m2, [0.02, 0.0]);
        for p in &mut observed.data[1000..1300] {
            p.u = f64::NAN;
        }
        let mut record = CurrentRecord::new(ADCPStation::new("rig", 8.5, 63.5), &observed);
        assert_eq!(record.observed.len(), observed.len() - 300);
        // A record is fitted as a natural tide, whose month has a K2 to be
        // inferred beside S2; this one has the two alone
        let held = ["M2", "S2"];
        record.fit = HarmonicAnalysis::fit_currents_with_reference(&held, &record.observed, None);
        // (hourly, as a run's snapshots)
        let model = series(3600.0, weak, [0.0; 2]);
        let c = CurrentComparison::compute(&model, &record, &held);
        let of = |name: &str| c.ellipses.iter().find(|e| e.model.name == name).unwrap();
        println!("{:?}\n{:?}", of("M2"), c.vs_observations);
        let a = 10.0_f64.to_radians();
        let expected = (1.0_f64 + 0.64 - 1.6 * a.cos()).sqrt() * 0.3_f64.hypot(0.05);
        assert!((of("M2").complex_difference() - expected).abs() < 1e-9);
        assert!(of("S2").complex_difference() < 1e-9);
        assert!((of("M2").model.inclination_deg - 50.0).abs() < 1e-6);
        let v = c.vs_observations.as_ref().unwrap();
        // 721 hours less the 50 in the gap
        assert!((670..=672).contains(&v.n), "{}", v.n);
        assert!(v.veering_deg > 5.0 && v.veering_deg < 10.0);
        assert!((v.bias[0] + 0.02).abs() < 2e-3 && v.bias[1].abs() < 2e-3);
        assert!(c.vs_prediction.is_ok());
        assert!(c.model.unwrap().tidal_share.unwrap() > 0.999);
        assert_eq!(c.record.unwrap().n, v.n);
    }
}
