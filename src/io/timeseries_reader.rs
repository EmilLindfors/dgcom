//! A level and depth-mean current at one point over time: a parent model's
//! cell (`scripts/norkyst_point_series.py`) or a current meter's depth means,
//! for an open boundary that takes the same external state everywhere
//! ([`crate::boundary::ParentTimeSeries`], a case's `[boundary.series]`).
//!
//! # File format
//!
//! ```text
//! # time eta_m u_m_s v_m_s
//! 2025-08-22T00:00:00Z  0.1670 -0.0815  0.0336
//! 2025-08-22T01:00:00Z -0.2640 -0.1717  0.0965
//! ```
//!
//! One record per line: the time, the level η (m) and the depth-mean
//! current east and north (m/s), separated by blanks. The time is a UTC
//! date and time (RFC 3339, on the model clock's axis), seconds of model
//! time (`3600`), or hours of model time (`1.5h`). Times increase strictly.
//! Blank lines and lines starting with `#` are skipped.
//!
//! Between records the state is a cubic (Catmull–Rom) in time: continuous
//! with a continuous rate, so an hourly series does not kink the forcing
//! every hour; before the first record and after the last it is held.

use std::path::Path;

use thiserror::Error;

use crate::io::datetime::parse_datetime_seconds;
use crate::time::ModelClock;

/// Errors reading a current series.
#[derive(Debug, Error)]
pub enum TimeSeriesFileError {
    /// File I/O error
    #[error("I/O error: {0}")]
    IoError(#[from] std::io::Error),

    /// A line could not be parsed
    #[error("line {line}: {message}")]
    ParseError {
        /// 1-based line number
        line: usize,
        /// What is wrong with it
        message: String,
    },

    /// No records
    #[error("the series has no records")]
    EmptyFile,

    /// Times that do not increase
    #[error("line {line}: the time does not increase")]
    NonMonotonic {
        /// 1-based line number
        line: usize,
    },
}

/// One record: model time (s), level η (m) and depth-mean current (m/s).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TimeSeriesRecord {
    /// Model time (s)
    pub time: f64,
    /// Level (m)
    pub eta: f64,
    /// Depth-mean current east, north (m/s)
    pub velocity: [f64; 2],
}

impl TimeSeriesRecord {
    /// A record at model time `time` (s).
    pub fn new(time: f64, eta: f64, u: f64, v: f64) -> Self {
        Self {
            time,
            eta,
            velocity: [u, v],
        }
    }
}

/// A level and depth-mean current over time (see the module docs).
#[derive(Clone, Debug, PartialEq)]
pub struct BoundaryTimeSeries {
    records: Vec<TimeSeriesRecord>,
}

impl BoundaryTimeSeries {
    /// The series of `records`.
    ///
    /// # Errors
    /// `EmptyFile` without records, `NonMonotonic` if the times do not
    /// increase strictly.
    pub fn from_records(records: Vec<TimeSeriesRecord>) -> Result<Self, TimeSeriesFileError> {
        if records.is_empty() {
            return Err(TimeSeriesFileError::EmptyFile);
        }
        if let Some(i) = (1..records.len()).find(|&i| records[i].time <= records[i - 1].time) {
            return Err(TimeSeriesFileError::NonMonotonic { line: i + 1 });
        }
        Ok(Self { records })
    }

    /// The records, in time order.
    pub fn records(&self) -> &[TimeSeriesRecord] {
        &self.records
    }

    /// First and last time (s).
    pub fn time_range(&self) -> (f64, f64) {
        (
            self.records[0].time,
            self.records[self.records.len() - 1].time,
        )
    }

    /// The level and current `(η, [u, v])` at model time `t` (s): cubic
    /// between records, held beyond them.
    pub fn interpolate(&self, t: f64) -> (f64, [f64; 2]) {
        let r = &self.records;
        let n = r.len();
        if n == 1 || t <= r[0].time {
            return (r[0].eta, r[0].velocity);
        }
        if t >= r[n - 1].time {
            return (r[n - 1].eta, r[n - 1].velocity);
        }
        // r[i].time ≤ t < r[i + 1].time
        let i = r.partition_point(|rec| rec.time <= t) - 1;
        let (t0, t1) = (r[i].time, r[i + 1].time);
        let dt = t1 - t0;
        let s = (t - t0) / dt;
        // Hermite basis on [0, 1]
        let (s2, s3) = (s * s, s * s * s);
        let h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
        let h10 = s3 - 2.0 * s2 + s;
        let h01 = -2.0 * s3 + 3.0 * s2;
        let h11 = s3 - s2;
        // Catmull–Rom slopes over uneven spacing (one-sided at the ends)
        let slope = |j: usize, f: &dyn Fn(&TimeSeriesRecord) -> f64| {
            let (a, b) = (j.saturating_sub(1), (j + 1).min(n - 1));
            (f(&r[b]) - f(&r[a])) / (r[b].time - r[a].time)
        };
        let cubic = |f: &dyn Fn(&TimeSeriesRecord) -> f64| {
            h00 * f(&r[i])
                + h10 * dt * slope(i, f)
                + h01 * f(&r[i + 1])
                + h11 * dt * slope(i + 1, f)
        };
        (
            cubic(&|rec| rec.eta),
            [cubic(&|rec| rec.velocity[0]), cubic(&|rec| rec.velocity[1])],
        )
    }
}

/// Read a current series file (see the module docs); UTC times are put on
/// `clock`'s axis.
///
/// # Errors
/// On I/O, a line that does not parse, a UTC time without a clock, or times
/// that do not increase.
pub fn read_timeseries_file(
    path: &Path,
    clock: Option<&ModelClock>,
) -> Result<BoundaryTimeSeries, TimeSeriesFileError> {
    parse_timeseries(&std::fs::read_to_string(path)?, clock)
}

/// [`read_timeseries_file`] on the file's text.
///
/// # Errors
/// As [`read_timeseries_file`].
pub fn parse_timeseries(
    content: &str,
    clock: Option<&ModelClock>,
) -> Result<BoundaryTimeSeries, TimeSeriesFileError> {
    let mut records = Vec::new();
    for (n, line) in content.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let error = |message: String| TimeSeriesFileError::ParseError {
            line: n + 1,
            message,
        };
        let fields: Vec<&str> = line.split_whitespace().collect();
        let [time, eta, u, v] = fields[..] else {
            return Err(error(format!(
                "expected `time eta_m u_m_s v_m_s`, got {} fields",
                fields.len()
            )));
        };
        let time = parse_time(time, clock).map_err(&error)?;
        let number = |name: &str, s: &str| -> Result<f64, TimeSeriesFileError> {
            match s.parse::<f64>() {
                Ok(x) if x.is_finite() => Ok(x),
                _ => Err(error(format!("{name} {s:?} is not a finite number"))),
            }
        };
        records.push(TimeSeriesRecord::new(
            time,
            number("eta", eta)?,
            number("u", u)?,
            number("v", v)?,
        ));
        if records.len() > 1 && time <= records[records.len() - 2].time {
            return Err(TimeSeriesFileError::NonMonotonic { line: n + 1 });
        }
    }
    BoundaryTimeSeries::from_records(records)
}

/// Model time (s) of a time field: seconds, hours (`1.5h`), or a UTC date
/// and time on `clock`'s axis.
fn parse_time(s: &str, clock: Option<&ModelClock>) -> Result<f64, String> {
    if let Some(hours) = s.strip_suffix(['h', 'H']) {
        return match hours.parse::<f64>() {
            Ok(h) if h.is_finite() => Ok(3600.0 * h),
            _ => Err(format!("time {s:?} is not a number of hours")),
        };
    }
    if let Ok(seconds) = s.parse::<f64>() {
        return if seconds.is_finite() {
            Ok(seconds)
        } else {
            Err(format!("time {s:?} is not finite"))
        };
    }
    let unix = parse_datetime_seconds(s).map_err(|e| format!("time {s:?}: {e}"))?;
    clock
        .map(|c| c.model_time(unix))
        .ok_or_else(|| format!("time {s:?} is a date, which needs the run's start (run.start)"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_dates_seconds_and_hours_on_the_clock() {
        let clock = ModelClock::parse("2025-08-22T00:00:00Z").unwrap();
        let text = "# time eta u v\n\
                    2025-08-21T23:00:00Z 0.1 0.2 0.3\n\
                    \n\
                    0 0.4 0.5 0.6\n\
                    1.5h -0.1 -0.2 -0.3\n";
        let series = parse_timeseries(text, Some(&clock)).unwrap();
        let times: Vec<f64> = series.records().iter().map(|r| r.time).collect();
        assert_eq!(times, [-3600.0, 0.0, 5400.0]);
        assert_eq!(
            series.records()[2],
            TimeSeriesRecord::new(5400.0, -0.1, -0.2, -0.3)
        );
    }

    #[test]
    fn a_date_needs_a_clock() {
        let err = parse_timeseries("2025-08-22T00:00:00Z 0 0 0\n", None).unwrap_err();
        assert!(err.to_string().contains("run.start"), "{err}");
    }

    #[test]
    fn rejects_bad_lines_and_times_that_do_not_increase() {
        assert!(matches!(
            parse_timeseries("0 1 2\n", None),
            Err(TimeSeriesFileError::ParseError { line: 1, .. })
        ));
        assert!(matches!(
            parse_timeseries("0 1 2 nan\n", None),
            Err(TimeSeriesFileError::ParseError { line: 1, .. })
        ));
        assert!(matches!(
            parse_timeseries("# x\n0 0 0 0\n0 0 0 0\n", None),
            Err(TimeSeriesFileError::NonMonotonic { line: 3 })
        ));
        assert!(matches!(
            parse_timeseries("# nothing\n", None),
            Err(TimeSeriesFileError::EmptyFile)
        ));
    }

    #[test]
    fn interpolation_hits_the_records_and_holds_beyond_them() {
        let records = (0..5)
            .map(|i| {
                let t = 3600.0 * i as f64;
                TimeSeriesRecord::new(t, (i * i) as f64, i as f64, -(i as f64))
            })
            .collect();
        let series = BoundaryTimeSeries::from_records(records).unwrap();
        for r in series.records() {
            assert_eq!(series.interpolate(r.time), (r.eta, r.velocity));
        }
        assert_eq!(series.interpolate(-10.0), (0.0, [0.0, 0.0]));
        assert_eq!(series.interpolate(1e6), (16.0, [4.0, -4.0]));
    }

    #[test]
    fn interpolation_is_exact_for_lines_and_continuous_in_rate() {
        // Uneven spacing; a linear series is reproduced exactly inside
        let times = [0.0, 1000.0, 3000.0, 3600.0, 7200.0];
        let records = times
            .iter()
            .map(|&t| TimeSeriesRecord::new(t, 0.5 + 1e-4 * t, -2e-5 * t, 0.1))
            .collect();
        let series = BoundaryTimeSeries::from_records(records).unwrap();
        for t in [10.0, 999.0, 1500.0, 3300.0, 5000.0, 7100.0] {
            let (eta, [u, v]) = series.interpolate(t);
            assert!((eta - (0.5 + 1e-4 * t)).abs() < 1e-12, "{t}: {eta}");
            assert!((u + 2e-5 * t).abs() < 1e-12 && (v - 0.1).abs() < 1e-12);
        }
        // A curved series: the rate is the same on both sides of a record
        let records = (0..6)
            .map(|i| {
                let t = 3600.0 * i as f64;
                TimeSeriesRecord::new(t, (t / 7200.0).sin(), 0.0, 0.0)
            })
            .collect();
        let series = BoundaryTimeSeries::from_records(records).unwrap();
        // One-sided differences at the record
        let (t, h) = (7200.0, 1e-2);
        let at = series.interpolate(t).0;
        let before = (at - series.interpolate(t - h).0) / h;
        let after = (series.interpolate(t + h).0 - at) / h;
        assert!((before - after).abs() < 1e-8, "{before} vs {after}");
    }
}
