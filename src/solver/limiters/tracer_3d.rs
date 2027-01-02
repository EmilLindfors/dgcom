//! Bounds and slope limiters for 3D tracer concentrations.
//!
//! The 3D state stores temperature and salinity as concentrations, while the
//! conservative advection kernels transport layer inventory `Hz * C`. These
//! limiters therefore compute `Hz`-weighted averages before applying
//! Zhang-Shu/Kuzmin scaling.

use std::sync::Arc;

use super::column_lanes::{AtHeights, MeanColumn, NodeColumns};
use crate::mesh::{Bathymetry2D, Mesh2D};
use crate::operators::{DGOperators2D, GeometricFactors2D};
use crate::solver::DGSolution2D;
use crate::solver::core::blocks::{Blocks, Neighbourhood, Pooled, for_each_block, reduce_blocks};
use crate::solver::rhs::UNBOUNDED;
use crate::solver::rhs::transport_3d::layer_thickness_of;
use crate::solver::state::Solution3D;
use crate::types::{ElementIndex, Lane};
use crate::vertical::SigmaGrid;

/// Physical bounds for tracer concentrations.
///
/// The range the 3D tracer limiter keeps T and S in.
#[derive(Clone, Copy, Debug)]
pub struct TracerBounds {
    /// Minimum temperature (°C), typically -2.0 for seawater
    pub t_min: f64,
    /// Maximum temperature (°C), typically 40.0
    pub t_max: f64,
    /// Minimum salinity (PSU), typically 0.0
    pub s_min: f64,
    /// Maximum salinity (PSU), typically 42.0
    pub s_max: f64,
}

impl Default for TracerBounds {
    fn default() -> Self {
        Self {
            t_min: -2.0,
            t_max: 40.0,
            s_min: 0.0,
            s_max: 42.0,
        }
    }
}

impl TracerBounds {
    /// Create new tracer bounds.
    pub fn new(t_min: f64, t_max: f64, s_min: f64, s_max: f64) -> Self {
        Self {
            t_min,
            t_max,
            s_min,
            s_max,
        }
    }
}

/// The least inventory weight (m³) of an element layer the limiters take a
/// mean over.
pub const MIN_INTEGRAL_WEIGHT: f64 = 1.0e-14;
/// A limiting factor this close to 1, or a deviation this small, leaves a
/// layer as it is.
pub const LIMITER_EPS: f64 = 1.0e-12;
/// The relative round-off margin of the Kuzmin bounds.
const ROUND_OFF: f64 = 256.0 * f64::EPSILON;

/// Policy used when an element/layer average is already outside tracer bounds.
///
/// No limiter can both preserve inventory and put every nodal concentration
/// inside bounds if the inventory-weighted average is outside bounds. The
/// default keeps conservation and collapses the element/layer to its average;
/// callers that require hard bounds can opt into bounded average correction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum TracerAveragePolicy3D {
    /// Preserve tracer inventory even if the average is outside bounds.
    #[default]
    PreserveConservation,
    /// Clamp out-of-bounds averages, reporting the resulting inventory change.
    EnforceBounds,
}

/// 3D tracer limiter selection.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum TracerLimiterType3D {
    /// Do not limit 3D tracers.
    #[default]
    None,
    /// Apply only physical bounds limiting.
    Bounds,
    /// Apply horizontal vertex-patch Kuzmin limiting, then physical bounds.
    HorizontalKuzmin { relaxation: f64 },
}

/// Configuration for 3D tracer limiting.
#[derive(Clone, Debug)]
pub struct TracerLimiter3DConfig {
    /// Selected limiter.
    pub limiter_type: TracerLimiterType3D,
    /// Physical bounds for temperature and salinity.
    pub bounds: TracerBounds,
    /// Policy for element/layer averages already outside bounds.
    pub average_policy: TracerAveragePolicy3D,
    /// Also apply a vertical column bounds projection after horizontal limiting.
    pub vertical_column_bounds: bool,
    /// A horizontally uniform stratification whose departure the horizontal
    /// Kuzmin limiter bounds, if any (see [`Self::with_reference_profile`]).
    pub reference: Option<Arc<TracerReferenceProfile>>,
    /// The horizontal Kuzmin limiter takes an element's own column at a
    /// node's height from its nodes' columns at that height, not from its
    /// layers' means, if it has a reference (see
    /// [`Self::with_columns_at_heights`]).
    pub columns_at_heights: bool,
}

impl Default for TracerLimiter3DConfig {
    fn default() -> Self {
        Self {
            limiter_type: TracerLimiterType3D::None,
            bounds: TracerBounds::default(),
            average_policy: TracerAveragePolicy3D::default(),
            vertical_column_bounds: false,
            reference: None,
            columns_at_heights: true,
        }
    }
}

impl TracerLimiter3DConfig {
    /// Disable 3D tracer limiting.
    pub fn none() -> Self {
        Self::default()
    }

    /// Enable only physical bounds limiting.
    pub fn bounds(bounds: TracerBounds) -> Self {
        Self {
            limiter_type: TracerLimiterType3D::Bounds,
            bounds,
            ..Self::default()
        }
    }

    /// Enable horizontal Kuzmin limiting followed by physical bounds limiting.
    pub fn horizontal_kuzmin(bounds: TracerBounds, relaxation: f64) -> Self {
        Self {
            limiter_type: TracerLimiterType3D::HorizontalKuzmin {
                relaxation: relaxation.max(1.0),
            },
            bounds,
            ..Self::default()
        }
    }

    /// The temperature's and the salinity's `(min, max)` that the vertical
    /// advection keeps the water leaving an end layer within
    /// ([`crate::solver::rhs::AdvectedTracer::range`]): the bounds, if any
    /// limiter is enabled, else none (a run that does not limit its tracers
    /// may stratify them beyond the defaults, which are those of seawater).
    pub fn advection_ranges(&self) -> [(f64, f64); 2] {
        if self.limiter_type == TracerLimiterType3D::None {
            return [UNBOUNDED; 2];
        }
        let bounds = &self.bounds;
        [(bounds.t_min, bounds.t_max), (bounds.s_min, bounds.s_max)]
    }

    /// Set the policy used when an inventory-weighted average is outside bounds.
    pub fn with_average_policy(mut self, policy: TracerAveragePolicy3D) -> Self {
        self.average_policy = policy;
        self
    }

    /// Enable or disable the optional vertical column bounds projection.
    pub fn with_vertical_column_bounds(mut self, enabled: bool) -> Self {
        self.vertical_column_bounds = enabled;
        self
    }

    /// Limit horizontally the departure from `reference`, not the tracers
    /// themselves.
    ///
    /// The horizontal Kuzmin limiter bounds each node by its neighbours'
    /// layer means at the node's height, which is exact for a stratification
    /// linear in `z` but not for a curved one: where the σ-layers are thick
    /// against a pycnocline and cross it steeply within an element (over a
    /// seamount's flank), the layer means are not its values at their mean
    /// heights, and the limiter changes the pycnocline at rest (up to 1.8 °C of
    /// 17 °C over a 6 × 6 seamount). With the reference stratification taken
    /// out, a fluid at rest in it has nothing to limit; with a
    /// stratification that varies horizontally, the limiter sees only the
    /// variation. Use the domain's typical (or initial) profile.
    pub fn with_reference_profile(
        mut self,
        reference: impl Into<Arc<TracerReferenceProfile>>,
    ) -> Self {
        self.reference = Some(reference.into());
        self
    }

    /// Take an element's own column at a node's height from its nodes'
    /// columns at that height (on by default since 2026-12-25, where the
    /// limiter has a reference, [`Self::at_heights`]; `false` is a control).
    ///
    /// The horizontal Kuzmin limiter scales a node's departure from its
    /// element's own column at the node's height, and leaves a layer whose
    /// nodes are all within that column's bounds. With this off the column
    /// is the element's layer means, interpolated between the layers' mean
    /// heights. Where a layer of an element spans more height than its
    /// thickness (an element from 2 m to 80 m of water under a pycnocline:
    /// its level 7 lies at 0.4 m in one corner and at 20 m in another), the
    /// layer's mean is no water's value at any height: the limiter then
    /// moves a node in the mixed layer towards the mean of nodes in the
    /// pycnocline (the reference's seiche over the Frøya coastline's 2926
    /// patch: 0.18 °C over the warmest water of the basin; water unlike the
    /// reference, whose departure is curved in `z`: 3 to 5 °C). At the bed
    /// it gave the deep corner of a steep element the departure of its
    /// shallow ones: in the nested Frøya run a node 13 m down, among nodes
    /// 1 to 11 m down whose water was 1 to 2 °C under the reference, went
    /// from 9.1 to 6.8 °C within an hour; without a limiter it held 9.3, and
    /// with this on 9.2 (`notes/3d-numerics.md`, "The limiter that cooled
    /// the bed").
    ///
    /// With this on, the element's column at a node's height `z` is the
    /// mean over its nodes with water at `z` (weighted by their mass, thin
    /// columns left out) of each node's own column there, from its two
    /// cells around `z`. What a column holds at `z` is bounded twice:
    ///
    /// - by its two cells' departures from the reference (the layers'
    ///   means' bounds: the reference at rest is held to round-off), and
    /// - by its two cells' own values (no water between two cells is warmer
    ///   or saltier than both).
    ///
    /// The second is what the departures alone do not give where a
    /// column's cells are further apart than the reference is straight:
    /// between a cell at the pycnocline's foot and the one above it, deep
    /// water lifted into both (`S` of the deep, departures of 0.003 and
    /// 0.03) has an interpolated departure that is saltier than any water
    /// of the basin (the 2926 patch's seiche, bounded by the departures
    /// alone: `S` 0.013 over its range, ten times the unlimited scheme's).
    /// The column's value at `z` is its departures interpolated linearly
    /// (the reference's own shape between the cells: exact for the
    /// reference and for the reference displaced as a whole), brought
    /// within both bounds. With a reference that is monotone between the
    /// two cells the two intervals always meet (where they do not, the
    /// cells' own values bound). In a column's end cell, beyond its centre,
    /// the value is the cell's departure, brought between the cell's own
    /// value and the node's.
    ///
    /// A node of water at any fraction of the reference's stratification is
    /// then within its own element's bounds whatever the bed, and the
    /// limiter leaves it; what it scales is a difference between columns at
    /// one height; and every value it moves a node towards lies between
    /// values the element's water holds around that height. The other
    /// elements of a node's patch give their layer means around the node's
    /// height, bounded the same two ways. The layer's inventory is kept by
    /// leaving part of the nodes' own departures, within their bounds
    /// ([`kuzmin_layer_alpha_at_heights`]), not by a shift of every node.
    ///
    /// Only the levels of an element that rise across it by more than a
    /// layer are taken so ([`STEEP_LEVEL`]); the others keep the layers'
    /// means, bounded by the layers' own values besides their departures
    /// ([`HeightBracket::column_within`]). So over a flat bed, whatever the
    /// free surface does, the limiter is the one without the switch where the
    /// reference does not vary, and where it does keeps water unlike it
    /// closer to its range.
    pub fn with_columns_at_heights(mut self, on: bool) -> Self {
        self.columns_at_heights = on;
        self
    }

    /// Whether the pass takes the columns at equal heights: the switch, and
    /// a reference. Beyond a column's end cell the columns at equal heights
    /// have the reference's shape and nothing else, so without one a
    /// stratification at rest is not held (a seamount in linearly
    /// stratified water: 2.7e-4 m/s in 36 h, 7.9e-11 about the layers'
    /// means, which extrapolate).
    pub fn at_heights(&self) -> bool {
        self.columns_at_heights && self.reference.is_some()
    }

    /// Whether the pass bounds the lowest cells of an element's deep nodes by
    /// little more than their own values: the horizontal Kuzmin limiter with
    /// the columns at equal heights. The advection then holds them itself
    /// ([`crate::solver::rhs::hold_lone_extrema`]).
    pub fn leaves_lone_cells(&self) -> bool {
        self.at_heights()
            && matches!(
                self.limiter_type,
                TracerLimiterType3D::HorizontalKuzmin { .. }
            )
    }
}

/// A horizontally uniform stratification `T(z)`, `S(z)`, linear between
/// samples (or cubic, [`Self::from_smooth_fn`]) and constant beyond them:
/// the reference of the horizontal Kuzmin limiter
/// ([`TracerLimiter3DConfig::with_reference_profile`]).
#[derive(Clone, Debug, PartialEq)]
pub struct TracerReferenceProfile {
    heights: Vec<f64>,
    temp: Vec<f64>,
    salt: Vec<f64>,
    /// `dT/dz` and `dS/dz` at the samples, for cubic Hermite interpolation
    slopes: Option<[Vec<f64>; 2]>,
    /// `1/Δz` if the heights are evenly spaced (to round-off): the sample
    /// below a height is then found without a search.
    inverse_spacing: Option<f64>,
    /// `1/(z_{j+1} − z_j)` of every interval between samples: a lookup
    /// divides by none (the 3D model looks the profile up at every layer of
    /// every column, every stage).
    inverse_widths: Vec<f64>,
}

/// A [`TracerReferenceProfile`]'s samples as slices
/// ([`TracerReferenceProfile::view`]): what a kernel holding them in its own
/// buffers (the GPU's) looks the profile up with, [`Self::at`] being the
/// profile's own lookup.
#[derive(Clone, Copy, Debug)]
pub struct ReferenceProfileView<'a> {
    /// The sample heights (m, increasing)
    pub heights: &'a [f64],
    pub temp: &'a [f64],
    pub salt: &'a [f64],
    /// `[dT/dz, dS/dz]` at the samples if the profile is cubic between them
    pub slopes: Option<[&'a [f64]; 2]>,
    /// `1/Δz` if the heights are evenly spaced (to round-off)
    pub inverse_spacing: Option<f64>,
    /// `1/(z_{j+1} − z_j)` of every interval between samples
    pub inverse_widths: &'a [f64],
}

impl ReferenceProfileView<'_> {
    /// The ranges of temperature and of salinity over the samples (largest
    /// less smallest).
    pub fn ranges(&self) -> [f64; 2] {
        [&self.temp, &self.salt].map(|values| {
            let (lo, hi) = values
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| {
                    (lo.min(v), hi.max(v))
                });
            hi - lo
        })
    }

    /// Temperature and salinity at height `z` (one search for both): linear,
    /// or cubic Hermite, between the samples, constant beyond them.
    #[inline]
    pub fn at(&self, z: f64) -> (f64, f64) {
        let samples = |values, j: usize| ProfileSamples {
            heights: self.heights,
            values,
            slopes: self.slopes.map(|slopes| slopes[j]),
            inverse_spacing: self.inverse_spacing,
            inverse_widths: self.inverse_widths,
        };
        let temp = samples(self.temp, 0);
        let bracket = temp.bracket(z);
        (
            temp.at_bracket(bracket),
            samples(self.salt, 1).at_bracket(bracket),
        )
    }
}

/// One tracer of a [`TracerReferenceProfile`]: its samples, and their slopes
/// if it is cubic.
#[derive(Clone, Copy)]
struct ProfileSamples<'a> {
    heights: &'a [f64],
    values: &'a [f64],
    slopes: Option<&'a [f64]>,
    inverse_spacing: Option<f64>,
    inverse_widths: &'a [f64],
}

/// Where a height falls among a profile's samples: the first sample at or
/// above it, and the fraction of the way up from the one below.
#[derive(Clone, Copy)]
struct SampleBracket {
    j: usize,
    h: f64,
    t: f64,
}

/// The first of `heights` (increasing) at or above `z`, as
/// `heights.partition_point(|&h| h < z)`, from a first guess on evenly spaced
/// heights (`1/Δz`) corrected by the same comparisons, so it is the search's
/// index whatever the spacing's round-off.
fn first_at_or_above(heights: &[f64], inverse_spacing: Option<f64>, z: f64) -> usize {
    let Some(inverse) = inverse_spacing else {
        return heights.partition_point(|&h| h < z);
    };
    let n = heights.len();
    // A NaN guess casts to 0, where the search for NaN ends too
    let mut j = (((z - heights[0]) * inverse).ceil().max(0.0) as usize).min(n);
    while j < n && heights[j] < z {
        j += 1;
    }
    while j > 0 && heights[j - 1] >= z {
        j -= 1;
    }
    j
}

impl ProfileSamples<'_> {
    fn bracket(&self, z: f64) -> SampleBracket {
        let heights = self.heights;
        let j = first_at_or_above(heights, self.inverse_spacing, z);
        if j == 0 || j == heights.len() {
            return SampleBracket {
                j,
                h: f64::NAN,
                t: f64::NAN,
            };
        }
        let h = heights[j] - heights[j - 1];
        SampleBracket {
            j,
            h,
            t: (z - heights[j - 1]) * self.inverse_widths[j - 1],
        }
    }

    /// The profile at height `z`: linear, or cubic Hermite, between the
    /// samples, constant beyond them.
    fn at(&self, z: f64) -> f64 {
        self.at_bracket(self.bracket(z))
    }

    /// [`Self::at`] at a height whose [`Self::bracket`] is known (it is the
    /// same for every tracer of a profile).
    fn at_bracket(&self, SampleBracket { j, h, t }: SampleBracket) -> f64 {
        let values = self.values;
        if j == 0 {
            return values[0];
        }
        if j == values.len() {
            return values[j - 1];
        }
        let (f0, f1) = (values[j - 1], values[j]);
        match self.slopes {
            None => f0 + t * (f1 - f0),
            Some(slopes) => {
                let (m0, m1) = (h * slopes[j - 1], h * slopes[j]);
                let (t2, t3) = (t * t, t * t * t);
                (2.0 * t3 - 3.0 * t2 + 1.0) * f0
                    + (t3 - 2.0 * t2 + t) * m0
                    + (-2.0 * t3 + 3.0 * t2) * f1
                    + (t3 - t2) * m1
            }
        }
    }
}

impl TracerReferenceProfile {
    /// Temperature and salinity at `heights` (m, increasing upward).
    ///
    /// # Panics
    ///
    /// If the lengths differ, there are no samples, or the heights do not
    /// increase.
    pub fn new(heights: Vec<f64>, temp: Vec<f64>, salt: Vec<f64>) -> Self {
        assert!(
            !heights.is_empty() && temp.len() == heights.len() && salt.len() == heights.len(),
            "a reference profile needs as many temperatures and salinities as heights"
        );
        assert!(
            heights.windows(2).all(|pair| pair[0] < pair[1]),
            "the heights of a reference profile must increase"
        );
        // Evenly spaced to round-off: the spacing's relative spread
        let n = heights.len();
        let inverse_spacing = (n >= 2).then(|| (n - 1) as f64 / (heights[n - 1] - heights[0]));
        let even = inverse_spacing.is_some_and(|inverse| {
            heights
                .windows(2)
                .all(|pair| ((pair[1] - pair[0]) * inverse - 1.0).abs() < 1e-6)
        });
        let inverse_widths = heights
            .windows(2)
            .map(|pair| 1.0 / (pair[1] - pair[0]))
            .collect();
        Self {
            heights,
            temp,
            salt,
            slopes: None,
            inverse_spacing: inverse_spacing.filter(|_| even),
            inverse_widths,
        }
    }

    /// `profile(z) = (T, S)` sampled at `n` (≥ 2) heights evenly from
    /// `z_bottom` to `z_top`.
    pub fn from_fn(
        z_bottom: f64,
        z_top: f64,
        n: usize,
        profile: impl Fn(f64) -> (f64, f64),
    ) -> Self {
        assert!(
            n >= 2 && z_bottom < z_top,
            "a sampled profile needs n ≥ 2 and z_bottom < z_top"
        );
        let heights: Vec<f64> = (0..n)
            .map(|j| z_bottom + (z_top - z_bottom) * j as f64 / (n - 1) as f64)
            .collect();
        let (temp, salt) = heights.iter().map(|&z| profile(z)).unzip();
        Self::new(heights, temp, salt)
    }

    /// A smooth `profile(z) = (T, S)` sampled at `n` (≥ 2) heights evenly
    /// from `z_bottom` to `z_top`, with its slopes there (fourth-order central
    /// differences over a thousandth of the spacing), and interpolated as a cubic
    /// Hermite between them: exact for a cubic, error ∝ spacing⁴.
    ///
    /// Prefer it to [`Self::from_fn`] for a smooth profile with a sharp
    /// step. The limiter sees the reference's interpolation error as a
    /// departure at rest, and the linear one's (∝ spacing²) drives a flow
    /// over a sloping bed: a halocline of S 25 over 33, 3 m thick, sampled
    /// every 4 cm, 4e-5 m/s within 10 min (`dg-viz`'s 3D fjord, TODO F.3).
    /// For a piecewise-linear profile keep [`Self::from_fn`]: a cubic
    /// overshoots at its kinks.
    pub fn from_smooth_fn(
        z_bottom: f64,
        z_top: f64,
        n: usize,
        profile: impl Fn(f64) -> (f64, f64),
    ) -> Self {
        let mut reference = Self::from_fn(z_bottom, z_top, n, &profile);
        let delta = 1e-3 * (z_top - z_bottom) / (n - 1) as f64;
        let (temp_slope, salt_slope) = reference
            .heights
            .iter()
            .map(|&z| {
                // Fourth order, exact for a quintic
                let [(t2, s2), (t1, s1), (t_1, s_1), (t_2, s_2)] =
                    [2.0, 1.0, -1.0, -2.0].map(|j| profile(z + j * delta));
                (
                    (8.0 * (t1 - t_1) - (t2 - t_2)) / (12.0 * delta),
                    (8.0 * (s1 - s_1) - (s2 - s_2)) / (12.0 * delta),
                )
            })
            .unzip();
        reference.slopes = Some([temp_slope, salt_slope]);
        reference
    }

    /// The profile of a domain's mean stratification `mean` (its 1 m grid,
    /// linear between the grid points).
    pub fn from_mean(mean: &crate::vertical::MeanProfile) -> Self {
        let (heights, temp, salt) = mean.samples();
        Self::new(heights, temp, salt)
    }

    /// The samples: their heights, temperatures and salinities (with
    /// [`Self::slopes`], what [`Self::from_samples`] rebuilds the profile
    /// from).
    pub fn samples(&self) -> [&[f64]; 3] {
        [&self.heights, &self.temp, &self.salt]
    }

    /// The slopes `[dT/dz, dS/dz]` at the samples, if the profile is cubic
    /// between them.
    pub fn slopes(&self) -> Option<[&[f64]; 2]> {
        self.slopes.as_ref().map(|[t, s]| [&t[..], &s[..]])
    }

    /// [`Self::new`], cubic between the samples if `slopes`
    /// (`[dT/dz, dS/dz]` at the heights) are given.
    ///
    /// # Panics
    ///
    /// As [`Self::new`], or if the slopes' lengths differ from the heights'.
    pub fn from_samples(
        heights: Vec<f64>,
        temp: Vec<f64>,
        salt: Vec<f64>,
        slopes: Option<[Vec<f64>; 2]>,
    ) -> Self {
        let mut profile = Self::new(heights, temp, salt);
        if let Some(slopes) = slopes {
            assert!(
                slopes.iter().all(|s| s.len() == profile.heights.len()),
                "a reference profile needs as many slopes as heights"
            );
            profile.slopes = Some(slopes);
        }
        profile
    }

    /// Temperature and salinity at height `z` (one search for both).
    #[inline]
    pub fn at(&self, z: f64) -> (f64, f64) {
        self.view().at(z)
    }

    /// The profile's samples as slices ([`ReferenceProfileView`]).
    pub fn view(&self) -> ReferenceProfileView<'_> {
        ReferenceProfileView {
            heights: &self.heights,
            temp: &self.temp,
            salt: &self.salt,
            slopes: self.slopes.as_ref().map(|[t, s]| [&t[..], &s[..]]),
            inverse_spacing: self.inverse_spacing,
            inverse_widths: &self.inverse_widths,
        }
    }

    /// The temperature at height `z`.
    pub fn temperature(&self, z: f64) -> f64 {
        self.component(TracerComponent::Temperature).at(z)
    }

    /// The salinity at height `z`.
    pub fn salinity(&self, z: f64) -> f64 {
        self.component(TracerComponent::Salinity).at(z)
    }

    fn component(&self, component: TracerComponent) -> ProfileSamples<'_> {
        let (values, j) = match component {
            TracerComponent::Temperature => (&self.temp, 0),
            TracerComponent::Salinity => (&self.salt, 1),
        };
        ProfileSamples {
            heights: &self.heights,
            values,
            slopes: self.slopes.as_ref().map(|slopes| &slopes[j][..]),
            inverse_spacing: self.inverse_spacing,
            inverse_widths: &self.inverse_widths,
        }
    }
}

/// Diagnostics from applying 3D tracer limiters.
#[derive(Clone, Copy, Debug, Default)]
pub struct TracerLimiter3DStats {
    /// Number of element/layer or column projections that changed temperature.
    pub limited_temperature_cells: usize,
    /// Number of element/layer or column projections that changed salinity.
    pub limited_salinity_cells: usize,
    /// Number of temperature averages that were already outside bounds.
    pub temperature_average_violations: usize,
    /// Number of salinity averages that were already outside bounds.
    pub salinity_average_violations: usize,
    /// Domain-integrated temperature inventory correction from enforced
    /// averages. (Summed per element in an order that depends on the thread
    /// count: its last bits may differ between runs.)
    pub temperature_inventory_correction: f64,
    /// Domain-integrated salinity inventory correction from enforced averages.
    pub salinity_inventory_correction: f64,
}

impl TracerLimiter3DStats {
    /// Returns true if the limiter changed any tracer values.
    pub fn changed(&self) -> bool {
        self.limited_temperature_cells > 0
            || self.limited_salinity_cells > 0
            || self.temperature_inventory_correction.abs() > 0.0
            || self.salinity_inventory_correction.abs() > 0.0
    }

    /// The sum of two diagnostics.
    fn merged(self, other: Self) -> Self {
        Self {
            limited_temperature_cells: self.limited_temperature_cells
                + other.limited_temperature_cells,
            limited_salinity_cells: self.limited_salinity_cells + other.limited_salinity_cells,
            temperature_average_violations: self.temperature_average_violations
                + other.temperature_average_violations,
            salinity_average_violations: self.salinity_average_violations
                + other.salinity_average_violations,
            temperature_inventory_correction: self.temperature_inventory_correction
                + other.temperature_inventory_correction,
            salinity_inventory_correction: self.salinity_inventory_correction
                + other.salinity_inventory_correction,
        }
    }

    fn record_average_violation(&mut self, component: TracerComponent) {
        match component {
            TracerComponent::Temperature => self.temperature_average_violations += 1,
            TracerComponent::Salinity => self.salinity_average_violations += 1,
        }
    }

    fn record_limited(&mut self, component: TracerComponent) {
        match component {
            TracerComponent::Temperature => self.limited_temperature_cells += 1,
            TracerComponent::Salinity => self.limited_salinity_cells += 1,
        }
    }

    fn add_inventory_correction(&mut self, component: TracerComponent, correction: f64) {
        match component {
            TracerComponent::Temperature => self.temperature_inventory_correction += correction,
            TracerComponent::Salinity => self.salinity_inventory_correction += correction,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum TracerComponent {
    Temperature,
    Salinity,
}

/// Apply configured 3D tracer limiters to temperature and salinity.
///
/// Columns shallower than `thin_depth` (m; the model's thin columns and its
/// dry nodes, [`crate::physics::Hydrostatic3D::with_min_column_depth`]) are
/// left as they are, and count for nothing in their element layer's mean:
/// their transport is monotone as it is
/// ([`crate::solver::rhs::apply_tracer_transport_3d`]), a dry node holds
/// its last wet value, and the limiters' scaling, which is about a mean
/// over the element (and, for Kuzmin's, about a reference at each node's
/// height), can take a node out of the range its water had (a film at the
/// height of a flat, in an element whose other nodes are 0.1 °C over the
/// reference at their depths, was raised 0.1 °C over every temperature in
/// the basin, TODO P4.5). Zero limits every column.
#[allow(clippy::too_many_arguments)]
pub fn apply_tracer_limiters_3d(
    state: &mut Solution3D,
    mesh: &Mesh2D,
    ops: &DGOperators2D,
    geom: &GeometricFactors2D,
    bathymetry: &Bathymetry2D,
    sigma: &SigmaGrid,
    config: &TracerLimiter3DConfig,
    thin_depth: f64,
    elements: Blocks,
) -> TracerLimiter3DStats {
    let mut stats = TracerLimiter3DStats::default();

    match config.limiter_type {
        TracerLimiterType3D::None => return stats,
        TracerLimiterType3D::Bounds => {}
        TracerLimiterType3D::HorizontalKuzmin { relaxation } => {
            let mut centres = Pooled::take(
                |a: &Vec<f64>| a.len() == state.n_elements * state.n_nodes * state.n_levels,
                || vec![f64::NAN; state.n_elements * state.n_nodes * state.n_levels],
            );
            // The limiter reads the vertex patches' columns
            let mut near = Pooled::take(|_: &Neighbourhood| true, Neighbourhood::default);
            let patches = near.vertex_patches(mesh, elements);
            fill_centre_heights(
                &mut centres,
                &state.eta,
                state.n_nodes,
                state.n_levels,
                bathymetry,
                sigma,
                patches,
            );
            let columns = LayerColumns {
                centres: &centres,
                eta: &state.eta,
                n_elements: state.n_elements,
                n_nodes: state.n_nodes,
                n_levels: state.n_levels,
                ops,
                geom,
                bathymetry,
                sigma,
                thin_depth,
            };
            let mut mean_heights = Pooled::take(
                |a: &Vec<f64>| a.len() == state.n_elements * state.n_levels,
                || vec![f64::NAN; state.n_elements * state.n_levels],
            );
            columns.layer_mean_heights(&mut mean_heights, patches);
            let fields = [&mut state.temp[..], &mut state.salt[..]];
            let reference = config.reference.as_deref();
            // One copy of the pass for each setting of the switch: read at
            // every level, it cost the pass without it a fifth (`profile_3d`)
            if config.at_heights() {
                apply_horizontal_kuzmin_fields::<true>(
                    fields,
                    reference,
                    &columns,
                    &mean_heights,
                    mesh,
                    relaxation,
                    &mut stats,
                    elements,
                    patches,
                );
            } else {
                apply_horizontal_kuzmin_fields::<false>(
                    fields,
                    reference,
                    &columns,
                    &mean_heights,
                    mesh,
                    relaxation,
                    &mut stats,
                    elements,
                    patches,
                );
            }
        }
    }

    apply_horizontal_bounds_field(
        &mut state.temp,
        &state.eta,
        elements,
        state.n_nodes,
        state.n_levels,
        geom,
        bathymetry,
        sigma,
        config.bounds.t_min,
        config.bounds.t_max,
        config.average_policy,
        thin_depth,
        TracerComponent::Temperature,
        &mut stats,
    );
    apply_horizontal_bounds_field(
        &mut state.salt,
        &state.eta,
        elements,
        state.n_nodes,
        state.n_levels,
        geom,
        bathymetry,
        sigma,
        config.bounds.s_min,
        config.bounds.s_max,
        config.average_policy,
        thin_depth,
        TracerComponent::Salinity,
        &mut stats,
    );

    if config.vertical_column_bounds {
        apply_vertical_column_bounds_field(
            &mut state.temp,
            &state.eta,
            elements,
            state.n_nodes,
            state.n_levels,
            geom,
            bathymetry,
            sigma,
            config.bounds.t_min,
            config.bounds.t_max,
            config.average_policy,
            TracerComponent::Temperature,
            &mut stats,
        );
        apply_vertical_column_bounds_field(
            &mut state.salt,
            &state.eta,
            elements,
            state.n_nodes,
            state.n_levels,
            geom,
            bathymetry,
            sigma,
            config.bounds.s_min,
            config.bounds.s_max,
            config.average_policy,
            TracerComponent::Salinity,
            &mut stats,
        );
    }

    stats
}

fn apply_horizontal_bounds_field(
    field: &mut [f64],
    eta: &DGSolution2D,
    elements: Blocks,
    n_nodes: usize,
    n_levels: usize,
    geom: &GeometricFactors2D,
    bathymetry: &Bathymetry2D,
    sigma: &SigmaGrid,
    bound_min: f64,
    bound_max: f64,
    average_policy: TracerAveragePolicy3D,
    thin_depth: f64,
    component: TracerComponent,
    stats: &mut TracerLimiter3DStats,
) {
    let d_sigma = sigma.d_sigma();
    let index = |i: usize, level: usize| i * n_levels + level;

    let n_elements = elements.n();
    let block_stats = reduce_blocks(
        elements,
        [&mut field[..n_elements * n_nodes * n_levels]],
        || Pooled::take(|_: &Vec<bool>| true, Vec::new),
        |thin, k, [field]| {
            let mut stats = TracerLimiter3DStats::default();
            let element = ElementIndex::new(k);
            // The thin columns are left alone
            thin.clear();
            thin.extend(
                (0..n_nodes)
                    .map(|i| bathymetry.water_depth(element, i, eta.get(k, i)) < thin_depth),
            );
            let any_thin = thin.iter().any(|&t| t);
            let thin = |i: usize| any_thin && thin[i];
            for (level, &ds) in d_sigma.iter().enumerate().take(n_levels) {
                let mut weight_sum = 0.0;
                let mut inventory = 0.0;
                let mut min_value = f64::INFINITY;
                let mut max_value = f64::NEG_INFINITY;

                for i in 0..n_nodes {
                    if thin(i) {
                        continue;
                    }
                    let value = field[index(i, level)];
                    let weight =
                        geom.node_mass(k, i) * layer_thickness(eta, bathymetry, element, i, ds);
                    weight_sum += weight;
                    inventory += weight * value;
                    min_value = min_value.min(value);
                    max_value = max_value.max(value);
                }

                if weight_sum <= MIN_INTEGRAL_WEIGHT {
                    continue;
                }

                let avg = inventory / weight_sum;

                if avg < bound_min - LIMITER_EPS || avg > bound_max + LIMITER_EPS {
                    stats.record_average_violation(component);
                    let replacement = match average_policy {
                        TracerAveragePolicy3D::PreserveConservation => avg,
                        TracerAveragePolicy3D::EnforceBounds => avg.clamp(bound_min, bound_max),
                    };

                    for i in (0..n_nodes).filter(|&i| !thin(i)) {
                        field[index(i, level)] = replacement;
                    }

                    stats.record_limited(component);
                    stats.add_inventory_correction(component, weight_sum * (replacement - avg));
                    continue;
                }

                if min_value >= bound_min - LIMITER_EPS && max_value <= bound_max + LIMITER_EPS {
                    continue;
                }

                let theta = compute_theta(avg, min_value, max_value, bound_min, bound_max);
                if theta >= 1.0 - LIMITER_EPS {
                    continue;
                }

                for i in (0..n_nodes).filter(|&i| !thin(i)) {
                    let idx = index(i, level);
                    field[idx] = avg + theta * (field[idx] - avg);
                }
                stats.record_limited(component);
            }
            stats
        },
        TracerLimiter3DStats::default,
        TracerLimiter3DStats::merged,
    );
    *stats = stats.merged(block_stats);
}

fn apply_vertical_column_bounds_field(
    field: &mut [f64],
    eta: &DGSolution2D,
    elements: Blocks,
    n_nodes: usize,
    n_levels: usize,
    geom: &GeometricFactors2D,
    bathymetry: &Bathymetry2D,
    sigma: &SigmaGrid,
    bound_min: f64,
    bound_max: f64,
    average_policy: TracerAveragePolicy3D,
    component: TracerComponent,
    stats: &mut TracerLimiter3DStats,
) {
    let d_sigma = sigma.d_sigma();
    let index = |i: usize, level: usize| i * n_levels + level;

    let n_elements = elements.n();
    let block_stats = reduce_blocks(
        elements,
        [&mut field[..n_elements * n_nodes * n_levels]],
        || (),
        |_, k, [field]| {
            let mut stats = TracerLimiter3DStats::default();
            let element = ElementIndex::new(k);
            for i in 0..n_nodes {
                let horizontal_weight = geom.node_mass(k, i);
                let mut weight_sum = 0.0;
                let mut inventory = 0.0;
                let mut min_value = f64::INFINITY;
                let mut max_value = f64::NEG_INFINITY;

                for (level, &ds) in d_sigma.iter().enumerate().take(n_levels) {
                    let value = field[index(i, level)];
                    let weight = layer_thickness(eta, bathymetry, element, i, ds);
                    weight_sum += weight;
                    inventory += weight * value;
                    min_value = min_value.min(value);
                    max_value = max_value.max(value);
                }

                if weight_sum <= MIN_INTEGRAL_WEIGHT {
                    continue;
                }

                let avg = inventory / weight_sum;
                if avg < bound_min - LIMITER_EPS || avg > bound_max + LIMITER_EPS {
                    stats.record_average_violation(component);
                    let replacement = match average_policy {
                        TracerAveragePolicy3D::PreserveConservation => avg,
                        TracerAveragePolicy3D::EnforceBounds => avg.clamp(bound_min, bound_max),
                    };

                    for level in 0..n_levels {
                        field[index(i, level)] = replacement;
                    }

                    stats.record_limited(component);
                    stats.add_inventory_correction(
                        component,
                        horizontal_weight * weight_sum * (replacement - avg),
                    );
                    continue;
                }

                if min_value >= bound_min - LIMITER_EPS && max_value <= bound_max + LIMITER_EPS {
                    continue;
                }

                let theta = compute_theta(avg, min_value, max_value, bound_min, bound_max);
                if theta >= 1.0 - LIMITER_EPS {
                    continue;
                }

                for level in 0..n_levels {
                    let idx = index(i, level);
                    field[idx] = avg + theta * (field[idx] - avg);
                }
                stats.record_limited(component);
            }
            stats
        },
        TracerLimiter3DStats::default,
        TracerLimiter3DStats::merged,
    );
    *stats = stats.merged(block_stats);
}

/// The layers' geometry and inventory weights, for the means and heights
/// the horizontal Kuzmin bounds compare.
struct LayerColumns<'a> {
    /// Every node's layer-centre height `z = η + D σ` (`[element][node][level]`).
    centres: &'a [f64],
    eta: &'a DGSolution2D,
    n_elements: usize,
    n_nodes: usize,
    n_levels: usize,
    ops: &'a DGOperators2D,
    geom: &'a GeometricFactors2D,
    bathymetry: &'a Bathymetry2D,
    sigma: &'a SigmaGrid,
    /// Columns shallower than this are left alone
    /// ([`apply_tracer_limiters_3d`]).
    thin_depth: f64,
}

/// Every node's layer-centre heights `z = η + D σ` into `centres`
/// (`[element][node][level]`).
fn fill_centre_heights(
    centres: &mut [f64],
    eta: &DGSolution2D,
    n_nodes: usize,
    n_levels: usize,
    bathymetry: &Bathymetry2D,
    sigma: &SigmaGrid,
    elements: Blocks,
) {
    let sigma_rho = sigma.sigma_rho();
    for_each_block(
        elements,
        [centres],
        || (),
        |_, k, [centres]| {
            let element = ElementIndex::new(k);
            for i in 0..n_nodes {
                let eta = eta.get(k, i);
                let depth = bathymetry.water_depth(element, i, eta).max(0.0);
                for (level, &s) in sigma_rho.iter().enumerate().take(n_levels) {
                    centres[i * n_levels + level] = eta + depth * s;
                }
            }
        },
    );
}

impl LayerColumns<'_> {
    /// The inventory weight of a node's layer of the σ-thickness `ds`. A
    /// thin column weighs nothing and is not limited.
    fn weight(
        &self,
        element: ElementIndex,
        node: usize,
        ds: f64,
        thin: impl Fn(usize) -> bool,
    ) -> f64 {
        if thin(node) {
            return 0.0;
        }
        self.geom.node_mass(element.as_usize(), node)
            * layer_thickness(self.eta, self.bathymetry, element, node, ds)
    }

    /// Whether `level` rises across the element, but for its `thin` columns,
    /// by more than [`STEEP_LEVEL`] of the thinnest of its nodes' layers.
    fn is_steep(&self, element: ElementIndex, level: usize, thin: impl Fn(usize) -> bool) -> bool {
        let ds = self.sigma.d_sigma()[level];
        let (mut low, mut high, mut thinnest) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY);
        for i in (0..self.n_nodes).filter(|&i| !thin(i)) {
            let z = self.centre_height(element, i, level);
            (low, high) = (low.min(z), high.max(z));
            thinnest = thinnest.min(layer_thickness(self.eta, self.bathymetry, element, i, ds));
        }
        high - low > STEEP_LEVEL * thinnest
    }

    /// The height `z = η + D σ` of a node's layer centre.
    fn centre_height(&self, element: ElementIndex, node: usize, level: usize) -> f64 {
        self.centres[index(element.as_usize(), node, level, self.n_nodes, self.n_levels)]
    }

    /// The inventory-weighted mean of `value(k, node, level)` over every
    /// element's layers of `elements` into `means` (`[element][level]`; NaN
    /// for a layer without water).
    fn layer_means(
        &self,
        means: &mut [f64],
        value: impl Fn(usize, usize, usize) -> f64 + Sync,
        elements: Blocks,
    ) {
        let d_sigma = self.sigma.d_sigma();
        for_each_block(
            elements,
            [means],
            || (),
            |_, k, [means]| {
                let element = ElementIndex::new(k);
                for (level, &ds) in d_sigma.iter().enumerate().take(self.n_levels) {
                    let mut weight_sum = 0.0;
                    let mut inventory = 0.0;
                    for i in 0..self.n_nodes {
                        let weight = self.geom.node_mass(k, i)
                            * layer_thickness(self.eta, self.bathymetry, element, i, ds);
                        weight_sum += weight;
                        inventory += weight * value(k, i, level);
                    }
                    means[level] = if weight_sum > MIN_INTEGRAL_WEIGHT {
                        inventory / weight_sum
                    } else {
                        f64::NAN
                    };
                }
            },
        );
    }

    /// The inventory-weighted mean height of every element layer's centres:
    /// for a tracer linear in `z`, its layer mean is its value there.
    fn layer_mean_heights(&self, heights: &mut [f64], elements: Blocks) {
        self.layer_means(
            heights,
            |k, i, level| self.centre_height(ElementIndex::new(k), i, level),
            elements,
        );
    }
}

/// The levels of an element that the horizontal Kuzmin limiter takes at
/// equal heights ([`TracerLimiter3DConfig::with_columns_at_heights`]):
/// those whose nodes' heights span more than this many of the thinnest of
/// their layers, the levels that cross a layer within the element (the
/// hydrostatic consistency number above one; Haney 1991). A level that does
/// not is limited by its layer's mean, as without the switch: nodes within
/// a layer of each other hold water that the layers' means around them
/// bound, and the scaling towards the mean keeps the layer's inventory
/// exactly and brings every node within its bounds, which the columns at
/// equal heights do not promise (they leave what the bounds cannot hold
/// where the scheme put it: a lock exchange over a flat bed left its range
/// by 1.4e-5 °C with every level at equal heights, by 6e-13 with the
/// layers' means).
pub const STEEP_LEVEL: f64 = 1.0;

/// A Kuzmin worker's scratch, per node of the element's current layer.
#[derive(Default)]
struct KuzminScratch {
    /// The union of the element's vertex patches.
    patches: Vec<usize>,
    /// The element's thin columns, which are left alone.
    thin: Vec<bool>,
    /// The node's height.
    height: Vec<f64>,
    /// The element's levels that take the columns at equal heights
    /// ([`STEEP_LEVEL`]).
    steep: Vec<bool>,
    /// What they take.
    at_heights: SteepScratch,
    /// Each tracer's values at the nodes.
    tracers: [KuzminTracerScratch; 2],
}

/// [`KuzminScratch`]'s values of one tracer.
#[derive(Default)]
struct KuzminTracerScratch {
    /// The reference stratification at the node's height (zero without one).
    reference: Vec<f64>,
    /// The departure from it, `T_i − T_ref(z_i)`.
    value: Vec<f64>,
    /// The limited state at `α = 0`.
    base: Vec<f64>,
    /// The inventory weight.
    weight: Vec<f64>,
    /// The bounds.
    bounds: Vec<(f64, f64)>,
    /// The tracer's magnitude, for the bounds' round-off margin.
    scale: Vec<f64>,
}

impl KuzminTracerScratch {
    fn clear(&mut self) {
        for buffer in [
            &mut self.reference,
            &mut self.value,
            &mut self.base,
            &mut self.weight,
            &mut self.scale,
        ] {
            buffer.clear();
        }
        self.bounds.clear();
    }
}

/// The steep levels of an element: what its nodes find at their heights,
/// and a layer's values.
#[derive(Default)]
struct SteepScratch {
    columns: AtHeights,
    beds: Vec<f64>,
    mass: Vec<f64>,
    /// The element's departures from the reference before the pass,
    /// `[node][level]`.
    departures: [Vec<f64>; 2],
    /// The current layer of one tracer.
    layer: KuzminTracerScratch,
    /// The bounds of the element's own columns at its nodes.
    own_range: Vec<(f64, f64)>,
}

impl SteepScratch {
    /// Look up the columns at the heights of element `k`'s nodes on
    /// `levels`: its own nodes' as they are before the pass (`fields`, the
    /// element's T and S), and the layers of the elements `patch(i)`.
    #[allow(clippy::too_many_arguments)]
    fn look_up<P: Iterator<Item = usize>>(
        &mut self,
        levels: std::ops::Range<usize>,
        k: usize,
        columns: &LayerColumns,
        heights: &[f64],
        tracers: &[KuzminTracer; 2],
        fields: &[&mut [f64]; 2],
        thin: impl Fn(usize) -> bool,
        patch: impl Fn(usize) -> P,
    ) {
        let (nn, nl) = (columns.n_nodes, columns.n_levels);
        self.beds.clear();
        self.beds.extend((0..nn).map(|i| {
            let eta = columns.eta.get(k, i);
            let depth = columns.bathymetry.water_depth(ElementIndex::new(k), i, eta);
            eta - depth.max(0.0)
        }));
        self.mass.clear();
        self.mass.extend((0..nn).map(|i| match thin(i) {
            true => 0.0,
            false => columns.geom.node_mass(k, i),
        }));
        let block = k * nn * nl..(k + 1) * nn * nl;
        let references = tracers.each_ref().map(|t| &t.references[block.clone()]);
        for (c, departures) in self.departures.iter_mut().enumerate() {
            departures.clear();
            departures.extend(fields[c].iter().zip(references[c]).map(|(t, r)| t - r));
        }
        let mean = |e: usize| {
            let column = e * nl..(e + 1) * nl;
            MeanColumn {
                heights: &heights[column.clone()],
                departures: tracers.each_ref().map(|t| &t.averages[column.clone()]),
                references: tracers.each_ref().map(|t| {
                    let means = t.reference_averages.as_ref();
                    &means.expect("the columns at equal heights")[column.clone()]
                }),
            }
        };
        let nodes = NodeColumns {
            centres: &columns.centres[block],
            departures: self.departures.each_ref().map(|d| &d[..]),
            references,
            beds: &self.beds,
            mass: &self.mass,
            n_levels: nl,
        };
        self.columns.fill(levels, nodes, patch, mean);
    }

    /// Limit tracer `c` on a `level` that was looked up, in the element's
    /// `field`; whether it was changed ([`kuzmin_layer_alpha_at_heights`]).
    #[allow(clippy::too_many_arguments)]
    fn limit(
        &mut self,
        k: usize,
        level: usize,
        c: usize,
        columns: &LayerColumns,
        tracer: &KuzminTracer,
        field: &mut [f64],
        thin: impl Fn(usize) -> bool,
        relaxation: f64,
    ) -> bool {
        let (nn, nl) = (columns.n_nodes, columns.n_levels);
        let layer = &mut self.layer;
        layer.clear();
        self.own_range.clear();
        let mut within = true;
        for i in 0..nn {
            let reference = tracer.references[index(k, i, level, nn, nl)];
            let value = self.departures[c][i * nl + level];
            // (a thin column has not looked and is not limited)
            let (mut own, mut own_range, mut bounds) = (value, (value, value), (value, value));
            if !thin(i) {
                let at = self.columns.at(i, level);
                let range = |[lo, hi]: &[Vec<f64>; 2]| (lo[at], hi[at]);
                own = self.columns.own[c][at];
                own_range = range(&self.columns.own_range[c]);
                let (lower, upper) = range(&self.columns.bounds[c]);
                let scale = field[i * nl + level].abs().max(reference.abs());
                bounds = relaxed_bounds(lower, upper, relaxation, scale);
                within &= (bounds.0..=bounds.1).contains(&value);
            }
            layer.reference.push(reference);
            layer.value.push(value);
            layer.base.push(own);
            layer.bounds.push(bounds);
            self.own_range.push(own_range);
        }
        if within {
            return false;
        }
        let ds = columns.sigma.d_sigma()[level];
        let mut departure = 0.0;
        for i in 0..nn {
            let weight = columns.weight(ElementIndex::new(k), i, ds, &thin);
            departure += weight * (layer.value[i] - layer.base[i]);
            layer.weight.push(weight);
        }
        let alpha = kuzmin_layer_alpha_at_heights(
            departure,
            &mut layer.base,
            &layer.value,
            &layer.weight,
            &layer.bounds,
            &self.own_range,
            &thin,
        );
        if alpha >= 1.0 - LIMITER_EPS {
            return false;
        }
        for i in (0..nn).filter(|&i| !thin(i)) {
            let base = layer.base[i];
            field[i * nl + level] = layer.reference[i] + base + alpha * (layer.value[i] - base);
        }
        true
    }
}

/// What the Kuzmin pass reads of one tracer besides its values: the
/// reference at every node's layer centre, every element layer's mean
/// departure from it, and the range of every column's nodal departures in
/// its bottom and top layers.
struct KuzminTracer {
    references: Pooled<Vec<f64>>,
    averages: Pooled<Vec<f64>>,
    end_ranges: Pooled<Vec<[f64; 4]>>,
    /// With the columns at equal heights: every element layer's mean of
    /// the reference at its nodes (the layer's mean value is its mean
    /// departure plus this).
    reference_averages: Option<Pooled<Vec<f64>>>,
}

impl KuzminTracer {
    /// The tracer `field`'s pass data, with `references`, the reference at
    /// every node's layer centre (zero without one), on `elements`.
    fn new(
        field: &[f64],
        references: Pooled<Vec<f64>>,
        columns: &LayerColumns,
        elements: Blocks,
        at_heights: bool,
    ) -> Self {
        let (n_elements, n_nodes, n_levels) =
            (columns.n_elements, columns.n_nodes, columns.n_levels);
        let take_means = || {
            Pooled::take(
                |a: &Vec<f64>| a.len() == n_elements * n_levels,
                || vec![f64::NAN; n_elements * n_levels],
            )
        };
        let mut averages = take_means();
        let reference_averages = at_heights.then(|| {
            let mut means = take_means();
            let references: &[f64] = &references;
            columns.layer_means(
                &mut means,
                |k, i, level| references[index(k, i, level, n_nodes, n_levels)],
                elements,
            );
            means
        });
        let mut end_ranges = Pooled::take(
            |a: &Vec<[f64; 4]>| a.len() == n_elements,
            || vec![[f64::NAN; 4]; n_elements],
        );
        {
            let references: &[f64] = &references;
            let departure = |k, i, level| {
                let j = index(k, i, level, n_nodes, n_levels);
                field[j] - references[j]
            };
            columns.layer_means(&mut averages, departure, elements);
            for_each_block(
                elements,
                [&mut end_ranges[..]],
                || (),
                |_, k, [range]| {
                    let (bottom, top) = (0..n_nodes).fold(
                        (
                            [f64::INFINITY, f64::NEG_INFINITY],
                            [f64::INFINITY, f64::NEG_INFINITY],
                        ),
                        |([b0, b1], [t0, t1]), i| {
                            let (b, t) = (departure(k, i, 0), departure(k, i, n_levels - 1));
                            ([b0.min(b), b1.max(b)], [t0.min(t), t1.max(t)])
                        },
                    );
                    range[0] = [bottom[0], bottom[1], top[0], top[1]];
                },
            );
        }
        Self {
            references,
            averages,
            end_ranges,
            reference_averages,
        }
    }

    /// Element `e`'s column at the height `bracket` was found for (its
    /// `level`), if it has water there, for a node whose reference is
    /// `at_node`: its value and bounds ([`HeightBracket::column_value`]:
    /// the means of its two layers bracketing that height), with the
    /// columns at equal heights within the layers' own values too
    /// ([`HeightBracket::column_within`]).
    #[inline]
    fn column_at(
        &self,
        e: usize,
        bracket: &HeightBracket,
        level: usize,
        n_levels: usize,
        at_node: f64,
    ) -> Option<(f64, f64, f64)> {
        let column = e * n_levels..(e + 1) * n_levels;
        if !self.averages[column.start + level].is_finite() {
            return None;
        }
        let (means, ends) = (&self.averages[column.clone()], self.end_ranges[e]);
        Some(match &self.reference_averages {
            Some(references) => bracket.column_within(means, &references[column], ends, at_node),
            None => bracket.column_value(means, ends),
        })
    }
}

/// Horizontal Kuzmin limiting of `temp` and `salt`, layer by layer, against
/// bounds taken at constant height, of their departures from a `reference`
/// stratification (none is zero).
///
/// On a sloping bed a σ-layer crosses the stratification, so a smooth `T(z)`
/// varies along it, extremal where the bed is (the top of a seamount). The
/// classic limiter took that for a front twice over: it bounded the nodes by
/// the neighbours' means on the same layer, which a smooth stratification
/// exceeds at every bed extremum, and it scaled the whole deviation from the
/// layer's mean, so that a round-off clip at a node near the mean's height
/// flattened the layer's stratification; a stratified seamount at rest
/// reached 0.15 m/s in 15 min. Here:
///
/// - each node is bounded by its patch's columns (a vertex by its own patch,
///   every node by the union of the element's vertex patches) *at the
///   node's height*: each column's layer means interpolated linearly in `z`,
///   and the means of its two layers bracketing that height (the cells above
///   and below of a 3D vertex patch; [`HeightBracket`]). A `T(z)` linear
///   over the patch is within its bounds, and so is a smooth vertical
///   extremum between thick layers;
/// - what is scaled is the departure `d_i = T_i − T̂_i` from the element's
///   own column at the node's height, about its inventory-weighted mean `m`:
///   `T_i ← T̂_i + m + α (d_i − m)`, which keeps the layer's inventory (the
///   change `−(1 − α)(d_i − m)` has zero weighted mean). At `α = 0` the layer
///   is its own column's stratification, not a flat mean (`m` is spread
///   within the bounds as far as they allow, see below).
///
/// Layer means cannot represent a *curved* `T(z)` at the nodes' heights where
/// the layers are thick against the curvature and steep across an element
/// (a pycnocline over a seamount's flank: up to 1.8 °C of 17 changed at rest). A
/// `reference` stratification takes the curvature out: the limiter works on
/// `T − T_ref(z)`, zero at rest for any horizontally uniform `T_ref`.
///
/// On a flat bed with `η` flat and no reference every node sits at its
/// layer's mean height, `T̂_i` is the layer's mean and `m = 0`: the classic
/// limiter.
///
/// A layer whose nodes are all within their bounds has `α = 1` and is left
/// before those are whole: a node's patch is read only until its bounds so
/// far hold it. (On steep levels most layers have a node outside; there the
/// columns of all levels are looked up at once, `column_lanes`.)
///
/// Both tracers go through one pass: where each column's layer means bracket
/// a node's height is the same for both, and is found once.
///
/// `AT_HEIGHTS`: [`TracerLimiter3DConfig::columns_at_heights`], a constant of
/// the pass so that without it the pass is the code it was.
#[allow(clippy::too_many_arguments)]
fn apply_horizontal_kuzmin_fields<const AT_HEIGHTS: bool>(
    [temp, salt]: [&mut [f64]; 2],
    reference: Option<&TracerReferenceProfile>,
    columns: &LayerColumns,
    heights: &[f64],
    mesh: &Mesh2D,
    relaxation: f64,
    stats: &mut TracerLimiter3DStats,
    elements: Blocks,
    patches: Blocks,
) {
    const COMPONENTS: [TracerComponent; 2] =
        [TracerComponent::Temperature, TracerComponent::Salinity];
    let (n_elements, n_nodes, n_levels) = (columns.n_elements, columns.n_nodes, columns.n_levels);
    // The reference at every node's layer centre, looked up once for both
    // tracers (each value is read three times below)
    let n_values = n_elements * n_nodes * n_levels;
    let take = || Pooled::take(|a: &Vec<f64>| a.len() == n_values, || vec![0.0; n_values]);
    let (mut temp_references, mut salt_references) = (take(), take());
    if let Some(profile) = reference {
        let samples = [
            profile.component(TracerComponent::Temperature),
            profile.component(TracerComponent::Salinity),
        ];
        for_each_block(
            patches,
            [&mut temp_references[..], &mut salt_references[..]],
            || (),
            |_, k, [temp, salt]| {
                let offset = k * n_nodes * n_levels;
                for (j, (t, s)) in temp.iter_mut().zip(salt).enumerate() {
                    let bracket = samples[0].bracket(columns.centres[offset + j]);
                    *t = samples[0].at_bracket(bracket);
                    *s = samples[1].at_bracket(bracket);
                }
            },
        );
    } else {
        for_each_block(
            patches,
            [&mut temp_references[..], &mut salt_references[..]],
            || (),
            |_, _, [temp, salt]| {
                temp.fill(0.0);
                salt.fill(0.0);
            },
        );
    }
    let tracers = [
        KuzminTracer::new(temp, temp_references, columns, patches, AT_HEIGHTS),
        KuzminTracer::new(salt, salt_references, columns, patches, AT_HEIGHTS),
    ];
    let local = |i: usize, level: usize| i * n_levels + level;
    // Element `e`'s column at height `z` (near `level`): where its layer
    // means bracket `z`, shared by both tracers
    let bracket_at = |e: usize, z: f64, level: usize| {
        let column = e * n_levels..(e + 1) * n_levels;
        HeightBracket::find(&heights[column], z, level)
    };

    let block_stats = reduce_blocks(
        elements,
        [&mut temp[..n_values], &mut salt[..n_values]],
        || Pooled::take(|_: &KuzminScratch| true, KuzminScratch::default),
        |scratch, k, fields| {
            let KuzminScratch {
                patches,
                thin,
                height,
                steep,
                at_heights,
                tracers: tracer_scratch,
            } = &mut **scratch;
            let mut stats = TracerLimiter3DStats::default();
            let element = ElementIndex::new(k);
            thin.clear();
            thin.extend((0..n_nodes).map(|i| {
                columns
                    .bathymetry
                    .water_depth(element, i, columns.eta.get(k, i))
                    < columns.thin_depth
            }));
            if thin.iter().all(|&t| t) {
                return stats;
            }
            // Most elements have none
            let any_thin = thin.iter().any(|&t| t);
            let thin = |i: usize| any_thin && thin[i];
            let vertices = mesh.element_vertex_indices(element);
            // The union of the element's vertex patches
            patches.clear();
            for &vertex in &vertices {
                for &e in mesh.elements_at_vertex(vertex) {
                    if !patches.contains(&e) {
                        patches.push(e);
                    }
                }
            }
            // A node's patch: a vertex's own, any other node's (P2 and up)
            // the union
            let patch_of = |i: usize| match node_to_vertex(i, columns.ops.n_1d) {
                Some(local_vertex) => mesh.elements_at_vertex(vertices[local_vertex]),
                None => &patches[..],
            };
            // The tracers with water in a layer
            let present = |level: usize| {
                tracers
                    .each_ref()
                    .map(|t| t.averages[k * n_levels + level].is_finite())
            };

            // The levels that rise across the element by more than a layer
            // take the columns at equal heights, the others the layers' means
            steep.clear();
            if AT_HEIGHTS {
                steep.extend((0..n_levels).map(|level| columns.is_steep(element, level, thin)));
            }
            if let Some(first) = steep.iter().position(|&s| s) {
                let last = steep.iter().rposition(|&s| s).expect("one is");
                at_heights.look_up(
                    first..last + 1,
                    k,
                    columns,
                    heights,
                    &tracers,
                    &fields,
                    thin,
                    |i| patch_of(i).iter().copied().filter(|&e| e != k),
                );
                for level in (first..=last).filter(|&level| steep[level]) {
                    for c in (0..2).filter(|&c| present(level)[c]) {
                        let field = &mut *fields[c];
                        let tracer = &tracers[c];
                        if at_heights.limit(k, level, c, columns, tracer, field, thin, relaxation) {
                            stats.record_limited(COMPONENTS[c]);
                        }
                    }
                }
            }

            // Element `e`'s column at the height `z` of node `i` of `level`:
            // its bounds, into the `range` of each tracer that is `wanted`
            let widen = |range: &mut [(f64, f64); 2],
                         wanted: [bool; 2],
                         (e, z): (usize, f64),
                         (i, level): (usize, usize)| {
                let bracket = bracket_at(e, z, level);
                let node = index(k, i, level, n_nodes, n_levels);
                for c in (0..2).filter(|&c| wanted[c]) {
                    let tracer = &tracers[c];
                    let at_node = tracer.references[node];
                    if let Some((value, a, b)) =
                        tracer.column_at(e, &bracket, level, n_levels, at_node)
                    {
                        let (lo, hi) = range[c];
                        range[c] = (lo.min(value.min(a).min(b)), hi.max(value.max(a).max(b)));
                    }
                }
            };
            for (level, &ds) in columns.sigma.d_sigma().iter().enumerate().take(n_levels) {
                if AT_HEIGHTS && steep[level] {
                    continue;
                }
                let present = present(level);
                if !present.iter().any(|&p| p) {
                    continue;
                }
                // The tracers with a node that is not seen to lie within its
                // bounds: only they can be limited. The bounds only widen
                // from one column of the patch to the next, so the first
                // few, the element's own before the others, mostly settle a
                // node
                let mut limit = [false; 2];
                for i in (0..n_nodes).filter(|&i| !thin(i)) {
                    let mut out = [0, 1].map(|c| present[c] && !limit[c]);
                    let z = columns.centre_height(element, i, level);
                    let mut range = [(f64::INFINITY, f64::NEG_INFINITY); 2];
                    let others = patch_of(i).iter().copied().filter(|&e| e != k);
                    for e in std::iter::once(k).chain(others) {
                        widen(&mut range, out, (e, z), (i, level));
                        for c in 0..2 {
                            if !out[c] || range[c].0 > range[c].1 {
                                continue;
                            }
                            let field = fields[c][local(i, level)];
                            let reference =
                                tracers[c].references[index(k, i, level, n_nodes, n_levels)];
                            let scale = field.abs().max(reference.abs());
                            let (lower, upper) = range[c];
                            let (lo, hi) = relaxed_bounds(lower, upper, relaxation, scale);
                            out[c] = !(lo..=hi).contains(&(field - reference));
                        }
                        if out == [false; 2] {
                            break;
                        }
                    }
                    limit = [0, 1].map(|c| limit[c] || out[c]);
                    if limit == present {
                        break;
                    }
                }
                if limit == [false; 2] {
                    continue;
                }

                height.clear();
                for scratch in tracer_scratch.iter_mut() {
                    scratch.clear();
                }
                // The element's own column at each node's height, `T̂_i`
                let mut weight_sum = [0.0; 2];
                let mut departure = [0.0; 2];
                for i in 0..n_nodes {
                    let z = columns.centre_height(element, i, level);
                    let bracket = bracket_at(k, z, level);
                    height.push(z);
                    let node_weight = columns.weight(element, i, ds, thin);
                    for c in (0..2).filter(|&c| limit[c]) {
                        let (tracer, scratch) = (&tracers[c], &mut tracer_scratch[c]);
                        let node_reference =
                            tracer.references[index(k, i, level, n_nodes, n_levels)];
                        let (own, ..) = tracer
                            .column_at(k, &bracket, level, n_levels, node_reference)
                            .expect("the layer has water");
                        let field = fields[c][local(i, level)];
                        let node_value = field - node_reference;
                        weight_sum[c] += node_weight;
                        departure[c] += node_weight * (node_value - own);
                        scratch.reference.push(node_reference);
                        scratch.value.push(node_value);
                        scratch.base.push(own);
                        scratch.weight.push(node_weight);
                        scratch.scale.push(field.abs().max(node_reference.abs()));
                    }
                }
                // The bounds: every vertex within its own patch's, every other
                // node within the union's. Each column's range at a node's
                // height, widened by `relaxation` and by round-off relative
                // to the tracer's scale
                for i in 0..n_nodes {
                    let mut range = [(f64::INFINITY, f64::NEG_INFINITY); 2];
                    for &e in patch_of(i) {
                        widen(&mut range, limit, (e, height[i]), (i, level));
                    }
                    for c in (0..2).filter(|&c| limit[c]) {
                        let scratch = &mut tracer_scratch[c];
                        let (lower, upper) = range[c];
                        let bounds = relaxed_bounds(lower, upper, relaxation, scratch.scale[i]);
                        scratch.bounds.push(bounds);
                    }
                }

                for c in (0..2).filter(|&c| limit[c]) {
                    let KuzminTracerScratch {
                        reference,
                        value,
                        base,
                        weight,
                        bounds,
                        ..
                    } = &mut tracer_scratch[c];
                    let alpha = kuzmin_layer_alpha(
                        departure[c],
                        weight_sum[c],
                        base,
                        value,
                        weight,
                        bounds,
                        thin,
                    );
                    if alpha >= 1.0 - LIMITER_EPS {
                        continue;
                    }

                    let field = &mut *fields[c];
                    for i in (0..n_nodes).filter(|&i| !thin(i)) {
                        field[local(i, level)] =
                            reference[i] + base[i] + alpha * (value[i] - base[i]);
                    }
                    stats.record_limited(COMPONENTS[c]);
                }
            }
            stats
        },
        TracerLimiter3DStats::default,
        TracerLimiter3DStats::merged,
    );
    *stats = stats.merged(block_stats);
}

/// An element's own column at the height of its node `i`'s level `level`,
/// from its nodes' columns at that height
/// ([`TracerLimiter3DConfig::with_columns_at_heights`]): for each of the two
/// tracers `(value, lower, upper)`, the means over the nodes with water at
/// that height (weighted by `mass(j)`, `None` for a node left out) of their
/// columns' value there (their two cells around it, interpolated linearly)
/// and of the bounds those two cells give ([`bounds_of_pair`]: their
/// departures and their own values, both), the value within them.
///
/// `centres` are the nodes' cell heights, `inputs` the tracers' departures
/// from their `references` at the cells (all `[node][level]`), `beds` the
/// nodes' beds.
///
/// Beyond a column's end cell's centre (but in its water) there is no
/// second cell: the column's value is the cell's departure (the
/// reference's shape through the cell), brought between the cell's own
/// value and the node's (no new value: uniform water is itself, the
/// reference at rest is the reference), and that value is both its bounds
/// ([`value_beyond`]).
///
/// The slices are the element's. The GPU's limiter calls this on its own
/// arrays; the pass here takes all of a node's levels together, to the same
/// bits (`column_lanes`).
#[inline]
pub fn columns_at_height(
    centres: &[f64],
    beds: &[f64],
    mass: impl Fn(usize) -> Option<f64>,
    inputs: [&[f64]; 2],
    references: [&[f64]; 2],
    (i, level): (usize, usize),
    n_levels: usize,
) -> [(f64, f64, f64); 2] {
    let z = centres[i * n_levels + level];
    let top = n_levels - 1;
    let mut sums = [[0.0; 3]; 2];
    let mut total = 0.0;
    for (j, &bed) in beds.iter().enumerate() {
        let Some(mass) = mass(j) else {
            continue;
        };
        // (the node's own column is at its own height by definition)
        if j != i && z < bed {
            continue;
        }
        let column = &centres[j * n_levels..][..n_levels];
        // Count the interior centres at or below z: one or two layers have
        // none
        let m = column[1..top.max(1)].partition_point(|&height| z >= height);
        total += mass;
        for c in 0..2 {
            let (departure, reference) =
                (&inputs[c][j * n_levels..], &references[c][j * n_levels..]);
            let at_node = references[c][i * n_levels + level];
            let (value, lower, upper) = if top == 0 || z < column[0] || z > column[top] {
                let end = if top == 0 || z < column[0] { 0 } else { top };
                let node = inputs[c][i * n_levels + level];
                let value = value_beyond(departure[end], reference[end], at_node, node);
                (value, value, value)
            } else {
                let spacing = column[m + 1] - column[m];
                let w = if spacing > 0.0 {
                    (z - column[m]) / spacing
                } else {
                    0.0
                };
                let (a, b) = (departure[m], departure[m + 1]);
                let (lower, upper) =
                    bounds_of_pair((a, b), (reference[m] - at_node, reference[m + 1] - at_node));
                ((a + w * (b - a)).max(lower).min(upper), lower, upper)
            };
            sums[c][0] += mass * value;
            sums[c][1] += mass * lower;
            sums[c][2] += mass * upper;
        }
    }
    if total == 0.0 {
        // A thin node below the beds of its element's other columns (water
        // in a hollow behind higher ground): no column that counts is at its
        // height, its own being thin. It is its own column: it weighs
        // nothing and is not limited, and its departure must be none (0/0
        // here made the layer's excess NaN, and the limiter then moved every
        // node by all its room: the layer's inventory was not kept)
        return [0, 1].map(|c| {
            let value = inputs[c][i * n_levels + level];
            (value, value, value)
        });
    }
    sums.map(|[value, lower, upper]| (value / total, lower / total, upper / total))
}

/// A column's value at a height in its water beyond its end cell's centre:
/// that cell's `departure`, brought between the cell's own value (the
/// departure plus its `reference`, less the reference `at_node`) and the
/// node's departure `node`.
#[inline(always)]
pub fn value_beyond(departure: f64, reference: f64, at_node: f64, node: f64) -> f64 {
    let cell = departure + reference - at_node;
    departure.max(cell.min(node)).min(cell.max(node))
}

/// The bounds `(lower, upper)` that a column's two layers around a height
/// give a node whose reference is `at_node`, as departures from it
/// ([`TracerLimiter3DConfig::with_columns_at_heights`]): `means` are the
/// column's layer means of the departures, `references` its layer means of
/// the reference, `bracket` where its layers' heights bracket the node's
/// ([`bounds_of_pair`] of that pair). The slices are the column's; the
/// GPU's limiter calls it on its own arrays.
#[inline]
pub fn pair_bounds_at(
    bracket: &HeightBracket,
    means: &[f64],
    references: &[f64],
    at_node: f64,
) -> (f64, f64) {
    let (lo, hi) = if bracket.single {
        (0, 0)
    } else {
        (bracket.lo, bracket.lo + 1)
    };
    bounds_of_pair(
        (means[lo], means[hi]),
        (references[lo] - at_node, references[hi] - at_node),
    )
}

/// The bounds `(lower, upper)` that two cells of a column, one above the
/// other, give the water between them at a node's height, as departures
/// from the reference there
/// ([`TracerLimiter3DConfig::with_columns_at_heights`]). `departures` are
/// the two cells' departures from the reference at their own heights, and
/// `references` that reference less the node's.
///
/// The water is bounded by the cells' departures (the interval `I_d`) and by
/// their own values, `departure + reference` (`I_a`): the bounds are where
/// the two meet. They do whenever the node's reference lies between the two
/// cells' (a reference monotone between them: `I_d` has an end at or above
/// the lower value and one at or below the upper). Where they do not, the
/// values bound.
#[inline(always)]
pub fn bounds_of_pair<L: Lane>(departures: (L, L), references: (L, L)) -> (L, L) {
    let (a, b) = departures;
    let (at_a, at_b) = (a + references.0, b + references.1);
    let (value_lo, value_hi) = (Lane::min(at_a, at_b), Lane::max(at_a, at_b));
    let lo = Lane::max(Lane::min(a, b), value_lo);
    let hi = Lane::min(Lane::max(a, b), value_hi);
    let meet = lo.at_most(hi);
    (L::select(meet, lo, value_lo), L::select(meet, hi, value_hi))
}

/// Where a column's layer-mean heights (bottom first) bracket a height `z`,
/// found once for every tracer ([`Self::find`], searching from `level`). Its
/// [`Self::column_value`] of a tracer's layer `means` is `(value, lower,
/// upper)`: the means interpolated linearly to `z` (exact for a tracer linear
/// in `z`) and the means of the two layers whose heights bracket `z` (the end
/// pair beyond them).
///
/// Beyond its end layers' means the value extrapolates the end pair, clamped
/// to the range of the column's nodal values in that end layer
/// (`[bottom min, bottom max, top min, top max]`). A node of the column
/// itself is never beyond them, so at the deepest node of a pit the
/// extrapolation is still exact for a linear `T(z)`; and a thin column (a
/// shoreline film, its layers mm apart) does not extend its last step over
/// metres.
///
/// Kuzmin's bounds take, from each neighbour column, the bracketing means as
/// well as the value, as Thetis's vertex patches on prisms take the cells
/// above and below (Kärnä et al. 2018): a node may hold what its 3D
/// neighbourhood holds. Bounded by the interpolated values alone, the limiter
/// cut every smooth vertical extremum between thick layers (the departure of
/// a displaced pycnocline peaks where `∂T/∂z` does): on the seamount at
/// `r_x0` 0.32 it changed 55–75 % of the element layers every stage, by up
/// to 0.2 °C at depth, and every such change over a slope is a pressure
/// gradient the advection did not make. With the bracketing means it limits
/// about half as many. On a flat bed a node's own layer is one of the pair: a
/// sharp interface between layers is bounded by both water masses' means
/// (the lock exchanges stay in range to 5e-12 °C).
pub struct HeightBracket {
    /// The lower layer of the pair.
    lo: usize,
    /// `(z − z_lo)/(z_hi − z_lo)`, or `None` for coincident heights.
    fraction: Option<f64>,
    /// `z` below the bottom layer's height (−1), above the top's (+1), or
    /// within them (0).
    beyond: i8,
    /// A column of one layer.
    single: bool,
}

impl HeightBracket {
    /// The lower layer of the pair around `z` ([`Self::find`]).
    #[inline(always)]
    pub fn lower_layer(heights: &[f64], z: f64, level: usize) -> usize {
        let n = heights.len();
        let mut lo = level.min(n.saturating_sub(2));
        while lo > 0 && z < heights[lo] {
            lo -= 1;
        }
        while lo + 2 < n && z > heights[lo + 1] {
            lo += 1;
        }
        lo
    }

    /// Where the layer-mean `heights` of a column bracket `z`, searching
    /// from `level`'s pair (a node's own layer: the search is short).
    #[inline]
    pub fn find(heights: &[f64], z: f64, level: usize) -> Self {
        let n = heights.len();
        if n == 1 {
            return Self {
                lo: 0,
                fraction: None,
                beyond: 0,
                single: true,
            };
        }
        let lo = Self::lower_layer(heights, z, level);
        let spacing = heights[lo + 1] - heights[lo];
        Self {
            lo,
            fraction: (spacing > 0.0).then(|| (z - heights[lo]) / spacing),
            beyond: if z < heights[0] {
                -1
            } else if z > heights[n - 1] {
                1
            } else {
                0
            },
            single: false,
        }
    }

    /// [`Self::column_value`] of the departures `means` as `(value, least,
    /// largest)`, brought within what the two layers' own values allow a
    /// node whose reference is `at_node` (`references`: the reference's
    /// layer means; [`TracerLimiter3DConfig::with_columns_at_heights`], on
    /// the levels that stay on the layers' means).
    ///
    /// The departures alone bound water unlike the reference by the
    /// reference's change over the two layers: a cell of 9.93 °C, the
    /// coldest water there is, 1.5 °C under its reference, allowed 9.18 °C
    /// at a node half a layer below (the stratified tide across a shoal,
    /// 2026-12-22). So the node's value, `departure + at_node`, also stays
    /// between the two layers' mean values, widened by as much as the
    /// reference at the node lies outside *its* two layers' means (beyond
    /// the end layers' heights, and by the reference's curvature over a
    /// layer that rises). The two intervals always meet: a node whose
    /// reference lies between the layers' has the departure interpolated
    /// there *in the reference* in both, any other the departure of the
    /// layer nearer it. The reference at rest, whose departures are zero, is
    /// within the bounds, and where the reference does not vary they are
    /// [`Self::column_value`]'s to the bit. Beyond the end layers the
    /// extrapolated value stays allowed.
    #[inline]
    pub fn column_within(
        &self,
        means: &[f64],
        references: &[f64],
        end_ranges: [f64; 4],
        at_node: f64,
    ) -> (f64, f64, f64) {
        let (value, a, b) = self.column_value(means, end_ranges);
        if self.single {
            return (value, a, b);
        }
        let (r_a, r_b) = (references[self.lo], references[self.lo + 1]);
        if r_a == at_node && r_b == at_node {
            return (value, a, b);
        }
        let outside = (r_a.min(r_b) - at_node)
            .max(at_node - r_a.max(r_b))
            .max(0.0);
        let (at_a, at_b) = (a + (r_a - at_node), b + (r_b - at_node));
        let (mut from, mut to) = (at_a.min(at_b) - outside, at_a.max(at_b) + outside);
        if self.beyond != 0 {
            (from, to) = (from.min(value), to.max(value));
        }
        let (lower, upper) = (value.min(a).min(b).max(from), value.max(a).max(b).min(to));
        // (they meet but for round-off)
        let (lower, upper) = (lower.min(upper), lower.max(upper));
        (value.max(lower).min(upper), lower, upper)
    }

    /// The column's `(value, lower, upper)` from its layer `means` and the
    /// range of its end layers' nodal values (`[bottom min, bottom max, top
    /// min, top max]`).
    #[inline]
    pub fn column_value(&self, means: &[f64], end_ranges: [f64; 4]) -> (f64, f64, f64) {
        if self.single {
            return (means[0], means[0], means[0]);
        }
        let (lower, upper) = (means[self.lo], means[self.lo + 1]);
        let Some(fraction) = self.fraction else {
            return (0.5 * (lower + upper), lower, upper);
        };
        let value = lower + fraction * (upper - lower);
        let value = match self.beyond {
            -1 => value.clamp(end_ranges[0], end_ranges[1]),
            1 => value.clamp(end_ranges[2], end_ranges[3]),
            _ => value,
        };
        (value, lower, upper)
    }
}

/// `[bound_min, bound_max]` widened by `relaxation` (≥ 1) times its range,
/// and by a round-off margin relative to its values and the tracer's
/// `scale` (bounds interpolated at a node's height close on its value in a
/// smooth stratification); unbounded for no data.
pub fn relaxed_bounds(bound_min: f64, bound_max: f64, relaxation: f64, scale: f64) -> (f64, f64) {
    if !bound_min.is_finite() || !bound_max.is_finite() {
        return (f64::NEG_INFINITY, f64::INFINITY);
    }

    let range = bound_max - bound_min;
    let expand = 0.5 * range * (relaxation - 1.0).max(0.0)
        + ROUND_OFF * bound_min.abs().max(bound_max.abs()).max(scale);
    (bound_min - expand, bound_max + expand)
}

/// One tracer's Kuzmin limiting of an element layer
/// ([`apply_tracer_limiters_3d`]'s horizontal pass): its limited state at
/// `α = 0` into `base` (on entry the element's own column at each node's
/// height, `T̂_i`), and the largest `α` that keeps every node but the `thin`
/// ones within its `bounds`; the limited departures are then
/// `base_i + α (value_i − base_i)`. `departure` is `Σ w_i (value_i − T̂_i)`
/// over the nodes' inventory weights `weight`, and `weight_sum` is `Σ w_i`.
///
/// The state at `α = 0` is `T̂` shifted by the departure's mean `m` to keep
/// the inventory. The shift goes into each node's room within its bounds
/// (`T̂_i` is one of its candidates) in proportion to it, then into the room
/// within the element's widest bounds, then (if not even those hold the
/// layer's mean) uniformly. A shift as a factor on the column's structure,
/// or a fallback to the layer's mean, would be ill-conditioned: that
/// structure vanishes at nodes near the layer's mean height, where a
/// round-off violation would set the factor, and flattening it over a slope
/// drives a flow.
///
/// The slices are the layer's nodes'; the GPU's limiter calls it on its own
/// arrays.
pub fn kuzmin_layer_alpha(
    departure: f64,
    weight_sum: f64,
    base: &mut [f64],
    value: &[f64],
    weight: &[f64],
    bounds: &[(f64, f64)],
    thin: impl Fn(usize) -> bool,
) -> f64 {
    let n_nodes = base.len();
    let m = departure / weight_sum;
    let mut need = m.abs() * weight_sum;
    let widest = bounds
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &(lo, hi)| {
            (a.min(lo), b.max(hi))
        });
    let room_of =
        |own: f64, (lo, hi): (f64, f64)| if m > 0.0 { hi - own } else { own - lo }.max(0.0);
    for tier in 0..2 {
        let node_bounds = |i: usize| if tier == 0 { bounds[i] } else { widest };
        let room: f64 = (0..n_nodes)
            .map(|i| weight[i] * room_of(base[i], node_bounds(i)))
            .sum();
        if need <= 0.0 || !room.is_finite() || room <= 0.0 {
            continue;
        }
        let fraction = (need / room).min(1.0);
        for (i, own) in base.iter_mut().enumerate() {
            *own += m.signum() * fraction * room_of(*own, node_bounds(i));
        }
        need -= need.min(room);
    }
    for own in base.iter_mut() {
        *own += m.signum() * need / weight_sum;
    }

    (0..n_nodes)
        .filter(|&i| !thin(i))
        .map(|i| {
            let (lo, hi) = bounds[i];
            compute_kuzmin_alpha(base[i], value[i], lo, hi)
        })
        .fold(1.0_f64, f64::min)
}

/// [`kuzmin_layer_alpha`] with the columns at equal heights
/// ([`TracerLimiter3DConfig::with_columns_at_heights`]): `base` holds on
/// entry the element's column at each node's own height, and the nodes of a
/// layer may lie at heights that share no water.
///
/// The layer's inventory is `Σ w_i value_i`, and `departure` is its excess
/// `Σ w_i (value_i − base_i)` over the columns'. The state at `α = 0` keeps
/// it in three steps, each taking what the one before could not hold, in
/// proportion to the nodes' room for it:
///
/// 1. the nodes whose own departure `d_i = value_i − base_i` has the
///    excess's sign keep a part of it, within their `bounds`;
/// 2. every node takes a part within its own element's bounds at its
///    height (`own_range`: its columns' cells around that height, so a node
///    of the mixed layer has no room for the water of the pycnocline);
/// 3. the nodes of step 1 keep the rest of their own departure, beyond
///    their bounds (always enough: the departures of the excess's sign
///    weigh at least the excess).
///
/// No node is shifted by what the others of its layer hold at other
/// heights: the shift of [`kuzmin_layer_alpha`], into the room within the
/// patches' bounds and then within the element's widest, gave a node in the
/// mixed layer the mean departure of its layer's nodes in the pycnocline
/// (0.2 to 0.3 °C over the warmest water of the 2926 patch in the
/// reference's seiche). A node at its column's value is left where it is,
/// and a node of step 1 or 3 stays between its value and its element's
/// column at its height. What the bounds cannot hold (step 3) stays where
/// the scheme put it.
pub fn kuzmin_layer_alpha_at_heights(
    departure: f64,
    base: &mut [f64],
    value: &[f64],
    weight: &[f64],
    bounds: &[(f64, f64)],
    own_range: &[(f64, f64)],
    thin: impl Fn(usize) -> bool,
) -> f64 {
    let n_nodes = base.len();
    let sign = if departure < 0.0 { -1.0 } else { 1.0 };
    let mut need = departure.abs();
    let room_within =
        |(lo, hi): (f64, f64), own: f64| if sign > 0.0 { hi - own } else { own - lo }.max(0.0);
    for step in 0..3 {
        if need <= 0.0 {
            break;
        }
        let part = |i: usize, own: f64| {
            let departure = (sign * (value[i] - own)).max(0.0);
            match step {
                0 => departure.min(room_within(bounds[i], own)),
                1 => room_within(own_range[i], own),
                _ => departure,
            }
        };
        let room: f64 = (0..n_nodes)
            .filter(|&i| !thin(i))
            .map(|i| weight[i] * part(i, base[i]))
            .sum();
        if room <= 0.0 || !room.is_finite() {
            continue;
        }
        let fraction = (need / room).min(1.0);
        for i in (0..n_nodes).filter(|&i| !thin(i)) {
            base[i] += sign * fraction * part(i, base[i]);
        }
        need -= need.min(room);
    }
    (0..n_nodes)
        .filter(|&i| !thin(i))
        .map(|i| {
            let (lo, hi) = bounds[i];
            compute_kuzmin_alpha(base[i], value[i], lo, hi)
        })
        .fold(1.0_f64, f64::min)
}

/// The Zhang–Shu factor `θ ∈ [0, 1]` on a layer's deviations from its mean
/// `avg` that brings its values, from `min_value` to `max_value`, within
/// `[bound_min, bound_max]`.
pub fn compute_theta(
    avg: f64,
    min_value: f64,
    max_value: f64,
    bound_min: f64,
    bound_max: f64,
) -> f64 {
    let mut theta: f64 = 1.0;

    if min_value < bound_min && (avg - min_value).abs() > LIMITER_EPS {
        theta = theta.min((avg - bound_min) / (avg - min_value));
    }

    if max_value > bound_max && (max_value - avg).abs() > LIMITER_EPS {
        theta = theta.min((bound_max - avg) / (max_value - avg));
    }

    theta.clamp(0.0, 1.0)
}

/// The largest `α ∈ [0, 1]` that keeps `avg + α (value − avg)` within
/// `[bound_min, bound_max]` (1 for a deviation under [`LIMITER_EPS`]).
pub fn compute_kuzmin_alpha(avg: f64, value: f64, bound_min: f64, bound_max: f64) -> f64 {
    let deviation = value - avg;
    if deviation.abs() < LIMITER_EPS {
        return 1.0;
    }

    let mut alpha: f64 = 1.0;

    if value < bound_min && deviation < 0.0 {
        alpha = alpha.min((avg - bound_min) / (avg - value));
    }

    if value > bound_max && deviation > 0.0 {
        alpha = alpha.min((bound_max - avg) / (value - avg));
    }

    alpha.clamp(0.0, 1.0)
}

/// The local vertex at `node`, if it is one.
pub fn node_to_vertex(node: usize, n_1d: usize) -> Option<usize> {
    (0..4).find(|&local_vertex| vertex_to_node_index(local_vertex, n_1d) == node)
}

fn vertex_to_node_index(local_vertex: usize, n_1d: usize) -> usize {
    match local_vertex {
        0 => 0,
        1 => n_1d - 1,
        2 => n_1d * n_1d - 1,
        3 => n_1d * (n_1d - 1),
        _ => panic!("Invalid local vertex index: {}", local_vertex),
    }
}

fn layer_thickness(
    eta: &DGSolution2D,
    bathymetry: &Bathymetry2D,
    element: ElementIndex,
    node: usize,
    d_sigma: f64,
) -> f64 {
    let eta_value = eta.get(element.as_usize(), node);
    layer_thickness_of(bathymetry.water_depth(element, node, eta_value), d_sigma)
}

#[inline]
fn index(k: usize, node: usize, level: usize, n_nodes: usize, n_levels: usize) -> usize {
    (k * n_nodes + node) * n_levels + level
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::Mesh2D;
    use crate::operators::{DGOperators2D, GeometricFactors2D};

    fn setup(
        nx: usize,
        ny: usize,
        order: usize,
        n_levels: usize,
    ) -> (
        Mesh2D,
        DGOperators2D,
        GeometricFactors2D,
        Bathymetry2D,
        SigmaGrid,
        Solution3D,
    ) {
        let mesh = Mesh2D::uniform_rectangle(0.0, 1.0, 0.0, 1.0, nx, ny);
        let ops = DGOperators2D::new(order);
        let geom = GeometricFactors2D::compute(&mesh, &ops);
        let bathymetry = Bathymetry2D::constant(mesh.n_elements, ops.n_nodes, -10.0);
        let sigma = SigmaGrid::uniform(n_levels);
        let mut state = Solution3D::new(mesh.n_elements, ops.n_nodes, n_levels);
        state.eta.fill(0.0);
        state.temp.fill(5.0);
        state.salt.fill(30.0);
        (mesh, ops, geom, bathymetry, sigma, state)
    }

    fn total_inventory(
        field: &[f64],
        state: &Solution3D,
        geom: &GeometricFactors2D,
        bathymetry: &Bathymetry2D,
        sigma: &SigmaGrid,
    ) -> f64 {
        let mut total = 0.0;
        for k in 0..state.n_elements {
            let element = ElementIndex::new(k);
            for i in 0..state.n_nodes {
                for (level, &ds) in sigma.d_sigma().iter().enumerate() {
                    let weight = geom.node_mass(k, i)
                        * layer_thickness(&state.eta, bathymetry, element, i, ds);
                    total += weight * field[index(k, i, level, state.n_nodes, state.n_levels)];
                }
            }
        }
        total
    }

    #[test]
    fn bounds_limiter_enforces_bounds_and_preserves_inventory_when_average_is_bounded() {
        let (mesh, ops, geom, bathymetry, sigma, mut state) = setup(1, 1, 2, 2);
        let k = 0;
        let low = index(k, 0, 0, state.n_nodes, state.n_levels);
        let high = index(k, ops.n_nodes - 1, 0, state.n_nodes, state.n_levels);
        state.temp[low] = -5.0;
        state.temp[high] = 15.0;

        let before = total_inventory(&state.temp, &state, &geom, &bathymetry, &sigma);
        let config = TracerLimiter3DConfig::bounds(TracerBounds::new(0.0, 10.0, 0.0, 40.0));

        let stats = apply_tracer_limiters_3d(
            &mut state,
            &mesh,
            &ops,
            &geom,
            &bathymetry,
            &sigma,
            &config,
            0.0,
            Blocks::All(mesh.n_elements),
        );

        let after = total_inventory(&state.temp, &state, &geom, &bathymetry, &sigma);
        assert!(stats.limited_temperature_cells > 0);
        assert!(
            (before - after).abs() < 1e-10,
            "inventory changed: before={before}, after={after}"
        );
        for &value in &state.temp {
            assert!(
                (-1e-12..=10.0 + 1e-12).contains(&value),
                "temperature out of bounds: {value}"
            );
        }
    }

    #[test]
    fn preserve_conservation_policy_keeps_out_of_bounds_average_inventory() {
        let (mesh, ops, geom, bathymetry, sigma, mut state) = setup(1, 1, 1, 1);
        state.temp.fill(-3.0);
        let before = total_inventory(&state.temp, &state, &geom, &bathymetry, &sigma);
        let config = TracerLimiter3DConfig::bounds(TracerBounds::new(0.0, 10.0, 0.0, 40.0));

        let stats = apply_tracer_limiters_3d(
            &mut state,
            &mesh,
            &ops,
            &geom,
            &bathymetry,
            &sigma,
            &config,
            0.0,
            Blocks::All(mesh.n_elements),
        );

        let after = total_inventory(&state.temp, &state, &geom, &bathymetry, &sigma);
        assert_eq!(stats.temperature_average_violations, 1);
        assert!((before - after).abs() < 1e-12);
        assert!(state.temp.iter().all(|&value| (value + 3.0).abs() < 1e-12));
    }

    #[test]
    fn enforce_bounds_policy_reports_inventory_correction_for_bad_average() {
        let (mesh, ops, geom, bathymetry, sigma, mut state) = setup(1, 1, 1, 1);
        state.temp.fill(-3.0);
        let config = TracerLimiter3DConfig::bounds(TracerBounds::new(0.0, 10.0, 0.0, 40.0))
            .with_average_policy(TracerAveragePolicy3D::EnforceBounds);

        let stats = apply_tracer_limiters_3d(
            &mut state,
            &mesh,
            &ops,
            &geom,
            &bathymetry,
            &sigma,
            &config,
            0.0,
            Blocks::All(mesh.n_elements),
        );

        assert_eq!(stats.temperature_average_violations, 1);
        assert!(stats.temperature_inventory_correction > 0.0);
        assert!(state.temp.iter().all(|&value| value.abs() < 1e-12));
    }

    /// At P2 the vertices can sit at the element's mean while an edge or
    /// the centre overshoots; those nodes are bounded by the element's
    /// vertex patches too. Before, only the vertices were checked, and a
    /// P2 lock exchange overshot by 0.46 °C.
    #[test]
    fn horizontal_kuzmin_bounds_every_node_at_p2() {
        let (mesh, ops, geom, bathymetry, sigma, mut state) = setup(2, 1, 2, 1);
        let n_nodes = state.n_nodes;
        // Element 0: vertices 2 (its mean), edges −2, centre 6; element 1: 3
        for i in 0..ops.n_nodes {
            let (a, b) = (i % 3, i / 3);
            let value = match (a == 1) as u8 + (b == 1) as u8 {
                0 => 2.0,
                1 => -2.0,
                _ => 6.0,
            };
            state.temp[index(0, i, 0, n_nodes, 1)] = value;
            state.temp[index(1, i, 0, n_nodes, 1)] = 3.0;
        }
        let before = total_inventory(&state.temp, &state, &geom, &bathymetry, &sigma);
        let config = TracerLimiter3DConfig::horizontal_kuzmin(
            TracerBounds::new(-100.0, 100.0, 0.0, 40.0),
            1.0,
        );
        let stats = apply_tracer_limiters_3d(
            &mut state,
            &mesh,
            &ops,
            &geom,
            &bathymetry,
            &sigma,
            &config,
            0.0,
            Blocks::All(mesh.n_elements),
        );
        let after = total_inventory(&state.temp, &state, &geom, &bathymetry, &sigma);
        assert!(stats.limited_temperature_cells > 0);
        for &value in &state.temp[..n_nodes] {
            assert!(
                (2.0 - 1e-12..=3.0 + 1e-12).contains(&value),
                "a node left the patch bounds [2, 3]: {value}"
            );
        }
        assert!(
            (before - after).abs() < 1e-10,
            "inventory changed: before={before}, after={after}"
        );
    }

    /// TODO P4.6 (regression): on a sloping bed a σ-layer crosses the
    /// stratification, so a `T(z)` varies along it, extremal at the top of a
    /// bump. Bounded by the neighbours' means on the same layer, the limiter
    /// clipped it as a front (a stratified seamount at rest reached 0.15 m/s
    /// in 15 min); bounded at constant height, it leaves it.
    #[test]
    fn horizontal_kuzmin_leaves_a_linear_stratification_over_a_bump() {
        use crate::vertical::SongHaidvogelStretching;
        let (mesh, ops, geom, _, _, mut state) = setup(5, 4, 2, 8);
        let bathymetry = Bathymetry2D::from_function(&mesh, &ops, &geom, |x, y| {
            -100.0 + 70.0 * (-((x - 0.5).powi(2) + (y - 0.45).powi(2)) / 0.08).exp()
        });
        let sigma = SigmaGrid::new(8, SongHaidvogelStretching::new(5.0, 0.4, 20.0));
        let n_levels = sigma.n_levels();
        for k in 0..mesh.n_elements {
            for i in 0..ops.n_nodes {
                let bed = bathymetry.get(ElementIndex::new(k), i);
                let eta = 0.3 + 2e-3 * bed;
                state.eta.set(k, i, eta);
                for (level, &s) in sigma.sigma_rho().iter().enumerate() {
                    let z = eta + (eta - bed) * s;
                    state.temp[index(k, i, level, ops.n_nodes, n_levels)] = 10.0 + 0.05 * z;
                }
            }
        }
        let before = state.temp.clone();
        let config = TracerLimiter3DConfig::horizontal_kuzmin(
            TracerBounds::new(-100.0, 100.0, 0.0, 40.0),
            1.0,
        );
        let stats = apply_tracer_limiters_3d(
            &mut state,
            &mesh,
            &ops,
            &geom,
            &bathymetry,
            &sigma,
            &config,
            0.0,
            Blocks::All(mesh.n_elements),
        );
        let change = before
            .iter()
            .zip(&state.temp)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(
            stats.limited_temperature_cells == 0 && change == 0.0,
            "limited {} layers, by up to {change:.3e} °C",
            stats.limited_temperature_cells
        );
    }

    #[test]
    fn horizontal_kuzmin_reduces_vertex_overshoot_and_preserves_inventory() {
        let (mesh, ops, geom, bathymetry, sigma, mut state) = setup(2, 1, 2, 1);

        for i in 0..ops.n_nodes {
            state.temp[index(0, i, 0, state.n_nodes, state.n_levels)] = 1.0;
            state.temp[index(1, i, 0, state.n_nodes, state.n_levels)] = 3.0;
        }

        let high = index(0, ops.n_1d - 1, 0, state.n_nodes, state.n_levels);
        let low = index(0, 0, 0, state.n_nodes, state.n_levels);
        state.temp[high] = 6.0;
        state.temp[low] = -4.0;

        let before = total_inventory(&state.temp, &state, &geom, &bathymetry, &sigma);
        let config = TracerLimiter3DConfig::horizontal_kuzmin(
            TracerBounds::new(-100.0, 100.0, 0.0, 40.0),
            1.0,
        );

        let stats = apply_tracer_limiters_3d(
            &mut state,
            &mesh,
            &ops,
            &geom,
            &bathymetry,
            &sigma,
            &config,
            0.0,
            Blocks::All(mesh.n_elements),
        );

        let after = total_inventory(&state.temp, &state, &geom, &bathymetry, &sigma);
        assert!(stats.limited_temperature_cells > 0);
        assert!(
            state.temp[high] < 6.0,
            "Kuzmin limiter should reduce the vertex overshoot"
        );
        assert!(
            (before - after).abs() < 1e-10,
            "inventory changed: before={before}, after={after}"
        );
    }

    /// The lookup on evenly spaced heights finds the binary search's sample
    /// for every height: between, at and beyond the samples, and NaN.
    #[test]
    fn the_even_lookup_is_the_search() {
        let profile = TracerReferenceProfile::from_fn(-381.7, 1.0, 4001, |z| (z, -z));
        let samples = profile.component(TracerComponent::Temperature);
        assert!(samples.inverse_spacing.is_some());
        let heights = &profile.heights;
        let mut probes: Vec<f64> = heights.clone();
        probes.extend(heights.windows(2).map(|p| 0.5 * (p[0] + p[1])));
        probes.extend(heights.iter().map(|&h| h.next_up()));
        probes.extend(heights.iter().map(|&h| h.next_down()));
        probes.extend([
            -1e9,
            -381.71,
            1.01,
            1e9,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ]);
        for z in probes {
            assert_eq!(
                first_at_or_above(heights, samples.inverse_spacing, z),
                heights.partition_point(|&h| h < z),
                "z = {z}"
            );
        }
        let uneven = TracerReferenceProfile::new(vec![0.0, 1.0, 3.0], vec![0.0; 3], vec![0.0; 3]);
        assert!(uneven.inverse_spacing.is_none());
    }

    /// The cubic reference reproduces a cubic profile, and is constant
    /// beyond its samples.
    #[test]
    fn a_smooth_reference_is_exact_for_a_cubic() {
        let profile = |z: f64| (0.01 * z * z * z - 0.3 * z + 8.0, 33.0 + 0.02 * z * z);
        let reference = TracerReferenceProfile::from_smooth_fn(-20.0, 0.0, 7, profile);
        for j in 0..=200 {
            let z = -20.0 + 0.1 * j as f64;
            let (t, s) = profile(z);
            assert!(
                (reference.temperature(z) - t).abs() < 1e-9,
                "T at {z}: {} vs {t}",
                reference.temperature(z)
            );
            assert!((reference.salinity(z) - s).abs() < 1e-9, "S at {z}");
        }
        assert_eq!(reference.temperature(-25.0), profile(-20.0).0);
        assert_eq!(reference.salinity(3.0), profile(0.0).1);
    }

    /// Against a halocline (S 25 over 33, 3 m thick) the cubic reference's
    /// error falls as spacing⁴, the linear one's as spacing²; at a 4 cm
    /// spacing the cubic's is ≈ 10⁻⁸ of the step (the linear one's ≈ 10⁻⁴).
    #[test]
    fn a_smooth_reference_converges_at_fourth_order() {
        let halocline = |z: f64| (10.0, 33.0 - 4.0 * (1.0 + ((z + 5.0) / 1.5).tanh()));
        let error = |reference: &TracerReferenceProfile| {
            (0..=20_000)
                .map(|j| {
                    let z = -20.0 + 1e-3 * j as f64;
                    (reference.salinity(z) - halocline(z).1).abs()
                })
                .fold(0.0, f64::max)
        };
        type Build = fn(f64, f64, usize, &dyn Fn(f64) -> (f64, f64)) -> TracerReferenceProfile;
        let errors = |build: Build| [161, 321].map(|n| error(&build(-20.0, 0.0, n, &halocline)));
        let cubic = errors(|a, b, n, f| TracerReferenceProfile::from_smooth_fn(a, b, n, f));
        let linear = errors(|a, b, n, f| TracerReferenceProfile::from_fn(a, b, n, f));
        let order = |[coarse, fine]: [f64; 2]| (coarse / fine).log2();
        assert!(order(cubic) > 3.8, "cubic: {cubic:?}");
        assert!((order(linear) - 2.0).abs() < 0.1, "linear: {linear:?}");
        // 321 samples over 20 m: 6.25 cm apart
        assert!(cubic[1] < 1e-6 && linear[1] > 1e-4, "{cubic:?} {linear:?}");
    }

    /// [`bounds_of_pair`]: the two cells' departures and their own values
    /// both bound; where the two do not meet, the values do.
    #[test]
    fn the_bounds_of_a_pair_are_where_departures_and_values_meet() {
        let check = |bounds: (f64, f64), expected: (f64, f64)| {
            assert!(
                (bounds.0 - expected.0).abs() < 1e-14 && (bounds.1 - expected.1).abs() < 1e-14,
                "{bounds:?}, expected {expected:?}"
            );
        };
        // The reference at rest between two cells, the node between them:
        // no room at all
        check(bounds_of_pair((0.0, 0.0), (-1.0, 2.0)), (0.0, 0.0));
        // Departures within the values: the departures bound (the default's)
        check(bounds_of_pair((0.2, -0.1), (-1.0, 1.0)), (-0.1, 0.2));
        // Values within the departures: the values bound
        check(bounds_of_pair((0.0, 0.6), (0.125, -0.375)), (0.125, 0.225));
        // The two overlap in part
        check(bounds_of_pair((0.0, 0.5), (0.25, 0.25)), (0.25, 0.5));
        // They do not meet (the node's reference beyond both cells'): the
        // values
        check(bounds_of_pair((0.5, 0.75), (-1.0, -0.5)), (-0.5, 0.25));
        // Uniform water under any stratification, the node's reference
        // between the cells': its one value, whatever the cells' departures
        let (u, at_node, cells) = (13.0_f64, 11.5, (10.0, 12.5));
        let (lo, hi) = bounds_of_pair(
            (u - cells.0, u - cells.1),
            (cells.0 - at_node, cells.1 - at_node),
        );
        assert!((lo - (u - at_node)).abs() < 1e-14 && (hi - (u - at_node)).abs() < 1e-14);
    }

    /// [`kuzmin_layer_alpha_at_heights`] keeps the layer's inventory at
    /// `α = 0` in its three steps, and a node at its column's value with no
    /// room in its own element's bounds is left where it is.
    #[test]
    fn the_inventory_at_heights_is_kept_without_a_shift() {
        // Node 0 holds the excess (1.0 over its column), a quarter of it
        // within its bounds; node 1 is at its column's value, with no room;
        // node 2 has half a unit of room at its own height
        let value = [1.0, 5.0, -2.0];
        let weight = [1.0, 2.0, 1.0];
        let mut base = [0.0, 5.0, -2.0];
        let bounds = [(-0.5, 0.25), (5.0, 5.0), (-2.5, -1.5)];
        let own_range = [(0.0, 0.25), (5.0, 5.0), (-2.0, -1.5)];
        let departure: f64 = (0..3).map(|i| weight[i] * (value[i] - base[i])).sum();
        let alpha = kuzmin_layer_alpha_at_heights(
            departure,
            &mut base,
            &value,
            &weight,
            &bounds,
            &own_range,
            |_| false,
        );
        // Step 1: node 0 keeps 0.25. Step 2: node 2 takes its 0.5 (node 0's
        // own range is full, node 1 has none). Step 3: node 0 keeps the
        // 0.25 that is left, beyond its bounds
        let close = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-14);
        assert!(close(&base, &[0.5, 5.0, -1.5]), "{base:?}");
        assert_eq!(base[1], 5.0, "the node at its column's value moved");
        let (kept, held): (f64, f64) = (0..3)
            .map(|i| (weight[i] * base[i], weight[i] * value[i]))
            .fold((0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
        assert!((kept - held).abs() < 1e-14, "inventory {kept} of {held}");
        // Node 0 is beyond its bounds at α = 0 already: nothing more of its
        // departure fits
        assert_eq!(alpha, 0.0);

        // An excess that fits within the bounds of the nodes that hold it
        // leaves every other node alone, and is negative as well as positive
        for sign in [1.0, -1.0] {
            let value = [sign * 0.2, 0.0, sign * 0.1];
            let mut base = [0.0; 3];
            let bounds = [(-0.3, 0.3); 3];
            let alpha = kuzmin_layer_alpha_at_heights(
                sign * 0.3,
                &mut base,
                &value,
                &[1.0; 3],
                &bounds,
                &[(-1.0, 1.0); 3],
                |_| false,
            );
            assert!(close(&base, &value), "{base:?}");
            assert_eq!(base[1], 0.0, "the node at its column's value moved");
            assert_eq!(alpha, 1.0);
        }
    }

    /// One steep element between a deep and a shallow one (80 m to 2 m of
    /// water over 200 m), 12 levels, under a pycnocline at 15 m: its
    /// levels cross the pycnocline. The reference, and the mesh with it.
    #[allow(clippy::type_complexity)]
    fn straddle() -> (
        Mesh2D,
        DGOperators2D,
        GeometricFactors2D,
        Bathymetry2D,
        SigmaGrid,
        Arc<TracerReferenceProfile>,
    ) {
        let mesh = Mesh2D::uniform_rectangle(0.0, 600.0, 0.0, 200.0, 3, 1);
        let ops = DGOperators2D::new(2);
        let geom = GeometricFactors2D::compute(&mesh, &ops);
        let bathymetry = Bathymetry2D::from_function(&mesh, &ops, &geom, |x, _| {
            -80.0 + 78.0 * ((x - 200.0) / 200.0).clamp(0.0, 1.0)
        });
        let sigma = SigmaGrid::uniform(12);
        let reference = Arc::new(TracerReferenceProfile::from_fn(-81.0, 1.0, 1641, |z| {
            let step = 1.0 + ((z + 15.0) / 4.0).tanh();
            (10.0 + 2.0 * step, 35.0 - 0.75 * step)
        }));
        (mesh, ops, geom, bathymetry, sigma, reference)
    }

    /// The straddle's state at rest with `fraction` of the reference's
    /// stratification (0: its surface water everywhere).
    fn straddle_state(
        (mesh, ops, bathymetry, sigma): (&Mesh2D, &DGOperators2D, &Bathymetry2D, &SigmaGrid),
        reference: &TracerReferenceProfile,
        fraction: f64,
    ) -> Solution3D {
        let n_levels = sigma.n_levels();
        let mut state = Solution3D::new(mesh.n_elements, ops.n_nodes, n_levels);
        state.eta.fill(0.0);
        let surface = reference.at(0.0);
        for k in 0..mesh.n_elements {
            for i in 0..ops.n_nodes {
                let bed = bathymetry.get(ElementIndex::new(k), i);
                for (level, &s) in sigma.sigma_rho().iter().enumerate() {
                    let (t, salt) = reference.at(-bed * s);
                    let at = index(k, i, level, ops.n_nodes, n_levels);
                    state.temp[at] = surface.0 + fraction * (t - surface.0);
                    state.salt[at] = surface.1 + fraction * (salt - surface.1);
                }
            }
        }
        state
    }

    /// The largest change of T and of S in one pass of `config`'s limiter
    /// over `state`, and the layers it limited.
    #[allow(clippy::type_complexity)]
    fn one_pass(
        (mesh, ops, geom, bathymetry, sigma): (
            &Mesh2D,
            &DGOperators2D,
            &GeometricFactors2D,
            &Bathymetry2D,
            &SigmaGrid,
        ),
        config: &TracerLimiter3DConfig,
        state: &mut Solution3D,
    ) -> (f64, f64, usize) {
        let before = (state.temp.clone(), state.salt.clone());
        let stats = apply_tracer_limiters_3d(
            state,
            mesh,
            ops,
            geom,
            bathymetry,
            sigma,
            config,
            0.1,
            Blocks::All(mesh.n_elements),
        );
        let change = |a: &[f64], b: &[f64]| {
            a.iter()
                .zip(b)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max)
        };
        (
            change(&before.0, &state.temp),
            change(&before.1, &state.salt),
            stats.limited_temperature_cells + stats.limited_salinity_cells,
        )
    }

    /// The limiter leaves water at rest over a straddle, at any fraction of
    /// the reference's stratification: every node is within what its
    /// element's columns hold at its height.
    #[test]
    fn the_limiter_leaves_water_at_rest_over_a_straddle() {
        let (mesh, ops, geom, bathymetry, sigma, reference) = straddle();
        let config = TracerLimiter3DConfig::horizontal_kuzmin(
            TracerBounds::new(-100.0, 100.0, 0.0, 40.0),
            1.0,
        )
        .with_reference_profile(reference.clone());
        for fraction in [0.0, 0.25, 0.5, 1.0] {
            let mut state =
                straddle_state((&mesh, &ops, &bathymetry, &sigma), &reference, fraction);
            let (dt, ds, limited) = one_pass(
                (&mesh, &ops, &geom, &bathymetry, &sigma),
                &config,
                &mut state,
            );
            assert!(
                dt < 1e-12 && ds < 1e-12,
                "fraction {fraction} of the stratification, at rest: the limiter moved T by \
                 {dt:.3e} °C and S by {ds:.3e} ({limited} layers)"
            );
        }
    }

    /// Regression (P4.3, 2026-12-25): the limiter keeps the range of water of
    /// another stratification than the reference's while the scheme makes
    /// small overshoots in it (here 0.05 °C before each of 40 passes over a
    /// straddle). About the layers' means, the default until then and the
    /// control, it takes that water out of its range by itself: a nested
    /// Frøya run's bed corner went from 9.1 to 6.8 °C in an hour, in water
    /// of 9.
    #[test]
    fn the_limiter_keeps_the_range_of_water_unlike_its_reference() {
        let (mesh, ops, geom, bathymetry, sigma, reference) = straddle();
        let config = TracerLimiter3DConfig::horizontal_kuzmin(
            TracerBounds::new(-100.0, 100.0, 0.0, 40.0),
            1.0,
        )
        .with_reference_profile(reference.clone());
        let range = |t: &[f64]| {
            t.iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &t| {
                    (a.min(t), b.max(t))
                })
        };
        for fraction in [0.0, 0.25, 0.5] {
            let [at_heights, on_layers] = [true, false].map(|on| {
                let config = config.clone().with_columns_at_heights(on);
                let mut state =
                    straddle_state((&mesh, &ops, &bathymetry, &sigma), &reference, fraction);
                let (coldest, warmest) = range(&state.temp);
                for pass in 0..40 {
                    for (at, t) in state.temp.iter_mut().enumerate() {
                        *t += 0.05 * (0.37 * at as f64 + 1.9 * f64::from(pass)).sin();
                    }
                    one_pass(
                        (&mesh, &ops, &geom, &bathymetry, &sigma),
                        &config,
                        &mut state,
                    );
                }
                let (lo, hi) = range(&state.temp);
                (coldest - lo).max(hi - warmest)
            });
            // Measured 0.044, 0.010 and 0.011 °C against 1.15, 1.04 and 0.87
            println!(
                "fraction {fraction}: {at_heights:.3} °C beyond the water's range, \
                 {on_layers:.3} about the layers' means"
            );
            assert!(
                at_heights < 0.06,
                "fraction {fraction}: the limiter took the water {at_heights:.3} °C out of its range"
            );
            assert!(
                on_layers > 0.5,
                "the control, fraction {fraction}: {on_layers:.3} °C about the layers' means"
            );
        }
    }

    /// Regression (2026-12-07): over a flat bed the limiter with the columns
    /// at equal heights is the limiter without, bit for bit, whatever the
    /// free surface does: no level rises across an element by a layer
    /// ([`STEEP_LEVEL`]). With every level at equal heights a lock exchange
    /// over a flat bed left its range by 1.4e-5 °C and an estuary by 2e-5
    /// in S, where the layers' means keep both to 1e-12 (what the bounds
    /// cannot hold stays where the scheme put it, and the next steps build
    /// on it). A front across the middle element under a tilted surface,
    /// with overshoots on both sides. The control: on the straddle the two
    /// limiters differ.
    /// The reference does not vary here: about one that does, the bounds are
    /// within the layers' own values too
    /// ([`water_unlike_the_reference_keeps_its_range_over_a_flat_bed`]).
    #[test]
    fn the_limiter_at_heights_is_the_layers_limiter_over_a_flat_bed() {
        let (mesh, ops, geom, steep_bed, sigma, reference) = straddle();
        let flat_bed = Bathymetry2D::constant(mesh.n_elements, ops.n_nodes, -20.0);
        let default = TracerLimiter3DConfig::horizontal_kuzmin(
            TracerBounds::new(-100.0, 100.0, 0.0, 40.0),
            1.0,
        )
        .with_reference_profile(Arc::new(TracerReferenceProfile::new(
            vec![-81.0, 1.0],
            vec![0.0; 2],
            vec![0.0; 2],
        )));
        let n_levels = sigma.n_levels();
        let front = |bathymetry: &Bathymetry2D, at_heights: bool| {
            let mut state = straddle_state((&mesh, &ops, bathymetry, &sigma), &reference, 1.0);
            for idx in 0..mesh.n_elements * ops.n_nodes {
                // (0.2 m of tilt and ripple: a tenth of the flat bed's layers)
                state.eta.data[idx] = 0.1 * (0.7 * idx as f64).sin() + 0.1 * idx as f64 / 27.0;
                for level in 0..n_levels {
                    let at = idx * n_levels + level;
                    let wave = (0.37 * at as f64).sin();
                    // 4 °C colder left of the middle element's middle, with
                    // overshoots of up to 0.3 °C at every node
                    let cold = if idx < mesh.n_elements * ops.n_nodes / 2 {
                        4.0
                    } else {
                        0.0
                    };
                    state.temp[at] += 0.3 * wave - cold;
                    state.salt[at] += 0.1 * wave;
                }
            }
            let config = default.clone().with_columns_at_heights(at_heights);
            let (dt, _, limited) = one_pass(
                (&mesh, &ops, &geom, bathymetry, &sigma),
                &config,
                &mut state,
            );
            (state, dt, limited)
        };
        // The values whose bits differ, and the largest difference
        let apart = |a: &[f64], b: &[f64]| {
            a.iter().zip(b).fold((0, 0.0_f64), |(n, most), (a, b)| {
                (
                    n + usize::from(a.to_bits() != b.to_bits()),
                    most.max((a - b).abs()),
                )
            })
        };
        let (layers, change, limited) = front(&flat_bed, false);
        assert!(
            limited > 10 && change > 0.05,
            "test regime: the limiter did little ({limited} layers, {change:.3e} °C)"
        );
        let (at_heights, ..) = front(&flat_bed, true);
        for (name, a, b) in [
            ("T", &layers.temp, &at_heights.temp),
            ("S", &layers.salt, &at_heights.salt),
        ] {
            let (n, most) = apart(a, b);
            assert_eq!(
                n, 0,
                "over a flat bed {n} values of {name} differ, by up to {most:.3e}"
            );
        }

        let (layers, ..) = front(&steep_bed, false);
        let (at_heights, ..) = front(&steep_bed, true);
        let (n, most) = apart(&layers.temp, &at_heights.temp);
        assert!(
            n > 0 && most > 1e-3,
            "the control: over the straddle the two limiters agree ({n} values, {most:.3e} °C)"
        );
    }

    /// Regression (2026-12-22): on a level that keeps the layers' means,
    /// water unlike the reference stays within what the water around it
    /// holds. The bounds of its departures alone let it past by the
    /// reference's change over a layer: the stratified channel's tide built
    /// water 0.15 °C colder than its coldest on such levels. Here mixed
    /// water under a stratified reference over a flat bed, one node of each
    /// layer of the middle element 0.3 °C colder: with the columns at equal
    /// heights each node ends within the means of its own level and the next
    /// ones, over the row of elements. The control: without them the limiter
    /// leaves cold nodes (their reference is colder a layer down). Both keep
    /// the heat.
    #[test]
    fn water_unlike_the_reference_keeps_its_range_over_a_flat_bed() {
        let (mesh, ops, geom, _, sigma, reference) = straddle();
        let bed = Bathymetry2D::constant(mesh.n_elements, ops.n_nodes, -20.0);
        let default = TracerLimiter3DConfig::horizontal_kuzmin(
            TracerBounds::new(-100.0, 100.0, 0.0, 40.0),
            1.0,
        )
        .with_reference_profile(reference.clone());
        let (nn, nl) = (ops.n_nodes, sigma.n_levels());
        let mixed = {
            let mut state = straddle_state((&mesh, &ops, &bed, &sigma), &reference, 0.0);
            state.temp.fill(10.0);
            for l in 0..nl {
                state.temp[index(1, l % nn, l, nn, nl)] -= 0.3;
            }
            state
        };
        // (over a flat bed under a level surface a layer's thickness and
        // the elements' equal areas drop out of the means)
        let mean = |temp: &[f64], k: usize, l: usize| {
            let (sum, weight) = (0..nn).fold((0.0, 0.0), |(sum, weight), i| {
                let m = geom.node_mass(k, i);
                (sum + m * temp[index(k, i, l, nn, nl)], weight + m)
            });
            sum / weight
        };
        // How far the furthest node lies outside the means of its own level
        // and the next ones, over every element (three in a row: the middle
        // one touches both others)
        let furthest_out = |temp: &[f64]| {
            let mut furthest = 0.0_f64;
            for l in 0..nl {
                let around = l.saturating_sub(1)..(l + 2).min(nl);
                let (low, high) = (0..mesh.n_elements)
                    .flat_map(|k| around.clone().map(move |l| (k, l)))
                    .map(|(k, l)| mean(&mixed.temp, k, l))
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), t| {
                        (a.min(t), b.max(t))
                    });
                for (k, i) in (0..mesh.n_elements).flat_map(|k| (0..nn).map(move |i| (k, i))) {
                    let t = temp[index(k, i, l, nn, nl)];
                    furthest = furthest.max(t - high).max(low - t);
                }
            }
            furthest
        };
        let before = furthest_out(&mixed.temp);
        assert!(before > 0.15, "test regime: {before:.3} °C out before");
        for (at_heights, bound) in [(false, None), (true, Some(1e-12))] {
            let config = default.clone().with_columns_at_heights(at_heights);
            let mut state = mixed.clone();
            one_pass((&mesh, &ops, &geom, &bed, &sigma), &config, &mut state);
            let out = furthest_out(&state.temp);
            match bound {
                Some(bound) => assert!(
                    out < bound,
                    "a node {out:.3e} °C outside the layers around it"
                ),
                None => assert!(
                    out > 0.15,
                    "the control: the departures' bounds alone hold the water ({out:.3e} °C)"
                ),
            }
            for (k, l) in (0..mesh.n_elements).flat_map(|k| (0..nl).map(move |l| (k, l))) {
                let change = mean(&state.temp, k, l) - mean(&mixed.temp, k, l);
                assert!(
                    change.abs() < 1e-13,
                    "columns at heights {at_heights}, element {k}, layer {l}: the mean \
                     changed by {change:.3e} °C"
                );
            }
        }
    }

    /// [`HeightBracket::column_within`] over random columns: its bounds are
    /// within the departures' own ([`HeightBracket::column_value`]), hold
    /// the column's value and a node of any mixture of the reference and
    /// mixed water at the reference between the layers', and keep a node's
    /// value between the two layers' unless its reference lies outside
    /// theirs, then by no more than that. A reference that does not vary
    /// changes nothing.
    #[test]
    fn the_bounds_within_the_layers_values_are_the_departures_and_the_values() {
        let noise = |n: usize| ((12.9898 * n as f64).sin() * 43758.5453).fract();
        let heights = [-30.0, -18.0, -9.0, -2.0];
        let mut tighter = 0;
        for draw in 0..2000 {
            let at = |p: usize| noise(16 * draw + p);
            let means: [f64; 4] = std::array::from_fn(|l| 2.0 * at(l));
            let references: [f64; 4] = std::array::from_fn(|l| 10.0 + l as f64 + 1.5 * at(4 + l));
            let z = -16.0 + 18.0 * at(8);
            let bracket = HeightBracket::find(&heights, z, draw % 4);
            let ends = [means[0], means[0], means[3], means[3]];
            let (lo, hi) = (bracket.lo, bracket.lo + 1);
            // The node's reference between the layers' or a little outside
            let fraction = 0.5 + 0.8 * at(9);
            let (r_a, r_b) = (references[lo], references[hi]);
            let at_node = r_a + fraction * (r_b - r_a);
            let outside = (r_a.min(r_b) - at_node)
                .max(at_node - r_a.max(r_b))
                .max(0.0);

            let (value, a, b) = bracket.column_value(&means, ends);
            let old = (value.min(a).min(b), value.max(a).max(b));
            let (own, lower, upper) = bracket.column_within(&means, &references, ends, at_node);
            assert!(
                lower <= own && own <= upper,
                "draw {draw}: {lower} {own} {upper}"
            );
            assert!(
                old.0 - 1e-14 <= lower && upper <= old.1 + 1e-14,
                "draw {draw}: {lower} to {upper}, the departures' {old:?}"
            );
            if bracket.beyond == 0 {
                let values = [a + r_a, b + r_b];
                let (least, largest) = (values[0].min(values[1]), values[0].max(values[1]));
                assert!(
                    least - outside - 1e-13 <= lower + at_node
                        && upper + at_node <= largest + outside + 1e-13,
                    "draw {draw}: {} to {} °C between layers of {values:?}, {outside} outside",
                    lower + at_node,
                    upper + at_node
                );
            }
            tighter += usize::from(upper - lower < 0.9 * (old.1 - old.0));

            // `share` of the reference's stratification, 3 °C off
            let share = 0.5 + 0.5 * at(10);
            let mixture = |r: f64| share * r + 3.0 - r;
            let mixed: [f64; 4] = std::array::from_fn(|l| mixture(references[l]));
            let ends = [mixed[0], mixed[0], mixed[3], mixed[3]];
            let (_, lower, upper) = bracket.column_within(&mixed, &references, ends, at_node);
            if outside == 0.0 {
                let node = mixture(at_node);
                assert!(
                    lower - 1e-13 <= node && node <= upper + 1e-13,
                    "draw {draw}: a mixture at {node} outside {lower} to {upper}"
                );
            }

            let ends = [means[0], means[0], means[3], means[3]];
            assert_eq!(
                bracket.column_within(&means, &[10.0; 4], ends, 10.0),
                (value, a, b)
            );
        }
        assert!(tighter > 500, "test regime: {tighter} of 2000 tighter");

        // The case of the channel: water of 9.93 °C in both layers, the
        // reference 11.4 and 12.9 °C there. A node between them could be
        // 0.7 °C colder; now it is that water or nothing.
        let (cold, references) = (9.93, [11.4, 12.9]);
        let means = references.map(|r| cold - r);
        let bracket = HeightBracket::find(&[-20.0, -10.0], -15.0, 0);
        let (ends, at_node) = ([means[0], means[0], means[1], means[1]], 12.2);
        let (_, a, b) = bracket.column_value(&means, ends);
        assert!(a.min(b) + at_node < 9.3 && a.max(b) + at_node > 10.6);
        let (_, lower, upper) = bracket.column_within(&means, &references, ends, at_node);
        assert!(
            (lower + at_node - cold).abs() < 1e-14 && (upper + at_node - cold).abs() < 1e-14,
            "{} to {} °C",
            lower + at_node,
            upper + at_node
        );
    }

    /// The heights of the straddle's cells (`η = 0`), in the state's layout.
    fn straddle_heights(
        (mesh, ops, bathymetry, sigma): (&Mesh2D, &DGOperators2D, &Bathymetry2D, &SigmaGrid),
    ) -> Vec<f64> {
        (0..mesh.n_elements * ops.n_nodes)
            .flat_map(|idx| {
                let bed = bathymetry.get(ElementIndex::new(idx / ops.n_nodes), idx % ops.n_nodes);
                sigma.sigma_rho().iter().map(move |&s| -bed * s)
            })
            .collect()
    }

    /// An overshoot at one node of the steep element, over the reference's
    /// water at rest. With the columns at equal heights the heat is kept to
    /// round-off, and what the limiter takes off the node goes to the
    /// element's nodes at that node's height, never to a node at another:
    /// those are at their columns' values and have no room. About the
    /// layers' means the limiter takes the overshoot down by a shift of the
    /// layer's every node, the ones in the mixed layer included: the
    /// control, which makes water warmer than the basin's warmest.
    ///
    /// (Two of the overshoots stay whole, by the rule and not by the
    /// fixture: beside the shallow element a node 19 m down is bounded by
    /// that element's own water, 3.5 °C warmer, which the node's height
    /// lies beyond; see `notes/geometry-mesh.md`, Parked.)
    #[test]
    fn the_limiter_at_heights_gives_an_overshoot_to_no_node_at_another_height() {
        let (mesh, ops, geom, bathymetry, sigma, reference) = straddle();
        let fixture = (&mesh, &ops, &geom, &bathymetry, &sigma);
        let default = TracerLimiter3DConfig::horizontal_kuzmin(
            TracerBounds::new(-100.0, 100.0, 0.0, 40.0),
            1.0,
        )
        .with_reference_profile(reference.clone());
        let n_levels = sigma.n_levels();
        let rest = straddle_state((&mesh, &ops, &bathymetry, &sigma), &reference, 1.0);
        let heights = straddle_heights((&mesh, &ops, &bathymetry, &sigma));
        let warmest = rest.temp.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let coldest = rest.temp.iter().copied().fold(f64::INFINITY, f64::min);
        // (the worst the control does to another node, over the cases, and
        // how many of the overshoots the limiter at heights took down)
        let (mut control_beyond, mut taken) = (0.0_f64, 0);
        for (node, level, excess) in [(4, 6, 0.5), (0, 3, -0.4), (4, 9, 0.3), (1, 7, -0.4)] {
            let at = index(1, node, level, ops.n_nodes, n_levels);
            for at_heights in [true, false] {
                let mut state = rest.clone();
                state.temp[at] += excess;
                let before = total_inventory(&state.temp, &state, &geom, &bathymetry, &sigma);
                let config = default.clone().with_columns_at_heights(at_heights);
                one_pass(fixture, &config, &mut state);
                let after = total_inventory(&state.temp, &state, &geom, &bathymetry, &sigma);
                assert!(
                    (after - before).abs() < 1e-12 * before.abs(),
                    "the heat changed: {before} to {after}"
                );
                // How far another node lies outside the range of the water
                // at rest, and how far a node at another height moved
                let (mut beyond, mut moved) = (0.0_f64, 0.0_f64);
                for (i, (&t, &t0)) in state.temp.iter().zip(&rest.temp).enumerate() {
                    if i != at {
                        beyond = beyond.max(t - warmest).max(coldest - t);
                    }
                    if (heights[i] - heights[at]).abs() > 1e-9 {
                        moved = moved.max((t - t0).abs());
                    }
                }
                let left = (state.temp[at] - rest.temp[at]) / excess;
                println!(
                    "node {node} level {level}, {excess} °C, at heights {at_heights}: {left:.3} \
                     of it left, a node at another height moved {moved:.3e} °C, another node \
                     {beyond:.3e} beyond the range"
                );
                if at_heights {
                    assert!(
                        moved < 1e-12 && left > 0.0 && left < 1.0 + 1e-12,
                        "node {node} level {level}: a node at another height moved by \
                         {moved:.3e} °C, {left} of the overshoot left"
                    );
                    taken += usize::from(left < 0.5);
                } else {
                    control_beyond = control_beyond.max(beyond);
                }
            }
        }
        assert!(
            taken >= 2,
            "the limiter at heights took {taken} of 4 overshoots down"
        );
        assert!(
            control_beyond > 0.1,
            "the control: the default's shift made no value beyond the water's range \
             ({control_beyond:.3e} °C)"
        );
    }

    /// A thin column in a hollow, below the beds of its element's other
    /// columns: none of them is at its height, and it is thin itself. The
    /// limiter at heights keeps the layer's heat there as elsewhere (the
    /// regression of 2026-12-09, found by the review: the thin node's column
    /// at its height was 0/0, the layer's excess NaN, and a cell 2 °C below
    /// the others went up by 1 °C with nothing taken elsewhere, 6e-3 of the
    /// element's heat). The same element with the thin columns above the
    /// others, and the layers' limiter, are the controls.
    #[test]
    fn the_limiter_at_heights_keeps_the_heat_with_a_thin_column_below_the_other_beds() {
        let mesh = Mesh2D::uniform_rectangle(0.0, 100.0, 0.0, 100.0, 1, 1);
        let ops = DGOperators2D::new(1);
        let geom = GeometricFactors2D::compute(&mesh, &ops);
        let (n_nodes, n_levels) = (ops.n_nodes, 10);
        let sigma = SigmaGrid::uniform(n_levels);
        let fixture = (&mesh, &ops, &geom, &sigma);
        // The two left nodes hold 0.05 m (thin at 0.1 m) over a bed at
        // `left_bed`; the right ones 1 m and 0.5 m under a surface at 1 m.
        // The deeper right node's level 5 (z = 0.55 m, where the other right
        // node holds water too) is `anomaly`, the rest 10 °C
        let pass = |left_bed: f64, at_heights: bool, anomaly: f64| {
            let (mesh, ops, geom, sigma) = fixture;
            let mut bathymetry = Bathymetry2D::constant(1, n_nodes, 0.0);
            let mut state = Solution3D::new(1, n_nodes, n_levels);
            let mut deep = usize::MAX;
            for i in 0..n_nodes {
                let [x, y] = mesh.reference_to_physical(
                    ElementIndex::new(0),
                    ops.nodes_r[i],
                    ops.nodes_s[i],
                );
                let (bed, eta) = if x < 50.0 {
                    (left_bed, left_bed + 0.05)
                } else if y < 50.0 {
                    deep = i;
                    (0.0, 1.0)
                } else {
                    (0.5, 1.0)
                };
                bathymetry.data[i] = bed;
                state.eta.data[i] = eta;
            }
            state.temp.fill(10.0);
            state.salt.fill(35.0);
            let at = index(0, deep, 5, n_nodes, n_levels);
            state.temp[at] = anomaly;
            let before = total_inventory(&state.temp, &state, geom, &bathymetry, sigma);
            let config = TracerLimiter3DConfig::horizontal_kuzmin(
                TracerBounds::new(-100.0, 100.0, 0.0, 40.0),
                1.0,
            )
            .with_columns_at_heights(at_heights);
            one_pass((mesh, ops, geom, &bathymetry, sigma), &config, &mut state);
            let after = total_inventory(&state.temp, &state, geom, &bathymetry, sigma);
            assert!(
                state.temp.iter().chain(&state.salt).all(|t| t.is_finite()),
                "a value is not finite"
            );
            (after / before - 1.0, state.temp[at])
        };
        for anomaly in [8.0, 12.0] {
            for (left_bed, at_heights) in [(-1.0, true), (3.0, true), (-1.0, false)] {
                let (heat, value) = pass(left_bed, at_heights, anomaly);
                println!(
                    "{anomaly} °C in 10, thin columns' bed {left_bed} m, at heights \
                     {at_heights}: the heat changed by {heat:+.3e}, the cell is {value}"
                );
                assert!(
                    heat.abs() < 1e-13,
                    "{anomaly} °C, thin columns' bed {left_bed} m, at heights {at_heights}: \
                     the heat changed by {heat:+.3e}"
                );
            }
        }
    }
}
