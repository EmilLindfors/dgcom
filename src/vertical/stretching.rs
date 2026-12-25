//! Vertical stretching functions for sigma coordinate grids.
//!
//! Stretching functions control the vertical distribution of sigma levels,
//! allowing refinement near the surface and/or bottom boundaries.
//!
//! # Available Stretching Functions
//!
//! - [`UniformStretching`]: Equal spacing in sigma
//! - [`SongHaidvogelStretching`]: refined at the surface, coarse at the bed
//! - [`ROMSVstretching4`]: ROMS's, refined at the surface and the bed
//!
//! # Example
//!
//! ```
//! use dgcom::vertical::{SigmaGrid, UniformStretching, SongHaidvogelStretching};
//!
//! // Uniform spacing
//! let uniform = SigmaGrid::new(35, UniformStretching);
//!
//! // ROMS-style stretching with surface refinement
//! let stretched = SigmaGrid::new(35, SongHaidvogelStretching {
//!     theta_s: 7.0,   // Strong surface stretching
//!     theta_b: 0.1,   // (does not refine the bed)
//!     hc: 250.0,      // (unused)
//! });
//! ```

/// Trait for vertical stretching functions.
///
/// A stretching function defines how sigma levels are distributed
/// between -1 (bottom) and 0 (surface).
///
/// # Implementation Notes
///
/// - `sigma_rho`: Cell-center values, length = n_levels
/// - `sigma_w`: Cell-face values, length = n_levels + 1
/// - Values should be strictly increasing from -1 to 0
pub trait Stretching: Send + Sync {
    /// Compute sigma level distributions.
    ///
    /// Returns (sigma_rho, sigma_w) where:
    /// - `sigma_rho`: Cell-center sigma values, length = n_levels
    /// - `sigma_w`: Cell-face sigma values, length = n_levels + 1
    ///
    /// Convention:
    /// - sigma_w[0] = -1.0 (bottom)
    /// - sigma_w[n_levels] = 0.0 (surface)
    fn compute_sigma(&self, n_levels: usize) -> (Vec<f64>, Vec<f64>);

    /// Human-readable name for debugging and logging.
    fn name(&self) -> &'static str;

    /// Description of parameters (for diagnostics).
    fn description(&self) -> String {
        self.name().to_string()
    }
}

// =============================================================================
// Uniform Stretching
// =============================================================================

/// Uniform (equal) spacing in sigma coordinates.
///
/// The simplest stretching function: levels are equally spaced
/// from bottom (-1) to surface (0).
///
/// # When to Use
///
/// - Testing and debugging
/// - When vertical structure is relatively uniform
/// - As a baseline for comparison with other stretching
#[derive(Clone, Copy, Debug, Default)]
pub struct UniformStretching;

impl Stretching for UniformStretching {
    fn compute_sigma(&self, n_levels: usize) -> (Vec<f64>, Vec<f64>) {
        let n = n_levels;

        // Cell faces: equally spaced from -1 to 0
        let sigma_w: Vec<f64> = (0..=n).map(|k| -1.0 + k as f64 / n as f64).collect();

        // Cell centers: midpoints between faces
        let sigma_rho: Vec<f64> = (0..n)
            .map(|k| (sigma_w[k] + sigma_w[k + 1]) / 2.0)
            .collect();

        (sigma_rho, sigma_w)
    }

    fn name(&self) -> &'static str {
        "uniform"
    }
}

// =============================================================================
// Song-Haidvogel Stretching (ROMS Default)
// =============================================================================

/// Surface-stretched σ-levels with Song and Haidvogel's parameters.
///
/// Not their function, nor any of ROMS's: see `cs_function`. It refines the
/// surface and makes the layers at the bed the thick ones. The lowest layer's
/// share of the depth at `theta_s` 5 and `theta_b` 0.4 is 21 % with 20 levels
/// and 26 % with 16 (`the_lowest_layer_is_the_thickest`), against 5 and 6 %
/// for uniform levels; the current has no shear within it
/// (`notes/3d-numerics.md`, "The σ-grid at the bed").
///
/// # Parameters
///
/// - `theta_s`: Surface stretching parameter (0 to 10)
///   - 0 = no surface stretching
///   - 7 = strong surface refinement (typical for mixed layer)
///
/// - `theta_b`: Weight and shape of the second term, `tanh(θ_b (s + 1))`. It
///   is steepest at the bed, so it does not refine it: alone it makes the
///   lowest layer thicker than a uniform one, more so the larger it is.
///
/// - `hc`: Critical depth (meters) of ROMS's transform. Unused: `SigmaGrid`
///   gives a layer the same share of every depth.
///
/// # References
///
/// - Song, Y. and D.B. Haidvogel (1994): A semi-implicit ocean circulation
///   model using a generalized topography-following coordinate system.
///   J. Comp. Phys., 115, 228-244.
///
/// # Example
///
/// ```
/// use dgcom::vertical::{SigmaGrid, SongHaidvogelStretching};
///
/// // Norwegian coastal configuration
/// let stretching = SongHaidvogelStretching {
///     theta_s: 7.0,   // Strong surface refinement for mixed layer
///     theta_b: 0.1,   // (does not refine the bed)
///     hc: 250.0,      // (unused)
/// };
/// let grid = SigmaGrid::new(35, stretching);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct SongHaidvogelStretching {
    /// Surface stretching parameter (0-10, typical: 5-7).
    pub theta_s: f64,
    /// The second term's parameter (0-4, typical: 0-2); no bed refinement.
    pub theta_b: f64,
    /// Critical depth in meters; unused.
    pub hc: f64,
}

impl Default for SongHaidvogelStretching {
    fn default() -> Self {
        Self {
            theta_s: 5.0,
            theta_b: 0.4,
            hc: 200.0,
        }
    }
}

impl SongHaidvogelStretching {
    /// Create stretching with custom parameters.
    pub fn new(theta_s: f64, theta_b: f64, hc: f64) -> Self {
        Self {
            theta_s,
            theta_b,
            hc,
        }
    }

    /// Compute the C(sigma) stretching function.
    ///
    /// This is a non-standard Cs function that uses a weighted blend of
    /// surface and bottom components: `Cs = (θs/(θs+θb))*Cs_s + (θb/(θs+θb))*Cs_b`.
    /// This does not match any standard ROMS Vstretching formula; ROMS's
    /// Vstretching 4 is [`ROMSVstretching4`].
    ///
    /// The formula preserves boundaries: C(-1) = -1, C(0) = 0.
    fn cs_function(&self, sigma: f64) -> f64 {
        // Surface stretching: clusters levels near surface (sigma = 0)
        // C(s) = (1 - cosh(theta_s * s)) / (cosh(theta_s) - 1)
        //
        // At s = 0:  C(0) = 0
        // At s = -1: C(-1) = -1

        let cs_surface = if self.theta_s > 0.0 {
            (1.0 - (self.theta_s * sigma).cosh()) / (self.theta_s.cosh() - 1.0)
        } else {
            sigma
        };

        // The second term, coarsest at the bottom (sigma = -1), where the
        // tanh is steepest: Cb = tanh(theta_b * (s + 1)) / tanh(theta_b) - 1
        //
        // At s = 0:  Cb = 0
        // At s = -1: Cb = -1

        let cs_bottom = if self.theta_b > 0.0 {
            (self.theta_b * (sigma + 1.0)).tanh() / self.theta_b.tanh() - 1.0
        } else {
            sigma
        };

        // Blend surface and bottom stretching
        // Weight by normalized theta values for smooth transition
        if self.theta_s > 0.0 && self.theta_b > 0.0 {
            // Both active: blend them
            // Weight surface stretching more heavily when theta_s > theta_b
            let weight_s = self.theta_s / (self.theta_s + self.theta_b);
            let weight_b = self.theta_b / (self.theta_s + self.theta_b);
            weight_s * cs_surface + weight_b * cs_bottom
        } else if self.theta_s > 0.0 {
            cs_surface
        } else if self.theta_b > 0.0 {
            cs_bottom
        } else {
            sigma
        }
    }
}

impl Stretching for SongHaidvogelStretching {
    fn compute_sigma(&self, n_levels: usize) -> (Vec<f64>, Vec<f64>) {
        let n = n_levels;

        // First compute uniform sigma levels
        let sigma_uniform: Vec<f64> = (0..=n).map(|k| -1.0 + k as f64 / n as f64).collect();

        // Apply stretching function to get sigma_w
        let sigma_w: Vec<f64> = sigma_uniform.iter().map(|&s| self.cs_function(s)).collect();

        // Cell centers: midpoints in stretched space
        let sigma_rho: Vec<f64> = (0..n)
            .map(|k| (sigma_w[k] + sigma_w[k + 1]) / 2.0)
            .collect();

        (sigma_rho, sigma_w)
    }

    fn name(&self) -> &'static str {
        "song_haidvogel"
    }

    fn description(&self) -> String {
        format!(
            "Song-Haidvogel (theta_s={:.1}, theta_b={:.1}, hc={:.0}m)",
            self.theta_s, self.theta_b, self.hc
        )
    }
}

// =============================================================================
// ROMS Vstretching 4
// =============================================================================

/// ROMS's stretching with refinement at both ends (`Vstretching = 4`, after
/// A. Shchepetkin), as `ROMS/Utility/set_scoord.F` has it.
///
/// # Formula
///
/// With `s` from −1 (bed) to 0 (surface), uniform in the levels:
///
/// ```text
/// C(s) = (1 − cosh(θs s)) / (cosh θs − 1)        θs > 0, else −s²
/// C(s) ← (exp(θb C(s)) − 1) / (1 − exp(−θb))     θb > 0
/// σ(s) = (r s + C(s)) / (r + 1)                  r = hc / h
/// ```
///
/// The last line is ROMS's `Vtransform = 2`, `(hc s + h C) / (hc + h)`, at
/// one ratio of the critical depth `hc` to the depth `h`. In ROMS it varies
/// with the depth, from even layers in water much shallower than `hc` to
/// `C`'s in deep water; a [`SigmaGrid`](super::SigmaGrid) has the same shares
/// in every depth, those of ROMS's grid where `h = hc / r`. `C` alone is
/// quadratic at the surface, its top layers in the ratio 1 : 3 : 5; the
/// linear part evens them out.
///
/// A layer's centre is midway between its faces, as in every grid here
/// (ROMS evaluates `C` at the centre's `s`).
///
/// # Parameters
///
/// - `theta_s`: surface refinement, 0 to 10
/// - `theta_b`: bed refinement, 0 to 3 (ROMS's bound: thin layers over a
///   steep bed raise its r-factor r_x1)
/// - `hc_over_h`: the linear part's `r`, at least 0
#[derive(Clone, Copy, Debug)]
pub struct ROMSVstretching4 {
    /// Surface refinement (0 to 10).
    pub theta_s: f64,
    /// Bed refinement (0 to 3).
    pub theta_b: f64,
    /// The critical depth over the depth (≥ 0).
    pub hc_over_h: f64,
}

impl Default for ROMSVstretching4 {
    /// The top layer of the 3D runs' [`SongHaidvogelStretching`] (θs 5, θb
    /// 0.4) and a quarter of its lowest: 0.5 and 5 % of the depth with 20
    /// levels, against 0.4 and 21 %.
    fn default() -> Self {
        Self {
            theta_s: 5.0,
            theta_b: 3.0,
            hc_over_h: 0.08,
        }
    }
}

impl ROMSVstretching4 {
    /// Create with custom parameters.
    pub fn new(theta_s: f64, theta_b: f64, hc_over_h: f64) -> Self {
        Self {
            theta_s,
            theta_b,
            hc_over_h,
        }
    }

    /// `σ(s)`.
    fn sigma(&self, s: f64) -> f64 {
        let surface = if self.theta_s > 0.0 {
            (1.0 - (self.theta_s * s).cosh()) / (self.theta_s.cosh() - 1.0)
        } else {
            -s * s
        };
        let c = if self.theta_b > 0.0 {
            (self.theta_b * surface).exp_m1() / -(-self.theta_b).exp_m1()
        } else {
            surface
        };
        (self.hc_over_h * s + c) / (self.hc_over_h + 1.0)
    }
}

impl Stretching for ROMSVstretching4 {
    fn compute_sigma(&self, n_levels: usize) -> (Vec<f64>, Vec<f64>) {
        let n = n_levels as f64;
        let sigma_w: Vec<f64> = (0..=n_levels)
            .map(|k| self.sigma((k as f64 - n) / n))
            .collect();
        let sigma_rho = sigma_w.windows(2).map(|w| (w[0] + w[1]) / 2.0).collect();
        (sigma_rho, sigma_w)
    }

    fn name(&self) -> &'static str {
        "roms_vstretching4"
    }

    fn description(&self) -> String {
        format!(
            "ROMS Vstretching=4 (theta_s={}, theta_b={}, hc/h={})",
            self.theta_s, self.theta_b, self.hc_over_h
        )
    }
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    const TOL: f64 = 1e-10;

    #[test]
    fn test_uniform_stretching_bounds() {
        let stretching = UniformStretching;
        let n = 35;
        let (sigma_rho, sigma_w) = stretching.compute_sigma(n);

        // Check lengths
        assert_eq!(sigma_rho.len(), n);
        assert_eq!(sigma_w.len(), n + 1);

        // Check boundary values
        assert!((sigma_w[0] - (-1.0)).abs() < TOL, "Bottom should be -1.0");
        assert!((sigma_w[n] - 0.0).abs() < TOL, "Surface should be 0.0");

        // Check monotonicity
        for i in 1..=n {
            assert!(
                sigma_w[i] > sigma_w[i - 1],
                "sigma_w should be monotonically increasing"
            );
        }
        for i in 1..n {
            assert!(
                sigma_rho[i] > sigma_rho[i - 1],
                "sigma_rho should be monotonically increasing"
            );
        }
    }

    #[test]
    fn test_uniform_stretching_spacing() {
        let stretching = UniformStretching;
        let n = 10;
        let (_, sigma_w) = stretching.compute_sigma(n);

        // Check uniform spacing
        let expected_spacing = 1.0 / n as f64;
        for i in 1..=n {
            let spacing = sigma_w[i] - sigma_w[i - 1];
            assert!(
                (spacing - expected_spacing).abs() < TOL,
                "Spacing should be uniform: got {}, expected {}",
                spacing,
                expected_spacing
            );
        }
    }

    #[test]
    fn test_song_haidvogel_bounds() {
        let stretching = SongHaidvogelStretching::new(7.0, 0.1, 250.0);
        let n = 35;
        let (sigma_rho, sigma_w) = stretching.compute_sigma(n);

        // Check lengths
        assert_eq!(sigma_rho.len(), n);
        assert_eq!(sigma_w.len(), n + 1);

        // Check boundary values (may not be exactly -1 and 0 due to stretching)
        assert!(sigma_w[0] < -0.9, "Bottom should be near -1.0");
        assert!(sigma_w[n] > -0.1, "Surface should be near 0.0");

        // Check monotonicity
        for i in 1..=n {
            assert!(
                sigma_w[i] > sigma_w[i - 1],
                "sigma_w should be monotonically increasing"
            );
        }
    }

    #[test]
    fn test_song_haidvogel_surface_refinement() {
        let stretching = SongHaidvogelStretching::new(7.0, 0.0, 250.0);
        let n = 35;
        let (_, sigma_w) = stretching.compute_sigma(n);

        // Surface layers should be thinner than bottom layers
        let surface_spacing = sigma_w[n] - sigma_w[n - 1];
        let bottom_spacing = sigma_w[1] - sigma_w[0];

        assert!(
            surface_spacing < bottom_spacing,
            "Surface stretching should give finer surface resolution: surface={}, bottom={}",
            surface_spacing,
            bottom_spacing
        );
    }

    /// The bed is the coarse end at every `theta_b`, with the 3D runs' levels
    /// and defaults too.
    #[test]
    fn the_lowest_layer_is_the_thickest() {
        let lowest = |theta_s: f64, theta_b: f64, n: usize| {
            let (_, w) = SongHaidvogelStretching::new(theta_s, theta_b, 10.0).compute_sigma(n);
            let layers: Vec<f64> = w.windows(2).map(|w| w[1] - w[0]).collect();
            assert!(
                layers.windows(2).all(|l| l[0] > l[1]),
                "{theta_b}: {layers:?}"
            );
            layers[0]
        };
        assert!((lowest(5.0, 0.4, 20) - 0.211).abs() < 1e-3);
        assert!((lowest(5.0, 0.4, 16) - 0.257).abs() < 1e-3);
        for theta_b in [0.1, 1.0, 4.0] {
            assert!(lowest(0.0, theta_b, 20) > 0.05, "{theta_b}");
        }
    }

    #[test]
    fn test_no_stretching() {
        // With theta_s = 0 and theta_b = 0, should be uniform
        let stretching = SongHaidvogelStretching::new(0.0, 0.0, 250.0);
        let uniform = UniformStretching;

        let n = 10;
        let (_, sigma_w_sh) = stretching.compute_sigma(n);
        let (_, sigma_w_uni) = uniform.compute_sigma(n);

        for i in 0..=n {
            assert!(
                (sigma_w_sh[i] - sigma_w_uni[i]).abs() < TOL,
                "With no stretching, should match uniform"
            );
        }
    }

    #[test]
    fn test_sigma_rho_between_sigma_w() {
        let stretching = SongHaidvogelStretching::default();
        let n = 20;
        let (sigma_rho, sigma_w) = stretching.compute_sigma(n);

        for k in 0..n {
            assert!(
                sigma_rho[k] > sigma_w[k] && sigma_rho[k] < sigma_w[k + 1],
                "sigma_rho[{}] should be between sigma_w[{}] and sigma_w[{}]",
                k,
                k,
                k + 1
            );
        }
    }

    #[test]
    fn test_stretching_names() {
        assert_eq!(UniformStretching.name(), "uniform");
        assert_eq!(SongHaidvogelStretching::default().name(), "song_haidvogel");
        assert_eq!(ROMSVstretching4::default().name(), "roms_vstretching4");
    }

    // =========================================================================
    // ROMS Vstretching 4 tests
    // =========================================================================

    /// The faces of ROMS's grid, computed by its formula by hand:
    /// `cosh 1.5 = 2.352410`, `cosh 3 = 10.067662`, so `C(−½) = −0.149146`
    /// before the bed's part and `(e^{−0.298293} − 1) / (1 − e^{−2}) =
    /// −0.298284` after it; with `hc/h = ¼`, `(−⅛ − 0.298284) / 1.25`.
    #[test]
    fn roms_vstretching4_is_romss_formula() {
        let middle = |theta_b: f64, hc_over_h: f64| {
            let (rho, w) = ROMSVstretching4::new(3.0, theta_b, hc_over_h).compute_sigma(2);
            assert_eq!((rho.len(), w.len()), (2, 3));
            assert!((w[0] + 1.0).abs() < 1e-15 && w[2] == 0.0, "{w:?}");
            w[1]
        };
        assert!((middle(0.0, 0.0) + 0.149_146).abs() < 1e-6);
        assert!((middle(2.0, 0.0) + 0.298_284).abs() < 1e-6);
        assert!((middle(2.0, 0.25) + 0.338_628).abs() < 1e-6);
        // Without surface refinement C is −s², and a large hc is uniform
        let (_, w) = ROMSVstretching4::new(0.0, 0.0, 0.0).compute_sigma(4);
        assert_eq!(w, [-1.0, -0.5625, -0.25, -0.0625, 0.0]);
        let (_, w) = ROMSVstretching4::new(5.0, 3.0, 1e9).compute_sigma(4);
        assert!((0..=4).all(|k| (w[k] - (k as f64 / 4.0 - 1.0)).abs() < 1e-8));
    }

    /// The levels span the column in order over the parameters' ranges, each
    /// centre in its layer; the bed's layer thins as `theta_b` grows, and at
    /// the defaults both ends are finer than the middle.
    #[test]
    fn roms_vstretching4_refines_both_ends() {
        let layers = |theta_s: f64, theta_b: f64, hc_over_h: f64, n: usize| {
            let (rho, w) = ROMSVstretching4::new(theta_s, theta_b, hc_over_h).compute_sigma(n);
            assert!((w[0] + 1.0).abs() < 1e-14 && w[n] == 0.0);
            for k in 0..n {
                assert!(
                    w[k] < rho[k] && rho[k] < w[k + 1],
                    "{theta_s} {theta_b} {k}"
                );
            }
            w.windows(2).map(|w| w[1] - w[0]).collect::<Vec<f64>>()
        };
        for theta_s in [0.0, 1.0, 5.0, 10.0] {
            for hc_over_h in [0.0, 0.1, 1.0] {
                let bed = [0.0, 1.0, 2.0, 3.0].map(|b| layers(theta_s, b, hc_over_h, 30)[0]);
                assert!(bed.windows(2).all(|b| b[1] < b[0]), "{theta_s}: {bed:?}");
            }
        }
        let d = ROMSVstretching4::default();
        let l = layers(d.theta_s, d.theta_b, d.hc_over_h, 20);
        let thickest = l.iter().copied().fold(0.0, f64::max);
        assert!(
            (l[0] - 0.050).abs() < 1e-3 && (l[19] - 0.005).abs() < 1e-3,
            "{l:?}"
        );
        assert!(thickest < 0.1 && l[0] < 0.6 * thickest, "{l:?}");
    }
}
