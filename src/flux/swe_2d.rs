//! 2D Riemann solvers for shallow water equations.
//!
//! These solvers work by rotating to face-aligned coordinates, applying
//! a 1D Riemann solver in the normal direction, and rotating back.
//!
//! For a face with outward normal n = (nx, ny):
//! - Normal velocity: u_n = u·n = u*nx + v*ny
//! - Tangential velocity: u_t = u×n = -u*ny + v*nx
//!
//! The Riemann problem is solved in the (n, t) coordinate system,
//! then the flux is rotated back to (x, y).
//!
//! Reference: Toro, "Riemann Solvers and Numerical Methods for Fluid Dynamics"

use crate::solver::SWEState2D;
use crate::types::Lane;

/// Rotate 2D SWE state to face-aligned coordinates.
///
/// Transforms (hu, hv) to (h*u_n, h*u_t) where:
/// - u_n = u*nx + v*ny (normal component)
/// - u_t = -u*ny + v*nx (tangential component)
#[inline]
fn rotate_to_normal(state: &SWEState2D, nx: f64, ny: f64) -> SWEState2D {
    SWEState2D {
        h: state.h,
        hu: state.hu * nx + state.hv * ny,  // h * u_n
        hv: -state.hu * ny + state.hv * nx, // h * u_t
    }
}

/// Rotate flux from face-aligned back to physical coordinates.
///
/// Transforms (F_n, F_t) to (F_x, F_y) where:
/// - F_x = F_n * nx - F_t * ny
/// - F_y = F_n * ny + F_t * nx
#[inline(always)]
pub(crate) fn rotate_from_normal<T: Lane>(flux: &SWEState2D<T>, nx: T, ny: T) -> SWEState2D<T> {
    SWEState2D {
        h: flux.h,
        hu: flux.hu * nx - flux.hv * ny,
        hv: flux.hu * ny + flux.hv * nx,
    }
}

/// Roe numerical flux for 2D shallow water equations.
///
/// Computes F* · n at an interface with outward normal (nx, ny).
///
/// # Arguments
/// * `q_l` - Left (interior) state
/// * `q_r` - Right (exterior) state
/// * `normal` - Outward unit normal (nx, ny)
/// * `g` - Gravitational acceleration
/// * `h_min` - Minimum depth for wet/dry treatment
///
/// # Returns
/// Numerical flux F* · n as SWEState2D
pub fn roe_flux_swe_2d(
    q_l: &SWEState2D,
    q_r: &SWEState2D,
    normal: (f64, f64),
    g: f64,
    h_min: f64,
) -> SWEState2D {
    let (nx, ny) = normal;

    let h_l = q_l.h;
    let h_r = q_r.h;

    // Handle dry cells
    if h_l <= h_min && h_r <= h_min {
        return SWEState2D::zero();
    }

    // Rotate to face-aligned coordinates
    let q_l_rot = rotate_to_normal(q_l, nx, ny);
    let q_r_rot = rotate_to_normal(q_r, nx, ny);

    // Compute velocities in rotated frame
    let (un_l, ut_l) = if h_l > h_min {
        (q_l_rot.hu / h_l, q_l_rot.hv / h_l)
    } else {
        (0.0, 0.0)
    };

    let (un_r, ut_r) = if h_r > h_min {
        (q_r_rot.hu / h_r, q_r_rot.hv / h_r)
    } else {
        (0.0, 0.0)
    };

    // Wave celerities
    let c_l = (g * h_l.max(0.0)).sqrt();
    let c_r = (g * h_r.max(0.0)).sqrt();

    // Physical fluxes in rotated coordinates (in n-direction)
    // F = [h*un, h*un^2 + gh^2/2, h*un*ut]
    let f_l = SWEState2D {
        h: h_l * un_l,
        hu: h_l * un_l * un_l + 0.5 * g * h_l * h_l,
        hv: h_l * un_l * ut_l,
    };

    let f_r = SWEState2D {
        h: h_r * un_r,
        hu: h_r * un_r * un_r + 0.5 * g * h_r * h_r,
        hv: h_r * un_r * ut_r,
    };

    // Roe averages
    let sqrt_h_l = h_l.max(0.0).sqrt();
    let sqrt_h_r = h_r.max(0.0).sqrt();

    let (_h_roe, un_roe, ut_roe, c_roe) = if sqrt_h_l + sqrt_h_r > 1e-10 {
        let denom = sqrt_h_l + sqrt_h_r;
        let h_roe = 0.5 * (h_l + h_r);
        let un_roe = (sqrt_h_l * un_l + sqrt_h_r * un_r) / denom;
        let ut_roe = (sqrt_h_l * ut_l + sqrt_h_r * ut_r) / denom;
        let c_roe = (g * h_roe).sqrt();
        (h_roe, un_roe, ut_roe, c_roe)
    } else {
        (0.0, 0.0, 0.0, 0.0)
    };

    // Eigenvalues in normal direction
    let lambda_1 = un_roe - c_roe; // Left-going wave
    let lambda_2 = un_roe; // Shear wave (tangential velocity)
    let lambda_3 = un_roe + c_roe; // Right-going wave

    // Jumps
    let delta_h = h_r - h_l;
    let delta_hun = q_r_rot.hu - q_l_rot.hu;
    let delta_hut = q_r_rot.hv - q_l_rot.hv;

    // Wave strengths
    let (alpha_1, alpha_2, alpha_3) = if c_roe > 1e-10 {
        let inv_2c = 0.5 / c_roe;
        // α_1 = (Δh*un + c*Δh - Δ(hun)) / (2c)
        // α_2 = Δ(hut) - ut*Δh (shear wave)
        // α_3 = (Δh*un - c*Δh + Δ(hun)) / (2c)
        let alpha_1 = inv_2c * ((un_roe + c_roe) * delta_h - delta_hun);
        let alpha_3 = inv_2c * (-(un_roe - c_roe) * delta_h + delta_hun);
        let alpha_2 = delta_hut - ut_roe * delta_h;
        (alpha_1, alpha_2, alpha_3)
    } else {
        (0.5 * delta_h, delta_hut, 0.5 * delta_h)
    };

    // Right eigenvectors (columns)
    // r1 = [1, un-c, ut]^T
    // r2 = [0, 0, 1]^T (shear wave)
    // r3 = [1, un+c, ut]^T
    let r1 = SWEState2D::new(1.0, un_roe - c_roe, ut_roe);
    let r2 = SWEState2D::new(0.0, 0.0, 1.0);
    let r3 = SWEState2D::new(1.0, un_roe + c_roe, ut_roe);

    // Entropy fix for transonic rarefactions
    let lambda_1_abs = entropy_fix(lambda_1, un_l - c_l, un_r - c_r);
    let lambda_2_abs = lambda_2.abs();
    let lambda_3_abs = entropy_fix(lambda_3, un_l + c_l, un_r + c_r);

    // Roe flux in rotated coordinates
    // F* = 0.5(F_L + F_R) - 0.5 * Σ |λ_i| α_i r_i
    let f_avg = 0.5 * (f_l + f_r);
    let dissipation = 0.5
        * (lambda_1_abs * alpha_1 * r1 + lambda_2_abs * alpha_2 * r2 + lambda_3_abs * alpha_3 * r3);

    let flux_rot = f_avg - dissipation;

    // Rotate back to physical coordinates
    rotate_from_normal(&flux_rot, nx, ny)
}

/// Entropy fix for transonic rarefactions (Harten-Hyman).
fn entropy_fix(lambda_roe: f64, lambda_l: f64, lambda_r: f64) -> f64 {
    if lambda_l < 0.0 && lambda_r > 0.0 {
        let delta = lambda_r - lambda_l;
        if delta.abs() > 1e-10 {
            0.5 * (lambda_roe.abs() + delta)
        } else {
            lambda_roe.abs()
        }
    } else {
        lambda_roe.abs()
    }
}

/// HLL numerical flux for 2D shallow water equations.
///
/// Uses a two-wave approximation. More robust than Roe for strong shocks.
///
/// # Arguments
/// * `q_l` - Left (interior) state
/// * `q_r` - Right (exterior) state
/// * `normal` - Outward unit normal (nx, ny)
/// * `g` - Gravitational acceleration
/// * `h_min` - Minimum depth for wet/dry treatment
pub fn hll_flux_swe_2d(
    q_l: &SWEState2D,
    q_r: &SWEState2D,
    normal: (f64, f64),
    g: f64,
    h_min: f64,
) -> SWEState2D {
    let (nx, ny) = normal;

    // Rotate to face-aligned coordinates
    let q_l_rot = rotate_to_normal(q_l, nx, ny);
    let q_r_rot = rotate_to_normal(q_r, nx, ny);

    // Normal and tangential velocities
    let velocity = |q: &SWEState2D| {
        if q.h > h_min {
            (q.hu / q.h, q.hv / q.h)
        } else {
            (0.0, 0.0)
        }
    };
    let flux_rot = hll_flux_face_aligned(
        HllSide::new(&q_l_rot, velocity(&q_l_rot)),
        HllSide::new(&q_r_rot, velocity(&q_r_rot)),
        g,
        h_min,
    );
    rotate_from_normal(&flux_rot, nx, ny)
}

/// One side of a face for [`hll_flux_face_aligned`] and
/// [`low_froude_flux_face_aligned`], in face-aligned components: depth,
/// normal and tangential momentum, and the velocities the wave speeds and
/// fluxes use (zero on a side at or below `h_min`; the momenta still enter
/// HLL's dissipation term).
#[derive(Clone, Copy, Debug)]
pub(crate) struct HllSide<T = f64> {
    pub h: T,
    pub hun: T,
    pub hut: T,
    pub un: T,
    pub ut: T,
}

impl<T: Lane> HllSide<T> {
    /// The physical flux in face-aligned components, with `half_g` = ½g.
    #[inline(always)]
    fn flux(self, half_g: T) -> SWEState2D<T> {
        SWEState2D {
            h: self.h * self.un,
            hu: self.h * self.un * self.un + half_g * self.h * self.h,
            hv: self.h * self.un * self.ut,
        }
    }
}

impl HllSide {
    #[inline]
    fn new(q_rot: &SWEState2D, (un, ut): (f64, f64)) -> Self {
        Self {
            h: q_rot.h,
            hun: q_rot.hu,
            hut: q_rot.hv,
            un,
            ut,
        }
    }
}

/// The two waves of the HLL fan between two sides: Einfeldt's speeds
/// `s_l < s_r`, their product and the reciprocal of their difference, and
/// the lanes where the flux is not the fan's.
struct HllFan<T: Lane> {
    s_l: T,
    s_r: T,
    s_lr: T,
    inv_ds: T,
    /// Both sides at or below `h_min`: no flux
    dry: T::Mask,
    /// `s_l ≥ 0`: the left side's flux
    from_l: T::Mask,
    /// `s_r ≤ 0`: the right side's flux
    from_r: T::Mask,
}

impl<T: Lane> HllFan<T> {
    #[inline(always)]
    fn new(l: &HllSide<T>, r: &HllSide<T>, g: f64, h_min: f64) -> Self {
        let (h_l, h_r) = (l.h, r.h);
        let zero = h_l.constant(0.0);
        let h_min_v = h_l.constant(h_min);
        let dry = h_l.at_most(h_min_v) & h_r.at_most(h_min_v);

        // √h once per side: the celerity √(gh) = √g √h and the Roe weights
        let (sqrt_h_l, sqrt_h_r) = (h_l.max(zero).sqrt(), h_r.max(zero).sqrt());
        let sqrt_g = h_l.constant(g).sqrt();
        let (c_l, c_r) = (sqrt_g * sqrt_h_l, sqrt_g * sqrt_h_r);

        // Wave speed estimates (Einfeldt)
        let (s_l, s_r) = einfeldt_speeds_2d(
            h_l,
            h_r,
            (sqrt_h_l, sqrt_h_r),
            l.un,
            r.un,
            c_l,
            c_r,
            g,
            h_min,
        );
        Self {
            s_l,
            s_r,
            s_lr: s_l * s_r,
            inv_ds: h_l.constant(1.0) / (s_r - s_l),
            dry,
            from_l: s_l.at_least(zero),
            from_r: s_r.at_most(zero),
        }
    }

    /// The fan's mass flux from the sides' own `f_l` and `f_r`, with the
    /// head of [`hll_flux_face_aligned_headed`] if `headed`.
    #[inline(always)]
    fn mass(&self, (h_l, f_l): (T, T), (h_r, f_r): (T, T), head: T, headed: bool) -> T {
        let Self {
            s_l,
            s_r,
            s_lr,
            inv_ds,
            ..
        } = *self;
        let star = inv_ds * (s_r * f_l - s_l * f_r + s_lr * (h_r - h_l));
        if headed {
            let from_left = inv_ds * (s_r * f_l - s_lr * h_l);
            let from_right = inv_ds * (s_lr * h_r - s_l * f_r);
            (star + inv_ds * (s_lr * head))
                .max(from_right)
                .min(from_left)
        } else {
            star
        }
    }

    /// The flux across the face: a side's own (`f_l`, `f_r`) where both
    /// waves run away from it, the fan's (`star`) between, zero where dry.
    #[inline(always)]
    fn pick(&self, f_l: T, f_r: T, star: T) -> T {
        let between = T::select(self.from_l, f_l, T::select(self.from_r, f_r, star));
        T::select(self.dry, star.constant(0.0), between)
    }
}

/// The HLL flux of [`hll_flux_swe_2d`] in face-aligned components (mass,
/// normal and tangential momentum), from sides whose velocities are already
/// known, so that callers holding velocities (the split-form kernel) skip
/// the divisions.
///
/// Generic over [`Lane`] (the scalar, batched and GPU kernels share it): its
/// branches are selects. Both sides at or below `h_min` give zero; else the
/// left flux where `s_l ≥ 0`, the right where `s_r ≤ 0`, the star flux
/// between.
#[inline(always)]
pub(crate) fn hll_flux_face_aligned<T: Lane>(
    l: HllSide<T>,
    r: HllSide<T>,
    g: f64,
    h_min: f64,
) -> SWEState2D<T> {
    hll_flux_face_aligned_headed(l, r, l.h.constant(0.0), false, g, h_min)
}

/// [`hll_flux_face_aligned`] whose star region's mass flux, if `headed`,
/// dissipates the jump of the depths plus `head` (m, from left to right):
/// the jump of a pressure the depths do not hold, as a head of water
/// ([`crate::solver::rhs::MassFluxHead`]),
///
/// ```text
///     F_h = [s_r f_l − s_l f_r + s_l s_r (h_r − h_l + head)] / (s_r − s_l),
/// ```
///
/// kept between the two one-sided fluxes that the flux without a head lies
/// between: the left side's water leaving at the right-going speed,
/// `h_l s_r (uₙ_l − s_l)/(s_r − s_l) ≥ 0`, and the right side's leaving at
/// the left-going one, `−h_r s_l (uₙ_r − s_r)/(s_r − s_l) ≤ 0`. Those bounds
/// are all the positivity of the depths asks of the flux (Einfeldt et al.
/// 1991: no more leaves a side than its own depth times its outward wave
/// speed), so the same step keeps the depths positive with a head, and a
/// dry side gives none of what it does not have. The momentum fluxes and
/// the one-sided fluxes of a supercritical face are unchanged. Not `headed`,
/// `head` is not read and the flux is [`hll_flux_face_aligned`]'s to the
/// bit.
#[inline(always)]
pub(crate) fn hll_flux_face_aligned_headed<T: Lane>(
    l: HllSide<T>,
    r: HllSide<T>,
    head: T,
    headed: bool,
    g: f64,
    h_min: f64,
) -> SWEState2D<T> {
    let fan = HllFan::new(&l, &r, g, h_min);
    let HllFan {
        s_l,
        s_r,
        s_lr,
        inv_ds,
        ..
    } = fan;
    let half_g = l.h.constant(0.5 * g);
    let (f_l, f_r) = (l.flux(half_g), r.flux(half_g));
    let star = SWEState2D {
        h: fan.mass((l.h, f_l.h), (r.h, f_r.h), head, headed),
        hu: inv_ds * (s_r * f_l.hu - s_l * f_r.hu + s_lr * (r.hun - l.hun)),
        hv: inv_ds * (s_r * f_l.hv - s_l * f_r.hv + s_lr * (r.hut - l.hut)),
    };
    SWEState2D {
        h: fan.pick(f_l.h, f_r.h, star.h),
        hu: fan.pick(f_l.hu, f_r.hu, star.hu),
        hv: fan.pick(f_l.hv, f_r.hv, star.hv),
    }
}

/// HLL's mass flux and pressure with the velocity carried by the water: the
/// flux between two columns of water, in face-aligned components,
///
/// ```text
///     F_h = HLL's mass flux,
///     F_u = F_h u↑ + (p̂ − ¼ γ h₋ |Δuₙ| Δuₙ) (1, 0),
///     u↑  the velocity of the side F_h leaves,   h₋ the smaller depth,
///     p̂   = (s_r p_l − s_l p_r)/(s_r − s_l),     p = ½ g h²,
///     γ   = −4 s_l s_r/(s_r − s_l)² ≈ 1 − Fr² .
/// ```
///
/// **Why not HLL.** HLL knows two waves, both of the free surface, and damps
/// every jump at their speed `c = √(gh)`: about a stream of Froude number
/// `Fr = |uₙ|/c` its momentum flux holds `−½ h (c + uₙ²/c) Δuₙ` and
/// `−½ h c Δu_t`. The velocity of a slow stream over an uneven bed has jumps
/// at the resolution of the mesh that no surface wave is part of (the depth
/// changes along it, the shear across it), and that is a viscosity of
/// `½ c Δx`: 10³ m²/s at 30 m over 100 m, a drag that grows as `1/Fr` beside
/// the stream's own inertia. Godunov-type schemes lose their accuracy at low
/// Mach number this way, and the cure is to take the sound (here surface-
/// wave) speed out of the velocity's dissipation alone (Rieper 2011,
/// doi:10.1016/j.jcp.2011.03.025; for layered shallow water Couderc, Duran &
/// Vila 2017, doi:10.1016/j.jcp.2017.04.018). Here the jump terms are
/// `−½ h (|uₙ| + ½|Δuₙ|) Δuₙ` and `−½ |F_h| Δu_t`: the shear at its exact
/// upwind rate (the contact wave HLL leaves out), the normal velocity at the
/// speed of the faster side. (The term in `|Δuₙ|` is for two columns that
/// run at each other: the mass flux between them is zero, the free surface
/// does not see them, and without it two neighbours in a pond walled in by
/// land keep such a pair for ever. With it their speed falls as `Δx/t`.)
/// The layers of the 3D model carry their momentum in the same form,
/// `F_l u↑`.
///
/// **What it keeps.** The mass flux is HLL's to the bit, and with it the
/// positivity of the depths. Two equal depths at rest exchange nothing and
/// see `p`: lake at rest. In supercritical flow (`s_l ≥ 0` or `s_r ≤ 0`) and
/// beside a dry side it *is* the HLL flux.
///
/// **Entropy.** With `w = (g h − ½|u|², u)` and `ψ = ½ g h² uₙ`, an interface
/// over a level bed changes the total energy at the rate `Δw·F − Δψ`, which
/// is here, with `h`, `uₙ` the means and `β = (s_r + s_l)/(s_r − s_l) ≈ uₙ/c`,
///
/// ```text
///     −½ [ g c Δh² + 2 β g h Δh Δuₙ + |F_h| (Δuₙ² + Δu_t²) + ½ γ h₋ |Δuₙ|³ ] + ¼ g Δuₙ Δh² .
/// ```
///
/// The bracket's first terms are a quadratic form that is not negative where
/// `g h β² ≤ c |uₙ|`, for every Froude number up to one (and a square at
/// one, where the scheme becomes the upwind one); the cubic term is smaller
/// than the first while `|Δuₙ| < 2c`
/// (`tests::the_low_froude_flux_dissipates_energy` takes finite jumps). About
/// rest `−½ g c Δh²` is left: the free surface's jump alone is damped.
///
/// `head` and `headed` are [`hll_flux_face_aligned_headed`]'s, and act on the
/// mass flux alone.
#[inline(always)]
pub(crate) fn low_froude_flux_face_aligned<T: Lane>(
    l: HllSide<T>,
    r: HllSide<T>,
    head: T,
    headed: bool,
    g: f64,
    h_min: f64,
) -> SWEState2D<T> {
    let fan = HllFan::new(&l, &r, g, h_min);
    let HllFan {
        s_l,
        s_r,
        s_lr,
        inv_ds,
        ..
    } = fan;
    let (f_l, f_r) = (l.h * l.un, r.h * r.un);
    let star = fan.mass((l.h, f_l), (r.h, f_r), head, headed);
    let mass = fan.pick(f_l, f_r, star);

    let half_g = l.h.constant(0.5 * g);
    let (p_l, p_r) = (half_g * l.h * l.h, half_g * r.h * r.h);
    let pressure = fan.pick(p_l, p_r, inv_ds * (s_r * p_l - s_l * p_r));
    // The faster side's speed where the mass flux has the mean's
    let zero = l.h.constant(0.0);
    let jump = r.un - l.un;
    let subcritical = -(s_lr * inv_ds * inv_ds);
    let converging = l.h.min(r.h) * subcritical * jump.abs() * jump;
    let converging = fan.pick(zero, zero, converging);

    let from_left = mass.at_least(zero);
    SWEState2D {
        h: mass,
        hu: mass * T::select(from_left, l.un, r.un) + pressure - converging,
        hv: mass * T::select(from_left, l.ut, r.ut),
    }
}

/// Einfeldt wave speed estimates for 2D (generic over [`Lane`]: the
/// branches are selects).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn einfeldt_speeds_2d<T: Lane>(
    h_l: T,
    h_r: T,
    (sqrt_h_l, sqrt_h_r): (T, T),
    un_l: T,
    un_r: T,
    c_l: T,
    c_r: T,
    g: f64,
    h_min: f64,
) -> (T, T) {
    let zero = h_l.constant(0.0);
    let two = h_l.constant(2.0);
    let h_min = h_l.constant(h_min);

    // Roe-averaged quantities (zero where both depths vanish), from
    // √max(h, 0) of each side
    let roe = (sqrt_h_l + sqrt_h_r).greater_than(h_l.constant(1e-10));
    let h_roe = h_l.constant(0.5) * (h_l + h_r);
    let un_roe = T::select(
        roe,
        (sqrt_h_l * un_l + sqrt_h_r * un_r) / (sqrt_h_l + sqrt_h_r),
        zero,
    );
    let c_roe = T::select(roe, (h_l.constant(g) * h_roe).sqrt(), zero);

    let s_l = T::select(
        h_l.greater_than(h_min),
        (un_l - c_l).min(un_roe - c_roe),
        un_r - two * c_r,
    );
    let s_r = T::select(
        h_r.greater_than(h_min),
        (un_r + c_r).max(un_roe + c_roe),
        un_l + two * c_l,
    );
    (s_l, s_r)
}

/// Rusanov (Local Lax-Friedrichs) flux for 2D SWE.
///
/// Simple and robust, but more diffusive than Roe or HLL.
///
/// F* = 0.5(F_L + F_R) · n - 0.5 * λ_max * (q_R - q_L)
pub fn rusanov_flux_swe_2d(
    q_l: &SWEState2D,
    q_r: &SWEState2D,
    normal: (f64, f64),
    g: f64,
    h_min: f64,
) -> SWEState2D {
    let (nx, ny) = normal;

    let h_l = q_l.h;
    let h_r = q_r.h;

    // Handle dry cells
    if h_l <= h_min && h_r <= h_min {
        return SWEState2D::zero();
    }

    // Velocities
    let (u_l, v_l) = if h_l > h_min {
        (q_l.hu / h_l, q_l.hv / h_l)
    } else {
        (0.0, 0.0)
    };

    let (u_r, v_r) = if h_r > h_min {
        (q_r.hu / h_r, q_r.hv / h_r)
    } else {
        (0.0, 0.0)
    };

    // Normal velocities
    let un_l = u_l * nx + v_l * ny;
    let un_r = u_r * nx + v_r * ny;

    // Wave celerities
    let c_l = (g * h_l.max(0.0)).sqrt();
    let c_r = (g * h_r.max(0.0)).sqrt();

    // Maximum wave speed
    let lambda_max = (un_l.abs() + c_l).max(un_r.abs() + c_r);

    // Physical fluxes F·n = F*nx + G*ny
    // F = [hu, h*u² + gh²/2, h*u*v]
    // G = [hv, h*u*v, h*v² + gh²/2]
    // F·n = [h*un, (h*u² + gh²/2)*nx + h*u*v*ny, h*u*v*nx + (h*v² + gh²/2)*ny]
    let pressure_l = 0.5 * g * h_l * h_l;
    let f_l = SWEState2D {
        h: h_l * un_l,
        hu: (h_l * u_l * u_l + pressure_l) * nx + h_l * u_l * v_l * ny,
        hv: h_l * u_l * v_l * nx + (h_l * v_l * v_l + pressure_l) * ny,
    };

    let pressure_r = 0.5 * g * h_r * h_r;
    let f_r = SWEState2D {
        h: h_r * un_r,
        hu: (h_r * u_r * u_r + pressure_r) * nx + h_r * u_r * v_r * ny,
        hv: h_r * u_r * v_r * nx + (h_r * v_r * v_r + pressure_r) * ny,
    };

    // Rusanov flux
    SWEState2D {
        h: 0.5 * (f_l.h + f_r.h) - 0.5 * lambda_max * (h_r - h_l),
        hu: 0.5 * (f_l.hu + f_r.hu) - 0.5 * lambda_max * (q_r.hu - q_l.hu),
        hv: 0.5 * (f_l.hv + f_r.hv) - 0.5 * lambda_max * (q_r.hv - q_l.hv),
    }
}

/// Enum to select 2D SWE flux type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SWEFluxType2D {
    /// Roe approximate Riemann solver
    Roe,
    /// HLL solver (more robust for strong shocks)
    HLL,
    /// Rusanov/Local Lax-Friedrichs (simple, robust, diffusive)
    Rusanov,
}

/// Compute numerical flux using selected method.
pub fn compute_flux_swe_2d(
    q_l: &SWEState2D,
    q_r: &SWEState2D,
    normal: (f64, f64),
    g: f64,
    h_min: f64,
    flux_type: SWEFluxType2D,
) -> SWEState2D {
    match flux_type {
        SWEFluxType2D::Roe => roe_flux_swe_2d(q_l, q_r, normal, g, h_min),
        SWEFluxType2D::HLL => hll_flux_swe_2d(q_l, q_r, normal, g, h_min),
        SWEFluxType2D::Rusanov => rusanov_flux_swe_2d(q_l, q_r, normal, g, h_min),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const G: f64 = 10.0;
    const H_MIN: f64 = 1e-6;
    const TOL: f64 = 1e-10;

    #[test]
    fn test_rotation() {
        // State: h=2, u=3, v=4
        let state = SWEState2D::from_primitives(2.0, 3.0, 4.0);

        // Rotate to x-direction (n = (1, 0))
        let rotated = rotate_to_normal(&state, 1.0, 0.0);
        assert!((rotated.h - 2.0).abs() < TOL);
        assert!((rotated.hu - 6.0).abs() < TOL); // h*u_n = 2*3
        assert!((rotated.hv - 8.0).abs() < TOL); // h*u_t = 2*4

        // Rotate back
        let back = rotate_from_normal(&rotated, 1.0, 0.0);
        assert!((back.h - state.h).abs() < TOL);
        assert!((back.hu - state.hu).abs() < TOL);
        assert!((back.hv - state.hv).abs() < TOL);
    }

    #[test]
    fn test_rotation_45_degrees() {
        // n = (1/√2, 1/√2) - 45 degrees
        let sqrt2_inv = 1.0 / 2.0_f64.sqrt();
        let state = SWEState2D::from_primitives(1.0, 1.0, 0.0);

        let rotated = rotate_to_normal(&state, sqrt2_inv, sqrt2_inv);
        // u_n = u*nx + v*ny = 1 * 1/√2 + 0 * 1/√2 = 1/√2
        assert!((rotated.hu - sqrt2_inv).abs() < TOL);
        // u_t = -u*ny + v*nx = -1 * 1/√2 + 0 * 1/√2 = -1/√2
        assert!((rotated.hv - (-sqrt2_inv)).abs() < TOL);
    }

    #[test]
    fn test_roe_flux_continuous() {
        // For continuous solution, flux should equal physical flux · n
        // State: h=2, u=3, v=1, so hu=6, hv=2
        let state = SWEState2D::from_primitives(2.0, 3.0, 1.0);

        let flux_x = roe_flux_swe_2d(&state, &state, (1.0, 0.0), G, H_MIN);
        let flux_y = roe_flux_swe_2d(&state, &state, (0.0, 1.0), G, H_MIN);

        // F_x = [hu, h*u² + gh²/2, h*u*v] = [6, 18+20, 6] = [6, 38, 6]
        assert!((flux_x.h - 6.0).abs() < TOL);
        assert!((flux_x.hu - 38.0).abs() < TOL);
        assert!((flux_x.hv - 6.0).abs() < TOL);

        // G_y = [hv, h*u*v, h*v² + gh²/2] = [2, 6, 2+20] = [2, 6, 22]
        assert!((flux_y.h - 2.0).abs() < TOL);
        assert!((flux_y.hu - 6.0).abs() < TOL);
        assert!((flux_y.hv - 22.0).abs() < TOL);
    }

    #[test]
    fn test_roe_flux_still_water() {
        let state = SWEState2D::new(2.0, 0.0, 0.0);

        let flux = roe_flux_swe_2d(&state, &state, (1.0, 0.0), G, H_MIN);

        // Still water in x: F = [0, gh^2/2, 0] = [0, 20, 0]
        assert!(flux.h.abs() < TOL);
        assert!((flux.hu - 20.0).abs() < TOL);
        assert!(flux.hv.abs() < TOL);
    }

    #[test]
    fn test_hll_flux_continuous() {
        // State: h=2, u=3, v=1
        let state = SWEState2D::from_primitives(2.0, 3.0, 1.0);

        let flux = hll_flux_swe_2d(&state, &state, (1.0, 0.0), G, H_MIN);

        // Should equal physical flux: [6, 38, 6]
        assert!((flux.h - 6.0).abs() < TOL);
        assert!((flux.hu - 38.0).abs() < TOL);
        assert!((flux.hv - 6.0).abs() < TOL);
    }

    #[test]
    fn test_rusanov_flux_continuous() {
        // State: h=2, u=3, v=1
        let state = SWEState2D::from_primitives(2.0, 3.0, 1.0);

        let flux = rusanov_flux_swe_2d(&state, &state, (1.0, 0.0), G, H_MIN);

        // Should equal physical flux: [6, 38, 6]
        assert!((flux.h - 6.0).abs() < TOL);
        assert!((flux.hu - 38.0).abs() < TOL);
        assert!((flux.hv - 6.0).abs() < TOL);
    }

    #[test]
    fn test_dam_break_x() {
        // Dam break: high water on left, low on right
        let q_l = SWEState2D::new(2.0, 0.0, 0.0);
        let q_r = SWEState2D::new(0.5, 0.0, 0.0);

        let flux_roe = roe_flux_swe_2d(&q_l, &q_r, (1.0, 0.0), G, H_MIN);
        let flux_hll = hll_flux_swe_2d(&q_l, &q_r, (1.0, 0.0), G, H_MIN);

        // Mass should flow to the right (positive flux)
        assert!(flux_roe.h > 0.0);
        assert!(flux_hll.h > 0.0);

        // Momentum flux should be positive
        assert!(flux_roe.hu > 0.0);
        assert!(flux_hll.hu > 0.0);
    }

    #[test]
    fn test_dam_break_diagonal() {
        // Dam break with 45-degree normal
        let q_l = SWEState2D::new(2.0, 0.0, 0.0);
        let q_r = SWEState2D::new(0.5, 0.0, 0.0);

        let sqrt2_inv = 1.0 / 2.0_f64.sqrt();
        let flux = roe_flux_swe_2d(&q_l, &q_r, (sqrt2_inv, sqrt2_inv), G, H_MIN);

        // Mass should flow in the normal direction
        assert!(flux.h > 0.0);
    }

    #[test]
    fn test_dry_cells() {
        let q_l = SWEState2D::new(0.0, 0.0, 0.0);
        let q_r = SWEState2D::new(0.0, 0.0, 0.0);

        let flux_roe = roe_flux_swe_2d(&q_l, &q_r, (1.0, 0.0), G, H_MIN);
        let flux_hll = hll_flux_swe_2d(&q_l, &q_r, (1.0, 0.0), G, H_MIN);
        let flux_rus = rusanov_flux_swe_2d(&q_l, &q_r, (1.0, 0.0), G, H_MIN);

        for flux in [flux_roe, flux_hll, flux_rus] {
            assert!(flux.h.abs() < TOL);
            assert!(flux.hu.abs() < TOL);
            assert!(flux.hv.abs() < TOL);
        }
    }

    #[test]
    fn test_fluxes_agree_on_uniform_flow() {
        // All fluxes should agree for uniform flow
        let state = SWEState2D::from_primitives(2.0, 1.0, 0.5);
        let normal = (0.6, 0.8); // Not axis-aligned

        let flux_roe = roe_flux_swe_2d(&state, &state, normal, G, H_MIN);
        let flux_hll = hll_flux_swe_2d(&state, &state, normal, G, H_MIN);
        let flux_rus = rusanov_flux_swe_2d(&state, &state, normal, G, H_MIN);

        assert!((flux_roe.h - flux_hll.h).abs() < TOL);
        assert!((flux_roe.hu - flux_hll.hu).abs() < TOL);
        assert!((flux_roe.hv - flux_hll.hv).abs() < TOL);

        assert!((flux_roe.h - flux_rus.h).abs() < TOL);
        assert!((flux_roe.hu - flux_rus.hu).abs() < TOL);
        assert!((flux_roe.hv - flux_rus.hv).abs() < TOL);
    }

    #[test]
    fn test_flux_conservation() {
        // Flux leaving one cell = flux entering neighbor (opposite normals)
        let q_l = SWEState2D::from_primitives(2.0, 1.0, 0.5);
        let q_r = SWEState2D::from_primitives(1.5, 0.8, 0.3);

        let flux_out = roe_flux_swe_2d(&q_l, &q_r, (1.0, 0.0), G, H_MIN);
        let flux_in = roe_flux_swe_2d(&q_r, &q_l, (-1.0, 0.0), G, H_MIN);

        // flux_out + flux_in should be zero (conservation)
        assert!((flux_out.h + flux_in.h).abs() < TOL);
        assert!((flux_out.hu + flux_in.hu).abs() < TOL);
        assert!((flux_out.hv + flux_in.hv).abs() < TOL);
    }

    #[test]
    fn test_compute_flux_dispatch() {
        let q_l = SWEState2D::from_primitives(2.0, 1.0, 0.0);
        let q_r = SWEState2D::from_primitives(1.5, 0.8, 0.0);
        let normal = (1.0, 0.0);

        let roe = compute_flux_swe_2d(&q_l, &q_r, normal, G, H_MIN, SWEFluxType2D::Roe);
        let hll = compute_flux_swe_2d(&q_l, &q_r, normal, G, H_MIN, SWEFluxType2D::HLL);
        let rus = compute_flux_swe_2d(&q_l, &q_r, normal, G, H_MIN, SWEFluxType2D::Rusanov);

        // They should all be finite
        assert!(roe.h.is_finite());
        assert!(hll.h.is_finite());
        assert!(rus.h.is_finite());
    }

    #[test]
    fn test_tangential_velocity_preserved() {
        // Pure tangential flow (perpendicular to normal)
        // n = (1, 0), so tangential is y-direction
        // State: h=1, u=0, v=2 (pure tangential flow)
        let state = SWEState2D::from_primitives(1.0, 0.0, 2.0);

        let flux = roe_flux_swe_2d(&state, &state, (1.0, 0.0), G, H_MIN);

        // With zero normal velocity, mass flux should be zero
        assert!(flux.h.abs() < TOL);
        // x-momentum flux is just pressure: gh^2/2 = 5
        assert!((flux.hu - 5.0).abs() < TOL);
        // y-momentum flux should be zero (no normal velocity to advect it)
        assert!(flux.hv.abs() < TOL);
    }

    fn random(seed: &mut u64) -> f64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed >> 11) as f64 / (1u64 << 53) as f64
    }

    fn side(h: f64, un: f64, ut: f64) -> HllSide {
        HllSide {
            h,
            hun: h * un,
            hut: h * ut,
            un,
            ut,
        }
    }

    /// The low-Froude flux has HLL's mass flux to the bit, and is the HLL
    /// flux to round-off where HLL has nothing to damp: in supercritical
    /// flow, beside a dry side, and between equal sides.
    #[test]
    fn the_low_froude_flux_is_hll_where_the_flow_is_fast_or_a_side_is_dry() {
        let mut seed = 0x9e37_79b9_7f4a_7c15;
        let (mut subcritical, mut apart) = (0, 0.0_f64);
        for case in 0..20_000 {
            let mut r = || random(&mut seed);
            let h = 0.1 + 20.0 * r();
            let c = (G * h).sqrt();
            let (l, r) = match case % 4 {
                // both waves to one side
                0 => (
                    side(h, 1.6 * c, r() - 0.5),
                    side(h * (0.9 + 0.2 * r()), 1.6 * c + 0.2 * r(), r() - 0.5),
                ),
                // a front onto a dry bed, from either side
                1 => (side(h, c * (r() - 0.5), r() - 0.5), side(0.0, 0.0, 0.0)),
                2 => (side(0.0, 0.0, 0.0), side(h, c * (r() - 0.5), r() - 0.5)),
                _ => (
                    side(h, 0.1 * c * (r() - 0.5), r() - 0.5),
                    side(h * (0.5 + r()), 0.1 * c * (r() - 0.5), r() - 0.5),
                ),
            };
            let hll = hll_flux_face_aligned(l, r, G, H_MIN);
            let low = low_froude_flux_face_aligned(l, r, 0.0, false, G, H_MIN);
            assert_eq!(hll.h.to_bits(), low.h.to_bits(), "mass, {l:?} {r:?}");
            let scale = G * h * h + h * 4.0 * c * c;
            let difference = (hll.hu - low.hu).abs().max((hll.hv - low.hv).abs()) / scale;
            if case % 4 == 3 {
                subcritical += 1;
                apart = apart.max(difference);
            } else {
                assert!(difference < 1e-14, "{difference:e}: {l:?} {r:?}");
            }
        }
        assert!(subcritical > 0 && apart > 1e-3, "the control: {apart:e}");
        let q = side(7.0, 0.4, -0.3);
        let flux = low_froude_flux_face_aligned(q, q, 0.0, false, G, H_MIN);
        let exact = q.flux(0.5 * G);
        assert!((flux.h - exact.h).abs() < 1e-13);
        assert!((flux.hu - exact.hu).abs() < 1e-12 * exact.hu);
        assert!((flux.hv - exact.hv).abs() < 1e-13);
    }

    /// Between two wet sides over a level bed the low-Froude flux never adds
    /// energy: `Δw·F − Δψ ≤ 0` with the entropy variables
    /// `w = (g h − ½|u|², u)` and the potential `ψ = ½ g h² uₙ`, for finite
    /// jumps up to a Froude number of one; and about a slow stream it
    /// removes `½ |F_h|` of the square of the shear's jump, where HLL
    /// removes `½ h c`.
    #[test]
    fn the_low_froude_flux_dissipates_energy() {
        let rate = |l: HllSide, r: HllSide, f: SWEState2D| {
            let w = |q: HllSide| G * q.h - 0.5 * (q.un * q.un + q.ut * q.ut);
            let psi = |q: HllSide| 0.5 * G * q.h * q.h * q.un;
            (w(r) - w(l)) * f.h + (r.un - l.un) * f.hu + (r.ut - l.ut) * f.hv - (psi(r) - psi(l))
        };
        let mut seed = 0x2545_f491_4f6c_dd1d;
        for _ in 0..200_000 {
            let mut r = || random(&mut seed);
            let h = 0.1 + 20.0 * r();
            let c = (G * h).sqrt();
            let froude = 2.0 * (r() - 0.5);
            // jumps from 1e-3 of the state to a third of it
            let size = 10f64.powf(-3.0 * r()) / 3.0;
            let (dh, du, dt) = (
                h * size * (r() - 0.5),
                c * size * (r() - 0.5),
                c * (r() - 0.5),
            );
            let l = side(h - dh, froude * c - du, -dt);
            let r = side(h + dh, froude * c + du, dt);
            let f = low_froude_flux_face_aligned(l, r, 0.0, false, G, H_MIN);
            let production = rate(l, r, f);
            assert!(
                production <= 1e-12 * h * c * c * c,
                "Fr {froude:.3}: energy made at {production:e} ({l:?}, {r:?})"
            );
        }
        // A shear of 0.2 m/s across a stream of 0.1 m/s, 30 m deep
        let (l, r) = (side(30.0, 0.1, -0.1), side(30.0, 0.1, 0.1));
        let low = rate(
            l,
            r,
            low_froude_flux_face_aligned(l, r, 0.0, false, G, H_MIN),
        );
        let hll = rate(l, r, hll_flux_face_aligned(l, r, G, H_MIN));
        let c = (G * 30.0_f64).sqrt();
        assert!((low + 0.5 * 30.0 * 0.1 * 0.04).abs() < 1e-10, "{low}");
        assert!((hll / low - c / 0.1).abs() < 1.0, "HLL's {hll}, {low}");
    }
}
