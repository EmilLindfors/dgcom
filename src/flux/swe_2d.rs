//! 2D Riemann solvers for shallow water equations: HLL and HLLC.
//!
//! They work in face-aligned coordinates: the caller (the split-form kernel)
//! rotates the states in, and the flux back out.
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

/// One side of a face for [`hll_flux_face_aligned_headed`], in face-aligned
/// components: depth, normal and tangential momentum, and the velocities the
/// wave speeds and fluxes use (zero on a side at or below `h_min`; the
/// momenta still enter the dissipation term).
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

/// The HLL flux in face-aligned components (mass, normal and tangential
/// momentum), from sides whose velocities are already known.
///
/// Generic over [`Lane`] (the scalar, batched and GPU kernels share it): its
/// branches are selects. Both sides at or below `h_min` give zero; else the
/// left flux where `s_l ≥ 0`, the right where `s_r ≤ 0`, the star flux
/// between.
///
/// Given a head, the star region's mass flux, given a head,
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
/// dry side gives none of what it does not have. The head leaves momentum
/// and the one-sided fluxes of a supercritical face unchanged.
///
/// Between two wet nodes of bed-only subcells (`low_froude`), split each
/// momentum jump into
/// `h_c Δu` over the depth common to both sides `h_c = min(h_l, h_r)`
/// and the excess water's momentum. Scale only the former by
/// `min(1, max(|u_l|, |u_r|) / √(g h_c))`. For equal depths this changes
/// the leading viscosity on velocity from ½ c Δx to ½ |u| Δx. The depth
/// jump still carries its momentum at the HLL rate, so a uniform velocity
/// sees the original flux. Keep full HLL at a dry front.
#[inline(always)]
pub(crate) fn hll_flux_face_aligned_headed<T: Lane>(
    l: HllSide<T>,
    r: HllSide<T>,
    head: Option<T>,
    low_froude: T::Mask,
    g: f64,
    h_min: f64,
) -> SWEState2D<T> {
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

    // Physical fluxes in rotated coordinates
    let half_g = h_l.constant(0.5 * g);
    let (f_l, f_r) = (l.flux(half_g), r.flux(half_g));

    // HLL flux in rotated coordinates
    let inv_ds = h_l.constant(1.0) / (s_r - s_l);
    let s_lr = s_l * s_r;
    let star_h = inv_ds * (s_r * f_l.h - s_l * f_r.h + s_lr * (h_r - h_l));
    let star_h = if let Some(head) = head {
        let from_left = inv_ds * (s_r * f_l.h - s_lr * h_l);
        let from_right = inv_ds * (s_lr * h_r - s_l * f_r.h);
        (star_h + inv_ds * (s_lr * head))
            .max(from_right)
            .min(from_left)
    } else {
        star_h
    };
    let (mut dhun, mut dhut) = (r.hun - l.hun, r.hut - l.hut);
    if T::any(low_froude) {
        let speed = (l.un * l.un + l.ut * l.ut)
            .max(r.un * r.un + r.ut * r.ut)
            .sqrt();
        let common = h_l.min(h_r);
        let wet = low_froude & common.greater_than(h_min_v);
        let one = h_l.constant(1.0);
        let c = T::select(wet, c_l.min(c_r), one);
        let reduction = T::select(wet, (one - speed / c).max(zero) * common, zero);
        dhun = dhun - reduction * (r.un - l.un);
        dhut = dhut - reduction * (r.ut - l.ut);
    }
    let star = SWEState2D {
        h: star_h,
        hu: inv_ds * (s_r * f_l.hu - s_l * f_r.hu + s_lr * dhun),
        hv: inv_ds * (s_r * f_l.hv - s_l * f_r.hv + s_lr * dhut),
    };
    let (from_l, from_r) = (s_l.at_least(zero), s_r.at_most(zero));
    let pick = |f_l: T, f_r: T, star: T| {
        T::select(
            dry,
            zero,
            T::select(from_l, f_l, T::select(from_r, f_r, star)),
        )
    };
    SWEState2D {
        h: pick(f_l.h, f_r.h, star.h),
        hu: pick(f_l.hu, f_r.hu, star.hu),
        hv: pick(f_l.hv, f_r.hv, star.hv),
    }
}

/// [`hll_flux_face_aligned_headed`] with the contact wave that HLL's two
/// waves leave out (HLLC; Toro, Spruce & Speares 1994, Toro 2009 §10.4):
/// the tangential velocity is carried by the water,
///
/// ```text
///     F_hut = F_h ut↑,   ut↑ of the side that F_h comes from,
/// ```
///
/// where HLL damps its jump at the speed of the surface waves. HLL's
/// `−½ √(gh) h Δut` is a viscosity of `½ √(gh) Δx` on a shear that no
/// surface wave is part of: 10³ m²/s at 30 m over 100 m. Here it is
/// `−½ |F_h| Δut`, zero about rest, and the rate of the energy
/// `½ h |u|² + ½ g h²` it gives, `−½ |F_h| Δut²`, is not positive for any
/// mass flux. The mass flux and the normal momentum are HLL's to the bit, and
/// with them the positivity of the depths and lake at rest; so is the whole
/// flux of a supercritical face, but for round-off.
///
/// For the faces between elements. The subcells of a shore element keep HLL:
/// their nodes' differences are first order, and with the limited slopes a
/// stratified shore grows at rest without its damping
/// (`notes/2d-numerics.md`, "The shear at the element faces").
#[inline(always)]
pub(crate) fn hllc_flux_face_aligned_headed<T: Lane>(
    l: HllSide<T>,
    r: HllSide<T>,
    head: Option<T>,
    g: f64,
    h_min: f64,
) -> SWEState2D<T> {
    let hll = hll_flux_face_aligned_headed(l, r, head, l.h.none(), g, h_min);
    let from_left = hll.h.at_least(l.h.constant(0.0));
    SWEState2D {
        hv: hll.h * T::select(from_left, l.ut, r.ut),
        ..hll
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

#[cfg(test)]
mod tests {
    use super::*;

    const G: f64 = 10.0;
    const H_MIN: f64 = 1e-6;
    const TOL: f64 = 1e-10;

    /// The side of a face along `normal` with the state `q`.
    fn side_of(q: &SWEState2D, (nx, ny): (f64, f64)) -> HllSide {
        let (hun, hut) = (q.hu * nx + q.hv * ny, -q.hu * ny + q.hv * nx);
        let (un, ut) = if q.h > H_MIN {
            (hun / q.h, hut / q.h)
        } else {
            (0.0, 0.0)
        };
        HllSide {
            h: q.h,
            hun,
            hut,
            un,
            ut,
        }
    }

    /// The HLL and HLLC fluxes `F*·n` in physical components.
    fn fluxes(q_l: &SWEState2D, q_r: &SWEState2D, normal: (f64, f64)) -> [SWEState2D; 2] {
        let (l, r) = (side_of(q_l, normal), side_of(q_r, normal));
        [
            hll_flux_face_aligned_headed(l, r, None, false, G, H_MIN),
            hllc_flux_face_aligned_headed(l, r, None, G, H_MIN),
        ]
        .map(|f| rotate_from_normal(&f, normal.0, normal.1))
    }

    fn assert_near(a: &SWEState2D, b: [f64; 3]) {
        for (a, b) in [a.h, a.hu, a.hv].into_iter().zip(b) {
            assert!((a - b).abs() < TOL, "{a} for {b}");
        }
    }

    /// Between equal states the flux is the physical one, `F·n`.
    #[test]
    fn a_continuous_state_gives_the_physical_flux() {
        // h = 2, u = 3, v = 1: F_x = [hu, hu² + gh²/2, huv], F_y = [hv, huv, hv² + gh²/2]
        let q = SWEState2D::from_primitives(2.0, 3.0, 1.0);
        let (fx, fy) = ([6.0, 38.0, 6.0], [2.0, 6.0, 22.0]);
        for normal in [(1.0, 0.0), (0.0, 1.0), (0.6, 0.8), (-0.8, 0.6)] {
            let expected = std::array::from_fn(|i| normal.0 * fx[i] + normal.1 * fy[i]);
            for flux in fluxes(&q, &q, normal) {
                assert_near(&flux, expected);
            }
        }
        // Still water: the pressure alone; a flow along the face: no mass
        for (q, expected) in [
            (SWEState2D::new(2.0, 0.0, 0.0), [0.0, 20.0, 0.0]),
            (SWEState2D::from_primitives(1.0, 0.0, 2.0), [0.0, 5.0, 0.0]),
        ] {
            for flux in fluxes(&q, &q, (1.0, 0.0)) {
                assert_near(&flux, expected);
            }
        }
    }

    /// A dam break sends water and momentum to the low side, and two dry
    /// sides exchange nothing.
    #[test]
    fn a_dam_break_flows_to_the_low_side() {
        let (high, low) = (
            SWEState2D::new(2.0, 0.0, 0.0),
            SWEState2D::new(0.5, 0.0, 0.0),
        );
        for normal in [(1.0, 0.0), (0.6, 0.8)] {
            for flux in fluxes(&high, &low, normal) {
                assert!(flux.h > 0.0);
                assert!(flux.hu * normal.0 + flux.hv * normal.1 > 0.0);
            }
        }
        let dry = SWEState2D::new(0.0, 0.0, 0.0);
        for flux in fluxes(&dry, &dry, (1.0, 0.0)) {
            assert_near(&flux, [0.0; 3]);
        }
    }

    /// What leaves one element enters its neighbour (opposite normals).
    #[test]
    fn the_two_sides_of_a_face_see_opposite_fluxes() {
        let q_l = SWEState2D::from_primitives(2.0, 1.0, 0.5);
        let q_r = SWEState2D::from_primitives(1.5, 0.8, 0.3);
        for (nx, ny) in [(1.0, 0.0), (0.6, 0.8)] {
            let out = fluxes(&q_l, &q_r, (nx, ny));
            let into = fluxes(&q_r, &q_l, (-nx, -ny));
            for (a, b) in out.iter().zip(into) {
                assert_near(a, [-b.h, -b.hu, -b.hv]);
            }
        }
    }

    /// The HLLC flux has HLL's mass    /// The HLLC flux has HLL's mass and normal momentum to the bit, is HLL
    /// where the flow is fast, a side is dry or there is no shear, and gives
    /// the energy `−½ |F_h| Δut²` for a shear: it dissipates for either sign
    /// of the mass flux, with a head too, and nothing at rest, where HLL's
    /// rate is that of the surface waves.
    #[test]
    fn the_hllc_flux_carries_the_shear_with_the_water() {
        let side = |h: f64, un: f64, ut: f64| HllSide {
            h,
            hun: h * un,
            hut: h * ut,
            un,
            ut,
        };
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut random = |lo: f64, hi: f64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            lo + (hi - lo) * (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let energy = |l: &HllSide, r: &HllSide, f: &SWEState2D| {
            (r.ut - l.ut) * f.hv - 0.5 * (r.ut * r.ut - l.ut * l.ut) * f.h
        };
        for sample in 0..20_000 {
            let (h_l, h_r) = (random(0.01, 40.0), random(0.01, 40.0));
            let l = side(h_l, random(-2.0, 2.0), random(-2.0, 2.0));
            let r = side(h_r, random(-2.0, 2.0), random(-2.0, 2.0));
            let head = (sample % 2 == 1).then_some(random(-1.0, 1.0));
            let hll = hll_flux_face_aligned_headed(l, r, head, false, G, H_MIN);
            let flux = hllc_flux_face_aligned_headed(l, r, head, G, H_MIN);
            assert_eq!([flux.h, flux.hu], [hll.h, hll.hu]);
            let rate = energy(&l, &r, &flux);
            let expected = -0.5 * flux.h.abs() * (r.ut - l.ut).powi(2);
            assert!(
                (rate - expected).abs() < 1e-12 * (1.0 + flux.h.abs()),
                "{l:?} {r:?}: {rate} for {expected}"
            );
        }
        let near = |a: SWEState2D, b: SWEState2D| (a.hv - b.hv).abs() < 1e-12 * (1.0 + b.hv.abs());
        for (l, r) in [
            // Supercritical, either way
            (side(1.0, 9.0, 1.0), side(1.2, 8.0, -2.0)),
            (side(1.0, -8.0, 1.0), side(1.2, -9.0, -2.0)),
            // A dry side, both dry
            (side(2.0, 0.5, 1.5), side(0.0, 0.0, 0.0)),
            (side(0.0, 0.0, 0.0), side(2.0, 0.5, 1.5)),
            (side(0.0, 0.0, 0.0), side(0.0, 0.0, 0.0)),
            // No shear
            (side(2.0, 0.5, 1.5), side(3.0, -0.2, 1.5)),
        ] {
            let hll = hll_flux_face_aligned_headed(l, r, None, false, G, H_MIN);
            let flux = hllc_flux_face_aligned_headed(l, r, None, G, H_MIN);
            assert!(near(flux, hll), "{l:?} {r:?}: {flux:?}, HLL {hll:?}");
        }
        // A shear at rest: nothing, where HLL takes ½ √(gh) h Δut
        let (l, r) = (side(10.0, 0.0, 1.0), side(10.0, 0.0, -1.0));
        let hll = hll_flux_face_aligned_headed(l, r, None, false, G, H_MIN);
        let flux = hllc_flux_face_aligned_headed(l, r, None, G, H_MIN);
        assert_eq!(flux.hv, 0.0);
        assert!((hll.hv - 10.0 * (G * 10.0).sqrt()).abs() < 1e-10);
    }

    #[test]
    fn low_froude_hll_only_reduces_the_common_velocity_jump() {
        let side = |h, un, ut| HllSide {
            h,
            hun: h * un,
            hut: h * ut,
            un,
            ut,
        };
        let flux = |a, b, head, low| hll_flux_face_aligned_headed(a, b, head, low, G, H_MIN);
        // c = 10 m/s, speed = 1 m/s. A transverse shear and two
        // approaching streams both keep a tenth of the HLL jump.
        let l = side(10.0, 0.0, 1.0);
        let r = side(10.0, 0.0, -1.0);
        for head in [None, Some(0.25), Some(-20.0)] {
            let full = flux(l, r, head, false);
            let low = flux(l, r, head, true);
            assert_eq!(low.h, full.h);
            assert_eq!(low.hu, full.hu);
            assert!((full.hv - 100.0).abs() < TOL);
            assert!((low.hv - 10.0).abs() < TOL);
        }
        let normal = flux(side(10.0, 1.0, 0.0), side(10.0, -1.0, 0.0), None, true);
        assert!((normal.hu - (500.0 + 10.0 + 10.0)).abs() < TOL);

        // No change across a depth step at constant velocity, at a dry
        // front, or when the speed exceeds the smaller wave speed.
        for r in [
            side(2.0, 0.0, 1.0),
            side(0.0, 0.0, 0.0),
            side(2.0, 0.0, 5.0),
        ] {
            for (a, b) in [(l, r), (r, l)] {
                let full = flux(a, b, None, false);
                let low = flux(a, b, None, true);
                assert_eq!([low.h, low.hu, low.hv], [full.h, full.hu, full.hv]);
            }
        }
    }
}
