//! The head of the barotropic mass flux in a 3D model: the pressure that the
//! depths of the 2D kernel do not hold.
//!
//! The 2D wet/dry kernel's interface flux (HLL on hydrostatically
//! reconstructed sides, [`crate::solver::rhs::hydrostatic_hll`]) is, about
//! rest, the central flux less a dissipation on the jump of the depths,
//!
//! ```text
//!     F̂_h = ½ (h u·n)_a + ½ (h u·n)_b − ½ c (h*_b − h*_a),   c = √(g h*),
//! ```
//!
//! and in a 2D run that jump is the jump of all the pressure there is,
//! `g δη`: the dissipation takes `½ g c δη²` out of the energy at every
//! interface node. In a 3D model the layers move with shares `Δσ_l F̂_h` of
//! the same flux, and the water they carry is stratified. A flux `F` from
//! column a to column b that no velocity carries changes the pseudo-energy
//! of the layers' scheme about its reference
//! ([`crate::solver::rhs::baroclinic`], "About a reference") at the rate
//!
//! ```text
//!     dE/dt = ρ₀ g w F (δη + π),   π = (1/ρ₀) Σ_l Δσ_l Δp_l ,
//! ```
//!
//! `w` the interface's weight and `Δp_l` the baroclinic pressure difference
//! (per `g`) of the two columns at level `l`, the one the force takes
//! there: the first term is the free surface's potential energy, the second
//! the work of lifting the stratified columns (the exchange identity of the
//! reference's advection and the pressure gradient, which is linear in the
//! transport and so holds for this part of it too). With the 2D kernel's
//! dissipation, `F = −½ c δη`, the rate is `−½ ρ₀ g w c δη (δη + π)`: no
//! square. Where the baroclinic pressure and the free surface answer each
//! other, as in an internal wave (`δη ≈ −π`), its sign is free, and over a
//! cliff with the pairs at equal heights the rest state grows on it (the
//! mode of P1.3, `docs/stratified-rest-over-steep-beds.md`).
//!
//! `π` is the head: the depth mean of the baroclinic pressure difference
//! across the interface, in metres of water. The 3D model's pressure
//! gradient writes it here at the slow state of every step
//! ([`crate::solver::rhs::compute_pressure_gradient`]), and the barotropic
//! pass's kernel dissipates the jump of the whole depth-mean pressure,
//!
//! ```text
//!     F̂_h = central − ½ c (δh* + π)   ⇒   dE/dt = −½ ρ₀ g w c (δη + π)² ≤ 0
//! ```
//!
//! ([`crate::solver::rhs::hydrostatic_hll_headed`], which keeps the flux
//! within the range of HLL's two one-sided fluxes, so that the depths stay
//! positive under the same step). At rest in the reference `π = 0` and the
//! flux is the 2D kernel's.
//!
//! # Where the head is taken
//!
//! At the faces of the elements that move their layers by the pairs, where
//! the two sides are two columns at one place and `π` is the jump of their
//! depth-mean pressures at equal heights. A shore element's own subcell
//! interfaces get none: the pressure differences there are taken along the
//! levels between columns of different depths, exact for the reference and
//! no more, and a head made of them moved water that is not the reference (a
//! seiche at half the reference's stratification over the Frøya 2926 patch
//! left its range by 1.2e-2 °C after two hours with it and by 4.4e-5 °C
//! without, with the tracer limiter; at rest it lowered the pseudo-energy
//! after 200 h by under 0.3 %: `notes/geometry-mesh.md`, 2026-12-07).
//!
//! Nor does a face between two shore elements (2026-12-10). Each face's own
//! term keeps its sign with a head, but the shore elements' interfaces
//! inside dissipate the free surface's jump alone, `−½ c Δη`, with the rate
//! `−½ ρ₀ g w c Δη (Δη + 𝒫/ρ₀)`, which has none: it is harmless while the
//! `Δη` it works on is free to fall to zero, and the head at the two
//! elements' common face holds the surfaces of their columns apart by `−π`
//! for as long as their densities differ. On the Frøya coastline mesh at
//! rest that grew: around two shore elements that share a 32 m column beside
//! dry nodes and 60 to 90 m columns (a 1.5 km patch of 104 elements, seeded
//! at 1e-6), the largest speed went from 3.5e-7 m/s at 59 h to 1.7e-5 at
//! 112 h and 6.8e-5 at 135 h, at that column, with the head at every face;
//! with none between two shore elements it was 1.7e-7 m/s at 120 h and
//! falling, the same to three digits as with no head at any face of a shore
//! element; with none between a shore element and a fully wet one, and the
//! head kept between two shore elements, it grew as before
//! (`notes/geometry-mesh.md`, 2026-12-10). So the water of the shore
//! elements exchanges among them as in a model without a head, and the head
//! is where an element with pairs stands on at least one side.
//!
//! That reading is from the measurements and is not derived. The growth is
//! the space scheme's: SSP-RK(4,3) stages in 18 s steps (the runs') showed
//! it, 9 s steps showed it faster with SSP-RK3 too, and SSP-RK3 in 18 s
//! steps damped it, so a gate of it takes SSP-RK(4,3)
//! (`two_shore_elements_side_by_side_hold_at_rest_at_equal_heights`).
//!
//! The values are written between barotropic passes and read within one:
//! relaxed atomics, so that neither side takes a lock.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::mesh::Mesh2D;
use crate::operators::DGOperators2D;

/// The head `π` (m) of every interior face node, from each element to its
/// neighbour (see the module docs). The 2D kernel reads a face's head from
/// the slots of its left element, so that both sides exchange one flux.
#[derive(Debug)]
pub struct MassFluxHead {
    n_face_nodes: usize,
    /// `[element][face][face node]`, the bits of an `f64`
    faces: Vec<AtomicU64>,
}

impl MassFluxHead {
    /// No head anywhere, on `mesh` with `ops`' nodes.
    pub fn new(mesh: &Mesh2D, ops: &DGOperators2D) -> Self {
        Self {
            n_face_nodes: ops.n_face_nodes,
            faces: (0..mesh.n_elements * 4 * ops.n_face_nodes)
                .map(|_| AtomicU64::new(0.0_f64.to_bits()))
                .collect(),
        }
    }

    /// The head from face node `fi` of `face` of `element` to the node
    /// across it.
    #[inline]
    pub fn face(&self, element: usize, face: usize, fi: usize) -> f64 {
        let slot = (element * 4 + face) * self.n_face_nodes + fi;
        f64::from_bits(self.faces[slot].load(Ordering::Relaxed))
    }

    /// Set [`Self::face`].
    #[inline]
    pub fn set_face(&self, element: usize, face: usize, fi: usize, head: f64) {
        let slot = (element * 4 + face) * self.n_face_nodes + fi;
        self.faces[slot].store(head.to_bits(), Ordering::Relaxed);
    }
}
