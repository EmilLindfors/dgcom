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
//! The values are written between barotropic passes and read within one:
//! relaxed atomics, so that neither side takes a lock.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::mesh::Mesh2D;
use crate::operators::DGOperators2D;
use crate::solver::rhs::subcells::subcell_interfaces;

/// The head `π` (m) of every interior face node, from each element to its
/// neighbour, and of every subcell interface, from its first node to its
/// second (see the module docs). The 2D kernel reads a face's head from the
/// slots of its left element, so that both sides exchange one flux.
#[derive(Debug)]
pub struct MassFluxHead {
    n_face_nodes: usize,
    /// `[element][face][face node]`, the bits of an `f64`
    faces: Vec<AtomicU64>,
    /// Subcell interfaces per element
    /// ([`crate::solver::rhs::subcells::subcell_interfaces`])
    n_interfaces: usize,
    /// `[element][interface]` in the subcells' numbering
    /// ([`crate::solver::rhs::subcells::subcell_slot`])
    subcells: Vec<AtomicU64>,
}

impl MassFluxHead {
    /// No head anywhere, on `mesh` with `ops`' nodes.
    pub fn new(mesh: &Mesh2D, ops: &DGOperators2D) -> Self {
        let zeros = |n: usize| (0..n).map(|_| AtomicU64::new(0.0_f64.to_bits())).collect();
        let n_interfaces = subcell_interfaces(ops.n_1d);
        Self {
            n_face_nodes: ops.n_face_nodes,
            faces: zeros(mesh.n_elements * 4 * ops.n_face_nodes),
            n_interfaces,
            subcells: zeros(mesh.n_elements * n_interfaces),
        }
    }

    /// The head across subcell interface `slot` of `element`, from its first
    /// node to its second.
    #[inline]
    pub fn subcell(&self, element: usize, slot: usize) -> f64 {
        let slot = element * self.n_interfaces + slot;
        f64::from_bits(self.subcells[slot].load(Ordering::Relaxed))
    }

    /// Set [`Self::subcell`].
    #[inline]
    pub fn set_subcell(&self, element: usize, slot: usize, head: f64) {
        let slot = element * self.n_interfaces + slot;
        self.subcells[slot].store(head.to_bits(), Ordering::Relaxed);
    }

    /// No head on the subcell interfaces of `element`.
    pub fn clear_subcells(&self, element: usize) {
        let first = element * self.n_interfaces;
        for slot in &self.subcells[first..first + self.n_interfaces] {
            slot.store(0.0_f64.to_bits(), Ordering::Relaxed);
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
