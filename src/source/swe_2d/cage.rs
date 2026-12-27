//! Drag of fish-farm net cages as a porous momentum sink (2D form).
//!
//! A net cage is a porous region over its footprint, down to the bottom of
//! the net. Per unit volume the netting removes momentum at
//!
//! ```text
//! S = −½ C_d a |u| u,
//! ```
//!
//! with C_d the drag coefficient of the netting per net area and a the net
//! area per unit cage volume (review in Klebert et al. 2013, Ocean Eng. 58).
//! C_d depends on the solidity S_n of the netting (Løland 1991):
//!
//! ```text
//! C_d = 0.04 + c |cos α|,   c = −0.04 + 0.33 S_n + 6.54 S_n² − 4.88 S_n³,
//! ```
//!
//! α the angle between the flow and the net's normal. Fouling raises S_n, so
//! it is a per-cage parameter.
//!
//! # The still net
//!
//! A pen's net ([`NetBuild`]) is a wall of radius R and depth D and a cone
//! C deep under it. The current crosses the wall twice, each time through
//! 2R·D, and the cone through half of 2R·C; the tangential 0.04 acts on all
//! of its netting, `A = 2πRD + πR√(R² + C²)`. In a uniform current U the
//! still net's drag is
//!
//! ```text
//! F₀ = ½ρU² [4 c R d + 0.04 A],   d = D + C/2:
//! ```
//!
//! a net that crosses the current alike down to `d`
//! ([`NetCage::drag_depth`]). The sinker tube's own drag (3 % of a 160 m
//! pen's) is left out.
//!
//! # The net in a current
//!
//! The current lifts the net's bottom, held down by the sinker's weight W
//! (in water). Take the netting for a panel of height d hinged at the
//! collar, θ from the vertical, with W at its lower edge. Its drag per area
//! falls with cos θ (Løland's law for the netting the flow crosses) as its
//! area per metre of depth grows with 1/cos θ, so **the drag per metre of
//! depth stays the still net's, and what the current changes is how deep
//! the net reaches**, `d cos θ`. The moments about the collar give θ,
//!
//! ```text
//! F₀ cos²θ d/2 = W sin θ d   →   cos θ = √(2 / (1 + √(1 + Λ²))),   Λ = F₀/W,
//! ```
//!
//! so `Λ = gU²` with the build's own `g` ([`NetCage::give`], s²/m²). The
//! tangential part does not fall: the same netting hangs in less depth, so
//! its share per metre grows with 1/cos θ.
//!
//! A net is no plank: it bellies and its cone folds up. A cable net under
//! the same loads, relaxed to equilibrium (`scripts/blender/net_motion.py`),
//! does keep its drag per metre of depth down to its lifted bottom, and
//! tilts as the panel would under 1.5 times its drag, `Λ = 1.5 F₀/W`
//! ([`HINGE`]). With that one number the formula is within 4 % RMS (10 % at
//! most) of the cable net's drag for eleven builds (sinkers of 20 to 100
//! kg/m, solidity 0.15 to 0.4, walls of 10 to 35 m, cones of 2 to 20 m, a
//! pen of 90 m) up to 1 m/s, where the still shape's is up to 2.7 times it
//! (`notes/farm.md`, "The nets' drag in a current").
//!
//! Each column takes the U² of its own current, its mean over the still
//! net's depth. In currents that turn by 60° over the net, fall by a fifth
//! behind its front or fall from 1.4 of their mean at the surface to 0.6 at
//! the net's bottom, the drag then stays within 8 % of the cable net's to
//! 0.6 m/s (15 % at 1 m/s); with twice that shear it is 10 to 20 % too large.
//!
//! # Depth-integrated form
//!
//! Integrating S over the depth the net reaches gives the sink of the
//! depth-integrated momentum,
//!
//! ```text
//! ∂(hu)/∂t = −Λ hu,   Λ = ½ (c a + 0.04 a_t/cos θ) |u| min(d cos θ, h)/h,
//! ```
//!
//! with `a = 4/(πR)` the net area the flow crosses per cage volume and
//! `a_t = A/(πR² d)` the netting's own. It is a linear damping like the bottom friction ([`super::BottomFriction2D`]),
//! applied point-implicitly in every RK stage
//! (`SWEPhysics2DBuilder::with_cage_drag`): Λ is large in shallow water and
//! must not limit Δt. It only touches the momentum, so mass conservation and
//! the lake at rest are unchanged.
//!
//! # Cages smaller than an element
//!
//! A cage (40–60 m across) is comparable to or smaller than an element. A
//! node is not switched on or off: its Λ is weighted by the share φᵢ of its
//! area inside the footprint. The area of GLL node i is its subcell in
//! reference space, `[ξᵢ, ξᵢ₊₁]²` with `ξᵢ₊₁ − ξᵢ = wᵢ` (the subcells of the
//! `WetDry` formulation), mapped to the element, and
//!
//! ```text
//! φᵢ = |subcellᵢ ∩ footprint| / (wᵢ Jᵢ),
//! ```
//!
//! so that `Σᵢ wᵢ Jᵢ φᵢ` is exactly the footprint area and the integrated drag
//! in a uniform current is that of the cage, wherever the cage sits in the
//! mesh. On a parallelogram wᵢJᵢ is the subcell area and φᵢ ∈ [0, 1]; on a
//! general quadrilateral φᵢ can exceed 1 by the (small) difference.
//!
//! # The net as a wall (pen scale)
//!
//! Spread over the footprint, the drag slows the whole cage's water alike:
//! right where the cage is a few elements, wrong where the mesh resolves the
//! water inside it, for the netting is a wall around it. At pen scale the
//! drag sits on a band of width δ astride the net instead
//! ([`Footprint::Ring`], [`NetCage::circular_wall`]), with `a = 1/δ`
//! (the net's area per unit band volume). `|u| |cos α| = |u·n̂|`, n̂ the
//! net's normal, so each node of the band carries its own (the radial
//! direction at the node, [`CageNode::normal`]) and damps at
//!
//! ```text
//! Λ = ½ φ (c a |u·n̂| + 0.04 a_t/cos θ |u|) min(d cos θ, h)/h,
//! ```
//!
//! still a scalar rate along u: Løland's drag, panel by panel. In a uniform
//! current the ring's total is the footprint form's, `∮ c |cos φ| R dφ =
//! 4 c R` per metre of depth.
//!
//! The intersection area comes from adaptive bisection on the footprint's
//! signed distance: a rectangle whose image lies wholly inside or outside
//! counts with its exact area (J of the bilinear map is linear in r and s, so
//! the midpoint rule is exact), and only rectangles the footprint boundary
//! crosses are split, until they are smaller than 10⁻³ of the footprint,
//! where 4 × 4 samples decide.

use crate::mesh::{Footprint, Mesh2D};
use crate::operators::{DGOperators2D, bilinear_jacobian};
use crate::types::ElementIndex;

use super::RHO_WATER;

/// Løland's (1991) drag coefficient of netting per net area at any angle to
/// the flow: its part along the netting.
const TANGENTIAL: f64 = 0.04;
/// `Λ = HINGE · F₀/W` of the module docs' panel, from the cable net's drag.
const HINGE: f64 = 1.5;
/// Gravity (m/s²), on the sinker.
const GRAVITY: f64 = 9.81;

/// Løland (1991) drag coefficient of a net panel per net area, at solidity
/// `solidity` ∈ [0, 1) and angle `angle` (rad) between the flow and the panel
/// normal.
pub fn loland_drag_coefficient(solidity: f64, angle: f64) -> f64 {
    let s = solidity;
    TANGENTIAL + (-TANGENTIAL + 0.33 * s + 6.54 * s * s - 4.88 * s * s * s) * angle.cos()
}

/// cos θ of a net's tilt (module docs), the share of its still depth it
/// reaches, for [`NetCage::give`] `give` (s²/m²) in a current of mean square
/// speed `speed_squared` over the still net's depth.
#[inline]
pub fn net_reach(give: f64, speed_squared: f64) -> f64 {
    let load = give * speed_squared;
    (2.0 / (1.0 + (1.0 + load * load).sqrt())).sqrt()
}

/// How a pen's net is built and held down (module docs).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NetBuild {
    /// Depth of the wall's bottom below the surface (m)
    pub depth: f64,
    /// Depth of the cone's tip below the wall's bottom (m); 0: a flat bottom
    pub cone: f64,
    /// Solidity of the netting, the share of its area that is twine
    pub solidity: f64,
    /// The weight in water that holds the net down, the sinker tube's and
    /// the weight's under the cone, per metre of the net's circumference
    /// (kg/m); infinite: a net that keeps its still shape
    pub sinker: f64,
}

impl NetBuild {
    /// A flat-bottomed net of wall depth `depth` (m) and solidity `solidity`
    /// that keeps its still shape in any current.
    pub const fn stiff(depth: f64, solidity: f64) -> Self {
        Self {
            depth,
            cone: 0.0,
            solidity,
            sinker: f64::INFINITY,
        }
    }

    /// Panics unless every length and weight can be one.
    fn check(&self) {
        let length = |v: f64| v.is_finite() && v >= 0.0;
        assert!(
            length(self.depth) && length(self.cone) && self.sinker > 0.0,
            "a net has a depth, a cone and a weight to hold it, got {self:?}"
        );
    }

    /// The depth the still net crosses the current to as its wall does (m).
    fn drag_depth(&self) -> f64 {
        self.depth + 0.5 * self.cone
    }

    /// Løland's `c`, on the netting the flow crosses (his fit falls below
    /// zero under a solidity of 0.05, thinner than any net).
    fn crossing(&self) -> f64 {
        (loland_drag_coefficient(self.solidity, 0.0) - TANGENTIAL).max(0.0)
    }

    /// `0.04 A` of a net of radius `radius` (m²).
    fn tangential_area(&self, radius: f64) -> f64 {
        let slant = radius.hypot(self.cone);
        TANGENTIAL * std::f64::consts::PI * radius * (2.0 * self.depth + slant)
    }

    /// [`NetCage::give`] of a net of radius `radius` (m).
    fn give(&self, radius: f64) -> f64 {
        let area =
            4.0 * self.crossing() * radius * self.drag_depth() + self.tangential_area(radius);
        let weight = self.sinker * std::f64::consts::TAU * radius * GRAVITY;
        HINGE * 0.5 * RHO_WATER * area / weight
    }
}

/// One net cage: footprint, net depth and the netting's drag per length.
#[derive(Clone, Debug, PartialEq)]
pub struct NetCage {
    /// Horizontal footprint
    pub footprint: Footprint,
    /// Depth of the bottom of the still net's wall below the surface (m)
    pub net_depth: f64,
    /// Depth the still net's drag reaches (m): the wall's and half its
    /// cone's
    pub drag_depth: f64,
    /// c·a (1/m) of the netting the flow crosses, on the speed `|u|`; zero
    /// for a band
    pub drag_per_length: f64,
    /// c·a (1/m) on the speed across the net `|u·n̂|` (a band's, with n̂ its
    /// net normal: [`Self::circular_wall`]); zero for a footprint
    pub normal_drag_per_length: f64,
    /// 0.04·a_t (1/m) of all the still net's netting, on the speed `|u|`
    pub tangential_drag_per_length: f64,
    /// `g` of the net's tilt, `Λ = gU²` (s²/m², [`net_reach`]); zero for a
    /// net that keeps its still shape
    pub give: f64,
}

impl NetCage {
    /// A cage with the given footprint, net depth (m) and C_d·a (1/m), the
    /// same in every direction and in any current.
    ///
    /// # Panics
    /// If `net_depth` or `drag_per_length` is negative or not finite, or a
    /// polygon has fewer than three vertices.
    pub fn new(footprint: Footprint, net_depth: f64, drag_per_length: f64) -> Self {
        assert!(
            net_depth.is_finite() && net_depth >= 0.0,
            "net depth must be finite and non-negative, got {net_depth}"
        );
        assert!(
            drag_per_length.is_finite() && drag_per_length >= 0.0,
            "C_d·a must be finite and non-negative, got {drag_per_length}"
        );
        match &footprint {
            Footprint::Circle { radius, .. } => assert!(
                radius.is_finite() && *radius > 0.0,
                "cage radius must be positive, got {radius}"
            ),
            Footprint::Polygon(vertices) => assert!(
                vertices.len() >= 3,
                "a cage polygon needs at least three vertices"
            ),
            Footprint::Ring { radius, width, .. } => assert!(
                radius.is_finite() && width.is_finite() && *width > 0.0 && *width < 2.0 * radius,
                "a net band needs 0 < width < diameter, got radius {radius} and width {width}"
            ),
        }
        Self {
            footprint,
            net_depth,
            drag_depth: net_depth,
            drag_per_length,
            normal_drag_per_length: 0.0,
            tangential_drag_per_length: 0.0,
            give: 0.0,
        }
    }

    /// The same cage with `share` of its drag on the water (0: none). Its
    /// net hangs as it did.
    pub fn with_drag_share(mut self, share: f64) -> Self {
        self.drag_per_length *= share;
        self.normal_drag_per_length *= share;
        self.tangential_drag_per_length *= share;
        self
    }

    /// Circular cage of radius `radius` (m) with a net built as `net`, its
    /// drag over the footprint.
    ///
    /// The current crosses the net twice, each time through a projected area
    /// 2R·d, so a = 2·2R d/(πR² d) = 4/(πR). This counts the rear net at the
    /// full cage-mean velocity; the velocity reduction inside the cage comes
    /// from the model's own flow.
    pub fn circular(center: [f64; 2], radius: f64, net: NetBuild) -> Self {
        let area = std::f64::consts::PI * radius * radius;
        let crossing = net.crossing() * 4.0 * radius / area;
        Self {
            drag_per_length: crossing,
            ..Self::pen(Footprint::Circle { center, radius }, radius, net, area)
        }
    }

    /// Circular cage of radius `radius` (m) with a net built as `net`, its
    /// drag on a band `width` m wide astride the net (pen scale, the module
    /// docs): `a = 1/width`, by the angle to each node's net normal.
    pub fn circular_wall(center: [f64; 2], radius: f64, net: NetBuild, width: f64) -> Self {
        let ring = Footprint::Ring {
            center,
            radius,
            width,
        };
        let area = std::f64::consts::TAU * radius * width;
        Self {
            normal_drag_per_length: net.crossing() / width,
            ..Self::pen(ring, radius, net, area)
        }
    }

    /// The pen's cage on `footprint` of area `area` (m²), without the drag
    /// of the netting the flow crosses.
    fn pen(footprint: Footprint, radius: f64, net: NetBuild, area: f64) -> Self {
        net.check();
        let depth = net.drag_depth();
        let tangential = if depth > 0.0 {
            net.tangential_area(radius) / (area * depth)
        } else {
            0.0
        };
        Self {
            drag_depth: depth,
            tangential_drag_per_length: tangential,
            give: net.give(radius),
            ..Self::new(footprint, net.depth, 0.0)
        }
    }

    /// The still net's coefficients together (1/m), netting the flow
    /// crosses and along it; zero for a cage without a drag.
    pub fn still_drag_per_length(&self) -> f64 {
        self.drag_per_length + self.normal_drag_per_length + self.tangential_drag_per_length
    }
}

/// Cage drag at one node, in the global node numbering of
/// [`crate::solver::SWESolution2D`] (`k·n_nodes + i`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CageNode {
    /// Global node index
    pub node: usize,
    /// φ·½c·a (1/m), φ the node's share of the footprint (module docs), on
    /// the speed `|u|`
    pub coefficient: f64,
    /// φ·½·0.04·a_t (1/m) of the still net, on the speed `|u|`
    pub tangential: f64,
    /// φ·½c·a·n̂ (1/m), on the speed across the net, `|normal·u|` (a band's,
    /// n̂ the net's normal at the node; zero for a footprint, module docs)
    pub normal: [f64; 2],
    /// Depth the still net's drag reaches (m, [`NetCage::drag_depth`])
    pub drag_depth: f64,
    /// [`NetCage::give`] (s²/m²)
    pub give: f64,
}

impl CageNode {
    /// The damping rate (1/s) of the netting at this node where it hangs, at
    /// `reach` = cos θ of its still depth ([`net_reach`]), on the velocity
    /// `velocity` of speed `speed`.
    #[inline]
    pub fn rate(&self, reach: f64, [u, v]: [f64; 2], speed: f64) -> f64 {
        (self.coefficient + self.tangential / reach) * speed
            + (self.normal[0] * u + self.normal[1] * v).abs()
    }
}

/// Cage drag on a mesh: the nodes whose quadrature area overlaps a cage, with
/// their weighted drag coefficients (see the module docs). Sparse, sorted by
/// node; a node inside two overlapping cages appears twice.
#[derive(Clone, Debug, Default)]
pub struct CageDrag2D {
    nodes: Vec<CageNode>,
    n_total: usize,
}

/// Boundary rectangles are split until their reach is below this fraction of
/// the footprint's smaller bounding-box side
const RELATIVE_TOLERANCE: f64 = 1e-3;
/// At most this many bisections below a GLL subcell
const MAX_LEVEL: u32 = 20;
/// Samples per direction in a boundary leaf
const LEAF_SAMPLES: usize = 4;

impl CageDrag2D {
    /// Weight the drag of `cages` onto the nodes of `mesh` at the order of
    /// `ops`.
    pub fn new(mesh: &Mesh2D, ops: &DGOperators2D, cages: &[NetCage]) -> Self {
        let n_1d = ops.n_1d;
        // Subcell interfaces ξ₀ = −1, ξᵢ₊₁ = ξᵢ + wᵢ
        let mut xi = vec![-1.0; n_1d + 1];
        for i in 0..n_1d {
            xi[i + 1] = xi[i] + ops.weights_1d[i];
        }
        let boxes: Vec<_> = cages.iter().map(|c| c.footprint.bounding_box()).collect();

        let mut nodes = Vec::new();
        for k in ElementIndex::iter(mesh.n_elements) {
            let verts = mesh.element_vertices(k);
            let (lo, hi) = verts.iter().fold(
                ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]),
                |(lo, hi), &[x, y]| ([lo[0].min(x), lo[1].min(y)], [hi[0].max(x), hi[1].max(y)]),
            );
            for (cage, (clo, chi)) in cages.iter().zip(&boxes) {
                let overlaps =
                    lo[0] <= chi[0] && clo[0] <= hi[0] && lo[1] <= chi[1] && clo[1] <= hi[1];
                if !overlaps || cage.still_drag_per_length() == 0.0 {
                    continue;
                }
                for j in 0..n_1d {
                    for i in 0..n_1d {
                        let inside = footprint_area_in(
                            &verts,
                            [xi[i], xi[i + 1], xi[j], xi[j + 1]],
                            &cage.footprint,
                        );
                        let node_area = ops.weights_1d[i]
                            * ops.weights_1d[j]
                            * bilinear_jacobian(&verts, ops.nodes_1d[i], ops.nodes_1d[j]);
                        let phi = inside / node_area;
                        if phi > 0.0 {
                            let across = phi * 0.5 * cage.normal_drag_per_length;
                            let normal = if across > 0.0 {
                                let at = map(&verts, ops.nodes_1d[i], ops.nodes_1d[j]);
                                cage.footprint.normal_at(at).map(|n| across * n)
                            } else {
                                [0.0; 2]
                            };
                            nodes.push(CageNode {
                                node: k.as_usize() * ops.n_nodes + j * n_1d + i,
                                coefficient: phi * 0.5 * cage.drag_per_length,
                                tangential: phi * 0.5 * cage.tangential_drag_per_length,
                                normal,
                                drag_depth: cage.drag_depth,
                                give: cage.give,
                            });
                        }
                    }
                }
            }
        }
        // Stable: overlapping cages keep their input order at a node
        nodes.sort_by_key(|n| n.node);
        Self {
            nodes,
            n_total: mesh.n_elements * ops.n_nodes,
        }
    }

    /// The nodes with cage drag, sorted by node.
    pub fn nodes(&self) -> &[CageNode] {
        &self.nodes
    }

    /// Number of nodes of the mesh this was built for (`K·n_nodes`).
    pub fn n_total_nodes(&self) -> usize {
        self.n_total
    }

    /// Whether no node carries cage drag.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Index of the first entry at node `node` or after.
    pub(crate) fn first_at_or_after(&self, node: usize) -> usize {
        self.nodes.partition_point(|n| n.node < node)
    }

    /// Damping rate Λ (1/s, the module docs' depth-integrated form) of the
    /// entries of one node, at depth `h > 0` and velocity `velocity` of speed
    /// `speed`.
    #[inline]
    pub fn damping_rate(entries: &[CageNode], h: f64, velocity: [f64; 2], speed: f64) -> f64 {
        entries
            .iter()
            .map(|n| {
                let reach = net_reach(n.give, speed * speed);
                n.rate(reach, velocity, speed) * (reach * n.drag_depth).min(h) / h
            })
            .sum()
    }
}

/// Bilinear map of the quadrilateral `verts` at `(r, s)`.
fn map(verts: &[[f64; 2]; 4], r: f64, s: f64) -> [f64; 2] {
    let n = [
        0.25 * (1.0 - r) * (1.0 - s),
        0.25 * (1.0 + r) * (1.0 - s),
        0.25 * (1.0 + r) * (1.0 + s),
        0.25 * (1.0 - r) * (1.0 + s),
    ];
    let x = (0..4).map(|v| n[v] * verts[v][0]).sum();
    let y = (0..4).map(|v| n[v] * verts[v][1]).sum();
    [x, y]
}

/// Area inside `footprint` of the image of the reference rectangle
/// `[r0, r1] × [s0, s1]` under the bilinear map of `verts`.
fn footprint_area_in(verts: &[[f64; 2]; 4], rect: [f64; 4], footprint: &Footprint) -> f64 {
    let (lo, hi) = footprint.bounding_box();
    // The footprint's smallest extent: a ring's width, else its box's side
    let size = match footprint {
        Footprint::Ring { width, .. } => *width,
        _ => (hi[0] - lo[0]).min(hi[1] - lo[1]),
    };
    let tolerance = RELATIVE_TOLERANCE * size;
    inside_area(verts, rect, footprint, tolerance, MAX_LEVEL)
}

/// Area inside `footprint` of the image of `[r0, r1] × [s0, s1]`.
fn inside_area(
    verts: &[[f64; 2]; 4],
    [r0, r1, s0, s1]: [f64; 4],
    footprint: &Footprint,
    tolerance: f64,
    level: u32,
) -> f64 {
    let (rc, sc) = (0.5 * (r0 + r1), 0.5 * (s0 + s1));
    let center = map(verts, rc, sc);
    let distance = footprint.signed_distance(center);
    // The image lies in the convex hull of its mapped corners, so within the
    // largest corner distance of the mapped centre
    let reach = [(r0, s0), (r1, s0), (r1, s1), (r0, s1)]
        .into_iter()
        .map(|(r, s)| {
            let [x, y] = map(verts, r, s);
            (x - center[0]).hypot(y - center[1])
        })
        .fold(0.0, f64::max);
    // J is linear in (r, s): the midpoint rule gives the exact area
    let area = bilinear_jacobian(verts, rc, sc) * (r1 - r0) * (s1 - s0);
    if distance >= reach {
        0.0
    } else if distance <= -reach {
        area
    } else if level == 0 || reach < tolerance {
        // Boundary leaf: midpoint samples, weighted by J
        let (mut inside, mut total) = (0.0, 0.0);
        for b in 0..LEAF_SAMPLES {
            let s = s0 + (b as f64 + 0.5) / LEAF_SAMPLES as f64 * (s1 - s0);
            for a in 0..LEAF_SAMPLES {
                let r = r0 + (a as f64 + 0.5) / LEAF_SAMPLES as f64 * (r1 - r0);
                let jac = bilinear_jacobian(verts, r, s);
                total += jac;
                if footprint.contains(map(verts, r, s)) {
                    inside += jac;
                }
            }
        }
        area * inside / total
    } else {
        [(r0, rc), (rc, r1)]
            .into_iter()
            .flat_map(|(ra, rb)| [(s0, sc), (sc, s1)].map(|(sa, sb)| [ra, rb, sa, sb]))
            .map(|rect| inside_area(verts, rect, footprint, tolerance, level - 1))
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loland_coefficient_values() {
        // Open water and a typical clean net (S_n = 0.25)
        assert!((loland_drag_coefficient(0.0, 0.0) - 0.0).abs() < 1e-15);
        let cd = loland_drag_coefficient(0.25, 0.0);
        assert!((cd - 0.415).abs() < 1e-12, "{cd}");
        // Parallel to the flow only the skin friction term is left
        let parallel = loland_drag_coefficient(0.25, std::f64::consts::FRAC_PI_2);
        assert!((parallel - 0.04).abs() < 1e-12);
        // Fouling (higher solidity) raises the drag
        assert!(loland_drag_coefficient(0.4, 0.0) > cd);
    }

    #[test]
    fn circular_cage_drag_per_length() {
        let pi = std::f64::consts::PI;
        let cage = NetCage::circular([0.0, 0.0], 25.0, NetBuild::stiff(20.0, 0.25));
        assert!((cage.drag_per_length - 0.375 * 4.0 / (pi * 25.0)).abs() < 1e-15);
        assert_eq!((cage.drag_depth, cage.give), (20.0, 0.0));
        // The wall's 2πRD and the bottom's πR² of netting in πR²D of water
        let netting = 2.0 / 25.0 + 1.0 / 20.0;
        assert!((cage.tangential_drag_per_length - 0.04 * netting).abs() < 1e-15);
        // A cone: half its depth more, its slant for the bottom
        let cone = NetBuild {
            cone: 10.0,
            ..NetBuild::stiff(20.0, 0.25)
        };
        let cage = NetCage::circular([0.0, 0.0], 25.0, cone);
        assert_eq!((cage.net_depth, cage.drag_depth), (20.0, 25.0));
        let area = 2.0 * pi * 25.0 * 20.0 + pi * 25.0 * 725f64.sqrt();
        let netting = area / (pi * 625.0 * 25.0);
        assert!((cage.tangential_drag_per_length - 0.04 * netting).abs() < 1e-15);
        // A tenth of the drag hangs as the whole does
        let still = NetBuild {
            sinker: 60.0,
            ..cone
        };
        let whole = NetCage::circular([0.0, 0.0], 25.0, still);
        let tenth = whole.clone().with_drag_share(0.1);
        assert!(whole.give > 0.0 && tenth.give == whole.give);
        let ratio = tenth.still_drag_per_length() / whole.still_drag_per_length();
        assert!((ratio - 0.1).abs() < 1e-15);
        // Thinner than Løland's fit: no drag across it, and none the wrong way
        let thin = NetCage::circular([0.0, 0.0], 25.0, NetBuild::stiff(20.0, 0.01));
        assert_eq!(thin.drag_per_length, 0.0);
    }

    /// The tilt balances the drag's moment about the collar with the
    /// weight's: `Λ cos²θ = 2 sin θ`.
    #[test]
    fn a_nets_reach_balances_its_weight() {
        assert_eq!(net_reach(0.0, 4.0), 1.0);
        for give in [0.1, 1.0, 9.0, 400.0] {
            let reach = net_reach(give, 0.49);
            let sine = (1.0 - reach * reach).sqrt();
            let moment = give * 0.49 * reach * reach;
            assert!(
                (moment / (2.0 * sine) - 1.0).abs() < 1e-12,
                "{give}: {reach}"
            );
        }
    }

    /// The pen whose cable net gave [`HINGE`], in any depth of water: the
    /// rate over the footprint is the net's drag at every speed (the tilt's
    /// formula against `scripts/blender/net_motion.py`'s relaxed net, drag
    /// over `½ρU²` in m²).
    #[test]
    fn a_net_in_a_current_drags_as_the_cable_net() {
        let build = NetBuild {
            depth: 20.0,
            cone: 12.0,
            solidity: 0.25,
            sinker: 62.0,
        };
        let radius = 25.5;
        let cage = NetCage::circular([0.0, 0.0], radius, build);
        let entry = CageNode {
            node: 0,
            coefficient: 0.5 * cage.drag_per_length,
            tangential: 0.5 * cage.tangential_drag_per_length,
            normal: [0.0; 2],
            drag_depth: cage.drag_depth,
            give: cage.give,
        };
        let area = |u: f64, h: f64| {
            let rate = CageDrag2D::damping_rate(&[entry], h, [u, 0.0], u);
            2.0 * std::f64::consts::PI * radius * radius * h * rate / u
        };
        let net = [
            (0.1, 1235.0),
            (0.2, 1192.0),
            (0.3, 1131.0),
            (0.4, 1048.0),
            (0.5, 957.0),
            (0.6, 868.0),
            (0.7, 790.0),
            (0.8, 723.0),
            (1.0, 620.0),
        ];
        for (u, expect) in net {
            let drag = area(u, 60.0);
            assert!(
                (drag / expect - 1.0).abs() < 0.06,
                "{u} m/s: {drag:.0} for {expect}"
            );
            assert!((drag / area(u, 200.0) - 1.0).abs() < 1e-12);
        }
        // The still net's as it slows, and force ∝ U where the current lifts
        // it flat
        let still = 0.04 * std::f64::consts::PI * radius * (40.0 + radius.hypot(12.0))
            + 4.0 * 0.375 * radius * 26.0;
        assert!((area(1e-3, 60.0) / still - 1.0).abs() < 1e-6);
    }

    #[test]
    fn damping_rate_scales_with_the_wet_net_depth() {
        let entry = CageNode {
            node: 0,
            coefficient: 0.01,
            tangential: 0.0,
            normal: [0.0; 2],
            drag_depth: 20.0,
            give: 0.0,
        };
        let u = [1.2, -1.6];
        // Net shorter than the column: min(d, h)/h = 1/2
        assert!((CageDrag2D::damping_rate(&[entry], 40.0, u, 2.0) - 0.01).abs() < 1e-15);
        // Net longer than the column: the whole column is inside
        assert!((CageDrag2D::damping_rate(&[entry], 10.0, u, 2.0) - 0.02).abs() < 1e-15);
        // Two overlapping cages add
        assert!((CageDrag2D::damping_rate(&[entry, entry], 10.0, u, 2.0) - 0.04).abs() < 1e-15);
        // A band's node: the speed across the net, |n·u| = 0.6 · 2
        let band = CageNode {
            normal: [0.03, 0.0],
            ..entry
        };
        let rate = CageDrag2D::damping_rate(&[band], 40.0, u, 2.0);
        assert!((rate - 0.5 * (0.02 + 0.03 * 1.2)).abs() < 1e-15, "{rate}");
        // A net the current lifts reaches less deep, its netting the denser
        let given = CageNode {
            tangential: 0.002,
            give: 1.0,
            ..entry
        };
        let reach = net_reach(1.0, 4.0);
        assert!((0.5..0.8).contains(&reach), "{reach}");
        let lifted = CageDrag2D::damping_rate(&[given], 40.0, u, 2.0);
        let expect = 0.5 * (0.02 * reach + 0.004);
        assert!((lifted - expect).abs() < 1e-15, "{lifted} for {expect}");
        let reversed = CageDrag2D::damping_rate(&[band], 40.0, [-1.2, 1.6], 2.0);
        assert_eq!(rate, reversed);
    }

    /// A band's nodes carry the net's radial normal, scaled by φ·½c·a; a
    /// footprint's none.
    #[test]
    fn a_bands_nodes_carry_the_nets_normal() {
        let mesh = Mesh2D::uniform_rectangle(0.0, 120.0, 0.0, 120.0, 30, 30);
        let ops = DGOperators2D::new(2);
        let (centre, radius, width) = ([61.0, 58.5], 25.5, 3.0);
        let wall = NetCage::circular_wall(centre, radius, NetBuild::stiff(20.0, 0.25), width);
        let c = loland_drag_coefficient(0.25, 0.0) - 0.04;
        assert_eq!(wall.drag_per_length, 0.0);
        // The bottom's netting with the wall's 0.04/δ
        let tangential = 0.04 / width * (1.0 + radius / 40.0);
        assert!((wall.tangential_drag_per_length - tangential).abs() < 1e-15);
        assert!((wall.normal_drag_per_length - c / width).abs() < 1e-15);
        let drag = CageDrag2D::new(&mesh, &ops, std::slice::from_ref(&wall));
        assert!(!drag.is_empty());
        let n_1d = ops.n_1d;
        for entry in drag.nodes() {
            let (k, i) = (entry.node / ops.n_nodes, entry.node % ops.n_nodes);
            let verts = mesh.element_vertices(ElementIndex::new(k));
            let [x, y] = map(&verts, ops.nodes_1d[i % n_1d], ops.nodes_1d[i / n_1d]);
            let r = (x - centre[0]).hypot(y - centre[1]);
            let radial = [(x - centre[0]) / r, (y - centre[1]) / r];
            // normal = φ·½c·a · n̂
            let scale = entry.tangential / tangential * c / width;
            for d in 0..2 {
                assert!(
                    (entry.normal[d] - scale * radial[d]).abs() < 1e-14,
                    "{:?} vs {scale} · {radial:?}",
                    entry.normal
                );
            }
        }
        let footprint = NetCage::circular(centre, radius, NetBuild::stiff(20.0, 0.25));
        let drag = CageDrag2D::new(&mesh, &ops, std::slice::from_ref(&footprint));
        assert!(drag.nodes().iter().all(|n| n.normal == [0.0; 2]));
    }

    #[test]
    fn element_far_from_cages_gets_no_entries() {
        let mesh = Mesh2D::uniform_rectangle(0.0, 100.0, 0.0, 100.0, 4, 4);
        let ops = DGOperators2D::new(2);
        let cage = NetCage::circular([500.0, 500.0], 20.0, NetBuild::stiff(10.0, 0.2));
        assert!(CageDrag2D::new(&mesh, &ops, &[cage]).is_empty());
    }
}
