//! A dgcom run's own output as the parent of another run: a cut-out of its
//! mesh, or a box on a mesh of its own.
//!
//! [`RunParent`] reads a run's snapshot file ([`crate::io::SnapshotReader`])
//! at the nodes of a child's open faces and of the band inside them, and is
//! there what a parent ocean model is to a nested run: the
//! [`ExternalStateProvider`] of the child's characteristic open boundaries
//! (η, ū, v̄), the parent of its 2D relaxation band
//! ([`NestingRelaxation2D`]) and of a 3D run's band ([`ParentColumns3D`]:
//! u, v, T and S). One farm-scale run then drives any box inside it, as
//! ROMS nests a child offline in a parent's history file.
//!
//! # Where a child node reads the run
//!
//! - **A cut-out of the run's own mesh** (a `[mesh.patch]` of the same
//!   case, [`crate::case::Patch`]). The patch's elements are a subset of
//!   the run's, so its nodes are the run's nodes: no interpolation. At a
//!   node of a face the cut made (an interior face of the whole mesh), the
//!   external state is the dropped neighbour's value at the same point,
//!   the trace the whole run's flux saw there; at the nodes of the whole
//!   mesh's own open faces and across the band, the node's own value. The
//!   patch then replays the whole run inside it, up to what the snapshots'
//!   interval and precision (`f32`) and the boundary condition leave out.
//! - **Another mesh** (other elements, order, projection, clock, σ-grid and
//!   bed). A child node is mapped to the run's mesh through longitude and
//!   latitude (each run's own projection: the child's, and the one in the
//!   snapshot's `projection=` metadata), and takes the run's DG polynomial
//!   there: the element holding the point and its nodal basis' values
//!   ([`DGOperators2D::interpolation_weights`]), as
//!   [`crate::operators::MeshTransfer2D`] does. The velocity is carried
//!   over by its east and north components ([`east_axis`]: no rotation
//!   between two [`LocalProjection`]s, whose x is east everywhere).
//!
//! Between frames the state is linear in time. A frame's time is the run's
//! model time; on a child with another start it is mapped through UTC
//! (each run's [`ModelClock`]).
//!
//! # Where the two runs do not overlap
//!
//! - **A child node outside the run's mesh** (the coastlines differ: the
//!   child's water over the run's land) takes the nearest point of the
//!   run's mesh ([`PointLocator2D::nearest`]), a constant extension across
//!   the gap; farther than [`RunNestOptions::max_gap`] is an error (the
//!   child does not lie in the run).
//! - **A run element with a dry node** (shallower than
//!   [`RunNestOptions::dry_depth`] in that frame) has no polynomial worth
//!   evaluating: its η runs from the water's level to the bed's. The child
//!   node takes the element's nearest wet node instead (its level, its
//!   current and its columns over its own depth); where the element is
//!   dry, the level of the nearest sampled node that is wet and no
//!   current, and no columns (the 3D band leaves that node alone).
//! - **Columns.** The run's profiles are taken at the child's own layer
//!   depths below the surface, `d_l = −σ_l (η − B)` over the child's bed,
//!   linear between the run's layer centres (at `−σ_j (η_run − B_run)`).
//!   Water below the run's bed, and a child column deeper than the run's,
//!   take the run's bottom layer; above its top centre the top layer. The
//!   depth mean is the 2D module's, so the 3D band takes the shear and the
//!   tracers only ([`crate::boundary::Nesting3D`]).
//! - **Depths.** Over another bed the run's velocity can be scaled to carry
//!   its transport ([`RunNestOptions::transport_scaling`], as a parent
//!   model's), on the run's own mesh too; off by default. A run's snapshots
//!   hold its layers' depth means `ū = U/D′` over the layers' bed, so a
//!   cut-out whose depth-mean flow has a bed of its own
//!   ([`RunChild::flow_bed`]) always takes the transport.
//!
//! # On a device
//!
//! It is a parent's depth-mean series per node ([`ParentSeries2D`]: linear
//! in time, no datum shift), which a device evaluates as a parent model's
//! ([`DeviceExternal2D::Parent`]); the 3D band's columns are evaluated on
//! the host.

use std::path::Path;
use std::sync::Arc;

use thiserror::Error;

use crate::boundary::band::boundary_distances;
use crate::boundary::{
    BCContext2D, ColumnContext3D, DeviceExternal2D, ExternalState, ExternalStateProvider,
    NestingRelaxation2D, PARENT_MOMENT, ParentColumn, ParentColumns3D, ParentSeries2D, Supplied,
    parent_external_state, tidal_ramp,
};
use crate::io::{
    CoordinateProjection, LocalProjection, SnapshotError, SnapshotFrame, SnapshotHeader,
    SnapshotReader, east_axis,
};
use crate::mesh::{BoundaryTag, Mesh2D, PointLocator2D};
use crate::operators::DGOperators2D;
use crate::source::SpongeProfile;
use crate::time::ModelClock;
use crate::types::ElementIndex;
use crate::vertical::SigmaGrid;

/// Errors reading a run's snapshots as a parent.
#[derive(Debug, Error)]
pub enum RunParentError {
    /// The snapshot file could not be read.
    #[error(transparent)]
    Snapshot(#[from] SnapshotError),
    /// The snapshot's mesh is not the one the patch was cut from.
    #[error("the snapshot's mesh is not the patch's whole mesh: {0}")]
    OtherMesh(String),
    /// The snapshots do not cover the child's run.
    #[error(
        "the snapshots cover {from:.3}–{to:.3} h of this run's time, which runs {start:.3}–{end:.3} \
         h (the parent run must write its snapshots over the nested run's window)"
    )]
    Window {
        /// First and last frame (h, the child's model time)
        from: f64,
        to: f64,
        /// The child's run (h)
        start: f64,
        end: f64,
    },
    /// The child has no open face to nest.
    #[error("no open face to nest in the run")]
    NoBoundary,
    /// One run is placed on the Earth and the other is not.
    #[error(
        "{0}: both runs must be placed on the Earth (mesh.origin or mesh.geographic), or neither \
         (the same coordinates)"
    )]
    Placement(&'static str),
    /// A child node is not in the run's mesh.
    #[error(
        "a nested node at ({x:.1}, {y:.1}) m lies {gap:.0} m from the run's mesh (at most \
         {max:.0} m): the nested box must lie in the run's water"
    )]
    Outside {
        /// The node, in the child's coordinates (m)
        x: f64,
        y: f64,
        /// Its distance from the run's mesh, and the largest allowed (m)
        gap: f64,
        max: f64,
    },
    /// The run is dry at every sampled node of a frame.
    #[error("the run is dry at every nested node at {0:.3} h")]
    Dry(f64),
    /// A 3D snapshot without one of the fields.
    #[error("the 3D snapshot has no field {0}")]
    NoField(&'static str),
    /// One run has a clock and the other has none.
    #[error(
        "{0}: both runs need the instant of their time 0 (run.start), or neither (the same \
         model time)"
    )]
    Clock(&'static str),
    /// More levels than the columns' buffer holds.
    #[error("the run has {0} σ-levels, more than the {MAX_RUN_LEVELS} a nested run can take")]
    Levels(usize),
}

/// The run being nested: the mesh a [`RunParent`] is evaluated on.
#[derive(Clone, Copy)]
pub struct RunChild<'a> {
    pub mesh: &'a Mesh2D,
    pub ops: &'a DGOperators2D,
    /// Its bed at every node (m), for the depths at its faces
    /// ([`RunNestSummary::depth_ratios`])
    pub bed: &'a [f64],
    /// The bed of its depth-mean flow (m), where a run on the same mesh may
    /// have its layers on another: a 3D child's on two beds
    /// (`Hydrostatic3D::barotropic_bathymetry`; `bed` is then its layers'),
    /// or a 2D child's own, if it is on the bed such a run has its tide on.
    /// A 3D run's snapshots hold its layers' depth means `ū = U/D′`: a
    /// cut-out of its mesh takes its transport over this bed, and not `ū`,
    /// whatever the depths' ratio (one where the two runs' flows are on one
    /// bed). `None`: the velocity as it is, but for
    /// [`RunNestOptions::transport_scaling`]
    pub flow_bed: Option<&'a [f64]>,
    /// The elements of the parent run's mesh that the child's are
    /// (ascending), if it is a cut-out of one mesh
    pub whole_elements: Option<&'a [usize]>,
    /// Where its mesh lies on the Earth, if placed
    pub projection: Option<LocalProjection>,
    /// The UTC of its time 0, if it has one
    pub clock: Option<ModelClock>,
}

/// Whether the child must be a cut-out of the run's own mesh.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SameMesh {
    /// It must (a patch replaying its whole run): another mesh is an error.
    Required,
    /// If it is, the run's own nodes; otherwise the run's polynomial at the
    /// child's nodes.
    IfSo,
}

/// How a [`RunParent`] nests a child.
#[derive(Clone, Copy, Debug)]
pub struct RunNestOptions {
    /// Width of the band inside the open faces (m; 0 for the faces' own
    /// nodes only), and the shape of its weight
    pub band: (f64, SpongeProfile),
    pub same_mesh: SameMesh,
    /// A child node may lie this far from the run's mesh (m)
    pub max_gap: f64,
    /// A node of the run shallower than this is dry (m)
    pub dry_depth: f64,
    /// Scale the run's velocity by its depth over the child's, by at most
    /// this factor either way (`None`: the run's velocity as it is)
    pub transport_scaling: Option<f64>,
    /// Ramp the run's level and current up from rest over this time (s)
    /// from time 0 (0: none; a run started from rest in a parent in motion
    /// needs one)
    pub ramp: f64,
}

impl Default for RunNestOptions {
    /// A 1 km cosine band, the same mesh if it is one, 1 km of gap, 5 cm
    /// dry, the run's velocity, no ramp.
    fn default() -> Self {
        Self {
            band: (1000.0, SpongeProfile::Cosine),
            same_mesh: SameMesh::IfSo,
            max_gap: 1000.0,
            dry_depth: 0.05,
            transport_scaling: None,
            ramp: 0.0,
        }
    }
}

/// What a [`RunParent`] found when it was built.
#[derive(Clone, Copy, Debug)]
pub struct RunNestSummary {
    /// The child is a cut-out of the run's mesh (its nodes are the run's)
    pub same_mesh: bool,
    /// Frames read, and the first's and last's time (s, the child's model
    /// time)
    pub frames: usize,
    pub first: f64,
    pub last: f64,
    /// The child's time 0 in the run's model time (s)
    pub time_shift: f64,
    /// Sampled nodes: the open faces' and the band's
    pub slots: usize,
    /// σ-levels of the run (0 in 2D)
    pub levels: usize,
    /// Sampled nodes outside the run's mesh, and the largest distance (m)
    pub outside: usize,
    pub largest_gap: f64,
    /// Node-frames taken from the nearest wet node of a partly dry element
    /// of the run, and node-frames where that element was dry
    pub partly_dry: usize,
    pub dry: usize,
    /// The run's still-water depth over the child's depth-mean flow's at the
    /// open faces' nodes, `(min, median, max)` (on the run's own mesh only
    /// where the transport is taken)
    pub depth_ratios: Option<(f64, f64, f64)>,
}

/// A run's state at a child's open faces and band (see the module docs).
#[derive(Clone)]
pub struct RunParent {
    inner: Arc<Inner>,
}

struct Inner {
    /// Frame times (the child's model s), ascending
    times: Vec<f64>,
    /// Slot of each flat node of the child, `u32::MAX` if not sampled
    slot_of_node: Vec<u32>,
    /// Position of each slot, for a lookup without a node index
    positions: Vec<(f64, f64)>,
    /// Relaxation weight of each slot, 1 at the open faces
    weight: Vec<f64>,
    /// Whether each element has a sampled node
    band_elements: Vec<bool>,
    n_slots: usize,
    /// η, ū, v̄ per `[slot][time]`
    depth_mean: Vec<[f32; 3]>,
    /// The run's still-water depth at each slot (m), NaN on its own mesh
    /// unless the transport is scaled
    parent_depth: Vec<f64>,
    /// The largest transport-scaling factor, if scaled
    transport_scaling: Option<f64>,
    /// Ramp from rest (s), 0 for none
    ramp: f64,
    /// A 3D run's columns
    columns: Option<Columns>,
    summary: RunNestSummary,
}

/// The run's u, v, T and S at the slots.
struct Columns {
    n_levels: usize,
    /// The run's layer centres (σ, bed up)
    sigma_rho: Vec<f64>,
    /// On the child's own levels (a cut-out of the run's mesh): the layers
    /// as they are; otherwise at the child's layer depths
    own_levels: bool,
    /// The run's column depth η − B per `[time][slot]` (m; another mesh
    /// only), of what the layers were taken from: the polynomial's at the
    /// point, or the nearest wet node's own; NaN where the run was dry
    depth: Vec<f32>,
    /// u, v, T, S per `[time][slot][level]`, bed up; NaN where the run was
    /// dry
    layers: Vec<[f32; 4]>,
}

/// Linear time weights between two frames.
#[derive(Clone, Copy)]
struct Frames {
    a: usize,
    b: usize,
    w: f64,
}

/// Where one child node reads a frame.
#[derive(Clone, Copy)]
enum Source {
    /// The run's own node (a cut-out of its mesh)
    Node(usize),
    /// A point of the run's mesh: its element, and which probe it is
    Probe { element: usize, probe: usize },
}

/// What a probe reads in one frame.
enum Stencil<'a> {
    /// One node's values
    Node(usize),
    /// The element's polynomial: its first node and the basis' values
    Blend(usize, &'a [f64]),
    /// Nothing: the run is dry there
    Dry,
}

/// Where a list of child nodes reads the run's frames (see the module docs).
struct Sampling {
    sources: Vec<Source>,
    /// Nodes per element of the run
    n_nodes: usize,
    /// Per probe: the basis' values at the point, `n_nodes` each
    weights: Vec<f64>,
    /// Per probe: the element's nodes, the nearest to the point first
    order: Vec<u8>,
    /// Per probe: the turn from the run's mesh axes to the child's,
    /// `(cos, sin)`
    turn: Vec<(f64, f64)>,
    /// Per probe: the run's bed at the point (m)
    bed: Vec<f64>,
    outside: usize,
    largest_gap: f64,
}

impl Sampling {
    /// The run's own nodes `nodes`.
    fn own(nodes: Vec<usize>, n_nodes: usize) -> Self {
        Self {
            sources: nodes.into_iter().map(Source::Node).collect(),
            n_nodes,
            weights: Vec::new(),
            order: Vec::new(),
            turn: Vec::new(),
            bed: Vec::new(),
            outside: 0,
            largest_gap: 0.0,
        }
    }

    /// The points `positions` (the child's coordinates) in the run's mesh.
    fn located(
        header: &SnapshotHeader,
        projection: Option<&LocalProjection>,
        positions: &[(f64, f64)],
        max_gap: f64,
    ) -> Result<Self, RunParentError> {
        let run_projection = header.projection();
        let ops = DGOperators2D::new(header.order);
        let n = ops.n_nodes;
        assert!(n <= usize::from(u8::MAX), "order {} too high", header.order);
        let locator = PointLocator2D::new(&header.mesh);
        let mut sampling = Self {
            sources: Vec::with_capacity(positions.len()),
            n_nodes: n,
            weights: vec![0.0; positions.len() * n],
            order: Vec::with_capacity(positions.len() * n),
            turn: Vec::with_capacity(positions.len()),
            bed: Vec::with_capacity(positions.len()),
            outside: 0,
            largest_gap: 0.0,
        };
        for (probe, &(x, y)) in positions.iter().enumerate() {
            // Through longitude and latitude, each run's own projection
            let (at, turn) = match (projection, &run_projection) {
                (Some(child), Some(run)) => {
                    let (lat, lon) = child.xy_to_geo(x, y);
                    let (px, py) = run.geo_to_xy(lat, lon);
                    let (cc, sc) = east_axis(child, lat, lon);
                    let (cr, sr) = east_axis(run, lat, lon);
                    // East and north are carried over: the run's axes turn
                    // by the difference of the two easts
                    ([px, py], (cc * cr + sc * sr, sc * cr - cc * sr))
                }
                (None, None) => ([x, y], (1.0, 0.0)),
                (Some(_), None) => {
                    return Err(RunParentError::Placement(
                        "the nested run is placed and the parent run's snapshot has no projection",
                    ));
                }
                (None, Some(_)) => {
                    return Err(RunParentError::Placement(
                        "the parent run is placed and the nested run is not",
                    ));
                }
            };
            let (point, gap) = locator
                .nearest(at)
                .unwrap_or_else(|| panic!("a nested node at {at:?} is not finite"));
            if gap > max_gap {
                return Err(RunParentError::Outside {
                    x,
                    y,
                    gap,
                    max: max_gap,
                });
            }
            if gap > 0.0 {
                sampling.outside += 1;
                sampling.largest_gap = sampling.largest_gap.max(gap);
            }
            let element = point.element.as_usize();
            let weights = &mut sampling.weights[probe * n..(probe + 1) * n];
            ops.interpolation_weights_into(point.r, point.s, weights);
            let mut order: Vec<u8> = (0..n as u8).collect();
            let far = |i: u8| {
                let i = usize::from(i);
                (ops.nodes_r[i] - point.r).hypot(ops.nodes_s[i] - point.s)
            };
            order.sort_by(|&a, &b| far(a).total_cmp(&far(b)));
            sampling.order.extend(order);
            sampling.bed.push(
                weights
                    .iter()
                    .zip(&header.bathymetry[element * n..(element + 1) * n])
                    .map(|(w, b)| w * b)
                    .sum(),
            );
            sampling.turn.push(turn);
            sampling.sources.push(Source::Probe { element, probe });
        }
        Ok(sampling)
    }

    /// What sample `s` reads of `frame`, the run's bed `bed`.
    #[inline]
    fn stencil(&self, s: usize, frame: &SnapshotFrame, bed: &[f64], dry_depth: f64) -> Stencil<'_> {
        match self.sources[s] {
            Source::Node(p) => Stencil::Node(p),
            Source::Probe { element, probe } => {
                let n = self.n_nodes;
                let first = element * n;
                let wet = |i: usize| f64::from(frame.eta[first + i]) - bed[first + i] > dry_depth;
                if (0..n).all(wet) {
                    Stencil::Blend(first, &self.weights[probe * n..(probe + 1) * n])
                } else {
                    self.order[probe * n..(probe + 1) * n]
                        .iter()
                        .map(|&i| usize::from(i))
                        .find(|&i| wet(i))
                        .map_or(Stencil::Dry, |i| Stencil::Node(first + i))
                }
            }
        }
    }

    /// A velocity of the run at sample `s` in the child's axes.
    #[inline]
    fn turned(&self, s: usize, u: f64, v: f64) -> (f64, f64) {
        match self.sources[s] {
            Source::Node(_) => (u, v),
            Source::Probe { probe, .. } => {
                let (c, sn) = self.turn[probe];
                if c == 1.0 && sn == 0.0 {
                    (u, v)
                } else {
                    (c * u - sn * v, sn * u + c * v)
                }
            }
        }
    }

    /// The run's bed at sample `s` (NaN at one of its own nodes).
    fn bed(&self, s: usize) -> f64 {
        match self.sources[s] {
            Source::Node(_) => f64::NAN,
            Source::Probe { probe, .. } => self.bed[probe],
        }
    }
}

/// η, ū and v̄ of `frame` at the stencil, the velocity not yet turned.
#[inline]
fn depth_mean_at(stencil: &Stencil<'_>, frame: &SnapshotFrame) -> Option<[f64; 3]> {
    match *stencil {
        Stencil::Node(p) => Some([
            f64::from(frame.eta[p]),
            f64::from(frame.u[p]),
            f64::from(frame.v[p]),
        ]),
        Stencil::Blend(first, weights) => {
            let mut sum = [0.0; 3];
            for (i, w) in weights.iter().enumerate() {
                sum[0] += w * f64::from(frame.eta[first + i]);
                sum[1] += w * f64::from(frame.u[first + i]);
                sum[2] += w * f64::from(frame.v[first + i]);
            }
            Some(sum)
        }
        Stencil::Dry => None,
    }
}

impl std::fmt::Debug for RunParent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let inner = &self.inner;
        f.debug_struct("RunParent")
            .field("slots", &inner.n_slots)
            .field("frames", &inner.times.len())
            .field("levels", &inner.summary.levels)
            .field("same_mesh", &inner.summary.same_mesh)
            .finish_non_exhaustive()
    }
}

/// The child's time 0 in the run's model time (s): through UTC where both
/// have a clock, the same model time otherwise.
fn time_shift(child: Option<&ModelClock>, run: Option<&ModelClock>) -> f64 {
    match (child, run) {
        (Some(child), Some(run)) => run.model_time(child.unix(0.0)),
        _ => 0.0,
    }
}

/// The nodes of `whole` (flat) that the nodes of a cut-out's faces tagged
/// `tags` read: at a face the cut made, the dropped neighbour's node at the
/// same point; `usize::MAX` elsewhere.
fn cut_traces(
    whole: &Mesh2D,
    mesh: &Mesh2D,
    ops: &DGOperators2D,
    whole_elements: &[usize],
    tags: &[BoundaryTag],
) -> Vec<usize> {
    let n_nodes = ops.n_nodes;
    let position = |m: &Mesh2D, k: usize, i: usize| {
        m.reference_to_physical(ElementIndex::new(k), ops.nodes_r[i], ops.nodes_s[i])
    };
    let mut reads = vec![usize::MAX; mesh.n_elements * n_nodes];
    for (k, &e) in whole_elements.iter().enumerate() {
        for face in 0..4 {
            let open = mesh
                .boundary_tag(ElementIndex::new(k), face)
                .is_some_and(|t| tags.contains(&t));
            if !open {
                continue;
            }
            // A face the cut made: the dropped neighbour's trace
            let neighbour = whole.neighbor(ElementIndex::new(e), face);
            for &i in &ops.face_nodes[face] {
                let flat = k * n_nodes + i;
                if reads[flat] != usize::MAX {
                    continue;
                }
                reads[flat] = match neighbour {
                    Some(nb) => {
                        let [x, y] = position(mesh, k, i);
                        let j = ops.face_nodes[nb.face]
                            .iter()
                            .copied()
                            .min_by(|&a, &b| {
                                let d = |j| {
                                    let [px, py] = position(whole, nb.element, j);
                                    (px - x).hypot(py - y)
                                };
                                d(a).total_cmp(&d(b))
                            })
                            .expect("a face has nodes");
                        nb.element * n_nodes + j
                    }
                    None => e * n_nodes + i,
                };
            }
        }
    }
    reads
}

/// Whether `mesh`'s elements are `whole`'s elements `whole_elements`, corner
/// for corner; if not, which is not.
fn same_mesh(
    header: &SnapshotHeader,
    mesh: &Mesh2D,
    ops: &DGOperators2D,
    whole_elements: &[usize],
) -> Result<(), String> {
    let whole = &header.mesh;
    if header.order != ops.order {
        return Err(format!("order {}, the patch's {}", header.order, ops.order));
    }
    for (k, &e) in whole_elements.iter().enumerate() {
        let same = e < whole.n_elements
            && whole.element_vertices(ElementIndex::new(e))
                == mesh.element_vertices(ElementIndex::new(k));
        if !same {
            return Err(format!(
                "the patch's element {k} is not the snapshot's element {e} (the snapshot has {} \
                 elements)",
                whole.n_elements
            ));
        }
    }
    Ok(())
}

impl RunParent {
    /// Read the frames of the run's snapshot `path` that cover the child's
    /// run `(t_start, t_end)` (its model s) at the nodes of `child`'s faces
    /// tagged one of `tags` and within the band of them.
    pub fn new(
        path: &Path,
        child: &RunChild<'_>,
        tags: &[BoundaryTag],
        options: &RunNestOptions,
        window: (f64, f64),
    ) -> Result<Self, RunParentError> {
        Self::build(path, child, Some(tags), options, window)
    }

    /// The run's state at the child's time `t` (its model s) at every node
    /// of `child`: what a nested run starts from ([`Self::state_at`], and
    /// the columns of [`ParentColumns3D::column`]), as ROMS initializes a
    /// child from its parent. Not ramped.
    pub fn whole(
        path: &Path,
        child: &RunChild<'_>,
        options: &RunNestOptions,
        t: f64,
    ) -> Result<Self, RunParentError> {
        let options = RunNestOptions {
            ramp: 0.0,
            ..*options
        };
        Self::build(path, child, None, &options, (t, t))
    }

    /// The run at the nodes of the faces tagged `tags` and their band, or
    /// at every node (`None`).
    fn build(
        path: &Path,
        child: &RunChild<'_>,
        tags: Option<&[BoundaryTag]>,
        options: &RunNestOptions,
        (t_start, t_end): (f64, f64),
    ) -> Result<Self, RunParentError> {
        let mut reader = SnapshotReader::open(path)?;
        let header = reader.header().clone();
        let (mesh, ops) = (child.mesh, child.ops);
        let n_nodes = ops.n_nodes;
        let (band_width, profile) = options.band;

        // A cut-out of the run's own mesh, or another mesh
        let own = match child.whole_elements {
            Some(elements) => match same_mesh(&header, mesh, ops, elements) {
                Ok(()) => Some(elements),
                Err(why) if options.same_mesh == SameMesh::Required => {
                    return Err(RunParentError::OtherMesh(why));
                }
                Err(_) => None,
            },
            None if options.same_mesh == SameMesh::Required => {
                return Err(RunParentError::OtherMesh(
                    "the nested run is not a patch".into(),
                ));
            }
            None => None,
        };

        let n_levels = header.n_levels();
        if own.is_none() {
            // Another run: its times are this run's through both clocks
            match (&child.clock, &header.clock) {
                (Some(_), None) => {
                    return Err(RunParentError::Clock(
                        "the nested run has a start and the parent run's snapshot has no clock",
                    ));
                }
                (None, Some(_)) => {
                    return Err(RunParentError::Clock(
                        "the parent run has a clock and the nested run has no start",
                    ));
                }
                _ => {}
            }
            if n_levels > MAX_RUN_LEVELS {
                return Err(RunParentError::Levels(n_levels));
            }
        }
        let fields = match &header.levels {
            Some(levels) => {
                let field =
                    |name: &'static str| levels.field(name).ok_or(RunParentError::NoField(name));
                Some([field("u")?, field("v")?, field("temp")?, field("salt")?])
            }
            None => None,
        };

        // The sampled nodes: the open faces' and the band's, or all
        let distance = match tags {
            Some(tags) => {
                boundary_distances(mesh, ops, tags, band_width).ok_or(RunParentError::NoBoundary)?
            }
            None => vec![0.0; mesh.n_elements * n_nodes],
        };
        let tags = tags.unwrap_or(&[]);
        let mut slot_of_node = vec![u32::MAX; distance.len()];
        let (mut nodes, mut positions, mut weight) = (Vec::new(), Vec::new(), Vec::new());
        let mut band_elements = vec![false; mesh.n_elements];
        for (flat, &d) in distance.iter().enumerate() {
            let w = if d == 0.0 {
                1.0
            } else if d < band_width {
                profile.evaluate(1.0 - d / band_width)
            } else {
                continue;
            };
            let (k, i) = (flat / n_nodes, flat % n_nodes);
            slot_of_node[flat] = nodes.len() as u32;
            nodes.push(flat);
            let [x, y] =
                mesh.reference_to_physical(ElementIndex::new(k), ops.nodes_r[i], ops.nodes_s[i]);
            positions.push((x, y));
            weight.push(w);
            band_elements[k] = true;
        }
        let n_slots = nodes.len();
        let sampling = match own {
            Some(elements) => {
                let traces = cut_traces(&header.mesh, mesh, ops, elements, tags);
                let read = |&flat: &usize| match traces[flat] {
                    usize::MAX => elements[flat / n_nodes] * n_nodes + flat % n_nodes,
                    r => r,
                };
                Sampling::own(nodes.iter().map(read).collect(), n_nodes)
            }
            None => Sampling::located(
                &header,
                child.projection.as_ref(),
                &positions,
                options.max_gap,
            )?,
        };

        // The frames over the run, one more on either side, in the child's
        // model time
        let shift = time_shift(child.clock.as_ref(), header.clock.as_ref());
        let all: Vec<f64> = reader.times()?.into_iter().map(|t| t - shift).collect();
        let first = all
            .partition_point(|&t| t <= t_start + 1e-6)
            .saturating_sub(1);
        let last = all
            .partition_point(|&t| t < t_end - 1e-6)
            .min(all.len().saturating_sub(1));
        let covered = !all.is_empty()
            && all[first] <= t_start + 1e-6
            && all[last] >= t_end - 1e-6
            && last >= first;
        if !covered {
            return Err(RunParentError::Window {
                from: all.first().copied().unwrap_or(f64::NAN) / 3600.0,
                to: all.last().copied().unwrap_or(f64::NAN) / 3600.0,
                start: t_start / 3600.0,
                end: t_end / 3600.0,
            });
        }
        let n_times = last - first + 1;
        let times = all[first..=last].to_vec();
        let mut depth_mean = vec![[0.0; 3]; n_slots * n_times];
        let mut layers = Vec::with_capacity(if fields.is_some() {
            n_times * n_slots * n_levels
        } else {
            0
        });
        let mut column_depth = Vec::with_capacity(if fields.is_some() && own.is_none() {
            n_times * n_slots
        } else {
            0
        });
        let bed = &header.bathymetry;
        let (mut partly_dry, mut dry) = (0, 0);
        let mut dry_slots = Vec::new();
        let mut frame = SnapshotFrame::default();
        for (i, f) in (first..=last).enumerate() {
            reader.read_frame_into(f, &mut frame)?;
            dry_slots.clear();
            for slot in 0..n_slots {
                let stencil = sampling.stencil(slot, &frame, bed, options.dry_depth);
                let at = &mut depth_mean[slot * n_times + i];
                match (&stencil, &sampling.sources[slot]) {
                    // The run's own node: its values as they are
                    (&Stencil::Node(p), Source::Node(_)) => {
                        *at = [frame.eta[p], frame.u[p], frame.v[p]];
                    }
                    _ => match depth_mean_at(&stencil, &frame) {
                        Some([eta, u, v]) => {
                            let (u, v) = sampling.turned(slot, u, v);
                            *at = [eta as f32, u as f32, v as f32];
                            partly_dry += usize::from(matches!(stencil, Stencil::Node(_)));
                        }
                        None => dry_slots.push(slot),
                    },
                }
                if let Some([u, v, t, s]) = fields {
                    // The depth of the column the layers are taken from
                    if own.is_none() {
                        let depth = |p: usize| f64::from(frame.eta[p]) - bed[p];
                        column_depth.push(match stencil {
                            Stencil::Node(p) => depth(p) as f32,
                            Stencil::Blend(first, weights) => weights
                                .iter()
                                .enumerate()
                                .map(|(j, w)| w * depth(first + j))
                                .sum::<f64>()
                                as f32,
                            Stencil::Dry => f32::NAN,
                        });
                    }
                    let column = |p: usize, l: usize| {
                        let at = p * n_levels + l;
                        [
                            f64::from(frame.layers[u][at]),
                            f64::from(frame.layers[v][at]),
                            f64::from(frame.layers[t][at]),
                            f64::from(frame.layers[s][at]),
                        ]
                    };
                    for l in 0..n_levels {
                        layers.push(match (&stencil, &sampling.sources[slot]) {
                            (&Stencil::Node(p), Source::Node(_)) => {
                                let at = p * n_levels + l;
                                [
                                    frame.layers[u][at],
                                    frame.layers[v][at],
                                    frame.layers[t][at],
                                    frame.layers[s][at],
                                ]
                            }
                            (&Stencil::Node(p), _) => {
                                let [cu, cv, ct, cs] = column(p, l);
                                let (cu, cv) = sampling.turned(slot, cu, cv);
                                [cu as f32, cv as f32, ct as f32, cs as f32]
                            }
                            (&Stencil::Blend(first, weights), _) => {
                                let mut sum = [0.0; 4];
                                for (j, w) in weights.iter().enumerate() {
                                    let c = column(first + j, l);
                                    for (s, c) in sum.iter_mut().zip(c) {
                                        *s += w * c;
                                    }
                                }
                                let (cu, cv) = sampling.turned(slot, sum[0], sum[1]);
                                [cu as f32, cv as f32, sum[2] as f32, sum[3] as f32]
                            }
                            (Stencil::Dry, _) => [f32::NAN; 4],
                        });
                    }
                }
            }
            // Where the run is dry: the nearest wet slot's level, at rest
            dry += dry_slots.len();
            for &slot in &dry_slots {
                let (x, y) = positions[slot];
                let nearest = (0..n_slots)
                    .filter(|s| dry_slots.binary_search(s).is_err())
                    .min_by(|&a, &b| {
                        let d = |s: usize| (positions[s].0 - x).hypot(positions[s].1 - y);
                        d(a).total_cmp(&d(b))
                    })
                    .ok_or(RunParentError::Dry(times[i] / 3600.0))?;
                let eta = depth_mean[nearest * n_times + i][0];
                depth_mean[slot * n_times + i] = [eta, 0.0, 0.0];
            }
        }

        // The largest factor the transport may take the velocity by: any, on
        // the run's own mesh under a depth-mean flow with a bed of its own
        let transport_scaling = match child.flow_bed {
            Some(_) if own.is_some() => Some(f64::INFINITY),
            _ => options.transport_scaling,
        };
        // The run's still-water depth at the slots, for transport scaling
        // and the faces' depth ratios
        let parent_depth: Vec<f64> = (0..n_slots)
            .map(|s| match sampling.sources[s] {
                Source::Node(p) if transport_scaling.is_some() => -bed[p],
                _ => -sampling.bed(s),
            })
            .collect();
        let child_bed = child.flow_bed.unwrap_or(child.bed);
        let mut ratios: Vec<f64> = (0..n_slots)
            .filter(|&s| weight[s] == 1.0 && parent_depth[s] > 0.0 && child_bed[nodes[s]] < 0.0)
            .map(|s| parent_depth[s] / -child_bed[nodes[s]])
            .collect();
        ratios.sort_by(f64::total_cmp);
        let depth_ratios = (!ratios.is_empty()).then(|| {
            (
                ratios[0],
                ratios[ratios.len() / 2],
                ratios[ratios.len() - 1],
            )
        });
        let summary = RunNestSummary {
            same_mesh: own.is_some(),
            frames: n_times,
            first: times[0],
            last: times[n_times - 1],
            time_shift: shift,
            slots: n_slots,
            levels: n_levels,
            outside: sampling.outside,
            largest_gap: sampling.largest_gap,
            partly_dry,
            dry,
            depth_ratios,
        };
        let columns = header.levels.as_ref().map(|levels| Columns {
            n_levels,
            sigma_rho: levels.sigma.sigma_rho().to_vec(),
            own_levels: own.is_some(),
            depth: column_depth,
            layers,
        });
        Ok(Self {
            inner: Arc::new(Inner {
                times,
                slot_of_node,
                positions,
                weight,
                band_elements,
                n_slots,
                depth_mean,
                parent_depth,
                transport_scaling,
                ramp: options.ramp,
                columns,
                summary,
            }),
        })
    }

    /// What was read, and where the two runs did not overlap.
    pub fn summary(&self) -> &RunNestSummary {
        &self.inner.summary
    }

    /// The frames read: their number and their first and last time (s).
    pub fn frames(&self) -> (usize, f64, f64) {
        let t = &self.inner.times;
        (t.len(), t[0], t[t.len() - 1])
    }

    /// The run's `(η, (ū, v̄))` at the flat node `node` at time `t` over the
    /// bed `bed` of the child's depth-mean flow (for transport scaling);
    /// `None` at a node that is not sampled.
    pub fn state_at(&self, node: usize, t: f64, bed: f64) -> Option<(f64, (f64, f64))> {
        let slot = self.slot(node)?;
        let mut moment = [0.0; PARENT_MOMENT];
        self.moment(t, &mut moment);
        let (eta, velocity) = self.evaluate(slot, &moment, bed);
        Some((eta, velocity.unwrap_or((0.0, 0.0))))
    }

    /// The run's still-water depth at the flat node `node` (m), where it is
    /// sampled (`None` on the run's own mesh, whose bed is the child's,
    /// unless its transport is taken).
    pub fn still_water_depth(&self, node: usize) -> Option<f64> {
        let depth = self.inner.parent_depth[self.slot(node)?];
        (!depth.is_nan()).then_some(depth)
    }

    /// The 2D band's relaxation towards the run, at rate
    /// `weight / timescale` (s).
    pub fn relaxation(&self, timescale: f64) -> NestingRelaxation2D<RunParent> {
        NestingRelaxation2D::new(self.clone(), timescale)
    }

    /// The frames at time `t` and the second's weight (held outside them).
    fn frames_at(&self, t: f64) -> Frames {
        let times = &self.inner.times;
        if times.len() == 1 {
            return Frames { a: 0, b: 0, w: 0.0 };
        }
        let b = times.partition_point(|&x| x < t).clamp(1, times.len() - 1);
        let a = b - 1;
        let w = ((t - times[a]) / (times[b] - times[a])).clamp(0.0, 1.0);
        Frames { a, b, w }
    }

    /// The slot of the flat node `node`, if sampled.
    fn slot(&self, node: usize) -> Option<usize> {
        match self.inner.slot_of_node.get(node) {
            Some(&s) if s != u32::MAX => Some(s as usize),
            _ => None,
        }
    }
}

impl ParentSeries2D for RunParent {
    fn n_slots(&self) -> usize {
        self.inner.n_slots
    }

    fn n_times(&self) -> usize {
        self.inner.times.len()
    }

    fn slot_series(&self, slot: usize) -> &[[f32; 3]] {
        let n = self.inner.times.len();
        &self.inner.depth_mean[slot * n..(slot + 1) * n]
    }

    fn slot_of_node(&self) -> &[u32] {
        &self.inner.slot_of_node
    }

    fn band_elements(&self) -> &[bool] {
        &self.inner.band_elements
    }

    /// By nodal index, or else the nearest slot's by position.
    fn slot_of(&self, node_index: Option<usize>, (x, y): (f64, f64)) -> usize {
        if let Some(slot) = node_index.and_then(|i| self.slot(i)) {
            return slot;
        }
        let positions = &self.inner.positions;
        (0..self.inner.n_slots)
            .min_by(|&a, &b| {
                let d = |s: usize| (positions[s].0 - x).hypot(positions[s].1 - y);
                d(a).total_cmp(&d(b))
            })
            .expect("a run parent has slots")
    }

    fn band_weight(&self, slot: usize) -> f64 {
        self.inner.weight[slot]
    }

    /// The run's still-water depth there; NaN on its own mesh, whose bed is
    /// the child's, unless the transport is scaled.
    fn parent_depth(&self, slot: usize) -> f64 {
        self.inner.parent_depth[slot]
    }

    fn has_velocity(&self) -> bool {
        true
    }

    fn max_transport_ratio(&self) -> Option<f64> {
        self.inner.transport_scaling
    }

    fn reference_level(&self) -> f64 {
        0.0
    }

    /// The two frames around `t`, linear, and the ramp (none on a patch:
    /// the whole run's own is in its frames).
    fn moment(&self, t: f64, moment: &mut [f64]) {
        let Frames { a, b, w } = self.frames_at(t);
        moment[..PARENT_MOMENT].fill(0.0);
        moment[0] = tidal_ramp(t, Some(self.inner.ramp));
        moment[2] = a as f64;
        if a == b {
            moment[1] = 1.0;
            moment[6] = 1.0;
        } else {
            moment[1] = 2.0;
            moment[3] = b as f64;
            moment[6] = 1.0 - w;
            moment[7] = w;
        }
    }

    fn samples(&self) -> *const () {
        Arc::as_ptr(&self.inner).cast()
    }
}

impl ExternalStateProvider for RunParent {
    fn external_state(&self, ctx: &BCContext2D) -> ExternalState {
        let slot = self.slot_of(ctx.node_index, ctx.position);
        let mut moment = [0.0; PARENT_MOMENT];
        self.moment(ctx.time, &mut moment);
        parent_external_state(self.evaluate(slot, &moment, ctx.bathymetry))
    }

    fn device_external(&self) -> Option<DeviceExternal2D<'_>> {
        Some(DeviceExternal2D::Parent(self))
    }
}

/// Most levels of a run whose columns are taken at another grid's depths (a
/// stack buffer).
const MAX_RUN_LEVELS: usize = 128;

impl ParentColumns3D for RunParent {
    fn supplies(&self) -> Supplied {
        Supplied {
            velocity: true,
            tracers: true,
        }
    }

    fn column(&self, ctx: &ColumnContext3D, sigma: &SigmaGrid, out: ParentColumn<'_>) -> bool {
        let inner = &self.inner;
        let Some(columns) = &inner.columns else {
            return false;
        };
        let nl = columns.n_levels;
        let Some(slot) = self.slot(ctx.node) else {
            return false;
        };
        let m = self.frames_at(ctx.time);
        let at = |f: usize, l: usize| columns.layers[(f * inner.n_slots + slot) * nl + l];
        let lerp = |a: f32, b: f32| (1.0 - m.w) * f64::from(a) + m.w * f64::from(b);
        if columns.own_levels {
            // The run's own levels are the child's
            if sigma.n_levels() != nl {
                return false;
            }
            for l in 0..nl {
                let (a, b) = (at(m.a, l), at(m.b, l));
                out.u[l] = lerp(a[0], b[0]);
                out.v[l] = lerp(a[1], b[1]);
                out.temp[l] = lerp(a[2], b[2]);
                out.salt[l] = lerp(a[3], b[3]);
            }
            return true;
        }
        // Another grid: the run's profile at the child's layer depths. Dry
        // in the run at either frame: no column
        if at(m.a, 0)[0].is_nan() || at(m.b, 0)[0].is_nan() {
            return false;
        }
        let run_depth = lerp(
            columns.depth[m.a * inner.n_slots + slot],
            columns.depth[m.b * inner.n_slots + slot],
        )
        .max(0.0);
        let depth = (ctx.eta - ctx.bed).max(0.0);
        let mut profile = [[0.0; 4]; MAX_RUN_LEVELS];
        for (l, p) in profile[..nl].iter_mut().enumerate() {
            let (a, b) = (at(m.a, l), at(m.b, l));
            *p = [
                lerp(a[0], b[0]),
                lerp(a[1], b[1]),
                lerp(a[2], b[2]),
                lerp(a[3], b[3]),
            ];
        }
        // Both grids run from the bed up: depths decreasing. `j` is the
        // run's lowest layer centre above the child's depth
        let centre = |j: usize| -columns.sigma_rho[j] * run_depth;
        let mut j = 0;
        for (l, &s) in sigma.sigma_rho().iter().enumerate() {
            let d = -s * depth;
            while j < nl && centre(j) > d {
                j += 1;
            }
            let value = if j == 0 {
                // Below the run's bottom centre (and its bed): the bottom's
                profile[0]
            } else if j == nl {
                profile[nl - 1]
            } else {
                let (below, above) = (centre(j - 1), centre(j));
                let w = if below > above {
                    (below - d) / (below - above)
                } else {
                    1.0
                };
                let (p, q) = (profile[j - 1], profile[j]);
                [
                    p[0] + w * (q[0] - p[0]),
                    p[1] + w * (q[1] - p[1]),
                    p[2] + w * (q[2] - p[2]),
                    p[3] + w * (q[3] - p[3]),
                ]
            };
            out.u[l] = value[0];
            out.v[l] = value[1];
            out.temp[l] = value[2];
            out.salt[l] = value[3];
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parent(times: Vec<f64>, depth_mean: Vec<[f32; 3]>, columns: Option<Columns>) -> RunParent {
        let summary = RunNestSummary {
            same_mesh: columns.as_ref().is_none_or(|c| c.own_levels),
            frames: times.len(),
            first: times[0],
            last: times[times.len() - 1],
            time_shift: 0.0,
            slots: 1,
            levels: columns.as_ref().map_or(0, |c| c.n_levels),
            outside: 0,
            largest_gap: 0.0,
            partly_dry: 0,
            dry: 0,
            depth_ratios: None,
        };
        RunParent {
            inner: Arc::new(Inner {
                times,
                slot_of_node: vec![0],
                positions: vec![(0.0, 0.0)],
                weight: vec![1.0],
                band_elements: vec![true],
                n_slots: 1,
                depth_mean,
                parent_depth: vec![f64::NAN],
                transport_scaling: None,
                ramp: 0.0,
                columns,
                summary,
            }),
        }
    }

    /// The moment of a time gives the CPU's linear interpolation between the
    /// frames around it, held outside them: what a device evaluates
    /// (`ParentSeries2D::evaluate`) is the two frames' blend, bit for bit.
    #[test]
    fn the_moment_blends_the_two_frames_around_a_time() {
        let times = vec![0.0, 60.0, 120.0];
        // One slot, its (η, ū, v̄) per frame
        let depth_mean = vec![[0.1, 0.2, -0.3], [0.4, -0.1, 0.25], [-0.2, 0.05, 0.0]];
        let parent = parent(times, depth_mean.clone(), None);
        let mut moment = [0.0; PARENT_MOMENT];
        for (t, (a, b, w)) in [
            (-30.0, (0, 1, 0.0)),
            (0.0, (0, 1, 0.0)),
            (15.0, (0, 1, 0.25)),
            (60.0, (0, 1, 1.0)),
            (100.0, (1, 2, 40.0 / 60.0)),
            (200.0, (1, 2, 1.0)),
        ] {
            parent.moment(t, &mut moment);
            let (eta, velocity) = parent.evaluate(0, &moment, -10.0);
            let (u, v) = velocity.expect("a velocity");
            let lerp = |c: usize| {
                (1.0 - w) * f64::from(depth_mean[a][c]) + w * f64::from(depth_mean[b][c])
            };
            assert_eq!(
                [eta, u, v].map(f64::to_bits),
                [lerp(0), lerp(1), lerp(2)].map(f64::to_bits),
                "t = {t}"
            );
        }
    }

    /// A probe's velocity is turned from the run's mesh axes to the
    /// child's by the angle between their easts; a run's own node, and two
    /// meshes with the same east (two local projections), are left as they
    /// are.
    #[test]
    fn a_velocity_is_turned_by_the_angle_between_the_two_easts() {
        let sampling = |turn: (f64, f64)| Sampling {
            sources: vec![
                Source::Probe {
                    element: 0,
                    probe: 0,
                },
                Source::Node(3),
            ],
            n_nodes: 4,
            weights: vec![0.25; 4],
            order: vec![0, 1, 2, 3],
            turn: vec![turn],
            bed: vec![-10.0],
            outside: 0,
            largest_gap: 0.0,
        };
        // The child's axes a quarter turn from the run's: (u, v) → (−v, u)
        let quarter = sampling((0.0, 1.0));
        assert_eq!(quarter.turned(0, 0.3, 0.1), (-0.1, 0.3));
        assert_eq!(quarter.turned(1, 0.3, 0.1), (0.3, 0.1));
        // 30°
        let (c, s) = (30f64.to_radians().cos(), 30f64.to_radians().sin());
        let (u, v) = sampling((c, s)).turned(0, 1.0, 0.0);
        assert!((u - c).abs() < 1e-15 && (v - s).abs() < 1e-15);
        // The same east: the bits kept
        assert_eq!(sampling((1.0, -0.0)).turned(0, 0.3, 0.1), (0.3, 0.1));
        // Two local projections about other points have the same east
        let (a, b) = (
            LocalProjection::new(63.871, 8.679),
            LocalProjection::new(63.865, 8.675),
        );
        let (ca, sa) = east_axis(&a, 63.87, 8.68);
        let (cb, sb) = east_axis(&b, 63.87, 8.68);
        assert_eq!((ca * cb + sa * sb, sa * cb - ca * sb), (1.0, 0.0));
    }

    /// A run's profile on its own σ-grid is taken at the child's layer
    /// depths: linear in depth between the run's layer centres, the bottom
    /// layer's value below the lowest centre and below the run's bed, the
    /// top layer's above the highest, and no column where the run was dry.
    #[test]
    fn a_runs_profile_is_taken_at_the_childs_layer_depths() {
        // The run: 4 uniform levels over a 40 m column (η = 0, B = −40),
        // centres at 35, 25, 15, 5 m; T linear in depth, u in the layer index
        let run_sigma = SigmaGrid::uniform(4);
        let temp = |d: f64| 14.0 - 0.1 * d;
        let layers: Vec<[f32; 4]> = (0..2)
            .flat_map(|_| {
                run_sigma.sigma_rho().iter().enumerate().map(|(j, &s)| {
                    let d = -s * 40.0;
                    [j as f32, -(j as f32), temp(d) as f32, 34.0]
                })
            })
            .collect();
        let columns = Columns {
            n_levels: 4,
            sigma_rho: run_sigma.sigma_rho().to_vec(),
            own_levels: false,
            depth: vec![40.0; 2],
            layers,
        };
        let nested = parent(vec![0.0, 60.0], vec![[0.0; 3]; 2], Some(columns));
        // The child: 10 levels over 60 m (20 m below the run's bed)
        let sigma = SigmaGrid::uniform(10);
        let (mut u, mut v, mut t, mut s) = ([0.0; 10], [0.0; 10], [0.0; 10], [0.0; 10]);
        let ctx = ColumnContext3D {
            time: 30.0,
            node: 0,
            position: (0.0, 0.0),
            bed: -60.0,
            eta: 0.0,
        };
        let out = ParentColumn {
            u: &mut u,
            v: &mut v,
            temp: &mut t,
            salt: &mut s,
        };
        assert!(nested.column(&ctx, &sigma, out));
        for (l, &sig) in sigma.sigma_rho().iter().enumerate() {
            let d = -sig * 60.0;
            // Held beyond the run's centres (35 m and 5 m)
            let expected = temp(d.clamp(5.0, 35.0));
            assert!(
                (t[l] - expected).abs() < 1e-5,
                "level {l} at {d} m: {} against {expected}",
                t[l]
            );
            // u is the layer index: linear between centres 10 m apart
            let index = ((35.0 - d) / 10.0).clamp(0.0, 3.0);
            assert!((u[l] - index).abs() < 1e-5 && (v[l] + index).abs() < 1e-5);
            assert_eq!(s[l], 34.0);
        }
        // Below the run's bed (d > 40 m): its bottom layer
        assert!((t[0] - temp(35.0)).abs() < 1e-5 && u[0] == 0.0);

        // Dry in the run at a frame: no column
        let columns = Columns {
            n_levels: 4,
            sigma_rho: run_sigma.sigma_rho().to_vec(),
            own_levels: false,
            depth: vec![f32::NAN, 40.0],
            layers: [[f32::NAN; 4]; 4]
                .into_iter()
                .chain([[1.0; 4]; 4])
                .collect(),
        };
        let dry = parent(vec![0.0, 60.0], vec![[0.0; 3]; 2], Some(columns));
        let out = ParentColumn {
            u: &mut u,
            v: &mut v,
            temp: &mut t,
            salt: &mut s,
        };
        assert!(!dry.column(&ctx, &sigma, out));
    }
}
