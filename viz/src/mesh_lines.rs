//! The mesh the solution lives on: its elements' edges on the water, and another
//! run's mesh beside them.
//!
//! X draws every element's four edges on the water surface, as ribbons a few pixels
//! wide (as the bed's contours: 1-pixel lines vanish at high resolution). They ride
//! the surface as it moves and follow the camera's distance, so the refinement around
//! a farm or a pen reads from the whole domain down to one cage.
//!
//! With `--mesh-of FILE` the mesh of another run's snapshot file is drawn too, in
//! orange, at the water's mean level: the parent of a nested box (`[boundary.run]`,
//! `docs/nesting-in-a-run.md`) under the box's own mesh, each placed through its own
//! projection. The two coasts and the two resolutions can then be compared where the
//! box's faces lie: where the parent's mesh has land under the box's water, the
//! box's nodes take the parent's nearest point. The mesh is shown from the start
//! then.
//!
//! The photo view ([`crate::photo`]) hides the lines.

use std::collections::HashSet;
use std::path::Path;

use bevy::asset::RenderAssetUsages;
use bevy::camera::visibility::NoFrustumCulling;
use bevy::mesh::{Indices, PrimitiveTopology};
use bevy::prelude::*;
use dgcom::io::{CoordinateProjection, SnapshotReader};

use crate::actions::{Act, Action};
use crate::camera::OrbitCamera;
use crate::field::{Field, Frame, Nodes};
use crate::photo::Photo;
use crate::scenario::Scenario;
use crate::screen::{RUN, RunResources, Screen, Viewing};
use crate::solver::H_DRY;

pub struct MeshLinesPlugin;

impl Plugin for MeshLinesPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(OnEnter(Screen::Viewer), spawn)
            .add_systems(
                Update,
                (toggle, rebuild.after(crate::field::interpolate))
                    .chain()
                    .in_set(Viewing),
            )
            .run_resource::<MeshLines>()
            .run_resource::<Edges>();
    }
}

/// Whether the mesh is shown, and the other run's mesh (`--mesh-of`).
#[derive(Resource, Clone, Debug, Default)]
pub struct MeshLines {
    pub on: bool,
    /// The other mesh's edges: world (X, Z) of their ends
    other: Vec<[Vec2; 2]>,
}

impl MeshLines {
    /// The mesh view of a run on `scenario`: off, or with the mesh of the snapshot
    /// file `other` on, placed in the run's frame through both projections (as it
    /// is where neither run is placed). Only its edges within the run's bounds
    /// `(lo, hi)` (m) and half their size around them are kept.
    pub fn new(
        scenario: &Scenario,
        frame: &Frame,
        (lo, hi): ([f64; 2], [f64; 2]),
        other: Option<&Path>,
    ) -> Result<Self, String> {
        let Some(path) = other else {
            return Ok(Self::default());
        };
        let says = |e: &dyn std::fmt::Display| format!("--mesh-of {}: {e}", path.display());
        let header = SnapshotReader::open(path)
            .map_err(|e| says(&e))?
            .into_header();
        let place: Box<dyn Fn([f64; 2]) -> [f64; 2]> =
            match (header.projection(), scenario.projection) {
                (Some(theirs), Some(ours)) => Box::new(move |[x, y]| {
                    let (lat, lon) = theirs.xy_to_geo(x, y);
                    let (x, y) = ours.geo_to_xy(lat, lon);
                    [x, y]
                }),
                (None, None) => Box::new(|p| p),
                _ => {
                    return Err(says(
                        &"one of the two runs is placed on the Earth and the other is not",
                    ));
                }
            };
        let margin = [0.5 * (hi[0] - lo[0]), 0.5 * (hi[1] - lo[1])];
        let near =
            |p: [f64; 2]| (0..2).all(|d| p[d] >= lo[d] - margin[d] && p[d] <= hi[d] + margin[d]);
        let mesh = &header.mesh;
        let at: Vec<[f64; 2]> = mesh.vertices.iter().map(|&v| place(v)).collect();
        let mut seen = HashSet::new();
        let mut edges = Vec::new();
        for element in &mesh.elements {
            for corner in 0..4 {
                let (a, b) = (element[corner], element[(corner + 1) % 4]);
                if (near(at[a]) || near(at[b])) && seen.insert((a.min(b), a.max(b))) {
                    let end = |p: [f64; 2]| frame.world(p, 0.0).xz();
                    edges.push([end(at[a]), end(at[b])]);
                }
            }
        }
        if edges.is_empty() {
            return Err(says(&"its mesh does not reach this run's domain"));
        }
        Ok(Self {
            on: true,
            other: edges,
        })
    }

    /// Whether another run's mesh is drawn with this run's.
    pub fn has_other(&self) -> bool {
        !self.other.is_empty()
    }
}

/// The run's own edges and the two ribbon meshes.
#[derive(Resource)]
struct Edges {
    /// The two nodes at the ends of every edge of an element, each edge once
    own: Vec<[usize; 2]>,
    own_mesh: Handle<Mesh>,
    other_mesh: Handle<Mesh>,
    /// The width the ribbons were last built at, 0 before the first build
    width: f32,
}

#[derive(Component)]
struct MeshRibbons;

/// Ribbon width per unit of camera distance: about 2 pixels on a 1080-line screen.
const WIDTH_PER_DISTANCE: f32 = 0.0016;
const OWN: [f32; 4] = [0.96, 0.98, 1.0, 1.0];
const OTHER: [f32; 4] = [1.0, 0.55, 0.12, 1.0];

/// Each element's four edges between its corner nodes, an edge two elements share
/// once (by its midpoint, to the centimetre).
fn element_edges(nodes: &Nodes) -> Vec<[usize; 2]> {
    let n1 = nodes.n_1d;
    let corners = [0, n1 - 1, n1 * n1 - 1, n1 * (n1 - 1)];
    let mut seen = HashSet::new();
    let mut edges = Vec::with_capacity(2 * nodes.n_elements);
    for k in 0..nodes.n_elements {
        let base = k * nodes.n_nodes;
        for c in 0..4 {
            let (a, b) = (base + corners[c], base + corners[(c + 1) % 4]);
            let mid = 50.0 * (nodes.xz[a] + nodes.xz[b]);
            if seen.insert((mid.x.round() as i64, mid.y.round() as i64)) {
                edges.push([a, b]);
            }
        }
    }
    edges
}

/// Flat ribbons `width` wide along segments given by the world (X, Z) and the
/// height of each end, lifted `width` clear of what they lie on.
fn ribbons(
    segments: impl Iterator<Item = ([Vec2; 2], [f32; 2])>,
    width: f32,
    colour: [f32; 4],
) -> Mesh {
    let (mut positions, mut indices) = (Vec::new(), Vec::new());
    let half = 0.5 * width;
    for ([p0, p1], [y0, y1]) in segments {
        let along = (p1 - p0).normalize_or_zero();
        let side = Vec2::new(-along.y, along.x) * half;
        let base = positions.len() as u32;
        for (p, y) in [
            (p0 - side, y0),
            (p0 + side, y0),
            (p1 + side, y1),
            (p1 - side, y1),
        ] {
            positions.push([p.x, y + width, p.y]);
        }
        indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    let normals = vec![[0.0, 1.0, 0.0]; positions.len()];
    let colours = vec![colour; positions.len()];
    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
    .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, colours)
    .with_inserted_indices(Indices::U32(indices))
}

fn spawn(
    mut commands: Commands,
    nodes: Res<Nodes>,
    lines: Res<MeshLines>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let material = materials.add(StandardMaterial {
        unlit: true,
        double_sided: true,
        cull_mode: None,
        ..default()
    });
    let empty = || ribbons(std::iter::empty(), 1.0, OWN);
    let (own_mesh, other_mesh) = (meshes.add(empty()), meshes.add(empty()));
    let visibility = if lines.on {
        Visibility::Inherited
    } else {
        Visibility::Hidden
    };
    for (name, mesh) in [
        ("Mesh edges", &own_mesh),
        ("Other mesh's edges", &other_mesh),
    ] {
        commands.spawn((
            RUN,
            Name::new(name),
            MeshRibbons,
            Mesh3d(mesh.clone()),
            MeshMaterial3d(material.clone()),
            visibility,
            NoFrustumCulling,
        ));
    }
    commands.insert_resource(Edges {
        own: element_edges(&nodes),
        own_mesh,
        other_mesh,
        width: 0.0,
    });
}

fn toggle(
    mut acts: MessageReader<Act>,
    photo: Res<Photo>,
    lines: Option<ResMut<MeshLines>>,
    edges: Option<ResMut<Edges>>,
    mut ribbons: Query<&mut Visibility, With<MeshRibbons>>,
) {
    let Some(mut lines) = lines else { return };
    let toggles = acts.read().filter(|a| a.0 == Action::Mesh).count();
    if toggles % 2 == 1 {
        lines.on = !lines.on;
        // Shown again: built for the field and the camera as they are now
        if let Some(mut edges) = edges {
            edges.width = 0.0;
        }
    } else if !photo.is_changed() {
        return;
    }
    for mut visibility in &mut ribbons {
        *visibility = if lines.on && !photo.on {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };
    }
}

/// Rebuilds the ribbons on the water as it is shown: when the field changes, and
/// when the camera's distance changes their width by a fifth.
fn rebuild(
    camera: Query<&OrbitCamera>,
    lines: Option<Res<MeshLines>>,
    edges: Option<ResMut<Edges>>,
    field: Res<Field>,
    nodes: Res<Nodes>,
    frame: Res<Frame>,
    mut meshes: ResMut<Assets<Mesh>>,
) {
    let (Some(lines), Some(mut edges), Ok(camera)) = (lines, edges, camera.single()) else {
        return;
    };
    if !lines.on || field.eta.len() != nodes.xz.len() {
        return;
    }
    let width = WIDTH_PER_DISTANCE * camera.distance;
    let resized = edges.width == 0.0 || !(0.8..1.25).contains(&(width / edges.width));
    if !(resized || field.is_changed()) {
        return;
    }
    let width = if resized { width } else { edges.width };
    edges.width = width;
    let own = ribbons(
        edges.own.iter().map(|&[a, b]| {
            (
                [nodes.xz[a], nodes.xz[b]],
                [field.eta[a] * frame.vz, field.eta[b] * frame.vz],
            )
        }),
        width,
        OWN,
    );
    if let Some(mut mesh) = meshes.get_mut(&edges.own_mesh) {
        *mesh = own;
    }
    if lines.has_other() {
        // At the mean level of the water (the nodes that are not dry)
        let (sum, n) = field
            .eta
            .iter()
            .zip(&nodes.bed)
            .filter(|&(&eta, &bed)| eta - bed > H_DRY)
            .fold((0.0_f64, 0_usize), |(sum, n), (&eta, _)| {
                (sum + f64::from(eta), n + 1)
            });
        let level = (sum / n.max(1) as f64) as f32 * frame.vz;
        let other = ribbons(
            lines.other.iter().map(|&ends| (ends, [level; 2])),
            width,
            OTHER,
        );
        if let Some(mut mesh) = meshes.get_mut(&edges.other_mesh) {
            *mesh = other;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Ribbons are one quad per segment, `width` wide across it, each end at its own
    /// height, lifted by the width.
    #[test]
    fn a_segment_is_one_quad_across_its_width_with_each_ends_height() {
        let mesh = ribbons(
            [([Vec2::new(0.0, 0.0), Vec2::new(10.0, 0.0)], [1.0, 3.0])].into_iter(),
            0.5,
            OWN,
        );
        let positions = mesh
            .attribute(Mesh::ATTRIBUTE_POSITION)
            .and_then(|a| a.as_float3())
            .unwrap();
        assert_eq!(
            positions,
            &[
                [0.0, 1.5, -0.25],
                [0.0, 1.5, 0.25],
                [10.0, 3.5, 0.25],
                [10.0, 3.5, -0.25]
            ]
        );
        assert_eq!(mesh.indices().unwrap().len(), 6);
    }
}
