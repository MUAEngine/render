// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Deforming vertices by a skinning pose.
//!
//! The pose — one matrix per joint — is built from the scene by
//! `mua_scene::Palette`. This is the other half: bind-pose vertices in, posed
//! vertices out, in the renderer's own format.
//!
//! Plain slices rather than an asset type, for the reason in
//! [ADR-0013](https://github.com/MUAEngine/docs/blob/main/adr/0013-material-system.md):
//! a renderer that knows what glTF is has to change when a new format arrives.
//!
//! On the CPU, for the reasons in
//! [ADR-0014](https://github.com/MUAEngine/docs/blob/main/adr/0014-cpu-skinning.md).
//! The signature is a buffer in and a buffer out, so moving the loop into a
//! vertex shader changes where it runs and nothing above it.

use mua_math::{Mat4, Vec2, Vec3};
use mua_rhi::Vertex;

/// A mesh in its bind pose, as the renderer needs it.
///
/// Borrowed slices: the geometry belongs to whatever loaded it, and copying a
/// character's vertices to pass them here would defeat the point of deforming
/// into a reused buffer.
#[derive(Clone, Copy, Debug, Default)]
pub struct SkinnedMesh<'a> {
    /// Bind-pose positions.
    pub positions: &'a [Vec3],
    /// Bind-pose normals, parallel to `positions`.
    pub normals: &'a [Vec3],
    /// Texture coordinates, parallel to `positions`.
    pub uvs: &'a [Vec2],
    /// Four joint indices per vertex, into the pose.
    pub joints: &'a [[u16; 4]],
    /// Four weights per vertex, parallel to `joints`.
    pub weights: &'a [[f32; 4]],
}

impl SkinnedMesh<'_> {
    /// `true` when there is enough data to deform.
    ///
    /// A mesh with no skinning data is not an error — most meshes have none —
    /// so a caller can run every mesh of a model through one path.
    #[must_use]
    pub fn is_skinned(&self) -> bool {
        !self.joints.is_empty()
            && self.joints.len() == self.positions.len()
            && self.weights.len() == self.positions.len()
    }
}

/// Deforms a mesh by a pose, into `out`.
///
/// `out` is cleared and refilled, keeping its allocation: this runs every
/// frame, and a fresh buffer per frame is a stutter per frame.
///
/// A mesh with no skinning data, or an empty pose, is copied through in its
/// bind pose rather than refused.
pub fn skin_into(mesh: &SkinnedMesh<'_>, pose: &[Mat4], color: [u8; 4], out: &mut Vec<Vertex>) {
    out.clear();
    out.reserve(mesh.positions.len());
    let deform = mesh.is_skinned() && !pose.is_empty();

    for i in 0..mesh.positions.len() {
        let position = mesh.positions[i];
        let normal = mesh.normals.get(i).copied().unwrap_or(Vec3::Y);
        let uv = mesh.uvs.get(i).copied().unwrap_or(Vec2::new(0.0, 0.0));

        let (position, normal) = if deform {
            blend(position, normal, mesh.joints[i], mesh.weights[i], pose)
        } else {
            (position, normal)
        };
        out.push(Vertex { position, normal, uv, color });
    }
}

/// Blends one vertex through up to four joints.
fn blend(
    position: Vec3,
    normal: Vec3,
    joints: [u16; 4],
    weights: [f32; 4],
    pose: &[Mat4],
) -> (Vec3, Vec3) {
    let mut blended = Vec3::ZERO;
    let mut blended_normal = Vec3::ZERO;
    let mut total = 0.0_f32;

    for slot in 0..4 {
        let weight = weights[slot];
        // Most vertices are bound to one or two joints and the rest of the
        // four are padding, so this skips more often than not.
        if weight <= 0.0 {
            continue;
        }
        let Some(matrix) = pose.get(joints[slot] as usize) else {
            // An index past the pose is a mesh and a skeleton that do not
            // belong together. Dropping the influence keeps the rest of the
            // vertex, which is more use than a panic or a collapsed model.
            continue;
        };
        blended += matrix.transform_point3(position) * weight;
        // A normal is a direction: transformed as a point it would carry the
        // joint's translation and light the surface as if it were elsewhere.
        blended_normal += matrix.transform_vector3(normal) * weight;
        total += weight;
    }

    if total <= 1.0e-6 {
        // Every influence was dropped. The bind pose is where the vertex was
        // authored, which is the least wrong place to leave it.
        return (position, normal);
    }
    // Divided by the weight that actually applied, so a vertex whose
    // influences were partly skipped keeps its size rather than shrinking
    // toward the origin.
    let posed = blended / total;
    let normal =
        if blended_normal.length_squared() > 1.0e-12 { blended_normal.normalize() } else { normal };
    (posed, normal)
}
