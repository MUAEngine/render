// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Quads in world space that face the camera.
//!
//! A muzzle flash, an impact spark, an explosion, a health bar over an enemy's
//! head, a tree in the distance. All of them are a flat image that must look
//! the same from every angle, which means the quad turns to face the viewer
//! every frame.
//!
//! # Two kinds, and the difference matters
//!
//! **Spherical** billboards face the camera completely. Right for an
//! explosion, which has no up.
//!
//! **Cylindrical** billboards turn about a fixed axis only. Right for a tree,
//! a pillar of smoke, or a health bar: a spherical one tips over when the
//! camera looks down at it, and a forest of tipping trees is unmistakable.

use mua_math::{Mat4, Vec2, Vec3};
use mua_rhi::Vertex;

use crate::atlas::{Atlas, Region};
use crate::batch::SpriteBatch;

/// How a billboard turns to face the camera.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Facing {
    /// Faces the camera completely. An explosion has no up.
    #[default]
    Spherical,
    /// Turns about `+Y` only, so vertical things stay vertical.
    ///
    /// A spherical tree tips over when the camera looks down at it, and a
    /// forest of tipping trees is unmistakable.
    Cylindrical,
}

/// The camera basis a billboard needs.
///
/// Extracted from a view matrix once per frame, not per billboard: the
/// extraction is a transpose and three reads, and doing it ten thousand times
/// is ten thousand times more than once.
#[derive(Clone, Copy, Debug)]
pub struct CameraBasis {
    /// Camera right in world space, unit length.
    pub right: Vec3,
    /// Camera up in world space, unit length.
    pub up: Vec3,
}

impl CameraBasis {
    /// Reads the basis out of a view matrix.
    ///
    /// A view matrix maps world to camera, so its **rows** are the camera's
    /// world-space axes — which is why this reads a column of each row rather
    /// than a column. Reading the columns instead gives a basis that looks
    /// plausible and is wrong as soon as the camera rotates.
    #[must_use]
    pub fn from_view(view: &Mat4) -> Self {
        let m = view.to_cols_array();
        let right = Vec3::new(m[0], m[4], m[8]);
        let up = Vec3::new(m[1], m[5], m[9]);
        Self { right: normalize_or(right, Vec3::X), up: normalize_or(up, Vec3::Y) }
    }

    /// A basis for a camera at `eye` looking at `target`.
    ///
    /// For a caller that has the camera's placement rather than its matrix.
    #[must_use]
    pub fn looking_at(eye: Vec3, target: Vec3, world_up: Vec3) -> Self {
        let forward = normalize_or(target - eye, -Vec3::Z);
        let right = normalize_or(forward.cross(world_up), Vec3::X);
        Self { right, up: normalize_or(right.cross(forward), Vec3::Y) }
    }

    /// The basis a billboard at this position actually uses.
    fn axes(&self, facing: Facing) -> (Vec3, Vec3) {
        match facing {
            Facing::Spherical => (self.right, self.up),
            Facing::Cylindrical => {
                // Keep world up, and take right from the camera with any
                // vertical component removed — otherwise the quad leans.
                let right = Vec3::new(self.right.x, 0.0, self.right.z);
                (normalize_or(right, Vec3::X), Vec3::Y)
            }
        }
    }
}

fn normalize_or(v: Vec3, fallback: Vec3) -> Vec3 {
    if v.length_squared() > 1.0e-12 {
        v.normalize()
    } else {
        fallback
    }
}

/// Billboards waiting to be drawn.
///
/// Separate from [`SpriteBatch`] because the vertices are in **world** space
/// and are drawn with the scene's view-projection matrix, not a 2D camera.
/// Mixing them into one batch would mean one of the two is drawn with the
/// wrong matrix, which is the kind of thing that works until the camera moves.
#[derive(Clone, Debug, Default)]
pub struct BillboardBatch {
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
}

impl BillboardBatch {
    /// An empty batch.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// An empty batch with room for `quads`.
    #[must_use]
    pub fn with_capacity(quads: usize) -> Self {
        Self { vertices: Vec::with_capacity(quads * 4), indices: Vec::with_capacity(quads * 6) }
    }

    /// Empties it, keeping the allocation.
    pub fn clear(&mut self) {
        self.vertices.clear();
        self.indices.clear();
    }

    /// The vertices.
    #[must_use]
    pub fn vertices(&self) -> &[Vertex] {
        &self.vertices
    }

    /// The indices.
    #[must_use]
    pub fn indices(&self) -> &[u32] {
        &self.indices
    }

    /// How many billboards it holds.
    #[must_use]
    pub fn len(&self) -> usize {
        self.indices.len() / 6
    }

    /// `true` when there are none.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    /// Adds a billboard with explicit UVs.
    ///
    /// `size` is in world units. `rotation` turns the quad in its own plane,
    /// in radians — a spark that always points the same way looks like a decal.
    #[allow(clippy::too_many_arguments)]
    pub fn add(
        &mut self,
        camera: &CameraBasis,
        center: Vec3,
        size: Vec2,
        rotation: f32,
        facing: Facing,
        uv: (f32, f32, f32, f32),
        color: [u8; 4],
    ) {
        let (right, up) = camera.axes(facing);
        let (sin, cos) = rotation.sin_cos();
        let half_x = size.x * 0.5;
        let half_y = size.y * 0.5;
        // Rotate within the billboard's own plane.
        let x_axis = (right * cos + up * sin) * half_x;
        let y_axis = (up * cos - right * sin) * half_y;

        // Right × up points back along the camera's forward axis — that is,
        // at the viewer — so this needs no negation. The normal matters
        // because a lit backend would otherwise leave every explosion in
        // shadow.
        let normal = normalize_or(x_axis.cross(y_axis), Vec3::Z);

        let base = self.vertices.len() as u32;
        let (u0, v0, u1, v1) = uv;
        // Top-left, bottom-left, bottom-right, top-right — which is
        // counter-clockwise seen from the camera, and therefore a front face
        // under the engine's winding. A billboard wound the other way is
        // invisible with back-face culling on, and that is how most of them
        // are first written.
        let corners = [
            (center - x_axis + y_axis, u0, v0),
            (center - x_axis - y_axis, u0, v1),
            (center + x_axis - y_axis, u1, v1),
            (center + x_axis + y_axis, u1, v0),
        ];
        for (position, u, v) in corners {
            self.vertices.push(Vertex { position, normal, uv: Vec2::new(u, v), color });
        }
        self.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    /// Adds a billboard from an atlas region.
    #[allow(clippy::too_many_arguments)]
    pub fn sprite(
        &mut self,
        camera: &CameraBasis,
        atlas: &Atlas,
        region: Region,
        center: Vec3,
        size: Vec2,
        facing: Facing,
        color: [u8; 4],
    ) {
        self.add(camera, center, size, 0.0, facing, atlas.uv(region), color);
    }

    /// Sorts back to front from `eye`.
    ///
    /// Transparent billboards must be drawn far-to-near or they blend wrongly
    /// against each other — the near one writes first and the far one is then
    /// blended on top of it. Depth testing does not fix it; depth *sorting* is
    /// the fix, and it is the caller's call because a batch of opaque
    /// billboards does not need it.
    pub fn sort_back_to_front(&mut self, eye: Vec3) {
        let quads = self.len();
        if quads < 2 {
            return;
        }
        let mut order: Vec<(usize, f32)> = (0..quads)
            .map(|q| {
                let centre = self.vertices[q * 4..q * 4 + 4]
                    .iter()
                    .fold(Vec3::ZERO, |sum, v| sum + v.position)
                    * 0.25;
                (q, (centre - eye).length_squared())
            })
            .collect();
        // Farthest first. `total_cmp` rather than `partial_cmp`: a NaN
        // distance from a NaN position would otherwise make the sort order
        // inconsistent, which can panic.
        order.sort_by(|a, b| b.1.total_cmp(&a.1));

        let old = std::mem::take(&mut self.vertices);
        self.indices.clear();
        self.vertices.reserve(old.len());
        for (quad, _) in order {
            let base = self.vertices.len() as u32;
            self.vertices.extend_from_slice(&old[quad * 4..quad * 4 + 4]);
            self.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }
}

impl SpriteBatch {
    /// Appends a billboard batch's geometry, for a caller that submits one
    /// buffer.
    ///
    /// Only correct when both are drawn with the **same** matrix, which for a
    /// billboard means the scene's view-projection — a 2D camera would flatten
    /// them onto the screen. Mentioned because the compiler cannot say it.
    pub fn append_billboards(&mut self, billboards: &BillboardBatch) {
        let base = self.vertices().len() as u32;
        for vertex in billboards.vertices() {
            self.push_vertex(*vertex);
        }
        for index in billboards.indices() {
            self.push_index(base + index);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mua_math::Quat;

    fn camera_at(eye: Vec3) -> (Mat4, CameraBasis) {
        let view = Mat4::look_at_rh(eye, Vec3::ZERO, Vec3::Y);
        let basis = CameraBasis::from_view(&view);
        (view, basis)
    }

    #[test]
    fn a_billboard_faces_the_camera_from_any_angle() {
        // The whole point. Its projected shape must be the same wherever the
        // camera is — a quad that does not turn shrinks to a line edge-on.
        let proj = Mat4::perspective_rh(std::f32::consts::FRAC_PI_4, 1.0, 0.1, 100.0);
        let mut widths = Vec::new();
        for eye in [
            Vec3::new(0.0, 0.0, 5.0),
            Vec3::new(5.0, 0.0, 0.0),
            Vec3::new(3.0, 3.0, 3.0),
            Vec3::new(0.0, 0.1, -5.0),
        ] {
            let (view, basis) = camera_at(eye);
            let mut batch = BillboardBatch::new();
            batch.add(
                &basis,
                Vec3::ZERO,
                Vec2::new(1.0, 1.0),
                0.0,
                Facing::Spherical,
                (0.0, 0.0, 1.0, 1.0),
                [255; 4],
            );
            let vp = proj.mul_mat4(&view);
            let projected: Vec<Vec3> = batch
                .vertices()
                .iter()
                .map(|v| {
                    let clip = vp.mul_vec4(v.position.extend(1.0));
                    Vec3::new(clip.x / clip.w, clip.y / clip.w, clip.z / clip.w)
                })
                .collect();
            let width = projected.iter().fold(0.0_f32, |m, p| m.max(p.x))
                - projected.iter().fold(0.0_f32, |m, p| m.min(p.x));
            widths.push(width);
        }
        let first = widths[0];
        for (i, w) in widths.iter().enumerate() {
            assert!((w - first).abs() < 0.05, "view {i} projected {w} against {first}");
        }
    }

    #[test]
    fn a_cylindrical_billboard_stays_upright_when_looked_down_at() {
        // A spherical one tips over, and a forest of tipping trees is
        // unmistakable.
        let (_, basis) = camera_at(Vec3::new(0.0, 10.0, 1.0));
        let mut batch = BillboardBatch::new();
        batch.add(
            &basis,
            Vec3::ZERO,
            Vec2::new(1.0, 2.0),
            0.0,
            Facing::Cylindrical,
            (0.0, 0.0, 1.0, 1.0),
            [255; 4],
        );
        let top = batch.vertices()[0].position;
        let bottom = batch.vertices()[1].position;
        assert!((top.y - 1.0).abs() < 1e-4, "the top should be straight up: {top:?}");
        assert!((bottom.y + 1.0).abs() < 1e-4, "{bottom:?}");
    }

    #[test]
    fn a_spherical_billboard_does_tip_which_is_the_difference() {
        let (_, basis) = camera_at(Vec3::new(0.0, 10.0, 1.0));
        let mut batch = BillboardBatch::new();
        batch.add(
            &basis,
            Vec3::ZERO,
            Vec2::new(1.0, 2.0),
            0.0,
            Facing::Spherical,
            (0.0, 0.0, 1.0, 1.0),
            [255; 4],
        );
        let top = batch.vertices()[0].position;
        assert!(top.z.abs() > 0.5, "looking down, a spherical quad lies flat: {top:?}");
    }

    #[test]
    fn the_basis_comes_from_the_views_rows_not_its_columns() {
        // A view matrix maps world to camera, so its rows are the camera's
        // world axes. Reading the columns gives a basis that looks plausible
        // and is wrong the moment the camera rotates.
        let view = Mat4::look_at_rh(Vec3::new(5.0, 0.0, 0.0), Vec3::ZERO, Vec3::Y);
        let basis = CameraBasis::from_view(&view);
        // Looking down -X from +X: camera right is -Z in world space.
        assert!((basis.right.z + 1.0).abs() < 1e-4, "{:?}", basis.right);
        assert!((basis.up.y - 1.0).abs() < 1e-4, "{:?}", basis.up);
    }

    #[test]
    fn looking_at_agrees_with_the_view_matrix() {
        let eye = Vec3::new(2.0, 3.0, -4.0);
        let from_matrix = CameraBasis::from_view(&Mat4::look_at_rh(eye, Vec3::ZERO, Vec3::Y));
        let direct = CameraBasis::looking_at(eye, Vec3::ZERO, Vec3::Y);
        assert!((from_matrix.right - direct.right).length() < 1e-4);
        assert!((from_matrix.up - direct.up).length() < 1e-4);
    }

    #[test]
    fn rotation_turns_the_quad_in_its_own_plane() {
        // A spark that always points the same way looks like a decal.
        let (_, basis) = camera_at(Vec3::new(0.0, 0.0, 5.0));
        let mut plain = BillboardBatch::new();
        plain.add(
            &basis,
            Vec3::ZERO,
            Vec2::new(2.0, 1.0),
            0.0,
            Facing::Spherical,
            (0.0, 0.0, 1.0, 1.0),
            [255; 4],
        );
        let mut turned = BillboardBatch::new();
        turned.add(
            &basis,
            Vec3::ZERO,
            Vec2::new(2.0, 1.0),
            std::f32::consts::FRAC_PI_2,
            Facing::Spherical,
            (0.0, 0.0, 1.0, 1.0),
            [255; 4],
        );
        // A quarter turn swaps the quad's width and height.
        let width = |b: &BillboardBatch| {
            b.vertices().iter().fold(0.0_f32, |m, v| m.max(v.position.x))
                - b.vertices().iter().fold(0.0_f32, |m, v| m.min(v.position.x))
        };
        assert!((width(&plain) - 2.0).abs() < 1e-4);
        assert!((width(&turned) - 1.0).abs() < 1e-4, "{}", width(&turned));
    }

    #[test]
    fn a_degenerate_camera_does_not_produce_nan_vertices() {
        // An eye at the target, which happens for one frame when something
        // teleports the camera.
        let basis = CameraBasis::looking_at(Vec3::ZERO, Vec3::ZERO, Vec3::Y);
        let mut batch = BillboardBatch::new();
        batch.add(
            &basis,
            Vec3::ZERO,
            Vec2::new(1.0, 1.0),
            0.0,
            Facing::Spherical,
            (0.0, 0.0, 1.0, 1.0),
            [255; 4],
        );
        for v in batch.vertices() {
            assert!(
                v.position.x.is_finite() && v.position.y.is_finite() && v.position.z.is_finite()
            );
        }
    }

    #[test]
    fn sorting_puts_the_farthest_first() {
        // Transparent billboards blend wrongly near-to-far: the near one writes
        // first and the far one is blended on top of it.
        let (_, basis) = camera_at(Vec3::new(0.0, 0.0, 10.0));
        let mut batch = BillboardBatch::new();
        for z in [0.0, 5.0, -5.0] {
            batch.add(
                &basis,
                Vec3::new(0.0, 0.0, z),
                Vec2::new(1.0, 1.0),
                0.0,
                Facing::Spherical,
                (0.0, 0.0, 1.0, 1.0),
                [255; 4],
            );
        }
        batch.sort_back_to_front(Vec3::new(0.0, 0.0, 10.0));
        let z_order: Vec<f32> =
            (0..batch.len()).map(|q| batch.vertices()[q * 4].position.z).collect();
        assert_eq!(z_order, vec![-5.0, 0.0, 5.0], "farthest from the eye first");
        assert_eq!(batch.len(), 3, "sorting must not lose or add quads");
    }

    #[test]
    fn sorting_an_empty_or_single_batch_does_nothing() {
        let mut batch = BillboardBatch::new();
        batch.sort_back_to_front(Vec3::ZERO);
        assert!(batch.is_empty());

        let (_, basis) = camera_at(Vec3::new(0.0, 0.0, 5.0));
        batch.add(
            &basis,
            Vec3::ZERO,
            Vec2::ONE,
            0.0,
            Facing::Spherical,
            (0.0, 0.0, 1.0, 1.0),
            [255; 4],
        );
        batch.sort_back_to_front(Vec3::ZERO);
        assert_eq!(batch.len(), 1);
    }

    #[test]
    fn a_billboards_normal_faces_the_camera() {
        // Or a lit backend leaves every explosion in shadow.
        let eye = Vec3::new(3.0, 4.0, 5.0);
        let (_, basis) = camera_at(eye);
        let mut batch = BillboardBatch::new();
        batch.add(
            &basis,
            Vec3::ZERO,
            Vec2::ONE,
            0.0,
            Facing::Spherical,
            (0.0, 0.0, 1.0, 1.0),
            [255; 4],
        );
        let normal = batch.vertices()[0].normal;
        let to_eye = eye.normalize();
        assert!(normal.dot(to_eye) > 0.9, "{normal:?} against {to_eye:?}");
    }

    #[test]
    fn clearing_keeps_the_allocation() {
        let (_, basis) = camera_at(Vec3::new(0.0, 0.0, 5.0));
        let mut batch = BillboardBatch::with_capacity(32);
        let capacity = batch.vertices.capacity();
        for i in 0..32 {
            batch.add(
                &basis,
                Vec3::new(i as f32, 0.0, 0.0),
                Vec2::ONE,
                0.0,
                Facing::Spherical,
                (0.0, 0.0, 1.0, 1.0),
                [255; 4],
            );
        }
        batch.clear();
        assert!(batch.is_empty());
        assert_eq!(batch.vertices.capacity(), capacity);
    }

    #[test]
    fn appending_into_a_sprite_batch_rebases_the_indices() {
        let (_, basis) = camera_at(Vec3::new(0.0, 0.0, 5.0));
        let mut billboards = BillboardBatch::new();
        billboards.add(
            &basis,
            Vec3::ZERO,
            Vec2::ONE,
            0.0,
            Facing::Spherical,
            (0.0, 0.0, 1.0, 1.0),
            [255; 4],
        );

        let mut sprites = SpriteBatch::new();
        sprites.rect(0.0, 0.0, 1.0, 1.0, [255; 4]);
        sprites.append_billboards(&billboards);

        assert_eq!(sprites.quad_count(), 2);
        assert!(sprites.indices().iter().all(|i| (*i as usize) < sprites.vertices().len()));
        assert_eq!(&sprites.indices()[6..], &[4, 5, 6, 4, 6, 7]);
    }

    #[test]
    fn a_quaternion_oriented_camera_gives_the_same_basis() {
        // The path a game actually takes: a camera with an orientation rather
        // than a look-at target.
        let rotation = Quat::from_axis_angle(Vec3::Y, 0.9);
        let eye = rotation.mul_vec3(Vec3::new(0.0, 0.0, 5.0));
        let a = CameraBasis::looking_at(eye, Vec3::ZERO, Vec3::Y);
        let b = CameraBasis::from_view(&Mat4::look_at_rh(eye, Vec3::ZERO, Vec3::Y));
        assert!((a.right - b.right).length() < 1e-4, "{:?} {:?}", a.right, b.right);
    }
}
