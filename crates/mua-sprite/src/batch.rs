// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Accumulating quads into one draw.

use mua_math::{Mat4, Vec2, Vec3};
use mua_rhi::Vertex;

use crate::atlas::{Atlas, Region};

/// An orthographic camera in pixel coordinates.
///
/// `(0, 0)` is the **top-left** and one unit is one pixel, which is what every
/// sprite sheet, font and UI layout already assumes. The Y flip lives in this
/// one matrix rather than in every call site — which is the only way it stays
/// right, because a flip applied twice is invisible until something is
/// off-centre.
#[derive(Clone, Copy, Debug)]
pub struct Camera2d {
    left: f32,
    top: f32,
    width: f32,
    height: f32,
}

impl Camera2d {
    /// A camera showing exactly a screen of this size.
    #[must_use]
    pub fn for_screen(width: u32, height: u32) -> Self {
        Self { left: 0.0, top: 0.0, width: width.max(1) as f32, height: height.max(1) as f32 }
    }

    /// A camera showing `width` × `height` pixels starting at `left, top`.
    ///
    /// Scrolling a 2D level is moving this, not moving every sprite.
    #[must_use]
    pub fn new(left: f32, top: f32, width: f32, height: f32) -> Self {
        Self { left, top, width: width.max(1.0), height: height.max(1.0) }
    }

    /// Moves the view.
    #[must_use]
    pub fn translated(self, dx: f32, dy: f32) -> Self {
        Self { left: self.left + dx, top: self.top + dy, ..self }
    }

    /// The view-projection matrix.
    #[must_use]
    pub fn matrix(&self) -> Mat4 {
        // `bottom` and `top` swapped is the Y flip: screen Y grows downward,
        // NDC Y grows upward.
        Mat4::orthographic_rh(
            self.left,
            self.left + self.width,
            self.top + self.height,
            self.top,
            // Depth is unused in 2D, but the range must contain 0 or every
            // sprite is clipped away — which looks exactly like "the batch is
            // empty".
            -1.0,
            1.0,
        )
    }

    /// Converts a screen pixel to a world position under this camera.
    ///
    /// For hit-testing a click against sprites, which is the 2D half of
    /// [`mua_math::ray_through_pixel`].
    #[must_use]
    pub fn screen_to_world(&self, x: f32, y: f32, screen_width: u32, screen_height: u32) -> Vec2 {
        let sx = x / screen_width.max(1) as f32;
        let sy = y / screen_height.max(1) as f32;
        Vec2::new(self.left + sx * self.width, self.top + sy * self.height)
    }
}

/// Quads waiting to be drawn.
///
/// One batch holds one texture's worth of geometry. Two textures are two
/// batches, or one atlas — which is what atlases are for.
#[derive(Clone, Debug)]
pub struct SpriteBatch {
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
    /// Where an untextured quad samples from.
    white_uv: (f32, f32, f32, f32),
}

impl Default for SpriteBatch {
    fn default() -> Self {
        Self {
            vertices: Vec::new(),
            indices: Vec::new(),
            // The built-in font's white texel, because that is the texture the
            // application loop binds unless told otherwise. A batch drawn
            // against a different atlas says so with
            // [`SpriteBatch::set_white_uv`].
            white_uv: crate::text::builtin_white_uv(),
        }
    }
}

impl SpriteBatch {
    /// An empty batch.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Points untextured quads at a white texel of the bound texture.
    ///
    /// One texture is bound per batch, so a rectangle still samples it. Aimed
    /// at a texel that is not white, every [`SpriteBatch::rect`] comes out
    /// that texel's colour — black, for the gap between glyphs.
    pub fn set_white_uv(&mut self, uv: (f32, f32, f32, f32)) {
        self.white_uv = uv;
    }

    /// Where untextured quads sample from.
    #[must_use]
    pub const fn white_uv(&self) -> (f32, f32, f32, f32) {
        self.white_uv
    }

    /// An empty batch with room for `quads` quads.
    ///
    /// A HUD rebuilt every frame should reserve once and [`SpriteBatch::clear`]
    /// afterwards, so the per-frame cost is a memcpy rather than a series of
    /// reallocations.
    #[must_use]
    pub fn with_capacity(quads: usize) -> Self {
        Self {
            vertices: Vec::with_capacity(quads * 4),
            indices: Vec::with_capacity(quads * 6),
            ..Self::default()
        }
    }

    /// Empties it, keeping the allocation.
    pub fn clear(&mut self) {
        self.vertices.clear();
        self.indices.clear();
    }

    /// The vertices, ready for [`mua_rhi::DrawCall`].
    #[must_use]
    pub fn vertices(&self) -> &[Vertex] {
        &self.vertices
    }

    /// The indices.
    #[must_use]
    pub fn indices(&self) -> &[u32] {
        &self.indices
    }

    /// How many quads it holds.
    #[must_use]
    pub fn quad_count(&self) -> usize {
        self.indices.len() / 6
    }

    /// `true` when nothing has been added.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    /// Adds a quad with explicit UVs.
    ///
    /// The one primitive everything else here is written in terms of.
    #[allow(clippy::too_many_arguments)]
    pub fn quad(
        &mut self,
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        uv: (f32, f32, f32, f32),
        color: [u8; 4],
    ) {
        let base = self.vertices.len() as u32;
        let (u0, v0, u1, v1) = uv;
        // Counter-clockwise in NDC after the camera's Y flip, which is what the
        // RHI calls a front face. A 2D batch drawn with back-face culling on
        // would otherwise vanish.
        let corners = [
            (x, y, u0, v0),
            (x, y + height, u0, v1),
            (x + width, y + height, u1, v1),
            (x + width, y, u1, v0),
        ];
        for (px, py, u, v) in corners {
            self.vertices.push(Vertex {
                position: Vec3::new(px, py, 0.0),
                // Facing the camera, so a lit backend shades it fully rather
                // than leaving the HUD in shadow.
                normal: Vec3::Z,
                uv: Vec2::new(u, v),
                color,
            });
        }
        self.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    /// Adds a sprite from an atlas region.
    pub fn sprite(
        &mut self,
        atlas: &Atlas,
        region: Region,
        x: f32,
        y: f32,
        scale: f32,
        color: [u8; 4],
    ) {
        self.quad(
            x,
            y,
            region.width as f32 * scale,
            region.height as f32 * scale,
            atlas.uv(region),
            color,
        );
    }

    /// Adds a sprite by region index, ignoring an index that does not exist.
    ///
    /// Ignoring rather than panicking: an animation that outruns its sheet
    /// should drop a frame, not take the game down.
    pub fn sprite_index(
        &mut self,
        atlas: &Atlas,
        index: usize,
        x: f32,
        y: f32,
        scale: f32,
        color: [u8; 4],
    ) {
        if let Some(region) = atlas.region(index) {
            self.sprite(atlas, region, x, y, scale, color);
        }
    }

    /// Appends one vertex. For another batch type building on this one.
    pub(crate) fn push_vertex(&mut self, vertex: Vertex) {
        self.vertices.push(vertex);
    }

    /// Appends one index, already rebased.
    pub(crate) fn push_index(&mut self, index: u32) {
        self.indices.push(index);
    }

    /// Appends another batch's geometry, rebasing its indices.
    ///
    /// For a caller that builds its UI in one batch and submits through
    /// another — the editor draws into its own and hands it to the
    /// application loop. Only correct when both are drawn with the **same**
    /// matrix, which the compiler cannot check.
    pub fn append(&mut self, other: &Self) {
        let base = self.vertices.len() as u32;
        self.vertices.extend_from_slice(&other.vertices);
        self.indices.extend(other.indices.iter().map(|i| base + i));
    }

    /// Adds an untextured rectangle.
    ///
    /// UVs of zero, so it samples the texture's first texel. A batch of these
    /// is drawn with no texture bound, or against a 1×1 white texture when it
    /// shares a draw with sprites.
    pub fn rect(&mut self, x: f32, y: f32, width: f32, height: f32, color: [u8; 4]) {
        self.quad(x, y, width, height, self.white_uv, color);
    }

    /// Adds a rectangle outline of `thickness` pixels, drawn inside the bounds.
    pub fn border(
        &mut self,
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        thickness: f32,
        color: [u8; 4],
    ) {
        let t = thickness.max(0.0).min(width.min(height) / 2.0);
        if t <= 0.0 {
            return;
        }
        self.rect(x, y, width, t, color);
        self.rect(x, y + height - t, width, t, color);
        self.rect(x, y + t, t, height - t * 2.0, color);
        self.rect(x + width - t, y + t, t, height - t * 2.0, color);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_quad_is_four_vertices_and_six_indices() {
        let mut batch = SpriteBatch::new();
        batch.rect(0.0, 0.0, 10.0, 10.0, [255, 255, 255, 255]);
        assert_eq!(batch.vertices().len(), 4);
        assert_eq!(batch.indices().len(), 6);
        assert_eq!(batch.quad_count(), 1);
    }

    #[test]
    fn quads_index_their_own_vertices() {
        // The classic batching bug: the second quad reusing the first's
        // indices, which draws it on top of the first and looks like nothing
        // was added.
        let mut batch = SpriteBatch::new();
        batch.rect(0.0, 0.0, 10.0, 10.0, [255; 4]);
        batch.rect(20.0, 0.0, 10.0, 10.0, [255; 4]);
        assert_eq!(batch.quad_count(), 2);
        assert_eq!(&batch.indices()[6..], &[4, 5, 6, 4, 6, 7]);
        assert!(batch.indices().iter().all(|i| (*i as usize) < batch.vertices().len()));
    }

    #[test]
    fn a_quad_winds_counter_clockwise_after_the_camera_flip() {
        // A 2D batch drawn with back-face culling on would otherwise vanish.
        let mut batch = SpriteBatch::new();
        batch.rect(10.0, 20.0, 30.0, 40.0, [255; 4]);
        let camera = Camera2d::for_screen(640, 480);
        let m = camera.matrix();

        let p: Vec<Vec3> =
            batch.vertices().iter().map(|v| m.transform_point3(v.position)).collect();
        // Signed area of the first triangle in NDC, counter-clockwise positive.
        let area = (p[1].x - p[0].x) * (p[2].y - p[0].y) - (p[1].y - p[0].y) * (p[2].x - p[0].x);
        assert!(area > 0.0, "the quad is wound backwards: area {area}");
    }

    #[test]
    fn the_camera_puts_the_origin_at_the_top_left() {
        // Pixel (0,0) must land at NDC (-1, +1). Getting this upside down is
        // invisible until something is off-centre.
        let camera = Camera2d::for_screen(800, 600);
        let m = camera.matrix();
        let top_left = m.transform_point3(Vec3::new(0.0, 0.0, 0.0));
        assert!((top_left.x + 1.0).abs() < 1e-5, "{top_left:?}");
        assert!((top_left.y - 1.0).abs() < 1e-5, "{top_left:?}");

        let bottom_right = m.transform_point3(Vec3::new(800.0, 600.0, 0.0));
        assert!((bottom_right.x - 1.0).abs() < 1e-5, "{bottom_right:?}");
        assert!((bottom_right.y + 1.0).abs() < 1e-5, "{bottom_right:?}");
    }

    #[test]
    fn a_sprite_at_z_zero_is_inside_the_depth_range() {
        // A depth range that excludes 0 clips every sprite away, which looks
        // exactly like an empty batch.
        let m = Camera2d::for_screen(100, 100).matrix();
        let p = m.transform_point3(Vec3::new(50.0, 50.0, 0.0));
        assert!((0.0..=1.0).contains(&p.z), "z = {} is outside [0,1]", p.z);
    }

    #[test]
    fn scrolling_moves_the_view_not_the_sprites() {
        let camera = Camera2d::for_screen(320, 240).translated(100.0, 0.0);
        let m = camera.matrix();
        // A sprite at x=100 is now at the left edge.
        let p = m.transform_point3(Vec3::new(100.0, 0.0, 0.0));
        assert!((p.x + 1.0).abs() < 1e-5, "{p:?}");
    }

    #[test]
    fn a_click_maps_back_to_a_world_position() {
        let camera = Camera2d::new(50.0, 25.0, 320.0, 240.0);
        let p = camera.screen_to_world(640.0, 0.0, 1280, 480);
        assert!((p.x - 210.0).abs() < 1e-4, "{p:?}");
        assert!((p.y - 25.0).abs() < 1e-4, "{p:?}");
    }

    #[test]
    fn a_sprite_takes_its_uvs_from_the_atlas() {
        let atlas = Atlas::grid(64, 64, 32, 32);
        let mut batch = SpriteBatch::new();
        batch.sprite(&atlas, atlas.region(3).expect("cell"), 0.0, 0.0, 2.0, [255; 4]);
        let v = batch.vertices();
        assert!((v[0].uv.x - 0.5).abs() < 1e-6, "{:?}", v[0].uv);
        assert!((v[2].uv.x - 1.0).abs() < 1e-6);
        // Scale 2 on a 32-pixel cell is 64 pixels on screen.
        assert!((v[2].position.x - 64.0).abs() < 1e-5, "{:?}", v[2].position);
    }

    #[test]
    fn a_sprite_index_past_the_end_is_dropped_rather_than_panicking() {
        // An animation that outruns its sheet should drop a frame, not take
        // the game down.
        let atlas = Atlas::grid(32, 32, 16, 16);
        let mut batch = SpriteBatch::new();
        batch.sprite_index(&atlas, 99, 0.0, 0.0, 1.0, [255; 4]);
        assert!(batch.is_empty());
    }

    #[test]
    fn a_border_is_four_rectangles_inside_the_bounds() {
        let mut batch = SpriteBatch::new();
        batch.border(10.0, 10.0, 100.0, 50.0, 2.0, [255; 4]);
        assert_eq!(batch.quad_count(), 4);
        for v in batch.vertices() {
            assert!(v.position.x >= 10.0 && v.position.x <= 110.0, "{:?}", v.position);
            assert!(v.position.y >= 10.0 && v.position.y <= 60.0, "{:?}", v.position);
        }
    }

    #[test]
    fn a_border_thicker_than_its_box_does_not_invert() {
        let mut batch = SpriteBatch::new();
        batch.border(0.0, 0.0, 10.0, 10.0, 999.0, [255; 4]);
        for v in batch.vertices() {
            assert!(v.position.x >= 0.0 && v.position.x <= 10.0, "{:?}", v.position);
        }
    }

    #[test]
    fn clearing_keeps_the_allocation() {
        // A HUD rebuilt every frame should cost a memcpy, not a reallocation.
        let mut batch = SpriteBatch::with_capacity(64);
        let capacity = batch.vertices.capacity();
        for i in 0..64 {
            batch.rect(i as f32, 0.0, 1.0, 1.0, [255; 4]);
        }
        batch.clear();
        assert!(batch.is_empty());
        assert_eq!(batch.vertices.capacity(), capacity, "it reallocated");
    }
    #[test]
    fn a_rectangle_samples_the_white_texel_not_the_corner() {
        // UV (0, 0) is the top-left of the font atlas — the blank part of the
        // first glyph — so a rectangle aimed there is drawn in nothing.
        let mut batch = SpriteBatch::new();
        batch.rect(0.0, 0.0, 10.0, 10.0, [200, 30, 30, 255]);
        let uv = batch.vertices()[0].uv;
        assert!(uv.x > 0.0, "{uv:?}");
        assert_eq!((uv.x, uv.y), (batch.white_uv().0, batch.white_uv().1));
    }

    #[test]
    fn every_corner_of_a_rectangle_samples_the_same_texel() {
        // A degenerate UV: filtering across a cell edge would fringe the panel
        // with whatever glyph sits next to the white cell.
        let mut batch = SpriteBatch::new();
        batch.rect(0.0, 0.0, 10.0, 10.0, [200, 30, 30, 255]);
        let first = batch.vertices()[0].uv;
        assert!(batch.vertices().iter().all(|v| v.uv == first));
    }

    #[test]
    fn a_batch_can_be_pointed_at_another_atlas() {
        let mut batch = SpriteBatch::new();
        batch.set_white_uv((0.25, 0.75, 0.25, 0.75));
        batch.rect(0.0, 0.0, 1.0, 1.0, [255; 4]);
        assert!((batch.vertices()[0].uv.x - 0.25).abs() < 1e-6);
    }

    #[test]
    fn clearing_keeps_the_white_texel() {
        // Otherwise the first frame is right and every frame after it is black.
        let mut batch = SpriteBatch::new();
        batch.set_white_uv((0.25, 0.75, 0.25, 0.75));
        batch.clear();
        assert_eq!(batch.white_uv(), (0.25, 0.75, 0.25, 0.75));
    }

    #[test]
    fn a_reserved_batch_is_pointed_at_the_white_texel_too() {
        // `with_capacity` built its own struct literal, which is exactly how a
        // default like this gets missed.
        let batch = SpriteBatch::with_capacity(16);
        assert_eq!(batch.white_uv(), SpriteBatch::new().white_uv());
    }
}
