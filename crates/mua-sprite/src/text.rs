// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Drawing text as quads.

use crate::atlas::{Atlas, Region};
use crate::batch::SpriteBatch;
use crate::font5x7;

/// UVs of the white texel in the texture [`Font::built_in`] builds.
///
/// The same value as `Font::built_in().white_uv()`, without building a font to
/// ask — which is what lets [`crate::SpriteBatch`] default to it.
#[must_use]
pub fn builtin_white_uv() -> (f32, f32, f32, f32) {
    let count = f32::from(u16::from(font5x7::LAST_CHAR - font5x7::FIRST_CHAR + 1));
    let glyph_width = font5x7::GLYPH_WIDTH as f32;
    let u = (count * glyph_width + glyph_width * 0.5) / ((count + 1.0) * glyph_width);
    (u, 0.5, u, 0.5)
}

/// A bitmap font: a texture layout plus metrics.
///
/// Two ways to get one. [`Font::built_in`] describes the 5×7 font this crate
/// carries, whose texture [`Font::build_texture`] generates. [`Font::grid`]
/// describes somebody else's font sheet — one baked by a real rasterizer,
/// when real typography matters — and everything else here works the same.
#[derive(Clone, Debug)]
pub struct Font {
    atlas: Atlas,
    /// A cell of solid white, for quads that carry their own colour.
    ///
    /// One texture is bound for a whole batch, so a panel drawn in the same
    /// batch as text still samples the font atlas. Without a white texel it
    /// samples the gap between glyphs — transparent black — and a HUD panel
    /// comes out black however it was coloured.
    white: Option<Region>,
    glyph_width: u32,
    glyph_height: u32,
    first_char: u8,
    /// Pixels between glyphs, before scaling.
    tracking: f32,
    /// Pixels between baselines, before scaling.
    line_height: f32,
}

impl Font {
    /// The built-in 5×7 font.
    #[must_use]
    pub fn built_in() -> Self {
        let count = u32::from(font5x7::LAST_CHAR - font5x7::FIRST_CHAR + 1);
        // One row, one glyph per cell, plus one cell of white on the end. A
        // single row keeps the arithmetic trivial and the texture is 480×7 —
        // nothing a GPU notices.
        let mut font = Self::grid(
            (count + 1) * font5x7::GLYPH_WIDTH,
            font5x7::GLYPH_HEIGHT,
            font5x7::GLYPH_WIDTH,
            font5x7::GLYPH_HEIGHT,
            font5x7::FIRST_CHAR,
        );
        font.white = font.atlas.region(count as usize);
        font.tracking = 1.0;
        font.line_height = f32::from(u16::try_from(font5x7::GLYPH_HEIGHT).unwrap_or(7)) + 2.0;
        font
    }

    /// A font laid out as a uniform grid in a texture.
    #[must_use]
    pub fn grid(
        texture_width: u32,
        texture_height: u32,
        glyph_width: u32,
        glyph_height: u32,
        first_char: u8,
    ) -> Self {
        Self {
            atlas: Atlas::grid(texture_width, texture_height, glyph_width, glyph_height),
            // Somebody else's sheet has no reserved white cell; a caller who
            // knows better says so with `with_white`.
            white: None,
            glyph_width: glyph_width.max(1),
            glyph_height: glyph_height.max(1),
            first_char,
            tracking: 0.0,
            line_height: glyph_height.max(1) as f32,
        }
    }

    /// Points the font at a region of its texture that is solid white.
    ///
    /// Only needed for a sheet this crate did not generate.
    #[must_use]
    pub const fn with_white(mut self, white: Region) -> Self {
        self.white = Some(white);
        self
    }

    /// UVs of a single white texel, for quads that are not glyphs.
    ///
    /// Degenerate on purpose — one texel, not the cell — so no amount of
    /// filtering can reach a neighbouring glyph and fringe a panel's edge.
    #[must_use]
    pub fn white_uv(&self) -> Option<(f32, f32, f32, f32)> {
        let white = self.white?;
        let u = (white.x as f32 + white.width as f32 * 0.5) / self.atlas.width() as f32;
        let v = (white.y as f32 + white.height as f32 * 0.5) / self.atlas.height() as f32;
        Some((u, v, u, v))
    }

    /// Sets the gap between glyphs, in unscaled pixels.
    #[must_use]
    pub fn with_tracking(mut self, tracking: f32) -> Self {
        self.tracking = tracking;
        self
    }

    /// Sets the distance between baselines, in unscaled pixels.
    #[must_use]
    pub fn with_line_height(mut self, line_height: f32) -> Self {
        self.line_height = line_height;
        self
    }

    /// Glyph size in unscaled pixels.
    #[must_use]
    pub const fn glyph_size(&self) -> (u32, u32) {
        (self.glyph_width, self.glyph_height)
    }

    /// Distance between baselines at `scale`.
    #[must_use]
    pub fn line_height(&self, scale: f32) -> f32 {
        self.line_height * scale
    }

    /// Horizontal advance of one character at `scale`.
    #[must_use]
    pub fn advance(&self, scale: f32) -> f32 {
        (self.glyph_width as f32 + self.tracking) * scale
    }

    /// Width of a string at `scale`, for the longest line in it.
    ///
    /// Measures **per line**, so a multi-line string reports the width it will
    /// actually occupy rather than the sum of its lines — which is what a
    /// right-aligned HUD needs, and what the obvious implementation gets wrong.
    #[must_use]
    pub fn measure(&self, text: &str, scale: f32) -> (f32, f32) {
        let mut widest = 0_usize;
        let mut lines = 1_usize;
        let mut current = 0_usize;
        for c in text.chars() {
            if c == '\n' {
                widest = widest.max(current);
                current = 0;
                lines += 1;
            } else {
                current += 1;
            }
        }
        widest = widest.max(current);
        let width = if widest == 0 {
            0.0
        } else {
            // The last glyph contributes its width but not its tracking.
            widest as f32 * self.advance(scale) - self.tracking * scale
        };
        (width, lines as f32 * self.line_height(scale))
    }

    /// The atlas region for a character.
    #[must_use]
    pub fn region(&self, c: char) -> Option<Region> {
        let code = u32::from(c);
        let first = u32::from(self.first_char);
        let index = code.checked_sub(first)? as usize;
        self.atlas.region(index)
    }

    /// The atlas describing this font's texture.
    #[must_use]
    pub const fn atlas(&self) -> &Atlas {
        &self.atlas
    }

    /// Renders the built-in font into `Rgba8Unorm` texels.
    ///
    /// White where the glyph is set and **transparent black** where it is not:
    /// transparent *white* would halo under linear filtering, and
    /// `[0, 0, 0, 0]` blends to the right thing under both filters.
    ///
    /// Returns `None` for a font that did not come from [`Font::built_in`],
    /// since this crate has no idea what somebody else's glyphs look like.
    #[must_use]
    pub fn build_texture(&self) -> Option<Vec<u8>> {
        if self.glyph_width != font5x7::GLYPH_WIDTH
            || self.glyph_height != font5x7::GLYPH_HEIGHT
            || self.first_char != font5x7::FIRST_CHAR
        {
            return None;
        }
        let width = self.atlas.width() as usize;
        let height = self.atlas.height() as usize;
        let mut pixels = vec![0_u8; width * height * 4];
        for (index, rows) in font5x7::GLYPHS.iter().enumerate() {
            let origin_x = index * font5x7::GLYPH_WIDTH as usize;
            for (y, row) in rows.iter().enumerate() {
                for x in 0..font5x7::GLYPH_WIDTH as usize {
                    // Most significant of the low five bits is the leftmost
                    // column.
                    let set = row & (1 << (font5x7::GLYPH_WIDTH as usize - 1 - x)) != 0;
                    if set {
                        let at = ((y * width) + origin_x + x) * 4;
                        pixels[at..at + 4].copy_from_slice(&[255, 255, 255, 255]);
                    }
                }
            }
        }
        // The white cell, which is why the texture has one more cell than the
        // font has glyphs.
        if let Some(white) = self.white {
            for y in white.y..(white.y + white.height).min(height as u32) {
                for x in white.x..(white.x + white.width).min(width as u32) {
                    let at = ((y as usize * width) + x as usize) * 4;
                    pixels[at..at + 4].copy_from_slice(&[255, 255, 255, 255]);
                }
            }
        }
        Some(pixels)
    }
}

impl SpriteBatch {
    /// Adds a run of text, with its top-left corner at `x, y`.
    ///
    /// Newlines advance a line. A character the font does not have is skipped
    /// **but still advances**, so a string with one odd character stays aligned
    /// with the lines around it.
    pub fn text(&mut self, font: &Font, text: &str, x: f32, y: f32, scale: f32, color: [u8; 4]) {
        let advance = font.advance(scale);
        let line_height = font.line_height(scale);
        let (glyph_width, glyph_height) = font.glyph_size();
        let mut pen_x = x;
        let mut pen_y = y;

        for c in text.chars() {
            if c == '\n' {
                pen_x = x;
                pen_y += line_height;
                continue;
            }
            if let Some(region) = font.region(c) {
                // Space is blank in the table; drawing it is four wasted
                // vertices per space, which a text-heavy HUD notices.
                if c != ' ' {
                    self.quad(
                        pen_x,
                        pen_y,
                        glyph_width as f32 * scale,
                        glyph_height as f32 * scale,
                        font.atlas().uv(region),
                        color,
                    );
                }
            }
            pen_x += advance;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_built_in_font_covers_printable_ascii() {
        let font = Font::built_in();
        assert!(font.region('A').is_some());
        assert!(font.region(' ').is_some());
        assert!(font.region('~').is_some());
        assert!(font.region('\u{1F600}').is_none(), "outside the table");
        assert_eq!(font.glyph_size(), (5, 7));
    }

    #[test]
    fn text_adds_one_quad_per_visible_character() {
        let font = Font::built_in();
        let mut batch = SpriteBatch::new();
        batch.text(&font, "AB C", 0.0, 0.0, 1.0, [255; 4]);
        // Three visible glyphs; the space is skipped.
        assert_eq!(batch.quad_count(), 3);
    }

    #[test]
    fn a_space_still_advances_the_pen() {
        // Skipping the quad must not skip the gap, or "A B" renders as "AB".
        let font = Font::built_in();
        let mut with_space = SpriteBatch::new();
        with_space.text(&font, "A B", 0.0, 0.0, 1.0, [255; 4]);
        let mut without = SpriteBatch::new();
        without.text(&font, "AB", 0.0, 0.0, 1.0, [255; 4]);

        let last_with = with_space.vertices().last().expect("vertices").position.x;
        let last_without = without.vertices().last().expect("vertices").position.x;
        assert!(last_with > last_without, "the space did not advance the pen");
    }

    #[test]
    fn newlines_start_a_new_line_at_the_left_margin() {
        let font = Font::built_in();
        let mut batch = SpriteBatch::new();
        batch.text(&font, "A\nB", 10.0, 20.0, 1.0, [255; 4]);
        assert_eq!(batch.quad_count(), 2);
        let first = batch.vertices()[0].position;
        let second = batch.vertices()[4].position;
        assert!((second.x - first.x).abs() < 1e-5, "the second line should start at x=10");
        assert!(second.y > first.y, "and below the first");
    }

    #[test]
    fn measuring_a_multi_line_string_gives_the_widest_line() {
        // The obvious implementation sums the lines, and a right-aligned HUD
        // then runs off the screen.
        let font = Font::built_in();
        let (wide, _) = font.measure("WWWWWWWW", 1.0);
        let (multi, height) = font.measure("WWWWWWWW\nW", 1.0);
        assert!((wide - multi).abs() < 1e-5, "{wide} against {multi}");
        assert!(height > font.line_height(1.0), "two lines are taller than one");
    }

    #[test]
    fn measuring_matches_where_the_last_glyph_actually_lands() {
        let font = Font::built_in();
        let mut batch = SpriteBatch::new();
        batch.text(&font, "HELLO", 0.0, 0.0, 3.0, [255; 4]);
        let (width, _) = font.measure("HELLO", 3.0);
        let rightmost = batch.vertices().iter().fold(0.0_f32, |m, v| m.max(v.position.x));
        assert!((rightmost - width).abs() < 1e-4, "measured {width}, drew to {rightmost}");
    }

    #[test]
    // Exact zero is the value under test, so an exact comparison is the
    // honest one.
    #[allow(clippy::float_cmp)]
    fn an_empty_string_measures_zero_and_draws_nothing() {
        let font = Font::built_in();
        let mut batch = SpriteBatch::new();
        batch.text(&font, "", 0.0, 0.0, 1.0, [255; 4]);
        assert!(batch.is_empty());
        assert_eq!(font.measure("", 1.0).0, 0.0);
    }

    #[test]
    fn the_built_in_texture_is_white_on_transparent_black() {
        // Transparent *white* would halo under linear filtering; [0,0,0,0]
        // blends correctly under both filters.
        let font = Font::built_in();
        let pixels = font.build_texture().expect("the built-in font can draw itself");
        assert_eq!(
            pixels.len(),
            font.atlas().width() as usize * font.atlas().height() as usize * 4
        );

        let lit = pixels.chunks_exact(4).filter(|p| p[3] > 0).count();
        assert!(lit > 100, "the texture is blank: {lit} lit texels");
        for p in pixels.chunks_exact(4) {
            assert!(p == [255, 255, 255, 255] || p == [0, 0, 0, 0], "stray texel {p:?}");
        }
    }

    #[test]
    fn the_glyph_for_a_is_in_the_texture_where_the_atlas_says() {
        // The test that the table, the atlas layout and the texture generator
        // agree — three places that each look right on their own.
        let font = Font::built_in();
        let pixels = font.build_texture().expect("texture");
        let region = font.region('A').expect("A");
        let width = font.atlas().width() as usize;

        // Row 0 of 'A' is 0b01110: columns 1, 2 and 3 are set.
        let row0: Vec<bool> = (0..5)
            .map(|x| pixels[((region.y as usize * width) + region.x as usize + x) * 4 + 3] > 0)
            .collect();
        assert_eq!(row0, [false, true, true, true, false], "'A' is not where it should be");
    }

    #[test]
    fn a_foreign_font_sheet_cannot_draw_itself() {
        // This crate has no idea what somebody else's glyphs look like, and
        // guessing would produce a texture full of the wrong letters.
        let font = Font::grid(256, 128, 8, 16, 32);
        assert!(font.build_texture().is_none());
        assert_eq!(font.glyph_size(), (8, 16));
    }
    #[test]
    fn the_atlas_has_a_white_cell_and_it_is_actually_white() {
        // A HUD panel is a rectangle with no glyph behind it. Drawn in the
        // same batch as text, it samples this texel — and if the texel is the
        // gap between glyphs, which is transparent black, the panel is black
        // whatever colour it was given.
        let font = Font::built_in();
        let (u, v, _, _) = font.white_uv().expect("the built-in font reserves one");
        let pixels = font.build_texture().expect("built-in");
        let width = font.atlas().width() as usize;
        let x = (u * width as f32) as usize;
        let y = (v * font.atlas().height() as f32) as usize;
        let at = (y * width + x) * 4;
        assert_eq!(&pixels[at..at + 4], &[255, 255, 255, 255]);
    }

    #[test]
    fn the_white_cell_is_past_every_glyph() {
        // Inside a glyph's cell it would show up in that character.
        let font = Font::built_in();
        let (u, ..) = font.white_uv().expect("reserved");
        let last = font.region(font5x7::LAST_CHAR as char).expect("a region");
        let right = (last.x + last.width) as f32 / font.atlas().width() as f32;
        assert!(u > right, "white at {u} is not past the last glyph at {right}");
    }

    #[test]
    fn the_shortcut_agrees_with_the_font() {
        // `builtin_white_uv` exists so a batch need not build a font; it is
        // only useful while it cannot drift from one.
        let font = Font::built_in();
        assert_eq!(builtin_white_uv(), font.white_uv().expect("reserved"));
    }

    #[test]
    fn somebody_elses_sheet_has_no_white_cell_until_it_says_so() {
        let font = Font::grid(128, 128, 8, 8, b' ');
        assert!(font.white_uv().is_none());
        let font = font.with_white(Region::new(120, 120, 8, 8));
        assert!(font.white_uv().is_some());
    }
}
