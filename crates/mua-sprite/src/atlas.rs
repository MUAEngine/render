// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Sub-rectangles of one texture.

/// A rectangle of texels inside an atlas, in **pixels**.
///
/// Pixels rather than UVs, because that is what an artist's sprite sheet is
/// measured in and what an exporter writes. The conversion happens once, in
/// [`Atlas::uv`], against the one place that knows the texture's size.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Region {
    /// Left edge in texels.
    pub x: u32,
    /// Top edge in texels.
    pub y: u32,
    /// Width in texels.
    pub width: u32,
    /// Height in texels.
    pub height: u32,
}

impl Region {
    /// A region.
    #[must_use]
    pub const fn new(x: u32, y: u32, width: u32, height: u32) -> Self {
        Self { x, y, width, height }
    }
}

/// A texture divided into named regions.
///
/// Holds no texture — only its size and the layout. The texture itself belongs
/// to the RHI, and an atlas that owned one could not be built before a device
/// exists, which is exactly when a game wants to describe its sprite sheet.
#[derive(Clone, Debug)]
pub struct Atlas {
    width: u32,
    height: u32,
    regions: Vec<(String, Region)>,
}

impl Atlas {
    /// An atlas over a texture of this size, with no regions yet.
    #[must_use]
    pub fn new(width: u32, height: u32) -> Self {
        Self { width: width.max(1), height: height.max(1), regions: Vec::new() }
    }

    /// An atlas cut into a uniform grid, in reading order.
    ///
    /// The common case by a wide margin: a sprite sheet is a grid, and an
    /// animation is a run of consecutive cells in it.
    #[must_use]
    pub fn grid(width: u32, height: u32, cell_width: u32, cell_height: u32) -> Self {
        let mut atlas = Self::new(width, height);
        if cell_width == 0 || cell_height == 0 {
            return atlas;
        }
        let columns = width / cell_width;
        let rows = height / cell_height;
        for row in 0..rows {
            for column in 0..columns {
                let index = row * columns + column;
                atlas.add(
                    &format!("{index}"),
                    Region::new(column * cell_width, row * cell_height, cell_width, cell_height),
                );
            }
        }
        atlas
    }

    /// Adds a named region.
    pub fn add(&mut self, name: &str, region: Region) -> usize {
        self.regions.push((name.to_owned(), region));
        self.regions.len() - 1
    }

    /// Texture width.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Texture height.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// How many regions.
    #[must_use]
    pub fn len(&self) -> usize {
        self.regions.len()
    }

    /// `true` when there are none.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.regions.is_empty()
    }

    /// A region by index.
    #[must_use]
    pub fn region(&self, index: usize) -> Option<Region> {
        self.regions.get(index).map(|(_, r)| *r)
    }

    /// A region by name.
    #[must_use]
    pub fn find(&self, name: &str) -> Option<Region> {
        self.regions.iter().find(|(n, _)| n == name).map(|(_, r)| *r)
    }

    /// The index of a named region.
    #[must_use]
    pub fn index_of(&self, name: &str) -> Option<usize> {
        self.regions.iter().position(|(n, _)| n == name)
    }

    /// A region as UV coordinates: `(u0, v0, u1, v1)`.
    ///
    /// No half-texel inset. With [`mua_rhi::TextureFilter::Nearest`] — what a
    /// sprite sheet wants — the edges land exactly on texel boundaries, and an
    /// inset would shrink every sprite by a fraction of a texel for no reason.
    /// A linearly filtered atlas **does** bleed at the seams, which is a
    /// property of atlases rather than of this function, and the answer is a
    /// one-texel gutter in the sheet.
    #[must_use]
    pub fn uv(&self, region: Region) -> (f32, f32, f32, f32) {
        let w = self.width as f32;
        let h = self.height as f32;
        (
            region.x as f32 / w,
            region.y as f32 / h,
            (region.x + region.width) as f32 / w,
            (region.y + region.height) as f32 / h,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_grid_is_cut_in_reading_order() {
        // Left to right, then down — the order an animation's frames are in.
        let atlas = Atlas::grid(64, 32, 16, 16);
        assert_eq!(atlas.len(), 8, "4 columns by 2 rows");
        assert_eq!(atlas.region(0), Some(Region::new(0, 0, 16, 16)));
        assert_eq!(atlas.region(3), Some(Region::new(48, 0, 16, 16)));
        assert_eq!(atlas.region(4), Some(Region::new(0, 16, 16, 16)), "wraps to the next row");
        assert_eq!(atlas.region(8), None);
    }

    #[test]
    fn a_grid_that_does_not_divide_evenly_keeps_whole_cells_only() {
        // A partial cell at the edge is a sheet authoring mistake; including it
        // would sample whatever is next to it.
        let atlas = Atlas::grid(70, 16, 16, 16);
        assert_eq!(atlas.len(), 4);
    }

    #[test]
    fn regions_convert_to_uvs_against_the_texture_size() {
        let atlas = Atlas::grid(64, 64, 32, 32);
        let (u0, v0, u1, v1) = atlas.uv(atlas.region(3).expect("the fourth cell"));
        assert!((u0 - 0.5).abs() < 1e-6 && (v0 - 0.5).abs() < 1e-6, "{u0} {v0}");
        assert!((u1 - 1.0).abs() < 1e-6 && (v1 - 1.0).abs() < 1e-6, "{u1} {v1}");
    }

    #[test]
    fn named_regions_are_found_by_name_and_index() {
        let mut atlas = Atlas::new(128, 128);
        let idle = atlas.add("idle", Region::new(0, 0, 16, 24));
        atlas.add("run", Region::new(16, 0, 16, 24));
        assert_eq!(atlas.index_of("idle"), Some(idle));
        assert_eq!(atlas.find("run"), Some(Region::new(16, 0, 16, 24)));
        assert_eq!(atlas.find("jump"), None);
    }

    #[test]
    fn a_degenerate_atlas_does_not_divide_by_zero() {
        let atlas = Atlas::new(0, 0);
        let (u0, _, u1, _) = atlas.uv(Region::new(0, 0, 1, 1));
        assert!(u0.is_finite() && u1.is_finite());
        assert!(Atlas::grid(64, 64, 0, 0).is_empty(), "a zero cell size yields nothing");
    }
}
