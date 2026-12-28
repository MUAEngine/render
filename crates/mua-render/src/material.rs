// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Materials, and the order draws happen in.
//!
//! Two pieces that only make sense together:
//!
//! - [`Materials`] holds what the GPU needs — constants, and the textures a
//!   material binds — and owns those textures so fifty crates sharing one
//!   material share one upload.
//! - [`MaterialBatch`] accumulates geometry tagged with a material and sorts
//!   it so each material is bound **once** per frame rather than once per
//!   object. That is the whole performance argument for materials being a
//!   concept rather than a field on a mesh.
//!
//! Neither knows what glTF is. A caller maps `mua_assets::Material` onto
//! [`Material`] in a dozen lines, which is the deliberate trade in
//! [ADR-0013](https://github.com/MUAEngine/docs/blob/main/adr/0013-material-system.md):
//! a renderer that knows about file formats has to change when a new format
//! arrives.

use std::ops::Range;

use mua_math::Mat4;
use mua_rhi::{Device, MaterialParams, RhiError, TextureDesc, TextureFormat, TextureUsage, Vertex};

/// Names a material in a [`Materials`] table.
///
/// A plain index, not a generational handle. Generations exist to catch a
/// reference that outlived the thing it names, and nothing removes a material
/// yet: they are loaded with a level and dropped with it. When unloading
/// arrives this gains a generation and the type name does not change, which is
/// the reason it is a newtype today.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MaterialId(pub u32);

/// Names a texture the table owns.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TextureId(pub u32);

/// A material as the GPU needs it.
///
/// Normal, roughness and emissive maps are slots this leaves open — a second
/// and third bound texture, by the same path. Nothing needs them today, so
/// nothing declares them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Material {
    /// Multiplies the vertex colour and the base-colour texture.
    pub base_color: [f32; 4],
    /// How metallic, in `[0, 1]`. Carried now, shaded when there is a shading
    /// model that uses it.
    pub metallic: f32,
    /// Surface roughness in `[0, 1]`.
    pub roughness: f32,
    /// The base-colour texture, if it has one.
    pub base_color_texture: Option<TextureId>,
}

impl Default for Material {
    fn default() -> Self {
        // White and fully rough: the material a mesh gets when the file named
        // none, and one that changes nothing it is applied to.
        Self { base_color: [1.0; 4], metallic: 0.0, roughness: 1.0, base_color_texture: None }
    }
}

impl Material {
    /// An untextured material of this colour.
    #[must_use]
    pub fn colored(base_color: [f32; 4]) -> Self {
        Self { base_color, ..Self::default() }
    }

    /// The same material with a texture bound.
    #[must_use]
    pub const fn with_texture(mut self, texture: TextureId) -> Self {
        self.base_color_texture = Some(texture);
        self
    }

    /// What a draw call carries.
    #[must_use]
    pub const fn params(&self) -> MaterialParams {
        MaterialParams { base_color: self.base_color }
    }
}

/// Materials and the textures they bind, for one device.
pub struct Materials<D: Device> {
    materials: Vec<Material>,
    textures: Vec<D::Texture>,
}

impl<D: Device> Default for Materials<D> {
    fn default() -> Self {
        Self::new()
    }
}

impl<D: Device> Materials<D> {
    /// An empty table.
    #[must_use]
    pub const fn new() -> Self {
        Self { materials: Vec::new(), textures: Vec::new() }
    }

    /// Uploads an RGBA8 image and returns the name to reference it by.
    ///
    /// Once per image, not once per mesh that uses it: a scene of fifty crates
    /// that each uploaded the crate texture would hold fifty copies of it.
    ///
    /// # Errors
    ///
    /// Whatever the device says about creating or filling the texture.
    pub fn add_texture(
        &mut self,
        device: &mut D,
        label: &str,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) -> Result<TextureId, RhiError> {
        let mut texture = device.create_texture(&TextureDesc {
            label,
            width,
            height,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::COPY_DST,
        })?;
        device.upload_texture(&mut texture, rgba)?;
        self.textures.push(texture);
        Ok(TextureId(self.textures.len() as u32 - 1))
    }

    /// Adds a material and returns the name to reference it by.
    pub fn add(&mut self, material: Material) -> MaterialId {
        self.materials.push(material);
        MaterialId(self.materials.len() as u32 - 1)
    }

    /// A material by name.
    #[must_use]
    pub fn get(&self, id: MaterialId) -> Option<&Material> {
        self.materials.get(id.0 as usize)
    }

    /// The constants a draw carries for this material.
    ///
    /// An unknown name gives the default rather than nothing: a reference that
    /// does not resolve should draw the geometry plainly, not silently drop it.
    #[must_use]
    pub fn params(&self, id: MaterialId) -> MaterialParams {
        self.get(id).map_or_else(MaterialParams::default, Material::params)
    }

    /// The texture a material binds, if it has one that exists.
    #[must_use]
    pub fn texture_of(&self, id: MaterialId) -> Option<&D::Texture> {
        let texture = self.get(id)?.base_color_texture?;
        self.textures.get(texture.0 as usize)
    }

    /// How many materials.
    #[must_use]
    pub fn len(&self) -> usize {
        self.materials.len()
    }

    /// `true` when there are none.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.materials.is_empty()
    }

    /// How many textures are held.
    #[must_use]
    pub fn texture_count(&self) -> usize {
        self.textures.len()
    }
}

/// Geometry gathered per material, ready to draw one material at a time.
///
/// Push world-space geometry tagged with its material in any order, call
/// [`MaterialBatch::finish`], then draw one call per group. The order is a
/// sort on a stable key rather than hash iteration, so the same scene produces
/// the same draw order every frame — which is what makes two frame times
/// comparable (NFR-06).
#[derive(Clone, Debug, Default)]
pub struct MaterialBatch {
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
    /// One per `push`, before `finish` merges them.
    groups: Vec<(MaterialId, Range<usize>)>,
    /// Reused by `finish` so sorting costs no allocation per frame.
    scratch: Vec<u32>,
    finished: bool,
}

impl MaterialBatch {
    /// An empty batch.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Empties it, keeping every allocation.
    ///
    /// Rebuilt per frame, so the per-frame cost should be a memcpy rather than
    /// a series of reallocations.
    pub fn clear(&mut self) {
        self.vertices.clear();
        self.indices.clear();
        self.groups.clear();
        self.scratch.clear();
        self.finished = false;
    }

    /// Adds geometry belonging to one material, transformed into world space.
    ///
    /// An index pointing past its own vertex slice is dropped along with the
    /// triangle it belongs to, rather than becoming an out-of-range index into
    /// the shared buffer — which would make one bad mesh corrupt a draw that
    /// contains every other mesh too.
    pub fn push(
        &mut self,
        material: MaterialId,
        vertices: &[Vertex],
        indices: &[u32],
        transform: &Mat4,
    ) {
        let base = self.vertices.len() as u32;
        self.vertices.extend(vertices.iter().map(|v| Vertex {
            position: transform.transform_point3(v.position),
            // A normal is a direction: transforming it as a point adds the
            // translation and lights the object as if it were at the origin.
            normal: transform.transform_vector3(v.normal),
            uv: v.uv,
            color: v.color,
        }));

        let first = self.indices.len();
        let count = vertices.len() as u32;
        for triangle in indices.chunks_exact(3) {
            if triangle.iter().any(|i| *i >= count) {
                continue;
            }
            self.indices.extend(triangle.iter().map(|i| base + i));
        }
        if self.indices.len() > first {
            self.groups.push((material, first..self.indices.len()));
            self.finished = false;
        }
    }

    /// Sorts by material and merges what ends up adjacent.
    ///
    /// After this there is exactly one group per distinct material, so the
    /// number of texture binds follows the material count rather than the
    /// object count.
    pub fn finish(&mut self) {
        if self.finished {
            return;
        }
        // Stable, so two objects of the same material keep the order they were
        // pushed in. A sort that reordered them would change the draw order
        // when nothing about the scene changed.
        self.groups.sort_by_key(|(material, _)| *material);

        // Into the scratch buffer and back, rather than building a new vector
        // and assigning it: this runs every frame, and a fresh allocation per
        // frame is a stutter per frame.
        let mut ordered = std::mem::take(&mut self.scratch);
        ordered.clear();
        let mut merged: Vec<(MaterialId, Range<usize>)> = Vec::with_capacity(self.groups.len());
        for (material, span) in &self.groups {
            let start = ordered.len();
            ordered.extend_from_slice(&self.indices[span.clone()]);
            match merged.last_mut() {
                Some((last, range)) if *last == *material => range.end = ordered.len(),
                _ => merged.push((*material, start..ordered.len())),
            }
        }
        self.indices.clear();
        self.indices.extend_from_slice(&ordered);
        self.scratch = ordered;
        self.groups = merged;
        self.finished = true;
    }

    /// The vertices, shared by every group.
    #[must_use]
    pub fn vertices(&self) -> &[Vertex] {
        &self.vertices
    }

    /// Every index, in group order once [`MaterialBatch::finish`] has run.
    #[must_use]
    pub fn indices(&self) -> &[u32] {
        &self.indices
    }

    /// One entry per material, each naming its slice of [`MaterialBatch::indices`].
    #[must_use]
    pub fn groups(&self) -> &[(MaterialId, Range<usize>)] {
        &self.groups
    }

    /// `true` when nothing was pushed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    /// How many triangles in total.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }
}
