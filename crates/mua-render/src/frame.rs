// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Declaring a frame.

use mua_core::{FrameGraph, ResourceDesc, ResourceId};
use mua_math::Mat4;
use mua_rhi::{ClearValue, CullMode, TextureFormat, Vertex, Viewport};

/// A texture declared in a frame.
///
/// Wraps the graph's [`ResourceId`] so a caller cannot accidentally pass a
/// resource from one frame to another.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureHandle {
    pub(crate) id: ResourceId,
    pub(crate) format: TextureFormat,
    pub(crate) width: u32,
    pub(crate) height: u32,
}

/// What a pass actually does when it runs.
#[derive(Clone, Debug)]
pub enum PassKind {
    /// Clear a target.
    Clear {
        /// What to clear to.
        value: ClearValue,
    },
    /// Draw indexed triangles.
    Draw {
        /// Vertices.
        vertices: Vec<Vertex>,
        /// Indices, three per triangle.
        indices: Vec<u32>,
        /// Model-view-projection.
        transform: Mat4,
        /// Which facing to discard.
        cull: CullMode,
        /// Depth target, if any.
        depth: Option<TextureHandle>,
    },
}

pub(crate) struct DeclaredPass {
    pub(crate) name: String,
    pub(crate) target: Option<TextureHandle>,
    pub(crate) kind: PassKind,
}

/// A frame being declared.
pub struct Frame {
    pub(crate) graph: FrameGraph,
    pub(crate) passes: Vec<DeclaredPass>,
    pub(crate) textures: Vec<TextureHandle>,
    pub(crate) width: u32,
    pub(crate) height: u32,
}

impl Frame {
    pub(crate) fn new(width: u32, height: u32) -> Self {
        Self {
            graph: FrameGraph::new(),
            passes: Vec::new(),
            textures: Vec::new(),
            width: width.max(1),
            height: height.max(1),
        }
    }

    /// Declares a transient texture the graph owns and may alias.
    pub fn create_texture(
        &mut self,
        name: &str,
        width: u32,
        height: u32,
        format: TextureFormat,
    ) -> TextureHandle {
        let (w, h) = (width.max(1), height.max(1));
        let bytes = u32::try_from(format.bytes_per_texel()).unwrap_or(4);
        let id = self.graph.create(name, ResourceDesc::texture(w, h, bytes));
        let handle = TextureHandle { id, format, width: w, height: h };
        self.textures.push(handle);
        handle
    }

    /// Declares a texture owned outside the frame — a swapchain image, a
    /// persistent target. Never aliased and never culled.
    pub fn import_texture(
        &mut self,
        name: &str,
        width: u32,
        height: u32,
        format: TextureFormat,
    ) -> TextureHandle {
        let (w, h) = (width.max(1), height.max(1));
        let bytes = u32::try_from(format.bytes_per_texel()).unwrap_or(4);
        let id = self.graph.import(name, ResourceDesc::texture(w, h, bytes));
        let handle = TextureHandle { id, format, width: w, height: h };
        self.textures.push(handle);
        handle
    }

    /// Begins declaring a pass.
    pub fn add_pass(&mut self, name: &str) -> RenderPassBuilder<'_> {
        RenderPassBuilder {
            frame: self,
            name: name.to_owned(),
            reads: Vec::new(),
            writes: None,
            depth: None,
        }
    }

    /// Size the frame was begun at.
    #[must_use]
    pub const fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }
}

/// Builds one pass.
///
/// Dropping without calling [`RenderPassBuilder::clear`] or
/// [`RenderPassBuilder::draw`] adds nothing, so a conditionally-included pass
/// simply is not finished.
pub struct RenderPassBuilder<'a> {
    frame: &'a mut Frame,
    name: String,
    reads: Vec<TextureHandle>,
    writes: Option<TextureHandle>,
    depth: Option<TextureHandle>,
}

impl RenderPassBuilder<'_> {
    /// Declares a read.
    #[must_use]
    pub fn reads(mut self, texture: TextureHandle) -> Self {
        self.reads.push(texture);
        self
    }

    /// Declares the colour target.
    #[must_use]
    pub fn writes(mut self, texture: TextureHandle) -> Self {
        self.writes = Some(texture);
        self
    }

    /// Declares a depth target.
    #[must_use]
    pub fn depth(mut self, texture: TextureHandle) -> Self {
        self.depth = Some(texture);
        self
    }

    fn register(&mut self, kind: PassKind) {
        let mut builder = self.frame.graph.add_pass(self.name.clone());
        let target = self.writes;

        // A pass that both reads and writes one texture is a read-modify-write,
        // not two independent declarations. Emitting `reads` and `writes`
        // separately makes the graph see two plain writers and reject the frame
        // as ambiguous — which is the graph being right and this layer being
        // wrong.
        for r in &self.reads {
            if Some(r.id) == target.map(|t| t.id) {
                continue;
            }
            builder = builder.reads(r.id);
        }
        if let Some(w) = target {
            if self.reads.iter().any(|r| r.id == w.id) {
                builder = builder.read_writes(w.id);
            } else {
                builder = builder.writes(w.id);
            }
        }
        if let Some(d) = self.depth {
            // A depth target is read and written: the test reads it and the
            // write updates it, so it chains rather than being a fresh
            // product.
            builder = builder.read_writes(d.id);
        }
        builder.build();
        self.frame.passes.push(DeclaredPass {
            name: std::mem::take(&mut self.name),
            target: self.writes,
            kind,
        });
    }

    /// Finishes the pass as a clear.
    pub fn clear(mut self, value: ClearValue) {
        self.register(PassKind::Clear { value });
    }

    /// Finishes the pass as an indexed draw.
    pub fn draw(
        mut self,
        vertices: Vec<Vertex>,
        indices: Vec<u32>,
        transform: Mat4,
        cull: CullMode,
    ) {
        let depth = self.depth;
        self.register(PassKind::Draw { vertices, indices, transform, cull, depth });
    }
}

/// A viewport covering a whole texture.
pub(crate) const fn full_viewport(texture: TextureHandle) -> Viewport {
    Viewport::full(texture.width, texture.height)
}
