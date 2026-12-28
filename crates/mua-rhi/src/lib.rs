// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! The MUA Engine render hardware interface.
//!
//! **This crate links no graphics library.** It is traits and plain data only,
//! so it compiles on a machine with no GPU, no drivers and no SDK. Backends
//! live in separate crates and are selected by Cargo feature.
//!
//! # Compile-time dispatch
//!
//! Per [ADR-0009], a backend is chosen by *type*, not by vtable. [`Device`] has
//! associated types for its resources, so the engine is generic over it and the
//! optimizer inlines straight through the seam. A `GlBuffer` cannot be handed to
//! a CPU device; that is a type error, not a runtime check.
//!
//! ```
//! use mua_rhi::{Device, BufferDesc, BufferUsage};
//!
//! // Generic over the backend: monomorphized, no dispatch, fully inlinable.
//! fn upload<D: Device>(device: &mut D, data: &[u8]) -> Result<D::Buffer, mua_rhi::RhiError> {
//!     device.create_buffer(&BufferDesc {
//!         label: "vertices",
//!         size: data.len(),
//!         usage: BufferUsage::VERTEX,
//!     })
//! }
//! ```
//!
//! Runtime backend selection happens **once**, at the outermost layer, through
//! an enum over the compiled-in backends — not here.
//!
//! # Capabilities, not versions
//!
//! Per [ADR-0010], backends differ in kind rather than degree: OpenGL has no
//! explicit barriers, Vulkan has no implicit state. A caller asks
//! [`Device::capabilities`] what is supported and adapts, instead of assuming
//! the Vulkan model everywhere and breaking on GL.
//!
//! [ADR-0009]: https://github.com/MUAEngine/docs/blob/main/adr/0009-compile-time-polymorphism.md
//! [ADR-0010]: https://github.com/MUAEngine/docs/blob/main/adr/0010-configurable-backend-matrix.md

mod error;
mod resource;
mod types;

pub use error::RhiError;
pub use resource::{
    Buffer, BufferDesc, BufferUsage, Texture, TextureDesc, TextureFilter, TextureFormat,
    TextureUsage,
};
pub use types::{
    BackendKind, Capabilities, ClearValue, CullMode, DrawCall, MaterialParams, Rect, Vertex,
    Viewport,
};

use mua_math::Mat4;

/// A graphics or compute device.
///
/// Implementors are concrete backends. The engine is generic over this trait so
/// that calls monomorphize; see the crate documentation.
pub trait Device: Sized {
    /// This backend's buffer type.
    type Buffer: Buffer;
    /// This backend's texture type.
    type Texture: Texture;

    /// Which backend this is.
    fn kind(&self) -> BackendKind;

    /// What this device supports. Ask rather than assume.
    fn capabilities(&self) -> Capabilities;

    /// Allocates a buffer.
    ///
    /// # Errors
    ///
    /// Returns [`RhiError::OutOfMemory`] when the allocation fails, or
    /// [`RhiError::InvalidDescriptor`] for a zero-sized or malformed request.
    fn create_buffer(&mut self, desc: &BufferDesc<'_>) -> Result<Self::Buffer, RhiError>;

    /// Allocates a texture.
    ///
    /// # Errors
    ///
    /// Returns [`RhiError::OutOfMemory`] or [`RhiError::InvalidDescriptor`].
    fn create_texture(&mut self, desc: &TextureDesc<'_>) -> Result<Self::Texture, RhiError>;

    /// Writes bytes into a buffer at `offset`.
    ///
    /// # Errors
    ///
    /// Returns [`RhiError::OutOfBounds`] if the write would exceed the buffer.
    fn write_buffer(
        &mut self,
        buffer: &mut Self::Buffer,
        offset: usize,
        data: &[u8],
    ) -> Result<(), RhiError>;

    /// Clears a render target.
    ///
    /// # Errors
    ///
    /// Returns [`RhiError::InvalidTarget`] if the texture is not renderable.
    fn clear(&mut self, target: &mut Self::Texture, value: ClearValue) -> Result<(), RhiError>;

    /// Draws indexed triangles into `target`.
    ///
    /// `transform` is the full model-view-projection matrix; depth is expected
    /// in `[0, 1]`, and a backend whose native convention differs converts at
    /// submission rather than making the engine carry two conventions.
    ///
    /// # Errors
    ///
    /// Returns [`RhiError::InvalidTarget`] or [`RhiError::OutOfBounds`] when the
    /// draw call references data outside its buffers.
    fn draw_indexed(
        &mut self,
        target: &mut Self::Texture,
        depth: Option<&mut Self::Texture>,
        call: &DrawCall<'_>,
        transform: &Mat4,
    ) -> Result<(), RhiError>;

    /// Uploads pixels into a texture so a draw call can sample it.
    ///
    /// `data` is tightly packed, row-major from the top-left, in the texture's
    /// own format.
    ///
    /// The default implementation refuses. A backend without a sampler path
    /// says so here and in [`Capabilities::texture_sampling`], rather than
    /// accepting the upload and quietly drawing untextured — which looks like a
    /// broken texture rather than a missing feature.
    ///
    /// # Errors
    ///
    /// Returns [`RhiError::Unsupported`] when the backend cannot sample
    /// textures, or [`RhiError::OutOfBounds`] when `data` is the wrong size.
    fn upload_texture(&mut self, texture: &mut Self::Texture, data: &[u8]) -> Result<(), RhiError> {
        let _ = (texture, data);
        Err(RhiError::Unsupported {
            operation: "texture upload".to_owned(),
            backend: self.kind().name(),
        })
    }

    /// Sets how a texture is filtered when sampled.
    ///
    /// The default implementation refuses, for the same reason
    /// [`Device::upload_texture`] does: a backend that cannot sample cannot
    /// filter, and quietly accepting the call would leave a caller believing
    /// its pixel art is sharp.
    ///
    /// # Errors
    ///
    /// Returns [`RhiError::Unsupported`] when the backend cannot sample.
    fn set_texture_filter(
        &mut self,
        texture: &mut Self::Texture,
        filter: TextureFilter,
    ) -> Result<(), RhiError> {
        let _ = (texture, filter);
        Err(RhiError::Unsupported {
            operation: "texture filtering".to_owned(),
            backend: self.kind().name(),
        })
    }

    /// Draws indexed triangles, modulating by a sampled texture.
    ///
    /// The default implementation **ignores the texture and draws untextured**,
    /// which is the right fallback: the geometry is still the geometry, and a
    /// caller who wanted to know can ask
    /// [`Capabilities::texture_sampling`] first.
    ///
    /// # Errors
    ///
    /// As [`Device::draw_indexed`].
    fn draw_indexed_textured(
        &mut self,
        target: &mut Self::Texture,
        depth: Option<&mut Self::Texture>,
        call: &DrawCall<'_>,
        transform: &Mat4,
        texture: &Self::Texture,
    ) -> Result<(), RhiError> {
        let _ = texture;
        self.draw_indexed(target, depth, call, transform)
    }

    /// Draws with a texture and a material's constants.
    ///
    /// The one entry point a material system needs, and the reason
    /// [`DrawCall`] did not grow a material field: adding one would have
    /// broken every struct literal in every repository for a value most draws
    /// never set.
    ///
    /// The default ignores the material and falls back, so a backend that has
    /// not implemented materials draws geometry rather than nothing — visibly
    /// untinted, which is a bug report rather than a blank screen.
    ///
    /// # Errors
    ///
    /// As [`Device::draw_indexed`].
    fn draw_indexed_material(
        &mut self,
        target: &mut Self::Texture,
        depth: Option<&mut Self::Texture>,
        call: &DrawCall<'_>,
        transform: &Mat4,
        texture: Option<&Self::Texture>,
        material: &MaterialParams,
    ) -> Result<(), RhiError> {
        let _ = material;
        match texture {
            Some(texture) => self.draw_indexed_textured(target, depth, call, transform, texture),
            None => self.draw_indexed(target, depth, call, transform),
        }
    }

    /// Blocks until all submitted work has completed.
    ///
    /// Named for what it does: this stalls, and shows up in a profiler trace as
    /// a stall.
    ///
    /// # Errors
    ///
    /// Returns [`RhiError::DeviceLost`] if the device failed.
    fn finish_blocking(&mut self) -> Result<(), RhiError>;

    /// Reads a texture back to host memory, tightly packed.
    ///
    /// Stalls. Intended for tests, screenshots and the asset pipeline, not for
    /// the frame loop.
    ///
    /// # Errors
    ///
    /// Returns [`RhiError::Unsupported`] if the backend cannot read back.
    fn read_texture(&mut self, texture: &Self::Texture) -> Result<Vec<u8>, RhiError>;
}
