// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! The Metal backend for MUA Engine — **a stub**.
//!
//! # Nothing here is implemented
//!
//! Every entry point returns [`RhiError::Unsupported`] or
//! [`RhiError::NoBackendAvailable`]. The crate exists so the backend has a
//! shape, a place, and a list of what filling it in requires — not so that
//! something appears to work.
//!
//! # Why it is a stub and not an implementation
//!
//! Metal runs only on Apple platforms. Writing it on Linux would produce code
//! that compiles and has **never executed**, validated by nothing. That is the
//! failure mode this project avoided with Vulkan, where the software
//! rasterizer acted as an oracle and caught a double Y-flip on the first run.
//! There is no equivalent check available for code that cannot be run at all.
//!
//! So: a stub that is honest about being one, with the work enumerated.
//!
//! # What implementing it requires
//!
//! Checked off as each lands. The order matters — each step is testable
//! against the software rasterizer once the one before it works.
//!
//! - [ ] **Device and queue.** `MTLCreateSystemDefaultDevice`, one
//!   `MTLCommandQueue`. Report real capabilities from `MTLDevice`'s
//!   feature-set queries rather than a hardcoded table, as the Vulkan
//!   backend does.
//! - [ ] **Buffers.** `newBufferWithLength:options:`. `StorageModeShared` on
//!   Apple Silicon is genuinely shared and needs no staging copy, unlike
//!   every other backend — worth taking advantage of rather than
//!   emulating Vulkan's model.
//! - [ ] **Textures.** `MTLTextureDescriptor`, plus `MTLBlitCommandEncoder`
//!   for readback, which the parity tests need first.
//! - [ ] **Shaders.** The GLSL in `mua-rhi-vulkan/shaders` cross-compiled to
//!   MSL. `naga` already has an `msl-out` backend, so the existing
//!   build-script approach carries over directly — no new toolchain.
//! - [ ] **Pipeline state.** `MTLRenderPipelineDescriptor`, cached by the same
//!   key the Vulkan backend uses. A pipeline per draw costs hundreds of
//!   microseconds there and will here.
//! - [ ] **Render command encoder.** `MTLRenderPassDescriptor` with load and
//!   store actions. Metal has no render-pass object, so the Vulkan code
//!   does not transfer — this is the part that needs writing from scratch.
//! - [ ] **Parity tests** against `mua-rhi-cpu`, matching
//!   `mua-rhi-vulkan/tests/parity.rs`. Until these pass, the backend is
//!   not done regardless of what it renders.
//!
//! # Conventions, so the shader is right the first time
//!
//! Metal's clip depth is `[0, 1]` and its framebuffer origin is top-left —
//! **both matching the engine's own convention**, same as Vulkan. So the MSL
//! shader needs **no** depth remap and the readback needs **no** row flip.
//! Only the GL backend does, and that is why it is the odd one out.
//!
//! Metal's front face defaults to clockwise, where the engine winds
//! counter-clockwise. Set `setFrontFacingWinding:MTLWindingCounterClockwise`.

use mua_math::Mat4;
use mua_rhi::{
    BackendKind, Buffer, BufferDesc, BufferUsage, Capabilities, ClearValue, Device, DrawCall,
    RhiError, Texture, TextureDesc, TextureFormat, TextureUsage,
};

/// A Metal buffer. Not implemented.
#[derive(Debug)]
pub struct MetalBuffer {
    size: usize,
    usage: BufferUsage,
}

impl Buffer for MetalBuffer {
    fn size(&self) -> usize {
        self.size
    }
    fn usage(&self) -> BufferUsage {
        self.usage
    }
}

/// A Metal texture. Not implemented.
#[derive(Debug)]
pub struct MetalTexture {
    width: u32,
    height: u32,
    format: TextureFormat,
    usage: TextureUsage,
}

impl Texture for MetalTexture {
    fn width(&self) -> u32 {
        self.width
    }
    fn height(&self) -> u32 {
        self.height
    }
    fn format(&self) -> TextureFormat {
        self.format
    }
    fn usage(&self) -> TextureUsage {
        self.usage
    }
}

/// The Metal device — **a stub that always fails to initialize**.
#[derive(Debug)]
pub struct MetalDevice {
    _private: (),
}

fn todo_err(operation: &str) -> RhiError {
    RhiError::Unsupported { operation: operation.to_owned(), backend: "metal (not implemented)" }
}

impl MetalDevice {
    /// Always fails.
    ///
    /// # Errors
    ///
    /// Always returns [`RhiError::NoBackendAvailable`]. See the crate
    /// documentation for what implementing this requires.
    pub fn new() -> Result<Self, RhiError> {
        Err(RhiError::NoBackendAvailable {
            tried: vec!["metal: not implemented — this backend is a stub. See \
                 crates/mua-rhi-metal/src/lib.rs for the work it needs."
                .to_owned()],
        })
    }

    /// Whether this build could use Metal. Always `false` for now.
    #[must_use]
    pub const fn is_available() -> bool {
        false
    }
}

impl Device for MetalDevice {
    type Buffer = MetalBuffer;
    type Texture = MetalTexture;

    fn kind(&self) -> BackendKind {
        BackendKind::Metal
    }

    fn capabilities(&self) -> Capabilities {
        // Claims nothing. A stub that advertised Vulkan-like capabilities
        // would make callers take code paths it cannot execute.
        Capabilities::minimal()
    }

    fn create_buffer(&mut self, _desc: &BufferDesc<'_>) -> Result<Self::Buffer, RhiError> {
        // TODO(metal): newBufferWithLength:options:. StorageModeShared is
        // genuinely shared on Apple Silicon and needs no staging copy.
        Err(todo_err("buffer creation"))
    }

    fn create_texture(&mut self, _desc: &TextureDesc<'_>) -> Result<Self::Texture, RhiError> {
        // TODO(metal): MTLTextureDescriptor.
        Err(todo_err("texture creation"))
    }

    fn write_buffer(
        &mut self,
        _buffer: &mut Self::Buffer,
        _offset: usize,
        _data: &[u8],
    ) -> Result<(), RhiError> {
        // TODO(metal): memcpy into [buffer contents] for shared storage.
        Err(todo_err("buffer writes"))
    }

    fn clear(&mut self, _target: &mut Self::Texture, _value: ClearValue) -> Result<(), RhiError> {
        // TODO(metal): MTLRenderPassDescriptor with MTLLoadActionClear.
        Err(todo_err("clears"))
    }

    fn draw_indexed(
        &mut self,
        _target: &mut Self::Texture,
        _depth: Option<&mut Self::Texture>,
        _call: &DrawCall<'_>,
        _transform: &Mat4,
    ) -> Result<(), RhiError> {
        // TODO(metal): MTLRenderCommandEncoder. Set
        // setFrontFacingWinding:MTLWindingCounterClockwise — Metal defaults to
        // clockwise and the engine winds counter-clockwise.
        Err(todo_err("drawing"))
    }

    fn finish_blocking(&mut self) -> Result<(), RhiError> {
        // TODO(metal): waitUntilCompleted on the command buffer.
        Err(todo_err("synchronization"))
    }

    fn read_texture(&mut self, _texture: &Self::Texture) -> Result<Vec<u8>, RhiError> {
        // TODO(metal): MTLBlitCommandEncoder to a shared buffer. No row flip —
        // Metal's framebuffer origin is top-left, like the engine's.
        Err(todo_err("texture readback"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_stub_refuses_to_initialize_and_says_why() {
        let e = MetalDevice::new().unwrap_err();
        let msg = e.to_string();
        assert!(msg.contains("not implemented"), "{msg}");
        assert!(msg.contains("lib.rs"), "the message should point at the work: {msg}");
        assert!(!MetalDevice::is_available());
    }

    #[test]
    fn the_stub_claims_no_capabilities_it_cannot_deliver() {
        // A stub advertising Vulkan-like features would make callers take code
        // paths it cannot execute.
        let caps = Capabilities::minimal();
        assert!(!caps.bindless);
        assert!(!caps.compute);
        assert!(!caps.texture_readback);
    }
}
