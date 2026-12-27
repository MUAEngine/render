// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! The Direct3D 12 backend for MUA Engine — **a stub**.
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
//! D3D12 runs only on Windows. Writing it on Linux would produce code that
//! compiles and has **never executed**, validated by nothing. That is the
//! failure mode this project avoided with Vulkan, where the software
//! rasterizer acted as an oracle and caught a double Y-flip on the first run.
//! There is no equivalent check for code that cannot be run at all.
//!
//! So: a stub that is honest about being one, with the work enumerated.
//!
//! # What implementing it requires
//!
//! Checked off as each lands. The order matters — each step is testable
//! against the software rasterizer once the one before it works.
//!
//! - [ ] **Device and queue.** `D3D12CreateDevice` against a DXGI adapter,
//!   one direct `ID3D12CommandQueue`. Report real capabilities from
//!   `CheckFeatureSupport` rather than a hardcoded table.
//! - [ ] **Descriptor heaps.** D3D12 has no Vulkan-style descriptor sets;
//!   heaps and root signatures are a different model entirely, and this
//!   is the part where the Vulkan code does **not** transfer.
//! - [ ] **Resources.** `CreateCommittedResource`. An `UPLOAD` heap is
//!   CPU-writable and GPU-readable, which covers staging; `DEFAULT` is
//!   device-local.
//! - [ ] **Resource barriers.** Explicit, like Vulkan's, but with different
//!   state names. The frame graph will derive these once it owns resource
//!   state; until then a conservative `COMMON` transition, as the Vulkan
//!   backend does.
//! - [ ] **Shaders.** The GLSL in `mua-rhi-vulkan/shaders` cross-compiled to
//!   HLSL. `naga` has an `hlsl-out` backend, so the existing build-script
//!   approach carries over — then DXC to DXIL, which **does** add a
//!   toolchain dependency the other backends avoid.
//! - [ ] **Pipeline state.** `ID3D12PipelineState`, cached by the same key
//!   the Vulkan backend uses.
//! - [ ] **Command lists and fences.** `ID3D12GraphicsCommandList` with an
//!   `ID3D12Fence` for completion, replacing Vulkan's `VkFence`.
//! - [ ] **Parity tests** against `mua-rhi-cpu`, matching
//!   `mua-rhi-vulkan/tests/parity.rs`. Until these pass the backend is not
//!   done regardless of what it renders.
//!
//! # Conventions, so the shader is right the first time
//!
//! D3D12's clip depth is `[0, 1]` and its framebuffer origin is top-left —
//! **both matching the engine's own convention**, same as Vulkan and Metal.
//! So the HLSL needs **no** depth remap and readback needs **no** row flip.
//! Only the GL backend does, which is why it is the odd one out.
//!
//! D3D12's front face defaults to clockwise, where the engine winds
//! counter-clockwise. Set `FrontCounterClockwise = TRUE` in the rasterizer
//! state.
//!
//! Readback also needs the row pitch aligned to
//! `D3D12_TEXTURE_DATA_PITCH_ALIGNMENT` (256 bytes), so a readback buffer is
//! **not** simply `width * height * 4` the way it is elsewhere. That is the
//! detail most likely to be got wrong.

use mua_math::Mat4;
use mua_rhi::{
    BackendKind, Buffer, BufferDesc, BufferUsage, Capabilities, ClearValue, Device, DrawCall,
    RhiError, Texture, TextureDesc, TextureFormat, TextureUsage,
};

/// A D3D12 buffer. Not implemented.
#[derive(Debug)]
pub struct D3d12Buffer {
    size: usize,
    usage: BufferUsage,
}

impl Buffer for D3d12Buffer {
    fn size(&self) -> usize {
        self.size
    }
    fn usage(&self) -> BufferUsage {
        self.usage
    }
}

/// A D3D12 texture. Not implemented.
#[derive(Debug)]
pub struct D3d12Texture {
    width: u32,
    height: u32,
    format: TextureFormat,
    usage: TextureUsage,
}

impl Texture for D3d12Texture {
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

/// The D3D12 device — **a stub that always fails to initialize**.
#[derive(Debug)]
pub struct D3d12Device {
    _private: (),
}

fn todo_err(operation: &str) -> RhiError {
    RhiError::Unsupported { operation: operation.to_owned(), backend: "d3d12 (not implemented)" }
}

impl D3d12Device {
    /// Always fails.
    ///
    /// # Errors
    ///
    /// Always returns [`RhiError::NoBackendAvailable`]. See the crate
    /// documentation for what implementing this requires.
    pub fn new() -> Result<Self, RhiError> {
        Err(RhiError::NoBackendAvailable {
            tried: vec!["d3d12: not implemented — this backend is a stub. See \
                 crates/mua-rhi-d3d12/src/lib.rs for the work it needs."
                .to_owned()],
        })
    }

    /// Whether this build could use D3D12. Always `false` for now.
    #[must_use]
    pub const fn is_available() -> bool {
        false
    }
}

impl Device for D3d12Device {
    type Buffer = D3d12Buffer;
    type Texture = D3d12Texture;

    fn kind(&self) -> BackendKind {
        BackendKind::D3d12
    }

    fn capabilities(&self) -> Capabilities {
        // Claims nothing. A stub that advertised Vulkan-like capabilities
        // would make callers take code paths it cannot execute.
        Capabilities::minimal()
    }

    fn create_buffer(&mut self, _desc: &BufferDesc<'_>) -> Result<Self::Buffer, RhiError> {
        // TODO(d3d12): CreateCommittedResource on an UPLOAD heap for
        // CPU-writable data, DEFAULT for device-local.
        Err(todo_err("buffer creation"))
    }

    fn create_texture(&mut self, _desc: &TextureDesc<'_>) -> Result<Self::Texture, RhiError> {
        // TODO(d3d12): CreateCommittedResource with D3D12_RESOURCE_DIMENSION_TEXTURE2D.
        Err(todo_err("texture creation"))
    }

    fn write_buffer(
        &mut self,
        _buffer: &mut Self::Buffer,
        _offset: usize,
        _data: &[u8],
    ) -> Result<(), RhiError> {
        // TODO(d3d12): Map/memcpy/Unmap on an UPLOAD-heap resource.
        Err(todo_err("buffer writes"))
    }

    fn clear(&mut self, _target: &mut Self::Texture, _value: ClearValue) -> Result<(), RhiError> {
        // TODO(d3d12): ClearRenderTargetView / ClearDepthStencilView.
        Err(todo_err("clears"))
    }

    fn draw_indexed(
        &mut self,
        _target: &mut Self::Texture,
        _depth: Option<&mut Self::Texture>,
        _call: &DrawCall<'_>,
        _transform: &Mat4,
    ) -> Result<(), RhiError> {
        // TODO(d3d12): DrawIndexedInstanced. Set FrontCounterClockwise = TRUE —
        // D3D12 defaults to clockwise and the engine winds counter-clockwise.
        Err(todo_err("drawing"))
    }

    fn finish_blocking(&mut self) -> Result<(), RhiError> {
        // TODO(d3d12): Signal an ID3D12Fence and wait on its event.
        Err(todo_err("synchronization"))
    }

    fn read_texture(&mut self, _texture: &Self::Texture) -> Result<Vec<u8>, RhiError> {
        // TODO(d3d12): CopyTextureRegion to a READBACK buffer. Mind the 256-byte
        // row-pitch alignment — the buffer is NOT width * height * 4.
        Err(todo_err("texture readback"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_stub_refuses_to_initialize_and_says_why() {
        let e = D3d12Device::new().unwrap_err();
        let msg = e.to_string();
        assert!(msg.contains("not implemented"), "{msg}");
        assert!(msg.contains("lib.rs"), "the message should point at the work: {msg}");
        assert!(!D3d12Device::is_available());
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
