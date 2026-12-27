// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! The null RHI backend: accepts every call, draws nothing, counts everything.
//!
//! # Why
//!
//! NFR-12 requires the engine core to link and run with no graphics API
//! present. This backend is how:
//!
//! - **Core and tooling are testable headless.** Scene loading, culling, the
//!   frame graph and command recording can all be exercised with no GPU.
//! - **Submission cost is measurable in isolation.** Because drawing costs
//!   nothing here, a benchmark against this backend measures exactly the CPU
//!   side — which is what the draw-call budget in the performance model is
//!   about.
//!
//! It validates its inputs as strictly as a real backend. A draw call that
//! would be rejected by Vulkan is rejected here, so the null backend catches
//! errors rather than hiding them — a permissive null backend would be worse
//! than none.
//!
//! # Example
//!
//! ```
//! use mua_rhi::{BackendKind, Device};
//! use mua_rhi_null::NullDevice;
//!
//! let device = NullDevice::new();
//! assert_eq!(device.kind(), BackendKind::Null);
//! assert!(!device.capabilities().texture_readback, "nothing was drawn, so nothing reads back");
//! ```

use mua_math::Mat4;
use mua_rhi::{
    BackendKind, Buffer, BufferDesc, BufferUsage, Capabilities, ClearValue, Device, DrawCall,
    RhiError, Texture, TextureDesc, TextureFormat, TextureUsage,
};

/// A buffer that stores only its shape.
#[derive(Clone, Debug)]
pub struct NullBuffer {
    size: usize,
    usage: BufferUsage,
}

impl Buffer for NullBuffer {
    fn size(&self) -> usize {
        self.size
    }
    fn usage(&self) -> BufferUsage {
        self.usage
    }
}

/// A texture that stores only its shape.
#[derive(Clone, Debug)]
pub struct NullTexture {
    width: u32,
    height: u32,
    format: TextureFormat,
    usage: TextureUsage,
}

impl Texture for NullTexture {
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

/// Counters describing what was submitted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NullStats {
    /// Buffers created.
    pub buffers_created: u64,
    /// Textures created.
    pub textures_created: u64,
    /// Bytes requested across all buffer allocations.
    pub buffer_bytes: u64,
    /// Clears issued.
    pub clears: u64,
    /// Draw calls issued.
    pub draw_calls: u64,
    /// Triangles submitted.
    pub triangles: u64,
    /// Vertices referenced.
    pub vertices: u64,
}

/// The null device.
#[derive(Clone, Debug, Default)]
pub struct NullDevice {
    stats: NullStats,
}

impl NullDevice {
    /// A new device. Cannot fail.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// What has been submitted so far.
    #[inline]
    #[must_use]
    pub const fn stats(&self) -> NullStats {
        self.stats
    }

    /// Resets the counters.
    pub fn reset_stats(&mut self) {
        self.stats = NullStats::default();
    }
}

impl Device for NullDevice {
    type Buffer = NullBuffer;
    type Texture = NullTexture;

    fn kind(&self) -> BackendKind {
        BackendKind::Null
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            // Reports what a modern backend would, so that code paths gated on
            // these are exercised in headless tests rather than skipped.
            multi_threaded_recording: true,
            bindless: true,
            explicit_barriers: true,
            compute: true,
            indirect_draw: true,
            // The one honest "no": there are no pixels to read back.
            texture_readback: false,
            texture_sampling: false,
            max_texture_size: 16384,
        }
    }

    fn create_buffer(&mut self, desc: &BufferDesc<'_>) -> Result<Self::Buffer, RhiError> {
        if desc.size == 0 {
            return Err(RhiError::InvalidDescriptor {
                reason: format!("buffer '{}' has size 0; size must be at least 1", desc.label),
            });
        }
        self.stats.buffers_created += 1;
        self.stats.buffer_bytes += desc.size as u64;
        Ok(NullBuffer { size: desc.size, usage: desc.usage })
    }

    fn create_texture(&mut self, desc: &TextureDesc<'_>) -> Result<Self::Texture, RhiError> {
        if desc.width == 0 || desc.height == 0 {
            return Err(RhiError::InvalidDescriptor {
                reason: format!(
                    "texture '{}' is {}x{}; both dimensions must be at least 1",
                    desc.label, desc.width, desc.height
                ),
            });
        }
        self.stats.textures_created += 1;
        Ok(NullTexture {
            width: desc.width,
            height: desc.height,
            format: desc.format,
            usage: desc.usage,
        })
    }

    fn write_buffer(
        &mut self,
        buffer: &mut Self::Buffer,
        offset: usize,
        data: &[u8],
    ) -> Result<(), RhiError> {
        let end = offset.checked_add(data.len()).ok_or(RhiError::OutOfBounds {
            what: "buffer write offset".to_owned(),
            index: offset,
            limit: buffer.size,
        })?;
        if end > buffer.size {
            return Err(RhiError::OutOfBounds {
                what: "buffer write".to_owned(),
                index: end,
                limit: buffer.size,
            });
        }
        Ok(())
    }

    fn clear(&mut self, target: &mut Self::Texture, value: ClearValue) -> Result<(), RhiError> {
        if !target.usage.contains(TextureUsage::RENDER_TARGET) {
            return Err(RhiError::InvalidTarget {
                reason: "texture was created without RENDER_TARGET".to_owned(),
            });
        }
        let mismatched = match value {
            ClearValue::Color { .. } => target.format.is_depth(),
            ClearValue::Depth(_) => !target.format.is_depth(),
        };
        if mismatched {
            return Err(RhiError::InvalidTarget {
                reason: "clear value kind does not match the target format".to_owned(),
            });
        }
        self.stats.clears += 1;
        Ok(())
    }

    fn draw_indexed(
        &mut self,
        target: &mut Self::Texture,
        depth: Option<&mut Self::Texture>,
        call: &DrawCall<'_>,
        _transform: &Mat4,
    ) -> Result<(), RhiError> {
        if !target.usage.contains(TextureUsage::RENDER_TARGET) {
            return Err(RhiError::InvalidTarget {
                reason: "colour target was created without RENDER_TARGET".to_owned(),
            });
        }
        if target.format.is_depth() {
            return Err(RhiError::InvalidTarget {
                reason: "colour target has a depth format".to_owned(),
            });
        }
        if let Some(d) = depth {
            if !d.format.is_depth() {
                return Err(RhiError::InvalidTarget {
                    reason: "depth target does not have a depth format".to_owned(),
                });
            }
            if d.width != target.width || d.height != target.height {
                return Err(RhiError::InvalidTarget {
                    reason: "depth and colour target dimensions must match".to_owned(),
                });
            }
        }
        if call.indices.len() % 3 != 0 {
            return Err(RhiError::InvalidDescriptor {
                reason: format!(
                    "index count {} is not a multiple of 3; indices describe triangles",
                    call.indices.len()
                ),
            });
        }
        if let Some(&bad) = call.indices.iter().find(|&&i| i as usize >= call.vertices.len()) {
            return Err(RhiError::OutOfBounds {
                what: "vertex".to_owned(),
                index: bad as usize,
                limit: call.vertices.len(),
            });
        }

        self.stats.draw_calls += 1;
        self.stats.triangles += (call.indices.len() / 3) as u64;
        self.stats.vertices += call.vertices.len() as u64;
        Ok(())
    }

    fn finish_blocking(&mut self) -> Result<(), RhiError> {
        Ok(())
    }

    fn read_texture(&mut self, _texture: &Self::Texture) -> Result<Vec<u8>, RhiError> {
        Err(RhiError::Unsupported { operation: "texture readback".to_owned(), backend: "null" })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mua_math::{Vec2, Vec3};
    use mua_rhi::{CullMode, Vertex, Viewport};

    fn target(d: &mut NullDevice) -> NullTexture {
        d.create_texture(&TextureDesc {
            label: "t",
            width: 64,
            height: 64,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_TARGET,
        })
        .unwrap()
    }

    #[test]
    fn submission_is_counted() {
        let mut d = NullDevice::new();
        let mut t = target(&mut d);
        d.clear(&mut t, ClearValue::BLACK).unwrap();

        let v =
            [Vertex { position: Vec3::ZERO, normal: Vec3::Z, uv: Vec2::ZERO, color: [255; 4] }; 3];
        d.draw_indexed(
            &mut t,
            None,
            &DrawCall {
                vertices: &v,
                indices: &[0, 1, 2],
                viewport: Viewport::full(64, 64),
                cull: CullMode::Back,
            },
            &Mat4::IDENTITY,
        )
        .unwrap();

        let s = d.stats();
        assert_eq!(s.textures_created, 1);
        assert_eq!(s.clears, 1);
        assert_eq!(s.draw_calls, 1);
        assert_eq!(s.triangles, 1);
        assert_eq!(s.vertices, 3);
    }

    #[test]
    fn it_validates_as_strictly_as_a_real_backend() {
        // A permissive null backend hides bugs instead of catching them.
        let mut d = NullDevice::new();
        let mut t = target(&mut d);
        let v = [Vertex::default()];

        assert!(d
            .draw_indexed(
                &mut t,
                None,
                &DrawCall {
                    vertices: &v,
                    indices: &[0, 1],
                    viewport: Viewport::full(64, 64),
                    cull: CullMode::None
                },
                &Mat4::IDENTITY
            )
            .is_err());

        assert!(d
            .draw_indexed(
                &mut t,
                None,
                &DrawCall {
                    vertices: &v,
                    indices: &[0, 5, 9],
                    viewport: Viewport::full(64, 64),
                    cull: CullMode::None
                },
                &Mat4::IDENTITY
            )
            .is_err());

        assert!(d
            .create_buffer(&BufferDesc { label: "z", size: 0, usage: BufferUsage::VERTEX })
            .is_err());
    }

    #[test]
    fn readback_is_refused_with_a_clear_reason() {
        let mut d = NullDevice::new();
        let t = target(&mut d);
        let e = d.read_texture(&t).unwrap_err();
        assert!(e.to_string().contains("null"), "{e}");
        assert!(
            e.to_string().contains("capabilities"),
            "should point at the capability query: {e}"
        );
    }

    #[test]
    fn capabilities_are_honest_about_readback() {
        let c = NullDevice::new().capabilities();
        assert!(!c.texture_readback, "there are no pixels to read");
        assert!(c.compute, "gated code paths should still be exercised headless");
    }

    #[test]
    fn stats_reset() {
        let mut d = NullDevice::new();
        let _ = target(&mut d);
        assert_eq!(d.stats().textures_created, 1);
        d.reset_stats();
        assert_eq!(d.stats(), NullStats::default());
    }
}
