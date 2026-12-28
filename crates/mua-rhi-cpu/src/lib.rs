// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! A software rasterizer backend for MUA Engine.
//!
//! # Why a software backend exists
//!
//! Not as a fallback for slow machines — it is far too slow for that. It exists
//! because every other backend needs something to be checked against:
//!
//! 1. **It is the correctness oracle.** Per ADR-0010, a GPU backend's output is
//!    compared against this one. "The triangle looks wrong on Vulkan" becomes a
//!    testable claim.
//! 2. **It always works.** No driver, no SDK, no GPU, no display. So the render
//!    path is testable in `make ci` on any machine, which is the only automated
//!    coverage the project has (ADR-0005).
//! 3. **It is readable.** The whole pipeline is a few hundred lines of plain
//!    arithmetic, so what a GPU does opaquely can be inspected here.
//!
//! # What it implements
//!
//! Perspective-correct, depth-tested, back-face-culled rasterization of indexed
//! triangles with Lambertian shading from a fixed directional light. Half-space
//! edge functions with barycentric interpolation — the same algorithm a GPU's
//! fixed-function rasterizer uses.
//!
//! # Example
//!
//! ```
//! use mua_rhi::{ClearValue, Device, TextureDesc, TextureFormat, TextureUsage, MaterialParams};
//! use mua_rhi_cpu::CpuDevice;
//!
//! let mut device = CpuDevice::new();
//! let mut target = device
//!     .create_texture(&TextureDesc {
//!         label: "color",
//!         width: 64,
//!         height: 64,
//!         format: TextureFormat::Rgba8Unorm,
//!         usage: TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC,
//!     })
//!     .unwrap();
//!
//! device.clear(&mut target, ClearValue::Color { r: 1.0, g: 0.0, b: 0.0, a: 1.0 }).unwrap();
//! let pixels = device.read_texture(&target).unwrap();
//! assert_eq!(&pixels[0..4], &[255, 0, 0, 255]);
//! ```

mod image;
mod raster;

pub use image::write_ppm;

use mua_math::{Mat4, Vec3};
use mua_rhi::{
    BackendKind, Buffer, BufferDesc, BufferUsage, Capabilities, ClearValue, Device, DrawCall,
    MaterialParams, RhiError, Texture, TextureDesc, TextureFilter, TextureFormat, TextureUsage,
};

/// A buffer held in host memory.
#[derive(Clone, Debug)]
pub struct CpuBuffer {
    label: String,
    data: Vec<u8>,
    usage: BufferUsage,
}

impl CpuBuffer {
    /// The bytes.
    #[inline]
    #[must_use]
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// The label this buffer was created with.
    #[inline]
    #[must_use]
    pub fn label(&self) -> &str {
        &self.label
    }
}

impl Buffer for CpuBuffer {
    fn size(&self) -> usize {
        self.data.len()
    }
    fn usage(&self) -> BufferUsage {
        self.usage
    }
}

/// A texture held in host memory.
#[derive(Clone, Debug)]
pub struct CpuTexture {
    label: String,
    width: u32,
    height: u32,
    format: TextureFormat,
    usage: TextureUsage,
    /// Colour texels, or depth reinterpreted as `f32` through `to_ne_bytes`.
    data: Vec<u8>,
    /// How it is filtered when sampled.
    pub(crate) filter: TextureFilter,
}

impl CpuTexture {
    /// The raw texels.
    #[inline]
    #[must_use]
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// The label this texture was created with.
    #[inline]
    #[must_use]
    pub fn label(&self) -> &str {
        &self.label
    }

    /// Reads one RGBA texel. `None` when out of range or not a colour format.
    #[must_use]
    pub fn texel(&self, x: u32, y: u32) -> Option<[u8; 4]> {
        if self.format.is_depth() || x >= self.width || y >= self.height {
            return None;
        }
        let i = (y as usize * self.width as usize + x as usize) * 4;
        Some([self.data[i], self.data[i + 1], self.data[i + 2], self.data[i + 3]])
    }

    /// Reads one depth value. `None` when out of range or not a depth format.
    #[must_use]
    pub fn depth_at(&self, x: u32, y: u32) -> Option<f32> {
        if !self.format.is_depth() || x >= self.width || y >= self.height {
            return None;
        }
        let i = (y as usize * self.width as usize + x as usize) * 4;
        Some(f32::from_ne_bytes([
            self.data[i],
            self.data[i + 1],
            self.data[i + 2],
            self.data[i + 3],
        ]))
    }
}

impl Texture for CpuTexture {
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

/// The software rasterizer.
///
/// Always constructible — it cannot fail to initialize, which is the point.
#[derive(Clone, Debug, Default)]
pub struct CpuDevice {
    /// Direction the light travels *from*, in world space. Unit length.
    light_direction: Vec3,
    /// Ambient term, so back faces are not pure black.
    ambient: f32,
    draw_calls: u64,
    triangles_submitted: u64,
    triangles_rasterized: u64,
}

impl CpuDevice {
    /// A device with default lighting.
    #[must_use]
    pub fn new() -> Self {
        Self {
            light_direction: Vec3::new(-0.4, -1.0, -0.6).normalize(),
            ambient: 0.25,
            draw_calls: 0,
            triangles_submitted: 0,
            triangles_rasterized: 0,
        }
    }

    /// Sets the directional light. Normalized internally.
    #[must_use]
    pub fn with_light(mut self, direction: Vec3) -> Self {
        self.light_direction = direction.normalize();
        self
    }

    /// Sets the ambient term, clamped to `[0, 1]`.
    #[must_use]
    pub fn with_ambient(mut self, ambient: f32) -> Self {
        self.ambient = ambient.clamp(0.0, 1.0);
        self
    }

    /// Draw calls served.
    #[inline]
    #[must_use]
    pub const fn draw_calls(&self) -> u64 {
        self.draw_calls
    }

    /// Triangles submitted, before culling and clipping.
    #[inline]
    #[must_use]
    pub const fn triangles_submitted(&self) -> u64 {
        self.triangles_submitted
    }

    /// Triangles that survived culling and actually covered a pixel.
    #[inline]
    #[must_use]
    pub const fn triangles_rasterized(&self) -> u64 {
        self.triangles_rasterized
    }
}

impl Device for CpuDevice {
    type Buffer = CpuBuffer;
    type Texture = CpuTexture;

    fn kind(&self) -> BackendKind {
        BackendKind::Cpu
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            // Host memory, so recording from several threads is trivially fine.
            multi_threaded_recording: true,
            // Not emulated: a caller must not believe it has bindless here.
            bindless: false,
            // No driver to order accesses, but also no asynchrony to order.
            explicit_barriers: false,
            compute: false,
            indirect_draw: false,
            texture_readback: true,
            texture_sampling: true,
            max_texture_size: 16384,
        }
    }

    fn create_buffer(&mut self, desc: &BufferDesc<'_>) -> Result<Self::Buffer, RhiError> {
        if desc.size == 0 {
            return Err(RhiError::InvalidDescriptor {
                reason: format!("buffer '{}' has size 0; size must be at least 1", desc.label),
            });
        }
        Ok(CpuBuffer { label: desc.label.to_owned(), data: vec![0; desc.size], usage: desc.usage })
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
        let max = self.capabilities().max_texture_size;
        if desc.width > max || desc.height > max {
            return Err(RhiError::InvalidDescriptor {
                reason: format!(
                    "texture '{}' is {}x{}, exceeding the {max} texel limit",
                    desc.label, desc.width, desc.height
                ),
            });
        }
        let bytes = desc.width as usize * desc.height as usize * desc.format.bytes_per_texel();
        Ok(CpuTexture {
            label: desc.label.to_owned(),
            width: desc.width,
            height: desc.height,
            filter: TextureFilter::default(),
            format: desc.format,
            usage: desc.usage,
            data: vec![0; bytes],
        })
    }

    fn write_buffer(
        &mut self,
        buffer: &mut Self::Buffer,
        offset: usize,
        data: &[u8],
    ) -> Result<(), RhiError> {
        let end = offset.checked_add(data.len()).ok_or_else(|| RhiError::OutOfBounds {
            what: format!("buffer '{}' write offset", buffer.label),
            index: offset,
            limit: buffer.data.len(),
        })?;
        if end > buffer.data.len() {
            return Err(RhiError::OutOfBounds {
                what: format!("buffer '{}' write", buffer.label),
                index: end,
                limit: buffer.data.len(),
            });
        }
        buffer.data[offset..end].copy_from_slice(data);
        Ok(())
    }

    fn clear(&mut self, target: &mut Self::Texture, value: ClearValue) -> Result<(), RhiError> {
        if !target.usage.contains(TextureUsage::RENDER_TARGET) {
            return Err(RhiError::InvalidTarget {
                reason: format!("texture '{}' was created without RENDER_TARGET", target.label),
            });
        }
        match value {
            ClearValue::Color { r, g, b, a } => {
                if target.format.is_depth() {
                    return Err(RhiError::InvalidTarget {
                        reason: format!(
                            "texture '{}' is a depth format; clear it with ClearValue::Depth",
                            target.label
                        ),
                    });
                }
                let px = [to_u8(r), to_u8(g), to_u8(b), to_u8(a)];
                for texel in target.data.chunks_exact_mut(4) {
                    texel.copy_from_slice(&px);
                }
            }
            ClearValue::Depth(d) => {
                if !target.format.is_depth() {
                    return Err(RhiError::InvalidTarget {
                        reason: format!(
                            "texture '{}' is a colour format; clear it with ClearValue::Color",
                            target.label
                        ),
                    });
                }
                let bytes = d.to_ne_bytes();
                for texel in target.data.chunks_exact_mut(4) {
                    texel.copy_from_slice(&bytes);
                }
            }
        }
        Ok(())
    }

    fn draw_indexed(
        &mut self,
        target: &mut Self::Texture,
        depth: Option<&mut Self::Texture>,
        call: &DrawCall<'_>,
        transform: &Mat4,
    ) -> Result<(), RhiError> {
        self.draw_calls += 1;
        raster::draw(self, target, depth, call, transform, None, &MaterialParams::default())
    }

    fn draw_indexed_textured(
        &mut self,
        target: &mut Self::Texture,
        depth: Option<&mut Self::Texture>,
        call: &DrawCall<'_>,
        transform: &Mat4,
        texture: &Self::Texture,
    ) -> Result<(), RhiError> {
        if texture.format != TextureFormat::Rgba8Unorm {
            return Err(RhiError::InvalidTarget {
                reason: format!(
                    "texture '{}' is {:?}; sampling needs Rgba8Unorm",
                    texture.label, texture.format
                ),
            });
        }
        self.draw_calls += 1;
        // Borrowed immutably while the target is borrowed mutably, so a draw
        // cannot sample the surface it is writing to — the one case that would
        // read half-written pixels.
        raster::draw(
            self,
            target,
            depth,
            call,
            transform,
            Some(texture),
            &MaterialParams::default(),
        )
    }

    fn draw_indexed_material(
        &mut self,
        target: &mut Self::Texture,
        depth: Option<&mut Self::Texture>,
        call: &DrawCall<'_>,
        transform: &Mat4,
        texture: Option<&Self::Texture>,
        material: &MaterialParams,
    ) -> Result<(), RhiError> {
        if let Some(texture) = texture {
            if texture.format != TextureFormat::Rgba8Unorm {
                return Err(RhiError::InvalidTarget {
                    reason: format!(
                        "texture '{}' is {:?}; sampling needs Rgba8Unorm",
                        texture.label, texture.format
                    ),
                });
            }
        }
        self.draw_calls += 1;
        raster::draw(self, target, depth, call, transform, texture, material)
    }

    fn set_texture_filter(
        &mut self,
        texture: &mut Self::Texture,
        filter: TextureFilter,
    ) -> Result<(), RhiError> {
        texture.filter = filter;
        Ok(())
    }

    fn upload_texture(&mut self, texture: &mut Self::Texture, data: &[u8]) -> Result<(), RhiError> {
        let expected = texture.width as usize * texture.height as usize * 4;
        if texture.format != TextureFormat::Rgba8Unorm {
            return Err(RhiError::InvalidTarget {
                reason: format!(
                    "texture '{}' is {:?}; upload needs Rgba8Unorm",
                    texture.label, texture.format
                ),
            });
        }
        if data.len() != expected {
            return Err(RhiError::OutOfBounds {
                what: format!("upload to '{}'", texture.label),
                index: data.len(),
                limit: expected,
            });
        }
        texture.data.copy_from_slice(data);
        Ok(())
    }

    fn finish_blocking(&mut self) -> Result<(), RhiError> {
        // Everything is synchronous here; nothing to wait for.
        Ok(())
    }

    fn read_texture(&mut self, texture: &Self::Texture) -> Result<Vec<u8>, RhiError> {
        if !texture.usage.contains(TextureUsage::COPY_SRC) {
            return Err(RhiError::InvalidTarget {
                reason: format!("texture '{}' was created without COPY_SRC", texture.label),
            });
        }
        Ok(texture.data.clone())
    }
}

#[inline]
fn to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    fn color_target(d: &mut CpuDevice, w: u32, h: u32) -> CpuTexture {
        d.create_texture(&TextureDesc {
            label: "color",
            width: w,
            height: h,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC,
        })
        .unwrap()
    }

    #[test]
    fn clearing_sets_every_texel() {
        let mut d = CpuDevice::new();
        let mut t = color_target(&mut d, 8, 8);
        d.clear(&mut t, ClearValue::Color { r: 0.0, g: 1.0, b: 0.0, a: 1.0 }).unwrap();
        for y in 0..8 {
            for x in 0..8 {
                assert_eq!(t.texel(x, y), Some([0, 255, 0, 255]), "texel {x},{y}");
            }
        }
    }

    #[test]
    fn clearing_a_non_target_is_an_error_naming_the_fix() {
        let mut d = CpuDevice::new();
        let mut t = d
            .create_texture(&TextureDesc {
                label: "sampled-only",
                width: 4,
                height: 4,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::SAMPLED,
            })
            .unwrap();
        let err = d.clear(&mut t, ClearValue::BLACK).unwrap_err();
        assert!(err.to_string().contains("RENDER_TARGET"), "{err}");
    }

    #[test]
    fn clearing_with_the_wrong_value_kind_is_rejected() {
        let mut d = CpuDevice::new();
        let mut color = color_target(&mut d, 4, 4);
        assert!(d.clear(&mut color, ClearValue::Depth(1.0)).is_err());

        let mut dep = d
            .create_texture(&TextureDesc {
                label: "depth",
                width: 4,
                height: 4,
                format: TextureFormat::Depth32Float,
                usage: TextureUsage::RENDER_TARGET,
            })
            .unwrap();
        assert!(d.clear(&mut dep, ClearValue::BLACK).is_err());
        assert!(d.clear(&mut dep, ClearValue::FAR).is_ok());
    }

    #[test]
    fn depth_clear_writes_the_float_value() {
        let mut d = CpuDevice::new();
        let mut dep = d
            .create_texture(&TextureDesc {
                label: "depth",
                width: 4,
                height: 4,
                format: TextureFormat::Depth32Float,
                usage: TextureUsage::RENDER_TARGET,
            })
            .unwrap();
        d.clear(&mut dep, ClearValue::Depth(0.75)).unwrap();
        assert_eq!(dep.depth_at(2, 2), Some(0.75));
    }

    #[test]
    fn zero_sized_resources_are_rejected_with_a_useful_message() {
        let mut d = CpuDevice::new();
        let e = d
            .create_texture(&TextureDesc {
                label: "bad",
                width: 0,
                height: 8,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_TARGET,
            })
            .unwrap_err();
        assert!(e.to_string().contains("0x8"), "{e}");

        let e = d
            .create_buffer(&BufferDesc { label: "bad", size: 0, usage: BufferUsage::VERTEX })
            .unwrap_err();
        assert!(e.to_string().contains("size 0"), "{e}");
    }

    #[test]
    fn buffer_write_round_trips_and_bounds_are_checked() {
        let mut d = CpuDevice::new();
        let mut b = d
            .create_buffer(&BufferDesc { label: "b", size: 16, usage: BufferUsage::VERTEX })
            .unwrap();
        d.write_buffer(&mut b, 4, &[1, 2, 3, 4]).unwrap();
        assert_eq!(&b.data()[4..8], &[1, 2, 3, 4]);
        assert_eq!(b.size(), 16);

        let e = d.write_buffer(&mut b, 14, &[1, 2, 3, 4]).unwrap_err();
        assert!(e.to_string().contains("out of bounds"), "{e}");
        let e = d.write_buffer(&mut b, usize::MAX, &[1]).unwrap_err();
        assert!(matches!(e, RhiError::OutOfBounds { .. }), "overflow should be caught");
    }

    #[test]
    fn readback_requires_copy_src() {
        let mut d = CpuDevice::new();
        let t = d
            .create_texture(&TextureDesc {
                label: "no-copy",
                width: 4,
                height: 4,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_TARGET,
            })
            .unwrap();
        assert!(d.read_texture(&t).is_err());
    }

    #[test]
    fn readback_size_matches_the_format() {
        let mut d = CpuDevice::new();
        let t = color_target(&mut d, 10, 7);
        assert_eq!(d.read_texture(&t).unwrap().len(), 10 * 7 * 4);
        assert_eq!(t.byte_size(), 10 * 7 * 4);
    }

    #[test]
    fn the_device_reports_what_it_actually_supports() {
        let c = CpuDevice::new().capabilities();
        assert!(c.texture_readback, "readback is this backend's whole purpose");
        assert!(!c.bindless, "must not claim a feature it does not emulate");
        assert!(!c.compute);
        assert_eq!(CpuDevice::new().kind(), BackendKind::Cpu);
    }

    #[test]
    fn oversized_textures_are_rejected() {
        let mut d = CpuDevice::new();
        let e = d
            .create_texture(&TextureDesc {
                label: "huge",
                width: 99_999,
                height: 4,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_TARGET,
            })
            .unwrap_err();
        assert!(e.to_string().contains("16384"), "should name the limit: {e}");
    }
}
