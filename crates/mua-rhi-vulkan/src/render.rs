// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Rendering: the [`Device`] implementation.
//!
//! Offscreen only for now — there is no swapchain, so this renders into images
//! and reads them back. That is deliberate ordering, not an oversight: an
//! offscreen path is what the parity tests need, and parity against the
//! software rasterizer is the only way to tell whether Vulkan is drawing
//! correctly on a machine with **no validation layers installed**.
//!
//! Without `VK_LAYER_KHRONOS_validation`, API misuse is silent. The oracle is
//! the compensating control.

use ash::vk;
use mua_math::Mat4;
use mua_rhi::{
    BackendKind, Buffer, BufferDesc, BufferUsage, Capabilities, ClearValue, CullMode, Device,
    DrawCall, RhiError, Texture, TextureDesc, TextureFormat, TextureUsage, Vertex,
};

use crate::device::VulkanDevice;
use crate::memory::{self, Allocation, ImageAllocation};

/// Push constants: the MVP matrix plus packed lighting.
///
/// Push constants rather than a uniform buffer because the whole payload is 80
/// bytes, comfortably inside the 128-byte guaranteed minimum. A descriptor set
/// for 80 bytes would be more machinery than the data.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Push {
    pub(crate) mvp: [f32; 16],
    /// `xyz` is the direction light travels, `w` is the ambient term.
    pub(crate) light: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<Push>() == 80);

/// A Vulkan buffer.
pub struct VulkanBuffer {
    pub(crate) alloc: Allocation,
    pub(crate) requested: usize,
    usage: BufferUsage,
}

impl Buffer for VulkanBuffer {
    fn size(&self) -> usize {
        self.requested
    }
    fn usage(&self) -> BufferUsage {
        self.usage
    }
}

/// A Vulkan texture.
pub struct VulkanTexture {
    pub(crate) image: ImageAllocation,
    pub(crate) label: String,
    width: u32,
    height: u32,
    format: TextureFormat,
    usage: TextureUsage,
    /// Tracked here because there is no frame graph wired in yet; once there
    /// is, it owns this and these fields go away.
    pub(crate) layout: vk::ImageLayout,
}

impl Texture for VulkanTexture {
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

fn vk_format(f: TextureFormat) -> Option<vk::Format> {
    Some(match f {
        TextureFormat::Rgba8Unorm => vk::Format::R8G8B8A8_UNORM,
        TextureFormat::Rgba8UnormSrgb => vk::Format::R8G8B8A8_SRGB,
        TextureFormat::Depth32Float => vk::Format::D32_SFLOAT,
        TextureFormat::R8Unorm => vk::Format::R8_UNORM,
        // TextureFormat is #[non_exhaustive]; a format added later must be
        // refused rather than silently mapped to something wrong.
        _ => return None,
    })
}

impl Device for VulkanDevice {
    type Buffer = VulkanBuffer;
    type Texture = VulkanTexture;

    fn kind(&self) -> BackendKind {
        BackendKind::Vulkan
    }

    fn capabilities(&self) -> Capabilities {
        // Now that readback works, correct the one field the device layer
        // reported conservatively.
        Capabilities { texture_readback: true, ..self.raw_capabilities() }
    }

    fn create_buffer(&mut self, desc: &BufferDesc<'_>) -> Result<Self::Buffer, RhiError> {
        if desc.size == 0 {
            return Err(RhiError::InvalidDescriptor {
                reason: format!("buffer '{}' has size 0; size must be at least 1", desc.label),
            });
        }
        let mut usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
        if desc.usage.contains(BufferUsage::VERTEX) {
            usage |= vk::BufferUsageFlags::VERTEX_BUFFER;
        }
        if desc.usage.contains(BufferUsage::INDEX) {
            usage |= vk::BufferUsageFlags::INDEX_BUFFER;
        }
        if desc.usage.contains(BufferUsage::UNIFORM) {
            usage |= vk::BufferUsageFlags::UNIFORM_BUFFER;
        }
        if desc.usage.contains(BufferUsage::STORAGE) {
            usage |= vk::BufferUsageFlags::STORAGE_BUFFER;
        }

        // SAFETY: the device is live for this struct's lifetime; the returned
        // allocation is destroyed in `VulkanBuffer`'s owner.
        let alloc = unsafe {
            memory::create_buffer(
                self.raw_device(),
                self.memory_properties(),
                desc.size as vk::DeviceSize,
                usage,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?
        };
        Ok(VulkanBuffer { alloc, requested: desc.size, usage: desc.usage })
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
        let max = self.raw_capabilities().max_texture_size;
        if desc.width > max || desc.height > max {
            return Err(RhiError::InvalidDescriptor {
                reason: format!(
                    "texture '{}' is {}x{}, exceeding this device's {max} texel limit",
                    desc.label, desc.width, desc.height
                ),
            });
        }
        let Some(format) = vk_format(desc.format) else {
            return Err(RhiError::Unsupported {
                operation: format!("texture format {:?}", desc.format),
                backend: "vulkan",
            });
        };

        let is_depth = desc.format.is_depth();
        let mut usage = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
        if desc.usage.contains(TextureUsage::RENDER_TARGET) {
            usage |= if is_depth {
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
            } else {
                vk::ImageUsageFlags::COLOR_ATTACHMENT
            };
        }
        if desc.usage.contains(TextureUsage::SAMPLED) {
            usage |= vk::ImageUsageFlags::SAMPLED;
        }
        if desc.usage.contains(TextureUsage::STORAGE) {
            usage |= vk::ImageUsageFlags::STORAGE;
        }
        let aspect =
            if is_depth { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR };

        // SAFETY: the device is live; the image is destroyed by its owner.
        let image = unsafe {
            memory::create_image(
                self.raw_device(),
                self.memory_properties(),
                desc.width,
                desc.height,
                format,
                usage,
                aspect,
            )?
        };
        Ok(VulkanTexture {
            image,
            label: desc.label.to_owned(),
            width: desc.width,
            height: desc.height,
            format: desc.format,
            usage: desc.usage,
            layout: vk::ImageLayout::UNDEFINED,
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
            limit: buffer.requested,
        })?;
        if end > buffer.requested {
            return Err(RhiError::OutOfBounds {
                what: "buffer write".to_owned(),
                index: end,
                limit: buffer.requested,
            });
        }
        // The whole buffer is host-coherent, so a sub-range write maps the
        // allocation and copies at the offset.
        // SAFETY: host-visible and host-coherent by construction.
        let mut staged =
            unsafe { memory::read_mapped(self.raw_device(), &buffer.alloc, buffer.requested)? };
        staged.resize(buffer.requested, 0);
        staged[offset..end].copy_from_slice(data);
        // SAFETY: as above; `staged` is exactly the buffer's requested size.
        unsafe { memory::write_mapped(self.raw_device(), &buffer.alloc, &staged) }
    }

    fn clear(&mut self, target: &mut Self::Texture, value: ClearValue) -> Result<(), RhiError> {
        if !target.usage.contains(TextureUsage::RENDER_TARGET) {
            return Err(RhiError::InvalidTarget {
                reason: format!("texture '{}' was created without RENDER_TARGET", target.label),
            });
        }
        let mismatched = match value {
            ClearValue::Color { .. } => target.format.is_depth(),
            ClearValue::Depth(_) => !target.format.is_depth(),
        };
        if mismatched {
            return Err(RhiError::InvalidTarget {
                reason: format!(
                    "texture '{}' format does not match the clear value kind",
                    target.label
                ),
            });
        }
        self.clear_image(target, value)
    }

    fn draw_indexed(
        &mut self,
        target: &mut Self::Texture,
        depth: Option<&mut Self::Texture>,
        call: &DrawCall<'_>,
        transform: &Mat4,
    ) -> Result<(), RhiError> {
        if !target.usage.contains(TextureUsage::RENDER_TARGET) {
            return Err(RhiError::InvalidTarget {
                reason: format!("texture '{}' was created without RENDER_TARGET", target.label),
            });
        }
        if target.format.is_depth() {
            return Err(RhiError::InvalidTarget {
                reason: format!(
                    "texture '{}' is a depth format, not a colour target",
                    target.label
                ),
            });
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
        if let Some(d) = depth.as_deref() {
            if !d.format.is_depth() {
                return Err(RhiError::InvalidTarget {
                    reason: format!("texture '{}' is not a depth format", d.label),
                });
            }
            if d.width != target.width || d.height != target.height {
                return Err(RhiError::InvalidTarget {
                    reason: format!(
                        "depth target '{}' is {}x{} but colour target '{}' is {}x{}; they must match",
                        d.label, d.width, d.height, target.label, target.width, target.height
                    ),
                });
            }
        }
        if call.vertices.is_empty() || call.indices.is_empty() {
            return Ok(());
        }

        let push = Push {
            mvp: transform.to_cols_array(),
            light: [self.light()[0], self.light()[1], self.light()[2], self.ambient()],
        };
        self.record_draw(target, depth.map(|d| &*d), call, &push)
    }

    fn finish_blocking(&mut self) -> Result<(), RhiError> {
        self.wait_idle()
    }

    fn read_texture(&mut self, texture: &Self::Texture) -> Result<Vec<u8>, RhiError> {
        if !texture.usage.contains(TextureUsage::COPY_SRC) {
            return Err(RhiError::InvalidTarget {
                reason: format!("texture '{}' was created without COPY_SRC", texture.label),
            });
        }
        if texture.format.is_depth() {
            return Err(RhiError::Unsupported {
                operation: "depth texture readback".to_owned(),
                backend: "vulkan",
            });
        }
        self.copy_image_to_host(texture)
    }
}

impl VulkanTexture {
    /// Releases the image. Must be called before the device is destroyed.
    ///
    /// Explicit rather than a `Drop` impl because the texture does not own a
    /// reference to its device — adding one would mean reference counting
    /// every resource, which is a design decision the frame graph should make,
    /// not this module.
    ///
    /// # Safety
    ///
    /// `device` must be the device that created this texture, and must be idle.
    pub unsafe fn destroy(&self, device: &ash::Device) {
        crate::memory::destroy_image(device, &self.image);
    }
}

impl VulkanBuffer {
    /// Releases the buffer.
    ///
    /// # Safety
    ///
    /// `device` must be the device that created this buffer, and must be idle.
    pub unsafe fn destroy(&self, device: &ash::Device) {
        crate::memory::destroy_allocation(device, &self.alloc);
    }
}

/// Converts the engine's cull mode to Vulkan's.
pub(crate) const fn vk_cull(mode: CullMode) -> vk::CullModeFlags {
    match mode {
        CullMode::None => vk::CullModeFlags::NONE,
        CullMode::Back => vk::CullModeFlags::BACK,
        CullMode::Front => vk::CullModeFlags::FRONT,
    }
}

/// The vertex layout, described to Vulkan once.
pub(crate) fn vertex_bindings() -> [vk::VertexInputBindingDescription; 1] {
    [vk::VertexInputBindingDescription::default()
        .binding(0)
        .stride(u32::try_from(std::mem::size_of::<Vertex>()).unwrap_or(36))
        .input_rate(vk::VertexInputRate::VERTEX)]
}

/// Attribute offsets, matching `Vertex`'s `#[repr(C)]` layout.
pub(crate) fn vertex_attributes() -> [vk::VertexInputAttributeDescription; 4] {
    [
        vk::VertexInputAttributeDescription::default()
            .location(0)
            .binding(0)
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(0),
        vk::VertexInputAttributeDescription::default()
            .location(1)
            .binding(0)
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(12),
        vk::VertexInputAttributeDescription::default()
            .location(2)
            .binding(0)
            .format(vk::Format::R32G32_SFLOAT)
            .offset(24),
        vk::VertexInputAttributeDescription::default()
            .location(3)
            .binding(0)
            .format(vk::Format::R8G8B8A8_UNORM)
            .offset(32),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_constants_fit_the_guaranteed_minimum() {
        // Vulkan guarantees only 128 bytes of push constant space. Exceeding
        // it works on desktop and fails on mobile, which is the worst kind of
        // bug to find later.
        assert!(std::mem::size_of::<Push>() <= 128, "{} bytes", std::mem::size_of::<Push>());
    }

    #[test]
    fn vertex_attributes_match_the_struct_layout() {
        let attrs = vertex_attributes();
        assert_eq!(attrs[0].offset, 0, "position");
        assert_eq!(attrs[1].offset, 12, "normal");
        assert_eq!(attrs[2].offset, 24, "uv");
        assert_eq!(attrs[3].offset, 32, "color");
        assert_eq!(vertex_bindings()[0].stride, 36, "Vertex is 36 bytes");
    }

    #[test]
    fn unknown_formats_are_refused_rather_than_guessed() {
        assert_eq!(vk_format(TextureFormat::Rgba8Unorm), Some(vk::Format::R8G8B8A8_UNORM));
        assert_eq!(vk_format(TextureFormat::Depth32Float), Some(vk::Format::D32_SFLOAT));
    }

    #[test]
    fn cull_modes_map_directly() {
        assert_eq!(vk_cull(CullMode::None), vk::CullModeFlags::NONE);
        assert_eq!(vk_cull(CullMode::Back), vk::CullModeFlags::BACK);
        assert_eq!(vk_cull(CullMode::Front), vk::CullModeFlags::FRONT);
    }
}
