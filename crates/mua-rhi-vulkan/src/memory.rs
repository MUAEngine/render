// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Buffers, images and the memory behind them.
//!
//! Vulkan makes allocation the caller's problem, which is the point: the
//! driver does not guess. This module is the smallest thing that discharges
//! that responsibility correctly.
//!
//! **One allocation per resource.** A real engine sub-allocates from large
//! blocks, because drivers cap the total allocation count (often 4096) and
//! each one costs. Doing that properly means a suballocator with free-list
//! merging, which is a separate piece of work — and doing it *badly* is worse
//! than not doing it. Stated here so the limitation is visible rather than
//! discovered at 4096 textures.

use ash::vk;
use mua_rhi::RhiError;

/// A buffer and the memory it owns.
pub struct Allocation {
    /// The buffer handle.
    pub buffer: vk::Buffer,
    /// Its memory.
    pub memory: vk::DeviceMemory,
    /// Size in bytes.
    pub size: vk::DeviceSize,
    /// `true` when the host can map it.
    pub host_visible: bool,
}

/// An image, its view, and its memory.
pub struct ImageAllocation {
    /// The image handle.
    pub image: vk::Image,
    /// A full view of it.
    pub view: vk::ImageView,
    /// Its memory.
    pub memory: vk::DeviceMemory,
}

/// Finds a memory type satisfying `type_bits` and `properties`.
///
/// # Errors
///
/// Returns [`RhiError::OutOfMemory`] when no heap matches, which on a real
/// device means the property combination is impossible rather than that memory
/// ran out — so the message names the properties.
pub fn find_memory_type(
    props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    required: vk::MemoryPropertyFlags,
) -> Result<u32, RhiError> {
    for i in 0..props.memory_type_count {
        let suitable = type_bits & (1 << i) != 0;
        let has_props = props.memory_types[i as usize].property_flags.contains(required);
        if suitable && has_props {
            return Ok(i);
        }
    }
    Err(RhiError::OutOfMemory { label: format!("memory type with {required:?}"), bytes: 0 })
}

/// Allocates a buffer.
///
/// # Errors
///
/// Returns [`RhiError::OutOfMemory`] on allocation failure.
///
/// # Safety
///
/// `device` must be live, and the returned allocation must be destroyed with
/// [`destroy_allocation`] before the device is.
pub unsafe fn create_buffer(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    size: vk::DeviceSize,
    usage: vk::BufferUsageFlags,
    properties: vk::MemoryPropertyFlags,
) -> Result<Allocation, RhiError> {
    let info = vk::BufferCreateInfo::default()
        .size(size.max(1))
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);

    let buffer = device.create_buffer(&info, None).map_err(|e| RhiError::OutOfMemory {
        label: format!("vkCreateBuffer: {e}"),
        bytes: size as usize,
    })?;

    let reqs = device.get_buffer_memory_requirements(buffer);
    let type_index = match find_memory_type(mem_props, reqs.memory_type_bits, properties) {
        Ok(i) => i,
        Err(e) => {
            device.destroy_buffer(buffer, None);
            return Err(e);
        }
    };

    let alloc_info =
        vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(type_index);
    let memory = match device.allocate_memory(&alloc_info, None) {
        Ok(m) => m,
        Err(e) => {
            device.destroy_buffer(buffer, None);
            return Err(RhiError::OutOfMemory {
                label: format!("vkAllocateMemory: {e}"),
                bytes: reqs.size as usize,
            });
        }
    };

    if let Err(e) = device.bind_buffer_memory(buffer, memory, 0) {
        device.destroy_buffer(buffer, None);
        device.free_memory(memory, None);
        return Err(RhiError::DeviceLost { reason: format!("vkBindBufferMemory: {e}") });
    }

    Ok(Allocation {
        buffer,
        memory,
        size: reqs.size,
        host_visible: properties.contains(vk::MemoryPropertyFlags::HOST_VISIBLE),
    })
}

/// Copies `data` into a host-visible allocation.
///
/// # Errors
///
/// Returns [`RhiError::InvalidDescriptor`] if the allocation is not host
/// visible, or [`RhiError::OutOfBounds`] if `data` does not fit.
///
/// # Safety
///
/// `device` must be live and `alloc` must belong to it.
pub unsafe fn write_mapped(
    device: &ash::Device,
    alloc: &Allocation,
    data: &[u8],
) -> Result<(), RhiError> {
    if !alloc.host_visible {
        return Err(RhiError::InvalidDescriptor {
            reason: "buffer is not host-visible; upload through a staging buffer".to_owned(),
        });
    }
    if data.len() as vk::DeviceSize > alloc.size {
        return Err(RhiError::OutOfBounds {
            what: "buffer write".to_owned(),
            index: data.len(),
            limit: alloc.size as usize,
        });
    }
    let ptr = device
        .map_memory(alloc.memory, 0, alloc.size, vk::MemoryMapFlags::empty())
        .map_err(|e| RhiError::DeviceLost { reason: format!("vkMapMemory: {e}") })?;
    std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.cast::<u8>(), data.len());
    device.unmap_memory(alloc.memory);
    Ok(())
}

/// Reads a host-visible allocation back.
///
/// # Errors
///
/// Returns [`RhiError::InvalidDescriptor`] if the allocation is not host
/// visible.
///
/// # Safety
///
/// `device` must be live and `alloc` must belong to it.
pub unsafe fn read_mapped(
    device: &ash::Device,
    alloc: &Allocation,
    len: usize,
) -> Result<Vec<u8>, RhiError> {
    if !alloc.host_visible {
        return Err(RhiError::InvalidDescriptor {
            reason: "buffer is not host-visible; read back through a staging buffer".to_owned(),
        });
    }
    let ptr = device
        .map_memory(alloc.memory, 0, alloc.size, vk::MemoryMapFlags::empty())
        .map_err(|e| RhiError::DeviceLost { reason: format!("vkMapMemory: {e}") })?;
    let mut out = vec![0_u8; len.min(alloc.size as usize)];
    std::ptr::copy_nonoverlapping(ptr.cast::<u8>(), out.as_mut_ptr(), out.len());
    device.unmap_memory(alloc.memory);
    Ok(out)
}

/// Destroys a buffer allocation.
///
/// # Safety
///
/// `device` must be live, `alloc` must belong to it, and no work using it may
/// still be in flight.
pub unsafe fn destroy_allocation(device: &ash::Device, alloc: &Allocation) {
    device.destroy_buffer(alloc.buffer, None);
    device.free_memory(alloc.memory, None);
}

/// Allocates an image with a full view.
///
/// # Errors
///
/// Returns [`RhiError::OutOfMemory`] on failure.
///
/// # Safety
///
/// `device` must be live, and the result destroyed with [`destroy_image`].
pub unsafe fn create_image(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    width: u32,
    height: u32,
    format: vk::Format,
    usage: vk::ImageUsageFlags,
    aspect: vk::ImageAspectFlags,
) -> Result<ImageAllocation, RhiError> {
    let info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(format)
        .extent(vk::Extent3D { width: width.max(1), height: height.max(1), depth: 1 })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);

    let image = device
        .create_image(&info, None)
        .map_err(|e| RhiError::OutOfMemory { label: format!("vkCreateImage: {e}"), bytes: 0 })?;

    let reqs = device.get_image_memory_requirements(image);
    let type_index = match find_memory_type(
        mem_props,
        reqs.memory_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    ) {
        Ok(i) => i,
        Err(e) => {
            device.destroy_image(image, None);
            return Err(e);
        }
    };

    let alloc_info =
        vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(type_index);
    let memory = match device.allocate_memory(&alloc_info, None) {
        Ok(m) => m,
        Err(e) => {
            device.destroy_image(image, None);
            return Err(RhiError::OutOfMemory {
                label: format!("vkAllocateMemory for image: {e}"),
                bytes: reqs.size as usize,
            });
        }
    };
    if let Err(e) = device.bind_image_memory(image, memory, 0) {
        device.destroy_image(image, None);
        device.free_memory(memory, None);
        return Err(RhiError::DeviceLost { reason: format!("vkBindImageMemory: {e}") });
    }

    let view_info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(format)
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(aspect)
                .base_mip_level(0)
                .level_count(1)
                .base_array_layer(0)
                .layer_count(1),
        );
    let view = match device.create_image_view(&view_info, None) {
        Ok(v) => v,
        Err(e) => {
            device.destroy_image(image, None);
            device.free_memory(memory, None);
            return Err(RhiError::DeviceLost { reason: format!("vkCreateImageView: {e}") });
        }
    };

    Ok(ImageAllocation { image, view, memory })
}

/// Destroys an image allocation.
///
/// # Safety
///
/// `device` must be live, the allocation must belong to it, and no work using
/// it may still be in flight.
pub unsafe fn destroy_image(device: &ash::Device, img: &ImageAllocation) {
    device.destroy_image_view(img.view, None);
    device.destroy_image(img.image, None);
    device.free_memory(img.memory, None);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn props_with(types: &[vk::MemoryPropertyFlags]) -> vk::PhysicalDeviceMemoryProperties {
        let mut p = vk::PhysicalDeviceMemoryProperties {
            memory_type_count: u32::try_from(types.len()).unwrap(),
            ..Default::default()
        };
        for (i, f) in types.iter().enumerate() {
            p.memory_types[i] = vk::MemoryType::default().property_flags(*f);
        }
        p
    }

    #[test]
    fn the_first_matching_memory_type_is_chosen() {
        let p = props_with(&[
            vk::MemoryPropertyFlags::empty(),
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE,
        ]);
        let i = find_memory_type(&p, 0b111, vk::MemoryPropertyFlags::DEVICE_LOCAL).unwrap();
        assert_eq!(i, 1);
    }

    #[test]
    fn type_bits_restrict_the_choice() {
        // The driver says only type 2 is usable for this resource, so the
        // search must skip type 1 even though it has the right properties.
        let p = props_with(&[
            vk::MemoryPropertyFlags::empty(),
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        ]);
        let i = find_memory_type(&p, 0b100, vk::MemoryPropertyFlags::DEVICE_LOCAL).unwrap();
        assert_eq!(i, 2);
    }

    #[test]
    fn an_impossible_combination_is_an_error_naming_the_properties() {
        let p = props_with(&[vk::MemoryPropertyFlags::DEVICE_LOCAL]);
        let e = find_memory_type(
            &p,
            0b1,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
        .unwrap_err();
        assert!(e.to_string().contains("HOST_VISIBLE"), "{e}");
    }

    #[test]
    fn all_required_flags_must_be_present_not_just_some() {
        let p = props_with(&[vk::MemoryPropertyFlags::HOST_VISIBLE]);
        assert!(find_memory_type(
            &p,
            0b1,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
        )
        .is_err());
        assert!(find_memory_type(&p, 0b1, vk::MemoryPropertyFlags::HOST_VISIBLE).is_ok());
    }
}
