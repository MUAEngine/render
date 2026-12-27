// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Command recording and submission.
//!
//! Every operation here is **submit-and-wait**: record, submit, block on a
//! fence. That is the simplest thing that is correct, and it is correct — but
//! it also means the CPU and GPU never overlap, so this is not how a frame
//! should eventually work.
//!
//! Proper pipelining needs several frames in flight, per-frame command pools
//! and semaphores between stages, which is the frame graph's job. Doing it
//! here would duplicate that work and then fight it.

use ash::vk;
use mua_rhi::{ClearValue, RhiError, Texture, Vertex};

use crate::device::VulkanDevice;
use crate::memory;
use crate::pipeline::PipelineKey;
use crate::render::{Push, VulkanTexture};

impl VulkanDevice {
    /// Records `f` into the command buffer, submits, and waits.
    ///
    /// # Errors
    ///
    /// Returns [`RhiError::DeviceLost`] if any step fails.
    pub(crate) fn submit_and_wait<F>(&mut self, f: F) -> Result<(), RhiError>
    where
        F: FnOnce(&ash::Device, vk::CommandBuffer),
    {
        // Read the handles first; they are Copy, so this ends the borrow
        // before `device` is taken.
        let cmd = self.command_buffer_handle();
        let fence = self.fence_handle();
        let queue = self.queue_handle();
        let device = self.raw_device();

        // SAFETY: all handles were created by this device and are live. The
        // fence is reset before use and waited on before returning, so the
        // command buffer is never re-recorded while in flight.
        unsafe {
            device
                .reset_fences(&[fence])
                .map_err(|e| RhiError::DeviceLost { reason: format!("vkResetFences: {e}") })?;
            device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).map_err(
                |e| RhiError::DeviceLost { reason: format!("vkResetCommandBuffer: {e}") },
            )?;

            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            device.begin_command_buffer(cmd, &begin).map_err(|e| RhiError::DeviceLost {
                reason: format!("vkBeginCommandBuffer: {e}"),
            })?;

            f(device, cmd);

            device
                .end_command_buffer(cmd)
                .map_err(|e| RhiError::DeviceLost { reason: format!("vkEndCommandBuffer: {e}") })?;

            let buffers = [cmd];
            let submit = [vk::SubmitInfo::default().command_buffers(&buffers)];
            device
                .queue_submit(queue, &submit, fence)
                .map_err(|e| RhiError::DeviceLost { reason: format!("vkQueueSubmit: {e}") })?;
            device
                .wait_for_fences(&[fence], true, u64::MAX)
                .map_err(|e| RhiError::DeviceLost { reason: format!("vkWaitForFences: {e}") })?;
        }
        Ok(())
    }

    /// Transitions an image to `new_layout`, recording into `cmd`.
    ///
    /// # Safety
    ///
    /// `cmd` must be in the recording state and `image` must belong to this
    /// device.
    pub(crate) unsafe fn transition(
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        image: vk::Image,
        aspect: vk::ImageAspectFlags,
        old: vk::ImageLayout,
        new: vk::ImageLayout,
    ) {
        // A conservative all-stages barrier. The frame graph will derive tight
        // stage and access masks from pass declarations; until it does,
        // correctness beats a barrier that is narrow and wrong.
        let barrier = vk::ImageMemoryBarrier::default()
            .old_layout(old)
            .new_layout(new)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(aspect)
                    .base_mip_level(0)
                    .level_count(1)
                    .base_array_layer(0)
                    .layer_count(1),
            )
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);

        device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[barrier],
        );
    }

    /// Clears a colour or depth image.
    pub(crate) fn clear_image(
        &mut self,
        target: &mut VulkanTexture,
        value: ClearValue,
    ) -> Result<(), RhiError> {
        let is_depth = target.format().is_depth();
        let aspect =
            if is_depth { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR };
        let image = target.image.image;
        let old = target.layout;

        self.submit_and_wait(|device, cmd| {
            // SAFETY: `cmd` is recording and `image` belongs to this device.
            unsafe {
                Self::transition(
                    device,
                    cmd,
                    image,
                    aspect,
                    old,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                );

                let range = vk::ImageSubresourceRange::default()
                    .aspect_mask(aspect)
                    .base_mip_level(0)
                    .level_count(1)
                    .base_array_layer(0)
                    .layer_count(1);

                match value {
                    ClearValue::Color { r, g, b, a } => {
                        let c = vk::ClearColorValue { float32: [r, g, b, a] };
                        device.cmd_clear_color_image(
                            cmd,
                            image,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &c,
                            &[range],
                        );
                    }
                    ClearValue::Depth(d) => {
                        let c = vk::ClearDepthStencilValue { depth: d, stencil: 0 };
                        device.cmd_clear_depth_stencil_image(
                            cmd,
                            image,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &c,
                            &[range],
                        );
                    }
                }

                let settled = if is_depth {
                    vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                } else {
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
                };
                Self::transition(
                    device,
                    cmd,
                    image,
                    aspect,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    settled,
                );
            }
        })?;

        target.layout = if is_depth {
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
        } else {
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
        };
        Ok(())
    }

    /// Records and submits one indexed draw.
    pub(crate) fn record_draw(
        &mut self,
        target: &mut VulkanTexture,
        depth: Option<&VulkanTexture>,
        call: &mua_rhi::DrawCall<'_>,
        push: &Push,
    ) -> Result<(), RhiError> {
        let color_format = match target.format() {
            mua_rhi::TextureFormat::Rgba8Unorm => vk::Format::R8G8B8A8_UNORM,
            mua_rhi::TextureFormat::Rgba8UnormSrgb => vk::Format::R8G8B8A8_SRGB,
            other => {
                return Err(RhiError::Unsupported {
                    operation: format!("rendering to {other:?}"),
                    backend: "vulkan",
                })
            }
        };
        let has_depth = depth.is_some();

        // Upload geometry. One buffer per draw is wasteful and is the next
        // thing to fix once there is a frame graph to own persistent staging.
        let vertex_bytes = bytes_of(call.vertices);
        let index_bytes = bytes_of(call.indices);
        // SAFETY: the device is live; both allocations are destroyed below.
        let (vbuf, ibuf) = unsafe {
            let v = memory::create_buffer(
                self.raw_device(),
                self.memory_properties(),
                vertex_bytes.len() as vk::DeviceSize,
                vk::BufferUsageFlags::VERTEX_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?;
            let i = match memory::create_buffer(
                self.raw_device(),
                self.memory_properties(),
                index_bytes.len() as vk::DeviceSize,
                vk::BufferUsageFlags::INDEX_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            ) {
                Ok(i) => i,
                Err(e) => {
                    memory::destroy_allocation(self.raw_device(), &v);
                    return Err(e);
                }
            };
            memory::write_mapped(self.raw_device(), &v, vertex_bytes)?;
            memory::write_mapped(self.raw_device(), &i, index_bytes)?;
            (v, i)
        };

        let result = self.render_pass_draw(
            target,
            depth,
            call,
            push,
            color_format,
            has_depth,
            vbuf.buffer,
            ibuf.buffer,
        );

        // SAFETY: the submission has completed (submit_and_wait blocks), so
        // nothing is still reading these.
        unsafe {
            memory::destroy_allocation(self.raw_device(), &vbuf);
            memory::destroy_allocation(self.raw_device(), &ibuf);
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn render_pass_draw(
        &mut self,
        target: &mut VulkanTexture,
        depth: Option<&VulkanTexture>,
        call: &mua_rhi::DrawCall<'_>,
        push: &Push,
        color_format: vk::Format,
        has_depth: bool,
        vertex_buffer: vk::Buffer,
        index_buffer: vk::Buffer,
    ) -> Result<(), RhiError> {
        let (width, height) = (target.width(), target.height());
        let color_view = target.image.view;
        let depth_view = depth.map(|d| d.image.view);

        // SAFETY: the device is live and consistent across calls.
        let (pass, pipeline, layout, framebuffer) = unsafe {
            let device_ptr: *const ash::Device = self.raw_device();
            let device = &*device_ptr;
            let pass = self.cache_mut().render_pass(device, color_format, has_depth)?;
            let key = PipelineKey { color_format, has_depth, cull: call.cull.into() };
            let (vert, frag) = self.shader_modules();
            let (pipeline, layout) = self.cache_mut().pipeline(device, pass, key, vert, frag)?;

            let mut views = vec![color_view];
            if let Some(v) = depth_view {
                views.push(v);
            }
            let fb_info = vk::FramebufferCreateInfo::default()
                .render_pass(pass)
                .attachments(&views)
                .width(width)
                .height(height)
                .layers(1);
            let framebuffer = device.create_framebuffer(&fb_info, None).map_err(|e| {
                RhiError::DeviceLost { reason: format!("vkCreateFramebuffer: {e}") }
            })?;
            (pass, pipeline, layout, framebuffer)
        };
        self.track_framebuffer(framebuffer);

        let index_count = u32::try_from(call.indices.len()).unwrap_or(u32::MAX);
        let vp = call.viewport.rect;
        let push_bytes = push_as_bytes(push);

        self.submit_and_wait(|device, cmd| {
            // SAFETY: `cmd` is recording; every handle belongs to this device.
            unsafe {
                let begin = vk::RenderPassBeginInfo::default()
                    .render_pass(pass)
                    .framebuffer(framebuffer)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width, height },
                    });
                device.cmd_begin_render_pass(cmd, &begin, vk::SubpassContents::INLINE);
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);

                let viewport = [vk::Viewport {
                    x: vp.x as f32,
                    y: vp.y as f32,
                    width: vp.width as f32,
                    height: vp.height as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }];
                device.cmd_set_viewport(cmd, 0, &viewport);
                let scissor = [vk::Rect2D {
                    offset: vk::Offset2D {
                        x: i32::try_from(vp.x).unwrap_or(0),
                        y: i32::try_from(vp.y).unwrap_or(0),
                    },
                    extent: vk::Extent2D { width: vp.width, height: vp.height },
                }];
                device.cmd_set_scissor(cmd, 0, &scissor);

                device.cmd_push_constants(
                    cmd,
                    layout,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    0,
                    push_bytes,
                );
                device.cmd_bind_vertex_buffers(cmd, 0, &[vertex_buffer], &[0]);
                device.cmd_bind_index_buffer(cmd, index_buffer, 0, vk::IndexType::UINT32);
                device.cmd_draw_indexed(cmd, index_count, 1, 0, 0, 0);
                device.cmd_end_render_pass(cmd);
            }
        })?;

        self.count_draw(call.indices.len() / 3);
        Ok(())
    }

    /// Copies a colour image to host memory.
    pub(crate) fn copy_image_to_host(
        &mut self,
        texture: &VulkanTexture,
    ) -> Result<Vec<u8>, RhiError> {
        let (w, h) = (texture.width(), texture.height());
        let bytes = w as usize * h as usize * 4;
        let image = texture.image.image;
        let from = texture.layout;

        // SAFETY: the device is live; the staging buffer is destroyed below.
        let staging = unsafe {
            memory::create_buffer(
                self.raw_device(),
                self.memory_properties(),
                bytes as vk::DeviceSize,
                vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?
        };

        let result = self.submit_and_wait(|device, cmd| {
            // SAFETY: `cmd` is recording; `image` belongs to this device.
            unsafe {
                Self::transition(
                    device,
                    cmd,
                    image,
                    vk::ImageAspectFlags::COLOR,
                    from,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                );
                let region = vk::BufferImageCopy::default()
                    .buffer_offset(0)
                    .buffer_row_length(0)
                    .buffer_image_height(0)
                    .image_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .mip_level(0)
                            .base_array_layer(0)
                            .layer_count(1),
                    )
                    .image_extent(vk::Extent3D { width: w, height: h, depth: 1 });
                device.cmd_copy_image_to_buffer(
                    cmd,
                    image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    staging.buffer,
                    &[region],
                );
                Self::transition(
                    device,
                    cmd,
                    image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                );
            }
        });

        // SAFETY: the submission completed, so nothing is still writing it.
        let out = result
            .and_then(|()| unsafe { memory::read_mapped(self.raw_device(), &staging, bytes) });
        // SAFETY: as above.
        unsafe { memory::destroy_allocation(self.raw_device(), &staging) };
        out
    }
}

/// Reinterprets a slice of plain data as bytes for upload.
fn bytes_of<T>(data: &[T]) -> &[u8] {
    // SAFETY: `T` is always `Vertex` or `u32` here, both `#[repr(C)]` plain
    // data with no pointers. The result borrows `data`, so it cannot outlive
    // it, and the length comes from `size_of_val`.
    unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), std::mem::size_of_val(data)) }
}

fn push_as_bytes(push: &Push) -> &[u8] {
    // SAFETY: `Push` is `#[repr(C)]` plain data of a size asserted at compile
    // time, and the slice borrows it.
    unsafe {
        std::slice::from_raw_parts(
            std::ptr::from_ref(push).cast::<u8>(),
            std::mem::size_of::<Push>(),
        )
    }
}

/// Keeps `Vertex` in scope for the layout assertion in `render.rs`.
const _: fn() = || {
    let _ = std::mem::size_of::<Vertex>();
};
