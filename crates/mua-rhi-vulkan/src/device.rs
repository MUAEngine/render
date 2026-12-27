// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Instance and device setup.

use std::ffi::{c_char, CStr};

use ash::vk;
use mua_rhi::{BackendKind, Capabilities, RhiError};

/// The queue families a device offers.
///
/// Separated because they are frequently the same family, and code that
/// assumes they differ deadlocks on hardware where they do not.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QueueFamilies {
    /// Graphics-capable family index.
    pub graphics: Option<u32>,
    /// Dedicated compute family, when one exists separate from graphics.
    pub compute: Option<u32>,
    /// Dedicated transfer family, when one exists.
    pub transfer: Option<u32>,
}

impl QueueFamilies {
    /// `true` when the device can render.
    #[must_use]
    pub const fn is_renderable(self) -> bool {
        self.graphics.is_some()
    }

    /// `true` when compute runs on a family separate from graphics, which
    /// allows genuine overlap rather than serialized submission.
    #[must_use]
    pub fn has_async_compute(self) -> bool {
        match (self.graphics, self.compute) {
            (Some(g), Some(c)) => g != c,
            _ => false,
        }
    }
}

/// What a Vulkan device reports about itself.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VulkanInfo {
    /// Device name from the driver.
    pub device_name: String,
    /// Vulkan API version as `(major, minor, patch)`.
    pub api_version: (u32, u32, u32),
    /// Driver version, as the vendor encodes it.
    pub driver_version: u32,
    /// PCI vendor id.
    pub vendor_id: u32,
    /// Discrete, integrated, virtual, or CPU.
    pub device_type: &'static str,
    /// Queue families found.
    pub queues: QueueFamilies,
    /// Device-local memory in bytes.
    pub device_local_bytes: u64,
}

/// A Vulkan device.
///
/// Owns an instance and a logical device. Drops them in the right order:
/// device first, then instance.
pub struct VulkanDevice {
    device: ash::Device,
    instance: ash::Instance,
    _entry: ash::Entry,
    info: VulkanInfo,
    limits: vk::PhysicalDeviceLimits,
    features: vk::PhysicalDeviceFeatures,
    descriptor_indexing: bool,

    // --- rendering ---
    mem_props: vk::PhysicalDeviceMemoryProperties,
    queue: vk::Queue,
    command_pool: vk::CommandPool,
    /// One reusable command buffer. Submissions are serialized by a fence, so
    /// one is enough until there is a frame graph to schedule several.
    command_buffer: vk::CommandBuffer,
    fence: vk::Fence,
    vert_module: vk::ShaderModule,
    frag_module: vk::ShaderModule,
    cache: crate::pipeline::PipelineCache,
    framebuffers: Vec<vk::Framebuffer>,
    /// Direction light travels, unit length.
    light: [f32; 3],
    ambient: f32,
    draw_calls: u64,
    triangles_submitted: u64,
}

/// Compiled at build time by `naga`. See `build.rs`.
const VERT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/mesh.vert.spv"));
const FRAG_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/mesh.frag.spv"));

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = v[0].mul_add(v[0], v[1].mul_add(v[1], v[2] * v[2])).sqrt();
    if len <= 1.0e-6 {
        [0.0, -1.0, 0.0]
    } else {
        [v[0] / len, v[1] / len, v[2] / len]
    }
}

impl std::fmt::Debug for VulkanDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VulkanDevice").field("info", &self.info).finish_non_exhaustive()
    }
}

fn device_type_name(t: vk::PhysicalDeviceType) -> &'static str {
    match t {
        vk::PhysicalDeviceType::DISCRETE_GPU => "discrete",
        vk::PhysicalDeviceType::INTEGRATED_GPU => "integrated",
        vk::PhysicalDeviceType::VIRTUAL_GPU => "virtual",
        vk::PhysicalDeviceType::CPU => "cpu",
        _ => "other",
    }
}

/// Reads a NUL-terminated name from a fixed device-info array.
fn name_from(raw: &[c_char]) -> String {
    // SAFETY: the driver NUL-terminates within the array.
    unsafe { CStr::from_ptr(raw.as_ptr()) }.to_string_lossy().into_owned()
}

impl VulkanDevice {
    /// Reports whether Vulkan is usable here, without creating a device.
    ///
    /// Cheap enough to call during backend selection. Returns one line per
    /// physical device found.
    #[must_use]
    pub fn probe() -> Vec<String> {
        // SAFETY: loads the system Vulkan loader. Failure is reported, not
        // assumed away.
        let Ok(entry) = (unsafe { ash::Entry::load() }) else {
            return vec!["vulkan: no loader (libvulkan not installed)".to_owned()];
        };
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_2);
        let create = vk::InstanceCreateInfo::default().application_info(&app);
        // SAFETY: `create` is fully initialized and outlives the call.
        let Ok(instance) = (unsafe { entry.create_instance(&create, None) }) else {
            return vec!["vulkan: instance creation failed (driver too old for 1.2?)".to_owned()];
        };

        // SAFETY: the instance is live.
        let devices = unsafe { instance.enumerate_physical_devices() }.unwrap_or_default();
        let mut out = Vec::new();
        for pd in devices {
            // SAFETY: `pd` came from this instance.
            let props = unsafe { instance.get_physical_device_properties(pd) };
            out.push(format!(
                "vulkan: {} ({}, API {}.{}.{})",
                name_from(&props.device_name),
                device_type_name(props.device_type),
                vk::api_version_major(props.api_version),
                vk::api_version_minor(props.api_version),
                vk::api_version_patch(props.api_version),
            ));
        }
        if out.is_empty() {
            out.push("vulkan: loader present but no physical devices".to_owned());
        }
        // SAFETY: nothing was allocated from the instance beyond what is
        // dropped here.
        unsafe { instance.destroy_instance(None) };
        out
    }

    /// Creates a device on the best available GPU.
    ///
    /// Prefers a discrete GPU, then integrated, then anything renderable.
    ///
    /// # Errors
    ///
    /// Returns [`RhiError::NoBackendAvailable`] when there is no loader, no
    /// instance or no suitable device, naming which step failed.
    ///
    /// # Panics
    ///
    /// Panics if internal bookkeeping is inconsistent, which would be a bug in
    /// this module rather than a property of the machine.
    pub fn new() -> Result<Self, RhiError> {
        let mut tried: Vec<String> = Vec::new();

        // SAFETY: loads the system Vulkan loader.
        let entry = unsafe { ash::Entry::load() }.map_err(|e| {
            tried.push(format!("vulkan: no loader ({e})"));
            RhiError::NoBackendAvailable { tried: tried.clone() }
        })?;

        let app = vk::ApplicationInfo::default()
            .application_name(c"MUA Engine")
            .engine_name(c"MUA Engine")
            .api_version(vk::API_VERSION_1_2);
        let create = vk::InstanceCreateInfo::default().application_info(&app);
        // SAFETY: `create` is fully initialized and outlives the call.
        let instance = unsafe { entry.create_instance(&create, None) }.map_err(|e| {
            tried.push(format!("vulkan: instance creation failed ({e})"));
            RhiError::NoBackendAvailable { tried: tried.clone() }
        })?;

        // SAFETY: the instance is live.
        let physical = unsafe { instance.enumerate_physical_devices() }.map_err(|e| {
            tried.push(format!("vulkan: could not enumerate devices ({e})"));
            RhiError::NoBackendAvailable { tried: tried.clone() }
        })?;

        let Some((pd, props, queues)) = Self::pick_device(&instance, &physical) else {
            // SAFETY: nothing was allocated from the instance.
            unsafe { instance.destroy_instance(None) };
            tried.push("vulkan: no physical device with a graphics queue".to_owned());
            return Err(RhiError::NoBackendAvailable { tried });
        };

        // SAFETY: `pd` came from this instance.
        let mem_props = unsafe { instance.get_physical_device_memory_properties(pd) };
        let device_local_bytes = mem_props.memory_heaps[..mem_props.memory_heap_count as usize]
            .iter()
            .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|h| h.size)
            .max()
            .unwrap_or(0);

        // SAFETY: `pd` came from this instance.
        let features = unsafe { instance.get_physical_device_features(pd) };
        // SAFETY: as above. The extension list is owned by the call.
        let extensions =
            unsafe { instance.enumerate_device_extension_properties(pd) }.unwrap_or_default();
        let descriptor_indexing =
            extensions.iter().any(|e| name_from(&e.extension_name) == "VK_EXT_descriptor_indexing");

        let graphics = queues.graphics.expect("renderable was checked above");
        let priorities = [1.0_f32];
        let queue_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(graphics)
            .queue_priorities(&priorities)];
        let device_create = vk::DeviceCreateInfo::default().queue_create_infos(&queue_info);

        // SAFETY: `device_create` is fully initialized and outlives the call;
        // `pd` came from this instance.
        let device = unsafe { instance.create_device(pd, &device_create, None) }.map_err(|e| {
            // SAFETY: nothing else was allocated from the instance.
            unsafe { instance.destroy_instance(None) };
            tried.push(format!("vulkan: logical device creation failed ({e})"));
            RhiError::NoBackendAvailable { tried: tried.clone() }
        })?;

        let info = VulkanInfo {
            device_name: name_from(&props.device_name),
            api_version: (
                vk::api_version_major(props.api_version),
                vk::api_version_minor(props.api_version),
                vk::api_version_patch(props.api_version),
            ),
            driver_version: props.driver_version,
            vendor_id: props.vendor_id,
            device_type: device_type_name(props.device_type),
            queues,
            device_local_bytes,
        };

        // SAFETY: the device was just created from `pd` on this instance.
        let queue = unsafe { device.get_device_queue(graphics, 0) };
        let mem_props = unsafe { instance.get_physical_device_memory_properties(pd) };

        let setup = unsafe { Self::create_render_objects(&device, graphics) };
        let (command_pool, command_buffer, fence, vert_module, frag_module) = match setup {
            Ok(v) => v,
            Err(e) => {
                // SAFETY: nothing else was allocated from these handles.
                unsafe {
                    device.destroy_device(None);
                    instance.destroy_instance(None);
                }
                return Err(e);
            }
        };

        Ok(Self {
            device,
            instance,
            _entry: entry,
            info,
            limits: props.limits,
            features,
            descriptor_indexing,
            mem_props,
            queue,
            command_pool,
            command_buffer,
            fence,
            vert_module,
            frag_module,
            cache: crate::pipeline::PipelineCache::default(),
            framebuffers: Vec::new(),
            light: normalize3([-0.4, -1.0, -0.6]),
            ambient: 0.25,
            draw_calls: 0,
            triangles_submitted: 0,
        })
    }

    /// Creates the command pool, command buffer, fence and shader modules.
    ///
    /// # Safety
    ///
    /// `device` must be live and `graphics` a valid queue family on it.
    unsafe fn create_render_objects(
        device: &ash::Device,
        graphics: u32,
    ) -> Result<
        (vk::CommandPool, vk::CommandBuffer, vk::Fence, vk::ShaderModule, vk::ShaderModule),
        RhiError,
    > {
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(graphics)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let pool = device
            .create_command_pool(&pool_info, None)
            .map_err(|e| RhiError::DeviceLost { reason: format!("vkCreateCommandPool: {e}") })?;

        let alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let buffers = device.allocate_command_buffers(&alloc).map_err(|e| {
            device.destroy_command_pool(pool, None);
            RhiError::DeviceLost { reason: format!("vkAllocateCommandBuffers: {e}") }
        })?;

        let fence_info = vk::FenceCreateInfo::default();
        let fence = device.create_fence(&fence_info, None).map_err(|e| {
            device.destroy_command_pool(pool, None);
            RhiError::DeviceLost { reason: format!("vkCreateFence: {e}") }
        })?;

        let make_module = |bytes: &[u8]| -> Result<vk::ShaderModule, RhiError> {
            // SPIR-V is a stream of 32-bit words; a byte length not divisible
            // by four means the blob is truncated.
            if bytes.len() % 4 != 0 {
                return Err(RhiError::DeviceLost {
                    reason: format!("SPIR-V blob is {} bytes, not a multiple of 4", bytes.len()),
                });
            }
            let words: Vec<u32> = bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let info = vk::ShaderModuleCreateInfo::default().code(&words);
            device
                .create_shader_module(&info, None)
                .map_err(|e| RhiError::DeviceLost { reason: format!("vkCreateShaderModule: {e}") })
        };

        let vert = match make_module(VERT_SPV) {
            Ok(m) => m,
            Err(e) => {
                device.destroy_fence(fence, None);
                device.destroy_command_pool(pool, None);
                return Err(e);
            }
        };
        let frag = match make_module(FRAG_SPV) {
            Ok(m) => m,
            Err(e) => {
                device.destroy_shader_module(vert, None);
                device.destroy_fence(fence, None);
                device.destroy_command_pool(pool, None);
                return Err(e);
            }
        };

        Ok((pool, buffers[0], fence, vert, frag))
    }

    /// The raw logical device. Internal.
    pub(crate) const fn raw_device(&self) -> &ash::Device {
        &self.device
    }

    /// Memory properties. Internal.
    pub(crate) const fn memory_properties(&self) -> &vk::PhysicalDeviceMemoryProperties {
        &self.mem_props
    }

    /// Direction light travels. Internal.
    pub(crate) const fn light(&self) -> [f32; 3] {
        self.light
    }

    /// Ambient term. Internal.
    pub(crate) const fn ambient(&self) -> f32 {
        self.ambient
    }

    /// Sets the directional light. Normalized internally.
    #[must_use]
    pub fn with_light(mut self, direction: [f32; 3]) -> Self {
        self.light = normalize3(direction);
        self
    }

    /// Sets the ambient term, clamped to `[0, 1]`.
    #[must_use]
    pub fn with_ambient(mut self, ambient: f32) -> Self {
        self.ambient = ambient.clamp(0.0, 1.0);
        self
    }

    /// Draw calls issued.
    #[inline]
    #[must_use]
    pub const fn draw_calls(&self) -> u64 {
        self.draw_calls
    }

    /// Triangles submitted.
    #[inline]
    #[must_use]
    pub const fn triangles_submitted(&self) -> u64 {
        self.triangles_submitted
    }

    /// Pipelines built so far. A count that grows every frame means the
    /// pipeline cache key is wrong.
    #[must_use]
    pub fn pipeline_count(&self) -> usize {
        self.cache.pipeline_count()
    }

    // --- internals used by the command module ---------------------------

    pub(crate) const fn command_buffer_handle(&self) -> vk::CommandBuffer {
        self.command_buffer
    }
    pub(crate) const fn fence_handle(&self) -> vk::Fence {
        self.fence
    }
    pub(crate) const fn queue_handle(&self) -> vk::Queue {
        self.queue
    }
    pub(crate) const fn shader_modules(&self) -> (vk::ShaderModule, vk::ShaderModule) {
        (self.vert_module, self.frag_module)
    }
    pub(crate) fn cache_mut(&mut self) -> &mut crate::pipeline::PipelineCache {
        &mut self.cache
    }
    /// Framebuffers are kept until the device is dropped. One per draw leaks
    /// until then, which is acceptable only because this path is offscreen and
    /// short-lived; the frame graph will own their lifetime.
    pub(crate) fn track_framebuffer(&mut self, fb: vk::Framebuffer) {
        self.framebuffers.push(fb);
    }
    pub(crate) fn count_draw(&mut self, triangles: usize) {
        self.draw_calls += 1;
        self.triangles_submitted += triangles as u64;
    }

    /// Picks the best physical device: discrete, then integrated, then any
    /// renderable one. That ranking is what a game wants by default.
    fn pick_device(
        instance: &ash::Instance,
        candidates: &[vk::PhysicalDevice],
    ) -> Option<(vk::PhysicalDevice, vk::PhysicalDeviceProperties, QueueFamilies)> {
        let mut best: Option<(
            vk::PhysicalDevice,
            vk::PhysicalDeviceProperties,
            QueueFamilies,
            u32,
        )> = None;
        for &pd in candidates {
            // SAFETY: `pd` came from this instance.
            let props = unsafe { instance.get_physical_device_properties(pd) };
            // SAFETY: as above.
            let families = unsafe { instance.get_physical_device_queue_family_properties(pd) };
            let queues = Self::find_queues(&families);
            if !queues.is_renderable() {
                continue;
            }
            let score = match props.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => 3,
                vk::PhysicalDeviceType::INTEGRATED_GPU => 2,
                vk::PhysicalDeviceType::VIRTUAL_GPU => 1,
                _ => 0,
            };
            if best.as_ref().is_none_or(|(_, _, _, s)| score > *s) {
                best = Some((pd, props, queues, score));
            }
        }
        best.map(|(pd, props, queues, _)| (pd, props, queues))
    }

    /// Picks the best queue family for each role.
    ///
    /// Prefers a *dedicated* compute or transfer family — one without graphics
    /// — because those are the ones that can genuinely overlap with rendering
    /// rather than serializing behind it.
    fn find_queues(families: &[vk::QueueFamilyProperties]) -> QueueFamilies {
        let mut out = QueueFamilies::default();
        for (i, f) in families.iter().enumerate() {
            let i = u32::try_from(i).unwrap_or(0);
            let g = f.queue_flags.contains(vk::QueueFlags::GRAPHICS);
            let c = f.queue_flags.contains(vk::QueueFlags::COMPUTE);
            let t = f.queue_flags.contains(vk::QueueFlags::TRANSFER);

            if g && out.graphics.is_none() {
                out.graphics = Some(i);
            }
            if c && (out.compute.is_none() || !g) {
                // A compute family without graphics is strictly better.
                if out.compute.is_none() || !g {
                    out.compute = Some(i);
                }
            }
            if t && !g && !c {
                out.transfer = Some(i);
            }
        }
        // Fall back to graphics for roles with no dedicated family.
        if out.compute.is_none() {
            out.compute = out.graphics;
        }
        if out.transfer.is_none() {
            out.transfer = out.compute;
        }
        out
    }

    /// What the device reports about itself.
    #[must_use]
    pub const fn info(&self) -> &VulkanInfo {
        &self.info
    }

    /// Which backend this is.
    #[must_use]
    pub const fn kind(&self) -> BackendKind {
        BackendKind::Vulkan
    }

    /// Capabilities, derived from the device's real limits and features.
    ///
    /// Not a hardcoded table: a caller that asks gets what this GPU actually
    /// supports, which is the point of a capability query.
    ///
    /// The [`mua_rhi::Device`] implementation layers on top of this, correcting
    /// the fields whose answer depends on what is actually implemented.
    #[must_use]
    pub fn raw_capabilities(&self) -> Capabilities {
        Capabilities {
            multi_threaded_recording: true,
            bindless: self.descriptor_indexing,
            explicit_barriers: true,
            compute: self.info.queues.compute.is_some(),
            indirect_draw: self.features.multi_draw_indirect == vk::TRUE,
            // Readback needs a transfer path, which every device has, but the
            // RHI's readback is not implemented here yet.
            texture_readback: false,
            // No sampler path yet in this backend. Advertised rather than
            // silently drawing untextured, so a caller can draw flat and say
            // why instead of showing a black model.
            texture_sampling: false,
            max_texture_size: self.limits.max_image_dimension2_d,
        }
    }

    /// A one-line description, for logs and backend-selection messages.
    #[must_use]
    pub fn describe(&self) -> String {
        let (major, minor, patch) = self.info.api_version;
        format!(
            "vulkan {}.{}.{} — {} ({}, {} MB device-local)",
            major,
            minor,
            patch,
            self.info.device_name,
            self.info.device_type,
            self.info.device_local_bytes / (1024 * 1024),
        )
    }

    /// Blocks until the device is idle.
    ///
    /// # Errors
    ///
    /// Returns [`RhiError::DeviceLost`] if the wait fails.
    pub fn wait_idle(&self) -> Result<(), RhiError> {
        // SAFETY: the device is live for this struct's lifetime.
        unsafe { self.device.device_wait_idle() }
            .map_err(|e| RhiError::DeviceLost { reason: format!("vkDeviceWaitIdle: {e}") })
    }
}

impl Drop for VulkanDevice {
    fn drop(&mut self) {
        // SAFETY: both handles were created by this struct and are destroyed
        // once, device before instance, after waiting for idle.
        unsafe {
            let _ = self.device.device_wait_idle();
            for fb in &self.framebuffers {
                self.device.destroy_framebuffer(*fb, None);
            }
            self.cache.destroy(&self.device);
            self.device.destroy_shader_module(self.vert_module, None);
            self.device.destroy_shader_module(self.frag_module, None);
            self.device.destroy_fence(self.fence, None);
            self.device.destroy_command_pool(self.command_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probing_never_panics_and_always_explains() {
        let lines = VulkanDevice::probe();
        assert!(!lines.is_empty(), "probe must always say something");
        for l in &lines {
            assert!(l.starts_with("vulkan:"), "unprefixed line: {l}");
        }
        eprintln!("{}", lines.join("\n"));
    }

    #[test]
    fn a_device_reports_its_real_properties() {
        let Ok(d) = VulkanDevice::new() else {
            eprintln!("skipping: no Vulkan device here");
            return;
        };
        let info = d.info();
        assert!(!info.device_name.is_empty());
        assert!(info.api_version.0 >= 1, "API major version {}", info.api_version.0);
        assert!(info.queues.is_renderable(), "a selected device must be renderable");
        assert!(d.describe().contains("vulkan"));
        eprintln!("{}", d.describe());
    }

    #[test]
    fn capabilities_come_from_the_device_not_a_table() {
        let Ok(d) = VulkanDevice::new() else { return };
        let caps = d.raw_capabilities();
        assert!(caps.multi_threaded_recording, "Vulkan records from many threads");
        assert!(caps.explicit_barriers, "Vulkan barriers are the caller's job");
        assert!(caps.max_texture_size >= 4096, "max texture {}", caps.max_texture_size);
        // Honest about what is not implemented yet.
        assert!(!caps.texture_readback, "readback is not implemented in this backend yet");
    }

    #[test]
    fn queue_selection_prefers_dedicated_families() {
        // A synthetic device: family 0 does everything, family 1 is
        // compute-only, family 2 is transfer-only. The dedicated ones should
        // win, because those are the ones that can actually overlap.
        let families = [
            vk::QueueFamilyProperties::default().queue_flags(
                vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER,
            ),
            vk::QueueFamilyProperties::default().queue_flags(vk::QueueFlags::COMPUTE),
            vk::QueueFamilyProperties::default().queue_flags(vk::QueueFlags::TRANSFER),
        ];
        let q = VulkanDevice::find_queues(&families);
        assert_eq!(q.graphics, Some(0));
        assert_eq!(q.compute, Some(1), "a compute-only family should win");
        assert_eq!(q.transfer, Some(2), "a transfer-only family should win");
        assert!(q.has_async_compute());
    }

    #[test]
    fn a_single_family_device_still_works() {
        // Integrated GPUs frequently expose one family that does everything.
        // Code that assumes separate families deadlocks there.
        let families = [vk::QueueFamilyProperties::default().queue_flags(
            vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER,
        )];
        let q = VulkanDevice::find_queues(&families);
        assert_eq!(q.graphics, Some(0));
        assert_eq!(q.compute, Some(0), "it must fall back to graphics");
        assert_eq!(q.transfer, Some(0));
        assert!(!q.has_async_compute(), "one family cannot overlap with itself");
    }

    #[test]
    fn a_device_with_no_graphics_queue_is_not_renderable() {
        let families = [vk::QueueFamilyProperties::default().queue_flags(vk::QueueFlags::COMPUTE)];
        let q = VulkanDevice::find_queues(&families);
        assert!(!q.is_renderable());
    }

    #[test]
    fn creating_and_destroying_repeatedly_is_clean() {
        // Leaking an instance or destroying in the wrong order shows up here
        // as a validation error or a hang.
        for _ in 0..3 {
            let Ok(d) = VulkanDevice::new() else { return };
            d.wait_idle().expect("wait_idle");
            drop(d);
        }
    }
}
