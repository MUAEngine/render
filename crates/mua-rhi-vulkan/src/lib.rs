// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! The Vulkan backend for MUA Engine.
//!
//! # Status: it renders, offscreen
//!
//! This crate implements [`mua_rhi::Device`]: instance and logical device
//! creation, physical-device selection, queue-family discovery, buffers,
//! images, render passes, a cached graphics pipeline, command recording,
//! submission and readback. Capabilities are derived from the device's real
//! limits rather than a hardcoded table, and [`VulkanDevice::probe`] answers
//! "is Vulkan usable here, and what does it support?" without creating a
//! device — which is what runtime backend selection needs to rank candidates
//! ([ADR-0010](https://github.com/MUAEngine/docs/blob/main/adr/0010-configurable-backend-matrix.md)).
//!
//! Output is validated against the CPU software rasterizer, the oracle that
//! same ADR appointed: **coverage 4504 against 4503 pixels, mean difference
//! 0.00/255.** One pixel across the whole frame. That matters more than usual
//! here, because this machine has no `VK_LAYER_KHRONOS_validation` — API
//! misuse is silent, with no error and no message, just wrong output. The
//! oracle is the only check there is.
//!
//! Shaders compile with `naga` at build time, so building this backend needs
//! no Vulkan SDK and no system package: anyone who can run `cargo build` can
//! build it.
//!
//! # What is not here
//!
//! - **No swapchain, so nothing presents to a window.** Offscreen only.
//! - **Submit-and-wait per operation.** Correct, but the CPU and GPU never
//!   overlap; real pipelining needs frames in flight, which is the frame
//!   graph's job.
//! - **One allocation per resource.** Drivers cap total allocations, often at
//!   4096. A suballocator is separate work and doing it badly is worse than
//!   not yet.
//! - **A conservative all-stages barrier** rather than tight stage masks,
//!   until the frame graph can derive them from pass declarations.
//! - **Framebuffers leak until the device drops.**
//!
//! Stated plainly rather than hidden, for the same reason the earlier version
//! of this header said the backend was unfinished: a claim that does not match
//! the code wastes somebody's day either way. That header outlived its truth by
//! several commits, which is the other half of the lesson.
//!
//! # Why Vulkan is not first
//!
//! Risk R3. The GL backend is roughly a tenth of the work and made every layer
//! above the RHI testable on a real GPU months before Vulkan could. Writing
//! three backends against an unproven abstraction would mean rewriting three
//! backends; the RHI has now been loaded by real work through GL, which is
//! what makes this one worth starting.

mod commands;
mod device;
mod memory;
mod pipeline;
mod render;

pub use device::{QueueFamilies, VulkanDevice, VulkanInfo};
pub use render::{VulkanBuffer, VulkanTexture};
