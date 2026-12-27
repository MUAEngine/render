// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! The Vulkan backend for MUA Engine.
//!
//! # Status: device layer only
//!
//! This crate currently implements **instance creation, physical device
//! selection, queue family discovery, logical device creation, and capability
//! reporting**. It does not yet implement [`mua_rhi::Device`] — there is no
//! swapchain, no render pass, no pipeline and no command recording.
//!
//! Stated plainly rather than hidden behind a half-working `Device` impl,
//! because a backend that compiles and renders nothing is worse than one that
//! says it is not finished: the first wastes a day before you find out.
//!
//! What this *is* good for today: [`VulkanDevice::probe`] answers "is Vulkan
//! usable on this machine, and what does it support?", which is what runtime
//! backend selection needs before it can rank candidates
//! ([ADR-0010](https://github.com/MUAEngine/docs/blob/main/adr/0010-configurable-backend-matrix.md)).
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
