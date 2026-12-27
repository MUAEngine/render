// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! The OpenGL 4.3 backend for MUA Engine.
//!
//! Per [ADR-0010], GL is the **compatibility and bring-up** backend. It runs on
//! hardware, drivers, virtual machines and remote sessions where Vulkan does
//! not, and it is roughly a tenth of the work of a Vulkan backend — so every
//! layer above the RHI becomes testable on a real GPU long before Vulkan is
//! correct.
//!
//! It is explicitly **ceiling-limited**. [`GlDevice::capabilities`] reports no
//! multi-threaded command recording and no bindless, because GL has a single
//! implicit context and no descriptor model. Code that needs those must check
//! and adapt; that is the point of a capability query rather than a version
//! check.
//!
//! # Headless by default
//!
//! The device creates a surfaceless EGL context and renders into framebuffer
//! objects, so it works with a GPU but no display. That is what lets `make ci`
//! exercise a real GPU path.
//!
//! # Correctness
//!
//! The built-in shader's lighting model is byte-for-byte the same calculation
//! as [`mua_rhi_cpu`](https://github.com/MUAEngine/render/tree/main/crates/mua-rhi-cpu)'s,
//! and the integration tests render the same scene on both and compare the
//! images. A GPU backend without an oracle is a backend whose bugs you discover
//! from screenshots.
//!
//! # `unsafe`
//!
//! Calling a C API cannot be safe, so this crate allows `unsafe` where the rest
//! of the engine forbids it. Every block carries a `// SAFETY:` comment, and
//! the invariants are:
//!
//! - The EGL context is made current in [`GlDevice::new`] and stays current for
//!   the device's lifetime on the thread that created it.
//! - Every GL object handle stored in a [`GlBuffer`] or [`GlTexture`] was
//!   returned by a successful create call and is not used after deletion.
//! - Buffer uploads are bounds-checked against the allocation before the call.
//!
//! [ADR-0010]: https://github.com/MUAEngine/docs/blob/main/adr/0010-configurable-backend-matrix.md

mod context;
mod device;
mod shader;

pub use context::EglContext;
pub use device::{GlBuffer, GlDevice, GlTexture};
