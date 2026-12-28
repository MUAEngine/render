// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Frame-graph driven rendering.
//!
//! This is the layer that was missing: [`mua_core::FrameGraph`] decides *what*
//! runs and in what order, the RHI knows *how* to execute, and nothing
//! connected them. [`Renderer`] is that connection.
//!
//! # What it adds over calling the RHI directly
//!
//! - **Declared passes, derived order.** A pass says what it reads and writes;
//!   the graph works out the sequence and culls anything the frame's outputs
//!   do not depend on. A debug overlay that nobody consumes costs nothing,
//!   with no `if` at the call site.
//! - **Transient textures are allocated by the graph**, and ones whose
//!   lifetimes do not overlap share an allocation.
//! - **Generic over the backend.** `Renderer<D: Device>` is monomorphized, so
//!   the frame graph costs nothing at the seam (ADR-0009).
//!
//! # Example
//!
//! ```
//! use mua_core::ResourceDesc;
//! use mua_render::Renderer;
//! use mua_rhi::{ClearValue, TextureFormat};
//! use mua_rhi_cpu::CpuDevice;
//!
//! let mut renderer = Renderer::new(CpuDevice::new());
//! let mut frame = renderer.begin_frame(256, 256);
//!
//! let color = frame.create_texture("color", 256, 256, TextureFormat::Rgba8Unorm);
//! frame.add_pass("clear").writes(color).clear(ClearValue::BLACK);
//!
//! let stats = renderer.execute(frame, &[color]).unwrap();
//! assert_eq!(stats.passes_executed, 1);
//! ```

mod frame;
mod material;
mod renderer;
mod skin;

pub use frame::{Frame, PassKind, RenderPassBuilder, TextureHandle};
pub use material::{Material, MaterialBatch, MaterialId, Materials, TextureId};
pub use renderer::{FrameStats, RenderError, Renderer};
pub use skin::{skin_into, SkinnedMesh};
