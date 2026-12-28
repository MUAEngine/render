// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Sprites, bitmap text and frame animation.
//!
//! The 2D half of the renderer, and the layer every HUD sits on — a crosshair,
//! an ammo count, a frame-time readout and a pixel-art platformer are all the
//! same problem: *a lot of textured quads, in one draw call, in pixel
//! coordinates*.
//!
//! # What it produces
//!
//! Vertices and indices, not GPU calls. [`SpriteBatch`] fills
//! [`mua_rhi::Vertex`] arrays and the caller submits them with
//! [`mua_rhi::Device::draw_indexed_textured`]. That is invariant I2 — produce a
//! command stream, let someone else execute it — and it means this crate links
//! no graphics API and can be tested without one.
//!
//! # Pixel coordinates, Y down
//!
//! [`Camera2d`] builds the matrix that makes `(0, 0)` the **top-left** and one
//! unit one pixel, which is what every sprite, font and UI layout already
//! assumes. The Y flip lives in that one matrix rather than in every call site.
//!
//! ```
//! use mua_sprite::{Camera2d, Font, SpriteBatch};
//!
//! let mut batch = SpriteBatch::new();
//! batch.text(&Font::built_in(), "SCORE 1200", 8.0, 8.0, 2.0, [255, 255, 255, 255]);
//! batch.rect(0.0, 0.0, 64.0, 64.0, [255, 0, 0, 255]);
//!
//! let camera = Camera2d::for_screen(640, 480);
//! assert!(!batch.vertices().is_empty());
//! # let _ = camera.matrix();
//! ```

mod animation;
mod atlas;
mod batch;
mod billboard;
pub mod font5x7;
mod text;

pub use animation::{Animator, Clip, Playback};
pub use atlas::{Atlas, Region};
pub use batch::{Camera2d, SpriteBatch};
pub use billboard::{BillboardBatch, CameraBasis, Facing};
pub use text::Font;
