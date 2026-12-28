// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Plain data shared by every backend.

use mua_math::{Vec2, Vec3};

/// Which backend a [`crate::Device`] is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BackendKind {
    /// Discards everything. Always available, for headless testing.
    Null,
    /// Software rasterizer. Always available, and the correctness oracle that
    /// GPU backends are compared against.
    Cpu,
    /// OpenGL 4.3 core. Compatibility and bring-up.
    Gl,
    /// Vulkan 1.2. The performance target.
    Vulkan,
    /// Direct3D 12.
    D3d12,
    /// Metal.
    Metal,
}

impl BackendKind {
    /// Short lowercase name, as used in feature flags and logs.
    #[inline]
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Null => "null",
            Self::Cpu => "cpu",
            Self::Gl => "gl",
            Self::Vulkan => "vulkan",
            Self::D3d12 => "d3d12",
            Self::Metal => "metal",
        }
    }
}

/// What a device can do.
///
/// Per ADR-0010, backends differ in kind rather than in degree, so a caller
/// queries this and adapts instead of assuming the most capable backend's model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
// Named bools are the right shape for a capability query: `caps.bindless` reads
// better at every call site than `caps.flags.contains(Caps::BINDLESS)`, and this
// struct is read far more often than it is constructed.
#[allow(clippy::struct_excessive_bools)]
pub struct Capabilities {
    /// Command buffers can be recorded from several threads at once.
    /// False on OpenGL, which has a single implicit context.
    pub multi_threaded_recording: bool,
    /// Shaders can index a large resource table rather than binding per draw.
    pub bindless: bool,
    /// Resource barriers are explicit and must be inserted by the frame graph.
    /// False on OpenGL, where the driver orders accesses implicitly.
    pub explicit_barriers: bool,
    /// Compute shaders are available.
    pub compute: bool,
    /// Draw arguments can be sourced from a GPU buffer.
    pub indirect_draw: bool,
    /// Textures can be read back to host memory.
    pub texture_readback: bool,
    /// A texture can be sampled by a draw call.
    ///
    /// False on a backend that has not grown a sampler path yet, which is not
    /// the same as a backend that cannot: a caller checks this and draws
    /// untextured rather than drawing nothing.
    pub texture_sampling: bool,
    /// Largest supported texture dimension.
    pub max_texture_size: u32,
}

impl Capabilities {
    /// The minimum any backend must provide: nothing optional.
    #[must_use]
    pub const fn minimal() -> Self {
        Self {
            multi_threaded_recording: false,
            bindless: false,
            explicit_barriers: false,
            compute: false,
            indirect_draw: false,
            texture_readback: false,
            texture_sampling: false,
            max_texture_size: 2048,
        }
    }
}

/// What to clear a render target to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ClearValue {
    /// Linear RGBA in `[0, 1]`.
    Color {
        /// Red.
        r: f32,
        /// Green.
        g: f32,
        /// Blue.
        b: f32,
        /// Alpha.
        a: f32,
    },
    /// Depth in `[0, 1]`.
    Depth(f32),
}

impl ClearValue {
    /// Opaque black.
    pub const BLACK: Self = Self::Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 };
    /// Fully transparent.
    pub const TRANSPARENT: Self = Self::Color { r: 0.0, g: 0.0, b: 0.0, a: 0.0 };
    /// The far plane, for a reversed-Z-free `[0, 1]` depth range.
    pub const FAR: Self = Self::Depth(1.0);
}

/// A rectangle in texels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    /// Left edge.
    pub x: u32,
    /// Top edge.
    pub y: u32,
    /// Width.
    pub width: u32,
    /// Height.
    pub height: u32,
}

/// The region of a target that is drawn to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Viewport {
    /// Covered region.
    pub rect: Rect,
    /// Near depth.
    pub min_depth: f32,
    /// Far depth.
    pub max_depth: f32,
}

impl Viewport {
    /// A viewport covering a whole target, with depth `[0, 1]`.
    #[must_use]
    pub const fn full(width: u32, height: u32) -> Self {
        Self { rect: Rect { x: 0, y: 0, width, height }, min_depth: 0.0, max_depth: 1.0 }
    }
}

/// Which triangle facing is discarded.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CullMode {
    /// Draw both facings.
    None,
    /// Discard back faces. The default — front faces wind counter-clockwise.
    #[default]
    Back,
    /// Discard front faces.
    Front,
}

/// A vertex, in the layout every backend agrees on.
///
/// 36 bytes. Deliberately *not* padded to 48: this is read once per vertex in a
/// linear stream, so density matters more than alignment. Interleaved rather
/// than structure-of-arrays because a vertex shader reads all of a vertex's
/// attributes together, which is the opposite of how components are accessed.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vertex {
    /// Object-space position.
    pub position: Vec3,
    /// Object-space normal, unit length.
    pub normal: Vec3,
    /// Texture coordinate.
    pub uv: Vec2,
    /// Vertex colour, linear RGBA packed as 4 bytes.
    pub color: [u8; 4],
}

const _: () = assert!(std::mem::size_of::<Vertex>() == 36);

/// One indexed draw.
#[derive(Clone, Copy, Debug)]
pub struct DrawCall<'a> {
    /// Vertices.
    pub vertices: &'a [Vertex],
    /// Triangle indices, three per triangle.
    pub indices: &'a [u32],
    /// Region of the target to draw into.
    pub viewport: Viewport,
    /// Which facing to discard.
    pub cull: CullMode,
}

/// Per-material constants a draw carries.
///
/// Small and `Copy` on purpose: this travels with every draw, and a material
/// that needed an allocation to be passed would be a material nobody passes.
///
/// Normal, roughness and emissive maps belong here when they exist
/// ([ADR-0013](https://github.com/MUAEngine/docs/blob/main/adr/0013-material-system.md)).
/// Nothing implements them, so nothing declares them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MaterialParams {
    /// Multiplies the vertex colour and the bound texture, in that order.
    ///
    /// White leaves both alone, which is what makes it safe as a default: a
    /// draw that knows nothing about materials renders exactly as it did
    /// before materials existed.
    pub base_color: [f32; 4],
}

impl Default for MaterialParams {
    fn default() -> Self {
        Self { base_color: [1.0; 4] }
    }
}

impl MaterialParams {
    /// A material of this colour.
    #[must_use]
    pub const fn new(base_color: [f32; 4]) -> Self {
        Self { base_color }
    }

    /// `true` when this changes nothing, so a backend can skip the uniform.
    ///
    /// An exact comparison, deliberately: the question is whether a caller
    /// passed the default, not whether a computed colour is nearly white. A
    /// tolerance here would silently drop a tint of 0.999, which is a thing a
    /// fade-in produces on its last frame.
    #[must_use]
    #[allow(clippy::float_cmp)]
    pub fn is_identity(&self) -> bool {
        self.base_color.iter().all(|c| *c == 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_names_are_stable() {
        assert_eq!(BackendKind::Null.name(), "null");
        assert_eq!(BackendKind::Vulkan.name(), "vulkan");
        assert_eq!(BackendKind::Cpu.name(), "cpu");
    }

    #[test]
    fn minimal_capabilities_promise_nothing_optional() {
        let c = Capabilities::minimal();
        assert!(!c.bindless);
        assert!(!c.multi_threaded_recording);
        assert!(!c.compute);
        assert!(!c.explicit_barriers);
    }

    #[test]
    fn viewport_full_covers_the_target() {
        let v = Viewport::full(640, 480);
        assert_eq!(v.rect, Rect { x: 0, y: 0, width: 640, height: 480 });
        assert!((v.min_depth - 0.0).abs() < f32::EPSILON);
        assert!((v.max_depth - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn default_cull_mode_is_back() {
        assert_eq!(CullMode::default(), CullMode::Back);
    }

    #[test]
    fn vertex_layout_is_pinned() {
        // A backend uploads this layout directly, so its size is part of the
        // contract between the engine and every backend.
        assert_eq!(std::mem::size_of::<Vertex>(), 36);
    }
}
