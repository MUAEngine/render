// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Resource descriptors and traits.

/// What a buffer will be used for.
///
/// A bitflag set, because a buffer is frequently more than one thing — vertex
/// data that is also read by a compute shader, for instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferUsage(u32);

impl BufferUsage {
    /// Vertex attribute source.
    pub const VERTEX: Self = Self(1 << 0);
    /// Index source.
    pub const INDEX: Self = Self(1 << 1);
    /// Uniform or constant data.
    pub const UNIFORM: Self = Self(1 << 2);
    /// Read/write storage for shaders.
    pub const STORAGE: Self = Self(1 << 3);
    /// Source of a copy.
    pub const COPY_SRC: Self = Self(1 << 4);
    /// Destination of a copy.
    pub const COPY_DST: Self = Self(1 << 5);

    /// `true` when every bit in `other` is set.
    #[inline]
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Raw bits.
    #[inline]
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }
}

impl std::ops::BitOr for BufferUsage {
    type Output = Self;
    #[inline]
    fn bitor(self, o: Self) -> Self {
        Self(self.0 | o.0)
    }
}

/// What a texture will be used for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureUsage(u32);

impl TextureUsage {
    /// Sampled by a shader.
    pub const SAMPLED: Self = Self(1 << 0);
    /// Used as a colour or depth render target.
    pub const RENDER_TARGET: Self = Self(1 << 1);
    /// Read/write storage for shaders.
    pub const STORAGE: Self = Self(1 << 2);
    /// Can be read back to host memory.
    pub const COPY_SRC: Self = Self(1 << 3);
    /// Can be written from host memory.
    pub const COPY_DST: Self = Self(1 << 4);

    /// `true` when every bit in `other` is set.
    #[inline]
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Raw bits.
    #[inline]
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }
}

impl std::ops::BitOr for TextureUsage {
    type Output = Self;
    #[inline]
    fn bitor(self, o: Self) -> Self {
        Self(self.0 | o.0)
    }
}

/// Texel format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum TextureFormat {
    /// 8 bits per channel, unsigned normalized, 4 channels.
    Rgba8Unorm,
    /// 8 bits per channel, sRGB-encoded colour with linear alpha.
    Rgba8UnormSrgb,
    /// 32-bit float depth.
    Depth32Float,
    /// 8-bit single channel.
    R8Unorm,
}

impl TextureFormat {
    /// Bytes per texel.
    #[inline]
    #[must_use]
    pub const fn bytes_per_texel(self) -> usize {
        match self {
            Self::Rgba8Unorm | Self::Rgba8UnormSrgb | Self::Depth32Float => 4,
            Self::R8Unorm => 1,
        }
    }

    /// `true` for a depth format.
    #[inline]
    #[must_use]
    pub const fn is_depth(self) -> bool {
        matches!(self, Self::Depth32Float)
    }
}

/// A buffer allocation request.
#[derive(Clone, Copy, Debug)]
pub struct BufferDesc<'a> {
    /// Name, for profiler traces and error messages.
    pub label: &'a str,
    /// Size in bytes.
    pub size: usize,
    /// Intended usage.
    pub usage: BufferUsage,
}

/// A texture allocation request.
#[derive(Clone, Copy, Debug)]
pub struct TextureDesc<'a> {
    /// Name, for profiler traces and error messages.
    pub label: &'a str,
    /// Width in texels.
    pub width: u32,
    /// Height in texels.
    pub height: u32,
    /// Texel format.
    pub format: TextureFormat,
    /// Intended usage.
    pub usage: TextureUsage,
}

/// How a texture is filtered when it is sampled.
///
/// Per texture rather than per draw: GL stores it on the texture object, and a
/// per-draw sampler would mean carrying state no backend wants to change that
/// often. Vulkan's separate sampler objects are a superset of this and will
/// keep working when that backend grows a sampler path.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TextureFilter {
    /// Smooth. The default, and what a photograph or a normal map wants.
    #[default]
    Linear,
    /// Blocky. **Pixel art is unreadable without this** — a 16×16 sprite
    /// filtered linearly is a blur, and no amount of art direction fixes it.
    Nearest,
}

/// A backend's buffer.
pub trait Buffer {
    /// Size in bytes.
    fn size(&self) -> usize;
    /// Declared usage.
    fn usage(&self) -> BufferUsage;
}

/// A backend's texture.
pub trait Texture {
    /// Width in texels.
    fn width(&self) -> u32;
    /// Height in texels.
    fn height(&self) -> u32;
    /// Texel format.
    fn format(&self) -> TextureFormat;
    /// Declared usage.
    fn usage(&self) -> TextureUsage;

    /// Tightly packed size in bytes.
    #[inline]
    fn byte_size(&self) -> usize {
        self.width() as usize * self.height() as usize * self.format().bytes_per_texel()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn usage_flags_combine_and_test() {
        let u = BufferUsage::VERTEX | BufferUsage::COPY_DST;
        assert!(u.contains(BufferUsage::VERTEX));
        assert!(u.contains(BufferUsage::COPY_DST));
        assert!(!u.contains(BufferUsage::INDEX));
        assert!(u.contains(BufferUsage::VERTEX | BufferUsage::COPY_DST));
    }

    #[test]
    fn texture_usage_flags_combine_and_test() {
        let u = TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC;
        assert!(u.contains(TextureUsage::RENDER_TARGET));
        assert!(!u.contains(TextureUsage::SAMPLED));
    }

    #[test]
    fn format_sizes_are_correct() {
        assert_eq!(TextureFormat::Rgba8Unorm.bytes_per_texel(), 4);
        assert_eq!(TextureFormat::R8Unorm.bytes_per_texel(), 1);
        assert_eq!(TextureFormat::Depth32Float.bytes_per_texel(), 4);
        assert!(TextureFormat::Depth32Float.is_depth());
        assert!(!TextureFormat::Rgba8Unorm.is_depth());
    }
}
