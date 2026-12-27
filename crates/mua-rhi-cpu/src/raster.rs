// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Triangle rasterization.
//!
//! Half-space edge functions with barycentric interpolation — the same approach
//! a GPU's fixed-function rasterizer uses, written out so it can be read.
//!
//! Pipeline, in order:
//!
//! 1. Transform each vertex by the MVP matrix into clip space.
//! 2. Reject triangles with any vertex behind the near plane. (Proper clipping
//!    would split them; see the note on `draw`.)
//! 3. Perspective divide into normalized device coordinates.
//! 4. Map to screen space, flipping Y — NDC is Y-up, the framebuffer is Y-down.
//! 5. Cull by signed area.
//! 6. For each pixel in the bounding box, evaluate three edge functions; a
//!    pixel is inside when all three have the same sign.
//! 7. Interpolate depth, test and write it.
//! 8. Shade and write colour.

use crate::{to_u8, CpuDevice, CpuTexture};
use mua_math::{Mat4, Vec3};
use mua_rhi::{CullMode, DrawCall, RhiError, TextureUsage};

/// A vertex after transformation, ready to rasterize.
#[derive(Clone, Copy)]
struct Raster {
    /// Screen x, y in pixels; z in `[0, 1]`.
    screen: Vec3,
    /// Reciprocal clip w, for perspective-correct interpolation.
    inv_w: f32,
    /// World-space normal.
    normal: Vec3,
    /// Vertex colour.
    color: [u8; 4],
}

/// Signed area of a triangle in screen space, times two.
///
/// Positive means counter-clockwise in a Y-down framebuffer, which — because
/// the Y flip already happened — corresponds to a clockwise winding in NDC.
#[inline]
fn edge(a: Vec3, b: Vec3, c: Vec3) -> f32 {
    (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
}

/// `true` when a triangle of this signed area should be discarded.
///
/// Positive area means clockwise in the Y-down framebuffer, which corresponds
/// to a back face given counter-clockwise front winding in NDC.
#[inline]
fn is_culled(mode: CullMode, area: f32) -> bool {
    let front_facing = area < 0.0;
    match mode {
        CullMode::None => false,
        CullMode::Back => !front_facing,
        CullMode::Front => front_facing,
    }
}

/// Rejects a draw whose targets or indices are malformed.
///
/// Separated from `draw` so that the hot path contains only rasterization, and
/// so every precondition is visible in one place.
fn validate(
    target: &CpuTexture,
    depth: Option<&CpuTexture>,
    call: &DrawCall<'_>,
) -> Result<(), RhiError> {
    if !target.usage.contains(TextureUsage::RENDER_TARGET) {
        return Err(RhiError::InvalidTarget {
            reason: format!("texture '{}' was created without RENDER_TARGET", target.label),
        });
    }
    if target.format.is_depth() {
        return Err(RhiError::InvalidTarget {
            reason: format!("texture '{}' is a depth format, not a colour target", target.label),
        });
    }
    if let Some(d) = depth {
        if !d.format.is_depth() {
            return Err(RhiError::InvalidTarget {
                reason: format!("texture '{}' is not a depth format", d.label),
            });
        }
        if d.width != target.width || d.height != target.height {
            return Err(RhiError::InvalidTarget {
                reason: format!(
                    "depth target '{}' is {}x{} but colour target '{}' is {}x{}; they must match",
                    d.label, d.width, d.height, target.label, target.width, target.height
                ),
            });
        }
    }
    if call.indices.len() % 3 != 0 {
        return Err(RhiError::InvalidDescriptor {
            reason: format!(
                "index count {} is not a multiple of 3; indices describe triangles",
                call.indices.len()
            ),
        });
    }
    if let Some(&bad) = call.indices.iter().find(|&&i| i as usize >= call.vertices.len()) {
        return Err(RhiError::OutOfBounds {
            what: "vertex".to_owned(),
            index: bad as usize,
            limit: call.vertices.len(),
        });
    }
    Ok(())
}

/// Transforms vertices into screen space.
///
/// Returns `None` for a vertex behind the near plane, which the primitive stage
/// treats as a reason to reject the whole triangle.
fn transform_vertices(
    call: &DrawCall<'_>,
    transform: &Mat4,
    vp: mua_rhi::Rect,
    w: f32,
    h: f32,
) -> Vec<Option<Raster>> {
    call.vertices
        .iter()
        .map(|v| {
            let clip = transform.mul_vec4(v.position.extend(1.0));
            // Behind or on the near plane: cannot be divided meaningfully.
            if clip.w <= 1.0e-6 {
                return None;
            }
            let inv_w = 1.0 / clip.w;
            let ndc = Vec3::new(clip.x * inv_w, clip.y * inv_w, clip.z * inv_w);
            Some(Raster {
                screen: Vec3::new(
                    vp.x as f32 + (ndc.x * 0.5 + 0.5) * w,
                    // NDC is Y-up, the framebuffer is Y-down.
                    vp.y as f32 + (1.0 - (ndc.y * 0.5 + 0.5)) * h,
                    ndc.z,
                ),
                inv_w,
                normal: v.normal,
                color: v.color,
            })
        })
        .collect()
}

/// Shading inputs shared by every pixel of a draw.
#[derive(Clone, Copy)]
struct Shading {
    light: Vec3,
    ambient: f32,
}

/// Rasterizes one triangle. Returns `true` if it covered at least one pixel.
#[allow(clippy::too_many_arguments)]
fn raster_triangle(
    v0: Raster,
    v1: Raster,
    v2: Raster,
    target: &mut CpuTexture,
    depth: &mut Option<&mut CpuTexture>,
    bounds: (u32, u32, u32, u32),
    shading: Shading,
) -> bool {
    let area = edge(v0.screen, v1.screen, v2.screen);
    if area.abs() < 1.0e-9 {
        return false; // Degenerate: zero coverage.
    }

    let (x_min, y_min, x_max, y_max) = bounds;
    // Bounding box, clamped to the viewport.
    let bb_x0 = v0.screen.x.min(v1.screen.x).min(v2.screen.x).floor().max(x_min as f32) as u32;
    let bb_x1 =
        (v0.screen.x.max(v1.screen.x).max(v2.screen.x).ceil() + 1.0).min(x_max as f32) as u32;
    let bb_y0 = v0.screen.y.min(v1.screen.y).min(v2.screen.y).floor().max(y_min as f32) as u32;
    let bb_y1 =
        (v0.screen.y.max(v1.screen.y).max(v2.screen.y).ceil() + 1.0).min(y_max as f32) as u32;
    if bb_x0 >= bb_x1 || bb_y0 >= bb_y1 {
        return false;
    }

    let inv_area = 1.0 / area;
    let target_width = target.width as usize;
    let mut covered_any = false;

    for py in bb_y0..bb_y1 {
        for px in bb_x0..bb_x1 {
            // Sample at the pixel centre, as a GPU does.
            let p = Vec3::new(px as f32 + 0.5, py as f32 + 0.5, 0.0);

            let w0 = edge(v1.screen, v2.screen, p) * inv_area;
            let w1 = edge(v2.screen, v0.screen, p) * inv_area;
            let w2 = edge(v0.screen, v1.screen, p) * inv_area;

            // Inside when all three barycentrics are non-negative.
            if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                continue;
            }

            // Depth interpolates linearly in screen space.
            let z = w0 * v0.screen.z + w1 * v1.screen.z + w2 * v2.screen.z;
            if !(0.0..=1.0).contains(&z) {
                continue; // Outside the depth range.
            }

            let o = (py as usize * target_width + px as usize) * 4;

            if let Some(d) = depth.as_deref_mut() {
                let existing =
                    f32::from_ne_bytes([d.data[o], d.data[o + 1], d.data[o + 2], d.data[o + 3]]);
                if z >= existing {
                    continue; // Behind what is already there.
                }
                d.data[o..o + 4].copy_from_slice(&z.to_ne_bytes());
            }

            // Perspective-correct attribute interpolation: weights are divided
            // by w, then renormalized. Interpolating in screen space without
            // this is the classic affine-texture wobble.
            let pw0 = w0 * v0.inv_w;
            let pw1 = w1 * v1.inv_w;
            let pw2 = w2 * v2.inv_w;
            let sum = pw0 + pw1 + pw2;
            let (pw0, pw1, pw2) = if sum.abs() < 1.0e-9 {
                (w0, w1, w2)
            } else {
                let inv = 1.0 / sum;
                (pw0 * inv, pw1 * inv, pw2 * inv)
            };

            let normal = (v0.normal * pw0 + v1.normal * pw1 + v2.normal * pw2).normalize();
            // Lambertian: the light direction is the direction light travels,
            // so the incident vector is its negation.
            let lambert = normal.dot(-shading.light).max(0.0);
            let shade = (shading.ambient + (1.0 - shading.ambient) * lambert).clamp(0.0, 1.0);

            let channel = |c: usize| {
                (f32::from(v0.color[c]) * pw0
                    + f32::from(v1.color[c]) * pw1
                    + f32::from(v2.color[c]) * pw2)
                    / 255.0
            };

            target.data[o] = to_u8(channel(0) * shade);
            target.data[o + 1] = to_u8(channel(1) * shade);
            target.data[o + 2] = to_u8(channel(2) * shade);
            target.data[o + 3] = to_u8(channel(3));
            covered_any = true;
        }
    }

    covered_any
}

pub(crate) fn draw(
    device: &mut CpuDevice,
    target: &mut CpuTexture,
    mut depth: Option<&mut CpuTexture>,
    call: &DrawCall<'_>,
    transform: &Mat4,
) -> Result<(), RhiError> {
    validate(target, depth.as_deref(), call)?;

    let vp = call.viewport.rect;
    let x_min = vp.x;
    let y_min = vp.y;
    let x_max = (vp.x + vp.width).min(target.width);
    let y_max = (vp.y + vp.height).min(target.height);
    if x_min >= x_max || y_min >= y_max {
        return Ok(()); // Nothing visible; not an error.
    }

    let w = f32::from(u16::try_from(vp.width).unwrap_or(u16::MAX));
    let h = f32::from(u16::try_from(vp.height).unwrap_or(u16::MAX));
    let transformed = transform_vertices(call, transform, vp, w, h);
    let shading = Shading { light: device.light_direction, ambient: device.ambient };
    let bounds = (x_min, y_min, x_max, y_max);

    for tri in call.indices.chunks_exact(3) {
        device.triangles_submitted += 1;

        let (Some(v0), Some(v1), Some(v2)) = (
            transformed[tri[0] as usize],
            transformed[tri[1] as usize],
            transformed[tri[2] as usize],
        ) else {
            // At least one vertex is behind the near plane. A real pipeline
            // clips the triangle against the frustum and emits the remaining
            // polygon; this rejects it wholesale, which is visible as geometry
            // vanishing at the camera. Acceptable for an oracle whose job is
            // comparison, and documented so it is not mistaken for a bug.
            continue;
        };

        if is_culled(call.cull, edge(v0.screen, v1.screen, v2.screen)) {
            continue;
        }

        if raster_triangle(v0, v1, v2, target, &mut depth, bounds, shading) {
            device.triangles_rasterized += 1;
        }
    }

    Ok(())
}
