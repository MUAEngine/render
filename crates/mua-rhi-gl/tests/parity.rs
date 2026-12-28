// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! GPU-against-oracle parity tests.
//!
//! Renders the same scene through the GL backend and the software rasterizer
//! and compares the images. This is ADR-0010's correctness-oracle rule made
//! executable: a GPU backend without something to check it against is a backend
//! whose bugs you find from screenshots.
//!
//! The two will never be bit-identical — different rasterization fill rules,
//! different interpolation precision, different rounding. So the comparison is
//! on *structure*: coverage, placement, shading, and mean per-channel
//! difference.
//!
//! Every test skips rather than fails when no GL device can be created, so the
//! suite still passes on a machine without a GPU.

use mua_math::{Mat4, Quat, Vec2, Vec3};
use mua_rhi::{
    ClearValue, CullMode, Device, DrawCall, MaterialParams, RhiError, TextureDesc, TextureFormat,
    TextureUsage, Vertex, Viewport,
};
use mua_rhi_cpu::CpuDevice;
use mua_rhi_gl::GlDevice;

const W: u32 = 256;
const H: u32 = 256;
const BG: [f32; 4] = [0.05, 0.06, 0.09, 1.0];
const LIGHT: [f32; 3] = [-0.4, -1.0, -0.6];
const AMBIENT: f32 = 0.3;

fn bg_u8() -> [u8; 4] {
    [(BG[0] * 255.0 + 0.5) as u8, (BG[1] * 255.0 + 0.5) as u8, (BG[2] * 255.0 + 0.5) as u8, 255]
}

/// A unit cube with flat per-face normals.
fn cube() -> (Vec<Vertex>, Vec<u32>) {
    let faces: [(Vec3, [Vec3; 4]); 6] = [
        (
            Vec3::Z,
            [
                Vec3::new(-0.5, -0.5, 0.5),
                Vec3::new(0.5, -0.5, 0.5),
                Vec3::new(0.5, 0.5, 0.5),
                Vec3::new(-0.5, 0.5, 0.5),
            ],
        ),
        (
            -Vec3::Z,
            [
                Vec3::new(0.5, -0.5, -0.5),
                Vec3::new(-0.5, -0.5, -0.5),
                Vec3::new(-0.5, 0.5, -0.5),
                Vec3::new(0.5, 0.5, -0.5),
            ],
        ),
        (
            Vec3::X,
            [
                Vec3::new(0.5, -0.5, 0.5),
                Vec3::new(0.5, -0.5, -0.5),
                Vec3::new(0.5, 0.5, -0.5),
                Vec3::new(0.5, 0.5, 0.5),
            ],
        ),
        (
            -Vec3::X,
            [
                Vec3::new(-0.5, -0.5, -0.5),
                Vec3::new(-0.5, -0.5, 0.5),
                Vec3::new(-0.5, 0.5, 0.5),
                Vec3::new(-0.5, 0.5, -0.5),
            ],
        ),
        (
            Vec3::Y,
            [
                Vec3::new(-0.5, 0.5, 0.5),
                Vec3::new(0.5, 0.5, 0.5),
                Vec3::new(0.5, 0.5, -0.5),
                Vec3::new(-0.5, 0.5, -0.5),
            ],
        ),
        (
            -Vec3::Y,
            [
                Vec3::new(-0.5, -0.5, -0.5),
                Vec3::new(0.5, -0.5, -0.5),
                Vec3::new(0.5, -0.5, 0.5),
                Vec3::new(-0.5, -0.5, 0.5),
            ],
        ),
    ];
    let mut v = Vec::new();
    let mut i: Vec<u32> = Vec::new();
    for (normal, corners) in faces {
        let base = u32::try_from(v.len()).unwrap();
        for c in corners {
            v.push(Vertex { position: c, normal, uv: Vec2::ZERO, color: [220, 180, 90, 255] });
        }
        i.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    (v, i)
}

fn mvp() -> Mat4 {
    let model = Mat4::from_quat(Quat::from_axis_angle(Vec3::new(0.4, 1.0, 0.2), 0.9));
    let view = Mat4::look_at_rh(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO, Vec3::Y);
    let proj = Mat4::perspective_rh(std::f32::consts::FRAC_PI_4, 1.0, 0.1, 100.0);
    proj.mul_mat4(&view).mul_mat4(&model)
}

/// Renders a scene on any backend. Generic — the same code drives both.
fn render<D: Device>(
    device: &mut D,
    vertices: &[Vertex],
    indices: &[u32],
    cull: CullMode,
) -> Vec<u8> {
    let mut color = device
        .create_texture(&TextureDesc {
            label: "parity-color",
            width: W,
            height: H,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC,
        })
        .expect("colour target");
    let mut depth = device
        .create_texture(&TextureDesc {
            label: "parity-depth",
            width: W,
            height: H,
            format: TextureFormat::Depth32Float,
            usage: TextureUsage::RENDER_TARGET,
        })
        .expect("depth target");

    device
        .clear(&mut color, ClearValue::Color { r: BG[0], g: BG[1], b: BG[2], a: BG[3] })
        .expect("clear colour");
    device.clear(&mut depth, ClearValue::FAR).expect("clear depth");

    device
        .draw_indexed(
            &mut color,
            Some(&mut depth),
            &DrawCall { vertices, indices, viewport: Viewport::full(W, H), cull },
            &mvp(),
        )
        .expect("draw");
    device.finish_blocking().expect("finish");
    device.read_texture(&color).expect("readback")
}

fn coverage(pixels: &[u8]) -> usize {
    let bg = bg_u8();
    pixels.chunks_exact(4).filter(|p| p != &bg).count()
}

/// Mean absolute per-channel difference over the whole image, 0..255.
fn mean_abs_diff(a: &[u8], b: &[u8]) -> f64 {
    let sum: u64 = a.iter().zip(b.iter()).map(|(x, y)| u64::from(x.abs_diff(*y))).sum();
    sum as f64 / a.len() as f64
}

/// Centroid of drawn pixels, for comparing placement.
fn centroid(pixels: &[u8]) -> Option<(f64, f64)> {
    let bg = bg_u8();
    let (mut sx, mut sy, mut n) = (0.0_f64, 0.0_f64, 0_u64);
    for y in 0..H {
        for x in 0..W {
            let i = (y as usize * W as usize + x as usize) * 4;
            if pixels[i..i + 4] != bg {
                sx += f64::from(x);
                sy += f64::from(y);
                n += 1;
            }
        }
    }
    (n > 0).then(|| (sx / n as f64, sy / n as f64))
}

fn gl_device() -> Option<GlDevice> {
    match GlDevice::new() {
        Ok(d) => Some(d.with_light(LIGHT).with_ambient(AMBIENT)),
        Err(e) => {
            eprintln!("skipping: no GL device available ({e})");
            None
        }
    }
}

#[test]
fn gl_renders_the_same_image_as_the_software_oracle() {
    let Some(mut gl) = gl_device() else { return };
    let mut cpu =
        CpuDevice::new().with_light(Vec3::new(LIGHT[0], LIGHT[1], LIGHT[2])).with_ambient(AMBIENT);

    let (vertices, indices) = cube();
    let gl_px = render(&mut gl, &vertices, &indices, CullMode::Back);
    let cpu_px = render(&mut cpu, &vertices, &indices, CullMode::Back);

    assert_eq!(gl_px.len(), cpu_px.len());

    let gl_cov = coverage(&gl_px);
    let cpu_cov = coverage(&cpu_px);
    assert!(gl_cov > 1000, "GL drew almost nothing: {gl_cov} pixels");
    assert!(cpu_cov > 1000, "CPU drew almost nothing: {cpu_cov} pixels");

    // Coverage within 5%: same geometry, same projection, same culling.
    let ratio = gl_cov as f64 / cpu_cov as f64;
    assert!(
        (0.95..1.05).contains(&ratio),
        "coverage differs by more than 5%: GL {gl_cov}, CPU {cpu_cov} (ratio {ratio:.3})"
    );

    // Placement: the drawn centroids must agree within two pixels, which
    // catches a Y flip, an off-by-one viewport, or a transposed matrix.
    let (gx, gy) = centroid(&gl_px).expect("GL centroid");
    let (cx, cy) = centroid(&cpu_px).expect("CPU centroid");
    assert!(
        (gx - cx).abs() < 2.0 && (gy - cy).abs() < 2.0,
        "centroids disagree: GL ({gx:.1}, {gy:.1}) vs CPU ({cx:.1}, {cy:.1}) — \
         a Y flip or transposed matrix would look like this"
    );

    // Shading: mean difference over the whole image. Edge pixels differ due to
    // fill rules, so a few units of mean difference is expected; a different
    // lighting model would be far larger.
    let diff = mean_abs_diff(&gl_px, &cpu_px);
    assert!(diff < 12.0, "images differ too much: mean abs diff {diff:.2}/255");
}

#[test]
fn gl_depth_testing_matches_the_oracle() {
    let Some(mut gl) = gl_device() else { return };
    let mut cpu =
        CpuDevice::new().with_light(Vec3::new(LIGHT[0], LIGHT[1], LIGHT[2])).with_ambient(AMBIENT);

    // Two overlapping quads at different depths.
    let quad = |z: f32, c: [u8; 4]| {
        vec![
            Vertex {
                position: Vec3::new(-0.8, -0.8, z),
                normal: Vec3::Z,
                uv: Vec2::ZERO,
                color: c,
            },
            Vertex { position: Vec3::new(0.8, -0.8, z), normal: Vec3::Z, uv: Vec2::ZERO, color: c },
            Vertex { position: Vec3::new(0.8, 0.8, z), normal: Vec3::Z, uv: Vec2::ZERO, color: c },
            Vertex { position: Vec3::new(-0.8, 0.8, z), normal: Vec3::Z, uv: Vec2::ZERO, color: c },
        ]
    };
    let indices = [0_u32, 1, 2, 0, 2, 3];

    // Draw near first, then far: without depth testing the far quad would
    // overwrite the near one.
    let near = quad(0.5, [0, 0, 255, 255]);
    let far = quad(-0.5, [255, 0, 0, 255]);

    let gl_px = render_two(&mut gl, &near, &far, &indices);
    let cpu_px = render_two(&mut cpu, &near, &far, &indices);

    let gl_centre = centre_texel(&gl_px);
    let cpu_centre = centre_texel(&cpu_px);
    assert_eq!(
        gl_centre[2] > gl_centre[0],
        cpu_centre[2] > cpu_centre[0],
        "backends disagree about which surface is in front: GL {gl_centre:?}, CPU {cpu_centre:?}"
    );
    assert!(
        gl_centre[2] > gl_centre[0],
        "GL kept the farther surface; depth test or depth range is wrong: {gl_centre:?}"
    );
}

fn centre_texel(pixels: &[u8]) -> [u8; 4] {
    let i = ((H / 2) as usize * W as usize + (W / 2) as usize) * 4;
    [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]]
}

fn render_two<D: Device>(
    device: &mut D,
    first: &[Vertex],
    second: &[Vertex],
    indices: &[u32],
) -> Vec<u8> {
    let mut color = device
        .create_texture(&TextureDesc {
            label: "two-color",
            width: W,
            height: H,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC,
        })
        .expect("colour target");
    let mut depth = device
        .create_texture(&TextureDesc {
            label: "two-depth",
            width: W,
            height: H,
            format: TextureFormat::Depth32Float,
            usage: TextureUsage::RENDER_TARGET,
        })
        .expect("depth target");
    device
        .clear(&mut color, ClearValue::Color { r: BG[0], g: BG[1], b: BG[2], a: BG[3] })
        .expect("clear colour");
    device.clear(&mut depth, ClearValue::FAR).expect("clear depth");

    for v in [first, second] {
        device
            .draw_indexed(
                &mut color,
                Some(&mut depth),
                &DrawCall {
                    vertices: v,
                    indices,
                    viewport: Viewport::full(W, H),
                    cull: CullMode::None,
                },
                &mvp(),
            )
            .expect("draw");
    }
    device.finish_blocking().expect("finish");
    device.read_texture(&color).expect("readback")
}

#[test]
fn gl_reports_its_real_limits() {
    let Some(gl) = gl_device() else { return };
    let caps = gl.capabilities();
    assert!(!caps.multi_threaded_recording, "GL has one implicit context");
    assert!(!caps.bindless, "GL 4.3 core has no descriptor model");
    assert!(!caps.explicit_barriers, "the GL driver orders accesses implicitly");
    assert!(caps.compute, "GL 4.3 has compute shaders");
    assert!(caps.texture_readback);
    assert!(caps.max_texture_size >= 2048, "max texture size {}", caps.max_texture_size);
    assert!(!gl.renderer().is_empty());
    assert!(gl.gl_version().starts_with('4'), "expected a 4.x context, got {}", gl.gl_version());
}

#[test]
fn gl_rejects_malformed_draws_like_every_other_backend() {
    let Some(mut gl) = gl_device() else { return };
    let mut color = gl
        .create_texture(&TextureDesc {
            label: "c",
            width: 64,
            height: 64,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC,
        })
        .unwrap();
    let v = [Vertex::default()];

    let e = gl
        .draw_indexed(
            &mut color,
            None,
            &DrawCall {
                vertices: &v,
                indices: &[0, 0],
                viewport: Viewport::full(64, 64),
                cull: CullMode::None,
            },
            &Mat4::IDENTITY,
        )
        .unwrap_err();
    assert!(e.to_string().contains("multiple of 3"), "{e}");

    let e = gl
        .draw_indexed(
            &mut color,
            None,
            &DrawCall {
                vertices: &v,
                indices: &[0, 7, 9],
                viewport: Viewport::full(64, 64),
                cull: CullMode::None,
            },
            &Mat4::IDENTITY,
        )
        .unwrap_err();
    assert!(e.to_string().contains("out of bounds"), "{e}");

    let no_target = gl
        .create_texture(&TextureDesc {
            label: "sampled",
            width: 8,
            height: 8,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED,
        })
        .unwrap();
    assert!(gl.read_texture(&no_target).is_err(), "readback without COPY_SRC must fail");
}

#[test]
fn gl_is_deterministic_across_runs() {
    let Some(mut gl) = gl_device() else { return };
    let (vertices, indices) = cube();
    let a = render(&mut gl, &vertices, &indices, CullMode::Back);
    let b = render(&mut gl, &vertices, &indices, CullMode::Back);
    assert_eq!(a, b, "the same scene must render identically twice on the same device");
}

// ---------------------------------------------------------------------------
// Texture sampling
// ---------------------------------------------------------------------------

/// A screen-filling quad with UVs over the whole texture.
fn textured_quad() -> (Vec<Vertex>, Vec<u32>) {
    let n = Vec3::Z;
    let white = [255, 255, 255, 255];
    (
        vec![
            Vertex {
                position: Vec3::new(-0.9, 0.9, 0.0),
                normal: n,
                uv: Vec2::new(0.0, 0.0),
                color: white,
            },
            Vertex {
                position: Vec3::new(0.9, 0.9, 0.0),
                normal: n,
                uv: Vec2::new(1.0, 0.0),
                color: white,
            },
            Vertex {
                position: Vec3::new(0.9, -0.9, 0.0),
                normal: n,
                uv: Vec2::new(1.0, 1.0),
                color: white,
            },
            Vertex {
                position: Vec3::new(-0.9, -0.9, 0.0),
                normal: n,
                uv: Vec2::new(0.0, 1.0),
                color: white,
            },
        ],
        vec![0, 1, 2, 0, 2, 3],
    )
}

/// A 4×4 checkerboard of two strongly different colours.
fn checker() -> Vec<u8> {
    let mut pixels = Vec::with_capacity(4 * 4 * 4);
    for y in 0..4 {
        for x in 0..4 {
            if (x + y) % 2 == 0 {
                pixels.extend_from_slice(&[232, 186, 74, 255]);
            } else {
                pixels.extend_from_slice(&[40, 60, 120, 255]);
            }
        }
    }
    pixels
}

/// Renders the textured quad on one backend, with the requested filter.
fn render_textured<D: Device>(device: &mut D, filter: mua_rhi::TextureFilter) -> Vec<u8> {
    let (vertices, indices) = textured_quad();
    let mut color = device
        .create_texture(&TextureDesc {
            label: "parity-color",
            width: W,
            height: H,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC,
        })
        .expect("color");
    let mut depth = device
        .create_texture(&TextureDesc {
            label: "parity-depth",
            width: W,
            height: H,
            format: TextureFormat::Depth32Float,
            usage: TextureUsage::RENDER_TARGET,
        })
        .expect("depth");
    let mut sampled = device
        .create_texture(&TextureDesc {
            label: "parity-sampled",
            width: 4,
            height: 4,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::COPY_DST,
        })
        .expect("sampled");
    device.upload_texture(&mut sampled, &checker()).expect("upload");
    device.set_texture_filter(&mut sampled, filter).expect("filter");

    device
        .clear(&mut color, ClearValue::Color { r: BG[0], g: BG[1], b: BG[2], a: BG[3] })
        .expect("clear");
    device.clear(&mut depth, ClearValue::FAR).expect("clear depth");
    device
        .draw_indexed_textured(
            &mut color,
            Some(&mut depth),
            &DrawCall {
                vertices: &vertices,
                indices: &indices,
                viewport: Viewport::full(W, H),
                cull: CullMode::None,
            },
            &Mat4::IDENTITY,
            &sampled,
        )
        .expect("draw");
    device.finish_blocking().expect("finish");
    device.read_texture(&color).expect("readback")
}

#[test]
fn gl_samples_a_texture_the_same_way_the_oracle_does() {
    // Without this, "the model is black on the GPU" is a screenshot and a
    // guess. ADR-0010 appointed the software rasterizer as the oracle; this is
    // the texture path checked against it.
    let Some(mut gl) = gl_device() else { return };
    let mut cpu =
        CpuDevice::new().with_light(Vec3::new(LIGHT[0], LIGHT[1], LIGHT[2])).with_ambient(AMBIENT);
    assert!(gl.capabilities().texture_sampling, "the GL backend should advertise sampling");

    let gl_px = render_textured(&mut gl, mua_rhi::TextureFilter::Linear);
    let cpu_px = render_textured(&mut cpu, mua_rhi::TextureFilter::Linear);

    let gl_cov = coverage(&gl_px);
    assert!(gl_cov > 1000, "GL drew almost nothing: {gl_cov}");

    let (gx, gy) = centroid(&gl_px).expect("GL centroid");
    let (cx, cy) = centroid(&cpu_px).expect("CPU centroid");
    assert!(
        (gx - cx).abs() < 2.0 && (gy - cy).abs() < 2.0,
        "centroids disagree: GL ({gx:.1}, {gy:.1}) vs CPU ({cx:.1}, {cy:.1}) — \
         a flipped V coordinate would look exactly like this"
    );

    let diff = mean_abs_diff(&gl_px, &cpu_px);
    assert!(diff < 16.0, "the sampled images differ too much: mean abs diff {diff:.2}/255");
}

#[test]
fn gl_and_the_oracle_agree_on_nearest_filtering() {
    // Pixel art is the case: a sprite filtered linearly is a blur, and a
    // backend that quietly ignores the request produces exactly that.
    let Some(mut gl) = gl_device() else { return };
    let mut cpu =
        CpuDevice::new().with_light(Vec3::new(LIGHT[0], LIGHT[1], LIGHT[2])).with_ambient(AMBIENT);

    let gl_px = render_textured(&mut gl, mua_rhi::TextureFilter::Nearest);
    let cpu_px = render_textured(&mut cpu, mua_rhi::TextureFilter::Nearest);

    let diff = mean_abs_diff(&gl_px, &cpu_px);
    assert!(diff < 16.0, "nearest-filtered images differ: mean abs diff {diff:.2}/255");

    // And nearest must actually differ from linear: a 4×4 checkerboard
    // stretched over 230 pixels has hard edges one way and gradients the other.
    let linear_px = render_textured(&mut gl, mua_rhi::TextureFilter::Linear);
    let between = mean_abs_diff(&gl_px, &linear_px);
    assert!(
        between > 3.0,
        "nearest and linear look identical: {between:.2}/255 — the filter was ignored"
    );
}

#[test]
fn an_untextured_draw_is_unchanged_now_that_sampling_exists() {
    // The textured path added a branch to the shader. This is the test that the
    // branch does not change the other side of itself.
    let Some(mut gl) = gl_device() else { return };
    let mut cpu =
        CpuDevice::new().with_light(Vec3::new(LIGHT[0], LIGHT[1], LIGHT[2])).with_ambient(AMBIENT);
    let (vertices, indices) = cube();
    let gl_px = render(&mut gl, &vertices, &indices, CullMode::Back);
    let cpu_px = render(&mut cpu, &vertices, &indices, CullMode::Back);
    let diff = mean_abs_diff(&gl_px, &cpu_px);
    assert!(diff < 12.0, "untextured parity regressed: {diff:.2}/255");
}

#[test]
fn an_overlay_on_a_headless_device_says_so_rather_than_drawing_nowhere() {
    // `GlDevice::new` without a window has no surface. Both overlay paths must
    // report that, not silently succeed — a draw that goes nowhere and returns
    // `Ok` is indistinguishable from one that worked.
    let Some(mut gl) = gl_device() else { return };
    let (vertices, indices) = cube();
    let call = DrawCall {
        vertices: &vertices,
        indices: &indices,
        viewport: Viewport::full(64, 64),
        cull: CullMode::Back,
    };
    let error = gl.draw_overlay(64, 64, &call, &Mat4::IDENTITY);
    assert!(
        matches!(error, Err(RhiError::Unsupported { .. })),
        "headless overlay should be refused: {error:?}"
    );
}

/// Renders with a material, through `draw_indexed_material`.
fn render_material<D: Device>(
    device: &mut D,
    vertices: &[Vertex],
    indices: &[u32],
    material: &MaterialParams,
) -> Vec<u8> {
    let mut color = device
        .create_texture(&TextureDesc {
            label: "parity-color",
            width: W,
            height: H,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC,
        })
        .expect("colour target");
    let mut depth = device
        .create_texture(&TextureDesc {
            label: "parity-depth",
            width: W,
            height: H,
            format: TextureFormat::Depth32Float,
            usage: TextureUsage::RENDER_TARGET,
        })
        .expect("depth target");

    device
        .clear(&mut color, ClearValue::Color { r: BG[0], g: BG[1], b: BG[2], a: BG[3] })
        .expect("clear colour");
    device.clear(&mut depth, ClearValue::FAR).expect("clear depth");

    device
        .draw_indexed_material(
            &mut color,
            Some(&mut depth),
            &DrawCall { vertices, indices, viewport: Viewport::full(W, H), cull: CullMode::Back },
            &mvp(),
            None,
            material,
        )
        .expect("draw");
    device.finish_blocking().expect("finish");
    device.read_texture(&color).expect("readback")
}

#[test]
fn a_material_tint_matches_the_oracle() {
    // The oracle has to implement a feature in order to check it. If only GL
    // multiplied by the base colour, every tinted material would be unverified
    // and this test would pass by both sides being wrong in the same place.
    let Some(mut gl) = gl_device() else { return };
    let mut cpu =
        CpuDevice::new().with_light(Vec3::new(LIGHT[0], LIGHT[1], LIGHT[2])).with_ambient(AMBIENT);

    let (vertices, indices) = cube();
    let material = MaterialParams::new([0.9, 0.35, 0.2, 1.0]);
    let gl_px = render_material(&mut gl, &vertices, &indices, &material);
    let cpu_px = render_material(&mut cpu, &vertices, &indices, &material);

    assert_eq!(coverage(&gl_px), coverage(&cpu_px), "the same pixels are covered");
    let diff = mean_abs_diff(&gl_px, &cpu_px);
    assert!(diff <= 2.0, "mean difference {diff:.2}/255 between GL and the oracle");
}

#[test]
fn a_white_material_changes_nothing() {
    // The default has to be invisible, or every draw that knows nothing about
    // materials changes the moment materials exist.
    let Some(mut gl) = gl_device() else { return };
    let (vertices, indices) = cube();
    let plain = render(&mut gl, &vertices, &indices, CullMode::Back);
    let white = render_material(&mut gl, &vertices, &indices, &MaterialParams::default());
    assert_eq!(plain, white, "an identity material is not a different image");
}

#[test]
fn a_tint_actually_tints() {
    // Guards the opposite failure from the parity test: both backends could
    // agree by both ignoring the material.
    let Some(mut gl) = gl_device() else { return };
    let (vertices, indices) = cube();
    let plain = render_material(&mut gl, &vertices, &indices, &MaterialParams::default());
    let red =
        render_material(&mut gl, &vertices, &indices, &MaterialParams::new([1.0, 0.0, 0.0, 1.0]));
    assert_ne!(plain, red, "the base colour reached the shader");

    // And it is the green and blue channels that went, not a global darkening.
    let green_before: u64 = plain.chunks_exact(4).map(|p| u64::from(p[1])).sum();
    let green_after: u64 = red.chunks_exact(4).map(|p| u64::from(p[1])).sum();
    let red_before: u64 = plain.chunks_exact(4).map(|p| u64::from(p[0])).sum();
    let red_after: u64 = red.chunks_exact(4).map(|p| u64::from(p[0])).sum();
    assert!(green_after < green_before, "green was multiplied by zero");
    assert_eq!(red_after, red_before, "red was multiplied by one");
}
