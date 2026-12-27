// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! End-to-end rasterization tests.
//!
//! These assert on actual pixel values. A renderer that compiles and runs but
//! draws nothing passes a unit test suite; it does not pass these.

use mua_math::{Mat4, Quat, Vec2, Vec3};
use mua_rhi::{
    ClearValue, CullMode, Device, DrawCall, TextureDesc, TextureFormat, TextureUsage, Vertex,
    Viewport,
};
use mua_rhi_cpu::{CpuDevice, CpuTexture};

const W: u32 = 64;
const H: u32 = 64;

fn targets(d: &mut CpuDevice) -> (CpuTexture, CpuTexture) {
    let color = d
        .create_texture(&TextureDesc {
            label: "color",
            width: W,
            height: H,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC,
        })
        .unwrap();
    let depth = d
        .create_texture(&TextureDesc {
            label: "depth",
            width: W,
            height: H,
            format: TextureFormat::Depth32Float,
            usage: TextureUsage::RENDER_TARGET,
        })
        .unwrap();
    (color, depth)
}

fn vertex(p: Vec3, color: [u8; 4]) -> Vertex {
    // Normal faces +Z, toward a camera looking down -Z.
    Vertex { position: p, normal: Vec3::Z, uv: Vec2::ZERO, color }
}

/// An orthographic camera covering `[-1, 1]` in X and Y, looking down -Z.
fn ortho_camera() -> Mat4 {
    Mat4::orthographic_rh(-1.0, 1.0, -1.0, 1.0, 0.1, 10.0).mul_mat4(&Mat4::look_at_rh(
        Vec3::new(0.0, 0.0, 2.0),
        Vec3::ZERO,
        Vec3::Y,
    ))
}

/// A unit cube with flat per-face normals, built here so this test file does
/// not depend on mua-procgen.
fn unit_cube() -> (Vec<Vertex>, Vec<u32>) {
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
    let mut vertices = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    for (normal, corners) in faces {
        let base = u32::try_from(vertices.len()).unwrap();
        for c in corners {
            vertices.push(Vertex {
                position: c,
                normal,
                uv: Vec2::ZERO,
                color: [220, 180, 90, 255],
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    (vertices, indices)
}

fn call<'a>(v: &'a [Vertex], indices: &'a [u32]) -> DrawCall<'a> {
    DrawCall { vertices: v, indices, viewport: Viewport::full(W, H), cull: CullMode::None }
}

fn count_non_background(t: &CpuTexture, background: [u8; 4]) -> usize {
    (0..H)
        .flat_map(|y| (0..W).map(move |x| (x, y)))
        .filter(|&(x, y)| t.texel(x, y) != Some(background))
        .count()
}

#[test]
fn a_full_screen_quad_covers_every_pixel() {
    let mut d = CpuDevice::new().with_ambient(1.0); // flat shading, so colour is exact
    let (mut color, mut depth) = targets(&mut d);
    d.clear(&mut color, ClearValue::BLACK).unwrap();
    d.clear(&mut depth, ClearValue::FAR).unwrap();

    let white = [255, 255, 255, 255];
    let vertices = [
        vertex(Vec3::new(-1.0, -1.0, 0.0), white),
        vertex(Vec3::new(1.0, -1.0, 0.0), white),
        vertex(Vec3::new(1.0, 1.0, 0.0), white),
        vertex(Vec3::new(-1.0, 1.0, 0.0), white),
    ];
    let indices = [0, 1, 2, 0, 2, 3];

    d.draw_indexed(
        &mut color,
        Some(&mut depth),
        &DrawCall {
            vertices: &vertices,
            indices: &indices,
            viewport: Viewport::full(W, H),
            cull: CullMode::None,
        },
        &ortho_camera(),
    )
    .unwrap();

    let covered = count_non_background(&color, [0, 0, 0, 255]);
    assert_eq!(covered, (W * H) as usize, "a full-screen quad should cover every pixel");
    assert_eq!(color.texel(32, 32), Some(white));
    assert_eq!(color.texel(0, 0), Some(white), "corners too");
}

#[test]
fn a_triangle_covers_roughly_half_the_screen() {
    let mut d = CpuDevice::new().with_ambient(1.0);
    let (mut color, mut depth) = targets(&mut d);
    d.clear(&mut color, ClearValue::BLACK).unwrap();
    d.clear(&mut depth, ClearValue::FAR).unwrap();

    let red = [255, 0, 0, 255];
    let vertices = [
        vertex(Vec3::new(-1.0, -1.0, 0.0), red),
        vertex(Vec3::new(1.0, -1.0, 0.0), red),
        vertex(Vec3::new(-1.0, 1.0, 0.0), red),
    ];

    d.draw_indexed(
        &mut color,
        Some(&mut depth),
        &DrawCall {
            vertices: &vertices,
            indices: &[0, 1, 2],
            viewport: Viewport::full(W, H),
            cull: CullMode::None,
        },
        &ortho_camera(),
    )
    .unwrap();

    let covered = count_non_background(&color, [0, 0, 0, 255]);
    let total = (W * H) as usize;
    let ratio = covered as f32 / total as f32;
    assert!(
        (0.45..0.55).contains(&ratio),
        "a half-screen triangle covered {ratio:.3} of the target"
    );
    assert_eq!(color.texel(2, 61), Some(red), "the filled corner should be red");
    assert_eq!(color.texel(61, 2), Some([0, 0, 0, 255]), "the empty corner should be background");
}

#[test]
fn depth_testing_keeps_the_nearer_triangle() {
    let mut d = CpuDevice::new().with_ambient(1.0);
    let (mut color, mut depth) = targets(&mut d);
    d.clear(&mut color, ClearValue::BLACK).unwrap();
    d.clear(&mut depth, ClearValue::FAR).unwrap();

    let far = [255, 0, 0, 255];
    let near = [0, 0, 255, 255];
    let quad = |z: f32, c: [u8; 4]| {
        [
            vertex(Vec3::new(-0.8, -0.8, z), c),
            vertex(Vec3::new(0.8, -0.8, z), c),
            vertex(Vec3::new(0.8, 0.8, z), c),
            vertex(Vec3::new(-0.8, 0.8, z), c),
        ]
    };
    let indices = [0, 1, 2, 0, 2, 3];
    let camera = ortho_camera();

    // Draw the NEAR one first, then the far one. Without depth testing the far
    // one would overwrite it; with depth testing it must not.
    let n = quad(0.5, near);
    let f = quad(-0.5, far);
    d.draw_indexed(&mut color, Some(&mut depth), &call(&n, &indices), &camera).unwrap();
    d.draw_indexed(&mut color, Some(&mut depth), &call(&f, &indices), &camera).unwrap();

    assert_eq!(
        color.texel(32, 32),
        Some(near),
        "the nearer surface must survive regardless of draw order"
    );
}

#[test]
fn without_a_depth_buffer_the_last_draw_wins() {
    let mut d = CpuDevice::new().with_ambient(1.0);
    let (mut color, _) = targets(&mut d);
    d.clear(&mut color, ClearValue::BLACK).unwrap();

    let first = [255, 0, 0, 255];
    let second = [0, 255, 0, 255];
    let quad = |c: [u8; 4]| {
        [
            vertex(Vec3::new(-0.8, -0.8, 0.0), c),
            vertex(Vec3::new(0.8, -0.8, 0.0), c),
            vertex(Vec3::new(0.8, 0.8, 0.0), c),
            vertex(Vec3::new(-0.8, 0.8, 0.0), c),
        ]
    };
    let indices = [0, 1, 2, 0, 2, 3];
    let camera = ortho_camera();

    for c in [first, second] {
        let v = quad(c);
        d.draw_indexed(
            &mut color,
            None,
            &DrawCall {
                vertices: &v,
                indices: &indices,
                viewport: Viewport::full(W, H),
                cull: CullMode::None,
            },
            &camera,
        )
        .unwrap();
    }
    assert_eq!(color.texel(32, 32), Some(second));
}

#[test]
fn back_face_culling_discards_reversed_winding() {
    let mut d = CpuDevice::new().with_ambient(1.0);
    let camera = ortho_camera();
    let white = [255, 255, 255, 255];
    let vertices = [
        vertex(Vec3::new(-0.9, -0.9, 0.0), white),
        vertex(Vec3::new(0.9, -0.9, 0.0), white),
        vertex(Vec3::new(0.0, 0.9, 0.0), white),
    ];

    // One winding is kept and the other discarded; which is which is a
    // convention, but they must differ, and CullMode::None must keep both.
    let mut kept = 0;
    for indices in [[0_u32, 1, 2], [0, 2, 1]] {
        let mut d2 = d.clone();
        let (mut color, _) = targets(&mut d2);
        d2.clear(&mut color, ClearValue::BLACK).unwrap();
        d2.draw_indexed(
            &mut color,
            None,
            &DrawCall {
                vertices: &vertices,
                indices: &indices,
                viewport: Viewport::full(W, H),
                cull: CullMode::Back,
            },
            &camera,
        )
        .unwrap();
        if count_non_background(&color, [0, 0, 0, 255]) > 0 {
            kept += 1;
        }
    }
    assert_eq!(kept, 1, "exactly one winding should survive back-face culling");

    // CullMode::None keeps both.
    for indices in [[0_u32, 1, 2], [0, 2, 1]] {
        let (mut color, _) = targets(&mut d);
        d.clear(&mut color, ClearValue::BLACK).unwrap();
        d.draw_indexed(
            &mut color,
            None,
            &DrawCall {
                vertices: &vertices,
                indices: &indices,
                viewport: Viewport::full(W, H),
                cull: CullMode::None,
            },
            &camera,
        )
        .unwrap();
        assert!(count_non_background(&color, [0, 0, 0, 255]) > 0, "CullMode::None dropped a face");
    }
}

#[test]
fn vertex_colors_interpolate_across_the_surface() {
    let mut d = CpuDevice::new().with_ambient(1.0);
    let (mut color, _) = targets(&mut d);
    d.clear(&mut color, ClearValue::BLACK).unwrap();

    // Red on the left edge, blue on the right.
    let vertices = [
        vertex(Vec3::new(-1.0, -1.0, 0.0), [255, 0, 0, 255]),
        vertex(Vec3::new(1.0, -1.0, 0.0), [0, 0, 255, 255]),
        vertex(Vec3::new(1.0, 1.0, 0.0), [0, 0, 255, 255]),
        vertex(Vec3::new(-1.0, 1.0, 0.0), [255, 0, 0, 255]),
    ];
    d.draw_indexed(
        &mut color,
        None,
        &DrawCall {
            vertices: &vertices,
            indices: &[0, 1, 2, 0, 2, 3],
            viewport: Viewport::full(W, H),
            cull: CullMode::None,
        },
        &ortho_camera(),
    )
    .unwrap();

    let left = color.texel(1, 32).unwrap();
    let mid = color.texel(32, 32).unwrap();
    let right = color.texel(62, 32).unwrap();

    assert!(left[0] > 200 && left[2] < 60, "left should be red: {left:?}");
    assert!(right[2] > 200 && right[0] < 60, "right should be blue: {right:?}");
    assert!(
        mid[0] > 80 && mid[0] < 180 && mid[2] > 80 && mid[2] < 180,
        "middle should be a blend: {mid:?}"
    );
}

#[test]
fn lighting_varies_with_surface_orientation() {
    // A surface facing the light must be brighter than one facing away.
    let light = Vec3::new(0.0, 0.0, -1.0); // travelling toward -Z
    let mut d = CpuDevice::new().with_light(light).with_ambient(0.1);
    let camera = ortho_camera();
    let white = [255, 255, 255, 255];

    let brightness = |normal: Vec3, d: &mut CpuDevice| {
        let (mut color, _) = targets(d);
        d.clear(&mut color, ClearValue::BLACK).unwrap();
        let v = [
            Vertex { position: Vec3::new(-0.9, -0.9, 0.0), normal, uv: Vec2::ZERO, color: white },
            Vertex { position: Vec3::new(0.9, -0.9, 0.0), normal, uv: Vec2::ZERO, color: white },
            Vertex { position: Vec3::new(0.9, 0.9, 0.0), normal, uv: Vec2::ZERO, color: white },
        ];
        d.draw_indexed(
            &mut color,
            None,
            &DrawCall {
                vertices: &v,
                indices: &[0, 1, 2],
                viewport: Viewport::full(W, H),
                cull: CullMode::None,
            },
            &camera,
        )
        .unwrap();
        u32::from(color.texel(40, 40).unwrap()[0])
    };

    let facing = brightness(Vec3::Z, &mut d); // toward the light source
    let away = brightness(-Vec3::Z, &mut d);
    assert!(facing > away, "lit face {facing} should be brighter than unlit face {away}");
    assert!(away < 60, "an unlit face should be near ambient, got {away}");
    assert!(facing > 200, "a fully lit face should be near full brightness, got {facing}");
}

#[test]
fn a_viewport_confines_drawing_to_its_rectangle() {
    let mut d = CpuDevice::new().with_ambient(1.0);
    let (mut color, _) = targets(&mut d);
    d.clear(&mut color, ClearValue::BLACK).unwrap();

    let white = [255, 255, 255, 255];
    let vertices = [
        vertex(Vec3::new(-1.0, -1.0, 0.0), white),
        vertex(Vec3::new(1.0, -1.0, 0.0), white),
        vertex(Vec3::new(1.0, 1.0, 0.0), white),
        vertex(Vec3::new(-1.0, 1.0, 0.0), white),
    ];
    d.draw_indexed(
        &mut color,
        None,
        &DrawCall {
            vertices: &vertices,
            indices: &[0, 1, 2, 0, 2, 3],
            viewport: Viewport {
                rect: mua_rhi::Rect { x: 16, y: 16, width: 32, height: 32 },
                min_depth: 0.0,
                max_depth: 1.0,
            },
            cull: CullMode::None,
        },
        &ortho_camera(),
    )
    .unwrap();

    assert_eq!(color.texel(32, 32), Some(white), "inside the viewport should be drawn");
    assert_eq!(color.texel(4, 4), Some([0, 0, 0, 255]), "outside the viewport must be untouched");
    assert_eq!(color.texel(60, 60), Some([0, 0, 0, 255]));
    let covered = count_non_background(&color, [0, 0, 0, 255]);
    assert_eq!(covered, 32 * 32, "exactly the viewport area should be covered, got {covered}");
}

#[test]
fn geometry_behind_the_camera_does_not_wrap_around() {
    // Without the near-plane check this produces garbage on screen rather than
    // nothing, which is the classic symptom of a missing w <= 0 test.
    let mut d = CpuDevice::new().with_ambient(1.0);
    let (mut color, _) = targets(&mut d);
    d.clear(&mut color, ClearValue::BLACK).unwrap();

    let camera = Mat4::perspective_rh(std::f32::consts::FRAC_PI_2, 1.0, 0.1, 100.0)
        .mul_mat4(&Mat4::look_at_rh(Vec3::new(0.0, 0.0, 2.0), Vec3::ZERO, Vec3::Y));

    let white = [255, 255, 255, 255];
    // Entirely behind the camera.
    let vertices = [
        vertex(Vec3::new(-1.0, -1.0, 10.0), white),
        vertex(Vec3::new(1.0, -1.0, 10.0), white),
        vertex(Vec3::new(0.0, 1.0, 10.0), white),
    ];
    d.draw_indexed(
        &mut color,
        None,
        &DrawCall {
            vertices: &vertices,
            indices: &[0, 1, 2],
            viewport: Viewport::full(W, H),
            cull: CullMode::None,
        },
        &camera,
    )
    .unwrap();

    assert_eq!(
        count_non_background(&color, [0, 0, 0, 255]),
        0,
        "geometry behind the camera must not appear"
    );
}

#[test]
fn a_rotated_cube_renders_and_is_depth_sorted() {
    let (vertices, indices) = unit_cube();
    let mut d = CpuDevice::new();
    let (mut color, mut depth) = targets(&mut d);
    d.clear(&mut color, ClearValue::Color { r: 0.05, g: 0.06, b: 0.09, a: 1.0 }).unwrap();
    d.clear(&mut depth, ClearValue::FAR).unwrap();

    let model = Mat4::from_quat(Quat::from_axis_angle(Vec3::new(0.4, 1.0, 0.2), 0.9));
    let view = Mat4::look_at_rh(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO, Vec3::Y);
    let proj = Mat4::perspective_rh(std::f32::consts::FRAC_PI_4, 1.0, 0.1, 100.0);
    let mvp = proj.mul_mat4(&view).mul_mat4(&model);

    d.draw_indexed(
        &mut color,
        Some(&mut depth),
        &DrawCall {
            vertices: &vertices,
            indices: &indices,
            viewport: Viewport::full(W, H),
            cull: CullMode::Back,
        },
        &mvp,
    )
    .unwrap();

    let bg = [13, 15, 23, 255];
    let covered = count_non_background(&color, bg);
    assert!(covered > 400, "the cube should cover a meaningful area, got {covered} pixels");
    assert!(covered < (W * H) as usize, "the cube should not fill the whole frame");

    // Back-face culling means at most 3 of 6 faces are visible, so at most 6 of
    // 12 triangles should have rasterized.
    assert!(
        d.triangles_rasterized() <= 6,
        "back faces were not culled: {} of {} triangles drew",
        d.triangles_rasterized(),
        d.triangles_submitted()
    );
    assert_eq!(d.triangles_submitted(), 12);

    // Shading must vary between faces, or normals are not reaching the shader.
    let shades: std::collections::HashSet<u8> = (0..H)
        .flat_map(|y| (0..W).map(move |x| (x, y)))
        .filter_map(|(x, y)| color.texel(x, y))
        .filter(|t| *t != bg)
        .map(|t| t[0])
        .collect();
    assert!(shades.len() > 1, "all visible faces are identically shaded; normals look ignored");
}

#[test]
fn rendering_is_deterministic() {
    let render = || {
        let mut d = CpuDevice::new();
        let (mut color, mut depth) = targets(&mut d);
        d.clear(&mut color, ClearValue::BLACK).unwrap();
        d.clear(&mut depth, ClearValue::FAR).unwrap();
        let v = [
            vertex(Vec3::new(-0.7, -0.7, 0.0), [200, 50, 50, 255]),
            vertex(Vec3::new(0.7, -0.5, 0.2), [50, 200, 50, 255]),
            vertex(Vec3::new(0.1, 0.8, -0.1), [50, 50, 200, 255]),
        ];
        d.draw_indexed(
            &mut color,
            Some(&mut depth),
            &DrawCall {
                vertices: &v,
                indices: &[0, 1, 2],
                viewport: Viewport::full(W, H),
                cull: CullMode::None,
            },
            &ortho_camera(),
        )
        .unwrap();
        d.read_texture(&color).unwrap()
    };
    assert_eq!(render(), render(), "the same scene must produce identical pixels");
}

#[test]
fn malformed_draw_calls_are_rejected_rather_than_corrupting_memory() {
    let mut d = CpuDevice::new();
    let (mut color, _) = targets(&mut d);
    let v = [vertex(Vec3::ZERO, [255; 4])];

    // Index count not a multiple of three.
    let e = d
        .draw_indexed(
            &mut color,
            None,
            &DrawCall {
                vertices: &v,
                indices: &[0, 0],
                viewport: Viewport::full(W, H),
                cull: CullMode::None,
            },
            &ortho_camera(),
        )
        .unwrap_err();
    assert!(e.to_string().contains("multiple of 3"), "{e}");

    // Index past the end of the vertex array.
    let e = d
        .draw_indexed(
            &mut color,
            None,
            &DrawCall {
                vertices: &v,
                indices: &[0, 1, 2],
                viewport: Viewport::full(W, H),
                cull: CullMode::None,
            },
            &ortho_camera(),
        )
        .unwrap_err();
    assert!(e.to_string().contains("out of bounds"), "{e}");
}

#[test]
fn mismatched_depth_and_color_targets_are_rejected() {
    let mut d = CpuDevice::new();
    let (mut color, _) = targets(&mut d);
    let mut small_depth = d
        .create_texture(&TextureDesc {
            label: "small-depth",
            width: 8,
            height: 8,
            format: TextureFormat::Depth32Float,
            usage: TextureUsage::RENDER_TARGET,
        })
        .unwrap();
    let v = [vertex(Vec3::ZERO, [255; 4])];
    let e = d
        .draw_indexed(
            &mut color,
            Some(&mut small_depth),
            &DrawCall {
                vertices: &v,
                indices: &[0, 0, 0],
                viewport: Viewport::full(W, H),
                cull: CullMode::None,
            },
            &ortho_camera(),
        )
        .unwrap_err();
    assert!(e.to_string().contains("must match"), "{e}");
}

// ---------------------------------------------------------------------------
// Texture sampling
// ---------------------------------------------------------------------------

/// A full-screen quad in NDC, with UVs covering the whole texture.
fn textured_quad() -> ([Vertex; 4], [u32; 6]) {
    let n = Vec3::Z;
    let white = [255, 255, 255, 255];
    (
        [
            Vertex {
                position: Vec3::new(-1.0, 1.0, 0.0),
                normal: n,
                uv: Vec2::new(0.0, 0.0),
                color: white,
            },
            Vertex {
                position: Vec3::new(1.0, 1.0, 0.0),
                normal: n,
                uv: Vec2::new(1.0, 0.0),
                color: white,
            },
            Vertex {
                position: Vec3::new(1.0, -1.0, 0.0),
                normal: n,
                uv: Vec2::new(1.0, 1.0),
                color: white,
            },
            Vertex {
                position: Vec3::new(-1.0, -1.0, 0.0),
                normal: n,
                uv: Vec2::new(0.0, 1.0),
                color: white,
            },
        ],
        [0, 1, 2, 0, 2, 3],
    )
}

fn sampled_texture(d: &mut CpuDevice, width: u32, height: u32, pixels: &[u8]) -> CpuTexture {
    let mut texture = d
        .create_texture(&TextureDesc {
            label: "sampled",
            width,
            height,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::COPY_DST,
        })
        .expect("create");
    d.upload_texture(&mut texture, pixels).expect("upload");
    texture
}

#[test]
fn a_sampled_texture_appears_in_the_output() {
    // Ambient 1.0 so the output is the texture exactly, which is what makes
    // the per-pixel checks below mean something.
    let mut d = CpuDevice::new().with_ambient(1.0);
    let (mut color, mut depth) = targets(&mut d);
    d.clear(&mut color, ClearValue::Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 }).unwrap();
    d.clear(&mut depth, ClearValue::FAR).unwrap();

    // A 2x2: red, green / blue, white.
    #[rustfmt::skip]
    let pixels: Vec<u8> = vec![
        255, 0, 0, 255,   0, 255, 0, 255,
        0, 0, 255, 255,   255, 255, 255, 255,
    ];
    let texture = sampled_texture(&mut d, 2, 2, &pixels);

    let (vertices, indices) = textured_quad();
    d.draw_indexed_textured(
        &mut color,
        Some(&mut depth),
        &DrawCall {
            vertices: &vertices,
            indices: &indices,
            viewport: Viewport::full(W, H),
            cull: CullMode::None,
        },
        &Mat4::IDENTITY,
        &texture,
    )
    .expect("draw");

    let at = |x: u32, y: u32| {
        let i = (y as usize * W as usize + x as usize) * 4;
        let d = color.data();
        [d[i], d[i + 1], d[i + 2], d[i + 3]]
    };
    // Sampled at the quadrant *centres*. With a 2x2 texture and wrapping
    // bilinear filtering, every other point on the quad is a blend of several
    // texels — the pure colours live at the texel centres, which is where
    // u = 0.25 and u = 0.75 land.
    let top_left = at(W / 4, H / 4);
    let top_right = at(3 * W / 4, H / 4);
    let bottom_left = at(W / 4, 3 * H / 4);
    assert!(top_left[0] > 200 && top_left[1] < 60, "top left should be red: {top_left:?}");
    assert!(top_right[1] > 200 && top_right[0] < 60, "top right should be green: {top_right:?}");
    assert!(
        bottom_left[2] > 200 && bottom_left[0] < 60,
        "bottom left should be blue: {bottom_left:?}"
    );
}

#[test]
fn sampling_is_bilinear_not_nearest() {
    // This backend is the oracle, and GL and Vulkan filter linearly by default.
    // An oracle that disagrees with every real backend by construction cannot
    // tell a filtering difference from a bug.
    //
    // Two texels, black and white: nearest gives exactly two colours across the
    // quad, bilinear gives a ramp.
    let mut d = CpuDevice::new().with_ambient(1.0);
    let (mut color, mut depth) = targets(&mut d);
    d.clear(&mut color, ClearValue::Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 }).unwrap();
    d.clear(&mut depth, ClearValue::FAR).unwrap();

    let pixels: Vec<u8> = vec![0, 0, 0, 255, 255, 255, 255, 255];
    let texture = sampled_texture(&mut d, 2, 1, &pixels);

    let (vertices, indices) = textured_quad();
    d.draw_indexed_textured(
        &mut color,
        Some(&mut depth),
        &DrawCall {
            vertices: &vertices,
            indices: &indices,
            viewport: Viewport::full(W, H),
            cull: CullMode::None,
        },
        &Mat4::IDENTITY,
        &texture,
    )
    .expect("draw");

    let row: Vec<u8> =
        (0..W).map(|x| color.data()[((H / 2) as usize * W as usize + x as usize) * 4]).collect();
    let distinct: std::collections::BTreeSet<u8> = row.iter().copied().collect();
    assert!(distinct.len() > 8, "a ramp, not two steps: {} distinct values", distinct.len());
    // The texel centres, at a quarter and three quarters across. Between them
    // the ramp is monotonic; outside them it wraps back towards the other
    // texel, which is what wrapping means.
    assert!(row[(W / 4) as usize] < 60, "the dark texel's centre: {}", row[(W / 4) as usize]);
    assert!(
        row[(3 * W / 4) as usize] > 195,
        "the light texel's centre: {}",
        row[(3 * W / 4) as usize]
    );
    let ramp = &row[(W / 4) as usize..=(3 * W / 4) as usize];
    assert!(ramp.windows(2).all(|w| w[1] >= w[0]), "the ramp should not go backwards");
}

#[test]
fn uvs_outside_the_unit_range_wrap() {
    // glTF's default sampler repeats, and a tiling texture needs it. Clamping
    // instead would smear the edge texel across the surface.
    let mut d = CpuDevice::new().with_ambient(1.0);
    let (mut color, mut depth) = targets(&mut d);
    d.clear(&mut color, ClearValue::Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 }).unwrap();
    d.clear(&mut depth, ClearValue::FAR).unwrap();

    #[rustfmt::skip]
    let pixels: Vec<u8> = vec![
        255, 0, 0, 255,   0, 255, 0, 255,
        0, 255, 0, 255,   255, 0, 0, 255,
    ];
    let texture = sampled_texture(&mut d, 2, 2, &pixels);

    let (mut vertices, indices) = textured_quad();
    // Four tiles across, and negative on one axis — which is where a cast to
    // an unsigned index instead of a Euclidean remainder reads out of bounds
    // or wraps to the wrong side.
    for v in &mut vertices {
        v.uv = Vec2::new(v.uv.x * 4.0 - 2.0, v.uv.y * 4.0 - 2.0);
    }
    d.draw_indexed_textured(
        &mut color,
        Some(&mut depth),
        &DrawCall {
            vertices: &vertices,
            indices: &indices,
            viewport: Viewport::full(W, H),
            cull: CullMode::None,
        },
        &Mat4::IDENTITY,
        &texture,
    )
    .expect("draw");

    // Four tiles across means the dominant channel should swing back and forth
    // several times. Counting *pure* colours would count almost nothing, since
    // bilinear filtering blends everywhere except the texel centres — so this
    // counts which channel leads, and how often that changes.
    // Row 36, not the middle: the UVs span -2..2 over 64 pixels, so v at the
    // middle row is exactly a texel *boundary* and every pixel there is a blend
    // of both rows. Row 36 is a texel centre, where the colours are pure.
    let row: Vec<[u8; 4]> = (0..W)
        .map(|x| {
            let i = (36_usize * W as usize + x as usize) * 4;
            let d = color.data();
            [d[i], d[i + 1], d[i + 2], d[i + 3]]
        })
        .collect();
    let leading: Vec<bool> = row.iter().map(|p| p[0] > p[1]).collect();
    let swings = leading.windows(2).filter(|w| w[0] != w[1]).count();
    assert!(swings >= 6, "the texture should tile several times: {swings} swings");
    assert!(row.iter().any(|p| p[0] > 200), "red should reach full somewhere");
    assert!(row.iter().any(|p| p[1] > 200), "green should reach full somewhere");
}

#[test]
fn an_untextured_draw_still_works_on_a_backend_that_can_sample() {
    // Passing no texture must not change anything about the untextured path.
    let mut d = CpuDevice::new().with_ambient(1.0);
    let (mut color, mut depth) = targets(&mut d);
    d.clear(&mut color, ClearValue::Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 }).unwrap();
    d.clear(&mut depth, ClearValue::FAR).unwrap();

    let (mut vertices, indices) = textured_quad();
    for v in &mut vertices {
        v.color = [10, 200, 30, 255];
    }
    d.draw_indexed(
        &mut color,
        Some(&mut depth),
        &DrawCall {
            vertices: &vertices,
            indices: &indices,
            viewport: Viewport::full(W, H),
            cull: CullMode::None,
        },
        &Mat4::IDENTITY,
    )
    .expect("draw");

    let i = ((H / 2) as usize * W as usize + (W / 2) as usize) * 4;
    assert_eq!(&color.data()[i..i + 3], &[10, 200, 30]);
}

#[test]
fn uploading_the_wrong_number_of_bytes_is_refused() {
    let mut d = CpuDevice::new();
    let mut texture = d
        .create_texture(&TextureDesc {
            label: "sampled",
            width: 2,
            height: 2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::COPY_DST,
        })
        .expect("create");
    assert!(d.upload_texture(&mut texture, &[0; 15]).is_err(), "too few");
    assert!(d.upload_texture(&mut texture, &[0; 17]).is_err(), "too many");
    assert!(d.upload_texture(&mut texture, &[0; 16]).is_ok());
}

#[test]
fn sampling_a_depth_texture_is_refused() {
    // Reading depth as colour would produce a plausible-looking image from
    // reinterpreted float bits, which is worse than an error.
    let mut d = CpuDevice::new();
    let (mut color, mut depth_target) = targets(&mut d);
    let depth_as_source = d
        .create_texture(&TextureDesc {
            label: "depth-source",
            width: 2,
            height: 2,
            format: TextureFormat::Depth32Float,
            usage: TextureUsage::COPY_DST,
        })
        .expect("create");

    let (vertices, indices) = textured_quad();
    let result = d.draw_indexed_textured(
        &mut color,
        Some(&mut depth_target),
        &DrawCall {
            vertices: &vertices,
            indices: &indices,
            viewport: Viewport::full(W, H),
            cull: CullMode::None,
        },
        &Mat4::IDENTITY,
        &depth_as_source,
    );
    assert!(result.is_err(), "a depth texture is not a colour source");
}

#[test]
fn the_backend_says_it_can_sample() {
    // And the null backend says it cannot, which is what lets a caller draw
    // untextured on purpose rather than discovering a black model.
    assert!(CpuDevice::new().capabilities().texture_sampling);
}

#[test]
fn nearest_filtering_keeps_pixel_art_sharp() {
    // A 16x16 sprite filtered linearly is a blur, and no amount of art
    // direction fixes it. Nearest must produce *exactly* the texture's colours
    // and no blend of them.
    let mut d = CpuDevice::new().with_ambient(1.0);
    let (mut color, mut depth) = targets(&mut d);
    d.clear(&mut color, ClearValue::Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 }).unwrap();
    d.clear(&mut depth, ClearValue::FAR).unwrap();

    #[rustfmt::skip]
    let pixels: Vec<u8> = vec![
        10, 20, 30, 255,   200, 210, 220, 255,
        200, 210, 220, 255,  10, 20, 30, 255,
    ];
    let mut texture = sampled_texture(&mut d, 2, 2, &pixels);
    d.set_texture_filter(&mut texture, mua_rhi::TextureFilter::Nearest).expect("filter");

    let (vertices, indices) = textured_quad();
    d.draw_indexed_textured(
        &mut color,
        Some(&mut depth),
        &DrawCall {
            vertices: &vertices,
            indices: &indices,
            viewport: Viewport::full(W, H),
            cull: CullMode::None,
        },
        &Mat4::IDENTITY,
        &texture,
    )
    .expect("draw");

    let drawn: std::collections::BTreeSet<[u8; 3]> = (0..W * H)
        .map(|i| {
            let o = i as usize * 4;
            let d = color.data();
            [d[o], d[o + 1], d[o + 2]]
        })
        .collect();
    assert_eq!(
        drawn.len(),
        2,
        "nearest filtering must give exactly the texture's two colours, got {drawn:?}"
    );
    assert!(drawn.contains(&[10, 20, 30]) && drawn.contains(&[200, 210, 220]));
}
