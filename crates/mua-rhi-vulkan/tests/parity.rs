// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Vulkan-against-oracle parity.
//!
//! The machine these were written on has **no `VK_LAYER_KHRONOS_validation`**,
//! so Vulkan API misuse is silent — no error, no message, just wrong output or
//! nothing at all. Comparing against the software rasterizer is therefore not
//! a nicety here, it is the only check there is.
//!
//! Skips rather than fails when there is no Vulkan device.

use mua_math::{Mat4, Quat, Vec2, Vec3};
use mua_rhi::{
    ClearValue, CullMode, Device, DrawCall, TextureDesc, TextureFormat, TextureUsage, Vertex,
    Viewport,
};
use mua_rhi_cpu::CpuDevice;
use mua_rhi_vulkan::VulkanDevice;

const W: u32 = 128;
const H: u32 = 128;
const BG: [f32; 4] = [0.05, 0.06, 0.09, 1.0];
const LIGHT: [f32; 3] = [-0.4, -1.0, -0.6];
const AMBIENT: f32 = 0.3;

fn bg_u8() -> [u8; 4] {
    [(BG[0] * 255.0 + 0.5) as u8, (BG[1] * 255.0 + 0.5) as u8, (BG[2] * 255.0 + 0.5) as u8, 255]
}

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

fn render<D: Device>(d: &mut D, v: &[Vertex], i: &[u32], cull: CullMode) -> Vec<u8> {
    let mut color = d
        .create_texture(&TextureDesc {
            label: "parity-color",
            width: W,
            height: H,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC,
        })
        .expect("colour target");
    let mut depth = d
        .create_texture(&TextureDesc {
            label: "parity-depth",
            width: W,
            height: H,
            format: TextureFormat::Depth32Float,
            usage: TextureUsage::RENDER_TARGET,
        })
        .expect("depth target");
    d.clear(&mut color, ClearValue::Color { r: BG[0], g: BG[1], b: BG[2], a: BG[3] })
        .expect("clear colour");
    d.clear(&mut depth, ClearValue::FAR).expect("clear depth");
    d.draw_indexed(
        &mut color,
        Some(&mut depth),
        &DrawCall { vertices: v, indices: i, viewport: Viewport::full(W, H), cull },
        &mvp(),
    )
    .expect("draw");
    d.finish_blocking().expect("finish");
    d.read_texture(&color).expect("readback")
}

fn coverage(px: &[u8]) -> usize {
    let bg = bg_u8();
    px.chunks_exact(4).filter(|p| p != &bg).count()
}

fn centroid(px: &[u8]) -> Option<(f64, f64)> {
    let bg = bg_u8();
    let (mut sx, mut sy, mut n) = (0.0_f64, 0.0_f64, 0_u64);
    for y in 0..H {
        for x in 0..W {
            let i = (y as usize * W as usize + x as usize) * 4;
            if px[i..i + 4] != bg {
                sx += f64::from(x);
                sy += f64::from(y);
                n += 1;
            }
        }
    }
    (n > 0).then(|| (sx / n as f64, sy / n as f64))
}

fn mean_abs_diff(a: &[u8], b: &[u8]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| u64::from(x.abs_diff(*y))).sum::<u64>() as f64
        / a.len() as f64
}

fn vulkan() -> Option<VulkanDevice> {
    match VulkanDevice::new() {
        Ok(d) => {
            eprintln!("{}", d.describe());
            Some(d.with_light(LIGHT).with_ambient(AMBIENT))
        }
        Err(e) => {
            eprintln!("skipping: {e}");
            None
        }
    }
}

#[test]
fn vulkan_clears_to_the_requested_colour() {
    // The simplest possible check, and the first to fail if image layouts or
    // barriers are wrong.
    let Some(mut vk) = vulkan() else { return };
    let mut color = vk
        .create_texture(&TextureDesc {
            label: "clear-test",
            width: 32,
            height: 32,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC,
        })
        .unwrap();
    vk.clear(&mut color, ClearValue::Color { r: 1.0, g: 0.0, b: 0.0, a: 1.0 }).unwrap();
    vk.finish_blocking().unwrap();
    let px = vk.read_texture(&color).unwrap();
    assert_eq!(px.len(), 32 * 32 * 4);
    assert_eq!(&px[0..4], &[255, 0, 0, 255], "the clear did not reach the image");
    assert!(px.chunks_exact(4).all(|p| p == [255, 0, 0, 255]), "the clear was partial");
}

#[test]
fn vulkan_renders_the_same_image_as_the_software_oracle() {
    let Some(mut vk) = vulkan() else { return };
    let mut cpu =
        CpuDevice::new().with_light(Vec3::new(LIGHT[0], LIGHT[1], LIGHT[2])).with_ambient(AMBIENT);

    let (vertices, indices) = cube();
    let vk_px = render(&mut vk, &vertices, &indices, CullMode::Back);
    let cpu_px = render(&mut cpu, &vertices, &indices, CullMode::Back);

    let (vk_cov, cpu_cov) = (coverage(&vk_px), coverage(&cpu_px));
    assert!(vk_cov > 300, "Vulkan drew almost nothing: {vk_cov} pixels");

    let ratio = vk_cov as f64 / cpu_cov as f64;
    assert!(
        (0.93..1.07).contains(&ratio),
        "coverage differs: vulkan {vk_cov}, cpu {cpu_cov} (ratio {ratio:.3})"
    );

    let (vx, vy) = centroid(&vk_px).expect("vulkan centroid");
    let (cx, cy) = centroid(&cpu_px).expect("cpu centroid");
    assert!(
        (vx - cx).abs() < 2.5 && (vy - cy).abs() < 2.5,
        "centroids disagree: vulkan ({vx:.1}, {vy:.1}) vs cpu ({cx:.1}, {cy:.1}) — \
         a Y flip, a depth-range error or a transposed matrix would look like this"
    );

    let diff = mean_abs_diff(&vk_px, &cpu_px);
    eprintln!("vulkan vs cpu: coverage {vk_cov}/{cpu_cov}, mean diff {diff:.2}/255");
    assert!(diff < 14.0, "images differ too much: mean abs diff {diff:.2}/255");
}

#[test]
fn vulkan_depth_testing_keeps_the_nearer_surface() {
    // Vulkan's clip depth is [0,1] where GL's is [-1,1]. If that were wrong,
    // this is where it shows.
    let Some(mut vk) = vulkan() else { return };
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

    let mut color = vk
        .create_texture(&TextureDesc {
            label: "depth-color",
            width: W,
            height: H,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC,
        })
        .unwrap();
    let mut depth = vk
        .create_texture(&TextureDesc {
            label: "depth-depth",
            width: W,
            height: H,
            format: TextureFormat::Depth32Float,
            usage: TextureUsage::RENDER_TARGET,
        })
        .unwrap();
    vk.clear(&mut color, ClearValue::Color { r: BG[0], g: BG[1], b: BG[2], a: BG[3] }).unwrap();
    vk.clear(&mut depth, ClearValue::FAR).unwrap();

    for v in [quad(0.5, [0, 0, 255, 255]), quad(-0.5, [255, 0, 0, 255])] {
        vk.draw_indexed(
            &mut color,
            Some(&mut depth),
            &DrawCall {
                vertices: &v,
                indices: &indices,
                viewport: Viewport::full(W, H),
                cull: CullMode::None,
            },
            &mvp(),
        )
        .unwrap();
    }
    vk.finish_blocking().unwrap();
    let px = vk.read_texture(&color).unwrap();
    let i = ((H / 2) as usize * W as usize + (W / 2) as usize) * 4;
    let centre = [px[i], px[i + 1], px[i + 2], px[i + 3]];
    assert!(centre[2] > centre[0], "the nearer (blue) surface should survive; got {centre:?}");
}

#[test]
fn vulkan_rejects_malformed_draws() {
    let Some(mut vk) = vulkan() else { return };
    let mut color = vk
        .create_texture(&TextureDesc {
            label: "c",
            width: 32,
            height: 32,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC,
        })
        .unwrap();
    let v = [Vertex::default()];

    let e = vk
        .draw_indexed(
            &mut color,
            None,
            &DrawCall {
                vertices: &v,
                indices: &[0, 0],
                viewport: Viewport::full(32, 32),
                cull: CullMode::None,
            },
            &Mat4::IDENTITY,
        )
        .unwrap_err();
    assert!(e.to_string().contains("multiple of 3"), "{e}");

    let e = vk
        .draw_indexed(
            &mut color,
            None,
            &DrawCall {
                vertices: &v,
                indices: &[0, 9, 7],
                viewport: Viewport::full(32, 32),
                cull: CullMode::None,
            },
            &Mat4::IDENTITY,
        )
        .unwrap_err();
    assert!(e.to_string().contains("out of bounds"), "{e}");
}

#[test]
fn the_pipeline_cache_does_not_grow_per_draw() {
    // A pipeline per draw costs hundreds of microseconds each. If the cache
    // key is wrong, this is where it shows.
    let Some(mut vk) = vulkan() else { return };
    let (vertices, indices) = cube();
    for _ in 0..5 {
        let _ = render(&mut vk, &vertices, &indices, CullMode::Back);
    }
    assert_eq!(vk.pipeline_count(), 1, "one configuration should build one pipeline");
}

#[test]
fn vulkan_is_deterministic() {
    let Some(mut vk) = vulkan() else { return };
    let (vertices, indices) = cube();
    let a = render(&mut vk, &vertices, &indices, CullMode::Back);
    let b = render(&mut vk, &vertices, &indices, CullMode::Back);
    assert_eq!(a, b, "the same scene must render identically twice");
}
