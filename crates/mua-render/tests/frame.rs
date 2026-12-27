// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Frame-graph driven rendering, end to end.
//!
//! These run on the software rasterizer, so they assert on **actual pixels** —
//! which is the only way to tell that the graph's ordering, culling and
//! aliasing produce a correct image rather than merely a plausible schedule.

use mua_math::{Mat4, Vec2, Vec3};
use mua_render::Renderer;
use mua_rhi::{ClearValue, CullMode, TextureFormat, Vertex};
use mua_rhi_cpu::CpuDevice;
use mua_rhi_null::NullDevice;

const W: u32 = 64;
const H: u32 = 64;

fn quad(color: [u8; 4], z: f32) -> (Vec<Vertex>, Vec<u32>) {
    let v = vec![
        Vertex { position: Vec3::new(-0.8, -0.8, z), normal: Vec3::Z, uv: Vec2::ZERO, color },
        Vertex { position: Vec3::new(0.8, -0.8, z), normal: Vec3::Z, uv: Vec2::ZERO, color },
        Vertex { position: Vec3::new(0.8, 0.8, z), normal: Vec3::Z, uv: Vec2::ZERO, color },
        Vertex { position: Vec3::new(-0.8, 0.8, z), normal: Vec3::Z, uv: Vec2::ZERO, color },
    ];
    (v, vec![0, 1, 2, 0, 2, 3])
}

fn camera() -> Mat4 {
    Mat4::orthographic_rh(-1.0, 1.0, -1.0, 1.0, 0.1, 10.0).mul_mat4(&Mat4::look_at_rh(
        Vec3::new(0.0, 0.0, 2.0),
        Vec3::ZERO,
        Vec3::Y,
    ))
}

#[test]
fn a_declared_frame_actually_renders() {
    let mut r = Renderer::new(CpuDevice::new().with_ambient(1.0));
    let mut frame = r.begin_frame(W, H);

    let color = frame.create_texture("color", W, H, TextureFormat::Rgba8Unorm);
    frame.add_pass("clear").writes(color).clear(ClearValue::BLACK);

    let (v, i) = quad([255, 0, 0, 255], 0.0);
    frame.add_pass("quad").reads(color).writes(color).draw(v, i, camera(), CullMode::None);

    // A clear then a draw to the same target: the draw must run second, and
    // the graph has to derive that from the declarations alone.
    let stats = r.execute(frame, &[color]).expect("render");
    assert_eq!(stats.passes_executed, 2);

    let px = r.read_texture(color).expect("readback");
    let centre = {
        let idx = ((H / 2) as usize * W as usize + (W / 2) as usize) * 4;
        [px[idx], px[idx + 1], px[idx + 2], px[idx + 3]]
    };
    assert_eq!(centre, [255, 0, 0, 255], "the quad did not reach the target");
}

#[test]
fn a_pass_nothing_consumes_never_touches_the_device() {
    // The whole point of declaring instead of calling: an unused pass costs
    // nothing, with no `if` at the call site.
    let mut r = Renderer::new(NullDevice::new());
    let mut frame = r.begin_frame(W, H);

    let color = frame.create_texture("color", W, H, TextureFormat::Rgba8Unorm);
    let overlay = frame.create_texture("debug-overlay", W, H, TextureFormat::Rgba8Unorm);

    frame.add_pass("main").writes(color).clear(ClearValue::BLACK);
    let (v, i) = quad([255, 255, 255, 255], 0.0);
    frame.add_pass("overlay").writes(overlay).draw(v, i, camera(), CullMode::None);

    let stats = r.execute(frame, &[color]).expect("render");
    assert_eq!(stats.passes_executed, 1);
    assert_eq!(stats.passes_culled, 1);
    assert_eq!(stats.triangles, 0, "the culled pass must not have submitted anything");
    // And its texture is never allocated either.
    assert_eq!(stats.textures_allocated, 1, "a culled branch should cost no memory");
    assert_eq!(r.device().stats().draw_calls, 0);
}

#[test]
fn passes_are_ordered_by_their_dependencies_not_declaration() {
    let mut r = Renderer::new(CpuDevice::new().with_ambient(1.0));
    let mut frame = r.begin_frame(W, H);
    let color = frame.create_texture("color", W, H, TextureFormat::Rgba8Unorm);

    // Declared consumer-first. If the graph used declaration order, the clear
    // would wipe the quad and the centre would be black.
    let (v, i) = quad([0, 255, 0, 255], 0.0);
    frame.add_pass("quad").reads(color).writes(color).draw(v, i, camera(), CullMode::None);
    frame.add_pass("clear").writes(color).clear(ClearValue::BLACK);

    r.execute(frame, &[color]).expect("render");
    let px = r.read_texture(color).expect("readback");
    let idx = ((H / 2) as usize * W as usize + (W / 2) as usize) * 4;
    assert_eq!(
        [px[idx], px[idx + 1], px[idx + 2], px[idx + 3]],
        [0, 255, 0, 255],
        "declaration order won over dependency order"
    );
}

#[test]
fn depth_testing_works_through_the_graph() {
    let mut r = Renderer::new(CpuDevice::new().with_ambient(1.0));
    let mut frame = r.begin_frame(W, H);
    let color = frame.create_texture("color", W, H, TextureFormat::Rgba8Unorm);
    let depth = frame.create_texture("depth", W, H, TextureFormat::Depth32Float);

    frame.add_pass("clear-color").writes(color).clear(ClearValue::BLACK);
    frame.add_pass("clear-depth").writes(depth).clear(ClearValue::FAR);

    let (near_v, near_i) = quad([0, 0, 255, 255], 0.5);
    frame.add_pass("near").reads(color).writes(color).depth(depth).draw(
        near_v,
        near_i,
        camera(),
        CullMode::None,
    );

    let (far_v, far_i) = quad([255, 0, 0, 255], -0.5);
    frame.add_pass("far").reads(color).writes(color).depth(depth).draw(
        far_v,
        far_i,
        camera(),
        CullMode::None,
    );

    r.execute(frame, &[color]).expect("render");
    let px = r.read_texture(color).expect("readback");
    let idx = ((H / 2) as usize * W as usize + (W / 2) as usize) * 4;
    let centre = [px[idx], px[idx + 1], px[idx + 2], px[idx + 3]];
    assert!(centre[2] > centre[0], "the nearer surface should survive: {centre:?}");
}

#[test]
fn transient_textures_with_disjoint_lifetimes_share_memory() {
    let mut r = Renderer::new(NullDevice::new());
    let mut frame = r.begin_frame(512, 512);

    let early = frame.create_texture("early", 512, 512, TextureFormat::Rgba8Unorm);
    let mid = frame.create_texture("mid", 512, 512, TextureFormat::Rgba8Unorm);
    let late = frame.create_texture("late", 512, 512, TextureFormat::Rgba8Unorm);

    frame.add_pass("p0").writes(early).clear(ClearValue::BLACK);
    frame.add_pass("p1").reads(early).writes(mid).clear(ClearValue::BLACK);
    frame.add_pass("p2").reads(mid).writes(late).clear(ClearValue::BLACK);

    let stats = r.execute(frame, &[late]).expect("render");
    assert_eq!(stats.passes_executed, 3);
    assert_eq!(stats.textures_allocated, 3);
    assert!(
        stats.memory_slots < 3,
        "three targets with disjoint lifetimes should share: {} slots",
        stats.memory_slots
    );
}

#[test]
fn a_contradictory_frame_is_rejected_before_touching_the_device() {
    let mut r = Renderer::new(NullDevice::new());
    let mut frame = r.begin_frame(W, H);
    let a = frame.create_texture("a", W, H, TextureFormat::Rgba8Unorm);

    // Two plain writers: the result would depend on an order the graph is
    // free to choose.
    frame.add_pass("first").writes(a).clear(ClearValue::BLACK);
    frame.add_pass("second").writes(a).clear(ClearValue::BLACK);

    let err = r.execute(frame, &[a]).unwrap_err();
    assert!(err.to_string().contains("written by more than one"), "{err}");
    assert_eq!(r.device().stats().draw_calls, 0, "nothing should have reached the device");
}

#[test]
fn reading_a_texture_the_frame_did_not_produce_is_an_error() {
    let mut r = Renderer::new(CpuDevice::new());
    let mut frame = r.begin_frame(W, H);
    let color = frame.create_texture("color", W, H, TextureFormat::Rgba8Unorm);
    let unused = frame.create_texture("unused", W, H, TextureFormat::Rgba8Unorm);
    frame.add_pass("clear").writes(color).clear(ClearValue::BLACK);

    r.execute(frame, &[color]).expect("render");
    assert!(r.read_texture(color).is_ok());
    // `unused` was culled, so it was never allocated. Asking for it is a
    // mistake worth reporting rather than silently returning nothing.
    assert!(r.read_texture(unused).is_err());
}

#[test]
fn an_empty_frame_renders_nothing_without_complaint() {
    let mut r = Renderer::new(NullDevice::new());
    let frame = r.begin_frame(W, H);
    let stats = r.execute(frame, &[]).expect("render");
    assert_eq!(stats.passes_executed, 0);
    assert_eq!(stats.textures_allocated, 0);
}

#[test]
fn the_same_frame_renders_identically_twice() {
    let render = || {
        let mut r = Renderer::new(CpuDevice::new().with_ambient(1.0));
        let mut frame = r.begin_frame(W, H);
        let color = frame.create_texture("color", W, H, TextureFormat::Rgba8Unorm);
        frame.add_pass("clear").writes(color).clear(ClearValue::BLACK);
        let (v, i) = quad([200, 100, 50, 255], 0.0);
        frame.add_pass("quad").reads(color).writes(color).draw(v, i, camera(), CullMode::None);
        r.execute(frame, &[color]).unwrap();
        r.read_texture(color).unwrap()
    };
    assert_eq!(render(), render());
}

#[test]
fn an_imported_texture_is_never_culled() {
    // A swapchain image is produced outside the frame, so the graph must not
    // assume it owns it.
    let mut r = Renderer::new(NullDevice::new());
    let mut frame = r.begin_frame(W, H);
    let swapchain = frame.import_texture("swapchain", W, H, TextureFormat::Rgba8Unorm);
    frame.add_pass("present").writes(swapchain).clear(ClearValue::BLACK);

    let stats = r.execute(frame, &[swapchain]).expect("render");
    assert_eq!(stats.passes_executed, 1);
    assert_eq!(stats.memory_slots, 0, "the graph does not own an imported texture");
}
