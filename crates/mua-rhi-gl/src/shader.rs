// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! The backend's built-in shader program.
//!
//! The shading model here is **deliberately identical** to the software
//! rasterizer's: Lambertian diffuse from one directional light, plus an ambient
//! term, modulating an interpolated vertex colour. That is what makes the CPU
//! backend usable as a correctness oracle — if the two disagree, one of them is
//! wrong, and the test says which.

/// Vertex stage.
///
/// One conversion happens here, because it is GL's convention and no other
/// backend shares it:
///
/// **Depth range.** The engine works in `[0, 1]` depth, matching Vulkan, D3D12
/// and Metal. GL's clip space is `[-1, 1]`, so `z` is remapped at the end of
/// the vertex stage. `glClipControl` would do this natively but is 4.5, and the
/// engine targets 4.3.
///
/// **Y orientation is deliberately *not* handled here.** GL's NDC and window
/// space are both y-up, so clip space needs no flip; what differs is only that
/// `glReadPixels` returns rows bottom-up. That is corrected once, on readback.
/// An earlier revision flipped here *as well*, which cancelled out — the image
/// came back vertically mirrored, and the parity test against the software
/// rasterizer caught it as centroids 7.8 pixels apart.
pub const VERTEX_SRC: &str = r"#version 430 core

layout(location = 0) in vec3 a_position;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec2 a_uv;
layout(location = 3) in vec4 a_color;

layout(location = 0) uniform mat4 u_mvp;

out vec3 v_normal;
out vec4 v_color;
out vec2 v_uv;

void main() {
    v_normal = a_normal;
    v_color  = a_color;
    v_uv     = a_uv;

    vec4 clip = u_mvp * vec4(a_position, 1.0);

    // Engine depth is [0, 1]; GL clip depth is [-1, 1].
    clip.z = clip.z * 2.0 - clip.w;

    gl_Position = clip;
}
";

/// Fragment stage. Mirrors `mua_rhi_cpu`'s shading exactly.
pub const FRAGMENT_SRC: &str = r"#version 430 core

in vec3 v_normal;
in vec4 v_color;
in vec2 v_uv;

layout(location = 1) uniform vec3  u_light;    // direction light TRAVELS, unit
layout(location = 2) uniform float u_ambient;
layout(location = 3) uniform sampler2D u_texture;
layout(location = 4) uniform int   u_textured; // 0 or 1
layout(location = 5) uniform vec4  u_base_color; // material factor, white by default

out vec4 o_color;

void main() {
    vec3  n       = normalize(v_normal);
    // Incident vector is the negation of the travel direction.
    float lambert = max(dot(n, -u_light), 0.0);
    float shade   = clamp(u_ambient + (1.0 - u_ambient) * lambert, 0.0, 1.0);

    // The texture modulates the vertex colour rather than replacing it, which
    // is what glTF's base-colour factor and base-colour texture mean together.
    // Matching `mua_rhi_cpu` exactly is what keeps the parity test meaningful.
    vec4 texel = u_textured != 0 ? texture(u_texture, v_uv) : vec4(1.0);

    // Three things multiply: the vertex colour, the material's base-colour
    // factor, and its texture. That is what glTF means by the two base-colour
    // fields, and a material that tints shared geometry needs the factor to be
    // here rather than baked into the vertices.
    vec4 base = v_color * u_base_color;

    o_color = vec4(base.rgb * texel.rgb * shade, base.a * texel.a);
}
";
