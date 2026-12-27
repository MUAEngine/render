// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad
//
// Fragment stage. Byte-for-byte the same lighting model as the GL backend and
// the software rasterizer, which is what makes cross-backend parity testable.

#version 450

layout(location = 0) in vec3 v_normal;
layout(location = 1) in vec4 v_color;

layout(push_constant) uniform Push {
    mat4  mvp;
    vec4  light;    // xyz = direction light travels, w = ambient
} push;

layout(location = 0) out vec4 o_color;

void main() {
    vec3  n       = normalize(v_normal);
    float lambert = max(dot(n, -push.light.xyz), 0.0);
    float shade   = clamp(push.light.w + (1.0 - push.light.w) * lambert, 0.0, 1.0);
    o_color       = vec4(v_color.rgb * shade, v_color.a);
}
