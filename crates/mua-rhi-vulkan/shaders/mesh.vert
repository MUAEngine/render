// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad
//
// Vertex stage. Deliberately the same calculation as the GL backend's, so the
// two can be compared pixel for pixel.
//
// Unlike GL, Vulkan's clip depth is already [0, 1] and its framebuffer origin
// is top-left — both matching the engine's convention. So this shader does NO
// conversion, where the GL one remaps z. That difference is the whole reason
// the engine picked Vulkan's convention as its own.

#version 450

layout(location = 0) in vec3 a_position;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec2 a_uv;
layout(location = 3) in vec4 a_color;

layout(push_constant) uniform Push {
    mat4  mvp;
    vec4  light;    // xyz = direction light travels, w = ambient
} push;

layout(location = 0) out vec3 v_normal;
layout(location = 1) out vec4 v_color;

void main() {
    v_normal    = a_normal;
    v_color     = a_color;
    gl_Position = push.mvp * vec4(a_position, 1.0);
}
