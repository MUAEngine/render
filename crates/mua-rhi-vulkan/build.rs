//! Build script: compiles the GLSL shaders to SPIR-V.
//!
//! SPDX-License-Identifier: MIT
//! Copyright (c) 2026 Maifee Ul Asad
//!
//! Author: Maifee Ul Asad
//!
//! Uses `naga` rather than `glslc` or `shaderc`. That is a deliberate choice,
//! not a fallback: `naga` is pure Rust, so building this crate needs no
//! Vulkan SDK, no `shaderc` build from source, and no system package at all.
//! Anyone who can run `cargo build` can build the Vulkan backend.
//!
//! Compiling at build time rather than checking in `.spv` blobs keeps the GLSL
//! as the single source of truth — a checked-in binary that drifts from its
//! source is a bug nobody can see in a diff.

use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=shaders/mesh.vert");
    println!("cargo:rerun-if-changed=shaders/mesh.frag");

    let out = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR is set by cargo"));
    compile("shaders/mesh.vert", naga::ShaderStage::Vertex, &out.join("mesh.vert.spv"));
    compile("shaders/mesh.frag", naga::ShaderStage::Fragment, &out.join("mesh.frag.spv"));
}

fn compile(src: &str, stage: naga::ShaderStage, dst: &PathBuf) {
    let source =
        std::fs::read_to_string(src).unwrap_or_else(|e| panic!("could not read {src}: {e}"));

    let mut parser = naga::front::glsl::Frontend::default();
    let options = naga::front::glsl::Options { stage, defines: naga::FastHashMap::default() };
    let module =
        parser.parse(&options, &source).unwrap_or_else(|e| panic!("{src} failed to parse:\n{e:?}"));

    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    let info =
        validator.validate(&module).unwrap_or_else(|e| panic!("{src} failed validation:\n{e:?}"));

    // Vulkan 1.2 targets SPIR-V 1.5.
    let spv_options =
        naga::back::spv::Options { lang_version: (1, 5), ..naga::back::spv::Options::default() };

    let pipeline =
        naga::back::spv::PipelineOptions { shader_stage: stage, entry_point: "main".to_owned() };
    let words = naga::back::spv::write_vec(&module, &info, &spv_options, Some(&pipeline))
        .unwrap_or_else(|e| panic!("{src} failed SPIR-V generation:\n{e:?}"));

    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    std::fs::write(dst, &bytes)
        .unwrap_or_else(|e| panic!("could not write {}: {e}", dst.display()));
}
