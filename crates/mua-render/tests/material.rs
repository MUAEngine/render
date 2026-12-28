// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Materials: what the table holds, and the order the batch draws in.
//!
//! Colours are compared exactly on purpose: these assert that a value survived
//! a round trip unchanged, not that two computed numbers are close.
#![allow(clippy::float_cmp)]

use mua_math::{Mat4, Vec2, Vec3};
use mua_render::{Material, MaterialBatch, MaterialId, Materials, TextureId};
use mua_rhi::Vertex;
use mua_rhi_cpu::CpuDevice;

fn vertex(x: f32) -> Vertex {
    Vertex {
        position: Vec3::new(x, 0.0, 0.0),
        normal: Vec3::Y,
        uv: Vec2::new(0.0, 0.0),
        color: [255; 4],
    }
}

/// One triangle's worth of geometry.
fn triangle() -> (Vec<Vertex>, Vec<u32>) {
    (vec![vertex(0.0), vertex(1.0), vertex(2.0)], vec![0, 1, 2])
}

#[test]
fn a_material_carries_its_colour_into_a_draw() {
    let mut materials = Materials::<CpuDevice>::new();
    let id = materials.add(Material::colored([0.5, 0.25, 0.125, 1.0]));
    assert_eq!(materials.params(id).base_color, [0.5, 0.25, 0.125, 1.0]);
}

#[test]
fn a_default_material_changes_nothing() {
    // The material a mesh gets when the file named none has to be invisible.
    let mut materials = Materials::<CpuDevice>::new();
    let id = materials.add(Material::default());
    assert!(materials.params(id).is_identity());
}

#[test]
fn an_unknown_material_draws_plainly_rather_than_vanishing() {
    // A reference that does not resolve should show the geometry, not drop it.
    let materials = Materials::<CpuDevice>::new();
    assert!(materials.params(MaterialId(7)).is_identity());
    assert!(materials.texture_of(MaterialId(7)).is_none());
    assert!(materials.is_empty());
}

#[test]
fn a_texture_is_uploaded_once_and_shared_by_every_material_that_names_it() {
    // Fifty crates sharing one material must not mean fifty uploads.
    let mut device = CpuDevice::new();
    let mut materials = Materials::<CpuDevice>::new();
    let texture = materials.add_texture(&mut device, "crate", 2, 2, &[255; 16]).expect("upload");

    for _ in 0..50 {
        materials.add(Material::default().with_texture(texture));
    }
    assert_eq!(materials.texture_count(), 1, "one image, one upload");
    assert_eq!(materials.len(), 50);
    assert!(materials.texture_of(MaterialId(49)).is_some());
}

#[test]
fn a_material_naming_a_texture_that_does_not_exist_binds_nothing() {
    let mut materials = Materials::<CpuDevice>::new();
    let id = materials.add(Material::default().with_texture(TextureId(3)));
    assert!(materials.texture_of(id).is_none(), "and does not panic");
}

#[test]
fn one_group_per_material_however_the_objects_were_pushed() {
    // The whole point: bind count follows the material count, not the object
    // count. Pushed interleaved, which is how a scene walk produces them.
    let (vertices, indices) = triangle();
    let mut batch = MaterialBatch::new();
    for i in 0..10 {
        let material = MaterialId(i % 2);
        batch.push(material, &vertices, &indices, &Mat4::IDENTITY);
    }
    batch.finish();

    assert_eq!(batch.groups().len(), 2, "ten objects, two materials, two draws");
    assert_eq!(batch.triangle_count(), 10, "and every triangle survived");
}

#[test]
fn the_groups_cover_every_index_exactly_once() {
    let (vertices, indices) = triangle();
    let mut batch = MaterialBatch::new();
    for i in [2_u32, 0, 1, 0, 2] {
        batch.push(MaterialId(i), &vertices, &indices, &Mat4::IDENTITY);
    }
    batch.finish();

    let covered: usize = batch.groups().iter().map(|(_, r)| r.len()).sum();
    assert_eq!(covered, batch.indices().len());

    // Contiguous and in order, so a draw per group reads one slice each.
    let mut next = 0;
    for (_, range) in batch.groups() {
        assert_eq!(range.start, next);
        next = range.end;
    }
    assert_eq!(next, batch.indices().len());
}

#[test]
fn groups_come_out_in_material_order_every_time() {
    // Determinism: a renderer whose draw order wobbles makes every frame-time
    // comparison noise. Sorted on a stable key, not hash iteration.
    let (vertices, indices) = triangle();
    let mut first = MaterialBatch::new();
    for i in [3_u32, 1, 2, 1] {
        first.push(MaterialId(i), &vertices, &indices, &Mat4::IDENTITY);
    }
    first.finish();
    let order: Vec<MaterialId> = first.groups().iter().map(|(m, _)| *m).collect();
    assert_eq!(order, vec![MaterialId(1), MaterialId(2), MaterialId(3)]);

    let mut again = MaterialBatch::new();
    for i in [3_u32, 1, 2, 1] {
        again.push(MaterialId(i), &vertices, &indices, &Mat4::IDENTITY);
    }
    again.finish();
    assert_eq!(first.indices(), again.indices(), "same input, same order");
}

#[test]
fn two_objects_of_one_material_keep_the_order_they_were_pushed_in() {
    // A stable sort, so nothing reshuffles when the scene did not change.
    let mut batch = MaterialBatch::new();
    let (vertices, indices) = triangle();
    batch.push(
        MaterialId(0),
        &vertices,
        &indices,
        &Mat4::from_translation(Vec3::new(5.0, 0.0, 0.0)),
    );
    batch.push(MaterialId(0), &vertices, &indices, &Mat4::IDENTITY);
    batch.finish();

    let first = batch.vertices()[batch.indices()[0] as usize].position;
    assert_eq!(first.x, 5.0, "the one pushed first is drawn first");
}

#[test]
fn indices_are_rebased_so_one_buffer_holds_every_object() {
    let (vertices, indices) = triangle();
    let mut batch = MaterialBatch::new();
    batch.push(MaterialId(0), &vertices, &indices, &Mat4::IDENTITY);
    batch.push(MaterialId(0), &vertices, &indices, &Mat4::IDENTITY);
    batch.finish();

    assert_eq!(batch.vertices().len(), 6);
    assert!(batch.indices().iter().all(|i| (*i as usize) < batch.vertices().len()));
    assert!(batch.indices().iter().any(|i| *i >= 3), "the second object was rebased");
}

#[test]
fn geometry_is_transformed_into_world_space_on_the_way_in() {
    let (vertices, indices) = triangle();
    let mut batch = MaterialBatch::new();
    batch.push(
        MaterialId(0),
        &vertices,
        &indices,
        &Mat4::from_translation(Vec3::new(0.0, 3.0, 0.0)),
    );
    assert_eq!(batch.vertices()[0].position, Vec3::new(0.0, 3.0, 0.0));
}

#[test]
fn a_normal_is_rotated_but_not_translated() {
    // Transforming a normal as a point lights every object as if it were at
    // the origin, which looks like a broken light rather than a broken normal.
    let (vertices, indices) = triangle();
    let mut batch = MaterialBatch::new();
    batch.push(
        MaterialId(0),
        &vertices,
        &indices,
        &Mat4::from_translation(Vec3::new(0.0, 100.0, 0.0)),
    );
    assert_eq!(batch.vertices()[0].normal, Vec3::Y, "still a unit direction");
}

#[test]
fn a_triangle_with_an_out_of_range_index_is_dropped_not_the_whole_buffer() {
    // One bad mesh must not corrupt a draw that contains every other mesh.
    let (vertices, _) = triangle();
    let mut batch = MaterialBatch::new();
    batch.push(MaterialId(0), &vertices, &[0, 1, 2, 0, 1, 9], &Mat4::IDENTITY);
    batch.finish();

    assert_eq!(batch.triangle_count(), 1, "the good triangle survived");
    assert!(batch.indices().iter().all(|i| (*i as usize) < batch.vertices().len()));
}

#[test]
fn pushing_nothing_adds_no_group() {
    let mut batch = MaterialBatch::new();
    batch.push(MaterialId(0), &[], &[], &Mat4::IDENTITY);
    batch.finish();
    assert!(batch.is_empty());
    assert!(batch.groups().is_empty(), "an empty group would be an empty draw call");
}

#[test]
fn finishing_twice_is_the_same_as_finishing_once() {
    let (vertices, indices) = triangle();
    let mut batch = MaterialBatch::new();
    batch.push(MaterialId(1), &vertices, &indices, &Mat4::IDENTITY);
    batch.push(MaterialId(0), &vertices, &indices, &Mat4::IDENTITY);
    batch.finish();
    let once: Vec<u32> = batch.indices().to_vec();
    batch.finish();
    assert_eq!(batch.indices(), once.as_slice());
    assert_eq!(batch.groups().len(), 2);
}

#[test]
fn clearing_keeps_the_allocation() {
    // Rebuilt every frame; a reallocation per frame is a stutter per frame.
    let (vertices, indices) = triangle();
    let mut batch = MaterialBatch::new();
    for _ in 0..64 {
        batch.push(MaterialId(0), &vertices, &indices, &Mat4::IDENTITY);
    }
    batch.finish();
    let vertex_pointer = batch.vertices().as_ptr();
    let index_pointer = batch.indices().as_ptr();
    for _ in 0..50 {
        batch.clear();
        for i in 0..64 {
            // Several materials, so `finish` really sorts rather than taking
            // a single-group shortcut.
            batch.push(MaterialId(i % 4), &vertices, &indices, &Mat4::IDENTITY);
        }
        batch.finish();
    }
    assert_eq!(batch.vertices().as_ptr(), vertex_pointer, "vertices reallocated");
    assert_eq!(batch.indices().as_ptr(), index_pointer, "indices reallocated by finish");
}
