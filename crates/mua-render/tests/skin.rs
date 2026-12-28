// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Deforming vertices by a pose.
#![allow(clippy::float_cmp)]

use mua_math::{Mat4, Vec2, Vec3};
use mua_render::{skin_into, SkinnedMesh};
use mua_rhi::Vertex;

const WHITE: [u8; 4] = [255; 4];

/// A mesh's arrays, owned so the borrowed `SkinnedMesh` can point at them.
#[derive(Default)]
struct Arrays {
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
    uvs: Vec<Vec2>,
    joints: Vec<[u16; 4]>,
    weights: Vec<[f32; 4]>,
}

impl Arrays {
    fn as_mesh(&self) -> SkinnedMesh<'_> {
        SkinnedMesh {
            positions: &self.positions,
            normals: &self.normals,
            uvs: &self.uvs,
            joints: &self.joints,
            weights: &self.weights,
        }
    }
}

/// Two vertices: one bound to joint 0, one to joint 1.
fn two_vertices() -> Arrays {
    Arrays {
        positions: vec![Vec3::ZERO, Vec3::new(0.0, 1.0, 0.0)],
        normals: vec![Vec3::Y, Vec3::Y],
        uvs: vec![Vec2::new(0.0, 0.0); 2],
        joints: vec![[0, 0, 0, 0], [1, 0, 0, 0]],
        weights: vec![[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
    }
}

/// One vertex with the given joints and weights.
fn one(position: Vec3, joints: [u16; 4], weights: [f32; 4]) -> Arrays {
    Arrays {
        positions: vec![position],
        normals: vec![Vec3::Y],
        uvs: vec![Vec2::new(0.0, 0.0)],
        joints: vec![joints],
        weights: vec![weights],
    }
}

#[test]
fn a_vertex_bound_to_one_joint_follows_it_exactly() {
    let arrays = two_vertices();
    let pose = [Mat4::IDENTITY, Mat4::from_translation(Vec3::new(0.0, 2.0, 0.0))];

    let mut out = Vec::new();
    skin_into(&arrays.as_mesh(), &pose, WHITE, &mut out);

    assert_eq!(out[0].position, Vec3::ZERO, "joint 0 did not move");
    assert_eq!(out[1].position, Vec3::new(0.0, 3.0, 0.0), "joint 1 moved it up two");
}

#[test]
fn an_identity_pose_leaves_the_bind_pose_alone() {
    // The test that catches a deform applied the wrong way round: at rest,
    // nothing moves.
    let arrays = two_vertices();
    let pose = [Mat4::IDENTITY, Mat4::IDENTITY];
    let mut out = Vec::new();
    skin_into(&arrays.as_mesh(), &pose, WHITE, &mut out);

    assert_eq!(out[0].position, arrays.positions[0]);
    assert_eq!(out[1].position, arrays.positions[1]);
}

#[test]
fn a_vertex_split_between_two_joints_lands_between_them() {
    // The whole point of weights: a vertex at an elbow belongs partly to each
    // side, and a hard assignment creases the mesh there.
    let arrays = one(Vec3::ZERO, [0, 1, 0, 0], [0.5, 0.5, 0.0, 0.0]);
    let pose = [Mat4::IDENTITY, Mat4::from_translation(Vec3::new(0.0, 4.0, 0.0))];

    let mut out = Vec::new();
    skin_into(&arrays.as_mesh(), &pose, WHITE, &mut out);
    assert_eq!(out[0].position, Vec3::new(0.0, 2.0, 0.0), "halfway");
}

#[test]
fn weights_that_do_not_sum_to_one_do_not_shrink_the_mesh() {
    // An importer normalizes, but a pose with a dropped influence does not.
    // Dividing by the weight that applied is what keeps the vertex its size.
    let arrays = one(Vec3::new(0.0, 10.0, 0.0), [0, 0, 0, 0], [0.5, 0.0, 0.0, 0.0]);
    let mut out = Vec::new();
    skin_into(&arrays.as_mesh(), &[Mat4::IDENTITY], WHITE, &mut out);
    assert_eq!(out[0].position, Vec3::new(0.0, 10.0, 0.0), "not halved");
}

#[test]
fn a_normal_is_rotated_but_not_translated() {
    // Transformed as a point, a normal carries the joint's translation and
    // lights the surface as though it were somewhere else.
    let arrays = two_vertices();
    let pose = [Mat4::IDENTITY, Mat4::from_translation(Vec3::new(0.0, 100.0, 0.0))];
    let mut out = Vec::new();
    skin_into(&arrays.as_mesh(), &pose, WHITE, &mut out);

    assert_eq!(out[1].normal, Vec3::Y, "still a unit direction");
}

#[test]
fn a_joint_index_past_the_pose_drops_that_influence_only() {
    // A mesh and a skeleton that do not belong together should lose a vertex's
    // shape, not the whole model.
    let arrays = one(Vec3::new(1.0, 0.0, 0.0), [0, 99, 0, 0], [0.5, 0.5, 0.0, 0.0]);
    let pose = [Mat4::from_translation(Vec3::new(0.0, 1.0, 0.0))];

    let mut out = Vec::new();
    skin_into(&arrays.as_mesh(), &pose, WHITE, &mut out);
    assert_eq!(out.len(), 1);
    // Only joint 0 applied, and its half weight was divided back out.
    assert_eq!(out[0].position, Vec3::new(1.0, 1.0, 0.0));
}

#[test]
fn a_vertex_whose_every_influence_is_dropped_stays_in_its_bind_pose() {
    let arrays = one(Vec3::new(3.0, 4.0, 5.0), [70, 71, 72, 73], [0.25; 4]);
    let mut out = Vec::new();
    skin_into(&arrays.as_mesh(), &[Mat4::IDENTITY], WHITE, &mut out);
    assert_eq!(out[0].position, Vec3::new(3.0, 4.0, 5.0), "not collapsed to the origin");
}

#[test]
fn a_mesh_with_no_skinning_data_passes_straight_through() {
    // So a caller can run every mesh of a model through one path.
    let positions = vec![Vec3::new(1.0, 2.0, 3.0)];
    let normals = vec![Vec3::Y];
    let uvs = vec![Vec2::new(0.5, 0.5)];
    let plain =
        SkinnedMesh { positions: &positions, normals: &normals, uvs: &uvs, ..Default::default() };
    assert!(!plain.is_skinned());

    let mut out = Vec::new();
    skin_into(&plain, &[Mat4::from_translation(Vec3::new(9.0, 9.0, 9.0))], WHITE, &mut out);
    assert_eq!(out[0].position, Vec3::new(1.0, 2.0, 3.0), "an unskinned mesh is not posed");
    assert_eq!(out[0].uv, Vec2::new(0.5, 0.5));
}

#[test]
fn an_empty_pose_leaves_the_mesh_in_its_bind_pose() {
    let arrays = two_vertices();
    let mut out = Vec::new();
    skin_into(&arrays.as_mesh(), &[], WHITE, &mut out);
    assert_eq!(out[1].position, arrays.positions[1]);
}

#[test]
fn deforming_keeps_the_allocation() {
    // It runs every frame, per skinned mesh.
    let arrays = Arrays {
        positions: vec![Vec3::ZERO; 512],
        normals: vec![Vec3::Y; 512],
        uvs: vec![Vec2::new(0.0, 0.0); 512],
        joints: vec![[0, 0, 0, 0]; 512],
        weights: vec![[1.0, 0.0, 0.0, 0.0]; 512],
    };
    let m = arrays.as_mesh();

    let mut out = Vec::new();
    skin_into(&m, &[Mat4::IDENTITY], WHITE, &mut out);
    let pointer = out.as_ptr();
    for _ in 0..100 {
        skin_into(&m, &[Mat4::IDENTITY], WHITE, &mut out);
    }
    assert_eq!(out.as_ptr(), pointer);
}

#[test]
fn a_posed_vertex_can_be_handed_straight_to_a_draw() {
    // The output is the renderer's own vertex, so nothing converts it again.
    let arrays = two_vertices();
    let mut out: Vec<Vertex> = Vec::new();
    skin_into(&arrays.as_mesh(), &[Mat4::IDENTITY; 2], [10, 20, 30, 255], &mut out);
    assert_eq!(out.len(), 2);
    assert_eq!(out[0].color, [10, 20, 30, 255]);
}
