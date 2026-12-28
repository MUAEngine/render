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

/// Two vertices: one bound to joint 0, one to joint 1.
fn two_vertices() -> (Vec<Vec3>, Vec<Vec3>, Vec<Vec2>, Vec<[u16; 4]>, Vec<[f32; 4]>) {
    (
        vec![Vec3::ZERO, Vec3::new(0.0, 1.0, 0.0)],
        vec![Vec3::Y, Vec3::Y],
        vec![Vec2::new(0.0, 0.0); 2],
        vec![[0, 0, 0, 0], [1, 0, 0, 0]],
        vec![[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
    )
}

fn mesh<'a>(
    p: &'a [Vec3],
    n: &'a [Vec3],
    u: &'a [Vec2],
    j: &'a [[u16; 4]],
    w: &'a [[f32; 4]],
) -> SkinnedMesh<'a> {
    SkinnedMesh { positions: p, normals: n, uvs: u, joints: j, weights: w }
}

#[test]
fn a_vertex_bound_to_one_joint_follows_it_exactly() {
    let (p, n, u, j, w) = two_vertices();
    let pose = [Mat4::IDENTITY, Mat4::from_translation(Vec3::new(0.0, 2.0, 0.0))];

    let mut out = Vec::new();
    skin_into(&mesh(&p, &n, &u, &j, &w), &pose, WHITE, &mut out);

    assert_eq!(out[0].position, Vec3::ZERO, "joint 0 did not move");
    assert_eq!(out[1].position, Vec3::new(0.0, 3.0, 0.0), "joint 1 moved it up two");
}

#[test]
fn an_identity_pose_leaves_the_bind_pose_alone() {
    // The test that catches a deform applied the wrong way round: at rest,
    // nothing moves.
    let (p, n, u, j, w) = two_vertices();
    let pose = [Mat4::IDENTITY, Mat4::IDENTITY];
    let mut out = Vec::new();
    skin_into(&mesh(&p, &n, &u, &j, &w), &pose, WHITE, &mut out);

    assert_eq!(out[0].position, p[0]);
    assert_eq!(out[1].position, p[1]);
}

#[test]
fn a_vertex_split_between_two_joints_lands_between_them() {
    // The whole point of weights: a vertex at an elbow belongs partly to each
    // side, and a hard assignment creases the mesh there.
    let positions = vec![Vec3::ZERO];
    let normals = vec![Vec3::Y];
    let uvs = vec![Vec2::new(0.0, 0.0)];
    let joints = vec![[0, 1, 0, 0]];
    let weights = vec![[0.5, 0.5, 0.0, 0.0]];
    let pose = [Mat4::IDENTITY, Mat4::from_translation(Vec3::new(0.0, 4.0, 0.0))];

    let mut out = Vec::new();
    skin_into(&mesh(&positions, &normals, &uvs, &joints, &weights), &pose, WHITE, &mut out);
    assert_eq!(out[0].position, Vec3::new(0.0, 2.0, 0.0), "halfway");
}

#[test]
fn weights_that_do_not_sum_to_one_do_not_shrink_the_mesh() {
    // An importer normalizes, but a pose with a dropped influence does not.
    // Dividing by the weight that applied is what keeps the vertex its size.
    let positions = vec![Vec3::new(0.0, 10.0, 0.0)];
    let normals = vec![Vec3::Y];
    let uvs = vec![Vec2::new(0.0, 0.0)];
    let joints = vec![[0, 0, 0, 0]];
    let weights = vec![[0.5, 0.0, 0.0, 0.0]];
    let pose = [Mat4::IDENTITY];

    let mut out = Vec::new();
    skin_into(&mesh(&positions, &normals, &uvs, &joints, &weights), &pose, WHITE, &mut out);
    assert_eq!(out[0].position, Vec3::new(0.0, 10.0, 0.0), "not halved");
}

#[test]
fn a_normal_is_rotated_but_not_translated() {
    // Transformed as a point, a normal carries the joint's translation and
    // lights the surface as though it were somewhere else.
    let (p, n, u, j, w) = two_vertices();
    let pose = [Mat4::IDENTITY, Mat4::from_translation(Vec3::new(0.0, 100.0, 0.0))];
    let mut out = Vec::new();
    skin_into(&mesh(&p, &n, &u, &j, &w), &pose, WHITE, &mut out);

    assert_eq!(out[1].normal, Vec3::Y, "still a unit direction");
}

#[test]
fn a_joint_index_past_the_pose_drops_that_influence_only() {
    // A mesh and a skeleton that do not belong together should lose a vertex's
    // shape, not the whole model.
    let positions = vec![Vec3::new(1.0, 0.0, 0.0)];
    let normals = vec![Vec3::Y];
    let uvs = vec![Vec2::new(0.0, 0.0)];
    let joints = vec![[0, 99, 0, 0]];
    let weights = vec![[0.5, 0.5, 0.0, 0.0]];
    let pose = [Mat4::from_translation(Vec3::new(0.0, 1.0, 0.0))];

    let mut out = Vec::new();
    skin_into(&mesh(&positions, &normals, &uvs, &joints, &weights), &pose, WHITE, &mut out);
    assert_eq!(out.len(), 1);
    // Only joint 0 applied, and its half weight was divided back out.
    assert_eq!(out[0].position, Vec3::new(1.0, 1.0, 0.0));
}

#[test]
fn a_vertex_whose_every_influence_is_dropped_stays_in_its_bind_pose() {
    let positions = vec![Vec3::new(3.0, 4.0, 5.0)];
    let normals = vec![Vec3::Y];
    let uvs = vec![Vec2::new(0.0, 0.0)];
    let joints = vec![[70, 71, 72, 73]];
    let weights = vec![[0.25; 4]];

    let mut out = Vec::new();
    skin_into(
        &mesh(&positions, &normals, &uvs, &joints, &weights),
        &[Mat4::IDENTITY],
        WHITE,
        &mut out,
    );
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
    let (p, n, u, j, w) = two_vertices();
    let mut out = Vec::new();
    skin_into(&mesh(&p, &n, &u, &j, &w), &[], WHITE, &mut out);
    assert_eq!(out[1].position, p[1]);
}

#[test]
fn deforming_keeps_the_allocation() {
    // It runs every frame, per skinned mesh.
    let positions = vec![Vec3::ZERO; 512];
    let normals = vec![Vec3::Y; 512];
    let uvs = vec![Vec2::new(0.0, 0.0); 512];
    let joints = vec![[0, 0, 0, 0]; 512];
    let weights = vec![[1.0, 0.0, 0.0, 0.0]; 512];
    let m = mesh(&positions, &normals, &uvs, &joints, &weights);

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
    let (p, n, u, j, w) = two_vertices();
    let mut out: Vec<Vertex> = Vec::new();
    skin_into(&mesh(&p, &n, &u, &j, &w), &[Mat4::IDENTITY; 2], [10, 20, 30, 255], &mut out);
    assert_eq!(out.len(), 2);
    assert_eq!(out[0].color, [10, 20, 30, 255]);
}
