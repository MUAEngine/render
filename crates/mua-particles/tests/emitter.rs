// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! What an emitter promises: a fixed pool, a deterministic sequence, and
//! particles that die.

use mua_math::Vec3;
use mua_particles::{Emitter, EmitterDesc};
use mua_sprite::{BillboardBatch, CameraBasis};

const STEP: f32 = 1.0 / 60.0;

fn basic() -> EmitterDesc {
    EmitterDesc { lifetime: (1.0, 1.0), speed: (1.0, 1.0), ..EmitterDesc::default() }
}

#[test]
fn a_burst_makes_what_was_asked_for() {
    let mut emitter = Emitter::new(basic(), 100, 1);
    assert_eq!(emitter.burst(40, Vec3::ZERO), 40);
    assert_eq!(emitter.len(), 40);
}

#[test]
fn particles_die_at_their_lifetime() {
    let mut emitter = Emitter::new(basic(), 100, 1);
    emitter.burst(10, Vec3::ZERO);
    for _ in 0..59 {
        emitter.update(STEP, Vec3::ZERO);
    }
    assert_eq!(emitter.len(), 10, "still inside one second");
    for _ in 0..3 {
        emitter.update(STEP, Vec3::ZERO);
    }
    assert_eq!(emitter.len(), 0, "and gone after it");
}

#[test]
fn the_pool_is_a_hard_cap_and_says_what_it_dropped() {
    // A frame that asks for ten thousand sparks must drop sparks, not turn one
    // bad frame into a permanent allocation.
    let mut emitter = Emitter::new(basic(), 32, 1);
    assert_eq!(emitter.burst(1000, Vec3::ZERO), 32);
    assert_eq!(emitter.len(), 32);
    assert_eq!(emitter.dropped(), 968, "and it is countable, not silent");
    assert_eq!(emitter.particles().len(), emitter.capacity());
}

#[test]
fn running_never_allocates_after_the_first_fill() {
    // Allocating per frame is a stutter per frame, and the whole point of a
    // pool is that it does not.
    let desc = EmitterDesc { rate: 600.0, lifetime: (0.2, 0.5), ..basic() };
    let mut emitter = Emitter::new(desc, 256, 7);
    for _ in 0..200 {
        emitter.update(STEP, Vec3::ZERO);
    }
    let pointer = emitter.particles().as_ptr();
    for _ in 0..600 {
        emitter.update(STEP, Vec3::ZERO);
    }
    assert_eq!(emitter.particles().as_ptr(), pointer, "the pool moved");
}

#[test]
fn the_same_seed_gives_the_same_particles() {
    // NFR-06. An effect that cannot be reproduced cannot be tested, only
    // eyeballed.
    let run = |seed: u64| {
        let mut emitter = Emitter::new(EmitterDesc::spark(), 64, seed);
        emitter.burst(32, Vec3::ZERO);
        for _ in 0..20 {
            emitter.update(STEP, Vec3::ZERO);
        }
        emitter.particles().to_vec()
    };
    assert_eq!(run(99), run(99));
    assert_ne!(run(99), run(100), "and a different seed is a different effect");
}

#[test]
fn a_rate_below_one_per_second_still_emits() {
    // The fraction has to carry between steps, or a slow emitter emits nothing
    // forever and looks broken.
    let desc = EmitterDesc { rate: 0.5, lifetime: (100.0, 100.0), ..basic() };
    let mut emitter = Emitter::new(desc, 64, 3);
    for _ in 0..(60 * 5) {
        emitter.update(STEP, Vec3::ZERO);
    }
    // Five seconds at half a particle a second is two and a half, so two —
    // five rather than four because sixty steps of 1/60 sum to slightly under
    // a second, and pinning a float boundary tests the arithmetic rather than
    // the behaviour.
    assert_eq!(emitter.len(), 2, "the fraction carried between steps");
}

#[test]
fn a_rate_emits_about_what_it_says() {
    let desc = EmitterDesc { rate: 100.0, lifetime: (100.0, 100.0), ..basic() };
    let mut emitter = Emitter::new(desc, 1000, 3);
    for _ in 0..60 {
        emitter.update(STEP, Vec3::ZERO);
    }
    assert!((99..=101).contains(&emitter.len()), "one second at 100/s gave {}", emitter.len());
}

#[test]
fn a_huge_timestep_does_not_explode_the_effect() {
    // A debugger pause arrives as a dt of several seconds. Integrating it
    // teleports every particle and spawns a frame's worth in one step.
    let desc = EmitterDesc { rate: 100.0, lifetime: (100.0, 100.0), ..basic() };
    let mut emitter = Emitter::new(desc, 1000, 3);
    emitter.update(30.0, Vec3::ZERO);
    assert!(emitter.len() <= 10, "a 30-second step emitted {}", emitter.len());
    assert!(emitter.particles().iter().all(|p| p.position.length() < 10.0));
}

#[test]
fn a_broken_timestep_is_ignored_rather_than_poisoning_the_pool() {
    // One NaN position never recovers, even after the upstream bug is fixed.
    let mut emitter = Emitter::new(basic(), 64, 3);
    emitter.burst(8, Vec3::ZERO);
    emitter.update(f32::NAN, Vec3::ZERO);
    emitter.update(-1.0, Vec3::ZERO);
    assert!(emitter.particles().iter().all(|p| p.position.length().is_finite()));
    assert_eq!(emitter.len(), 8);
}

#[test]
fn gravity_pulls_and_drag_slows() {
    let desc = EmitterDesc {
        speed: (10.0, 10.0),
        direction: Vec3::X,
        gravity: Vec3::new(0.0, -10.0, 0.0),
        drag: 0.0,
        lifetime: (10.0, 10.0),
        ..basic()
    };
    let mut emitter = Emitter::new(desc, 8, 1);
    emitter.burst(1, Vec3::ZERO);
    for _ in 0..60 {
        emitter.update(STEP, Vec3::ZERO);
    }
    let p = emitter.particles()[0];
    assert!(p.position.y < -4.0, "it fell: {:?}", p.position);
    assert!(p.position.x > 9.0, "and kept going sideways: {:?}", p.position);

    let dragged = EmitterDesc { drag: 5.0, gravity: Vec3::ZERO, ..desc };
    let mut emitter = Emitter::new(dragged, 8, 1);
    emitter.burst(1, Vec3::ZERO);
    for _ in 0..60 {
        emitter.update(STEP, Vec3::ZERO);
    }
    assert!(emitter.particles()[0].velocity.length() < 1.0, "drag slowed it");
}

#[test]
fn a_cone_stays_inside_its_angle() {
    // A spread that leaks outside its cone is a muzzle flash that fires
    // backwards.
    let desc = EmitterDesc { direction: Vec3::Y, spread: 0.3, ..basic() };
    let mut emitter = Emitter::new(desc, 500, 11);
    emitter.burst(500, Vec3::ZERO);
    for p in emitter.particles() {
        let angle = p.velocity.normalize().dot(Vec3::Y).clamp(-1.0, 1.0).acos();
        assert!(angle <= 0.3 + 1.0e-3, "{angle} exceeds the cone");
    }
}

#[test]
fn a_zero_spread_is_a_beam_and_a_full_spread_is_a_sphere() {
    let beam = EmitterDesc { direction: Vec3::Y, spread: 0.0, ..basic() };
    let mut emitter = Emitter::new(beam, 32, 5);
    emitter.burst(32, Vec3::ZERO);
    assert!(emitter.particles().iter().all(|p| (p.velocity.normalize().y - 1.0).abs() < 1.0e-4));

    let ball = EmitterDesc { spread: std::f32::consts::PI, ..basic() };
    let mut emitter = Emitter::new(ball, 200, 5);
    emitter.burst(200, Vec3::ZERO);
    let down = emitter.particles().iter().filter(|p| p.velocity.y < 0.0).count();
    assert!(down > 50, "a full sphere emits downward too: {down}");
}

#[test]
fn a_zero_direction_does_not_produce_nan() {
    let desc = EmitterDesc { direction: Vec3::ZERO, spread: 1.0, ..basic() };
    let mut emitter = Emitter::new(desc, 16, 5);
    emitter.burst(16, Vec3::ZERO);
    assert!(emitter.particles().iter().all(|p| p.velocity.length().is_finite()));
}

#[test]
fn size_and_colour_interpolate_over_life_without_wrapping() {
    // u8 arithmetic wraps: a colour fading from 250 to 6 flashes the wrong
    // colour halfway through if the mix is done in u8.
    let desc = EmitterDesc {
        lifetime: (1.0, 1.0),
        size: (0.1, 0.5),
        color: ([250, 0, 0, 255], [6, 255, 0, 0]),
        ..basic()
    };
    let mut emitter = Emitter::new(desc, 8, 1);
    emitter.burst(1, Vec3::ZERO);

    let (size_at_birth, color_at_birth) = emitter.appearance(&emitter.particles()[0]);
    assert!((size_at_birth - 0.1).abs() < 1.0e-5);
    assert_eq!(color_at_birth, [250, 0, 0, 255]);

    for _ in 0..30 {
        emitter.update(STEP, Vec3::ZERO);
    }
    let (size, color) = emitter.appearance(&emitter.particles()[0]);
    assert!(size > 0.25 && size < 0.35, "halfway: {size}");
    assert!(color[0] > 100 && color[0] < 200, "no wrap: {color:?}");
    assert!(color[3] > 100 && color[3] < 160, "alpha faded: {color:?}");
}

#[test]
fn filling_a_batch_produces_one_quad_per_visible_particle() {
    let mut emitter = Emitter::new(EmitterDesc::spark(), 64, 2);
    emitter.burst(20, Vec3::ZERO);
    let basis = CameraBasis::looking_at(Vec3::new(0.0, 0.0, 10.0), Vec3::ZERO, Vec3::Y);

    let mut batch = BillboardBatch::new();
    emitter.fill(&mut batch, &basis);
    assert_eq!(batch.len(), 20);
    assert!(batch.vertices().iter().all(|v| v.position.length().is_finite()));
}

#[test]
fn an_invisible_particle_is_not_drawn() {
    // A fully transparent or zero-sized quad still costs a sort, a bind and
    // two triangles.
    let desc = EmitterDesc {
        lifetime: (1.0, 1.0),
        size: (0.0, 0.0),
        color: ([255; 4], [255; 4]),
        ..basic()
    };
    let mut emitter = Emitter::new(desc, 8, 1);
    emitter.burst(8, Vec3::ZERO);
    let basis = CameraBasis::looking_at(Vec3::new(0.0, 0.0, 10.0), Vec3::ZERO, Vec3::Y);
    let mut batch = BillboardBatch::new();
    emitter.fill(&mut batch, &basis);
    assert!(batch.is_empty(), "zero-sized particles were drawn");
}

#[test]
fn clearing_removes_everything() {
    let desc = EmitterDesc { rate: 10.0, ..basic() };
    let mut emitter = Emitter::new(desc, 64, 1);
    emitter.burst(10, Vec3::ZERO);
    emitter.clear();
    assert!(emitter.is_empty());
}

#[test]
fn particles_are_born_where_the_emitter_is() {
    let mut emitter = Emitter::new(basic(), 8, 1);
    let origin = Vec3::new(3.0, -2.0, 1.0);
    emitter.burst(4, origin);
    assert!(emitter.particles().iter().all(|p| (p.position - origin).length() < 1.0e-5));
}

#[test]
fn a_radius_spreads_the_birthplace_without_leaving_it() {
    let desc = EmitterDesc { radius: 2.0, ..basic() };
    let mut emitter = Emitter::new(desc, 100, 4);
    emitter.burst(100, Vec3::ZERO);
    assert!(emitter.particles().iter().all(|p| p.position.length() <= 2.0 + 1.0e-4));
    assert!(emitter.particles().iter().any(|p| p.position.length() > 0.1), "and it did spread");
}
