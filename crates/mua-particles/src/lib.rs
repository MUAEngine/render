// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Particle emitters: the simulation, and drawing it through billboards.
//!
//! ```
//! use mua_math::{Vec2, Vec3};
//! use mua_particles::{Emitter, EmitterDesc};
//!
//! let mut emitter = Emitter::new(EmitterDesc::spark(), 64, 0xC0FFEE);
//! emitter.burst(32, Vec3::ZERO);
//! for _ in 0..30 {
//!     emitter.update(1.0 / 60.0, Vec3::ZERO);
//! }
//! assert!(emitter.len() > 0, "sparks are still in the air");
//! ```
//!
//! # What this is and is not
//!
//! An emitter owns a **fixed pool**. It never allocates while running and it
//! never grows: when the pool is full, emission is dropped. A frame that asks
//! for ten thousand sparks should drop sparks, not turn one bad frame into a
//! permanent allocation — and an effect that silently stops at its cap is
//! easier to find than one that eats memory until the frame times fall over.
//!
//! Drawing goes through [`mua_sprite::BillboardBatch`], which already faces
//! quads at the camera and sorts them back to front. A particle system that
//! drew its own quads would be a second implementation of the thing billboards
//! are.
//!
//! # Determinism
//!
//! Each emitter owns a seeded [`mua_procgen::Rng`]. The same seed, the same
//! timestep sequence and the same calls give the same particles — which is
//! NFR-06, and is what makes an effect reproducible in a test rather than
//! something to eyeball.

use mua_math::{Vec2, Vec3};
use mua_procgen::Rng;
use mua_sprite::{BillboardBatch, CameraBasis, Facing};

/// Largest timestep a single update will integrate.
///
/// A debugger pause or a stalled frame arrives as a huge `dt`. Integrating it
/// teleports every particle and spawns a frame's worth of them in one step,
/// which looks like the effect exploding. Clamping loses time, which is the
/// right thing to lose.
const MAX_STEP: f32 = 0.1;

/// One live particle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Particle {
    /// Where it is.
    pub position: Vec3,
    /// How fast, per second.
    pub velocity: Vec3,
    /// Seconds since it was emitted.
    pub age: f32,
    /// Seconds it lives for in total.
    pub lifetime: f32,
    /// Rotation of the quad in its own plane, radians.
    pub rotation: f32,
}

impl Particle {
    /// How far through its life, in `[0, 1]`.
    #[must_use]
    pub fn t(&self) -> f32 {
        if self.lifetime <= 0.0 {
            return 1.0;
        }
        (self.age / self.lifetime).clamp(0.0, 1.0)
    }

    /// `true` when it has outlived its lifetime.
    #[must_use]
    pub fn is_dead(&self) -> bool {
        self.age >= self.lifetime
    }
}

/// What an emitter makes, and how what it makes behaves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EmitterDesc {
    /// Particles per second while the emitter is running.
    pub rate: f32,
    /// Seconds a particle lives, picked between these.
    pub lifetime: (f32, f32),
    /// Initial speed, picked between these.
    pub speed: (f32, f32),
    /// Middle of the emission cone.
    pub direction: Vec3,
    /// Half-angle of the cone, radians. Zero is a beam, π is a sphere.
    pub spread: f32,
    /// Size at birth and at death, interpolated over life.
    pub size: (f32, f32),
    /// Colour at birth and at death, interpolated over life.
    pub color: ([u8; 4], [u8; 4]),
    /// Constant acceleration — gravity, wind, an updraft.
    pub gravity: Vec3,
    /// Fraction of velocity shed per second, in `[0, 1)`.
    pub drag: f32,
    /// How far from the origin particles start.
    pub radius: f32,
}

impl Default for EmitterDesc {
    fn default() -> Self {
        Self {
            rate: 0.0,
            lifetime: (1.0, 1.0),
            speed: (1.0, 1.0),
            direction: Vec3::Y,
            spread: 0.0,
            size: (0.1, 0.1),
            color: ([255; 4], [255, 255, 255, 0]),
            gravity: Vec3::ZERO,
            drag: 0.0,
            radius: 0.0,
        }
    }
}

impl EmitterDesc {
    /// A short, fast, gravity-bound burst. A hit, a ricochet, a muzzle flash.
    #[must_use]
    pub fn spark() -> Self {
        Self {
            rate: 0.0,
            lifetime: (0.25, 0.6),
            speed: (3.0, 7.0),
            direction: Vec3::Y,
            spread: std::f32::consts::PI,
            size: (0.08, 0.01),
            color: ([255, 230, 150, 255], [255, 80, 20, 0]),
            gravity: Vec3::new(0.0, -9.81, 0.0),
            drag: 1.2,
            radius: 0.0,
        }
    }

    /// Slow, spreading, rising. Smoke and dust.
    #[must_use]
    pub fn smoke() -> Self {
        Self {
            rate: 24.0,
            lifetime: (1.2, 2.2),
            speed: (0.3, 0.9),
            direction: Vec3::Y,
            spread: 0.5,
            size: (0.2, 1.1),
            color: ([90, 90, 95, 180], [40, 40, 45, 0]),
            gravity: Vec3::new(0.0, 0.4, 0.0),
            drag: 0.8,
            radius: 0.1,
        }
    }
}

/// A pool of particles and the rules that make them.
#[derive(Clone, Debug)]
pub struct Emitter {
    desc: EmitterDesc,
    particles: Vec<Particle>,
    capacity: usize,
    rng: Rng,
    /// Fractional particles owed by the rate since the last whole one.
    pending: f32,
    /// How many emissions were dropped because the pool was full.
    dropped: u64,
}

impl Emitter {
    /// An emitter with room for `capacity` particles at once.
    #[must_use]
    pub fn new(desc: EmitterDesc, capacity: usize, seed: u64) -> Self {
        Self {
            desc,
            particles: Vec::with_capacity(capacity),
            capacity,
            rng: Rng::new(seed),
            pending: 0.0,
            dropped: 0,
        }
    }

    /// What it is making.
    #[must_use]
    pub const fn desc(&self) -> &EmitterDesc {
        &self.desc
    }

    /// Changes what it makes. Particles already alive are unaffected.
    pub fn set_desc(&mut self, desc: EmitterDesc) {
        self.desc = desc;
    }

    /// The live particles.
    #[must_use]
    pub fn particles(&self) -> &[Particle] {
        &self.particles
    }

    /// How many are alive.
    #[must_use]
    pub fn len(&self) -> usize {
        self.particles.len()
    }

    /// `true` when none are alive.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.particles.is_empty()
    }

    /// The most that can be alive at once.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// How many emissions have been dropped for want of room.
    ///
    /// Worth putting on a HUD: an effect that quietly stops at its cap looks
    /// like a bug in the effect rather than a number to raise.
    #[must_use]
    pub const fn dropped(&self) -> u64 {
        self.dropped
    }

    /// Removes every particle at once.
    pub fn clear(&mut self) {
        self.particles.clear();
        self.pending = 0.0;
    }

    /// Emits `count` particles immediately, at `origin`.
    ///
    /// Returns how many were actually made, which is fewer than asked when the
    /// pool is full.
    pub fn burst(&mut self, count: usize, origin: Vec3) -> usize {
        let mut made = 0;
        for _ in 0..count {
            if self.particles.len() >= self.capacity {
                self.dropped += (count - made) as u64;
                break;
            }
            let particle = self.spawn(origin);
            self.particles.push(particle);
            made += 1;
        }
        made
    }

    /// Advances by `dt` seconds, emitting at the configured rate from `origin`.
    pub fn update(&mut self, dt: f32, origin: Vec3) {
        // A non-finite timestep is a bug upstream; integrating it turns every
        // position into NaN and the effect never recovers, even after the bug
        // is gone.
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let dt = dt.min(MAX_STEP);

        if self.desc.rate > 0.0 {
            self.pending += self.desc.rate * dt;
            // Whole particles only; the fraction carries to the next step, so
            // a rate of 0.5/s emits one particle every two seconds rather than
            // none ever.
            let due = self.pending.floor();
            if due >= 1.0 {
                self.pending -= due;
                self.burst(due as usize, origin);
            }
        }

        let drag = (1.0 - self.desc.drag * dt).clamp(0.0, 1.0);
        for particle in &mut self.particles {
            particle.velocity += self.desc.gravity * dt;
            particle.velocity *= drag;
            particle.position += particle.velocity * dt;
            particle.age += dt;
        }

        // Swap-remove: retiring is O(1) and the order changes, which costs
        // nothing because the draw sorts by distance anyway.
        let mut i = 0;
        while i < self.particles.len() {
            if self.particles[i].is_dead() {
                self.particles.swap_remove(i);
            } else {
                i += 1;
            }
        }
    }

    /// Size and colour of a particle at its current age.
    #[must_use]
    pub fn appearance(&self, particle: &Particle) -> (f32, [u8; 4]) {
        let t = particle.t();
        let size = self.desc.size.0 + (self.desc.size.1 - self.desc.size.0) * t;
        let (from, to) = self.desc.color;
        let mix = |a: u8, b: u8| {
            // In u16 then back: u8 arithmetic wraps, and a colour that wraps
            // from 250 to 6 halfway through a fade is a flash of the wrong
            // colour.
            let a = f32::from(a);
            let b = f32::from(b);
            (a + (b - a) * t).round().clamp(0.0, 255.0) as u8
        };
        (size, [mix(from[0], to[0]), mix(from[1], to[1]), mix(from[2], to[2]), mix(from[3], to[3])])
    }

    /// Adds every live particle to a billboard batch.
    ///
    /// Sorting is the caller's: a scene with several emitters sorts once,
    /// across all of them, or the effects interleave wrongly where they meet.
    ///
    /// Spherical facing, because a particle has no up — the cylindrical
    /// variant exists for things that stand on the ground, and smoke does not.
    /// A particle that is invisible — zero size or fully transparent — is
    /// skipped rather than drawn, since a degenerate quad still costs a sort,
    /// a bind and two triangles.
    pub fn fill(&self, batch: &mut BillboardBatch, basis: &CameraBasis) {
        for particle in &self.particles {
            let (size, color) = self.appearance(particle);
            if size <= 0.0 || color[3] == 0 {
                continue;
            }
            batch.add(
                basis,
                particle.position,
                Vec2::new(size, size),
                particle.rotation,
                Facing::Spherical,
                (0.0, 0.0, 1.0, 1.0),
                color,
            );
        }
    }

    /// One particle, by the description's rules.
    fn spawn(&mut self, origin: Vec3) -> Particle {
        let direction = self.cone();
        let speed = self.rng.range_f32(self.desc.speed.0, self.desc.speed.1);
        let lifetime = self.rng.range_f32(self.desc.lifetime.0, self.desc.lifetime.1);
        let offset = if self.desc.radius > 0.0 {
            self.cone_uniform() * self.rng.range_f32(0.0, self.desc.radius)
        } else {
            Vec3::ZERO
        };
        Particle {
            position: origin + offset,
            velocity: direction * speed,
            age: 0.0,
            lifetime: lifetime.max(0.0),
            rotation: self.rng.range_f32(0.0, std::f32::consts::TAU),
        }
    }

    /// A direction inside the emission cone.
    fn cone(&mut self) -> Vec3 {
        let axis = if self.desc.direction.length_squared() > 1.0e-12 {
            self.desc.direction.normalize()
        } else {
            // A zero direction is a description that did not say; up is the
            // least surprising answer and does not produce NaN.
            Vec3::Y
        };
        if self.desc.spread <= 0.0 {
            return axis;
        }
        // Uniform on the spherical cap, not uniform in angle: the naive
        // version bunches particles at the cone's axis, which reads as a beam
        // with a halo rather than a cone.
        let cos_max = self.desc.spread.min(std::f32::consts::PI).cos();
        let cos_theta = self.rng.range_f32(cos_max, 1.0);
        let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
        let phi = self.rng.range_f32(0.0, std::f32::consts::TAU);

        let (tangent, bitangent) = basis_for(axis);
        (tangent * (sin_theta * phi.cos()) + bitangent * (sin_theta * phi.sin()) + axis * cos_theta)
            .normalize()
    }

    /// A direction anywhere on the sphere, for the spawn offset.
    fn cone_uniform(&mut self) -> Vec3 {
        let z = self.rng.range_f32(-1.0, 1.0);
        let phi = self.rng.range_f32(0.0, std::f32::consts::TAU);
        let r = (1.0 - z * z).max(0.0).sqrt();
        Vec3::new(r * phi.cos(), r * phi.sin(), z)
    }
}

/// Two unit vectors perpendicular to `axis` and to each other.
fn basis_for(axis: Vec3) -> (Vec3, Vec3) {
    // Picking the *less* aligned world axis to cross with: crossing with one
    // that is nearly parallel gives a near-zero vector, and normalizing that
    // is where the NaN comes from.
    let helper = if axis.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
    let tangent = helper.cross(axis).normalize();
    (tangent, axis.cross(tangent).normalize())
}
