// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Frame animation over an atlas.
//!
//! A clip is a list of atlas region indices and a rate. That is the whole
//! model, and it is enough for a walk cycle, an explosion, a muzzle flash and a
//! coin spin — the four things a 2D game and a 2.5D shooter both need.
//!
//! Skeletal animation is a different problem and lives nowhere yet.

/// What happens when a clip reaches its end.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Playback {
    /// Start again. A walk cycle.
    #[default]
    Loop,
    /// Hold the last frame. An explosion, a death.
    Once,
    /// Run forward, then backward, forever. A breathing idle.
    PingPong,
}

/// A named run of frames.
#[derive(Clone, Debug)]
pub struct Clip {
    /// Name, for looking it up.
    pub name: String,
    /// Atlas region indices, in order.
    pub frames: Vec<usize>,
    /// Frames per second.
    pub fps: f32,
    /// What to do at the end.
    pub playback: Playback,
}

impl Clip {
    /// A clip over explicit frames.
    #[must_use]
    pub fn new(name: &str, frames: Vec<usize>, fps: f32) -> Self {
        Self { name: name.to_owned(), frames, fps: fps.max(0.0), playback: Playback::Loop }
    }

    /// A clip over a consecutive run of atlas indices — the common case, since
    /// a sprite sheet is a grid and an animation is a row of it.
    #[must_use]
    pub fn range(name: &str, first: usize, count: usize, fps: f32) -> Self {
        Self::new(name, (first..first + count).collect(), fps)
    }

    /// Sets the playback mode.
    #[must_use]
    pub fn with_playback(mut self, playback: Playback) -> Self {
        self.playback = playback;
        self
    }

    /// How long one pass takes, in seconds. Zero for a clip that cannot
    /// advance.
    #[must_use]
    pub fn duration(&self) -> f32 {
        if self.fps <= 0.0 || self.frames.is_empty() {
            0.0
        } else {
            self.frames.len() as f32 / self.fps
        }
    }
}

/// Plays a clip.
///
/// Holds the time, not the clip: an animator outlives any one clip, and a
/// character that switches from `idle` to `run` should not reallocate anything.
#[derive(Clone, Debug, Default)]
pub struct Animator {
    elapsed: f32,
    finished: bool,
}

impl Animator {
    /// A new animator at the start of a clip.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Restarts from the first frame.
    ///
    /// Call it when switching clips. Without it, switching from a 20-frame
    /// clip to a 4-frame one at `elapsed = 0.9s` starts the new clip part way
    /// through, which reads as a stutter on every state change.
    pub fn restart(&mut self) {
        self.elapsed = 0.0;
        self.finished = false;
    }

    /// Time since the clip started.
    #[must_use]
    pub const fn elapsed(&self) -> f32 {
        self.elapsed
    }

    /// `true` once a [`Playback::Once`] clip has reached its last frame.
    ///
    /// The signal a game waits on to despawn an explosion.
    #[must_use]
    pub const fn finished(&self) -> bool {
        self.finished
    }

    /// Advances by `dt` seconds and returns the atlas index to draw.
    ///
    /// Returns `None` only for a clip with no frames, which is a content
    /// mistake rather than a state worth drawing something for.
    pub fn advance(&mut self, clip: &Clip, dt: f32) -> Option<usize> {
        if clip.frames.is_empty() {
            return None;
        }
        // A non-finite `dt` — a frame time computed from a stalled clock —
        // would make `elapsed` NaN and freeze the animation permanently.
        if dt.is_finite() && dt > 0.0 {
            self.elapsed += dt;
        }
        let count = clip.frames.len();
        if clip.fps <= 0.0 || count == 1 {
            return clip.frames.first().copied();
        }

        let raw = (self.elapsed * clip.fps) as usize;
        let index = match clip.playback {
            Playback::Loop => raw % count,
            Playback::Once => {
                if raw >= count - 1 {
                    self.finished = true;
                }
                raw.min(count - 1)
            }
            Playback::PingPong => {
                // A full cycle is forward then back, minus the two frames that
                // would otherwise repeat at each end.
                let cycle = count * 2 - 2;
                let position = raw % cycle;
                if position < count {
                    position
                } else {
                    cycle - position
                }
            }
        };
        clip.frames.get(index).copied()
    }

    /// The frame at the current time without advancing.
    #[must_use]
    pub fn current(&self, clip: &Clip) -> Option<usize> {
        let mut peek = self.clone();
        peek.advance(clip, 0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clip(count: usize, playback: Playback) -> Clip {
        Clip::range("test", 0, count, 10.0).with_playback(playback)
    }

    #[test]
    fn a_looping_clip_cycles_forever() {
        let clip = clip(4, Playback::Loop);
        let mut animator = Animator::new();
        let frames: Vec<usize> = (0..8).filter_map(|_| animator.advance(&clip, 0.1)).collect();
        assert_eq!(frames, [1, 2, 3, 0, 1, 2, 3, 0]);
        assert!(!animator.finished(), "a loop never finishes");
    }

    #[test]
    fn a_once_clip_holds_its_last_frame_and_says_it_is_done() {
        // The signal a game waits on to despawn an explosion.
        let clip = clip(3, Playback::Once);
        let mut animator = Animator::new();
        assert_eq!(animator.advance(&clip, 0.1), Some(1));
        assert!(!animator.finished());
        assert_eq!(animator.advance(&clip, 0.1), Some(2));
        assert!(animator.finished());
        assert_eq!(animator.advance(&clip, 5.0), Some(2), "and it stays there");
    }

    #[test]
    fn a_ping_pong_clip_runs_back_without_repeating_the_ends() {
        // 0,1,2,1,0,1,2... A naive implementation shows 2,2 and 0,0 at the
        // turns, which reads as a hitch.
        let clip = clip(3, Playback::PingPong);
        let mut animator = Animator::new();
        let frames: Vec<usize> = (0..8).filter_map(|_| animator.advance(&clip, 0.1)).collect();
        assert_eq!(frames, [1, 2, 1, 0, 1, 2, 1, 0]);
    }

    #[test]
    fn restarting_is_what_makes_switching_clips_not_stutter() {
        // Switching from a 20-frame clip to a 4-frame one at 0.9s would
        // otherwise start the new clip part way through.
        let long = Clip::range("long", 0, 20, 10.0);
        let short = Clip::range("short", 0, 4, 10.0);
        let mut animator = Animator::new();
        for _ in 0..9 {
            animator.advance(&long, 0.1);
        }
        assert_eq!(animator.advance(&short, 0.0), Some(1), "0.9s into a 4-frame clip");
        animator.restart();
        assert_eq!(animator.advance(&short, 0.0), Some(0));
    }

    #[test]
    fn a_single_frame_clip_stays_on_it() {
        let clip = clip(1, Playback::Loop);
        let mut animator = Animator::new();
        assert_eq!(animator.advance(&clip, 100.0), Some(0));
    }

    #[test]
    // Exact zero is the value under test, so an exact comparison is the
    // honest one.
    #[allow(clippy::float_cmp)]
    fn an_empty_clip_yields_nothing_rather_than_panicking() {
        let clip = Clip::new("empty", Vec::new(), 10.0);
        let mut animator = Animator::new();
        assert_eq!(animator.advance(&clip, 0.1), None);
        assert_eq!(clip.duration(), 0.0);
    }

    #[test]
    // Exact zero is the value under test, so an exact comparison is the
    // honest one.
    #[allow(clippy::float_cmp)]
    fn a_zero_rate_clip_holds_its_first_frame() {
        let clip = Clip::range("still", 3, 4, 0.0);
        let mut animator = Animator::new();
        assert_eq!(animator.advance(&clip, 10.0), Some(3));
        assert_eq!(clip.duration(), 0.0);
    }

    #[test]
    fn a_non_finite_timestep_does_not_freeze_the_animation() {
        // A frame time computed from a stalled clock would otherwise make
        // elapsed NaN, and every later frame index with it.
        let clip = clip(4, Playback::Loop);
        let mut animator = Animator::new();
        animator.advance(&clip, f32::NAN);
        animator.advance(&clip, f32::INFINITY);
        animator.advance(&clip, -1.0);
        assert_eq!(animator.advance(&clip, 0.1), Some(1));
        assert!(animator.elapsed().is_finite());
    }

    #[test]
    fn frames_do_not_have_to_be_consecutive() {
        // A sheet where the walk cycle is scattered, which happens as soon as
        // somebody repacks the atlas.
        let clip = Clip::new("scattered", vec![7, 2, 9], 10.0);
        let mut animator = Animator::new();
        assert_eq!(animator.advance(&clip, 0.1), Some(2));
        assert_eq!(animator.advance(&clip, 0.1), Some(9));
        assert_eq!(animator.advance(&clip, 0.1), Some(7));
    }

    #[test]
    fn peeking_does_not_advance() {
        let clip = clip(4, Playback::Loop);
        let mut animator = Animator::new();
        animator.advance(&clip, 0.15);
        assert_eq!(animator.current(&clip), Some(1));
        assert_eq!(animator.current(&clip), Some(1), "peeking twice gives the same frame");
    }

    #[test]
    fn a_clip_reports_how_long_it_takes() {
        assert!((Clip::range("x", 0, 8, 16.0).duration() - 0.5).abs() < 1e-6);
    }
}
