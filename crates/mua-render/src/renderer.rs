// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Executing a declared frame on a device.

use std::collections::HashMap;

use mua_core::GraphError;
use mua_rhi::{Device, DrawCall, RhiError, TextureDesc, TextureUsage};

use crate::frame::{full_viewport, Frame, PassKind, TextureHandle};

/// Why a frame could not be rendered.
#[derive(Debug)]
#[non_exhaustive]
pub enum RenderError {
    /// The declarations were contradictory.
    Graph(GraphError),
    /// The device rejected something.
    Rhi(RhiError),
    /// A pass declared no colour target.
    MissingTarget {
        /// The pass.
        pass: String,
    },
}

impl std::fmt::Display for RenderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Graph(e) => write!(f, "frame graph: {e}"),
            Self::Rhi(e) => write!(f, "device: {e}"),
            Self::MissingTarget { pass } => write!(
                f,
                "pass '{pass}' has no colour target. Call .writes(texture) before \
                 .clear() or .draw()."
            ),
        }
    }
}

impl std::error::Error for RenderError {}

impl From<GraphError> for RenderError {
    fn from(e: GraphError) -> Self {
        Self::Graph(e)
    }
}

impl From<RhiError> for RenderError {
    fn from(e: RhiError) -> Self {
        Self::Rhi(e)
    }
}

/// What a rendered frame cost.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrameStats {
    /// Passes that ran.
    pub passes_executed: u64,
    /// Passes the graph culled because nothing consumes them.
    pub passes_culled: u64,
    /// Textures actually allocated on the device.
    pub textures_allocated: u64,
    /// Distinct memory slots the graph decided on.
    ///
    /// Fewer than `textures_allocated` means aliasing is working.
    pub memory_slots: usize,
    /// Transient bytes after aliasing.
    pub peak_bytes: u64,
    /// Triangles submitted.
    pub triangles: u64,
}

/// Renders declared frames on a device.
///
/// Generic over the backend, so the frame graph costs nothing at the seam.
pub struct Renderer<D: Device> {
    device: D,
    stats: FrameStats,
    /// Textures the last executed frame produced, kept so they can be read
    /// back. A real engine recycles these across frames; holding one frame's
    /// worth is the smallest thing that makes readback possible.
    last_textures: HashMap<mua_core::ResourceId, D::Texture>,
}

impl<D: Device> Renderer<D> {
    /// A renderer on `device`.
    pub fn new(device: D) -> Self {
        Self {
            device,
            stats: FrameStats {
                passes_executed: 0,
                passes_culled: 0,
                textures_allocated: 0,
                memory_slots: 0,
                peak_bytes: 0,
                triangles: 0,
            },
            last_textures: HashMap::new(),
        }
    }

    /// The device, for operations the frame graph does not cover.
    pub const fn device(&self) -> &D {
        &self.device
    }

    /// The device, mutably.
    pub const fn device_mut(&mut self) -> &mut D {
        &mut self.device
    }

    /// Cumulative statistics.
    #[inline]
    pub const fn stats(&self) -> FrameStats {
        self.stats
    }

    /// Begins declaring a frame.
    #[allow(clippy::unused_self)]
    pub fn begin_frame(&self, width: u32, height: u32) -> Frame {
        Frame::new(width, height)
    }

    /// Compiles and executes a frame.
    ///
    /// `outputs` are the textures the frame must produce. Passes nothing
    /// reachable from them are culled and never touch the device — which is
    /// the point of declaring rather than calling.
    ///
    /// # Errors
    ///
    /// Returns [`RenderError::Graph`] when the declarations are contradictory,
    /// [`RenderError::Rhi`] when the device rejects something, or
    /// [`RenderError::MissingTarget`] when a pass has no colour target.
    pub fn execute(
        &mut self,
        frame: Frame,
        outputs: &[TextureHandle],
    ) -> Result<FrameStats, RenderError> {
        let Frame { graph, passes, textures, .. } = frame;
        let output_ids: Vec<_> = outputs.iter().map(|t| t.id).collect();
        let compiled = graph.compile(&output_ids)?;

        // Only allocate textures the surviving passes actually touch. A culled
        // branch should cost nothing, including its memory.
        let order = compiled.order();
        let mut needed: std::collections::HashSet<_> = std::collections::HashSet::new();
        for &pass in order {
            let index = pass.index() as usize;
            let Some(declared) = passes.get(index) else { continue };
            if let Some(t) = declared.target {
                needed.insert(t.id);
            }
            if let PassKind::Draw { depth: Some(d), .. } = &declared.kind {
                needed.insert(d.id);
            }
        }

        let mut allocated: HashMap<_, D::Texture> = HashMap::new();
        for handle in &textures {
            if !needed.contains(&handle.id) {
                continue;
            }
            let texture = self.device.create_texture(&TextureDesc {
                label: compiled.resource_name(handle.id),
                width: handle.width,
                height: handle.height,
                format: handle.format,
                usage: TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC,
            })?;
            allocated.insert(handle.id, texture);
        }

        let mut stats = FrameStats {
            passes_executed: 0,
            passes_culled: compiled.culled().len() as u64,
            textures_allocated: allocated.len() as u64,
            memory_slots: compiled.slot_count(),
            peak_bytes: compiled.peak_bytes(),
            triangles: 0,
        };

        for &pass in order {
            let index = pass.index() as usize;
            let Some(declared) = passes.get(index) else { continue };
            let Some(target_handle) = declared.target else {
                return Err(RenderError::MissingTarget { pass: declared.name.clone() });
            };

            match &declared.kind {
                PassKind::Clear { value } => {
                    let Some(target) = allocated.get_mut(&target_handle.id) else { continue };
                    self.device.clear(target, *value)?;
                }
                PassKind::Draw { vertices, indices, transform, cull, depth } => {
                    // The colour and depth targets are different entries, but
                    // the borrow checker cannot see that through the map — so
                    // the depth texture is taken out for the call and put back.
                    let mut depth_texture = depth.and_then(|d| allocated.remove(&d.id));
                    let result = allocated.get_mut(&target_handle.id).map_or(Ok(()), |target| {
                        self.device.draw_indexed(
                            target,
                            depth_texture.as_mut(),
                            &DrawCall {
                                vertices,
                                indices,
                                viewport: full_viewport(target_handle),
                                cull: *cull,
                            },
                            transform,
                        )
                    });
                    if let (Some(d), Some(texture)) = (depth, depth_texture) {
                        allocated.insert(d.id, texture);
                    }
                    result?;
                    stats.triangles += (indices.len() / 3) as u64;
                }
            }
            stats.passes_executed += 1;
        }

        self.device.finish_blocking()?;
        self.last_textures = allocated;

        self.stats.passes_executed += stats.passes_executed;
        self.stats.passes_culled += stats.passes_culled;
        self.stats.textures_allocated += stats.textures_allocated;
        self.stats.triangles += stats.triangles;
        self.stats.memory_slots = stats.memory_slots;
        self.stats.peak_bytes = stats.peak_bytes;
        Ok(stats)
    }

    /// Reads back a texture the last frame produced.
    ///
    /// # Errors
    ///
    /// Returns [`RenderError::Rhi`] if the device cannot read it back, or
    /// [`RenderError::MissingTarget`] if the handle was not part of the last
    /// frame — a culled texture is never allocated, so asking for one is a
    /// mistake worth reporting rather than silently returning nothing.
    pub fn read_texture(&mut self, handle: TextureHandle) -> Result<Vec<u8>, RenderError> {
        let Some(texture) = self.last_textures.remove(&handle.id) else {
            return Err(RenderError::MissingTarget {
                pass: format!("texture {:?} was not produced by the last frame", handle.id),
            });
        };
        let pixels = self.device.read_texture(&texture)?;
        self.last_textures.insert(handle.id, texture);
        Ok(pixels)
    }
}
