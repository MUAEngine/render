// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Render pass and graphics pipeline.
//!
//! Both are cached by the configuration that produced them, because creating
//! a pipeline is one of the most expensive calls in Vulkan — hundreds of
//! microseconds — and a frame that creates one per draw spends all its time
//! there.

use std::collections::HashMap;

use ash::vk;
use mua_rhi::{CullMode, RhiError};

use crate::render::{vertex_attributes, vertex_bindings, vk_cull};

/// What makes two pipelines different.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PipelineKey {
    /// Colour attachment format.
    pub color_format: vk::Format,
    /// `true` when a depth attachment is bound.
    pub has_depth: bool,
    /// Which facing is discarded.
    pub cull: CullModeKey,
}

/// `CullMode` is not `Hash`, so this mirrors it for cache keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CullModeKey {
    /// Draw both facings.
    None,
    /// Discard back faces.
    Back,
    /// Discard front faces.
    Front,
}

impl From<CullMode> for CullModeKey {
    fn from(m: CullMode) -> Self {
        match m {
            CullMode::None => Self::None,
            CullMode::Back => Self::Back,
            CullMode::Front => Self::Front,
        }
    }
}

impl From<CullModeKey> for CullMode {
    fn from(m: CullModeKey) -> Self {
        match m {
            CullModeKey::None => Self::None,
            CullModeKey::Back => Self::Back,
            CullModeKey::Front => Self::Front,
        }
    }
}

/// Caches render passes and pipelines.
#[derive(Default)]
pub struct PipelineCache {
    passes: HashMap<(vk::Format, bool), vk::RenderPass>,
    pipelines: HashMap<PipelineKey, (vk::Pipeline, vk::PipelineLayout)>,
}

impl PipelineCache {
    /// How many pipelines have been built. Diagnostic — a number that grows
    /// every frame means the cache key is wrong.
    #[must_use]
    pub fn pipeline_count(&self) -> usize {
        self.pipelines.len()
    }

    /// Returns a render pass for this attachment configuration, building it on
    /// first use.
    ///
    /// # Errors
    ///
    /// Returns [`RhiError::DeviceLost`] if creation fails.
    ///
    /// # Safety
    ///
    /// `device` must be live and must be the same device across calls.
    pub unsafe fn render_pass(
        &mut self,
        device: &ash::Device,
        color_format: vk::Format,
        has_depth: bool,
    ) -> Result<vk::RenderPass, RhiError> {
        if let Some(&p) = self.passes.get(&(color_format, has_depth)) {
            return Ok(p);
        }

        let mut attachments = vec![vk::AttachmentDescription::default()
            .format(color_format)
            .samples(vk::SampleCountFlags::TYPE_1)
            // LOAD rather than CLEAR: clearing is a separate operation in this
            // API, so a draw must not discard what a previous draw wrote.
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];

        if has_depth {
            attachments.push(
                vk::AttachmentDescription::default()
                    .format(vk::Format::D32_SFLOAT)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                    .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                    .initial_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                    .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
            );
        }

        let color_ref = [vk::AttachmentReference::default()
            .attachment(0)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let depth_ref = vk::AttachmentReference::default()
            .attachment(1)
            .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);

        let mut subpass = vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color_ref);
        if has_depth {
            subpass = subpass.depth_stencil_attachment(&depth_ref);
        }
        let subpasses = [subpass];

        let info =
            vk::RenderPassCreateInfo::default().attachments(&attachments).subpasses(&subpasses);

        let pass = device
            .create_render_pass(&info, None)
            .map_err(|e| RhiError::DeviceLost { reason: format!("vkCreateRenderPass: {e}") })?;
        self.passes.insert((color_format, has_depth), pass);
        Ok(pass)
    }

    /// Returns a pipeline for this configuration, building it on first use.
    ///
    /// # Errors
    ///
    /// Returns [`RhiError::DeviceLost`] if creation fails.
    ///
    /// # Safety
    ///
    /// `device`, `pass` and the shader modules must be live and consistent.
    pub unsafe fn pipeline(
        &mut self,
        device: &ash::Device,
        pass: vk::RenderPass,
        key: PipelineKey,
        vert: vk::ShaderModule,
        frag: vk::ShaderModule,
    ) -> Result<(vk::Pipeline, vk::PipelineLayout), RhiError> {
        if let Some(&p) = self.pipelines.get(&key) {
            return Ok(p);
        }

        let push_range = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
            .offset(0)
            .size(80)];
        let layout_info = vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push_range);
        let layout = device
            .create_pipeline_layout(&layout_info, None)
            .map_err(|e| RhiError::DeviceLost { reason: format!("vkCreatePipelineLayout: {e}") })?;

        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vert)
                .name(c"main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(frag)
                .name(c"main"),
        ];

        let bindings = vertex_bindings();
        let attributes = vertex_attributes();
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&bindings)
            .vertex_attribute_descriptions(&attributes);

        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);

        // Viewport and scissor are dynamic, so one pipeline serves every
        // target size — otherwise a window resize would rebuild every
        // pipeline it has.
        let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
        let viewport_state =
            vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);

        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk_cull(key.cull.into()))
            // The engine's front faces wind counter-clockwise, and Vulkan's
            // framebuffer origin is top-left like the engine's — so unlike GL,
            // no flip is involved and CCW is CCW.
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .line_width(1.0);

        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);

        let depth_state = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(key.has_depth)
            .depth_write_enable(key.has_depth)
            .depth_compare_op(vk::CompareOp::LESS)
            .min_depth_bounds(0.0)
            .max_depth_bounds(1.0);

        let blend_attachment = [vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)
            .blend_enable(false)];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachment);

        let info = [vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&assembly)
            .viewport_state(&viewport_state)
            .rasterization_state(&raster)
            .multisample_state(&multisample)
            .depth_stencil_state(&depth_state)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic)
            .layout(layout)
            .render_pass(pass)
            .subpass(0)];

        let pipelines = device
            .create_graphics_pipelines(vk::PipelineCache::null(), &info, None)
            .map_err(|(_, e)| {
                device.destroy_pipeline_layout(layout, None);
                RhiError::DeviceLost { reason: format!("vkCreateGraphicsPipelines: {e}") }
            })?;
        let pipeline = pipelines[0];

        self.pipelines.insert(key, (pipeline, layout));
        Ok((pipeline, layout))
    }

    /// Destroys everything cached.
    ///
    /// # Safety
    ///
    /// `device` must be live and idle.
    pub unsafe fn destroy(&mut self, device: &ash::Device) {
        for (pipeline, layout) in self.pipelines.values() {
            device.destroy_pipeline(*pipeline, None);
            device.destroy_pipeline_layout(*layout, None);
        }
        for pass in self.passes.values() {
            device.destroy_render_pass(*pass, None);
        }
        self.pipelines.clear();
        self.passes.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cull_mode_keys_round_trip() {
        for m in [CullMode::None, CullMode::Back, CullMode::Front] {
            let k: CullModeKey = m.into();
            let back: CullMode = k.into();
            assert_eq!(back, m);
        }
    }

    #[test]
    fn pipeline_keys_distinguish_what_matters() {
        let base = PipelineKey {
            color_format: vk::Format::R8G8B8A8_UNORM,
            has_depth: true,
            cull: CullModeKey::Back,
        };
        assert_eq!(base, base);
        assert_ne!(base, PipelineKey { has_depth: false, ..base });
        assert_ne!(base, PipelineKey { cull: CullModeKey::None, ..base });
        assert_ne!(base, PipelineKey { color_format: vk::Format::R8G8B8A8_SRGB, ..base });
    }

    #[test]
    fn an_empty_cache_reports_nothing_built() {
        assert_eq!(PipelineCache::default().pipeline_count(), 0);
    }
}
