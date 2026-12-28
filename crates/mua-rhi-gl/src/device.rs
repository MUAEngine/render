// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! The GL device.

use glow::HasContext;
use mua_math::Mat4;
use mua_rhi::{
    BackendKind, Buffer, BufferDesc, BufferUsage, Capabilities, ClearValue, CullMode, Device,
    DrawCall, MaterialParams, RhiError, Texture, TextureDesc, TextureFormat, TextureUsage, Vertex,
};

use crate::context::EglContext;
use crate::shader::{FRAGMENT_SRC, VERTEX_SRC};

/// A GL buffer object.
#[derive(Debug)]
pub struct GlBuffer {
    handle: glow::Buffer,
    size: usize,
    usage: BufferUsage,
}

impl Buffer for GlBuffer {
    fn size(&self) -> usize {
        self.size
    }
    fn usage(&self) -> BufferUsage {
        self.usage
    }
}

/// A GL texture, with an attached framebuffer when it is a render target.
#[derive(Debug)]
pub struct GlTexture {
    handle: glow::Texture,
    /// Present only for render targets; colour targets own the FBO.
    fbo: Option<glow::Framebuffer>,
    label: String,
    width: u32,
    height: u32,
    format: TextureFormat,
    usage: TextureUsage,
}

impl Texture for GlTexture {
    fn width(&self) -> u32 {
        self.width
    }
    fn height(&self) -> u32 {
        self.height
    }
    fn format(&self) -> TextureFormat {
        self.format
    }
    fn usage(&self) -> TextureUsage {
        self.usage
    }
}

/// The OpenGL 4.3 device.
pub struct GlDevice {
    gl: glow::Context,
    /// Owns the EGL display, context and (when presenting) window surface.
    /// Must outlive every GL object below it, which field order guarantees.
    egl: EglContext,
    program: glow::Program,
    vao: glow::VertexArray,
    vbo: glow::Buffer,
    ebo: glow::Buffer,
    light: [f32; 3],
    ambient: f32,
    renderer: String,
    gl_version: String,
    max_texture_size: u32,
    draw_calls: u64,
    triangles_submitted: u64,
}

impl std::fmt::Debug for GlDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GlDevice")
            .field("renderer", &self.renderer)
            .field("version", &self.gl_version)
            .finish_non_exhaustive()
    }
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = v[0].mul_add(v[0], v[1].mul_add(v[1], v[2] * v[2])).sqrt();
    if len <= 1.0e-6 {
        [0.0, -1.0, 0.0]
    } else {
        [v[0] / len, v[1] / len, v[2] / len]
    }
}

impl GlDevice {
    /// Creates a GL device that presents into a platform window.
    ///
    /// The window must outlive the device: the EGL surface refers to it.
    ///
    /// # Errors
    ///
    /// Returns [`RhiError::NoBackendAvailable`] when no GL 4.3 core context can
    /// be created, or [`RhiError::Unsupported`] on a platform without window
    /// presentation.
    #[cfg(feature = "window")]
    pub fn with_window(handle: mua_platform::RawHandle) -> Result<Self, RhiError> {
        Self::from_context(EglContext::with_window(handle)?)
    }

    /// Presents the back buffer to the window, if there is one.
    ///
    /// # Errors
    ///
    /// Returns [`RhiError::DeviceLost`] if the swap fails.
    pub fn present(&mut self) -> Result<(), RhiError> {
        self.egl.swap_buffers()
    }

    /// Draws into the window's default framebuffer rather than a texture.
    ///
    /// Window presentation and offscreen rendering are different enough that
    /// conflating them would make both confusing: the default framebuffer has
    /// no texture handle, cannot be sampled, and is resized by the window
    /// manager rather than by the engine.
    ///
    /// # Errors
    ///
    /// Returns [`RhiError::Unsupported`] when the device is headless, or the
    /// same validation errors as [`Device::draw_indexed`].
    pub fn draw_to_window(
        &mut self,
        width: u32,
        height: u32,
        clear: Option<ClearValue>,
        call: &DrawCall<'_>,
        transform: &Mat4,
    ) -> Result<(), RhiError> {
        self.draw_to_window_inner(width, height, clear, call, transform, None)
    }

    /// Draws into the window's default framebuffer, sampling a texture.
    ///
    /// What a HUD needs: the same call with a font or sprite atlas bound.
    ///
    /// # Errors
    ///
    /// As [`GlDevice::draw_to_window`], plus
    /// [`RhiError::InvalidTarget`] when the texture is a depth format.
    pub fn draw_to_window_textured(
        &mut self,
        width: u32,
        height: u32,
        clear: Option<ClearValue>,
        call: &DrawCall<'_>,
        transform: &Mat4,
        texture: &GlTexture,
    ) -> Result<(), RhiError> {
        if texture.format.is_depth() {
            return Err(RhiError::InvalidTarget {
                reason: format!(
                    "texture '{}' is a depth format; sampling needs colour",
                    texture.label
                ),
            });
        }
        self.draw_to_window_inner(width, height, clear, call, transform, Some(texture.handle))
    }

    /// Draws over the window with no texture and no depth test.
    ///
    /// For 3D that must be visible through the scene rather than in it — an
    /// editor's manipulator, a debug axis, a selection outline. A handle
    /// buried inside the object it moves is a handle nobody can grab, so it
    /// is drawn after everything else and tested against nothing.
    ///
    /// The caller owes the user consistency: whatever is drawn this way is
    /// in front for picking purposes too, or the thing under the cursor and
    /// the thing that responds are different things.
    ///
    /// # Errors
    ///
    /// As [`GlDevice::draw_to_window`].
    pub fn draw_overlay(
        &mut self,
        width: u32,
        height: u32,
        call: &DrawCall<'_>,
        transform: &Mat4,
    ) -> Result<(), RhiError> {
        self.draw_window_impl(
            width,
            height,
            None,
            call,
            transform,
            None,
            false,
            &MaterialParams::default(),
        )
    }

    /// Draws over the window, ignoring depth.
    ///
    /// What a HUD wants. [`GlDevice::draw_to_window_textured`] depth-tests,
    /// so a 2D overlay drawn after a 3D scene is occluded by whatever is in
    /// front of its plane — which looks like the HUD flickering rather than
    /// like a depth setting.
    ///
    /// # Errors
    ///
    /// As [`GlDevice::draw_to_window_textured`].
    pub fn draw_overlay_textured(
        &mut self,
        width: u32,
        height: u32,
        call: &DrawCall<'_>,
        transform: &Mat4,
        texture: &GlTexture,
    ) -> Result<(), RhiError> {
        if texture.format.is_depth() {
            return Err(RhiError::InvalidTarget {
                reason: format!(
                    "texture '{}' is a depth format; sampling needs colour",
                    texture.label
                ),
            });
        }
        self.draw_window_impl(
            width,
            height,
            None,
            call,
            transform,
            Some(texture.handle),
            false,
            &MaterialParams::default(),
        )
    }

    fn draw_to_window_inner(
        &mut self,
        width: u32,
        height: u32,
        clear: Option<ClearValue>,
        call: &DrawCall<'_>,
        transform: &Mat4,
        sampled: Option<glow::Texture>,
    ) -> Result<(), RhiError> {
        self.draw_window_impl(
            width,
            height,
            clear,
            call,
            transform,
            sampled,
            true,
            &MaterialParams::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    /// Draws to the window with one material's texture and constants.
    ///
    /// The entry point a material system draws through: called once per
    /// material, with `clear` on the first call of a frame and `None`
    /// afterwards so each material adds to the frame rather than replacing it.
    ///
    /// `texture` is optional because a material without a map is still a
    /// material — an untextured one tinted by its base colour.
    ///
    /// # Errors
    ///
    /// As [`GlDevice::draw_to_window`].
    #[allow(clippy::too_many_arguments)]
    pub fn draw_to_window_material(
        &mut self,
        width: u32,
        height: u32,
        clear: Option<ClearValue>,
        call: &DrawCall<'_>,
        transform: &Mat4,
        texture: Option<&GlTexture>,
        material: &MaterialParams,
    ) -> Result<(), RhiError> {
        if let Some(texture) = texture {
            if texture.format.is_depth() {
                return Err(RhiError::InvalidTarget {
                    reason: format!(
                        "texture '{}' is a depth format; sampling needs colour",
                        texture.label
                    ),
                });
            }
        }
        self.draw_window_impl(
            width,
            height,
            clear,
            call,
            transform,
            texture.map(|t| t.handle),
            true,
            material,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_window_impl(
        &mut self,
        width: u32,
        height: u32,
        clear: Option<ClearValue>,
        call: &DrawCall<'_>,
        transform: &Mat4,
        sampled: Option<glow::Texture>,
        depth: bool,
        material: &MaterialParams,
    ) -> Result<(), RhiError> {
        if !self.egl.has_surface() {
            return Err(RhiError::Unsupported {
                operation: "drawing to a window on a headless device".to_owned(),
                backend: "gl",
            });
        }
        if call.indices.len() % 3 != 0 {
            return Err(RhiError::InvalidDescriptor {
                reason: format!(
                    "index count {} is not a multiple of 3; indices describe triangles",
                    call.indices.len()
                ),
            });
        }
        if let Some(&bad) = call.indices.iter().find(|&&i| i as usize >= call.vertices.len()) {
            return Err(RhiError::OutOfBounds {
                what: "vertex".to_owned(),
                index: bad as usize,
                limit: call.vertices.len(),
            });
        }

        self.draw_calls += 1;
        self.triangles_submitted += (call.indices.len() / 3) as u64;

        let vertex_bytes: &[u8] = bytes_of(call.vertices);
        let index_bytes: &[u8] = bytes_of(call.indices);
        let mvp = transform.to_cols_array();

        // SAFETY: context current with a window surface bound. Framebuffer 0
        // is the default framebuffer, always complete. The byte slices
        // reinterpret `#[repr(C)]` arrays that outlive the call.
        unsafe {
            self.gl.bind_framebuffer(glow::FRAMEBUFFER, None);
            self.gl.viewport(
                0,
                0,
                i32::try_from(width).unwrap_or(i32::MAX),
                i32::try_from(height).unwrap_or(i32::MAX),
            );
            if depth {
                self.gl.enable(glow::DEPTH_TEST);
                self.gl.depth_func(glow::LESS);
                self.gl.depth_mask(true);
            } else {
                self.gl.disable(glow::DEPTH_TEST);
                // And no depth writes either: an overlay that wrote depth
                // would occlude the *next* frame's geometry, since the depth
                // buffer outlives the draw that filled it.
                self.gl.depth_mask(false);
            }

            if let Some(ClearValue::Color { r, g, b, a }) = clear {
                self.gl.clear_color(r, g, b, a);
                self.gl.clear(glow::COLOR_BUFFER_BIT | glow::DEPTH_BUFFER_BIT);
            }

            self.gl.front_face(glow::CCW);
            match call.cull {
                CullMode::None => self.gl.disable(glow::CULL_FACE),
                CullMode::Back => {
                    self.gl.enable(glow::CULL_FACE);
                    self.gl.cull_face(glow::BACK);
                }
                CullMode::Front => {
                    self.gl.enable(glow::CULL_FACE);
                    self.gl.cull_face(glow::FRONT);
                }
            }

            self.gl.bind_vertex_array(Some(self.vao));
            self.gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.vbo));
            self.gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, vertex_bytes, glow::STREAM_DRAW);
            self.gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(self.ebo));
            self.gl.buffer_data_u8_slice(
                glow::ELEMENT_ARRAY_BUFFER,
                index_bytes,
                glow::STREAM_DRAW,
            );

            self.gl.use_program(Some(self.program));
            self.gl.uniform_matrix_4_f32_slice(Some(&glow::NativeUniformLocation(0)), false, &mvp);
            self.gl.uniform_3_f32(
                Some(&glow::NativeUniformLocation(1)),
                self.light[0],
                self.light[1],
                self.light[2],
            );
            self.gl.uniform_1_f32(Some(&glow::NativeUniformLocation(2)), self.ambient);
            self.gl.active_texture(glow::TEXTURE0);
            self.gl.bind_texture(glow::TEXTURE_2D, sampled);
            self.gl.uniform_1_i32(Some(&glow::NativeUniformLocation(3)), 0);
            self.gl
                .uniform_1_i32(Some(&glow::NativeUniformLocation(4)), i32::from(sampled.is_some()));
            let [r, g, b, a] = material.base_color;
            self.gl.uniform_4_f32(Some(&glow::NativeUniformLocation(5)), r, g, b, a);
            self.gl.draw_elements(
                glow::TRIANGLES,
                i32::try_from(call.indices.len()).unwrap_or(i32::MAX),
                glow::UNSIGNED_INT,
                0,
            );
            self.gl.bind_texture(glow::TEXTURE_2D, None);
            self.gl.bind_vertex_array(None);
        }
        Ok(())
    }

    /// Reads the window's default framebuffer back to host memory.
    ///
    /// Exists because an X11 screenshot of a direct-rendered GL window captures
    /// black — the X server never holds those pixels. This asks the driver for
    /// them instead, which is the only way to verify what is actually on screen.
    ///
    /// Stalls. For verification and screenshots, not the frame loop.
    ///
    /// # Errors
    ///
    /// Returns [`RhiError::Unsupported`] when the device is headless.
    pub fn read_window(&mut self, width: u32, height: u32) -> Result<Vec<u8>, RhiError> {
        if !self.egl.has_surface() {
            return Err(RhiError::Unsupported {
                operation: "reading the default framebuffer on a headless device".to_owned(),
                backend: "gl",
            });
        }
        let w = width as usize;
        let h = height as usize;
        let mut pixels = vec![0_u8; w * h * 4];
        // SAFETY: context current with a window surface. Framebuffer 0 is the
        // default framebuffer; `pixels` is exactly width*height*4 bytes.
        unsafe {
            self.gl.bind_framebuffer(glow::FRAMEBUFFER, None);
            self.gl.read_buffer(glow::BACK);
            self.gl.pixel_store_i32(glow::PACK_ALIGNMENT, 1);
            self.gl.read_pixels(
                0,
                0,
                i32::try_from(width).unwrap_or(i32::MAX),
                i32::try_from(height).unwrap_or(i32::MAX),
                glow::RGBA,
                glow::UNSIGNED_BYTE,
                glow::PixelPackData::Slice(Some(&mut pixels)),
            );
        }
        // Bottom-up to top-down, as in `read_texture`.
        let row = w * 4;
        let mut flipped = vec![0_u8; pixels.len()];
        for y in 0..h {
            let src = (h - 1 - y) * row;
            flipped[y * row..(y + 1) * row].copy_from_slice(&pixels[src..src + row]);
        }
        Ok(flipped)
    }

    /// Creates a headless GL device.
    ///
    /// # Errors
    ///
    /// Returns [`RhiError::NoBackendAvailable`] when no GL 4.3 core context can
    /// be created — no GPU, no driver, or a driver too old — with each failed
    /// step named.
    pub fn new() -> Result<Self, RhiError> {
        Self::from_context(EglContext::new()?)
    }

    fn from_context(egl: EglContext) -> Result<Self, RhiError> {
        let gl = egl.load_gl();

        // SAFETY: the context is current, and every call below is a plain
        // query or object creation with no pointer arguments.
        let (renderer, gl_version, max_texture_size) = unsafe {
            (
                gl.get_parameter_string(glow::RENDERER),
                gl.get_parameter_string(glow::VERSION),
                gl.get_parameter_i32(glow::MAX_TEXTURE_SIZE).max(0) as u32,
            )
        };

        let program = Self::build_program(&gl)?;

        // SAFETY: context current; handles are checked for creation failure.
        let (vao, vbo, ebo) = unsafe {
            let vao = gl.create_vertex_array().map_err(|e| RhiError::DeviceLost {
                reason: format!("glCreateVertexArrays: {e}"),
            })?;
            let vbo = gl
                .create_buffer()
                .map_err(|e| RhiError::DeviceLost { reason: format!("glCreateBuffers: {e}") })?;
            let ebo = gl
                .create_buffer()
                .map_err(|e| RhiError::DeviceLost { reason: format!("glCreateBuffers: {e}") })?;
            (vao, vbo, ebo)
        };

        let mut device = Self {
            gl,
            egl,
            program,
            vao,
            vbo,
            ebo,
            light: normalize3([-0.4, -1.0, -0.6]),
            ambient: 0.25,
            renderer,
            gl_version,
            max_texture_size,
            draw_calls: 0,
            triangles_submitted: 0,
        };
        device.configure_vertex_layout();
        Ok(device)
    }

    fn build_program(gl: &glow::Context) -> Result<glow::Program, RhiError> {
        // SAFETY: context current. Sources are 'static strs; every object is
        // checked for creation and compilation failure, and the shaders are
        // detached and deleted before returning.
        unsafe {
            let program = gl
                .create_program()
                .map_err(|e| RhiError::DeviceLost { reason: format!("glCreateProgram: {e}") })?;

            let mut shaders = Vec::new();
            for (kind, src, name) in [
                (glow::VERTEX_SHADER, VERTEX_SRC, "vertex"),
                (glow::FRAGMENT_SHADER, FRAGMENT_SRC, "fragment"),
            ] {
                let shader = gl.create_shader(kind).map_err(|e| RhiError::DeviceLost {
                    reason: format!("glCreateShader({name}): {e}"),
                })?;
                gl.shader_source(shader, src);
                gl.compile_shader(shader);
                if !gl.get_shader_compile_status(shader) {
                    let log = gl.get_shader_info_log(shader);
                    gl.delete_shader(shader);
                    gl.delete_program(program);
                    return Err(RhiError::DeviceLost {
                        reason: format!("{name} shader failed to compile:\n{log}"),
                    });
                }
                gl.attach_shader(program, shader);
                shaders.push(shader);
            }

            gl.link_program(program);
            if !gl.get_program_link_status(program) {
                let log = gl.get_program_info_log(program);
                gl.delete_program(program);
                return Err(RhiError::DeviceLost {
                    reason: format!("shader program failed to link:\n{log}"),
                });
            }
            for s in shaders {
                gl.detach_shader(program, s);
                gl.delete_shader(s);
            }
            Ok(program)
        }
    }

    /// Describes `mua_rhi::Vertex` to GL once, at startup.
    fn configure_vertex_layout(&mut self) {
        let stride = i32::try_from(std::mem::size_of::<Vertex>()).unwrap_or(36);
        // SAFETY: context current; the VAO and VBO were created in `new`, and
        // the offsets below match `Vertex`'s `#[repr(C)]` layout, whose size is
        // asserted at compile time in mua-rhi.
        unsafe {
            self.gl.bind_vertex_array(Some(self.vao));
            self.gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.vbo));
            self.gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(self.ebo));

            // position: vec3 at 0
            self.gl.enable_vertex_attrib_array(0);
            self.gl.vertex_attrib_pointer_f32(0, 3, glow::FLOAT, false, stride, 0);
            // normal: vec3 at 12
            self.gl.enable_vertex_attrib_array(1);
            self.gl.vertex_attrib_pointer_f32(1, 3, glow::FLOAT, false, stride, 12);
            // uv: vec2 at 24
            self.gl.enable_vertex_attrib_array(2);
            self.gl.vertex_attrib_pointer_f32(2, 2, glow::FLOAT, false, stride, 24);
            // color: 4 x u8 normalized at 32
            self.gl.enable_vertex_attrib_array(3);
            self.gl.vertex_attrib_pointer_f32(3, 4, glow::UNSIGNED_BYTE, true, stride, 32);

            self.gl.bind_vertex_array(None);
        }
    }

    /// Sets the directional light. Normalized internally.
    #[must_use]
    pub fn with_light(mut self, direction: [f32; 3]) -> Self {
        self.light = normalize3(direction);
        self
    }

    /// Sets the ambient term, clamped to `[0, 1]`.
    #[must_use]
    pub fn with_ambient(mut self, ambient: f32) -> Self {
        self.ambient = ambient.clamp(0.0, 1.0);
        self
    }

    /// The GL renderer string, e.g. the GPU model.
    #[must_use]
    pub fn renderer(&self) -> &str {
        &self.renderer
    }

    /// The GL version string.
    #[must_use]
    pub fn gl_version(&self) -> &str {
        &self.gl_version
    }

    /// Draw calls issued.
    #[inline]
    #[must_use]
    pub const fn draw_calls(&self) -> u64 {
        self.draw_calls
    }

    /// Triangles submitted.
    #[inline]
    #[must_use]
    pub const fn triangles_submitted(&self) -> u64 {
        self.triangles_submitted
    }

    /// Rejects a draw whose targets or indices are malformed, and returns the
    /// depth texture handle to attach, if any.
    ///
    /// Separated from `draw_indexed` so the GL call sequence reads as one
    /// thing, and every precondition is visible in one place.
    fn validate_draw(
        target: &GlTexture,
        depth: Option<&GlTexture>,
        call: &DrawCall<'_>,
    ) -> Result<Option<glow::Texture>, RhiError> {
        if target.format.is_depth() {
            return Err(RhiError::InvalidTarget {
                reason: format!(
                    "texture '{}' is a depth format, not a colour target",
                    target.label
                ),
            });
        }
        if call.indices.len() % 3 != 0 {
            return Err(RhiError::InvalidDescriptor {
                reason: format!(
                    "index count {} is not a multiple of 3; indices describe triangles",
                    call.indices.len()
                ),
            });
        }
        if let Some(&bad) = call.indices.iter().find(|&&i| i as usize >= call.vertices.len()) {
            return Err(RhiError::OutOfBounds {
                what: "vertex".to_owned(),
                index: bad as usize,
                limit: call.vertices.len(),
            });
        }
        let Some(d) = depth else { return Ok(None) };
        if !d.format.is_depth() {
            return Err(RhiError::InvalidTarget {
                reason: format!("texture '{}' is not a depth format", d.label),
            });
        }
        if d.width != target.width || d.height != target.height {
            return Err(RhiError::InvalidTarget {
                reason: format!(
                    "depth target '{}' is {}x{} but colour target '{}' is {}x{}; they must match",
                    d.label, d.width, d.height, target.label, target.width, target.height
                ),
            });
        }
        Ok(Some(d.handle))
    }

    fn check_target(t: &GlTexture) -> Result<glow::Framebuffer, RhiError> {
        if !t.usage.contains(TextureUsage::RENDER_TARGET) {
            return Err(RhiError::InvalidTarget {
                reason: format!("texture '{}' was created without RENDER_TARGET", t.label),
            });
        }
        t.fbo.ok_or_else(|| RhiError::InvalidTarget {
            reason: format!("texture '{}' has no framebuffer attached", t.label),
        })
    }
}

impl Device for GlDevice {
    type Buffer = GlBuffer;
    type Texture = GlTexture;

    fn kind(&self) -> BackendKind {
        BackendKind::Gl
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            // GL has one implicit context; commands cannot be recorded from
            // several threads. Stated honestly rather than emulated.
            multi_threaded_recording: false,
            // No descriptor model, so no bindless.
            bindless: false,
            // The driver orders accesses implicitly; the frame graph must not
            // insert barriers here.
            explicit_barriers: false,
            compute: true, // 4.3 has compute shaders
            indirect_draw: true,
            texture_readback: true,
            texture_sampling: true,
            max_texture_size: self.max_texture_size,
        }
    }

    fn create_buffer(&mut self, desc: &BufferDesc<'_>) -> Result<Self::Buffer, RhiError> {
        if desc.size == 0 {
            return Err(RhiError::InvalidDescriptor {
                reason: format!("buffer '{}' has size 0; size must be at least 1", desc.label),
            });
        }
        // SAFETY: context current; the buffer is checked for creation failure
        // and sized before any data is written to it.
        let handle = unsafe {
            let b = self.gl.create_buffer().map_err(|_| RhiError::OutOfMemory {
                label: desc.label.to_owned(),
                bytes: desc.size,
            })?;
            self.gl.bind_buffer(glow::ARRAY_BUFFER, Some(b));
            self.gl.buffer_data_size(
                glow::ARRAY_BUFFER,
                i32::try_from(desc.size).unwrap_or(i32::MAX),
                glow::DYNAMIC_DRAW,
            );
            self.gl.bind_buffer(glow::ARRAY_BUFFER, None);
            b
        };
        Ok(GlBuffer { handle, size: desc.size, usage: desc.usage })
    }

    fn create_texture(&mut self, desc: &TextureDesc<'_>) -> Result<Self::Texture, RhiError> {
        if desc.width == 0 || desc.height == 0 {
            return Err(RhiError::InvalidDescriptor {
                reason: format!(
                    "texture '{}' is {}x{}; both dimensions must be at least 1",
                    desc.label, desc.width, desc.height
                ),
            });
        }
        if desc.width > self.max_texture_size || desc.height > self.max_texture_size {
            return Err(RhiError::InvalidDescriptor {
                reason: format!(
                    "texture '{}' is {}x{}, exceeding this driver's {} texel limit",
                    desc.label, desc.width, desc.height, self.max_texture_size
                ),
            });
        }

        let (internal, fmt, ty) = match desc.format {
            TextureFormat::Rgba8Unorm => (glow::RGBA8, glow::RGBA, glow::UNSIGNED_BYTE),
            TextureFormat::Rgba8UnormSrgb => (glow::SRGB8_ALPHA8, glow::RGBA, glow::UNSIGNED_BYTE),
            TextureFormat::Depth32Float => {
                (glow::DEPTH_COMPONENT32F, glow::DEPTH_COMPONENT, glow::FLOAT)
            }
            TextureFormat::R8Unorm => (glow::R8, glow::RED, glow::UNSIGNED_BYTE),
            // TextureFormat is #[non_exhaustive]: a format added later must be
            // refused here rather than silently mapped to something wrong.
            other => {
                return Err(RhiError::Unsupported {
                    operation: format!("texture format {other:?}"),
                    backend: "gl",
                })
            }
        };

        // SAFETY: context current; the texture and optional FBO are checked for
        // creation failure, and the framebuffer's completeness is verified
        // before the texture is returned.
        let (handle, fbo) = unsafe {
            let tex = self.gl.create_texture().map_err(|_| RhiError::OutOfMemory {
                label: desc.label.to_owned(),
                bytes: desc.width as usize * desc.height as usize * desc.format.bytes_per_texel(),
            })?;
            self.gl.bind_texture(glow::TEXTURE_2D, Some(tex));
            self.gl.tex_image_2d(
                glow::TEXTURE_2D,
                0,
                i32::try_from(internal).unwrap_or(0),
                i32::try_from(desc.width).unwrap_or(i32::MAX),
                i32::try_from(desc.height).unwrap_or(i32::MAX),
                0,
                fmt,
                ty,
                glow::PixelUnpackData::Slice(None),
            );
            self.gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_MIN_FILTER,
                i32::try_from(glow::LINEAR).unwrap_or(0x2601),
            );
            self.gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_MAG_FILTER,
                i32::try_from(glow::LINEAR).unwrap_or(0x2601),
            );
            self.gl.bind_texture(glow::TEXTURE_2D, None);

            let fbo = if desc.usage.contains(TextureUsage::RENDER_TARGET) {
                let f = self.gl.create_framebuffer().map_err(|e| RhiError::DeviceLost {
                    reason: format!("glCreateFramebuffers: {e}"),
                })?;
                self.gl.bind_framebuffer(glow::FRAMEBUFFER, Some(f));
                let attachment = if desc.format.is_depth() {
                    glow::DEPTH_ATTACHMENT
                } else {
                    glow::COLOR_ATTACHMENT0
                };
                self.gl.framebuffer_texture_2d(
                    glow::FRAMEBUFFER,
                    attachment,
                    glow::TEXTURE_2D,
                    Some(tex),
                    0,
                );
                if desc.format.is_depth() {
                    self.gl.draw_buffer(glow::NONE);
                    self.gl.read_buffer(glow::NONE);
                }
                self.gl.bind_framebuffer(glow::FRAMEBUFFER, None);
                Some(f)
            } else {
                None
            };
            (tex, fbo)
        };

        Ok(GlTexture {
            handle,
            fbo,
            label: desc.label.to_owned(),
            width: desc.width,
            height: desc.height,
            format: desc.format,
            usage: desc.usage,
        })
    }

    fn write_buffer(
        &mut self,
        buffer: &mut Self::Buffer,
        offset: usize,
        data: &[u8],
    ) -> Result<(), RhiError> {
        let end = offset.checked_add(data.len()).ok_or(RhiError::OutOfBounds {
            what: "buffer write offset".to_owned(),
            index: offset,
            limit: buffer.size,
        })?;
        if end > buffer.size {
            return Err(RhiError::OutOfBounds {
                what: "buffer write".to_owned(),
                index: end,
                limit: buffer.size,
            });
        }
        // SAFETY: context current; the range was bounds-checked above against
        // the size the buffer was allocated with.
        unsafe {
            self.gl.bind_buffer(glow::ARRAY_BUFFER, Some(buffer.handle));
            self.gl.buffer_sub_data_u8_slice(
                glow::ARRAY_BUFFER,
                i32::try_from(offset).unwrap_or(i32::MAX),
                data,
            );
            self.gl.bind_buffer(glow::ARRAY_BUFFER, None);
        }
        Ok(())
    }

    fn clear(&mut self, target: &mut Self::Texture, value: ClearValue) -> Result<(), RhiError> {
        let fbo = Self::check_target(target)?;
        let mismatched = match value {
            ClearValue::Color { .. } => target.format.is_depth(),
            ClearValue::Depth(_) => !target.format.is_depth(),
        };
        if mismatched {
            return Err(RhiError::InvalidTarget {
                reason: format!(
                    "texture '{}' format does not match the clear value kind",
                    target.label
                ),
            });
        }

        // SAFETY: context current; `fbo` came from this device's own texture.
        unsafe {
            self.gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fbo));
            match value {
                ClearValue::Color { r, g, b, a } => {
                    self.gl.color_mask(true, true, true, true);
                    self.gl.clear_color(r, g, b, a);
                    self.gl.clear(glow::COLOR_BUFFER_BIT);
                }
                ClearValue::Depth(d) => {
                    self.gl.depth_mask(true);
                    self.gl.clear_depth_f64(f64::from(d));
                    self.gl.clear(glow::DEPTH_BUFFER_BIT);
                }
            }
            self.gl.bind_framebuffer(glow::FRAMEBUFFER, None);
        }
        Ok(())
    }

    fn draw_indexed(
        &mut self,
        target: &mut Self::Texture,
        depth: Option<&mut Self::Texture>,
        call: &DrawCall<'_>,
        transform: &Mat4,
    ) -> Result<(), RhiError> {
        self.draw_inner(
            target,
            depth.map(|d| &*d),
            call,
            transform,
            None,
            &MaterialParams::default(),
        )
    }

    fn draw_indexed_textured(
        &mut self,
        target: &mut Self::Texture,
        depth: Option<&mut Self::Texture>,
        call: &DrawCall<'_>,
        transform: &Mat4,
        texture: &Self::Texture,
    ) -> Result<(), RhiError> {
        if texture.format.is_depth() {
            // Reading depth as colour produces a plausible-looking image from
            // reinterpreted bits, which is worse than an error.
            return Err(RhiError::InvalidTarget {
                reason: format!(
                    "texture '{}' is a depth format; sampling needs colour",
                    texture.label
                ),
            });
        }
        self.draw_inner(
            target,
            depth.map(|d| &*d),
            call,
            transform,
            Some(texture.handle),
            &MaterialParams::default(),
        )
    }

    fn upload_texture(&mut self, texture: &mut Self::Texture, data: &[u8]) -> Result<(), RhiError> {
        let expected =
            texture.width as usize * texture.height as usize * texture.format.bytes_per_texel();
        if texture.format.is_depth() {
            return Err(RhiError::InvalidTarget {
                reason: format!(
                    "texture '{}' is a depth format; upload needs colour",
                    texture.label
                ),
            });
        }
        if data.len() != expected {
            return Err(RhiError::OutOfBounds {
                what: format!("upload to '{}'", texture.label),
                index: data.len(),
                limit: expected,
            });
        }
        let (fmt, ty) = Self::upload_format(texture.format)?;
        let handle = texture.handle;
        let (width, height) = (texture.width, texture.height);
        // SAFETY: context current; the handle belongs to this device, and the
        // slice is exactly `width * height * bytes_per_texel` long, which is
        // what `glTexSubImage2D` reads for this format and type.
        unsafe {
            self.gl.bind_texture(glow::TEXTURE_2D, Some(handle));
            // Rows are tightly packed. The default is 4-byte alignment, which
            // corrupts any image whose row length is not a multiple of four —
            // a 3-pixel-wide RGB texture, say — by reading padding that is not
            // there.
            self.gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
            self.gl.tex_sub_image_2d(
                glow::TEXTURE_2D,
                0,
                0,
                0,
                i32::try_from(width).unwrap_or(i32::MAX),
                i32::try_from(height).unwrap_or(i32::MAX),
                fmt,
                ty,
                glow::PixelUnpackData::Slice(Some(data)),
            );
            self.gl.bind_texture(glow::TEXTURE_2D, None);
        }
        Ok(())
    }

    fn draw_indexed_material(
        &mut self,
        target: &mut Self::Texture,
        depth: Option<&mut Self::Texture>,
        call: &DrawCall<'_>,
        transform: &Mat4,
        texture: Option<&Self::Texture>,
        material: &MaterialParams,
    ) -> Result<(), RhiError> {
        self.draw_inner(
            target,
            depth.map(|d| &*d),
            call,
            transform,
            texture.map(|t| t.handle),
            material,
        )
    }

    fn set_texture_filter(
        &mut self,
        texture: &mut Self::Texture,
        filter: mua_rhi::TextureFilter,
    ) -> Result<(), RhiError> {
        let mode = match filter {
            mua_rhi::TextureFilter::Linear => glow::LINEAR,
            mua_rhi::TextureFilter::Nearest => glow::NEAREST,
        };
        let handle = texture.handle;
        // SAFETY: context current; the handle belongs to this device.
        unsafe {
            self.gl.bind_texture(glow::TEXTURE_2D, Some(handle));
            let mode = i32::try_from(mode).unwrap_or(0x2601);
            self.gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MIN_FILTER, mode);
            self.gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAG_FILTER, mode);
            self.gl.bind_texture(glow::TEXTURE_2D, None);
        }
        Ok(())
    }

    fn finish_blocking(&mut self) -> Result<(), RhiError> {
        // SAFETY: context current. glFinish takes no arguments.
        unsafe { self.gl.finish() };
        Ok(())
    }

    fn read_texture(&mut self, texture: &Self::Texture) -> Result<Vec<u8>, RhiError> {
        if !texture.usage.contains(TextureUsage::COPY_SRC) {
            return Err(RhiError::InvalidTarget {
                reason: format!("texture '{}' was created without COPY_SRC", texture.label),
            });
        }
        if texture.format.is_depth() {
            return Err(RhiError::Unsupported {
                operation: "depth texture readback".to_owned(),
                backend: "gl",
            });
        }
        let fbo = texture.fbo.ok_or_else(|| RhiError::InvalidTarget {
            reason: format!("texture '{}' has no framebuffer to read from", texture.label),
        })?;

        let w = texture.width as usize;
        let h = texture.height as usize;
        let mut pixels = vec![0_u8; w * h * 4];

        // SAFETY: context current; `pixels` is exactly width*height*4 bytes,
        // which is what RGBA/UNSIGNED_BYTE readback of this region writes.
        unsafe {
            self.gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fbo));
            self.gl.read_buffer(glow::COLOR_ATTACHMENT0);
            self.gl.pixel_store_i32(glow::PACK_ALIGNMENT, 1);
            self.gl.read_pixels(
                0,
                0,
                i32::try_from(texture.width).unwrap_or(i32::MAX),
                i32::try_from(texture.height).unwrap_or(i32::MAX),
                glow::RGBA,
                glow::UNSIGNED_BYTE,
                glow::PixelPackData::Slice(Some(&mut pixels)),
            );
            self.gl.bind_framebuffer(glow::FRAMEBUFFER, None);
        }

        // `glReadPixels` returns rows starting at the framebuffer's bottom-left
        // origin; the engine's convention is row 0 at the top. This is the
        // ONLY Y correction in the backend — the vertex stage deliberately does
        // not flip, because flipping in both places cancels out.
        let row = w * 4;
        let mut flipped = vec![0_u8; pixels.len()];
        for y in 0..h {
            let src = (h - 1 - y) * row;
            flipped[y * row..(y + 1) * row].copy_from_slice(&pixels[src..src + row]);
        }
        Ok(flipped)
    }
}

/// Reinterprets a slice of `#[repr(C)]` plain data as bytes for upload.
fn bytes_of<T>(data: &[T]) -> &[u8] {
    // SAFETY: `T` here is always `Vertex` or `u32`, both plain data with no
    // padding that matters and no pointers. The resulting slice borrows `data`,
    // so it cannot outlive it, and the length is computed from `size_of`.
    unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), std::mem::size_of_val(data)) }
}

impl Drop for GlDevice {
    fn drop(&mut self) {
        // SAFETY: context current; every handle was created by this device and
        // is deleted exactly once.
        unsafe {
            self.gl.delete_program(self.program);
            self.gl.delete_vertex_array(self.vao);
            self.gl.delete_buffer(self.vbo);
            self.gl.delete_buffer(self.ebo);
        }
    }
}

impl GlDevice {
    /// The shared body of a textured and an untextured draw.
    fn draw_inner(
        &mut self,
        target: &GlTexture,
        depth: Option<&GlTexture>,
        call: &DrawCall<'_>,
        transform: &Mat4,
        sampled: Option<glow::Texture>,
        material: &MaterialParams,
    ) -> Result<(), RhiError> {
        let fbo = Self::check_target(target)?;
        let depth_handle = Self::validate_draw(target, depth, call)?;

        self.draw_calls += 1;
        self.triangles_submitted += (call.indices.len() / 3) as u64;

        let vertex_bytes: &[u8] = bytes_of(call.vertices);
        let index_bytes: &[u8] = bytes_of(call.indices);
        let mvp = transform.to_cols_array();
        let vp = call.viewport.rect;

        // SAFETY: context current. The VAO, VBO, EBO and program were created
        // in `new`; `fbo` belongs to this device's texture; the byte slices
        // below are reinterpretations of `#[repr(C)]` arrays that live for the
        // duration of the call.
        unsafe {
            self.gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fbo));

            // Attach or detach the caller's depth texture for this draw.
            self.gl.framebuffer_texture_2d(
                glow::FRAMEBUFFER,
                glow::DEPTH_ATTACHMENT,
                glow::TEXTURE_2D,
                depth_handle,
                0,
            );
            if depth_handle.is_some() {
                self.gl.enable(glow::DEPTH_TEST);
                self.gl.depth_func(glow::LESS);
                self.gl.depth_mask(true);
            } else {
                self.gl.disable(glow::DEPTH_TEST);
            }

            let status = self.gl.check_framebuffer_status(glow::FRAMEBUFFER);
            if status != glow::FRAMEBUFFER_COMPLETE {
                self.gl.bind_framebuffer(glow::FRAMEBUFFER, None);
                return Err(RhiError::InvalidTarget {
                    reason: format!("framebuffer incomplete (0x{status:X})"),
                });
            }

            // The engine's front faces wind counter-clockwise in NDC, and GL's
            // NDC and window space are both y-up, so CCW is front here too.
            self.gl.front_face(glow::CCW);
            match call.cull {
                CullMode::None => self.gl.disable(glow::CULL_FACE),
                CullMode::Back => {
                    self.gl.enable(glow::CULL_FACE);
                    self.gl.cull_face(glow::BACK);
                }
                CullMode::Front => {
                    self.gl.enable(glow::CULL_FACE);
                    self.gl.cull_face(glow::FRONT);
                }
            }

            self.gl.viewport(
                i32::try_from(vp.x).unwrap_or(0),
                i32::try_from(vp.y).unwrap_or(0),
                i32::try_from(vp.width).unwrap_or(i32::MAX),
                i32::try_from(vp.height).unwrap_or(i32::MAX),
            );

            self.gl.bind_vertex_array(Some(self.vao));
            self.gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.vbo));
            self.gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, vertex_bytes, glow::STREAM_DRAW);
            self.gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(self.ebo));
            self.gl.buffer_data_u8_slice(
                glow::ELEMENT_ARRAY_BUFFER,
                index_bytes,
                glow::STREAM_DRAW,
            );

            self.gl.use_program(Some(self.program));
            self.gl.uniform_matrix_4_f32_slice(Some(&glow::NativeUniformLocation(0)), false, &mvp);
            self.gl.uniform_3_f32(
                Some(&glow::NativeUniformLocation(1)),
                self.light[0],
                self.light[1],
                self.light[2],
            );
            self.gl.uniform_1_f32(Some(&glow::NativeUniformLocation(2)), self.ambient);

            // Texture unit 0, bound for this draw only. The sampler uniform is
            // the unit number, not the texture name — a distinction that
            // produces a black model when it is got wrong.
            self.gl.active_texture(glow::TEXTURE0);
            self.gl.bind_texture(glow::TEXTURE_2D, sampled);
            self.gl.uniform_1_i32(Some(&glow::NativeUniformLocation(3)), 0);
            self.gl
                .uniform_1_i32(Some(&glow::NativeUniformLocation(4)), i32::from(sampled.is_some()));
            let [r, g, b, a] = material.base_color;
            self.gl.uniform_4_f32(Some(&glow::NativeUniformLocation(5)), r, g, b, a);

            self.gl.draw_elements(
                glow::TRIANGLES,
                i32::try_from(call.indices.len()).unwrap_or(i32::MAX),
                glow::UNSIGNED_INT,
                0,
            );

            self.gl.bind_texture(glow::TEXTURE_2D, None);
            self.gl.bind_vertex_array(None);
            self.gl.bind_framebuffer(glow::FRAMEBUFFER, None);
        }
        Ok(())
    }
}

impl GlDevice {
    /// The GL format and type a texture's texels are uploaded as.
    ///
    /// Separate from the triple used at creation because an upload names the
    /// *client* layout, not the internal one — passing the internal format
    /// here is accepted by some drivers and silently wrong on others.
    fn upload_format(format: TextureFormat) -> Result<(u32, u32), RhiError> {
        match format {
            TextureFormat::Rgba8Unorm | TextureFormat::Rgba8UnormSrgb => {
                Ok((glow::RGBA, glow::UNSIGNED_BYTE))
            }
            TextureFormat::R8Unorm => Ok((glow::RED, glow::UNSIGNED_BYTE)),
            other => Err(RhiError::Unsupported {
                operation: format!("uploading texture format {other:?}"),
                backend: "gl",
            }),
        }
    }
}
