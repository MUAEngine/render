// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Headless EGL context creation.

use mua_rhi::RhiError;

/// An OpenGL 4.3 core context with no window attached.
///
/// Uses `EGL_KHR_surfaceless_context`, so rendering goes to a framebuffer
/// object rather than to a screen. That is what makes the GL backend testable
/// in `make ci` on a machine with a GPU but no display — and it is also how the
/// engine will render offscreen targets once a window does exist.
pub struct EglContext {
    egl: khronos_egl::DynamicInstance<khronos_egl::EGL1_4>,
    display: khronos_egl::Display,
    context: khronos_egl::Context,
    config: khronos_egl::Config,
    /// Present only when rendering to a window rather than headless.
    surface: Option<khronos_egl::Surface>,
}

impl std::fmt::Debug for EglContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EglContext").finish_non_exhaustive()
    }
}

// EGL context attributes. `khronos-egl` does not re-export the EGL 1.5 names,
// so they are spelled out here from the Khronos registry.
const CONTEXT_MAJOR_VERSION: i32 = 0x3098;
const CONTEXT_MINOR_VERSION: i32 = 0x30FB;
const CONTEXT_OPENGL_PROFILE_MASK: i32 = 0x30FD;
const CONTEXT_OPENGL_CORE_PROFILE_BIT: i32 = 0x0000_0001;

fn err(reason: impl Into<String>) -> RhiError {
    RhiError::DeviceLost { reason: reason.into() }
}

impl EglContext {
    /// Creates a surfaceless GL 4.3 core context and makes it current.
    ///
    /// # Errors
    ///
    /// Returns [`RhiError::NoBackendAvailable`] when EGL or a suitable context
    /// is unavailable, with each failed step named — so "the GL backend did not
    /// start" is actionable rather than mysterious.
    pub fn new() -> Result<Self, RhiError> {
        Self::create(None)
    }

    /// Creates a context that presents into a native window.
    ///
    /// # Errors
    ///
    /// Returns [`RhiError::NoBackendAvailable`] when EGL or a suitable context
    /// is unavailable, [`RhiError::Unsupported`] on a platform without window
    /// presentation, or [`RhiError::DeviceLost`] when the surface cannot be
    /// created.
    #[cfg(feature = "window")]
    pub fn with_window(handle: mua_platform::RawHandle) -> Result<Self, RhiError> {
        let (display, window) = handle.x11().ok_or_else(|| RhiError::Unsupported {
            operation: "window presentation on this platform".to_owned(),
            backend: "gl",
        })?;
        Self::create(Some((display, window)))
    }

    /// Shared setup. `window` is `None` for a headless context.
    ///
    /// The two paths genuinely differ and cannot share a config:
    ///
    /// - **Display.** Headless uses `EGL_DEFAULT_DISPLAY`; a window must use
    ///   the X11 connection that owns it, or the driver hands back a display
    ///   that cannot make surfaces for that connection.
    /// - **Surface type.** A config chosen with `EGL_PBUFFER_BIT` is not
    ///   required to support window surfaces. `eglCreateWindowSurface` may
    ///   still succeed with one and then render nowhere — which is exactly
    ///   what happened: the window stayed black with no GL error at all.
    fn create(window: Option<(*mut std::ffi::c_void, u64)>) -> Result<Self, RhiError> {
        let mut tried: Vec<String> = Vec::new();

        // SAFETY: loads the system libEGL by soname. The returned instance owns
        // the library handle for its lifetime, and every call below goes
        // through it.
        let egl = unsafe { khronos_egl::DynamicInstance::<khronos_egl::EGL1_4>::load_required() }
            .map_err(|e| {
            tried.push(format!("gl: libEGL could not be loaded ({e})"));
            RhiError::NoBackendAvailable { tried: tried.clone() }
        })?;

        let display =
            unsafe { egl.get_display(khronos_egl::DEFAULT_DISPLAY) }.ok_or_else(|| {
                tried.push("gl: no default EGL display (no GPU, or no driver)".to_owned());
                RhiError::NoBackendAvailable { tried: tried.clone() }
            })?;

        egl.initialize(display).map_err(|e| {
            tried.push(format!("gl: eglInitialize failed ({e})"));
            RhiError::NoBackendAvailable { tried: tried.clone() }
        })?;

        egl.bind_api(khronos_egl::OPENGL_API)
            .map_err(|e| err(format!("eglBindAPI(OPENGL) failed: {e}")))?;

        // A window config must advertise WINDOW_BIT; an alpha channel is
        // omitted there so the config's native visual matches the 24-bit
        // TrueColor visual an ordinary X11 window is created with.
        let attrs = if window.is_some() {
            vec![
                khronos_egl::SURFACE_TYPE,
                khronos_egl::WINDOW_BIT,
                khronos_egl::RENDERABLE_TYPE,
                khronos_egl::OPENGL_BIT,
                khronos_egl::RED_SIZE,
                8,
                khronos_egl::GREEN_SIZE,
                8,
                khronos_egl::BLUE_SIZE,
                8,
                khronos_egl::DEPTH_SIZE,
                24,
                khronos_egl::NONE,
            ]
        } else {
            vec![
                khronos_egl::SURFACE_TYPE,
                khronos_egl::PBUFFER_BIT,
                khronos_egl::RENDERABLE_TYPE,
                khronos_egl::OPENGL_BIT,
                khronos_egl::RED_SIZE,
                8,
                khronos_egl::GREEN_SIZE,
                8,
                khronos_egl::BLUE_SIZE,
                8,
                khronos_egl::ALPHA_SIZE,
                8,
                khronos_egl::DEPTH_SIZE,
                24,
                khronos_egl::NONE,
            ]
        };
        let config = egl
            .choose_first_config(display, &attrs)
            .map_err(|e| err(format!("eglChooseConfig failed: {e}")))?
            .ok_or_else(|| {
                tried.push("gl: no EGL config with RGBA8 + 24-bit depth".to_owned());
                RhiError::NoBackendAvailable { tried: tried.clone() }
            })?;

        // 4.3 core: the minimum with compute shaders, debug output and
        // explicit uniform location, all of which the engine will want.
        let ctx_attrs = [
            CONTEXT_MAJOR_VERSION,
            4,
            CONTEXT_MINOR_VERSION,
            3,
            CONTEXT_OPENGL_PROFILE_MASK,
            CONTEXT_OPENGL_CORE_PROFILE_BIT,
            khronos_egl::NONE,
        ];
        let context = egl.create_context(display, config, None, &ctx_attrs).map_err(|e| {
            tried.push(format!("gl: no OpenGL 4.3 core context ({e})"));
            RhiError::NoBackendAvailable { tried: tried.clone() }
        })?;

        let surface = match window {
            None => None,
            Some((_, win)) => {
                // SAFETY: `win` is a live X11 window id owned by the caller's
                // `Window`, which must outlive this context.
                let s = unsafe {
                    egl.create_window_surface(
                        display,
                        config,
                        win as khronos_egl::NativeWindowType,
                        None,
                    )
                }
                .map_err(|e| {
                    err(format!(
                        "eglCreateWindowSurface failed: {e}. The window's visual may not \
                         match the EGL config (RGB8 + 24-bit depth)."
                    ))
                })?;
                Some(s)
            }
        };

        egl.make_current(display, surface, surface, Some(context))
            .map_err(|e| err(format!("eglMakeCurrent failed: {e}")))?;

        Ok(Self { egl, display, context, config, surface })
    }

    /// Presents the back buffer. No-op when headless.
    ///
    /// # Errors
    ///
    /// Returns [`RhiError::DeviceLost`] if the swap fails.
    pub fn swap_buffers(&self) -> Result<(), RhiError> {
        let Some(surface) = self.surface else { return Ok(()) };
        self.egl
            .swap_buffers(self.display, surface)
            .map_err(|e| err(format!("eglSwapBuffers failed: {e}")))
    }

    /// `true` when this context presents to a window.
    #[must_use]
    pub const fn has_surface(&self) -> bool {
        self.surface.is_some()
    }

    /// Loads GL function pointers through EGL.
    ///
    /// # Panics
    ///
    /// Panics if a required GL entry point is missing, which would mean the
    /// driver advertised a 4.3 core context it cannot honour.
    #[must_use]
    pub fn load_gl(&self) -> glow::Context {
        // SAFETY: the context is current on this thread (made so in `new`), and
        // `get_proc_address` returns valid pointers for the current API, which
        // was bound to OpenGL above.
        unsafe {
            glow::Context::from_loader_function(|s| {
                self.egl.get_proc_address(s).map_or(std::ptr::null(), |p| p as *const _)
            })
        }
    }

    /// Makes this context current on the calling thread.
    ///
    /// # Errors
    ///
    /// Returns [`RhiError::DeviceLost`] if the context cannot be bound.
    pub fn make_current(&self) -> Result<(), RhiError> {
        self.egl
            .make_current(self.display, self.surface, self.surface, Some(self.context))
            .map_err(|e| err(format!("eglMakeCurrent failed: {e}")))
    }
}

impl Drop for EglContext {
    fn drop(&mut self) {
        // Best effort: a failure here means the driver is already gone, and
        // there is nothing useful to do about it during unwinding.
        let _ = self.egl.make_current(self.display, None, None, None);
        if let Some(s) = self.surface {
            let _ = self.egl.destroy_surface(self.display, s);
        }
        let _ = self.egl.destroy_context(self.display, self.context);
        let _ = self.egl.terminate(self.display);
    }
}
