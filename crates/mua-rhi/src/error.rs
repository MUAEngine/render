// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Errors.

/// Something an RHI call can fail with.
///
/// Every variant's `Display` says what to do, not only what happened — per the
/// design system's error principle (P3).
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum RhiError {
    /// No compiled-in backend could be initialized.
    NoBackendAvailable {
        /// One line per candidate backend and why it was rejected.
        tried: Vec<String>,
    },
    /// An allocation failed.
    OutOfMemory {
        /// What was being allocated.
        label: String,
        /// Bytes requested.
        bytes: usize,
    },
    /// A descriptor was malformed.
    InvalidDescriptor {
        /// What was wrong, and what a valid value looks like.
        reason: String,
    },
    /// A texture was used as a render target but cannot be one.
    InvalidTarget {
        /// What was wrong.
        reason: String,
    },
    /// An access ran past the end of a resource.
    OutOfBounds {
        /// What was accessed.
        what: String,
        /// Index or offset requested.
        index: usize,
        /// Valid limit.
        limit: usize,
    },
    /// The backend does not support this operation.
    Unsupported {
        /// The operation.
        operation: String,
        /// The backend that lacks it.
        backend: &'static str,
    },
    /// The device failed and is unusable.
    DeviceLost {
        /// What the driver reported.
        reason: String,
    },
}

impl std::fmt::Display for RhiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoBackendAvailable { tried } => {
                write!(f, "no graphics backend available")?;
                for t in tried {
                    write!(f, "\n  - {t}")?;
                }
                write!(
                    f,
                    "\nInstall a driver for one of the above, or build with the \
                     `null` backend for headless operation."
                )
            }
            Self::OutOfMemory { label, bytes } => write!(
                f,
                "out of memory allocating {bytes} bytes for '{label}'. \
                 Reduce the resource size or free earlier allocations."
            ),
            Self::InvalidDescriptor { reason } => {
                write!(f, "invalid descriptor: {reason}")
            }
            Self::InvalidTarget { reason } => write!(
                f,
                "texture cannot be used as a render target: {reason}. \
                 Create it with TextureUsage::RENDER_TARGET."
            ),
            Self::OutOfBounds { what, index, limit } => write!(
                f,
                "{what} index {index} is out of bounds (limit {limit}). \
                 Check the index buffer against the vertex count."
            ),
            Self::Unsupported { operation, backend } => write!(
                f,
                "the {backend} backend does not support {operation}. \
                 Query Device::capabilities() before using it, or select \
                 another backend."
            ),
            Self::DeviceLost { reason } => write!(
                f,
                "device lost: {reason}. The device must be recreated; \
                 all resources are invalid."
            ),
        }
    }
}

impl std::error::Error for RhiError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages_say_what_to_do_not_just_what_broke() {
        let e = RhiError::InvalidTarget { reason: "created without RENDER_TARGET".into() };
        let msg = e.to_string();
        assert!(msg.contains("RENDER_TARGET"), "{msg}");
        assert!(msg.contains("Create it with"), "the message should name the fix: {msg}");
    }

    #[test]
    fn no_backend_lists_every_candidate_it_tried() {
        let e = RhiError::NoBackendAvailable {
            tried: vec!["vulkan: no SDK found".into(), "gl: no EGL display".into()],
        };
        let msg = e.to_string();
        assert!(msg.contains("vulkan: no SDK found"), "{msg}");
        assert!(msg.contains("gl: no EGL display"), "{msg}");
        assert!(msg.contains("null"), "should suggest the headless fallback: {msg}");
    }

    #[test]
    fn out_of_bounds_reports_both_index_and_limit() {
        let e = RhiError::OutOfBounds { what: "vertex".into(), index: 99, limit: 10 };
        let msg = e.to_string();
        assert!(msg.contains("99"), "{msg}");
        assert!(msg.contains("10"), "{msg}");
    }

    #[test]
    fn is_a_std_error() {
        fn assert_error<E: std::error::Error>(_: &E) {}
        assert_error(&RhiError::DeviceLost { reason: "test".into() });
    }
}
