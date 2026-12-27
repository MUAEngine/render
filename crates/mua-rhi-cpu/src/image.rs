// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Image output.

use std::io::Write;
use std::path::Path;

/// Writes RGBA8 pixels as a binary PPM (P6).
///
/// PPM rather than PNG deliberately: it needs no dependency, the format is
/// twenty lines of specification, and every image viewer and `convert` reads
/// it. A rendering backend should not drag in a compression library to prove
/// it drew a triangle.
///
/// `pixels` must be `width * height * 4` bytes; alpha is dropped, since PPM has
/// no alpha channel.
///
/// # Errors
///
/// Returns an error if `pixels` is the wrong length, or if writing fails.
pub fn write_ppm(path: &Path, width: u32, height: u32, pixels: &[u8]) -> std::io::Result<()> {
    let expected = width as usize * height as usize * 4;
    if pixels.len() != expected {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("expected {expected} bytes for {width}x{height} RGBA, got {}", pixels.len()),
        ));
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    let mut out = std::io::BufWriter::new(std::fs::File::create(path)?);
    write!(out, "P6\n{width} {height}\n255\n")?;
    let mut rgb = Vec::with_capacity(width as usize * height as usize * 3);
    for texel in pixels.chunks_exact(4) {
        rgb.extend_from_slice(&texel[0..3]);
    }
    out.write_all(&rgb)?;
    out.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_a_valid_ppm_header_and_body() {
        let dir = std::env::temp_dir().join("mua-ppm-test");
        let path = dir.join("t.ppm");
        let pixels = vec![1_u8, 2, 3, 255, 4, 5, 6, 255];
        write_ppm(&path, 2, 1, &pixels).unwrap();

        let bytes = std::fs::read(&path).unwrap();
        assert!(bytes.starts_with(b"P6\n2 1\n255\n"), "bad header");
        assert_eq!(&bytes[bytes.len() - 6..], &[1, 2, 3, 4, 5, 6], "alpha should be dropped");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_wrong_length_buffer_is_rejected() {
        let path = std::env::temp_dir().join("mua-ppm-bad.ppm");
        let e = write_ppm(&path, 4, 4, &[0; 10]).unwrap_err();
        assert!(e.to_string().contains("expected 64 bytes"), "{e}");
    }
}
