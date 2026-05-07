//! Stage 5 — Recurrence plot rendering.
//!
//! Provides two rendering modes:
//!
//! - **Continuous** ([`render`]): maps a [`DistanceMatrix`] to a grayscale PNG.
//! - **Binary** ([`render_binary`]): maps a [`RecurrenceMatrix`] to a
//!   black-and-white PNG (classical recurrence plot).
//!
//! Convention:
//! - **Black** (0) = recurrence / zero distance.
//! - **White** (255) = non-recurrence / maximum distance.

use std::fs::File;
use std::io::BufWriter;
use std::path::Path;

use crate::error::{PipelineError, Result};
use crate::types::{DistanceMatrix, RecurrenceMatrix};

/// Render the distance matrix as a grayscale PNG and write it to `path`.
///
/// The matrix is normalized to `[0, 1]` before mapping to `[0, 255]`.
pub fn render(d: &DistanceMatrix, path: &Path) -> Result<()> {
    let n = d.n;
    if n == 0 {
        return Err(PipelineError::Plot("empty distance matrix".into()));
    }

    let dn = d.normalized();

    // Build the raw grayscale pixel buffer (row-major).
    let mut pixels: Vec<u8> = Vec::with_capacity(n * n);
    for i in 0..n {
        for j in 0..n {
            let val = dn.get(i, j);
            pixels.push((val * 255.0).round().min(255.0) as u8);
        }
    }

    // Write PNG.
    let file = File::create(path).map_err(|e| {
        PipelineError::Plot(format!("cannot create {}: {e}", path.display()))
    })?;
    let w = BufWriter::new(file);

    let mut encoder = png::Encoder::new(w, n as u32, n as u32);
    encoder.set_color(png::ColorType::Grayscale);
    encoder.set_depth(png::BitDepth::Eight);

    let mut writer = encoder.write_header().map_err(|e| {
        PipelineError::Plot(format!("png header: {e}"))
    })?;

    writer.write_image_data(&pixels).map_err(|e| {
        PipelineError::Plot(format!("png data: {e}"))
    })?;

    Ok(())
}

/// Render a binary [`RecurrenceMatrix`] as a black-and-white PNG.
///
/// - **Black** (0) = recurrence point (`R[i][j] == true`).
/// - **White** (255) = non-recurrence (`R[i][j] == false`).
///
/// The diagonal is always black (self-recurrence).
pub fn render_binary(rm: &RecurrenceMatrix, path: &Path) -> Result<()> {
    let n = rm.n;
    if n == 0 {
        return Err(PipelineError::Plot("empty recurrence matrix".into()));
    }

    let mut pixels: Vec<u8> = Vec::with_capacity(n * n);
    for i in 0..n {
        for j in 0..n {
            pixels.push(if rm.get(i, j) { 0 } else { 255 });
        }
    }

    let file = File::create(path).map_err(|e| {
        PipelineError::Plot(format!("cannot create {}: {e}", path.display()))
    })?;
    let w = BufWriter::new(file);

    let mut encoder = png::Encoder::new(w, n as u32, n as u32);
    encoder.set_color(png::ColorType::Grayscale);
    encoder.set_depth(png::BitDepth::Eight);

    let mut writer = encoder.write_header().map_err(|e| {
        PipelineError::Plot(format!("png header: {e}"))
    })?;

    writer.write_image_data(&pixels).map_err(|e| {
        PipelineError::Plot(format!("png data: {e}"))
    })?;

    Ok(())
}

// ── Tests ──────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::DistanceMatrix;

    #[test]
    fn render_empty_matrix_returns_error() {
        let dm = DistanceMatrix::zeros(0);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.png");
        let err = render(&dm, &path).unwrap_err();
        assert!(matches!(err, PipelineError::Plot(_)));
    }

    #[test]
    fn render_single_point_produces_1x1_png() {
        // n=1 → 1×1 image, single pixel (diagonal = 0.0 → black)
        let dm = DistanceMatrix { n: 1, data: vec![] };
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test_1x1.png");
        render(&dm, &path).unwrap();
        assert!(path.exists());
        assert!(std::fs::metadata(&path).unwrap().len() > 0);
    }

    #[test]
    fn render_produces_valid_png() {
        let mut dm = DistanceMatrix::zeros(3);
        dm.set(0, 1, 2.0);
        dm.set(0, 2, 4.0);
        dm.set(1, 2, 1.0);

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test_3x3.png");
        render(&dm, &path).unwrap();

        // Verify PNG header magic bytes
        let bytes = std::fs::read(&path).unwrap();
        assert!(bytes.len() > 8);
        assert_eq!(&bytes[1..4], b"PNG");
    }

    #[test]
    fn render_all_zeros_produces_black_image() {
        let dm = DistanceMatrix::zeros(3);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("black.png");
        render(&dm, &path).unwrap();
        // File should exist and be valid
        assert!(path.exists());
    }

    #[test]
    fn render_invalid_path_returns_error() {
        let dm = DistanceMatrix::zeros(2);
        let path = Path::new("/nonexistent/dir/test.png");
        let err = render(&dm, path).unwrap_err();
        assert!(matches!(err, PipelineError::Plot(_)));
    }

    // ── Binary rendering ──────────────────────────────────────────────

    #[test]
    fn render_binary_empty_returns_error() {
        let rm = RecurrenceMatrix { n: 0, data: vec![] };
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("empty_binary.png");
        let err = render_binary(&rm, &path).unwrap_err();
        assert!(matches!(err, PipelineError::Plot(_)));
    }

    #[test]
    fn render_binary_produces_valid_png() {
        let rm = RecurrenceMatrix {
            n: 4,
            data: vec![true, false, true, false, true, false],
        };
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("binary_4x4.png");
        render_binary(&rm, &path).unwrap();

        let bytes = std::fs::read(&path).unwrap();
        assert!(bytes.len() > 8);
        assert_eq!(&bytes[1..4], b"PNG");
    }

    #[test]
    fn render_binary_fully_recurrent() {
        let rm = RecurrenceMatrix {
            n: 3,
            data: vec![true, true, true],
        };
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("full_binary.png");
        render_binary(&rm, &path).unwrap();
        assert!(path.exists());
    }

    #[test]
    fn render_binary_no_recurrence() {
        // All off-diagonal false → mostly white image
        let rm = RecurrenceMatrix {
            n: 3,
            data: vec![false, false, false],
        };
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("none_binary.png");
        render_binary(&rm, &path).unwrap();
        assert!(path.exists());
    }
}
