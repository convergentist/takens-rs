//! Stage 5 — Recurrence plot rendering.
//!
//! Maps a [`DistanceMatrix`] to a single-channel (grayscale) PNG image.
//!
//! Convention:
//! - **Black** (0) = zero distance (self-recurrence on the diagonal, or
//!   identical book states).
//! - **White** (255) = maximum distance (most dissimilar pair).

use std::fs::File;
use std::io::BufWriter;
use std::path::Path;

use crate::error::{PipelineError, Result};
use crate::types::DistanceMatrix;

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
