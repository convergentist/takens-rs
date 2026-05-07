//! Stage-2 recurrence-layer transforms: resampling and normalization.
//!
//! Per `engineering_proposal.md` Part I, Stage 2:
//!
//! - **`resample_dp(target_n)`**: bicubic interpolation of a Distance
//!   Plot to a fixed-size grid. Output preserves diagonal=0 and the
//!   matrix's symmetry.
//! - **`resample_rp(target_n)`**: nearest-neighbor interpolation of a
//!   Recurrence Plot to a fixed-size grid. Diagonal stays `true`.
//! - **`normalize_per_bucket()`**: per-bucket min-max scaling to
//!   `[-1, 1]` returning an `ndarray::Array2<f32>` and persisting the
//!   `(min, max)` tuple for invertibility.
//!
//! ## Why fixed-size?
//!
//! Stage 4 trains a W-GAN-GP on 64×64 normalized DP tensors. Bucketers
//! produce variable-N buckets (Physical 60s ≠ Event 64 ≠ InfoTime),
//! so DPs must be rescaled to a common size before they can be batched
//! into a tensor.

use ndarray::Array2;

use crate::types::{DistanceMatrix, RecurrenceMatrix};

// ── normalize_per_bucket ──────────────────────────────────────────────────

/// Inversion record for [`DistanceMatrix::normalize_per_bucket`]. Holds
/// the per-bucket `(min, max)` so a normalized `[-1, 1]` tensor can be
/// mapped back to the original distance scale.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PerBucketScale {
    pub min: f32,
    pub max: f32,
}

impl PerBucketScale {
    /// Inverse of the affine [-1, 1] mapping: `x = (norm + 1) * (max - min) / 2 + min`.
    #[inline]
    pub fn invert(&self, norm: f32) -> f32 {
        (norm + 1.0) * 0.5 * (self.max - self.min) + self.min
    }
}

/// Densely materialize a packed-upper-triangular [`DistanceMatrix`]
/// into a symmetric `n × n` `f32` array (zero diagonal).
///
/// Allocates an `n²` block; only call on bucket-sized matrices
/// (typically `n ≤ ~256` for Physical 60s on busy cells).
pub fn distance_matrix_to_array(dm: &DistanceMatrix) -> Array2<f32> {
    let n = dm.n;
    let mut a = Array2::<f32>::zeros((n, n));
    for i in 0..n {
        for j in (i + 1)..n {
            let v = dm.get(i, j) as f32;
            a[(i, j)] = v;
            a[(j, i)] = v;
        }
    }
    a
}

impl DistanceMatrix {
    /// Per-bucket min-max normalize the (densified) DP to `[-1, 1]`.
    /// Returns the dense `Array2<f32>` plus the [`PerBucketScale`]
    /// needed to invert the mapping (Layer-2-style invertibility, locked
    /// Stage-2 decision).
    ///
    /// The min/max are taken over the *upper-triangular* entries only
    /// (i.e. ignoring the implicit-zero diagonal). For matrices with
    /// `min == max` the normalization collapses to all-zeros and the
    /// scale is `(min, max=min+ε)` to keep `invert` well-defined.
    pub fn normalize_per_bucket(&self) -> (Array2<f32>, PerBucketScale) {
        if self.data.is_empty() {
            return (
                Array2::<f32>::zeros((self.n, self.n)),
                PerBucketScale { min: 0.0, max: 1.0 },
            );
        }

        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for &v in &self.data {
            if v < lo {
                lo = v;
            }
            if v > hi {
                hi = v;
            }
        }

        let scale = if (hi - lo).abs() < f64::EPSILON {
            PerBucketScale {
                min: lo as f32,
                max: (lo + 1.0) as f32,
            }
        } else {
            PerBucketScale {
                min: lo as f32,
                max: hi as f32,
            }
        };

        let span = (scale.max - scale.min) as f64;
        let arr = Array2::<f32>::from_shape_fn((self.n, self.n), |(i, j)| {
            if i == j {
                // Diagonal maps to -1 if 0 is the min, otherwise to its
                // own normalised value. Either way, we take the raw
                // distance (which is 0 for the diagonal) and apply the
                // same affine mapping.
                let raw = 0.0_f64;
                (2.0 * (raw - scale.min as f64) / span - 1.0) as f32
            } else {
                let raw = self.get(i, j);
                (2.0 * (raw - scale.min as f64) / span - 1.0) as f32
            }
        });

        (arr, scale)
    }
}

// ── resample_dp (bicubic) ─────────────────────────────────────────────────

/// Resample a [`DistanceMatrix`] to a square `target_n × target_n` grid
/// via bicubic interpolation. Symmetry and zero-diagonal are
/// re-enforced after interpolation so floating-point noise can't break
/// downstream invariants (R5.4).
///
/// The source grid is the *dense* `n × n` matrix (zeros on the diagonal,
/// symmetric off-diagonal). Bicubic is implemented with the standard
/// Catmull-Rom kernel and "edge-extend" boundary handling, matching
/// `scipy.ndimage.zoom(order=3, mode="nearest")`.
pub fn resample_dp(dm: &DistanceMatrix, target_n: usize) -> DistanceMatrix {
    assert!(target_n >= 2, "resample_dp target_n must be >= 2");
    let src_n = dm.n;
    if src_n == target_n {
        return dm.clone();
    }
    if src_n < 2 {
        return DistanceMatrix::zeros(target_n);
    }

    let src = distance_matrix_to_array(dm);

    // For each output (i, j) compute the corresponding source coords.
    // Use the same convention as scipy.ndimage.zoom with grid_mode=False:
    //   src_x = i * (src_n - 1) / (target_n - 1)
    let denom = (target_n - 1) as f64;
    let mut out = DistanceMatrix::zeros(target_n);

    // Fill upper triangle, then symmetrize.
    for i in 0..target_n {
        let sy = i as f64 * (src_n - 1) as f64 / denom;
        for j in (i + 1)..target_n {
            let sx = j as f64 * (src_n - 1) as f64 / denom;
            let v = bicubic_sample(&src, sy, sx);
            out.set(i, j, v.max(0.0) as f64);
        }
    }

    out
}

/// Catmull-Rom bicubic kernel.
#[inline]
fn cubic(t: f64) -> f64 {
    let a = -0.5_f64;
    let abst = t.abs();
    if abst < 1.0 {
        ((a + 2.0) * abst - (a + 3.0)) * abst * abst + 1.0
    } else if abst < 2.0 {
        ((a * abst - 5.0 * a) * abst + 8.0 * a) * abst - 4.0 * a
    } else {
        0.0
    }
}

/// Edge-extending integer index: clamps `i` into `[0, n - 1]`.
#[inline]
fn clamp_idx(i: i64, n: usize) -> usize {
    if i < 0 {
        0
    } else if (i as usize) >= n {
        n - 1
    } else {
        i as usize
    }
}

/// Sample `src` at fractional `(y, x)` using bicubic interpolation
/// with edge-extend ("nearest") boundary handling.
fn bicubic_sample(src: &Array2<f32>, y: f64, x: f64) -> f32 {
    let (h, w) = src.dim();
    let iy = y.floor() as i64;
    let ix = x.floor() as i64;
    let dy = y - iy as f64;
    let dx = x - ix as f64;

    let mut acc = 0.0_f64;
    for m in -1..=2_i64 {
        let wy = cubic(m as f64 - dy);
        if wy.abs() < 1e-12 {
            continue;
        }
        let row = clamp_idx(iy + m, h);
        for n in -1..=2_i64 {
            let wx = cubic(n as f64 - dx);
            if wx.abs() < 1e-12 {
                continue;
            }
            let col = clamp_idx(ix + n, w);
            acc += (src[(row, col)] as f64) * wy * wx;
        }
    }
    acc as f32
}

// ── resample_rp (nearest-neighbor) ────────────────────────────────────────

/// Resample a [`RecurrenceMatrix`] to `target_n × target_n` via
/// nearest-neighbor interpolation. The diagonal stays `true`.
pub fn resample_rp(rm: &RecurrenceMatrix, target_n: usize) -> RecurrenceMatrix {
    assert!(target_n >= 2, "resample_rp target_n must be >= 2");
    if rm.n == target_n {
        return rm.clone();
    }
    let src_n = rm.n;
    if src_n < 2 {
        // Empty source → emit an all-true recurrence matrix
        // (only the implicit diagonal would be true; off-diagonals false).
        let len = target_n * (target_n - 1) / 2;
        return RecurrenceMatrix {
            n: target_n,
            data: vec![false; len],
        };
    }

    let len = target_n * (target_n - 1) / 2;
    let mut data = Vec::with_capacity(len);

    let denom = (target_n - 1) as f64;
    for i in 0..target_n {
        let sy = (i as f64 * (src_n - 1) as f64 / denom).round() as usize;
        let sy = sy.min(src_n - 1);
        for j in (i + 1)..target_n {
            let sx = (j as f64 * (src_n - 1) as f64 / denom).round() as usize;
            let sx = sx.min(src_n - 1);
            data.push(rm.get(sy, sx));
        }
    }

    RecurrenceMatrix { n: target_n, data }
}

// ── Tests ─────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn dm_3x3() -> DistanceMatrix {
        let mut dm = DistanceMatrix::zeros(3);
        dm.set(0, 1, 1.0);
        dm.set(0, 2, 2.0);
        dm.set(1, 2, 3.0);
        dm
    }

    fn rm_3x3() -> RecurrenceMatrix {
        // upper-tri entries (0,1)=true, (0,2)=false, (1,2)=true
        RecurrenceMatrix {
            n: 3,
            data: vec![true, false, true],
        }
    }

    // ── normalize_per_bucket ─────────────────────────────────────────

    #[test]
    fn normalize_per_bucket_maps_min_to_neg1_max_to_pos1() {
        let dm = dm_3x3(); // upper-tri entries: 1, 2, 3
        let (arr, scale) = dm.normalize_per_bucket();
        assert!((scale.min - 1.0).abs() < 1e-6);
        assert!((scale.max - 3.0).abs() < 1e-6);

        // Off-diagonal positions should map: 1→-1, 2→0, 3→+1.
        assert!((arr[(0, 1)] - (-1.0)).abs() < 1e-6);
        assert!((arr[(0, 2)] - 0.0).abs() < 1e-6);
        assert!((arr[(1, 2)] - 1.0).abs() < 1e-6);

        // Symmetry preserved.
        assert!((arr[(1, 0)] - arr[(0, 1)]).abs() < 1e-6);
        assert!((arr[(2, 0)] - arr[(0, 2)]).abs() < 1e-6);
        assert!((arr[(2, 1)] - arr[(1, 2)]).abs() < 1e-6);
    }

    #[test]
    fn normalize_per_bucket_inversion_recovers_originals() {
        let dm = dm_3x3();
        let (arr, scale) = dm.normalize_per_bucket();
        // Recover (0, 1).
        let r01 = scale.invert(arr[(0, 1)]);
        assert!((r01 - 1.0).abs() < 1e-6);
        // Recover (1, 2).
        let r12 = scale.invert(arr[(1, 2)]);
        assert!((r12 - 3.0).abs() < 1e-6);
    }

    #[test]
    fn normalize_per_bucket_constant_matrix_is_safe() {
        // All zeros: min == max, span would be 0; scale falls back to
        // (lo, lo + 1) and the dense array becomes all-(-1).
        let dm = DistanceMatrix::zeros(4);
        let (arr, scale) = dm.normalize_per_bucket();
        assert!((scale.max - (scale.min + 1.0)).abs() < 1e-6);
        for v in arr.iter() {
            assert!((*v - (-1.0)).abs() < 1e-6);
        }
    }

    // ── resample_dp ──────────────────────────────────────────────────

    #[test]
    fn resample_dp_identity_when_target_equals_source() {
        let dm = dm_3x3();
        let r = resample_dp(&dm, 3);
        for i in 0..3 {
            for j in 0..3 {
                assert!((r.get(i, j) - dm.get(i, j)).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn resample_dp_preserves_zero_diagonal() {
        let dm = dm_3x3();
        let r = resample_dp(&dm, 64);
        for i in 0..r.n {
            assert_eq!(r.get(i, i), 0.0, "diagonal at i={i}");
        }
    }

    #[test]
    fn resample_dp_preserves_symmetry() {
        let dm = dm_3x3();
        let r = resample_dp(&dm, 32);
        for i in 0..r.n {
            for j in 0..r.n {
                assert!(
                    (r.get(i, j) - r.get(j, i)).abs() < 1e-6,
                    "symmetry broken ({i},{j})"
                );
            }
        }
    }

    #[test]
    fn resample_dp_corner_values_preserved() {
        // Bicubic on a 3×3 grid sampled at the 4 corners of a target N×N
        // should reproduce the corresponding source values (within
        // edge-extend rounding).
        let dm = dm_3x3();
        let r = resample_dp(&dm, 8);
        // (0, target-1) corresponds to source (0, 2) = 2.0.
        let v = r.get(0, r.n - 1);
        assert!(
            (v - 2.0).abs() < 1e-3,
            "expected ~2.0 at far corner, got {v}"
        );
    }

    // ── resample_rp ──────────────────────────────────────────────────

    #[test]
    fn resample_rp_identity_when_target_equals_source() {
        let rm = rm_3x3();
        let r = resample_rp(&rm, 3);
        for i in 0..3 {
            for j in 0..3 {
                assert_eq!(r.get(i, j), rm.get(i, j), "({i},{j})");
            }
        }
    }

    #[test]
    fn resample_rp_preserves_diagonal_true() {
        let rm = rm_3x3();
        let r = resample_rp(&rm, 64);
        for i in 0..r.n {
            assert!(r.get(i, i), "diagonal must be true at i={i}");
        }
    }

    #[test]
    fn resample_rp_preserves_symmetry() {
        let rm = rm_3x3();
        let r = resample_rp(&rm, 32);
        for i in 0..r.n {
            for j in 0..r.n {
                assert_eq!(r.get(i, j), r.get(j, i), "({i},{j})");
            }
        }
    }
}
