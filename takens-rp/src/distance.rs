//! Stage 4 — Dual distance matrices with α-weighted combination.
//!
//! Computes pairwise L2 distance matrices independently for the price and
//! volume subspaces, normalizes each to `[0, 1]`, and combines as:
//!
//! ```text
//! D[i][j] = α · D̂_price[i][j] + (1 − α) · D̂_volume[i][j]
//! ```
//!
//! ## Stage-2 distance metrics (`engineering_proposal.md` Part I)
//!
//! The headline metric is L2 (Euclidean), which is what
//! [`compute_subspace_distances`] produces. Stage 2 adds a
//! Wasserstein-1 ablation behind the [`DistanceMetric`] enum:
//!
//! - [`DistanceMetric::Euclidean`] — the existing L2 path.
//! - [`DistanceMetric::WassersteinOne`] — `W1(u, v) = Σ_b |U_b − V_b|`
//!   computed on the per-snapshot CDFs over the 50-bin (`STATE_DIM`)
//!   support. This is appendix-only per Part I.

use rayon::prelude::*;

use crate::error::{PipelineError, Result};
use crate::types::{DistanceMatrix, LobVector};

/// Compute the two subspace distance matrices from a sequence of
/// [`LobVector`]s.
///
/// Returns `(D_price, D_volume)`, both packed upper-triangular.
/// Computation is parallelized over rows via `rayon`.
pub fn compute_subspace_distances(
    vectors: &[LobVector],
) -> Result<(DistanceMatrix, DistanceMatrix)> {
    let n = vectors.len();
    if n < 2 {
        return Err(PipelineError::Distance(
            "need at least 2 vectors for a distance matrix".into(),
        ));
    }

    let d_price = pairwise_l2(vectors, |v| &v.price, n);
    let d_volume = pairwise_l2(vectors, |v| &v.volume, n);

    Ok((d_price, d_volume))
}

/// Combine two normalized subspace distance matrices with weighting `α`.
pub fn combine(
    d_price: &DistanceMatrix,
    d_volume: &DistanceMatrix,
    alpha: f64,
) -> Result<DistanceMatrix> {
    if d_price.n != d_volume.n {
        return Err(PipelineError::Distance(
            "subspace matrices have different sizes".into(),
        ));
    }

    let dp = d_price.normalized();
    let dv = d_volume.normalized();

    let beta = 1.0 - alpha;
    let data: Vec<f64> = dp
        .data
        .iter()
        .zip(dv.data.iter())
        .map(|(&p, &v)| alpha * p + beta * v)
        .collect();

    Ok(DistanceMatrix { n: dp.n, data })
}

// ── DistanceMetric (Stage-2) ───────────────────────────────────────────────

/// Choice of pairwise-distance metric used to build the subspace
/// distance matrices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum DistanceMetric {
    /// L2 (Euclidean) — the headline metric. Default.
    Euclidean,
    /// Wasserstein-1 between per-snapshot CDFs (appendix-only).
    WassersteinOne,
}

impl Default for DistanceMetric {
    fn default() -> Self {
        DistanceMetric::Euclidean
    }
}

impl DistanceMetric {
    /// Stable lowercase string label used in artifact directory paths
    /// and inventory metadata.
    pub fn as_str(&self) -> &'static str {
        match self {
            DistanceMetric::Euclidean => "euclidean",
            DistanceMetric::WassersteinOne => "wasserstein1",
        }
    }
}

/// Wasserstein-1 distance between two non-negative vectors interpreted
/// as discrete distributions on a regular ordered support `[0..n)`.
///
/// Per Part I, the closed form for 1-D distributions on a regular grid
/// is the L1 distance between cumulative-sum vectors:
///
/// ```text
/// W1(u, v) = Σ_b |U_b − V_b|
/// ```
///
/// `u` and `v` must have equal length. The function does *not*
/// renormalize the inputs — callers are responsible for ensuring `u`
/// and `v` already represent comparable distributions (for the
/// volume subspace, that means using
/// [`crate::represent::vectorize_with_baseline`] so both are scaled
/// against the same `(total_bid, total_ask)` baseline).
pub fn wasserstein1_cdf(u: &[f64], v: &[f64]) -> Result<f64> {
    if u.len() != v.len() {
        return Err(PipelineError::Distance(format!(
            "Wasserstein-1 length mismatch: u={} v={}",
            u.len(),
            v.len(),
        )));
    }
    let mut acc_u = 0.0_f64;
    let mut acc_v = 0.0_f64;
    let mut total = 0.0_f64;
    for (&ui, &vi) in u.iter().zip(v.iter()) {
        acc_u += ui;
        acc_v += vi;
        total += (acc_u - acc_v).abs();
    }
    Ok(total)
}

/// Variant of [`compute_subspace_distances`] that selects the pairwise
/// metric. For [`DistanceMetric::Euclidean`] this is exactly the
/// existing L2 path; for [`DistanceMetric::WassersteinOne`] each side
/// is computed via [`wasserstein1_cdf`] over its respective subspace.
pub fn compute_subspace_distances_with_metric(
    vectors: &[LobVector],
    metric: DistanceMetric,
) -> Result<(DistanceMatrix, DistanceMatrix)> {
    match metric {
        DistanceMetric::Euclidean => compute_subspace_distances(vectors),
        DistanceMetric::WassersteinOne => {
            let n = vectors.len();
            if n < 2 {
                return Err(PipelineError::Distance(
                    "need at least 2 vectors for a distance matrix".into(),
                ));
            }
            let d_price = pairwise(vectors, n, |a, b| {
                wasserstein1_cdf(a.price.as_slice(), b.price.as_slice()).unwrap_or(f64::INFINITY)
            });
            let d_volume = pairwise(vectors, n, |a, b| {
                wasserstein1_cdf(a.volume.as_slice(), b.volume.as_slice()).unwrap_or(f64::INFINITY)
            });
            Ok((d_price, d_volume))
        }
    }
}

/// Generic parallel pairwise computation in packed upper-tri form.
fn pairwise<F>(vectors: &[LobVector], n: usize, dist: F) -> DistanceMatrix
where
    F: Fn(&LobVector, &LobVector) -> f64 + Sync,
{
    let row_distances: Vec<Vec<f64>> = (0..n.saturating_sub(1))
        .into_par_iter()
        .map(|i| {
            (i + 1..n)
                .map(|j| dist(&vectors[i], &vectors[j]))
                .collect()
        })
        .collect();
    let data: Vec<f64> = row_distances.into_iter().flatten().collect();
    DistanceMatrix { n, data }
}

// ── Internal ────────────────────────────────────────────────────────────────

/// Compute the packed upper-triangular pairwise L2 distance matrix for
/// one subspace, parallelized by row.
///
/// Each row `i` produces `(n - i - 1)` distances to all `j > i`.
/// Rows are computed in parallel via `rayon` and then flattened into
/// the packed storage.
fn pairwise_l2<F>(
    vectors: &[LobVector],
    subspace: F,
    n: usize,
) -> DistanceMatrix
where
    F: Fn(&LobVector) -> &nalgebra::DVector<f64> + Sync,
{
    // Each row i produces a Vec<f64> of length (n - i - 1).
    // We compute all rows in parallel, then flatten into packed storage.
    let row_distances: Vec<Vec<f64>> = (0..n.saturating_sub(1))
        .into_par_iter()
        .map(|i| {
            let vi = subspace(&vectors[i]);
            (i + 1..n)
                .map(|j| {
                    let vj = subspace(&vectors[j]);
                    let diff = vi - vj;
                    diff.norm()
                })
                .collect()
        })
        .collect();

    let data: Vec<f64> = row_distances.into_iter().flatten().collect();

    DistanceMatrix { n, data }
}

// ── Tests ──────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{DistanceMatrix, LobVector};
    use nalgebra::DVector;

    /// Build a LobVector with explicit price/volume vectors.
    fn make_vec(ts: u64, price: &[f64], volume: &[f64]) -> LobVector {
        LobVector {
            timestamp_ns: ts,
            price: DVector::from_vec(price.to_vec()),
            volume: DVector::from_vec(volume.to_vec()),
        }
    }

    #[test]
    fn fewer_than_two_vectors_returns_error() {
        let v = make_vec(1, &[1.0, 2.0], &[0.5, 0.5]);
        let err = compute_subspace_distances(&[v]).unwrap_err();
        assert!(matches!(err, PipelineError::Distance(_)));
    }

    #[test]
    fn two_identical_vectors_zero_distance() {
        let v1 = make_vec(1, &[1.0, 2.0], &[0.5, 0.5]);
        let v2 = make_vec(2, &[1.0, 2.0], &[0.5, 0.5]);
        let (dp, dv) = compute_subspace_distances(&[v1, v2]).unwrap();
        assert!((dp.get(0, 1)).abs() < 1e-10);
        assert!((dv.get(0, 1)).abs() < 1e-10);
    }

    #[test]
    fn known_l2_distance() {
        // price vectors: [1, 0] and [0, 1] → L2 = sqrt(2)
        let v1 = make_vec(1, &[1.0, 0.0], &[0.5, 0.5]);
        let v2 = make_vec(2, &[0.0, 1.0], &[0.5, 0.5]);
        let (dp, _) = compute_subspace_distances(&[v1, v2]).unwrap();
        assert!((dp.get(0, 1) - std::f64::consts::SQRT_2).abs() < 1e-10);
    }

    #[test]
    fn distance_matrix_symmetry() {
        let vecs = vec![
            make_vec(1, &[1.0, 2.0, 3.0], &[0.3, 0.3, 0.4]),
            make_vec(2, &[4.0, 5.0, 6.0], &[0.1, 0.2, 0.7]),
            make_vec(3, &[7.0, 8.0, 9.0], &[0.5, 0.3, 0.2]),
        ];
        let (dp, dv) = compute_subspace_distances(&vecs).unwrap();
        for i in 0..3 {
            for j in 0..3 {
                assert!(
                    (dp.get(i, j) - dp.get(j, i)).abs() < 1e-10,
                    "price symmetry ({i},{j})"
                );
                assert!(
                    (dv.get(i, j) - dv.get(j, i)).abs() < 1e-10,
                    "volume symmetry ({i},{j})"
                );
            }
        }
    }

    #[test]
    fn distance_matrix_diagonal_zero() {
        let vecs = vec![
            make_vec(1, &[1.0, 2.0], &[0.5, 0.5]),
            make_vec(2, &[3.0, 4.0], &[0.2, 0.8]),
            make_vec(3, &[5.0, 6.0], &[0.1, 0.9]),
        ];
        let (dp, dv) = compute_subspace_distances(&vecs).unwrap();
        for i in 0..3 {
            assert_eq!(dp.get(i, i), 0.0);
            assert_eq!(dv.get(i, i), 0.0);
        }
    }

    #[test]
    fn combine_mismatched_sizes_returns_error() {
        let d1 = DistanceMatrix::zeros(3);
        let d2 = DistanceMatrix::zeros(4);
        let err = combine(&d1, &d2, 0.5).unwrap_err();
        assert!(matches!(err, PipelineError::Distance(_)));
    }

    #[test]
    fn combine_alpha_one_pure_price() {
        let mut dp = DistanceMatrix::zeros(3);
        dp.set(0, 1, 10.0);
        dp.set(0, 2, 20.0);
        dp.set(1, 2, 5.0);

        let mut dv = DistanceMatrix::zeros(3);
        dv.set(0, 1, 100.0);
        dv.set(0, 2, 200.0);
        dv.set(1, 2, 50.0);

        let dc = combine(&dp, &dv, 1.0).unwrap();
        // α=1 → pure price (normalized). Max price = 20.
        assert!((dc.get(0, 2) - 1.0).abs() < 1e-10); // 20/20 * 1.0
        assert!((dc.get(0, 1) - 0.5).abs() < 1e-10); // 10/20 * 1.0
    }

    #[test]
    fn combine_alpha_zero_pure_volume() {
        let mut dp = DistanceMatrix::zeros(3);
        dp.set(0, 1, 10.0);
        dp.set(0, 2, 20.0);
        dp.set(1, 2, 5.0);

        let mut dv = DistanceMatrix::zeros(3);
        dv.set(0, 1, 100.0);
        dv.set(0, 2, 200.0);
        dv.set(1, 2, 50.0);

        let dc = combine(&dp, &dv, 0.0).unwrap();
        // α=0 → pure volume (normalized). Max volume = 200.
        assert!((dc.get(0, 2) - 1.0).abs() < 1e-10); // 200/200 * 1.0
        assert!((dc.get(0, 1) - 0.5).abs() < 1e-10); // 100/200 * 1.0
    }

    #[test]
    fn combine_alpha_half_weighted_average() {
        let mut dp = DistanceMatrix::zeros(2);
        dp.set(0, 1, 4.0); // normalized → 1.0

        let mut dv = DistanceMatrix::zeros(2);
        dv.set(0, 1, 2.0); // normalized → 1.0

        let dc = combine(&dp, &dv, 0.5).unwrap();
        // 0.5 * 1.0 + 0.5 * 1.0 = 1.0
        assert!((dc.get(0, 1) - 1.0).abs() < 1e-10);
    }

    #[test]
    fn combine_zero_matrices() {
        let dp = DistanceMatrix::zeros(3);
        let dv = DistanceMatrix::zeros(3);
        let dc = combine(&dp, &dv, 0.5).unwrap();
        for &v in &dc.data {
            assert_eq!(v, 0.0);
        }
    }

    #[test]
    fn three_point_triangle_inequality_sanity() {
        // For L2, triangle inequality holds: d(a,c) ≤ d(a,b) + d(b,c)
        let vecs = vec![
            make_vec(1, &[0.0, 0.0], &[0.5, 0.5]),
            make_vec(2, &[3.0, 0.0], &[0.5, 0.5]),
            make_vec(3, &[3.0, 4.0], &[0.5, 0.5]),
        ];
        let (dp, _) = compute_subspace_distances(&vecs).unwrap();
        let d01 = dp.get(0, 1); // 3.0
        let d12 = dp.get(1, 2); // 4.0
        let d02 = dp.get(0, 2); // 5.0
        assert!(d02 <= d01 + d12 + 1e-10, "triangle inequality");
        // This is actually a 3-4-5 right triangle
        assert!((d02 - 5.0).abs() < 1e-10);
    }

    // ── Stage-2: DistanceMetric + WassersteinOne ──────────────────────

    #[test]
    fn wasserstein1_zero_iff_inputs_identical() {
        let u = vec![1.0, 2.0, 3.0, 0.5];
        assert_eq!(wasserstein1_cdf(&u, &u).unwrap(), 0.0);
    }

    #[test]
    fn wasserstein1_nonnegative_property() {
        // Property test on a handful of small distributions.
        let cases = [
            (vec![1.0, 0.0, 0.0], vec![0.0, 0.0, 1.0]),
            (vec![0.5, 0.5, 0.0], vec![0.0, 0.5, 0.5]),
            (vec![1.0, 1.0, 1.0], vec![0.0, 1.0, 2.0]),
        ];
        for (u, v) in &cases {
            let w = wasserstein1_cdf(u, v).unwrap();
            assert!(w >= 0.0, "W1 must be non-negative, got {w}");
        }
    }

    #[test]
    fn wasserstein1_unit_mass_shift_equals_distance() {
        // Moving one unit of mass from bin 0 to bin 2 has W1 = 2.
        let u = vec![1.0, 0.0, 0.0];
        let v = vec![0.0, 0.0, 1.0];
        let w = wasserstein1_cdf(&u, &v).unwrap();
        // CDFs: U=[1,1,1], V=[0,0,1] → diffs |1|, |1|, |0| = 2.
        assert!((w - 2.0).abs() < 1e-12);
    }

    #[test]
    fn wasserstein1_symmetric_in_arguments() {
        let u = vec![0.2, 0.3, 0.5];
        let v = vec![0.1, 0.6, 0.3];
        let a = wasserstein1_cdf(&u, &v).unwrap();
        let b = wasserstein1_cdf(&v, &u).unwrap();
        assert!((a - b).abs() < 1e-12, "W1 must be symmetric: {a} vs {b}");
    }

    #[test]
    fn wasserstein1_length_mismatch_returns_error() {
        let u = vec![1.0, 0.0];
        let v = vec![0.0, 0.0, 1.0];
        let err = wasserstein1_cdf(&u, &v).unwrap_err();
        assert!(matches!(err, PipelineError::Distance(_)));
    }

    #[test]
    fn distance_metric_default_is_euclidean() {
        assert_eq!(DistanceMetric::default(), DistanceMetric::Euclidean);
        assert_eq!(DistanceMetric::Euclidean.as_str(), "euclidean");
        assert_eq!(DistanceMetric::WassersteinOne.as_str(), "wasserstein1");
    }

    #[test]
    fn compute_with_euclidean_matches_legacy_path() {
        let vecs = vec![
            make_vec(1, &[1.0, 2.0, 3.0], &[0.3, 0.3, 0.4]),
            make_vec(2, &[4.0, 5.0, 6.0], &[0.1, 0.2, 0.7]),
            make_vec(3, &[7.0, 8.0, 9.0], &[0.5, 0.3, 0.2]),
        ];
        let (legacy_p, legacy_v) = compute_subspace_distances(&vecs).unwrap();
        let (new_p, new_v) =
            compute_subspace_distances_with_metric(&vecs, DistanceMetric::Euclidean).unwrap();
        assert_eq!(legacy_p.data.len(), new_p.data.len());
        for (a, b) in legacy_p.data.iter().zip(new_p.data.iter()) {
            assert!((a - b).abs() < 1e-12);
        }
        for (a, b) in legacy_v.data.iter().zip(new_v.data.iter()) {
            assert!((a - b).abs() < 1e-12);
        }
    }

    #[test]
    fn compute_with_wasserstein_one_produces_valid_matrix() {
        // Use volume-like distributions on the price/volume axes so the
        // W1 CDF math is meaningful.
        let vecs = vec![
            make_vec(1, &[0.5, 0.5, 0.0], &[1.0, 0.0, 0.0]),
            make_vec(2, &[0.0, 0.5, 0.5], &[0.0, 0.0, 1.0]),
            make_vec(3, &[0.5, 0.5, 0.0], &[1.0, 0.0, 0.0]),
        ];
        let (dp, dv) =
            compute_subspace_distances_with_metric(&vecs, DistanceMetric::WassersteinOne).unwrap();
        // Diagonal-equivalent: identical pairs → 0.
        assert!((dp.get(0, 2)).abs() < 1e-12);
        assert!((dv.get(0, 2)).abs() < 1e-12);
        // Symmetry.
        for i in 0..3 {
            for j in 0..3 {
                assert!((dp.get(i, j) - dp.get(j, i)).abs() < 1e-12);
                assert!((dv.get(i, j) - dv.get(j, i)).abs() < 1e-12);
            }
        }
        // Non-negativity.
        for v in &dp.data {
            assert!(*v >= 0.0);
        }
    }
}
