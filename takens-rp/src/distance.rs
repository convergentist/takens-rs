//! Stage 4 — Dual distance matrices with α-weighted combination.
//!
//! Computes pairwise L2 distance matrices independently for the price and
//! volume subspaces, normalizes each to `[0, 1]`, and combines as:
//!
//! ```text
//! D[i][j] = α · D̂_price[i][j] + (1 − α) · D̂_volume[i][j]
//! ```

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
}
