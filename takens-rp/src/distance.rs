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
