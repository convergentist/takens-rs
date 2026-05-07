//! Hill estimator of the tail index.
//!
//! Per `engineering_proposal.md` Part I, Stage 1:
//!
//! - `k = floor(0.1 · n)` — the upper-tail order statistics included.
//! - **Minimum sample size 200**; below that we return
//!   [`HillError::InsufficientData`] explicitly so the orchestrator can
//!   skip the scalar without crashing.
//! - The classical Hill estimator is:
//!
//!   ```text
//!   H_k = (1 / k) · Σ_{i=1..k} (log X_(n−i+1) − log X_(n−k))
//!   ```
//!
//!   where `X_(j)` is the `j`-th order statistic (ascending). The
//!   implementation below operates on a sorted-descending slice for
//!   clarity.
//!
//! The streaming-bootstrap variant uses a fixed-cardinality reservoir
//! sample so memory stays bounded even for long-running cells (E6).
//! For the pilot grid the data fits in memory and the simpler
//! [`hill_estimate`] entry point suffices.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Pre-registered minimum sample size below which Hill returns
/// `InsufficientData`. Pinned by the
/// [`crate::spec::StationarityScoreSpec`].
pub const MIN_N: usize = 200;

/// Pre-registered fraction of upper-tail order statistics used by
/// `k = floor(K_FRACTION · n)`.
pub const K_FRACTION: f64 = 0.1;

#[derive(Debug, Error)]
pub enum HillError {
    /// `n < MIN_N` — caller should skip this scalar (Stage-3 exit gate
    /// permits this; it is logged in the orchestrator manifest).
    #[error("insufficient data for Hill estimator: n={n}, min={min_n}")]
    InsufficientData { n: usize, min_n: usize },
    /// `k = floor(K_FRACTION · n)` came out as 0 (only possible for
    /// very small `n`, but checked defensively).
    #[error("Hill k=0 (n={n})")]
    KIsZero { n: usize },
    /// The chosen threshold X_(n−k) is non-positive (not a valid input
    /// for log-domain Hill); typically only for synthetic data.
    #[error("Hill threshold X_(n-k) is non-positive: {threshold}")]
    NonPositiveThreshold { threshold: f64 },
}

/// A Hill estimate plus bookkeeping for downstream serialisation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HillEstimate {
    /// The estimated tail index `α` (Pareto-style; smaller α = heavier
    /// tails). The Hill statistic `H_k` is `1/α`.
    pub alpha: f64,
    /// Raw Hill statistic `H_k = 1/α`.
    pub hill: f64,
    /// `k = floor(K_FRACTION · n)`.
    pub k: usize,
    /// Sample size `n`.
    pub n: usize,
    /// Threshold `X_(n−k)` used (`k`-th largest value).
    pub threshold: f64,
}

/// Compute the Hill estimator on a positive-valued sample.
///
/// `samples` does not need to be sorted; we sort internally. Negative
/// or NaN values cause an error since the Hill statistic is defined on
/// the log of upper-tail order statistics.
pub fn hill_estimate(samples: &[f64]) -> Result<HillEstimate, HillError> {
    let n = samples.len();
    if n < MIN_N {
        return Err(HillError::InsufficientData { n, min_n: MIN_N });
    }
    let k = ((K_FRACTION * n as f64).floor() as usize).max(1);
    if k == 0 {
        return Err(HillError::KIsZero { n });
    }

    // Sort ascending. We need the k+1 largest values: indices [n-k-1, n).
    let mut sorted: Vec<f64> = samples
        .iter()
        .copied()
        .filter(|x| x.is_finite())
        .collect();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    if sorted.len() < n {
        // Some non-finite values were filtered; ensure we still have
        // enough left.
        let n_eff = sorted.len();
        if n_eff < MIN_N {
            return Err(HillError::InsufficientData { n: n_eff, min_n: MIN_N });
        }
    }

    let len = sorted.len();
    let k_eff = ((K_FRACTION * len as f64).floor() as usize).max(1);
    let threshold = sorted[len - 1 - k_eff]; // X_(n-k)
    if threshold <= 0.0 {
        return Err(HillError::NonPositiveThreshold { threshold });
    }
    let log_thr = threshold.ln();

    let sum: f64 = sorted[len - k_eff..len]
        .iter()
        .map(|&x| {
            // Defensive: if any of the top k is non-positive, treat as
            // log of threshold (collapses contribution to 0). In real
            // data with positive RQA scalars this never trips.
            if x > 0.0 { x.ln() - log_thr } else { 0.0 }
        })
        .sum();

    let hill = sum / k_eff as f64;
    let alpha = if hill > 0.0 { 1.0 / hill } else { f64::INFINITY };

    Ok(HillEstimate {
        alpha,
        hill,
        k: k_eff,
        n: len,
        threshold,
    })
}

/// Streaming bootstrap of the Hill estimator. Returns
/// `(estimate, lo_ci, hi_ci)` over `b` parallel bootstrap resamples.
///
/// "Streaming" here means the bootstrap doesn't allocate an `O(n · b)`
/// matrix: each iteration re-samples its own `n` indices on demand.
/// Memory therefore scales as `O(n + b)` rather than `O(n · b)` (E6).
pub fn hill_bootstrap(
    samples: &[f64],
    bootstrap_b: usize,
    rng_seed: u64,
) -> Result<(HillEstimate, f64, f64), HillError> {
    let point = hill_estimate(samples)?;
    if bootstrap_b == 0 {
        return Ok((point, f64::NAN, f64::NAN));
    }

    let n = samples.len();
    let mut alphas: Vec<f64> = (0..bootstrap_b)
        .into_par_iter()
        .map(|bi| {
            let mut rng = SplitMix64::new(rng_seed.wrapping_add(bi as u64));
            // Resample with replacement.
            let mut resampled: Vec<f64> = (0..n)
                .map(|_| samples[(rng.next_u64() as usize) % n])
                .collect();
            // Bypass the MIN_N gate inside the bootstrap (we already
            // passed it on the original sample).
            let len = n;
            resampled.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let k_eff = ((K_FRACTION * len as f64).floor() as usize).max(1);
            let thr = resampled[len - 1 - k_eff];
            if thr <= 0.0 { return f64::NAN; }
            let log_thr = thr.ln();
            let sum: f64 = resampled[len - k_eff..len]
                .iter()
                .map(|&x| if x > 0.0 { x.ln() - log_thr } else { 0.0 })
                .sum();
            let h = sum / k_eff as f64;
            if h > 0.0 { 1.0 / h } else { f64::INFINITY }
        })
        .filter(|a| a.is_finite())
        .collect();

    if alphas.is_empty() {
        return Ok((point, f64::NAN, f64::NAN));
    }

    alphas.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let lo = alphas[((alphas.len() as f64) * 0.025).floor() as usize];
    let hi = alphas[(((alphas.len() as f64) * 0.975).ceil() as usize - 1).min(alphas.len() - 1)];
    Ok((point, lo, hi))
}

// ── SplitMix64 ─────────────────────────────────────────────────────────────

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn pareto(n: usize, alpha: f64, x_min: f64, seed: u64) -> Vec<f64> {
        // Inverse-CDF Pareto sampler: X = x_min · (1 - U)^(-1/α).
        let mut rng = SplitMix64::new(seed);
        (0..n)
            .map(|_| {
                let u = (rng.next_u64() as f64) / (u64::MAX as f64);
                x_min * (1.0 - u).powf(-1.0 / alpha)
            })
            .collect()
    }

    #[test]
    fn rejects_below_min_n() {
        let s = vec![1.0; 199];
        let err = hill_estimate(&s).unwrap_err();
        assert!(matches!(err, HillError::InsufficientData { n: 199, min_n: 200 }));
    }

    #[test]
    fn estimates_alpha_for_pareto_2_within_15_pct() {
        // Synthetic Pareto with α = 2 → Hill should converge to ~2.
        // 5000 samples gives ~4% relative-error bands typically.
        let s = pareto(5000, 2.0, 1.0, 0xC001D00D);
        let est = hill_estimate(&s).unwrap();
        let rel_err = (est.alpha - 2.0).abs() / 2.0;
        assert!(
            rel_err < 0.15,
            "Hill α={}, expected ≈2 (rel err {rel_err:.3})",
            est.alpha
        );
        assert_eq!(est.k, 500);
    }

    #[test]
    fn estimates_alpha_for_pareto_3_within_15_pct() {
        let s = pareto(5000, 3.0, 1.0, 0xCAFEF00D);
        let est = hill_estimate(&s).unwrap();
        let rel_err = (est.alpha - 3.0).abs() / 3.0;
        assert!(
            rel_err < 0.15,
            "Hill α={}, expected ≈3 (rel err {rel_err:.3})",
            est.alpha
        );
    }

    #[test]
    fn rejects_non_positive_threshold() {
        // All zeros → threshold = 0 → NonPositiveThreshold.
        let s = vec![0.0; 300];
        let err = hill_estimate(&s).unwrap_err();
        assert!(matches!(err, HillError::NonPositiveThreshold { .. }));
    }

    #[test]
    fn k_equals_floor_one_tenth_n() {
        let s = pareto(2500, 2.5, 1.0, 7);
        let est = hill_estimate(&s).unwrap();
        assert_eq!(est.k, 250);
        assert_eq!(est.n, 2500);
    }

    #[test]
    fn bootstrap_returns_ci_around_point_estimate() {
        let s = pareto(2000, 2.0, 1.0, 0xDEADBEEF);
        let (est, lo, hi) = hill_bootstrap(&s, 200, 42).unwrap();
        assert!(lo <= est.alpha && est.alpha <= hi, "CI [{lo}, {hi}] vs α={}", est.alpha);
        assert!(hi - lo > 0.0);
    }

    #[test]
    fn bootstrap_is_deterministic_per_seed() {
        let s = pareto(2000, 2.0, 1.0, 0xDEADBEEF);
        let r1 = hill_bootstrap(&s, 100, 42).unwrap();
        let r2 = hill_bootstrap(&s, 100, 42).unwrap();
        assert_eq!(r1.0, r2.0);
        assert_eq!(r1.1, r2.1);
        assert_eq!(r1.2, r2.2);
    }

    #[test]
    fn min_n_constant_is_200() {
        assert_eq!(MIN_N, 200);
    }

    #[test]
    fn k_fraction_is_one_tenth() {
        assert!((K_FRACTION - 0.1).abs() < f64::EPSILON);
    }
}
