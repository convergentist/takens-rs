//! Two-sample Kolmogorov-Smirnov distance over successive 8-hour
//! trading-session RQA distributions.
//!
//! Per `engineering_proposal.md` Part I, Stage 1:
//!
//! - Sessions are **fixed 8-hour shifts** (Asia / EU / US) anchored to
//!   the UTC epoch — i.e. session boundaries are at `t mod 8h == 0`.
//! - For each (cell, scalar) we compute KS distance between the
//!   distribution of RQA scalar values from session `i` and the
//!   distribution from session `i + 1`.
//! - The output is a session-pair time series of KS distances per
//!   (cell, scalar). Bootstrap CIs are computed over `B = 1000` Rayon
//!   parallelised resamples (locked in
//!   [`crate::spec::StationarityScoreSpec`]).

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Session window width in nanoseconds (8 hours, locked).
pub const SESSION_NS: u64 = 8 * 60 * 60 * 1_000_000_000;

/// Result of a single two-sample KS test, including bootstrap CI.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KsResult {
    /// KS statistic D = sup |F_a(x) - F_b(x)|.
    pub d: f64,
    /// Sample size of the first session (a).
    pub n_a: usize,
    /// Sample size of the second session (b).
    pub n_b: usize,
    /// 2.5%-percentile bootstrap estimate of D (lower CI).
    pub d_ci_lo: f64,
    /// 97.5%-percentile bootstrap estimate of D (upper CI).
    pub d_ci_hi: f64,
    /// Bootstrap repetition count B.
    pub bootstrap_b: usize,
}

/// Slice a (timestamp_ns, scalar_value) sequence into 8-hour
/// session buckets.
///
/// Returns `Vec<(session_id, Vec<f64>)>` where `session_id =
/// timestamp_ns / SESSION_NS` and the inner vector preserves input order.
/// Sessions with no observations are *not* emitted; downstream code
/// that wants successive-pair semantics must look at the actual
/// session ids to detect gaps.
pub fn sessions_8h_pairs(observations: &[(u64, f64)]) -> Vec<(u64, Vec<f64>)> {
    session_groups(observations, SESSION_NS)
}

/// Group `(timestamp_ns, value)` observations into fixed windows of
/// `window_ns` anchored to the UTC epoch. `session_id = ts / window_ns`.
pub fn session_groups(observations: &[(u64, f64)], window_ns: u64) -> Vec<(u64, Vec<f64>)> {
    assert!(window_ns > 0, "window_ns must be > 0");
    if observations.is_empty() {
        return Vec::new();
    }
    let mut out: Vec<(u64, Vec<f64>)> = Vec::new();
    for &(ts, v) in observations {
        let sid = ts / window_ns;
        match out.last_mut() {
            Some((cur, vals)) if *cur == sid => vals.push(v),
            _ => out.push((sid, vec![v])),
        }
    }
    out
}

/// Two-sample Kolmogorov-Smirnov statistic D = sup |F_a − F_b|.
///
/// Implementation: sort both samples, walk both indices in lock-step,
/// tracking the running CDF difference. O((n_a + n_b) · log(n_a + n_b)).
/// Equal values are tied — the running max is computed *after* both
/// running indices have advanced past every tied value, which is the
/// standard convention.
pub fn ks_statistic(a: &[f64], b: &[f64]) -> f64 {
    if a.is_empty() || b.is_empty() {
        return f64::NAN;
    }
    let mut sa: Vec<f64> = a.to_vec();
    let mut sb: Vec<f64> = b.to_vec();
    sa.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    sb.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));

    let na_inv = 1.0 / sa.len() as f64;
    let nb_inv = 1.0 / sb.len() as f64;

    let mut i = 0usize;
    let mut j = 0usize;
    let mut cdf_a = 0.0_f64;
    let mut cdf_b = 0.0_f64;
    let mut d_max = 0.0_f64;

    while i < sa.len() && j < sb.len() {
        let x = sa[i].min(sb[j]);
        // Advance both indices past every tied value at x.
        while i < sa.len() && sa[i] <= x {
            cdf_a += na_inv;
            i += 1;
        }
        while j < sb.len() && sb[j] <= x {
            cdf_b += nb_inv;
            j += 1;
        }
        let diff = (cdf_a - cdf_b).abs();
        if diff > d_max {
            d_max = diff;
        }
    }
    // After the loop one of the CDFs is at 1.0 and the other catches
    // up; the running max is already correct.
    d_max
}

/// Two-sample KS test with bootstrap confidence intervals.
///
/// `b` is the number of bootstrap repetitions (typically `B = 1000`
/// per the locked spec). The bootstrap is parametric over `(rng_seed,
/// b_idx)` so reruns with the same seed are bit-identical (R4.4).
pub fn ks_two_sample(
    a: &[f64],
    b: &[f64],
    bootstrap_b: usize,
    rng_seed: u64,
) -> KsResult {
    let d = ks_statistic(a, b);
    let n_a = a.len();
    let n_b = b.len();

    if !d.is_finite() || bootstrap_b == 0 {
        return KsResult {
            d,
            n_a,
            n_b,
            d_ci_lo: f64::NAN,
            d_ci_hi: f64::NAN,
            bootstrap_b,
        };
    }

    // Pool both samples, then for each bootstrap resample draw n_a + n_b
    // values *with replacement* from the pool, split into two groups,
    // recompute D. The seed mixing keeps each iteration deterministic.
    let pool: Vec<f64> = a.iter().chain(b.iter()).copied().collect();
    let pool_len = pool.len();

    let mut ds: Vec<f64> = (0..bootstrap_b)
        .into_par_iter()
        .map(|bi| {
            let mut rng = SplitMix64::new(rng_seed.wrapping_add(bi as u64));
            let mut ra: Vec<f64> = (0..n_a)
                .map(|_| pool[(rng.next_u64() as usize) % pool_len])
                .collect();
            let mut rb: Vec<f64> = (0..n_b)
                .map(|_| pool[(rng.next_u64() as usize) % pool_len])
                .collect();
            // ks_statistic does its own sorting.
            let _ = (&mut ra, &mut rb);
            ks_statistic(&ra, &rb)
        })
        .collect();

    ds.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    let lo_idx = ((bootstrap_b as f64) * 0.025).floor() as usize;
    let hi_idx = ((bootstrap_b as f64) * 0.975).ceil() as usize - 1;
    let d_ci_lo = ds[lo_idx.min(ds.len() - 1)];
    let d_ci_hi = ds[hi_idx.min(ds.len() - 1)];

    KsResult {
        d,
        n_a,
        n_b,
        d_ci_lo,
        d_ci_hi,
        bootstrap_b,
    }
}

/// Convenience: compute the KS distance time series for successive
/// session pairs in the input observations. Returns
/// `(session_pair_index, KsResult)` ignoring any session gap.
pub fn ks_session_pair_series(
    observations: &[(u64, f64)],
    bootstrap_b: usize,
    rng_seed: u64,
) -> Vec<(u64, u64, KsResult)> {
    ks_session_pair_series_with_window(observations, bootstrap_b, rng_seed, SESSION_NS)
}

/// [`ks_session_pair_series`] with an explicit session window (e.g.
/// `spec.session_window_ns`).
pub fn ks_session_pair_series_with_window(
    observations: &[(u64, f64)],
    bootstrap_b: usize,
    rng_seed: u64,
    window_ns: u64,
) -> Vec<(u64, u64, KsResult)> {
    let sessions = session_groups(observations, window_ns);
    if sessions.len() < 2 {
        return Vec::new();
    }
    sessions
        .windows(2)
        .enumerate()
        .map(|(idx, w)| {
            let (sid_a, vals_a) = (&w[0].0, &w[0].1);
            let (sid_b, vals_b) = (&w[1].0, &w[1].1);
            let res = ks_two_sample(
                vals_a,
                vals_b,
                bootstrap_b,
                rng_seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(idx as u64),
            );
            (*sid_a, *sid_b, res)
        })
        .collect()
}

// ── SplitMix64 PRNG ────────────────────────────────────────────────────────
//
// Reference SplitMix64 from "Fast Splittable Pseudorandom Number Generators"
// (Steele, Lea, Flood, OOPSLA '14). Used here only for deterministic
// bootstrap sampling; the cryptographic strength is irrelevant.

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

    #[test]
    fn session_groups_6h() {
        let h6 = 6 * 60 * 60 * 1_000_000_000_u64;
        let obs = vec![(0_u64, 1.0), (h6 - 1, 2.0), (h6, 3.0), (3 * h6, 4.0)];
        let s = session_groups(&obs, h6);
        let ids: Vec<u64> = s.iter().map(|x| x.0).collect();
        assert_eq!(ids, vec![0, 1, 3]);
        assert_eq!(s[0].1, vec![1.0, 2.0]);
    }

    #[test]
    fn session_ns_constant_is_8_hours() {
        assert_eq!(SESSION_NS, 28_800_000_000_000);
    }

    #[test]
    fn sessions_8h_groups_by_8h_window() {
        let obs = vec![
            (0_u64, 1.0),
            (1_000_000_000, 2.0),
            (SESSION_NS - 1, 3.0),     // same session as above
            (SESSION_NS, 4.0),         // new session
            (SESSION_NS + 100, 5.0),
            (3 * SESSION_NS, 6.0),     // skip session 2
        ];
        let s = sessions_8h_pairs(&obs);
        assert_eq!(s.len(), 3);
        assert_eq!(s[0].0, 0);
        assert_eq!(s[0].1, vec![1.0, 2.0, 3.0]);
        assert_eq!(s[1].0, 1);
        assert_eq!(s[1].1, vec![4.0, 5.0]);
        assert_eq!(s[2].0, 3);
        assert_eq!(s[2].1, vec![6.0]);
    }

    #[test]
    fn ks_identical_samples_zero() {
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let b = a.clone();
        let d = ks_statistic(&a, &b);
        assert!(d < 1e-12, "D={d}");
    }

    #[test]
    fn ks_disjoint_samples_full_separation() {
        // a = {1, 2, 3}; b = {10, 20, 30}: at any x in (3, 10) F_a=1, F_b=0 → D=1.
        let a = vec![1.0, 2.0, 3.0];
        let b = vec![10.0, 20.0, 30.0];
        let d = ks_statistic(&a, &b);
        assert!((d - 1.0).abs() < 1e-12, "D={d}");
    }

    #[test]
    fn ks_known_value_small_case() {
        // Standard worked example: a = [1,2,3], b = [2,3,4].
        // Sorted CDFs at x=1: F_a=1/3, F_b=0    → diff 1/3
        //          at x=2: F_a=2/3, F_b=1/3 → diff 1/3
        //          at x=3: F_a=1,   F_b=2/3 → diff 1/3
        //          at x=4: F_a=1,   F_b=1   → diff 0
        // Expected D = 1/3.
        let a = vec![1.0, 2.0, 3.0];
        let b = vec![2.0, 3.0, 4.0];
        let d = ks_statistic(&a, &b);
        assert!((d - 1.0 / 3.0).abs() < 1e-12, "D={d}");
    }

    #[test]
    fn ks_symmetric_in_arguments() {
        let a = vec![0.1, 0.4, 0.6, 0.9];
        let b = vec![0.2, 0.5, 0.8];
        let d_ab = ks_statistic(&a, &b);
        let d_ba = ks_statistic(&b, &a);
        assert!((d_ab - d_ba).abs() < 1e-12);
    }

    #[test]
    fn ks_handles_ties() {
        let a = vec![1.0, 1.0, 2.0];
        let b = vec![1.0, 2.0, 2.0];
        let d = ks_statistic(&a, &b);
        // After x=1: F_a = 2/3, F_b = 1/3 → diff 1/3
        // After x=2: F_a = 1.0, F_b = 1.0 → diff 0
        assert!((d - 1.0 / 3.0).abs() < 1e-12, "D={d}");
    }

    #[test]
    fn ks_two_sample_bootstrap_is_deterministic() {
        let a: Vec<f64> = (0..100).map(|i| i as f64).collect();
        let b: Vec<f64> = (50..200).map(|i| i as f64).collect();
        let r1 = ks_two_sample(&a, &b, 200, 42);
        let r2 = ks_two_sample(&a, &b, 200, 42);
        assert_eq!(r1, r2);
        assert_eq!(r1.bootstrap_b, 200);
        assert!(r1.d > 0.0 && r1.d < 1.0);
        assert!(r1.d_ci_lo <= r1.d_ci_hi);
    }

    #[test]
    fn ks_session_pair_series_only_emits_consecutive_sessions() {
        // 3 sessions worth of data → 2 session pairs.
        let mut obs = Vec::new();
        for s in 0..3 {
            for k in 0..50 {
                let ts = s * SESSION_NS + (k * SESSION_NS / 100);
                obs.push((ts, (s as f64) + (k as f64) * 0.01));
            }
        }
        let series = ks_session_pair_series(&obs, 50, 0xC001D00D);
        assert_eq!(series.len(), 2);
        assert_eq!(series[0].0, 0);
        assert_eq!(series[0].1, 1);
        assert_eq!(series[1].0, 1);
        assert_eq!(series[1].1, 2);
    }
}
