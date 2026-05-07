//! Two-level ANOVA-style variance decomposition with **instrument** as
//! the grouping factor.
//!
//! Per `engineering_proposal.md` Part I, Stage 1, the Stationarity Score
//! includes a "hierarchical-variance-ratio" component capturing how
//! much of an RQA scalar's variance is *within* an instrument vs
//! *between* instruments. A high within/between ratio means the per-cell
//! distribution is more dispersed *within* a single instrument than
//! between different instruments — i.e. less stationary across exchanges.
//!
//! Closed-form ANOVA decomposition (no MCMC), suitable for the 36-cell
//! production grid. Returns a single ratio per (clock, scalar).

use serde::{Deserialize, Serialize};

/// Output of [`compute_hierarchical_variance_ratio`].
///
/// The headline scalar is `within_over_between` —
/// `within_variance / between_variance`. A small value means the
/// distribution is concentrated within instruments (high stationarity);
/// a large value means within-instrument variance swamps the
/// between-instrument signal.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HierarchicalVarianceRatio {
    /// `Σ_g n_g · (mean_g − grand_mean)²  /  (G − 1)` — the standard
    /// between-group MS (mean-square).
    pub between_ms: f64,
    /// `Σ_g Σ_{x in g} (x − mean_g)²  /  (N − G)` — the within-group MS.
    pub within_ms: f64,
    /// Ratio `within_ms / between_ms`. Defined as `+∞` when
    /// `between_ms == 0` and there's still within-group variance,
    /// `0` when both are zero.
    pub within_over_between: f64,
    /// Number of groups (instruments) with at least one observation.
    pub n_groups: usize,
    /// Total number of observations across all groups.
    pub n_total: usize,
}

/// Compute the within/between-instrument variance ratio.
///
/// Inputs come as `(group_id, value)` pairs. The closed-form ANOVA
/// decomposition is:
///
/// ```text
/// SS_total   = Σ_i (x_i − grand_mean)²
/// SS_between = Σ_g n_g · (mean_g − grand_mean)²
/// SS_within  = SS_total − SS_between
/// MS_between = SS_between / (G − 1)
/// MS_within  = SS_within  / (N − G)
/// ```
///
/// `group_id` can be any hashable token; we identify groups by string
/// equality. Empty groups are filtered out.
pub fn compute_hierarchical_variance_ratio<G>(
    observations: &[(G, f64)],
) -> HierarchicalVarianceRatio
where
    G: Eq + std::hash::Hash + Clone,
{
    use std::collections::HashMap;

    // Aggregate per-group sums and counts.
    let mut by_group: HashMap<G, (f64, usize)> = HashMap::new();
    for (g, v) in observations {
        let entry = by_group.entry(g.clone()).or_insert((0.0, 0));
        entry.0 += *v;
        entry.1 += 1;
    }
    by_group.retain(|_, (_, n)| *n > 0);
    let n_groups = by_group.len();
    let n_total: usize = by_group.values().map(|(_, n)| *n).sum();

    if n_total == 0 || n_groups == 0 {
        return HierarchicalVarianceRatio {
            between_ms: 0.0,
            within_ms: 0.0,
            within_over_between: 0.0,
            n_groups,
            n_total,
        };
    }

    let grand_mean: f64 = observations.iter().map(|(_, v)| *v).sum::<f64>() / n_total as f64;

    // Per-group means.
    let mut group_means: HashMap<G, f64> = HashMap::with_capacity(n_groups);
    for (g, (sum, n)) in &by_group {
        group_means.insert(g.clone(), sum / *n as f64);
    }

    // SS_between = Σ_g n_g · (mean_g − grand_mean)²
    let ss_between: f64 = by_group
        .iter()
        .map(|(g, (_, n))| {
            let mean_g = group_means[g];
            (mean_g - grand_mean).powi(2) * (*n as f64)
        })
        .sum();

    // SS_within = Σ_i (x_i − mean_g_i)²
    let ss_within: f64 = observations
        .iter()
        .map(|(g, v)| {
            let mean_g = group_means[g];
            (v - mean_g).powi(2)
        })
        .sum();

    let between_ms = if n_groups > 1 {
        ss_between / (n_groups - 1) as f64
    } else {
        0.0
    };
    let within_ms = if n_total > n_groups {
        ss_within / (n_total - n_groups) as f64
    } else {
        0.0
    };

    let within_over_between = if between_ms <= 0.0 {
        if within_ms == 0.0 {
            0.0
        } else {
            f64::INFINITY
        }
    } else {
        within_ms / between_ms
    };

    HierarchicalVarianceRatio {
        between_ms,
        within_ms,
        within_over_between,
        n_groups,
        n_total,
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn obs(pairs: &[(&str, f64)]) -> Vec<(String, f64)> {
        pairs.iter().map(|(g, v)| (g.to_string(), *v)).collect()
    }

    #[test]
    fn equal_groups_zero_variance_zero_between() {
        // All groups have identical values → between_ms = 0, within_ms = 0.
        let v = obs(&[
            ("a", 5.0), ("a", 5.0),
            ("b", 5.0), ("b", 5.0),
            ("c", 5.0), ("c", 5.0),
        ]);
        let r = compute_hierarchical_variance_ratio(&v);
        assert_eq!(r.n_groups, 3);
        assert_eq!(r.n_total, 6);
        assert!(r.between_ms.abs() < 1e-12);
        assert!(r.within_ms.abs() < 1e-12);
        assert_eq!(r.within_over_between, 0.0);
    }

    #[test]
    fn pure_between_no_within_variance() {
        // Each group has a single value distinct from the others.
        let v = obs(&[("a", 1.0), ("b", 5.0), ("c", 9.0)]);
        let r = compute_hierarchical_variance_ratio(&v);
        assert_eq!(r.n_groups, 3);
        assert_eq!(r.n_total, 3);
        assert!(r.between_ms > 0.0);
        // All groups have n=1, so SS_within = 0 → within_ms = 0.
        assert!(r.within_ms.abs() < 1e-12);
        assert_eq!(r.within_over_between, 0.0);
    }

    #[test]
    fn pure_within_no_between_variance() {
        // Two groups with same mean but different spread.
        let v = obs(&[
            ("a", -1.0), ("a", 1.0),  // mean 0, var 2 / 1 = 2
            ("b", -1.0), ("b", 1.0),  // same
        ]);
        let r = compute_hierarchical_variance_ratio(&v);
        assert_eq!(r.n_groups, 2);
        assert_eq!(r.n_total, 4);
        assert!(r.within_ms > 0.0);
        // Means equal → SS_between = 0.
        assert!(r.between_ms.abs() < 1e-12);
        // within_ms > 0 with between_ms = 0 → +∞.
        assert!(r.within_over_between.is_infinite());
    }

    #[test]
    fn known_one_way_anova_matches_textbook() {
        // Three groups of 3. Standard textbook example.
        // Group A: 1, 2, 3 (mean=2)
        // Group B: 4, 5, 6 (mean=5)
        // Group C: 7, 8, 9 (mean=8)
        // Grand mean = 5.
        // SS_between = 3*(2-5)² + 3*(5-5)² + 3*(8-5)² = 27 + 0 + 27 = 54
        // SS_within  = (1-2)² + (2-2)² + (3-2)² + (4-5)² + ... + (9-8)² = 6
        // df_between = 2, df_within = 6
        // MS_between = 54 / 2 = 27, MS_within = 6 / 6 = 1
        // ratio = 1/27
        let v = obs(&[
            ("A", 1.0), ("A", 2.0), ("A", 3.0),
            ("B", 4.0), ("B", 5.0), ("B", 6.0),
            ("C", 7.0), ("C", 8.0), ("C", 9.0),
        ]);
        let r = compute_hierarchical_variance_ratio(&v);
        assert!((r.between_ms - 27.0).abs() < 1e-9, "between_ms={}", r.between_ms);
        assert!((r.within_ms - 1.0).abs() < 1e-9, "within_ms={}", r.within_ms);
        assert!((r.within_over_between - 1.0 / 27.0).abs() < 1e-9);
        assert_eq!(r.n_groups, 3);
        assert_eq!(r.n_total, 9);
    }

    #[test]
    fn empty_input_returns_zeros() {
        let v: Vec<(String, f64)> = Vec::new();
        let r = compute_hierarchical_variance_ratio(&v);
        assert_eq!(r.n_groups, 0);
        assert_eq!(r.n_total, 0);
        assert_eq!(r.within_over_between, 0.0);
    }

    #[test]
    fn single_group_makes_between_undefined() {
        // Only one group → between_ms = 0 (df = 0). With non-zero within
        // variance, ratio should be +∞.
        let v = obs(&[("solo", 1.0), ("solo", 2.0), ("solo", 3.0)]);
        let r = compute_hierarchical_variance_ratio(&v);
        assert_eq!(r.n_groups, 1);
        assert!(r.within_ms > 0.0);
        assert!(r.within_over_between.is_infinite());
    }
}
