//! Composite Stationarity Score per cell.
//!
//! The proposal pins:
//!
//! - Components: KS, hierarchical, Hill (per
//!   [`crate::spec::StationarityScoreSpec`]).
//! - Weights `[0.4, 0.3, 0.3]` (rank-normalised within (clock, scalar)).
//! - The headline score is computed *across cells* — i.e. each
//!   (clock, scalar) component value is rank-normalised within the
//!   cell population, then the three weighted components are averaged
//!   per (clock, scalar) and (optionally) collapsed across the (clock,
//!   scalar) axes.

use serde::{Deserialize, Serialize};

use crate::spec::StationarityScoreSpec;

/// Raw per-cell value of one of the three components for a single
/// (clock, scalar). The orchestrator collects a [`RawScalar`] per
/// (cell, clock, scalar, component) and the score combiner consumes
/// the population to produce ranks.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RawScalar {
    pub cell_idx: usize,
    pub clock_idx: usize,
    pub scalar_idx: usize,
    pub component: ComponentKind,
    pub value: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ComponentKind {
    Ks,
    Hierarchical,
    Hill,
}

impl ComponentKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            ComponentKind::Ks => "ks",
            ComponentKind::Hierarchical => "hierarchical",
            ComponentKind::Hill => "hill",
        }
    }
}

/// Per-cell composite score plus a breakdown into per-component
/// rank-normalised contributions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StationarityScore {
    pub cell_idx: usize,
    /// Final scalar score = Σ_c weight_c · mean over (clock, scalar) of
    /// rank_normalised(value_c).
    pub score: f64,
    pub component_means: Vec<ComponentMean>,
    pub spec_version: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComponentMean {
    pub component: ComponentKind,
    pub mean_rank_norm: f64,
    pub n_observations: usize,
}

/// Rank-normalise within (clock, scalar) and collapse across components.
///
/// `raws` may include arbitrarily many `(cell, clock, scalar, component)`
/// observations. For each `(clock, scalar, component)` triple we
/// compute the rank of every cell's value (1..=N), divide by N to
/// land in (0, 1], and then average per cell within each component.
/// The final score is the weighted sum across components.
///
/// NaN/non-finite raw values are dropped from ranking; cells with no
/// surviving observations get `score = 0.0`.
pub fn compute_stationarity_score(
    raws: &[RawScalar],
    spec: &StationarityScoreSpec,
) -> Vec<StationarityScore> {
    use std::collections::{BTreeMap, HashMap};

    spec.validate().expect("spec must validate before scoring");

    // Group by (clock, scalar, component) so we can rank each subgroup.
    let mut by_subgroup: HashMap<(usize, usize, ComponentKind), Vec<(usize, f64)>> =
        HashMap::new();
    for r in raws {
        if !r.value.is_finite() {
            continue;
        }
        by_subgroup
            .entry((r.clock_idx, r.scalar_idx, r.component))
            .or_default()
            .push((r.cell_idx, r.value));
    }

    // For each subgroup, compute rank-normalised values per cell.
    // ranks are average-rank for ties.
    let mut per_cell_per_component: BTreeMap<(usize, ComponentKind), Vec<f64>> = BTreeMap::new();
    for ((_clock, _scalar, component), cells_vals) in &by_subgroup {
        let n = cells_vals.len();
        if n == 0 { continue; }
        // Sort by value, assign ranks (1..=n) with ties as the average.
        let mut indexed: Vec<(usize, f64)> = cells_vals.clone();
        indexed.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

        // Average-rank ties.
        let mut ranks: Vec<f64> = vec![0.0; n];
        let mut i = 0;
        while i < n {
            let mut j = i + 1;
            while j < n && indexed[j].1 == indexed[i].1 {
                j += 1;
            }
            let avg_rank = (i + 1 + j) as f64 / 2.0;
            for k in i..j {
                ranks[k] = avg_rank;
            }
            i = j;
        }

        for (idx, (cell_idx, _v)) in indexed.iter().enumerate() {
            let rn = ranks[idx] / n as f64; // ∈ (0, 1]
            per_cell_per_component
                .entry((*cell_idx, *component))
                .or_default()
                .push(rn);
        }
    }

    // Collapse: per-cell mean over (clock, scalar) for each component.
    // Then weighted sum.
    let mut by_cell: BTreeMap<usize, Vec<ComponentMean>> = BTreeMap::new();
    for ((cell_idx, component), values) in &per_cell_per_component {
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        by_cell.entry(*cell_idx).or_default().push(ComponentMean {
            component: *component,
            mean_rank_norm: mean,
            n_observations: values.len(),
        });
    }

    let mut out: Vec<StationarityScore> = Vec::with_capacity(by_cell.len());
    for (cell_idx, means) in by_cell {
        // Build a quick lookup component → mean.
        let lookup = |k: ComponentKind| -> Option<f64> {
            means
                .iter()
                .find(|m| m.component == k)
                .map(|m| m.mean_rank_norm)
        };
        let ks = lookup(ComponentKind::Ks).unwrap_or(0.0);
        let hi = lookup(ComponentKind::Hierarchical).unwrap_or(0.0);
        let hl = lookup(ComponentKind::Hill).unwrap_or(0.0);
        let score = spec.weights.ks * ks
            + spec.weights.hierarchical * hi
            + spec.weights.hill * hl;

        out.push(StationarityScore {
            cell_idx,
            score,
            component_means: means,
            spec_version: spec.version.clone(),
        });
    }

    out
}

// ── Tests ─────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn raw(cell: usize, clock: usize, scalar: usize, comp: ComponentKind, v: f64) -> RawScalar {
        RawScalar { cell_idx: cell, clock_idx: clock, scalar_idx: scalar, component: comp, value: v }
    }

    #[test]
    fn single_cell_single_component_rank_norm_is_one() {
        // Only one cell, only one observation → rank=1, n=1, rank_norm=1.
        let raws = vec![raw(0, 0, 0, ComponentKind::Ks, 5.0)];
        let spec = StationarityScoreSpec::v0_1_0();
        let scores = compute_stationarity_score(&raws, &spec);
        assert_eq!(scores.len(), 1);
        // KS weight 0.4, mean_rn 1.0 → 0.4. Other components missing → 0.
        assert!((scores[0].score - 0.4).abs() < 1e-12);
    }

    #[test]
    fn deterministic_3_cell_ranking() {
        // 3 cells × 1 (clock, scalar) × 3 components.
        // KS values: cell0=10, cell1=20, cell2=30 → ranks 1,2,3 → rn 1/3, 2/3, 1.
        // Hier. values: cell0=30, cell1=20, cell2=10 → ranks 3,2,1 → rn 1, 2/3, 1/3.
        // Hill values: cell0=20, cell1=20, cell2=20 → all tied → rn = 2/3 each.
        let mut raws = Vec::new();
        for (cell, ks_v, hi_v, hill_v) in [(0, 10.0, 30.0, 20.0), (1, 20.0, 20.0, 20.0), (2, 30.0, 10.0, 20.0)] {
            raws.push(raw(cell, 0, 0, ComponentKind::Ks, ks_v));
            raws.push(raw(cell, 0, 0, ComponentKind::Hierarchical, hi_v));
            raws.push(raw(cell, 0, 0, ComponentKind::Hill, hill_v));
        }
        let spec = StationarityScoreSpec::v0_1_0();
        let scores = compute_stationarity_score(&raws, &spec);
        assert_eq!(scores.len(), 3);
        // Score(cell0) = 0.4 * (1/3) + 0.3 * 1.0 + 0.3 * (2/3)
        //              = 0.1333 + 0.3 + 0.2 = 0.6333
        let expected_0 = 0.4 / 3.0 + 0.3 * 1.0 + 0.3 * 2.0 / 3.0;
        let expected_2 = 0.4 * 1.0 + 0.3 / 3.0 + 0.3 * 2.0 / 3.0;
        let cell0 = scores.iter().find(|s| s.cell_idx == 0).unwrap();
        let cell2 = scores.iter().find(|s| s.cell_idx == 2).unwrap();
        assert!((cell0.score - expected_0).abs() < 1e-12);
        assert!((cell2.score - expected_2).abs() < 1e-12);
    }

    #[test]
    fn nan_values_are_dropped() {
        let raws = vec![
            raw(0, 0, 0, ComponentKind::Ks, f64::NAN),
            raw(1, 0, 0, ComponentKind::Ks, 1.0),
        ];
        let spec = StationarityScoreSpec::v0_1_0();
        let scores = compute_stationarity_score(&raws, &spec);
        // Only cell 1 has a finite KS observation; cell 0 has nothing.
        assert_eq!(scores.len(), 1);
        assert_eq!(scores[0].cell_idx, 1);
        // Single observation in subgroup → rank 1/1 = 1.0; weight 0.4.
        assert!((scores[0].score - 0.4).abs() < 1e-12);
    }

    #[test]
    fn empty_input_returns_no_scores() {
        let spec = StationarityScoreSpec::v0_1_0();
        assert!(compute_stationarity_score(&[], &spec).is_empty());
    }

    #[test]
    fn spec_version_is_propagated() {
        let raws = vec![raw(0, 0, 0, ComponentKind::Ks, 1.0)];
        let spec = StationarityScoreSpec::v0_1_0();
        let scores = compute_stationarity_score(&raws, &spec);
        assert_eq!(scores[0].spec_version, "v0.1.0");
    }
}
