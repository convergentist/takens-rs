//! Pre-registered Stationarity Score specification.
//!
//! Per `engineering_proposal.md` §III.2 (Pre-Registration), this
//! struct is committed to the repository as
//! `stage_one/StationarityScoreSpec_v0_1_0.json` *before* any inference
//! touches real data. The bridge stage hard-errors on spec-version
//! mismatch with the run manifest; any change to either weight or to
//! the rank-normalisation policy invalidates prior Stage-1 outputs and
//! requires a `v0.1.1`/`v0.2.0` bump plus a re-run.
//!
//! Locked Stage-1 weights (`engineering_proposal.md` Part I):
//!
//! | Component                   | Weight |
//! |-----------------------------|--------|
//! | KS distance                 | 0.40   |
//! | Hierarchical variance ratio | 0.30   |
//! | Hill tail-index distance    | 0.30   |
//!
//! Rank-normalisation is applied *within (clock, scalar)* — i.e. the
//! ranking is computed independently for each (clock, scalar) pair
//! across the cell population, then the rank-normalised values are
//! combined with the weights above.

use serde::{Deserialize, Serialize};

/// Locked Stage-1 spec version. Committed to the repo as
/// `stage_one/StationarityScoreSpec_v0_1_0.json`.
pub const STATIONARITY_SPEC_VERSION: &str = "v0.1.0";

/// Version of the 6-hour-session spec.
pub const STATIONARITY_SPEC_VERSION_V0_2_0: &str = "v0.2.0";

/// Session window of the v0.2.0 spec: 6 hours.
pub const SESSION_WINDOW_NS_V0_2_0: u64 = 6 * 60 * 60 * 1_000_000_000;

/// Identifier of the rank-normalisation policy in effect. Bumping this
/// invalidates prior Stage-1 scores and requires a spec-version bump.
pub const RANK_NORMALISATION_POLICY: &str = "within_clock_scalar_v1";

/// Per-component weights. The three weights must sum to 1.0 (validated
/// in [`StationarityScoreSpec::validate`]).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScoreComponentWeights {
    /// Weight for the Kolmogorov-Smirnov distance over successive
    /// 8-hour-session RQA distributions.
    pub ks: f64,
    /// Weight for the hierarchical (within/between-instrument)
    /// variance-ratio component.
    pub hierarchical: f64,
    /// Weight for the Hill tail-index distance.
    pub hill: f64,
}

impl Default for ScoreComponentWeights {
    fn default() -> Self {
        Self {
            ks: 0.4,
            hierarchical: 0.3,
            hill: 0.3,
        }
    }
}

/// Top-level pre-registered specification.
///
/// The JSON serialisation is the on-disk contract for
/// `stage_one/StationarityScoreSpec_v0_1_0.json`. Field renames or
/// additions require a version bump.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StationarityScoreSpec {
    /// Spec version (must equal [`STATIONARITY_SPEC_VERSION`] for the
    /// canonical v0.1.0 spec).
    pub version: String,
    /// Free-text description for human readers; not load-bearing.
    pub description: String,
    pub weights: ScoreComponentWeights,
    /// Rank-normalisation policy identifier (must equal
    /// [`RANK_NORMALISATION_POLICY`] for the v0.1.0 spec).
    pub rank_normalisation_policy: String,
    /// Hill estimator `k = floor(hill_k_fraction · n)`. Pinned at 0.1.
    pub hill_k_fraction: f64,
    /// Minimum sample size below which Hill returns `InsufficientData`.
    /// Pinned at 200.
    pub hill_min_n: usize,
    /// KS bootstrap repetition count. Pinned at 1000.
    pub ks_bootstrap_b: usize,
    /// Trading-session window in nanoseconds (pinned at 8 hours).
    pub session_window_ns: u64,
}

impl StationarityScoreSpec {
    /// Build the canonical v0.1.0 spec. This is the single source of
    /// truth — the on-disk JSON is written *from* this constructor and
    /// must round-trip exactly.
    pub fn v0_1_0() -> Self {
        Self {
            version: STATIONARITY_SPEC_VERSION.into(),
            description:
                "Stage-1 stationarity score per engineering_proposal.md Part I. \
                 Components: 0.4·KS + 0.3·hierarchical + 0.3·Hill, rank-normalised \
                 within (clock, scalar). Trading sessions are 8-hour fixed shifts \
                 (Asia/EU/US). Hill estimator k = floor(0.1·n), min N = 200."
                    .into(),
            weights: ScoreComponentWeights::default(),
            rank_normalisation_policy: RANK_NORMALISATION_POLICY.into(),
            hill_k_fraction: 0.1,
            hill_min_n: 200,
            ks_bootstrap_b: 1000,
            session_window_ns: 8 * 60 * 60 * 1_000_000_000,
        }
    }

    /// v0.2.0: identical to v0.1.0 except 6-hour sessions anchored to the
    /// UTC epoch (`t mod 6h == 0`).
    pub fn v0_2_0() -> Self {
        Self {
            version: STATIONARITY_SPEC_VERSION_V0_2_0.into(),
            description:
                "Stage-1 stationarity score. Components: 0.4·KS + 0.3·hierarchical + \
                 0.3·Hill, rank-normalised within (clock, scalar). Trading sessions are \
                 6-hour fixed windows anchored to the UTC epoch. Hill estimator \
                 k = floor(0.1·n), min N = 200."
                    .into(),
            session_window_ns: SESSION_WINDOW_NS_V0_2_0,
            ..Self::v0_1_0()
        }
    }

    /// Validate that the spec is internally consistent. Returns the
    /// first violated invariant as an `Err`.
    pub fn validate(&self) -> Result<(), String> {
        let s = self.weights.ks + self.weights.hierarchical + self.weights.hill;
        if (s - 1.0).abs() > 1e-9 {
            return Err(format!("weights must sum to 1.0, got {s}"));
        }
        if self.weights.ks < 0.0 || self.weights.hierarchical < 0.0 || self.weights.hill < 0.0 {
            return Err("weights must be non-negative".into());
        }
        if !(0.0 < self.hill_k_fraction && self.hill_k_fraction < 1.0) {
            return Err("hill_k_fraction must be in (0, 1)".into());
        }
        if self.hill_min_n < 2 {
            return Err("hill_min_n must be >= 2".into());
        }
        if self.ks_bootstrap_b == 0 {
            return Err("ks_bootstrap_b must be > 0".into());
        }
        if self.session_window_ns == 0 {
            return Err("session_window_ns must be > 0".into());
        }
        Ok(())
    }

    /// Pretty-print JSON for the on-disk artifact.
    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    /// Parse the on-disk JSON back into a spec.
    pub fn from_json(s: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v0_2_0_is_v0_1_0_with_6h_sessions() {
        let a = StationarityScoreSpec::v0_1_0();
        let b = StationarityScoreSpec::v0_2_0();
        b.validate().unwrap();
        assert_eq!(b.version, "v0.2.0");
        assert_eq!(b.session_window_ns, 21_600_000_000_000);
        assert_eq!(a.weights, b.weights);
        assert_eq!(a.ks_bootstrap_b, b.ks_bootstrap_b);
        assert_eq!(a.hill_min_n, b.hill_min_n);
    }

    #[test]
    fn v0_1_0_validates() {
        StationarityScoreSpec::v0_1_0().validate().unwrap();
    }

    #[test]
    fn v0_1_0_locked_constants() {
        let s = StationarityScoreSpec::v0_1_0();
        assert_eq!(s.version, "v0.1.0");
        assert_eq!(s.weights.ks, 0.4);
        assert_eq!(s.weights.hierarchical, 0.3);
        assert_eq!(s.weights.hill, 0.3);
        assert_eq!(s.hill_k_fraction, 0.1);
        assert_eq!(s.hill_min_n, 200);
        assert_eq!(s.ks_bootstrap_b, 1000);
        assert_eq!(s.session_window_ns, 8 * 60 * 60 * 1_000_000_000);
    }

    #[test]
    fn weights_must_sum_to_one() {
        let mut s = StationarityScoreSpec::v0_1_0();
        s.weights.hill = 0.5; // total > 1.0
        assert!(s.validate().is_err());
    }

    #[test]
    fn round_trip_through_json() {
        let s = StationarityScoreSpec::v0_1_0();
        let json = s.to_json_pretty().unwrap();
        let s2 = StationarityScoreSpec::from_json(&json).unwrap();
        assert_eq!(s.version, s2.version);
        assert_eq!(s.weights, s2.weights);
        assert_eq!(s.hill_k_fraction, s2.hill_k_fraction);
        assert_eq!(s.session_window_ns, s2.session_window_ns);
    }

    #[test]
    fn rejects_negative_weights() {
        let mut s = StationarityScoreSpec::v0_1_0();
        s.weights.ks = -0.1;
        s.weights.hierarchical = 0.5;
        s.weights.hill = 0.6; // sum to 1.0 but negative ks
        assert!(s.validate().is_err());
    }

    #[test]
    fn checked_in_json_matches_in_code_spec() {
        // The pre-registered specs/StationarityScoreSpec_v0_1_0.json
        // file is the on-disk pre-registration artifact. It MUST
        // round-trip exactly with `StationarityScoreSpec::v0_1_0()`.
        // If this test fails, either:
        //   - the in-code spec was changed without bumping the version
        //     (BAD: invalidates downstream Stage-1 outputs), or
        //   - the JSON was edited by hand (BAD: bypasses
        //     pre-registration).
        // Either way, fix the discrepancy before re-running anything.
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("specs")
            .join("StationarityScoreSpec_v0_1_0.json");
        let raw = std::fs::read_to_string(&path).unwrap_or_else(|e| {
            panic!("failed to read {}: {e}", path.display())
        });
        let from_file = StationarityScoreSpec::from_json(&raw).expect("parse spec JSON");
        let in_code = StationarityScoreSpec::v0_1_0();

        assert_eq!(from_file.version, in_code.version);
        assert_eq!(from_file.weights, in_code.weights);
        assert_eq!(from_file.rank_normalisation_policy, in_code.rank_normalisation_policy);
        assert_eq!(from_file.hill_k_fraction, in_code.hill_k_fraction);
        assert_eq!(from_file.hill_min_n, in_code.hill_min_n);
        assert_eq!(from_file.ks_bootstrap_b, in_code.ks_bootstrap_b);
        assert_eq!(from_file.session_window_ns, in_code.session_window_ns);
        from_file.validate().unwrap();
    }
}
