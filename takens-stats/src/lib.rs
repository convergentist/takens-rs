//! Stage-1 statistics for the HFT-RP-WGAN pipeline.
//!
//! This crate consolidates the three Stationarity-Score components from
//! `engineering_proposal.md` Part I (Stage 3):
//!
//! - [`ks`]: two-sample Kolmogorov-Smirnov distance over successive
//!   8-hour trading-session RQA distributions.
//! - [`hierarchical`]: closed-form within/between-instrument variance
//!   ratio per (clock, scalar).
//! - [`hill`]: Hill tail-index estimator with a `k = floor(0.1 · n)`
//!   rule, a 200-sample minimum, and a streaming-bootstrap path.
//!
//! The [`spec`] module defines the [`StationarityScoreSpec`] data
//! contract — the locked weights `[0.4 KS, 0.3 hierarchical,
//! 0.3 Hill]`, the rank-normalisation policy, and the JSON
//! serialisation used by the pre-registered
//! `stage_one/StationarityScoreSpec_v0_1_0.json` artifact.

pub mod hierarchical;
pub mod hill;
pub mod ks;
pub mod score;
pub mod spec;

pub use hierarchical::HierarchicalVarianceRatio;
pub use hill::{HillEstimate, HillError};
pub use ks::{KsResult, ks_two_sample, session_groups, sessions_8h_pairs};
pub use score::{RawScalar, StationarityScore, compute_stationarity_score};
pub use spec::{StationarityScoreSpec, ScoreComponentWeights};
