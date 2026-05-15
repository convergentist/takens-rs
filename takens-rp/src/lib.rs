//! # takens-rp
//!
//! Recurrence plot generation from high-frequency limit order book data.
//!
//! ## Pipeline
//!
//! The crate implements a six-stage ETL pipeline that transforms a
//! parquet file of LOB delta updates into recurrence plots and
//! quantitative RQA metrics:
//!
//! 1. **Ingest** (`ingest`) — read parquet → grouped delta batches.
//! 2. **Reconstruct** (`book`) — accumulate deltas → full LOB snapshots.
//! 3. **Vectorize** (`represent`) — snapshot → dual-subspace relative vectors.
//! 4. **Distance** (`distance`) — pairwise L2 → α-weighted combination.
//! 5. **Threshold + RQA** (`rqa`) — ε-threshold → binary recurrence matrix → metrics.
//! 6. **Plot** (`plot`) — distance matrix → grayscale PNG, or binary RP → B/W PNG.

pub mod book;
pub mod bucketer;
#[cfg(feature = "parquet")]
pub mod consolidate;
pub mod distance;
pub mod error;
#[cfg(feature = "parquet")]
pub mod ingest;
pub mod plot;
pub mod recurrence;
pub mod represent;
pub mod rqa;
pub mod types;
pub mod window;

// Re-export the public API at crate root for ergonomic imports.
pub use error::{PipelineError, Result};
pub use rqa::{RqaConfig, RqaMetrics};
pub use types::{
    DeltaBatch, DeltaRow, DistanceMatrix, LobSnapshot, LobVector, RecurrenceMatrix, RpConfig,
    Side,
};
pub use window::{WINDOW_NS, WindowBaseline, WindowBoundaryDetector, WindowId, WindowMarker};
