//! # takens-rp
//!
//! Recurrence plot generation from high-frequency limit order book data.
//!
//! ## Pipeline
//!
//! The crate implements a five-stage ETL pipeline that transforms a
//! parquet file of LOB delta updates into a single-channel recurrence plot:
//!
//! 1. **Ingest** (`ingest`) — read parquet → grouped delta batches.
//! 2. **Reconstruct** (`book`) — accumulate deltas → full LOB snapshots.
//! 3. **Vectorize** (`represent`) — snapshot → dual-subspace relative vectors.
//! 4. **Distance** (`distance`) — pairwise L2 → α-weighted combination.
//! 5. **Plot** (`plot`) — distance matrix → grayscale PNG.

pub mod book;
pub mod distance;
pub mod error;
#[cfg(feature = "parquet")]
pub mod ingest;
pub mod plot;
pub mod represent;
pub mod types;

// Re-export the public API at crate root for ergonomic imports.
pub use error::{PipelineError, Result};
pub use types::{
    DeltaBatch, DeltaRow, DistanceMatrix, LobSnapshot, LobVector, RpConfig, Side,
};
