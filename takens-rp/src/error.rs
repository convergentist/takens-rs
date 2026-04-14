//! Pipeline error types.

use thiserror::Error;

/// Errors that can occur during any stage of the LOB → RP pipeline.
#[derive(Debug, Error)]
pub enum PipelineError {
    /// Stage 1: failure reading or parsing the parquet file.
    #[error("ingest: {0}")]
    Ingest(String),

    /// Stage 2: book reconstruction invariant violation.
    #[error("book reconstruction: {0}")]
    Book(String),

    /// Stage 3: vectorization failure (e.g. empty snapshot).
    #[error("vectorization: {0}")]
    Represent(String),

    /// Stage 4: distance computation error.
    #[error("distance: {0}")]
    Distance(String),

    /// Stage 5: image encoding / IO error.
    #[error("plot: {0}")]
    Plot(String),

    /// Configuration validation failure.
    #[error("config: {0}")]
    Config(String),

    /// Passthrough for `std::io::Error`.
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, PipelineError>;
