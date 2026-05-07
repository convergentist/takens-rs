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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_display_ingest() {
        let e = PipelineError::Ingest("missing column".into());
        assert_eq!(format!("{e}"), "ingest: missing column");
    }

    #[test]
    fn error_display_book() {
        let e = PipelineError::Book("crossed book".into());
        assert_eq!(format!("{e}"), "book reconstruction: crossed book");
    }

    #[test]
    fn error_display_represent() {
        let e = PipelineError::Represent("zero mid".into());
        assert_eq!(format!("{e}"), "vectorization: zero mid");
    }

    #[test]
    fn error_display_distance() {
        let e = PipelineError::Distance("size mismatch".into());
        assert_eq!(format!("{e}"), "distance: size mismatch");
    }

    #[test]
    fn error_display_plot() {
        let e = PipelineError::Plot("empty".into());
        assert_eq!(format!("{e}"), "plot: empty");
    }

    #[test]
    fn error_display_config() {
        let e = PipelineError::Config("bad alpha".into());
        assert_eq!(format!("{e}"), "config: bad alpha");
    }

    #[test]
    fn error_from_io() {
        let io_err = std::io::Error::new(std::io::ErrorKind::NotFound, "gone");
        let e: PipelineError = io_err.into();
        assert!(matches!(e, PipelineError::Io(_)));
        let msg = format!("{e}");
        assert!(msg.contains("gone"));
    }

    #[test]
    fn error_is_debug() {
        let e = PipelineError::Config("test".into());
        let debug = format!("{e:?}");
        assert!(debug.contains("Config"));
    }
}
