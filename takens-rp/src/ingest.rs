//! Stage 1 — Parquet ingestion.
//!
//! Reads a long-format parquet file of LOB delta updates and groups rows
//! into [`DeltaBatch`]es keyed by `timestamp_ns`.
//!
//! ## Locked Stage-1 design (`engineering_proposal.md` Part I)
//!
//! - **60-minute parquet windows** (R4.1). The constant
//!   [`crate::window::WINDOW_NS`] is the canonical width; bucketers
//!   must close early at every multiple of `WINDOW_NS` from epoch and
//!   set `truncated_at_window_boundary: true`.
//! - The high-level entry point is [`read_deltas_with_windows`], which
//!   returns `(DeltaBatch, WindowMarker)` pairs so downstream code can
//!   detect 60-minute boundaries without re-implementing the math.
//! - Per-window baselines `(total_bid_vol_first, total_ask_vol_first)`
//!   are persisted by the bucketer/window machinery (see
//!   [`crate::window::WindowBaseline`]); they are *not* persisted by
//!   [`read_deltas`] itself because at parquet-read time we don't yet
//!   have reconstructed snapshots.

#[cfg(feature = "parquet")]
mod imp {
    use std::path::Path;

    use arrow::array::{AsArray, RecordBatch};
    use arrow::datatypes::UInt64Type;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    use crate::error::{PipelineError, Result};
    use crate::types::{DeltaBatch, DeltaRow, Side};
    use crate::window::{WindowBoundaryDetector, WindowMarker};

    /// Read the parquet file at `path` and return a time-sorted sequence of
    /// [`DeltaBatch`]es.
    ///
    /// Expected parquet schema (column order does not matter):
    ///
    /// | column         | arrow type |
    /// |----------------|------------|
    /// | `timestamp_ns` | `UInt64`   |
    /// | `side`         | `Utf8`     |
    /// | `level`        | `UInt64`   |
    /// | `price`        | `Float64`  |
    /// | `size`         | `Float64`  |
    ///
    /// Columns `symbol` and `exchange` are ignored if present.
    pub fn read_deltas(path: &Path) -> Result<Vec<DeltaBatch>> {
        let file = std::fs::File::open(path).map_err(|e| {
            PipelineError::Ingest(format!("cannot open {}: {e}", path.display()))
        })?;

        let reader = ParquetRecordBatchReaderBuilder::try_new(file)
            .map_err(|e| PipelineError::Ingest(format!("parquet metadata: {e}")))?
            .build()
            .map_err(|e| PipelineError::Ingest(format!("parquet reader: {e}")))?;

        let mut rows: Vec<DeltaRow> = Vec::new();

        for batch_result in reader {
            let batch: RecordBatch = batch_result
                .map_err(|e| PipelineError::Ingest(format!("reading batch: {e}")))?;
            append_rows_from_batch(&batch, &mut rows)?;
        }

        // Sort by timestamp (stable — preserves intra-tick row order).
        rows.sort_by_key(|r| r.timestamp_ns);

        // Group into batches.
        let batches = group_into_batches(rows);
        Ok(batches)
    }

    /// Read the parquet file and return the delta batches *paired with*
    /// their parquet-window markers (Stage-1 R4.1).
    ///
    /// The marker tells the downstream consumer (typically a bucketer)
    /// when a 60-minute window opens, stays the same, or rolls over.
    /// Bucketers should close any in-flight bucket whenever a
    /// [`WindowMarker::Boundary`] arrives and tag it
    /// `truncated_at_window_boundary: true`.
    pub fn read_deltas_with_windows(
        path: &Path,
    ) -> Result<Vec<(WindowMarker, DeltaBatch)>> {
        let batches = read_deltas(path)?;
        let mut det = WindowBoundaryDetector::new();
        let annotated = batches
            .into_iter()
            .map(|b| {
                let m = det.observe(b.timestamp_ns);
                (m, b)
            })
            .collect();
        Ok(annotated)
    }

    /// Extract [`DeltaRow`]s from a single Arrow [`RecordBatch`].
    fn append_rows_from_batch(
        batch: &RecordBatch,
        out: &mut Vec<DeltaRow>,
    ) -> Result<()> {
        let n = batch.num_rows();

        let ts_col = batch
            .column_by_name("timestamp_ns")
            .ok_or_else(|| PipelineError::Ingest("missing column: timestamp_ns".into()))?
            .as_primitive::<UInt64Type>();

        let side_col = batch
            .column_by_name("side")
            .ok_or_else(|| PipelineError::Ingest("missing column: side".into()))?
            .as_string::<i32>();

        let level_col = batch
            .column_by_name("level")
            .ok_or_else(|| PipelineError::Ingest("missing column: level".into()))?
            .as_primitive::<UInt64Type>();

        let price_col = batch
            .column_by_name("price")
            .ok_or_else(|| PipelineError::Ingest("missing column: price".into()))?
            .as_primitive::<arrow::datatypes::Float64Type>();

        let size_col = batch
            .column_by_name("size")
            .ok_or_else(|| PipelineError::Ingest("missing column: size".into()))?
            .as_primitive::<arrow::datatypes::Float64Type>();

        out.reserve(n);

        for i in 0..n {
            let side_str = side_col.value(i);
            let side = match side_str {
                "bid" => Side::Bid,
                "ask" => Side::Ask,
                other => {
                    return Err(PipelineError::Ingest(format!(
                        "unknown side '{other}' at row {i}"
                    )));
                }
            };

            out.push(DeltaRow {
                timestamp_ns: ts_col.value(i),
                side,
                level: level_col.value(i) as usize,
                price: price_col.value(i),
                size: size_col.value(i),
            });
        }

        Ok(())
    }

    /// Group a time-sorted `Vec<DeltaRow>` into consecutive [`DeltaBatch`]es.
    fn group_into_batches(rows: Vec<DeltaRow>) -> Vec<DeltaBatch> {
        if rows.is_empty() {
            return Vec::new();
        }

        let mut batches = Vec::new();
        let mut current_ts = rows[0].timestamp_ns;
        let mut current_rows = Vec::new();

        for row in rows {
            if row.timestamp_ns != current_ts {
                batches.push(DeltaBatch {
                    timestamp_ns: current_ts,
                    rows: std::mem::take(&mut current_rows),
                });
                current_ts = row.timestamp_ns;
            }
            current_rows.push(row);
        }

        // Final batch.
        if !current_rows.is_empty() {
            batches.push(DeltaBatch {
                timestamp_ns: current_ts,
                rows: current_rows,
            });
        }

        batches
    }
}

#[cfg(feature = "parquet")]
pub use imp::{read_deltas, read_deltas_with_windows};
