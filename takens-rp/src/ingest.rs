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

/// Which timestamp column of the full-snapshot schema drives the clocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SnapshotTs {
    /// `source_orderbook_ts_us` (exchange time). Falls back to
    /// `local_orderbook_ts_us` for rows where the source value is 0.
    Source,
    /// `local_orderbook_ts_us` (collector receive time).
    Local,
}

/// Counters from [`read_snapshots_dir`], persisted for provenance.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SnapshotIngestReport {
    pub files: usize,
    pub rows: u64,
    /// Timestamp groups read (one per book state before validation).
    pub batches: usize,
    /// Snapshots that passed validation (depth on both sides, uncrossed).
    pub snapshots: usize,
    /// Batches rejected (fewer than `depth` levels on a side, or crossed).
    pub rejected: usize,
    pub null_rows: usize,
    /// Rows whose source timestamp was 0 and used the local one.
    pub ts_fallback_local: u64,
    /// Snapshots whose timestamp is lower than the previous file-order
    /// snapshot (fixed by the final global sort).
    pub non_monotone: usize,
    /// Snapshots sharing a timestamp with the previous one after sorting.
    pub duplicate_ts: usize,
}

#[cfg(feature = "parquet")]
mod snap {
    use std::path::{Path, PathBuf};

    use arrow::array::{Array, ArrayRef, AsArray, RecordBatch};
    use arrow::compute::cast;
    use arrow::datatypes::{DataType, Float64Type, UInt64Type};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    use super::{SnapshotIngestReport, SnapshotTs};
    use crate::book::snapshot_from_full_batch;
    use crate::error::{PipelineError, Result};
    use crate::types::{DeltaBatch, DeltaRow, LobSnapshot, Side};

    fn ingest_err(msg: String) -> PipelineError {
        PipelineError::Ingest(msg)
    }

    /// Recursively list `*.parquet` files under `dir`, sorted by path.
    pub fn discover_parquet_files(dir: &Path) -> Result<Vec<PathBuf>> {
        let mut out = Vec::new();
        let mut stack = vec![dir.to_path_buf()];
        while let Some(d) = stack.pop() {
            let rd = std::fs::read_dir(&d)
                .map_err(|e| ingest_err(format!("cannot list {}: {e}", d.display())))?;
            for entry in rd {
                let entry = entry.map_err(|e| ingest_err(format!("dir entry: {e}")))?;
                let p = entry.path();
                if p.is_dir() {
                    stack.push(p);
                } else if p.extension().and_then(|e| e.to_str()) == Some("parquet") {
                    out.push(p);
                }
            }
        }
        out.sort();
        Ok(out)
    }

    fn parse_side(s: &str) -> Option<Side> {
        match s.to_ascii_lowercase().as_str() {
            "bid" | "bids" | "buy" | "b" => Some(Side::Bid),
            "ask" | "asks" | "sell" | "a" | "s" => Some(Side::Ask),
            _ => None,
        }
    }

    /// Read every parquet file under `dir` written in the
    /// full-snapshot schema (`orderbook_ts_us`, `side`, `level`, `price`,
    /// `size`, `source_orderbook_ts_us`, `local_orderbook_ts_us`, ...) and
    /// return validated, time-sorted [`LobSnapshot`]s truncated to `depth`
    /// levels per side. Each timestamp group is a full book: no state is
    /// carried between groups. Timestamps are converted from µs to ns.
    pub fn read_snapshots_dir(
        dir: &Path,
        depth: usize,
        ts: SnapshotTs,
    ) -> Result<(Vec<LobSnapshot>, SnapshotIngestReport)> {
        let files = discover_parquet_files(dir)?;
        if files.is_empty() {
            return Err(ingest_err(format!(
                "no parquet files under {}",
                dir.display()
            )));
        }
        let mut rep = SnapshotIngestReport {
            files: files.len(),
            ..Default::default()
        };
        let mut snaps: Vec<LobSnapshot> = Vec::new();
        let mut last_ts: Option<u64> = None;

        for path in &files {
            let rows = read_snapshot_rows(path, depth, ts, &mut rep)?;
            for batch in group(rows) {
                rep.batches += 1;
                match snapshot_from_full_batch(&batch, depth) {
                    Some(s) => {
                        if let Some(prev) = last_ts {
                            if s.timestamp_ns < prev {
                                rep.non_monotone += 1;
                            }
                        }
                        last_ts = Some(s.timestamp_ns);
                        snaps.push(s);
                    }
                    None => rep.rejected += 1,
                }
            }
        }

        snaps.sort_by_key(|s| s.timestamp_ns);
        rep.duplicate_ts = snaps
            .windows(2)
            .filter(|w| w[0].timestamp_ns == w[1].timestamp_ns)
            .count();
        rep.snapshots = snaps.len();
        Ok((snaps, rep))
    }

    fn read_snapshot_rows(
        path: &Path,
        depth: usize,
        ts: SnapshotTs,
        rep: &mut SnapshotIngestReport,
    ) -> Result<Vec<DeltaRow>> {
        let file = std::fs::File::open(path)
            .map_err(|e| ingest_err(format!("cannot open {}: {e}", path.display())))?;
        let reader = ParquetRecordBatchReaderBuilder::try_new(file)
            .map_err(|e| ingest_err(format!("parquet metadata {}: {e}", path.display())))?
            .build()
            .map_err(|e| ingest_err(format!("parquet reader {}: {e}", path.display())))?;
        let mut out = Vec::new();
        for b in reader {
            let b: RecordBatch =
                b.map_err(|e| ingest_err(format!("reading {}: {e}", path.display())))?;
            append(&b, path, depth, ts, rep, &mut out)?;
        }
        out.sort_by_key(|r| r.timestamp_ns);
        Ok(out)
    }

    fn col(b: &RecordBatch, name: &str, path: &Path, to: &[DataType]) -> Result<ArrayRef> {
        let mut a = b
            .column_by_name(name)
            .ok_or_else(|| ingest_err(format!("missing column `{name}` in {}", path.display())))?
            .clone();
        for dt in to {
            if a.data_type() != dt {
                a = cast(&a, dt).map_err(|e| {
                    ingest_err(format!("column `{name}` in {} as {dt}: {e}", path.display()))
                })?;
            }
        }
        Ok(a)
    }

    fn append(
        b: &RecordBatch,
        path: &Path,
        depth: usize,
        ts: SnapshotTs,
        rep: &mut SnapshotIngestReport,
        out: &mut Vec<DeltaRow>,
    ) -> Result<()> {
        let int = [DataType::Int64, DataType::UInt64];
        let src_a = col(b, "source_orderbook_ts_us", path, &int)?;
        let loc_a = col(b, "local_orderbook_ts_us", path, &int)?;
        let side_a = col(b, "side", path, &[DataType::Utf8])?;
        let level_a = col(b, "level", path, &int)?;
        let price_a = col(b, "price", path, &[DataType::Float64])?;
        let size_a = col(b, "size", path, &[DataType::Float64])?;
        let src = src_a.as_primitive::<UInt64Type>();
        let loc = loc_a.as_primitive::<UInt64Type>();
        let side = side_a.as_string::<i32>();
        let level = level_a.as_primitive::<UInt64Type>();
        let price = price_a.as_primitive::<Float64Type>();
        let size = size_a.as_primitive::<Float64Type>();
        for i in 0..b.num_rows() {
            rep.rows += 1;
            if level.is_null(i)
                || side.is_null(i)
                || price.is_null(i)
                || size.is_null(i)
                || (src.is_null(i) && loc.is_null(i))
            {
                rep.null_rows += 1;
                continue;
            }
            let lvl = level.value(i) as usize;
            if lvl >= depth {
                continue;
            }
            let us = match ts {
                SnapshotTs::Local if !loc.is_null(i) => loc.value(i),
                SnapshotTs::Local => src.value(i),
                SnapshotTs::Source => {
                    let v = if src.is_null(i) { 0 } else { src.value(i) };
                    if v == 0 {
                        rep.ts_fallback_local += 1;
                        loc.value(i)
                    } else {
                        v
                    }
                }
            };
            let sd = parse_side(side.value(i)).ok_or_else(|| {
                ingest_err(format!(
                    "unknown side '{}' in {}",
                    side.value(i),
                    path.display()
                ))
            })?;
            out.push(DeltaRow {
                timestamp_ns: us.saturating_mul(1_000),
                side: sd,
                level: lvl,
                price: price.value(i),
                size: size.value(i),
            });
        }
        Ok(())
    }

    fn group(rows: Vec<DeltaRow>) -> Vec<DeltaBatch> {
        let mut out: Vec<DeltaBatch> = Vec::new();
        for r in rows {
            match out.last_mut() {
                Some(b) if b.timestamp_ns == r.timestamp_ns => b.rows.push(r),
                _ => out.push(DeltaBatch {
                    timestamp_ns: r.timestamp_ns,
                    rows: vec![r],
                }),
            }
        }
        out
    }
}

#[cfg(feature = "parquet")]
pub use snap::{discover_parquet_files, read_snapshots_dir};

#[cfg(feature = "parquet")]
pub use imp::{read_deltas, read_deltas_with_windows};
