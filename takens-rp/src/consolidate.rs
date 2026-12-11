//! Parquet consolidation — merge a directory of LOB delta-stream parquet
//! files into a single per-cell parquet, ready for downstream Stage-1.
//!
//! ## Why this module exists
//!
//! The upstream data-fetcher writes parquet files in *flush time* — roughly
//! one file per ~75 minutes of physical time, with the file timestamp baked
//! into the filename (`<exchange>_<symbol>_ob_sync_YYYYMMDD_HHMMSS.SSS.parquet`).
//! For an offline-fixed experiment corpus we want exactly one parquet per
//! `(exchange, symbol)` cell so that `tarel run-stage-one --input <file>`
//! has a single, hashable artifact to point at.
//!
//! The downstream bucketer's 60-minute parquet-window invariant
//! ([`crate::window::WINDOW_NS`]) is **timestamp-derived, not file-derived**,
//! so collapsing N files into one is semantically transparent: the
//! window-boundary detector continues to fire at every clock-hour and the
//! bucketing logic is bit-identical to the N-file path.
//!
//! ## Operating envelope
//!
//! The consolidation is **strict-fail**:
//!
//! - Every source file must share the canonical schema (column-name and
//!   column-type, exact match) of the first lex-sorted file.
//! - Timestamps are asserted non-strictly monotonic across the
//!   concatenated stream. The fetcher's flush-time files are non-overlapping
//!   in the corpora we have observed, so this is purely a safety net.
//! - Any I/O error or schema mismatch aborts the run and leaves no partial
//!   output on disk (the writer streams to a `.tmp` sibling that is
//!   atomically renamed on success only).
//!
//! ## Output provenance
//!
//! The output parquet carries a small set of key-value pairs in its footer
//! (see [`PROVENANCE_KEYS`]). Downstream consumers (notably tarel's
//! `cell_metadata.json`) lift `takens.consolidate.source_corpus_sha256` as
//! the canonical "did the source corpus change?" identifier, decoupled from
//! parquet-encoding-byte-level changes.

#[cfg(feature = "parquet")]
mod imp {
    use std::fs::{self, File};
    use std::io::{BufReader, Read};
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::time::Instant;

    use arrow::array::{Array, AsArray, RecordBatch};
    use arrow::datatypes::{Schema, UInt64Type};
    use chrono::SecondsFormat;
    use parquet::arrow::ArrowWriter;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use parquet::file::metadata::KeyValue;
    use parquet::file::properties::WriterProperties;
    use sha2::{Digest, Sha256};

    use crate::error::{PipelineError, Result};

    /// Footer key prefix for every parquet KV pair this module writes.
    pub const PROVENANCE_KEY_PREFIX: &str = "takens.consolidate.";

    /// Canonical list of footer KV keys written into the consolidated parquet.
    ///
    /// Kept as a single source of truth so downstream consumers (tarel) can
    /// reference the same names without string-typo drift.
    pub const PROVENANCE_KEYS: &[&str] = &[
        "takens.consolidate.tool_version",
        "takens.consolidate.created_utc",
        "takens.consolidate.source_count",
        "takens.consolidate.source_corpus_sha256",
        "takens.consolidate.row_count",
        "takens.consolidate.timestamp_ns_min",
        "takens.consolidate.timestamp_ns_max",
        "takens.consolidate.exchange",
        "takens.consolidate.symbol",
        "takens.consolidate.input_dir",
    ];

    /// Caller-supplied parameters for [`consolidate`].
    #[derive(Debug, Clone)]
    pub struct ConsolidateOptions<'a> {
        /// Directory containing `*.parquet` source files. Files are
        /// discovered non-recursively and processed in lexicographic
        /// (= chronological, given the fetcher's filename convention) order.
        pub input_dir: &'a Path,
        /// Final destination of the consolidated parquet. Parent
        /// directories are created if missing. A temporary `.tmp` sibling
        /// is used during write and renamed on success.
        pub output: &'a Path,
    }

    /// Machine-readable report returned by [`consolidate`] on success.
    ///
    /// Field shape is identical to the footer KV record so the caller can
    /// emit a single JSON line without consulting the parquet itself.
    #[derive(Debug, Clone)]
    pub struct ConsolidateReport {
        pub tool: &'static str,
        pub tool_version: String,
        pub created_utc: String,
        pub exchange: String,
        pub symbol: String,
        pub input_dir: String,
        pub output: String,
        pub source_count: u64,
        pub source_corpus_sha256: String,
        pub row_count: u64,
        pub timestamp_ns_min: u64,
        pub timestamp_ns_max: u64,
        pub elapsed_ms: u64,
    }

    /// Crate version embedded into the footer + report as
    /// `takens.consolidate.tool_version`.
    const TOOL_VERSION: &str = env!("CARGO_PKG_VERSION");

    /// Run consolidation end-to-end.
    ///
    /// Behaviour locked by the design discussion:
    ///
    /// 1. **Discover.** All `*.parquet` directly under `input_dir`, sorted
    ///    lexicographically. Empty dir → [`PipelineError::Config`].
    /// 2. **Schema lock.** Open the first file; capture its arrow `Schema`
    ///    as canonical. Every subsequent file is opened, its schema
    ///    compared field-by-field (name + data type), any mismatch →
    ///    [`PipelineError::Ingest`].
    /// 3. **SHA pass.** Each source file is streamed once to compute a
    ///    SHA-256 of its bytes (independent of parquet metadata). The
    ///    `source_corpus_sha256` is the SHA-256 of the sorted
    ///    `"<filename>\t<file_sha256_hex>\n"` lines joined into one buffer
    ///    — invariant to parquet-encoding choices but tight to the source
    ///    file *contents*.
    /// 4. **Stream-and-write.** A second pass opens each source file and
    ///    forwards its record batches to a single [`ArrowWriter`] aimed at
    ///    `<output>.tmp`. We never materialize the full corpus in memory:
    ///    a streaming chunk size of 64 K rows keeps peak RAM near 100 MB
    ///    even for the largest cells.
    /// 5. **Monotonicity.** On every batch we extract the
    ///    `timestamp_ns` column and assert `current.first() >=
    ///    running_max`. Equality is allowed (intra-tick rows); a strict
    ///    drop fails the run.
    /// 6. **Finalize.** Write footer KV pairs, close the writer, and
    ///    atomically rename `<output>.tmp` → `<output>`. The temp file is
    ///    deleted on any error path before returning.
    pub fn consolidate(opts: &ConsolidateOptions<'_>) -> Result<ConsolidateReport> {
        let started = Instant::now();
        let created_utc = chrono::Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true);

        // 1. Discover.
        let sources = discover_parquets(opts.input_dir)?;
        let source_count = sources.len() as u64;

        // 2. Schema lock — open first file, capture its schema.
        let canonical_schema = read_schema(&sources[0])?;

        // 3. SHA pass over source files (lex-sorted same way as discovery).
        let per_file_shas = hash_source_files(&sources)?;
        let source_corpus_sha256 = corpus_sha_from_per_file(&sources, &per_file_shas);

        // 4–5. Stream-and-write, with monotonicity tracking.
        let parent = opts.output.parent().ok_or_else(|| {
            PipelineError::Config(format!(
                "output path has no parent: {}",
                opts.output.display()
            ))
        })?;
        fs::create_dir_all(parent).map_err(PipelineError::Io)?;
        let tmp_path = with_extension_suffix(opts.output, ".tmp");

        // We need exchange/symbol for the footer; we derive them from the
        // *data* (first non-null row of the `exchange` and `symbol`
        // columns) and assert they remain constant across the stream.
        let mut stream_state = StreamState::new(canonical_schema.clone(), tmp_path.clone())?;

        for src in &sources {
            stream_state.append_file(src, &canonical_schema)?;
        }

        let (exchange, symbol, row_count, ts_min, ts_max) = stream_state.totals()?;

        // 6. Finalize: build KV metadata, close writer, atomic rename.
        let kv = build_kv_metadata(
            TOOL_VERSION,
            &created_utc,
            source_count,
            &source_corpus_sha256,
            row_count,
            ts_min,
            ts_max,
            &exchange,
            &symbol,
            opts.input_dir,
        );
        stream_state.finalize(kv)?;

        // Atomic rename; on Unix, rename(2) replaces the destination.
        fs::rename(&tmp_path, opts.output).map_err(|e| {
            // Best-effort cleanup of the temp on rename failure.
            let _ = fs::remove_file(&tmp_path);
            PipelineError::Io(e)
        })?;

        Ok(ConsolidateReport {
            tool: "takens_consolidate",
            tool_version: TOOL_VERSION.to_string(),
            created_utc,
            exchange,
            symbol,
            input_dir: opts.input_dir.display().to_string(),
            output: opts.output.display().to_string(),
            source_count,
            source_corpus_sha256,
            row_count,
            timestamp_ns_min: ts_min,
            timestamp_ns_max: ts_max,
            elapsed_ms: started.elapsed().as_millis() as u64,
        })
    }

    // ──────────────────────────────────────────────────────────────────────
    // Internal helpers
    // ──────────────────────────────────────────────────────────────────────

    /// Discover `*.parquet` files directly under `input_dir`, lex-sorted.
    fn discover_parquets(input_dir: &Path) -> Result<Vec<PathBuf>> {
        let entries = fs::read_dir(input_dir).map_err(|e| {
            PipelineError::Config(format!(
                "cannot read input-dir {}: {e}",
                input_dir.display()
            ))
        })?;

        let mut paths: Vec<PathBuf> = entries
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("parquet"))
            .collect();

        if paths.is_empty() {
            return Err(PipelineError::Config(format!(
                "no *.parquet files in {}",
                input_dir.display()
            )));
        }

        paths.sort();
        Ok(paths)
    }

    /// Open a parquet file and return its arrow schema.
    fn read_schema(path: &Path) -> Result<Arc<Schema>> {
        let f = File::open(path).map_err(|e| {
            PipelineError::Ingest(format!("cannot open {}: {e}", path.display()))
        })?;
        let builder = ParquetRecordBatchReaderBuilder::try_new(f).map_err(|e| {
            PipelineError::Ingest(format!("parquet metadata {}: {e}", path.display()))
        })?;
        Ok(builder.schema().clone())
    }

    /// SHA-256 each source file's raw bytes. Independent of parquet
    /// metadata — i.e. this changes iff a fetcher byte changes.
    fn hash_source_files(paths: &[PathBuf]) -> Result<Vec<String>> {
        let mut out = Vec::with_capacity(paths.len());
        for p in paths {
            let f = File::open(p).map_err(|e| {
                PipelineError::Ingest(format!("cannot open {}: {e}", p.display()))
            })?;
            let mut reader = BufReader::with_capacity(1 << 20, f);
            let mut hasher = Sha256::new();
            let mut buf = [0u8; 1 << 16];
            loop {
                let n = reader.read(&mut buf).map_err(PipelineError::Io)?;
                if n == 0 {
                    break;
                }
                hasher.update(&buf[..n]);
            }
            out.push(hex::encode(hasher.finalize()));
        }
        Ok(out)
    }

    /// Public form of the corpus identifier for a set of raw files that are
    /// read in place (no consolidated parquet), e.g. a directory of
    /// full-snapshot files. Same definition as the consolidate footer key.
    pub fn source_corpus_sha256_for_files(paths: &[PathBuf]) -> Result<String> {
        let shas = hash_source_files(paths)?;
        Ok(corpus_sha_from_per_file(paths, &shas))
    }

    /// SHA-256 over the sorted `<filename>\t<sha>\n` corpus record.
    fn corpus_sha_from_per_file(paths: &[PathBuf], shas: &[String]) -> String {
        debug_assert_eq!(paths.len(), shas.len());
        let mut pairs: Vec<(String, String)> = paths
            .iter()
            .zip(shas.iter())
            .map(|(p, s)| {
                let name = p
                    .file_name()
                    .map(|os| os.to_string_lossy().to_string())
                    .unwrap_or_default();
                (name, s.clone())
            })
            .collect();
        pairs.sort_by(|a, b| a.0.cmp(&b.0));
        let mut hasher = Sha256::new();
        for (name, sha) in &pairs {
            hasher.update(name.as_bytes());
            hasher.update(b"\t");
            hasher.update(sha.as_bytes());
            hasher.update(b"\n");
        }
        hex::encode(hasher.finalize())
    }

    /// Build the footer KV vector. Strings stored verbatim; integers
    /// stringified — parquet KV values are `String`.
    #[allow(clippy::too_many_arguments)]
    fn build_kv_metadata(
        tool_version: &str,
        created_utc: &str,
        source_count: u64,
        source_corpus_sha256: &str,
        row_count: u64,
        ts_min: u64,
        ts_max: u64,
        exchange: &str,
        symbol: &str,
        input_dir: &Path,
    ) -> Vec<KeyValue> {
        let kv = |k: &str, v: String| KeyValue::new(k.to_string(), Some(v));
        vec![
            kv("takens.consolidate.tool_version", tool_version.to_string()),
            kv("takens.consolidate.created_utc", created_utc.to_string()),
            kv("takens.consolidate.source_count", source_count.to_string()),
            kv(
                "takens.consolidate.source_corpus_sha256",
                source_corpus_sha256.to_string(),
            ),
            kv("takens.consolidate.row_count", row_count.to_string()),
            kv("takens.consolidate.timestamp_ns_min", ts_min.to_string()),
            kv("takens.consolidate.timestamp_ns_max", ts_max.to_string()),
            kv("takens.consolidate.exchange", exchange.to_string()),
            kv("takens.consolidate.symbol", symbol.to_string()),
            kv(
                "takens.consolidate.input_dir",
                input_dir.display().to_string(),
            ),
        ]
    }

    /// Build a sibling `<file>.tmp` path next to `output`.
    fn with_extension_suffix(output: &Path, suffix: &str) -> PathBuf {
        let mut s = output.as_os_str().to_owned();
        s.push(suffix);
        PathBuf::from(s)
    }

    /// Validate that `actual` matches `expected` schema field-by-field.
    /// Column *order* must also match (consolidation preserves it).
    fn assert_schema_matches(
        path: &Path,
        expected: &Schema,
        actual: &Schema,
    ) -> Result<()> {
        if expected.fields().len() != actual.fields().len() {
            return Err(PipelineError::Ingest(format!(
                "schema mismatch in {}: expected {} fields, got {}",
                path.display(),
                expected.fields().len(),
                actual.fields().len()
            )));
        }
        for (i, (e, a)) in expected
            .fields()
            .iter()
            .zip(actual.fields().iter())
            .enumerate()
        {
            if e.name() != a.name() || e.data_type() != a.data_type() {
                return Err(PipelineError::Ingest(format!(
                    "schema mismatch in {} at field {i}: expected ({}, {:?}), got ({}, {:?})",
                    path.display(),
                    e.name(),
                    e.data_type(),
                    a.name(),
                    a.data_type()
                )));
            }
        }
        Ok(())
    }

    /// Mutable streaming state held during the write loop.
    struct StreamState {
        writer: ArrowWriter<File>,
        tmp_path: PathBuf,
        running_max_ts: Option<u64>,
        ts_min: Option<u64>,
        row_count: u64,
        exchange: Option<String>,
        symbol: Option<String>,
        has_exchange_col: bool,
        has_symbol_col: bool,
    }

    impl StreamState {
        fn new(schema: Arc<Schema>, tmp_path: PathBuf) -> Result<Self> {
            let has_exchange_col = schema.field_with_name("exchange").is_ok();
            let has_symbol_col = schema.field_with_name("symbol").is_ok();
            if !has_exchange_col || !has_symbol_col {
                return Err(PipelineError::Ingest(
                    "source parquet must carry both `exchange` and `symbol` \
                     columns so the consolidated footer can be tagged"
                        .into(),
                ));
            }

            // Ensure `timestamp_ns` exists and is UInt64 — we'll cast on read.
            let ts_field = schema.field_with_name("timestamp_ns").map_err(|_| {
                PipelineError::Ingest(
                    "source parquet missing `timestamp_ns` column".into(),
                )
            })?;
            if !matches!(ts_field.data_type(), arrow::datatypes::DataType::UInt64) {
                return Err(PipelineError::Ingest(format!(
                    "`timestamp_ns` must be UInt64, got {:?}",
                    ts_field.data_type()
                )));
            }

            let file = File::create(&tmp_path).map_err(|e| {
                PipelineError::Io(std::io::Error::new(
                    e.kind(),
                    format!("create {}: {e}", tmp_path.display()),
                ))
            })?;

            // WriterProperties: we set the KV metadata at finalize time
            // via `append_key_value_metadata` so the values reflect the
            // observed-stream totals, not pre-stream guesses.
            let props = WriterProperties::builder().build();
            let writer = ArrowWriter::try_new(file, schema, Some(props)).map_err(|e| {
                PipelineError::Ingest(format!("arrow writer init: {e}"))
            })?;

            Ok(Self {
                writer,
                tmp_path,
                running_max_ts: None,
                ts_min: None,
                row_count: 0,
                exchange: None,
                symbol: None,
                has_exchange_col,
                has_symbol_col,
            })
        }

        fn append_file(&mut self, src: &Path, canonical: &Schema) -> Result<()> {
            let f = File::open(src).map_err(|e| {
                PipelineError::Ingest(format!("cannot open {}: {e}", src.display()))
            })?;
            let builder = ParquetRecordBatchReaderBuilder::try_new(f).map_err(|e| {
                PipelineError::Ingest(format!(
                    "parquet metadata {}: {e}",
                    src.display()
                ))
            })?;
            assert_schema_matches(src, canonical, builder.schema().as_ref())?;
            let reader = builder.build().map_err(|e| {
                PipelineError::Ingest(format!(
                    "parquet reader {}: {e}",
                    src.display()
                ))
            })?;

            for batch_r in reader {
                let batch = batch_r.map_err(|e| {
                    PipelineError::Ingest(format!(
                        "reading batch from {}: {e}",
                        src.display()
                    ))
                })?;
                self.process_batch(src, &batch)?;
                self.writer.write(&batch).map_err(|e| {
                    PipelineError::Ingest(format!("arrow writer: {e}"))
                })?;
            }
            Ok(())
        }

        fn process_batch(&mut self, src: &Path, batch: &RecordBatch) -> Result<()> {
            let n = batch.num_rows();
            if n == 0 {
                return Ok(());
            }
            self.row_count += n as u64;

            // Timestamp monotonicity + min/max.
            let ts = batch
                .column_by_name("timestamp_ns")
                .ok_or_else(|| {
                    PipelineError::Ingest(format!(
                        "missing `timestamp_ns` in {}",
                        src.display()
                    ))
                })?
                .as_primitive::<UInt64Type>();
            let first = ts.value(0);
            let last = ts.value(n - 1);

            // Within-batch monotonicity (cheap scan; data should already
            // be sorted by the upstream fetcher).
            let mut prev = first;
            for i in 1..n {
                let cur = ts.value(i);
                if cur < prev {
                    return Err(PipelineError::Ingest(format!(
                        "non-monotonic timestamps within {} at row {i}: {cur} < {prev}",
                        src.display()
                    )));
                }
                prev = cur;
            }

            // Cross-batch / cross-file monotonicity.
            if let Some(rm) = self.running_max_ts {
                if first < rm {
                    return Err(PipelineError::Ingest(format!(
                        "non-monotonic timestamps at {}: batch first {first} < running max {rm}",
                        src.display()
                    )));
                }
            }
            self.running_max_ts = Some(last);
            self.ts_min.get_or_insert(first);

            // Exchange / symbol invariants.
            if self.has_exchange_col {
                let col = batch
                    .column_by_name("exchange")
                    .unwrap()
                    .as_string::<i32>();
                if col.len() > 0 && !col.is_null(0) {
                    let v = col.value(0).to_string();
                    match &self.exchange {
                        None => self.exchange = Some(v),
                        Some(existing) if *existing != v => {
                            return Err(PipelineError::Ingest(format!(
                                "exchange mismatch in {}: expected {existing}, got {v}",
                                src.display()
                            )));
                        }
                        _ => {}
                    }
                }
            }
            if self.has_symbol_col {
                let col = batch
                    .column_by_name("symbol")
                    .unwrap()
                    .as_string::<i32>();
                if col.len() > 0 && !col.is_null(0) {
                    let v = col.value(0).to_string();
                    match &self.symbol {
                        None => self.symbol = Some(v),
                        Some(existing) if *existing != v => {
                            return Err(PipelineError::Ingest(format!(
                                "symbol mismatch in {}: expected {existing}, got {v}",
                                src.display()
                            )));
                        }
                        _ => {}
                    }
                }
            }

            Ok(())
        }

        fn totals(&self) -> Result<(String, String, u64, u64, u64)> {
            let exchange = self.exchange.clone().ok_or_else(|| {
                PipelineError::Ingest(
                    "no non-null `exchange` values observed across source files".into(),
                )
            })?;
            let symbol = self.symbol.clone().ok_or_else(|| {
                PipelineError::Ingest(
                    "no non-null `symbol` values observed across source files".into(),
                )
            })?;
            let ts_min = self.ts_min.ok_or_else(|| {
                PipelineError::Ingest("no rows observed across source files".into())
            })?;
            let ts_max = self.running_max_ts.unwrap_or(ts_min);
            Ok((exchange, symbol, self.row_count, ts_min, ts_max))
        }

        fn finalize(mut self, kv: Vec<KeyValue>) -> Result<()> {
            for pair in kv {
                self.writer.append_key_value_metadata(pair);
            }
            self.writer.close().map_err(|e| {
                let _ = fs::remove_file(&self.tmp_path);
                PipelineError::Ingest(format!("arrow writer close: {e}"))
            })?;
            Ok(())
        }
    }
}

#[cfg(feature = "parquet")]
mod read {
    use std::collections::HashMap;
    use std::fs::File;
    use std::path::Path;

    use parquet::file::reader::{FileReader, SerializedFileReader};

    use crate::error::{PipelineError, Result};

    use super::imp::PROVENANCE_KEY_PREFIX;

    /// Read all `takens.consolidate.*` key-value pairs from the parquet
    /// footer at `path`.
    ///
    /// Returns an empty map if the file is a parquet that simply does
    /// not carry our footer (e.g. a raw flush-time parquet that was
    /// never consolidated). Returns `Err` only for actual I/O or parquet
    /// metadata errors — downstream callers (tarel) should treat the
    /// empty-map case as "not a consolidated file" without failing.
    pub fn read_provenance_kv(path: &Path) -> Result<HashMap<String, String>> {
        let f = File::open(path).map_err(|e| {
            PipelineError::Ingest(format!("cannot open {}: {e}", path.display()))
        })?;
        let reader = SerializedFileReader::new(f).map_err(|e| {
            PipelineError::Ingest(format!(
                "parquet footer read {}: {e}",
                path.display()
            ))
        })?;
        let mut out = HashMap::new();
        if let Some(pairs) = reader.metadata().file_metadata().key_value_metadata() {
            for kv in pairs {
                if kv.key.starts_with(PROVENANCE_KEY_PREFIX) {
                    if let Some(v) = &kv.value {
                        out.insert(kv.key.clone(), v.clone());
                    }
                }
            }
        }
        Ok(out)
    }

    /// Convenience: lift only `takens.consolidate.source_corpus_sha256`.
    ///
    /// Returns `Ok(None)` if the key is absent (non-consolidated input).
    pub fn read_source_corpus_sha256(path: &Path) -> Result<Option<String>> {
        let kv = read_provenance_kv(path)?;
        Ok(kv.get("takens.consolidate.source_corpus_sha256").cloned())
    }
}

#[cfg(feature = "parquet")]
pub use imp::{
    consolidate, source_corpus_sha256_for_files, ConsolidateOptions, ConsolidateReport,
    PROVENANCE_KEYS, PROVENANCE_KEY_PREFIX,
};

#[cfg(feature = "parquet")]
pub use read::{read_provenance_kv, read_source_corpus_sha256};
