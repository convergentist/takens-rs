//! CLI binary that merges a directory of LOB delta-stream parquet files
//! into a single per-cell parquet, attaching a provenance record in the
//! parquet footer.
//!
//! ## Usage
//!
//! ```text
//! takens_consolidate \
//!     --input-dir datasets/raw/binance/orderbooks \
//!     --output    datasets/consolidated/binance/BTC-USDC.parquet
//! ```
//!
//! On success the binary writes one machine-readable JSON line to stdout
//! carrying the same fields as the parquet footer, and exits 0. On any
//! error it writes the reason to stderr and exits non-zero, leaving no
//! partial output on disk.
//!
//! See [`takens_rp::consolidate`] for the locked behaviour
//! (strict-fail schema validation, lex-sort discovery, timestamp
//! monotonicity, atomic rename, footer KV metadata).

use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;

use takens_rp::consolidate::{consolidate, ConsolidateOptions, ConsolidateReport};

/// Consolidate a directory of flush-time parquets into one cell parquet.
#[derive(Parser, Debug)]
#[command(name = "takens_consolidate", version, about)]
struct Cli {
    /// Directory containing the `*.parquet` source files
    /// (non-recursive). All files in this directory must share the
    /// canonical schema of the first lex-sorted file.
    #[arg(long)]
    input_dir: PathBuf,

    /// Destination parquet path. Parent directories are created if
    /// missing. A temporary `<output>.tmp` sibling is used during the
    /// write and atomically renamed to `<output>` on success.
    #[arg(long)]
    output: PathBuf,
}

fn main() -> ExitCode {
    let cli = Cli::parse();

    let opts = ConsolidateOptions {
        input_dir: &cli.input_dir,
        output: &cli.output,
    };

    match consolidate(&opts) {
        Ok(report) => {
            // One JSON line to stdout. Wrapper scripts pipe through `tee`
            // to build a per-exchange audit log.
            println!("{}", report_to_json(&report));
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("takens_consolidate: {e}");
            ExitCode::FAILURE
        }
    }
}

/// Render the `ConsolidateReport` as a single-line JSON object.
///
/// We hand-serialize rather than derive `Serialize` on the library type
/// to keep `takens_rp` free of an unconditional `serde_json` dependency:
/// the report's field order is small, fixed, and unlikely to drift.
fn report_to_json(r: &ConsolidateReport) -> String {
    let v = serde_json::json!({
        "tool":                 r.tool,
        "tool_version":         r.tool_version,
        "created_utc":          r.created_utc,
        "exchange":             r.exchange,
        "symbol":               r.symbol,
        "input_dir":            r.input_dir,
        "output":               r.output,
        "source_count":         r.source_count,
        "source_corpus_sha256": r.source_corpus_sha256,
        "row_count":            r.row_count,
        "timestamp_ns_min":     r.timestamp_ns_min,
        "timestamp_ns_max":     r.timestamp_ns_max,
        "elapsed_ms":           r.elapsed_ms,
    });
    serde_json::to_string(&v).unwrap_or_else(|_| "{}".to_string())
}
