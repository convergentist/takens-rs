//! CLI binary for generating recurrence plots from LOB parquet data.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use clap::Parser;

use takens_rp::book;
use takens_rp::distance;
use takens_rp::ingest;
use takens_rp::plot;
use takens_rp::represent;
use takens_rp::{LobSnapshot, RpConfig};

/// Generate a recurrence plot from a limit order book parquet file.
#[derive(Parser, Debug)]
#[command(name = "takens_rs", version, about)]
struct Cli {
    /// Path to the input parquet file containing LOB delta snapshots.
    #[arg(short, long)]
    input: PathBuf,

    /// Path for the output PNG recurrence plot.
    ///
    /// In single-plot mode this is the full output path (defaults to
    /// `<input>.png`).
    ///
    /// In windowed mode (`--window-secs`) this is treated as a directory;
    /// each window produces `<dir>/window_<idx>.png`.
    #[arg(short, long)]
    output: Option<PathBuf>,

    /// Number of price levels per side (k). The vector dimension is 2k
    /// per subspace. Locked Stage-1 default is 25 (state vector ℝ^50)
    /// per `engineering_proposal.md` Part I.
    #[arg(short = 'k', long, default_value_t = takens_rp::represent::K_BINS_PER_SIDE)]
    depth: usize,

    /// Subspace weighting α ∈ [0, 1].
    ///   α = 1.0  → pure price-grid recurrence
    ///   α = 0.0  → pure volume-profile recurrence
    ///   α = 0.5  → equal weighting
    #[arg(short, long, default_value_t = 0.5)]
    alpha: f64,

    /// Maximum number of snapshots per plot. If the (windowed) sequence
    /// exceeds this, it is uniformly subsampled so every output image has
    /// identical pixel dimensions. Memory scales as O(N²):
    ///   N=4000  → ~122 MB
    ///   N=8000  → ~488 MB
    #[arg(short = 'n', long)]
    max_snapshots: Option<usize>,

    /// Window duration in seconds. When set, the snapshot stream is split
    /// into consecutive fixed-duration windows and one RP is emitted per
    /// window. Windows with fewer than `--min-window-snapshots` valid
    /// snapshots are skipped.
    #[arg(short, long)]
    window_secs: Option<f64>,

    /// Minimum number of valid snapshots required to emit a window.
    /// Only meaningful with `--window-secs`.
    #[arg(long, default_value_t = 50)]
    min_window_snapshots: usize,
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    // ── Validate ────────────────────────────────────────────────────
    anyhow::ensure!(cli.depth >= 1, "depth must be >= 1, got {}", cli.depth);
    anyhow::ensure!(
        (0.0..=1.0).contains(&cli.alpha),
        "alpha must be in [0, 1], got {}",
        cli.alpha,
    );
    if let Some(w) = cli.window_secs {
        anyhow::ensure!(w > 0.0, "window-secs must be > 0, got {w}");
    }

    let config = RpConfig {
        depth: cli.depth,
        alpha: cli.alpha,
    };

    let t0 = Instant::now();

    // ── Stage 1: Ingest ─────────────────────────────────────────────
    eprintln!("[1/5] Ingesting parquet: {}", cli.input.display());
    let batches =
        ingest::read_deltas(&cli.input).context("stage 1: parquet ingest")?;
    eprintln!("      {} delta batches", batches.len());

    // ── Stage 2: Reconstruct ────────────────────────────────────────
    eprintln!("[2/5] Reconstructing book (depth={})", config.depth);
    let all_snapshots =
        book::reconstruct(&batches, config.depth).context("stage 2: book reconstruction")?;
    eprintln!("      {} valid snapshots", all_snapshots.len());

    if all_snapshots.len() < 2 {
        anyhow::bail!(
            "only {} snapshots survived reconstruction — need >= 2. \
             Try reducing --depth below {}.",
            all_snapshots.len(),
            config.depth,
        );
    }

    // ── Dispatch: single plot vs. windowed ──────────────────────────
    if let Some(window_secs) = cli.window_secs {
        let output_dir = cli
            .output
            .unwrap_or_else(|| cli.input.with_extension("windows"));

        std::fs::create_dir_all(&output_dir).with_context(|| {
            format!("creating output directory: {}", output_dir.display())
        })?;

        let windows = split_into_windows(&all_snapshots, window_secs);
        eprintln!(
            "      {} windows of {:.0}s ({} skipped below min={})",
            windows.iter().filter(|w| w.len() >= cli.min_window_snapshots).count(),
            window_secs,
            windows.iter().filter(|w| w.len() < cli.min_window_snapshots).count(),
            cli.min_window_snapshots,
        );

        for (idx, window) in windows.iter().enumerate() {
            if window.len() < cli.min_window_snapshots {
                continue;
            }

            let snaps = subsample(window, cli.max_snapshots);
            let out_path = output_dir.join(format!("window_{:04}.png", idx));

            eprintln!(
                "  [{:>3}] N={:<5} ts=[{}..{}] → {}",
                idx,
                snaps.len(),
                snaps.first().map_or(0, |s| s.timestamp_ns),
                snaps.last().map_or(0, |s| s.timestamp_ns),
                out_path.display(),
            );

            generate_rp(&snaps, &config, &out_path)
                .with_context(|| format!("window {idx}"))?;
        }

        let elapsed = t0.elapsed();
        eprintln!(
            "\nDone in {:.2}s — {} window RPs saved to {}",
            elapsed.as_secs_f64(),
            windows
                .iter()
                .filter(|w| w.len() >= cli.min_window_snapshots)
                .count(),
            output_dir.display(),
        );
    } else {
        // Single-plot mode.
        let output = cli
            .output
            .unwrap_or_else(|| cli.input.with_extension("png"));

        let snaps = subsample(&all_snapshots, cli.max_snapshots);

        generate_rp(&snaps, &config, &output).context("single-plot generation")?;

        let elapsed = t0.elapsed();
        eprintln!(
            "\nDone in {:.2}s — {}×{} recurrence plot saved to {}",
            elapsed.as_secs_f64(),
            snaps.len(),
            snaps.len(),
            output.display(),
        );
    }

    Ok(())
}

// ── Helpers ─────────────────────────────────────────────────────────────────

/// Split a time-sorted snapshot sequence into consecutive windows of
/// `window_secs` seconds in physical time.
fn split_into_windows(
    snapshots: &[LobSnapshot],
    window_secs: f64,
) -> Vec<Vec<LobSnapshot>> {
    if snapshots.is_empty() {
        return Vec::new();
    }

    let window_ns = (window_secs * 1_000_000_000.0) as u64;
    let first_ts = snapshots[0].timestamp_ns;

    let mut windows: Vec<Vec<LobSnapshot>> = Vec::new();
    let mut current_start = first_ts;
    let mut current_window: Vec<LobSnapshot> = Vec::new();

    for snap in snapshots {
        // Advance window boundary until it covers this snapshot.
        while snap.timestamp_ns >= current_start + window_ns {
            windows.push(std::mem::take(&mut current_window));
            current_start += window_ns;
        }
        current_window.push(snap.clone());
    }

    // Push the final (possibly partial) window.
    if !current_window.is_empty() {
        windows.push(current_window);
    }

    windows
}

/// Uniformly subsample a snapshot slice to at most `max_n` elements.
/// Returns a `Vec` that borrows from `snapshots` via cloning.
fn subsample(snapshots: &[LobSnapshot], max_n: Option<usize>) -> Vec<LobSnapshot> {
    match max_n {
        Some(max) if snapshots.len() > max && max >= 2 => {
            let step = snapshots.len() as f64 / max as f64;
            (0..max)
                .map(|i| snapshots[(i as f64 * step) as usize].clone())
                .collect()
        }
        _ => snapshots.to_vec(),
    }
}

/// Run stages 3–5 on a prepared snapshot slice.
fn generate_rp(
    snapshots: &[LobSnapshot],
    config: &RpConfig,
    output: &Path,
) -> Result<()> {
    // Stage 3: Vectorize.
    let vectors =
        represent::vectorize(snapshots).context("stage 3: vectorization")?;

    // Stage 4: Distance matrices.
    let (d_price, d_volume) =
        distance::compute_subspace_distances(&vectors).context("stage 4: distance")?;
    let d_combined =
        distance::combine(&d_price, &d_volume, config.alpha).context("stage 4: combine")?;

    // Stage 5: Render.
    plot::render(&d_combined, output).context("stage 5: render")?;

    Ok(())
}
