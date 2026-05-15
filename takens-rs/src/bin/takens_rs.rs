//! CLI binary for generating recurrence plots from LOB parquet data.
//!
//! Three bucketing clocks are exposed, each producing one RP per bucket:
//!
//! - `--clock physical` — strict wall-clock window of `--window-secs`
//!   seconds (default 60). Bucket duration is always *strictly less than*
//!   the requested width: the bucket closes the instant a snapshot lands
//!   ≥ `start + window_ns` from the bucket-open timestamp, so the last
//!   snapshot in any bucket satisfies `ts_last - ts_first < window_ns`.
//!   With `--window-secs 60` the bucket span is ≤ 60 s, never above.
//! - `--clock event` — fixed snapshot count of `--event-n` (default 64).
//! - `--clock info-time` — close a bucket when the cumulative
//!   posted-volume change `Σ|Δ(total_bid_vol + total_ask_vol)|` over the
//!   in-flight bucket reaches `--volume-threshold` (required).
//!
//! When no `--clock` is set, the entire stream becomes one plot. For
//! backward compatibility, supplying `--window-secs` *without* `--clock`
//! is interpreted as `--clock physical`.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use clap::{Parser, ValueEnum};

use takens_rp::book;
use takens_rp::bucketer::{
    self, Bucket, Bucketer, Clock, EventBucketer, InfoTimeBucketer, PhysicalBucketer,
    calibrate_info_time_threshold, DEFAULT_EVENT_N,
};
use takens_rp::distance;
use takens_rp::ingest;
use takens_rp::plot;
use takens_rp::represent;
use takens_rp::{LobSnapshot, RpConfig};

/// Generate recurrence plots from a limit order book parquet file.
#[derive(Parser, Debug)]
#[command(name = "takens_rs", version, about)]
struct Cli {
    /// Path to the input parquet file containing LOB delta snapshots.
    #[arg(short, long)]
    input: PathBuf,

    /// Output path.
    ///
    /// In single-plot mode this is the full output path (defaults to
    /// `<input>.png`). In any bucketed mode it is treated as a directory
    /// and each bucket produces `<dir>/<clock>_w<window>_b<idx>.png`.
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

    /// Maximum number of snapshots per plot. If a (bucketed) sequence
    /// exceeds this, it is uniformly subsampled so every output image has
    /// identical pixel dimensions. Memory scales as O(N²):
    ///   N=4000  → ~122 MB
    ///   N=8000  → ~488 MB
    #[arg(short = 'n', long)]
    max_snapshots: Option<usize>,

    /// Bucketing clock. Omit for single-plot mode.
    #[arg(long, value_enum)]
    clock: Option<ClockArg>,

    /// Physical-clock window width in seconds (used when
    /// `--clock physical`, default 60). The bucket span is strictly
    /// below this — a 60s window contains snapshots `[t0, t0 + 60s)`.
    #[arg(long)]
    window_secs: Option<f64>,

    /// Event-clock snapshot count N (used when `--clock event`,
    /// default 64). Configurable: any positive integer is accepted.
    #[arg(long, default_value_t = DEFAULT_EVENT_N)]
    event_n: usize,

    /// Info-time cumulative posted-volume threshold (used when
    /// `--clock info-time`, required unless `--calibrate-info-time`
    /// is set). Units match the parquet `size` column. A bucket
    /// closes once `Σ|Δ(total_bid_vol + total_ask_vol)|` across
    /// snapshots in the bucket reaches V.
    #[arg(long)]
    volume_threshold: Option<f64>,

    /// Calibrate `--volume-threshold` from the input parquet itself
    /// using `takens_rp::bucketer::calibrate_info_time_threshold`.
    /// Targets median bucket duration in `[30 s, 120 s]` with up to
    /// 32 bisection iterations (the locked Stage-1 calibration band).
    /// Mutex with `--volume-threshold`. Only valid when
    /// `--clock info-time`.
    #[arg(long, default_value_t = false)]
    calibrate_info_time: bool,

    /// Minimum number of valid snapshots required for a bucket to be
    /// rendered. Applied on top of the library's hard floor of 8
    /// (`MIN_SNAPSHOTS_PER_BUCKET`). Only meaningful in bucketed modes.
    #[arg(long, default_value_t = 50)]
    min_window_snapshots: usize,
}

/// Bucketing clock selector. Maps 1:1 to the three [`Bucketer`]
/// implementations in `takens_rp::bucketer`.
#[derive(Copy, Clone, Debug, ValueEnum)]
enum ClockArg {
    /// Physical wall-clock — uses `--window-secs` (default 60 s).
    Physical,
    /// Event clock — uses `--event-n` (default 64).
    Event,
    /// Info-time / posted-volume clock — uses `--volume-threshold`.
    #[value(name = "info-time")]
    InfoTime,
}

/// Resolved bucketing mode (post-CLI-parse / post-validation).
///
/// `InfoTimeCalibrate` is a deferred variant: the threshold is not
/// known at CLI-parse time and is derived from the loaded snapshots
/// after stage 2. The dispatch converts it into `InfoTime { threshold }`
/// once calibration completes.
#[derive(Copy, Clone, Debug)]
enum Mode {
    Single,
    Physical { window_secs: f64 },
    Event { n: usize },
    InfoTime { threshold: f64 },
    InfoTimeCalibrate,
}

impl Mode {
    fn clock_str(&self) -> &'static str {
        match self {
            Mode::Single => "single",
            Mode::Physical { .. } => Clock::Physical.as_str(),
            Mode::Event { .. } => Clock::Event.as_str(),
            Mode::InfoTime { .. } | Mode::InfoTimeCalibrate => Clock::InfoTime.as_str(),
        }
    }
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

    let mode = resolve_mode(&cli)?;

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

    // ── Dispatch ────────────────────────────────────────────────────
    match mode {
        Mode::Single => run_single(&all_snapshots, &cli, &config, t0),
        Mode::Physical { window_secs } => {
            let mut b = PhysicalBucketer::new((window_secs * 1_000_000_000.0) as u64);
            run_bucketed(&all_snapshots, &mut b, &cli, &config, &mode, t0)
        }
        Mode::Event { n } => {
            let mut b = EventBucketer::new(n);
            run_bucketed(&all_snapshots, &mut b, &cli, &config, &mode, t0)
        }
        Mode::InfoTime { threshold } => {
            let mut b = InfoTimeBucketer::new(threshold);
            run_bucketed(&all_snapshots, &mut b, &cli, &config, &mode, t0)
        }
        Mode::InfoTimeCalibrate => {
            // Locked Stage-1 target band: [30 s, 120 s] median duration.
            const TARGET_LO_NS: u64 = 30 * 1_000_000_000;
            const TARGET_HI_NS: u64 = 120 * 1_000_000_000;
            const MAX_ITERS: usize = 32;

            eprintln!(
                "[info-time] calibrating threshold over {} snapshots \
                 (target median bucket duration ∈ [30s, 120s], max {} iters)…",
                all_snapshots.len(),
                MAX_ITERS,
            );
            let threshold = calibrate_info_time_threshold(
                &all_snapshots,
                TARGET_LO_NS,
                TARGET_HI_NS,
                MAX_ITERS,
            )
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "info-time calibration failed: insufficient snapshots \
                     (need ≥ 8) or zero posted-volume churn in the input"
                )
            })?;
            eprintln!("[info-time] calibrated threshold = {:.6}", threshold);

            let resolved = Mode::InfoTime { threshold };
            let mut b = InfoTimeBucketer::new(threshold);
            run_bucketed(&all_snapshots, &mut b, &cli, &config, &resolved, t0)
        }
    }
}

// ── Mode resolution ────────────────────────────────────────────────────────

fn resolve_mode(cli: &Cli) -> Result<Mode> {
    let mode = match (cli.clock, cli.window_secs) {
        // Explicit clock selection takes precedence.
        (Some(ClockArg::Physical), w) => Mode::Physical {
            window_secs: w.unwrap_or(60.0),
        },
        (Some(ClockArg::Event), _) => Mode::Event { n: cli.event_n },
        (Some(ClockArg::InfoTime), _) => {
            match (cli.volume_threshold, cli.calibrate_info_time) {
                (Some(_), true) => anyhow::bail!(
                    "--volume-threshold and --calibrate-info-time are mutually exclusive; \
                     pass one or the other"
                ),
                (Some(t), false) => Mode::InfoTime { threshold: t },
                (None, true) => Mode::InfoTimeCalibrate,
                (None, false) => anyhow::bail!(
                    "--clock info-time requires either --volume-threshold <V> \
                     or --calibrate-info-time"
                ),
            }
        }
        // Backward compat: bare `--window-secs N` ⇒ physical clock.
        (None, Some(w)) => Mode::Physical { window_secs: w },
        // Otherwise, single-plot mode.
        (None, None) => Mode::Single,
    };

    // Validate clock-specific parameters.
    match mode {
        Mode::Physical { window_secs } => {
            anyhow::ensure!(
                window_secs > 0.0,
                "--window-secs must be > 0, got {window_secs}"
            );
        }
        Mode::Event { n } => {
            anyhow::ensure!(n >= 1, "--event-n must be >= 1, got {n}");
        }
        Mode::InfoTime { threshold } => {
            anyhow::ensure!(
                threshold > 0.0 && threshold.is_finite(),
                "--volume-threshold must be a positive finite number, got {threshold}",
            );
        }
        Mode::InfoTimeCalibrate => {
            // No parameters to validate here — the threshold will be
            // derived from the loaded snapshots after stage 2.
        }
        Mode::Single => {}
    }

    Ok(mode)
}

// ── Single-plot driver ────────────────────────────────────────────────────

fn run_single(
    all_snapshots: &[LobSnapshot],
    cli: &Cli,
    config: &RpConfig,
    t0: Instant,
) -> Result<()> {
    let output = cli
        .output
        .clone()
        .unwrap_or_else(|| cli.input.with_extension("png"));

    let snaps = subsample(all_snapshots, cli.max_snapshots);

    generate_rp(&snaps, config, &output).context("single-plot generation")?;

    let elapsed = t0.elapsed();
    eprintln!(
        "\nDone in {:.2}s — {}×{} recurrence plot saved to {}",
        elapsed.as_secs_f64(),
        snaps.len(),
        snaps.len(),
        output.display(),
    );
    Ok(())
}

// ── Bucketed driver ────────────────────────────────────────────────────────

fn run_bucketed<B: Bucketer>(
    all_snapshots: &[LobSnapshot],
    b: &mut B,
    cli: &Cli,
    config: &RpConfig,
    mode: &Mode,
    t0: Instant,
) -> Result<()> {
    let output_dir = cli
        .output
        .clone()
        .unwrap_or_else(|| cli.input.with_extension(format!("{}.windows", mode.clock_str())));

    std::fs::create_dir_all(&output_dir).with_context(|| {
        format!("creating output directory: {}", output_dir.display())
    })?;

    let buckets: Vec<Bucket> = bucketer::run_bucketer(b, all_snapshots);

    let (eligible, skipped) = buckets.iter().fold((0usize, 0usize), |(e, s), b| {
        if !b.dropped_below_min && b.snapshots.len() >= cli.min_window_snapshots {
            (e + 1, s)
        } else {
            (e, s + 1)
        }
    });

    let clock_label = mode.clock_str();
    let mode_descr = match mode {
        Mode::Physical { window_secs } => format!("physical {:.0}s", window_secs),
        Mode::Event { n } => format!("event N={}", n),
        Mode::InfoTime { threshold } => format!("info-time vol≥{:.6}", threshold),
        // Resolved upstream — `InfoTimeCalibrate` is converted to
        // `InfoTime { threshold }` before reaching this point.
        Mode::Single | Mode::InfoTimeCalibrate => unreachable!(),
    };
    eprintln!(
        "      {} buckets ({mode_descr}) — {} eligible, {} skipped (min={} or library floor)",
        buckets.len(),
        eligible,
        skipped,
        cli.min_window_snapshots,
    );

    let mut rendered = 0usize;
    for bucket in &buckets {
        if bucket.dropped_below_min || bucket.snapshots.len() < cli.min_window_snapshots {
            continue;
        }

        let snaps = subsample(&bucket.snapshots, cli.max_snapshots);
        let out_path = output_dir.join(format!(
            "{}_w{:06}_b{:06}.png",
            clock_label, bucket.window.0, bucket.idx_in_window,
        ));

        eprintln!(
            "  [{}_w{:06}_b{:06}] N={:<5} ts=[{}..{}]{} → {}",
            clock_label,
            bucket.window.0,
            bucket.idx_in_window,
            snaps.len(),
            snaps.first().map_or(0, |s| s.timestamp_ns),
            snaps.last().map_or(0, |s| s.timestamp_ns),
            if bucket.truncated_at_window_boundary {
                " [trunc@parquet-boundary]"
            } else {
                ""
            },
            out_path.display(),
        );

        generate_rp(&snaps, config, &out_path).with_context(|| {
            format!(
                "bucket w{:06}_b{:06}",
                bucket.window.0, bucket.idx_in_window
            )
        })?;
        rendered += 1;
    }

    let elapsed = t0.elapsed();
    eprintln!(
        "\nDone in {:.2}s — {} {} RPs saved to {}",
        elapsed.as_secs_f64(),
        rendered,
        clock_label,
        output_dir.display(),
    );
    Ok(())
}

// ── Helpers ─────────────────────────────────────────────────────────────────

/// Uniformly subsample a snapshot slice to at most `max_n` elements.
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
