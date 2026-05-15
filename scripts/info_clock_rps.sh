#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────────────
# info_clock_rps.sh
#
# Generate info-time recurrence plots from every orderbook parquet under
# datasets/raw/<exchange>/orderbooks/ across every exchange discovered there,
# writing PNGs into datasets/rp/info/<exchange>/<parquet_basename>/.
#
# Methodology:
#   - clock:                   info-time (posted-volume from the orderbook;
#                              Σ|Δ(total_bid_vol + total_ask_vol)| per bucket)
#   - threshold source:        --calibrate-info-time (derived per parquet)
#                              targets median bucket duration ∈ [30 s, 120 s]
#                              with 32 bisection iterations
#   - depth (k):               25     (locked Stage-1, ℝ^50 state vector)
#   - alpha:                   0.5    (equal price/volume subspace weighting)
#   - min-window-snapshots:    50     (drop thin buckets)
#   - max-snapshots:           unset  (preserve full bucket resolution)
#
# Behaviour:
#   - exchanges are discovered dynamically from datasets/raw/*/
#   - per-parquet failures are soft (log + counter + continue); the rest of
#     the sweep still runs. This includes calibration failures (insufficient
#     warmup or zero churn): the parquet is logged and skipped.
#   - all stdout/stderr is teed to datasets/rp/info/_logs/
#
# Notes:
#   "info" on disk maps to `--clock info-time` on the CLI (the library variant
#   `Clock::InfoTime` serialises to "info_time" in artifact paths).
# ──────────────────────────────────────────────────────────────────────────────

set -euo pipefail
# `nullglob` makes non-matching globs expand to nothing (rather than the
# literal pattern), so empty `raw/<exchange>/orderbooks/` directories are
# handled cleanly by the discovery loops below.
shopt -s nullglob

# ── Locate the repo root from the script's own path ─────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# ── Clock parameters ────────────────────────────────────────────────────────
CLOCK_NAME="info"          # output directory name under datasets/rp/
CLOCK_CLI="info-time"      # --clock value passed to the binary
DEPTH=20
ALPHA=0.5
MIN_WINDOW_SNAPSHOTS=20

# ── Paths ───────────────────────────────────────────────────────────────────
RAW_ROOT="$REPO_ROOT/datasets/raw"
RP_ROOT="$REPO_ROOT/datasets/rp/$CLOCK_NAME"
LOG_DIR="$RP_ROOT/_logs"
RUN_STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOG_PATH="$LOG_DIR/${CLOCK_NAME}_clock_rps__${RUN_STAMP}.log"

mkdir -p "$LOG_DIR"

# Mirror everything to the log file from this point on.
exec > >(tee -a "$LOG_PATH") 2>&1

echo "== ${CLOCK_NAME}_clock_rps.sh =="
echo "started: $(date -u -Iseconds)"
echo "repo:    $REPO_ROOT"
echo "log:     $LOG_PATH"
echo

# ── Build the binary once ───────────────────────────────────────────────────
echo "[build] cargo build --release -p takens_rs"
cd "$REPO_ROOT"
cargo build --release -p takens_rs
BIN="$REPO_ROOT/target/release/takens_rs"
test -x "$BIN" || { echo "FATAL: binary not found at $BIN"; exit 1; }
echo "[build] ok: $BIN"
echo

# ── Discover exchanges from raw/ ────────────────────────────────────────────
if [[ ! -d "$RAW_ROOT" ]]; then
    echo "FATAL: $RAW_ROOT does not exist"
    exit 1
fi

EXCHANGES=()
for ex_dir in "$RAW_ROOT"/*/; do
    EXCHANGES+=("$(basename "$ex_dir")")
done

if [[ ${#EXCHANGES[@]} -eq 0 ]]; then
    echo "FATAL: no exchange subdirectories found under $RAW_ROOT"
    exit 1
fi

echo "[discover] ${#EXCHANGES[@]} exchanges: ${EXCHANGES[*]}"
echo

# ── Sweep ────────────────────────────────────────────────────────────────────
SECONDS=0
total=0
succeeded=0
failed=0

for exchange in "${EXCHANGES[@]}"; do
    ob_dir="$RAW_ROOT/$exchange/orderbooks"
    if [[ ! -d "$ob_dir" ]]; then
        echo "[skip] $exchange has no orderbooks/ directory"
        continue
    fi

    parquets=()
    for p in "$ob_dir"/*.parquet; do
        parquets+=("$p")
    done
    if [[ ${#parquets[@]} -eq 0 ]]; then
        echo "[skip] $exchange/orderbooks/ contains no *.parquet files"
        continue
    fi

    echo
    echo "── exchange: $exchange (${#parquets[@]} parquets) ─────────────────"

    for parquet in "${parquets[@]}"; do
        total=$((total + 1))
        basename_no_ext="$(basename "$parquet" .parquet)"
        out_dir="$RP_ROOT/$exchange/$basename_no_ext"
        mkdir -p "$out_dir"

        echo "[$total] $exchange/$basename_no_ext"
        if "$BIN" \
            --input "$parquet" \
            --output "$out_dir" \
            -k "$DEPTH" \
            -a "$ALPHA" \
            --clock "$CLOCK_CLI" \
            --calibrate-info-time \
            --min-window-snapshots "$MIN_WINDOW_SNAPSHOTS"
        then
            succeeded=$((succeeded + 1))
        else
            rc=$?
            echo "  FAIL (exit=$rc): $parquet"
            failed=$((failed + 1))
            continue
        fi
    done
done

# ── Manifest ────────────────────────────────────────────────────────────────
elapsed_h=$(( SECONDS / 3600 ))
elapsed_m=$(( (SECONDS % 3600) / 60 ))
elapsed_s=$(( SECONDS % 60 ))

echo
echo "== Manifest =="
printf "clock:                %s (--clock %s)\n" "$CLOCK_NAME" "$CLOCK_CLI"
printf "threshold source:     --calibrate-info-time (target [30s, 120s] median)\n"
printf "depth:                %s\n"            "$DEPTH"
printf "alpha:                %s\n"            "$ALPHA"
printf "min-window-snapshots: %s\n"            "$MIN_WINDOW_SNAPSHOTS"
printf "exchanges:            %s\n"            "${EXCHANGES[*]}"
printf "parquets:             %d attempted, %d succeeded, %d failed\n" \
    "$total" "$succeeded" "$failed"
printf "output root:          %s\n"            "$RP_ROOT"
printf "log:                  %s\n"            "$LOG_PATH"
printf "elapsed:              %02d:%02d:%02d\n" "$elapsed_h" "$elapsed_m" "$elapsed_s"
echo

# Non-zero exit if anything failed (script ran to completion either way).
if [[ "$failed" -gt 0 ]]; then
    exit 2
fi
