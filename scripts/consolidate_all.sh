#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────────────
# consolidate_all.sh
#
# For each exchange under datasets/raw/<exchange>/orderbooks/, consolidate
# every *.parquet file into a single datasets/consolidated/<exchange>/
# BTC-USDC.parquet via the `takens_consolidate` binary.
#
# Behaviour:
#   - exchanges are discovered dynamically from datasets/raw/*/
#   - strict-fail: any per-exchange failure stops the whole sweep
#     (`set -euo pipefail`); no partial consolidated output is left on disk
#     because the binary itself writes to a `.tmp` and atomically renames
#     only on success
#   - the binary's stdout JSON line is piped through `tee -a` into
#     datasets/consolidated/_logs/consolidate_<UTC_TIMESTAMP>.jsonl so a
#     per-run audit trail is built without designing a separate log format
# ──────────────────────────────────────────────────────────────────────────────

set -euo pipefail
shopt -s nullglob

# ── Locate the repo root from the script's own path ─────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# ── Symbol of interest (single-symbol corpus for the paper) ─────────────────
SYMBOL="BTC-USDC"

# ── Paths ───────────────────────────────────────────────────────────────────
RAW_ROOT="$REPO_ROOT/datasets/raw"
OUT_ROOT="$REPO_ROOT/datasets/consolidated"
LOG_DIR="$OUT_ROOT/_logs"
BIN="$REPO_ROOT/target/release/takens_consolidate"

mkdir -p "$LOG_DIR"

# ── Build the binary if needed ──────────────────────────────────────────────
if [[ ! -x "$BIN" ]]; then
    echo "[build] cargo build --release -p takens_rs --bin takens_consolidate"
    (cd "$REPO_ROOT" && cargo build --release -p takens_rs --bin takens_consolidate)
fi
[[ -x "$BIN" ]] || {
    echo "[error] binary not found after build: $BIN" >&2
    exit 1
}

# ── Per-run log file (one combined JSON-line audit across the three cells) ──
TS_UTC=$(date -u +%Y%m%dT%H%M%SZ)
LOG_FILE="$LOG_DIR/consolidate_${TS_UTC}.jsonl"

echo "[start] consolidate sweep @ ${TS_UTC} UTC"
echo "[start] log = $LOG_FILE"

# ── Iterate exchanges discovered under datasets/raw/ ────────────────────────
EXCHANGES=()
for d in "$RAW_ROOT"/*/orderbooks; do
    [[ -d "$d" ]] || continue
    ex="$(basename "$(dirname "$d")")"
    EXCHANGES+=("$ex")
done

if (( ${#EXCHANGES[@]} == 0 )); then
    echo "[error] no exchanges discovered under $RAW_ROOT" >&2
    exit 2
fi

echo "[plan] exchanges = ${EXCHANGES[*]}"

# ── Run ─────────────────────────────────────────────────────────────────────
for ex in "${EXCHANGES[@]}"; do
    IN_DIR="$RAW_ROOT/$ex/orderbooks"
    OUT_FILE="$OUT_ROOT/$ex/${SYMBOL}.parquet"
    mkdir -p "$(dirname "$OUT_FILE")"

    echo "[run ] $ex : $IN_DIR -> $OUT_FILE"
    "$BIN" --input-dir "$IN_DIR" --output "$OUT_FILE" | tee -a "$LOG_FILE"
done

echo "[done] consolidate sweep ok"
echo "[done] log = $LOG_FILE"
