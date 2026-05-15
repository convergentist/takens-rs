# takens-rs

A Rust SDK to generate Recurrence Plots from high-frequency Limit Order Book data.

## What is a Limit Order Book?

A Limit Order Book (LOB) is the data structure at the core of every exchange — crypto, equity, or otherwise. It records all outstanding buy orders (bids) and sell orders (asks) organized by price level. At any point in time, the book looks something like this:

```
        BIDS (buy orders)              ASKS (sell orders)
   price     volume               price     volume
   ──────    ──────               ──────    ──────
   89.61     303.29  ← best bid   89.62     150.44  ← best ask
   89.60     187.50                89.63     422.10
   89.59     541.33                89.64     278.90
   ...       ...                   ...       ...
```

The **best bid** is the highest price someone is willing to buy at; the **best ask** is the lowest price someone is willing to sell at. The gap between them is the **spread**. The **mid-price** is their average: `mid = (best_bid + best_ask) / 2`.

Each row is a **level** — level 0 is the best quote, level 1 is the next-best, and so on. A snapshot of `k` levels per side captures the visible supply and demand pressure around the current price. This snapshot, taken over time, forms a trajectory through a high-dimensional state space — and that trajectory is what we turn into a recurrence plot.

## What is a Recurrence Plot?

A Recurrence Plot (RP) is a visualization technique from dynamical systems theory. Given a sequence of states **x**(1), **x**(2), ..., **x**(N), the RP is the N×N image where pixel (i, j) encodes the distance between states **x**(i) and **x**(j):

```
RP[i][j] = ‖x(i) − x(j)‖
```

- **Black** pixels mean the two states are identical or very similar (the system "recurred").
- **White** pixels mean the states are far apart.
- The main **diagonal** is always black (every state is identical to itself).

Patterns in the RP reveal dynamical structure: diagonal lines parallel to the main diagonal indicate deterministic behavior, vertical/horizontal bands indicate regime persistence, and block-diagonal clusters indicate the system alternating between a small number of states.

## From LOB to Recurrence Plot

The pipeline takes a parquet file of LOB snapshots and produces a grayscale PNG recurrence plot through five stages:

### Stage 1 — Ingest

The parquet file contains a **delta stream**: rows of `(timestamp_ns, side, level, price, size)` at a fixed polling cadence (e.g. 100ms). Most timestamps carry only the 1–4 levels that changed since the last tick. A `size` of zero signals that a level was removed.

### Stage 2 — Reconstruct

A running book accumulator applies each delta batch to build the full LOB state at every tick. It carries forward unchanged levels, removes deletions, and emits a complete `k`-level snapshot only once both sides have sufficient depth and the book is not crossed (`best_bid < best_ask`).

### Stage 3 — Vectorize

Each snapshot is converted into two separate vectors, forming a **dual-subspace representation**:

- **Price vector** (ℝ²ᵏ): each level's price expressed as distance from mid-price in basis points. Bid components are negative (below mid), ask components are positive. This captures the *shape of the price grid*.

- **Volume vector** (ℝ²ᵏ): each level's size as a fraction of total visible depth across all 2k levels. This captures the *shape of the volume profile*.

Separating price and volume into independent subspaces prevents the distance metric from being dominated by whichever has larger magnitude — prices in bps and volume fractions live on very different scales.

### Stage 4 — Distance

Pairwise L2 distances are computed independently for each subspace:

```
D_price[i][j]  = ‖price(i)  − price(j)‖₂
D_volume[i][j] = ‖volume(i) − volume(j)‖₂
```

Each matrix is normalized to [0, 1], then combined with a weighting parameter α:

```
D[i][j] = α · D̂_price[i][j] + (1 − α) · D̂_volume[i][j]
```

This gives explicit control over what the RP is sensitive to:
- **α = 1.0** — recurrence in price-grid geometry only
- **α = 0.0** — recurrence in volume profile only
- **α = 0.5** — equal weighting (default)

### Stage 5 — Render

The combined distance matrix is normalized to [0, 1] and mapped to an 8-bit grayscale PNG where 0 = black (identical states) and 255 = white (maximum distance).

## Usage

```bash
cargo build --release -p takens_rs
```

### Bucketing clocks

`takens_rs` exposes **three bucketing criteria** (selected via `--clock`), each producing one RP per bucket. Omitting `--clock` falls back to single-plot mode (the whole stream becomes one RP).

| Clock | Selector | Parameter | Default | Bucket closes when… |
|-------|----------|-----------|---------|---------------------|
| Physical | `--clock physical` | `--window-secs <SECS>` | `60` | a snapshot lands ≥ `SECS` after the bucket's first snapshot — so each bucket spans **strictly less than `SECS` seconds, never more** |
| Event | `--clock event` | `--event-n <N>` | `64` | the bucket has accumulated exactly `N` snapshots |
| Info-time | `--clock info-time` | `--volume-threshold <V>` | *required* | the cumulative posted-volume change `Σ\|Δ(total_bid_vol + total_ask_vol)\|` over the in-flight bucket reaches `V` (units match the parquet `size` column) |

All bucketed modes additionally honor the upstream parquet **60-minute window boundary** (R4.1): any bucket spanning a parquet-window roll-over is closed early and flagged `truncated_at_window_boundary` in the log output. Buckets with fewer than `--min-window-snapshots` valid snapshots (or below the library's hard floor of 8) are skipped.

### Single recurrence plot

```bash
takens_rs \
  -i examples/datasets/binance_btcusdc_ob_sync_20260320_051158.374.parquet \
  -o rp.png \
  -k 20 \
  -a 0.5 \
  -n 4000
```

### Physical clock — one RP per 60-second window

Takes `binance_btcusdc_ob_sync_*.parquet`, slices the snapshot stream into ≤ 60-second buckets (strict: the bucket span is always below 60 s), and emits one RP per bucket. Skips buckets with fewer than 50 valid snapshots, subsamples larger buckets down to 300.

```bash
takens_rs \
  -i examples/datasets/binance_btcusdc_ob_sync_20260320_051158.374.parquet \
  -o windows_physical_60s/ \
  -k 20 \
  -a 0.5 \
  -n 300 \
  --clock physical \
  --window-secs 60 \
  --min-window-snapshots 50
```

### Event clock — one RP per N=64 orderbooks

Same dataset, sliced by event count instead of wall-clock time. `--event-n` is the configurable snapshot count per bucket (default `64`); set it to whatever fixed window suits the study (e.g. `--event-n 128`).

```bash
takens_rs \
  -i examples/datasets/binance_btcusdc_ob_sync_20260320_051158.374.parquet \
  -o windows_event_n64/ \
  -k 20 \
  -a 0.5 \
  --clock event \
  --event-n 64 \
  --min-window-snapshots 50
```

### Info-time clock — one RP per posted-volume threshold

Closes a bucket once the cumulative change in posted volume across the orderbook (sum of `|Δ(total_bid_vol + total_ask_vol)|` between consecutive snapshots) reaches `--volume-threshold`. This is the **orderbook-derived** posted-volume clock — it captures liquidity churn, not executed trades. Threshold units match the parquet `size` column.

The threshold is venue-dependent (Binance ≫ Kraken on the same pair), so the recommended path is to derive it from the input itself with `--calibrate-info-time`, which targets median bucket duration in the locked Stage-1 band `[30 s, 120 s]`:

```bash
takens_rs \
  -i examples/datasets/binance_btcusdc_ob_sync_20260320_051158.374.parquet \
  -o windows_info_time/ \
  -k 20 \
  -a 0.5 \
  --clock info-time \
  --calibrate-info-time \
  --min-window-snapshots 50
```

For reproducible pinned runs you can still pass a fixed `--volume-threshold V` instead (the two flags are mutually exclusive).

### CLI flags

| Flag | Default | Description |
|------|---------|-------------|
| `-i, --input` | required | Parquet file with LOB delta stream |
| `-o, --output` | `<input>.png` (single) / `<input>.<clock>.windows/` (bucketed) | Output path (file for single mode, directory for bucketed) |
| `-k, --depth` | 25 | Price levels per side. Vector dimension is 2k per subspace |
| `-a, --alpha` | 0.5 | Subspace weight α ∈ [0, 1] |
| `-n, --max-snapshots` | unlimited | Subsample cap. Memory is O(N²); N=4000 ≈ 122 MB |
| `--clock` | none (single-plot) | `physical`, `event`, or `info-time` |
| `--window-secs` | 60 (physical) | Physical-clock window width in seconds |
| `--event-n` | 64 (event) | Event-clock snapshot count `N` |
| `--volume-threshold` | required (info-time) | Info-time cumulative posted-volume threshold |
| `--calibrate-info-time` | off | When `--clock info-time`, derive the threshold from the input via `calibrate_info_time_threshold` (target median bucket duration ∈ [30s, 120s], 32 bisection iters). Mutex with `--volume-threshold`. |
| `--min-window-snapshots` | 50 | Drop buckets with fewer valid snapshots than this |

For backward compatibility, passing `--window-secs <N>` without `--clock` is interpreted as `--clock physical --window-secs <N>`.

Bucket output filenames follow the pattern `<clock>_w<window>_b<idx>.png`, where `<window>` is the parquet 60-minute window ID and `<idx>` is the bucket index within that window (both reset at every parquet boundary).

### Expected parquet schema

| Column | Type | Notes |
|--------|------|-------|
| `timestamp_ns` | `UInt64` | Nanosecond epoch |
| `side` | `Utf8` | `"bid"` or `"ask"` |
| `level` | `UInt64` | 0 = best quote |
| `price` | `Float64` | |
| `size` | `Float64` | 0.0 = deletion |

Columns `symbol` and `exchange` are ignored if present.

## License

Apache-2.0
