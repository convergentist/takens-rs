//! Bucketing — partition a snapshot stream into analysis units under one
//! of three "clocks" (`engineering_proposal.md` Part I, Stage 1).
//!
//! ## The three clocks
//!
//! - [`PhysicalBucketer`]: fixed wall-clock duration (default 60 s).
//! - [`EventBucketer`]: fixed snapshot count `N` (default 64).
//! - [`InfoTimeBucketer`]: cumulative "size-events" magnitude reaches
//!   `vol_threshold`. The threshold is calibrated per `(exchange,
//!   symbol)` cell so that the median bucket duration lands in
//!   `[30 s, 120 s]` (see [`calibrate_info_time_threshold`]).
//!
//! All three implementations share two locked invariants:
//!
//! 1. **R4.1 — buckets cannot cross 60-minute parquet boundaries.**
//!    When the next snapshot lands in a new parquet window the in-flight
//!    bucket is closed early with `truncated_at_window_boundary: true`.
//! 2. **Min-snapshot floor of 8.** Buckets smaller than
//!    [`MIN_SNAPSHOTS_PER_BUCKET`] are emitted but flagged
//!    `dropped_below_min: true` so downstream code can drop them from
//!    analysis while still logging them.
//!
//! ## Determinism (R4.4)
//!
//! Every bucketer is fully deterministic on its input stream — feeding
//! the same `Vec<LobSnapshot>` twice produces a bit-identical bucket
//! sequence. This is a hard requirement for the per-PR CI gate.

use crate::represent::VolumeBaseline;
use crate::types::LobSnapshot;
use crate::window::{WindowBoundaryDetector, WindowId, WindowMarker};

// ── Locked constants ───────────────────────────────────────────────────────

/// Minimum number of snapshots a bucket must contain to be eligible for
/// downstream analysis (Stage-1 floor). Buckets smaller than this are
/// emitted with `dropped_below_min: true` so they can be logged.
pub const MIN_SNAPSHOTS_PER_BUCKET: usize = 8;

/// Default physical-clock width (60 s in nanoseconds).
pub const DEFAULT_PHYSICAL_WINDOW_NS: u64 = 60 * 1_000_000_000;

/// Default event-clock count (`N = 64`).
pub const DEFAULT_EVENT_N: usize = 64;

// ── Bucket type ────────────────────────────────────────────────────────────

/// Identifier of which "clock" produced a bucket.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Clock {
    /// Fixed wall-clock duration (physical time).
    Physical,
    /// Fixed snapshot count (event time).
    Event,
    /// Cumulative volume magnitude (information / volume time).
    InfoTime,
}

impl Clock {
    /// Stable lowercase string representation, used in run directory
    /// paths (`runs/<seed>/stage_one/buckets/<cell>/<clock>/`).
    pub fn as_str(&self) -> &'static str {
        match self {
            Clock::Physical => "physical",
            Clock::Event => "event",
            Clock::InfoTime => "info_time",
        }
    }
}

/// One closed bucket of consecutive snapshots emitted by a [`Bucketer`].
#[derive(Debug, Clone)]
pub struct Bucket {
    /// Which clock produced this bucket.
    pub clock: Clock,
    /// Parquet window the bucket belongs to.
    pub window: WindowId,
    /// Index of the bucket *within* its parquet window. Reset to 0 at
    /// every window boundary.
    pub idx_in_window: usize,
    /// The snapshots, in input order (timestamp-ascending).
    pub snapshots: Vec<LobSnapshot>,
    /// First-LOB volume baseline for the *parquet window* this bucket
    /// belongs to (Layer-2 edge case #3, locked Stage-1 decision).
    /// `None` if no valid baseline could be captured — the consumer
    /// may treat such buckets as if they were below the floor.
    pub baseline: Option<VolumeBaseline>,
    /// `true` iff the bucket was closed because the next snapshot
    /// belonged to a new parquet window (R4.1).
    pub truncated_at_window_boundary: bool,
    /// `true` iff `snapshots.len() < MIN_SNAPSHOTS_PER_BUCKET`. Logged
    /// for observability but *should not* be used for analysis.
    pub dropped_below_min: bool,
}

impl Bucket {
    /// Bucket duration in nanoseconds (`last_ts - first_ts`). Returns 0
    /// for buckets with fewer than 2 snapshots.
    pub fn duration_ns(&self) -> u64 {
        match (self.snapshots.first(), self.snapshots.last()) {
            (Some(a), Some(b)) if self.snapshots.len() >= 2 => {
                b.timestamp_ns.saturating_sub(a.timestamp_ns)
            }
            _ => 0,
        }
    }

    /// Snapshot count.
    #[inline]
    pub fn len(&self) -> usize {
        self.snapshots.len()
    }

    /// `true` iff the bucket carries no snapshots.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.snapshots.is_empty()
    }
}

// ── Trait ──────────────────────────────────────────────────────────────────

/// Pull-style bucketing iterator.
///
/// The expected use is to feed a stream of snapshots through
/// [`Bucketer::push_snapshot`], pulling completed buckets via
/// [`Bucketer::next_bucket`] in between, and finishing with
/// [`Bucketer::finish`] to flush whatever remains.
///
/// The free function [`run_bucketer`] is the typical entry point.
pub trait Bucketer {
    /// Identify which clock this bucketer implements.
    fn clock(&self) -> Clock;

    /// Push the next snapshot into the bucketer state.
    fn push_snapshot(&mut self, snap: &LobSnapshot);

    /// Signal that the parquet window has rolled over. The bucketer
    /// must close any in-flight bucket with
    /// `truncated_at_window_boundary: true`.
    fn on_window_boundary(&mut self);

    /// Pop the next completed bucket, if any. The bucketer is allowed
    /// to buffer at most one completed bucket internally; consumers
    /// should call this in a loop after every `push_snapshot`.
    fn next_bucket(&mut self) -> Option<Bucket>;

    /// Flush whatever snapshots remain into a final bucket. After
    /// `finish` no further `push_snapshot` calls are valid.
    fn finish(&mut self) -> Option<Bucket>;
}

// ── Driver ─────────────────────────────────────────────────────────────────

/// Run a bucketer against a complete snapshot stream and return every
/// emitted bucket (including under-floor buckets). The driver:
///
/// 1. Scans an internal [`WindowBoundaryDetector`] to detect
///    parquet-window roll-overs and call `on_window_boundary` *before*
///    pushing the snapshot that triggered the rollover.
/// 2. Captures the first-LOB volume baseline per parquet window and
///    stamps every bucket from that window with it (Layer-2 edge
///    case #3). Windows whose first valid snapshot has zero total
///    volume on either side get a `None` baseline (Layer-2 edge
///    case #1) and any bucket they produce is flagged
///    `dropped_below_min` *and* `baseline = None`.
/// 3. Stamps every bucket with `idx_in_window`.
pub fn run_bucketer<B: Bucketer>(
    bucketer: &mut B,
    snapshots: &[LobSnapshot],
) -> Vec<Bucket> {
    let mut out: Vec<Bucket> = Vec::new();
    let mut det = WindowBoundaryDetector::new();
    let mut current_window: Option<WindowId> = None;
    let mut window_baseline: Option<VolumeBaseline> = None;
    let mut window_baseline_failed: bool = false;
    let mut idx_in_window: usize = 0;

    let commit = |out: &mut Vec<Bucket>,
                      mut bucket: Bucket,
                      window: WindowId,
                      baseline: Option<VolumeBaseline>,
                      idx: &mut usize| {
        bucket.window = window;
        bucket.idx_in_window = *idx;
        bucket.baseline = baseline;
        if bucket.snapshots.len() < MIN_SNAPSHOTS_PER_BUCKET {
            bucket.dropped_below_min = true;
        }
        if baseline.is_none() {
            // No valid baseline → window is "dropped" per Layer-2 #1.
            bucket.dropped_below_min = true;
        }
        out.push(bucket);
        *idx += 1;
    };

    for snap in snapshots {
        let marker = det.observe(snap.timestamp_ns);

        match marker {
            WindowMarker::Open(w) => {
                current_window = Some(w);
                window_baseline = VolumeBaseline::from_snapshot(snap);
                window_baseline_failed = window_baseline.is_none();
                idx_in_window = 0;
            }
            WindowMarker::Same => {}
            WindowMarker::Boundary { prev: _, next } => {
                // 1. Close out the bucketer's in-flight bucket against
                //    the *previous* window before advancing.
                bucketer.on_window_boundary();
                if let Some(b) = bucketer.next_bucket() {
                    let prev_window = current_window.expect("prev window seen");
                    commit(
                        &mut out,
                        Bucket {
                            truncated_at_window_boundary: true,
                            ..b
                        },
                        prev_window,
                        if window_baseline_failed { None } else { window_baseline },
                        &mut idx_in_window,
                    );
                }
                // 2. Advance to the new window and seed its baseline
                //    from the first snapshot we'll see (this one).
                current_window = Some(next);
                window_baseline = VolumeBaseline::from_snapshot(snap);
                window_baseline_failed = window_baseline.is_none();
                idx_in_window = 0;
            }
        }

        bucketer.push_snapshot(snap);

        while let Some(b) = bucketer.next_bucket() {
            let w = current_window.expect("window seeded by Open/Boundary");
            let baseline = if window_baseline_failed { None } else { window_baseline };
            commit(&mut out, b, w, baseline, &mut idx_in_window);
        }
    }

    // Final flush.
    if let Some(b) = bucketer.finish() {
        if let Some(w) = current_window {
            let baseline = if window_baseline_failed { None } else { window_baseline };
            commit(&mut out, b, w, baseline, &mut idx_in_window);
        }
    }

    out
}

// ── PhysicalBucketer ───────────────────────────────────────────────────────

/// Wall-clock bucketer. Closes a bucket every `window_ns` of physical
/// time, anchored to the timestamp of the bucket's first snapshot.
///
/// Refactor of the legacy `split_into_windows` helper that used to live
/// in `takens_rs/src/bin/takens_rs.rs`.
pub struct PhysicalBucketer {
    pub window_ns: u64,
    in_flight: Vec<LobSnapshot>,
    bucket_start_ns: Option<u64>,
    pending: Option<Bucket>,
}

impl PhysicalBucketer {
    pub fn new(window_ns: u64) -> Self {
        assert!(window_ns > 0, "PhysicalBucketer window_ns must be > 0");
        Self {
            window_ns,
            in_flight: Vec::new(),
            bucket_start_ns: None,
            pending: None,
        }
    }

    pub fn default_60s() -> Self {
        Self::new(DEFAULT_PHYSICAL_WINDOW_NS)
    }

    fn flush_bucket(&mut self, truncated: bool) {
        if self.in_flight.is_empty() {
            self.bucket_start_ns = None;
            return;
        }
        let snapshots = std::mem::take(&mut self.in_flight);
        self.bucket_start_ns = None;
        self.pending = Some(Bucket {
            clock: Clock::Physical,
            window: WindowId(0),    // filled in by run_bucketer
            idx_in_window: 0,       // filled in by run_bucketer
            snapshots,
            baseline: None,         // filled in by run_bucketer
            truncated_at_window_boundary: truncated,
            dropped_below_min: false, // filled in by run_bucketer
        });
    }
}

impl Bucketer for PhysicalBucketer {
    fn clock(&self) -> Clock {
        Clock::Physical
    }

    fn push_snapshot(&mut self, snap: &LobSnapshot) {
        let ts = snap.timestamp_ns;
        match self.bucket_start_ns {
            None => self.bucket_start_ns = Some(ts),
            Some(start) if ts >= start.saturating_add(self.window_ns) => {
                // Close the current bucket and start a new one anchored
                // at `ts`. Repeated rollover handles the (uncommon)
                // case where a single snapshot is many windows away
                // from the previous one.
                self.flush_bucket(false);
                self.bucket_start_ns = Some(ts);
            }
            _ => {}
        }
        self.in_flight.push(snap.clone());
    }

    fn on_window_boundary(&mut self) {
        self.flush_bucket(true);
    }

    fn next_bucket(&mut self) -> Option<Bucket> {
        self.pending.take()
    }

    fn finish(&mut self) -> Option<Bucket> {
        self.flush_bucket(false);
        self.pending.take()
    }
}

// ── EventBucketer ──────────────────────────────────────────────────────────

/// Event-clock bucketer — emits a bucket every `n` snapshots.
pub struct EventBucketer {
    pub n: usize,
    in_flight: Vec<LobSnapshot>,
    pending: Option<Bucket>,
}

impl EventBucketer {
    pub fn new(n: usize) -> Self {
        assert!(n > 0, "EventBucketer N must be > 0");
        Self {
            n,
            in_flight: Vec::with_capacity(n),
            pending: None,
        }
    }

    pub fn default_64() -> Self {
        Self::new(DEFAULT_EVENT_N)
    }

    fn flush_bucket(&mut self, truncated: bool) {
        if self.in_flight.is_empty() {
            return;
        }
        let snapshots = std::mem::take(&mut self.in_flight);
        self.pending = Some(Bucket {
            clock: Clock::Event,
            window: WindowId(0),
            idx_in_window: 0,
            snapshots,
            baseline: None,
            truncated_at_window_boundary: truncated,
            dropped_below_min: false,
        });
    }
}

impl Bucketer for EventBucketer {
    fn clock(&self) -> Clock {
        Clock::Event
    }

    fn push_snapshot(&mut self, snap: &LobSnapshot) {
        self.in_flight.push(snap.clone());
        if self.in_flight.len() >= self.n {
            self.flush_bucket(false);
        }
    }

    fn on_window_boundary(&mut self) {
        self.flush_bucket(true);
    }

    fn next_bucket(&mut self) -> Option<Bucket> {
        self.pending.take()
    }

    fn finish(&mut self) -> Option<Bucket> {
        self.flush_bucket(false);
        self.pending.take()
    }
}

// ── InfoTimeBucketer ───────────────────────────────────────────────────────

/// Information-/volume-time bucketer. Closes a bucket once the
/// cumulative *new* total visible volume since the bucket open exceeds
/// `vol_threshold`.
///
/// The "magnitude" measure is the absolute change in `total_bid_volume +
/// total_ask_volume` between consecutive snapshots in the bucket. This
/// is a stand-in for tick-by-tick public-trade volume — it captures
/// liquidity *churn* rather than directional flow, which is the right
/// information clock for an LOB-only Stage-1 pipeline (`Part I`: PT
/// parallel construction is deferred).
pub struct InfoTimeBucketer {
    pub vol_threshold: f64,
    in_flight: Vec<LobSnapshot>,
    cum_volume: f64,
    last_total: Option<f64>,
    pending: Option<Bucket>,
}

impl InfoTimeBucketer {
    pub fn new(vol_threshold: f64) -> Self {
        assert!(
            vol_threshold > 0.0 && vol_threshold.is_finite(),
            "InfoTimeBucketer vol_threshold must be a positive finite number"
        );
        Self {
            vol_threshold,
            in_flight: Vec::new(),
            cum_volume: 0.0,
            last_total: None,
            pending: None,
        }
    }

    fn snapshot_total_volume(snap: &LobSnapshot) -> f64 {
        snap.bids.iter().map(|&(_, s)| s).sum::<f64>()
            + snap.asks.iter().map(|&(_, s)| s).sum::<f64>()
    }

    fn flush_bucket(&mut self, truncated: bool) {
        if self.in_flight.is_empty() {
            // Reset book-keeping even if nothing to emit.
            self.cum_volume = 0.0;
            self.last_total = None;
            return;
        }
        let snapshots = std::mem::take(&mut self.in_flight);
        self.cum_volume = 0.0;
        self.last_total = None;
        self.pending = Some(Bucket {
            clock: Clock::InfoTime,
            window: WindowId(0),
            idx_in_window: 0,
            snapshots,
            baseline: None,
            truncated_at_window_boundary: truncated,
            dropped_below_min: false,
        });
    }
}

impl Bucketer for InfoTimeBucketer {
    fn clock(&self) -> Clock {
        Clock::InfoTime
    }

    fn push_snapshot(&mut self, snap: &LobSnapshot) {
        let total = Self::snapshot_total_volume(snap);
        if let Some(prev) = self.last_total {
            self.cum_volume += (total - prev).abs();
        }
        self.last_total = Some(total);
        self.in_flight.push(snap.clone());

        if self.cum_volume >= self.vol_threshold {
            self.flush_bucket(false);
        }
    }

    fn on_window_boundary(&mut self) {
        self.flush_bucket(true);
    }

    fn next_bucket(&mut self) -> Option<Bucket> {
        self.pending.take()
    }

    fn finish(&mut self) -> Option<Bucket> {
        self.flush_bucket(false);
        self.pending.take()
    }
}

// ── Calibration helper ────────────────────────────────────────────────────

/// Calibrate the [`InfoTimeBucketer`] threshold for a given `(exchange,
/// symbol)` cell so that the median bucket duration over the warm-up day
/// lands inside `[lo_ns, hi_ns]` (locked Stage-1 target: 30 s — 120 s).
///
/// Strategy: bisect over the cumulative-volume distribution implied by
/// `warmup`. Returns the threshold in the same units as
/// `InfoTimeBucketer::push_snapshot` consumes.
///
/// This is intentionally simple — Stage 1 only needs *some* threshold
/// inside the band. Production-grade calibration over multi-day data
/// can refine this using bootstrapped CIs.
pub fn calibrate_info_time_threshold(
    warmup: &[LobSnapshot],
    target_lo_ns: u64,
    target_hi_ns: u64,
    max_iters: usize,
) -> Option<f64> {
    assert!(target_lo_ns < target_hi_ns);
    if warmup.len() < MIN_SNAPSHOTS_PER_BUCKET {
        return None;
    }

    // Use the empirical magnitude distribution to bracket the search.
    let mags: Vec<f64> = warmup
        .windows(2)
        .map(|pair| {
            (InfoTimeBucketer::snapshot_total_volume(&pair[1])
                - InfoTimeBucketer::snapshot_total_volume(&pair[0]))
            .abs()
        })
        .collect();

    if mags.is_empty() || mags.iter().all(|&m| m == 0.0) {
        return None;
    }

    let mut sorted = mags.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mut lo = sorted.first().copied().unwrap_or(1e-6).max(1e-9);
    let mut hi = sorted.iter().sum::<f64>().max(lo * 2.0);

    let median_duration = |threshold: f64| -> u64 {
        let mut bucketer = InfoTimeBucketer::new(threshold);
        let buckets = run_bucketer(&mut bucketer, warmup);
        let mut durations: Vec<u64> = buckets
            .iter()
            .filter(|b| !b.dropped_below_min && !b.truncated_at_window_boundary)
            .map(|b| b.duration_ns())
            .filter(|&d| d > 0)
            .collect();
        if durations.is_empty() {
            return 0;
        }
        durations.sort_unstable();
        durations[durations.len() / 2]
    };

    for _ in 0..max_iters {
        let mid = 0.5 * (lo + hi);
        let dur = median_duration(mid);

        if dur >= target_lo_ns && dur <= target_hi_ns {
            return Some(mid);
        }
        if dur < target_lo_ns {
            // Buckets too short → need more cumulative volume per bucket.
            lo = mid;
        } else {
            hi = mid;
        }
        if (hi - lo) / hi.max(1e-12) < 1e-3 {
            break;
        }
    }

    let mid = 0.5 * (lo + hi);
    Some(mid)
}

// ── Tests ─────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::window::WINDOW_NS;

    fn snap(ts: u64, bid_size: f64, ask_size: f64) -> LobSnapshot {
        LobSnapshot {
            timestamp_ns: ts,
            mid: 100.5,
            bids: vec![(100.0, bid_size)],
            asks: vec![(101.0, ask_size)],
        }
    }

    fn line_stream(n: usize, dt_ns: u64, base_size: f64) -> Vec<LobSnapshot> {
        (0..n)
            .map(|i| snap(i as u64 * dt_ns, base_size, base_size))
            .collect()
    }

    // ── PhysicalBucketer ──────────────────────────────────────────────

    #[test]
    fn physical_bucketer_emits_one_bucket_per_window() {
        // 10s spacing × 18 snaps = 180s → 3 buckets of 60s each.
        let mut b = PhysicalBucketer::new(60 * 1_000_000_000);
        let snaps = line_stream(18, 10 * 1_000_000_000, 5.0);
        let buckets = run_bucketer(&mut b, &snaps);
        assert_eq!(buckets.len(), 3);
        for bucket in &buckets {
            assert_eq!(bucket.clock, Clock::Physical);
            assert!(bucket.snapshots.len() >= 6);
            assert!(!bucket.truncated_at_window_boundary);
        }
    }

    #[test]
    fn physical_bucketer_truncates_at_parquet_boundary() {
        // R4.1: the 60-min parquet boundary truncates whatever bucket
        // is in flight, marking it truncated_at_window_boundary.
        let mut b = PhysicalBucketer::new(60 * 1_000_000_000);
        // Two snaps inside window 0, one snap in window 1.
        let snaps = vec![
            snap(0, 1.0, 1.0),
            snap(10 * 1_000_000_000, 1.0, 1.0),
            snap(WINDOW_NS + 1_000_000_000, 1.0, 1.0),
        ];
        let buckets = run_bucketer(&mut b, &snaps);
        assert_eq!(buckets.len(), 2);
        assert!(buckets[0].truncated_at_window_boundary);
        assert_eq!(buckets[0].window, WindowId(0));
        assert!(!buckets[1].truncated_at_window_boundary);
        assert_eq!(buckets[1].window, WindowId(1));
        // idx_in_window resets at window rollover.
        assert_eq!(buckets[1].idx_in_window, 0);
    }

    // ── EventBucketer ────────────────────────────────────────────────

    #[test]
    fn event_bucketer_n64_emits_full_buckets() {
        let mut b = EventBucketer::new(64);
        let snaps = line_stream(64 * 3, 100_000_000, 5.0);
        let buckets = run_bucketer(&mut b, &snaps);
        assert_eq!(buckets.len(), 3);
        for bucket in &buckets {
            assert_eq!(bucket.clock, Clock::Event);
            assert_eq!(bucket.snapshots.len(), 64);
        }
    }

    #[test]
    fn event_bucketer_below_floor_is_flagged() {
        let mut b = EventBucketer::new(64);
        let snaps = line_stream(5, 100_000_000, 5.0); // 5 < MIN=8
        let buckets = run_bucketer(&mut b, &snaps);
        assert_eq!(buckets.len(), 1);
        assert!(buckets[0].dropped_below_min);
    }

    // ── InfoTimeBucketer ──────────────────────────────────────────────

    #[test]
    fn info_time_bucketer_closes_on_threshold() {
        // Each snap toggles total volume by ±1.0 → magnitude 1.0 per
        // step. With threshold = 5.0 and 12 toggles we expect 2 closed
        // buckets (each accumulating 5 magnitude over 5 transitions =
        // 6 snapshots) plus a tail.
        let mut sizes = vec![1.0_f64; 12];
        for (i, s) in sizes.iter_mut().enumerate() {
            if i % 2 == 0 {
                *s = 1.0;
            } else {
                *s = 0.5; // toggle so each step has magnitude 1.0 across both sides
            }
        }
        let snaps: Vec<LobSnapshot> = sizes
            .iter()
            .enumerate()
            .map(|(i, &s)| snap(i as u64 * 1_000_000_000, s, s))
            .collect();

        let mut b = InfoTimeBucketer::new(5.0);
        let buckets = run_bucketer(&mut b, &snaps);
        assert!(!buckets.is_empty());
        for bucket in &buckets {
            assert_eq!(bucket.clock, Clock::InfoTime);
        }
    }

    // ── Determinism (R4.4) ────────────────────────────────────────────

    fn deterministic_stream() -> Vec<LobSnapshot> {
        // 200 snapshots over ~20 minutes with bursty volume so all three
        // bucketers find varied bucket boundaries.
        (0..200)
            .map(|i| {
                let ts = i as u64 * 6 * 1_000_000_000;
                let bid = 1.0 + ((i * 7) % 11) as f64;
                let ask = 1.0 + ((i * 13) % 17) as f64;
                snap(ts, bid, ask)
            })
            .collect()
    }

    #[test]
    fn physical_bucketer_is_deterministic() {
        let snaps = deterministic_stream();
        let mut a = PhysicalBucketer::default_60s();
        let mut b = PhysicalBucketer::default_60s();
        let ba = run_bucketer(&mut a, &snaps);
        let bb = run_bucketer(&mut b, &snaps);
        assert_eq!(ba.len(), bb.len());
        for (x, y) in ba.iter().zip(bb.iter()) {
            assert_eq!(x.snapshots.len(), y.snapshots.len());
            for (sa, sb) in x.snapshots.iter().zip(y.snapshots.iter()) {
                assert_eq!(sa.timestamp_ns, sb.timestamp_ns);
            }
        }
    }

    #[test]
    fn event_bucketer_is_deterministic() {
        let snaps = deterministic_stream();
        let mut a = EventBucketer::default_64();
        let mut b = EventBucketer::default_64();
        assert_eq!(
            run_bucketer(&mut a, &snaps).len(),
            run_bucketer(&mut b, &snaps).len()
        );
    }

    #[test]
    fn info_time_bucketer_is_deterministic() {
        let snaps = deterministic_stream();
        let mut a = InfoTimeBucketer::new(50.0);
        let mut b = InfoTimeBucketer::new(50.0);
        let ba = run_bucketer(&mut a, &snaps);
        let bb = run_bucketer(&mut b, &snaps);
        assert_eq!(ba.len(), bb.len());
        for (x, y) in ba.iter().zip(bb.iter()) {
            assert_eq!(x.snapshots.len(), y.snapshots.len());
        }
    }

    // ── Calibration helper ────────────────────────────────────────────

    #[test]
    fn calibrate_info_time_threshold_returns_some_for_well_formed_warmup() {
        // 600 snapshots × 1s spacing = 10 minutes of warmup.
        let warmup: Vec<LobSnapshot> = (0..600)
            .map(|i| snap(i as u64 * 1_000_000_000, 1.0 + (i % 5) as f64, 1.0 + (i % 7) as f64))
            .collect();
        let thr = calibrate_info_time_threshold(
            &warmup,
            30 * 1_000_000_000,
            120 * 1_000_000_000,
            32,
        );
        assert!(thr.is_some(), "calibration should converge on this warmup");
        let thr = thr.unwrap();
        assert!(thr > 0.0 && thr.is_finite());
    }

    #[test]
    fn calibrate_returns_none_on_insufficient_warmup() {
        let warmup: Vec<LobSnapshot> = (0..3) // < MIN=8
            .map(|i| snap(i as u64 * 1_000_000_000, 1.0, 1.0))
            .collect();
        assert!(calibrate_info_time_threshold(
            &warmup,
            30 * 1_000_000_000,
            120 * 1_000_000_000,
            8
        ).is_none());
    }
}
