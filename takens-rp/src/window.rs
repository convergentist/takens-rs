//! Parquet-window machinery.
//!
//! Locked Stage-1 design (`engineering_proposal.md` Part I + R4.1):
//!
//! - The upstream parquet files are written in **60-minute physical-time
//!   windows**. Buckets must never cross a window boundary; if a bucket
//!   would extend past one, it is closed early with the
//!   [`WindowMarker::Boundary`] event flagged so the downstream consumer
//!   can mark `truncated_at_window_boundary: true`.
//! - For every window we capture and persist a [`WindowBaseline`] —
//!   `(total_bid_vol_first, total_ask_vol_first)` from the *first valid*
//!   snapshot. This baseline is the denominator for the volume-subspace
//!   normalization in [`crate::represent::vectorize_with_baseline`]
//!   (Layer-2 edge case #3).
//! - If the first valid snapshot of a window has zero total volume on
//!   either side, the entire window is dropped (Layer-2 edge case #1):
//!   `WindowBaseline::from_snapshot` returns `None` in that case.

use crate::represent::VolumeBaseline;
use crate::types::{DeltaBatch, LobSnapshot};

// ── Locked constants ───────────────────────────────────────────────────────

/// Width of one parquet window in nanoseconds (60 minutes).
///
/// Pinned by `engineering_proposal.md` Part I — every parquet file in the
/// production pipeline is sliced on this cadence. Bucketers must close
/// early at every multiple of `WINDOW_NS` from epoch.
pub const WINDOW_NS: u64 = 60 * 60 * 1_000_000_000;

// ── Window identity ────────────────────────────────────────────────────────

/// Integer identifier of a parquet window: `floor(timestamp_ns / WINDOW_NS)`.
///
/// Two snapshots belong to the same window iff their `WindowId`s are equal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WindowId(pub u64);

impl WindowId {
    /// Compute the window ID for a given epoch-nanosecond timestamp.
    #[inline]
    pub fn from_timestamp_ns(ts_ns: u64) -> Self {
        Self(ts_ns / WINDOW_NS)
    }

    /// Inclusive lower bound of the window in epoch nanoseconds.
    #[inline]
    pub fn start_ns(&self) -> u64 {
        self.0 * WINDOW_NS
    }

    /// Exclusive upper bound of the window in epoch nanoseconds.
    #[inline]
    pub fn end_ns(&self) -> u64 {
        // Saturating: avoid wrap on the (impossible) far future.
        self.start_ns().saturating_add(WINDOW_NS)
    }

    /// `true` if `ts_ns` falls inside this window.
    #[inline]
    pub fn contains(&self, ts_ns: u64) -> bool {
        ts_ns >= self.start_ns() && ts_ns < self.end_ns()
    }
}

// ── Per-window baseline ────────────────────────────────────────────────────

/// Per-window state captured at window open and persisted alongside the
/// bucketed snapshot streams.
#[derive(Debug, Clone, Copy)]
pub struct WindowBaseline {
    pub window: WindowId,
    pub baseline: VolumeBaseline,
    /// Timestamp of the snapshot used to seed the baseline (typically the
    /// first valid snapshot of the window).
    pub captured_at_ns: u64,
}

impl WindowBaseline {
    /// Build a baseline from the first snapshot of a window. Returns
    /// `None` if either side has zero total volume — the caller must
    /// then drop the entire window (Layer-2 edge case #1).
    pub fn from_first_snapshot(snap: &LobSnapshot) -> Option<Self> {
        let baseline = VolumeBaseline::from_snapshot(snap)?;
        Some(Self {
            window: WindowId::from_timestamp_ns(snap.timestamp_ns),
            baseline,
            captured_at_ns: snap.timestamp_ns,
        })
    }
}

// ── Boundary detection ─────────────────────────────────────────────────────

/// Stream marker emitted alongside [`DeltaBatch`]es to signal window edges.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowMarker {
    /// Normal batch — same window as the previous batch.
    Same,
    /// First batch of a brand-new window (open). The `WindowId` is the
    /// new window; consumers should close the previous bucket and start
    /// a fresh one.
    Open(WindowId),
    /// Boundary crossed — the *previous* batch was the last one in
    /// window `prev` and the next one begins window `next = prev + 1`.
    /// Functionally equivalent to `Open(next)` but lets consumers
    /// distinguish "first ever batch" from "rolled over".
    Boundary { prev: WindowId, next: WindowId },
}

/// Stateful detector that tags each timestamp with its [`WindowMarker`].
///
/// Determinism: feeding the same input stream twice produces the same
/// marker sequence (R4.4). The detector holds only the last-seen
/// `WindowId` and is therefore trivially reproducible.
#[derive(Debug, Default, Clone, Copy)]
pub struct WindowBoundaryDetector {
    last_window: Option<WindowId>,
}

impl WindowBoundaryDetector {
    pub fn new() -> Self {
        Self { last_window: None }
    }

    /// Inspect a timestamp and return the appropriate marker, advancing
    /// internal state.
    pub fn observe(&mut self, ts_ns: u64) -> WindowMarker {
        let cur = WindowId::from_timestamp_ns(ts_ns);
        match self.last_window {
            None => {
                self.last_window = Some(cur);
                WindowMarker::Open(cur)
            }
            Some(prev) if prev == cur => WindowMarker::Same,
            Some(prev) => {
                self.last_window = Some(cur);
                WindowMarker::Boundary { prev, next: cur }
            }
        }
    }

    /// Most recent observed window, if any.
    pub fn current(&self) -> Option<WindowId> {
        self.last_window
    }
}

// ── Helpers ────────────────────────────────────────────────────────────────

/// Annotate a slice of [`DeltaBatch`]es with their window markers in a
/// single pass. Useful for downstream pipelines that want to consume an
/// `(WindowMarker, &DeltaBatch)` stream without owning the detector.
pub fn annotate_batches(batches: &[DeltaBatch]) -> Vec<(WindowMarker, &DeltaBatch)> {
    let mut det = WindowBoundaryDetector::new();
    batches
        .iter()
        .map(|b| (det.observe(b.timestamp_ns), b))
        .collect()
}

// ── Tests ──────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{DeltaRow, Side};

    fn batch(ts: u64) -> DeltaBatch {
        DeltaBatch {
            timestamp_ns: ts,
            rows: vec![DeltaRow {
                timestamp_ns: ts,
                side: Side::Bid,
                level: 0,
                price: 100.0,
                size: 1.0,
            }],
        }
    }

    fn snap(ts: u64, bids: &[(f64, f64)], asks: &[(f64, f64)]) -> LobSnapshot {
        LobSnapshot {
            timestamp_ns: ts,
            mid: 100.5,
            bids: bids.to_vec(),
            asks: asks.to_vec(),
        }
    }

    // ── WindowId ──────────────────────────────────────────────────────

    #[test]
    fn window_ns_constant_is_one_hour() {
        assert_eq!(WINDOW_NS, 3_600_000_000_000);
    }

    #[test]
    fn window_id_from_timestamp() {
        assert_eq!(WindowId::from_timestamp_ns(0), WindowId(0));
        assert_eq!(WindowId::from_timestamp_ns(WINDOW_NS - 1), WindowId(0));
        assert_eq!(WindowId::from_timestamp_ns(WINDOW_NS), WindowId(1));
        assert_eq!(WindowId::from_timestamp_ns(2 * WINDOW_NS + 7), WindowId(2));
    }

    #[test]
    fn window_id_bounds() {
        let w = WindowId(3);
        assert_eq!(w.start_ns(), 3 * WINDOW_NS);
        assert_eq!(w.end_ns(), 4 * WINDOW_NS);
        assert!(w.contains(3 * WINDOW_NS));
        assert!(w.contains(4 * WINDOW_NS - 1));
        assert!(!w.contains(4 * WINDOW_NS));
        assert!(!w.contains(3 * WINDOW_NS - 1));
    }

    // ── WindowBoundaryDetector ────────────────────────────────────────

    #[test]
    fn detector_first_observation_is_open() {
        let mut d = WindowBoundaryDetector::new();
        let m = d.observe(123);
        assert_eq!(m, WindowMarker::Open(WindowId(0)));
        assert_eq!(d.current(), Some(WindowId(0)));
    }

    #[test]
    fn detector_same_window_is_same() {
        let mut d = WindowBoundaryDetector::new();
        let _ = d.observe(0);
        let m = d.observe(WINDOW_NS - 1);
        assert_eq!(m, WindowMarker::Same);
    }

    #[test]
    fn detector_crossing_emits_boundary() {
        let mut d = WindowBoundaryDetector::new();
        let _ = d.observe(0);
        let _ = d.observe(100);
        let m = d.observe(WINDOW_NS);
        assert_eq!(
            m,
            WindowMarker::Boundary {
                prev: WindowId(0),
                next: WindowId(1)
            }
        );
    }

    #[test]
    fn detector_skip_two_windows_emits_one_boundary() {
        // Even if the stream "jumps" several windows in one tick we only
        // emit one Boundary marker; the consumer can compute the gap
        // from prev → next.
        let mut d = WindowBoundaryDetector::new();
        let _ = d.observe(0);
        let m = d.observe(3 * WINDOW_NS + 5);
        assert_eq!(
            m,
            WindowMarker::Boundary {
                prev: WindowId(0),
                next: WindowId(3)
            }
        );
    }

    #[test]
    fn annotate_batches_synthetic_70min_stream_splits_at_60min() {
        // R4.1 pilot: feed a synthetic 70-minute stream that splits
        // cleanly at 60 minutes. Expect exactly one Boundary marker
        // at the 60-minute mark.
        let batches = vec![
            batch(0),
            batch(30 * 60 * 1_000_000_000),     // t = 30 min, same window
            batch(WINDOW_NS - 1),               // t = ~60min - 1ns, same window
            batch(WINDOW_NS),                   // t = 60 min EXACT, new window
            batch(WINDOW_NS + 5 * 60 * 1_000_000_000), // t = 65 min
            batch(WINDOW_NS + 10 * 60 * 1_000_000_000),// t = 70 min
        ];

        let annotated = annotate_batches(&batches);

        assert_eq!(annotated[0].0, WindowMarker::Open(WindowId(0)));
        assert_eq!(annotated[1].0, WindowMarker::Same);
        assert_eq!(annotated[2].0, WindowMarker::Same);
        assert_eq!(
            annotated[3].0,
            WindowMarker::Boundary {
                prev: WindowId(0),
                next: WindowId(1),
            },
            "expected 60-minute boundary between batch 2 and batch 3"
        );
        assert_eq!(annotated[4].0, WindowMarker::Same);
        assert_eq!(annotated[5].0, WindowMarker::Same);
    }

    // ── WindowBaseline ────────────────────────────────────────────────

    #[test]
    fn baseline_drops_window_on_zero_first_snapshot() {
        // Layer-2 edge case #1: zero-volume first snapshot drops the
        // window. WindowBaseline::from_first_snapshot returns None.
        let s = snap(
            42,
            &[(99.0, 0.0), (98.0, 0.0)],   // bid total = 0
            &[(101.0, 1.0), (102.0, 2.0)],
        );
        assert!(WindowBaseline::from_first_snapshot(&s).is_none());
    }

    #[test]
    fn baseline_records_first_lob_totals() {
        // Layer-2 edge case #3: baseline = first-LOB total volumes.
        let s = snap(
            WINDOW_NS + 1234,
            &[(99.0, 4.0), (98.0, 6.0)], // bid sum = 10
            &[(101.0, 1.0), (102.0, 1.0)], // ask sum = 2
        );
        let wb = WindowBaseline::from_first_snapshot(&s).unwrap();
        assert_eq!(wb.window, WindowId(1));
        assert_eq!(wb.captured_at_ns, WINDOW_NS + 1234);
        assert!((wb.baseline.total_bid_vol_first - 10.0).abs() < 1e-12);
        assert!((wb.baseline.total_ask_vol_first - 2.0).abs() < 1e-12);
    }
}
