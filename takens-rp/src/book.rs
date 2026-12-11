//! Stage 2 — Book reconstruction.
//!
//! Accumulates a delta stream into a sequence of fully-reconstructed
//! [`LobSnapshot`]s at each tick.

use std::collections::BTreeMap;

use crate::error::Result;
use crate::types::{DeltaBatch, LobSnapshot, Side};

// ── BookAccumulator ─────────────────────────────────────────────────────────

/// Running LOB state that applies delta batches and emits full snapshots.
///
/// Internally maintains a `BTreeMap` per side keyed by level index.
/// A `size == 0.0` delta removes the entry; otherwise it upserts.
pub struct BookAccumulator {
    depth: usize,
    bids: BTreeMap<usize, (f64, f64)>, // level → (price, size)
    asks: BTreeMap<usize, (f64, f64)>,
}

impl BookAccumulator {
    pub fn new(depth: usize) -> Self {
        Self {
            depth,
            bids: BTreeMap::new(),
            asks: BTreeMap::new(),
        }
    }

    /// Apply a single [`DeltaBatch`] and attempt to emit a valid snapshot.
    ///
    /// Returns `None` when the book is not yet usable:
    /// - either side has no entries,
    /// - fewer than `depth` levels on either side, or
    /// - the book is crossed (`best_bid >= best_ask`).
    pub fn apply(&mut self, batch: &DeltaBatch) -> Option<LobSnapshot> {
        for row in &batch.rows {
            let map = match row.side {
                Side::Bid => &mut self.bids,
                Side::Ask => &mut self.asks,
            };

            if row.size == 0.0 {
                map.remove(&row.level);
            } else {
                map.insert(row.level, (row.price, row.size));
            }
        }

        self.try_snapshot(batch.timestamp_ns)
    }

    /// Attempt to produce a depth-truncated, validated snapshot from the
    /// current book state.
    fn try_snapshot(&self, timestamp_ns: u64) -> Option<LobSnapshot> {
        if self.bids.len() < self.depth || self.asks.len() < self.depth {
            return None;
        }

        // Bids: take the first `depth` levels by level index (0 = best),
        // sorted ascending by level → descending by price.
        let mut bids: Vec<(f64, f64)> = self
            .bids
            .iter()
            .take(self.depth)
            .map(|(_, &(p, s))| (p, s))
            .collect();

        // Asks: same — level 0 = best ask (lowest price).
        let mut asks: Vec<(f64, f64)> = self
            .asks
            .iter()
            .take(self.depth)
            .map(|(_, &(p, s))| (p, s))
            .collect();

        // Ensure ordering: bids descending price, asks ascending price.
        bids.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        asks.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

        let best_bid = bids[0].0;
        let best_ask = asks[0].0;

        // Crossed-book guard.
        if best_bid >= best_ask {
            return None;
        }

        let mid = (best_bid + best_ask) / 2.0;

        Some(LobSnapshot {
            timestamp_ns,
            mid,
            bids,
            asks,
        })
    }
}

// ── Convenience function ────────────────────────────────────────────────────

/// Reconstruct the full sequence of valid LOB snapshots from a delta stream.
///
/// Snapshots are emitted only once the book has `depth` levels on both sides
/// and is not crossed.
pub fn reconstruct(batches: &[DeltaBatch], depth: usize) -> Result<Vec<LobSnapshot>> {
    let mut acc = BookAccumulator::new(depth);
    let snapshots: Vec<LobSnapshot> =
        batches.iter().filter_map(|b| acc.apply(b)).collect();

    Ok(snapshots)
}

// ── Full-snapshot input ────────────────────────────────────────────────────

/// Build one snapshot from a batch that carries a *full* book (every level
/// of both sides at one timestamp).
///
/// Unlike [`reconstruct`], no state carries across batches: a fresh book is
/// built per batch, so a level missing from this batch is absent from the
/// snapshot (no stale levels). Rows with `level >= depth` are ignored.
/// Returns `None` when either side has fewer than `depth` levels or the
/// book is crossed.
pub fn snapshot_from_full_batch(batch: &DeltaBatch, depth: usize) -> Option<LobSnapshot> {
    let mut acc = BookAccumulator::new(depth);
    let trimmed = DeltaBatch {
        timestamp_ns: batch.timestamp_ns,
        rows: batch
            .rows
            .iter()
            .filter(|r| r.level < depth && r.size > 0.0)
            .cloned()
            .collect(),
    };
    acc.apply(&trimmed)
}

/// Drop consecutive snapshots whose bid and ask ladders (price and size)
/// are identical to the previous kept snapshot. Applied before bucketing,
/// so the event clock counts distinct book states. Returns the kept
/// snapshots and the number dropped.
pub fn dedup_consecutive(snapshots: Vec<LobSnapshot>) -> (Vec<LobSnapshot>, usize) {
    let mut out: Vec<LobSnapshot> = Vec::with_capacity(snapshots.len());
    let mut dropped = 0usize;
    for s in snapshots {
        if let Some(prev) = out.last() {
            if prev.bids == s.bids && prev.asks == s.asks {
                dropped += 1;
                continue;
            }
        }
        out.push(s);
    }
    (out, dropped)
}

// ── Tests ──────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{DeltaBatch, DeltaRow, Side};

    /// Helper: build a DeltaBatch setting all levels for both sides at once.
    /// `bids` and `asks` are slices of (level, price, size).
    fn make_batch(
        ts: u64,
        bids: &[(usize, f64, f64)],
        asks: &[(usize, f64, f64)],
    ) -> DeltaBatch {
        let mut rows = Vec::new();
        for &(lvl, price, size) in bids {
            rows.push(DeltaRow {
                timestamp_ns: ts,
                side: Side::Bid,
                level: lvl,
                price,
                size,
            });
        }
        for &(lvl, price, size) in asks {
            rows.push(DeltaRow {
                timestamp_ns: ts,
                side: Side::Ask,
                level: lvl,
                price,
                size,
            });
        }
        DeltaBatch {
            timestamp_ns: ts,
            rows,
        }
    }

    /// Build a minimal valid book with depth=2 on each side.
    fn valid_book_batch(ts: u64) -> DeltaBatch {
        make_batch(
            ts,
            &[(0, 100.0, 10.0), (1, 99.0, 5.0)],
            &[(0, 101.0, 8.0), (1, 102.0, 6.0)],
        )
    }

    #[test]
    fn reconstruct_empty_input() {
        let snaps = reconstruct(&[], 2).unwrap();
        assert!(snaps.is_empty());
    }

    #[test]
    fn insufficient_depth_returns_none() {
        // Only 1 level per side, but depth=2 required
        let batch = make_batch(1, &[(0, 100.0, 10.0)], &[(0, 101.0, 8.0)]);
        let mut acc = BookAccumulator::new(2);
        assert!(acc.apply(&batch).is_none());
    }

    #[test]
    fn valid_book_emits_snapshot() {
        let batch = valid_book_batch(1);
        let mut acc = BookAccumulator::new(2);
        let snap = acc.apply(&batch);
        assert!(snap.is_some());

        let snap = snap.unwrap();
        assert_eq!(snap.timestamp_ns, 1);
        assert_eq!(snap.bids.len(), 2);
        assert_eq!(snap.asks.len(), 2);
    }

    #[test]
    fn mid_price_calculation() {
        let batch = valid_book_batch(1);
        let mut acc = BookAccumulator::new(2);
        let snap = acc.apply(&batch).unwrap();
        // best_bid=100, best_ask=101 → mid=100.5
        assert!((snap.mid - 100.5).abs() < f64::EPSILON);
    }

    #[test]
    fn bids_sorted_descending() {
        let batch = valid_book_batch(1);
        let mut acc = BookAccumulator::new(2);
        let snap = acc.apply(&batch).unwrap();
        // bids[0] should be best bid (highest price)
        assert!(snap.bids[0].0 >= snap.bids[1].0);
    }

    #[test]
    fn asks_sorted_ascending() {
        let batch = valid_book_batch(1);
        let mut acc = BookAccumulator::new(2);
        let snap = acc.apply(&batch).unwrap();
        // asks[0] should be best ask (lowest price)
        assert!(snap.asks[0].0 <= snap.asks[1].0);
    }

    #[test]
    fn crossed_book_returns_none() {
        // best_bid=102 >= best_ask=101 → crossed
        let batch = make_batch(
            1,
            &[(0, 102.0, 10.0), (1, 101.5, 5.0)],
            &[(0, 101.0, 8.0), (1, 103.0, 6.0)],
        );
        let mut acc = BookAccumulator::new(2);
        assert!(acc.apply(&batch).is_none());
    }

    #[test]
    fn locked_book_returns_none() {
        // best_bid == best_ask → locked (still crossed guard: >=)
        let batch = make_batch(
            1,
            &[(0, 100.0, 10.0), (1, 99.0, 5.0)],
            &[(0, 100.0, 8.0), (1, 101.0, 6.0)],
        );
        let mut acc = BookAccumulator::new(2);
        assert!(acc.apply(&batch).is_none());
    }

    #[test]
    fn level_removal_via_zero_size() {
        let mut acc = BookAccumulator::new(2);

        // First build a valid book with 3 bid levels
        let batch1 = make_batch(
            1,
            &[(0, 100.0, 10.0), (1, 99.0, 5.0), (2, 98.0, 3.0)],
            &[(0, 101.0, 8.0), (1, 102.0, 6.0)],
        );
        assert!(acc.apply(&batch1).is_some());

        // Remove level 0 bid (size=0) → now only levels 1,2 remain → still valid
        let batch2 = make_batch(2, &[(0, 100.0, 0.0)], &[]);
        let snap = acc.apply(&batch2);
        assert!(snap.is_some());
        // After removal: bids from levels 1 (99.0) and 2 (98.0)
        let s = snap.unwrap();
        assert!((s.bids[0].0 - 99.0).abs() < f64::EPSILON);
    }

    #[test]
    fn level_removal_causes_insufficient_depth() {
        let mut acc = BookAccumulator::new(2);

        // Exactly 2 levels per side
        let batch1 = valid_book_batch(1);
        assert!(acc.apply(&batch1).is_some());

        // Remove one bid level → only 1 left → insufficient
        let batch2 = make_batch(2, &[(1, 99.0, 0.0)], &[]);
        assert!(acc.apply(&batch2).is_none());
    }

    #[test]
    fn accumulator_updates_existing_levels() {
        let mut acc = BookAccumulator::new(2);

        let batch1 = valid_book_batch(1);
        acc.apply(&batch1);

        // Update bid level 0 price
        let batch2 = make_batch(2, &[(0, 100.5, 15.0)], &[]);
        let snap = acc.apply(&batch2).unwrap();
        // best bid should now be 100.5
        assert!((snap.bids[0].0 - 100.5).abs() < f64::EPSILON);
    }

    #[test]
    fn reconstruct_multiple_batches() {
        let batches = vec![
            valid_book_batch(1),
            make_batch(2, &[(0, 100.2, 12.0)], &[]), // update
            make_batch(3, &[(0, 100.3, 11.0)], &[]), // update
        ];
        let snaps = reconstruct(&batches, 2).unwrap();
        assert_eq!(snaps.len(), 3);
        assert_eq!(snaps[0].timestamp_ns, 1);
        assert_eq!(snaps[1].timestamp_ns, 2);
        assert_eq!(snaps[2].timestamp_ns, 3);
    }

    #[test]
    fn reconstruct_skips_invalid_ticks() {
        let batches = vec![
            // ts=1: only bids, no asks → skip
            make_batch(1, &[(0, 100.0, 10.0), (1, 99.0, 5.0)], &[]),
            // ts=2: full valid book
            valid_book_batch(2),
        ];
        let snaps = reconstruct(&batches, 2).unwrap();
        assert_eq!(snaps.len(), 1);
        assert_eq!(snaps[0].timestamp_ns, 2);
    }

    #[test]
    fn depth_truncation() {
        // Provide 4 levels per side, depth=2 → only top 2 used
        let batch = make_batch(
            1,
            &[
                (0, 100.0, 10.0),
                (1, 99.0, 5.0),
                (2, 98.0, 3.0),
                (3, 97.0, 1.0),
            ],
            &[
                (0, 101.0, 8.0),
                (1, 102.0, 6.0),
                (2, 103.0, 4.0),
                (3, 104.0, 2.0),
            ],
        );
        let mut acc = BookAccumulator::new(2);
        let snap = acc.apply(&batch).unwrap();
        assert_eq!(snap.bids.len(), 2);
        assert_eq!(snap.asks.len(), 2);
    }

    #[test]
    fn full_batch_has_no_stale_levels() {
        let b1 = make_batch(
            1,
            &[(0, 99.0, 1.0), (1, 98.0, 1.0)],
            &[(0, 101.0, 1.0), (1, 102.0, 1.0)],
        );
        // Second batch omits bid level 1: a full-snapshot build must not
        // carry it over, so depth 2 is not reached on the bid side.
        let b2 = make_batch(2, &[(0, 99.0, 2.0)], &[(0, 101.0, 1.0), (1, 102.0, 1.0)]);
        assert!(snapshot_from_full_batch(&b1, 2).is_some());
        assert!(snapshot_from_full_batch(&b2, 2).is_none());
    }

    #[test]
    fn full_batch_ignores_levels_beyond_depth() {
        let b = make_batch(
            1,
            &[(0, 99.0, 1.0), (1, 98.0, 1.0), (2, 97.0, 1.0)],
            &[(0, 101.0, 1.0), (1, 102.0, 1.0), (2, 103.0, 1.0)],
        );
        let s = snapshot_from_full_batch(&b, 2).unwrap();
        assert_eq!(s.bids.len(), 2);
        assert_eq!(s.asks.len(), 2);
    }

    #[test]
    fn dedup_drops_only_consecutive_identical_books() {
        let a = make_batch(1, &[(0, 99.0, 1.0)], &[(0, 101.0, 1.0)]);
        let a2 = make_batch(2, &[(0, 99.0, 1.0)], &[(0, 101.0, 1.0)]);
        let b = make_batch(3, &[(0, 99.0, 2.0)], &[(0, 101.0, 1.0)]);
        let a3 = make_batch(4, &[(0, 99.0, 1.0)], &[(0, 101.0, 1.0)]);
        let snaps: Vec<LobSnapshot> = [a, a2, b, a3]
            .iter()
            .map(|x| snapshot_from_full_batch(x, 1).unwrap())
            .collect();
        let (kept, dropped) = dedup_consecutive(snaps);
        assert_eq!(dropped, 1);
        let ts: Vec<u64> = kept.iter().map(|s| s.timestamp_ns).collect();
        assert_eq!(ts, vec![1, 3, 4]);
    }
}
