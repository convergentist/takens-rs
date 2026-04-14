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
    let snapshots: Vec<LobSnapshot> = batches
        .iter()
        .filter_map(|b| acc.apply(b))
        .collect();

    Ok(snapshots)
}
