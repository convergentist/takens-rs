//! Stage 3 — Relative vectorization with dual subspaces.
//!
//! Converts each [`LobSnapshot`] into a [`LobVector`] with two separated
//! component vectors:
//!
//! - **price**: relative distance from mid-price in basis points.
//! - **volume**: each level's size as a fraction of total visible depth.
//!
//! Both vectors are `2k`-dimensional (`k` bid + `k` ask).

use nalgebra::DVector;

use crate::error::{PipelineError, Result};
use crate::types::{LobSnapshot, LobVector};

/// Convert a sequence of snapshots into their dual-subspace vector
/// representations.
///
/// Each snapshot must have exactly `k` levels per side (as guaranteed by
/// [`crate::book::reconstruct`]).
pub fn vectorize(snapshots: &[LobSnapshot]) -> Result<Vec<LobVector>> {
    if snapshots.is_empty() {
        return Err(PipelineError::Represent("no snapshots to vectorize".into()));
    }

    let k = snapshots[0].bids.len();
    let dim = 2 * k; // k bids + k asks

    let mut vectors = Vec::with_capacity(snapshots.len());

    for snap in snapshots {
        if snap.bids.len() != k || snap.asks.len() != k {
            return Err(PipelineError::Represent(format!(
                "inconsistent depth at ts={}: expected {k} levels per side, \
                 got bids={} asks={}",
                snap.timestamp_ns,
                snap.bids.len(),
                snap.asks.len(),
            )));
        }

        let mid = snap.mid;
        if mid == 0.0 {
            return Err(PipelineError::Represent(format!(
                "zero mid-price at ts={}",
                snap.timestamp_ns
            )));
        }

        // ── Price subspace: relative distance in basis points ───────────
        let mut price_data = Vec::with_capacity(dim);

        // Bid prices: (price - mid) / mid × 10_000  →  negative bps
        for &(p, _) in &snap.bids {
            price_data.push((p - mid) / mid * 10_000.0);
        }
        // Ask prices: positive bps
        for &(p, _) in &snap.asks {
            price_data.push((p - mid) / mid * 10_000.0);
        }

        // ── Volume subspace: fraction of total visible depth ────────────
        let total_volume: f64 = snap
            .bids
            .iter()
            .chain(snap.asks.iter())
            .map(|&(_, s)| s)
            .sum();

        let mut volume_data = Vec::with_capacity(dim);

        if total_volume > 0.0 {
            let inv = 1.0 / total_volume;
            for &(_, s) in &snap.bids {
                volume_data.push(s * inv);
            }
            for &(_, s) in &snap.asks {
                volume_data.push(s * inv);
            }
        } else {
            // Degenerate: all volumes zero — uniform distribution.
            let uniform = 1.0 / dim as f64;
            volume_data.resize(dim, uniform);
        }

        vectors.push(LobVector {
            timestamp_ns: snap.timestamp_ns,
            price: DVector::from_vec(price_data),
            volume: DVector::from_vec(volume_data),
        });
    }

    Ok(vectors)
}
