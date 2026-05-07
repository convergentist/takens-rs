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

// ── Tests ──────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::LobSnapshot;

    /// Helper: build a symmetric snapshot with k levels per side.
    fn make_snap(
        ts: u64,
        mid: f64,
        bids: &[(f64, f64)],
        asks: &[(f64, f64)],
    ) -> LobSnapshot {
        LobSnapshot {
            timestamp_ns: ts,
            mid,
            bids: bids.to_vec(),
            asks: asks.to_vec(),
        }
    }

    fn simple_snap() -> LobSnapshot {
        // mid = 100.5, depth=2
        // bids: (100, 10), (99, 5)  → price bps: (100-100.5)/100.5*10000, (99-100.5)/100.5*10000
        // asks: (101, 8), (102, 6)
        make_snap(
            1,
            100.5,
            &[(100.0, 10.0), (99.0, 5.0)],
            &[(101.0, 8.0), (102.0, 6.0)],
        )
    }

    #[test]
    fn vectorize_empty_returns_error() {
        let err = vectorize(&[]).unwrap_err();
        assert!(matches!(err, PipelineError::Represent(_)));
    }

    #[test]
    fn vectorize_single_snapshot() {
        let snap = simple_snap();
        let vecs = vectorize(&[snap]).unwrap();
        assert_eq!(vecs.len(), 1);
        assert_eq!(vecs[0].price.len(), 4); // 2k = 4
        assert_eq!(vecs[0].volume.len(), 4);
    }

    #[test]
    fn price_subspace_bid_negative_ask_positive() {
        let snap = simple_snap();
        let vecs = vectorize(&[snap]).unwrap();
        let p = &vecs[0].price;
        // k=2: indices 0,1 are bids (below mid → negative), 2,3 are asks (above mid → positive)
        assert!(p[0] < 0.0, "bid[0] bps should be negative");
        assert!(p[1] < 0.0, "bid[1] bps should be negative");
        assert!(p[2] > 0.0, "ask[0] bps should be positive");
        assert!(p[3] > 0.0, "ask[1] bps should be positive");
    }

    #[test]
    fn price_subspace_bps_calculation() {
        let snap = make_snap(
            1,
            100.0,
            &[(99.0, 1.0)],
            &[(101.0, 1.0)],
        );
        let vecs = vectorize(&[snap]).unwrap();
        let p = &vecs[0].price;
        // bid: (99 - 100) / 100 * 10000 = -100 bps
        assert!((p[0] - (-100.0)).abs() < 1e-10);
        // ask: (101 - 100) / 100 * 10000 = +100 bps
        assert!((p[1] - 100.0).abs() < 1e-10);
    }

    #[test]
    fn volume_subspace_sums_to_one() {
        let snap = simple_snap();
        let vecs = vectorize(&[snap]).unwrap();
        let v = &vecs[0].volume;
        let sum: f64 = v.iter().sum();
        assert!((sum - 1.0).abs() < 1e-10, "volume fractions must sum to 1, got {sum}");
    }

    #[test]
    fn volume_subspace_fractions() {
        // total volume = 10 + 5 + 8 + 6 = 29
        let snap = simple_snap();
        let vecs = vectorize(&[snap]).unwrap();
        let v = &vecs[0].volume;
        assert!((v[0] - 10.0 / 29.0).abs() < 1e-10);
        assert!((v[1] - 5.0 / 29.0).abs() < 1e-10);
        assert!((v[2] - 8.0 / 29.0).abs() < 1e-10);
        assert!((v[3] - 6.0 / 29.0).abs() < 1e-10);
    }

    #[test]
    fn zero_volume_uniform_fallback() {
        let snap = make_snap(
            1,
            100.0,
            &[(99.0, 0.0), (98.0, 0.0)],
            &[(101.0, 0.0), (102.0, 0.0)],
        );
        let vecs = vectorize(&[snap]).unwrap();
        let v = &vecs[0].volume;
        let expected = 1.0 / 4.0; // 2k = 4
        for i in 0..4 {
            assert!((v[i] - expected).abs() < 1e-10, "index {i}");
        }
    }

    #[test]
    fn zero_mid_price_returns_error() {
        let snap = make_snap(1, 0.0, &[(0.0, 1.0)], &[(1.0, 1.0)]);
        let err = vectorize(&[snap]).unwrap_err();
        assert!(matches!(err, PipelineError::Represent(_)));
        let msg = format!("{err}");
        assert!(msg.contains("zero mid-price"));
    }

    #[test]
    fn inconsistent_depth_returns_error() {
        let snaps = vec![
            make_snap(1, 100.0, &[(99.0, 1.0), (98.0, 1.0)], &[(101.0, 1.0), (102.0, 1.0)]),
            make_snap(2, 100.0, &[(99.0, 1.0)], &[(101.0, 1.0)]), // k=1 vs k=2
        ];
        let err = vectorize(&snaps).unwrap_err();
        assert!(matches!(err, PipelineError::Represent(_)));
        let msg = format!("{err}");
        assert!(msg.contains("inconsistent depth"));
    }

    #[test]
    fn vectorize_preserves_timestamps() {
        let snaps = vec![
            make_snap(10, 100.0, &[(99.0, 1.0)], &[(101.0, 1.0)]),
            make_snap(20, 100.0, &[(99.0, 2.0)], &[(101.0, 2.0)]),
        ];
        let vecs = vectorize(&snaps).unwrap();
        assert_eq!(vecs[0].timestamp_ns, 10);
        assert_eq!(vecs[1].timestamp_ns, 20);
    }

    #[test]
    fn vectorize_dimensionality() {
        // k=3 → 2k=6
        let snap = make_snap(
            1,
            100.0,
            &[(99.0, 1.0), (98.0, 1.0), (97.0, 1.0)],
            &[(101.0, 1.0), (102.0, 1.0), (103.0, 1.0)],
        );
        let vecs = vectorize(&[snap]).unwrap();
        assert_eq!(vecs[0].price.len(), 6);
        assert_eq!(vecs[0].volume.len(), 6);
    }
}
