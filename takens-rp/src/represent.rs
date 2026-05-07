//! Stage 3 — Relative vectorization with dual subspaces.
//!
//! Converts each [`LobSnapshot`] into a [`LobVector`] with two separated
//! component vectors:
//!
//! - **price**: relative distance from mid-price in basis points.
//! - **volume**: each level's size as a fraction of total visible depth.
//!
//! Both vectors are `2k`-dimensional (`k` bid + `k` ask).
//!
//! ## Locked design decisions (`engineering_proposal.md` Part I)
//!
//! - **`K_BINS_PER_SIDE` = 25** — pinned in this module as the canonical
//!   default for the production pipeline (state vector `x_t ∈ ℝ^50`).
//!   Earlier versions used `K = 20`; the flip is part of Stage 1.
//! - **10-bps spacing** — the production representation places the K bins
//!   on a fixed basis-points grid (5–250 bps from the mid for K=25).
//!   The current implementation still consumes `k` LOB *levels*; the
//!   bin-grid refactor is tracked as a follow-on but the constant is
//!   already locked so downstream code can depend on `ℝ^50`.
//! - **Layer-2 edge cases (locked):**
//!     1. *Zero-volume first snapshot drops the window* — enforced by the
//!        bucketer / window machinery (`crate::window`); see
//!        [`vectorize_with_baseline`] for the consumer-side handling.
//!     2. *Exact-best price (`bps_offset == 0`) credits to bin 0* — the
//!        binning helper [`price_to_bin`] applies a closed lower bound
//!        and an open upper bound: `bin = floor(|bps| / BPS_PER_BIN)`,
//!        so a level sitting *exactly* at the mid (offset 0) goes to
//!        bin 0.
//!     3. *Volume-scaling denominator is total side volume of the first
//!        LOB* — implemented by [`vectorize_with_baseline`], which
//!        normalizes every snapshot in a window against the bid/ask
//!        side totals captured at window open. This avoids per-snapshot
//!        rescaling that would alias liquidity events into the
//!        recurrence structure.

use nalgebra::DVector;

use crate::error::{PipelineError, Result};
use crate::types::{LobSnapshot, LobVector};

// ── Locked Part-I constants ────────────────────────────────────────────────

/// Number of price bins per side (locked Stage-1 decision). The state
/// vector dimensionality is `2 * K_BINS_PER_SIDE = 50`.
///
/// Flipped from `20` to `25` per `engineering_proposal.md` Part I.
pub const K_BINS_PER_SIDE: usize = 25;

/// Basis-points width of a single price bin in the locked production
/// representation. Bin `i` covers the half-open interval
/// `[i * BPS_PER_BIN, (i + 1) * BPS_PER_BIN)` measured from the mid.
pub const BPS_PER_BIN: f64 = 10.0;

/// State-vector dimensionality (`2 * K_BINS_PER_SIDE`).
pub const STATE_DIM: usize = 2 * K_BINS_PER_SIDE;

/// Map a basis-points offset from the mid to a bin index. Bin 0 covers
/// `[0, BPS_PER_BIN)` so a level priced exactly at the mid (`bps == 0`)
/// is credited to bin 0 (Layer-2 edge case #2).
///
/// Returns `None` when the level is further than `K_BINS_PER_SIDE` bins
/// from the mid (out-of-range; the caller decides whether to clamp,
/// drop, or treat as an error).
#[inline]
pub fn price_to_bin(bps_offset_abs: f64) -> Option<usize> {
    if bps_offset_abs.is_sign_negative() || !bps_offset_abs.is_finite() {
        return None;
    }
    let bin = (bps_offset_abs / BPS_PER_BIN).floor() as usize;
    if bin < K_BINS_PER_SIDE { Some(bin) } else { None }
}

/// Per-window baseline volumes (Layer-2 edge case #3). Captured from the
/// *first* valid snapshot of a window and reused as the denominator for
/// every later snapshot in that window.
#[derive(Debug, Clone, Copy)]
pub struct VolumeBaseline {
    pub total_bid_vol_first: f64,
    pub total_ask_vol_first: f64,
}

impl VolumeBaseline {
    /// Build a baseline from the bid/ask side totals of a snapshot.
    ///
    /// Returns `None` when *either* side has zero total volume — this
    /// signals the caller that the window must be dropped (Layer-2 edge
    /// case #1).
    pub fn from_snapshot(snap: &LobSnapshot) -> Option<Self> {
        let total_bid: f64 = snap.bids.iter().map(|&(_, s)| s).sum();
        let total_ask: f64 = snap.asks.iter().map(|&(_, s)| s).sum();
        if total_bid <= 0.0 || total_ask <= 0.0 {
            return None;
        }
        Some(Self {
            total_bid_vol_first: total_bid,
            total_ask_vol_first: total_ask,
        })
    }
}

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

/// Variant of [`vectorize`] that uses a fixed [`VolumeBaseline`] for the
/// volume-subspace denominator rather than per-snapshot side totals.
///
/// This is the Stage-1-locked behaviour (Layer-2 edge case #3): every
/// snapshot in a window is normalized against the bid/ask side totals
/// captured at window open. Liquidity events therefore *show up* in the
/// volume subspace (rather than being aliased away by per-snapshot
/// renormalization).
pub fn vectorize_with_baseline(
    snapshots: &[LobSnapshot],
    baseline: VolumeBaseline,
) -> Result<Vec<LobVector>> {
    if snapshots.is_empty() {
        return Err(PipelineError::Represent("no snapshots to vectorize".into()));
    }

    let k = snapshots[0].bids.len();
    let dim = 2 * k;

    let inv_bid = 1.0 / baseline.total_bid_vol_first;
    let inv_ask = 1.0 / baseline.total_ask_vol_first;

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

        // Price subspace: relative bps offset from the mid.
        let mut price_data = Vec::with_capacity(dim);
        for &(p, _) in &snap.bids {
            price_data.push((p - mid) / mid * 10_000.0);
        }
        for &(p, _) in &snap.asks {
            price_data.push((p - mid) / mid * 10_000.0);
        }

        // Volume subspace: per-side fraction of the *first-LOB* totals.
        let mut volume_data = Vec::with_capacity(dim);
        for &(_, s) in &snap.bids {
            volume_data.push(s * inv_bid);
        }
        for &(_, s) in &snap.asks {
            volume_data.push(s * inv_ask);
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

    // ── Part-I locked Stage-1 decisions ────────────────────────────────

    #[test]
    fn k_bins_per_side_is_locked_at_25() {
        // engineering_proposal.md Part I: K = 25 bins per side, x_t ∈ ℝ^50
        assert_eq!(K_BINS_PER_SIDE, 25);
        assert_eq!(STATE_DIM, 50);
        assert!((BPS_PER_BIN - 10.0).abs() < f64::EPSILON);
    }

    #[test]
    fn rp_config_default_depth_matches_k_bins_per_side() {
        // RpConfig::default().depth should track the K_BINS_PER_SIDE flip.
        use crate::types::RpConfig;
        let cfg = RpConfig::default();
        assert_eq!(cfg.depth, K_BINS_PER_SIDE);
    }

    // ── Layer-2 edge case #2: exact-best price (bps_offset == 0) → bin 0

    #[test]
    fn price_to_bin_exact_mid_is_bin_zero() {
        // A level priced exactly at the mid (offset 0) goes to bin 0.
        assert_eq!(price_to_bin(0.0), Some(0));
    }

    #[test]
    fn price_to_bin_open_upper_bound() {
        // Bin 0 covers [0, 10) bps; a level at 10 bps falls into bin 1.
        assert_eq!(price_to_bin(0.0), Some(0));
        assert_eq!(price_to_bin(9.999), Some(0));
        assert_eq!(price_to_bin(10.0), Some(1));
        assert_eq!(price_to_bin(19.999), Some(1));
        assert_eq!(price_to_bin(20.0), Some(2));
    }

    #[test]
    fn price_to_bin_out_of_range_returns_none() {
        // K=25, BPS_PER_BIN=10 → max in-range is < 250 bps.
        assert!(price_to_bin(249.999).is_some());
        assert_eq!(price_to_bin(250.0), None);
        assert_eq!(price_to_bin(1000.0), None);
    }

    #[test]
    fn price_to_bin_rejects_negative_or_nan() {
        assert_eq!(price_to_bin(-1.0), None);
        assert_eq!(price_to_bin(f64::NAN), None);
    }

    // ── Layer-2 edge case #1: zero-volume first snapshot drops the window

    #[test]
    fn volume_baseline_zero_bid_drops_window() {
        let snap = make_snap(
            1,
            100.0,
            &[(99.0, 0.0), (98.0, 0.0)],   // both bid sizes zero
            &[(101.0, 1.0), (102.0, 2.0)],
        );
        // Returning None signals the window must be dropped.
        assert!(VolumeBaseline::from_snapshot(&snap).is_none());
    }

    #[test]
    fn volume_baseline_zero_ask_drops_window() {
        let snap = make_snap(
            1,
            100.0,
            &[(99.0, 5.0), (98.0, 3.0)],
            &[(101.0, 0.0), (102.0, 0.0)],   // both ask sizes zero
        );
        assert!(VolumeBaseline::from_snapshot(&snap).is_none());
    }

    #[test]
    fn volume_baseline_nonzero_first_snapshot_succeeds() {
        let snap = simple_snap(); // bids sum=15, asks sum=14
        let baseline = VolumeBaseline::from_snapshot(&snap).unwrap();
        assert!((baseline.total_bid_vol_first - 15.0).abs() < f64::EPSILON);
        assert!((baseline.total_ask_vol_first - 14.0).abs() < f64::EPSILON);
    }

    // ── Layer-2 edge case #3: volume denominator is total side volume of
    //    the *first* LOB of the window — not the running per-snapshot sum.

    #[test]
    fn vectorize_with_baseline_uses_first_lob_denominator() {
        // First snap defines the denominator (bid total = 15, ask total = 14).
        // A later snap with doubled volumes should produce *doubled*
        // volume entries, not re-normalized ones.
        let s0 = simple_snap(); // bids=(10,5) asks=(8,6)
        let s1 = make_snap(
            2,
            100.5,
            &[(100.0, 20.0), (99.0, 10.0)], // doubled
            &[(101.0, 16.0), (102.0, 12.0)],
        );

        let baseline = VolumeBaseline::from_snapshot(&s0).unwrap();
        let vecs = vectorize_with_baseline(&[s0, s1], baseline).unwrap();

        // s0 bid level 0: 10 / 15
        assert!((vecs[0].volume[0] - 10.0 / 15.0).abs() < 1e-12);
        // s1 bid level 0: 20 / 15  (denominator is *still* 15)
        assert!((vecs[1].volume[0] - 20.0 / 15.0).abs() < 1e-12);
        // s0 ask level 0: 8 / 14
        assert!((vecs[0].volume[2] - 8.0 / 14.0).abs() < 1e-12);
        // s1 ask level 0: 16 / 14
        assert!((vecs[1].volume[2] - 16.0 / 14.0).abs() < 1e-12);
    }

    #[test]
    fn vectorize_with_baseline_per_side_denominators_independent() {
        // Confirm bid normalization uses bid-total only and ask normalization
        // uses ask-total only — they are NOT a combined sum-of-both-sides.
        let snap = make_snap(
            1,
            100.0,
            &[(99.0, 4.0), (98.0, 6.0)],   // bid total = 10
            &[(101.0, 1.0), (102.0, 1.0)], // ask total = 2
        );
        let baseline = VolumeBaseline::from_snapshot(&snap).unwrap();
        let vecs = vectorize_with_baseline(&[snap], baseline).unwrap();

        // Bid fractions sum to 1.0 on the bid side.
        let bid_sum: f64 = vecs[0].volume.iter().take(2).sum();
        assert!((bid_sum - 1.0).abs() < 1e-12);
        // Ask fractions sum to 1.0 on the ask side.
        let ask_sum: f64 = vecs[0].volume.iter().skip(2).sum();
        assert!((ask_sum - 1.0).abs() < 1e-12);
    }
}
