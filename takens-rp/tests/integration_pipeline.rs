//! Integration tests: full synthetic pipeline from delta batches → recurrence plot → RQA.
//!
//! These tests exercise the entire takens-rp pipeline end-to-end using
//! deterministic synthetic data (no parquet dependency required).

use takens_rp::book;
use takens_rp::distance;
use takens_rp::plot;
use takens_rp::represent;
use takens_rp::rqa;
use takens_rp::types::*;
use takens_rp::RqaConfig;

// ── Helpers ────────────────────────────────────────────────────────────────

/// Build a DeltaBatch from explicit bid/ask tuples: (level, price, size).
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
    DeltaBatch { timestamp_ns: ts, rows }
}

/// Generate a deterministic sequence of 20 ticks with slowly drifting prices.
/// Depth = 3 per side.
fn synthetic_batches(n_ticks: usize) -> Vec<DeltaBatch> {
    let mut batches = Vec::with_capacity(n_ticks);
    for t in 0..n_ticks {
        let drift = t as f64 * 0.1;
        let base_bid = 100.0 + drift;
        let base_ask = 101.0 + drift;
        batches.push(make_batch(
            t as u64,
            &[
                (0, base_bid, 10.0 + (t % 5) as f64),
                (1, base_bid - 0.5, 8.0),
                (2, base_bid - 1.0, 5.0),
            ],
            &[
                (0, base_ask, 9.0 + (t % 3) as f64),
                (1, base_ask + 0.5, 7.0),
                (2, base_ask + 1.0, 4.0),
            ],
        ));
    }
    batches
}

// ── Full Pipeline ──────────────────────────────────────────────────────────

#[test]
fn full_pipeline_synthetic_20_ticks() {
    let batches = synthetic_batches(20);

    // Stage 2: reconstruct
    let snapshots = book::reconstruct(&batches, 3).unwrap();
    assert_eq!(snapshots.len(), 20, "all ticks should produce valid snapshots");

    // Verify snapshot invariants
    for snap in &snapshots {
        assert_eq!(snap.bids.len(), 3);
        assert_eq!(snap.asks.len(), 3);
        assert!(snap.bids[0].0 > snap.bids[1].0, "bids descending");
        assert!(snap.asks[0].0 < snap.asks[1].0, "asks ascending");
        assert!(snap.bids[0].0 < snap.asks[0].0, "not crossed");
        assert!(snap.mid > 0.0);
    }

    // Stage 3: vectorize
    let vectors = represent::vectorize(&snapshots).unwrap();
    assert_eq!(vectors.len(), 20);
    assert_eq!(vectors[0].price.len(), 6); // 2k = 6
    assert_eq!(vectors[0].volume.len(), 6);

    // Volume fractions sum to 1
    for v in &vectors {
        let sum: f64 = v.volume.iter().sum();
        assert!((sum - 1.0).abs() < 1e-10, "volume sum = {sum}");
    }

    // Stage 4: distances
    let (d_price, d_volume) = distance::compute_subspace_distances(&vectors).unwrap();
    assert_eq!(d_price.n, 20);
    assert_eq!(d_volume.n, 20);

    // All distances non-negative
    for &v in &d_price.data {
        assert!(v >= 0.0, "negative price distance");
    }
    for &v in &d_volume.data {
        assert!(v >= 0.0, "negative volume distance");
    }

    // Combine
    let d_combined = distance::combine(&d_price, &d_volume, 0.5).unwrap();
    assert_eq!(d_combined.n, 20);

    // Combined distances in [0, 1] (since each normalized component is in [0,1])
    for &v in &d_combined.data {
        assert!(v >= 0.0 && v <= 1.0 + 1e-10, "out of range: {v}");
    }

    // Stage 5: render
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rp_integration.png");
    plot::render(&d_combined, &path).unwrap();
    assert!(path.exists());

    // Verify PNG file is reasonable size
    let size = std::fs::metadata(&path).unwrap().len();
    assert!(size > 50, "PNG too small: {size} bytes");
}

// ── Thresholding Pipeline ──────────────────────────────────────────────────

#[test]
fn threshold_pipeline_produces_binary_recurrence() {
    let batches = synthetic_batches(10);
    let snapshots = book::reconstruct(&batches, 3).unwrap();
    let vectors = represent::vectorize(&snapshots).unwrap();
    let (dp, dv) = distance::compute_subspace_distances(&vectors).unwrap();
    let dc = distance::combine(&dp, &dv, 0.5).unwrap();

    // Threshold at various ε values
    let rm_strict = dc.threshold(0.1);
    let rm_medium = dc.threshold(0.5);
    let rm_loose = dc.threshold(0.9);

    // Stricter threshold → fewer recurrence points
    assert!(
        rm_strict.recurrence_count() <= rm_medium.recurrence_count(),
        "strict ≤ medium"
    );
    assert!(
        rm_medium.recurrence_count() <= rm_loose.recurrence_count(),
        "medium ≤ loose"
    );

    // Diagonal is always recurrent
    for i in 0..10 {
        assert!(rm_strict.get(i, i));
    }

    // Recurrence rate in [0, 1]
    let rr = rm_medium.recurrence_rate();
    assert!(rr >= 0.0 && rr <= 1.0, "RR = {rr}");
}

// ── α Sweep ────────────────────────────────────────────────────────────────

#[test]
fn alpha_sweep_consistency() {
    let batches = synthetic_batches(10);
    let snapshots = book::reconstruct(&batches, 3).unwrap();
    let vectors = represent::vectorize(&snapshots).unwrap();
    let (dp, dv) = distance::compute_subspace_distances(&vectors).unwrap();

    // α=0 and α=1 should produce valid matrices
    let d_price_only = distance::combine(&dp, &dv, 1.0).unwrap();
    let d_volume_only = distance::combine(&dp, &dv, 0.0).unwrap();
    let d_half = distance::combine(&dp, &dv, 0.5).unwrap();

    assert_eq!(d_price_only.n, 10);
    assert_eq!(d_volume_only.n, 10);
    assert_eq!(d_half.n, 10);

    // Half should be bounded by the extremes (not strictly, but each entry
    // is α*p + (1-α)*v which is a convex combination)
    for idx in 0..d_half.data.len() {
        let p = d_price_only.data[idx];
        let v = d_volume_only.data[idx];
        let h = d_half.data[idx];
        let lo = p.min(v);
        let hi = p.max(v);
        assert!(
            h >= lo - 1e-10 && h <= hi + 1e-10,
            "idx={idx}: h={h} not in [{lo}, {hi}]"
        );
    }
}

// ── Edge Case: Minimal Pipeline (2 snapshots) ─────────────────────────────

#[test]
fn minimal_pipeline_two_snapshots() {
    let batches = synthetic_batches(2);
    let snapshots = book::reconstruct(&batches, 3).unwrap();
    assert_eq!(snapshots.len(), 2);

    let vectors = represent::vectorize(&snapshots).unwrap();
    let (dp, dv) = distance::compute_subspace_distances(&vectors).unwrap();
    let dc = distance::combine(&dp, &dv, 0.5).unwrap();

    // 2×2 matrix → 1 entry
    assert_eq!(dc.data.len(), 1);
    assert!(dc.get(0, 1) >= 0.0);

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rp_minimal.png");
    plot::render(&dc, &path).unwrap();
    assert!(path.exists());
}

// ── Determinism Check ──────────────────────────────────────────────────────

#[test]
fn pipeline_is_deterministic() {
    let batches = synthetic_batches(10);

    // Run the pipeline twice
    let run = || {
        let snaps = book::reconstruct(&batches, 3).unwrap();
        let vecs = represent::vectorize(&snaps).unwrap();
        let (dp, dv) = distance::compute_subspace_distances(&vecs).unwrap();
        distance::combine(&dp, &dv, 0.5).unwrap()
    };

    let d1 = run();
    let d2 = run();

    assert_eq!(d1.n, d2.n);
    assert_eq!(d1.data.len(), d2.data.len());
    for (a, b) in d1.data.iter().zip(d2.data.iter()) {
        assert!(
            (a - b).abs() < 1e-14,
            "non-deterministic: {a} vs {b}"
        );
    }
}

// ── RQA Integration ────────────────────────────────────────────────────────

/// Helper: run the full pipeline and return the combined DistanceMatrix.
fn run_pipeline(n_ticks: usize) -> DistanceMatrix {
    let batches = synthetic_batches(n_ticks);
    let snaps = book::reconstruct(&batches, 3).unwrap();
    let vecs = represent::vectorize(&snaps).unwrap();
    let (dp, dv) = distance::compute_subspace_distances(&vecs).unwrap();
    distance::combine(&dp, &dv, 0.5).unwrap()
}

#[test]
fn rqa_full_pipeline_20_ticks() {
    let dc = run_pipeline(20);
    let rm = dc.threshold(0.3);
    let cfg = RqaConfig::default();
    let m = rqa::compute(&rm, &cfg).unwrap();

    assert_eq!(m.n, 20);
    // All metrics in valid ranges
    assert!(m.rr >= 0.0 && m.rr <= 1.0, "RR={}", m.rr);
    assert!(m.det >= 0.0 && m.det <= 1.0, "DET={}", m.det);
    assert!(m.lam >= 0.0 && m.lam <= 1.0, "LAM={}", m.lam);
    assert!(m.tt >= 0.0, "TT={}", m.tt);
    assert!(m.entr >= 0.0, "ENTR={}", m.entr);
    assert!(m.l_max <= 19, "L_max={}", m.l_max); // can't exceed n-1
}

#[test]
fn rqa_epsilon_sweep_monotone_rr() {
    let dc = run_pipeline(15);
    let cfg = RqaConfig::default();

    let mut prev_rr = 0.0_f64;
    for eps in [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9] {
        let rm = dc.threshold(eps);
        let m = rqa::compute(&rm, &cfg).unwrap();
        assert!(
            m.rr >= prev_rr - 1e-10,
            "RR not monotone at ε={eps}: rr={}, prev={prev_rr}",
            m.rr
        );
        prev_rr = m.rr;
    }
}

#[test]
fn rqa_extreme_epsilon_zero() {
    let dc = run_pipeline(10);
    let rm = dc.threshold(0.0); // nothing recurrent
    let cfg = RqaConfig::default();
    let m = rqa::compute(&rm, &cfg).unwrap();
    assert_eq!(m.rr, 0.0);
    assert_eq!(m.det, 0.0);
    assert_eq!(m.lam, 0.0);
    assert_eq!(m.l_max, 0);
}

#[test]
fn rqa_extreme_epsilon_above_one() {
    let dc = run_pipeline(10);
    let rm = dc.threshold(1.1); // everything recurrent
    let cfg = RqaConfig::default();
    let m = rqa::compute(&rm, &cfg).unwrap();
    assert!((m.rr - 1.0).abs() < 1e-10, "RR={}", m.rr);
    // DET < 1.0 because the outermost diagonal (d=n-1) has length 1,
    // which is below l_min=2. For n=10: qualifying points = 44 out of 45.
    assert!(m.det > 0.9, "DET={}", m.det);
    assert!(m.l_max > 0);
}

#[test]
fn rqa_binary_render_pipeline() {
    let dc = run_pipeline(15);
    let rm = dc.threshold(0.4);

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rp_binary.png");
    plot::render_binary(&rm, &path).unwrap();

    let bytes = std::fs::read(&path).unwrap();
    assert!(bytes.len() > 8);
    assert_eq!(&bytes[1..4], b"PNG");
}

#[test]
fn rqa_display_format() {
    let dc = run_pipeline(10);
    let rm = dc.threshold(0.3);
    let m = rqa::compute(&rm, &RqaConfig::default()).unwrap();
    let s = format!("{m}");
    // Should be parseable one-liner
    assert!(s.starts_with("RQA("), "got: {s}");
    assert!(s.contains("RR="));
    assert!(s.contains("DET="));
    assert!(s.contains("ENTR="));
}

#[test]
fn rqa_histograms_consistent_with_metrics() {
    let dc = run_pipeline(20);
    let rm = dc.threshold(0.4);
    let cfg = RqaConfig::default();
    let m = rqa::compute(&rm, &cfg).unwrap();

    // Diagonal lines: sum of (length * count) for qualifying lines
    // should equal DET * total_recurrence
    let total_rec = rm.recurrence_count();
    let diag_points: usize = m
        .diag_hist
        .iter()
        .filter(|&(&len, _)| len >= cfg.l_min)
        .map(|(&len, &count)| len * count)
        .sum();

    if total_rec > 0 {
        let expected_det = diag_points as f64 / total_rec as f64;
        assert!(
            (m.det - expected_det).abs() < 1e-10,
            "DET mismatch: {} vs {}",
            m.det,
            expected_det
        );
    }

    // Vertical lines: n_vert_lines should match sum of counts ≥ v_min
    let vert_count: usize = m
        .vert_hist
        .iter()
        .filter(|&(&len, _)| len >= cfg.v_min)
        .map(|(_, &count)| count)
        .sum();
    assert_eq!(m.n_vert_lines, vert_count);
}

#[test]
fn rqa_deterministic() {
    let dc = run_pipeline(10);
    let cfg = RqaConfig::default();

    let m1 = rqa::compute(&dc.threshold(0.3), &cfg).unwrap();
    let m2 = rqa::compute(&dc.threshold(0.3), &cfg).unwrap();

    assert!((m1.rr - m2.rr).abs() < 1e-14);
    assert!((m1.det - m2.det).abs() < 1e-14);
    assert_eq!(m1.l_max, m2.l_max);
    assert!((m1.lam - m2.lam).abs() < 1e-14);
    assert!((m1.tt - m2.tt).abs() < 1e-14);
    assert!((m1.entr - m2.entr).abs() < 1e-14);
}
