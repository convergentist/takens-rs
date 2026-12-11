//! Core domain types shared across all pipeline stages.

use nalgebra::DVector;

// ── Enums ───────────────────────────────────────────────────────────────────

/// Side of the limit order book.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Side {
    Bid,
    Ask,
}

// ── Stage 1 ─────────────────────────────────────────────────────────────────

/// A single row from the parquet delta stream.
///
/// Each row represents a point-in-time observation of one (side, level) entry.
/// A `size` of `0.0` signals that the level has been removed from the book.
#[derive(Debug, Clone)]
pub struct DeltaRow {
    pub timestamp_ns: u64,
    pub side: Side,
    pub level: usize,
    pub price: f64,
    pub size: f64,
}

/// A batch of [`DeltaRow`]s sharing the same timestamp.
#[derive(Debug, Clone)]
pub struct DeltaBatch {
    pub timestamp_ns: u64,
    pub rows: Vec<DeltaRow>,
}

// ── Stage 2 ─────────────────────────────────────────────────────────────────

/// A fully-reconstructed limit order book at a single point in time,
/// truncated to a fixed depth `k` per side.
///
/// - `bids` is sorted best-to-worst (descending price): `bids[0]` = BBO bid.
/// - `asks` is sorted best-to-worst (ascending price):  `asks[0]` = BBO ask.
///
/// Each entry is `(price, size)`.
#[derive(Debug, Clone)]
pub struct LobSnapshot {
    pub timestamp_ns: u64,
    pub mid: f64,
    pub bids: Vec<(f64, f64)>,
    pub asks: Vec<(f64, f64)>,
}

// ── Stage 3 ─────────────────────────────────────────────────────────────────

/// Dual-subspace relative representation of a single LOB snapshot.
///
/// Both vectors have `2k` components: `k` bid-side followed by `k` ask-side.
///
/// - **`price`**: relative distance from mid-price in basis points.
///   Bid components are negative (below mid), ask components are positive.
/// - **`volume`**: each level's size as a fraction of total visible depth
///   across all `2k` levels in the snapshot.
#[derive(Debug, Clone)]
pub struct LobVector {
    pub timestamp_ns: u64,
    pub price: DVector<f64>,
    pub volume: DVector<f64>,
}

// ── Stage 4 ─────────────────────────────────────────────────────────────────

/// Packed upper-triangular distance matrix stored in row-major order.
///
/// For an `n × n` symmetric matrix with zero diagonal, we store
/// `n * (n - 1) / 2` entries. The element `D[i][j]` (where `i < j`) is at
/// index `i * n - i * (i + 1) / 2 + j - i - 1`.
#[derive(Debug, Clone)]
pub struct DistanceMatrix {
    pub n: usize,
    pub data: Vec<f64>,
}

impl DistanceMatrix {
    /// Create a zero-initialized matrix for `n` points.
    pub fn zeros(n: usize) -> Self {
        let len = if n < 2 { 0 } else { n * (n - 1) / 2 };
        Self {
            n,
            data: vec![0.0; len],
        }
    }

    /// Packed upper-triangular index for `(i, j)` with `i < j`.
    #[inline]
    fn packed_index(&self, i: usize, j: usize) -> usize {
        debug_assert!(i < j && j < self.n);
        i * self.n - i * (i + 1) / 2 + j - i - 1
    }

    /// Get `D[i][j]`. The diagonal is implicitly zero.
    #[inline]
    pub fn get(&self, i: usize, j: usize) -> f64 {
        if i == j {
            0.0
        } else if i < j {
            self.data[self.packed_index(i, j)]
        } else {
            self.data[self.packed_index(j, i)]
        }
    }

    /// Set `D[i][j]` (and implicitly `D[j][i]`). Panics if `i == j`.
    #[inline]
    pub fn set(&mut self, i: usize, j: usize, val: f64) {
        if i < j {
            let idx = self.packed_index(i, j);
            self.data[idx] = val;
        } else if j < i {
            let idx = self.packed_index(j, i);
            self.data[idx] = val;
        } else {
            panic!("cannot set diagonal of DistanceMatrix");
        }
    }

    /// Return the global maximum distance.
    pub fn max(&self) -> f64 {
        self.data.iter().cloned().fold(0.0_f64, f64::max)
    }

    /// Return a new matrix with all entries normalized to `[0, 1]`
    /// by dividing by the global maximum. Returns zeros if max is zero.
    pub fn normalized(&self) -> Self {
        let m = self.max();
        if m == 0.0 {
            return self.clone();
        }
        let inv = 1.0 / m;
        Self {
            n: self.n,
            data: self.data.iter().map(|&v| v * inv).collect(),
        }
    }
}

// ── Pipeline Configuration ──────────────────────────────────────────────────

/// Configuration for the full LOB → Recurrence Plot pipeline.
#[derive(Debug, Clone)]
pub struct RpConfig {
    /// Number of price levels per side to retain (`k`).
    /// The resulting vector dimensionality is `2k` per subspace.
    pub depth: usize,

    /// Subspace weighting factor `α ∈ [0, 1]`.
    ///
    /// The combined distance is `D = α · D̂_price + (1 − α) · D̂_volume`,
    /// where `D̂` denotes normalization to `[0, 1]`.
    ///
    /// - `α = 1.0` → pure price-grid recurrence
    /// - `α = 0.0` → pure volume-profile recurrence
    /// - `α = 0.5` → equal weighting (default)
    pub alpha: f64,
}

impl Default for RpConfig {
    fn default() -> Self {
        Self {
            // Locked Stage-1 decision (engineering_proposal.md Part I):
            // K = 25 bins per side, state vector x_t ∈ ℝ^50. The canonical
            // constant lives in `crate::represent::K_BINS_PER_SIDE`.
            depth: crate::represent::K_BINS_PER_SIDE,
            alpha: 0.5,
        }
    }
}

// ── Thresholding ───────────────────────────────────────────────────────────

/// Binary recurrence matrix obtained by thresholding a [`DistanceMatrix`].
///
/// `R[i][j] = 1` iff `D[i][j] < ε`, stored as a packed upper-triangular
/// bit vector (same indexing scheme as [`DistanceMatrix`]).
/// The diagonal is implicitly `1` (self-recurrence).
#[derive(Debug, Clone)]
pub struct RecurrenceMatrix {
    pub n: usize,
    pub data: Vec<bool>,
}

impl RecurrenceMatrix {
    /// Get `R[i][j]`. Diagonal is always `true`.
    #[inline]
    pub fn get(&self, i: usize, j: usize) -> bool {
        if i == j {
            true
        } else {
            let idx = if i < j {
                DistanceMatrix::packed_index_static(self.n, i, j)
            } else {
                DistanceMatrix::packed_index_static(self.n, j, i)
            };
            self.data[idx]
        }
    }

    /// Total number of recurrence points (upper triangle only, excluding
    /// the diagonal).
    pub fn recurrence_count(&self) -> usize {
        self.data.iter().filter(|&&b| b).count()
    }

    /// Recurrence rate: fraction of upper-triangular entries that are
    /// recurrent. Returns 0.0 for matrices with fewer than 2 points.
    pub fn recurrence_rate(&self) -> f64 {
        let total = self.data.len();
        if total == 0 {
            return 0.0;
        }
        self.recurrence_count() as f64 / total as f64
    }
}

impl DistanceMatrix {
    /// Static version of the packed index formula for use by
    /// [`RecurrenceMatrix`] without needing a `&self` reference.
    #[inline]
    pub(crate) fn packed_index_static(n: usize, i: usize, j: usize) -> usize {
        debug_assert!(i < j && j < n);
        i * n - i * (i + 1) / 2 + j - i - 1
    }

    /// Apply a threshold `ε` to produce a binary [`RecurrenceMatrix`].
    ///
    /// The matrix is first normalized to `[0, 1]`, then each entry is
    /// compared against `epsilon`. `R[i][j] = D_norm[i][j] < epsilon`.
    pub fn threshold(&self, epsilon: f64) -> RecurrenceMatrix {
        let dn = self.normalized();
        let data: Vec<bool> = dn.data.iter().map(|&v| v < epsilon).collect();
        RecurrenceMatrix { n: self.n, data }
    }

    /// Apply a threshold `ε` directly (without normalization).
    ///
    /// Useful when the matrix is already normalized or when working with
    /// raw distance values.
    pub fn threshold_raw(&self, epsilon: f64) -> RecurrenceMatrix {
        let data: Vec<bool> = self.data.iter().map(|&v| v < epsilon).collect();
        RecurrenceMatrix { n: self.n, data }
    }

    /// ε is the exact, tie-aware quantile of the sorted normalized
    /// distances (no bisection; `max_iters` unused, `iters_used = 0`).
    /// The text below describes the former bisection.
    ///
    /// Locked Stage-2 threshold strategy (`engineering_proposal.md` Part I):
    /// bisect ε on the *normalized* distance matrix until the resulting
    /// recurrence rate is within `tol` of `target_rr`. Returns the
    /// thresholded [`RecurrenceMatrix`] together with the bisection
    /// outcome ([`ThresholdOutcome`]).
    ///
    /// - `target_rr` ∈ (0, 1) — typically 0.05 (headline) or 0.01 (appendix).
    /// - `tol` — locked at `0.001` per Part I.
    /// - `max_iters` — locked at `30` per Part I.
    ///
    /// The bisection is monotone: the recurrence rate is a non-decreasing
    /// step function of ε, so bisection converges in `O(log(1/tol))`.
    /// We initialise `[lo, hi] = [0, 1]` against the normalized matrix.
    ///
    /// ## Discrete-step refinement
    ///
    /// `RR(ε)` is a *step* function with granularity `1 / M` where
    /// `M = n*(n − 1) / 2`. Bisection alone can miss the closest step
    /// (it converges to a point near the boundary jump but only tests
    /// one side at the final iteration). After bisection we therefore
    /// also evaluate `RR(ε_k)` for every distinct distance value `ε_k`
    /// that lies in the converged neighbourhood `[lo - 2/M, hi + 2/M]`
    /// and pick the global minimum `|RR − target_rr|`.
    ///
    /// When the granularity exceeds `2 · tol` (i.e. `n` is too small
    /// for the requested tolerance), the achievable error is bounded
    /// below by `0.5 / M` and `converged` will reflect that — the
    /// returned [`ThresholdOutcome`] still carries the *best possible*
    /// step for the bucket.
    pub fn threshold_to_target_rr(
        &self,
        target_rr: f64,
        tol: f64,
        max_iters: usize,
    ) -> ThresholdOutcome {
        assert!(
            target_rr > 0.0 && target_rr < 1.0,
            "target_rr must be in (0, 1), got {target_rr}"
        );
        assert!(tol > 0.0 && tol.is_finite(), "tol must be > 0");

        let dn = self.normalized();
        let m = dn.data.len();
        if m == 0 {
            return ThresholdOutcome {
                plot: dn.threshold_raw(0.0),
                achieved_rr: 0.0,
                epsilon: 0.0,
                target_rr,
                converged: false,
                iters_used: 0,
            };
        }

        // Exact quantile threshold (tie-aware). `R = D_norm < ε`, so the
        // achievable recurrence counts are `#{d < v}` for every distinct
        // value `v` plus `m` (all recurrent). Sort once and pick the
        // achievable count closest to `target_rr * m`. Ties are resolved
        // toward the smaller count (fewer recurrences). `max_iters` is
        // retained for API compatibility and is unused.
        let _ = max_iters;
        let mut sorted = dn.data.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let target_count = target_rr * m as f64;
        let k = (target_count.round() as usize).min(m.saturating_sub(1));
        let v = sorted[k];
        // count(d < v) and count(d <= v).
        let lt = sorted.partition_point(|&d| d < v);
        let le = sorted.partition_point(|&d| d <= v);
        // ε = v gives `lt` recurrences; ε just above v gives `le`.
        let eps_le = if le < m {
            0.5 * (v + sorted[le])
        } else {
            v + 1.0
        };
        let (count, eps) =
            if (lt as f64 - target_count).abs() <= (le as f64 - target_count).abs() {
                (lt, v)
            } else {
                (le, eps_le)
            };
        let best_rm = dn.threshold_raw(eps);
        let best_rr = best_rm.recurrence_rate();
        debug_assert_eq!(best_rm.recurrence_count(), count);
        let best_eps = eps;
        let iters_used = 0;

        ThresholdOutcome {
            plot: best_rm,
            achieved_rr: best_rr,
            epsilon: best_eps,
            target_rr,
            converged: (best_rr - target_rr).abs() <= tol,
            iters_used,
        }
    }
}

/// Outcome of a `threshold_to_target_rr` bisection: the produced
/// [`RecurrenceMatrix`], the actually-achieved recurrence rate, the
/// threshold ε that produced it, and convergence book-keeping.
#[derive(Debug, Clone)]
pub struct ThresholdOutcome {
    pub plot: RecurrenceMatrix,
    pub achieved_rr: f64,
    pub epsilon: f64,
    pub target_rr: f64,
    pub converged: bool,
    pub iters_used: usize,
}

// ── Tests ──────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    // ── Side ───────────────────────────────────────────────────────────

    #[test]
    fn side_equality() {
        assert_eq!(Side::Bid, Side::Bid);
        assert_eq!(Side::Ask, Side::Ask);
        assert_ne!(Side::Bid, Side::Ask);
    }

    #[test]
    fn side_clone_and_copy() {
        let s = Side::Bid;
        let s2 = s; // Copy
        let s3 = s.clone();
        assert_eq!(s, s2);
        assert_eq!(s, s3);
    }

    // ── RpConfig ───────────────────────────────────────────────────────

    #[test]
    fn rp_config_default() {
        let cfg = RpConfig::default();
        // Locked Stage-1 default per engineering_proposal.md Part I.
        assert_eq!(cfg.depth, crate::represent::K_BINS_PER_SIDE);
        assert_eq!(cfg.depth, 25);
        assert!((cfg.alpha - 0.5).abs() < f64::EPSILON);
    }

    // ── DeltaRow / DeltaBatch ──────────────────────────────────────────

    #[test]
    fn delta_row_fields() {
        let row = DeltaRow {
            timestamp_ns: 100,
            side: Side::Ask,
            level: 3,
            price: 100.5,
            size: 10.0,
        };
        assert_eq!(row.timestamp_ns, 100);
        assert_eq!(row.side, Side::Ask);
        assert_eq!(row.level, 3);
        assert!((row.price - 100.5).abs() < f64::EPSILON);
    }

    #[test]
    fn delta_batch_grouping() {
        let batch = DeltaBatch {
            timestamp_ns: 42,
            rows: vec![
                DeltaRow {
                    timestamp_ns: 42,
                    side: Side::Bid,
                    level: 0,
                    price: 99.0,
                    size: 1.0,
                },
                DeltaRow {
                    timestamp_ns: 42,
                    side: Side::Ask,
                    level: 0,
                    price: 101.0,
                    size: 2.0,
                },
            ],
        };
        assert_eq!(batch.rows.len(), 2);
        assert_eq!(batch.timestamp_ns, 42);
    }

    // ── DistanceMatrix: construction ───────────────────────────────────

    #[test]
    fn distance_matrix_zeros_storage_length() {
        for n in 0..=10 {
            let dm = DistanceMatrix::zeros(n);
            let expected = if n < 2 { 0 } else { n * (n - 1) / 2 };
            assert_eq!(dm.data.len(), expected, "n={n}");
        }
    }

    #[test]
    fn distance_matrix_zeros_all_zero() {
        let dm = DistanceMatrix::zeros(5);
        for &v in &dm.data {
            assert_eq!(v, 0.0);
        }
    }

    // ── DistanceMatrix: indexing ───────────────────────────────────────

    #[test]
    fn packed_index_3x3() {
        // For n=3 the upper triangle is: (0,1), (0,2), (1,2)
        // Expected packed indices:        0,      1,      2
        let dm = DistanceMatrix::zeros(3);
        assert_eq!(dm.packed_index(0, 1), 0);
        assert_eq!(dm.packed_index(0, 2), 1);
        assert_eq!(dm.packed_index(1, 2), 2);
    }

    #[test]
    fn packed_index_4x4() {
        // Upper triangle for n=4: (0,1)(0,2)(0,3) | (1,2)(1,3) | (2,3)
        // Packed:                   0    1    2       3    4       5
        let dm = DistanceMatrix::zeros(4);
        assert_eq!(dm.packed_index(0, 1), 0);
        assert_eq!(dm.packed_index(0, 2), 1);
        assert_eq!(dm.packed_index(0, 3), 2);
        assert_eq!(dm.packed_index(1, 2), 3);
        assert_eq!(dm.packed_index(1, 3), 4);
        assert_eq!(dm.packed_index(2, 3), 5);
    }

    #[test]
    fn packed_index_5x5_exhaustive() {
        let dm = DistanceMatrix::zeros(5);
        let mut idx = 0;
        for i in 0..5 {
            for j in (i + 1)..5 {
                assert_eq!(dm.packed_index(i, j), idx, "({i},{j})");
                idx += 1;
            }
        }
        assert_eq!(idx, 10); // 5*4/2
    }

    // ── DistanceMatrix: get / set / symmetry ──────────────────────────

    #[test]
    fn get_set_symmetry() {
        let mut dm = DistanceMatrix::zeros(4);
        dm.set(0, 3, 7.5);
        assert!((dm.get(0, 3) - 7.5).abs() < f64::EPSILON);
        assert!((dm.get(3, 0) - 7.5).abs() < f64::EPSILON); // symmetric
    }

    #[test]
    fn get_diagonal_is_zero() {
        let mut dm = DistanceMatrix::zeros(5);
        dm.set(1, 3, 42.0);
        for i in 0..5 {
            assert_eq!(dm.get(i, i), 0.0);
        }
    }

    #[test]
    #[should_panic(expected = "cannot set diagonal")]
    fn set_diagonal_panics() {
        let mut dm = DistanceMatrix::zeros(3);
        dm.set(1, 1, 1.0);
    }

    #[test]
    fn set_reversed_indices() {
        let mut dm = DistanceMatrix::zeros(4);
        dm.set(3, 1, 9.9); // j < i — should still work
        assert!((dm.get(1, 3) - 9.9).abs() < f64::EPSILON);
        assert!((dm.get(3, 1) - 9.9).abs() < f64::EPSILON);
    }

    // ── DistanceMatrix: max ───────────────────────────────────────────

    #[test]
    fn max_of_zeros() {
        let dm = DistanceMatrix::zeros(4);
        assert_eq!(dm.max(), 0.0);
    }

    #[test]
    fn max_finds_global_maximum() {
        let mut dm = DistanceMatrix::zeros(4);
        dm.set(0, 1, 3.0);
        dm.set(2, 3, 5.0);
        dm.set(1, 2, 1.0);
        assert!((dm.max() - 5.0).abs() < f64::EPSILON);
    }

    // ── DistanceMatrix: normalization ──────────────────────────────────

    #[test]
    fn normalized_all_zeros() {
        let dm = DistanceMatrix::zeros(3);
        let dn = dm.normalized();
        assert_eq!(dn.data.len(), dm.data.len());
        for &v in &dn.data {
            assert_eq!(v, 0.0);
        }
    }

    #[test]
    fn normalized_scales_to_unit() {
        let mut dm = DistanceMatrix::zeros(3);
        dm.set(0, 1, 2.0);
        dm.set(0, 2, 4.0);
        dm.set(1, 2, 1.0);

        let dn = dm.normalized();
        assert!((dn.get(0, 2) - 1.0).abs() < f64::EPSILON); // max → 1
        assert!((dn.get(0, 1) - 0.5).abs() < f64::EPSILON); // 2/4
        assert!((dn.get(1, 2) - 0.25).abs() < f64::EPSILON); // 1/4
    }

    #[test]
    fn normalized_preserves_symmetry() {
        let mut dm = DistanceMatrix::zeros(4);
        dm.set(0, 2, 10.0);
        dm.set(1, 3, 5.0);

        let dn = dm.normalized();
        for i in 0..4 {
            for j in 0..4 {
                assert!(
                    (dn.get(i, j) - dn.get(j, i)).abs() < f64::EPSILON,
                    "symmetry broken at ({i},{j})"
                );
            }
        }
    }

    // ── DistanceMatrix: threshold ─────────────────────────────────────

    #[test]
    fn threshold_basic() {
        let mut dm = DistanceMatrix::zeros(3);
        dm.set(0, 1, 2.0); // normalized → 0.5
        dm.set(0, 2, 4.0); // normalized → 1.0
        dm.set(1, 2, 1.0); // normalized → 0.25

        // ε = 0.6 → recurrent if < 0.6
        let rm = dm.threshold(0.6);
        assert!(rm.get(0, 0)); // diagonal always true
        assert!(rm.get(0, 1)); // 0.5 < 0.6 → true
        assert!(!rm.get(0, 2)); // 1.0 < 0.6 → false
        assert!(rm.get(1, 2)); // 0.25 < 0.6 → true
    }

    #[test]
    fn threshold_symmetry() {
        let mut dm = DistanceMatrix::zeros(4);
        dm.set(0, 1, 1.0);
        dm.set(2, 3, 3.0);
        let rm = dm.threshold(0.5);
        for i in 0..4 {
            for j in 0..4 {
                assert_eq!(rm.get(i, j), rm.get(j, i), "({i},{j})");
            }
        }
    }

    #[test]
    fn threshold_raw_no_normalization() {
        let mut dm = DistanceMatrix::zeros(3);
        dm.set(0, 1, 0.3);
        dm.set(0, 2, 0.8);
        dm.set(1, 2, 0.5);

        let rm = dm.threshold_raw(0.5);
        assert!(rm.get(0, 1)); // 0.3 < 0.5
        assert!(!rm.get(0, 2)); // 0.8 < 0.5 → false
        assert!(!rm.get(1, 2)); // 0.5 < 0.5 → false (strict <)
    }

    #[test]
    fn threshold_epsilon_zero_nothing_recurrent() {
        let mut dm = DistanceMatrix::zeros(3);
        dm.set(0, 1, 1.0);
        dm.set(0, 2, 2.0);
        dm.set(1, 2, 3.0);
        let rm = dm.threshold(0.0);
        assert_eq!(rm.recurrence_count(), 0);
    }

    #[test]
    fn threshold_epsilon_above_one_all_recurrent() {
        let mut dm = DistanceMatrix::zeros(3);
        dm.set(0, 1, 1.0);
        dm.set(0, 2, 2.0);
        dm.set(1, 2, 3.0);
        let rm = dm.threshold(1.1); // everything normalized ≤ 1.0 < 1.1
        assert_eq!(rm.recurrence_count(), 3); // all 3 upper-tri entries
    }

    // ── RecurrenceMatrix: recurrence_rate ─────────────────────────────

    #[test]
    fn recurrence_rate_empty() {
        let rm = RecurrenceMatrix { n: 0, data: vec![] };
        assert_eq!(rm.recurrence_rate(), 0.0);
    }

    #[test]
    fn recurrence_rate_single_point() {
        let rm = RecurrenceMatrix { n: 1, data: vec![] };
        assert_eq!(rm.recurrence_rate(), 0.0);
    }

    #[test]
    fn recurrence_rate_all_recurrent() {
        let rm = RecurrenceMatrix {
            n: 3,
            data: vec![true, true, true],
        };
        assert!((rm.recurrence_rate() - 1.0).abs() < f64::EPSILON);
    }

    // ── Stage-2: threshold_to_target_rr ────────────────────────────────

    /// Build a deterministic-but-non-trivial DistanceMatrix with `n` points.
    /// Distances grow with |i - j| modulo a sin perturbation so the
    /// recurrence-rate-vs-ε curve is interestingly stepped.
    fn synthetic_dm(n: usize, seed: u64) -> DistanceMatrix {
        let mut dm = DistanceMatrix::zeros(n);
        let mut rng = seed;
        for i in 0..n {
            for j in (i + 1)..n {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let r = (rng >> 33) as f64 / u32::MAX as f64;
                let base = (j - i) as f64;
                dm.set(i, j, base + 0.5 * r);
            }
        }
        dm
    }

    #[test]
    fn threshold_to_target_rr_05_converges_within_tol() {
        let dm = synthetic_dm(80, 0xDEADBEEF);
        let out = dm.threshold_to_target_rr(0.05, 1e-3, 30);
        assert!(out.converged, "should converge within 30 iters: {out:?}");
        assert!(
            (out.achieved_rr - 0.05).abs() <= 1e-3,
            "achieved {} not within tol of 0.05",
            out.achieved_rr,
        );
        assert_eq!(out.target_rr, 0.05);
        assert!(out.iters_used <= 30);
    }

    #[test]
    fn threshold_to_target_rr_01_converges_within_tol() {
        let dm = synthetic_dm(120, 0xCAFEF00D);
        let out = dm.threshold_to_target_rr(0.01, 1e-3, 30);
        assert!(out.converged, "should converge within 30 iters: {out:?}");
        assert!(
            (out.achieved_rr - 0.01).abs() <= 1e-3,
            "achieved {} not within tol of 0.01",
            out.achieved_rr,
        );
    }

    /// Stage-2 exit gate proxy: 100 random buckets all converge within
    /// 0.001 of the headline RR=0.05 target.
    #[test]
    #[ignore = "loads /tmp fixture; run with --include-ignored after dumping the bucket"]
    fn threshold_to_target_rr_real_data_event_bucket_131() {
        // Reads the JSON fixture saved by the validation Python script
        // from a real-data Stage-2 pilot run. Asserts the achieved RR
        // matches the *theoretical optimum* given the actual data
        // (handles duplicate distance steps).
        let raw = std::fs::read_to_string("/tmp/event_bucket_131_uppertri.json")
            .expect("dump /tmp/event_bucket_131_uppertri.json first");
        let v: serde_json::Value = serde_json::from_str(&raw).unwrap();
        let n = v["n"].as_u64().unwrap() as usize;
        let uppertri: Vec<f64> = v["uppertri"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect();

        let mut dm = DistanceMatrix::zeros(n);
        let mut k = 0;
        for i in 0..n {
            for j in (i + 1)..n {
                dm.set(i, j, uppertri[k]);
                k += 1;
            }
        }

        let out = dm.threshold_to_target_rr(0.05, 1e-3, 30);

        // Compute the *actually achievable* optimum: enumerate distinct
        // distance values and the cluster sizes between them, since
        // counts inside a cluster are NOT achievable.
        let dn = dm.normalized();
        let mut sorted_norm: Vec<f64> = dn.data.clone();
        sorted_norm.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let m = dn.data.len();
        let mut achievable_counts: Vec<usize> = vec![0];
        let mut i = 0;
        while i < sorted_norm.len() {
            let v = sorted_norm[i];
            let mut j = i;
            while j < sorted_norm.len() && sorted_norm[j] == v {
                j += 1;
            }
            achievable_counts.push(j); // eps just above v gives count j
            i = j;
        }
        let mut best_err = f64::INFINITY;
        let mut best_rr_optimum = 0.0;
        for &k_target in &achievable_counts {
            let rr = (k_target as f64) / (m as f64);
            let err = (rr - 0.05).abs();
            if err < best_err {
                best_err = err;
                best_rr_optimum = rr;
            }
        }

        let achieved_err = (out.achieved_rr - 0.05).abs();
        let achieved_rr = out.achieved_rr;
        let eps = out.epsilon;
        eprintln!(
            "real data event bucket 131: optimum RR={best_rr_optimum:.6} (err={best_err:.6}) \
             achieved RR={achieved_rr:.6} (err={achieved_err:.6}) eps={eps:.6}"
        );
        assert!(
            achieved_err <= best_err + 1e-9,
            "achieved RR is worse than the theoretical optimum on real data"
        );
    }

    #[test]
    fn threshold_to_target_rr_with_duplicate_distances_lands_on_better_side() {
        // Reproduces a real-data scenario: a cluster of duplicate
        // distances at the target boundary causes the step function to
        // jump from 100/M directly to 107/M, skipping the in-between.
        // The optimum is whichever side is closer to target.
        let mut dm = DistanceMatrix::zeros(64);
        // Fill with values that yield a 100→107 jump near RR=0.05.
        // We need M = 2016, so n=64 → upper-tri count = 64*63/2 = 2016. ✓
        // Plant the 100 smallest as 0.0, 0.01, ..., 0.99 (distinct), then
        // 7 duplicates at the cluster value 0.055306, then the rest larger.
        let mut k = 0;
        let cluster_value = 0.055306_f64;
        for i in 0..64 {
            for j in (i + 1)..64 {
                let val = if k < 100 {
                    0.001 + (k as f64) * 0.0005 // 100 distinct small values < cluster
                } else if k < 107 {
                    cluster_value // 7 duplicates
                } else {
                    0.5 + (k as f64) * 0.001 // larger values
                };
                dm.set(i, j, val);
                k += 1;
            }
        }

        let out = dm.threshold_to_target_rr(0.05, 1e-3, 30);
        let m = 2016.0_f64;
        let lower_step = 100.0_f64 / m; // 0.04960
        let upper_step = 107.0_f64 / m; // 0.05308
        let expected = if (lower_step - 0.05_f64).abs() < (upper_step - 0.05_f64).abs() {
            lower_step
        } else {
            upper_step
        };
        assert!(
            (out.achieved_rr - expected).abs() < 1e-9,
            "Expected achieved_rr={expected} (closer of {lower_step}, {upper_step} to 0.05); \
             got {} (eps={}, converged={}, iters={})",
            out.achieved_rr,
            out.epsilon,
            out.converged,
            out.iters_used
        );
    }

    #[test]
    fn threshold_to_target_rr_100_random_buckets_within_001() {
        let mut n_within = 0;
        for s in 0..100u64 {
            let dm = synthetic_dm(60 + (s as usize % 24), 0xC001D00D ^ (s * 9973));
            let out = dm.threshold_to_target_rr(0.05, 1e-3, 30);
            if (out.achieved_rr - 0.05).abs() <= 1e-3 {
                n_within += 1;
            }
        }
        assert_eq!(
            n_within, 100,
            "Stage-2 exit gate: 100/100 buckets within 0.001 of target (got {n_within})"
        );
    }

    #[test]
    fn threshold_outcome_records_epsilon_and_iters() {
        let dm = synthetic_dm(50, 17);
        let out = dm.threshold_to_target_rr(0.05, 1e-3, 30);
        assert!(out.epsilon > 0.0 && out.epsilon < 1.0);
        // Exact quantile threshold: no bisection iterations.
        assert_eq!(out.iters_used, 0);
        // Epsilon, when re-applied, reproduces achieved_rr.
        let dn = dm.normalized();
        let rm = dn.threshold_raw(out.epsilon);
        assert!((rm.recurrence_rate() - out.achieved_rr).abs() < 1e-12);
    }

    #[test]
    #[should_panic(expected = "target_rr must be in (0, 1)")]
    fn threshold_target_rr_rejects_zero() {
        let dm = DistanceMatrix::zeros(5);
        let _ = dm.threshold_to_target_rr(0.0, 1e-3, 30);
    }

    #[test]
    #[should_panic(expected = "target_rr must be in (0, 1)")]
    fn threshold_target_rr_rejects_one() {
        let dm = DistanceMatrix::zeros(5);
        let _ = dm.threshold_to_target_rr(1.0, 1e-3, 30);
    }
}
