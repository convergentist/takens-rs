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
                DeltaRow { timestamp_ns: 42, side: Side::Bid, level: 0, price: 99.0, size: 1.0 },
                DeltaRow { timestamp_ns: 42, side: Side::Ask, level: 0, price: 101.0, size: 2.0 },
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
}
