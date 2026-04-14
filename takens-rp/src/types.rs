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
        let len = n * (n - 1) / 2;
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
            depth: 20,
            alpha: 0.5,
        }
    }
}
