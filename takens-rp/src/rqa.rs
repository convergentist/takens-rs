//! Recurrence Quantification Analysis (RQA).
//!
//! Computes standard RQA metrics from a binary [`RecurrenceMatrix`]:
//!
//! | Metric | Symbol | Description |
//! |--------|--------|-------------|
//! | Recurrence Rate | RR | Fraction of recurrent pairs |
//! | Determinism | DET | Fraction of recurrence points on diagonal lines ≥ `l_min` |
//! | Longest diagonal | L_max | Length of the longest diagonal line |
//! | Laminarity | LAM | Fraction of recurrence points on vertical lines ≥ `v_min` |
//! | Trapping Time | TT | Mean length of vertical lines ≥ `v_min` |
//! | Entropy | ENTR | Shannon entropy of the diagonal-line-length distribution |
//!
//! All line definitions exclude the main diagonal (Line of Identity, LOI).
//!
//! ## References
//!
//! - Marwan, N., Romano, M.C., Thiel, M., & Kurths, J. (2007).
//!   Recurrence plots for the analysis of complex systems.
//!   *Physics Reports*, 438(5-6), 237–329.

use std::collections::HashMap;
use std::fmt;

use crate::types::RecurrenceMatrix;

// ── Configuration ──────────────────────────────────────────────────────────

/// Parameters controlling RQA line-length thresholds.
#[derive(Debug, Clone)]
pub struct RqaConfig {
    /// Minimum diagonal line length for DET and ENTR (default: 2).
    pub l_min: usize,
    /// Minimum vertical line length for LAM and TT (default: 2).
    pub v_min: usize,
}

impl Default for RqaConfig {
    fn default() -> Self {
        Self { l_min: 2, v_min: 2 }
    }
}

// ── Metrics struct ─────────────────────────────────────────────────────────

/// Complete set of RQA metrics computed from a single [`RecurrenceMatrix`].
#[derive(Debug, Clone)]
pub struct RqaMetrics {
    /// Matrix dimension (number of time points).
    pub n: usize,
    /// Recurrence Rate: fraction of recurrent pairs in the upper triangle.
    pub rr: f64,
    /// Determinism: fraction of recurrence points forming diagonal lines
    /// of length ≥ `l_min` (excluding the LOI).
    pub det: f64,
    /// Length of the longest diagonal line (excluding the LOI).
    pub l_max: usize,
    /// Laminarity: fraction of recurrence points forming vertical lines
    /// of length ≥ `v_min`.
    pub lam: f64,
    /// Trapping Time: mean length of vertical lines ≥ `v_min`.
    pub tt: f64,
    /// Shannon entropy of the diagonal-line-length histogram (nats).
    pub entr: f64,
    /// Number of diagonal lines of length ≥ `l_min`.
    pub n_diag_lines: usize,
    /// Number of vertical lines of length ≥ `v_min`.
    pub n_vert_lines: usize,
    /// Histogram of diagonal line lengths (length → count).
    pub diag_hist: HashMap<usize, usize>,
    /// Histogram of vertical line lengths (length → count).
    pub vert_hist: HashMap<usize, usize>,
}

impl fmt::Display for RqaMetrics {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "RQA(n={}, RR={:.6}, DET={:.6}, L_max={}, LAM={:.6}, TT={:.4}, ENTR={:.6})",
            self.n, self.rr, self.det, self.l_max, self.lam, self.tt, self.entr,
        )
    }
}

// ── Computation ────────────────────────────────────────────────────────────

/// Compute all RQA metrics from a [`RecurrenceMatrix`].
///
/// Returns `None` if the matrix has fewer than 2 points.
pub fn compute(rm: &RecurrenceMatrix, config: &RqaConfig) -> Option<RqaMetrics> {
    let n = rm.n;
    if n < 2 {
        return None;
    }

    let rr = rm.recurrence_rate();

    // ── Diagonal lines (excluding the LOI) ─────────────────────────────
    let diag_hist = diagonal_line_histogram(rm);
    let (det, l_max, entr, n_diag_lines) =
        compute_diagonal_metrics(&diag_hist, rm, config.l_min);

    // ── Vertical lines ─────────────────────────────────────────────────
    let vert_hist = vertical_line_histogram(rm);
    let (lam, tt, n_vert_lines) =
        compute_vertical_metrics(&vert_hist, rm, config.v_min);

    Some(RqaMetrics {
        n,
        rr,
        det,
        l_max,
        lam,
        tt,
        entr,
        n_diag_lines,
        n_vert_lines,
        diag_hist,
        vert_hist,
    })
}

// ── Diagonal line extraction ───────────────────────────────────────────────

/// Extract all diagonal lines (parallel to and *excluding* the LOI)
/// and return a histogram: length → count.
///
/// A diagonal line of length `l` starting at `(i, j)` means
/// `R[i+k][j+k] == true` for `k = 0..l` and `R[i-1][j-1] == false`
/// (or out of bounds) and `R[i+l][j+l] == false` (or out of bounds).
///
/// We iterate over all diagonals `d = j - i` where `d != 0` (skip LOI).
/// For each diagonal we scan for maximal runs of `true`.
fn diagonal_line_histogram(rm: &RecurrenceMatrix) -> HashMap<usize, usize> {
    let n = rm.n;
    let mut hist: HashMap<usize, usize> = HashMap::new();

    // Upper diagonals: d = 1..n-1 → start at (0, d)
    // Lower diagonals: d = -(n-1)..=-1 → start at (-d, 0)
    // Due to symmetry, lower diagonal d mirrors upper diagonal -d,
    // so we only walk upper diagonals and double-count.
    // Actually, for correctness with the standard RQA definition which
    // counts over the full matrix (both triangles), we walk both.
    // But the standard definition counts each line once — the RP is
    // symmetric so each off-diagonal line appears in both triangles.
    // Convention: we walk upper diagonals (d > 0) only, and the
    // metrics use the full-matrix recurrence count for the denominator.

    for d in 1..n {
        // Diagonal d: cells (i, i+d) for i = 0..n-d
        let diag_len = n - d;
        let mut run = 0usize;

        for i in 0..diag_len {
            if rm.get(i, i + d) {
                run += 1;
            } else {
                if run > 0 {
                    *hist.entry(run).or_insert(0) += 1;
                }
                run = 0;
            }
        }
        // Flush final run
        if run > 0 {
            *hist.entry(run).or_insert(0) += 1;
        }
    }

    hist
}

/// Compute DET, L_max, and ENTR from the diagonal histogram.
fn compute_diagonal_metrics(
    hist: &HashMap<usize, usize>,
    rm: &RecurrenceMatrix,
    l_min: usize,
) -> (f64, usize, f64, usize) {
    // Total recurrence points in upper triangle (used as denominator for DET)
    let total_recurrence = rm.recurrence_count();

    if total_recurrence == 0 {
        return (0.0, 0, 0.0, 0);
    }

    // Points on diagonal lines ≥ l_min
    let mut points_on_lines: usize = 0;
    let mut l_max: usize = 0;
    let mut n_lines: usize = 0;

    for (&length, &count) in hist {
        if length >= l_min {
            points_on_lines += length * count;
            n_lines += count;
            if length > l_max {
                l_max = length;
            }
        }
    }

    let det = points_on_lines as f64 / total_recurrence as f64;

    // Shannon entropy of the line-length distribution (only lines ≥ l_min)
    let entr = if n_lines == 0 {
        0.0
    } else {
        let total_lines = n_lines as f64;
        let mut h = 0.0_f64;
        for (&length, &count) in hist {
            if length >= l_min && count > 0 {
                let p = count as f64 / total_lines;
                h -= p * p.ln();
            }
        }
        h
    };

    (det, l_max, entr, n_lines)
}

// ── Vertical line extraction ───────────────────────────────────────────────

/// Extract all vertical lines and return a histogram: length → count.
///
/// A vertical line at column `j` is a maximal contiguous run of `true`
/// values in `R[i][j]` for varying `i`, excluding the diagonal point
/// `(j, j)` from starting/continuing a line (the LOI is not a
/// "vertical structure").
///
/// Standard convention: vertical lines are scanned column-by-column.
/// We exclude `i == j` to avoid the LOI inflating laminarity.
fn vertical_line_histogram(rm: &RecurrenceMatrix) -> HashMap<usize, usize> {
    let n = rm.n;
    let mut hist: HashMap<usize, usize> = HashMap::new();

    for j in 0..n {
        let mut run = 0usize;
        for i in 0..n {
            if i == j {
                // LOI — break any current run
                if run > 0 {
                    *hist.entry(run).or_insert(0) += 1;
                }
                run = 0;
                continue;
            }
            if rm.get(i, j) {
                run += 1;
            } else {
                if run > 0 {
                    *hist.entry(run).or_insert(0) += 1;
                }
                run = 0;
            }
        }
        if run > 0 {
            *hist.entry(run).or_insert(0) += 1;
        }
    }

    hist
}

/// Compute LAM, TT from the vertical histogram.
fn compute_vertical_metrics(
    hist: &HashMap<usize, usize>,
    rm: &RecurrenceMatrix,
    v_min: usize,
) -> (f64, f64, usize) {
    // For LAM denominator: total recurrence points in the full matrix
    // (both triangles), excluding the diagonal.
    // Since the matrix is symmetric, full-matrix count = 2 * upper-triangle count.
    let total_recurrence = 2 * rm.recurrence_count();

    if total_recurrence == 0 {
        return (0.0, 0.0, 0);
    }

    let mut points_on_lines: usize = 0;
    let mut sum_lengths: usize = 0;
    let mut n_lines: usize = 0;

    for (&length, &count) in hist {
        if length >= v_min {
            points_on_lines += length * count;
            sum_lengths += length * count;
            n_lines += count;
        }
    }

    let lam = points_on_lines as f64 / total_recurrence as f64;
    let tt = if n_lines > 0 {
        sum_lengths as f64 / n_lines as f64
    } else {
        0.0
    };

    (lam, tt, n_lines)
}

// ── Tests ──────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::RecurrenceMatrix;

    /// Build a RecurrenceMatrix from a full n×n bool grid (row-major).
    /// Only the upper triangle is stored; diagonal is implicit.
    fn rm_from_full(n: usize, grid: &[bool]) -> RecurrenceMatrix {
        assert_eq!(grid.len(), n * n);
        let len = if n < 2 { 0 } else { n * (n - 1) / 2 };
        let mut data = vec![false; len];
        for i in 0..n {
            for j in (i + 1)..n {
                let full_idx = i * n + j;
                if grid[full_idx] {
                    let packed =
                        crate::types::DistanceMatrix::packed_index_static(n, i, j);
                    data[packed] = true;
                }
            }
        }
        RecurrenceMatrix { n, data }
    }

    // ── compute: edge cases ────────────────────────────────────────────

    #[test]
    fn compute_returns_none_for_tiny_matrix() {
        let rm = RecurrenceMatrix { n: 1, data: vec![] };
        assert!(compute(&rm, &RqaConfig::default()).is_none());
    }

    #[test]
    fn compute_returns_none_for_empty() {
        let rm = RecurrenceMatrix { n: 0, data: vec![] };
        assert!(compute(&rm, &RqaConfig::default()).is_none());
    }

    // ── Identity matrix (no recurrence off diagonal) ───────────────────

    #[test]
    fn identity_matrix_all_metrics_zero() {
        // 4×4 identity → no off-diagonal recurrence
        let rm = RecurrenceMatrix {
            n: 4,
            data: vec![false; 6],
        };
        let m = compute(&rm, &RqaConfig::default()).unwrap();
        assert_eq!(m.rr, 0.0);
        assert_eq!(m.det, 0.0);
        assert_eq!(m.l_max, 0);
        assert_eq!(m.lam, 0.0);
        assert_eq!(m.tt, 0.0);
        assert_eq!(m.entr, 0.0);
    }

    // ── Fully recurrent matrix ─────────────────────────────────────────

    #[test]
    fn fully_recurrent_4x4() {
        // All off-diagonal entries are true (6 upper-tri entries).
        let rm = RecurrenceMatrix {
            n: 4,
            data: vec![true; 6],
        };
        let m = compute(&rm, &RqaConfig::default()).unwrap();
        assert!((m.rr - 1.0).abs() < 1e-10, "RR={}", m.rr);
        // Upper diagonals:
        //   d=1: length 3 → qualifies (≥ l_min=2) → 3 points
        //   d=2: length 2 → qualifies → 2 points
        //   d=3: length 1 → below l_min → 0 points
        // DET = 5/6 ≈ 0.8333
        assert!((m.det - 5.0 / 6.0).abs() < 1e-10, "DET={}", m.det);
        assert_eq!(m.l_max, 3, "L_max={}", m.l_max);
    }

    // ── Known hand-constructed RP ──────────────────────────────────────
    //
    //     0  1  2  3  4
    // 0 [ 1  1  0  1  0 ]
    // 1 [ 1  1  1  0  0 ]
    // 2 [ 0  1  1  0  1 ]
    // 3 [ 1  0  0  1  1 ]
    // 4 [ 0  0  1  1  1 ]
    //
    // Upper triangle (i<j):
    // (0,1)=1 (0,2)=0 (0,3)=1 (0,4)=0
    // (1,2)=1 (1,3)=0 (1,4)=0
    // (2,3)=0 (2,4)=1
    // (3,4)=1
    //
    // Recurrence count (upper tri) = 5

    #[test]
    fn known_rp_recurrence_rate() {
        #[rustfmt::skip]
        let grid = vec![
            true,  true,  false, true,  false,
            true,  true,  true,  false, false,
            false, true,  true,  false, true,
            true,  false, false, true,  true,
            false, false, true,  true,  true,
        ];
        let rm = rm_from_full(5, &grid);
        let m = compute(&rm, &RqaConfig::default()).unwrap();

        // RR = 5 / 10 = 0.5
        assert!((m.rr - 0.5).abs() < 1e-10, "RR={}", m.rr);
    }

    #[test]
    fn known_rp_diagonal_lines() {
        // Same matrix as above.
        // Upper diagonals:
        //   d=1: (0,1)=T (1,2)=T (2,3)=F (3,4)=T → run of 2, then 1
        //   d=2: (0,2)=F (1,3)=F (2,4)=T → run of 1
        //   d=3: (0,3)=T (1,4)=F → run of 1
        //   d=4: (0,4)=F → nothing
        // Lines ≥ l_min=2: one line of length 2 on d=1
        #[rustfmt::skip]
        let grid = vec![
            true,  true,  false, true,  false,
            true,  true,  true,  false, false,
            false, true,  true,  false, true,
            true,  false, false, true,  true,
            false, false, true,  true,  true,
        ];
        let rm = rm_from_full(5, &grid);
        let m = compute(&rm, &RqaConfig::default()).unwrap();

        assert_eq!(m.l_max, 2, "L_max={}", m.l_max);
        assert_eq!(m.n_diag_lines, 1);
        // DET = points on qualifying lines / total recurrence = 2/5
        assert!((m.det - 0.4).abs() < 1e-10, "DET={}", m.det);
    }

    #[test]
    fn known_rp_entr_single_length() {
        // When all diagonal lines have the same length, ENTR = 0
        // (single-bin distribution).
        // Build a matrix where d=1 has exactly two lines of length 2.
        // 6×6: (0,1)=T (1,2)=T (2,3)=F (3,4)=T (4,5)=T
        // That's two runs of 2 on d=1.
        let n = 6;
        let mut rm = RecurrenceMatrix {
            n,
            data: vec![false; n * (n - 1) / 2],
        };
        // Set d=1 entries
        for &(i, j) in &[(0, 1), (1, 2), (3, 4), (4, 5)] {
            let idx =
                crate::types::DistanceMatrix::packed_index_static(n, i, j);
            rm.data[idx] = true;
        }
        let m = compute(&rm, &RqaConfig::default()).unwrap();
        // Two lines, both length 2 → p(2) = 1.0 → ENTR = -1*ln(1) = 0
        assert!((m.entr).abs() < 1e-10, "ENTR={}", m.entr);
    }

    #[test]
    fn known_rp_entr_two_lengths() {
        // d=1: (0,1)T (1,2)T (2,3)T (3,4)F (4,5)T (5,6)T → line of 3, line of 2
        let n = 7;
        let mut rm = RecurrenceMatrix {
            n,
            data: vec![false; n * (n - 1) / 2],
        };
        for &(i, j) in &[(0, 1), (1, 2), (2, 3), (4, 5), (5, 6)] {
            let idx =
                crate::types::DistanceMatrix::packed_index_static(n, i, j);
            rm.data[idx] = true;
        }
        let m = compute(&rm, &RqaConfig::default()).unwrap();
        // Two lines: lengths [3, 2]. n_lines=2, p(3)=0.5, p(2)=0.5
        // ENTR = -(0.5 ln 0.5 + 0.5 ln 0.5) = ln(2) ≈ 0.6931
        assert!(
            (m.entr - 2.0_f64.ln()).abs() < 1e-10,
            "ENTR={}, expected={}",
            m.entr,
            2.0_f64.ln()
        );
        assert_eq!(m.l_max, 3);
    }

    // ── Vertical line tests ────────────────────────────────────────────

    #[test]
    fn vertical_lines_single_column() {
        // 5×5 matrix where column 2 has vertical recurrence at rows 0,1,3,4
        // (not row 2 because that's the diagonal).
        // R[0][2]=T R[1][2]=T R[2][2]=diag R[3][2]=T R[4][2]=T
        // This creates two vertical runs of length 2 (above and below LOI).
        let n = 5;
        let mut rm = RecurrenceMatrix {
            n,
            data: vec![false; n * (n - 1) / 2],
        };
        // (0,2), (1,2) are in upper triangle (i<j)
        for &(i, j) in &[(0, 2), (1, 2)] {
            let idx =
                crate::types::DistanceMatrix::packed_index_static(n, i, j);
            rm.data[idx] = true;
        }
        // (3,2) → stored as (2,3), (4,2) → stored as (2,4)
        for &(i, j) in &[(2, 3), (2, 4)] {
            let idx =
                crate::types::DistanceMatrix::packed_index_static(n, i, j);
            rm.data[idx] = true;
        }

        let hist = vertical_line_histogram(&rm);
        // Column 2: rows 0,1 = run of 2, then LOI break, rows 3,4 = run of 2
        let count_2 = hist.get(&2).copied().unwrap_or(0);
        assert!(count_2 >= 2, "expected ≥2 vertical lines of len 2, got {count_2}");
    }

    #[test]
    fn lam_and_tt_fully_recurrent() {
        let rm = RecurrenceMatrix {
            n: 4,
            data: vec![true; 6],
        };
        let m = compute(&rm, &RqaConfig::default()).unwrap();
        // In a fully recurrent 4×4, every column has vertical runs.
        // LAM should be high (close to 1).
        assert!(m.lam > 0.5, "LAM={}", m.lam);
        assert!(m.tt >= 2.0, "TT={}", m.tt);
    }

    #[test]
    fn tt_zero_when_no_vertical_lines() {
        // Only isolated recurrence points, no vertical runs ≥ 2.
        // 5×5 with recurrence at (0,2) and (1,4) only.
        let n = 5;
        let mut rm = RecurrenceMatrix {
            n,
            data: vec![false; n * (n - 1) / 2],
        };
        let idx02 =
            crate::types::DistanceMatrix::packed_index_static(n, 0, 2);
        let idx14 =
            crate::types::DistanceMatrix::packed_index_static(n, 1, 4);
        rm.data[idx02] = true;
        rm.data[idx14] = true;

        let m = compute(&rm, &RqaConfig::default()).unwrap();
        assert_eq!(m.tt, 0.0, "TT={}", m.tt);
        assert_eq!(m.n_vert_lines, 0);
    }

    // ── l_min / v_min sensitivity ──────────────────────────────────────

    #[test]
    fn l_min_affects_det() {
        // d=1: line of length 3
        let n = 4;
        let mut rm = RecurrenceMatrix {
            n,
            data: vec![false; n * (n - 1) / 2],
        };
        for &(i, j) in &[(0, 1), (1, 2), (2, 3)] {
            let idx =
                crate::types::DistanceMatrix::packed_index_static(n, i, j);
            rm.data[idx] = true;
        }

        // l_min=2: line of 3 qualifies → DET = 3/3 = 1.0
        let cfg2 = RqaConfig { l_min: 2, v_min: 2 };
        let m2 = compute(&rm, &cfg2).unwrap();
        assert!((m2.det - 1.0).abs() < 1e-10);

        // l_min=4: line of 3 doesn't qualify → DET = 0
        let cfg4 = RqaConfig { l_min: 4, v_min: 2 };
        let m4 = compute(&rm, &cfg4).unwrap();
        assert_eq!(m4.det, 0.0);
    }

    // ── Display ────────────────────────────────────────────────────────

    #[test]
    fn display_format() {
        let rm = RecurrenceMatrix {
            n: 4,
            data: vec![true; 6],
        };
        let m = compute(&rm, &RqaConfig::default()).unwrap();
        let s = format!("{m}");
        assert!(s.contains("RQA("));
        assert!(s.contains("RR="));
        assert!(s.contains("DET="));
        assert!(s.contains("L_max="));
        assert!(s.contains("LAM="));
        assert!(s.contains("TT="));
        assert!(s.contains("ENTR="));
    }

    // ── RqaConfig ──────────────────────────────────────────────────────

    #[test]
    fn config_default() {
        let cfg = RqaConfig::default();
        assert_eq!(cfg.l_min, 2);
        assert_eq!(cfg.v_min, 2);
    }

    // ── Monotonicity: RR increases with ε ──────────────────────────────
    // (This tests the interplay between threshold and RQA.)

    #[test]
    fn rr_monotone_with_epsilon() {
        use crate::types::DistanceMatrix;

        let mut dm = DistanceMatrix::zeros(5);
        dm.set(0, 1, 1.0);
        dm.set(0, 2, 2.0);
        dm.set(0, 3, 3.0);
        dm.set(0, 4, 4.0);
        dm.set(1, 2, 1.5);
        dm.set(1, 3, 2.5);
        dm.set(1, 4, 3.5);
        dm.set(2, 3, 1.0);
        dm.set(2, 4, 2.0);
        dm.set(3, 4, 1.0);

        let cfg = RqaConfig::default();
        let mut prev_rr = 0.0_f64;

        for eps_pct in [10, 30, 50, 70, 90] {
            let eps = eps_pct as f64 / 100.0;
            let rm = dm.threshold(eps);
            let m = compute(&rm, &cfg).unwrap();
            assert!(
                m.rr >= prev_rr - 1e-10,
                "RR not monotone: eps={eps}, rr={}, prev={}",
                m.rr,
                prev_rr
            );
            prev_rr = m.rr;
        }
    }
}
