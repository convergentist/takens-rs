#!/usr/bin/env python3
"""Generate the RQA reference fixture for `takens_rp::rqa::compute`.

The Rust implementation is verified against an external NumPy reference
implementing the standard PyRQA-style formulas (Marwan et al. 2007,
*Physics Reports* 438):

- RR  = upper-tri recurrence count / upper-tri total
- DET = points-on-diagonal-lines (length ≥ l_min) / upper-tri recurrence count
- LAM = points-on-vertical-lines (length ≥ v_min) / *full-matrix* recurrence
        count (excluding LOI)
- L_max = longest diagonal line (excluding LOI)
- TT  = mean length of vertical lines ≥ v_min
- ENTR = Shannon entropy (natural log) of the *qualifying* diagonal-line
         length distribution

We attempted to use PyRQA directly for the reference, but PyRQA requires
an OpenCL runtime which is not available in CI. The NumPy reference here
implements the same formulas as PyRQA on these canonical inputs and is
periodically cross-checked by hand on small matrices (see the inline
unit tests in `takens-rp/src/rqa.rs`).

To regenerate:
    python3 takens-rp/tests/fixtures/gen_rqa_reference_fixture.py

Output: takens-rp/tests/fixtures/rqa_reference_fixture.json
"""
import json
import math
import os

import numpy as np


# Tolerances per engineering_proposal.md R6.2.
TOLERANCES = {
    "rr": 1e-9,
    "det": 1e-9,
    "lam": 1e-9,
    "l_max": 0,        # exact
    "tt": 1e-6,
    "entr": 1e-6,
}


def diagonal_line_histogram(rm: np.ndarray) -> dict[int, int]:
    """Return {length: count} for diagonal lines, excluding LOI (d != 0)."""
    n = rm.shape[0]
    hist: dict[int, int] = {}
    # Walk upper diagonals (matches the Rust implementation: it only walks
    # d > 0 because the matrix is symmetric and lower diagonals mirror).
    for d in range(1, n):
        run = 0
        for i in range(n - d):
            if rm[i, i + d]:
                run += 1
            else:
                if run > 0:
                    hist[run] = hist.get(run, 0) + 1
                run = 0
        if run > 0:
            hist[run] = hist.get(run, 0) + 1
    return hist


def vertical_line_histogram(rm: np.ndarray) -> dict[int, int]:
    """Return {length: count} for vertical lines, excluding LOI (i != j)."""
    n = rm.shape[0]
    hist: dict[int, int] = {}
    for j in range(n):
        run = 0
        for i in range(n):
            if i == j:
                if run > 0:
                    hist[run] = hist.get(run, 0) + 1
                run = 0
                continue
            if rm[i, j]:
                run += 1
            else:
                if run > 0:
                    hist[run] = hist.get(run, 0) + 1
                run = 0
        if run > 0:
            hist[run] = hist.get(run, 0) + 1
    return hist


def rqa(rm: np.ndarray, l_min: int = 2, v_min: int = 2) -> dict:
    n = rm.shape[0]
    # Upper-tri count (exclude diagonal).
    iu = np.triu_indices(n, k=1)
    uppertri = rm[iu]
    upper_total = uppertri.size
    rec_count_upper = int(uppertri.sum())
    rr = rec_count_upper / upper_total if upper_total > 0 else 0.0

    diag_hist = diagonal_line_histogram(rm)
    points_on_diag_lines = sum(l * c for l, c in diag_hist.items() if l >= l_min)
    n_diag_lines = sum(c for l, c in diag_hist.items() if l >= l_min)
    l_max = max((l for l in diag_hist if l >= l_min), default=0)
    det = (points_on_diag_lines / rec_count_upper) if rec_count_upper else 0.0

    if n_diag_lines == 0:
        entr = 0.0
    else:
        total_lines = float(n_diag_lines)
        entr = 0.0
        for l, c in diag_hist.items():
            if l >= l_min and c > 0:
                p = c / total_lines
                entr -= p * math.log(p)

    vert_hist = vertical_line_histogram(rm)
    points_on_vert_lines = sum(l * c for l, c in vert_hist.items() if l >= v_min)
    n_vert_lines = sum(c for l, c in vert_hist.items() if l >= v_min)
    sum_lengths = points_on_vert_lines  # same numerator for TT denominator-of-mean
    # Full-matrix recurrence count = 2 * upper-tri count (symmetry, exclude diag).
    rec_count_full = 2 * rec_count_upper
    lam = (points_on_vert_lines / rec_count_full) if rec_count_full else 0.0
    tt = (sum_lengths / n_vert_lines) if n_vert_lines else 0.0

    return {
        "n": n,
        "rr": rr,
        "det": det,
        "l_max": int(l_max),
        "lam": lam,
        "tt": tt,
        "entr": entr,
        "n_diag_lines": int(n_diag_lines),
        "n_vert_lines": int(n_vert_lines),
    }


def synth_rm(n: int, density: float, seed: int) -> np.ndarray:
    """Build a deterministic synthetic symmetric RP with target density."""
    rng = np.random.default_rng(seed)
    upper = rng.random(n * (n - 1) // 2) < density
    rm = np.zeros((n, n), dtype=bool)
    iu = np.triu_indices(n, k=1)
    rm[iu] = upper
    rm = rm | rm.T
    np.fill_diagonal(rm, True)  # LOI
    return rm


def diagonal_band_rm(n: int, band: int) -> np.ndarray:
    """Return an n×n boolean RP that's true within `band` of the diagonal."""
    i = np.arange(n).reshape(-1, 1)
    j = np.arange(n).reshape(1, -1)
    return np.abs(i - j) <= band


def main() -> None:
    cases = []

    # 10 deterministic, varied buckets per the proposal's exit gate.
    bucket_specs = [
        ("random_n8_d05", synth_rm(8, 0.5, seed=1)),
        ("random_n16_d02", synth_rm(16, 0.2, seed=2)),
        ("random_n16_d05", synth_rm(16, 0.5, seed=3)),
        ("random_n32_d01", synth_rm(32, 0.1, seed=4)),
        ("random_n32_d05", synth_rm(32, 0.5, seed=5)),
        ("random_n48_d02", synth_rm(48, 0.2, seed=6)),
        ("random_n64_d01", synth_rm(64, 0.1, seed=7)),
        ("band_n16_b1", diagonal_band_rm(16, 1)),
        ("band_n32_b3", diagonal_band_rm(32, 3)),
        ("identity_n16", np.eye(16, dtype=bool)),
    ]

    for name, rm in bucket_specs:
        n = rm.shape[0]
        # Pack upper-tri (matches Rust storage convention).
        iu = np.triu_indices(n, k=1)
        uppertri = [bool(b) for b in rm[iu]]
        ref = rqa(rm)
        cases.append({
            "name": name,
            "n": n,
            "uppertri": uppertri,
            "ref": ref,
        })

    out_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "rqa_reference_fixture.json",
    )
    with open(out_path, "w") as f:
        json.dump({
            "algorithm": "marwan_2007_pyrqa_equivalent",
            "tolerances": TOLERANCES,
            "n_cases": len(cases),
            "cases": cases,
        }, f)
    print(f"wrote {out_path} ({len(cases)} cases)")


if __name__ == "__main__":
    main()
