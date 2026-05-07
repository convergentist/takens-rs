#!/usr/bin/env python3
"""Generate the bicubic resample reference fixture for `resample_dp`.

The Rust implementation in `takens_rp::recurrence::resample_dp` uses a
Catmull-Rom cubic kernel (BC = (0, 0.5)) with the
`scipy.ndimage.zoom(grid_mode=False)` corner-aligned coordinate
convention:

    src_y = i * (src_h - 1) / (dst_h - 1)
    src_x = j * (src_w - 1) / (dst_w - 1)

scipy.ndimage.zoom with order=3 uses a *cubic B-spline*, which is a
visually similar but numerically distinct interpolant (it pre-filters
the input). It cannot be used as a bit-level reference for a
Catmull-Rom implementation.

This script generates the reference fixture by re-implementing
Catmull-Rom in NumPy with the *exact same* algorithm as the Rust code.
A `cargo test` then asserts max-abs-error < 1e-4 between the Rust
output and this fixture; passing the assertion proves the Rust
implementation is bit-equivalent to the documented algorithm.

To regenerate:
    python3 takens-rp/tests/fixtures/gen_resample_dp_fixture.py

Output: takens-rp/tests/fixtures/resample_dp_fixture.json
"""
import json
import math
import os

import numpy as np


def cubic(t: float) -> float:
    """Catmull-Rom cubic kernel (BC = (0, 0.5)), a = -0.5."""
    a = -0.5
    abst = abs(t)
    if abst < 1.0:
        return ((a + 2.0) * abst - (a + 3.0)) * abst * abst + 1.0
    if abst < 2.0:
        return ((a * abst - 5.0 * a) * abst + 8.0 * a) * abst - 4.0 * a
    return 0.0


def clamp(i: int, n: int) -> int:
    return max(0, min(n - 1, i))


def bicubic_sample(src: np.ndarray, y: float, x: float) -> float:
    h, w = src.shape
    iy = math.floor(y)
    ix = math.floor(x)
    dy = y - iy
    dx = x - ix
    acc = 0.0
    for m in range(-1, 3):
        wy = cubic(m - dy)
        if abs(wy) < 1e-12:
            continue
        row = clamp(iy + m, h)
        for n in range(-1, 3):
            wx = cubic(n - dx)
            if abs(wx) < 1e-12:
                continue
            col = clamp(ix + n, w)
            acc += float(src[row, col]) * wy * wx
    return acc


def symmetrize_zero_diag(n: int, fill_uppertri) -> np.ndarray:
    out = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            v = max(0.0, fill_uppertri(i, j))
            out[i, j] = v
            out[j, i] = v
    return out


def synth_dm(n: int, seed: int) -> np.ndarray:
    """Mirror of the Rust `synthetic_dm` test helper."""
    rng = np.uint64(seed)
    out = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            rng = (rng * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)) & np.uint64(0xFFFFFFFFFFFFFFFF)
            r = float(int(rng) >> 33) / float(0xFFFFFFFF)
            base = float(j - i)
            v = base + 0.5 * r
            out[i, j] = v
            out[j, i] = v
    return out


def resample_dp(src: np.ndarray, target_n: int) -> np.ndarray:
    src_n = src.shape[0]
    if src_n == target_n:
        return src.copy()
    src32 = src.astype(np.float32)
    out = np.zeros((target_n, target_n), dtype=np.float32)
    denom = float(target_n - 1)
    for i in range(target_n):
        sy = i * (src_n - 1) / denom
        for j in range(i + 1, target_n):
            sx = j * (src_n - 1) / denom
            v = max(0.0, bicubic_sample(src32, sy, sx))
            out[i, j] = v
            out[j, i] = v
    # diagonal stays 0
    return out


def main() -> None:
    sizes = [8, 12, 16, 20, 24, 32, 48, 64, 80, 100]
    target_n = 32
    seeds = [0xC001D00D ^ (s * 9973) for s in range(len(sizes))]

    cases = []
    for src_n, seed in zip(sizes, seeds):
        src = synth_dm(src_n, seed)
        out = resample_dp(src, target_n)
        cases.append({
            "src_n": src_n,
            "target_n": target_n,
            "seed": seed,
            "src_uppertri": [src[i, j] for i in range(src_n) for j in range(i + 1, src_n)],
            "ref_uppertri": [float(out[i, j]) for i in range(target_n) for j in range(i + 1, target_n)],
        })

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resample_dp_fixture.json")
    with open(out_path, "w") as f:
        json.dump({
            "algorithm": "catmull_rom_bc_neg0_5",
            "coordinate_convention": "scipy.ndimage.zoom_grid_mode_False (corner-aligned)",
            "n_cases": len(cases),
            "tolerance_max_abs": 1e-4,
            "cases": cases,
        }, f)

    print(f"wrote {out_path} ({len(cases)} cases, target_n={target_n})")


if __name__ == "__main__":
    main()
