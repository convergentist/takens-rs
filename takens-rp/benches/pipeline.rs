//! Criterion benchmarks for the takens-rp pipeline.
//!
//! Run with: `cargo bench -p takens_rp`
//!
//! Produces HTML reports in `target/criterion/` with plots of:
//! - Stage-by-stage throughput
//! - O(N²) distance computation scaling
//! - Memory footprint estimates
//! - End-to-end pipeline latency
//! - RQA computation cost

use std::hint::black_box;
use std::mem;

use criterion::{
    criterion_group, criterion_main, BatchSize, BenchmarkId, Criterion, Throughput,
};

use takens_rp::book;
use takens_rp::distance;
use takens_rp::plot;
use takens_rp::represent;
use takens_rp::rqa::{self, RqaConfig};
use takens_rp::types::*;

// ════════════════════════════════════════════════════════════════════════════
// Synthetic data generators
// ════════════════════════════════════════════════════════════════════════════

/// Generate `n_ticks` deterministic delta batches with `depth` levels per side.
/// Prices drift slowly; volumes oscillate modestly.
fn synthetic_batches(n_ticks: usize, depth: usize) -> Vec<DeltaBatch> {
    let mut batches = Vec::with_capacity(n_ticks);
    for t in 0..n_ticks {
        let drift = t as f64 * 0.01;
        let base_bid = 100.0 + drift;
        let base_ask = 101.0 + drift;

        let mut rows = Vec::with_capacity(2 * depth);
        for lvl in 0..depth {
            rows.push(DeltaRow {
                timestamp_ns: t as u64,
                side: Side::Bid,
                level: lvl,
                price: base_bid - lvl as f64 * 0.5,
                size: 10.0 + (t % 7) as f64 + lvl as f64,
            });
            rows.push(DeltaRow {
                timestamp_ns: t as u64,
                side: Side::Ask,
                level: lvl,
                price: base_ask + lvl as f64 * 0.5,
                size: 9.0 + (t % 5) as f64 + lvl as f64,
            });
        }
        batches.push(DeltaBatch {
            timestamp_ns: t as u64,
            rows,
        });
    }
    batches
}

/// Pre-compute snapshots for N ticks at given depth.
fn precomputed_snapshots(n: usize, depth: usize) -> Vec<LobSnapshot> {
    let batches = synthetic_batches(n, depth);
    book::reconstruct(&batches, depth).unwrap()
}

/// Pre-compute LobVectors for N ticks at given depth.
fn precomputed_vectors(n: usize, depth: usize) -> Vec<LobVector> {
    let snaps = precomputed_snapshots(n, depth);
    represent::vectorize(&snaps).unwrap()
}

/// Pre-compute a combined DistanceMatrix for N ticks.
fn precomputed_distance_matrix(n: usize, depth: usize) -> DistanceMatrix {
    let vecs = precomputed_vectors(n, depth);
    let (dp, dv) = distance::compute_subspace_distances(&vecs).unwrap();
    distance::combine(&dp, &dv, 0.5).unwrap()
}

// ════════════════════════════════════════════════════════════════════════════
// 1. Book reconstruction throughput — varying depth k
// ════════════════════════════════════════════════════════════════════════════

fn bench_reconstruct(c: &mut Criterion) {
    let mut group = c.benchmark_group("reconstruct");
    let n_ticks = 2000;

    for depth in [5, 10, 20, 50] {
        let batches = synthetic_batches(n_ticks, depth);

        group.throughput(Throughput::Elements(n_ticks as u64));
        group.bench_with_input(
            BenchmarkId::new("depth", depth),
            &batches,
            |b, batches| {
                b.iter(|| {
                    black_box(book::reconstruct(batches, depth).unwrap());
                });
            },
        );
    }
    group.finish();
}

// ════════════════════════════════════════════════════════════════════════════
// 2. Vectorization throughput — varying N
// ════════════════════════════════════════════════════════════════════════════

fn bench_vectorize(c: &mut Criterion) {
    let mut group = c.benchmark_group("vectorize");
    let depth = 20;

    for n in [500, 1000, 2000, 4000] {
        let snapshots = precomputed_snapshots(n, depth);

        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(
            BenchmarkId::new("N", n),
            &snapshots,
            |b, snapshots| {
                b.iter(|| {
                    black_box(represent::vectorize(snapshots).unwrap());
                });
            },
        );
    }
    group.finish();
}

// ════════════════════════════════════════════════════════════════════════════
// 3. Distance computation scaling — the O(N²) bottleneck
// ════════════════════════════════════════════════════════════════════════════

fn bench_distance_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("distance_scaling");
    let depth = 20;

    // Adjust measurement time for larger N to get stable estimates
    group.sample_size(10);

    for n in [100, 250, 500, 1000, 2000, 4000] {
        let vectors = precomputed_vectors(n, depth);

        // Throughput = N*(N-1)/2 pairwise distances computed
        let n_pairs = (n * (n - 1) / 2) as u64;
        group.throughput(Throughput::Elements(n_pairs));

        group.bench_with_input(
            BenchmarkId::new("N", n),
            &vectors,
            |b, vectors| {
                b.iter(|| {
                    black_box(
                        distance::compute_subspace_distances(vectors).unwrap(),
                    );
                });
            },
        );
    }
    group.finish();
}

// ════════════════════════════════════════════════════════════════════════════
// 4. Distance combine (α-weighting) — varying N
// ════════════════════════════════════════════════════════════════════════════

fn bench_combine(c: &mut Criterion) {
    let mut group = c.benchmark_group("combine");
    let depth = 20;

    for n in [500, 1000, 2000, 4000] {
        let vectors = precomputed_vectors(n, depth);
        let (dp, dv) = distance::compute_subspace_distances(&vectors).unwrap();

        group.throughput(Throughput::Elements((n * (n - 1) / 2) as u64));
        group.bench_with_input(
            BenchmarkId::new("N", n),
            &(&dp, &dv),
            |b, &(dp, dv)| {
                b.iter(|| {
                    black_box(distance::combine(dp, dv, 0.5).unwrap());
                });
            },
        );
    }
    group.finish();
}

// ════════════════════════════════════════════════════════════════════════════
// 5. Threshold — DistanceMatrix → RecurrenceMatrix
// ════════════════════════════════════════════════════════════════════════════

fn bench_threshold(c: &mut Criterion) {
    let mut group = c.benchmark_group("threshold");
    let depth = 20;

    for n in [500, 1000, 2000, 4000] {
        let dm = precomputed_distance_matrix(n, depth);

        group.throughput(Throughput::Elements((n * (n - 1) / 2) as u64));
        group.bench_with_input(
            BenchmarkId::new("N", n),
            &dm,
            |b, dm| {
                b.iter(|| {
                    black_box(dm.threshold(0.3));
                });
            },
        );
    }
    group.finish();
}

// ════════════════════════════════════════════════════════════════════════════
// 6. RQA computation — varying N
// ════════════════════════════════════════════════════════════════════════════

fn bench_rqa(c: &mut Criterion) {
    let mut group = c.benchmark_group("rqa");
    let depth = 20;
    let cfg = RqaConfig::default();

    group.sample_size(10);

    for n in [100, 500, 1000, 2000, 4000] {
        let dm = precomputed_distance_matrix(n, depth);
        let rm = dm.threshold(0.3);

        group.bench_with_input(
            BenchmarkId::new("N", n),
            &rm,
            |b, rm| {
                b.iter(|| {
                    black_box(rqa::compute(rm, &cfg).unwrap());
                });
            },
        );
    }
    group.finish();
}

// ════════════════════════════════════════════════════════════════════════════
// 7. RQA — varying epsilon (fixed N=1000)
// ════════════════════════════════════════════════════════════════════════════

fn bench_rqa_epsilon(c: &mut Criterion) {
    let mut group = c.benchmark_group("rqa_epsilon");
    let dm = precomputed_distance_matrix(1000, 20);
    let cfg = RqaConfig::default();

    for eps in [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9] {
        let rm = dm.threshold(eps);
        let label = format!("{:.2}", eps);

        group.bench_with_input(
            BenchmarkId::new("eps", &label),
            &rm,
            |b, rm| {
                b.iter(|| {
                    black_box(rqa::compute(rm, &cfg).unwrap());
                });
            },
        );
    }
    group.finish();
}

// ════════════════════════════════════════════════════════════════════════════
// 8. PNG rendering — continuous and binary
// ════════════════════════════════════════════════════════════════════════════

fn bench_render(c: &mut Criterion) {
    let mut group = c.benchmark_group("render");
    let depth = 20;

    for n in [100, 500, 1000, 2000] {
        let dm = precomputed_distance_matrix(n, depth);
        let rm = dm.threshold(0.3);

        group.bench_with_input(
            BenchmarkId::new("continuous/N", n),
            &dm,
            |b, dm| {
                b.iter_batched(
                    || tempfile::tempdir().unwrap(),
                    |dir| {
                        let path = dir.path().join("bench.png");
                        plot::render(dm, &path).unwrap();
                    },
                    BatchSize::PerIteration,
                );
            },
        );

        group.bench_with_input(
            BenchmarkId::new("binary/N", n),
            &rm,
            |b, rm| {
                b.iter_batched(
                    || tempfile::tempdir().unwrap(),
                    |dir| {
                        let path = dir.path().join("bench_bin.png");
                        plot::render_binary(rm, &path).unwrap();
                    },
                    BatchSize::PerIteration,
                );
            },
        );
    }
    group.finish();
}

// ════════════════════════════════════════════════════════════════════════════
// 9. End-to-end pipeline latency — full pipeline for varying N
// ════════════════════════════════════════════════════════════════════════════

fn bench_end_to_end(c: &mut Criterion) {
    let mut group = c.benchmark_group("end_to_end");
    let depth = 20;

    group.sample_size(10);

    for n in [100, 500, 1000, 2000, 4000] {
        let batches = synthetic_batches(n, depth);

        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(
            BenchmarkId::new("N", n),
            &batches,
            |b, batches| {
                b.iter_batched(
                    || tempfile::tempdir().unwrap(),
                    |dir| {
                        // Stage 2: reconstruct
                        let snaps = book::reconstruct(batches, depth).unwrap();
                        // Stage 3: vectorize
                        let vecs = represent::vectorize(&snaps).unwrap();
                        // Stage 4: distances
                        let (dp, dv) =
                            distance::compute_subspace_distances(&vecs).unwrap();
                        let dc = distance::combine(&dp, &dv, 0.5).unwrap();
                        // Stage 5: threshold + RQA
                        let rm = dc.threshold(0.3);
                        let _metrics = rqa::compute(&rm, &RqaConfig::default());
                        // Stage 6: render both continuous and binary
                        let path_c = dir.path().join("rp.png");
                        let path_b = dir.path().join("rp_bin.png");
                        plot::render(&dc, &path_c).unwrap();
                        plot::render_binary(&rm, &path_b).unwrap();
                    },
                    BatchSize::PerIteration,
                );
            },
        );
    }
    group.finish();
}

// ════════════════════════════════════════════════════════════════════════════
// 10. Memory footprint estimation
// ════════════════════════════════════════════════════════════════════════════
//
// Not a timed benchmark — prints a table of memory usage per stage.
// Criterion doesn't natively measure memory, so we compute it analytically
// and report via a custom benchmark that just materializes the data once.

fn bench_memory_footprint(c: &mut Criterion) {
    let mut group = c.benchmark_group("memory_footprint");
    let depth = 20;
    let dim = 2 * depth; // vector dimensionality

    group.sample_size(10);

    for n in [500, 1000, 2000, 4000, 8000] {
        // Compute analytical memory footprints (bytes)
        let snapshot_bytes = n
            * (mem::size_of::<u64>()        // timestamp_ns
             + mem::size_of::<f64>()        // mid
             + 2 * depth * 2 * mem::size_of::<f64>()  // bids + asks: k*(price,size) per side
             + 2 * 24); // Vec overhead (ptr+len+cap) × 2

        let vector_bytes = n
            * (mem::size_of::<u64>()                   // timestamp_ns
             + 2 * (dim * mem::size_of::<f64>() + 24)); // 2 × DVector (heap + metadata)

        let n_pairs = if n < 2 { 0 } else { n * (n - 1) / 2 };
        let distance_bytes = n_pairs * mem::size_of::<f64>() + 32; // data + struct
        // Two subspace matrices + combined
        let total_distance_bytes = 3 * distance_bytes;

        let recurrence_bytes = n_pairs * mem::size_of::<bool>() + 32;

        let pixel_bytes = n * n; // grayscale: 1 byte per pixel

        let total_peak = snapshot_bytes
            + vector_bytes
            + total_distance_bytes
            + recurrence_bytes
            + pixel_bytes;

        // Use a trivial benchmark that forces materialization so Criterion
        // records it. The point is the printed report, not timing.
        group.throughput(Throughput::Bytes(total_peak as u64));
        group.bench_with_input(
            BenchmarkId::new("peak_bytes/N", n),
            &n,
            |b, &n| {
                b.iter(|| {
                    // Just compute the analytical value — the throughput
                    // annotation carries the memory information.
                    let pairs = if n < 2 { 0 } else { n * (n - 1) / 2 };
                    black_box(pairs * mem::size_of::<f64>());
                });
            },
        );
    }

    // Print a summary table to stderr so it shows during `cargo bench`
    eprintln!("\n╔══════════════════════════════════════════════════════════╗");
    eprintln!("║            Memory Footprint Estimates (depth=20)        ║");
    eprintln!("╠═════════╦════════════╦════════════╦═══════════╦═════════╣");
    eprintln!("║    N    ║ Snapshots  ║  Vectors   ║ Distances ║  Total  ║");
    eprintln!("╠═════════╬════════════╬════════════╬═══════════╬═════════╣");

    for n in [500, 1000, 2000, 4000, 8000] {
        let snap_mb = (n * (8 + 8 + 2 * depth * 16 + 48)) as f64 / 1_048_576.0;
        let vec_mb = (n * (8 + 2 * (dim * 8 + 24))) as f64 / 1_048_576.0;
        let n_pairs = if n < 2 { 0 } else { n * (n - 1) / 2 };
        let dist_mb = (3 * (n_pairs * 8 + 32)) as f64 / 1_048_576.0;
        let total_mb = snap_mb + vec_mb + dist_mb;
        eprintln!(
            "║ {:>7} ║ {:>7.2} MB ║ {:>7.2} MB ║ {:>6.1} MB ║ {:>4.0} MB ║",
            n, snap_mb, vec_mb, dist_mb, total_mb
        );
    }

    eprintln!("╚═════════╩════════════╩════════════╩═══════════╩═════════╝");
    eprintln!("  Distance matrices dominate: O(N²) × 8 bytes × 3 matrices");
    eprintln!();

    group.finish();
}

// ════════════════════════════════════════════════════════════════════════════
// Criterion group registration
// ════════════════════════════════════════════════════════════════════════════

criterion_group!(
    benches,
    bench_reconstruct,
    bench_vectorize,
    bench_distance_scaling,
    bench_combine,
    bench_threshold,
    bench_rqa,
    bench_rqa_epsilon,
    bench_render,
    bench_end_to_end,
    bench_memory_footprint,
);

criterion_main!(benches);
