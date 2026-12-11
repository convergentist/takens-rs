//! Full-snapshot ingest round trip.

use std::fs::File;
use std::sync::Arc;

use arrow::array::{ArrayRef, Float64Array, RecordBatch, StringArray, UInt64Array};
use arrow::datatypes::{DataType, Field, Schema};
use parquet::arrow::ArrowWriter;
use takens_rp::book::dedup_consecutive;
use takens_rp::ingest::{SnapshotTs, read_snapshots_dir};

/// Rows: (local_us, source_us, side, level, price, size).
fn write(path: &std::path::Path, rows: &[(u64, u64, &str, u64, f64, f64)]) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("orderbook_ts_us", DataType::UInt64, false),
        Field::new("symbol", DataType::Utf8, false),
        Field::new("exchange", DataType::Utf8, false),
        Field::new("side", DataType::Utf8, false),
        Field::new("level", DataType::UInt64, false),
        Field::new("price", DataType::Float64, false),
        Field::new("size", DataType::Float64, false),
        Field::new("source_orderbook_ts_us", DataType::UInt64, false),
        Field::new("local_orderbook_ts_us", DataType::UInt64, false),
        Field::new("source_orderbook_rtt_us", DataType::UInt64, false),
    ]));
    let n = rows.len();
    let cols: Vec<ArrayRef> = vec![
        Arc::new(UInt64Array::from(
            rows.iter().map(|r| r.0).collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(vec!["BTC/USDT"; n])),
        Arc::new(StringArray::from(vec!["x"; n])),
        Arc::new(StringArray::from(
            rows.iter().map(|r| r.2).collect::<Vec<_>>(),
        )),
        Arc::new(UInt64Array::from(
            rows.iter().map(|r| r.3).collect::<Vec<_>>(),
        )),
        Arc::new(Float64Array::from(
            rows.iter().map(|r| r.4).collect::<Vec<_>>(),
        )),
        Arc::new(Float64Array::from(
            rows.iter().map(|r| r.5).collect::<Vec<_>>(),
        )),
        Arc::new(UInt64Array::from(
            rows.iter().map(|r| r.1).collect::<Vec<_>>(),
        )),
        Arc::new(UInt64Array::from(
            rows.iter().map(|r| r.0).collect::<Vec<_>>(),
        )),
        Arc::new(UInt64Array::from(vec![0u64; n])),
    ];
    let batch = RecordBatch::try_new(schema.clone(), cols).unwrap();
    let mut w = ArrowWriter::try_new(File::create(path).unwrap(), schema, None).unwrap();
    w.write(&batch).unwrap();
    w.close().unwrap();
}

fn book(
    local: u64,
    src: u64,
    bid_size: f64,
) -> Vec<(u64, u64, &'static str, u64, f64, f64)> {
    vec![
        (local, src, "bid", 0, 99.0, bid_size),
        (local, src, "bid", 1, 98.0, 1.0),
        (local, src, "bid", 2, 97.0, 1.0),
        (local, src, "ask", 0, 101.0, 1.0),
        (local, src, "ask", 1, 102.0, 1.0),
        (local, src, "ask", 2, 103.0, 1.0),
    ]
}

#[test]
fn reads_dir_sorts_by_source_ts_and_dedups() {
    let dir = tempfile::tempdir().unwrap();
    let sub = dir.path().join("day");
    std::fs::create_dir(&sub).unwrap();
    // File b holds the earlier source time: global sort must fix order.
    let mut a = book(1_000, 300, 1.0);
    a.extend(book(1_100, 400, 1.0)); // duplicate book state
    write(&sub.join("b.parquet"), &a);
    let mut b = book(900, 100, 2.0);
    b.extend(book(950, 0, 3.0)); // source 0 -> local 950
    write(&dir.path().join("a.parquet"), &b);

    let (snaps, rep) = read_snapshots_dir(dir.path(), 2, SnapshotTs::Source).unwrap();
    assert_eq!(rep.files, 2);
    assert_eq!(rep.snapshots, 4);
    assert_eq!(rep.ts_fallback_local, 4); // rows with level < depth only
    let ts: Vec<u64> = snaps.iter().map(|s| s.timestamp_ns).collect();
    assert_eq!(ts, vec![100_000, 300_000, 400_000, 950_000]);
    assert!(snaps.iter().all(|s| s.bids.len() == 2 && s.asks.len() == 2));

    let (kept, dropped) = dedup_consecutive(snaps);
    assert_eq!(dropped, 1);
    assert_eq!(kept.len(), 3);
}

#[test]
fn rejects_books_shallower_than_depth() {
    let dir = tempfile::tempdir().unwrap();
    write(&dir.path().join("x.parquet"), &book(1, 1, 1.0));
    let (snaps, rep) = read_snapshots_dir(dir.path(), 4, SnapshotTs::Source).unwrap();
    assert!(snaps.is_empty());
    assert_eq!(rep.rejected, 1);
}
