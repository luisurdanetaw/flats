//! Exact search over a file of real embeddings: the 1-bit and two-pass searches against
//! the exhaustive scan. Random vectors (`search_1m`) are close to the best
//! case for the 4-bit bounds; embeddings cluster, so measure those too.
//!
//! The file is raw little-endian `f32`, row after row. Its last 50 rows are
//! held out as queries and everything before them is indexed. Every answer is
//! checked bit for bit against the exhaustive scan.
//!
//! Run: `FLATS_BENCH_VECTORS=/path/to/rows.f32 FLATS_BENCH_DIM=768 \
//!       cargo bench --bench search_file`
//! Without `FLATS_BENCH_VECTORS` it does nothing.

use std::io::Read;
use std::num::NonZeroUsize;
use std::time::Instant;

use flats::index::index::{FlatIndex, Reader};
use flats::index::search::{SearchOptions, Strategy};

const QUERIES: usize = 50;

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Callers that each search as fast as they can: how many searches per second
/// that makes, and how long one takes. "Apart": each caller scans for itself,
/// on its own thread; "shared": the default.
fn throughput(reader: &Reader, queries: &[&[f32]]) {
    println!("concurrent callers, top 10:");
    println!(
        "{:>8} {:>12} {:>9} {:>12} {:>9} {:>9} {:>8}",
        "callers", "apart /s", "p50 ms", "shared /s", "p50 ms", "p99 ms", "sharing"
    );
    for callers in [1usize, 2, 4, 8, 16, 32, 64] {
        let run = |threads: Option<usize>| {
            let opts = SearchOptions {
                threads,
                strategy: Strategy::Auto,
            };
            let started = Instant::now();
            let time = std::time::Duration::from_millis(1200);
            let parts: Vec<(Vec<f64>, usize)> = std::thread::scope(|s| {
                let handles: Vec<_> = (0..callers)
                    .map(|c| {
                        let opts = &opts;
                        s.spawn(move || {
                            let (mut ms, mut shared) = (Vec::new(), 0);
                            for q in queries.iter().cycle().skip(c * 7) {
                                let t = Instant::now();
                                if t - started > time {
                                    break;
                                }
                                let (_, stats) =
                                    reader.search_with(q, 10, None, None, opts).expect("search");
                                ms.push(t.elapsed().as_secs_f64() * 1e3);
                                shared += stats.shared;
                            }
                            (ms, shared)
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().expect("caller"))
                    .collect()
            });
            let seconds = started.elapsed().as_secs_f64();
            let shared: usize = parts.iter().map(|p| p.1).sum();
            let mut ms: Vec<f64> = parts.into_iter().flat_map(|p| p.0).collect();
            let n = ms.len();
            let p50 = median(&mut ms); // sorts
            (
                n as f64 / seconds,
                p50,
                ms[n * 99 / 100],
                shared as f64 / n as f64,
            )
        };
        let (apart, apart_p50, _, _) = run(Some(1));
        let (shared, p50, p99, sharing) = run(None);
        println!(
            "{callers:>8} {apart:>12.0} {apart_p50:>9.2} {shared:>12.0} {p50:>9.2} {p99:>9.2} {sharing:>8.1}"
        );
    }
}

fn main() {
    let Ok(path) = std::env::var("FLATS_BENCH_VECTORS") else {
        println!("search_file: set FLATS_BENCH_VECTORS and FLATS_BENCH_DIM to run");
        return;
    };
    let dim: usize = std::env::var("FLATS_BENCH_DIM")
        .expect("FLATS_BENCH_DIM")
        .parse()
        .expect("FLATS_BENCH_DIM is a number");
    // Streamed, so that a file as large as memory works: only the queries and
    // one batch are held.
    let bytes_per_row = dim * 4;
    let mut file = std::fs::File::open(&path).expect("open vectors");
    let total = file.metadata().expect("metadata").len() as usize / bytes_per_row;
    let rows = total - QUERIES;
    let mut read = |n: usize| -> Vec<f32> {
        let mut bytes = vec![0u8; n * bytes_per_row];
        file.read_exact(&mut bytes).expect("read vectors");
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    };

    let dir = tempfile::tempdir().expect("tempdir");
    let (mut w, reader) = FlatIndex::create(
        &dir.path().join("v.idx"),
        NonZeroUsize::new(dim).expect("dim"),
        rows,
    )
    .expect("create");
    let mut at = 0;
    while at < rows {
        let some = read((rows - at).min(10_000));
        let batch: Vec<(u64, &[f32])> = some
            .chunks_exact(dim)
            .enumerate()
            .map(|(i, v)| ((at + i) as u64, v))
            .collect();
        w.write_many(&batch).expect("write");
        at += batch.len();
    }
    let queries = read(QUERIES);
    let queries: Vec<&[f32]> = queries.chunks_exact(dim).collect();
    w.sync().expect("sync");
    let started = Instant::now();
    reader.extend_sketch(&vec![u64::MAX; rows.div_ceil(64)], &|| false);
    let (sketched, bytes) = reader.sketch_size();
    println!(
        "1-bit codes: {sketched} rows, {:.0} MB, built in {:.1} s",
        bytes as f64 / 1e6,
        started.elapsed().as_secs_f64()
    );
    println!("{path}: {rows} rows x {dim}, {QUERIES} held-out queries");
    println!(
        "{:>5} {:>7} {:>13} {:>11} {:>9} {:>9} {:>8} {:>8} {:>8}",
        "k",
        "threads",
        "exhaustive ms",
        "two-pass ms",
        "1-bit ms",
        "p95",
        "looked",
        "refined",
        "f32 rows"
    );
    throughput(&reader, &queries);
    if std::env::var_os("QUICK").is_some() {
        return;
    }
    for k in [10usize, 100] {
        for threads in [1usize, 8] {
            let run = |q: &[f32], strategy| {
                let opts = SearchOptions {
                    threads: Some(threads),
                    strategy,
                };
                let t = Instant::now();
                let (hits, stats) = reader.search_with(q, k, None, None, &opts).expect("search");
                (t.elapsed().as_secs_f64() * 1e3, hits, stats)
            };
            for q in queries.iter().take(3) {
                run(q, Strategy::Exhaustive);
                run(q, Strategy::Strict);
                run(q, Strategy::Auto);
            }
            let (mut full, mut two, mut one) = (Vec::new(), Vec::new(), Vec::new());
            let (mut looked, mut refined, mut rescored) = (Vec::new(), Vec::new(), Vec::new());
            let mut sketched = 0;
            for q in &queries {
                let (a, want, _) = run(q, Strategy::Exhaustive);
                let (b, strict, _) = run(q, Strategy::Strict);
                let (c, auto, stats) = run(q, Strategy::Auto);
                for got in [strict, auto] {
                    assert!(
                        got.len() == want.len()
                            && got.iter().zip(&want).all(
                                |(x, y)| x.id == y.id && x.score.to_bits() == y.score.to_bits()
                            ),
                        "answer differs from the exhaustive scan"
                    );
                }
                full.push(a);
                two.push(b);
                one.push(c);
                sketched += usize::from(stats.sketched);
                if std::env::var_os("FLATS_BENCH_DECLINED").is_some() && !stats.sketched {
                    let (d, _, forced) = run(q, Strategy::Sketched);
                    println!(
                        "  declined: {c:.2} ms, 1-bit would be {d:.2} ms ({} looked)",
                        forced.looked
                    );
                }
                looked.push(stats.looked as f64);
                refined.push(stats.refined as f64);
                rescored.push(stats.rescored as f64);
            }
            println!(
                "{k:>5} {threads:>7} {:>13.2} {:>11.2} {:>9.2} {:>9.2} {:>8.0} {:>8.0} {:>8.0}   (1-bit used for {sketched} of {QUERIES})",
                median(&mut full),
                median(&mut two),
                median(&mut one),
                one[one.len() * 95 / 100], // sorted by `median`
                median(&mut looked),
                median(&mut refined),
                median(&mut rescored)
            );
        }
    }
}
