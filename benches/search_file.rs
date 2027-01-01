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

use std::num::NonZeroUsize;
use std::time::Instant;

use flats::index::index::FlatIndex;
use flats::index::search::{SearchOptions, Strategy};

const QUERIES: usize = 50;

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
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
    let data: Vec<f32> = std::fs::read(&path)
        .expect("read vectors")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    let rows: Vec<&[f32]> = data.chunks_exact(dim).collect();
    let (rows, queries) = rows.split_at(rows.len() - QUERIES);

    let dir = tempfile::tempdir().expect("tempdir");
    let (mut w, reader) = FlatIndex::create(
        &dir.path().join("v.idx"),
        NonZeroUsize::new(dim).expect("dim"),
        rows.len(),
    )
    .expect("create");
    for (c, chunk) in rows.chunks(10_000).enumerate() {
        let batch: Vec<(u64, &[f32])> = chunk
            .iter()
            .enumerate()
            .map(|(i, v)| ((c * 10_000 + i) as u64, *v))
            .collect();
        w.write_many(&batch).expect("write");
    }
    w.sync().expect("sync");
    let started = Instant::now();
    reader.extend_sketch(&vec![u64::MAX; rows.len().div_ceil(64)], &|| false);
    let (sketched, bytes) = reader.sketch_size();
    println!(
        "1-bit codes: {sketched} rows, {:.0} MB, built in {:.1} s",
        bytes as f64 / 1e6,
        started.elapsed().as_secs_f64()
    );
    println!(
        "{path}: {} rows x {dim}, {QUERIES} held-out queries",
        rows.len()
    );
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
            for q in queries {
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
