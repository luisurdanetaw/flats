//! The 1M-vector search benchmark: 1,000,000 × 768 `f32`, top-10, the shape
//! of the original measurement (uniform random vectors, normalized; random
//! normalized queries).
//!
//! Builds the database once under `FLATS_BENCH_DIR` (default
//! `target/bench-1m`) and reuses it on later runs. Reports, per strategy and
//! thread count, p50/p99 latency and how many rows were re-scored from their
//! `f32` vectors — and checks every answer against the exhaustive scan, ROW
//! FOR ROW AND BIT FOR BIT, so a fast wrong answer fails the run.
//!
//! Run: `cargo bench --bench search_1m` (or with `FLATS_BENCH_ROWS=200000`
//! for a quicker look). It needs ~3.5 GB of disk and, to be meaningful, as
//! much free RAM for the page cache.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use flats::index::search::{SearchOptions, Strategy};
use flats::wal::wal::Install;
use flats::{CompactionOptions, Db, DbOptions, SearchResult, Value};
use roaring::RoaringBitmap;

const DIM: usize = 768;
const K: usize = 10;
const QUERIES: usize = 50;

/// The original benchmark's generator: xorshift64, uniform in [-0.5, 0.5).
struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    }
}
fn unit_vector(r: &mut Rng) -> Vec<f32> {
    let mut v: Vec<f32> = (0..DIM).map(|_| r.f()).collect();
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    v.iter_mut().for_each(|x| *x /= n);
    v
}

fn pct(v: &[f64], p: f64) -> f64 {
    let mut v = v.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    v[((v.len() - 1) as f64 * p).round() as usize]
}

fn same(a: &[SearchResult], b: &[SearchResult]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.id == y.id && x.score.to_bits() == y.score.to_bits())
}

fn main() {
    let rows: u64 = std::env::var("FLATS_BENCH_ROWS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1_000_000);
    let dir: PathBuf = std::env::var("FLATS_BENCH_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("target/bench-{rows}"))
        });
    let opts = DbOptions {
        checkpoint_interval: Duration::from_secs(5),
        compaction: CompactionOptions {
            enabled: false,
            ..Default::default()
        },
    };
    let db = Db::open(&dir, &[], opts).expect("open");
    let mut r = Rng(0x9E37_79B9_7F4A_7C15);
    let c = match db.collection_id("docs") {
        Ok(c) if db.reader(c).is_some_and(|rd| rd.len() as u64 == rows) => {
            println!("reusing {} ({rows} rows)", dir.display());
            // Advance the generator past the rows, so the queries match a
            // fresh build's.
            for _ in 0..rows {
                unit_vector(&mut r);
            }
            c
        }
        Ok(_) => panic!("{} holds a different data set; remove it", dir.display()),
        Err(_) => {
            db.execute(&format!(
                "CREATE COLLECTION docs (id INT PRIMARY KEY, vector VECTOR({DIM}), n INT) WITH (capacity = {rows});"
            ))
            .expect("create");
            let c = db.collection_id("docs").expect("id");
            let t = Instant::now();
            let mut o = 0;
            while o < rows {
                let end = (o + 10_000).min(rows);
                let install: Vec<Install> = (o..end)
                    .map(|i| Install {
                        ordinal: i,
                        vector: unit_vector(&mut r),
                        metadata: vec![
                            (0, Value::Int(i as i64)),
                            (1, Value::Int((i % 100) as i64)),
                        ],
                    })
                    .collect();
                db.mutate(c, RoaringBitmap::new(), install).expect("load");
                o = end;
            }
            db.checkpoint().expect("checkpoint");
            println!("built {rows} rows in {:.1} s", t.elapsed().as_secs_f64());
            c
        }
    };
    let reader = db.reader(c).expect("reader");
    let queries: Vec<Vec<f32>> = (0..QUERIES).map(|_| unit_vector(&mut r)).collect();
    println!(
        "{rows} x {DIM}, top-{K}, {QUERIES} queries; q4 kernel {:?}, f32 kernel {:?}",
        flats::simd::selected_q4_kernel(),
        flats::simd::selected_kernel()
    );

    // The reference answers: the exhaustive scan, one thread — the old code.
    let exhaustive_1 = SearchOptions {
        threads: Some(1),
        strategy: Strategy::Exhaustive,
    };
    let truth: Vec<Vec<SearchResult>> = queries
        .iter()
        .map(|q| {
            reader
                .search_with(q, K, None, None, &exhaustive_1)
                .expect("search")
                .0
        })
        .collect();

    let threads_list = [1usize, 2, 4, 8, 16];
    let mut configs: Vec<(String, SearchOptions)> = vec![("exhaustive".into(), exhaustive_1)];
    configs.push((
        "exhaustive".into(),
        SearchOptions {
            threads: Some(8),
            strategy: Strategy::Exhaustive,
        },
    ));
    for t in threads_list {
        configs.push((
            "two-pass".into(),
            SearchOptions {
                threads: Some(t),
                strategy: Strategy::Quantized,
            },
        ));
    }
    println!(
        "{:<12} {:>7} {:>9} {:>9} {:>12} {:>12} {:>10} {:>10}",
        "strategy",
        "threads",
        "p50 ms",
        "p99 ms",
        "refined p50",
        "f32 rows p50",
        "pass 1 ms",
        "pass 2 ms"
    );
    for (name, o) in &configs {
        // Warm: the first pass pulls the pages it reads into the cache.
        for q in queries.iter().take(3) {
            reader.search_with(q, K, None, None, o).expect("warm");
        }
        let mut lat = Vec::new();
        let mut rescored = Vec::new();
        let mut refined = Vec::new();
        let (mut pass1, mut pass2) = (Vec::new(), Vec::new());
        for (q, want) in queries.iter().zip(&truth) {
            let t = Instant::now();
            let (got, stats) = reader.search_with(q, K, None, None, o).expect("search");
            lat.push(t.elapsed().as_secs_f64() * 1e3);
            rescored.push(stats.rescored as f64);
            refined.push(stats.refined as f64);
            pass1.push(stats.bound_time.as_secs_f64() * 1e3);
            pass2.push(stats.rescore_time.as_secs_f64() * 1e3);
            assert!(
                same(&got, want),
                "{name} {o:?}: answer differs from the exhaustive scan"
            );
        }
        println!(
            "{name:<12} {:>7} {:>9.2} {:>9.2} {:>12.0} {:>12.0} {:>10.2} {:>10.2}",
            o.threads.unwrap_or(0),
            pct(&lat, 0.5),
            pct(&lat, 0.99),
            pct(&refined, 0.5),
            pct(&rescored, 0.5),
            pct(&pass1, 0.5),
            pct(&pass2, 0.5)
        );
    }

    // End to end, as an application calls it (liveness snapshot, default
    // options), and through V-SQL.
    let mut lat = Vec::new();
    for (q, want) in queries.iter().zip(&truth) {
        let t = Instant::now();
        let got = db.search(c, q, K).expect("search");
        lat.push(t.elapsed().as_secs_f64() * 1e3);
        assert!(
            same(&got, want),
            "Db::search differs from the exhaustive scan"
        );
    }
    println!(
        "Db::search (defaults):  p50 {:.2} ms  p99 {:.2} ms",
        pct(&lat, 0.5),
        pct(&lat, 0.99)
    );
    // Throughput: concurrent callers, each search fanning out on its own.
    for clients in [1usize, 4, 16] {
        let per = 12;
        let t = Instant::now();
        std::thread::scope(|s| {
            for i in 0..clients {
                let (db, queries) = (&db, &queries);
                s.spawn(move || {
                    for j in 0..per {
                        db.search(c, &queries[(i * per + j) % QUERIES], K)
                            .expect("search");
                    }
                });
            }
        });
        let qps = (clients * per) as f64 / t.elapsed().as_secs_f64();
        println!("{clients:>2} concurrent callers:   {qps:.0} QPS");
    }
    let filtered = |q: &[f32]| {
        format!(
            "SEARCH TOP {K} NEAREST TO [{}] FROM docs WHERE n < 10 RETURNING id, score;",
            q.iter()
                .map(|x| format!("{x:.9}"))
                .collect::<Vec<_>>()
                .join(",")
        )
    };
    let fsql = filtered(&queries[1]);
    let lat: Vec<f64> = (0..20)
        .map(|_| {
            let t = Instant::now();
            assert_eq!(db.execute(&fsql).expect("sql").count(), K);
            t.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    println!(
        "V-SQL SEARCH WHERE n < 10 (10%): p50 {:.2} ms",
        pct(&lat, 0.5)
    );
    let sql = format!(
        "SEARCH TOP {K} NEAREST TO [{}] FROM docs RETURNING id, score;",
        queries[0]
            .iter()
            .map(|x| format!("{x:.9}"))
            .collect::<Vec<_>>()
            .join(",")
    );
    let lat: Vec<f64> = (0..20)
        .map(|_| {
            let t = Instant::now();
            assert_eq!(db.execute(&sql).expect("sql").count(), K);
            t.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    println!("V-SQL SEARCH:           p50 {:.2} ms", pct(&lat, 0.5));
}
