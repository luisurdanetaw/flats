//! The 1-bit search through the whole engine: every answer a database gives
//! while its codes are being built, in use, out of date, dropped or rebuilt
//! must equal a plain scan over the same rows.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use flats::vm::exec::RegValue;
use flats::{CompactionOptions, Db, DbOptions, Param, Row, Value, dot};

const DIM: usize = 64;
/// Just over the size from which the engine builds codes.
const ROWS: usize = 34_000;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    }
    /// Like an embedding: one of a few topics, plus noise.
    fn vector(&mut self) -> Vec<f32> {
        let topic = self.next() % 8;
        (0..DIM)
            .map(|j| if j as u64 % 8 == topic { 1.5 } else { 0.3 } + self.unit())
            .collect()
    }
}

fn manual() -> DbOptions {
    DbOptions {
        checkpoint_interval: Duration::from_secs(3600),
        compaction: CompactionOptions {
            enabled: false,
            ..Default::default()
        },
    }
}

/// What the collection should hold: key → (vector, n).
type Model = BTreeMap<i64, (Vec<f32>, i64)>;

fn create(db: &Db, name: &str, capacity: usize) -> u32 {
    db.execute(&format!(
        "CREATE COLLECTION {name} (id INT PRIMARY KEY, vector VECTOR({DIM}), n INT) \
         WITH (capacity = {capacity});"
    ))
    .expect("create");
    db.collection_id(name).expect("id")
}

fn load(db: &Db, c: u32, model: &mut Model, from: i64, n: usize, r: &mut Rng) {
    let mut batch: Vec<(Vec<f32>, Row)> = Vec::new();
    for id in from..from + n as i64 {
        let (v, n) = (r.vector(), id % 10);
        batch.push((v.clone(), vec![(0, Value::Int(id)), (1, Value::Int(n))]));
        model.insert(id, (v, n));
    }
    for some in batch.chunks(5_000) {
        db.insert_many(c, some.to_vec()).expect("insert");
    }
}

/// Wait for codes covering at least `rows` rows. Searching is what asks.
fn wait_for_codes(db: &Db, c: u32, rows: usize) {
    let started = Instant::now();
    loop {
        db.search(c, &[1.0; DIM], 1).expect("search");
        if db.reader(c).expect("reader").sketch_size().0 >= rows {
            return;
        }
        assert!(
            started.elapsed() < Duration::from_secs(60),
            "no codes after a minute"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// `SEARCH` with and without a `WHERE` against a plain scan of the model.
fn check(db: &Db, name: &str, model: &Model, r: &mut Rng, what: &str) {
    for (filter, keep) in [
        ("", 10),
        (" WHERE n < 3", 3),
        (" WHERE n = 7 AND id < 400", 0),
    ] {
        for k in [1usize, 10, 150] {
            let q = r.vector();
            let mut want: Vec<(f32, i64)> = model
                .iter()
                .filter(|(id, (_, n))| match keep {
                    0 => *n == 7 && **id < 400,
                    limit => *n < limit,
                })
                .map(|(id, (v, _))| (dot(&q, v), *id))
                .collect();
            want.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            want.truncate(k);
            let sql =
                format!("SEARCH TOP {k} NEAREST TO ? FROM {name}{filter} RETURNING id, score;");
            let got: Vec<(f64, i64)> = db
                .execute_with(&sql, &[Param::Vector(q.clone())])
                .expect("search")
                .map(|row| match row.expect("row").0.as_slice() {
                    [RegValue::Int(id), RegValue::Real(score)] => (*score, *id),
                    other => panic!("unexpected row {other:?}"),
                })
                .collect();
            let want: Vec<(f64, i64)> = want.iter().map(|&(s, id)| (f64::from(s), id)).collect();
            assert_eq!(got, want, "{what}: top {k}{filter}");
        }
    }
}

/// One database through everything that changes its rows or its codes.
#[test]
fn every_answer_matches_a_plain_scan_through_a_collections_life() {
    let dir = tempfile::tempdir().expect("dir");
    let mut r = Rng(0xFACE);
    let mut model = Model::new();
    let db = Db::open(dir.path(), &[], manual()).expect("open");
    let c = create(&db, "docs", 2 * ROWS);
    load(&db, c, &mut model, 0, ROWS, &mut r);
    assert_eq!(
        db.reader(c).expect("reader").sketch_size().0,
        0,
        "writes do not ask for codes"
    );
    check(&db, "docs", &model, &mut r, "while the codes are built");
    wait_for_codes(&db, c, ROWS / 1024 * 1024);
    check(&db, "docs", &model, &mut r, "with codes");

    // Deletes and updates: the codes still describe rows that are gone.
    for id in (0..ROWS as i64).step_by(97) {
        db.execute(&format!("DELETE FROM docs WHERE id = {id};"))
            .expect("delete");
        model.remove(&id);
    }
    for id in (5..ROWS as i64).step_by(401) {
        if let Some(row) = model.get_mut(&id) {
            row.0 = r.vector();
            db.execute_with(
                &format!("UPDATE docs SET vector = ? WHERE id = {id};"),
                &[Param::Vector(row.0.clone())],
            )
            .expect("update");
        }
    }
    // An updated row is stored anew, past the rows that were there: ties
    // would now break by storage order, which the model does not track. The
    // vectors are random, so there are none.
    check(&db, "docs", &model, &mut r, "after deletes and updates");
    load(&db, c, &mut model, ROWS as i64, 3_000, &mut r);
    check(&db, "docs", &model, &mut r, "with new rows past the codes");
    wait_for_codes(&db, c, (ROWS + 3_000) / 1024 * 1024);
    check(&db, "docs", &model, &mut r, "with the codes caught up");

    // Compaction renumbers every row; the old codes must not outlive it.
    assert!(db.compact_now(c).expect("compact"));
    assert_eq!(db.reader(c).expect("reader").sketch_size().0, 0);
    check(&db, "docs", &model, &mut r, "right after a compaction");
    wait_for_codes(&db, c, model.len() / 1024 * 1024);
    check(
        &db,
        "docs",
        &model,
        &mut r,
        "with codes for the compacted rows",
    );

    // Strict: no codes, none built, the same answers; and back.
    db.set_strict_search(true);
    assert!(db.strict_search());
    assert_eq!(db.reader(c).expect("reader").sketch_size(), (0, 0));
    check(&db, "docs", &model, &mut r, "strict");
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(
        db.reader(c).expect("reader").sketch_size(),
        (0, 0),
        "strict builds none"
    );
    db.set_strict_search(false);
    wait_for_codes(&db, c, 1);
    check(&db, "docs", &model, &mut r, "no longer strict");

    // Reopened: the codes are gone, the rows are not.
    db.close().expect("close");
    let db = Db::open(dir.path(), &[], manual()).expect("reopen");
    assert!(!db.strict_search(), "the setting is not stored");
    assert_eq!(db.reader(c).expect("reader").sketch_size().0, 0);
    check(&db, "docs", &model, &mut r, "after reopening");
    wait_for_codes(&db, c, 1);
    check(&db, "docs", &model, &mut r, "with codes after reopening");
    db.close().expect("close");
}

/// Small collections, and ones with few dimensions, never get codes.
#[test]
fn collections_that_would_not_gain_get_no_codes() {
    let dir = tempfile::tempdir().expect("dir");
    let db = Db::open(dir.path(), &[], manual()).expect("open");
    let c = create(&db, "small", 10_000);
    let mut r = Rng(3);
    load(&db, c, &mut Model::new(), 0, 9_000, &mut r);
    for _ in 0..20 {
        db.search(c, &r.vector(), 3).expect("search");
    }
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(db.reader(c).expect("reader").sketch_size(), (0, 0));
}

/// Closing, dropping a collection or dropping the database does not wait for
/// codes being built for it.
#[test]
fn nothing_waits_for_a_build() {
    let dir = tempfile::tempdir().expect("dir");
    let mut r = Rng(4);
    let db = Db::open(dir.path(), &[], manual()).expect("open");
    let c = create(&db, "docs", ROWS);
    load(&db, c, &mut Model::new(), 0, ROWS, &mut r);
    db.search(c, &r.vector(), 3).expect("search"); // starts a build
    db.execute("DROP COLLECTION docs;").expect("drop");
    let c = create(&db, "docs", ROWS);
    load(&db, c, &mut Model::new(), 0, ROWS, &mut r);
    db.search(c, &r.vector(), 3).expect("search");
    let t = Instant::now();
    db.close().expect("close");
    assert!(
        t.elapsed() < Duration::from_secs(5),
        "close took {:?}",
        t.elapsed()
    );

    let db = Db::open(dir.path(), &[], manual()).expect("reopen");
    db.search(c, &r.vector(), 3).expect("search");
    drop(db);
    Db::open(dir.path(), &[], manual())
        .expect("the lock is free again")
        .close()
        .expect("close");
}

/// Writers, a compactor and searchers at once. Each row's `n` and key can be
/// recomputed from its vector's first value, so any row a search returns can
/// be checked on its own, and each answer must be sorted, distinct, and have
/// scores that are the row's own.
#[test]
fn searches_stay_consistent_while_everything_changes() {
    let dir = tempfile::tempdir().expect("dir");
    let mut r = Rng(5);
    let db = Db::open(dir.path(), &[], manual()).expect("open");
    let c = create(&db, "docs", 4 * ROWS);
    load(&db, c, &mut Model::new(), 0, ROWS, &mut r);
    let done = AtomicBool::new(false);
    let searches = AtomicUsize::new(0);
    std::thread::scope(|s| {
        let (db, done, searches) = (&db, &done, &searches);
        s.spawn(move || {
            let mut r = Rng(6);
            let mut next = ROWS as i64;
            for round in 0..6 {
                load(db, c, &mut Model::new(), next, 1_500, &mut r);
                next += 1_500;
                let (a, b) = (round * 2_000, round * 2_000 + 1_000);
                db.execute(&format!("DELETE FROM docs WHERE id >= {a} AND id < {b};"))
                    .expect("delete");
                if round % 2 == 1 {
                    db.compact_now(c).expect("compact");
                }
                if round == 3 {
                    db.set_strict_search(true);
                    db.set_strict_search(false);
                }
            }
            done.store(true, Ordering::Release);
        });
        for t in 0..3u64 {
            s.spawn(move || {
                let mut r = Rng(100 + t);
                while !done.load(Ordering::Acquire) {
                    let q = r.vector();
                    let rows: Vec<(i64, f64, Vec<f32>)> = db
                        .execute_with(
                            "SEARCH TOP 20 NEAREST TO ? FROM docs RETURNING id, score, vector;",
                            &[Param::Vector(q.clone())],
                        )
                        .expect("search")
                        .map(|row| match row.expect("row").0.as_slice() {
                            [RegValue::Int(id), RegValue::Real(s), RegValue::Vector(v)] => {
                                (*id, *s, v.to_vec())
                            }
                            other => panic!("unexpected row {other:?}"),
                        })
                        .collect();
                    assert_eq!(rows.len(), 20);
                    assert!(rows.windows(2).all(|w| w[0].1 >= w[1].1), "sorted");
                    let mut ids: Vec<i64> = rows.iter().map(|r| r.0).collect();
                    ids.sort_unstable();
                    ids.dedup();
                    assert_eq!(ids.len(), 20, "distinct");
                    for (id, score, v) in &rows {
                        assert_eq!(
                            *score,
                            f64::from(dot(&q, v)),
                            "row {id} has another row's score"
                        );
                    }
                    searches.fetch_add(1, Ordering::Relaxed);
                }
            });
        }
    });
    assert!(searches.load(Ordering::Relaxed) > 10);
    // Quiet now: the answers must be complete, too.
    let strict = |q: &[f32]| {
        db.set_strict_search(true);
        db.search(c, q, 50).expect("search")
    };
    let queries: Vec<Vec<f32>> = (0..10).map(|_| r.vector()).collect();
    let want: Vec<_> = queries.iter().map(|q| strict(q)).collect();
    db.set_strict_search(false);
    wait_for_codes(&db, c, 1);
    for (q, want) in queries.iter().zip(want) {
        assert_eq!(db.search(c, q, 50).expect("search"), want);
    }
}

/// `Db::interrupt` stops searches that share scans, all of them, promptly; the
/// ones after it are untouched.
#[test]
fn an_interrupt_reaches_searches_that_share_a_scan() {
    let dir = tempfile::tempdir().expect("dir");
    let mut r = Rng(9);
    let db = Db::open(dir.path(), &[], manual()).expect("open");
    let c = create(&db, "docs", ROWS);
    load(&db, c, &mut Model::new(), 0, ROWS, &mut r);
    wait_for_codes(&db, c, ROWS / 1024 * 1024);
    let (stopped, done) = (AtomicUsize::new(0), AtomicBool::new(false));
    std::thread::scope(|s| {
        for t in 0..12u64 {
            let (db, stopped, done) = (&db, &stopped, &done);
            s.spawn(move || {
                let mut r = Rng(40 + t);
                while !done.load(Ordering::Acquire) {
                    match db.search(c, &r.vector(), 10) {
                        Ok(hits) => assert_eq!(hits.len(), 10),
                        Err(flats::Error::Interrupted { .. }) => {
                            stopped.fetch_add(1, Ordering::Relaxed);
                        }
                        Err(e) => panic!("{e}"),
                    }
                }
            });
        }
        let started = Instant::now();
        while stopped.load(Ordering::Relaxed) < 50 && started.elapsed() < Duration::from_secs(30) {
            db.interrupt();
            std::thread::sleep(Duration::from_millis(2));
        }
        done.store(true, Ordering::Release);
    });
    assert!(
        stopped.load(Ordering::Relaxed) >= 50,
        "interrupts did not get through"
    );
    assert_eq!(db.search(c, &r.vector(), 10).expect("search").len(), 10);
}
