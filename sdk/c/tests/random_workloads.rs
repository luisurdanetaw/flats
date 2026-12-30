//! Random workloads for every SDK, in the case format of `sdk/conformance`.
//!
//! The simulator of the engine's own differential test (`tests/sim`) makes up
//! the operations. Each runs through the C ABI and through the Rust API, on a
//! database each: the two must give the same rows, and what the simulator's
//! model expects. The C ABI's answers are then written out as a case, and the
//! runner of each SDK replays it (`FLATS_CONFORMANCE`); `fuzz/sdk_diff.sh`
//! does all of that.
//!
//! * `FLATS_SDK_SEEDS`: workloads to make (default 3)
//! * `FLATS_SIM_SEED_BASE`: the first seed (default 0)
//! * `FLATS_SDK_OPS`: operations per workload (default 200)
//! * `FLATS_SDK_OUT`: the directory to write `seed-<n>.txt` files to. Without
//!   it nothing is written, and only C and Rust are compared.

mod conformance_driver;
#[path = "../../../tests/sim/mod.rs"]
mod sim;

use std::collections::BTreeMap;
use std::path::Path;

use conformance_driver::{Driver, Outcome, Step, Value, write_step};
use flats::{Db, Param, RegValue};
use sim::{CmpOp, Coll, Expect, Lit, Model, Op, Pred, Projection, ReadExpect, Rng};

fn value(lit: &Lit) -> Value {
    match lit {
        Lit::Int(i) => Value::Int((*i).into()),
        Lit::Float(f) | Lit::BadFloat(f) => Value::Float(*f),
        Lit::Text(s) => Value::Text(s.clone().into_bytes()),
        Lit::Vector(v) => Value::Vector(v.clone()),
    }
}

fn param(p: &Param) -> Value {
    match p {
        Param::Int(i) => Value::Int((*i).into()),
        Param::Float(f) => Value::Float(*f),
        Param::Text(s) => Value::Text(s.clone().into_bytes()),
        Param::Vector(v) => Value::Vector(v.clone()),
    }
}

/// What a language with one number type can't pass as a FLOAT: Node sends a
/// whole number as an INT. That only matters where the statement must be
/// refused for its type, and for -0.0 (a known bug, see `cases.txt`).
fn ambiguous(p: &Param, refused: bool) -> bool {
    matches!(p, Param::Float(f) if f.fract() == 0.0 && (refused || (*f == 0.0 && f.is_sign_negative())))
}

/// The statement, with about 40% of its values as parameters.
fn statement(op: &Op, rng: &mut Rng, refused: bool) -> (String, Vec<Param>) {
    let (sql, params) = sim::render(op, Rng::new(rng.next()), 40).expect("a statement");
    if params.iter().any(|p| ambiguous(p, refused)) {
        return sim::render(op, Rng::new(0), 0).expect("a statement");
    }
    (sql, params)
}

/// The text and values of a WHERE: what `search` takes.
fn filter(coll: &str, pred: &Pred, rng: &mut Rng, refused: bool) -> (String, Vec<Param>) {
    let delete = Op::Delete {
        coll: coll.into(),
        pred: pred.clone(),
    };
    let (sql, params) = statement(&delete, rng, refused);
    let text = sql
        .strip_prefix(&format!("DELETE FROM {coll} WHERE "))
        .and_then(|s| s.strip_suffix(';'))
        .expect("the shape sim::render gives a DELETE");
    (text.into(), params)
}

/// Can a batch carry this INSERT? A row is a map, so no column twice. The C
/// call for a vector takes no column name, so C can't refuse a wrong one.
fn fits_a_batch(model: &Model, coll: &str, cols: &[String], rows: &[Vec<Lit>]) -> bool {
    let mut names = cols.to_vec();
    names.sort();
    names.dedup();
    let takes_a_vector = |name: &str| {
        model.colls.get(coll).is_none_or(|c| {
            let col = c.schema.cols.iter().find(|c| c.name == name);
            col.is_some_and(|c| matches!(c.ty, sim::Ty::Vector(_)))
        })
    };
    names.len() == cols.len()
        && rows
            .iter()
            .flat_map(|row| cols.iter().zip(row))
            .all(|(col, v)| match v {
                Lit::Vector(_) => takes_a_vector(col),
                _ => true,
            })
}

/// `op` as an SDK call: usually a statement, sometimes a helper for it.
fn step_for(op: &Op, model: &Model, rng: &mut Rng, refused: bool) -> Option<Step> {
    match op {
        Op::Insert { coll, cols, rows } | Op::Upsert { coll, cols, rows }
            if rng.chance(60) && fits_a_batch(model, coll, cols, rows) =>
        {
            return Some(Step::Write {
                upsert: matches!(op, Op::Upsert { .. }),
                coll: coll.clone(),
                cols: cols.clone(),
                rows: rows
                    .iter()
                    .map(|r| r.iter().map(|v| Some(value(v))).collect())
                    .collect(),
            });
        }
        Op::Search {
            coll,
            k,
            query: query @ Lit::Vector(_),
            pred,
            returning,
        } if rng.chance(50) => {
            let (text, params) = match pred {
                Some(p) => {
                    let (text, params) = filter(coll, p, rng, refused);
                    (Some(text), params)
                }
                None => (None, Vec::new()),
            };
            return Some(Step::Search {
                coll: coll.clone(),
                k: *k,
                filter: text,
                returning: returning.clone(),
                vector: value(query),
                params: params.iter().map(param).collect(),
            });
        }
        Op::Reopen | Op::Crash => return Some(Step::Reopen),
        Op::Backup => return Some(Step::Backup),
        // The SDKs have no call for these.
        Op::Checkpoint | Op::Compact(_) => return None,
        _ => {}
    }
    let (sql, params) = statement(op, rng, refused);
    let params = params.iter().map(param).collect();
    let read = matches!(op, Op::Select { .. } | Op::Search { .. });
    Some(if read && rng.chance(40) {
        Step::Query {
            chunk: 1 + rng.below(40) as usize,
            sql,
            params,
        }
    } else {
        Step::Exec { sql, params }
    })
}

/// The Rust API's answer to `op`. Errors carry no kind.
fn rust_answer(db: &Db, op: &Op) -> Result<Outcome, String> {
    let (sql, params) = sim::render(op, Rng::new(1), 0).expect("a statement");
    let stream = db.execute_with(&sql, &params).map_err(|e| e.to_string())?;
    let columns = stream.labels().to_vec();
    let mut rows = Vec::new();
    for row in stream {
        let row = row.map_err(|e| e.to_string())?;
        rows.push(
            row.0
                .iter()
                .map(|v| match v {
                    RegValue::Int(i) => Value::Int((*i).into()),
                    RegValue::Real(f) => Value::Float(*f),
                    RegValue::Str(s) => Value::Text(s.as_bytes().to_vec()),
                    RegValue::Vector(v) => Value::Vector(v.to_vec()),
                    other => panic!("unexpected value in a result: {other:?}"),
                })
                .collect(),
        );
    }
    Ok(if columns.is_empty() {
        Outcome::Ok
    } else {
        Outcome::Rows { columns, rows }
    })
}

/// Does the C ABI's answer fit the model and the Rust API's?
fn compare(op: &Op, expect: &Expect, c: &Outcome, rust: &Result<Outcome, String>) -> bool {
    let as_rust = match (c, rust) {
        (Outcome::Error(_), Err(_)) => true,
        (Outcome::Count(_), Ok(Outcome::Ok)) => true,
        (c, Ok(rust)) => c == rust,
        _ => false,
    };
    let as_model = match (expect, c) {
        (Expect::Error, c) => matches!(c, Outcome::Error(_)),
        (Expect::Ok, Outcome::Count(n)) => match op {
            Op::Insert { rows, .. } | Op::Upsert { rows, .. } => *n == rows.len() as u64,
            _ => false,
        },
        (Expect::Ok, c) => *c == Outcome::Ok,
        (Expect::Read(want), Outcome::Rows { columns, rows }) => match want {
            ReadExpect::Ranked {
                labels,
                k,
                candidates,
                ..
            } => columns == labels && rows.len() == candidates.len().min(*k),
            ReadExpect::Rows {
                labels,
                rows: every,
            } => {
                let window = match op {
                    Op::Select { window, .. } => *window,
                    _ => None,
                };
                let count = match window {
                    Some((limit, offset)) => every
                        .len()
                        .saturating_sub(offset as usize)
                        .min(limit as usize),
                    None => every.len(),
                };
                columns == labels && rows.len() == count
            }
        },
        _ => false,
    };
    as_rust && as_model
}

/// `key = value` naming a live row, or now and then a key nobody holds.
fn a_key(c: &Coll, rng: &mut Rng) -> (Lit, Pred) {
    let at = c.schema.cols.iter().position(|c| c.pk).expect("a key");
    let n = rng.below(c.rows.len() as u64 + 1) as usize;
    let key = match c.rows.values().nth(n) {
        Some(row) => row[at].clone(),
        None if c.schema.cols[at].ty == sim::Ty::Int => Lit::Int(rng.next() as i64),
        None => Lit::Text("nobody's key".into()),
    };
    let pred = Pred::Cmp {
        col: c.schema.cols[at].name.clone(),
        op: CmpOp::Eq,
        lit: key.clone(),
        flipped: false,
    };
    (key, pred)
}

/// One workload as a case.
fn workload(seed: u64, n_ops: usize) -> String {
    let mut rng = Rng::new(seed ^ 0x5DC5);
    let mut model = Model::default();
    let mut c = Driver::new();
    let dir = tempfile::tempdir().expect("tempdir");
    let rust = Db::open(dir.path().join("db"), &[], sim::opts()).expect("open");
    let mut out = format!("case\tseed {seed}, {n_ops} operations\n");
    let mut record = |step: &Step, outcome: &Outcome| write_step(&mut out, step, outcome);

    for op in sim::gen_workload(seed, n_ops) {
        let expect = model.apply(&op);
        let refused = matches!(expect, Expect::Error);
        if let Some(step) = step_for(&op, &model, &mut rng, refused) {
            let got = c.run(&step);
            if !matches!(step, Step::Reopen | Step::Backup) {
                let rust = rust_answer(&rust, &op);
                assert!(
                    compare(&op, &expect, &got, &rust),
                    "seed {seed}: {step:?}\n  C     {got:?}\n  Rust  {rust:?}\n  model {expect:?}"
                );
            }
            record(&step, &got);
        }

        // The helpers no operation of the simulator stands for.
        let colls: Vec<&Coll> = model.colls.values().collect();
        if colls.is_empty() {
            continue;
        }
        let coll = (*rng.pick(&colls)).clone();
        let name = coll.schema.name.clone();
        match rng.below(100) {
            0..=5 => {
                let (key, pred) = a_key(&coll, &mut rng);
                let step = Step::Get {
                    coll: name.clone(),
                    key: value(&key),
                };
                let got = c.run(&step);
                // The same row as a SELECT of every column, in their order.
                let every = coll.schema.cols.iter().map(|c| c.name.clone()).collect();
                let select = Op::Select {
                    coll: name,
                    proj: Projection::Cols(every),
                    pred: Some(pred),
                    window: None,
                };
                let want = match rust_answer(&rust, &select).expect("a valid SELECT") {
                    Outcome::Rows { rows, .. } if rows.is_empty() => Outcome::None,
                    found => found,
                };
                assert_eq!(got, want, "seed {seed}: {step:?}");
                record(&step, &got);
            }
            6..=8 => {
                let (key, pred) = a_key(&coll, &mut rng);
                let step = Step::Delete {
                    coll: name.clone(),
                    key: value(&key),
                };
                let got = c.run(&step);
                let delete = Op::Delete { coll: name, pred };
                model.apply(&delete);
                rust_answer(&rust, &delete).expect("a valid DELETE");
                assert_eq!(got, Outcome::Ok, "seed {seed}: {step:?}");
                record(&step, &got);
            }
            9..=10 => {
                let got = c.run(&Step::Collections);
                let Outcome::Rows { rows, .. } = &got else {
                    panic!("seed {seed}: collections gave {got:?}");
                };
                let counts: BTreeMap<_, _> = rows
                    .iter()
                    .map(|r| (format!("{:?}", r[0]), r[3].clone()))
                    .collect();
                let want: BTreeMap<_, _> = model
                    .colls
                    .iter()
                    .map(|(name, c)| {
                        let name = Value::Text(name.clone().into_bytes());
                        (format!("{name:?}"), Value::Int(c.rows.len() as i128))
                    })
                    .collect();
                assert_eq!(counts, want, "seed {seed}: collections");
                record(&Step::Collections, &got);
            }
            11 => {
                let step = Step::Describe { coll: name };
                let got = c.run(&step);
                assert!(matches!(got, Outcome::Rows { .. }), "seed {seed}: {got:?}");
                record(&step, &got);
            }
            _ => {}
        }
    }

    // Every row the C ABI wrote, against the model.
    let (path, _files) = c.into_files();
    let written = Db::open(&path, &[], sim::opts()).expect("open what C wrote");
    sim::verify_db(&written, &model).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
    written.close().expect("close");
    out
}

#[test]
fn c_agrees_with_rust_on_random_workloads() {
    let base = sim::env_u64("FLATS_SIM_SEED_BASE", 0);
    let n_ops = sim::env_u64("FLATS_SDK_OPS", 200) as usize;
    let dir = std::env::var_os("FLATS_SDK_OUT");
    for seed in base..base + sim::env_u64("FLATS_SDK_SEEDS", 3) {
        let case = workload(seed, n_ops);
        // Read back what was written: a value the format garbles must not
        // turn into a wrong expectation for the other SDKs.
        let steps = conformance_driver::parse(&case).remove(0).steps;
        let mut again = String::from(case.split_inclusive('\n').next().expect("a line"));
        for (step, outcome, _) in &steps {
            write_step(&mut again, step, outcome);
        }
        assert!(
            case == again,
            "seed {seed}: the case does not read back as written"
        );
        if let Some(dir) = &dir {
            std::fs::create_dir_all(dir).expect("create the output directory");
            let file = Path::new(dir).join(format!("seed-{seed}.txt"));
            std::fs::write(file, case).expect("write the case");
        }
    }
}

#[test]
fn the_workloads_use_every_call() {
    // A guard on the guard: every call an SDK has must turn up, and each kind
    // of answer.
    let all: String = (0..4).map(|seed| workload(seed, 400)).collect();
    for start in [
        "exec\t",
        "query\t",
        "search\t",
        "insert\t",
        "upsert\t",
        "get\t",
        "delete\t",
        "collections\n",
        "describe\t",
        "reopen\n",
        "backup\n",
        "=\tok\n",
        "=\tnone\n",
        "=\tcount\t",
        "=\trows\t",
        "=\terror\tinvalid\n",
        "=\terror\tquery\n",
        "=\terror\tengine\n",
    ] {
        let n = all
            .split_inclusive('\n')
            .filter(|l| l.starts_with(start))
            .count();
        assert!(n > 0, "no line starts with {start:?}");
    }
}
