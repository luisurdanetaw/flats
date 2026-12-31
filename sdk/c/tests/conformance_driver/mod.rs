//! The case format of `sdk/conformance` (see its README) and a driver that
//! runs one operation through the C ABI.

#![allow(dead_code)] // each test binary uses a different slice of this module

use std::ffi::{CStr, CString, c_char};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::ptr;

use flats_c::*;

/// One value, as the files write it.
#[derive(Clone, Debug)]
pub enum Value {
    /// `i128`, so a file can hold an integer that does not fit an INT.
    Int(i128),
    Float(f64),
    /// Bytes, so a file can hold text that is not Unicode.
    Text(Vec<u8>),
    Vector(Vec<f32>),
}

impl PartialEq for Value {
    /// Bit for bit: -0.0 is not 0.0.
    fn eq(&self, other: &Value) -> bool {
        match (self, other) {
            (Value::Int(a), Value::Int(b)) => a == b,
            (Value::Float(a), Value::Float(b)) => a.to_bits() == b.to_bits(),
            (Value::Text(a), Value::Text(b)) => a == b,
            (Value::Vector(a), Value::Vector(b)) => a
                .iter()
                .map(|x| x.to_bits())
                .eq(b.iter().map(|x| x.to_bits())),
            _ => false,
        }
    }
}

/// One operation.
#[derive(Clone, Debug)]
pub enum Step {
    Exec {
        sql: String,
        params: Vec<Value>,
    },
    Query {
        chunk: usize,
        sql: String,
        params: Vec<Value>,
    },
    Search {
        coll: String,
        k: i64,
        filter: Option<String>,
        returning: Option<Vec<String>>,
        vector: Value,
        params: Vec<Value>,
    },
    Write {
        upsert: bool,
        coll: String,
        cols: Vec<String>,
        /// `None` leaves the column out of that row.
        rows: Vec<Vec<Option<Value>>>,
    },
    Get {
        coll: String,
        key: Value,
    },
    Delete {
        coll: String,
        key: Value,
    },
    Collections,
    Describe {
        coll: String,
    },
    Reopen,
    Backup,
}

/// What an operation did.
#[derive(Clone, Debug, PartialEq)]
pub enum Outcome {
    Ok,
    Count(u64),
    None,
    Rows {
        columns: Vec<String>,
        rows: Vec<Vec<Value>>,
    },
    /// `invalid`, `query` or `engine`.
    Error(String),
}

pub struct Case {
    pub name: String,
    /// `(sdk, why)`.
    pub skip: Vec<(String, String)>,
    pub known: Vec<(String, String)>,
    /// Each step, what it must do, and its line in the file.
    pub steps: Vec<(Step, Outcome, usize)>,
}

// ---------------------------------------------------------------------------
// Reading
// ---------------------------------------------------------------------------

/// Undo the escapes. Bytes, because `\u{d800}` is not a `char`; a lone
/// surrogate becomes the three bytes a careless encoder would produce.
fn unescape(s: &str) -> Vec<u8> {
    let mut out = Vec::new();
    let mut chars = s.chars();
    let mut buf = [0u8; 4];
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.extend(c.encode_utf8(&mut buf).bytes());
            continue;
        }
        match chars.next().expect("something after a backslash") {
            '\\' => out.push(b'\\'),
            't' => out.push(b'\t'),
            'n' => out.push(b'\n'),
            'r' => out.push(b'\r'),
            '0' => out.push(0),
            'u' => {
                let hex: String = chars.by_ref().skip(1).take_while(|c| *c != '}').collect();
                let code = u32::from_str_radix(&hex, 16).expect("hex");
                match char::from_u32(code) {
                    Some(c) => out.extend(c.encode_utf8(&mut buf).bytes()),
                    None => out.extend([
                        0xE0 | (code >> 12) as u8,
                        0x80 | (code >> 6 & 0x3F) as u8,
                        0x80 | (code & 0x3F) as u8,
                    ]),
                }
            }
            other => panic!("unknown escape \\{other}"),
        }
    }
    out
}

fn text(s: &str) -> String {
    String::from_utf8(unescape(s)).expect("UTF-8")
}

fn value(s: &str) -> Value {
    let (kind, rest) = s
        .split_once(':')
        .unwrap_or_else(|| panic!("not a value: {s:?}"));
    match kind {
        "i" => Value::Int(rest.parse().expect("an integer")),
        "f" => Value::Float(rest.parse().expect("a number")),
        "t" => Value::Text(unescape(rest)),
        "v" if rest.is_empty() => Value::Vector(Vec::new()),
        "v" => Value::Vector(
            rest.split(',')
                .map(|x| x.parse().expect("a number"))
                .collect(),
        ),
        _ => panic!("unknown kind of value: {s:?}"),
    }
}

fn values(fields: &[&str]) -> Vec<Value> {
    fields.iter().map(|f| value(f)).collect()
}

fn optional(field: &str) -> Option<&str> {
    (field != "-").then_some(field)
}

pub fn parse(source: &str) -> Vec<Case> {
    let mut cases: Vec<Case> = Vec::new();
    let mut step: Option<(Step, usize)> = None;
    for (i, line) in source.lines().enumerate() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        if f[0] == "case" {
            cases.push(Case {
                name: f[1].into(),
                skip: Vec::new(),
                known: Vec::new(),
                steps: Vec::new(),
            });
            continue;
        }
        let case = cases.last_mut().expect("a case before anything else");
        let strings = |f: &[&str]| f.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let started = match f[0] {
            "skip" => {
                case.skip.push((f[1].into(), f[2].into()));
                continue;
            }
            "known" => {
                case.known.push((f[1].into(), f[2].into()));
                continue;
            }
            "+" => {
                let Some((Step::Write { rows, .. }, _)) = &mut step else {
                    panic!("line {}: a row without an insert", i + 1);
                };
                rows.push(
                    f[1..]
                        .iter()
                        .map(|v| (*v != "_").then(|| value(v)))
                        .collect(),
                );
                continue;
            }
            "|" => {
                let Some((_, Outcome::Rows { rows, .. }, _)) = case.steps.last_mut() else {
                    panic!("line {}: a row without `= rows`", i + 1);
                };
                rows.push(values(&f[1..]));
                continue;
            }
            "=" => {
                let outcome = match f[1] {
                    "ok" => Outcome::Ok,
                    "none" => Outcome::None,
                    "count" => Outcome::Count(f[2].parse().expect("a count")),
                    "error" => Outcome::Error(f[2].into()),
                    "rows" => Outcome::Rows {
                        columns: strings(&f[2..]),
                        rows: Vec::new(),
                    },
                    other => panic!("line {}: unknown outcome {other}", i + 1),
                };
                let (step, line) = step.take().expect("an operation before `=`");
                case.steps.push((step, outcome, line));
                continue;
            }
            "exec" => Step::Exec {
                sql: text(f[1]),
                params: values(&f[2..]),
            },
            "query" => Step::Query {
                chunk: f[1].parse().expect("a chunk size"),
                sql: text(f[2]),
                params: values(&f[3..]),
            },
            "search" => Step::Search {
                coll: f[1].into(),
                k: f[2].parse().expect("k"),
                filter: optional(f[3]).map(text),
                returning: optional(f[4]).map(|r| r.split(',').map(String::from).collect()),
                vector: value(f[5]),
                params: values(&f[6..]),
            },
            "insert" | "upsert" => Step::Write {
                upsert: f[0] == "upsert",
                coll: f[1].into(),
                cols: strings(&f[2..]),
                rows: Vec::new(),
            },
            "get" => Step::Get {
                coll: f[1].into(),
                key: value(f[2]),
            },
            "delete" => Step::Delete {
                coll: f[1].into(),
                key: value(f[2]),
            },
            "collections" => Step::Collections,
            "describe" => Step::Describe { coll: f[1].into() },
            "reopen" => Step::Reopen,
            "backup" => Step::Backup,
            other => panic!("line {}: unknown operation {other}", i + 1),
        };
        assert!(
            step.is_none(),
            "line {}: the operation before has no `=`",
            i + 1
        );
        step = Some((started, i + 1));
    }
    assert!(step.is_none(), "the last operation has no `=`");
    cases
}

/// The files to replay: `$FLATS_CONFORMANCE`, else the checked-in cases.
pub fn files() -> Vec<PathBuf> {
    let path = std::env::var_os("FLATS_CONFORMANCE").map_or_else(
        || Path::new(env!("CARGO_MANIFEST_DIR")).join("../conformance/cases.txt"),
        PathBuf::from,
    );
    if !path.is_dir() {
        return vec![path];
    }
    let mut files: Vec<PathBuf> = std::fs::read_dir(&path)
        .expect("read the directory")
        .map(|e| e.expect("an entry").path())
        .filter(|p| p.extension().is_some_and(|e| e == "txt"))
        .collect();
    files.sort();
    assert!(!files.is_empty(), "no .txt files in {path:?}");
    files
}

// ---------------------------------------------------------------------------
// Writing
// ---------------------------------------------------------------------------

fn escape(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\0' => out.push_str("\\0"),
            c => out.push(c),
        }
    }
    out
}

fn write_value(v: &Value) -> String {
    match v {
        Value::Int(i) => format!("i:{i}"),
        // `{:?}` is the shortest text that reads back as the same float.
        Value::Float(f) => format!("f:{}", format!("{f:?}").to_lowercase()),
        Value::Text(t) => format!("t:{}", escape(std::str::from_utf8(t).expect("UTF-8"))),
        Value::Vector(v) => {
            let parts: Vec<String> = v.iter().map(|x| format!("{x:?}").to_lowercase()).collect();
            format!("v:{}", parts.join(","))
        }
    }
}

fn fields(out: &mut String, items: impl IntoIterator<Item = String>) {
    for item in items {
        let _ = write!(out, "\t{item}");
    }
    out.push('\n');
}

/// One operation and what it did, as the files write them.
pub fn write_step(out: &mut String, step: &Step, outcome: &Outcome) {
    let vals = |vs: &[Value]| vs.iter().map(write_value).collect::<Vec<_>>();
    match step {
        Step::Exec { sql, params } => {
            let _ = write!(out, "exec\t{}", escape(sql));
            fields(out, vals(params));
        }
        Step::Query { chunk, sql, params } => {
            let _ = write!(out, "query\t{chunk}\t{}", escape(sql));
            fields(out, vals(params));
        }
        Step::Search {
            coll,
            k,
            filter,
            returning,
            vector,
            params,
        } => {
            let _ = write!(
                out,
                "search\t{coll}\t{k}\t{}\t{}\t{}",
                filter.as_deref().map_or("-".into(), escape),
                returning.as_ref().map_or("-".into(), |r| r.join(",")),
                write_value(vector)
            );
            fields(out, vals(params));
        }
        Step::Write {
            upsert,
            coll,
            cols,
            rows,
        } => {
            let _ = write!(out, "{}\t{coll}", if *upsert { "upsert" } else { "insert" });
            fields(out, cols.iter().cloned());
            for row in rows {
                out.push('+');
                fields(
                    out,
                    row.iter()
                        .map(|v| v.as_ref().map_or("_".into(), write_value)),
                );
            }
        }
        Step::Get { coll, key } => {
            let _ = writeln!(out, "get\t{coll}\t{}", write_value(key));
        }
        Step::Delete { coll, key } => {
            let _ = writeln!(out, "delete\t{coll}\t{}", write_value(key));
        }
        Step::Collections => out.push_str("collections\n"),
        Step::Describe { coll } => {
            let _ = writeln!(out, "describe\t{coll}");
        }
        Step::Reopen => out.push_str("reopen\n"),
        Step::Backup => out.push_str("backup\n"),
    }
    match outcome {
        Outcome::Ok => out.push_str("=\tok\n"),
        Outcome::None => out.push_str("=\tnone\n"),
        Outcome::Count(n) => {
            let _ = writeln!(out, "=\tcount\t{n}");
        }
        Outcome::Error(kind) => {
            let _ = writeln!(out, "=\terror\t{kind}");
        }
        Outcome::Rows { columns, rows } => {
            out.push_str("=\trows");
            fields(out, columns.iter().cloned());
            for row in rows {
                out.push('|');
                fields(out, vals(row));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Running, through the C ABI
// ---------------------------------------------------------------------------

/// `Err` is the error's kind: what `Outcome::Error` holds.
type Try<T> = Result<T, String>;

fn check(rc: i32) -> Try<()> {
    match rc {
        FLATS_OK => Ok(()),
        FLATS_ERR_INVALID_ARGUMENT => Err("invalid".into()),
        FLATS_ERR_QUERY => Err("query".into()),
        FLATS_ERR_ENGINE => Err("engine".into()),
        other => Err(format!("status {other}")),
    }
}

fn cstring(s: impl Into<Vec<u8>>) -> CString {
    CString::new(s).expect("no NUL: such cases skip c")
}

/// What the SDKs check themselves, as their callers must through C.
fn identifier(s: &str) -> Try<&str> {
    let plain = s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_');
    if plain && !s.is_empty() && !s.as_bytes()[0].is_ascii_digit() {
        Ok(s)
    } else {
        Err("invalid".into())
    }
}

/// An INT that fits. C's `int64_t` cannot hold the others.
fn int(i: i128) -> Try<i64> {
    i64::try_from(i).map_err(|_| "invalid".into())
}

/// A database under test, in a directory of its own.
pub struct Driver {
    dir: tempfile::TempDir,
    path: PathBuf,
    db: *mut flats_db,
    backups: u32,
}

impl Default for Driver {
    fn default() -> Driver {
        Driver::new()
    }
}

impl Drop for Driver {
    fn drop(&mut self) {
        // SAFETY: live or NULL, and released once.
        unsafe { flats_close(self.db) };
    }
}

impl Driver {
    pub fn new() -> Driver {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut driver = Driver {
            path: dir.path().join("db"),
            dir,
            db: ptr::null_mut(),
            backups: 0,
        };
        driver.open().expect("open a new database");
        driver
    }

    fn open(&mut self) -> Try<()> {
        let path = cstring(self.path.to_str().expect("a UTF-8 path"));
        // SAFETY: a valid C string and out-pointer.
        check(unsafe { flats_open(path.as_ptr(), &mut self.db) })
    }

    fn close(&mut self) -> Try<()> {
        let db = std::mem::replace(&mut self.db, ptr::null_mut());
        // SAFETY: live, and released once: `self.db` is NULL from here on.
        check(unsafe { flats_close(db) })
    }

    /// Close the database and hand over its directory.
    pub fn into_files(mut self) -> (PathBuf, impl Sized) {
        self.close().expect("close");
        let keep = std::mem::replace(&mut self.dir, tempfile::tempdir().expect("tempdir"));
        (self.path.clone(), keep)
    }

    pub fn run(&mut self, step: &Step) -> Outcome {
        self.try_run(step).unwrap_or_else(Outcome::Error)
    }

    fn try_run(&mut self, step: &Step) -> Try<Outcome> {
        match step {
            Step::Exec { sql, params } => self.exec(sql, params),
            Step::Query { chunk, sql, params } => self.query(*chunk, sql, params),
            Step::Search {
                coll,
                k,
                filter,
                returning,
                vector,
                params,
            } => {
                let mut sql = format!("SEARCH TOP {k} NEAREST TO ? FROM {}", identifier(coll)?);
                if let Some(p) = filter {
                    let _ = write!(sql, " WHERE {p}");
                }
                if let Some(cols) = returning {
                    for c in cols {
                        identifier(c)?;
                    }
                    let _ = write!(sql, " RETURNING {}", cols.join(", "));
                }
                sql.push(';');
                let all: Vec<Value> = std::iter::once(vector).chain(params).cloned().collect();
                self.exec(&sql, &all)
            }
            Step::Write {
                upsert,
                coll,
                cols,
                rows,
            } => self.write(*upsert, coll, cols, rows),
            Step::Get { coll, key } => {
                let (names, pk) = self.shape(coll)?;
                let sql = format!("SELECT {} FROM {coll} WHERE {pk} = ?;", names.join(", "));
                Ok(match self.exec(&sql, std::slice::from_ref(key))? {
                    Outcome::Rows { rows, .. } if rows.is_empty() => Outcome::None,
                    found => found,
                })
            }
            Step::Delete { coll, key } => {
                let (_, pk) = self.shape(coll)?;
                let sql = format!("DELETE FROM {coll} WHERE {pk} = ?;");
                self.exec(&sql, std::slice::from_ref(key))
            }
            Step::Collections => {
                let mut res = ptr::null_mut();
                // SAFETY: a live handle and a valid out-pointer.
                check(unsafe { flats_collections(self.db, &mut res) })?;
                Ok(take(res))
            }
            Step::Describe { coll } => self.describe(coll),
            Step::Reopen => {
                self.close()?;
                self.open()?;
                Ok(Outcome::Ok)
            }
            Step::Backup => {
                self.backups += 1;
                let dest = self.dir.path().join(format!("backup-{}", self.backups));
                let to = cstring(dest.to_str().expect("a UTF-8 path"));
                // SAFETY: a live handle and a valid C string.
                check(unsafe { flats_backup(self.db, to.as_ptr()) })?;
                self.close()?;
                self.path = dest;
                self.open()?;
                Ok(Outcome::Ok)
            }
        }
    }

    fn describe(&self, coll: &str) -> Try<Outcome> {
        let name = cstring(identifier(coll)?);
        let mut res = ptr::null_mut();
        // SAFETY: a live handle, a valid C string and out-pointer.
        check(unsafe { flats_describe(self.db, name.as_ptr(), &mut res) })?;
        Ok(take(res))
    }

    /// A collection's column names and its key's.
    fn shape(&self, coll: &str) -> Try<(Vec<String>, String)> {
        let Outcome::Rows { rows, .. } = self.describe(coll)? else {
            panic!("describe returned no columns");
        };
        let name = |row: &Vec<Value>| match &row[0] {
            Value::Text(t) => String::from_utf8(t.clone()).expect("UTF-8"),
            other => panic!("a column named {other:?}"),
        };
        let pk = rows.iter().find(|r| r[2] == Value::Int(1)).map(name);
        Ok((rows.iter().map(name).collect(), pk.expect("a key")))
    }

    fn exec(&self, sql: &str, params: &[Value]) -> Try<Outcome> {
        let sql = cstring(sql);
        let raw = raw_params(params)?;
        let mut res = ptr::null_mut();
        // SAFETY: a live handle, a valid C string and out-pointer, and `raw`
        // points into `params`, which outlives the call.
        check(unsafe {
            flats_execute_params(self.db, sql.as_ptr(), raw.as_ptr(), raw.len(), &mut res)
        })?;
        Ok(take(res))
    }

    fn query(&self, chunk: usize, sql: &str, params: &[Value]) -> Try<Outcome> {
        let sql = cstring(sql);
        let raw = raw_params(params)?;
        let mut cur = ptr::null_mut();
        // SAFETY: as in `exec`.
        check(unsafe { flats_query(self.db, sql.as_ptr(), raw.as_ptr(), raw.len(), &mut cur) })?;
        let mut all: Option<Outcome> = None;
        let result = loop {
            let mut res = ptr::null_mut();
            // SAFETY: a live cursor and a valid out-pointer.
            if let Err(e) = check(unsafe { flats_cursor_next(cur, chunk, &mut res) }) {
                break Err(e);
            }
            match (take(res), &mut all) {
                (Outcome::Rows { rows, .. }, Some(_)) if rows.is_empty() => break Ok(()),
                (Outcome::Rows { rows, .. }, Some(Outcome::Rows { rows: so_far, .. })) => {
                    assert!(rows.len() <= chunk, "a chunk of {} rows", rows.len());
                    so_far.extend(rows);
                }
                (first, _) => {
                    let done = !matches!(&first, Outcome::Rows { rows, .. } if !rows.is_empty());
                    all = Some(first);
                    if done {
                        break Ok(());
                    }
                }
            }
        };
        // SAFETY: live, and freed once.
        unsafe { flats_cursor_free(cur) };
        result.map(|()| all.expect("at least one chunk"))
    }

    fn write(
        &self,
        upsert: bool,
        coll: &str,
        cols: &[String],
        rows: &[Vec<Option<Value>>],
    ) -> Try<Outcome> {
        let name = cstring(identifier(coll)?);
        let mut batch = ptr::null_mut();
        // SAFETY: a live handle, a valid C string and out-pointer.
        check(unsafe { flats_batch_new(self.db, name.as_ptr(), &mut batch) })?;
        let fill = || -> Try<Outcome> {
            for row in rows {
                for (col, v) in cols.iter().zip(row) {
                    let col = cstring(col.as_str());
                    // SAFETY: a live batch, a valid C string, and lengths that
                    // match the buffers they describe.
                    let rc = unsafe {
                        match v {
                            None => continue,
                            Some(Value::Int(i)) => flats_batch_int(batch, col.as_ptr(), int(*i)?),
                            Some(Value::Float(f)) => flats_batch_float(batch, col.as_ptr(), *f),
                            Some(Value::Text(t)) => flats_batch_text(
                                batch,
                                col.as_ptr(),
                                t.as_ptr() as *const c_char,
                                t.len(),
                            ),
                            Some(Value::Vector(v)) => {
                                flats_batch_vector(batch, v.as_ptr(), v.len())
                            }
                        }
                    };
                    check(rc)?;
                }
                // SAFETY: a live batch.
                check(unsafe { flats_batch_end_row(batch) })?;
            }
            // The SDKs commit nothing for no rows.
            if rows.is_empty() {
                return Ok(Outcome::Count(0));
            }
            let mut n = 0;
            // SAFETY: a live batch and a valid out-pointer.
            check(unsafe {
                if upsert {
                    flats_batch_upsert(batch, &mut n)
                } else {
                    flats_batch_commit(batch, &mut n)
                }
            })?;
            Ok(Outcome::Count(n as u64))
        };
        let result = fill();
        // SAFETY: live, and freed once.
        unsafe { flats_batch_free(batch) };
        result
    }
}

fn raw_params(params: &[Value]) -> Try<Vec<flats_param>> {
    params
        .iter()
        .map(|v| {
            // SAFETY: all zeroes is a valid value of this C struct.
            let mut p: flats_param = unsafe { std::mem::zeroed() };
            match v {
                Value::Int(i) => {
                    p.kind = FLATS_TYPE_INT;
                    p.int_value = int(*i)?;
                }
                Value::Float(f) => {
                    p.kind = FLATS_TYPE_FLOAT;
                    p.float_value = *f;
                }
                Value::Text(t) => {
                    p.kind = FLATS_TYPE_TEXT;
                    p.text = t.as_ptr() as *const c_char;
                    p.text_len = t.len();
                }
                Value::Vector(v) => {
                    p.kind = FLATS_TYPE_VECTOR;
                    p.vector = v.as_ptr();
                    p.vector_len = v.len();
                }
            }
            Ok(p)
        })
        .collect()
}

/// Copy a result out and free it.
fn take(res: *mut flats_result) -> Outcome {
    // SAFETY: `res` is a live result, freed once at the end; every index is in
    // range, and what the accessors point to is copied before that.
    unsafe {
        let width = flats_result_column_count(res);
        let columns = (0..width)
            .map(|c| {
                let name = CStr::from_ptr(flats_result_column_name(res, c));
                name.to_str().expect("UTF-8").to_string()
            })
            .collect();
        let cell = |r, c| {
            let mut len = 0;
            match flats_result_type(res, r, c) {
                FLATS_TYPE_INT => Value::Int(flats_result_int(res, r, c).into()),
                FLATS_TYPE_FLOAT => Value::Float(flats_result_float(res, r, c)),
                FLATS_TYPE_TEXT => {
                    let p = flats_result_text(res, r, c, &mut len).cast::<u8>();
                    Value::Text(std::slice::from_raw_parts(p, len).to_vec())
                }
                FLATS_TYPE_VECTOR => {
                    let p = flats_result_vector(res, r, c, &mut len);
                    Value::Vector(std::slice::from_raw_parts(p, len).to_vec())
                }
                other => panic!("a cell of type {other}"),
            }
        };
        let rows = (0..flats_result_row_count(res))
            .map(|r| (0..width).map(|c| cell(r, c)).collect())
            .collect();
        flats_result_free(res);
        if width == 0 {
            Outcome::Ok
        } else {
            Outcome::Rows { columns, rows }
        }
    }
}
