//! Phase 4a — the metadata index: standalone, primitive (non-AST) API.
//!
//! Maps (column, value) → RoaringBitmap of ordinals. No WAL awareness, no
//! predicates, no query syntax — the executor composes those later out of
//! `lookup_eq` / `lookup_range` / bitmap AND/OR.
//!
//! # Storage shape (in memory)
//!
//! ```text
//! MetadataInner
//! ├── schema                                (immutable after create)
//! ├── columns: Vec<ColumnStore>             (parallel to schema.columns;
//! │   │                                      index == ColumnId)
//! │   ├── Int   → BTreeMap<i64,      RoaringBitmap>   ── sorted ⇒ ranges
//! │   ├── Float → BTreeMap<FloatKey, RoaringBitmap>   ── NaN kept out at insert
//! │   └── Text  → dict: HashMap<String, u32>          ── string → dense token id
//! │             + postings: Vec<RoaringBitmap>        ── token id → ordinals
//! ├── live: RoaringBitmap                   (ordinal alive ⇔ bit set)
//! └── applied_lsn: Lsn                      (in-memory watermark, see 4c)
//! ```
//!
//! Why BTreeMap and not HashMap for Int/Float: `lookup_range` walks a key
//! range in order — that IS a BTreeMap. Text gets the dictionary treatment
//! because ranges on TEXT are a non-goal (they return empty), so all we ever
//! need is exact-match, and interning keeps repeated strings cheap.
//!
//! # Deletes are LAZY — the `live` bitmap is the single source of truth
//!
//! `remove_row` only clears the ordinal's bit in `live`. Postings are NOT
//! scrubbed (that would need value lookups or a full scan). Instead, every
//! lookup ANDs its result with `live` before returning — that is the
//! correctness rule from the spec ("tombstoned ordinals must never leak"),
//! and it's what makes lazy deletion sound. Postings grow monotonically;
//! compaction is a future concern, deliberately not Phase 4a.
//!
//! # Concurrency: SWMR-shaped, Mutex-implemented
//!
//! `Arc<Mutex<MetadataInner>>` behind a `Writer` (not Clone — the type-level
//! single-writer invariant, same posture as FlatIndex) and a cloneable
//! `Reader`. A Mutex means readers serialize against the writer for now;
//! that's accepted (spec: real SWMR deferred). Keep every critical section
//! tiny and do NO file IO under the lock (see checkpoint).
//!
//! # Persistence: whole-snapshot, serialize-and-rename
//!
//! `checkpoint(last_lsn)` serializes the entire inner state to
//! `<dir>/metadata.snap.tmp`, fsyncs, renames over `metadata.snap`, fsyncs
//! the dir. Atomic-rename means a crash at ANY point leaves either the old
//! complete snapshot or the new complete snapshot — never a torn one. The
//! WAL (Phase 4c) replays everything past the snapshot's `last_lsn`.
//!
//! ## `metadata.snap` layout (all integers LE, per CLAUDE.md §5)
//!
//! ```text
//! offset  size   field
//! 0       4      magic          b"MET0"
//! 4       4      version        u32 = 1
//! 8       8      last_lsn       u64
//! 16      4      schema_len     u32
//! 20      var    schema         bincode(Schema)
//! ..      var    columns        one block per column, in ColumnId order:
//!                  Int:   entry_count u64, then per entry:
//!                           key i64, roaring bytes (self-delimiting —
//!                           RoaringBitmap::serialize_into/deserialize_from)
//!                  Float: entry_count u64, then per entry:
//!                           key f64 (to_le_bytes of the bits), roaring bytes
//!                  Text:  token_count u64, then per token id 0..n:
//!                           str_len u32, utf8 bytes, roaring bytes
//!                         (dict is rebuilt from this on load — token id is
//!                          the position, string is the key)
//! ..      var    live           roaring bytes
//! end-4   4      crc32          over ALL preceding bytes
//! ```
//!
//! No per-column type tags needed: the schema (already decoded) dictates each
//! block's shape. The trailing CRC makes "torn/garbage file" detectable;
//! detection policy is in `open`.

use std::collections::{BTreeMap, HashMap};
use std::io;
use std::ops::Bound;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use roaring::RoaringBitmap;

use crate::error::{Error, Result};
use crate::metadata::common::{ColumnId, ColumnType, Lsn, Ordinal, RangeOp, Row, Schema, Value};

const MAGIC: &[u8; 4] = b"MET0";
/// 2 = the embedded `Schema` carries a PRIMARY KEY. The snapshot serializes
/// the schema itself, so a field added to it re-shapes this file.
const VERSION: u32 = 2;
const SNAP_FILE: &str = "metadata.snap";
const TMP_FILE: &str = "metadata.snap.tmp";

/// See [`crate::metadata::finish_replace`].
pub(crate) fn finish_replace(dir: &Path) -> std::io::Result<bool> {
    crate::metadata::finish_replace(dir, TMP_FILE, SNAP_FILE, |tmp| {
        crate::metadata::snapshot_is_whole(tmp, MAGIC)
    })
}

/// See [`crate::metadata::clear_leftover`].
pub(crate) fn clear_leftover(dir: &Path) -> std::io::Result<()> {
    crate::metadata::clear_leftover(dir, TMP_FILE, SNAP_FILE)
}

use crate::metadata::crc32;

// ---------------------------------------------------------------------------
// FloatKey — f64 as a BTreeMap key
// ---------------------------------------------------------------------------

/// f64 is not `Ord` (NaN breaks totality), so it can't key a BTreeMap
/// directly. This newtype supplies a total order via `f64::total_cmp`.
/// NaN never gets in (rejected at `Schema::validate_row`), so total_cmp's
/// NaN placement never actually matters — but using it everywhere keeps
/// Eq/Ord honest and the impls trivial.
///
/// total_cmp says -0.0 < +0.0, so they would be DIFFERENT keys; `new`
/// normalizes -0.0 → +0.0 so `WHERE x = 0.0` hits rows inserted with -0.0.
#[derive(Debug, Clone, Copy)]
pub struct FloatKey(f64);

impl FloatKey {
    /// Callers guarantee non-NaN (validate_row ran first, or the lookup path
    /// rejected NaN explicitly); the debug_assert documents that precondition.
    fn new(v: f64) -> FloatKey {
        debug_assert!(!v.is_nan(), "NaN must be rejected before key creation");
        // -0.0 == 0.0 under IEEE comparison, so this folds exactly the two
        // zeroes onto one key and touches nothing else.
        FloatKey(if v == 0.0 { 0.0 } else { v })
    }
}

impl PartialEq for FloatKey {
    fn eq(&self, other: &Self) -> bool {
        // total_cmp, NOT f64::eq — one ordering everywhere, Eq stays honest.
        self.0.total_cmp(&other.0) == std::cmp::Ordering::Equal
    }
}
impl Eq for FloatKey {}

impl PartialOrd for FloatKey {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for FloatKey {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}

// ---------------------------------------------------------------------------
// Column stores
// ---------------------------------------------------------------------------

/// Per-column posting storage. The variant is fixed by the schema at create
/// time and never changes.
enum ColumnStore {
    Int(BTreeMap<i64, RoaringBitmap>),
    Float(BTreeMap<FloatKey, RoaringBitmap>),
    Text {
        /// string → token id. Token ids are dense: 0..postings.len().
        dict: HashMap<String, u32>,
        /// token id → ordinals. Indexed by token id.
        postings: Vec<RoaringBitmap>,
    },
}

/// Map a RangeOp to BTreeMap range bounds over one side, unbounded on the
/// other: Lt/Le bound above, Gt/Ge bound below.
fn range_bounds<K>(op: RangeOp, k: K) -> (Bound<K>, Bound<K>) {
    match op {
        RangeOp::Lt => (Bound::Unbounded, Bound::Excluded(k)),
        RangeOp::Le => (Bound::Unbounded, Bound::Included(k)),
        RangeOp::Gt => (Bound::Excluded(k), Bound::Unbounded),
        RangeOp::Ge => (Bound::Included(k), Bound::Unbounded),
    }
}

impl ColumnStore {
    fn empty(ty: ColumnType) -> ColumnStore {
        match ty {
            ColumnType::Int => ColumnStore::Int(BTreeMap::new()),
            ColumnType::Float => ColumnStore::Float(BTreeMap::new()),
            ColumnType::Text => ColumnStore::Text {
                dict: HashMap::new(),
                postings: Vec::new(),
            },
        }
    }

    fn column_type(&self) -> ColumnType {
        match self {
            ColumnStore::Int(_) => ColumnType::Int,
            ColumnStore::Float(_) => ColumnType::Float,
            ColumnStore::Text { .. } => ColumnType::Text,
        }
    }

    /// Add `ordinal` to the posting list for `value`.
    ///
    /// A type mismatch is unreachable when validate_row ran, but comes back
    /// as Err anyway (no panics in lib code). RoaringBitmap::insert is a
    /// set-insert — re-adding the same ordinal is a no-op, which is what
    /// makes replayed insert_rows idempotent for free.
    fn insert(&mut self, column: ColumnId, ordinal: Ordinal, value: &Value) -> Result<()> {
        match (self, value) {
            (ColumnStore::Int(map), Value::Int(k)) => {
                map.entry(*k).or_default().insert(ordinal.0);
                Ok(())
            }
            (ColumnStore::Float(map), Value::Float(f)) => {
                if f.is_nan() {
                    return Err(Error::NaNRejected { column });
                }
                map.entry(FloatKey::new(*f)).or_default().insert(ordinal.0);
                Ok(())
            }
            (ColumnStore::Text { dict, postings }, Value::Text(s)) => {
                let token = match dict.get(s) {
                    Some(&t) => t,
                    None => {
                        let t = postings.len() as u32;
                        postings.push(RoaringBitmap::new());
                        dict.insert(s.clone(), t);
                        t
                    }
                };
                postings[token as usize].insert(ordinal.0);
                Ok(())
            }
            (store, value) => Err(Error::TypeMismatch {
                column,
                expected: store.column_type(),
                got: value.column_type(),
            }),
        }
    }

    /// Bitmap of ordinals whose value == `value` (NOT yet masked by live —
    /// the caller does that once, centrally).
    ///
    /// (Clone is the simple-and-correct baseline. If profiles ever show these
    /// clones, the fix is Arc<RoaringBitmap> postings + copy-on-write — not
    /// Phase 4a's problem.)
    fn lookup_eq(&self, column: ColumnId, value: &Value) -> Result<RoaringBitmap> {
        match (self, value) {
            (ColumnStore::Int(map), Value::Int(k)) => Ok(map.get(k).cloned().unwrap_or_default()),
            (ColumnStore::Float(map), Value::Float(f)) => {
                // A NaN probe compares equal to nothing; an error beats a
                // silently-empty result for what is always a caller bug.
                if f.is_nan() {
                    return Err(Error::NaNRejected { column });
                }
                Ok(map.get(&FloatKey::new(*f)).cloned().unwrap_or_default())
            }
            (ColumnStore::Text { dict, postings }, Value::Text(s)) => Ok(dict
                .get(s)
                .map(|&t| postings[t as usize].clone())
                .unwrap_or_default()),
            (store, value) => Err(Error::TypeMismatch {
                column,
                expected: store.column_type(),
                got: value.column_type(),
            }),
        }
    }

    /// Union of posting lists over a key range (NOT yet masked by live).
    /// TEXT yields empty — defense-in-depth per spec: the parser should
    /// reject range-on-TEXT, but this layer must not rely on that.
    fn lookup_range(&self, column: ColumnId, op: RangeOp, value: &Value) -> Result<RoaringBitmap> {
        match self {
            ColumnStore::Text { .. } => Ok(RoaringBitmap::new()),
            ColumnStore::Int(map) => {
                let k = match value {
                    Value::Int(k) => *k,
                    other => {
                        return Err(Error::TypeMismatch {
                            column,
                            expected: ColumnType::Int,
                            got: other.column_type(),
                        });
                    }
                };
                Ok(map
                    .range(range_bounds(op, k))
                    .fold(RoaringBitmap::new(), |acc, (_, bm)| acc | bm))
            }
            ColumnStore::Float(map) => {
                let f = match value {
                    Value::Float(f) => *f,
                    other => {
                        return Err(Error::TypeMismatch {
                            column,
                            expected: ColumnType::Float,
                            got: other.column_type(),
                        });
                    }
                };
                // Comparisons with NaN are all-false; an error beats a
                // silently-empty result for a caller bug.
                if f.is_nan() {
                    return Err(Error::NaNRejected { column });
                }
                Ok(map
                    .range(range_bounds(op, FloatKey::new(f)))
                    .fold(RoaringBitmap::new(), |acc, (_, bm)| acc | bm))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Inner state + handles
// ---------------------------------------------------------------------------

struct MetadataInner {
    schema: Schema,
    /// Parallel to schema.columns; index IS the ColumnId.
    columns: Vec<ColumnStore>,
    /// THE liveness truth. Insert sets the bit, remove clears it, every
    /// lookup masks with it.
    live: RoaringBitmap,
    /// Highest LSN whose effects are in this in-memory state. Advanced by the
    /// applier (Phase 4c) after each apply; snapshotted by checkpoint.
    applied_lsn: Lsn,
}

impl MetadataInner {
    fn empty(schema: Schema) -> MetadataInner {
        let columns = schema
            .columns
            .iter()
            .map(|c| ColumnStore::empty(c.ty))
            .collect();
        MetadataInner {
            schema,
            columns,
            live: RoaringBitmap::new(),
            applied_lsn: Lsn(0),
        }
    }

    /// Whether a live row holds `value` in `col`. Tested in place: copying
    /// `live`, or a snapshot of it, would cost O(rows) per key.
    fn is_key_taken(&self, col: ColumnId, value: &Value) -> Result<bool> {
        let store = self
            .columns
            .get(col as usize)
            .ok_or(Error::UnknownColumn { column: col })?;
        Ok(!store.lookup_eq(col, value)?.is_disjoint(&self.live))
    }
}

/// The single mutator. NOT Clone, NOT Sync-shared — exactly one exists per
/// collection and it lives in the WAL applier (Phase 4c). Pinned in tests:
/// `static_assertions::assert_not_impl_any!(Writer: Clone)`.
pub struct Writer {
    inner: Arc<Mutex<MetadataInner>>,
    dir: PathBuf,
}

/// Cheap cloneable read handle. Every method locks, computes, unlocks —
/// nothing borrowed from the inner state ever escapes the guard.
#[derive(Clone)]
pub struct Reader {
    inner: Arc<Mutex<MetadataInner>>,
}

/// Namespace for the constructors (mirrors `FlatIndex::create/open`).
pub struct MetadataIndex;

impl MetadataIndex {
    /// Create a fresh index in `dir` and persist an initial empty snapshot.
    ///
    /// Writing the empty snapshot immediately (rather than lazily on first
    /// checkpoint) means `open` never has a "file missing but collection
    /// exists" state to reason about, and Phase 4c's CreateCollection replay
    /// stays idempotent.
    pub fn create(dir: &Path, schema: Schema) -> Result<(Writer, Reader)> {
        Self::create_at(dir, schema, Lsn(0))
    }

    /// `create`, as if checkpointed through `lsn`: replay passes over every
    /// record up to it, on this open and every later one.
    pub(crate) fn create_at(dir: &Path, schema: Schema, lsn: Lsn) -> Result<(Writer, Reader)> {
        let inner = Arc::new(Mutex::new(MetadataInner::empty(schema)));
        let mut writer = Writer {
            inner: inner.clone(),
            dir: dir.to_path_buf(),
        };
        let reader = Reader { inner };
        writer.advance_applied_lsn(lsn);
        writer.checkpoint(lsn)?;
        Ok((writer, reader))
    }

    /// Open an existing index. Returns the snapshot's `last_lsn` — Phase 4c
    /// feeds the min across all three subsystems to WAL recovery as
    /// `skip_through`.
    ///
    /// DESIGN DEVIATION FROM THE SPEC (deliberate — keep or revisit): the
    /// spec says `open(dir)`, but the corrupt-snapshot policy is "start empty
    /// at lsn 0 and let WAL replay rebuild" — and you cannot start empty
    /// without knowing the schema. The schema's source of truth is the
    /// caller (collection config / catalog), same as FlatIndex's dim. So
    /// `open` takes it, and uses the snapshot's embedded schema only as a
    /// cross-check.
    ///
    /// A missing or corrupt (magic/version/CRC/decode) snapshot is NOT an
    /// error: fall back to empty at Lsn(0) — the WAL holds the truth and
    /// replay rebuilds everything. A schema mismatch IS an error: it means
    /// the caller opened the wrong dir or the catalog is lying; rebuilding
    /// from WAL won't fix that.
    pub fn open(dir: &Path, schema: Schema) -> Result<(Writer, Reader, Lsn)> {
        let (writer, reader, loaded) = Self::open_reporting(dir, schema)?;
        if let crate::metadata::Loaded::Corrupt(why) = &loaded {
            crate::diagnostics::warn(&format!(
                "{} corrupt ({why}); starting empty, WAL replay rebuilds",
                dir.join(SNAP_FILE).display()
            ));
        }
        Ok((writer, reader, loaded.lsn()))
    }

    /// `open`, but saying what it found instead of folding a missing or
    /// corrupt file into "empty at Lsn(0)". The engine opens through this: a
    /// store that came up empty is only safe when the WAL can refill it, and
    /// only the engine can tell.
    pub fn open_reporting(
        dir: &Path,
        schema: Schema,
    ) -> Result<(Writer, Reader, crate::metadata::Loaded)> {
        use crate::metadata::Loaded;
        let snap = dir.join(SNAP_FILE);
        let (decoded, loaded) = match std::fs::read(&snap) {
            Ok(bytes) => match decode_snapshot(&bytes) {
                Ok((inner, lsn)) => (Some(inner), Loaded::Snapshot(lsn)),
                Err(Error::CorruptSnapshot(why)) => (None, Loaded::Corrupt(why)),
                Err(e) => return Err(e),
            },
            Err(e) if e.kind() == io::ErrorKind::NotFound => (None, Loaded::Missing),
            Err(e) => return Err(e.into()),
        };
        let inner = match decoded {
            Some(inner) => {
                if inner.schema != schema {
                    return Err(Error::SchemaMismatch);
                }
                inner
            }
            None => MetadataInner::empty(schema),
        };
        let inner = Arc::new(Mutex::new(inner));
        Ok((
            Writer {
                inner: inner.clone(),
                dir: dir.to_path_buf(),
            },
            Reader { inner },
            loaded,
        ))
    }

    /// `open` if a snapshot exists, `create` (writing the initial empty
    /// snapshot) otherwise. This is what makes CREATE COLLECTION replay
    /// idempotent at the file level: a half-materialized collection from a
    /// crashed create is absorbed, not tripped over.
    pub fn open_or_create(dir: &Path, schema: Schema) -> Result<(Writer, Reader, Lsn)> {
        if dir.join(SNAP_FILE).exists() {
            Self::open(dir, schema)
        } else {
            let (w, r) = Self::create(dir, schema)?;
            Ok((w, r, Lsn(0)))
        }
    }
}

// ---------------------------------------------------------------------------
// Writer
// ---------------------------------------------------------------------------

impl Writer {
    /// Insert a full row at `ordinal`. Idempotent: replaying the same
    /// (ordinal, row) is harmless — bitmap inserts are set-inserts. (WAL
    /// replay only ever re-delivers IDENTICAL rows; there is no "update".)
    ///
    /// Validation runs BEFORE any mutation (types, NaN, completeness — see
    /// common.rs), so a bad row can never leave a half-inserted ordinal.
    ///
    /// NOTE re-inserting a REMOVED ordinal resurrects it (live bit set
    /// again). Fine in v1: ordinals are allocated once, never reused, and
    /// WAL order (Insert then Delete) is preserved on replay.
    pub fn insert_row(&mut self, ordinal: Ordinal, row: &Row) -> Result<()> {
        let mut inner = self.lock();
        inner.schema.validate_row(row)?;
        for (col, value) in row {
            inner.columns[*col as usize].insert(*col, ordinal, value)?;
        }
        inner.live.insert(ordinal.0);
        Ok(())
    }

    /// Is this statement STALE — built from rows that have since moved on?
    ///
    /// A copy-on-write statement (an UPDATE) is assembled on its caller's
    /// thread: find the rows, read them, log "retire the old, install the
    /// copy". Two callers can do that concurrently against the same row, and
    /// both records are perfectly valid by the time the commit thread sees
    /// them — so applying both would install two copies of one row. This is
    /// the check that stops it, asked on the commit thread where everything is
    /// already serialized.
    ///
    /// Stale means BOTH of:
    ///
    ///  * some ordinal it retires is already retired — someone got there first;
    ///  * none of the ordinals it installs are live — its own copy never landed.
    ///
    /// The second clause is not redundant, it is what keeps REPLAY correct. A
    /// record that applied successfully gets redelivered (replay covers every
    /// frame above the checkpoint, and the conservative global watermark
    /// re-delivers more than that). Its retires are done by then, so the first
    /// clause alone would call it stale and skip it — losing the row if some
    /// store had not yet absorbed its installs. Its installs ARE live, so the
    /// second clause re-applies it idempotently instead. The loser's record
    /// satisfies neither clause, on the first pass and on every replay after
    /// it, which is what makes the verdict deterministic.
    ///
    /// A statement that installs nothing (a DELETE) is never stale: retiring a
    /// retired row is already a no-op, so there is nothing to protect.
    pub fn is_stale(&self, retire: &RoaringBitmap, install: &[Ordinal]) -> bool {
        if install.is_empty() {
            return false;
        }
        let inner = self.lock();
        if retire.is_subset(&inner.live) {
            return false; // nobody got there first
        }
        !install.iter().any(|o| inner.live.contains(o.0))
    }

    /// Whether any LIVE row already holds `value` in `col`.
    ///
    /// The authoritative uniqueness check for a primary key. It runs on the
    /// commit thread, under a single lock hold, against the writer's own
    /// `live` — so unlike a caller-side lookup the answer cannot change
    /// between asking and acting. Two callers racing on the same key both
    /// reach this, one at a time, and the second sees the first.
    ///
    /// Masked by `live` on purpose: a key retired by a DELETE is free again.
    pub fn is_key_taken(&self, col: ColumnId, value: &Value) -> Result<bool> {
        self.lock().is_key_taken(col, value)
    }

    /// Every LIVE row holding any of `values` in `col` — what an UPSERT
    /// replaces. One lock hold, so the answer is about one state of `live`.
    pub fn live_holders(&self, col: ColumnId, values: &[&Value]) -> Result<RoaringBitmap> {
        let inner = self.lock();
        let store = inner
            .columns
            .get(col as usize)
            .ok_or(Error::UnknownColumn { column: col })?;
        let mut out = RoaringBitmap::new();
        for value in values {
            out |= store.lookup_eq(col, value)? & &inner.live;
        }
        Ok(out)
    }

    /// Whether ANY of `values` is held in `col` by a live row that `retire`
    /// does not free — the uniqueness check for a whole `Record::Mutate`.
    ///
    /// The multi-row sibling of [`is_key_taken`](Self::is_key_taken), and
    /// different from a loop of it in two ways that matter:
    ///
    /// * **One lock hold** for the whole record, so the verdict is about one
    ///   state of `live`, and no per-key copy of the live bitmap: a holder set
    ///   for a key is one row, so the test is a disjointness check against
    ///   `live` in place. A bulk insert of n rows stays O(n), not O(n·live).
    /// * **`retire` frees keys.** An UPDATE retires a row and installs its
    ///   copy under the same key; that key is held only by a row the record
    ///   itself removes, so it is not a conflict.
    ///
    /// Repeats WITHIN `values` are the caller's to detect — this answers only
    /// "is a key taken by a row that will still be live".
    pub fn any_key_held_outside(
        &self,
        col: ColumnId,
        values: &[&Value],
        retire: &RoaringBitmap,
    ) -> Result<bool> {
        let inner = self.lock();
        let store = inner
            .columns
            .get(col as usize)
            .ok_or(Error::UnknownColumn { column: col })?;
        for value in values {
            let mut holders = store.lookup_eq(col, value)?;
            holders -= retire;
            if !holders.is_disjoint(&inner.live) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Apply ONE `Record::Mutate` — every retirement and every installation —
    /// under a SINGLE lock hold.
    ///
    /// # Why one hold, and not a loop of `insert_row`/`remove_row`
    ///
    /// Those take the lock per row and release it. That is atomic enough for a
    /// one-row record, but a statement spanning N rows would release the lock
    /// N times, and `LiveHandle::resolve` takes that same lock to copy `live`
    /// when its cache is stale. A reader landing between two rows would
    /// materialize a HALF-APPLIED statement, label it with the current version
    /// (the applier bumps only once, at the end), and cache it — and a query
    /// holds its snapshot for its whole life. Half an UPDATE is exactly the
    /// state the one-record-per-statement design exists to make unobservable.
    ///
    /// So the rule is: everything a single record changes happens inside one
    /// critical section. The caller then bumps the version, publishing it.
    ///
    /// # Cost
    ///
    /// The hold is proportional to the statement, so a bulk mutation blocks
    /// snapshot materialization and metadata lookups for its duration. Vector
    /// and tuple-store writes deliberately happen OUTSIDE this call (see the
    /// engine's apply order), so only postings and bitmap work is inside, and
    /// the WAL's installed-payload cap bounds the worst case.
    ///
    /// # Semantics
    ///
    /// Installs are applied before retirements, so a statement that retires and
    /// reinstalls the same ordinal ends with it RETIRED — matching the WAL
    /// record's reading of "retire this set, install these rows". Validation
    /// covers every row before anything mutates: there is no rollback here, so
    /// a bad row must fail the statement whole. Retiring an ordinal that is not
    /// live is a silent no-op, as in `remove_row`, which is what makes replay
    /// idempotent.
    pub fn apply_mutation(
        &mut self,
        retire: &RoaringBitmap,
        install: &[(Ordinal, &Row)],
    ) -> Result<()> {
        let mut inner = self.lock();

        // Validate EVERYTHING first — no partial statement, ever.
        for (_, row) in install {
            inner.schema.validate_row(row)?;
        }

        for (ordinal, row) in install {
            for (col, value) in *row {
                inner.columns[*col as usize].insert(*col, *ordinal, value)?;
            }
            inner.live.insert(ordinal.0);
        }
        // Retire last: see the ordering note above.
        inner.live -= retire;
        Ok(())
    }

    /// Tombstone `ordinal`. Idempotent (clearing a cleared bit is a no-op).
    ///
    /// Postings stay (lazy delete, see module doc). Removing an ordinal that
    /// was never inserted is also a silent no-op — replay may deliver Deletes
    /// for ordinals whose Insert was folded into the snapshot, and the bit is
    /// simply already correct.
    pub fn remove_row(&mut self, ordinal: Ordinal) -> Result<()> {
        self.lock().live.remove(ordinal.0);
        Ok(())
    }

    /// Record that this store's in-memory state now reflects `lsn`.
    /// Called by the applier after each apply (Phase 4c). Monotonic: keeps
    /// max(current, lsn).
    pub fn advance_applied_lsn(&mut self, lsn: Lsn) {
        let mut inner = self.lock();
        if lsn > inner.applied_lsn {
            inner.applied_lsn = lsn;
        }
    }

    /// The watermark last passed to `advance_applied_lsn`. Phase 4c's
    /// checkpoint reads this to know what `last_lsn` to persist.
    pub fn applied_lsn(&self) -> Lsn {
        self.lock().applied_lsn
    }

    /// Point future checkpoints at `dir`, after the directory holding
    /// `metadata.snap` was renamed. Compaction builds a store in a staging
    /// directory and renames it into place; this keeps the in-memory store
    /// rather than reloading it from the file it just wrote.
    pub fn relocate(&mut self, dir: &Path) {
        self.dir = dir.to_path_buf();
    }

    /// Persist the whole state as `metadata.snap`, claiming durability
    /// through `last_lsn`. Crash-safe at every step (see module doc).
    ///
    /// Serialization happens under the lock (consistent view); the IO runs
    /// outside it (readers must not stall on disk).
    ///
    /// `last_lsn` contract (Phase 4c): must be ≤ the applied watermark, and
    /// the WAL may only be truncated up to the min of all three stores'
    /// persisted last_lsns, strictly AFTER all three checkpoints return.
    pub fn checkpoint(&mut self, last_lsn: Lsn) -> Result<()> {
        let bytes = {
            let inner = self.lock();
            Self::encode_snapshot(&inner, last_lsn)?
        };
        crate::metadata::write_snapshot_atomic(&self.dir, TMP_FILE, SNAP_FILE, &bytes)
    }

    /// See the layout doc at the top of the module. Explicit to_le_bytes on
    /// every integer — never host order.
    fn encode_snapshot(inner: &MetadataInner, last_lsn: Lsn) -> Result<Vec<u8>> {
        let mut buf = Vec::new();
        buf.extend_from_slice(MAGIC);
        buf.extend_from_slice(&VERSION.to_le_bytes());
        buf.extend_from_slice(&last_lsn.0.to_le_bytes());

        // Serializing plain data into memory has no fallible step today (no IO,
        // no size cap), but it is surfaced rather than unwrapped — same
        // reasoning as Record::encode in wal.rs.
        let schema_bytes = bincode::serialize(&inner.schema).map_err(io::Error::other)?;
        buf.extend_from_slice(&(schema_bytes.len() as u32).to_le_bytes());
        buf.extend_from_slice(&schema_bytes);

        for store in &inner.columns {
            match store {
                ColumnStore::Int(map) => {
                    buf.extend_from_slice(&(map.len() as u64).to_le_bytes());
                    for (k, bm) in map {
                        buf.extend_from_slice(&k.to_le_bytes());
                        bm.serialize_into(&mut buf)?;
                    }
                }
                ColumnStore::Float(map) => {
                    buf.extend_from_slice(&(map.len() as u64).to_le_bytes());
                    for (k, bm) in map {
                        buf.extend_from_slice(&k.0.to_le_bytes());
                        bm.serialize_into(&mut buf)?;
                    }
                }
                ColumnStore::Text { dict, postings } => {
                    // Invert the dict: token id → string. Ids are dense
                    // 0..postings.len() by construction.
                    let mut names: Vec<&str> = vec![""; postings.len()];
                    for (s, &t) in dict {
                        names[t as usize] = s;
                    }
                    buf.extend_from_slice(&(postings.len() as u64).to_le_bytes());
                    for (name, bm) in names.iter().zip(postings) {
                        buf.extend_from_slice(&(name.len() as u32).to_le_bytes());
                        buf.extend_from_slice(name.as_bytes());
                        bm.serialize_into(&mut buf)?;
                    }
                }
            }
        }

        inner.live.serialize_into(&mut buf)?;

        let crc = crc32(&buf);
        buf.extend_from_slice(&crc.to_le_bytes());
        Ok(buf)
    }

    fn lock(&self) -> MutexGuard<'_, MetadataInner> {
        // Poisoning: only a panic while holding the lock poisons it, and
        // (validate-before-mutate) our critical sections don't have partial
        // states worth protecting. Recover the guard rather than unwrap.
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }
}

// ---------------------------------------------------------------------------
// Reader
// ---------------------------------------------------------------------------

impl Reader {
    /// Ordinals where `col == value`, masked to `live`.
    ///
    /// The mask is THE correctness rule: retired ordinals must never leak out
    /// of this module. Applied here, centrally, so no ColumnStore can forget
    /// it.
    ///
    /// The snapshot is REQUIRED, and that is the point. Masking against the
    /// index's current liveness instead would make every lookup in a query
    /// answer as of a different instant — two predicates ORed together could
    /// then produce a row set matching no single moment in time. A caller must
    /// say which snapshot its answer is relative to, and use that same one for
    /// the whole query.
    pub fn lookup_eq(&self, col: ColumnId, value: &Value, live: &LiveSet) -> Result<RoaringBitmap> {
        let inner = self.lock();
        let store = inner
            .columns
            .get(col as usize)
            .ok_or(Error::UnknownColumn { column: col })?;
        let bm = store.lookup_eq(col, value)?;
        Ok(bm & live.bitmap())
    }

    /// Whether any LIVE row holds `value` in `col` right now: the early
    /// refusal of a duplicate key, before the insert is logged. Only the
    /// commit thread's own [`Writer::is_key_taken`] is authoritative, since
    /// this answer can change as soon as it is given.
    ///
    /// Takes no snapshot, so it costs the same however many rows there are.
    pub fn is_key_taken(&self, col: ColumnId, value: &Value) -> Result<bool> {
        self.lock().is_key_taken(col, value)
    }

    /// Ordinals where `col <op> value`, masked to `live`. TEXT columns yield
    /// empty (defense-in-depth). Snapshot required — see
    /// [`lookup_eq`](Self::lookup_eq).
    pub fn lookup_range(
        &self,
        col: ColumnId,
        op: RangeOp,
        value: &Value,
        live: &LiveSet,
    ) -> Result<RoaringBitmap> {
        let inner = self.lock();
        let store = inner
            .columns
            .get(col as usize)
            .ok_or(Error::UnknownColumn { column: col })?;
        let bm = store.lookup_range(col, op, value)?;
        Ok(bm & live.bitmap())
    }

    /// Clone of the live bitmap. The executor (later) uses this as the
    /// starting candidate set for unfiltered scans.
    pub fn live(&self) -> RoaringBitmap {
        self.lock().live.clone()
    }

    pub fn live_count(&self) -> u64 {
        self.lock().live.len()
    }

    /// A NEW [`LiveHandle`] over the same inner state.
    ///
    /// **Creates a fresh handle with its own version counter starting at zero,
    /// and its own cache.** Only whoever owns the applier bumps a counter, so a
    /// second handle over a live collection would never be invalidated and
    /// would serve its first snapshot forever. Exactly one is created per
    /// collection, when the collection is opened.
    ///
    /// To observe an open collection's liveness, ask the engine for a snapshot
    /// (`Db::live_snapshot`) rather than minting a handle here.
    pub fn live_handle(&self) -> LiveHandle {
        LiveHandle {
            inner: Arc::clone(&self.inner),
            version: AtomicU64::new(0),
            cached: Mutex::new(None),
            materializations: AtomicU64::new(0),
        }
    }

    fn lock(&self) -> MutexGuard<'_, MetadataInner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }
}

// ---------------------------------------------------------------------------
// Liveness snapshots
// ---------------------------------------------------------------------------

/// An immutable, version-tagged snapshot of one collection's liveness.
///
/// Handed to readers as an `Arc<LiveSet>`: a query resolves one at open and
/// iterates it for its whole life, so the rows it can see never change
/// underneath it. Cloning is a pointer bump — the bitmap is never copied per
/// reader.
///
/// The representation is PRIVATE on purpose. Bare `SEARCH` wants a raw bitset
/// for its one-AND inner loop while `WHERE` wants the roaring form to
/// intersect with posting lists; keeping both behind accessors means that
/// second representation can be added without touching a single caller.
pub struct LiveSet {
    /// The [`LiveHandle`] version this snapshot reflects. See that type's
    /// "Version labeling" section — this may LAG the state below, never lead
    /// it.
    version: u64,
    live: RoaringBitmap,
    /// The same set as a flat bitset, ordinal-indexed, LSB-first within each
    /// word. Built once per snapshot so the brute-force search loop keeps a
    /// single AND as its inner liveness test: a roaring `contains` per ordinal
    /// would put a search structure lookup in front of every dot product.
    ///
    /// Sized to the highest live ordinal, not to capacity — an ordinal past the
    /// end is simply not live.
    bits: Box<[u64]>,
}

impl AsRef<[u64]> for LiveSet {
    fn as_ref(&self) -> &[u64] {
        &self.bits
    }
}

impl LiveSet {
    /// Build a snapshot of `live` labeled `version`.
    ///
    /// Callers must read `version` and `live` under the SAME metadata lock —
    /// see [`LiveHandle`]'s "Version labeling".
    ///
    /// Deliberately NOT public: a caller outside this module cannot honour that
    /// rule, and a forged version label poisons the cache permanently.
    pub(crate) fn new(version: u64, live: RoaringBitmap) -> LiveSet {
        let words = live.max().map_or(0, |m| m as usize / 64 + 1);
        let mut bits = vec![0u64; words];
        for o in live.iter() {
            bits[o as usize / 64] |= 1 << (o % 64);
        }
        LiveSet {
            version,
            live,
            bits: bits.into_boxed_slice(),
        }
    }

    /// The version this snapshot reflects.
    pub fn version(&self) -> u64 {
        self.version
    }

    /// Is `ordinal` alive in this snapshot?
    pub fn contains(&self, ordinal: u32) -> bool {
        let word = ordinal as usize / 64;
        self.bits
            .get(word)
            .is_some_and(|w| w >> (ordinal % 64) & 1 == 1)
    }

    /// The flat bitset form, ordinal-indexed, LSB-first within each word.
    ///
    /// For scan loops that test liveness per ordinal and cannot afford a
    /// roaring lookup. An ordinal at or past `bits().len() * 64` is not live.
    pub fn bits(&self) -> &[u64] {
        &self.bits
    }

    /// How many ordinals are alive.
    pub fn len(&self) -> u64 {
        self.live.len()
    }

    /// Were no ordinals alive at this version?
    pub fn is_empty(&self) -> bool {
        self.live.is_empty()
    }

    /// The roaring form, for intersecting with posting lists.
    pub fn bitmap(&self) -> &RoaringBitmap {
        &self.live
    }

    /// Live ordinals in ascending order.
    pub fn iter(&self) -> impl Iterator<Item = u32> + '_ {
        self.live.iter()
    }
}

/// The publish point for one collection's liveness: a version counter the
/// applier bumps, plus the lazily materialized newest snapshot.
///
/// # Why lazy
///
/// Rebuilding a [`LiveSet`] on every write would cost a ~125KB bitmap copy per
/// million rows, on the write path, per statement — ruinous for single-row
/// inserts. So the applier only bumps a counter (no allocation, no copy), and a
/// reader materializes at most once per version, on demand. A write-only
/// workload materializes nothing at all, which is what
/// [`materializations`](Self::materializations) exists to let tests prove.
///
/// # Version labeling
///
/// **A snapshot's version label may LAG the state it holds. It must never LEAD
/// it.**
///
/// The applier's order is: take the metadata lock → mutate `live` → drop the
/// lock → `version.fetch_add`. The counter is therefore bumped strictly AFTER
/// its mutation is visible, so at every instant
/// `version <= mutations-reflected-in-the-bitmap`.
///
/// A reader that reads the counter *inside* the metadata lock inherits that
/// inequality and gets a conservative label — possibly one behind, never one
/// ahead:
///
///   * Label one behind → the next reader sees a version mismatch and
///     re-materializes. Wasteful, correct.
///   * Label one ahead → the cache serves stale liveness **forever**, because
///     nothing will ever invalidate it. This is the bug, and it is exactly
///     what happens if a reader copies the bitmap, releases the lock, and
///     THEN reads the counter.
///
/// Whatever materializes a snapshot must read the counter and the bitmap in
/// one critical section. There is no cheaper ordering that is still correct.
pub struct LiveHandle {
    /// The state a snapshot is materialized FROM.
    inner: Arc<Mutex<MetadataInner>>,
    /// Bumped once per liveness-changing record by the applier.
    version: AtomicU64,
    /// The newest materialized snapshot, if any reader has needed one yet.
    cached: Mutex<Option<Arc<LiveSet>>>,
    /// How many times a snapshot has actually been built. The standing gate on
    /// the snapshot-isolation work: this must stay at ZERO for any write-only
    /// workload.
    materializations: AtomicU64,
}

impl LiveHandle {
    /// The current version. Cheap — no lock.
    pub fn version(&self) -> u64 {
        self.version.load(Ordering::Acquire)
    }

    /// Advance the version, invalidating every cached snapshot.
    ///
    /// Called by the applier AFTER the mutation is visible in every store —
    /// see "Version labeling" above. `Release` so a reader that observes the
    /// new version also observes the writes that preceded it.
    pub fn bump(&self) {
        self.version.fetch_add(1, Ordering::Release);
    }

    /// The cached snapshot, if one has been materialized. Does NOT check
    /// whether it is current.
    pub fn cached(&self) -> Option<Arc<LiveSet>> {
        self.lock_cache().clone()
    }

    /// The snapshot for the current version, materializing it if no reader has
    /// needed this version yet.
    ///
    /// A query calls this ONCE, at open, and carries the returned `Arc` for its
    /// whole life: the rows it can see are then fixed, because a `LiveSet` is
    /// immutable and a later publish swaps the cache rather than editing it.
    ///
    /// # Why the counter is read under the metadata lock
    ///
    /// Holding that lock freezes `live`, so the version read beside it is
    /// bounded by the state being copied — the conservative label "Version
    /// labeling" above requires. Reading the counter after releasing the lock
    /// would let a bump the bitmap does not reflect slip into the label, and a
    /// snapshot labeled one AHEAD is cached forever: nothing will ever
    /// invalidate it.
    ///
    /// # Why the cache lock is held across the materialization
    ///
    /// That is what makes it at most once per version. Two readers racing a
    /// stale cache do not both build: one wins the lock, the other blocks and
    /// then finds a fresh entry. Lock order is CACHE then METADATA and must
    /// stay that way — `bump()` touches only the atomic and takes neither, so
    /// the applier can never close the cycle.
    pub fn resolve(&self) -> Arc<LiveSet> {
        // Fast path: the common case is an unchanged version, and it must not
        // touch the metadata lock the applier is contending for.
        let want = self.version();
        if let Some(cached) = self.cached()
            && cached.version() == want
        {
            return cached;
        }

        let mut cache = self.lock_cache();
        // Re-check: a reader that beat us to the lock may have just filled it.
        if let Some(cached) = cache.as_ref()
            && cached.version() == self.version()
        {
            return Arc::clone(cached);
        }

        let set = {
            let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            // Both reads in ONE critical section. See above.
            Arc::new(LiveSet::new(self.version(), inner.live.clone()))
        };
        self.materializations.fetch_add(1, Ordering::Relaxed);
        *cache = Some(Arc::clone(&set));
        set
    }

    /// How many snapshots have been built over this handle's life.
    pub fn materializations(&self) -> u64 {
        self.materializations.load(Ordering::Relaxed)
    }

    fn lock_cache(&self) -> MutexGuard<'_, Option<Arc<LiveSet>>> {
        self.cached.lock().unwrap_or_else(|e| e.into_inner())
    }
}

// ---------------------------------------------------------------------------
// Snapshot decode (module-level: used by open, tested directly)
// ---------------------------------------------------------------------------

fn corrupt(why: impl Into<String>) -> Error {
    Error::CorruptSnapshot(why.into())
}

/// Take exactly `n` bytes off the front of the cursor.
fn take<'a>(cur: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    if cur.len() < n {
        return Err(corrupt("truncated"));
    }
    let (head, rest) = cur.split_at(n);
    *cur = rest;
    Ok(head)
}

fn read_u32(cur: &mut &[u8]) -> Result<u32> {
    let b: [u8; 4] = take(cur, 4)?.try_into().map_err(|_| corrupt("truncated"))?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64(cur: &mut &[u8]) -> Result<u64> {
    let b: [u8; 8] = take(cur, 8)?.try_into().map_err(|_| corrupt("truncated"))?;
    Ok(u64::from_le_bytes(b))
}

fn read_bitmap(cur: &mut &[u8]) -> Result<RoaringBitmap> {
    // deserialize_from on a &mut &[u8] Reader advances the cursor past the
    // bitmap's self-delimiting encoding.
    RoaringBitmap::deserialize_from(&mut *cur).map_err(|e| corrupt(format!("bitmap: {e}")))
}

/// Inverse of `Writer::encode_snapshot`.
///
/// The trailing CRC is verified FIRST — after that every read is over
/// verified bytes and decode errors can only mean version-logic bugs, not
/// torn files.
fn decode_snapshot(bytes: &[u8]) -> Result<(MetadataInner, Lsn)> {
    // magic + version + last_lsn + schema_len + trailing crc.
    const MIN_LEN: usize = 4 + 4 + 8 + 4 + 4;
    if bytes.len() < MIN_LEN {
        return Err(corrupt("truncated"));
    }
    let (body, crc_tail) = bytes.split_at(bytes.len() - 4);
    let stored_crc = u32::from_le_bytes(crc_tail.try_into().map_err(|_| corrupt("truncated"))?);
    if crc32(body) != stored_crc {
        return Err(corrupt("crc mismatch"));
    }

    let mut cur = body;
    if take(&mut cur, 4)? != MAGIC {
        return Err(corrupt("bad magic"));
    }
    let version = read_u32(&mut cur)?;
    if version != VERSION {
        return Err(corrupt(format!("unsupported version {version}")));
    }
    let last_lsn = Lsn(read_u64(&mut cur)?);

    let schema_len = read_u32(&mut cur)? as usize;
    let schema: Schema = bincode::deserialize(take(&mut cur, schema_len)?)
        .map_err(|e| corrupt(format!("schema: {e}")))?;

    let mut columns = Vec::with_capacity(schema.columns.len());
    for def in &schema.columns {
        match def.ty {
            ColumnType::Int => {
                let n = read_u64(&mut cur)?;
                let mut map = BTreeMap::new();
                for _ in 0..n {
                    let k = i64::from_le_bytes(
                        take(&mut cur, 8)?
                            .try_into()
                            .map_err(|_| corrupt("truncated"))?,
                    );
                    map.insert(k, read_bitmap(&mut cur)?);
                }
                columns.push(ColumnStore::Int(map));
            }
            ColumnType::Float => {
                let n = read_u64(&mut cur)?;
                let mut map = BTreeMap::new();
                for _ in 0..n {
                    let f = f64::from_le_bytes(
                        take(&mut cur, 8)?
                            .try_into()
                            .map_err(|_| corrupt("truncated"))?,
                    );
                    // Written keys are never NaN; a NaN here is corruption
                    // the CRC happened not to catch. Refuse rather than
                    // trip FloatKey's precondition.
                    if f.is_nan() {
                        return Err(corrupt("NaN float key"));
                    }
                    map.insert(FloatKey::new(f), read_bitmap(&mut cur)?);
                }
                columns.push(ColumnStore::Float(map));
            }
            ColumnType::Text => {
                let n = read_u64(&mut cur)?;
                let mut dict = HashMap::new();
                let mut postings = Vec::new();
                for token in 0..n {
                    let len = read_u32(&mut cur)? as usize;
                    let s = String::from_utf8(take(&mut cur, len)?.to_vec())
                        .map_err(|e| corrupt(format!("text key: {e}")))?;
                    dict.insert(s, token as u32);
                    postings.push(read_bitmap(&mut cur)?);
                }
                columns.push(ColumnStore::Text { dict, postings });
            }
        }
    }

    let live = read_bitmap(&mut cur)?;
    if !cur.is_empty() {
        return Err(corrupt("trailing bytes"));
    }

    Ok((
        MetadataInner {
            schema,
            columns,
            live,
            applied_lsn: last_lsn,
        },
        last_lsn,
    ))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// Fuzzing hook: decode `data` as a snapshot body that passed every framing
/// check. Must return (`Ok` or `Err`) for any input, never panic.
#[cfg(feature = "internals")]
#[doc(hidden)]
pub fn fuzz_decode_snapshot(data: &[u8]) -> bool {
    decode_snapshot(&crate::metadata::frame_for_fuzz(MAGIC, VERSION, data)).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metadata::common::{ColumnSpec, ColumnType};
    use std::num::NonZeroUsize;
    use std::sync::atomic::AtomicBool;

    /// Schema used across tests: (a INT, b FLOAT, c TEXT) alongside the vector.
    fn test_schema() -> Schema {
        Schema::from_columns(vec![
            ColumnSpec::Vector {
                name: "vector".into(),
                dim: NonZeroUsize::new(1).unwrap(),
            },
            ColumnSpec::Scalar {
                name: "a".into(),
                ty: ColumnType::Int,
            },
            ColumnSpec::Scalar {
                name: "b".into(),
                ty: ColumnType::Float,
            },
            ColumnSpec::Scalar {
                name: "c".into(),
                ty: ColumnType::Text,
            },
        ])
        .unwrap()
    }

    fn row(a: i64, b: f64, c: &str) -> Row {
        vec![
            (0, Value::Int(a)),
            (1, Value::Float(b)),
            (2, Value::Text(c.into())),
        ]
    }

    /// A snapshot of whatever is live right now — what a query would resolve.
    fn live_now(r: &Reader) -> LiveSet {
        LiveSet::new(0, r.live())
    }

    fn bm(ords: &[u32]) -> RoaringBitmap {
        ords.iter().copied().collect()
    }

    // Writer must stay the single mutator — type-level half of the invariant.
    static_assertions::assert_not_impl_any!(Writer: Clone);
    static_assertions::assert_impl_all!(Reader: Clone, Send);
    // A snapshot that cannot cross a thread boundary is useless to us: readers
    // resolve one and carry it for the life of a query, on their own thread.
    static_assertions::assert_impl_all!(LiveSet: Send, Sync);
    static_assertions::assert_impl_all!(LiveHandle: Send, Sync);

    #[test]
    fn insert_lookup_round_trip_each_type() {
        let dir = tempfile::tempdir().unwrap();
        let (mut w, r) = MetadataIndex::create(dir.path(), test_schema()).unwrap();

        w.insert_row(Ordinal(0), &row(1, 1.5, "x")).unwrap();
        w.insert_row(Ordinal(1), &row(2, 2.5, "y")).unwrap();
        w.insert_row(Ordinal(2), &row(3, 3.5, "x")).unwrap(); // "x" repeats

        assert_eq!(
            r.lookup_eq(0, &Value::Int(2), &live_now(&r)).unwrap(),
            bm(&[1])
        );
        assert_eq!(
            r.lookup_eq(1, &Value::Float(3.5), &live_now(&r)).unwrap(),
            bm(&[2])
        );
        assert_eq!(
            r.lookup_eq(2, &Value::Text("x".into()), &live_now(&r))
                .unwrap(),
            bm(&[0, 2])
        );

        // Never-inserted values → empty bitmap, not Err.
        assert_eq!(
            r.lookup_eq(0, &Value::Int(99), &live_now(&r)).unwrap(),
            bm(&[])
        );
        assert_eq!(
            r.lookup_eq(1, &Value::Float(9.9), &live_now(&r)).unwrap(),
            bm(&[])
        );
        assert_eq!(
            r.lookup_eq(2, &Value::Text("zzz".into()), &live_now(&r))
                .unwrap(),
            bm(&[])
        );
    }

    #[test]
    fn range_boundaries() {
        let dir = tempfile::tempdir().unwrap();
        let (mut w, r) = MetadataIndex::create(dir.path(), test_schema()).unwrap();

        w.insert_row(Ordinal(0), &row(1, 1.0, "p")).unwrap();
        w.insert_row(Ordinal(1), &row(2, 2.0, "q")).unwrap();
        w.insert_row(Ordinal(2), &row(3, 3.0, "r")).unwrap();

        // INT against 2.
        let v = Value::Int(2);
        assert_eq!(
            r.lookup_range(0, RangeOp::Lt, &v, &live_now(&r)).unwrap(),
            bm(&[0])
        );
        assert_eq!(
            r.lookup_range(0, RangeOp::Le, &v, &live_now(&r)).unwrap(),
            bm(&[0, 1])
        );
        assert_eq!(
            r.lookup_range(0, RangeOp::Gt, &v, &live_now(&r)).unwrap(),
            bm(&[2])
        );
        assert_eq!(
            r.lookup_range(0, RangeOp::Ge, &v, &live_now(&r)).unwrap(),
            bm(&[1, 2])
        );

        // FLOAT against 2.0.
        let v = Value::Float(2.0);
        assert_eq!(
            r.lookup_range(1, RangeOp::Lt, &v, &live_now(&r)).unwrap(),
            bm(&[0])
        );
        assert_eq!(
            r.lookup_range(1, RangeOp::Le, &v, &live_now(&r)).unwrap(),
            bm(&[0, 1])
        );
        assert_eq!(
            r.lookup_range(1, RangeOp::Gt, &v, &live_now(&r)).unwrap(),
            bm(&[2])
        );
        assert_eq!(
            r.lookup_range(1, RangeOp::Ge, &v, &live_now(&r)).unwrap(),
            bm(&[1, 2])
        );

        // Bound BETWEEN keys.
        let v = Value::Float(2.5);
        assert_eq!(
            r.lookup_range(1, RangeOp::Lt, &v, &live_now(&r)).unwrap(),
            bm(&[0, 1])
        );
        assert_eq!(
            r.lookup_range(1, RangeOp::Gt, &v, &live_now(&r)).unwrap(),
            bm(&[2])
        );

        // Bounds OUTSIDE the key range.
        assert_eq!(
            r.lookup_range(0, RangeOp::Lt, &Value::Int(0), &live_now(&r))
                .unwrap(),
            bm(&[])
        );
        assert_eq!(
            r.lookup_range(0, RangeOp::Ge, &Value::Int(0), &live_now(&r))
                .unwrap(),
            bm(&[0, 1, 2])
        );
        assert_eq!(
            r.lookup_range(0, RangeOp::Gt, &Value::Int(100), &live_now(&r))
                .unwrap(),
            bm(&[])
        );
        assert_eq!(
            r.lookup_range(0, RangeOp::Le, &Value::Int(100), &live_now(&r))
                .unwrap(),
            bm(&[0, 1, 2])
        );

        // -0.0 and +0.0 land on the same normalized key.
        let mut w2 = w;
        w2.insert_row(Ordinal(3), &row(0, -0.0, "z")).unwrap();
        assert_eq!(
            r.lookup_eq(1, &Value::Float(0.0), &live_now(&r)).unwrap(),
            bm(&[3])
        );
        assert_eq!(
            r.lookup_eq(1, &Value::Float(-0.0), &live_now(&r)).unwrap(),
            bm(&[3])
        );
        // And range bounds treat them identically: nothing is < -0.0 here.
        assert_eq!(
            r.lookup_range(1, RangeOp::Lt, &Value::Float(-0.0), &live_now(&r))
                .unwrap(),
            bm(&[])
        );
        assert_eq!(
            r.lookup_range(1, RangeOp::Le, &Value::Float(-0.0), &live_now(&r))
                .unwrap(),
            bm(&[3])
        );
    }

    #[test]
    fn tombstones_never_leak() {
        let dir = tempfile::tempdir().unwrap();
        let (mut w, r) = MetadataIndex::create(dir.path(), test_schema()).unwrap();

        for ord in 0..3u32 {
            w.insert_row(Ordinal(ord), &row(ord as i64, ord as f64, "same"))
                .unwrap();
        }
        w.remove_row(Ordinal(1)).unwrap();

        assert_eq!(
            r.lookup_eq(2, &Value::Text("same".into()), &live_now(&r))
                .unwrap(),
            bm(&[0, 2])
        );
        assert_eq!(
            r.lookup_eq(0, &Value::Int(1), &live_now(&r)).unwrap(),
            bm(&[])
        );
        assert_eq!(
            r.lookup_range(0, RangeOp::Ge, &Value::Int(0), &live_now(&r))
                .unwrap(),
            bm(&[0, 2])
        );
        assert_eq!(r.live(), bm(&[0, 2]));
        assert_eq!(r.live_count(), 2);
    }

    #[test]
    fn delete_and_insert_are_idempotent() {
        let dir = tempfile::tempdir().unwrap();
        let (mut w, r) = MetadataIndex::create(dir.path(), test_schema()).unwrap();

        let the_row = row(7, 7.0, "seven");
        w.insert_row(Ordinal(0), &the_row).unwrap();
        // Insert twice with the identical row: set semantics, same state.
        w.insert_row(Ordinal(0), &the_row).unwrap();
        assert_eq!(
            r.lookup_eq(0, &Value::Int(7), &live_now(&r)).unwrap(),
            bm(&[0])
        );
        assert_eq!(r.live_count(), 1);

        // Remove twice → same state, no Err.
        w.remove_row(Ordinal(0)).unwrap();
        w.remove_row(Ordinal(0)).unwrap();
        assert_eq!(r.live_count(), 0);
        assert_eq!(
            r.lookup_eq(0, &Value::Int(7), &live_now(&r)).unwrap(),
            bm(&[])
        );

        // Remove a never-inserted ordinal → no Err.
        w.remove_row(Ordinal(999)).unwrap();
        assert_eq!(r.live_count(), 0);
    }

    #[test]
    fn nan_rejected_and_state_untouched() {
        let dir = tempfile::tempdir().unwrap();
        let (mut w, r) = MetadataIndex::create(dir.path(), test_schema()).unwrap();

        let bad = row(1, f64::NAN, "x");
        assert!(matches!(
            w.insert_row(Ordinal(0), &bad),
            Err(Error::NaNRejected { column: 1 })
        ));
        // Validate-before-mutate: nothing was half-inserted.
        assert_eq!(r.live_count(), 0);
        assert_eq!(
            r.lookup_eq(0, &Value::Int(1), &live_now(&r)).unwrap(),
            bm(&[])
        );
        assert_eq!(
            r.lookup_eq(2, &Value::Text("x".into()), &live_now(&r))
                .unwrap(),
            bm(&[])
        );
    }

    #[test]
    fn unknown_column_and_type_mismatch_err() {
        let dir = tempfile::tempdir().unwrap();
        let (mut w, r) = MetadataIndex::create(dir.path(), test_schema()).unwrap();
        w.insert_row(Ordinal(0), &row(1, 1.0, "x")).unwrap();

        assert!(matches!(
            r.lookup_eq(99, &Value::Int(1), &live_now(&r)),
            Err(Error::UnknownColumn { column: 99 })
        ));
        assert!(matches!(
            r.lookup_range(99, RangeOp::Lt, &Value::Int(1), &live_now(&r)),
            Err(Error::UnknownColumn { column: 99 })
        ));
        assert!(matches!(
            r.lookup_eq(0, &Value::Text("x".into()), &live_now(&r)),
            Err(Error::TypeMismatch {
                column: 0,
                expected: ColumnType::Int,
                got: ColumnType::Text,
            })
        ));
        assert!(matches!(
            r.lookup_range(0, RangeOp::Lt, &Value::Float(1.0), &live_now(&r)),
            Err(Error::TypeMismatch { .. })
        ));

        // Insert with a wrong-typed value → TypeMismatch, state untouched.
        let bad = vec![
            (0, Value::Text("nope".into())),
            (1, Value::Float(1.0)),
            (2, Value::Text("x".into())),
        ];
        assert!(matches!(
            w.insert_row(Ordinal(1), &bad),
            Err(Error::TypeMismatch { column: 0, .. })
        ));
        assert_eq!(r.live_count(), 1);
    }

    #[test]
    fn range_on_text_returns_empty() {
        let dir = tempfile::tempdir().unwrap();
        let (mut w, r) = MetadataIndex::create(dir.path(), test_schema()).unwrap();
        w.insert_row(Ordinal(0), &row(1, 1.0, "x")).unwrap();

        for op in [RangeOp::Lt, RangeOp::Le, RangeOp::Gt, RangeOp::Ge] {
            let got = r
                .lookup_range(2, op, &Value::Text("x".into()), &live_now(&r))
                .unwrap();
            assert_eq!(got, bm(&[]), "range on TEXT must be empty, op {op:?}");
        }
    }

    #[test]
    fn snapshot_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        {
            let (mut w, _r) = MetadataIndex::create(dir.path(), test_schema()).unwrap();
            w.insert_row(Ordinal(0), &row(1, 1.0, "x")).unwrap();
            w.insert_row(Ordinal(1), &row(2, 2.0, "y")).unwrap();
            w.insert_row(Ordinal(2), &row(3, 3.0, "x")).unwrap();
            w.remove_row(Ordinal(1)).unwrap();
            w.checkpoint(Lsn(7)).unwrap();
        }

        let (_w, r, lsn) = MetadataIndex::open(dir.path(), test_schema()).unwrap();
        assert_eq!(lsn, Lsn(7));
        assert_eq!(r.live(), bm(&[0, 2]));
        assert_eq!(
            r.lookup_eq(2, &Value::Text("x".into()), &live_now(&r))
                .unwrap(),
            bm(&[0, 2])
        );
        assert_eq!(
            r.lookup_eq(0, &Value::Int(2), &live_now(&r)).unwrap(),
            bm(&[])
        ); // tombstoned
        assert_eq!(
            r.lookup_range(1, RangeOp::Ge, &Value::Float(2.0), &live_now(&r))
                .unwrap(),
            bm(&[2])
        );
    }

    #[test]
    fn crc_fallback_to_empty() {
        let dir = tempfile::tempdir().unwrap();
        let snap = dir.path().join(SNAP_FILE);

        let populate = |dir: &Path| {
            let (mut w, _r) = MetadataIndex::create(dir, test_schema()).unwrap();
            w.insert_row(Ordinal(0), &row(1, 1.0, "x")).unwrap();
            w.checkpoint(Lsn(5)).unwrap();
        };
        let assert_empty_fallback = |dir: &Path| {
            let (_w, r, lsn) = MetadataIndex::open(dir, test_schema()).unwrap();
            assert_eq!(lsn, Lsn(0));
            assert_eq!(r.live_count(), 0);
            assert_eq!(
                r.lookup_eq(0, &Value::Int(1), &live_now(&r)).unwrap(),
                bm(&[])
            );
        };

        // Flip one byte in the middle.
        populate(dir.path());
        let mut bytes = std::fs::read(&snap).unwrap();
        let mid = bytes.len() / 2;
        bytes[mid] ^= 0xFF;
        std::fs::write(&snap, &bytes).unwrap();
        assert_empty_fallback(dir.path());

        // Truncated file.
        populate(dir.path());
        let bytes = std::fs::read(&snap).unwrap();
        std::fs::write(&snap, &bytes[..bytes.len() / 2]).unwrap();
        assert_empty_fallback(dir.path());

        // Pure zeroes.
        std::fs::write(&snap, vec![0u8; 128]).unwrap();
        assert_empty_fallback(dir.path());
    }

    #[test]
    fn crash_mid_checkpoint_keeps_old_snapshot() {
        let dir = tempfile::tempdir().unwrap();
        {
            let (mut w, _r) = MetadataIndex::create(dir.path(), test_schema()).unwrap();
            w.insert_row(Ordinal(0), &row(1, 1.0, "x")).unwrap();
            w.checkpoint(Lsn(5)).unwrap();
        }
        // The crash artifact: garbage tmp that never got renamed.
        std::fs::write(dir.path().join(TMP_FILE), b"garbage from a crash").unwrap();

        let (mut w, r, lsn) = MetadataIndex::open(dir.path(), test_schema()).unwrap();
        assert_eq!(lsn, Lsn(5), "good snap must load; tmp must be ignored");
        assert_eq!(
            r.lookup_eq(0, &Value::Int(1), &live_now(&r)).unwrap(),
            bm(&[0])
        );

        // A fresh checkpoint overwrites the stale tmp and succeeds.
        w.insert_row(Ordinal(1), &row(2, 2.0, "y")).unwrap();
        w.checkpoint(Lsn(6)).unwrap();
        let (_w, r, lsn) = MetadataIndex::open(dir.path(), test_schema()).unwrap();
        assert_eq!(lsn, Lsn(6));
        assert_eq!(r.live_count(), 2);
    }

    #[test]
    fn schema_mismatch_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        {
            let schema = Schema::from_columns(vec![
                ColumnSpec::Vector {
                    name: "vector".into(),
                    dim: NonZeroUsize::new(1).unwrap(),
                },
                ColumnSpec::Scalar {
                    name: "a".into(),
                    ty: ColumnType::Int,
                },
            ])
            .unwrap();
            let (_w, _r) = MetadataIndex::create(dir.path(), schema).unwrap();
        }
        let other = Schema::from_columns(vec![
            ColumnSpec::Vector {
                name: "vector".into(),
                dim: NonZeroUsize::new(1).unwrap(),
            },
            ColumnSpec::Scalar {
                name: "a".into(),
                ty: ColumnType::Text,
            },
        ])
        .unwrap();
        assert!(matches!(
            MetadataIndex::open(dir.path(), other),
            Err(Error::SchemaMismatch)
        ));
    }

    // -----------------------------------------------------------------------
    // Liveness snapshots
    // -----------------------------------------------------------------------

    /// Build a handle over a throwaway index, without touching the filesystem.
    fn live_handle() -> LiveHandle {
        live_handle_with_state().0
    }

    /// As above, but also hands back the inner state so a test can play the
    /// applier: mutate `live` under the lock, then bump. No IO, so a synthetic
    /// writer bumps on a microsecond scale — the engine's own write path is
    /// fsync-bound at ~1.5ms and could never race a reader hard enough to be
    /// evidence of anything.
    fn live_handle_with_state() -> (LiveHandle, Arc<Mutex<MetadataInner>>) {
        let inner = Arc::new(Mutex::new(MetadataInner::empty(test_schema())));
        let handle = Reader {
            inner: Arc::clone(&inner),
        }
        .live_handle();
        (handle, inner)
    }

    // -----------------------------------------------------------------------
    // apply_mutation — one statement, one publish
    // -----------------------------------------------------------------------

    /// A `Record::Mutate` retires and installs in ONE lock hold.
    ///
    /// The tear this rules out is specific and reachable. `resolve`'s fast path
    /// returns the cached snapshot while the version is unchanged, so a reader
    /// mid-statement usually sees the clean pre-state. But if the cache is
    /// STALE when it resolves — a previous bump that no reader has materialized
    /// yet — it takes the metadata lock and copies `live` as it finds it. With
    /// per-row locking that copy lands between two rows of the statement, and
    /// the half-applied result gets LABELLED with the current version and
    /// cached. A query holding it sees half an UPDATE for its entire life.
    ///
    /// The invariant asserted is the one a caller actually cares about: an
    /// UPDATE moves rows from set A to set B, so the live COUNT never changes.
    /// Any observed count other than `N` is a statement caught mid-flight.
    #[test]
    fn apply_mutation_publishes_retire_and_install_together() {
        const N: u32 = 64;
        const ROUNDS: usize = 300;

        let dir = tempfile::tempdir().unwrap();
        let (mut w, r) = MetadataIndex::create(dir.path(), test_schema()).unwrap();
        let live = Arc::new(r.live_handle());

        // Seed set A live.
        let set_a: Vec<(Ordinal, Row)> = (0..N)
            .map(|o| (Ordinal(o), row(o as i64, 0.0, "a")))
            .collect();
        let set_b: Vec<(Ordinal, Row)> = (N..2 * N)
            .map(|o| (Ordinal(o), row(o as i64, 0.0, "b")))
            .collect();
        for (ord, r) in &set_a {
            w.insert_row(*ord, r).unwrap();
        }
        live.bump();

        let stop = Arc::new(AtomicBool::new(false));
        let reader = {
            let live = Arc::clone(&live);
            let stop = Arc::clone(&stop);
            std::thread::spawn(move || {
                let mut worst = None;
                while !stop.load(Ordering::Relaxed) {
                    let snap = live.resolve();
                    if snap.len() != u64::from(N) {
                        worst = Some(snap.len());
                        break;
                    }
                }
                worst
            })
        };

        let bitmap_of =
            |rows: &[(Ordinal, Row)]| -> RoaringBitmap { rows.iter().map(|(o, _)| o.0).collect() };
        for i in 0..ROUNDS {
            let (retire, install) = if i % 2 == 0 {
                (bitmap_of(&set_a), &set_b)
            } else {
                (bitmap_of(&set_b), &set_a)
            };
            let installs: Vec<(Ordinal, &Row)> = install.iter().map(|(o, r)| (*o, r)).collect();
            w.apply_mutation(&retire, &installs).unwrap();
            // Publish AFTER the statement is whole, exactly as the applier does.
            live.bump();
        }

        stop.store(true, Ordering::Relaxed);
        let torn = reader.join().unwrap();
        assert_eq!(
            torn, None,
            "a reader observed {torn:?} live rows — a statement was visible half-applied"
        );
    }

    /// Validation covers the WHOLE statement before anything mutates. A bad row
    /// in the middle must leave the index untouched, not half-installed — there
    /// is no rollback here, and a partially applied statement would be
    /// published by the very next bump.
    #[test]
    fn apply_mutation_validates_every_row_before_mutating() {
        let dir = tempfile::tempdir().unwrap();
        let (mut w, r) = MetadataIndex::create(dir.path(), test_schema()).unwrap();

        w.insert_row(Ordinal(0), &row(1, 1.0, "keep")).unwrap();
        let before = r.live();

        let good = row(2, 2.0, "new");
        // Column 1 is FLOAT; an Int there is a type error.
        let bad: Row = vec![
            (0, Value::Int(3)),
            (1, Value::Int(3)),
            (2, Value::Text("bad".into())),
        ];
        let installs: Vec<(Ordinal, &Row)> = vec![(Ordinal(1), &good), (Ordinal(2), &bad)];

        let retire: RoaringBitmap = [0u32].into_iter().collect();
        w.apply_mutation(&retire, &installs)
            .expect_err("a bad row anywhere fails the whole statement");

        assert_eq!(
            r.live(),
            before,
            "a refused statement must not retire, install, or otherwise touch liveness"
        );
    }

    /// Replay redelivers a statement verbatim until a checkpoint folds it away,
    /// so applying it twice must be indistinguishable from once.
    #[test]
    fn apply_mutation_is_idempotent() {
        let dir = tempfile::tempdir().unwrap();
        let (mut w, r) = MetadataIndex::create(dir.path(), test_schema()).unwrap();

        for o in 0..4u32 {
            w.insert_row(Ordinal(o), &row(o as i64, 0.0, "old"))
                .unwrap();
        }

        let new_row = row(99, 9.0, "new");
        let installs: Vec<(Ordinal, &Row)> = vec![(Ordinal(10), &new_row)];
        let retire: RoaringBitmap = [1u32, 2].into_iter().collect();

        w.apply_mutation(&retire, &installs).unwrap();
        let once = r.live();
        w.apply_mutation(&retire, &installs).unwrap();

        assert_eq!(r.live(), once, "replaying a statement changes nothing");
        assert_eq!(once, bm(&[0, 3, 10]));
    }

    #[test]
    fn live_set_carries_its_version() {
        let set = LiveSet::new(7, bm(&[1, 4, 9]));

        assert_eq!(set.version(), 7);
        assert_eq!(set.len(), 3);
        assert!(!set.is_empty());
        assert!(set.contains(4));
        assert!(!set.contains(5));
        assert_eq!(set.iter().collect::<Vec<_>>(), vec![1, 4, 9]);
        assert_eq!(set.bitmap(), &bm(&[1, 4, 9]));

        assert!(LiveSet::new(0, RoaringBitmap::new()).is_empty());
    }

    /// THE point of the Arc: two readers of the same published snapshot get the
    /// same ALLOCATION, not two copies of the bitmap. `ptr_eq` is the only
    /// assertion that actually proves we never memcpy'd it — a value-equality
    /// check would pass just as happily on a clone.
    #[test]
    fn resolving_twice_at_one_version_reuses_the_arc() {
        let (handle, inner) = live_handle_with_state();
        inner.lock().unwrap().live = bm(&[0, 1, 2]);

        let a = handle.resolve();
        let b = handle.resolve();

        assert!(Arc::ptr_eq(&a, &b), "readers must share one allocation");
        assert_eq!(a.len(), 3);
        assert_eq!(
            handle.materializations(),
            1,
            "an unchanged version must not rebuild"
        );
    }

    #[test]
    fn a_bump_forces_a_new_snapshot() {
        let (handle, inner) = live_handle_with_state();
        inner.lock().unwrap().live = bm(&[0]);
        let first = handle.resolve();

        // Play the applier: mutate under the lock, THEN bump.
        inner.lock().unwrap().live = bm(&[0, 1]);
        handle.bump();
        let second = handle.resolve();

        assert!(!Arc::ptr_eq(&first, &second), "a bump must swap the Arc");
        assert_eq!(second.version(), 1);
        assert_eq!(second.len(), 2);
        assert_eq!(handle.materializations(), 2);

        // The old snapshot stays alive and UNCHANGED for whoever still holds
        // it — that is the whole basis of snapshot isolation.
        assert_eq!(Arc::strong_count(&first), 1);
        assert_eq!(first.len(), 1, "an old snapshot is unaffected by the swap");
        assert_eq!(first.version(), 0);
    }

    #[test]
    fn bump_advances_the_version() {
        let handle = Arc::new(live_handle());
        assert_eq!(handle.version(), 0);

        handle.bump();
        assert_eq!(handle.version(), 1);

        // Across a thread, so the Release/Acquire pairing is exercised rather
        // than assumed: the applier bumps on the WAL thread, readers load on
        // their own.
        let writer = Arc::clone(&handle);
        std::thread::spawn(move || {
            for _ in 0..1_000 {
                writer.bump();
            }
        })
        .join()
        .expect("bumper panicked");

        assert_eq!(handle.version(), 1_001);
    }

    /// THE subtle one. A snapshot's version label must never LEAD the state it
    /// holds — see `LiveHandle`'s "Version labeling".
    ///
    /// The assertion works because the writer is insert-only and dense from 0:
    /// after k inserts the version is k and the bitmap holds k rows, so a
    /// correct label lags or matches (`version <= len`). An implementation that
    /// reads the counter AFTER releasing the metadata lock can pick up a bump
    /// the copied bitmap does not reflect, and that shows up here — and only
    /// here — as `version > len`.
    ///
    /// Verified falsifiable by moving the counter read out of the critical
    /// section, which fails this in well under a second.
    #[test]
    fn snapshot_version_never_leads_its_contents() {
        const WRITES: u32 = 20_000;
        const READERS: usize = 4;
        /// How many times each reader must evaluate the assertion before the
        /// test is allowed to finish. A run where the readers never got
        /// scheduled would pass vacuously, so this is a floor on coverage.
        ///
        /// Enforced by the loop CONDITION, never asserted afterwards. Whether a
        /// thread gets CPU is a property of the machine — under a full suite
        /// four readers compete with every other test — and asserting on it
        /// makes the test fail for reasons that have nothing to do with the code
        /// it covers. The condition instead makes a starved run SLOWER rather
        /// than red: once the writer stops bumping, `resolve` takes its fast
        /// path (an atomic load and an `Arc` clone, no lock, no bitmap copy), so
        /// the remaining checks cost nanoseconds apiece.
        const MIN_CHECKS: u64 = 1_000;

        let (handle, inner) = live_handle_with_state();
        let handle = Arc::new(handle);
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));

        let mut readers = Vec::new();
        for _ in 0..READERS {
            let handle = Arc::clone(&handle);
            let stop = Arc::clone(&stop);
            readers.push(std::thread::spawn(move || {
                let mut seen = 0u64;
                // Run for as long as the writer does — that is where the
                // interleaving worth testing lives — and then keep going until
                // this reader has met the floor.
                while !stop.load(Ordering::Relaxed) || seen < MIN_CHECKS {
                    let set = handle.resolve();
                    assert!(
                        set.version() <= set.len(),
                        "snapshot labeled v{} holds only {} rows — the label LEADS \
                         its contents, so the counter was read outside the lock",
                        set.version(),
                        set.len()
                    );
                    seen += 1;
                }
                seen
            }));
        }

        // The applier's order: mutate under the lock, drop it, then bump.
        for o in 0..WRITES {
            inner
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .live
                .insert(o);
            handle.bump();
        }
        stop.store(true, Ordering::Relaxed);

        let total: u64 = readers
            .into_iter()
            .map(|h| h.join().expect("reader panicked"))
            .sum();

        assert_eq!(handle.version(), WRITES as u64);
        // STRUCTURAL, not statistical: the loop condition already guarantees
        // it. Kept so a future edit that weakens the condition fails here
        // instead of quietly making the test vacuous.
        assert!(
            total >= READERS as u64 * MIN_CHECKS,
            "each reader must meet the coverage floor; got {total} across {READERS}"
        );
    }

    /// Two readers racing a stale cache must not both build. At-most-once is
    /// structural — the cache lock is held across the materialization — so this
    /// is exact, not statistical.
    #[test]
    fn racing_readers_materialize_once_per_version() {
        const READERS: usize = 8;

        let (handle, inner) = live_handle_with_state();
        inner.lock().unwrap().live = bm(&[0, 1, 2, 3]);
        let handle = Arc::new(handle);

        // Release them all onto a cold cache at the same instant.
        let go = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut threads = Vec::new();
        for _ in 0..READERS {
            let handle = Arc::clone(&handle);
            let go = Arc::clone(&go);
            threads.push(std::thread::spawn(move || {
                while !go.load(Ordering::Acquire) {
                    std::hint::spin_loop();
                }
                handle.resolve()
            }));
        }
        go.store(true, Ordering::Release);

        let sets: Vec<_> = threads
            .into_iter()
            .map(|t| t.join().expect("reader panicked"))
            .collect();

        assert_eq!(
            handle.materializations(),
            1,
            "{READERS} readers on one version must build exactly one snapshot"
        );
        for set in &sets {
            assert!(
                Arc::ptr_eq(set, &sets[0]),
                "every racing reader must get the same allocation"
            );
            assert_eq!(set.len(), 4);
        }
    }

    /// A `LiveSet` carries the same set twice — roaring for intersecting with
    /// posting lists, a flat bitset for the search loop's inner test. Two
    /// representations of one truth is a correctness risk in itself, so they
    /// are pinned against each other across sparse, dense, and word-boundary
    /// ordinals.
    #[test]
    fn bits_and_bitmap_agree() {
        let ords = [0u32, 1, 63, 64, 65, 127, 128, 4_095, 100_000];
        let set = LiveSet::new(1, ords.iter().copied().collect());

        for o in 0..=200u32 {
            assert_eq!(
                set.contains(o),
                set.bitmap().contains(o),
                "representations disagree at ordinal {o}"
            );
        }
        for o in ords {
            assert!(set.contains(o), "ordinal {o} should be live");
        }
        // Past the end of the bitset is simply not live, not a panic.
        assert!(!set.contains(100_001));
        assert!(!set.contains(u32::MAX));

        // Sized to the highest live ordinal, not to some capacity.
        assert_eq!(set.bits().len(), 100_000 / 64 + 1);

        // An empty set has no words at all and still answers.
        let empty = LiveSet::new(0, RoaringBitmap::new());
        assert!(empty.bits().is_empty());
        assert!(!empty.contains(0));
    }

    /// Baseline for the standing gate: a handle nobody has read materializes
    /// nothing. Every commit after the applier starts bumping must keep this
    /// true for write-only workloads.
    #[test]
    fn materialization_counter_starts_at_zero() {
        let handle = live_handle();
        assert_eq!(handle.materializations(), 0);
        assert!(handle.cached().is_none());

        handle.bump();
        handle.bump();
        assert_eq!(
            handle.materializations(),
            0,
            "bumping a version must not build a snapshot"
        );

        handle.resolve();
        assert_eq!(handle.materializations(), 1, "a read builds one snapshot");
    }
}
