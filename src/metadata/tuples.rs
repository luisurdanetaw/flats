//! Phase 4b — the tuple store: raw metadata values, addressable by ordinal.
//!
//! The metadata index (4a) answers "WHICH ordinals match?" — bitmaps only; it
//! cannot give values back (a posting list knows membership, not the row).
//! SEARCH's RETURNING clause needs the actual string/int/float values. This
//! store is that inverse access path: ordinal → row values.
//!
//! Same ordinal space as FlatIndex and MetadataIndex (the ONE `Ordinal` type
//! from common.rs) — that is the implicit integration contract.
//!
//! # PERSISTENCE DECISION (spec says pick one and document it — this is it)
//!
//! **Chosen: whole-snapshot serialize-and-rename, identical to Phase 4a.**
//! The spec's alternative was the FlatIndex pattern (mmap + header +
//! double-buffered watermark). Reasons to NOT take it yet:
//!
//!   1. Variable-length values break the "appends at known offsets" premise
//!      that makes FlatIndex's mmap layout simple. A (fixed index region +
//!      data heap) file is a real allocator with growth/remap — the
//!      complexity jump is large and none of it is conceptually new.
//!   2. Metadata rows are small next to vectors (a 768-dim f32 vector is
//!      3 KiB; a row is tens of bytes), so rewriting the snapshot at
//!      checkpoint is cheap relative to work the system already does.
//!   3. One persistence pattern shared by 4a and 4b = one set of crash
//!      semantics to reason about (and one set of bugs).
//!
//! Revisit (graduate to mmap) when checkpoint time shows up in profiles —
//! that's a swap of `checkpoint`/`open` internals; the API doesn't move.
//!
//! # In-memory shape
//!
//! `slots: Vec<Slot>`, indexed directly by ordinal — the ordinal space is
//! dense and append-mostly (FlatIndex allocates sequentially), so a Vec beats
//! a HashMap; sparse writes just grow the Vec with `Vacant` filler.
//! Row values are stored POSITIONALLY (`Vec<Value>` where position ==
//! ColumnId — ids are dense 0..n by Schema construction), so `get` is an
//! index, not a search.
//!
//! This store does NOT decide what is visible, and does not destroy anything on
//! delete. The metadata index's `live` bitmap is liveness's sole owner, and a
//! reader holding an older liveness snapshot must still be able to read the
//! values of a row that has since been retired — otherwise a row could vanish
//! out from under an open cursor. Retired values are reclaimed by compaction,
//! not by `delete_row`.
//!
//! # `tuples.snap` layout
//!
//! ```text
//! offset  size  field
//! 0       4     magic       b"TUP0"
//! 4       4     version     u32 = 1
//! 8       8     last_lsn    u64
//! 16      4     body_len    u32, the low 32 bits: a body can pass 4 GiB
//! 20      var   body        bincode((Schema, Vec<Slot>))
//! end-4   4     crc32       over ALL preceding bytes
//! ```
//!
//! Contrast with 4a on purpose: there we hand-frame (roaring bitmaps have
//! their own serializer), here the whole body is plain serde data so ONE
//! bincode call does it. Same envelope (magic/version/lsn/crc + tmp-fsync-
//! rename-dirfsync), different body strategy.

use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::metadata::common::{ColumnId, Lsn, Ordinal, Row, Schema, Value};

const MAGIC: &[u8; 4] = b"TUP0";
/// 3 = the embedded `Schema` carries a PRIMARY KEY. The body is
/// `(schema, slots)`, so a field added to the schema re-shapes this file.
const VERSION: u32 = 3;
const SNAP_FILE: &str = "tuples.snap";
const TMP_FILE: &str = "tuples.snap.tmp";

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

/// One ordinal's storage cell.
//
// Serde: persisted inside the snapshot body. bincode tags variants
// positionally — append only, never reorder.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
enum Slot {
    /// Never written (a hole from sparse ordinals, or beyond the highest
    /// write).
    Vacant,
    /// Values positionally by ColumnId.
    Live(Vec<Value>),
}

/// What `Reader::get` hands back. An enum instead of Option so the executor
/// can distinguish "deleted row" (normal: skip / surface as gone) from
/// "vacant" (an ordinal the flat index thinks exists but we never stored —
/// under 4c's apply protocol that means replay hasn't caught up or there's a
/// consistency bug; the executor may want to treat it loudly).
#[derive(Debug, Clone, PartialEq)]
pub enum RowGet {
    /// The requested columns' values, in the order requested.
    Live(Vec<Value>),
    /// No row was ever written at this ordinal.
    ///
    /// NOT a deleted row. There used to be a `Deleted` variant here, back when
    /// this store destroyed values on delete and reported a tombstone — a
    /// second authority on visibility. Retiring a row now clears one bit in the
    /// metadata index and leaves this store untouched, so a retired row still
    /// reads back `Live`. Whether it is VISIBLE is a question only a liveness
    /// snapshot can answer.
    Missing,
}

struct TupleInner {
    schema: Schema,
    /// slots[ordinal] — dense, grows on demand, Vacant-filled.
    slots: Vec<Slot>,
    /// Same watermark protocol as 4a.
    applied_lsn: Lsn,
}

impl TupleInner {
    fn empty(schema: Schema) -> TupleInner {
        TupleInner {
            schema,
            slots: Vec::new(),
            applied_lsn: Lsn(0),
        }
    }

    /// Make sure `slots[ordinal]` exists, growing with Vacant filler.
    fn slot_mut(&mut self, ordinal: Ordinal) -> &mut Slot {
        let idx = ordinal.0 as usize;
        if idx >= self.slots.len() {
            self.slots.resize(idx + 1, Slot::Vacant);
        }
        &mut self.slots[idx]
    }
}

/// Single mutator; NOT Clone (same posture as 4a — pinned with
/// static_assertions in tests).
pub struct Writer {
    inner: Arc<Mutex<TupleInner>>,
    dir: PathBuf,
}

/// Cloneable read handle.
#[derive(Clone)]
pub struct Reader {
    inner: Arc<Mutex<TupleInner>>,
}

/// Namespace for constructors (mirrors MetadataIndex / FlatIndex).
pub struct TupleStore;

impl TupleStore {
    /// Identical protocol to `MetadataIndex::create`: empty inner, handles,
    /// initial `checkpoint(Lsn(0))` so `open` never sees a missing file for
    /// an existing collection.
    pub fn create(dir: &Path, schema: Schema) -> Result<(Writer, Reader)> {
        Self::create_at(dir, schema, Lsn(0))
    }

    /// `create`, as if checkpointed through `lsn`: replay passes over every
    /// record up to it, on this open and every later one.
    pub(crate) fn create_at(dir: &Path, schema: Schema, lsn: Lsn) -> Result<(Writer, Reader)> {
        let inner = Arc::new(Mutex::new(TupleInner::empty(schema)));
        let mut writer = Writer {
            inner: inner.clone(),
            dir: dir.to_path_buf(),
        };
        let reader = Reader { inner };
        writer.advance_applied_lsn(lsn);
        writer.checkpoint(lsn)?;
        Ok((writer, reader))
    }

    /// Identical protocol to `MetadataIndex::open` (read the design deviation
    /// note there — same reasoning, same schema cross-check): a missing or
    /// corrupt snapshot falls back to empty at Lsn(0) (surfaced, not silent;
    /// WAL replay rebuilds), while a schema mismatch is a real error.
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
            None => TupleInner::empty(schema),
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

    /// Same contract as `MetadataIndex::open_or_create` — see the idempotent-
    /// materialization note there.
    pub fn open_or_create(dir: &Path, schema: Schema) -> Result<(Writer, Reader, Lsn)> {
        if dir.join(SNAP_FILE).exists() {
            Self::open(dir, schema)
        } else {
            let (w, r) = Self::create(dir, schema)?;
            Ok((w, r, Lsn(0)))
        }
    }
}

impl Writer {
    /// Store the full row at `ordinal`. Idempotent under WAL replay (replay
    /// re-delivers an IDENTICAL row; overwriting a Live slot with the same
    /// values is a no-op in effect).
    ///
    /// Validation runs BEFORE any mutation — the same shared check as 4a, so
    /// nothing is half-written on Err (and NaN is rejected here too: one
    /// boundary, one rule, both stores).
    pub fn write_row(&mut self, ordinal: Ordinal, row: &Row) -> Result<()> {
        let mut inner = self.lock();
        inner.schema.validate_row(row)?;
        // Reshape the (ColumnId, Value) row into positional Vec<Value>.
        // validate_row proved every column appears exactly once, so every
        // position gets filled; ids are dense 0..n by Schema construction.
        let mut values = vec![Value::Int(0); row.len()];
        for (col, value) in row {
            values[*col as usize] = value.clone();
        }
        *inner.slot_mut(ordinal) = Slot::Live(values);
        Ok(())
    }

    /// Same contract as `metadata::index::Writer::advance_applied_lsn`:
    /// monotonic, keeps max(current, lsn).
    pub fn advance_applied_lsn(&mut self, lsn: Lsn) {
        let mut inner = self.lock();
        if lsn > inner.applied_lsn {
            inner.applied_lsn = lsn;
        }
    }

    /// Same contract as 4a's `applied_lsn`.
    pub fn applied_lsn(&self) -> Lsn {
        self.lock().applied_lsn
    }

    /// Point future checkpoints at `dir`, after the directory holding
    /// `tuples.snap` was renamed. Compaction builds a store in a staging
    /// directory and renames it into place; this keeps the in-memory store
    /// rather than reloading it from the file it just wrote.
    pub fn relocate(&mut self, dir: &Path) {
        self.dir = dir.to_path_buf();
    }

    /// Same crash-safe dance as 4a — encode under lock, IO outside it:
    /// write tmp → tmp.sync_all() → rename → fsync dir.
    pub fn checkpoint(&mut self, last_lsn: Lsn) -> Result<()> {
        let bytes = {
            let inner = self.lock();
            Self::encode_snapshot(&inner, last_lsn)?
        };
        crate::metadata::write_snapshot_atomic(&self.dir, TMP_FILE, SNAP_FILE, &bytes)
    }

    /// See the layout doc at the top of the module. Explicit to_le_bytes on
    /// every integer — never host order.
    fn encode_snapshot(inner: &TupleInner, last_lsn: Lsn) -> Result<Vec<u8>> {
        let mut buf = Vec::new();
        buf.extend_from_slice(MAGIC);
        buf.extend_from_slice(&VERSION.to_le_bytes());
        buf.extend_from_slice(&last_lsn.0.to_le_bytes());

        // Plain data into memory — no fallible step today, but surfaced rather
        // than unwrapped (same reasoning as Record::encode in wal.rs).
        let body = bincode::serialize(&(&inner.schema, &inner.slots)).map_err(io::Error::other)?;
        buf.extend_from_slice(&stored_len(body.len()).to_le_bytes());
        buf.extend_from_slice(&body);

        let crc = crc32(&buf);
        buf.extend_from_slice(&crc.to_le_bytes());
        Ok(buf)
    }

    fn lock(&self) -> MutexGuard<'_, TupleInner> {
        // Same poisoning posture as 4a: recover via into_inner, don't unwrap.
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl Reader {
    /// Fetch `columns`' values at `ordinal`, in the order requested.
    ///
    /// An unknown ColumnId is a caller bug and errs loudly — even for a
    /// Vacant or Tombstoned slot.
    pub fn get(&self, ordinal: Ordinal, columns: &[ColumnId]) -> Result<RowGet> {
        let inner = self.lock();
        for col in columns {
            if *col as usize >= inner.schema.columns.len() {
                return Err(Error::UnknownColumn { column: *col });
            }
        }
        match inner.slots.get(ordinal.0 as usize) {
            None | Some(Slot::Vacant) => Ok(RowGet::Missing),
            Some(Slot::Live(values)) => Ok(RowGet::Live(
                columns
                    .iter()
                    .map(|&c| values[c as usize].clone())
                    .collect(),
            )),
        }
    }

    fn lock(&self) -> MutexGuard<'_, TupleInner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// The `body_len` field for a body of `len` bytes: its low 32 bits.
fn stored_len(len: usize) -> u32 {
    (len as u64 & u64::from(u32::MAX)) as u32
}

/// The body in `head`, a snapshot without its trailing CRC.
///
/// The body is everything after the fixed fields: the file's own size says how
/// long it is, and the CRC has vouched for every byte. `body_len` can only
/// confirm it, because it wraps past 4 GiB. Taking it at its word made every
/// larger snapshot unreadable, after the log had been cut to match it.
fn body_of(head: &[u8]) -> Result<&[u8]> {
    let corrupt = |why: &str| Error::CorruptSnapshot(why.into());
    let (fixed, body) = head.split_at_checked(20).ok_or_else(|| corrupt("truncated"))?;
    let claimed = u32::from_le_bytes(fixed[16..].try_into().map_err(|_| corrupt("truncated"))?);
    if stored_len(body.len()) != claimed {
        return Err(corrupt("the body length does not match the file"));
    }
    Ok(body)
}

/// Inverse of encode_snapshot. The trailing CRC is verified FIRST (see 4a's
/// decode_snapshot for the rationale); any failure below is CorruptSnapshot,
/// which `open` turns into the empty-at-Lsn(0) fallback.
fn decode_snapshot(bytes: &[u8]) -> Result<(TupleInner, Lsn)> {
    let corrupt = |why: &str| Error::CorruptSnapshot(why.into());

    // magic + version + last_lsn + body_len + trailing crc.
    const MIN_LEN: usize = 4 + 4 + 8 + 4 + 4;
    if bytes.len() < MIN_LEN {
        return Err(corrupt("truncated"));
    }
    let (head, crc_tail) = bytes.split_at(bytes.len() - 4);
    let stored_crc = u32::from_le_bytes(crc_tail.try_into().map_err(|_| corrupt("truncated"))?);
    if crc32(head) != stored_crc {
        return Err(corrupt("crc mismatch"));
    }

    if &head[0..4] != MAGIC {
        return Err(corrupt("bad magic"));
    }
    let version = u32::from_le_bytes(head[4..8].try_into().map_err(|_| corrupt("truncated"))?);
    if version != VERSION {
        return Err(Error::CorruptSnapshot(format!(
            "unsupported version {version}"
        )));
    }
    let last_lsn = Lsn(u64::from_le_bytes(
        head[8..16].try_into().map_err(|_| corrupt("truncated"))?,
    ));
    let body = body_of(head)?;

    let (schema, slots): (Schema, Vec<Slot>) =
        bincode::deserialize(body).map_err(|e| Error::CorruptSnapshot(format!("body: {e}")))?;

    Ok((
        TupleInner {
            schema,
            slots,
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

    /// A body past 4 GiB, whose stored length has wrapped, is found whole.
    /// The zeroed buffer is never read, so it takes up no real memory.
    #[test]
    #[cfg(all(target_os = "linux", target_pointer_width = "64", not(miri)))]
    fn a_body_over_four_gib_is_found_whole() {
        const BODY: usize = (1 << 32) + 12_345;
        let mut head = vec![0u8; 20 + BODY];
        head[16..20].copy_from_slice(&12_345u32.to_le_bytes());
        assert_eq!(stored_len(BODY), 12_345);
        assert_eq!(body_of(&head).unwrap().len(), BODY);
        assert!(body_of(&head[..head.len() - 1]).is_err(), "a byte short");
        assert!(body_of(&head[..20 + 12_344]).is_err());
        assert!(body_of(&head[..19]).is_err());
    }

    static_assertions::assert_not_impl_any!(Writer: Clone);
    static_assertions::assert_impl_all!(Reader: Clone, Send);

    #[test]
    fn write_get_round_trip_per_type() {
        let dir = tempfile::tempdir().unwrap();
        let (mut w, r) = TupleStore::create(dir.path(), test_schema()).unwrap();
        w.write_row(Ordinal(0), &row(7, 2.5, "hello")).unwrap();

        // Each column individually.
        assert_eq!(
            r.get(Ordinal(0), &[0]).unwrap(),
            RowGet::Live(vec![Value::Int(7)])
        );
        assert_eq!(
            r.get(Ordinal(0), &[1]).unwrap(),
            RowGet::Live(vec![Value::Float(2.5)])
        );
        assert_eq!(
            r.get(Ordinal(0), &[2]).unwrap(),
            RowGet::Live(vec![Value::Text("hello".into())])
        );

        // Reversed request order: values come back in REQUEST order, not
        // schema order.
        assert_eq!(
            r.get(Ordinal(0), &[2, 1, 0]).unwrap(),
            RowGet::Live(vec![
                Value::Text("hello".into()),
                Value::Float(2.5),
                Value::Int(7),
            ])
        );
    }

    #[test]
    fn sparse_ordinals() {
        let dir = tempfile::tempdir().unwrap();
        {
            let (mut w, r) = TupleStore::create(dir.path(), test_schema()).unwrap();
            w.write_row(Ordinal(0), &row(0, 0.0, "zero")).unwrap();
            w.write_row(Ordinal(1000), &row(1000, 1000.0, "k")).unwrap();

            assert!(matches!(r.get(Ordinal(0), &[0]).unwrap(), RowGet::Live(_)));
            assert!(matches!(
                r.get(Ordinal(1000), &[0]).unwrap(),
                RowGet::Live(_)
            ));
            assert_eq!(r.get(Ordinal(500), &[0]).unwrap(), RowGet::Missing);
            assert_eq!(r.get(Ordinal(2000), &[0]).unwrap(), RowGet::Missing);

            w.checkpoint(Lsn(3)).unwrap();
        }
        // Vacant holes survive persistence.
        let (_w, r, lsn) = TupleStore::open(dir.path(), test_schema()).unwrap();
        assert_eq!(lsn, Lsn(3));
        assert!(matches!(
            r.get(Ordinal(1000), &[2]).unwrap(),
            RowGet::Live(_)
        ));
        assert_eq!(r.get(Ordinal(500), &[0]).unwrap(), RowGet::Missing);
        assert_eq!(r.get(Ordinal(2000), &[0]).unwrap(), RowGet::Missing);
    }

    /// Retiring a row does not reach this store at all: the values stay put so
    /// a reader holding an older liveness snapshot can still read the row it
    /// was promised. There is no longer any way to make `get` forget a value —
    /// only compaction reclaims one.
    #[test]
    fn retiring_a_row_does_not_destroy_its_values() {
        let dir = tempfile::tempdir().unwrap();
        let (mut w, r) = TupleStore::create(dir.path(), test_schema()).unwrap();

        w.write_row(Ordinal(5), &row(5, 5.0, "five")).unwrap();
        assert_eq!(
            r.get(Ordinal(5), &[0, 2]).unwrap(),
            RowGet::Live(vec![Value::Int(5), Value::Text("five".into())])
        );

        // A never-written ordinal is still Missing — Vacant and retired are
        // different things, and only one of them is a bug signal.
        assert_eq!(r.get(Ordinal(9), &[0]).unwrap(), RowGet::Missing);
    }

    #[test]
    fn unknown_column_in_get_errs() {
        let dir = tempfile::tempdir().unwrap();
        let (mut w, r) = TupleStore::create(dir.path(), test_schema()).unwrap();
        w.write_row(Ordinal(0), &row(1, 1.0, "x")).unwrap();

        // Live slot.
        assert!(matches!(
            r.get(Ordinal(0), &[99]),
            Err(Error::UnknownColumn { column: 99 })
        ));
        // Vacant slot: still a loud error, not Missing.
        assert!(matches!(
            r.get(Ordinal(50), &[99]),
            Err(Error::UnknownColumn { column: 99 })
        ));
    }

    #[test]
    fn snapshot_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        {
            let (mut w, _r) = TupleStore::create(dir.path(), test_schema()).unwrap();
            w.write_row(Ordinal(0), &row(1, 1.0, "x")).unwrap();
            w.write_row(Ordinal(1), &row(2, 2.0, "y")).unwrap();
            w.write_row(Ordinal(3), &row(4, 4.0, "w")).unwrap(); // 2 stays Vacant
            w.checkpoint(Lsn(9)).unwrap();
        }

        let (_w, r, lsn) = TupleStore::open(dir.path(), test_schema()).unwrap();
        assert_eq!(lsn, Lsn(9));
        assert_eq!(
            r.get(Ordinal(0), &[0, 2]).unwrap(),
            RowGet::Live(vec![Value::Int(1), Value::Text("x".into())])
        );
        assert!(matches!(r.get(Ordinal(1), &[0]).unwrap(), RowGet::Live(_)));
        assert_eq!(r.get(Ordinal(2), &[0]).unwrap(), RowGet::Missing);
        assert!(matches!(r.get(Ordinal(3), &[1]).unwrap(), RowGet::Live(_)));
    }

    #[test]
    fn crc_fallback_to_empty() {
        let dir = tempfile::tempdir().unwrap();
        let snap = dir.path().join(SNAP_FILE);

        let populate = |dir: &Path| {
            let (mut w, _r) = TupleStore::create(dir, test_schema()).unwrap();
            w.write_row(Ordinal(0), &row(1, 1.0, "x")).unwrap();
            w.checkpoint(Lsn(5)).unwrap();
        };
        let assert_empty_fallback = |dir: &Path| {
            let (_w, r, lsn) = TupleStore::open(dir, test_schema()).unwrap();
            assert_eq!(lsn, Lsn(0));
            assert_eq!(r.get(Ordinal(0), &[0]).unwrap(), RowGet::Missing);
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
    fn validation_matches_metadata_index() {
        let dir = tempfile::tempdir().unwrap();
        let (mut w, r) = TupleStore::create(dir.path(), test_schema()).unwrap();
        w.write_row(Ordinal(0), &row(1, 1.0, "x")).unwrap();
        let before = r.get(Ordinal(0), &[0, 1, 2]).unwrap();

        // NaN float.
        assert!(matches!(
            w.write_row(Ordinal(0), &row(2, f64::NAN, "y")),
            Err(Error::NaNRejected { column: 1 })
        ));
        assert_eq!(r.get(Ordinal(0), &[0, 1, 2]).unwrap(), before);

        // Wrong type.
        let bad = vec![
            (0, Value::Text("nope".into())),
            (1, Value::Float(1.0)),
            (2, Value::Text("x".into())),
        ];
        assert!(matches!(
            w.write_row(Ordinal(0), &bad),
            Err(Error::TypeMismatch { column: 0, .. })
        ));
        assert_eq!(r.get(Ordinal(0), &[0, 1, 2]).unwrap(), before);

        // Missing column.
        let short = vec![(0, Value::Int(1))];
        assert!(matches!(
            w.write_row(Ordinal(0), &short),
            Err(Error::IncompleteRow)
        ));
        assert_eq!(r.get(Ordinal(0), &[0, 1, 2]).unwrap(), before);
    }
}
