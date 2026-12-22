//! Mmap-backed flat vector index with a lock-free single-writer / many-reader
//! (SWMR) split.
//!
//! # Handles
//! [`FlatIndex::create`]/[`open`](FlatIndex::open) return a `(Writer, Reader)`
//! pair over a shared [`FlatIndexInner`]:
//!   * [`Writer`] is `!Clone` and uniquely owned (by the WAL apply thread). It
//!     is the *only* thing that mutates the mapping. `&mut self` on its methods
//!     is honest: no aliasing is possible because there is exactly one Writer.
//!   * [`Reader`] is `Clone` and handed to any number of query threads. Reader
//!     methods take `&self` and only ever read.
//!
//! The mutex that used to guard the index is gone. Reads run fully in parallel.
//!
//! # How concurrency is made sound (no lock)
//! Publication is via the `AtomicU32` `count` with Release/Acquire:
//!   * The Writer writes a vector into the slot for an ordinal that is `>=` the
//!     currently published `count`, then `count.fetch_max(ordinal+1, Release)`.
//!   * A Reader does `count.load(Acquire)` and scans only ordinals `< count`.
//!
//! The acquire load pairs with the release store, so a Reader that observes a
//! given count also observes every byte the Writer wrote before publishing it.
//! Readers never look at the slot currently being written, so there is no torn
//! read and no data race on the vector region.
//!
//! Tombstones are the one piece of *in-place* mutation below `count` (a Reader
//! may read a bit the Writer is flipping). That byte is therefore touched
//! exclusively through atomic ops (`AtomicU8`), never as a plain `&mut u8`, so
//! the access stays well-defined. The header region (double-buffered slots) is
//! writer-exclusive and only read at open, so it needs no synchronization.
//!
//! # Why a cached raw pointer, not `UnsafeCell<MmapMut>`
//! We keep the `MmapMut` for ownership but never form a `&`/`&mut` to it after
//! construction. Instead we capture its base pointer once (with write
//! provenance, from `as_mut_ptr` while we still hold `&mut`) and do every access
//! through that pointer. Going through `UnsafeCell<MmapMut>` would force a
//! transient `&mut MmapMut` (to call `as_mut_ptr`) on each write while readers
//! hold `&MmapMut` — itself an aliasing violation. Caching the base sidesteps
//! that entirely; the raw pointer is the explicit interior-mutability handle.
//!
//! # On-disk layout (version 3)
//! ```text
//! page 0:  header slot A   (64 bytes used)
//! page 1:  header slot B   (64 bytes used)
//! page 2:  vectors          (f32 * dim * capacity)
//! ```
//! Version 3 DROPPED the tombstone bitset that versions 1-2 kept on pages 2+.
//! This index no longer decides what is visible — the metadata index's `live`
//! bitmap is the sole authority, and every read filters through a liveness
//! snapshot derived from it. Removing the bitset moves the vector region, so a
//! v2 file is not merely stale but misaligned; `open` refuses it rather than
//! misreading it.
//! Each header slot (little-endian): magic u32, version u32, dim u32, flags u32,
//! count u32, _pad u32, last_lsn u64, capacity u64, seq u64, crc32 u32 (over the
//! first 48 bytes). Two slots on separate pages are alternated each checkpoint
//! (newest valid `seq` wins on open) so a torn header flush can't lose the
//! watermark. See the checkpoint ordering on [`Writer`].

use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;
use std::fs::OpenOptions;
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering as AtomicOrdering};

use memmap2::MmapMut;
use roaring::RoaringBitmap;

use crate::error::{Error, Result};
use crate::simd::dot;

const MAGIC: u32 = u32::from_le_bytes(*b"FLAT");
const VERSION: u32 = 3;
const F32_BYTES: usize = std::mem::size_of::<f32>(); // 4
const PAGE: usize = 4096;

// Header geometry. Two slots, each on its own page; data begins on page 2.
const SLOT_BYTES: usize = 64;
const SLOT_CRC_COVERAGE: usize = 48; // crc covers bytes [0, 48) of a slot
const SLOT0_OFFSET: usize = 0;
const SLOT1_OFFSET: usize = PAGE;
const VECTORS_OFFSET: usize = 2 * PAGE;

// Field offsets within a slot.
const F_MAGIC: usize = 0;
const F_VERSION: usize = 4;
const F_DIM: usize = 8;
const F_FLAGS: usize = 12;
const F_COUNT: usize = 16;
const F_LAST_LSN: usize = 24;
const F_CAPACITY: usize = 32;
const F_SEQ: usize = 40;
const F_CRC: usize = 48;

/// A row's position within its collection, shared by the vector index and both
/// metadata stores. Stable only until the collection is next compacted, which
/// renumbers every row; a row's lasting identity is its primary key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Ordinal(pub u32);

/// One hit of a similarity search.
#[derive(Debug, Clone, Copy)]
pub struct SearchResult {
    /// The matching row.
    pub id: Ordinal,
    /// Its dot product with the query: higher is more similar.
    pub score: f32,
}
impl PartialEq for SearchResult {
    fn eq(&self, other: &Self) -> bool {
        self.score == other.score
    }
}
impl Eq for SearchResult {}
impl PartialOrd for SearchResult {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for SearchResult {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score.total_cmp(&other.score)
    }
}

/// Decoded contents of one header slot.
#[derive(Debug, Clone, Copy)]
struct Slot {
    dim: u32,
    count: u32,
    last_lsn: u64,
    capacity: u64,
    seq: u64,
}

/// Shared state behind both handles. Mutated only by the unique [`Writer`];
/// read by any number of [`Reader`]s, synchronized through `count`.
struct FlatIndexInner {
    /// Owns the mapping. Never referenced after construction — all access goes
    /// through `base` (see module docs). Kept here so the mapping outlives the
    /// handles; dropped (unmapped) when the last `Arc` goes away.
    _mmap: MmapMut,
    /// Base of the mapping, captured from `as_mut_ptr()` at construction so it
    /// carries write provenance over the whole region.
    base: *mut u8,
    /// Mapping length in bytes.
    len: usize,
    dim: NonZeroUsize,
    capacity: usize,
    vectors_offset: usize,
    /// High-water mark: `max(written ordinal) + 1`. THE publication point.
    count: AtomicU32,
}

// SAFETY: `base` is a raw pointer into the shared mapping, which is what makes
// the auto-derived !Send/!Sync. Sharing across threads is sound because:
//   1. There is exactly one writer — `Writer` is `!Clone` and uniquely owned —
//      so writes are never concurrent with each other.
//   2. A slot is referenced by a Reader only ONE ROW AT A TIME (`row`), and
//      only for a row that is fully written before the reference exists: the
//      engine reads a row only once its collection's liveness snapshot admits
//      it, and liveness is published (under the metadata lock) strictly after
//      the vector is written. Slots CAN be written below the published
//      `count` — ordinals are allocated by callers, records apply in log
//      order, so ordinal 5 may be written after 6 has published count = 7 —
//      which is why no reference may ever span rows: an earlier version
//      handed out one slice over `[0, count)`, and that slice covered slots
//      the writer was still filling (found by the unsafe audit).
//   3. The header region is writer-exclusive and only read single-threaded at
//      open.
unsafe impl Send for FlatIndexInner {}
unsafe impl Sync for FlatIndexInner {}

impl FlatIndexInner {
    fn count(&self) -> usize {
        self.count.load(AtomicOrdering::Acquire) as usize
    }

    /// Row `id`'s vector, for `id < count` (the caller's Acquire-loaded
    /// count). ONE row: see the `Send`/`Sync` note for why no slice may span
    /// rows. The caller must only ask for a row that is fully written — one
    /// its liveness snapshot admits, or any row when no writer runs.
    fn row(&self, id: usize, count: usize) -> &[f32] {
        let dim = self.dim.get();
        debug_assert!(id < count && count <= self.capacity, "row {id} outside the published {count}");
        // SAFETY:
        // - `base + vectors_offset` starts the f32 region; `vectors_offset` is
        //   page-aligned (=> 4-aligned), so the pointer is aligned for f32.
        // - `id < count <= capacity`, and the mapping holds `capacity * dim`
        //   floats past `vectors_offset`, so `[id*dim, id*dim + dim)` is in
        //   bounds (the product cannot overflow: the mapping's size didn't).
        // - The row is fully written and not being written: the caller reads
        //   only rows admitted by a liveness snapshot, which happens-after the
        //   row's write (and the writer never rewrites a live row, except WAL
        //   replay, which rewrites identical bytes before any Reader exists).
        //   No `&mut` to this region is ever formed.
        // - The mapping outlives `&self` (held by the Arc); no remap occurs.
        unsafe {
            let p = (self.base.add(self.vectors_offset) as *const f32).add(id * dim);
            std::slice::from_raw_parts(p, dim)
        }
    }
}

/// Geometry helpers (independent of any handle).
fn vectors_offset(_capacity: usize) -> usize {
    VECTORS_OFFSET
}
fn bytes_for(dim: usize, capacity: usize) -> Result<usize> {
    let vec_bytes = dim
        .checked_mul(capacity)
        .and_then(|v| v.checked_mul(F32_BYTES))
        .ok_or(Error::CapacityOverflow { dim, capacity })?;
    vectors_offset(capacity)
        .checked_add(vec_bytes)
        .ok_or(Error::CapacityOverflow { dim, capacity })
}
fn slot_offset(slot: usize) -> usize {
    if slot == 0 {
        SLOT0_OFFSET
    } else {
        SLOT1_OFFSET
    }
}

/// Factory for the `(Writer, Reader)` pair. Holds no state itself.
pub struct FlatIndex;

impl FlatIndex {
    /// Creates a fresh index file pre-mapped for up to `capacity` vectors,
    /// overwriting any existing file. Returns the writer + a reader.
    ///
    /// ATOMIC: the file is built under a temporary name and renamed into
    /// place only once its header is durable, then the directory is synced.
    /// A crash leaves either no index (replay creates it) or a complete one;
    /// never a sized, zero-filled file that `open` must refuse — which made a
    /// CREATE COLLECTION killed at the wrong moment leave a database that
    /// would not open at all.
    pub fn create(path: &Path, dim: NonZeroUsize, capacity: usize) -> Result<(Writer, Reader)> {
        let tmp = path.with_extension("idx.tmp");
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&tmp)?;

        let len = bytes_for(dim.get(), capacity)?;
        file.set_len(len as u64)?; // sparse: only touched pages occupy disk
        fail_point!("index.create.before_header");

        // SAFETY: the file is sized to `len`; the mapping covers exactly it.
        let mut mmap = unsafe { MmapMut::map_mut(&file)? };

        // Both slots written identically at seq 0; slot 0 is active by tie-break.
        let slot = Slot {
            dim: dim.get() as u32,
            count: 0,
            last_lsn: 0,
            capacity: capacity as u64,
            seq: 0,
        };
        write_slot(&mut mmap[SLOT0_OFFSET..SLOT0_OFFSET + SLOT_BYTES], &slot);
        write_slot(&mut mmap[SLOT1_OFFSET..SLOT1_OFFSET + SLOT_BYTES], &slot);
        mmap.flush()?; // make the freshly created file valid on disk
        file.sync_all()?; // ...and its size and metadata
        // The mapping follows the inode, so it stays valid across the rename.
        std::fs::rename(&tmp, path)?;
        if let Some(dir) = path.parent() {
            std::fs::File::open(dir)?.sync_all()?;
        }

        Ok(build(mmap, dim, capacity, 0, 0, 0, 0, 0))
    }

    /// Opens an existing index file, selecting the freshest valid header slot.
    pub fn open(path: &Path) -> Result<(Writer, Reader)> {
        let file = OpenOptions::new().read(true).write(true).open(path)?;

        // SAFETY: file exists; we validate the header before any access and
        // never read past the length the header claims. Single-threaded here.
        let mmap = unsafe { MmapMut::map_mut(&file)? };

        let s0 = read_slot(&mmap, 0);
        let s1 = read_slot(&mmap, 1);
        let (active_slot, slot) = match (s0, s1) {
            (Some(a), Some(b)) => {
                if b.seq > a.seq {
                    (1, b)
                } else {
                    (0, a)
                }
            }
            (Some(a), None) => (0, a),
            (None, Some(b)) => (1, b),
            (None, None) => {
                // Too short to hold even slot 0's magic and version: there is
                // nothing to diagnose, and reading them would run off the end.
                if mmap.len() < SLOT0_OFFSET + F_VERSION + 4 {
                    return Err(Error::CorruptHeader);
                }
                let magic = read_u32(&mmap, SLOT0_OFFSET + F_MAGIC);
                if magic != MAGIC {
                    return Err(Error::BadMagic { got: magic });
                }
                let version = read_u32(&mmap, SLOT0_OFFSET + F_VERSION);
                if version != VERSION {
                    return Err(Error::UnsupportedVersion { got: version });
                }
                return Err(Error::CorruptHeader);
            }
        };

        let dim = NonZeroUsize::new(slot.dim as usize).ok_or(Error::InvalidDimension)?;
        let capacity = slot.capacity as usize;
        if mmap.len() < bytes_for(dim.get(), capacity)? {
            return Err(Error::CorruptHeader);
        }

        Ok(build(
            mmap,
            dim,
            capacity,
            slot.count,
            slot.last_lsn, // resume the live applied-lsn from the durable one
            slot.last_lsn,
            active_slot,
            slot.seq,
        ))
    }
}

/// Wire up a `(Writer, Reader)` over a fresh `Arc<FlatIndexInner>`.
#[allow(clippy::too_many_arguments)]
fn build(
    mut mmap: MmapMut,
    dim: NonZeroUsize,
    capacity: usize,
    count: u32,
    last_applied: u64,
    checkpoint_lsn: u64,
    active_slot: usize,
    seq: u64,
) -> (Writer, Reader) {
    // Capture the write-provenance base BEFORE moving the mmap (and before any
    // sharing). The pointer targets the OS mapping, whose address is stable
    // regardless of where the `MmapMut` struct lives.
    let base = mmap.as_mut_ptr();
    let len = mmap.len();
    let inner = Arc::new(FlatIndexInner {
        _mmap: mmap,
        base,
        len,
        dim,
        capacity,
        vectors_offset: vectors_offset(capacity),
        count: AtomicU32::new(count),
    });
    let writer = Writer {
        inner: Arc::clone(&inner),
        last_applied,
        checkpoint_lsn,
        active_slot,
        seq,
        staged: None,
    };
    let reader = Reader { inner };
    (writer, reader)
}

// ---------------------------------------------------------------------------
// Writer — the unique mutator
// ---------------------------------------------------------------------------

/// The single writer handle. **Not `Clone`** — exactly one exists per index, so
/// `&mut self` truly means exclusive access and no write can race another.
/// Owned by the WAL apply thread.
pub struct Writer {
    inner: Arc<FlatIndexInner>,
    /// Highest LSN applied (in memory). Its value at checkpoint becomes the
    /// durable `last_lsn`. Writer-only, so a plain field.
    last_applied: u64,
    /// Durable checkpoint watermark on disk (active slot's `last_lsn`).
    checkpoint_lsn: u64,
    /// Active header slot (0/1); the next checkpoint writes the other one.
    active_slot: usize,
    seq: u64,
    /// Staged-but-not-active checkpoint: `(slot, seq, count, last_lsn)`.
    staged: Option<(usize, u64, u32, u64)>,
}

impl Writer {
    /// Positional, idempotent write: place `vector` at `ordinal`'s slot.
    ///
    /// The ordinal IS the position — never an append. Re-writing the same
    /// `(ordinal, vector)` is a no-op in effect, which makes WAL replay safe.
    pub fn write_at(&mut self, ordinal: u64, vector: &[f32]) -> Result<()> {
        let dim = self.inner.dim.get();
        if vector.len() != dim {
            return Err(Error::DimensionMismatch {
                expected: dim,
                got: vector.len(),
            });
        }
        if ordinal >= self.inner.capacity as u64 {
            return Err(Error::CapacityExceeded {
                capacity: self.inner.capacity,
            });
        }
        let ordinal = ordinal as usize;
        let offset = self.inner.vectors_offset + ordinal * dim * F32_BYTES;
        let byte_len = dim * F32_BYTES;

        // SAFETY: `[offset, offset+byte_len)` is within the mapping (ordinal <
        // capacity). We are the unique Writer. No Reader references this row
        // while we write it: Readers take one row at a time and only rows a
        // liveness snapshot admits, and this row's liveness is published
        // (metadata lock) only after this write returns. NOTE the published
        // `count` may already exceed `ordinal` — records apply in log order,
        // ordinals are allocated in caller order — so `count` alone does NOT
        // protect this slot; liveness does. We write through `base`
        // (whole-mapping write provenance) with a non-overlapping copy — no
        // `&mut` slice is ever formed. Host is assumed little-endian (the
        // on-disk format is LE); byte-swap here for BE.
        unsafe {
            let dst = self.inner.base.add(offset);
            std::ptr::copy_nonoverlapping(vector.as_ptr() as *const u8, dst, byte_len);
        }
        // Publish. Release pairs with Readers' Acquire load; fetch_max keeps the
        // high-water mark monotonic and makes out-of-order replay a count no-op.
        self.inner
            .count
            .fetch_max(ordinal as u32 + 1, AtomicOrdering::Release);
        Ok(())
    }

    /// Append `vector` at the current high-water mark (convenience for callers
    /// that don't manage ordinals; the WAL apply path uses `write_at`).
    pub fn insert(&mut self, vector: &[f32]) -> Result<Ordinal> {
        let ordinal = self.inner.count() as u64;
        self.write_at(ordinal, vector)?;
        Ok(Ordinal(ordinal as u32))
    }

    /// Record that the engine applied up to `lsn`. Its max becomes the durable
    /// watermark at the next checkpoint.
    pub fn advance_applied_lsn(&mut self, lsn: u64) {
        self.last_applied = self.last_applied.max(lsn);
    }

    /// Durable checkpoint watermark currently on disk. Read at startup to decide
    /// which WAL prefix is already folded in.
    pub fn checkpoint_lsn(&self) -> u64 {
        self.checkpoint_lsn
    }

    /// Current high-water mark.
    pub fn len(&self) -> usize {
        self.inner.count()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    // ---- checkpoint steps (in this order; see crash-safety note) ----

    /// Snapshot `(count, last_lsn)` to checkpoint. Read BEFORE `sync_data` so we
    /// never persist a watermark/count covering bytes the sync didn't flush.
    pub fn begin_checkpoint(&self) -> (u32, u64) {
        (
            self.inner.count.load(AtomicOrdering::Acquire),
            self.last_applied,
        )
    }

    /// Step (a): flush the bitset + vector pages.
    pub fn sync_data(&self) -> Result<()> {
        let len = self.inner.len - VECTORS_OFFSET;
        self.inner._mmap.flush_range(VECTORS_OFFSET, len)?;
        Ok(())
    }

    /// Step (b): write the snapshot into the *spare* slot (not yet active).
    pub fn stage_watermark(&mut self, count: u32, last_lsn: u64) -> Result<()> {
        let target = 1 - self.active_slot;
        let seq = self.seq + 1;
        let slot = Slot {
            dim: self.inner.dim.get() as u32,
            count,
            last_lsn,
            capacity: self.inner.capacity as u64,
            seq,
        };
        // SAFETY: the header region is writer-exclusive — Readers never touch it
        // at runtime — so a `&mut` over this slot's bytes cannot alias anyone.
        unsafe {
            let bytes = std::slice::from_raw_parts_mut(
                self.inner.base.add(slot_offset(target)),
                SLOT_BYTES,
            );
            write_slot(bytes, &slot);
        }
        self.staged = Some((target, seq, count, last_lsn));
        Ok(())
    }

    /// Step (c): flush the staged slot's page, then make it active. Only after
    /// this returns Ok is `last_lsn` durable and the WAL safe to truncate.
    pub fn sync_header(&mut self) -> Result<()> {
        let (slot, seq, _count, last_lsn) = match self.staged.take() {
            Some(s) => s,
            None => return Ok(()),
        };
        self.inner
            ._mmap
            .flush_range(slot_offset(slot), SLOT_BYTES)?;
        self.active_slot = slot;
        self.seq = seq;
        self.checkpoint_lsn = last_lsn;
        Ok(())
    }

    /// Convenience: full checkpoint (a → b → c). Returns the durable watermark.
    pub fn sync(&mut self) -> Result<u64> {
        let (count, last_lsn) = self.begin_checkpoint();
        self.sync_data()?;
        self.stage_watermark(count, last_lsn)?;
        self.sync_header()?;
        Ok(last_lsn)
    }
}

// ---------------------------------------------------------------------------
// Reader — cloneable, read-only
// ---------------------------------------------------------------------------

/// A read handle. `Clone` it freely to query threads; all clones share the same
/// mapping and run fully in parallel (no lock).
#[derive(Clone)]
pub struct Reader {
    inner: Arc<FlatIndexInner>,
}

impl Reader {
    /// Number of committed vectors (high-water mark).
    pub fn len(&self) -> usize {
        self.inner.count()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The vector stored at `ordinal`, or `None` if it is past the published
    /// count.
    ///
    /// This index does NOT decide what is visible — the metadata index's `live`
    /// bitmap does, and callers filter through a liveness snapshot. A vector
    /// whose row has been deleted is still returned here; it simply is not in
    /// anyone's snapshot. Nothing
    /// `search` would hide is reachable here, and nothing `search` can return
    /// is unreachable — `assert_visibility_parity` in the tests mechanizes that
    /// equivalence. In particular a never-written slot BELOW the high-water
    /// mark reads back as zeros rather than `None`, because that is what
    /// `search` sees; hiding it here would make the two disagree (the engine's
    /// defence against those phantom slots is the tombstone, not the reader).
    ///
    /// Borrowed, not owned: the slice points straight into the mapping, which
    /// the `Arc` inside this `Reader` keeps alive, so a caller that only reads
    /// (a dot product, a comparison) copies nothing. A caller that needs to own
    /// it — a VM register, a result row — calls `.to_vec()` itself, which is
    /// the copy it was always going to make.
    pub fn vector_at(&self, ordinal: Ordinal) -> Option<&[f32]> {
        let id = ordinal.0 as usize;
        // ONE Acquire load: the bound cannot shift between the check and the
        // read. Like every Reader access, this must name a row that is fully
        // written — a live one while a writer runs (see `row`).
        let count = self.inner.count();
        if id >= count {
            return None;
        }
        Some(self.inner.row(id, count))
    }

    /// Brute-force top-`k` search over EVERY committed vector, minus this
    /// index's own tombstones. Results are most-similar first.
    ///
    /// This form consults no liveness snapshot, so it can rank a row that the
    /// rest of the engine does not consider live yet. Callers that answer user
    /// queries want [`search_filtered`](Self::search_filtered) with the
    /// collection's snapshot; this stays for tests and for index-level work
    /// that has no snapshot to speak of — and it reads EVERY row below the
    /// count, so it must not run while a writer is filling slots (a row below
    /// the count may still be mid-write; see `row`).
    pub fn search(&self, query: &[f32], k: usize) -> Result<Vec<SearchResult>> {
        self.search_filtered(query, k, None, None)
    }

    /// Brute-force top-`k` search restricted to `allowed`.
    ///
    /// `allowed` is a PREFILTER, not a post-filter: an ordinal outside it never
    /// enters the heap, so `k` counts rows that satisfy the predicate. Ranking
    /// first and filtering after would return fewer than `k` rows whenever the
    /// nearest neighbours happen not to match — and would look entirely
    /// plausible while doing it.
    ///
    /// `live` is the collection's liveness snapshot as a flat bitset (LSB-first
    /// within each word, indexed by ordinal). It is a SECOND prefilter and the
    /// authoritative one: an ordinal past the end of the slice, or with its bit
    /// clear, is not live. Passing a raw slice rather than the snapshot type
    /// keeps this module free of any dependency on the metadata layer, and
    /// keeps the inner test to one shift and one AND.
    ///
    /// Both filters `None` means "no restriction" and is exactly
    /// [`Reader::search`].
    ///
    /// Still a full pass over the vectors. A very selective filter would be
    /// better served by iterating the bitmap and fetching those rows directly,
    /// but that inverts the loop and loses the sequential scan the SIMD kernel
    /// wants — worth measuring before assuming, and deliberately not done here.
    pub fn search_filtered(
        &self,
        query: &[f32],
        k: usize,
        live: Option<&[u64]>,
        allowed: Option<&RoaringBitmap>,
    ) -> Result<Vec<SearchResult>> {
        let dim = self.inner.dim.get();
        if query.len() != dim {
            return Err(Error::DimensionMismatch {
                expected: dim,
                got: query.len(),
            });
        }
        if k == 0 {
            return Err(Error::InvalidTopK { k });
        }

        // Reserve for the SMALLER of `k` and the rows that exist. `k` is a user
        // operand (`SEARCH TOP k`) that the binder only floors at 1, so it can
        // be `i64::MAX` — and `with_capacity` on that aborts the process with a
        // capacity overflow. The heap never grows past the number of committed
        // vectors anyway (the push below is guarded by `heap.len() < k`), so
        // clamping costs nothing and removes the panic.
        let committed = self.inner.count();
        let mut heap = BinaryHeap::with_capacity(k.min(committed));

        for id in 0..committed {
            // A long scan can be stopped — `Db::interrupt` or a statement
            // timeout — between blocks of rows, including before the first.
            if id % crate::cancel::KERNEL_CHECK_EVERY == 0 {
                crate::cancel::check()?;
            }
            // The liveness snapshot, and the ONLY liveness test: one shift and
            // one AND, in front of the dot product. A row the snapshot does not
            // admit is not this query's to return, however close it happens to
            // be. With `live` as None this index has no opinion at all and
            // returns every committed vector.
            if let Some(live) = live
                && live.get(id / 64).is_none_or(|w| w >> (id % 64) & 1 == 0)
            {
                continue;
            }
            // The prefilter, applied BEFORE the distance is even computed —
            // excluded rows cost one bitmap probe instead of a dot product.
            if let Some(allowed) = allowed
                && !allowed.contains(id as u32)
            {
                continue;
            }
            // Only now, for a row the filters admit, is its memory touched.
            let v = self.inner.row(id, committed);
            let hit = SearchResult {
                id: Ordinal(id as u32),
                score: dot(query, v),
            };
            if heap.len() < k {
                heap.push(Reverse(hit));
            } else if let Some(Reverse(worst)) = heap.peek()
                && hit.score > worst.score
            {
                heap.pop();
                heap.push(Reverse(hit));
            }
        }

        let mut out: Vec<SearchResult> = heap.into_iter().map(|Reverse(h)| h).collect();
        out.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
        Ok(out)
    }
}

// ---- slot read/write helpers ----

/// Write a slot into its 64-byte region (`bytes` is exactly one slot).
fn write_slot(bytes: &mut [u8], s: &Slot) {
    write_u32(bytes, F_MAGIC, MAGIC);
    write_u32(bytes, F_VERSION, VERSION);
    write_u32(bytes, F_DIM, s.dim);
    write_u32(bytes, F_FLAGS, 0);
    write_u32(bytes, F_COUNT, s.count);
    write_u32(bytes, 20, 0); // pad
    write_u64(bytes, F_LAST_LSN, s.last_lsn);
    write_u64(bytes, F_CAPACITY, s.capacity);
    write_u64(bytes, F_SEQ, s.seq);
    let crc = crc32(&bytes[..SLOT_CRC_COVERAGE]);
    write_u32(bytes, F_CRC, crc);
}

/// Read and validate one slot from the whole mapping. None if out of range,
/// wrong magic/version, or CRC mismatch (torn or never-written slot).
fn read_slot(mmap: &[u8], slot: usize) -> Option<Slot> {
    let base = slot_offset(slot);
    if base + SLOT_BYTES > mmap.len() {
        return None;
    }
    if read_u32(mmap, base + F_MAGIC) != MAGIC {
        return None;
    }
    if read_u32(mmap, base + F_VERSION) != VERSION {
        return None;
    }
    let stored_crc = read_u32(mmap, base + F_CRC);
    if crc32(&mmap[base..base + SLOT_CRC_COVERAGE]) != stored_crc {
        return None;
    }
    Some(Slot {
        dim: read_u32(mmap, base + F_DIM),
        count: read_u32(mmap, base + F_COUNT),
        last_lsn: read_u64(mmap, base + F_LAST_LSN),
        capacity: read_u64(mmap, base + F_CAPACITY),
        seq: read_u64(mmap, base + F_SEQ),
    })
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut h = crc32fast::Hasher::new();
    h.update(bytes);
    h.finalize()
}

// ---- little-endian primitives ----

fn read_u32(buf: &[u8], offset: usize) -> u32 {
    let mut b = [0u8; 4];
    b.copy_from_slice(&buf[offset..offset + 4]);
    u32::from_le_bytes(b)
}
fn write_u32(buf: &mut [u8], offset: usize, value: u32) {
    buf[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}
fn read_u64(buf: &[u8], offset: usize) -> u64 {
    let mut b = [0u8; 8];
    b.copy_from_slice(&buf[offset..offset + 8]);
    u64::from_le_bytes(b)
}
fn write_u64(buf: &mut [u8], offset: usize, value: u64) {
    buf[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn dim(n: usize) -> NonZeroUsize {
        NonZeroUsize::new(n).expect("non-zero")
    }
    fn temp_path(dir: &TempDir, name: &str) -> std::path::PathBuf {
        dir.path().join(name)
    }

    #[test]
    fn create_insert_search_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let path = temp_path(&dir, "roundtrip.bin");
        let (mut w, r) = FlatIndex::create(&path, dim(2), 16).unwrap();

        w.insert(&[1.0, 0.0]).unwrap();
        w.insert(&[2.0, 0.0]).unwrap();
        w.insert(&[0.0, 1.0]).unwrap();

        let results = r.search(&[1.0, 0.0], 2).unwrap();
        assert_eq!(results[0].id, Ordinal(1));
        assert_eq!(results[1].id, Ordinal(0));
    }

    #[test]
    fn reopen_sees_synced_data() {
        let dir = tempfile::tempdir().unwrap();
        let path = temp_path(&dir, "reopen.bin");
        {
            let (mut w, _r) = FlatIndex::create(&path, dim(3), 8).unwrap();
            w.insert(&[1.0, 2.0, 3.0]).unwrap();
            w.insert(&[4.0, 5.0, 6.0]).unwrap();
            w.sync().unwrap();
        }
        let (_w, r) = FlatIndex::open(&path).unwrap();
        assert_eq!(r.len(), 2);
        let results = r.search(&[1.0, 0.0, 0.0], 1).unwrap();
        assert_eq!(results[0].id, Ordinal(1));
    }

    #[test]
    fn write_at_is_positional_and_idempotent() {
        let dir = tempfile::tempdir().unwrap();
        let path = temp_path(&dir, "posn.bin");
        let (mut w, r) = FlatIndex::create(&path, dim(2), 16).unwrap();

        w.write_at(5, &[1.0, 1.0]).unwrap();
        assert_eq!(r.len(), 6); // sparse high-water

        w.write_at(5, &[1.0, 1.0]).unwrap(); // idempotent
        assert_eq!(r.len(), 6);

        let results = r.search(&[1.0, 1.0], 1).unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].id, Ordinal(5));
        assert_eq!(results[0].score, 2.0);
    }

    /// A v2 file is REFUSED, not misread and not silently re-created.
    ///
    /// v2 kept a tombstone bitset on pages 2+, so its vector region starts
    /// somewhere else entirely: opening one as v3 would read vectors out of the
    /// old bitset. And silently treating it as a fresh empty index — the way
    /// the metadata stores treat a corrupt snapshot, because the WAL can heal
    /// those — would be DATA LOSS here, since the vectors are the only copy.
    #[test]
    fn open_refuses_an_old_format_index() {
        let dir = tempfile::tempdir().unwrap();
        let path = temp_path(&dir, "v2.idx");
        {
            let (mut w, _r) = FlatIndex::create(&path, dim(2), 8).unwrap();
            w.write_at(0, &[1.0, 0.0]).unwrap();
            w.sync().unwrap();
        }

        // Rewrite both header slots' version field as 2 and fix their crcs, so
        // the ONLY thing wrong with this file is that it is the old format.
        let mut bytes = std::fs::read(&path).unwrap();
        for slot in 0..2 {
            let base = slot_offset(slot);
            bytes[base + F_VERSION..base + F_VERSION + 4].copy_from_slice(&2u32.to_le_bytes());
            let crc = crc32(&bytes[base..base + SLOT_CRC_COVERAGE]);
            bytes[base + F_CRC..base + F_CRC + 4].copy_from_slice(&crc.to_le_bytes());
        }
        std::fs::write(&path, &bytes).unwrap();

        match FlatIndex::open(&path) {
            Err(Error::UnsupportedVersion { got: 2 }) => {}
            Err(e) => panic!("wrong error for an old-format file: {e:?}"),
            Ok(_) => panic!("a v2 index must be refused, not opened"),
        }

        // Refusal must not have touched the file — a failed open that resets
        // the index would destroy the only copy of the vectors.
        assert_eq!(
            std::fs::read(&path).unwrap(),
            bytes,
            "open mutated the file"
        );
    }

    /// A retired row is still HERE — this index keeps the vector and has no
    /// opinion about visibility. Only the snapshot hides it.
    #[test]
    fn a_retired_row_stays_in_the_index() {
        let dir = tempfile::tempdir().unwrap();
        let path = temp_path(&dir, "del.bin");
        let (mut w, r) = FlatIndex::create(&path, dim(2), 8).unwrap();
        w.write_at(0, &[1.0, 0.0]).unwrap();
        w.write_at(1, &[2.0, 0.0]).unwrap();

        // Unfiltered: both, because this index does not know about deletes.
        assert_eq!(r.search(&[1.0, 0.0], 8).unwrap().len(), 2);
        assert_eq!(r.vector_at(Ordinal(1)), Some([2.0, 0.0].as_slice()));

        // Retire ordinal 1 the only way it can now be retired — by leaving it
        // out of the snapshot.
        let live = bits(&[0]);
        let hits = r
            .search_filtered(&[1.0, 0.0], 8, Some(&live), None)
            .unwrap();
        assert_eq!(ids(&hits), vec![0]);

        // ...and its vector is still readable, which is what lets a reader on an
        // older snapshot still see the row it was promised.
        assert_eq!(r.vector_at(Ordinal(1)), Some([2.0, 0.0].as_slice()));
    }

    #[test]
    fn checkpoint_persists_watermark_across_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let path = temp_path(&dir, "wm.bin");
        {
            let (mut w, _r) = FlatIndex::create(&path, dim(2), 8).unwrap();
            w.write_at(0, &[1.0, 0.0]).unwrap();
            w.advance_applied_lsn(42);
            assert_eq!(w.sync().unwrap(), 42);
        }
        let (w, r) = FlatIndex::open(&path).unwrap();
        assert_eq!(w.checkpoint_lsn(), 42);
        assert_eq!(r.len(), 1);
    }

    #[test]
    fn double_buffer_survives_one_corrupt_slot() {
        let dir = tempfile::tempdir().unwrap();
        let path = temp_path(&dir, "dbuf.bin");
        {
            let (mut w, _r) = FlatIndex::create(&path, dim(2), 8).unwrap();
            w.write_at(0, &[9.0, 9.0]).unwrap();
            w.advance_applied_lsn(7);
            w.sync().unwrap(); // writes slot 1, seq 1 -> active
        }
        // Corrupt the active slot (slot 1, page 1). Open must fall back to slot 0.
        {
            use std::io::{Seek, SeekFrom, Write};
            let mut f = OpenOptions::new().write(true).open(&path).unwrap();
            f.seek(SeekFrom::Start(SLOT1_OFFSET as u64)).unwrap();
            f.write_all(&[0xAA; 16]).unwrap();
            f.sync_all().unwrap();
        }
        let (w, _r) = FlatIndex::open(&path).unwrap();
        assert_eq!(w.checkpoint_lsn(), 0); // fell back to the create-time slot
    }

    #[test]
    fn insert_rejects_wrong_dim() {
        let dir = tempfile::tempdir().unwrap();
        let path = temp_path(&dir, "wrongdim.bin");
        let (mut w, _r) = FlatIndex::create(&path, dim(3), 4).unwrap();
        assert!(matches!(
            w.write_at(0, &[1.0, 2.0]),
            Err(Error::DimensionMismatch { .. })
        ));
    }

    #[test]
    fn capacity_exceeded() {
        let dir = tempfile::tempdir().unwrap();
        let path = temp_path(&dir, "cap.bin");
        let (mut w, _r) = FlatIndex::create(&path, dim(1), 2).unwrap();
        w.write_at(0, &[1.0]).unwrap();
        w.write_at(1, &[2.0]).unwrap();
        assert!(matches!(
            w.write_at(2, &[3.0]),
            Err(Error::CapacityExceeded { .. })
        ));
    }

    #[test]
    fn open_rejects_bad_magic() {
        let dir = tempfile::tempdir().unwrap();
        let path = temp_path(&dir, "badmagic.bin");
        std::fs::write(&path, vec![0u8; 64]).unwrap();
        assert!(matches!(
            FlatIndex::open(&path),
            Err(Error::BadMagic { .. })
        ));
    }

    /// A file truncated below one header's magic and version is refused,
    /// not read past its end (nightly fuzz, seed 5018113: a 1-byte file).
    #[test]
    fn open_rejects_a_file_too_short_for_a_header() {
        let dir = tempfile::tempdir().unwrap();
        let path = temp_path(&dir, "short.bin");
        for len in [0, 1, 4, 7] {
            std::fs::write(&path, vec![0u8; len]).unwrap();
            let got = FlatIndex::open(&path);
            assert!(
                matches!(got, Err(Error::CorruptHeader) | Err(Error::Io(_))),
                "{len}-byte file: {:?}",
                got.err()
            );
        }
    }

    // ---- vector_at --------------------------------------------------------
    //
    // The governing rule is PARITY: `vector_at` must expose exactly what
    // `search` can return — no more (nothing search hides is reachable) and no
    // less (nothing search returns is unreachable). Each test below asserts its
    // specific case AND that parity, via the helper.

    /// The done-criterion, mechanized: the ordinals `search` can return and the
    /// ordinals `vector_at` resolves must be the SAME set.
    fn assert_visibility_parity(r: &Reader, d: usize) {
        use std::collections::BTreeSet;
        let query = vec![1.0f32; d];
        // k = len means "everything not tombstoned", since search skips
        // tombstones and keeps at most k hits.
        let searchable: BTreeSet<u32> = if r.is_empty() {
            BTreeSet::new()
        } else {
            r.search(&query, r.len())
                .expect("search")
                .iter()
                .map(|h| h.id.0)
                .collect()
        };
        let reachable: BTreeSet<u32> = (0..r.len() as u32)
            .filter(|&o| r.vector_at(Ordinal(o)).is_some())
            .collect();
        assert_eq!(
            searchable, reachable,
            "vector_at and search disagree about which ordinals are visible"
        );
    }

    #[test]
    fn vector_at_returns_inserted() {
        let dir = tempfile::tempdir().unwrap();
        let path = temp_path(&dir, "vecat.bin");
        let (mut w, r) = FlatIndex::create(&path, dim(3), 8).unwrap();

        let vectors = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [-1.0, 0.5, 0.25]];
        for v in &vectors {
            w.insert(v).unwrap();
        }

        // Each ordinal returns its OWN vector — an off-by-one in the offset
        // arithmetic would still return plausible-looking data, so every slot
        // is checked, not just one.
        for (k, want) in vectors.iter().enumerate() {
            assert_eq!(
                r.vector_at(Ordinal(k as u32)),
                Some(want.as_slice()),
                "ordinal {k}"
            );
        }
        assert_visibility_parity(&r, 3);
    }

    #[test]
    fn vector_at_respects_published_count() {
        let dir = tempfile::tempdir().unwrap();
        let path = temp_path(&dir, "vecpub.bin");
        let (mut w, r) = FlatIndex::create(&path, dim(2), 64).unwrap();

        // A sparse write publishes the high-water mark, so slots BELOW it that
        // were never written are visible as zeros — to search, and therefore to
        // vector_at as well. Pinning this is the point: vector_at must not
        // invent extra hiding that search does not do (the engine's defence
        // against these phantom zero-slots is the tombstone, not the reader).
        w.write_at(3, &[1.0, 1.0]).unwrap();
        assert_eq!(r.len(), 4);
        assert_eq!(r.vector_at(Ordinal(3)), Some([1.0, 1.0].as_slice()));
        assert_eq!(
            r.vector_at(Ordinal(0)),
            Some([0.0, 0.0].as_slice()),
            "a never-written slot below the published count reads as zeros, as search sees it"
        );

        // Above the high-water mark the slot is mapped and zero-filled, but
        // UNPUBLISHED — invisible to search, so invisible here.
        assert_eq!(
            r.vector_at(Ordinal(4)),
            None,
            "ordinal at the published count"
        );
        assert_eq!(
            r.vector_at(Ordinal(40)),
            None,
            "well past the count, still in capacity"
        );

        assert_visibility_parity(&r, 2);
    }

    /// Bare search must obey the liveness snapshot, not just its own
    /// tombstones. The flat index still HOLDS every one of these vectors and
    /// has tombstoned none of them; the snapshot alone decides.
    ///
    /// This is the split-authority fix in its smallest form. Before it,
    /// `search` had no snapshot to consult and would happily rank a row the
    /// rest of the engine did not consider live — a vector is searchable the
    /// instant `write_at` lands, which is strictly before the metadata index
    /// hears about it.
    #[test]
    fn search_obeys_the_liveness_snapshot() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("v.idx");
        let (mut w, r) = FlatIndex::create(&path, NonZeroUsize::new(2).unwrap(), 8).unwrap();
        for (o, v) in [[1.0, 0.0], [0.9, 0.1], [0.8, 0.2], [0.7, 0.3]]
            .into_iter()
            .enumerate()
        {
            w.write_at(o as u64, &v).unwrap();
        }

        // No snapshot: every vector is fair game.
        let all = r.search(&[1.0, 0.0], 4).unwrap();
        assert_eq!(ids(&all), vec![0, 1, 2, 3]);

        // A snapshot that omits the two best matches. They are NOT tombstoned —
        // `search` must exclude them purely on the snapshot's say-so.
        let live = bits(&[2, 3]);
        let filtered = r
            .search_filtered(&[1.0, 0.0], 4, Some(&live), None)
            .unwrap();
        assert_eq!(ids(&filtered), vec![2, 3]);
        assert!(
            r.vector_at(Ordinal(0)).is_some(),
            "ordinal 0 is still in the index and untombstoned — only the \
             snapshot excluded it"
        );

        // An empty snapshot admits nothing, however close the vectors are.
        let none: [u64; 0] = [];
        assert!(
            r.search_filtered(&[1.0, 0.0], 4, Some(&none), None)
                .unwrap()
                .is_empty()
        );
    }

    /// The two prefilters compose: `k` counts rows that pass BOTH, and neither
    /// can smuggle a row past the other.
    #[test]
    fn snapshot_and_predicate_prefilters_compose() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("v.idx");
        let (mut w, r) = FlatIndex::create(&path, NonZeroUsize::new(2).unwrap(), 8).unwrap();
        for (o, v) in [[1.0, 0.0], [0.9, 0.1], [0.8, 0.2], [0.7, 0.3]]
            .into_iter()
            .enumerate()
        {
            w.write_at(o as u64, &v).unwrap();
        }

        let live = bits(&[0, 1, 2]);
        let allowed: RoaringBitmap = [1u32, 2, 3].into_iter().collect();

        // Intersection is {1, 2}: 0 fails the predicate, 3 fails liveness.
        let hits = r
            .search_filtered(&[1.0, 0.0], 4, Some(&live), Some(&allowed))
            .unwrap();
        assert_eq!(ids(&hits), vec![1, 2]);

        // With a snapshot covering everything, only the predicate bites — and
        // the result matches the predicate-only search exactly.
        let all_live = bits(&[0, 1, 2, 3]);
        let a = r
            .search_filtered(&[1.0, 0.0], 4, Some(&all_live), Some(&allowed))
            .unwrap();
        let b = r
            .search_filtered(&[1.0, 0.0], 4, None, Some(&allowed))
            .unwrap();
        assert_eq!(ids(&a), ids(&b));
        assert_eq!(ids(&a), vec![1, 2, 3]);
    }

    /// Ordinal-indexed, LSB-first within each word — the layout
    /// `search_filtered` decodes. A mismatch here silently filters the wrong
    /// rows, so it is pinned rather than assumed.
    #[test]
    fn live_bits_layout_is_ordinal_indexed_lsb_first() {
        assert_eq!(bits(&[0]), vec![1u64]);
        assert_eq!(bits(&[1]), vec![2u64]);
        assert_eq!(bits(&[63]), vec![1u64 << 63]);
        assert_eq!(bits(&[64]), vec![0u64, 1]);
        assert_eq!(bits(&[0, 64, 65]), vec![1u64, 0b11]);
    }

    /// Build a liveness bitset the way `LiveSet` does.
    fn bits(ordinals: &[u32]) -> Vec<u64> {
        let words = ordinals.iter().max().map_or(0, |m| *m as usize / 64 + 1);
        let mut out = vec![0u64; words];
        for o in ordinals {
            out[*o as usize / 64] |= 1 << (o % 64);
        }
        out
    }

    fn ids(hits: &[SearchResult]) -> Vec<u32> {
        let mut v: Vec<u32> = hits.iter().map(|h| h.id.0).collect();
        v.sort_unstable();
        v
    }

    /// `vector_at` resolves everything below the published count — including a
    /// slot no live row points at. Hiding is the snapshot's job, and
    /// `assert_visibility_parity` pins that unfiltered `search` agrees.
    #[test]
    fn vector_at_resolves_everything_below_the_count() {
        let dir = tempfile::tempdir().unwrap();
        let path = temp_path(&dir, "vectomb.bin");
        let (mut w, r) = FlatIndex::create(&path, dim(2), 8).unwrap();
        w.write_at(0, &[1.0, 0.0]).unwrap();
        w.write_at(1, &[2.0, 0.0]).unwrap();
        w.write_at(2, &[3.0, 0.0]).unwrap();

        assert_eq!(r.vector_at(Ordinal(0)), Some([1.0, 0.0].as_slice()));
        assert_eq!(r.vector_at(Ordinal(1)), Some([2.0, 0.0].as_slice()));
        assert_eq!(r.vector_at(Ordinal(2)), Some([3.0, 0.0].as_slice()));
        assert_visibility_parity(&r, 2);
    }

    #[test]
    fn vector_at_out_of_bounds() {
        let dir = tempfile::tempdir().unwrap();
        let path = temp_path(&dir, "vecoob.bin");
        let (mut w, r) = FlatIndex::create(&path, dim(2), 4).unwrap();
        w.insert(&[1.0, 1.0]).unwrap();
        assert_eq!(r.len(), 1);

        // At the count, past the count, past CAPACITY, and the extreme value —
        // all None, none of them a panic or an out-of-mapping read.
        assert_eq!(r.vector_at(Ordinal(1)), None);
        assert_eq!(r.vector_at(Ordinal(4)), None, "at capacity");
        assert_eq!(r.vector_at(Ordinal(9_999)), None, "far past capacity");
        assert_eq!(
            r.vector_at(Ordinal(u32::MAX)),
            None,
            "no overflow in the offset math"
        );
    }

    #[test]
    fn vector_at_on_empty_index_is_none() {
        let dir = tempfile::tempdir().unwrap();
        let path = temp_path(&dir, "vecempty.bin");
        let (_w, r) = FlatIndex::create(&path, dim(2), 4).unwrap();
        assert_eq!(r.vector_at(Ordinal(0)), None);
        assert_visibility_parity(&r, 2);
    }
}
