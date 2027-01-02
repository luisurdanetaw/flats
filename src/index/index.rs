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
//! # On-disk layout (version 5)
//! ```text
//! page 0:  header slot A   (64 bytes used)
//! page 1:  header slot B   (64 bytes used)
//! page 2:  vectors          (f32 * dim * capacity)
//! next page boundary:
//!          codes            (code_bytes(dim) * capacity: 4-bit, see `quant`)
//! next page boundary:
//!          row parameters   (16 bytes * capacity: scale, residual, norm, flags)
//! next page boundary:
//!          refinement codes (code_bytes(dim) * capacity: 4-bit codes of the
//!                            first tier's residual)
//! next page boundary:
//!          refinement parameters (16 bytes * capacity: scale, residual, norm)
//! next page boundary:
//!          centers          (6 slots of f32 * dim, then crc32 u32)
//! ```
//! Version 5 ADDED the centers: averages of the rows, which codes may be
//! relative to (`index::quant`, "Centers"). The slots are filled as the index
//! grows past [`CENTER_AT`] rows and never rewritten once a checkpoint covers
//! them; the header says up to which slot, and each slot carries its own CRC.
//! A slot that does not check out costs speed, never an answer: rows coded
//! against it are re-scored exactly.
//!
//! Version 4 ADDED the codes and the row parameters — a 4-bit copy of every
//! vector with the per-row error terms that make a search over it exact —
//! and a second 4-bit tier that refines the first
//! (`index::quant`, `index::search`). They are derived data — written by the
//! same `write_at` that writes the vector, so WAL replay and compaction
//! rebuild them like everything else — and they move nothing in the vector
//! region, so `open` upgrades a v3 or v4 file in place (see [`upgrade`]).
//!
//! Version 3 DROPPED the tombstone bitset that versions 1-2 kept on pages 2+.
//! This index no longer decides what is visible — the metadata index's `live`
//! bitmap is the sole authority, and every read filters through a liveness
//! snapshot derived from it. Removing the bitset moves the vector region, so a
//! v2 file is not merely stale but misaligned; `open` refuses it rather than
//! misreading it.
//! Each header slot (little-endian): magic u32, version u32, dim u32, flags u32,
//! count u32, centers u32, last_lsn u64, capacity u64, seq u64, crc32 u32 (over the
//! first 48 bytes). Two slots on separate pages are alternated each checkpoint
//! (newest valid `seq` wins on open) so a torn header flush can't lose the
//! watermark. See the checkpoint ordering on [`Writer`].

use std::cmp::Ordering;
use std::fs::OpenOptions;
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{Arc, OnceLock};

use memmap2::MmapMut;
use roaring::RoaringBitmap;

use super::one_bit;
use super::quant::{self, Center, MAX_CENTERS, PARAM_BYTES, REFINE_BYTES, RefineParams, RowParams};
use super::search::{self, Filter, SearchOptions, SearchStats};
use super::sketch::CHUNK_ROWS;
use crate::error::{Error, Result};
use crate::osfs::MapSync;

const MAGIC: u32 = u32::from_le_bytes(*b"FLAT");
const VERSION: u32 = 5;
/// The format before centers.
const V4: u32 = 4;
/// The oldest format `open` reads: vectors only. It and v4 are upgraded in
/// place (see [`upgrade`]).
const OLDEST_VERSION: u32 = 3;
/// Row counts at which the index picks a center for the rows that follow: one
/// per center slot. Early, because rows written before the first are coded
/// without one; and again each time the index grows 16-fold, in case the data
/// has moved since.
const CENTER_AT: [usize; MAX_CENTERS] = [1 << 8, 1 << 12, 1 << 16, 1 << 20, 1 << 24, 1 << 28];
/// Rows averaged for a center, spread over the index.
const CENTER_SAMPLE: usize = 1024;
/// Rows `upgrade` reads and quantizes at a time.
const UPGRADE_CHUNK: usize = 4096;
/// Rows below which `write_many` quantizes on one thread.
const QUANTIZE_PER_THREAD: usize = 512;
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
const F_CENTERS: usize = 20; // 0 before version 5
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
    /// [`VERSION`], or an older one in a file not yet upgraded.
    version: u32,
    dim: u32,
    count: u32,
    /// Center slots in use, `0..=MAX_CENTERS`. Slots at or past it hold
    /// nothing a checkpointed row refers to.
    centers: u32,
    last_lsn: u64,
    capacity: u64,
    seq: u64,
}

/// Shared state behind both handles. Mutated only by the unique [`Writer`];
/// read by any number of [`Reader`]s, synchronized through `count`.
pub(super) struct FlatIndexInner {
    /// Owns the mapping. Never referenced after construction — all access goes
    /// through `base` (see module docs). Kept here so the mapping outlives the
    /// handles; dropped (unmapped) when the last `Arc` goes away.
    _mmap: MmapMut,
    /// Finishes what flushing the mapping starts, where that isn't enough.
    map_sync: MapSync,
    /// Base of the mapping, captured from `as_mut_ptr()` at construction so it
    /// carries write provenance over the whole region.
    base: *mut u8,
    /// Mapping length in bytes.
    len: usize,
    dim: NonZeroUsize,
    capacity: usize,
    vectors_offset: usize,
    /// Start of the 4-bit codes, `code_stride` bytes per row.
    codes_offset: usize,
    code_stride: usize,
    /// Start of the row parameters, [`PARAM_BYTES`] per row.
    params_offset: usize,
    /// Start of the refinement codes, `code_stride` bytes per row.
    refine_offset: usize,
    /// Start of the refinement parameters, [`REFINE_BYTES`] per row.
    refine_params_offset: usize,
    /// Start of the center slots, [`center_stride`] bytes each.
    centers_offset: usize,
    /// The centers in use, copied out of the mapping. Each is set once, by the
    /// Writer, before any row coded against it is written. An unset slot is
    /// unused, or was damaged on disk.
    centers: [OnceLock<Center>; MAX_CENTERS],
    /// 1-bit codes, in memory only; see `index::one_bit`.
    sketch: one_bit::Slot,
    /// Where searches that use them meet to share a scan.
    desk: one_bit::ScanDesk,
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
    pub(super) fn count(&self) -> usize {
        self.count.load(AtomicOrdering::Acquire) as usize
    }

    pub(super) fn dim(&self) -> usize {
        self.dim.get()
    }

    pub(super) fn sketch(&self) -> &one_bit::Slot {
        &self.sketch
    }

    pub(super) fn desk(&self) -> &one_bit::ScanDesk {
        &self.desk
    }

    /// The center slots, in order.
    pub(super) fn centers(&self) -> impl Iterator<Item = Option<&Center>> {
        self.centers.iter().map(OnceLock::get)
    }

    /// Row `id`'s vector, for `id < count` (the caller's Acquire-loaded
    /// count). ONE row: see the `Send`/`Sync` note for why no slice may span
    /// rows. The caller must only ask for a row that is fully written — one
    /// its liveness snapshot admits, or any row when no writer runs.
    pub(super) fn row(&self, id: usize, count: usize) -> &[f32] {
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

    /// Row `id`'s 4-bit codes. Same contract as [`row`](Self::row): one row,
    /// `id < count`, and only a row that is fully written.
    pub(super) fn codes(&self, id: usize, count: usize) -> &[u8] {
        debug_assert!(id < count && count <= self.capacity, "codes {id} outside the published {count}");
        // SAFETY: the codes region holds `capacity * code_stride` bytes from
        // `codes_offset` (sized by `layout`, checked against the mapping at
        // open), and `id < count <= capacity`, so the row's bytes are in
        // bounds. `u8` needs no alignment. The codes are written by the same
        // `write_at` as the vector and before the row is published, so the
        // reasoning in `row` about fully-written rows applies unchanged.
        unsafe {
            let p = self.base.add(self.codes_offset + id * self.code_stride);
            std::slice::from_raw_parts(p, self.code_stride)
        }
    }

    /// Row `id`'s quantization parameters. Same contract as [`row`](Self::row).
    pub(super) fn params(&self, id: usize, count: usize) -> RowParams {
        debug_assert!(id < count && count <= self.capacity, "params {id} outside the published {count}");
        let mut b = [0u8; PARAM_BYTES];
        // SAFETY: the parameter region holds `capacity * PARAM_BYTES` bytes
        // from `params_offset` and `id < capacity`, so the read is in bounds;
        // it copies into a local array (no reference into the mapping is
        // kept). Written by `write_at` before the row is published, as in `row`.
        unsafe {
            let p = self.base.add(self.params_offset + id * PARAM_BYTES);
            std::ptr::copy_nonoverlapping(p, b.as_mut_ptr(), PARAM_BYTES);
        }
        RowParams::from_le_bytes(b)
    }

    /// Row `id`'s refinement codes. Same contract as [`row`](Self::row).
    pub(super) fn refine_codes(&self, id: usize, count: usize) -> &[u8] {
        debug_assert!(id < count && count <= self.capacity, "refine {id} outside the published {count}");
        // SAFETY: as for `codes` — the refinement region holds `capacity *
        // code_stride` bytes from `refine_offset`, `id < capacity`, and the
        // bytes are written by `write_at` before the row is published.
        unsafe {
            let p = self.base.add(self.refine_offset + id * self.code_stride);
            std::slice::from_raw_parts(p, self.code_stride)
        }
    }

    /// Row `id`'s refinement parameters. Same contract as [`row`](Self::row).
    pub(super) fn refine_params(&self, id: usize, count: usize) -> RefineParams {
        debug_assert!(id < count && count <= self.capacity, "refine {id} outside the published {count}");
        let mut b = [0u8; REFINE_BYTES];
        // SAFETY: as for `params` — in bounds (`id < capacity`, region sized
        // by `layout`), copied into a local array, written before publication.
        unsafe {
            let p = self.base.add(self.refine_params_offset + id * REFINE_BYTES);
            std::ptr::copy_nonoverlapping(p, b.as_mut_ptr(), REFINE_BYTES);
        }
        RefineParams::from_le_bytes(b)
    }
}

/// Where each region of a file for `(dim, capacity)` starts, and its size.
#[derive(Debug, Clone, Copy)]
struct Layout {
    vectors: usize,
    codes: usize,
    code_stride: usize,
    params: usize,
    refine: usize,
    refine_params: usize,
    centers: usize,
    total: usize,
}

/// Bytes of one center slot: the vector, then its CRC.
fn center_stride(dim: usize) -> usize {
    dim * F32_BYTES + 4
}

fn layout(dim: usize, capacity: usize) -> Result<Layout> {
    let overflow = || Error::CapacityOverflow { dim, capacity };
    let region = |per_row: usize| capacity.checked_mul(per_row);
    let page_up = |at: usize| at.checked_next_multiple_of(PAGE);
    let code_stride = quant::code_bytes(dim);
    let vectors = VECTORS_OFFSET;
    let codes = dim
        .checked_mul(F32_BYTES)
        .and_then(region)
        .and_then(|b| vectors.checked_add(b))
        .and_then(page_up)
        .ok_or_else(overflow)?;
    let params = region(code_stride)
        .and_then(|b| codes.checked_add(b))
        .and_then(page_up)
        .ok_or_else(overflow)?;
    let refine = region(PARAM_BYTES)
        .and_then(|b| params.checked_add(b))
        .and_then(page_up)
        .ok_or_else(overflow)?;
    let refine_params = region(code_stride)
        .and_then(|b| refine.checked_add(b))
        .and_then(page_up)
        .ok_or_else(overflow)?;
    let centers = region(REFINE_BYTES)
        .and_then(|b| refine_params.checked_add(b))
        .and_then(page_up)
        .ok_or_else(overflow)?;
    let total = dim
        .checked_mul(F32_BYTES)
        .and_then(|b| b.checked_add(4))
        .and_then(|b| b.checked_mul(MAX_CENTERS))
        .and_then(|b| centers.checked_add(b))
        .ok_or_else(overflow)?;
    Ok(Layout {
        vectors,
        codes,
        code_stride,
        params,
        refine,
        refine_params,
        centers,
        total,
    })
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

        let len = layout(dim.get(), capacity)?.total;
        crate::osfs::mark_sparse(&file);
        file.set_len(len as u64)?; // sparse: only touched pages occupy disk
        fail_point!("index.create.before_header");

        // SAFETY: the file is sized to `len`; the mapping covers exactly it.
        let mut mmap = unsafe { MmapMut::map_mut(&file)? };

        // Both slots written identically at seq 0; slot 0 is active by tie-break.
        let slot = Slot {
            version: VERSION,
            dim: dim.get() as u32,
            count: 0,
            centers: 0,
            last_lsn: 0,
            capacity: capacity as u64,
            seq: 0,
        };
        write_slot(&mut mmap[SLOT0_OFFSET..SLOT0_OFFSET + SLOT_BYTES], &slot);
        write_slot(&mut mmap[SLOT1_OFFSET..SLOT1_OFFSET + SLOT_BYTES], &slot);
        mmap.flush()?; // make the freshly created file valid on disk
        file.sync_all()?; // ...and its size and metadata
        // The mapping follows the inode, so it stays valid across the rename.
        crate::osfs::rename(&tmp, path)?;
        if let Some(dir) = path.parent() {
            crate::osfs::sync_dir(dir)?;
        }

        build(mmap, MapSync::new(&file)?, dim, 0, slot)
    }

    /// Opens an existing index file, selecting the freshest valid header slot.
    pub fn open(path: &Path) -> Result<(Writer, Reader)> {
        let file = OpenOptions::new().read(true).write(true).open(path)?;

        // SAFETY: file exists; we validate the header before any access and
        // never read past the length the header claims. Single-threaded here.
        let mut mmap = unsafe { MmapMut::map_mut(&file)? };

        let s0 = read_slot(&mmap, 0);
        let s1 = read_slot(&mmap, 1);
        let fell_back = s0.is_none() || s1.is_none();
        let (mut active_slot, mut slot) = match (s0, s1) {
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
                if !(OLDEST_VERSION..=VERSION).contains(&version) {
                    return Err(Error::UnsupportedVersion { got: version });
                }
                return Err(Error::CorruptHeader);
            }
        };

        let dim = NonZeroUsize::new(slot.dim as usize).ok_or(Error::InvalidDimension)?;
        let capacity = slot.capacity as usize;
        if slot.version != VERSION {
            let vectors_end = dim
                .get()
                .checked_mul(capacity)
                .and_then(|n| n.checked_mul(F32_BYTES))
                .and_then(|n| n.checked_add(VECTORS_OFFSET))
                .ok_or(Error::CapacityOverflow {
                    dim: dim.get(),
                    capacity,
                })?;
            if mmap.len() < vectors_end {
                return Err(Error::CorruptHeader);
            }
            drop(mmap); // remapped at the new length
            (mmap, active_slot, slot) = upgrade(&file, dim.get(), capacity, active_slot, slot)?;
        }
        if mmap.len() < layout(dim.get(), capacity)?.total || slot.centers as usize > MAX_CENTERS {
            return Err(Error::CorruptHeader);
        }

        let (mut writer, reader) = build(mmap, MapSync::new(&file)?, dim, active_slot, slot)?;
        writer.fell_back = fell_back;
        Ok((writer, reader))
    }
}

/// Upgrade a v3 file (vectors only) or a v4 one (codes without centers) to
/// the current version, in place, at open.
///
/// Every version keeps the vector region in the same place, and v5 only adds
/// a region after v4's, so nothing moves:
///   1. extend the file to the new length (sparse; never shrinks it);
///   2. v4 only: mark every row unbounded, and flush. A v4 build opening the
///      file after a crash in step 3 would otherwise trust new codes next to
///      old parameters; this way it re-scores every row exactly;
///   3. pick a center and quantize every row below the checkpointed `count`
///      — rows past it, and any rewritten after the checkpoint, are written
///      again by WAL replay, which computes their codes then;
///   4. flush the data and the new length;
///   5. write a current header into the SPARE slot, then flush it.
///
/// Until step 5 is durable the active header is still the old one, so a crash
/// anywhere before it leaves an old file — longer than it was, which the old
/// rules allow — and the next open runs the upgrade again from the start.
/// After it, the newest slot is current and the old one is ignored (and
/// overwritten by the next checkpoint). Returns the new mapping, active slot
/// and header.
fn upgrade(
    file: &std::fs::File,
    dim: usize,
    capacity: usize,
    active_slot: usize,
    slot: Slot,
) -> Result<(MmapMut, usize, Slot)> {
    let geometry = layout(dim, capacity)?;
    if file.metadata()?.len() < geometry.total as u64 {
        crate::osfs::mark_sparse(file);
        file.set_len(geometry.total as u64)?;
    }
    // SAFETY: the file is open read-write and was just sized to at least
    // `geometry.total`; nothing else maps it (the database lock is held and
    // no handle exists yet), and the mapping is only touched through the safe
    // `MmapMut` slice API below, single-threaded.
    let mut mmap = unsafe { MmapMut::map_mut(file)? };
    let count = (slot.count as usize).min(capacity);

    if slot.version == V4 && count > 0 {
        let end = geometry.params + count * PARAM_BYTES;
        for params in mmap[geometry.params..end].as_chunks_mut::<PARAM_BYTES>().0 {
            *params = RowParams::UNBOUNDED.to_le_bytes();
        }
        mmap.flush_range(geometry.params, count * PARAM_BYTES)?;
        MapSync::new(file)?.finish()?;
    }

    let read_rows = |mmap: &MmapMut, ids: &mut dyn Iterator<Item = usize>| -> Vec<f32> {
        let mut out = Vec::new();
        for id in ids {
            let at = geometry.vectors + id * dim * F32_BYTES;
            let (floats, _) = mmap[at..at + dim * F32_BYTES].as_chunks::<F32_BYTES>();
            out.extend(floats.iter().map(|b| f32::from_le_bytes(*b)));
        }
        out
    };
    let centers = centers_due(count);
    let center = if centers == 0 {
        None
    } else {
        let sample = read_rows(&mmap, &mut center_sample(count));
        Center::mean(dim, sample.chunks_exact(dim))
    };
    if let Some(c) = &center {
        let at = geometry.centers + (centers - 1) * center_stride(dim);
        mmap[at..at + center_stride(dim)].copy_from_slice(&center_bytes(c.vector()));
    }
    let center = center.as_ref().map(|c| (centers - 1, c));
    for start in (0..count).step_by(UPGRADE_CHUNK) {
        let vectors = read_rows(&mmap, &mut (start..(start + UPGRADE_CHUNK).min(count)));
        let rows: Vec<&[f32]> = vectors.chunks_exact(dim).collect();
        for q in quantize_rows(&rows, geometry.code_stride, center)? {
            let first = start + q.first;
            let c = geometry.codes + first * geometry.code_stride;
            mmap[c..c + q.codes.len()].copy_from_slice(&q.codes);
            let r = geometry.refine + first * geometry.code_stride;
            mmap[r..r + q.refine.len()].copy_from_slice(&q.refine);
            for (i, (params, refined)) in q.params.iter().enumerate() {
                let p = geometry.params + (first + i) * PARAM_BYTES;
                mmap[p..p + PARAM_BYTES].copy_from_slice(&params.to_le_bytes());
                let rp = geometry.refine_params + (first + i) * REFINE_BYTES;
                mmap[rp..rp + REFINE_BYTES].copy_from_slice(&refined.to_le_bytes());
            }
        }
    }
    mmap.flush()?;
    file.sync_all()?;

    let target = 1 - active_slot;
    let upgraded = Slot {
        version: VERSION,
        centers: centers as u32,
        seq: slot.seq + 1,
        ..slot
    };
    let at = slot_offset(target);
    write_slot(&mut mmap[at..at + SLOT_BYTES], &upgraded);
    mmap.flush_range(at, SLOT_BYTES)?;
    MapSync::new(file)?.finish()?;
    Ok((mmap, target, upgraded))
}

/// How many center slots an index of `count` rows has reached.
fn centers_due(count: usize) -> usize {
    CENTER_AT.partition_point(|&at| at <= count)
}

/// The rows to average for a center: up to [`CENTER_SAMPLE`], evenly spread.
fn center_sample(count: usize) -> impl Iterator<Item = usize> {
    let n = count.min(CENTER_SAMPLE);
    (0..n).map(move |i| (i as u64 * count as u64 / n as u64) as usize)
}

/// A center slot's contents: the vector, then its CRC.
fn center_bytes(vector: &[f32]) -> Vec<u8> {
    let mut out: Vec<u8> = vector.iter().flat_map(|v| v.to_le_bytes()).collect();
    out.extend(crc32(&out).to_le_bytes());
    out
}

/// Read a center slot back; `None` if it is damaged.
fn read_center(bytes: &[u8]) -> Option<Center> {
    let (body, crc) = bytes.split_at(bytes.len() - 4);
    if crc32(body).to_le_bytes() != crc {
        return None;
    }
    Center::new(body.as_chunks::<F32_BYTES>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
}

/// The codes of a run of rows.
struct QuantizedRows {
    /// Position of the run's first row in the batch.
    first: usize,
    codes: Vec<u8>,
    refine: Vec<u8>,
    params: Vec<(RowParams, RefineParams)>,
}

/// Quantize `rows`, on several threads when there are enough of them.
fn quantize_rows(
    rows: &[&[f32]],
    stride: usize,
    center: Option<(usize, &Center)>,
) -> Result<Vec<QuantizedRows>> {
    let threads = search::host_threads().min(rows.len().div_ceil(QUANTIZE_PER_THREAD));
    search::fan_out(threads, rows.len(), |a, b| {
        let mut codes = vec![0u8; (b - a) * stride];
        let mut refine = vec![0u8; (b - a) * stride];
        let params = rows[a..b]
            .iter()
            .zip(codes.chunks_exact_mut(stride))
            .zip(refine.chunks_exact_mut(stride))
            .map(|((v, c), r)| quant::quantize_row(v, center, c, r))
            .collect();
        Ok(QuantizedRows {
            first: a,
            codes,
            refine,
            params,
        })
    })
}

/// Wire up a `(Writer, Reader)` over a fresh `Arc<FlatIndexInner>`.
/// `slot` is the active header, at `active_slot`.
fn build(
    mut mmap: MmapMut,
    map_sync: MapSync,
    dim: NonZeroUsize,
    active_slot: usize,
    slot: Slot,
) -> Result<(Writer, Reader)> {
    let capacity = slot.capacity as usize;
    let geometry = layout(dim.get(), capacity)?;
    let in_use = slot.centers as usize;
    let stride = center_stride(dim.get());
    let centers: [OnceLock<Center>; MAX_CENTERS] = std::array::from_fn(|i| {
        let at = geometry.centers + i * stride;
        let center = (i < in_use).then(|| read_center(&mmap[at..at + stride])).flatten();
        center.map_or_else(OnceLock::new, OnceLock::from)
    });
    // Capture the write-provenance base BEFORE moving the mmap (and before any
    // sharing). The pointer targets the OS mapping, whose address is stable
    // regardless of where the `MmapMut` struct lives.
    let base = mmap.as_mut_ptr();
    let len = mmap.len();
    let inner = Arc::new(FlatIndexInner {
        _mmap: mmap,
        map_sync,
        base,
        len,
        dim,
        capacity,
        vectors_offset: geometry.vectors,
        codes_offset: geometry.codes,
        code_stride: geometry.code_stride,
        params_offset: geometry.params,
        refine_offset: geometry.refine,
        refine_params_offset: geometry.refine_params,
        centers_offset: geometry.centers,
        centers,
        sketch: one_bit::Slot::default(),
        desk: one_bit::ScanDesk::default(),
        count: AtomicU32::new(slot.count),
    });
    let writer = Writer {
        inner: Arc::clone(&inner),
        // Resume the live applied-lsn from the durable one.
        last_applied: slot.last_lsn,
        checkpoint_lsn: slot.last_lsn,
        active_slot,
        seq: slot.seq,
        staged: None,
        centers: in_use,
        centers_synced: AtomicUsize::new(in_use),
        fell_back: false,
        scratch: vec![0u8; geometry.code_stride],
        scratch_refine: vec![0u8; geometry.code_stride],
    };
    let reader = Reader { inner };
    Ok((writer, reader))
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
    /// Center slots in use; the newest is what new rows are coded against.
    centers: usize,
    /// How many of them the last `sync_data` flushed: what a header may claim.
    centers_synced: AtomicUsize,
    /// See [`Writer::header_fell_back`].
    fell_back: bool,
    /// One row of codes (and of refinement codes), built here before being
    /// copied into the mapping.
    scratch: Vec<u8>,
    scratch_refine: Vec<u8>,
}

impl Writer {
    /// Positional, idempotent write: place `vector` at `ordinal`'s slot.
    ///
    /// The ordinal IS the position — never an append. Re-writing the same
    /// `(ordinal, vector)` is a no-op in effect, which makes WAL replay safe.
    pub fn write_at(&mut self, ordinal: u64, vector: &[f32]) -> Result<()> {
        self.check_row(ordinal, vector)?;
        self.add_center_if_due();
        let center = newest_center(&self.inner, self.centers);
        let (params, refined) =
            quant::quantize_row(vector, center, &mut self.scratch, &mut self.scratch_refine);
        let codes = std::mem::take(&mut self.scratch);
        let refine = std::mem::take(&mut self.scratch_refine);
        self.place(ordinal as usize, vector, &codes, &refine, params, refined);
        (self.scratch, self.scratch_refine) = (codes, refine);
        Ok(())
    }

    /// [`write_at`](Self::write_at) for many rows, with their codes computed
    /// on several threads — the cost a bulk insert would otherwise pay one
    /// row at a time on the commit thread. Every row is checked before any is
    /// written, so a refused batch writes nothing. The bytes written are the
    /// same as row-by-row `write_at`s in this order.
    pub fn write_many(&mut self, rows: &[(u64, &[f32])]) -> Result<()> {
        for &(ordinal, vector) in rows {
            self.check_row(ordinal, vector)?;
        }
        let mut rows = rows;
        while !rows.is_empty() {
            self.add_center_if_due();
            // Stop where row-by-row writes would have picked the next center.
            let end = match CENTER_AT.get(self.centers) {
                Some(&at) => rows
                    .iter()
                    .position(|&(ordinal, _)| ordinal as usize + 1 >= at)
                    .map_or(rows.len(), |i| i + 1),
                None => rows.len(),
            };
            let (now, rest) = rows.split_at(end);
            self.write_run(now)?;
            rows = rest;
        }
        Ok(())
    }

    /// [`write_many`](Self::write_many) for checked rows that share a center.
    fn write_run(&mut self, rows: &[(u64, &[f32])]) -> Result<()> {
        let stride = self.inner.code_stride;
        let vectors: Vec<&[f32]> = rows.iter().map(|&(_, v)| v).collect();
        let center = newest_center(&self.inner, self.centers);
        for q in quantize_rows(&vectors, stride, center)? {
            for (i, &(params, refined)) in q.params.iter().enumerate() {
                let (ordinal, vector) = rows[q.first + i];
                let at = i * stride..(i + 1) * stride;
                self.place(
                    ordinal as usize,
                    vector,
                    &q.codes[at.clone()],
                    &q.refine[at],
                    params,
                    refined,
                );
            }
        }
        Ok(())
    }

    /// Pick a center for the rows that follow, if the index has just reached
    /// one of the sizes in [`CENTER_AT`]: the average of a sample of its rows.
    fn add_center_if_due(&mut self) {
        let count = self.inner.count();
        let due = centers_due(count);
        if due <= self.centers {
            return;
        }
        self.centers = due;
        let dim = self.inner.dim.get();
        // Reading rows nothing vouches for is fine HERE: this is the thread
        // that writes them, so none is mid-write, and a slot never written
        // only makes the average, hence the codes, a little worse.
        let sample = center_sample(count).map(|id| self.inner.row(id, count));
        let Some(center) = Center::mean(dim, sample) else {
            return; // the slot stays empty; rows go without a center
        };
        let bytes = center_bytes(center.vector());
        let slot = due - 1;
        debug_assert!(slot < MAX_CENTERS && bytes.len() == center_stride(dim));
        // SAFETY: the centers region holds MAX_CENTERS slots of `center_stride`
        // bytes from `centers_offset` (sized by `layout`, checked against the
        // mapping at open) and `slot < MAX_CENTERS`, so the copy is in bounds;
        // the source is a local buffer, so it cannot overlap. We are the
        // unique Writer, and Readers never touch this region: they use the
        // copies in `centers`, which for this slot is set below.
        unsafe {
            let at = self.inner.base.add(self.inner.centers_offset + slot * bytes.len());
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), at, bytes.len());
        }
        // `due` only grows, so this slot was never set; nothing to replace.
        let _ = self.inner.centers[slot].set(center);
    }

    /// Refuse a row `write_at` could not place.
    fn check_row(&self, ordinal: u64, vector: &[f32]) -> Result<()> {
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
        Ok(())
    }

    /// Copy one checked row — vector, codes, parameters — into the mapping,
    /// then publish the count.
    fn place(
        &mut self,
        ordinal: usize,
        vector: &[f32],
        codes: &[u8],
        refine: &[u8],
        params: RowParams,
        refined: RefineParams,
    ) {
        let dim = self.inner.dim.get();
        let stride = self.inner.code_stride;
        debug_assert!(vector.len() == dim && ordinal < self.inner.capacity);
        debug_assert!(codes.len() == stride && refine.len() == stride);
        let offset = self.inner.vectors_offset + ordinal * dim * F32_BYTES;
        let byte_len = dim * F32_BYTES;
        let (params, refined) = (params.to_le_bytes(), refined.to_le_bytes());

        // SAFETY: `[offset, offset+byte_len)` is within the mapping (ordinal <
        // capacity, checked by `check_row`; every region sized by `layout`).
        // We are the unique Writer. No Reader references this row while we
        // write it: Readers take one row at a time and only rows a liveness
        // snapshot admits, and this row's liveness is published (metadata
        // lock) only after this write returns. NOTE the published `count` may
        // already exceed `ordinal` — records apply in log order, ordinals are
        // allocated in caller order — so `count` alone does NOT protect this
        // slot; liveness does. Every copy goes through `base` (whole-mapping
        // write provenance), is non-overlapping (local buffers into the
        // mapping), and lands inside its own region at this ordinal's
        // offset — no `&mut` slice is ever formed. The codes and parameters
        // are lengths `stride`, PARAM_BYTES and REFINE_BYTES (asserted above /
        // by type). Host is assumed little-endian (the on-disk format is LE);
        // byte-swap the vector here for BE.
        unsafe {
            let base = self.inner.base;
            std::ptr::copy_nonoverlapping(vector.as_ptr() as *const u8, base.add(offset), byte_len);
            let c = base.add(self.inner.codes_offset + ordinal * stride);
            std::ptr::copy_nonoverlapping(codes.as_ptr(), c, stride);
            let p = base.add(self.inner.params_offset + ordinal * PARAM_BYTES);
            std::ptr::copy_nonoverlapping(params.as_ptr(), p, PARAM_BYTES);
            let r = base.add(self.inner.refine_offset + ordinal * stride);
            std::ptr::copy_nonoverlapping(refine.as_ptr(), r, stride);
            let rp = base.add(self.inner.refine_params_offset + ordinal * REFINE_BYTES);
            std::ptr::copy_nonoverlapping(refined.as_ptr(), rp, REFINE_BYTES);
        }
        // Publish. Release pairs with Readers' Acquire load; fetch_max keeps the
        // high-water mark monotonic and makes out-of-order replay a count no-op.
        self.inner
            .count
            .fetch_max(ordinal as u32 + 1, AtomicOrdering::Release);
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

    /// Whether one header slot was unreadable when the file was opened. The
    /// other may be older than the last checkpoint, so `checkpoint_lsn` and
    /// the row count are then only lower bounds.
    pub fn header_fell_back(&self) -> bool {
        self.fell_back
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

    /// Step (a): flush every data page — vectors, codes, row parameters and
    /// centers.
    pub fn sync_data(&self) -> Result<()> {
        let centers = self.centers; // as of before the flush
        let len = self.inner.len - VECTORS_OFFSET;
        self.inner._mmap.flush_range(VECTORS_OFFSET, len)?;
        self.inner.map_sync.finish()?;
        self.centers_synced.store(centers, AtomicOrdering::Relaxed);
        Ok(())
    }

    /// Step (b): write the snapshot into the *spare* slot (not yet active).
    pub fn stage_watermark(&mut self, count: u32, last_lsn: u64) -> Result<()> {
        let target = 1 - self.active_slot;
        let seq = self.seq + 1;
        let slot = Slot {
            version: VERSION,
            dim: self.inner.dim.get() as u32,
            count,
            centers: self.centers_synced.load(AtomicOrdering::Relaxed) as u32,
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
        self.inner.map_sync.finish()?;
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

/// The center new rows are coded against: the newest slot in use, if filled.
/// Not a method, so the borrow is of the index and not of the whole Writer.
fn newest_center(inner: &FlatIndexInner, in_use: usize) -> Option<(usize, &Center)> {
    let slot = in_use.checked_sub(1)?;
    Some((slot, inner.centers[slot].get()?))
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

    /// Exact top-`k` search over EVERY committed vector. Results are
    /// most-similar first.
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
    /// # How
    /// Two passes, exact either way (see `index::search`): 4-bit codes bound
    /// every admitted row's score, then only the rows those bounds cannot rule
    /// out are re-scored from their `f32` vectors. Large collections split the
    /// first pass across threads. The scores returned are [`crate::simd::dot`]
    /// of the query and the stored vector — the same numbers an exhaustive
    /// scan ranks by — and a tie goes to the lower ordinal.
    ///
    /// Still a full pass over the rows (over their codes, an eighth of the
    /// vectors' bytes). A very selective filter would be better served by
    /// iterating the bitmap and fetching those rows directly — worth measuring
    /// before assuming, and deliberately not done here.
    pub fn search_filtered(
        &self,
        query: &[f32],
        k: usize,
        live: Option<&[u64]>,
        allowed: Option<&RoaringBitmap>,
    ) -> Result<Vec<SearchResult>> {
        let opts = SearchOptions::default();
        Ok(self.search_with(query, k, live, allowed, &opts)?.0)
    }

    /// [`search_filtered`](Self::search_filtered) with the algorithm and the
    /// thread count chosen by the caller, and a report of what it did. Every
    /// choice returns the same answer; this exists so tests can pit them
    /// against each other and benches can measure them.
    #[doc(hidden)]
    pub fn search_with(
        &self,
        query: &[f32],
        k: usize,
        live: Option<&[u64]>,
        allowed: Option<&RoaringBitmap>,
        opts: &SearchOptions,
    ) -> Result<(Vec<SearchResult>, SearchStats)> {
        self.check_query(query, k)?;
        let rows = || one_bit::Rows {
            live: live.map(|l| Arc::new(l.to_vec()) as Arc<dyn AsRef<[u64]> + Send + Sync>),
            allowed: allowed.map(|a| Arc::new(a.clone())),
        };
        search::run(&self.inner, query, k, &Filter { live, allowed }, rows, opts)
    }

    /// [`search_with`](Self::search_with) for a caller that owns its filters,
    /// which saves copying them for other threads.
    pub(crate) fn search_owned(
        &self,
        query: &[f32],
        k: usize,
        live: Arc<dyn AsRef<[u64]> + Send + Sync>,
        allowed: Option<Arc<RoaringBitmap>>,
        opts: &SearchOptions,
    ) -> Result<(Vec<SearchResult>, SearchStats)> {
        self.check_query(query, k)?;
        let rows = one_bit::Rows {
            live: Some(live),
            allowed,
        };
        let filter = rows.filter();
        search::run(&self.inner, query, k, &filter, || rows.clone(), opts)
    }

    fn check_query(&self, query: &[f32], k: usize) -> Result<()> {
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
        Ok(())
    }

    /// Rows that have no 1-bit codes yet, counting only whole chunks of them:
    /// what [`extend_sketch`](Self::extend_sketch) would do now. Zero for an
    /// index that cannot have any (too few or too many dimensions).
    pub fn sketch_missing(&self) -> usize {
        one_bit::missing(&self.inner) * CHUNK_ROWS
    }

    /// Build the 1-bit codes searches use on large indexes (in memory; see
    /// `index::one_bit`) for every whole chunk of rows without them. `live` is
    /// a liveness snapshot, as in [`search_filtered`](Self::search_filtered):
    /// only its rows are read. Returns early once `stop` says so. Searches run
    /// meanwhile, and use what is there.
    pub fn extend_sketch(&self, live: &[u64], stop: &(dyn Fn() -> bool + Sync)) {
        one_bit::extend(&self.inner, live, stop);
    }

    /// Drop the 1-bit codes. Searches already using them finish with them.
    pub fn clear_sketch(&self) {
        one_bit::clear(&self.inner);
    }

    #[cfg(test)]
    pub(super) fn inner_for_tests(&self) -> &Arc<FlatIndexInner> {
        &self.inner
    }

    /// Rows with 1-bit codes, and the bytes of memory the codes take.
    pub fn sketch_size(&self) -> (usize, usize) {
        let sketch = self.inner.sketch();
        (sketch.get().map_or(0, |s| s.rows()), sketch.bytes())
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
    write_u32(bytes, F_CENTERS, s.centers);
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
    let version = read_u32(mmap, base + F_VERSION);
    if !(OLDEST_VERSION..=VERSION).contains(&version) {
        return None;
    }
    let stored_crc = read_u32(mmap, base + F_CRC);
    if crc32(&mmap[base..base + SLOT_CRC_COVERAGE]) != stored_crc {
        return None;
    }
    Some(Slot {
        version,
        dim: read_u32(mmap, base + F_DIM),
        count: read_u32(mmap, base + F_COUNT),
        centers: read_u32(mmap, base + F_CENTERS),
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

/// The two-pass search against the exhaustive scan, and the v3 upgrade.
#[cfg(test)]
mod quantized_tests {
    use super::*;
    use crate::index::search::Strategy;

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
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n.max(1)
        }
    }

    /// Data sets meant to stress the bound: ties, duplicates, clusters,
    /// a large shared part (which centers remove), extreme scales, and rows it cannot bound at all.
    fn dataset(kind: usize, n: usize, d: usize, r: &mut Rng) -> Vec<Vec<f32>> {
        let centroids: Vec<Vec<f32>> = (0..4).map(|_| (0..d).map(|_| r.unit()).collect()).collect();
        (0..n)
            .map(|i| match kind {
                0 => (0..d).map(|_| r.unit()).collect(),
                // Gaussian-ish, heavy-ish tails.
                1 => (0..d).map(|_| (0..4).map(|_| r.unit()).sum::<f32>() * 3.0).collect(),
                // Tight clusters: many rows score within the bound of each other.
                2 => centroids[i % 4].iter().map(|c| c + r.unit() * 1e-3).collect(),
                // Small integers: exact ties everywhere.
                3 => (0..d).map(|_| (r.below(5) as f32) - 2.0).collect(),
                // Every row identical.
                4 => centroids[0].clone(),
                // Extreme magnitudes, per row.
                5 => {
                    let scale = [1e-30f32, 1e-6, 1.0, 1e6, 1e12][i % 5];
                    (0..d).map(|_| r.unit() * scale).collect()
                }
                // Nearly all of every row is the same large vector.
                7 => centroids[0].iter().map(|c| c * 100.0 + r.unit()).collect(),
                // Rows the codes cannot bound: NaN, inf, zero, huge.
                _ => match i % 7 {
                    0 => vec![f32::NAN; d],
                    1 => (0..d).map(|j| if j == 0 { f32::INFINITY } else { r.unit() }).collect(),
                    2 => vec![0.0; d],
                    3 => vec![1e20; d],
                    _ => (0..d).map(|_| r.unit()).collect(),
                },
            })
            .collect()
    }

    fn opts(strategy: Strategy, threads: usize) -> SearchOptions {
        SearchOptions {
            threads: Some(threads),
            strategy,
        }
    }

    fn same(a: &[SearchResult], b: &[SearchResult]) -> bool {
        a.len() == b.len()
            && a.iter()
                .zip(b)
                .all(|(x, y)| x.id == y.id && x.score.to_bits() == y.score.to_bits())
    }

    #[test]
    fn two_pass_returns_exactly_what_the_exhaustive_scan_does() {
        let mut r = Rng(0xC0FF_EE00_1234_5678);
        let dir = tempfile::tempdir().unwrap();
        let mut case = 0;
        for &d in &[1usize, 3, 64, 129, 300] {
            for kind in 0..8 {
                // Past 256 rows, some are coded against a center.
                let n = [0usize, 1, 7, 400][(kind + d) % 4].max(if [2, 6, 7].contains(&kind) { 400 } else { 0 });
                let path = dir.path().join(format!("c{case}.idx"));
                case += 1;
                let (mut w, reader) = FlatIndex::create(&path, NonZeroUsize::new(d).unwrap(), n.max(1)).unwrap();
                for (i, v) in dataset(kind, n, d, &mut r).iter().enumerate() {
                    w.write_at(i as u64, v).unwrap();
                }
                let live: Vec<u64> = (0..n.div_ceil(64).max(1)).map(|_| r.next()).collect();
                let allowed: RoaringBitmap = (0..n as u32).filter(|i| i % 3 != 1).collect();
                for q in 0..4 {
                    let query: Vec<f32> = match q {
                        0 => (0..d).map(|_| r.unit()).collect(),
                        1 => reader.vector_at(Ordinal(0)).map_or(vec![1.0; d], |v| v.to_vec()),
                        2 => vec![0.0; d],
                        _ => (0..d).map(|_| r.unit() * 1e8).collect(),
                    };
                    for &k in &[1usize, 3, 10, n + 5] {
                        for filter in 0..3 {
                            let (l, a) = match filter {
                                0 => (None, None),
                                1 => (Some(&live[..]), None),
                                _ => (Some(&live[..]), Some(&allowed)),
                            };
                            let want = reader
                                .search_with(&query, k, l, a, &opts(Strategy::Exhaustive, 1))
                                .unwrap()
                                .0;
                            for threads in [1, 3, 8] {
                                for strategy in [Strategy::Auto, Strategy::Quantized, Strategy::Exhaustive] {
                                    let got = reader
                                        .search_with(&query, k, l, a, &opts(strategy, threads))
                                        .unwrap()
                                        .0;
                                    assert!(
                                        same(&got, &want),
                                        "d={d} kind={kind} n={n} q={q} k={k} filter={filter} \
                                         threads={threads} {strategy:?}\n got {got:?}\nwant {want:?}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn two_pass_rescores_a_small_fraction_of_random_rows() {
        let dir = tempfile::tempdir().unwrap();
        let path = temp(&dir, "frac.idx");
        let (d, n) = (256, 20_000);
        let (mut w, reader) = FlatIndex::create(&path, NonZeroUsize::new(d).unwrap(), n).unwrap();
        let mut r = Rng(42);
        for i in 0..n {
            let v: Vec<f32> = (0..d).map(|_| r.unit()).collect();
            w.write_at(i as u64, &v).unwrap();
        }
        let query: Vec<f32> = (0..d).map(|_| r.unit()).collect();
        let (got, stats) = reader
            .search_with(&query, 10, None, None, &opts(Strategy::Quantized, 2))
            .unwrap();
        let want = reader
            .search_with(&query, 10, None, None, &opts(Strategy::Exhaustive, 1))
            .unwrap()
            .0;
        assert!(same(&got, &want));
        assert!(stats.quantized);
        // Tier 1 leaves a few percent; the refinement rules out nearly all of
        // those, so very few rows are read as f32.
        assert!(stats.refined < n / 10, "refined {} of {n}", stats.refined);
        assert!(stats.rescored < n / 200, "re-scored {} of {n}", stats.rescored);
        assert!(stats.rescored <= stats.refined);
    }

    /// `Auto` must notice when the codes rule nothing out, and stay exact
    /// whichever way it goes.
    #[test]
    fn auto_skips_the_codes_only_when_they_do_not_pay() {
        let dir = tempfile::tempdir().unwrap();
        let (d, n) = (128, 20_000);
        let mut r = Rng(9);
        #[derive(Debug, Clone, Copy, PartialEq)]
        enum Spike {
            None,
            /// One coordinate about as long as the rest of the vector together,
            /// shared by every row, as in ada-002: the center removes it.
            Shared,
            /// One that differs between rows, so it swallows the code scale.
            Varied,
        }
        for spike in [Spike::None, Spike::Shared, Spike::Varied] {
            let size = if spike == Spike::Varied { 50.0 } else { 4.0 };
            let query: Vec<f32> = (0..d).map(|j| if j == 5 { size } else { r.unit() }).collect();
            let path = temp(&dir, &format!("auto{spike:?}.idx"));
            let (mut w, reader) = FlatIndex::create(&path, NonZeroUsize::new(d).unwrap(), n).unwrap();
            for i in 0..n {
                let mut v: Vec<f32> = (0..d).map(|_| r.unit()).collect();
                match spike {
                    Spike::None => {}
                    Spike::Shared => v[5] = size,
                    Spike::Varied => v[5] = if i % 4 == 0 { -size } else { size },
                }
                w.write_at(i as u64, &v).unwrap();
            }
            let run = |k, allowed: Option<&RoaringBitmap>, strategy| {
                reader.search_with(&query, k, None, allowed, &opts(strategy, 2)).unwrap()
            };
            let (got, stats) = run(10, None, Strategy::Auto);
            assert!(same(&got, &run(10, None, Strategy::Exhaustive).0));
            assert_eq!(stats.quantized, spike != Spike::Varied, "{spike:?}: {stats:?}");

            // Asking for every row, or for more than exist, prunes nothing.
            for k in [n, usize::MAX] {
                let (got, stats) = run(k, None, Strategy::Auto);
                assert_eq!(got.len(), n);
                assert!(!stats.quantized);
            }
            // A filter leaving too few rows to judge by.
            let few: RoaringBitmap = (0..n as u32).step_by(997).collect();
            let (got, stats) = run(10, Some(&few), Strategy::Auto);
            assert!(same(&got, &run(10, Some(&few), Strategy::Exhaustive).0));
            assert!(stats.quantized);
        }
    }

    #[test]
    fn a_never_written_slot_below_the_count_scores_zero_either_way() {
        let dir = tempfile::tempdir().unwrap();
        let path = temp(&dir, "holes.idx");
        let (mut w, reader) = FlatIndex::create(&path, NonZeroUsize::new(4).unwrap(), 16).unwrap();
        w.write_at(5, &[-1.0, -1.0, -1.0, -1.0]).unwrap();
        for q in [[1.0f32, 1.0, 1.0, 1.0], [-1.0, 0.0, 0.0, 0.0]] {
            let want = reader
                .search_with(&q, 6, None, None, &opts(Strategy::Exhaustive, 1))
                .unwrap()
                .0;
            let got = reader.search(&q, 6).unwrap();
            assert!(same(&got, &want), "{got:?} vs {want:?}");
        }
    }

    #[test]
    fn an_interrupt_stops_every_search_thread() {
        let dir = tempfile::tempdir().unwrap();
        let path = temp(&dir, "stop.idx");
        let (mut w, reader) = FlatIndex::create(&path, NonZeroUsize::new(8).unwrap(), 50_000).unwrap();
        for i in 0..50_000u64 {
            w.write_at(i, &[i as f32; 8]).unwrap();
        }
        let generation = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let watch = crate::cancel::Watch::start(&generation, None);
        generation.fetch_add(1, AtomicOrdering::Release);
        for strategy in [Strategy::Quantized, Strategy::Exhaustive] {
            let got = crate::cancel::under(&watch, || {
                reader.search_with(&[1.0; 8], 5, None, None, &opts(strategy, 4))
            });
            assert!(matches!(got, Err(Error::Interrupted { .. })), "{strategy:?}: {got:?}");
        }
    }

    #[test]
    fn write_many_writes_the_same_bytes_as_write_at() {
        let dir = tempfile::tempdir().unwrap();
        let (d, n) = (200usize, 3000usize);
        let mut r = Rng(77);
        let rows: Vec<Vec<f32>> = (0..n).map(|_| (0..d).map(|_| r.unit()).collect()).collect();
        // Out of order, as replay and allocation can be.
        let order: Vec<u64> = (0..n as u64).map(|i| (i * 7919) % n as u64).collect();
        let (a, b) = (temp(&dir, "a.idx"), temp(&dir, "b.idx"));
        {
            let (mut w, _r) = FlatIndex::create(&a, NonZeroUsize::new(d).unwrap(), n).unwrap();
            for &o in &order {
                w.write_at(o, &rows[o as usize]).unwrap();
            }
            w.sync().unwrap();
        }
        {
            let (mut w, _r) = FlatIndex::create(&b, NonZeroUsize::new(d).unwrap(), n).unwrap();
            let batch: Vec<(u64, &[f32])> = order.iter().map(|&o| (o, &rows[o as usize][..])).collect();
            w.write_many(&batch).unwrap();
            w.sync().unwrap();
        }
        assert!(std::fs::read(&a).unwrap() == std::fs::read(&b).unwrap());
    }

    #[test]
    fn write_many_refuses_a_bad_batch_before_writing_any_of_it() {
        let dir = tempfile::tempdir().unwrap();
        let (mut w, r) = FlatIndex::create(&temp(&dir, "c.idx"), NonZeroUsize::new(2).unwrap(), 4).unwrap();
        let ok = [1.0f32, 2.0];
        let short = [1.0f32];
        assert!(matches!(
            w.write_many(&[(0, &ok[..]), (1, &short[..])]),
            Err(Error::DimensionMismatch { .. })
        ));
        assert!(matches!(
            w.write_many(&[(0, &ok[..]), (9, &ok[..])]),
            Err(Error::CapacityExceeded { .. })
        ));
        assert_eq!(r.len(), 0);
    }

    fn temp(dir: &tempfile::TempDir, name: &str) -> std::path::PathBuf {
        dir.path().join(name)
    }

    /// Rewrite a fresh file as an older build would have left it: no centers,
    /// for v3 no codes either, and both header slots saying `version`.
    fn make_old(version: u32, path: &Path, d: usize, cap: usize, rows: &[Vec<f32>], garbage_tail: bool) {
        {
            let (mut w, _r) = FlatIndex::create(path, NonZeroUsize::new(d).unwrap(), cap).unwrap();
            for (i, v) in rows.iter().enumerate() {
                w.write_at(i as u64, v).unwrap();
            }
            w.sync().unwrap();
        }
        let mut bytes = std::fs::read(path).unwrap();
        let l = layout(d, cap).unwrap();
        let old_len = if version == V4 {
            for (i, v) in rows.iter().enumerate() {
                let at = |region: usize, size: usize| region + i * size..region + (i + 1) * size;
                let (mut c, mut f) = (vec![0u8; l.code_stride], vec![0u8; l.code_stride]);
                let (p, q) = quant::quantize_row(v, None, &mut c, &mut f);
                bytes[at(l.codes, l.code_stride)].copy_from_slice(&c);
                bytes[at(l.refine, l.code_stride)].copy_from_slice(&f);
                bytes[at(l.params, PARAM_BYTES)].copy_from_slice(&p.to_le_bytes());
                bytes[at(l.refine_params, REFINE_BYTES)].copy_from_slice(&q.to_le_bytes());
            }
            l.refine_params + cap * REFINE_BYTES
        } else {
            VECTORS_OFFSET + cap * d * F32_BYTES
        };
        if garbage_tail {
            // A crash mid-upgrade: the file was extended and partly filled,
            // but the header never switched.
            let from = if version == V4 { l.codes } else { old_len };
            let mut r = Rng(5);
            for b in &mut bytes[from..] {
                *b = r.next() as u8;
            }
        } else {
            bytes.truncate(old_len);
        }
        for slot in 0..2 {
            let base = slot_offset(slot);
            write_u32(&mut bytes, base + F_VERSION, version);
            write_u32(&mut bytes, base + F_CENTERS, 0);
            let crc = crc32(&bytes[base..base + SLOT_CRC_COVERAGE]);
            write_u32(&mut bytes, base + F_CRC, crc);
        }
        std::fs::write(path, &bytes).unwrap();
    }

    #[test]
    fn an_older_index_is_upgraded_in_place_and_searches_exactly() {
        for (version, garbage_tail) in [(3, false), (3, true), (4, false), (4, true)] {
            let dir = tempfile::tempdir().unwrap();
            let path = temp(&dir, "old.idx");
            let (d, cap) = (96, 700);
            let mut r = Rng(11);
            let rows: Vec<Vec<f32>> = (0..600).map(|_| (0..d).map(|_| r.unit()).collect()).collect();
            make_old(version, &path, d, cap, &rows, garbage_tail);

            let (_w, reader) = FlatIndex::open(&path).unwrap();
            assert_eq!(reader.len(), 600);
            for (i, v) in rows.iter().enumerate().step_by(97) {
                assert_eq!(reader.vector_at(Ordinal(i as u32)), Some(&v[..]));
            }
            for _ in 0..5 {
                let q: Vec<f32> = (0..d).map(|_| r.unit()).collect();
                let want = reader
                    .search_with(&q, 7, None, None, &opts(Strategy::Exhaustive, 1))
                    .unwrap()
                    .0;
                let (got, stats) = reader
                    .search_with(&q, 7, None, None, &opts(Strategy::Quantized, 2))
                    .unwrap();
                assert!(stats.quantized && same(&got, &want), "v{version} garbage_tail={garbage_tail}");
            }
            drop((_w, reader));
            let bytes = std::fs::read(&path).unwrap();
            assert_eq!(bytes.len(), layout(d, cap).unwrap().total);
            // One slot is current now; the reopen picks it and needs no upgrade.
            let versions: Vec<u32> = (0..2).map(|s| read_u32(&bytes, slot_offset(s) + F_VERSION)).collect();
            assert!(versions.contains(&VERSION), "{versions:?}");
            let (_w, reader) = FlatIndex::open(&path).unwrap();
            assert_eq!(reader.len(), 600);
        }
    }

    /// Rows sharing one large coordinate, like ada-002's.
    fn spiked(d: usize, n: usize, seed: u64) -> Vec<Vec<f32>> {
        let mut r = Rng(seed);
        (0..n)
            .map(|_| (0..d).map(|j| if j == 5 { 50.0 } else { r.unit() }).collect())
            .collect()
    }

    /// Both strategies agree for a few queries; returns the mean `refined`.
    fn agree(reader: &Reader, d: usize, seed: u64) -> usize {
        let mut r = Rng(seed);
        let mut refined = 0;
        for _ in 0..8 {
            let q: Vec<f32> = (0..d).map(|_| r.unit()).collect();
            let run = |s| reader.search_with(&q, 7, None, None, &opts(s, 2)).unwrap();
            let (got, stats) = run(Strategy::Quantized);
            assert!(stats.quantized && same(&got, &run(Strategy::Exhaustive).0));
            refined += stats.refined;
        }
        refined / 8
    }

    #[test]
    fn centers_survive_a_reopen_and_a_damaged_one_costs_only_speed() {
        let dir = tempfile::tempdir().unwrap();
        let path = temp(&dir, "centers.idx");
        let (d, n) = (128, 6000);
        let rows = spiked(d, n, 3);
        let dim = NonZeroUsize::new(d).unwrap();
        let batch: Vec<(u64, &[f32])> = rows.iter().enumerate().map(|(i, v)| (i as u64, &v[..])).collect();
        {
            let (mut w, reader) = FlatIndex::create(&path, dim, n + 10).unwrap();
            w.write_many(&batch).unwrap();
            assert_eq!(w.centers, 2, "one at 256 rows, one at 4096");
            assert!(agree(&reader, d, 1) < n / 5);
            w.sync().unwrap();
        }
        {
            let (mut w, reader) = FlatIndex::open(&path).unwrap();
            assert_eq!(w.centers, 2);
            assert!(reader.inner.centers().take(2).all(|c| c.is_some()));
            assert!(agree(&reader, d, 2) < n / 5);
            w.write_at(n as u64, &rows[0]).unwrap();
            agree(&reader, d, 3);
        }
        // Flip one bit of the second center: its rows are all re-scored.
        let at = layout(d, n + 10).unwrap().centers + center_stride(d) + 9;
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[at] ^= 0x40;
        std::fs::write(&path, &bytes).unwrap();
        let (_w, reader) = FlatIndex::open(&path).unwrap();
        assert_eq!(reader.inner.centers().filter(|c| c.is_some()).count(), 1);
        assert!(agree(&reader, d, 4) >= n - 4096);
    }

    /// Crash after rows were coded against a center no checkpoint covers:
    /// replay rewrites those rows, and the center with them.
    #[test]
    fn a_center_past_the_last_checkpoint_is_rebuilt_by_replay() {
        let dir = tempfile::tempdir().unwrap();
        let path = temp(&dir, "replay.idx");
        let (d, n) = (128, 1000);
        let rows = spiked(d, n, 8);
        {
            let (mut w, _r) = FlatIndex::create(&path, NonZeroUsize::new(d).unwrap(), n).unwrap();
            for (i, v) in rows.iter().enumerate() {
                if i == 100 {
                    w.sync().unwrap();
                }
                w.write_at(i as u64, v).unwrap();
            }
            assert_eq!(w.centers, 1);
        }
        // The center itself reached the disk torn.
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[layout(d, n).unwrap().centers + 2] ^= 1;
        std::fs::write(&path, &bytes).unwrap();

        let (mut w, reader) = FlatIndex::open(&path).unwrap();
        assert_eq!((w.centers, reader.len()), (0, 100));
        agree(&reader, d, 1);
        for (i, v) in rows.iter().enumerate().skip(100) {
            w.write_at(i as u64, v).unwrap();
        }
        assert_eq!(w.centers, 1);
        assert!(agree(&reader, d, 2) < n / 2);
        w.sync().unwrap();
        drop((w, reader));
        let (_w, reader) = FlatIndex::open(&path).unwrap();
        assert!(reader.inner.centers().next().unwrap().is_some());
        agree(&reader, d, 3);
    }

    /// A header may only count centers a flush covered: one picked between
    /// `sync_data` and `stage_watermark` must wait for the next checkpoint.
    #[test]
    fn a_header_never_claims_a_center_that_was_not_flushed() {
        let dir = tempfile::tempdir().unwrap();
        let path = temp(&dir, "claim.idx");
        let (mut w, _r) = FlatIndex::create(&path, NonZeroUsize::new(8).unwrap(), 400).unwrap();
        for i in 0..256 {
            w.write_at(i, &[i as f32; 8]).unwrap();
        }
        let (count, lsn) = w.begin_checkpoint();
        w.sync_data().unwrap();
        w.write_at(256, &[1.0; 8]).unwrap();
        assert_eq!(w.centers, 1);
        w.stage_watermark(count, lsn).unwrap();
        w.sync_header().unwrap();
        let claimed = |w: &Writer| {
            let bytes = std::fs::read(&path).unwrap();
            read_slot(&bytes, w.active_slot).unwrap().centers
        };
        assert_eq!(claimed(&w), 0);
        w.sync().unwrap();
        assert_eq!(claimed(&w), 1);
    }

    /// The data moves after the first center was picked: still exact, and the
    /// next center catches up.
    #[test]
    fn data_that_drifts_from_its_center_stays_exact() {
        let dir = tempfile::tempdir().unwrap();
        let path = temp(&dir, "drift.idx");
        let (d, n) = (64, 9000);
        let mut r = Rng(21);
        let (mut w, reader) = FlatIndex::create(&path, NonZeroUsize::new(d).unwrap(), n).unwrap();
        for i in 0..n {
            let at = if i < 400 { 30.0 } else { -30.0 };
            let v: Vec<f32> = (0..d).map(|_| at + r.unit()).collect();
            w.write_at(i as u64, &v).unwrap();
        }
        assert_eq!(w.centers, 2);
        agree(&reader, d, 5);
    }
}
