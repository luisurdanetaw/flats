//! The 1-bit search: `index::sketch`'s codes over a whole index, and the scan
//! that uses them.
//!
//! # The sketch
//! An [`Sketch`] holds 1-bit codes for the first so many rows of an index, in
//! chunks of [`CHUNK_ROWS`]. It lives in MEMORY only. It is built from the
//! stored vectors, by whoever calls [`extend`] (the engine has a background
//! thread for it), and is never written to disk, so it has no format, nothing
//! to recover after a crash, and no way to damage a database. Until it exists,
//! and for the rows past its end, searches use the 4-bit codes.
//!
//! A chunk never changes once built. Rows are only coded when the caller's
//! liveness snapshot has them, which is what makes reading them safe; a row
//! that becomes live later has no code, and searches look at it directly.
//!
//! # The scan
//! In parallel, over blocks of 64 rows. The threads share the `k` best EXACT
//! scores so far; the lowest of them is the `floor`. A row goes through the
//! tiers in order, and is dropped at the first whose upper bound is below the
//! floor:
//!
//! 1. its 1-bit code (64 rows at a time);
//! 2. its 4-bit code;
//! 3. its refinement code;
//! 4. otherwise its `f32` vector is scored, and may raise the floor.
//!
//! Tiers 2 to 4 cost far more per row, and the higher the floor the fewer rows
//! need them. So a row goes on to them at once only if its ESTIMATE reaches
//! the floor, which makes it likely to raise it; the others that tier 1 kept
//! are put aside until the thread is through with its blocks.
//!
//! # Sharing
//! Most of the time goes into reading the codes, and the same reading serves
//! several searches: each block's bounds are computed for up to four at once.
//! Searches that arrive while a scan is running share the next one (see
//! `index::desk`). Each keeps its own snapshot, filter, `k`, floor and
//! timeout, so sharing changes no answer.
//!
//! # Why the answer is right
//! The floor is always a score that `k` admitted rows reach, and only rises.
//! Tiers 2 and 3 never understate a row, so what they drop scores strictly
//! below the floor and is not in the answer. Tier 1 understates a row with a
//! chance of at most [`FAILURE`]` / k`, so the chance that it drops ANY of the
//! `k` rows that belong in the answer is at most [`FAILURE`]: one search in a
//! trillion (see `index::sketch`). Everything returned is ranked by its exact
//! score either way.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError, RwLock};

use roaring::RoaringBitmap;

use super::crew;
use super::desk::{Desk, Ticket};
use super::index::FlatIndexInner;
use super::quant::{Center, QueryCodes};
use super::search::{Best, Filter, Hit, SearchStats, fan_out, host_threads};
use super::sketch::{
    BlockBounds, CHUNK_BLOCKS, CHUNK_ROWS, Chunk, FAILURE, Frame, MAX_DIM, MIN_DIM, Rng, Rotation,
    SketchQuery,
};
use crate::cancel::Watch;
use crate::error::Result;
use crate::simd::{SIGN_ROWS, dot, prefetch};

/// Rows averaged for the center.
const CENTER_SAMPLE: usize = 4096;
/// Once an index is this many times larger than when its center was picked,
/// the sketch is rebuilt around a new one.
const REGROW: usize = 16;
/// Chunks coded between publications of a sketch under construction.
const PUBLISH_EVERY: usize = 128;
/// Fewest admitted rows in a block worth bounding all 64 for.
const MIN_BLOCK_ROWS: u32 = 4;
/// Blocks sampled for a first floor, and to predict whether the 1-bit codes
/// pay...
const SAMPLE_BLOCKS: usize = 32;
/// ...which needs at least this many admitted rows among them.
const MIN_SAMPLE: usize = 128;
/// Sampled rows scored for the first floor: `k`, but at least and at most this.
const SEEDS: (usize, usize) = (16, 256);
/// The largest share of rows that may get past the 1-bit codes before the
/// 4-bit scan is the better choice. Steers speed only.
const MAX_PASSING: f64 = 0.35;

/// Threads for building: a quarter of the host's, since it is background work.
fn build_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get().div_ceil(4))
}

/// 1-bit codes for the first `chunks.len() * CHUNK_ROWS` rows of an index.
pub(super) struct Sketch {
    frame: Arc<Frame>,
    chunks: Vec<Arc<Chunk>>,
    /// Rows in the index when the center was picked.
    born: usize,
}

impl Sketch {
    /// How many rows it covers.
    pub(super) fn rows(&self) -> usize {
        self.chunks.len() * CHUNK_ROWS
    }
}

/// Where an index keeps its sketch.
#[derive(Default)]
pub(super) struct Slot {
    /// Held only to copy or replace the `Arc`.
    current: RwLock<Option<Arc<Sketch>>>,
    /// Held by the one caller building.
    building: Mutex<()>,
}

impl Slot {
    pub(super) fn get(&self) -> Option<Arc<Sketch>> {
        self.current
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    pub(super) fn set(&self, sketch: Option<Arc<Sketch>>) {
        *self.current.write().unwrap_or_else(PoisonError::into_inner) = sketch;
    }

    /// Bytes of memory the sketch holds, the rotation aside.
    pub(super) fn bytes(&self) -> usize {
        self.get()
            .map_or(0, |s| s.chunks.iter().map(|c| c.bytes()).sum())
    }
}

/// Whether `bits` (a liveness snapshot) has row `id`.
fn has(bits: &[u64], id: usize) -> bool {
    bits.get(id / 64).is_some_and(|w| w >> (id % 64) & 1 == 1)
}

/// How many whole chunks of `inner` are not covered yet (all of them, when a
/// rebuild is due). Zero for an index that cannot have a sketch.
pub(super) fn missing(inner: &FlatIndexInner) -> usize {
    if !(MIN_DIM..=MAX_DIM).contains(&inner.dim()) {
        return 0;
    }
    let rows = inner.count();
    let full = rows / CHUNK_ROWS;
    match inner.sketch().get() {
        Some(s) if rows < s.born.saturating_mul(REGROW) => full.saturating_sub(s.chunks.len()),
        _ => full,
    }
}

/// Drop the sketch, and wait out a build in progress so that it cannot bring
/// one back. The caller makes sure none starts afterwards.
pub(super) fn clear(inner: &FlatIndexInner) {
    let slot = inner.sketch();
    let _one = slot.building.lock().unwrap_or_else(PoisonError::into_inner);
    slot.set(None);
}

/// Code every whole chunk that has no codes yet. Only rows in `live` are read.
/// Returns early, keeping what it published, once `stop` says so.
///
/// One caller at a time; a second waits, then finds little left to do.
pub(super) fn extend(inner: &FlatIndexInner, live: &[u64], stop: &(dyn Fn() -> bool + Sync)) {
    let slot = inner.sketch();
    let _one = slot.building.lock().unwrap_or_else(PoisonError::into_inner);
    if missing(inner) == 0 || stop() {
        return;
    }
    let committed = inner.count();
    let old = slot.get();
    let row = |id: usize| (id < committed && has(live, id)).then(|| inner.row(id, committed));

    let kept = old
        .as_ref()
        .filter(|s| committed < s.born.saturating_mul(REGROW));
    let (frame, mut chunks, born) = match kept {
        Some(s) => (Arc::clone(&s.frame), s.chunks.clone(), s.born),
        None => {
            let n = committed.min(CENTER_SAMPLE);
            let sample = (0..n).filter_map(|i| row((i as u64 * committed as u64 / n as u64) as usize));
            let Some(center) = Center::mean(inner.dim(), sample) else {
                return;
            };
            let rotation = match &old {
                Some(s) => Arc::clone(s.frame.rotation()),
                None => match Rotation::random(inner.dim(), &mut Rng::from_os(), stop) {
                    Some(r) => Arc::new(r),
                    None => return,
                },
            };
            (Arc::new(Frame::new(rotation, center)), Vec::new(), committed)
        }
    };
    let covered = old.as_ref().map_or(0, |s| s.chunks.len());
    let full = committed / CHUNK_ROWS;
    while chunks.len() < full {
        let start = chunks.len();
        let n = (full - start).min(PUBLISH_EVERY);
        let threads = build_threads().min(n);
        let parts = fan_out(threads, n, |a, b| {
            let mut some = Vec::with_capacity(b - a);
            for c in start + a..start + b {
                let row = |i| if stop() { None } else { row(c * CHUNK_ROWS + i) };
                some.push(Arc::new(frame.encode(row)));
            }
            Ok(some)
        });
        let Ok(parts) = parts else { return };
        if stop() {
            return; // what was just coded may be missing rows
        }
        chunks.extend(parts.into_iter().flatten());
        let done = chunks.len();
        // A rebuild is not published before it covers what it replaces.
        if done == full || done > covered {
            slot.set(Some(Arc::new(Sketch {
                frame: Arc::clone(&frame),
                chunks: chunks.clone(),
                born,
            })));
        }
    }
}

// ---------------------------------------------------------------------------
// The scan
// ---------------------------------------------------------------------------

/// A query ready to scan with.
pub(super) struct Prepared {
    sketch: Arc<Sketch>,
    query: SketchQuery,
}

/// Prepare `query` for a search of the best `k` of `committed` rows, if there
/// is a sketch and the query can be bounded.
pub(super) fn prepare(
    inner: &FlatIndexInner,
    query: &[f32],
    k: usize,
    committed: usize,
) -> Option<Prepared> {
    prepare_at(inner, query, k, committed, FAILURE)
}

/// [`prepare`] with the chance of a wrong answer given.
fn prepare_at(
    inner: &FlatIndexInner,
    query: &[f32],
    k: usize,
    committed: usize,
    failure: f64,
) -> Option<Prepared> {
    let sketch = inner.sketch().get()?;
    // `k` can be i64::MAX; no more rows than exist belong in an answer.
    let delta = failure / k.min(committed).max(1) as f64;
    let query = SketchQuery::new(&sketch.frame, query, delta, &mut Rng::from_os())?;
    Some(Prepared { sketch, query })
}

/// What a sample of the rows says.
pub(super) struct Sample {
    /// A score that `k` admitted rows are known to reach, or −∞.
    floor: f32,
    /// Whether the 1-bit codes look likely to rule out enough rows.
    pub(super) pays: bool,
}

/// Look at evenly spaced blocks before the scan.
pub(super) fn sample(
    inner: &FlatIndexInner,
    query: &[f32],
    p: &Prepared,
    k: usize,
    filter: &Filter<'_>,
    committed: usize,
) -> Sample {
    let blocks = p.sketch.chunks.len() * CHUNK_BLOCKS;
    let n = blocks.min(SAMPLE_BLOCKS);
    // (estimate, upper bound, row)
    let mut rows: Vec<(f32, f32, usize)> = Vec::with_capacity(n * SIGN_ROWS);
    for i in 0..n {
        let b = i * blocks / n;
        let mut out = [BlockBounds::ZERO];
        p.sketch.chunks[b / CHUNK_BLOCKS].bound(b % CHUNK_BLOCKS, [&p.query], [0.0], &mut out);
        for lane in 0..SIGN_ROWS {
            let id = b * SIGN_ROWS + lane;
            // The sketch may have grown past the rows this search began with.
            if id < committed && filter.admits(id) {
                rows.push((out[0].estimate[lane], out[0].upper[lane], id));
            }
        }
    }
    // The likeliest rows, scored exactly: the `k`-th best of those is reached
    // by `k` rows, whatever the estimates were worth. The scan finds the rows
    // themselves again.
    let seeds = k.clamp(SEEDS.0, SEEDS.1).min(rows.len());
    let mut floor = f32::NEG_INFINITY;
    if seeds > 0 {
        rows.select_nth_unstable_by(seeds - 1, |a, b| b.0.total_cmp(&a.0));
        let mut scores: Vec<f32> = rows[..seeds]
            .iter()
            .map(|&(_, _, id)| dot(query, inner.row(id, committed)))
            .filter(|s| !s.is_nan())
            .collect();
        scores.sort_unstable_by(|a, b| b.total_cmp(a));
        if let Some(&kth) = k.checked_sub(1).and_then(|i| scores.get(i)) {
            floor = kth;
        }
    }
    let pays = if p.sketch.rows() * 2 < committed {
        // Most rows would take the 4-bit path one by one: leave them to the
        // 4-bit scan.
        false
    } else if rows.len() < MIN_SAMPLE {
        // Too few admitted rows to judge by. The scan will mostly be skipping
        // blocks, which it does well.
        true
    } else {
        // The floor the scan will end with: the sample's share of `k`.
        let rank = (k as u128 * rows.len() as u128 / committed as u128) as usize;
        let rank = rank.min(rows.len() - 1);
        let (_, &mut (likely, _, _), _) =
            rows.select_nth_unstable_by(rank, |a, b| b.0.total_cmp(&a.0));
        let floor = floor.max(likely);
        let passing = rows.iter().filter(|r| r.1.is_nan() || r.1 >= floor).count();
        passing as f64 <= MAX_PASSING * rows.len() as f64
    };
    Sample { floor, pays }
}

/// The `k` best exact scores so far, shared by a search's threads.
struct Top {
    best: Mutex<Best<Hit>>,
    /// The highest score `k` rows are known to reach, as bits. Written under
    /// the lock. A stale read only costs work: the floor never falls.
    floor: AtomicU32,
}

impl Top {
    /// `floor` is a score that `k` admitted rows are already known to reach.
    fn new(k: usize, rows: usize, floor: f32) -> Top {
        Top {
            best: Mutex::new(Best::new(k, rows)),
            floor: AtomicU32::new(floor.to_bits()),
        }
    }

    fn floor(&self) -> f32 {
        f32::from_bits(self.floor.load(Ordering::Relaxed))
    }

    fn offer(&self, hit: Hit) {
        // Strictly below `k` known scores. (Not so for a NaN, or a tie.)
        if hit.score < self.floor() {
            return;
        }
        let mut best = self.best.lock().unwrap_or_else(PoisonError::into_inner);
        best.offer(hit);
        // A NaN ranks above every number, so a NaN `k`-th best says nothing
        // about what numbers may be dropped: keep the floor there was.
        if let Some(worst) = best.floor()
            && worst.score > self.floor()
        {
            self.floor.store(worst.score.to_bits(), Ordering::Relaxed);
        }
    }

    /// The best, most similar first; leaves nothing behind.
    fn take(&self) -> Vec<Hit> {
        let mut best = self.best.lock().unwrap_or_else(PoisonError::into_inner);
        std::mem::replace(&mut *best, Best::new(0, 0)).into_sorted()
    }
}

/// What was done for one search.
#[derive(Default)]
struct Work {
    threads: usize,
    looked: usize,
    refined: usize,
    rescored: usize,
    /// Scratch space for [`Scan::look`].
    tiers: Tiers,
}

/// Rows on their way through the exact tiers.
#[derive(Default)]
struct Tiers {
    /// For the 4-bit codes.
    first: Vec<u32>,
    /// For the refinement codes, with the first tier's dot product.
    second: Vec<(u32, f64)>,
    /// For the `f32` vectors.
    third: Vec<u32>,
}

/// Which rows a search may return, owned, so that other threads can read it.
#[derive(Clone, Default)]
pub(super) struct Rows {
    pub(super) live: Option<Arc<dyn AsRef<[u64]> + Send + Sync>>,
    pub(super) allowed: Option<Arc<RoaringBitmap>>,
}

impl Rows {
    pub(super) fn filter(&self) -> Filter<'_> {
        Filter {
            live: self.live.as_ref().map(|l| (**l).as_ref()),
            allowed: self.allowed.as_deref(),
        }
    }
}

/// One search, ready to scan: everything a scan needs, owned.
pub(super) struct Search {
    query: Vec<f32>,
    qc: QueryCodes,
    prepared: Prepared,
    rows: Rows,
    committed: usize,
    top: Top,
    work: Mutex<Work>,
    /// Stops this search, and only this one, when its statement is stopped.
    watch: Option<Watch>,
    stopped: AtomicBool,
}

impl Search {
    pub(super) fn new(
        query: &[f32],
        qc: QueryCodes,
        prepared: Prepared,
        sample: &Sample,
        k: usize,
        rows: Rows,
        committed: usize,
    ) -> Search {
        Search {
            query: query.to_vec(),
            qc,
            top: Top::new(k, committed, sample.floor),
            prepared,
            rows,
            committed,
            work: Mutex::default(),
            watch: crate::cancel::current(),
            stopped: AtomicBool::new(false),
        }
    }

    /// Whether to go on with this search. Asks its watch.
    fn wanted(&self) -> bool {
        if self.stopped.load(Ordering::Relaxed) {
            return false;
        }
        if self.watch.as_ref().is_some_and(|w| w.check().is_err()) {
            self.stopped.store(true, Ordering::Relaxed);
            return false;
        }
        true
    }

    /// Whether two searches can share a scan: the same codes, or one's codes
    /// are the other's with more added.
    fn fits(&self, other: &Search) -> bool {
        Arc::ptr_eq(&self.prepared.sketch.frame, &other.prepared.sketch.frame)
    }
}

/// What a scan gives each of its searches. Not to be used if the search was
/// stopped, which its own thread finds out from its watch.
pub(super) type Found = (Vec<Hit>, SearchStats);

/// Where searches of one index meet to share scans.
pub(super) type ScanDesk = Desk<Search, Found>;

/// How many rows ahead to start loading codes.
const LOOK_AHEAD: usize = 8;

/// Rows times searches worth one more thread.
const SHARE_PER_THREAD: usize = 1 << 16;

/// Run `search`, sharing the scan with others that are waiting. With a thread
/// count given it runs by itself, on that many. `None` if the scan failed: it
/// panicked, in the thread of another search that shared it.
pub(super) fn run(
    inner: &Arc<FlatIndexInner>,
    search: Search,
    threads: Option<usize>,
) -> Result<Option<Found>> {
    let found = match threads {
        Some(threads) => {
            let alone = [Ticket::alone(search)];
            scan(inner, &alone, threads.max(1)).pop()
        }
        None => inner.desk().share(
            search,
            Search::fits,
            |aboard| {
                let work: usize = aboard.iter().map(|t| t.search.committed).sum();
                // A lone search is bound by memory, which a few threads use up.
                // With several aboard it is bound by arithmetic: use them all.
                let most = if aboard.len() > SIDE_BY_SIDE {
                    crew::most_threads()
                } else {
                    host_threads()
                };
                let threads = work.div_ceil(SHARE_PER_THREAD).clamp(1, most);
                scan(inner, aboard, threads)
            },
            crate::cancel::check,
        )?,
    };
    // A stopped search has found nothing worth returning.
    crate::cancel::check()?;
    Ok(found)
}

/// One pass over the codes for several searches.
struct Scan {
    inner: Arc<FlatIndexInner>,
    aboard: Vec<Arc<Ticket<Search, Found>>>,
    /// The longest list of chunks among the searches'; each of them has a
    /// prefix of it.
    sketch: Arc<Sketch>,
    /// Chunks are handed out one at a time: their cost varies with the filters
    /// and with how many rows need a closer look.
    next: AtomicUsize,
    units: usize,
}

fn scan(
    inner: &Arc<FlatIndexInner>,
    aboard: &[Arc<Ticket<Search, Found>>],
    threads: usize,
) -> Vec<Found> {
    let started = std::time::Instant::now();
    let searches = || aboard.iter().map(|t| &t.search);
    let Some(longest) = searches().max_by_key(|s| s.prepared.sketch.chunks.len()) else {
        return Vec::new();
    };
    let units = searches().map(|s| s.committed).max().unwrap_or(0).div_ceil(CHUNK_ROWS);
    let work: Arc<dyn crew::Work> = Arc::new(Scan {
        inner: Arc::clone(inner),
        aboard: aboard.to_vec(),
        sketch: Arc::clone(&longest.prepared.sketch),
        next: AtomicUsize::new(0),
        units,
    });
    crew::together(&work, threads.min(units).saturating_sub(1));
    drop(work);
    searches()
        .map(|s| {
            let work = s.work.lock().unwrap_or_else(PoisonError::into_inner);
            let stats = SearchStats {
                threads: work.threads,
                quantized: true,
                sketched: true,
                shared: aboard.len(),
                looked: work.looked,
                refined: work.refined,
                rescored: work.rescored,
                bound_time: started.elapsed(),
                rescore_time: std::time::Duration::ZERO,
            };
            (s.top.take(), stats)
        })
        .collect()
}

/// One thread's notes on one search.
#[derive(Default)]
struct Notes {
    work: Work,
    /// Rows put aside, with their upper bounds.
    later: Vec<(u32, f32)>,
}

impl crew::Work for Scan {
    fn work(&self) {
        let searches: Vec<&Search> = self.aboard.iter().map(|t| &t.search).collect();
        let mut notes: Vec<Notes> = searches.iter().map(|_| Notes::default()).collect();
        loop {
            let unit = self.next.fetch_add(1, Ordering::Relaxed);
            if unit >= self.units {
                break;
            }
            let mut wanted = false;
            for (searches, notes) in searches.chunks(SIDE_BY_SIDE).zip(notes.chunks_mut(SIDE_BY_SIDE)) {
                wanted |= self.chunk(unit, searches, notes);
            }
            if !wanted {
                break;
            }
        }
        for (s, notes) in searches.iter().zip(&mut notes) {
            let Notes { work, later } = notes;
            for some in later.chunks(crate::cancel::KERNEL_CHECK_EVERY) {
                if !s.wanted() {
                    break;
                }
                let floor = s.top.floor();
                // Dropped only if strictly below; a NaN stays.
                let below = |upper: f32| matches!(upper.partial_cmp(&floor), Some(std::cmp::Ordering::Less));
                let rows = some.iter().filter(|&&(_, upper)| !below(upper)).map(|&(id, _)| id);
                self.look(s, rows, work);
            }
            let mut total = s.work.lock().unwrap_or_else(PoisonError::into_inner);
            total.threads += 1;
            total.looked += work.looked;
            total.refined += work.refined;
            total.rescored += work.rescored;
        }
    }
}

/// Searches whose bounds are computed together: what the kernel's registers
/// hold.
const SIDE_BY_SIDE: usize = 4;

/// The rows from `row` on that are set in `mask`.
fn lanes(row: usize, mut mask: u64) -> impl Iterator<Item = u32> {
    std::iter::from_fn(move || {
        let lane = (mask != 0).then(|| mask.trailing_zeros())?;
        mask &= mask - 1;
        Some(row as u32 + lane)
    })
}

impl Scan {
    /// Scan one chunk for up to [`SIDE_BY_SIDE`] searches. Says whether any of
    /// them is still wanted.
    fn chunk(&self, unit: usize, searches: &[&Search], notes: &mut [Notes]) -> bool {
        let first = unit * CHUNK_ROWS;
        let mut admitted = [[0u64; CHUNK_BLOCKS]; SIDE_BY_SIDE];
        let mut wanted = false;
        for (s, admitted) in searches.iter().zip(&mut admitted) {
            if s.wanted() {
                wanted = true;
                *admitted = s.rows.filter().chunk(first, s.committed);
            }
        }
        if !wanted {
            return false;
        }
        let chunk = self.sketch.chunks.get(unit);
        for b in 0..CHUNK_BLOCKS {
            let row = first + b * SIGN_ROWS;
            // The searches worth bounding the whole block for.
            let mut full = [0usize; SIDE_BY_SIDE];
            let mut n = 0;
            for (m, s) in searches.iter().enumerate() {
                let mask = admitted[m][b];
                if chunk.is_some() && mask.count_ones() >= MIN_BLOCK_ROWS {
                    full[n] = m;
                    n += 1;
                } else {
                    self.look(s, lanes(row, mask), &mut notes[m].work);
                }
            }
            let Some(chunk) = chunk else { continue };
            let mut at = 0;
            while at < n {
                let masks = |m: usize| admitted[m][b];
                at += match &full[at..n] {
                    &[i, j, k, l] => self.block(chunk, b, row, [i, j, k, l], searches, masks, notes),
                    &[i, j, ..] => self.block(chunk, b, row, [i, j], searches, masks, notes),
                    &[i] => self.block(chunk, b, row, [i], searches, masks, notes),
                    [] => break,
                };
            }
        }
        true
    }

    /// Bound one block for the `M` searches at positions `which`; returns `M`.
    #[allow(clippy::too_many_arguments)]
    fn block<const M: usize>(
        &self,
        chunk: &Chunk,
        b: usize,
        row: usize,
        which: [usize; M],
        searches: &[&Search],
        masks: impl Fn(usize) -> u64,
        notes: &mut [Notes],
    ) -> usize {
        let mut out = [const { BlockBounds::ZERO }; M];
        let queries = which.map(|m| &searches[m].prepared.query);
        let floors = which.map(|m| searches[m].top.floor());
        let reach = chunk.bound(b, queries, floors, &mut out);
        for (i, &m) in which.iter().enumerate() {
            let (s, notes) = (searches[m], &mut notes[m]);
            let mut now = reach[i] & masks(m);
            let mut rest = now;
            while rest != 0 {
                let lane = rest.trailing_zeros() as usize;
                rest &= rest - 1;
                // A row without a code has an estimate that means nothing and
                // an infinite upper bound; it can wait like the others.
                if out[i].estimate[lane] < s.top.floor() {
                    now &= !(1 << lane);
                    notes.later.push(((row + lane) as u32, out[i].upper[lane]));
                }
            }
            self.look(s, lanes(row, now), &mut notes.work);
        }
        M
    }

    /// Take rows the 1-bit codes did not drop through the exact tiers.
    ///
    /// A tier at a time over all of them, not a row at a time: they are far
    /// apart in the index, and most of the time would go into waiting for
    /// each. Knowing the next ones lets their loads overlap.
    fn look(&self, s: &Search, rows: impl Iterator<Item = u32>, work: &mut Work) {
        let (inner, qc, committed) = (&self.inner, &s.qc, s.committed);
        let Tiers { first, second, third } = &mut work.tiers;
        first.clear();
        second.clear();
        third.clear();
        first.extend(rows);
        work.looked += first.len();
        for (i, &id) in first.iter().enumerate() {
            if let Some(&ahead) = first.get(i + LOOK_AHEAD) {
                prefetch(inner.codes(ahead as usize, committed));
            }
            let params = inner.params(id as usize, committed);
            if !params.bounded() {
                third.push(id);
                continue;
            }
            let d = qc.dot(inner.codes(id as usize, committed));
            let (_, hi) = qc.bounds(params, d);
            if hi >= f64::from(s.top.floor()) {
                second.push((id, d));
            }
        }
        work.refined += second.len();
        for (i, &(id, d)) in second.iter().enumerate() {
            if let Some(&(ahead, _)) = second.get(i + LOOK_AHEAD) {
                prefetch(inner.refine_codes(ahead as usize, committed));
            }
            let id_ = id as usize;
            let d2 = qc.dot(inner.refine_codes(id_, committed));
            let (params, refine) = (inner.params(id_, committed), inner.refine_params(id_, committed));
            let (_, hi) = qc.refined_bounds(params, d, refine, d2);
            if hi >= f64::from(s.top.floor()) {
                third.push(id);
            }
        }
        work.rescored += third.len();
        for (i, &id) in third.iter().enumerate() {
            if let Some(&ahead) = third.get(i + 1) {
                prefetch(inner.row(ahead as usize, committed));
            }
            s.top.offer(Hit {
                score: dot(&s.query, inner.row(id as usize, committed)),
                id,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use super::*;
    use crate::index::index::{FlatIndex, Ordinal, Reader, SearchResult, Writer};
    use crate::index::search::{SearchOptions, Strategy};

    fn unit(r: &mut Rng) -> f32 {
        (r.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    }

    fn noise(d: usize, r: &mut Rng) -> Vec<f32> {
        // A sum of uniform values: close enough to normal.
        (0..d).map(|_| (0..4).map(|_| unit(r)).sum()).collect()
    }

    const KINDS: usize = 9;

    /// Rows meant to be hard on the bound or on the bookkeeping.
    fn rows(kind: usize, n: usize, d: usize, r: &mut Rng) -> Vec<Vec<f32>> {
        let themes: Vec<Vec<f32>> = (0..20).map(|_| noise(d, r)).collect();
        (0..n)
            .map(|i| {
                let fresh = noise(d, r);
                let near = |c: &[f32], by: f32| c.iter().zip(&fresh).map(|(c, v)| c + by * v).collect::<Vec<f32>>();
                match kind {
                    0 => fresh,
                    // Like embeddings: topics, and a large shared part.
                    1 => near(&themes[i % 20], 0.5).iter().zip(&themes[0]).map(|(a, b)| a + 2.0 * b).collect(),
                    // Nearly the same row over and over.
                    2 => near(&themes[i % 4], 1e-3),
                    // Small integers: ties everywhere.
                    3 => (0..d).map(|_| (r.next() % 3) as f32 - 1.0).collect(),
                    4 => themes[0].clone(),
                    5 => fresh.iter().map(|v| v * [1e-30f32, 1e-6, 1.0, 1e3][i % 4]).collect(),
                    // A single non-zero coordinate.
                    6 => (0..d).map(|j| if j == i % d { 1.0 } else { 0.0 }).collect(),
                    // The data moves away from where the center was picked.
                    7 => near(&themes[1], 1.0).iter().map(|v| v * (1.0 + i as f32 / 500.0)).collect(),
                    // Rows nothing can bound.
                    _ => match i % 9 {
                        0 => vec![f32::NAN; d],
                        1 => vec![f32::NEG_INFINITY; d],
                        2 => vec![0.0; d],
                        3 => vec![1e20; d],
                        4 => vec![-f32::NAN; d],
                        _ => fresh,
                    },
                }
            })
            .collect()
    }

    fn index(dir: &tempfile::TempDir, rows: &[Vec<f32>], capacity: usize) -> (Writer, Reader) {
        let path = dir.path().join(format!("{}.idx", Rng::from_os().next()));
        let d = NonZeroUsize::new(rows[0].len()).unwrap();
        let (mut w, reader) = FlatIndex::create(&path, d, capacity).unwrap();
        write(&mut w, rows, 0);
        (w, reader)
    }

    fn write(w: &mut Writer, rows: &[Vec<f32>], from: usize) {
        let batch: Vec<(u64, &[f32])> =
            rows.iter().enumerate().map(|(i, v)| ((from + i) as u64, &v[..])).collect();
        w.write_many(&batch).unwrap();
    }

    fn all(n: usize) -> Vec<u64> {
        let mut bits = vec![u64::MAX; n / 64];
        bits.push((1u64 << (n % 64)) - 1);
        bits
    }

    fn opts(strategy: Strategy, threads: usize) -> SearchOptions {
        SearchOptions {
            threads: Some(threads),
            strategy,
        }
    }

    fn key(hits: &[SearchResult]) -> Vec<(u32, u32)> {
        hits.iter().map(|h| (h.id.0, h.score.to_bits())).collect()
    }

    /// Every kind of data × filter × `k` × thread count gives the exhaustive
    /// scan's answer, bit for bit.
    #[test]
    fn the_one_bit_search_returns_exactly_what_the_exhaustive_scan_does() {
        let dir = tempfile::tempdir().unwrap();
        std::thread::scope(|s| {
            for kind in 0..KINDS {
                let dir = &dir;
                s.spawn(move || check_kind(dir, kind));
            }
        });
    }

    fn check_kind(dir: &tempfile::TempDir, kind: usize) {
        for (case, &d) in [64usize, 100, 257].iter().enumerate() {
            let mut r = Rng::from_seed((kind * 10 + case) as u64);
            // Whole chunks, and a tail without codes.
            let n = 2 * CHUNK_ROWS + [0, 1, 500][(kind + case) % 3];
            let data = rows(kind, n, d, &mut r);
            let (_w, reader) = index(dir, &data, n);
            // Coded against one snapshot, searched with others: a later one
            // has lost rows, and gained rows that got no code.
            let coded: Vec<u64> = (0..n / 64 + 1).map(|_| r.next() | r.next() | r.next()).collect();
            reader.extend_sketch(&coded, &|| false);
            assert_eq!(reader.sketch_size().0, 2 * CHUNK_ROWS);
            assert_eq!(reader.sketch_missing(), 0);

            let live: Vec<u64> = (0..n / 64 + 1).map(|_| r.next()).collect();
            let short = &live[..n / 128]; // rows past its end are not live
            let third: RoaringBitmap = (0..n as u32).filter(|i| i % 3 != 1).collect();
            let few: RoaringBitmap = (0..n as u32).filter(|i| i % 301 == 7).collect();
            let none = RoaringBitmap::new();
            let filters: [(Option<&[u64]>, Option<&RoaringBitmap>); 7] = [
                (None, None),
                (Some(&live), None),
                (Some(short), None),
                (None, Some(&third)),
                (Some(&live), Some(&third)),
                (Some(&live), Some(&few)),
                (Some(&live), Some(&none)),
            ];
            let queries = [
                noise(d, &mut r),
                data[7].clone(),
                data[n - 1].iter().map(|v| -v).collect(),
                vec![0.0; d],
                noise(d, &mut r).iter().map(|v| v * 1e8).collect(),
                (0..d).map(|j| if j == 3 { 40.0 } else { unit(&mut r) }).collect(),
            ];
            for (q, query) in queries.iter().enumerate() {
                for (f, &(l, a)) in filters.iter().enumerate() {
                    for k in [1usize, 10, 300, usize::MAX] {
                        let run = |strategy, threads| {
                            reader.search_with(query, k, l, a, &opts(strategy, threads)).unwrap()
                        };
                        let want = key(&run(Strategy::Exhaustive, 1).0);
                        for (strategy, threads) in
                            [(Strategy::Sketched, 1), (Strategy::Sketched, 5), (Strategy::Auto, 2)]
                        {
                            let (got, stats) = run(strategy, threads);
                            assert!(
                                key(&got) == want,
                                "kind={kind} d={d} q={q} filter={f} k={k} threads={threads} {strategy:?}"
                            );
                            let bounded = crate::index::quant::norm(query).is_some();
                            if strategy == Strategy::Sketched && bounded {
                                assert!(stats.sketched, "the 1-bit search must really have run");
                            }
                        }
                        assert!(!run(Strategy::Strict, 1).1.sketched, "strict never uses it");
                    }
                }
            }
        }
    }

    /// On data like embeddings it rules out nearly everything; on data it
    /// cannot help with, `Auto` declines it.
    #[test]
    fn it_looks_at_few_rows_and_declines_hopeless_data() {
        let dir = tempfile::tempdir().unwrap();
        let mut r = Rng::from_seed(3);
        let (n, d) = (8 * CHUNK_ROWS, 256);
        let data = rows(1, n, d, &mut r);
        let (_w, reader) = index(&dir, &data, n);
        reader.extend_sketch(&all(n), &|| false);
        let query: Vec<f32> = data[5].iter().map(|v| v + 0.1 * unit(&mut r)).collect();
        let (_, stats) = reader.search_with(&query, 10, None, None, &opts(Strategy::Auto, 2)).unwrap();
        assert!(stats.sketched, "{stats:?}");
        assert!(stats.looked * 5 < n, "{stats:?}");
        assert!(stats.rescored <= stats.refined && stats.refined <= stats.looked, "{stats:?}");

        let same = rows(4, n, d, &mut r);
        let (_w, reader) = index(&dir, &same, n);
        reader.extend_sketch(&all(n), &|| false);
        let (_, stats) = reader.search_with(&query, 10, None, None, &opts(Strategy::Auto, 2)).unwrap();
        assert!(!stats.sketched, "identical rows cannot be told apart: {stats:?}");
    }

    /// The tests above would notice a bound that is too tight: with the
    /// allowed chance of a wrong answer turned up, wrong answers appear, and
    /// no more often than that chance.
    #[test]
    fn a_looser_setting_gives_wrong_answers_at_most_as_often_as_allowed() {
        let dir = tempfile::tempdir().unwrap();
        let mut r = Rng::from_seed(21);
        let (n, d, k) = (CHUNK_ROWS, 64, 10);
        let data = rows(0, n, d, &mut r);
        let (_w, reader) = index(&dir, &data, n);
        let inner = reader.inner_for_tests();
        let filter = Filter { live: None, allowed: None };
        // (allowed chance, wrong answers in 1,500 searches)
        let mut wrong = [(9.0f64, 0usize), (0.5, 0), (0.02, 0)];
        let (rotations, queries) = (30, 50);
        for _ in 0..rotations {
            reader.clear_sketch();
            reader.extend_sketch(&all(n), &|| false); // a new rotation
            for _ in 0..queries {
                let q = noise(d, &mut r);
                let want = key(&reader.search_with(&q, k, None, None, &opts(Strategy::Exhaustive, 1)).unwrap().0);
                for (chance, wrong) in &mut wrong {
                    let p = prepare_at(inner, &q, k, n, *chance).unwrap();
                    let s = sample(inner, &q, &p, k, &filter, n);
                    let qc = QueryCodes::new(&q, inner.centers()).unwrap();
                    let search = Search::new(&q, qc, p, &s, k, Rows::default(), n);
                    let (hits, _) = run(inner, search, Some(1)).unwrap().unwrap();
                    let got: Vec<(u32, u32)> = hits.iter().map(|h| (h.id, h.score.to_bits())).collect();
                    *wrong += usize::from(got != want);
                }
            }
        }
        let n = (rotations * queries) as f64;
        assert!(wrong[0].1 > 20, "a bound this tight must show: {wrong:?}");
        for (chance, wrong) in &wrong[1..] {
            let allowed = chance * n;
            assert!(*wrong as f64 <= allowed + 4.0 * allowed.sqrt(), "chance {chance}: {wrong} wrong");
        }
    }

    #[test]
    fn a_sketch_grows_is_rebuilt_and_stops_when_told() {
        let dir = tempfile::tempdir().unwrap();
        let mut r = Rng::from_seed(5);
        let data = rows(1, 20 * CHUNK_ROWS, 64, &mut r);
        let (mut w, reader) = index(&dir, &data[..CHUNK_ROWS - 1], data.len());
        assert_eq!(reader.sketch_missing(), 0, "no whole chunk yet");
        reader.extend_sketch(&all(data.len()), &|| false);
        assert_eq!(reader.sketch_size(), (0, 0));

        write(&mut w, &data[CHUNK_ROWS - 1..2 * CHUNK_ROWS], CHUNK_ROWS - 1);
        assert_eq!(reader.sketch_missing(), 2 * CHUNK_ROWS);
        reader.extend_sketch(&all(data.len()), &|| true);
        assert_eq!(reader.sketch_size().0, 0, "told to stop at once");
        reader.extend_sketch(&all(data.len()), &|| false);
        assert_eq!(reader.sketch_size().0, 2 * CHUNK_ROWS);
        let first = reader.inner_for_tests().sketch().get().unwrap();

        // Growth keeps the chunks there are; enough of it starts over.
        write(&mut w, &data[2 * CHUNK_ROWS..3 * CHUNK_ROWS], 2 * CHUNK_ROWS);
        reader.extend_sketch(&all(data.len()), &|| false);
        let second = reader.inner_for_tests().sketch().get().unwrap();
        assert_eq!(second.rows(), 3 * CHUNK_ROWS);
        assert!(Arc::ptr_eq(&first.chunks[0], &second.chunks[0]));
        write(&mut w, &data[3 * CHUNK_ROWS..], 3 * CHUNK_ROWS);
        assert_eq!(reader.sketch_missing(), 17 * CHUNK_ROWS, "20 chunks is not yet 16 times 2");
        reader.extend_sketch(&all(data.len()), &|| false);
        let third = reader.inner_for_tests().sketch().get().unwrap();
        assert!(Arc::ptr_eq(&first.chunks[0], &third.chunks[0]));

        // As if the center had been picked at a sixteenth of the size.
        let young = Sketch {
            frame: Arc::clone(&third.frame),
            chunks: third.chunks.clone(),
            born: data.len() / REGROW,
        };
        reader.inner_for_tests().sketch().set(Some(Arc::new(young)));
        assert_eq!(reader.sketch_missing(), data.len());
        reader.extend_sketch(&all(data.len()), &|| false);
        let fourth = reader.inner_for_tests().sketch().get().unwrap();
        assert_eq!((fourth.rows(), fourth.born), (data.len(), data.len()));
        assert!(!Arc::ptr_eq(&third.chunks[0], &fourth.chunks[0]));
        assert!(Arc::ptr_eq(third.frame.rotation(), fourth.frame.rotation()));
    }

    /// A stop in the middle of a build leaves only whole, correct chunks.
    #[test]
    fn a_build_stopped_anywhere_leaves_a_usable_sketch() {
        let dir = tempfile::tempdir().unwrap();
        let mut r = Rng::from_seed(6);
        let n = 3 * CHUNK_ROWS + 9;
        let data = rows(1, n, 64, &mut r);
        let (_w, reader) = index(&dir, &data, n);
        let q = noise(64, &mut r);
        let run = |s| key(&reader.search_with(&q, 10, None, None, &opts(s, 2)).unwrap().0);
        let want = run(Strategy::Exhaustive);
        for after in [0usize, 1, 2, 5, 1000, CHUNK_ROWS + 3, 2 * CHUNK_ROWS, 3 * CHUNK_ROWS] {
            reader.clear_sketch();
            let asked = AtomicUsize::new(0);
            reader.extend_sketch(&all(n), &|| asked.fetch_add(1, Ordering::Relaxed) >= after);
            assert_eq!(run(Strategy::Sketched), want, "stopped after {after}");
            // Rows it did not get to would stay without a code for good.
            assert_eq!(reader.sketch_size().0, 0, "stopped after {after}");
            reader.extend_sketch(&all(n), &|| false);
            assert_eq!(reader.sketch_size().0, 3 * CHUNK_ROWS);
            assert_eq!(run(Strategy::Sketched), want);
        }
    }

    #[test]
    fn dimensions_out_of_range_get_no_sketch() {
        let dir = tempfile::tempdir().unwrap();
        for d in [MIN_DIM - 1, MAX_DIM + 1] {
            let data = vec![vec![1.0f32; d]; CHUNK_ROWS];
            let (_w, reader) = index(&dir, &data, CHUNK_ROWS);
            assert_eq!(reader.sketch_missing(), 0);
            reader.extend_sketch(&all(CHUNK_ROWS), &|| false);
            assert_eq!(reader.sketch_size(), (0, 0));
            let (hits, stats) = reader
                .search_with(&vec![1.0; d], 3, None, None, &opts(Strategy::Sketched, 1))
                .unwrap();
            assert!(!stats.sketched);
            assert_eq!(hits[0].id, Ordinal(0));
        }
    }

    /// Writes, builds, drops and searches at the same time. Each search uses a
    /// snapshot of rows fully written before it, and must match the plain scan
    /// over that snapshot.
    #[test]
    fn searches_stay_right_while_rows_arrive_and_the_sketch_changes() {
        let dir = tempfile::tempdir().unwrap();
        let mut r = Rng::from_seed(8);
        let n = 12 * CHUNK_ROWS;
        let data = rows(1, n, 64, &mut r);
        let (mut w, reader) = index(&dir, &data[..CHUNK_ROWS], n);
        let written = AtomicUsize::new(CHUNK_ROWS);
        let done = AtomicBool::new(false);
        std::thread::scope(|s| {
            s.spawn(|| {
                for (i, some) in data[CHUNK_ROWS..].chunks(97).enumerate() {
                    let from = CHUNK_ROWS + i * 97;
                    write(&mut w, some, from);
                    written.store(from + some.len(), Ordering::Release);
                }
                done.store(true, Ordering::Release);
            });
            s.spawn(|| {
                let mut round = 0;
                while !done.load(Ordering::Acquire) {
                    reader.extend_sketch(&all(written.load(Ordering::Acquire)), &|| false);
                    round += 1;
                    if round % 5 == 0 {
                        reader.clear_sketch();
                    }
                }
            });
            for t in 0..3 {
                let (reader, written, done) = (reader.clone(), &written, &done);
                s.spawn(move || {
                    let mut r = Rng::from_seed(100 + t);
                    let mut last = false;
                    while !last {
                        last = done.load(Ordering::Acquire);
                        let live = all(written.load(Ordering::Acquire));
                        let q = noise(64, &mut r);
                        let run = |s| {
                            let hits = reader.search_with(&q, 10, Some(&live), None, &opts(s, 2));
                            key(&hits.unwrap().0)
                        };
                        assert_eq!(run(Strategy::Sketched), run(Strategy::Exhaustive));
                    }
                });
            }
        });
    }

    /// Searches with different filters, snapshots, `k`s and even different
    /// sketches share scans, and each still gets exactly its own answer.
    #[test]
    fn searches_that_share_a_scan_each_get_their_own_answer() {
        let dir = tempfile::tempdir().unwrap();
        let mut r = Rng::from_seed(77);
        let (n, d) = (24 * CHUNK_ROWS + 77, 64);
        let data = rows(1, n, d, &mut r);
        let (mut w, reader) = index(&dir, &data[..n / 2], n);
        reader.extend_sketch(&all(n / 2), &|| false);
        write(&mut w, &data[n / 2..], n / 2);
        let shared = AtomicUsize::new(0);
        let done = AtomicBool::new(false);
        std::thread::scope(|s| {
            // Grows the sketch under the searches, then replaces it, rotation
            // and all: searches of different sketches meet at the desk.
            s.spawn(|| {
                while !done.load(Ordering::Acquire) {
                    reader.extend_sketch(&all(n), &|| false);
                    std::thread::sleep(std::time::Duration::from_millis(3));
                    reader.clear_sketch();
                    reader.extend_sketch(&all(n / 2), &|| false);
                }
            });
            let handles: Vec<_> = (0..16u64)
                .map(|t| {
                    let (reader, shared) = (reader.clone(), &shared);
                    s.spawn(move || {
                        let mut r = Rng::from_seed(500 + t);
                        let live: Vec<u64> = (0..n / 64 + 1).map(|_| r.next() | r.next()).collect();
                        let allowed: RoaringBitmap = (0..n as u32).filter(|i| i % (t as u32 + 2) == 0).collect();
                        for i in 0..30usize {
                            let q = noise(d, &mut r);
                            let k = [1, 10, 200, usize::MAX][(i + t as usize) % 4];
                            let l = (i % 2 == 0).then_some(&live[..]);
                            let a = (i % 3 == 0).then_some(&allowed);
                            let run = |strategy, threads| {
                                let opts = SearchOptions { threads, strategy };
                                reader.search_with(&q, k, l, a, &opts).unwrap()
                            };
                            let (got, stats) = run(Strategy::Sketched, None);
                            assert_eq!(key(&got), key(&run(Strategy::Exhaustive, Some(1)).0), "t={t} i={i}");
                            shared.fetch_max(stats.shared, Ordering::Relaxed);
                        }
                    })
                })
                .collect();
            handles.into_iter().for_each(|h| h.join().unwrap());
            done.store(true, Ordering::Release);
        });
        assert!(shared.load(Ordering::Relaxed) > 1, "nobody ever shared");
        assert_eq!(Arc::strong_count(reader.inner_for_tests()), 2, "a helper still holds the index");
    }

    /// A search that is stopped leaves with the error, whether it is waiting,
    /// being scanned for, or leading; the others on board are served.
    #[test]
    fn stopping_one_search_does_not_disturb_those_it_shares_with() {
        use std::sync::atomic::AtomicU64;
        use std::time::{Duration, Instant};
        let dir = tempfile::tempdir().unwrap();
        let mut r = Rng::from_seed(78);
        let (n, d) = (16 * CHUNK_ROWS, 64);
        let data = rows(1, n, d, &mut r);
        let (_w, reader) = index(&dir, &data, n);
        reader.extend_sketch(&all(n), &|| false);
        let (stopped, served) = (AtomicUsize::new(0), AtomicUsize::new(0));
        std::thread::scope(|s| {
            for t in 0..16u64 {
                let (reader, stopped, served) = (reader.clone(), &stopped, &served);
                s.spawn(move || {
                    let mut r = Rng::from_seed(900 + t);
                    let generation = Arc::new(AtomicU64::new(0));
                    for i in 0..40 {
                        let q = noise(d, &mut r);
                        let run = |strategy| {
                            let opts = SearchOptions { threads: None, strategy };
                            reader.search_with(&q, 10, None, None, &opts)
                        };
                        // Odd callers have almost no time; some have none.
                        let deadline = (t % 2 == 1)
                            .then(|| Instant::now() + Duration::from_micros(r.next() % 1500 * (i % 4)));
                        let watch = Watch::start(&generation, deadline);
                        match crate::cancel::under(&watch, || run(Strategy::Sketched)) {
                            Ok((got, _)) => {
                                assert_eq!(key(&got), key(&run(Strategy::Exhaustive).unwrap().0));
                                served.fetch_add(1, Ordering::Relaxed);
                            }
                            Err(e) => {
                                assert_eq!(t % 2, 1, "{e}");
                                assert!(matches!(e, crate::Error::Interrupted { .. }), "{e}");
                                stopped.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                });
            }
        });
        assert!(stopped.load(Ordering::Relaxed) >= 80, "a quarter of the odd ones had no time at all");
        assert!(served.load(Ordering::Relaxed) >= 8 * 40);
    }

    /// One scan, put together by hand so that nothing depends on timing:
    /// searches that differ in every way two can. Every order of boarding, so
    /// each gets to be first, and next to each other one.
    #[test]
    fn one_scan_serves_searches_that_differ_in_everything() {
        let dir = tempfile::tempdir().unwrap();
        let mut r = Rng::from_seed(79);
        let (n, d) = (12 * CHUNK_ROWS + 300, 128);
        let data = rows(1, n, d, &mut r);
        let (mut w, reader) = index(&dir, &data[..4 * CHUNK_ROWS + 10], n);
        let inner = reader.inner_for_tests();
        reader.extend_sketch(&all(n), &|| false);
        let (short, few) = (inner.sketch().get().unwrap(), reader.len());
        write(&mut w, &data[few..], few);
        reader.extend_sketch(&all(n), &|| false);
        let long = inner.sketch().get().unwrap();
        assert!(short.chunks.len() < long.chunks.len());

        let bits: Arc<dyn AsRef<[u64]> + Send + Sync> =
            Arc::new((0..n / 64 + 1).map(|_| r.next()).collect::<Vec<u64>>());
        let odd: Arc<RoaringBitmap> = Arc::new((0..n as u32).filter(|i| i % 2 == 1).collect());
        // (k, rows in the index when it began, its sketch, its filters)
        let mut plans = vec![
            (1usize, few, &short, Rows::default()),
            (300, n, &long, Rows::default()),
            (10, n, &short, Rows { live: Some(Arc::clone(&bits)), allowed: None }),
            (40, n, &long, Rows { live: Some(bits), allowed: Some(odd) }),
            (5, few, &long, Rows::default()),
        ];
        for round in 0..2 * plans.len() {
            plans.rotate_left(1);
            if round == 5 {
                plans.reverse();
            }
            let mut wanted = Vec::new();
            let aboard: Vec<_> = plans
                .iter()
                .map(|(k, committed, sketch, rows)| {
                    let q = data[r.next() as usize % few].clone();
                    let filter = rows.filter();
                    let mut best = Best::new(*k, *committed);
                    for id in (0..*committed).filter(|&id| filter.admits(id)) {
                        best.offer(Hit { score: dot(&q, inner.row(id, *committed)), id: id as u32 });
                    }
                    wanted.push(best.into_sorted());
                    inner.sketch().set(Some(Arc::clone(sketch)));
                    let p = prepare(inner, &q, *k, *committed).unwrap();
                    let s = sample(inner, &q, &p, *k, &filter, *committed);
                    let qc = QueryCodes::new(&q, inner.centers()).unwrap();
                    Ticket::alone(Search::new(&q, qc, p, &s, *k, rows.clone(), *committed))
                })
                .collect();
            let found = scan(inner, &aboard, 1 + round % 3);
            for (i, ((got, stats), want)) in found.iter().zip(&wanted).enumerate() {
                assert_eq!(got, want, "round {round}, search {i}");
                assert_eq!(stats.shared, plans.len());
                // It has the codes of every chunk any of them has codes for.
                // Few results wanted: few rows looked at, unless it was scanned
                // without the codes of the later chunks.
                if plans[i].0 <= 10 {
                    assert!(stats.looked < n / 3, "round {round}, search {i}: {stats:?}");
                }
            }
        }

        // Another rotation, another meaning for every code: never together.
        let q = noise(d, &mut r);
        let ready = || {
            let p = prepare(inner, &q, 10, n).unwrap();
            let s = sample(inner, &q, &p, 10, &Filter { live: None, allowed: None }, n);
            Search::new(&q, QueryCodes::new(&q, inner.centers()).unwrap(), p, &s, 10, Rows::default(), n)
        };
        inner.sketch().set(Some(short));
        let a = ready();
        inner.sketch().set(Some(long));
        let b = ready();
        reader.clear_sketch();
        reader.extend_sketch(&all(n), &|| false);
        let c = ready();
        assert!(a.fits(&b) && b.fits(&a), "the same codes, and more");
        assert!(!a.fits(&c) && !c.fits(&b));
    }

    /// A search that began before the last rows arrived may find a sketch that
    /// already has them. They are not in its answer, or in its sample.
    #[test]
    fn a_sketch_newer_than_the_search_adds_no_rows() {
        let dir = tempfile::tempdir().unwrap();
        let mut r = Rng::from_seed(80);
        let (n, before) = (4 * CHUNK_ROWS, 2 * CHUNK_ROWS + 5);
        let data = rows(1, n, 64, &mut r);
        let (_w, reader) = index(&dir, &data, n);
        reader.extend_sketch(&all(n), &|| false);
        let inner = reader.inner_for_tests();
        let filter = Filter { live: None, allowed: None };
        for row in [n - 1, before, 3] {
            // The best match would be a row that is too new, but for the last.
            let q = &data[row];
            let p = prepare(inner, q, 5, before).unwrap();
            let s = sample(inner, q, &p, 5, &filter, before);
            let fifth = {
                let mut scores: Vec<f32> = data[..before].iter().map(|x| dot(q, x)).collect();
                scores.sort_by(|a, b| b.total_cmp(a));
                scores[4]
            };
            assert!(s.floor <= fifth, "a floor {} no five of its rows reach", s.floor);
        }
    }
}
