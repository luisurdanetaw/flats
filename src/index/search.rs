//! Exact top-`k` search over one index, in two passes.
//!
//! This is the search small indexes and strict databases use, and the one the
//! faster 1-bit search (`index::one_bit`) falls back to; [`run`] picks.
//!
//! # The passes
//! 1. **Bound** (parallel, sequential reads): every admitted row's 4-bit codes
//!    give an interval `[lo, hi]` its `f32` score cannot leave (see
//!    `index::quant`). Each thread keeps its `k` best LOWER bounds — the
//!    "seeds" — and every row whose UPPER bound still reaches the `k`-th of
//!    those, the threshold rising as the scan goes.
//! 2. **Re-score** (point reads): the seeds' exact scores fix a threshold `T`
//!    that `k` rows are known to reach. Each row with `hi >= T` is bounded
//!    again, tighter, with its refinement codes (a few hundred bytes); only
//!    the rows that still reach `T` are re-scored from their `f32` vectors,
//!    and the best `k` of those are the answer.
//!
//! # Why it is exact
//! Every seed has `score >= lo >= ` the running threshold, so `T` (the
//! lowest seed score) is reached by `k` rows that are all re-scored. Any row
//! left out had an upper bound (from either tier) below a running threshold
//! (which never exceeds `T`) or below `T` itself — so its score is strictly
//! below `T`, and it cannot be in the top `k`. The re-scored scores are the very numbers the exhaustive scan
//! ranks by ([`dot`]), and ties break the same way (the lower ordinal wins),
//! so the two return the same rows, in the same order.
//!
//! How much pass 2 reads depends on the data (how many rows score within the
//! bound's width of the `k`-th best), never whether the answer is right.
//!
//! # When the codes do not pay
//! On some data the bounds rule out almost nothing: near-duplicate rows, or
//! rows whose largest coordinates stretch the 4-bit scale and are not shared
//! (shared ones are subtracted first; see `index::quant`, "Centers"). Two passes then cost MORE than one, so
//! [`Strategy::Auto`] first tries the bounds on a small sample of rows and
//! runs the exhaustive scan when they look too weak ([`codes_pay`]).

use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;
use std::sync::{Arc, OnceLock};

use roaring::RoaringBitmap;

use super::index::{FlatIndexInner, Ordinal, SearchResult};
use super::one_bit;
use super::quant::QueryCodes;
use super::sketch::{CHUNK_BLOCKS, CHUNK_ROWS};
use crate::error::Result;
use crate::simd::dot;

/// How a search runs. The default is what the engine uses.
#[derive(Debug, Clone, Copy, Default)]
pub struct SearchOptions {
    /// Worker threads; `None` picks from the row count and the host, and lets
    /// a 1-bit search share its scan with others.
    pub threads: Option<usize>,
    /// Which algorithm; see [`Strategy`].
    pub strategy: Strategy,
}

/// The search algorithm. Every strategy returns the same answer: always, for
/// `Strict`, `Exhaustive` and `Quantized`; and for the 1-bit search except
/// with a chance of at most one in a trillion per search (`index::one_bit`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Strategy {
    /// The 1-bit search when the index has a sketch and a sample says it will
    /// rule enough out, else as `Strict`.
    #[default]
    Auto,
    /// Two passes when the query can be quantized and a sample of the rows
    /// says the codes will rule enough out, else exhaustive.
    Strict,
    /// The 1-bit search, if the index has a sketch and the query can be
    /// bounded; else as `Quantized`.
    Sketched,
    /// Score every admitted row from its `f32` vector.
    Exhaustive,
    /// The two-pass search (falls back to exhaustive for a query it cannot
    /// quantize: a non-finite coordinate or an extreme norm).
    Quantized,
}

/// What a search did, for benchmarks and tests.
#[derive(Debug, Clone, Copy, Default)]
pub struct SearchStats {
    /// Threads used by the scan.
    pub threads: usize,
    /// Whether the codes were used, by the two-pass or the 1-bit search.
    pub quantized: bool,
    /// Whether the 1-bit search ran.
    pub sketched: bool,
    /// Searches that shared the scan, this one included (1-bit search only).
    pub shared: usize,
    /// Rows the 1-bit codes could not rule out (1-bit search only).
    pub looked: usize,
    /// Rows bounded again with their refinement codes.
    pub refined: usize,
    /// Rows scored from their `f32` vectors (every admitted row, for the
    /// exhaustive scan).
    pub rescored: usize,
    /// Time in the first pass (the whole scan, for the exhaustive one).
    pub bound_time: std::time::Duration,
    /// Time fixing the threshold and re-scoring (two passes only).
    pub rescore_time: std::time::Duration,
}

/// Which rows a search may return: the liveness snapshot and the prefilter.
/// See `Reader::search_filtered` for their meaning.
pub(super) struct Filter<'a> {
    pub live: Option<&'a [u64]>,
    pub allowed: Option<&'a RoaringBitmap>,
}

impl Filter<'_> {
    #[inline]
    pub(super) fn admits(&self, id: usize) -> bool {
        if let Some(live) = self.live
            && live.get(id / 64).is_none_or(|w| w >> (id % 64) & 1 == 0)
        {
            return false;
        }
        if let Some(allowed) = self.allowed
            && !allowed.contains(id as u32)
        {
            return false;
        }
        true
    }

    /// [`admits`](Self::admits) for the `CHUNK_ROWS` rows from `first` (a
    /// multiple of that), a word per 64, none at or past `committed`.
    pub(super) fn chunk(&self, first: usize, committed: usize) -> [u64; CHUNK_BLOCKS] {
        let mut words = [0u64; CHUNK_BLOCKS];
        let end = (first + CHUNK_ROWS).min(committed);
        match self.allowed {
            Some(allowed) => {
                // Ordinals are u32, so `end` is at most 2^32: inclusive.
                if first < end {
                    for id in allowed.range(first as u32..=(end - 1) as u32) {
                        let at = id as usize - first;
                        words[at / 64] |= 1 << (at % 64);
                    }
                }
            }
            None => {
                for (i, w) in words.iter_mut().enumerate() {
                    let at = first + i * 64;
                    *w = match end.saturating_sub(at) {
                        0 => 0,
                        n if n >= 64 => u64::MAX,
                        n => (1 << n) - 1,
                    };
                }
            }
        }
        if let Some(live) = self.live {
            for (i, w) in words.iter_mut().enumerate() {
                *w &= live.get(first / 64 + i).copied().unwrap_or(0);
            }
        }
        words
    }
}

/// Below this many rows per thread, another thread costs more than it saves.
const ROWS_PER_THREAD: usize = 1 << 16;
/// Upper bound on threads for one search, whatever the host.
const MAX_THREADS: usize = 8;
/// Rows sampled to predict whether two passes pay: one in this many...
const SAMPLE_EVERY: usize = 128;
/// ...up to this many. An index too small to give `MIN_SAMPLE` is not sampled.
const MAX_SAMPLE: usize = 256;
const MIN_SAMPLE: usize = 128;
/// Predicted cost per row, relative to scoring its `f32` vector: bounding it
/// in pass 1, and bounding it again in pass 2. Fitted to `benches/search_file`
/// and `tests/perf_probe`; they steer speed only, never the answer.
const BOUND_COST: f64 = 0.2;
const REFINE_COST: f64 = 0.8;
/// Candidates above which pass 2 also fans out.
const RESCORE_PER_THREAD: usize = 1 << 10;

pub(super) fn host_threads() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(MAX_THREADS)
    })
}

fn plan_threads(requested: Option<usize>, rows: usize) -> usize {
    match requested {
        Some(t) => t.max(1),
        None => host_threads().min(rows.div_ceil(ROWS_PER_THREAD)).max(1),
    }
}

/// Run the search; `query` and `k` are already validated. `rows` is `filter`
/// in a form other threads can hold, asked for only if it is needed.
pub(super) fn run(
    inner: &Arc<FlatIndexInner>,
    query: &[f32],
    k: usize,
    filter: &Filter<'_>,
    rows: impl FnOnce() -> one_bit::Rows,
    opts: &SearchOptions,
) -> Result<(Vec<SearchResult>, SearchStats)> {
    // ONE Acquire load: every row below it is addressable for the whole search.
    let committed = inner.count();
    let threads = plan_threads(opts.threads, committed);
    let qc = match opts.strategy {
        Strategy::Exhaustive => None,
        _ => QueryCodes::new(query, inner.centers()),
    };
    let sketch = if let (Some(_), Strategy::Auto | Strategy::Sketched) = (&qc, opts.strategy) {
        one_bit::prepare(inner, query, k, committed)
            .map(|p| {
                let sample = one_bit::sample(inner, query, &p, k, filter, committed);
                (p, sample)
            })
            .filter(|(_, sample)| sample.pays || opts.strategy == Strategy::Sketched)
    } else {
        None
    };
    let qc = match (qc, sketch) {
        (Some(qc), Some((p, sample))) => {
            let search = one_bit::Search::new(query, qc, p, &sample, k, rows(), committed);
            if let Some((hits, stats)) = one_bit::run(inner, search, opts.threads)? {
                return Ok((results(hits), stats));
            }
            // The scan it shared failed in someone else's thread. Theirs to
            // report; this search goes the other way instead.
            QueryCodes::new(query, inner.centers())
        }
        (qc, _) => qc,
    };
    let two_passes = |qc: &QueryCodes| match opts.strategy {
        Strategy::Auto | Strategy::Strict => codes_pay(inner, query, qc, k, filter, committed),
        _ => true,
    };
    let (hits, stats) = match qc.filter(two_passes) {
        Some(qc) => two_pass(inner, query, &qc, k, filter, committed, threads)?,
        None => exhaustive(inner, query, k, filter, committed, threads)?,
    };
    Ok((results(hits), stats))
}

fn results(hits: Vec<Hit>) -> Vec<SearchResult> {
    hits.into_iter()
        .map(|h| SearchResult {
            id: Ordinal(h.id),
            score: h.score,
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Ranking
// ---------------------------------------------------------------------------

/// A scored row. Greater is better: the higher score, then the LOWER ordinal
/// — the row the old single-threaded scan kept on a tie, since it only
/// replaced its worst entry on a strictly greater score.
#[derive(Debug, Clone, Copy)]
pub(super) struct Hit {
    pub(super) score: f32,
    pub(super) id: u32,
}

impl Ord for Hit {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.id.cmp(&self.id))
    }
}
impl PartialOrd for Hit {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl PartialEq for Hit {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Hit {}

/// A lower bound on a row's score, ordered like [`Hit`].
#[derive(Debug, Clone, Copy)]
struct Low {
    lower: f64,
    id: u32,
}

impl Ord for Low {
    fn cmp(&self, other: &Self) -> Ordering {
        self.lower
            .total_cmp(&other.lower)
            .then_with(|| other.id.cmp(&self.id))
    }
}
impl PartialOrd for Low {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl PartialEq for Low {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Low {}

/// The `k` greatest items seen.
pub(super) struct Best<T: Ord> {
    k: usize,
    heap: BinaryHeap<Reverse<T>>,
}

impl<T: Ord + Copy> Best<T> {
    pub(super) fn new(k: usize, rows: usize) -> Self {
        // `k` is a user operand that can be i64::MAX: reserve for the smaller
        // of it and the rows that exist (see `Reader::search_filtered`).
        Best {
            k,
            heap: BinaryHeap::with_capacity(k.min(rows).min(1 << 16)),
        }
    }

    pub(super) fn offer(&mut self, item: T) {
        if self.heap.len() < self.k {
            self.heap.push(Reverse(item));
        } else if let Some(Reverse(worst)) = self.heap.peek()
            && item > *worst
        {
            self.heap.pop();
            self.heap.push(Reverse(item));
        }
    }

    /// The `k`-th greatest, once there are `k`.
    pub(super) fn floor(&self) -> Option<T> {
        if self.heap.len() < self.k {
            return None;
        }
        self.heap.peek().map(|Reverse(w)| *w)
    }

    fn absorb(&mut self, other: Best<T>) {
        for Reverse(item) in other.heap {
            self.offer(item);
        }
    }

    /// Greatest first.
    pub(super) fn into_sorted(self) -> Vec<T> {
        let mut v: Vec<T> = self.heap.into_iter().map(|Reverse(x)| x).collect();
        v.sort_unstable_by(|a, b| b.cmp(a));
        v
    }
}

// ---------------------------------------------------------------------------
// Fan-out
// ---------------------------------------------------------------------------

/// Split `0..n` into up to `threads` contiguous ranges and run `work` on each,
/// the first on this thread. Results come back in range order. Workers run
/// under this thread's statement watch, so an interrupt or a timeout stops
/// them too; a worker that cannot be spawned runs here instead. A panic in a
/// worker is re-raised here, as if the work had run on this thread.
pub(super) fn fan_out<T, F>(threads: usize, n: usize, work: F) -> Result<Vec<T>>
where
    T: Send,
    F: Fn(usize, usize) -> Result<T> + Sync,
{
    let threads = threads.clamp(1, n.max(1));
    if threads == 1 {
        return Ok(vec![work(0, n)?]);
    }
    let chunk = n.div_ceil(threads);
    let ranges: Vec<(usize, usize)> = (0..threads)
        .map(|t| (t * chunk, ((t + 1) * chunk).min(n)))
        .filter(|(a, b)| a < b)
        .collect();
    let watch = crate::cancel::current();
    let work = &work;
    std::thread::scope(|s| {
        let spawned: Vec<_> = ranges[1..]
            .iter()
            .map(|&(a, b)| {
                let watch = watch.clone();
                let handle = std::thread::Builder::new()
                    .name("flats-search".into())
                    .spawn_scoped(s, move || match &watch {
                        Some(w) => crate::cancel::under(w, || work(a, b)),
                        None => work(a, b),
                    });
                (a, b, handle.ok())
            })
            .collect();
        let mut out = Vec::with_capacity(ranges.len());
        out.push(work(ranges[0].0, ranges[0].1));
        for (a, b, handle) in spawned {
            out.push(match handle {
                Some(h) => match h.join() {
                    Ok(r) => r,
                    Err(panic) => std::panic::resume_unwind(panic),
                },
                None => work(a, b),
            });
        }
        out.into_iter().collect()
    })
}

/// Whether to check for an interrupt before position `i` of a range from `a`.
#[inline]
fn check_due(i: usize, a: usize) -> bool {
    (i - a).is_multiple_of(crate::cancel::KERNEL_CHECK_EVERY)
}

// ---------------------------------------------------------------------------
// Exhaustive scan
// ---------------------------------------------------------------------------

fn exhaustive(
    inner: &FlatIndexInner,
    query: &[f32],
    k: usize,
    filter: &Filter<'_>,
    committed: usize,
    threads: usize,
) -> Result<(Vec<Hit>, SearchStats)> {
    let started = std::time::Instant::now();
    let parts = fan_out(threads, committed, |a, b| {
        let mut best = Best::new(k, b - a);
        let mut scored = 0usize;
        for id in a..b {
            // A long scan can be stopped — `Db::interrupt` or a statement
            // timeout — between blocks of rows, including before the first.
            if check_due(id, a) {
                crate::cancel::check()?;
            }
            // Filters first: a row the snapshot or the prefilter does not
            // admit is never read (and may still be mid-write).
            if !filter.admits(id) {
                continue;
            }
            scored += 1;
            best.offer(Hit {
                score: dot(query, inner.row(id, committed)),
                id: id as u32,
            });
        }
        Ok((best, scored))
    })?;
    let mut best = Best::new(k, committed);
    let mut rescored = 0;
    for (part, scored) in parts {
        best.absorb(part);
        rescored += scored;
    }
    let stats = SearchStats {
        threads,
        quantized: false,
        sketched: false,
        shared: 0,
        looked: 0,
        refined: 0,
        rescored,
        bound_time: started.elapsed(),
        rescore_time: std::time::Duration::ZERO,
    };
    Ok((best.into_sorted(), stats))
}

// ---------------------------------------------------------------------------
// Two passes
// ---------------------------------------------------------------------------

/// Predict, from evenly spaced rows, whether two passes beat the exhaustive
/// scan. The sample's own `k`-th best (scaled to its size) stands in for the
/// real threshold; it is usually lower, so this errs towards the exhaustive
/// scan. Too few admitted rows to judge by: assume two passes pay.
fn codes_pay(
    inner: &FlatIndexInner,
    query: &[f32],
    qc: &QueryCodes,
    k: usize,
    filter: &Filter<'_>,
    committed: usize,
) -> bool {
    let want = (committed / SAMPLE_EVERY).min(MAX_SAMPLE);
    if want < MIN_SAMPLE {
        return true;
    }
    let mut scores = Vec::with_capacity(want);
    let mut uppers = Vec::with_capacity(want);
    for i in 0..want {
        // Spread over the whole index: `want <= committed`, so ids are distinct.
        let id = (i as u64 * committed as u64 / want as u64) as usize;
        if !filter.admits(id) {
            continue;
        }
        let params = inner.params(id, committed);
        scores.push(dot(query, inner.row(id, committed)));
        uppers.push(if params.bounded() {
            let d = qc.dot(inner.codes(id, committed));
            let d2 = qc.dot(inner.refine_codes(id, committed));
            let (_, first) = qc.bounds(params, d);
            let (_, second) = qc.refined_bounds(params, d, inner.refine_params(id, committed), d2);
            (first, second)
        } else {
            (f64::INFINITY, f64::INFINITY)
        });
    }
    let n = scores.len();
    if n < MIN_SAMPLE {
        return true;
    }
    scores.sort_unstable_by(|a, b| b.total_cmp(a));
    // `k` of `committed` rows is this many of `n`; u128 because `k` can be
    // i64::MAX.
    let rank = (k as u128 * n as u128 / committed as u128).clamp(1, n as u128) as usize;
    let threshold = f64::from(scores[rank - 1]);
    let refined = uppers.iter().filter(|u| u.0 >= threshold).count() as f64 / n as f64;
    let rescored = uppers
        .iter()
        .filter(|u| u.0 >= threshold && u.1 >= threshold)
        .count() as f64
        / n as f64;
    BOUND_COST + REFINE_COST * refined + rescored < 1.0
}

/// One thread's share of pass 1.
struct Bounded {
    /// The `k` best lower bounds in this range.
    seeds: Best<Low>,
    /// Every row not yet ruled out: ordinal, its first-tier dot (for the
    /// refined bound), and its upper bound.
    candidates: Vec<(u32, f64, f64)>,
}

fn bound_range(
    inner: &FlatIndexInner,
    qc: &QueryCodes,
    k: usize,
    filter: &Filter<'_>,
    committed: usize,
    a: usize,
    b: usize,
) -> Result<Bounded> {
    let mut seeds = Best::new(k, b - a);
    let mut candidates: Vec<(u32, f64, f64)> = Vec::new();
    let mut prune_at = 4096usize;
    for id in a..b {
        if check_due(id, a) {
            crate::cancel::check()?;
        }
        if !filter.admits(id) {
            continue;
        }
        let params = inner.params(id, committed);
        let d = if params.bounded() {
            qc.dot(inner.codes(id, committed))
        } else {
            0.0 // unbounded: `bounds` ignores it
        };
        let (lo, hi) = qc.bounds(params, d);
        if lo > f64::NEG_INFINITY {
            seeds.offer(Low {
                lower: lo,
                id: id as u32,
            });
        }
        // `floor` only rises; a row whose upper bound is below it now is below
        // the final threshold too.
        let floor = seeds.floor().map_or(f64::NEG_INFINITY, |s| s.lower);
        if hi >= floor {
            candidates.push((id as u32, d, hi));
            if candidates.len() >= prune_at {
                candidates.retain(|&(_, _, hi)| hi >= floor);
                prune_at = (2 * candidates.len()).max(4096);
            }
        }
    }
    Ok(Bounded { seeds, candidates })
}

fn two_pass(
    inner: &FlatIndexInner,
    query: &[f32],
    qc: &QueryCodes,
    k: usize,
    filter: &Filter<'_>,
    committed: usize,
    threads: usize,
) -> Result<(Vec<Hit>, SearchStats)> {
    let started = std::time::Instant::now();
    let parts = fan_out(threads, committed, |a, b| {
        bound_range(inner, qc, k, filter, committed, a, b)
    })?;
    let bound_time = started.elapsed();

    // The global seeds: the `k` best lower bounds overall (each is among its
    // own range's `k` best). Their exact scores fix the threshold.
    let mut seeds = Best::new(k, committed);
    let mut candidates = Vec::new();
    for part in parts {
        seeds.absorb(part.seeds);
        candidates.push(part.candidates);
    }
    let seeds = seeds.into_sorted();
    let threshold = if seeds.len() < k {
        // Fewer than `k` bounded rows: nothing was ruled out, nothing may be.
        f64::NEG_INFINITY
    } else {
        seeds
            .iter()
            .map(|s| f64::from(dot(query, inner.row(s.id as usize, committed))))
            .fold(f64::INFINITY, f64::min)
    };
    let survivors: Vec<(u32, f64)> = candidates
        .into_iter()
        .flatten()
        .filter(|&(_, _, hi)| hi >= threshold)
        .map(|(id, d, _)| (id, d))
        .collect();

    let rescore_threads = threads.min(survivors.len().div_ceil(RESCORE_PER_THREAD)).max(1);
    let parts = fan_out(rescore_threads, survivors.len(), |a, b| {
        let mut best = Best::new(k, b - a);
        let mut rescored = 0usize;
        for (i, &(id, d)) in survivors[a..b].iter().enumerate() {
            if check_due(a + i, a) {
                crate::cancel::check()?;
            }
            let row = id as usize;
            let params = inner.params(row, committed);
            if params.bounded() {
                let refine = inner.refine_params(row, committed);
                let d2 = qc.dot(inner.refine_codes(row, committed));
                let (_, hi) = qc.refined_bounds(params, d, refine, d2);
                if hi < threshold {
                    continue;
                }
            }
            rescored += 1;
            best.offer(Hit {
                score: dot(query, inner.row(row, committed)),
                id,
            });
        }
        Ok((best, rescored))
    })?;
    let mut best = Best::new(k, survivors.len());
    let mut rescored = 0;
    for (part, n) in parts {
        best.absorb(part);
        rescored += n;
    }
    let stats = SearchStats {
        threads,
        quantized: true,
        sketched: false,
        shared: 0,
        looked: 0,
        refined: survivors.len(),
        rescored,
        bound_time,
        rescore_time: started.elapsed() - bound_time,
    };
    Ok((best.into_sorted(), stats))
}
