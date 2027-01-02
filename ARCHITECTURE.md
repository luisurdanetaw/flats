# ARCHITECTURE.md — How the gears move

This document explains the inner workings of the core modules — the flat index
(`src/index/index.rs`), the write-ahead log (`src/wal/wal.rs`), the metadata
layer (`src/metadata/`), and the engine that wires them together
(`src/engine/mod.rs`). SIMD is out of scope here; see `CLAUDE.md` §8.

For *scope, conventions, and on-disk byte layouts*, read `CLAUDE.md`. This file is
about the **runtime** — who owns what, which thread mutates which bytes, and why
the durability and concurrency properties hold.

## The shape of it

Per collection there are **three stores**, all keyed by the same ordinal:

- **`index/index.rs`** — the flat vector store. *Ordinal → vector.* One writer,
  many readers, no lock.
- **`metadata/index.rs`** — the metadata index. *(Column, value) → bitmap of
  ordinals* — answers WHERE.
- **`metadata/tuples.rs`** — the tuple store. *Ordinal → row values* — answers
  RETURNING.

Around them, two singletons:

- **`wal.rs`** — the durable log. One thread owns the file and *is* the writer.
- **`engine/mod.rs`** — wires everything together, owns the durability contract
  end-to-end, and keeps the **catalog** (which collections exist) durable in
  `catalog.snap`.

The whole design collapses to a single sentence:

> **Each collection's writers (all three) live on the WAL commit thread, and
> nothing else ever mutates an index.**

Everything below is a consequence of that.

On disk:

```text
<db dir>/
├── catalog.snap             which collections exist (id, dim, capacity, schema)
├── wal.log                  ONE log for all collections, records interleaved
└── collection-{id}/
    ├── vectors.idx          flat index (mmap)
    ├── metadata.snap        metadata index snapshot
    └── tuples.snap          tuple store snapshot
```

---

## 1. The flat index (`index.rs`)

### Layout

An mmap'd file (format v5): two header pages (slot A on page 0, slot B on
page 1), then the page-aligned `f32 * dim * capacity` vector region, then four
derived regions, each page-aligned and indexed by ordinal like the vectors, and
a few centers:

```text
vectors                f32 × dim                 per row   the data
codes                  4 bits × dim (128-dim blocks)         tier 1
row parameters         16 bytes                              tier 1 scale, ‖x − x̂‖, ‖x̂‖, flags (incl. which center)
refinement codes       4 bits × dim                          tier 2: codes of x − x̂
refinement parameters  16 bytes                              tier 2 scale, ‖x − x̂ − r̂‖, ‖x̂ + r̂‖
centers                f32 × dim + CRC           6 per file    averages rows are coded against
```

A vector's **ordinal is its position** — `vectors_offset + ordinal*dim*4` — not
an append counter. That positional identity is what makes replay idempotent
(see below). The codes are derived from the vector (and a center), written by
the same `write_at` before the row is published, so replay, compaction and
backup carry them along with no code of their own. A v3 file (vectors only) or
a v4 one (no centers) is upgraded in place at open.

**Centers.** Embeddings share a large common part, which says nothing about the
ranking but uses up a 4-bit code's precision. So rows are coded as `x − c`,
where `c` is the average of up to 1,024 rows, and a query adds `q·c` back. The
writer picks a center when the index reaches 256 rows, and a new one each time
it has grown 16-fold, for the rows that follow; each row records the one it
used, so nothing is ever re-coded. A center is flushed before a header counts
it, and carries a CRC. If it is unreadable, its rows are re-scored exactly.

### Search (`search.rs`, `quant.rs`)

This is the search small collections and strict databases use; the 1-bit pass
below goes in front of it on large ones. Still exact, still a pass over every admitted row — but over its 4-bit codes,
an eighth of the vector's bytes:

1. **Bound** (parallel over row ranges). An integer dot product of the row's
   codes with the `i8`-quantized query, plus the stored error norms, gives an
   interval the `f32` score provably cannot leave (Cauchy–Schwarz on both
   quantization errors, widened by the `f32` kernel's own rounding bound).
   Each thread keeps the `k` best lower bounds and every row whose upper bound
   still reaches the `k`-th of them.
2. **Re-score.** The `k` best lower bounds' exact scores give a threshold `T`
   that `k` rows reach. Survivors are bounded again with their refinement
   codes (~15× tighter); only rows still reaching `T` are scored from their
   `f32` vectors.

Any row left out has an upper bound below `T`, so it cannot be in the top `k`;
re-scored rows use the same `f32` kernel the exhaustive scan does, and ties go
to the lower ordinal, so the answer is identical to an exhaustive scan's, bit
for bit (`quantized_tests` pits them against each other). The data decides
only how many rows pass 2 reads, never what comes back. At 1M × 768 random
vectors: ~2% reach pass 2, ~40 are read as `f32`.

#### The 1-bit pass (`one_bit.rs`, `sketch.rs`)

Collections of 32,768 rows or more, with 64 to 4,096 dimensions, get a third,
coarser tier in front: 1 bit per dimension, a quarter of the 4-bit codes'
bytes. At one bit a worst-case bound rules out nothing, so this tier uses a
probabilistic one, with a chance of failure that is calculated rather than
hoped for. `sketch.rs` has the derivation; in short:

- Every vector (minus a center) is turned by one uniformly random rotation,
  and only the signs are kept. Whatever the data, the part of a row its signs
  miss then points in a random direction, and a random direction in hundreds of
  dimensions is nearly perpendicular to the query. How far off an estimate can
  be follows a known distribution.
- The query is rounded to 4 bits per dimension, up or down at random, so that
  rounding errors are independent and average out (Hoeffding).
- Each row's bound is set so that it is too low with probability at most
  `10⁻¹² / k`. Only the `k` rows that belong in the answer can make it wrong by
  being dropped, so a search misses a row with probability at most **10⁻¹²**,
  however many rows there are.

The threshold is always a score `k` rows were measured to reach, and what the
1-bit tier keeps goes through the 4-bit tiers and the `f32` kernel, so scores
and order are exact. `Db::set_strict_search(true)` turns the tier off, which
leaves only bounds that hold in every case.

**The codes live in memory only** (`dim / 8 + 12` bytes per row; 108 MB at
1M × 768, plus `4 × dim²` bytes for the rotation). There is no file format, no
recovery, and nothing here can damage a database. The `flats-sketcher` thread
builds them from the stored vectors once a search asks (about 10 s of a quarter
of a 16-thread CPU at 1M × 768); until then, and for the newest rows (fewer
than 1,024), searches use the 4-bit codes. They are built anew after an open
and after a compaction. The rotation comes from the operating system's
randomness and never leaves the process: the guarantee assumes nobody picks
rows or queries knowing it.

On data the tier cannot help with (a sample of 2,048 rows says so), the two
passes above run instead.

#### Shared scans (`desk.rs`, `crew.rs`)

Concurrent searches compete for memory bandwidth, and they all read the same
codes. So 1-bit searches of one index meet at its `Desk`, which works like
group commit: a search that finds nobody scanning starts at once; those that
arrive meanwhile queue, and when the scan ends the first of them leads the next
one for up to 32. Nobody waits for company.

- **What is shared** is the pass over the codes, with bounds computed for up to
  four searches side by side. Everything that decides an answer stays with its
  search: snapshot, filter, `k`, threshold, and failure probability (each
  search's bound of 10⁻¹² holds on its own).
- **Who may share:** only searches whose codes come from the same rotation. One
  that began just after a rebuild waits for the next scan.
- **Stopping:** each search checks its own interrupt and deadline, both in the
  queue and, per 1,024 rows, on board. A stopped search leaves; the others go
  on. A leader that leaves passes the lead on.
- **A panic** in a scan reaches the search that led it; the others run again by
  themselves with the 4-bit codes.

The `crew` is the process's pool of helper threads: started when needed, never
more than the hardware has, gone after five idle seconds. A helper holds the
index only while it works, so closing and compaction never wait for an idle
one. Strict and exhaustive searches still start their own threads.

#### When codes do not pay

On some data the bounds rule out almost nothing (near-duplicate rows, or
a few huge coordinates that differ from row to row), and two passes would cost
more than one. So a search first tries the bounds on up to 256 rows and
runs the plain exhaustive scan when they look too weak. Real embeddings can be
measured with `benches/search_file.rs`.

```text
page 0:  header slot A   (64 bytes used)
page 1:  header slot B   (64 bytes used)
page 2+: tombstone bitset (ceil(capacity/8) bytes)
page N:  vectors          (f32 * dim * capacity), page-aligned start
```

### SWMR — how it's lock-free and still sound

`FlatIndex::create`/`open` hand back a `(Writer, Reader)` pair over a shared
`Arc<FlatIndexInner>`. The `Writer` is **`!Clone`** — exactly one exists — so its
`&mut self` methods are *honestly* exclusive; no two writes can race because
there is only one writer, period. `Reader` is `Clone`, handed to any number of
query threads, and only ever takes `&self`.

The single synchronization point is the `AtomicU32` `count` (the high-water mark):

- **Writer** copies a vector into slot `ordinal`, *then*
  `count.fetch_max(ordinal+1, Release)`.
- **Reader** does `count.load(Acquire)` and scans only ordinals `< count`.

That Release/Acquire pair is the entire memory-safety argument
(`FlatIndexInner::committed_vectors`, and the `unsafe impl Send/Sync` SAFETY
block): a reader that *observes* a count also observes every byte written before
the store that published it. Writers only ever touch slots `>= count` — slots no
reader is allowed to look at yet — so there's no torn read and no `&mut`/`&`
aliasing on the vector region.

The inner keeps a raw `base` pointer (captured once from `as_mut_ptr()` with
write provenance) instead of `UnsafeCell<MmapMut>` precisely to avoid forming a
transient `&mut MmapMut` on each write that would alias readers' `&` — see the
module doc "Why a cached raw pointer."

**The one exception:** tombstones are in-place mutation *below* `count`, where a
reader genuinely can be looking. So that byte is touched *only* through
`AtomicU8` (`fetch_or`, Relaxed) — never a plain `&mut u8`. That keeps it
well-defined. The bit is an independent flag; the vector it refers to was already
published via `count`, so Relaxed is enough.

### Crash-safe checkpoint: double-buffered header

The watermark (`count`, `last_lsn`, `seq`) lives in *two* header slots on
separate pages. Checkpoint writes the **spare** slot, flushes it, then flips
which is active:

```text
begin_checkpoint → sync_data → stage_watermark → sync_header
```

On open, the slot with the highest valid `seq` (CRC-checked) wins. A torn header
flush therefore can't lose the watermark — you fall back to the previous slot.
The strict order matters: `sync_data` flushes the vector/tombstone pages
**before** the header that claims they're durable, so a crash mid-checkpoint
never advertises data that didn't land.

---

## 2. The WAL (`wal.rs`)

### One thread, one file

Every operation that touches the log — `Append`, `Truncate`, `Checkpoint` —
flows through one mpsc `Command` channel to a single `wal-commit` thread. That
thread is the *sole* file owner, so control ops are cleanly ordered against
append batches (handled only *between* batches, never interleaved — see
`pending_control` in the commit loop). It also owns the `IndexApplier` — and thus
the index `Writer`s — which is how the WAL upholds the index's single-writer
invariant "for free."

### The ordering invariant (the heart of it)

```text
assign LSN  →  write frame  →  FSYNC  →  apply  →  ACK
```

(`commit_batch`). Each step's placement is load-bearing:

- **fsync strictly before apply** keeps WAL ≥ index at all times. That's what
  makes recovery "replay the tail onto the index" correct — the log can never be
  behind what's in the index.
- **ack strictly after fsync** makes durability *honest*: the caller is told
  "durable" only once it actually is. The caller acks its own client only after
  `append` returns `Ok`.
- **Group commit**: the loop drains every queued record (up to
  `MAX_BATCH = 1024`), writes all their frames, and fsyncs **once** for the whole
  batch before acking any. fsync is the expensive part; batching it is the only
  path to real throughput. Never fsync per record.

Because apply happens on this same thread *after* fsync, "committed" and
"visible" coincide — read-your-writes works with no extra machinery.

### Frame format & recovery

Each frame: `[len u32][crc32 u32][lsn u64][payload]`, with the crc covering
`lsn || payload`. Recovery walks frames in order and **stops at the first short
read or bad CRC** — that torn tail was a write caught mid-fsync, never acked, so
discarding it is correct. Everything before it is the valid log. LSNs are 1-based
and gap-free; the counter resumes at `max(seen)+1`.

### Failure handling

If the frame buffer or fsync fails, `fail_batch` acks *every* waiter with the
error and reclaims the LSNs so the log stays gap-free. The writes did not commit,
so callers must not ack their clients — and they won't, since `append` returned
`Err`.

---

## 3. The engine (`engine/mod.rs`) — where checkpoint & recovery integrate

### Split ownership

Per collection: the three **read handles** (flat `Reader`, metadata `Reader`,
tuple `Reader`) + the config + an `AtomicU64` ordinal allocator go in the
`Catalog` (read path); the three **writers** travel together as
`CollectionWriters` inside the `IndexApplier` on the WAL thread. The catalog is
an `Arc<HashMap>`, read-only after open, cloned into the read path — it never
holds a writer.

### Write path (`insert`)

1. Validate `dim` **and the metadata row** (schema, types, NaN) **before
   logging** — a record that can't apply must never reach the durable WAL, or it
   would fail apply forever on every replay.
2. `alloc_ordinal()` — CAS loop on the allocator, assigning the ordinal *once*,
   on the logging side.
3. `wal.append(Record::Insert { collection, ordinal, vector, metadata })` —
   ONE record carries both the vector and the row; blocks until durable **and**
   applied to all three stores.

The record is **positional** ("write vector at ordinal N"), never "append next."
That's the idempotency key: `IndexApplier::apply` fans the record out to all
three writers (`write_at` / `insert_row` / `write_row`, all no-ops on
re-application), so replaying an already-applied record changes nothing.
Watermarks advance **last**, only after every store's write succeeded.

**The phantom-ordinal subtlety:** if the WAL append fails, the allocator already
burned that ordinal, leaving a zero-filled slot that a *later* successful insert
would pull into search range (surfacing with score 0). The fix: tombstone it in
memory via `Reader::tombstone_uncommitted` — a pure atomic bit-flip, *not* a WAL
`Delete` (nothing durable to replay). The known residual hole (transient failure
→ success → crash before checkpoint) is documented in-code as deferred.

### Checkpoint (`IndexApplier::checkpoint`)

The flusher thread pokes the WAL thread on a timer; the WAL thread runs
checkpoint *itself* (it owns the writers). Per collection, all three stores:
the flat index does `sync_data → stage_watermark → sync_header`, then the tuple
store and, LAST, the metadata index each write their serialize-and-rename
snapshot. Then the commit thread truncates the WAL — strictly after. The
metadata index goes last because the apply-time verdicts (is a key taken, was
a row retired) are read off it: it must never be ahead of the other stores, or
a crash mid-checkpoint makes replay judge a record against a later state
(`tests/failpoints.rs`). Ordering rule: **make the stores
durable before truncating the WAL.** Truncate-first-then-crash would throw away
records a store hadn't durably absorbed = data loss.

The truncation point is the **minimum** durable watermark across every store of
every collection, not the max. A frame at LSN L is redundant only once *every*
store that might own it is durable past L. If any one store's checkpoint fails,
the whole round errs and truncation is skipped — retried next tick.

Before syncing, every store is advanced to the commit thread's `last_applied`.
Every record at or below it has been fully processed for every collection, so
a store whose collection wasn't written since is exactly as caught up as the
busiest one. Without that, an idle collection's watermark stayed at its last
write (or 0) forever and the min pinned the whole log: unbounded WAL growth,
full replay on every open (`tests/wal_truncation.rs`).

### Recovery (`Db::open`)

Each store's persisted watermark says which prefix is already folded into it.
`skip_through` is the **min** across all stores of all collections — anything ≤
the slowest store's watermark is durable everywhere, so skipping it is always
safe; frames above it get replayed and idempotent apply absorbs any a faster
store already saw. The code is emphatic: **never use `max`** — that would skip
frames a lagging store still needs = silent loss. Recovery runs on the caller's
thread *before* the commit thread starts, so the stores are caught up before any
new write can race them. Then allocators are re-seeded from the post-recovery
high-water mark.

---

## 4. The metadata layer (`metadata/`) — two inverse access paths

### The mental map

The metadata index and the tuple store answer opposite questions about the same
rows, keyed by the same ordinal the flat index assigned:

| | question | shape | serves |
|---|---|---|---|
| **metadata index** (4a) | *which ordinals match?* | `(column, value) → RoaringBitmap` | `WHERE` |
| **tuple store** (4b) | *what values at ordinal N?* | `ordinal → Vec<Value>` | `RETURNING` |

Neither can cheaply answer the other's question — a posting list knows
membership, not the row; a row knows values, not the set. They never talk to
each other; the executor (a later phase) composes them:

```text
SEARCH TOP 5 NEAREST TO [q] WHERE a < 3 RETURNING title

1. metadata index   lookup_range(a, Lt, 3)   → bitmap {0,1,5}    WHO matches
2. flat index       dot-product scan ∩ bitmap → top-k ordinals    WHO is nearest
3. tuple store      get(ordinal, [title])     → values            WHAT to return
```

### Durability: the WAL is the database; the stores are caches of it

Neither store is durable by itself — both are plain in-memory structures behind
a mutex. Durability comes from one place: the insert's `Record::Insert` carries
the metadata row, and `apply` (post-fsync, on the WAL thread) fans it out to all
three stores. Both stores are **rebuildable projections of the WAL**: wipe
either one and replay reconstructs it.

Rebuildable *as long as the WAL still has the records* — and the WAL doesn't
keep them forever. Checkpoint (on the same WAL thread) makes all three stores
durable first, and only **then** truncates the log, up to the **minimum of the
watermarks it just persisted** (§3). That ordering is the whole contract: a
record leaves the WAL only after every store that needs it has it durably on
disk, so replay can always cover the gap between any store's snapshot and the
log's tail.

Snapshots (`metadata.snap`, `tuples.snap`) exist only to bound replay time.
Each is written by checkpoint as a whole-file serialize-and-rename
(tmp → fsync → atomic rename → dir fsync), stamped with the `last_lsn` it
reflects — a freshness stamp. On open: load snapshot, replay everything above
the min watermark.

Two properties make the min-watermark scheme sound:

- **Idempotent applies** — re-delivering a record a store already has is a
  no-op (bitmap set-insert, slot overwrite-with-same).
- **A lost store is rebuilt only when that provably loses nothing.** A
  snapshot that is missing or fails its checks comes up empty, and that is
  only correct if the WAL still holds every record the store ever applied.
  The proof is the collection's surviving stores: truncation never passes the
  lowest watermark of any store, so if every survivor is still at watermark 0
  (this generation was never checkpointed, i.e. the crash-before-first-
  checkpoint case) the store's 0 drags the min down and the full-tail replay
  refills it while the healthy stores absorb it idempotently. Any surviving
  watermark above 0 (a checkpoint, or a compaction flip, which renumbers
  rows) means the log may be cut past rows only the lost file held, so `open`
  **refuses** with `CorruptSnapshot`, naming the collection and file and
  touching nothing, the same posture as SQLite, Postgres, RocksDB and
  InnoDB. `Db::open_salvage` is the explicit way past it: both metadata
  stores reset, the damaged file is kept as `<name>.damaged`, and the
  collection's floor is set to the vector index's watermark, so exactly the
  records the log proves replay, none land on renumbered rows, and the LSN
  counter resumes above every checkpoint. The reset stores are written with
  that watermark, so later opens skip the same records. See
  `open_collection_with`.
- **A damaged vector header counts as evidence too.** Falling back to the older
  slot is how a torn header write is survived, and then no other store is
  further along. If one is, or if none survives to compare with, the older slot
  doesn't prove the collection was never checkpointed: `open` refuses, and
  salvage takes its floor from the surviving stores, or from the end of the log
  when there are none.

Same SWMR posture as the flat index: each store is a `!Clone` `Writer` (lives
in the applier) + cloneable `Reader`s, though internally it's a plain Mutex for
now — real lock-free SWMR is deferred until profiling demands it.

Two details worth remembering: **deletes are lazy** in the metadata index (only
the `live` bitmap is cleared; every lookup masks with `& live`, postings are
never scrubbed), and **NaN is rejected at the boundary** (`validate_row`) so
float keys can hold a total order.

---

## 5. The catalog — who exists

The catalog answers one bootstrap question: *which collections exist, and what
shape are they?* Without it, `Db::open` wouldn't know which `collection-N/`
dirs to open or which schema to validate inserts against.

- **On disk**: `catalog.snap` in the root — the list of `CollectionConfig`s
  (id, dim, capacity, schema). Written with the same atomic-rename dance as
  every other snapshot.
- **In memory**: the `Catalog` map built at open — read handles + config +
  allocator per collection (writers go to the applier, as always).

`Db::open(dir, configs, opts)` treats `configs` as *"ensure these exist"*: a
new id is registered and the file rewritten; a known id must match its
persisted config exactly (`CollectionConfigMismatch` otherwise); and
`open(dir, &[], opts)` brings everything back with no configs at all.

**The catalog is the one durable thing the WAL does NOT protect.** Registration
happens at open time, before the WAL thread starts, so there's no acked-but-
unpersisted window — the atomic rename alone is the guarantee. The consequence:
a corrupt `catalog.snap` is a **loud error**, never an empty fallback, and so is
a missing one, unless starting over would lose nothing (`needs_its_catalog`). The
stores may fall back to empty because replay rebuilds them; nothing can rebuild
the catalog, and an empty fallback would silently hide every collection. This
asymmetry disappears when CREATE COLLECTION becomes a WAL record (next phase).

---

## 6. Compaction (`engine/compact.rs`) — reclaiming dead rows

Retiring a row clears one bit and destroys nothing, and ordinals are never
reused, so a collection only ever fills. Compaction copies the **live** rows
into fresh stores at ordinals `0..n` and swaps them in. It runs in the
background (or on demand via `Db::compact_now`) and keeps the three
invariants intact: liveness still has one owner (dead = complement of `live`),
the new flat index's `count` is append-only from zero, and readers never wait.

### Build, then flip

```text
compactor thread                      commit thread
────────────────                      ─────────────
live_x = snapshot
copy live_x → collection-{id}.compact      (writes keep landing in the old gen)
close the WRITE GATE  ── waits out in-flight writes
send Flip ───────────────────────────► catch up: retire live_x \ live_now at rank-1,
                                                  append live_now \ live_x
                                        make the copy durable @ last_applied
                                        rename collection-{id} → .old
                                        rename .compact → collection-{id}  ◄ COMMIT
                                        point the copy at the renamed dir, swap
                                        writers, publish (epoch bump)
open the gate ◄───────────────────────  ack (+ the old generation)
free the old generation
```

- **Write gate.** Every write holds an `RwLock` shared from the moment it
  resolves an ordinal until the WAL acks it — `Db::insert`/`delete`/`mutate`/
  `update_rows`, and `execute` across a whole write statement (a DELETE
  resolves its bitmap before it logs). The flip takes it exclusively, so no
  record naming an old ordinal can be in flight across the renumbering. That is
  why the WAL records needed no generation tag. Reentrant per thread.
- **Readers stay lock-free.** A query that resolves several handles in
  `execute` checks a seqlock-style epoch before and after; a flip in between
  means it starts over. Once open, a cursor holds `Arc`s to one generation, and
  the old files stay mapped until the last one drops — the cursor drain is
  free.
- **Pre-flip records in the WAL.** Truncation is a global minimum, so the log
  can still hold records from before the flip, naming old ordinals. `apply`
  skips any data record at or below its collection's own durable watermark
  (`IndexApplier::floors`), and the new generation is stamped with the flip's
  LSN — so replay never lands them on the new generation.
- **Crashes.** `settle` runs before every collection opens: a stray `.compact`
  next to the canonical dir is discarded; `.old` with no canonical dir (crashed
  between the renames) rolls back; `.old` next to the canonical dir (crashed
  after the commit) is deleted. Rolling back is always safe: the old
  generation is not checkpointed at the flip, but its watermark is in the
  global truncation minimum, so the log still holds every record above it at
  the old ordinals it needs, and nothing was logged after the flip.
- **Failure.** Anything before the second rename just discards the copy. A
  failure that leaves memory and disk disagreeing (an undo rename or the
  reopen failing) halts the log (`Apply::halted`) before another frame is
  written; reopening resolves it.

### Triggers (`CompactionOptions`)

- **Waste**: dead / allocated ≥ 30% and dead ≥ 10k — checked on the
  checkpoint interval by the compactor thread.
- **Headroom**: allocated ≥ 90% of capacity and dead ≥ 5% of capacity —
  checked when an insert crosses the 90% line (a non-blocking nudge, sent once
  per crossing) and on the interval.

Refusing inserts at capacity remains the backstop. Costs: the build holds a
second copy of the metadata and tuple stores in memory and one extra collection
directory on disk; writes (not reads) pause while the gate drains in-flight
writes and the flip runs. The pause is the catch-up plus making the copy
durable; freeing the old generation, the slowest step, happens after the gate
reopens.

---

## 7. DROP COLLECTION and backup

**DROP** is DDL on the log, like CREATE: `Record::DropCollection { id }` (WAL
v6 — an append, so v5 logs still replay). Apply, on the commit thread:

1. unpublish it from the read path (reads already holding it finish against
   their own handles; unlinked files stay mapped until released);
2. release its writers;
3. persist `catalog.snap` without the collection;
4. delete `collection-{id}/` and any `.compact` / `.old` sibling.

**A catalog write that fails after a CREATE or DROP** (a full disk, say) doesn't
undo the statement or halt the log. The record is already durable, and every
checkpoint writes the catalog before the log is cut, so the next one retries it;
a restart before that replays the record. Until the catalog has stopped naming a
dropped collection its files stay, and a compaction, which renumbers rows,
writes a catalog that is behind before it flips.

**Ids are never reused.** `catalog.snap` v4 carries `next_id`, one past the
highest id ever issued, so "below `next_id` and not registered" means
*dropped*. That is what keeps replay sound with the dropped collection's
records still in the log: a data record for a dropped id gets the
deterministic verdict `Rejected(CollectionDropped)` (never an apply failure,
so never a halt), a replayed `CreateCollection` of it is skipped, and an
open-time config cannot revive it. A crash between steps 3 and 4 leaves files
that `Db::open` deletes before opening anything. An insert that resolved the
collection before the drop and logged after it is refused with
`UnknownCollection`.

**Backup** (`Db::backup(dest)`) is a control job on the commit thread, like a
compaction flip: checkpoint, then copy `catalog.snap`, every registered
collection directory (no staging copies, no `.tmp`), and `wal.log`, fsyncing
each. Nothing applies while it runs, so the copy is the database as of one
point in the log — whole statements only — and restoring is `Db::open(dest)`.
Reads continue throughout; writes wait for the copy.

---

## 8. The SDKs — one C ABI, thin bindings over it

```text
Python (ctypes)  ─┐
Node.js (N-API)  ─┼─►  sdk/c  flats.h / flats-c  ─►  flats (root API only)
C                ─┘
```

`sdk/c` is the only implementation of the foreign interface: open/close,
`execute` (results collected into typed cells), `backup`, and a batch-insert
path that takes vectors as binary and commits through `Db::insert_many`.
Errors are a status code plus a per-thread message; panics are caught at the
boundary. It is built from the engine's PUBLIC API alone, like any downstream
crate. The Python package wraps it with ctypes; the Node addon (`sdk/node`) is
a Rust cdylib that hand-declares the N-API functions it needs and calls the
same `flats_c` functions, so the bindings cannot drift apart semantically.
The two SDK crates hold their own `unsafe` (FFI exports cannot avoid it),
under the same `// SAFETY:` rule as the engine's quarantines.

---

## What is and isn't guaranteed

| Guaranteed | How |
|---|---|
| **Durability** — `insert` returns `Ok` ⟹ vector AND metadata survive crash | one record, fsync before ack; WAL is source of truth |
| **Read-your-writes** | apply on the same thread as commit, post-fsync |
| **Crash consistency** | torn WAL tail dropped via CRC; double-buffered index header; CRC'd serialize-and-rename snapshots |
| **Three-store convergence after any crash** | idempotent applies + min-watermark replay (a wiped store self-heals) |
| **Lock-free parallel vector reads** | SWMR via Release/Acquire on `count`; readers never serialize |
| **Idempotent recovery** | positional records; `write_at`/`insert_row`/`write_row`/deletes all no-op on re-application |
| **Gap-free monotonic LSNs** | assigned only by the single commit thread; reclaimed on failure |
| **Catalog survives restarts** | `catalog.snap`, atomic-rename; conflicts refused loudly |
| **Compaction is crash-safe and invisible to readers** | build off-thread, write gate + one-thread flip, rename commit point (a pointer file on Windows), `settle` on open, per-collection replay floors, epoch-checked reads (§6) |
| **One handle per directory** | exclusive OS lock (`flock`) on `<dir>/LOCK`, taken first in `Db::open`, held by the `Db`, released by the OS on process death |

**Not** guaranteed:

- Power-loss durability on macOS and Windows has not been *tested*. The code
  asks for it (`F_FULLFSYNC`, `FlushFileBuffers`; `src/platform/fs.rs`), but
  only Linux has the syscall-order check (`tests/sync_order.rs`).
- The transient-failure phantom-ordinal hole (documented as deferred in
  `Db::insert`).
- Per-collection truncation precision — the WAL still truncates at the
  conservative global min. Replay, though, now skips each collection's records
  at or below that collection's own watermark (§6).
- Recovering rows from a damaged snapshot once the WAL is truncated past
  them. Open refuses, and salvage keeps only what the log proves (§4). A
  previous-snapshot copy per store would make that lossless; not built.
- Catalog rebuild from the WAL — registration isn't logged yet; corrupt
  `catalog.snap` is a refusal, not a recovery (see §5).
- Anything in `CLAUDE.md` §2 non-goals (ANN and the rest).
- Ordinal stability across compaction — compaction renumbers every row. A
  row's lasting identity is its primary key.

The one mental model to keep: **the WAL is the database. A single thread owns
the log file, every store's writer, apply, and checkpoint; the three stores per
collection are rebuildable projections of the log, each with a freshness stamp
(`applied_lsn`), and snapshots just let them warm up faster.** Readers run
lock-free off `count` (vectors) or a mutex (metadata). Every durability and
concurrency property falls out of that.
