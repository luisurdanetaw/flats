# How Flats works

Every important algorithm as pseudocode, how the pieces fit, what can go wrong,
and why it's built that way. Not an API reference (`guide.md`), and not every
edge case (`ARCHITECTURE.md`, and the comments at the top of each file).

**Three ideas explain most of it:**

1. **The log is the database.** Everything else is a cache of it that can be rebuilt.
2. **One thread writes.** It owns the log and every index, so there are no write locks to get wrong.
3. **A row is a number.** Its *ordinal* is its position in every store. Liveness is one bit per ordinal.

---

## 1. The big picture

```
 SQL text                                                    rows
    │                                                          ▲
    ▼                                                          │
 lexer → parser → binder → planner → compiler → bytecode → VM ─┘
                  names,    plan      registers,            │
                  types     tree      jumps                 │
                                                            │
        ┌──────────────── READ ───────────┬───── WRITE ─────┘
        ▼                                 ▼
  metadata index   WHO matches      build ONE record
  vector index     WHO is nearest         │  queue (mpsc)
  tuple store      WHAT to return         ▼
        ▲                           COMMIT THREAD
        │                           log → fsync → apply → ack
        └───────── applies to ────────────┘

 background:  flusher (checkpoints)    compactor (reclaims dead rows)
```

Per collection, three stores with the same ordinals:

| store | maps | answers | in |
|---|---|---|---|
| vector index | ordinal → vector | `SEARCH` | mmap'd file |
| metadata index | (column, value) → set of ordinals | `WHERE` | memory + snapshot |
| tuple store | ordinal → column values | `SELECT`, `RETURNING` | memory + snapshot |

---

## 2. Files on disk

```
db/
├── LOCK                     one process per database (OS file lock)
├── catalog.snap             which collections exist, their schemas, next id
├── wal.log                  ONE log for all collections
└── collection-{id}/
    ├── vectors.idx          mmap'd, preallocated for `capacity` rows
    ├── metadata.snap        metadata index, as of some LSN
    └── tuples.snap          tuple store, as of some LSN
```

```
wal.log       [magic, version] then frames: [len][crc][lsn][record]

vectors.idx   page 0: header A ┐ count, last LSN, seq, crc
              page 1: header B ┘ newest valid one wins
              vectors          f32 × dim      ┐
              4-bit codes      + error bounds │ all indexed by ordinal
              refinement codes + error bounds ┘
```

- **LSN:** a record's number in the log. Each store remembers the last LSN it holds: its *watermark*.
- **Position = ordinal** makes lookup a multiplication, and replaying a write harmless.
- **Little-endian everywhere**, so files move between machines. Each format has a version, and unknown ones are refused.

---

## 3. Writes

### The commit path (every write)

```
caller:
   validate (dim, types, key free, capacity)   ◄── a record that can't apply must never be logged
   claim ordinals
   build ONE record for the whole statement
   queue it, wait

commit thread, forever:
   take everything queued (up to 1024)
   for each: assign LSN, frame it
   write all frames, ONE fsync                 ◄── COMMIT POINT
   for each, in order:
      apply:  vector index → tuple store → metadata index (sets the live bit)
      ack the caller
```

- **One record per statement** makes a statement all-or-nothing, without a transaction manager.
- **One fsync per batch** (group commit), because fsync is the slow part.
- **Live bit last**, so nobody sees a half-written row.
- **Ack after apply**, so you always read your own writes.

| failure | handling |
|---|---|
| log write or fsync fails | cut the log back to where the batch began, return errors. If that fails too, refuse all writes until reopen (*poisoned*) |
| apply fails after the fsync | it's durable but not visible: poison; reopening replays it |
| two callers insert the same key | the commit thread checks again and refuses the second |

### INSERT, UPSERT, UPDATE, DELETE

```
INSERT   put rows at new ordinals; refuse if a live row has the key
UPSERT   put rows at new ordinals; retire whichever live rows hold those keys
           (the commit thread decides which, so upserts never conflict)
UPDATE   ordinals = WHERE as a bitmap
         copy each row to a NEW ordinal with the changes, retire the old one
DELETE   ordinals = WHERE as a bitmap; retire them
```

*Retire* = clear the row's live bit. Nothing is overwritten or erased: **old
versions stay readable**, which is what makes snapshots cheap (§5).

**UPDATE race:** the rows may change between reading and committing.

```
commit thread:  if any row to retire is no longer live → do nothing, say "conflict"
caller:         run the statement again on fresh data (up to 10 times)
```

### CREATE and DROP

```
CREATE   log it → make the files → write catalog.snap → publish
DROP     log it → write catalog.snap without it (point of no return) → delete files
```

Collection ids are never reused, so old log records for a dropped collection are recognized and skipped.

---

## 4. Durability: checkpoint and recovery

### Checkpoint (on a timer, on the commit thread)

```
for each collection:
   flush vectors; write the SPARE header; flush it     ◄── a torn header leaves the other one
   write tuples.snap
   write metadata.snap                                 ◄── must be last
write catalog.snap if it changed
drop log records up to the LOWEST watermark of any store
```

Every snapshot (and the shortened log) is replaced the same way:

```
write X.tmp → fsync it → rename over X → fsync the directory
```

- **Lowest watermark**, because a record may only go once every store has it.
- **Metadata last**, because replay decides "is this key taken?" from it. If it ran ahead, replay would judge old records against newer state.

### Recovery (every open)

```
take the LOCK
read catalog.snap
finish or undo any half-done compaction or drop
open each collection's stores; note their watermarks
replay the log from the lowest watermark:
   bad crc or short frame → stop: that's a write nobody was told had succeeded
   a collection already has this LSN → skip
   else apply it (doing it twice is harmless)
cut the torn tail off the log                          ◄── or later writes land behind garbage
```

| on disk after a crash | handling |
|---|---|
| half-written last log record | dropped; it was never acknowledged |
| torn vector header | use the other one |
| leftover `.tmp`, real file there | deleted; that replacement never happened |
| only the `.tmp` left (NTFS can do this) | if complete, finish the rename |
| missing or damaged snapshot, log still has everything | rebuild from the log |
| missing or damaged snapshot, log already cut | **refuse to open**; `open_salvage` keeps what the log proves |
| `wal.log` missing, or its header gone | **refuse to open**, since writes after the last checkpoint went with it; `open_salvage` keeps the checkpointed rows |
| `catalog.snap` damaged | refuse to open |
| `catalog.snap` missing | refuse to open, unless the log still holds the whole history (then rebuild) or nothing was ever written |

---

## 5. Snapshot isolation

Each query sees the database as of the moment it started.

```
writer, per applied record:   change the live bitmap, version += 1
reader, at start:             cached snapshot is current? share it (a pointer)
                              else copy the live bitmap, cache it, share it
reader, per row:              visible = is its bit set in MY copy?
```

- **Readers never block on a query or a compaction.** An old copy keeps its rows, since retiring erases nothing.
- **Write-only workloads pay nothing:** the copy is made only when someone reads.
- Per statement, not per transaction: Flats has no multi-statement transactions.

**Vector reads need no lock:**

```
writer:  write the vector at slot n, then publish count = n+1    (release)
reader:  load count (acquire), read only slots below it
```

---

## 6. Search

`SEARCH TOP k NEAREST TO q WHERE ...`: exact, scored by dot product.

```
allowed = live rows ∩ WHERE bitmap                 ◄── filter FIRST, so k counts matching rows

PASS 1, cheap, every allowed row, several threads:
   from the 4-bit codes: score is surely in [low, high]
   keep the k best lows; drop rows whose high can't reach them

PASS 2, few rows:
   T = the lowest exact score among those k
   for rows with high ≥ T: tighten with the refinement codes
   still ≥ T? compute the exact f32 score
   return the best k (ties: lower ordinal)
```

**Large collections get a faster first step.** From 32,768 rows, a background thread builds 1-bit codes: just the sign of each number, after a random rotation.

```
PASS 0, very cheap, 64 rows at a time, several threads:
   from the 1-bit codes: an estimate, and an upper bound
   drop every row whose bound is below a score k rows are known to reach
                                    │
                                    └──► the few left go through the 4-bit
                                         codes and the exact score, as above
```

- **Is it exact?** Scores and order always are. A row can be wrongly dropped, but the chance is calculated: **at most 1 search in a trillion** misses a row, whatever the data and however many rows.
- **How can 1 bit be enough?** It never decides the answer, only who is clearly out. The random rotation turns each row's error into plain luck, and luck over hundreds of dimensions is predictable.
- **Want zero chance?** `set_strict_search(true)` uses only the two passes above.
- **In memory only,** about 108 bytes per row at 768 dimensions. Built when a search first needs it (about 10 s for 1M rows), and again after an open or a compaction. Searches meanwhile use the 4-bit codes.
- **Searches share the work.** Most of the time goes into reading the codes, and one reading can serve many searches:

```
search A arrives   → nobody is scanning: starts at once
B, C, D arrive     → A is still scanning: they wait
A is done          → B leads one scan for B, C and D together (up to 32)
```

  Nobody waits for company, so a lone search loses nothing. Each search keeps its own snapshot, filter, `k` and timeout. At 1M × 768, 32 callers get about 1,800 searches a second instead of 390.
- **Random numbers don't benefit,** real embeddings do. A sample decides per search.

More on the two passes:

- **4-bit codes** because a scan is limited by memory speed, and they are 1/8 of the bytes.
- **The average is subtracted first.** Embeddings mostly point the same way, and coding that shared part would waste the 4 bits. Flats codes `row − average` and adds `query · average` back.
- **Still exact:** each row stores how wrong its code can be, so a dropped row provably couldn't win.
- **When codes don't help** (near-identical vectors, huge coordinates that differ per row), a 256-row sample shows it and a plain scan runs.
- **No HNSW or IVF:** those are approximate, and need building and tuning.
- **SIMD:** the best kernel for the CPU is picked on first use (AVX2, AVX-512, NEON or scalar). All give bit-identical results, so an answer never depends on the machine.

---

## 7. WHERE: metadata filtering

```
Int, Float:  sorted map   value → bitmap of ordinals     (=, <, > walk a key range)
Text:        dictionary   string → id → bitmap           (=, != only)

WHERE a < 3 AND (b = 'x' OR c != 7)
   = range(a, <3)  ∩  ( eq(b,'x')  ∪  (live − eq(c,7)) )
   then ∩ my snapshot's live rows
```

- **Roaring bitmaps**, because they stay tiny for both scattered and long runs of ordinals, and AND/OR on them is very fast.
- **Whole sets, not row by row:** one index walk replaces a comparison per row.
- **Deleted rows stay in the bitmaps**; the final intersection hides them, so a delete is one bit.

---

## 8. Compaction

Retired rows keep their space, and ordinals are never reused. Compaction copies
the live rows into a fresh collection and swaps it in.

```
compactor thread:
   start = snapshot of live rows
   copy them to collection-{id}.compact as ordinals 0..n     (reads and writes carry on)
   close the write gate; wait for writes in flight

commit thread:
   catch up: retire what died since `start`, append what was added
   make the copy durable
   rename  collection-{id} → .old
   rename  .compact → collection-{id}                        ◄── COMMIT POINT
   point readers at the new files

compactor thread:
   open the gate; delete the old files once no query uses them
```

- **Runs when** 30% of rows are dead (and at least 10,000), or capacity is nearly used up.
- **The gate** exists because compaction renumbers rows: no record may still name an old ordinal.
- **The slow part, copying, blocks nobody.** Writes pause only for the catch-up.
- **On Windows** open directories can't be renamed, so the commit point is replacing a small pointer file.

| crash | on the next open |
|---|---|
| before the first rename | delete `.compact` |
| between the renames | rename `.old` back |
| after | delete `.old` |

---

## 9. From SQL to bytecode

```
lexer      text → tokens
parser     tokens → syntax tree                    (syntax errors)
binder     names → columns, check types, dims      (all other errors)
planner    → tree:  Project ─ Scan | Knn,  Insert,  Update,  Delete …
compiler   tree → flat list of instructions; checked before running
VM         runs it
```

- **`?` parameters** are placed after parsing, so a value can never become SQL.
- **The one optimization:** the `WHERE` is pushed down into the scan.

**The VM** is a register machine: a loop over a list of instructions.

```
step():
   loop:  run program[pc]
          ResultRow → return that row, PAUSE here; next step() continues
          Halt      → done
```

**Pausing per row** means a million-row `SELECT` holds one row in memory. Writes run to the end inside `execute`.

### Instruction set

| group | instructions |
|---|---|
| walk rows | `OpenRead` `OpenWrite` `SeekFirst` `Next` |
| search | `KnnScan` (opens a cursor over the winners, best first) |
| read the row | `Column` `VectorFetch` `RowId` `Score` |
| load constants | `Integer` `Real` `String` `VectorConst` |
| filter | `BitmapEq` `BitmapRange` `BitmapAnd` `BitmapOr` `BitmapNot` |
| output | `ResultRow` |
| write | `MakeRecord` `Insert` `InsertMany` `Upsert` `Mutate` (update, delete) |
| schema | `CreateCollection` `DropCollection` |
| control | `Halt` |

```
SELECT title FROM docs WHERE year > 2020

 0  Integer      2020 → r0
 1  BitmapRange  year > r0 → r1
 2  OpenRead     cur0, docs, filter r1
 3  SeekFirst    cur0, if empty go to 7
 4    Column     cur0.title → r2
 5    ResultRow  r2
 6  Next         cur0, if more go to 4
 7  Halt
```

`SEARCH` is the same program with `KnnScan` in place of `OpenRead`. It's one big instruction because the scoring loop has to be tight SIMD, not interpreted.

---

## 10. Around the engine

```
Python, Node, Java, C  →  C ABI (flats.h)  →  engine
```

- **One C layer** that every language wraps, so they can't drift apart. Rust panics stop there and become error codes.
- **Backup** runs on the commit thread: checkpoint, then copy every file. Nothing is applied meanwhile, so the copy is one exact moment. Restoring is opening it.
- **Limits:** statement size, a timeout and `interrupt()`. A write that is already logged always finishes.

---

## 11. How it's tested

| technique | idea | example |
|---|---|---|
| **Model** (`differential`) | run random SQL on Flats and on a simple in-memory copy; compare | after 300 random statements both must return the same rows. On failure, shrink to the shortest script that still fails |
| **Second opinion** (`sqlite_diff`) | same `WHERE` in SQLite | `a < 4 OR b != 'x'` must pick the same rows |
| **Kill** (`crash_kill`) | `kill -9` at a random moment, reopen | 57 writes acknowledged → 57 or 58 must be there |
| **Fault points** (`failpoints`) | fail or crash at each named step | "fsync fails" → an error, and the row is not there after reopening |
| **Sync order** (`sync_order`) | trace system calls | every rename must be followed by a directory fsync before the next ack |
| **Power cut** (`power_loss/`) | record a VM's disk; rebuild it as a power cut would leave it, dropping or tearing unflushed writes | drop half the unflushed blocks → open → every acknowledged write is there |
| **Races** (`concurrent_differential`) | readers and writers with compaction and checkpoints running constantly | a reader never sees half a statement |
| **Fuzzing** (`fuzz/`, `fuzz.rs`) | garbage SQL and damaged files | flip a byte in `tuples.snap` → an error, never a crash |
| **SIMD parity** (`simd_parity`) | every kernel against the scalar one | same bits out, for every length |
| **Planted bugs** | break the engine on purpose; the tests must notice | remove the log's fsync → the power-cut test must fail |

Everything random prints its seed, and the seed replays the workload.

---

## 12. Benchmark: Flats and pgvector

pgvector is what most people already use, so it's the comparison that matters.
**These numbers predate the 1-bit search and shared scans**, so Flats is now faster
on large collections than the tables here show. They have not been measured again yet.

**In short: exact against exact, Flats is about 70 times faster. Against
pgvector's approximate index, pgvector is faster and handles far more traffic
without a filter, but misses some results; Flats never misses one, and wins with
a filter that keeps about 1% of the rows.**

**The setup.** 300,000 real embeddings (arXiv titles, 768 dimensions), 200
held-out queries, top 10, everything in memory. Same machine for both (Ryzen 7
8700F, WSL2), one at a time. pgvector 1.0.0 on PostgreSQL 17, with its default
HNSW index and a normal index on the filter column.

**Why recall is a column.** The two answer different questions:

```
Flats (exact):    score every allowed row (section 6)       → the true top 10, always
HNSW (pgvector):  walk a graph towards the query,           → probably the top 10
                  keeping the ef_search best rows seen

recall = how many of the true top 10 came back
```

`ef_search` is HNSW's dial: higher finds more and takes longer.

| rows the filter keeps | system | recall | median | searches/s, 8 clients |
|---|---|---|---|---|
| all | **Flats** | **100%** | 5–6 ms | 210–290 |
| | pgvector, `ef_search` 40 (default) | 92% | **1.4 ms** | **4,200** |
| | pgvector, `ef_search` 100 | 97% | 2.9 ms | 2,100–3,100 |
| | pgvector, `ef_search` 400 | 99% | 9 ms | 630 |
| | pgvector, no HNSW (exact) | 100% | 400 ms | 20 |
| 10% | **Flats** | **100%** | 3.7 ms | 780 |
| | pgvector, `ef_search` 100 | 91% | 3.5 ms | 1,500 |
| | pgvector, `ef_search` 400 | 97% | 9 ms | 630 |
| 1% | **Flats** | **100%** | **1.4 ms** | **1,600–1,700** |
| | pgvector, `ef_search` 40 (default) | 89% | 21 ms | 270 |
| | pgvector, `ef_search` 200 | 100% | 11 ms | 550 |
| 0.1% | Flats | 100% | 0.9 ms | 1,500–1,600 |
| | pgvector | 100% | 0.9 ms | **6,400** |

| | Flats | pgvector |
|---|---|---|
| Load 300,000 rows | 8 s | 9 s |
| Build the index | none | 76 s, on 8 cores |
| Disk | 1.2 GB | 2.5 GB (half is the HNSW index) |

**Exact against exact**, the like-for-like comparison (one client, median):

| rows the filter keeps | Flats | pgvector, no HNSW | |
|---|---|---|---|
| all | 5–6 ms | 400 ms | Flats ~70x faster |
| 10% | 3.7 ms | 83 ms | ~22x |
| 1% | 1.4 ms | 11 ms | ~8x |
| 0.1% | 0.9 ms | 0.9 ms | a tie |

Flats reads 4-bit codes, an eighth of the bytes, on several cores. PostgreSQL
reads every full vector, here with its default number of parallel workers.

**Why it comes out this way**

- **No filter: HNSW wins.** It looks at a few thousand rows; Flats reads a code for every row. One Flats search already uses several cores, so eight at once share the same memory bandwidth.
- **It gets worse with size.** Flats' work grows with the row count and HNSW's barely does, so at millions of rows expect the gap to widen.
- **1% filter: Flats wins.** It knows the 3,000 matching rows before scoring any. HNSW meets them by chance on its walk, about one in a hundred. At a higher `ef_search`, PostgreSQL gives up on the graph and sorts those rows, which is exact too.
- **0.1% filter: a tie for one client.** Both just score 300 rows. PostgreSQL serves more clients, partly because it runs a process per client; the Flats clients share one Python process.

**What it doesn't show**

- The filter column is random. A filter related to the query (its topic, say) can make HNSW better or worse.
- One dataset, one size, one machine. Writes during searches weren't measured.
- Flats runs inside the client and pgvector is reached over a local socket, as each would be used.
- HNSW was built with its default settings. A slower build gives better recall.

**Throughput, with SQLite too.** 100,000 of the same rows, operations per
second at the best of 1, 8 and 32 clients. Every write waits for the disk.
SQLite uses the sqlite-vec extension, which is exact.

| operation | Flats | SQLite | pgvector, exact | pgvector, HNSW (98% recall) |
|---|---|---|---|---|
| search | 820–860 | 40–90 | 50 | **2,800** |
| search, filter keeps 1% | **8,100** | 70 | 3,600 | 3,800 |
| get a row by key | 310,000 | **1,200,000** | 49,000 | 50,000 |
| insert one row, 1 client | 430–460 | 1,000 | **1,100** | 270 |
| insert one row, 32 clients | 3,300 | 1,000 | **13,700** | 1,900 |
| bulk load, rows | **42,000–46,000** | 12,000 | 42,000 | 32,000, then 59 s to index |

- **Search:** Flats beats both exact systems by about 10 times or more. HNSW beats Flats by about 3 times and misses 2% of the results.
- **Get by key:** Flats and SQLite are function calls; PostgreSQL is a round trip to another process.
- **Single inserts are Flats' weak spot.** Each commit makes the log file longer, so the disk must also record its new size: about 1.5 ms here, against 0.6 ms for overwriting space that already exists. PostgreSQL and SQLite can reuse their log files. Commits that arrive together share one sync, which is why more clients help.
- **Reading while writing:** with 8 searching and 8 inserting, Flats does about 710 searches and 330–350 inserts a second. HNSW does 1,400 and 800.
- **Fairness:** SQLite and PostgreSQL got one process per client; Flats got threads in a Python without the global lock. sqlite-vec was built with its AVX code on, and tried with other settings. A plain SQLite table with an index on the filter column might do better on the 1% row.

**When to pick which.** Choose pgvector for heavy traffic, millions of rows, or
data that already lives in PostgreSQL. Choose Flats for an embedded database,
when a missed result matters, or for selective filters on up to a few hundred
thousand rows.

To rerun it: `benches/vs_pgvector.py` has the steps at the top, and checks every
answer against a separate exact search in NumPy. `benches/throughput.py` does the
throughput table.

---

## 13. Where to look

| topic | file |
|---|---|
| commit thread, log, replay | `src/wal/wal.rs` |
| open, apply, checkpoint | `src/engine/mod.rs` |
| compaction | `src/engine/compact.rs` |
| vector file, lock-free reads | `src/index/index.rs` |
| 1-bit search, its bound and the proof | `src/index/one_bit.rs`, `sketch.rs` |
| sharing scans, helper threads | `src/index/desk.rs`, `crew.rs` |
| two-pass search, 4-bit codes | `src/index/search.rs`, `quant.rs` |
| WHERE bitmaps, snapshots | `src/metadata/index.rs` |
| row values | `src/metadata/tuples.rs` |
| SQL front end | `src/sql/` |
| instruction set, compiler | `src/compiler/` |
| VM | `src/vm/exec.rs` |
| OS differences | `src/platform/fs.rs` |
