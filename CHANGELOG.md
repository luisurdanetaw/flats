# Changelog

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions
follow [docs/versioning.md](docs/versioning.md).

## Unreleased (since `d64e6d8`, "reclaim dead rows with background compaction")

### Added

- **License**: Apache-2.0.
- **SDKs**:
  - a C ABI (`sdk/c`, `flats.h`);
  - Python over ctypes (`sdk/python`), with an asyncio API (`flats.aio`),
    type stubs and a wheel build;
  - Node.js over N-API (`sdk/node`), with a Promise API, TypeScript types and
    prebuilt-addon packaging;
  - Java 24+ over `java.lang.foreign` (`sdk/java`), as a jar that bundles the
    native library.
- **V-SQL**:
  - `?` parameters;
  - `LIMIT` / `OFFSET`;
  - multi-row `INSERT`;
  - `UPSERT INTO … VALUES …`;
  - `DROP COLLECTION`;
  - float exponents (`1e-5`).
- **Rust API**:
  - `Db::execute_with`, `Db::insert_many`, `Db::upsert_many`;
  - `Db::backup`, `Db::open_salvage`, `Db::stats`, `Db::row_count`;
  - `Db::interrupt` and statement timeouts (`Limits`);
  - `flats::diagnostics::set_log_hook`.
- **NumPy in the Python SDK**: arrays as vectors, NumPy numbers as values.
- **SDK conveniences**: `upsert`, `get`/`delete` by key, `collections`,
  `describe`; cursors that stream large results.
- **Safety limits**: statement size, expression depth and term caps;
  collection size checks before anything is logged.
- **A directory lock**: a database can be open in one handle at a time.
- **macOS and Windows** (experimental): the engine and every SDK. What differs
  between systems is in `src/platform/fs.rs`. Windows can't rename a directory
  in use, so there a compaction commits by replacing `collection-N.current`, a
  small file naming the new directory; the next open, on any system, restores
  the usual layout.
- **Testing**: differential testing against a reference model and against
  SQLite; SIGKILL and fault-point crash tests; a syscall-order power-loss
  check; power cuts in a virtual machine; one set of cases, random workloads and
  lifecycle stress tests for every SDK; coverage-guided fuzzing; concurrency tests; upgrade tests against a
  database written by the previous build; coverage measurement. Nightly CI
  runs all of it on fresh seeds and files issues (`docs/testing.md`).

### Changed

- **Large collections are searched 2.8 to 3.7× faster**, by ruling rows out with
  1-bit codes before the 4-bit ones: 1M × 768 real embeddings in 4.2 ms, from
  15.5 ms. The codes are built in memory in the background (about 108 bytes a
  row at 768 dimensions); nothing on disk changes. At most one search in 10¹²
  can miss a row that belongs in its answer; `Db::set_strict_search(true)`
  (and its counterpart in every SDK) keeps to bounds that cannot fail.
- **Concurrent searches share scans.** Searches of a collection that arrive
  together read its 1-bit codes once, up to 32 at a time: 32 callers get about
  1,800 searches a second at 1M × 768, from about 390 each on its own. Answers
  do not change, and a lone search starts at once as before. Helper threads are
  kept for five seconds instead of started for every search.
- **Search is ~6× faster at 1M random vectors, and still exact.** How much
  real embeddings gain depends on the model: about 5× on both 300k × 768
  InstructorXL and 110k × 1536 OpenAI ada-002. It scans 4-bit
  codes of every row (an eighth of the bytes) with a provable error bound per
  row, re-checks the few rows the bound cannot rule out with a second 4-bit
  tier, and scores only the rest from the `f32` vectors; a large collection
  splits the scan across threads. Answers are identical, row for row and bit
  for bit, to an exhaustive scan, ties included (the lower ordinal wins). The
  index file is ~25% larger (768-dim), and each insert spends a few µs
  computing codes.
- **Vector index format v5:** the 4-bit codes are of each vector minus an
  average of the rows, which is what makes them work on ada-002. Older files
  are upgraded when opened (about 0.2 s for 60k × 768).
- **The public API is curated:** internal modules are private unless the
  `internals` feature is on (tests only, no semver).
- **A damaged or missing store file is refused** when the WAL can't rebuild
  it, instead of silently opening empty. The same goes for a collection whose
  directory is gone. `Db::open_salvage` is the explicit way past.
- **Batches coerce INT into FLOAT columns**, as V-SQL does.
- **A column named `score` is filterable;** `RETURNING score` in a SEARCH is
  still the similarity.
- **Upserts never conflict:** the commit thread decides what each one
  replaces.

### Fixed

- **Crash safety:**
  - a missing `catalog.snap` opened as an empty database, and the next `CREATE
    COLLECTION` overwrote the old rows; it is now refused;
  - a missing `wal.log` was replaced by an empty one without a word, losing the
    writes since the last checkpoint; it is now refused, and
    `Db::open_salvage` keeps what was checkpointed;
  - on Windows, a power cut while a file was being replaced could leave only
    its complete `.tmp`, which was ignored; open now finishes the replacement;
  - on Windows, a power cut while a small log was growing could take its header
    with it, after which the database would not open; the log no longer moves as
    it grows, and `Db::open_salvage` gets past one that has lost its header;
  - a crash between a checkpoint's two metadata snapshots could open with
    rows whose values were missing (the metadata index is now checkpointed
    last);
  - a failed or torn WAL write could bring a refused write back on restart,
    or hide every later acknowledged write (the log is now cut back);
  - after a crash that tore the WAL's last frame, writes acknowledged after
    recovery were lost (and rows deleted since came back) at the next crash:
    new frames landed behind the tear, where recovery stops (recovery now
    cuts the log back to its last valid frame);
  - a `tuples.snap` over 4 GiB could be written but not read back (the file's
    own size now says how long it is; the format is unchanged, so one written
    before this opens too);
  - a damaged newest header in `vectors.idx` could open with rows missing; it
    is now refused like any damaged store, and `Db::open_salvage` gets past it;
  - a crash soon after `Db::open_salvage`, before the next checkpoint, could
    bring back records the salvage had skipped, on the wrong rows after a
    compaction (what it skips is now on disk);
  - a kill during CREATE COLLECTION could leave the database unable to open
    (the vector index is now created atomically).
- **Power loss** (from the sync-order check): the database directory,
  a new WAL and the WAL truncation's rename were not made durable.
- **Lost or blocked writes:**
  - an idle collection held WAL truncation back forever;
  - a CREATE that couldn't make its files (a full disk) halted the database
    (the files are now made before it is logged);
  - a full disk while writing `catalog.snap` halted the database after a CREATE
    or DROP (the next checkpoint now retries it);
  - two concurrent bulk inserts could insert the same primary key.
- **Inserts slowed down as a collection grew:** checking that a key is free
  listed every live row, on every insert. It now looks only at that key's rows.
- **SDKs:**
  - Node: closing an async iterator while it was reading crashed the process
    (fixed by `Gwsq`);
  - Python asyncio: closing a cursor after a cancelled read crashed the
    process, and the next read skipped rows;
  - Python: integers over 64 bits were stored as another number, a statement
    was cut at a NUL and still run, and a vector under a misspelled column name
    was accepted;
  - Node: a lone surrogate was stored as U+FFFD, and text holding a NUL was
    refused;
  - all: batches accepted infinity in a FLOAT column.
- **Needless compaction:** a large insert into a nearly full collection could
  start a rebuild with nothing to reclaim, because rows still being inserted
  were counted as dead.
- **Hostile input:** deeply nested or very long predicates crashed the
  process; so did opening a database whose vector index was truncated to
  under 8 bytes.
- **Silent failures:** background checkpoint and compaction failures were
  dropped; they are now reported.

### Formats

All readable from earlier versions (`tests/upgrade.rs`):

- **Compaction pointer v1 (new, written on Windows only):**
  `collection-N.current` beside `collection-N.gen-M/`, from a compaction until
  the next open. Builds from before it don't know the file: open the database
  once with this build before going back to one.
- **WAL v7:** adds `DropCollection` (v6) and `Upsert` (v7). v5 and v6 logs
  replay.
- **Catalog v5:** adds `next_id` (v4) and the "files before registration"
  promise (v5). v3 and v4 catalogs open.
- **Vector index v4:** adds two tiers of 4-bit codes and their per-row error
  terms after the vector region (which does not move). A v3 index is upgraded
  in place when it is opened.
