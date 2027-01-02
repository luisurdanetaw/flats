# CLAUDE.md — Flats: a tiny vector DB

A lightweight, cheap, embeddable vector database. No GPU. Minimal third-party runtime crates.

This file is the source of truth for design decisions, scope, and conventions. Read it before making changes.
 
---

## 1. Project Goals

- **Tiny footprint** — zero third-party runtime dependencies for v1. `std` only. Only can be allowed after discussion with code owner (Luis). Platform syscalls via hand-rolled `extern "C"` blocks where needed (mmap, CreateFileMapping).
- **Cross-platform** — Linux, macOS, Windows. Both `x86_64` and `aarch64`. V1 supports Linux; macOS and Windows build and pass CI, but are experimental.
- **Durable** — WAL-first writes. `fsync` on every batch drain.
- **Fast reads** — `mmap`'d flat vector index + hand-tuned SIMD kernels. Every live row is checked; 1-bit and 4-bit codes rule most out before their vectors are read.
- **Embeddable** — single-process Rust library. Not a server. Not a daemon.

## 2. Non-Goals (v1)

- ❌ **No GPU.** No CUDA, Metal, ROCm, Vulkan. CPU only!.
- ❌ **No third-party crates.** Including no `crossbeam`, no `memmap2`, no `libc`, no `windows-sys`. We declare FFI ourselves. Exceptions need to be discussed with code owner.
- ❌ **No ANN index** (HNSW, IVF-PQ, ScaNN). Flat brute-force only.
- ❌ **No clustering, sharding, replication, network protocol.**
- ❌ **No async runtime.** Plain threads + `std::sync::mpsc`.
> If a feature isn't on the v1 milestone list below, it doesn't belong in v1. Push back on scope creep — that's the whole point of this project.
 
---

## 3. Supported Platforms

| OS      | Architectures      | SIMD path           |
| ------- | ------------------ | ------------------- |
| Linux   | x86_64, aarch64    | AVX2 / AVX-512 / NEON |
| macOS   | x86_64, aarch64    | AVX2 / NEON         |
| Windows | x86_64, aarch64    | AVX2 / AVX-512 / NEON |

Naive scalar fallback is always available and tested.

NOTE: V1 SUPPORTS LINUX ONLY. macOS and Windows are experimental.
 
---

## 4. High-level Architecture Map

```
0. Client layer
1. Query
2. Parse
3. Translate → logical plan → optimize (rule-based)
4. Compile logical plan → bytecode/opcodes (physical execution plan)
5. Engine validates the bytecode, translates into WAL mutation records, split by OP kind:

   ── READ (search) ──────────────────────────
     • Metadata index (roaring bitmap) filtered
     • Vector index searched: every live row's 1-bit code (large collections),
       then 4-bit codes for the rows left
         → dot-product kernel for the few that could still be in the top k
       Concurrent searches of one collection share a scan. Strict search skips
       the 1-bit step, whose bound may fail 1 search in 10^12.
     • Results returned.  (WAL never touched)

   ── WRITE (insert/delete) ──────────────────
     • Execution VALIDATES + builds the logical mutation
       (dim check, capacity check) → produces a clean record
     • Record → mpsc WAL queue          ◄── intent, post-validation
     • WAL drains, assigns LSN, fsyncs  ◄── COMMIT POINT
     • THEN apply (derived from the one record):
         - Metadata index inserted to
         - Vector index inserted to
     • Ack the write.

   ── WRITE: CREATE COLLECTION ──────────────────
  • Execute VALIDATES (schema well-formed, name available)
  • Build Record::CreateCollection { name, schema, capacity }
  • Record → mpsc WAL queue
  • WAL drains, assigns LSN, fsyncs           ◄── COMMIT POINT
  • Apply (on WAL writer thread):
      - If catalog already has `name`: no-op (idempotent replay)
      - Else: create dir, create FlatIndex files, create MetadataIndex snapshot,
              fsync parent dir, register collection in catalog
  • Ack the write
  • (Subsequent inserts use the normal flusher schedule for index msync)



6. Background: every X seconds a flusher msyncs both indexes,
   truncates the WAL, advances the checkpoint.

V-SQL: SUBSET OF SQL DEDICATED TO FLATS

-- Types: only VECTOR(dim), TEXT, INT, FLOAT... thats it!
-- Parameters: `?` stands for any literal (WHERE comparand, INSERT/SET value,
-- NEAREST TO ?, TOP ?), filled from Db::execute_with(sql, &[Param]) AFTER
-- lexing — a value is never source text, so it cannot inject syntax, and it
-- can never stand for a name. SDKs must document parameters, never string
-- formatting.
-- Float literals take an exponent (1e-5, 2.5E+10, Python's 1e-05) so a client
-- can format with its language's own printer. Overflow (1e999, or a vector
-- element past f32::MAX) is refused, never stored as infinity.

-- Vector similarity search queries (core)
SEARCH TOP 5 NEAREST TO [...] FROM docs;                              
SEARCH TOP 5 NEAREST TO [...] FROM docs WHERE z < 2;                  
SEARCH TOP 5 NEAREST TO [...] FROM docs RETURNING id, score; 
SEARCH TOP 5 NEAREST TO [...] FROM docs WHERE z < 2 RETURNING id, score;    
SEARCH TOP 5 NEAREST TO [...] FROM docs RETURNING id, vector; -- embeddings too

-- Create collection
-- Every collection declares EXACTLY ONE PRIMARY KEY column (TEXT or INT). It
-- is the row's identity: UPDATE and DELETE name a row by it, it is unique
-- across live rows, and it cannot be assigned. `id` is the conventional name
-- but any column may carry the marker.
CREATE COLLECTION docs (
    id TEXT PRIMARY KEY,
    vector VECTOR(768),
    author TEXT,
    title TEXT,
    published_at INT
) WITH (capacity = 1000000);

-- Regular metadata queries:
SELECT x, y FROM docs; 
SELECT * FROM docs; -- NOTE: DOES NOT RETURN EMBEDDING BY DEFAULT!
SELECT x, y FROM docs WHERE a < 4 LIMIT 100 OFFSET 200; -- paging; LIMIT first,
                         -- either optional. SELECT only: SEARCH has TOP k.
SELECT vector FROM docs; -- NAME the vector column to get the embedding back.
                         -- Opt-in, never part of `*` — same as Pinecone's
                         -- include_values / Qdrant's with_vector.
SELECT x, y FROM docs WHERE a < 4 AND a = 2; -- NOTE: we support < > <= >= != =
                                             -- AND OR and that is it.
-- CUT from v1: `IN` and `NOT`. Both are reserved words and both are refused BY
-- NAME with a message pointing at the alternative — an `IN` list is an `OR`
-- chain, and `!=` covers negated equality. Reserved rather than ignored so the
-- refusal says what is missing instead of failing on the next token.


-- INSERT (every column, including the key — V-SQL has no NULLs and no defaults)
INSERT INTO docs (id, vector, author, title, published_at) VALUES ('d1', [0.1, ...], 'alice', 'My doc', 1700000000);

-- Multi-row INSERT: one statement, ONE durable record — every row or none. A key
-- repeated in the batch or already live refuses the whole batch. (Rust API:
-- Db::insert_many.)
INSERT INTO docs (id, vector, author, title, published_at) VALUES
    ('d2', [0.1, ...], 'bob', 'A', 1700000001),
    ('d3', [0.2, ...], 'eve', 'B', 1700000002);

-- DELETE
DELETE FROM <collection> WHERE <predicate>;

-- UPDATE (WHERE is mandatory; the PRIMARY KEY itself cannot be assigned)
UPDATE <collection> SET <col> = <expr>, <col> = <expr>, ... WHERE <predicate>;

-- UPSERT: written like INSERT; a row whose key is live replaces that row.
UPSERT INTO docs (id, vector, author, title, published_at) VALUES ('d1', [0.1, ...], 'alice', 'v3', 1700000003);

-- DROP: the collection, its rows and its files. The name is free at once; the
-- id is never reused. (Rust API: Db::drop_collection. Backup: Db::backup(dir),
-- a consistent copy that Db::open restores.)
DROP COLLECTION docs;

-- UPDATE replacing the embedding: needs the key, because one statement carries
-- one vector and so must name one row.
UPDATE docs SET vector = [...], title = 'v2' WHERE id = 'd1';


```

Concurrency: single writer, multiple readers. Please refer to ARCHITECTURE.md for a detailed specification.
 
---

## 5. Coding Conventions

- **No `unwrap()` in library code.** Bubble errors with `Result<T, Error>`. Tests can `unwrap`.
- **One error type per layer.** The storage engine has exactly one: `crate::Error` (in `error.rs`), with variants covering all engine/IO/durability failures. The **query pipeline** (lexer → parser → plan → compiler → VM) may define its own stage-local error types — e.g. `lexer::LexError` — because they carry frontend-only concerns (source `pos`, `line_col` diagnostics) that must not bleed into the engine's error enum, and an engine `Error` can never surface from lexing (nor vice versa). Each stage's error stays local; the top-level API wraps them at the boundary rather than flattening every stage into one enum. No `anyhow`. Hand-roll `Display` and `Error` (the `thiserror` derive on `crate::Error` is a sanctioned temporary exception — see §2 / `Cargo.toml`).
- **`unsafe` is allowed but quarantined.** Only in `simd/*` and `platform/*`. Every `unsafe` block has a `// SAFETY:` comment naming the preconditions. The SDK crates (`sdk/c`, `sdk/node`) are FFI-export layers outside the engine and hold their own `unsafe` under the same rule; the engine crate itself stays quarantined.
- **No `Box<dyn Error>` in public API.**
- **`#![forbid(unsafe_op_in_unsafe_fn)]`** at crate root. Be explicit about unsafe scopes.
- **`#![warn(missing_docs)]`** on public API.
- **Little-endian on disk, always.** Use explicit `to_le_bytes` / `from_le_bytes`. Do not rely on host order.
---

## 6. Quick Reference for Contributors

- Editing the WAL or index format? Bump the `version` field and update recovery to refuse unknown versions cleanly.
- Adding a new SIMD path? Add it to `simd_parity.rs` first, then implement.
- Touching `unsafe`? Write the `// SAFETY:` comment before the code.
- Tempted to add a dependency? Read §2 again. The answer is most likely no.
- Adding to the public API? It is ONLY what `src/lib.rs` re-exports. Every module is private on default features; the `internals` feature (on for our own tests/benches via a self dev-dependency) makes them `#[doc(hidden)] pub`. `tests/public_api.rs` builds a downstream crate to hold that line — extend its `uses_root` fixture with anything you export.
