<h1 align="center"><img src="docs/logo/flats-dark.svg" alt="Flats" height="120"></h1>

A tiny, embeddable vector database. Exact (brute-force) similarity search over
`mmap`'d vectors, a write-ahead log for durability, metadata filters through
roaring bitmaps, and V-SQL — a small SQL dialect — to drive it. A library, not
a server: open a directory and query it from the same process. CPU only.

- **Exact results.** Every search checks every live row, with SIMD kernels
  (AVX2, AVX-512 or NEON, with a scalar fallback). At most one search in a
  trillion can miss a row, and strict mode rules even that out.
- **Parameterized queries.** Values go in as `?` parameters, never as SQL
  text, so injection is impossible, and query vectors travel as binary.
- **Filters that keep `k`.** `WHERE` runs *before* ranking, so `TOP 10 … WHERE
  lang = 'en'` returns ten English rows whenever ten exist.
- **Durable.** A write is fsynced to the WAL before it is acknowledged; a
  multi-row statement is one record, so it lands whole or not at all.
- **Writes are visible at once.** No index build: a row is searchable the moment
  its insert returns.
- **Concurrent reads.** One writer, lock-free parallel readers, per-statement
  snapshots. Deleted rows are reclaimed by background compaction.
- **Linux, x86_64 and aarch64.** macOS and Windows (10 version 1809 or later,
  on NTFS) are experimental.

## Documentation

- **[User guide](docs/guide.md)**: the model, V-SQL, loading data, sizing,
  backups, performance, errors.
- SDK guides: [Python](sdk/python/README.md) · [Node.js](sdk/node/README.md) ·
  [Java](sdk/java/README.md) · [C](sdk/c/README.md). Rust: the crate docs (`cargo doc --open`) and below.
- [How Flats works](docs/how-flats-works.md), with benchmarks, and the
  [architecture](ARCHITECTURE.md): what is guaranteed, and why.
- [Testing](docs/testing.md) · [Security](docs/security.md) ·
  [Versioning](docs/versioning.md) · [Changelog](CHANGELOG.md)

## Quickstart

### Rust

```rust
use flats::{Db, DbOptions, Param};

let db = Db::open("./my-db", &[], DbOptions::default())?;
db.execute(
    "CREATE COLLECTION docs (id TEXT PRIMARY KEY, vector VECTOR(3), year INT)
     WITH (capacity = 10000);",
)?;
db.execute(
    "INSERT INTO docs (id, vector, year) VALUES
         ('a', [0.1, 0.9, 0.0], 2023),
         ('b', [0.8, 0.1, 1e-5], 2024);",
)?;
// Values go in as `?` parameters, never pasted into the text.
for row in db.execute_with(
    "SEARCH TOP 5 NEAREST TO ? FROM docs WHERE year >= ? RETURNING id, score;",
    &[vec![1.0f32, 0.0, 0.0].into(), Param::Int(2024)],
)? {
    println!("{:?}", row?.0);
}
db.close()?;
```

For bulk loads, `Db::insert_many(collection, rows)` takes vectors as `f32`
slices and commits a whole batch as one record. A runnable version of this
example is the crate-level doc test (`cargo test --doc`).

### Python

```python
import flats

with flats.Database("./my-db") as db:
    db.execute("CREATE COLLECTION docs (id TEXT PRIMARY KEY, vector VECTOR(3)) "
               "WITH (capacity = 10000);")
    db.insert("docs", [{"id": "a", "vector": [0.1, 0.9, 0.0]}])
    hits = db.search("docs", [1, 0, 0], k=5, where="id != ?", params=["b"],
                     returning=["id", "score"])
    print(hits.dicts())
```

ctypes over the C ABI, no third-party packages. See [`sdk/python`](sdk/python).

### Node.js

```js
const flats = require('flats');

const db = new flats.Database('./my-db');
db.execute('CREATE COLLECTION docs (id TEXT PRIMARY KEY, vector VECTOR(3)) WITH (capacity = 10000);');
db.insert('docs', [{ id: 'a', vector: [0.1, 0.9, 0.0] }]);
console.log(db.search('docs', [1, 0, 0], { k: 5, returning: ['id', 'score'] }).toObjects());
db.close();
```

An N-API addon over the C ABI, no npm dependencies. See [`sdk/node`](sdk/node).

### Java

```java
try (Database db = Database.open(Path.of("my-db"))) {
    db.execute("CREATE COLLECTION docs (id TEXT PRIMARY KEY, vector VECTOR(3)) WITH (capacity = 10000);");
    db.insert("docs", List.of(Map.of("id", "a", "vector", new float[] {0.1f, 0.9f, 0})));
    System.out.println(db.search("docs", new float[] {1, 0, 0}).top(5).returning("id", "score").run());
}
```

`java.lang.foreign` over the C ABI, Java 24+, no runtime dependencies. See
[`sdk/java`](sdk/java).

### C

```c
#include "flats.h"

flats_db *db;
flats_open("./my-db", &db);
flats_execute(db, "SELECT id FROM docs;", &res);
```

The header [`sdk/c/include/flats.h`](sdk/c/include/flats.h) is the contract
every binding wraps. See [`sdk/c`](sdk/c).

## V-SQL

```sql
CREATE COLLECTION docs (id TEXT PRIMARY KEY, vector VECTOR(768), author TEXT, year INT)
    WITH (capacity = 1000000);

INSERT INTO docs (id, vector, author, year) VALUES ('d1', [0.1, ...], 'alice', 2024), (...);

SEARCH TOP 10 NEAREST TO [...] FROM docs WHERE year > 2020 AND author != 'bob'
    RETURNING id, score, author;

SELECT id, author FROM docs WHERE year >= 2024;   -- `*` never includes the vector
UPDATE docs SET author = 'carol' WHERE id = 'd1';
DELETE FROM docs WHERE year < 2000;
DROP COLLECTION docs;
```

Types: `VECTOR(dim)`, `TEXT`, `INT`, `FLOAT`. Operators: `= != < <= > >=`,
`AND`, `OR`. Every collection declares one `PRIMARY KEY` (TEXT or INT). The
full grammar and its rationale are in [`CLAUDE.md`](CLAUDE.md).

## Operations

- **Backup:** `Db::backup(dir)` (or `flats_backup`, `db.backup()`) writes a
  consistent copy — whole statements only — while reads continue. Restore by
  opening the copy.
- **Compaction** runs in the background and reclaims deleted rows; ordinals
  are renumbered, primary keys are not.
- **Crash recovery** replays the WAL tail on open. See
  [`ARCHITECTURE.md`](ARCHITECTURE.md) for what is and is not guaranteed.

## Performance

Search is exact: it passes over small codes of every live row and reads in
full only the few rows those cannot rule out. Large collections use 1-bit
codes first, which may miss a row in at most one search in a trillion; strict
mode removes even that chance. Measured on a Ryzen 7 8700F under WSL2 (7 GB
VM, ~34 GB/s), top-10, over real text embeddings, median of 50 queries
(`benches/search_file.rs`):

| Collection | Default | Strict | Plain scan |
|---|---|---|---|
| 110k × 1,536 (OpenAI ada-002) | 1.5 ms | 4.2 ms | 22 ms |
| 300k × 768 (InstructorXL) | 1.6 ms | 5.2 ms | 30 ms |
| 1M × 768 (InstructorXL) | 4.2 ms | 15.5 ms | 100 ms |

Searches that arrive together share one pass over the codes. With 32 callers
searching non-stop, the same machine answers:

| Collection | Searches/s, shared | Each on its own | Median wait, shared |
|---|---|---|---|
| 110k × 1,536 | 5,200 | 2,400 | 6 ms |
| 300k × 768 | 3,800 | 1,700 | 7 ms |
| 1M × 768 | 1,800 | 390 | 15 ms |

1M × 768 takes ~3.9 GB on disk, and 108 MB of memory for the 1-bit codes.
Vectors of independent random numbers, which no real model produces, gain
nothing from the 1-bit codes and are searched at the strict speed.

Approximate (ANN) indexes still answer a single query faster if missing some
of the true top 10 is acceptable. Flats is built for collections up to about a
million vectors, for exact filtered results, and for data that changes
constantly.

## Building and testing

```sh
cargo test                           # the engine
cargo test --workspace               # + the C ABI (compiles and runs a C program)
cargo build --release -p flats-c -p flats-node
python3 -m unittest discover -s sdk/python/tests -t sdk/python
node --test sdk/node/test/
mvn -f sdk/java/pom.xml test
```

## License

[Apache-2.0](LICENSE). Flats was created by Luis Urdaneta; if you redistribute
it, keep the [NOTICE](NOTICE) file.
