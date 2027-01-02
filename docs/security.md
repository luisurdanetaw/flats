# Security notes and threat model

Flats is an embedded library: no network listener, no auth, no server. Its
attack surface is the input the embedding application hands it.

| Input | Threat | Defence | Verified by |
|---|---|---|---|
| Statement text | Injection through string-built SQL | `?` parameters, substituted after lexing; values never become syntax or names | `tests/params.rs`, SDK suites |
| Statement text | Crash or exhaustion through deep or huge predicates | caps: nesting 64, 4,096 comparisons (chains rebalanced), 256 MiB of text | `tests/limits.rs` (largest legal predicate on a 256 KiB stack) |
| Statement text | Runaway queries | `interrupt()`, statement timeout | `tests/limits.rs` |
| CREATE | A collection that can't be materialized, which used to poison the log forever | dim, capacity and size caps checked before logging | `tests/limits.rs` |
| Database files | Corrupt or crafted WAL, catalog, snapshots, index | CRCs, version checks, size-capped frames, no panics | `tests/fuzz.rs`, including forged-checksum cases |
| Concurrency | Two writers on one directory | exclusive OS lock | `tests/lock.rs` (cross-process) |
| FFI handles | Use after close | shared, reference-counted handles; close waits for in-flight calls | `sdk/c/tests/abi.rs` |
| Crashes, power cuts and I/O errors | Lost or resurrected writes at any step of a commit, checkpoint, truncation or compaction | metadata index checkpointed last; a failed WAL write is cut back out of the log (or the log is poisoned) | `tests/crash_kill.rs` (SIGKILL), `tests/failpoints.rs` (every step), `power_loss/` (power cuts in a VM); see `docs/testing.md` |
| Store files | A damaged or missing snapshot silently dropping rows | open rebuilds from the log only when it provably holds everything, refuses otherwise; `Db::open_salvage` is the explicit opt-in | `tests/snapshot_corruption.rs` |
| `unsafe` code | Memory errors | `// SAFETY:` on every block; AddressSanitizer over the lib, C ABI, SIMD, mmap and concurrency suites | CI `sanitizers` job |

## What the application is responsible for

- **Parameters.** Put every value from outside into a `?`, never into the
  statement's text.
- **Paths.** `Database(path)` and `backup(dest)` write wherever they are told.
  Don't pass them a path a user chose.
- **Access.** Anyone who can read the directory can read the data. Use file
  permissions, and disk encryption if the data needs it.
- **Backups.** Checksums detect a damaged file; only a backup brings back what
  it held.
