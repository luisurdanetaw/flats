#!/usr/bin/env python3
"""Operations per second: Flats, SQLite (with sqlite-vec) and pgvector.

    Set up the data and the container as in vs_pgvector.py, then, one at a time:

    python3.14t benches/throughput.py flats DIR
    python      benches/throughput.py sqlite DIR
    python      benches/throughput.py pg-hnsw DIR
    python      benches/throughput.py pg-exact DIR
    python      benches/throughput.py report DIR

The table holds the first ROWS (100000) rows of DIR; the rest are used for the
inserts. Everything is on one disk and every commit waits for it (fsync).

SQLite and PostgreSQL get a process per client. A Flats database belongs to one
process, so its clients are threads: use a free-threaded Python for it, or the
interpreter's lock is what gets measured. SQLITE_VEC can name a build of
sqlite-vec; the one on PyPI has its AVX code turned off.
"""

import itertools
import json
import multiprocessing
import os
import shutil
import sys
import threading
import time

import numpy as np

ROWS = int(os.environ.get("ROWS") or 100_000)
SECONDS = float(os.environ.get("SECONDS_EACH") or 3)
DSN = os.environ.get("PG_DSN") or "postgresql://postgres:bench@127.0.0.1:55432/postgres"
K, DIM, EF = 10, 768, 100
CLIENTS = (1, 8, 32)
OPS = ("search", "search 1%", "get by key", "insert")


class Flats:
    processes = False

    def __init__(self, directory):
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../sdk/python"))
        import flats

        self.sdk, self.path = flats, os.path.join(directory, "tp-flats")

    def create(self):
        shutil.rmtree(self.path, ignore_errors=True)
        self.db = self.sdk.Database(self.path)
        self.db.execute(
            f"CREATE COLLECTION t (id INT PRIMARY KEY, vector VECTOR({DIM}), bucket INT)"
            f" WITH (capacity = {ROWS + 500_000});"
        )

    def connect(self):
        pass

    def insert(self, rows):
        self.db.insert("t", [{"id": i, "vector": memoryview(v), "bucket": b} for i, v, b in rows])

    def search(self, q, where=None):
        return [r[0] for r in self.db.search("t", memoryview(q), k=K, where=where, returning=["id"])]

    def get(self, key):
        return self.db.execute("SELECT bucket FROM t WHERE id = ?;", [key])[0][0]

    def ready(self):
        from vs_pgvector import settle

        settle(self.search, self.queries)


class SQLite:
    processes = True

    def __init__(self, directory):
        self.path = os.path.join(directory, "tp.sqlite")

    def create(self):
        for end in ("", "-wal", "-shm"):
            if os.path.exists(self.path + end):
                os.remove(self.path + end)
        self.connect()
        self.db.execute("PRAGMA journal_mode = WAL")
        self.db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, bucket INT)")
        self.db.execute(f"CREATE VIRTUAL TABLE v USING vec0(id INTEGER PRIMARY KEY, vector float[{DIM}], bucket INT)")

    def connect(self):
        import sqlite3

        import sqlite_vec

        self.db = sqlite3.connect(self.path, timeout=60, isolation_level=None)
        self.db.enable_load_extension(True)
        self.db.load_extension(os.environ.get("SQLITE_VEC") or sqlite_vec.loadable_path())
        self.db.execute("PRAGMA synchronous = FULL")
        self.db.execute("PRAGMA mmap_size = 8000000000")

    def insert(self, rows):
        self.db.execute("BEGIN IMMEDIATE")
        self.db.executemany("INSERT INTO t VALUES (?, ?)", [(i, b) for i, _, b in rows])
        self.db.executemany("INSERT INTO v (id, vector, bucket) VALUES (?, ?, ?)", [(i, v.tobytes(), b) for i, v, b in rows])
        self.db.execute("COMMIT")

    def search(self, q, where=None):
        # The vectors have length 1, so the nearest by L2 (the distance that
        # sqlite-vec has AVX code for) is the nearest by dot product.
        extra = f"AND {where}" if where else ""
        return [r[0] for r in self.db.execute(f"SELECT id FROM v WHERE vector MATCH ? AND k = {K} {extra}", (q.tobytes(),))]

    def get(self, key):
        return self.db.execute("SELECT bucket FROM t WHERE id = ?", (key,)).fetchone()[0]

    def ready(self):
        self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")


class Postgres:
    processes = True

    def __init__(self, directory, hnsw):
        self.hnsw = hnsw

    def create(self):
        import psycopg

        with psycopg.connect(DSN, autocommit=True) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        self.connect()
        self.db.execute("DROP TABLE IF EXISTS tp")
        self.db.execute(f"CREATE TABLE tp (id int PRIMARY KEY, vector vector({DIM}), bucket int)")

    def connect(self):
        import psycopg
        from pgvector.psycopg import register_vector

        self.db = psycopg.connect(DSN, autocommit=True)
        register_vector(self.db)
        self.db.execute(f"SET hnsw.ef_search = {EF}")

    def insert(self, rows):
        if len(rows) == 1:
            self.db.execute("INSERT INTO tp VALUES (%s, %s, %s)", rows[0], prepare=True, binary=True)
            return
        with self.db.cursor().copy("COPY tp FROM STDIN WITH (FORMAT BINARY)") as copy:
            copy.set_types(["int4", "vector", "int4"])
            for row in rows:
                copy.write_row(row)

    def search(self, q, where=None):
        where = f"WHERE {where}" if where else ""
        sql = f"SELECT id FROM tp {where} ORDER BY vector <#> %s LIMIT {K}"
        return [r[0] for r in self.db.execute(sql, (q,), prepare=True, binary=True)]

    def get(self, key):
        return self.db.execute("SELECT bucket FROM tp WHERE id = %s", (key,), prepare=True).fetchone()[0]

    def ready(self):
        if self.hnsw:
            self.db.execute("CREATE INDEX ON tp USING hnsw (vector vector_ip_ops)")
        self.db.execute("CREATE INDEX ON tp (bucket)")
        self.db.execute("VACUUM ANALYZE tp")
        self.db.execute("CHECKPOINT")


def client(system, op, directory, base, gate, seconds, out):
    """One client doing `op` over and over; reports how many and how long each took."""
    if system.processes:
        system.connect()
    queries = np.load(os.path.join(directory, "queries.npy"))
    rng = np.random.default_rng(base)
    if op == "insert":
        spare = np.load(os.path.join(directory, "rows.npy"), mmap_mode="r")[ROWS:]
        spare = np.array(spare[rng.integers(0, len(spare), 500)])
    keys = [int(k) for k in rng.integers(0, ROWS, 1000)]

    def once(n):
        if op == "search":
            system.search(queries[(base + n) % len(queries)])
        elif op == "search 1%":
            system.search(queries[(base + n) % len(queries)], "bucket < 10")
        elif op == "get by key":
            system.get(keys[n % len(keys)])
        else:
            system.insert([(base + n, spare[n % len(spare)], int(n % 1000))])

    warm = 0 if op == "insert" else 5
    for n in range(warm):
        once(n)
    gate.wait()
    times, end = [], time.perf_counter() + seconds
    while (start := time.perf_counter()) < end:
        once(len(times))
        times.append(time.perf_counter() - start)
    out.put((op, times))


def together(system, ops, directory, bases):
    """Runs one client for each entry of `ops` at the same time."""
    if system.processes:
        ctx = multiprocessing.get_context("fork")
        gate, out, make = ctx.Barrier(len(ops)), ctx.Queue(), ctx.Process
    else:
        import queue

        gate, out, make = threading.Barrier(len(ops)), queue.Queue(), threading.Thread
    workers = [make(target=client, args=(system, op, directory, next(bases), gate, SECONDS, out)) for op in ops]
    for w in workers:
        w.start()
    results = [out.get(timeout=120) for _ in workers]
    for w in workers:
        w.join()
    rows = {}
    for op in dict.fromkeys(ops):
        times = np.concatenate([t for o, t in results if o == op]) * 1000
        rows[op] = {"per_s": len(times) / SECONDS, "p50": float(np.percentile(times, 50)), "p99": float(np.percentile(times, 99))}
    return rows


def run(name, directory):
    system = {
        "flats": lambda: Flats(directory),
        "sqlite": lambda: SQLite(directory),
        "pg-hnsw": lambda: Postgres(directory, True),
        "pg-exact": lambda: Postgres(directory, False),
    }[name]()
    rows = np.load(os.path.join(directory, "rows.npy"), mmap_mode="r")
    buckets = np.load(os.path.join(directory, "buckets.npy"))
    queries = np.load(os.path.join(directory, "queries.npy"))
    system.create()
    table = np.array(rows[:ROWS])
    batches = [[(i, table[i], int(buckets[i])) for i in range(at, min(at + 10_000, ROWS))] for at in range(0, ROWS, 10_000)]
    start = time.time()
    for batch in batches:
        system.insert(batch)
    out = {"load_per_s": ROWS / (time.time() - start), "runs": []}
    system.queries = queries
    start = time.time()
    system.ready()
    out["index_s"] = time.time() - start
    # Compare scores, not ids: either of two equal rows counts.
    found = 0
    for q in queries[:50]:
        scores = table @ q
        worst = np.partition(scores, -K)[-K]
        found += sum(scores[i] >= worst - 1e-5 for i in set(system.search(q)))
    out["recall"] = found / (50 * K)
    del batches, table
    print({k: v for k, v in out.items() if k != "runs"}, flush=True)
    if system.processes:
        system.db.close()
    bases = itertools.count(10_000_000, 1_000_000)
    for op in OPS:
        for clients in CLIENTS:
            result = together(system, [op] * clients, directory, bases)[op]
            out["runs"].append({"op": op, "clients": clients, **result})
            print(out["runs"][-1], flush=True)
    for op, result in together(system, ["search"] * 8 + ["insert"] * 8, directory, bases).items():
        out["runs"].append({"op": f"{op}, mixed", "clients": 8, **result})
        print(out["runs"][-1], flush=True)
    with open(os.path.join(directory, f"tp-{name}.json"), "w") as f:
        json.dump(out, f, indent=1)


def report(directory):
    names = [n for n in ("flats", "sqlite", "pg-exact", "pg-hnsw") if os.path.exists(os.path.join(directory, f"tp-{n}.json"))]
    data = {n: json.load(open(os.path.join(directory, f"tp-{n}.json"))) for n in names}
    print(f"{'per second (median ms / p99 ms)':<32}" + "".join(f"{n:>26}" for n in names))
    print(f"{'bulk load, rows':<32}" + "".join(f"{data[n]['load_per_s']:>26,.0f}" for n in names))
    print(f"{'index build, s':<32}" + "".join(f"{data[n]['index_s']:>26.1f}" for n in names))
    print(f"{'recall':<32}" + "".join(f"{data[n]['recall']:>26.1%}" for n in names))
    for i, r in enumerate(data[names[0]]["runs"]):
        cells = []
        for n in names:
            c = data[n]["runs"][i]
            latency = f"({c['p50']:.2f} / {c['p99']:.1f})"
            cells.append(f"{c['per_s']:>10,.0f} {latency:>15}")
        print(f"{r['op'] + ', ' + str(r['clients']) + ' clients':<32}" + "".join(cells))


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("flats", "sqlite", "pg-hnsw", "pg-exact", "report"):
        sys.exit(__doc__)
    report(sys.argv[2]) if sys.argv[1] == "report" else run(*sys.argv[1:])
