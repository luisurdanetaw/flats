#!/usr/bin/env python3
"""Flats against pgvector: the same vectors, the same filters, the same machine.

    pip install numpy pyarrow "psycopg[binary]" pgvector
    cargo build --release -p flats-c
    docker run -d --name flats-bench-pgvector -p 127.0.0.1:55432:5432 \\
        -e POSTGRES_PASSWORD=bench --shm-size 3g pgvector/pgvector:pg17 \\
        -c shared_buffers=2GB -c maintenance_work_mem=2GB -c work_mem=64MB \\
        -c max_parallel_maintenance_workers=7 -c effective_cache_size=4GB \\
        -c random_page_cost=1.1 -c jit=off -c max_wal_size=8GB
    python benches/vs_pgvector.py prepare DIR part-*.parquet   # rows, queries, truth
    python benches/vs_pgvector.py flats DIR
    python benches/vs_pgvector.py pg DIR
    python benches/vs_pgvector.py report DIR

The data is https://huggingface.co/datasets/Qdrant/arxiv-titles-instructorxl-embeddings
(768 dimensions). The queries are rows held out of it. Each row also gets a
random `bucket` from 0 to 999 to filter on.

Flats clients are threads, so run `flats` with a free-threaded Python (3.14t) or
the interpreter's lock limits its searches per second.

Every answer is scored against an exact search done with NumPy. Run one system
at a time (stop the container for `flats`): they compete for memory.

ROWS (300000) and QUERIES (200) can be set in the environment.
"""

import concurrent.futures
import json
import os
import sys
import time

import numpy as np

ROWS = int(os.environ.get("ROWS") or 300_000)
QUERIES = int(os.environ.get("QUERIES") or 200)
DSN = os.environ.get("PG_DSN") or "postgresql://postgres:bench@127.0.0.1:55432/postgres"
K = 10
DIM = 768
CLIENTS = 8
SECONDS = 4
#: name -> buckets below this pass (of 1000); None is no filter.
FILTERS = {"none": None, "10%": 100, "1%": 10, "0.1%": 1}


def load(directory):
    path = lambda name: os.path.join(directory, name)
    rows = np.load(path("rows.npy"), mmap_mode="r")
    return rows, np.load(path("queries.npy")), np.load(path("buckets.npy")), np.load(path("kth.npz"))


def prepare(directory, files):
    import pyarrow.parquet as pq

    os.makedirs(directory, exist_ok=True)
    need, parts, have = ROWS + QUERIES, [], 0
    for name in files:
        for batch in pq.ParquetFile(name).iter_batches(20_000, columns=["vector"]):
            flat = batch.column(0).flatten().to_numpy(zero_copy_only=False)
            parts.append(flat.reshape(-1, DIM).astype(np.float32))
            have += len(parts[-1])
            if have >= need:
                break
        if have >= need:
            break
    if have < need:
        sys.exit(f"only {have} rows in those files; {need} are needed")
    all_rows = np.concatenate(parts)[:need]
    del parts
    all_rows /= np.linalg.norm(all_rows, axis=1, keepdims=True)
    rng = np.random.default_rng(1)
    held = rng.choice(need, QUERIES, replace=False)
    keep = np.ones(need, bool)
    keep[held] = False
    queries, rows = all_rows[held], all_rows[keep]
    buckets = rng.integers(0, 1000, ROWS)
    # The score an answer must reach to be in the top 10. Comparing scores and
    # not ids, so that either of two equal rows counts.
    scores = np.concatenate([rows[i : i + 50_000] @ queries.T for i in range(0, ROWS, 50_000)]).T
    kth = {}
    for name, below in FILTERS.items():
        allowed = scores if below is None else scores[:, buckets < below]
        kth[name] = -np.partition(-allowed, K - 1, axis=1)[:, K - 1]
    np.save(os.path.join(directory, "rows.npy"), rows)
    np.save(os.path.join(directory, "queries.npy"), queries)
    np.save(os.path.join(directory, "buckets.npy"), buckets)
    np.savez(os.path.join(directory, "kth.npz"), **kth)


def recall(ids, query, rows, kth):
    """The share of the true top 10 that came back."""
    return sum(float(rows[i] @ query) >= kth - 1e-5 for i in set(ids)) / K


def measure(search, rows, queries, kth):
    """Latency of one client, and how good the answers are. The first pass over
    the queries warms the caches."""
    for q in queries:
        search(q)
    times, answers = [], []
    for q in queries:
        start = time.perf_counter()
        answers.append(search(q))
        times.append((time.perf_counter() - start) * 1000)
    return {
        "p50": float(np.percentile(times, 50)),
        "p99": float(np.percentile(times, 99)),
        "recall": float(np.mean([recall(a, q, rows, t) for a, q, t in zip(answers, queries, kth)])),
        "short": sum(len(a) < K for a in answers),
    }


def hammer(search, queries, offset):
    done, end = 0, time.time() + SECONDS
    while time.time() < end:
        search(queries[(offset + done) % len(queries)])
        done += 1
    return done / SECONDS


def settle(search, queries):
    """Search until it stops getting faster. The first search after an open
    starts building the 1-bit codes in the background; until they are ready,
    searches run without them. Returns about how long that took."""
    start, best, at = time.time(), float("inf"), 0.0
    while time.time() - start < at + 6:
        times = []
        for q in queries[:50]:
            t = time.perf_counter()
            search(q)
            times.append(time.perf_counter() - t)
        now = float(np.median(times))
        if now < best * 0.8:
            best, at = now, time.time() - start
    return at


def save(directory, name, result):
    with open(os.path.join(directory, f"{name}.json"), "w") as f:
        json.dump(result, f, indent=1)


def flats(directory):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../sdk/python"))
    import flats as sdk

    rows, queries, buckets, kth = load(directory)
    path = os.path.join(directory, "flats-db")
    fresh = not os.path.exists(path)
    db = sdk.Database(path)
    out = {"runs": []}
    if fresh:
        db.execute(
            f"CREATE COLLECTION t (id INT PRIMARY KEY, vector VECTOR({DIM}), bucket INT)"
            f" WITH (capacity = {len(rows)});"
        )
        start = time.time()
        db.insert("t", ({"id": i, "vector": memoryview(rows[i]), "bucket": int(buckets[i])} for i in range(len(rows))))
        out["load_s"] = time.time() - start
        db.close()
        db = sdk.Database(path)
        save(directory, "flats-load", {"load_s": out["load_s"]})
    with open(os.path.join(directory, "flats-load.json")) as f:
        out["load_s"] = json.load(f)["load_s"]
    out["index_s"] = settle(lambda q: db.search("t", memoryview(q), k=K, returning=["id"]), queries)
    out["disk_mb"] = sum(e.stat().st_blocks * 512 for d, _, _ in os.walk(path) for e in os.scandir(d) if e.is_file()) / 1e6
    for name, below in FILTERS.items():
        where = None if below is None else f"bucket < {below}"

        def search(q):
            return [row[0] for row in db.search("t", memoryview(q), k=K, where=where, returning=["id"])]

        run = {"filter": name, "setup": "exact", **measure(search, rows, queries, kth[name])}
        with concurrent.futures.ThreadPoolExecutor(CLIENTS) as pool:
            run["qps"] = sum(pool.map(lambda i: hammer(search, queries, i * 17), range(CLIENTS)))
        out["runs"].append(run)
        print(run, flush=True)
    db.close()
    save(directory, "flats", out)


def pg_connect(settings):
    import psycopg
    from pgvector.psycopg import register_vector

    conn = psycopg.connect(DSN, autocommit=True)
    register_vector(conn)
    for name, value in settings.items():
        conn.execute(f"SET {name} = {value}")
    return conn


def pg_searcher(settings, below):
    conn = pg_connect(settings)
    where = "" if below is None else f"WHERE bucket < {below}"
    sql = f"SELECT id FROM t {where} ORDER BY vector <#> %s LIMIT {K}"
    return conn, sql, lambda q: [r[0] for r in conn.execute(sql, (q,), prepare=True, binary=True)]


def pg_client(settings, below, queries, offset):
    conn, _, search = pg_searcher(settings, below)
    with conn:
        for q in queries[:20]:
            search(q)
        return hammer(search, queries, offset)


def pg(directory):
    rows, queries, buckets, kth = load(directory)
    import psycopg

    with psycopg.connect(DSN, autocommit=True) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.execute("CREATE EXTENSION IF NOT EXISTS pg_prewarm")
    conn = pg_connect({})
    one = lambda sql: conn.execute(sql).fetchone()[0]
    if one("SELECT to_regclass('t_hnsw')") is None:
        conn.execute("DROP TABLE IF EXISTS t")
        conn.execute(f"CREATE TABLE t (id int PRIMARY KEY, vector vector({DIM}), bucket int)")
        start = time.time()
        with conn.cursor().copy("COPY t FROM STDIN WITH (FORMAT BINARY)") as copy:
            copy.set_types(["int4", "vector", "int4"])
            for i in range(len(rows)):
                copy.write_row((i, rows[i], int(buckets[i])))
        load_s = time.time() - start
        start = time.time()
        conn.execute("CREATE INDEX t_hnsw ON t USING hnsw (vector vector_ip_ops)")
        index_s = time.time() - start
        conn.execute("CREATE INDEX t_bucket ON t (bucket)")
        conn.execute("VACUUM ANALYZE t")
        save(directory, "pg-load", {"load_s": load_s, "index_s": index_s})
    with open(os.path.join(directory, "pg-load.json")) as f:
        out = {**json.load(f), "runs": []}
    out["disk_mb"] = one("SELECT pg_total_relation_size('t')") / 1e6
    out["index_mb"] = one("SELECT pg_relation_size('t_hnsw')") / 1e6
    out["version"] = one("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
    conn.execute("SELECT pg_prewarm('t_hnsw'), pg_prewarm('t')")
    print({k: v for k, v in out.items() if k != "runs"}, flush=True)

    # The planner is free to pick: the HNSW index, or the index on `bucket`
    # and a sort, which is exact. `plan` says what it did. Iterative scans are
    # on by default since pgvector 1.0.
    setups = [(f"ef_search={ef}", {"hnsw.ef_search": ef}) for ef in (40, 100, 200, 400)]
    exact = [("exact (no HNSW)", {"enable_indexscan": "off"})]
    for name, below in FILTERS.items():
        for setup, settings in setups + exact:
            conn, sql, search = pg_searcher(settings, below)
            plan = "\n".join(r[0] for r in conn.execute("EXPLAIN " + sql, (queries[0],)))
            run = {"filter": name, "setup": setup, **measure(search, rows, queries if "exact" not in setup else queries[:40], kth[name])}
            run["plan"] = next(p for p in ("t_hnsw", "t_bucket", "Seq Scan") if p in plan)
            conn.close()
            with concurrent.futures.ProcessPoolExecutor(CLIENTS) as pool:
                jobs = [pool.submit(pg_client, settings, below, queries, i * 17) for i in range(CLIENTS)]
                run["qps"] = sum(j.result() for j in jobs)
            out["runs"].append(run)
            print(run, flush=True)
    save(directory, "pg", out)


def report(directory):
    for system in ("flats", "pg"):
        with open(os.path.join(directory, f"{system}.json")) as f:
            data = json.load(f)
        print(f"\n{system}: load {data['load_s']:.0f} s, index {data['index_s']:.0f} s, disk {data['disk_mb']:.0f} MB")
        print(f"{'filter':>6}  {'setup':<18} {'recall':>7} {'p50 ms':>7} {'p99 ms':>7} {'QPS':>6}  <10 rows  plan")
        for r in data["runs"]:
            print(
                f"{r['filter']:>6}  {r['setup']:<18} {r['recall']:7.1%} {r['p50']:7.2f} {r['p99']:7.2f} "
                f"{r['qps']:6.0f}  {r['short']:8}  {r.get('plan', '')}"
            )


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("prepare", "flats", "pg", "report"):
        sys.exit(__doc__)
    command, directory, *files = sys.argv[1:]
    prepare(directory, files) if command == "prepare" else globals()[command](directory)
