"""Closing, interrupting and abandoning things at the worst moments.

Workers insert, search, read cursors and interrupt on one database while it is
closed under them. Whatever the timing:

* nothing crashes or hangs, and only the documented errors come out;
* an insert that returned is there after reopening, and one that raised is not;
* a cursor opened before the close still reads every row of its snapshot.

``FLATS_STRESS_ROUNDS`` sets the rounds (default 10) and
``FLATS_STRESS_SEED`` the first seed. Threads don't replay exactly from a seed,
so a failure may need several rounds to come back.
"""

import asyncio
import faulthandler
import gc
import os
import random
import tempfile
import threading
import time
import unittest

import flats
import flats.aio

ROUNDS = int(os.environ.get("FLATS_STRESS_ROUNDS") or 10)
SEED = int(os.environ.get("FLATS_STRESS_SEED") or 0)
WORKERS = 6
#: Longer than any round can take: past it, something hangs.
HANG = 60

SCHEMA = "CREATE COLLECTION t (id INT PRIMARY KEY, vector VECTOR(4), n INT) WITH (capacity = 1000000);"
BASE = 300


def row(key):
    return {"id": key, "vector": [key % 7, 1, 0, 1], "n": key * 3}


def seeded(path):
    db = flats.Database(path)
    db.execute(SCHEMA)
    db.insert("t", [row(k) for k in range(BASE)])
    return db


def expected(error):
    """Only a closed database or an interrupt may stop a call."""
    closed = type(error) is flats.FlatsError and error.code == 1
    return closed or isinstance(error, flats.Interrupted)


class Log:
    """What the workers saw. Appending to a list is atomic."""

    def __init__(self):
        self.landed = []
        self.surprises = []


class TestLifecycleStress(unittest.TestCase):
    def setUp(self):
        self.arm()
        self.addCleanup(faulthandler.cancel_dump_traceback_later)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = os.path.join(tmp.name, "db")

    def arm(self):
        """Give up, with every thread's stack, unless this runs again soon."""
        faulthandler.dump_traceback_later(HANG * 2, exit=True)

    def check(self, log, seed):
        self.arm()
        self.assertEqual(log.surprises, [], f"seed {seed}")
        with flats.Database(self.path) as db:
            stored = dict(db.execute("SELECT id, n FROM t;"))
        for key in (*range(BASE), *log.landed):
            self.assertEqual(stored.pop(key, None), key * 3, f"seed {seed}: lost row {key}")
        self.assertEqual(stored, {}, f"seed {seed}: rows whose insert raised")

    def work(self, db, rng, keys, log):
        while True:
            what = rng.randrange(10)
            try:
                if what < 4:
                    batch = [next(keys) for _ in range(rng.randrange(1, 20))]
                    db.insert("t", [row(k) for k in batch])
                    log.landed += batch
                elif what < 6:
                    hits = db.search("t", [1, 0, 0, 0], k=5, returning=["id", "n"])
                    if any(n != key * 3 for key, n in hits) or len(hits) != 5:
                        log.surprises.append(f"search gave {list(hits)}")
                elif what < 9:
                    cursor = db.query("SELECT id, n FROM t;", chunk_rows=rng.randrange(1, 60))
                    if rng.random() < 0.3:
                        next(cursor)
                        del cursor  # abandoned half-read
                    else:
                        time.sleep(rng.random() / 200)  # let a close in between
                        seen = [key for key, n in cursor if n == key * 3]
                        if len(seen) != len(set(seen)) or not set(range(BASE)) <= set(seen):
                            log.surprises.append(f"a cursor gave {len(seen)} rows")
                elif rng.random() < 0.3:
                    db.interrupt()
                else:
                    gc.collect(0)
            except Exception as e:
                if not expected(e):
                    log.surprises.append(repr(e))
                    return
                if db.closed:
                    return

    def test_closing_under_threads(self):
        for seed in range(SEED, SEED + ROUNDS):
            with tempfile.TemporaryDirectory() as directory:
                self.path = os.path.join(directory, "db")
                rng, log, db = random.Random(seed), Log(), seeded(self.path)
                threads = []
                for i in range(WORKERS):
                    keys = iter(range((i + 1) * 100_000, (i + 2) * 100_000))
                    args = (db, random.Random(rng.random()), keys, log)
                    threads.append(threading.Thread(target=self.work, args=args, daemon=True))
                for t in threads:
                    t.start()
                time.sleep(rng.random() / 10)
                closers = [threading.Thread(target=db.close, daemon=True) for _ in range(rng.randrange(1, 4))]
                for t in closers:
                    t.start()
                for t in closers + threads:
                    t.join(HANG)
                    self.assertFalse(t.is_alive(), f"seed {seed}: a thread hangs")
                self.check(log, seed)

    def test_closing_under_tasks(self):
        async def work(db, rng, keys, log):
            while True:
                what = rng.randrange(8)
                try:
                    if what < 4:
                        batch = [next(keys) for _ in range(rng.randrange(1, 20))]
                        await db.insert("t", [row(k) for k in batch])
                        log.landed += batch
                    elif what < 5:
                        await db.search("t", [1, 0, 0, 0], k=5)
                    elif what < 7:
                        cursor = await db.query("SELECT id, n FROM t;", chunk_rows=rng.randrange(1, 60))
                        seen = 0
                        async for key, n in cursor:
                            seen += n == key * 3
                        if seen < BASE:
                            log.surprises.append(f"a cursor gave {seen} rows")
                    elif rng.random() < 0.3:
                        db.interrupt()
                    else:
                        await asyncio.sleep(0)
                except Exception as e:
                    if not expected(e):
                        log.surprises.append(repr(e))
                        return
                    if db.closed:
                        return

        async def one(seed, log):
            rng = random.Random(seed)
            db = await flats.aio.open(self.path)
            tasks = []
            for i in range(WORKERS):
                keys = iter(range((i + 1) * 100_000, (i + 2) * 100_000))
                tasks.append(asyncio.create_task(work(db, random.Random(rng.random()), keys, log)))
            await asyncio.sleep(rng.random() / 10)
            await asyncio.gather(*(db.close() for _ in range(rng.randrange(1, 4))))
            await asyncio.wait_for(asyncio.gather(*tasks), HANG)

        for seed in range(SEED, SEED + ROUNDS):
            with tempfile.TemporaryDirectory() as directory:
                self.path = os.path.join(directory, "db")
                seeded(self.path).close()
                log = Log()
                asyncio.run(one(seed, log))
                self.check(log, seed)

    def test_closing_a_cursor_whose_read_was_cancelled(self):
        # What `async with` does when the read inside it times out.
        async def main():
            db = await flats.aio.open(self.path)
            await db.execute(SCHEMA)
            await db.insert("t", [row(k) for k in range(20_000)])
            for i in range(200):
                self.arm()
                async with await db.query("SELECT id, n FROM t;", chunk_rows=10_000) as cursor:
                    for _ in range(10_000):
                        await cursor.__anext__()
                    read = asyncio.ensure_future(cursor.__anext__())  # the second chunk
                    await asyncio.sleep(i % 5 / 2000)
                    read.cancel()
            await db.close()

        asyncio.run(main())

    def test_a_cancelled_read_loses_no_rows(self):
        async def main():
            db = await flats.aio.open(self.path)
            await db.execute(SCHEMA)
            await db.insert("t", [row(k) for k in range(20_000)])
            for i in range(20):
                self.arm()
                cancelled, seen = 0, []
                cursor = await db.query("SELECT id FROM t;", chunk_rows=2_000)
                while True:
                    read = cursor.__anext__()
                    # A task only where a chunk is loaded: one per row is
                    # 800,000 turns of the event loop, minutes on a slow Mac.
                    if len(seen) % 2_000 == 0 and cancelled < 50:
                        read = asyncio.ensure_future(read)
                        await asyncio.sleep(i % 5 / 5000)
                        if read.cancel():
                            cancelled += 1
                            await asyncio.wait([read])
                            continue
                    try:
                        seen.append((await read)[0])
                    except StopAsyncIteration:
                        break
                self.assertEqual(sorted(seen), list(range(20_000)))
                self.assertGreater(cancelled, 0)
            await db.close()

        asyncio.run(main())

    def test_dropping_everything_without_closing(self):
        # The garbage collector closes in whatever order it likes: the
        # directory must be free again, and every row there.
        for seed in range(SEED, SEED + ROUNDS):
            with tempfile.TemporaryDirectory() as directory:
                self.path = os.path.join(directory, "db")
                rng, log = random.Random(seed), Log()
                db = seeded(self.path)
                cursors = [db.query("SELECT id FROM t;", chunk_rows=rng.randrange(1, 400)) for _ in range(5)]
                for cursor in cursors:
                    for _ in range(rng.randrange(3)):
                        next(cursor)
                db.insert("t", [row(1000)])
                log.landed.append(1000)
                cycle = [db, *rng.sample(cursors, 5)]
                cycle.append(cycle)
                del db, cursors, cursor, cycle
                gc.collect()
                self.check(log, seed)


if __name__ == "__main__":
    unittest.main()
