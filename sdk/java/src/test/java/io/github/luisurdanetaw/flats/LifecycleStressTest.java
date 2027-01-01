package io.github.luisurdanetaw.flats;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.stream.IntStream;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.junit.jupiter.api.io.TempDir;

/**
 * Closing, interrupting and abandoning things at the worst moments.
 *
 * <p>Workers insert, search, read cursors and interrupt on one database while it
 * is closed under them. Whatever the timing: nothing crashes or hangs and only
 * the documented exceptions come out; an insert that returned is there after
 * reopening and one that threw is not; and a cursor opened before the close
 * still reads its whole snapshot.
 *
 * <p>{@code FLATS_STRESS_ROUNDS} sets the rounds (default 10) and
 * {@code FLATS_STRESS_SEED} the first seed. Threads don't replay exactly from a
 * seed, so a failure may need several rounds to come back.
 */
@Timeout(value = 60, unit = TimeUnit.MINUTES, threadMode = Timeout.ThreadMode.SEPARATE_THREAD)
class LifecycleStressTest {
    private static final int ROUNDS = env("FLATS_STRESS_ROUNDS", 10);
    private static final int SEED = env("FLATS_STRESS_SEED", 0);
    private static final int WORKERS = 8;
    private static final int BASE = 300;
    private static final String SCHEMA =
            "CREATE COLLECTION t (id INT PRIMARY KEY, vector VECTOR(4), n INT) WITH (capacity = 1000000);";

    @TempDir
    Path tmp;

    private static int env(String name, int otherwise) {
        String value = System.getenv(name);
        return value == null || value.isEmpty() ? otherwise : Integer.parseInt(value);
    }

    private static Map<String, Object> row(long id) {
        return Map.of("id", id, "vector", new float[] {id % 7, 1, 0, 1}, "n", id * 3);
    }

    private Database seeded(Path path) {
        Database db = Database.open(path);
        db.execute(SCHEMA);
        db.insert("t", IntStream.range(0, BASE).mapToObj(LifecycleStressTest::row).toList());
        return db;
    }

    /** Reopens: exactly the base rows and the ones whose insert returned. */
    private static void check(Path path, Iterable<Long> landed, int seed) {
        try (Database db = Database.open(path)) {
            Map<Long, Long> stored = new HashMap<>();
            db.execute("SELECT id, n FROM t;").forEach(r -> stored.put(r.getLong("id"), r.getLong("n")));
            for (long id = 0; id < BASE; id++) {
                assertEquals(id * 3, stored.remove(id), "seed " + seed + ": lost row " + id);
            }
            for (long id : landed) {
                assertEquals(id * 3, stored.remove(id), "seed " + seed + ": lost row " + id);
            }
            assertTrue(stored.isEmpty(), "seed " + seed + ": rows whose insert threw: " + stored.keySet());
        }
    }

    private static void work(Database db, Random rng, long from, ConcurrentLinkedQueue<Long> landed) {
        long next = from;
        while (true) {
            try {
                int what = rng.nextInt(10);
                if (what < 4) {
                    List<Map<String, Object>> rows = new ArrayList<>();
                    List<Long> ids = new ArrayList<>();
                    for (int i = rng.nextInt(20); i >= 0; i--) {
                        ids.add(next);
                        rows.add(row(next++));
                    }
                    assertEquals(rows.size(), db.insert("t", rows));
                    landed.addAll(ids);
                } else if (what < 6) {
                    Result hits = db.search("t", new float[] {1, 0, 0, 0}).top(5).returning("id", "n").run();
                    assertEquals(5, hits.size());
                    hits.forEach(r -> assertEquals(r.getLong("id") * 3, r.getLong("n")));
                } else if (what < 9) {
                    Cursor cursor = db.queryChunked(1 + rng.nextInt(60), "SELECT id, n FROM t;");
                    if (rng.nextInt(10) < 3) {
                        cursor.next(); // abandoned half-read, for the Cleaner
                        continue;
                    }
                    Thread.sleep(rng.nextInt(5)); // let a close in between
                    Set<Long> seen = new HashSet<>();
                    cursor.forEachRemaining(r -> {
                        assertEquals(r.getLong("id") * 3, r.getLong("n"));
                        assertTrue(seen.add(r.getLong("id")), "a row twice");
                    });
                    for (long id = 0; id < BASE; id++) {
                        assertTrue(seen.contains(id), "a cursor missed row " + id);
                    }
                } else if (rng.nextInt(10) < 3) {
                    db.interrupt();
                } else if (rng.nextInt(20) == 0) {
                    System.gc();
                }
            } catch (FlatsException.InvalidArgument | FlatsException.Interrupted e) {
                // Only a closed database or an interrupt may stop a call.
                if (e instanceof FlatsException.InvalidArgument && !db.isClosed()) {
                    throw e;
                }
                if (db.isClosed()) {
                    return;
                }
            } catch (InterruptedException e) {
                throw new IllegalStateException(e);
            }
        }
    }

    private void closeUnder(ExecutorService pool, int seed) throws Exception {
        Path path = Files.createTempDirectory(tmp, "round").resolve("db");
        Random rng = new Random(seed);
        Database db = seeded(path);
        ConcurrentLinkedQueue<Long> landed = new ConcurrentLinkedQueue<>();
        List<Future<?>> tasks = new ArrayList<>();
        for (int i = 0; i < WORKERS; i++) {
            Random own = new Random(rng.nextLong());
            long from = (i + 1) * 100_000L;
            tasks.add(pool.submit(() -> work(db, own, from, landed)));
        }
        Thread.sleep(rng.nextInt(100));
        for (int i = rng.nextInt(3); i >= 0; i--) {
            tasks.add(pool.submit(db::close));
        }
        for (Future<?> task : tasks) {
            task.get(60, TimeUnit.SECONDS);
        }
        // A second close may return before the first is done with the files.
        db.close();
        check(path, landed, seed);
    }

    @Test
    void closingUnderThreads() throws Exception {
        try (ExecutorService pool = Executors.newCachedThreadPool()) {
            for (int seed = SEED; seed < SEED + ROUNDS; seed++) {
                closeUnder(pool, seed);
            }
        }
    }

    @Test
    void closingUnderVirtualThreads() throws Exception {
        try (ExecutorService pool = Executors.newVirtualThreadPerTaskExecutor()) {
            for (int seed = SEED; seed < SEED + ROUNDS; seed++) {
                closeUnder(pool, seed);
            }
        }
    }

    @Test
    void closingUnderShortCalls() throws Exception {
        // As many calls as possible at the instant of closing. Database must
        // refuse the late ones itself: "the database is closed" is the C
        // library's answer, to a call that was given a freed handle.
        Path path = Files.createTempDirectory(tmp, "short").resolve("db");
        seeded(path).close();
        try (ExecutorService pool = Executors.newCachedThreadPool()) {
            for (int round = 0; round < 10 * ROUNDS; round++) {
                Database db = Database.open(path);
                CountDownLatch running = new CountDownLatch(WORKERS);
                List<Future<?>> tasks = new ArrayList<>();
                for (int i = 0; i < WORKERS; i++) {
                    tasks.add(pool.submit(() -> {
                        try {
                            while (true) {
                                db.execute("SELECT id FROM t WHERE id = 1;");
                                running.countDown();
                            }
                        } catch (FlatsException.InvalidArgument e) {
                            assertEquals("database is closed", e.getMessage());
                        }
                    }));
                }
                running.await();
                db.close();
                for (Future<?> task : tasks) {
                    task.get(60, TimeUnit.SECONDS);
                }
            }
        }
    }

    @Test
    void closingACursorWhileAnotherThreadReadsIt() throws Exception {
        // Out of contract for the rows, but it must never reach freed memory.
        Path path = Files.createTempDirectory(tmp, "cursor").resolve("db");
        try (Database db = Database.open(path); ExecutorService pool = Executors.newCachedThreadPool()) {
            db.execute(SCHEMA);
            db.insert("t", IntStream.range(0, 20_000).mapToObj(LifecycleStressTest::row).toList());
            for (int i = 0; i < 10 * ROUNDS; i++) {
                Cursor cursor = db.queryChunked(5_000, "SELECT id, n FROM t;");
                Future<?> reader = pool.submit(() -> {
                    try {
                        cursor.forEachRemaining(r -> assertEquals(r.getLong("id") * 3, r.getLong("n")));
                    } catch (NullPointerException | java.util.NoSuchElementException e) {
                        // The iterator was closed between its own two steps.
                    }
                });
                Thread.sleep(0, i % 10 * 100_000);
                cursor.close();
                reader.get(60, TimeUnit.SECONDS);
            }
        }
    }

    @Test
    void droppingEverythingWithoutClosing() throws IOException, InterruptedException {
        for (int seed = SEED; seed < SEED + ROUNDS; seed++) {
            Path path = Files.createTempDirectory(tmp, "dropped").resolve("db");
            abandon(path, new Random(seed));
            // Refused as "open elsewhere" until the Cleaner has closed it.
            for (int tries = 0; ; tries++) {
                System.gc();
                try {
                    Database.open(path).close();
                    break;
                } catch (FlatsException.Engine e) {
                    if (tries == 200) {
                        throw e;
                    }
                    Thread.sleep(20);
                }
            }
            check(path, List.of(1000L), seed);
        }
    }

    private void abandon(Path path, Random rng) {
        Database db = seeded(path);
        for (int i = 0; i < 5; i++) {
            db.queryChunked(1 + rng.nextInt(400), "SELECT id FROM t;").next();
        }
        db.insert("t", List.of(row(1000)));
    }
}
