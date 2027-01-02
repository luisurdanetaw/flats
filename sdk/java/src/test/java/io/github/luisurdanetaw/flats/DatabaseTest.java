package io.github.luisurdanetaw.flats;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.NoSuchElementException;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.stream.IntStream;
import java.util.stream.Stream;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.junit.jupiter.api.io.TempDir;

@Timeout(value = 120, unit = TimeUnit.SECONDS)
class DatabaseTest {
    private static final String SCHEMA = "CREATE COLLECTION docs (id TEXT PRIMARY KEY, vector VECTOR(2), n INT, "
            + "f FLOAT) WITH (capacity = 50000);";

    @TempDir
    Path tmp;

    private Database db;

    @BeforeEach
    void open() {
        db = Database.open(tmp.resolve("db"));
        db.execute(SCHEMA);
    }

    @AfterEach
    void close() {
        db.close();
    }

    private static Map<String, Object> row(String id, float x, float y, long n, double f) {
        return Map.of("id", id, "vector", new float[] {x, y}, "n", n, "f", f);
    }

    private void insertThree() {
        assertEquals(3, db.insert("docs", List.of(row("a", 1, 0, 1, 0.5), row("b", 0, 1, 2, 1.5),
                row("c", 0.5f, 0.5f, 3, 2.5))));
    }

    private void insertMany(int count) {
        Iterable<Map<String, Object>> rows = () -> IntStream.range(0, count)
                .mapToObj(i -> row("k" + i, 1, i, i, i)).iterator();
        assertEquals(count, db.insert("docs", rows));
    }

    // -- packaging ----------------------------------------------------------

    @Test
    void theJarCarriesTheNativeLibrary() {
        // The other tests would pass through FLATS_LIBRARY without it.
        String resource = "native/linux-" + System.getProperty("os.arch") + "/libflats_c.so";
        assertNotNull(Database.class.getResource(resource), resource);
    }

    @Test
    void version() {
        assertTrue(Database.version().matches("\\d+\\.\\d+\\.\\d+.*"), Database.version());
    }

    // -- statements ---------------------------------------------------------

    @Test
    void everyTypeRoundTrips() {
        float[] vector = {1e-38f, -0.1f};
        db.insert("docs", List.of(Map.of("id", "a", "vector", vector, "n", Long.MIN_VALUE, "f", 0.1)));
        Result res = db.execute("SELECT id, vector, n, f FROM docs;");
        assertEquals(List.of("id", "vector", "n", "f"), res.columns());
        Row row = res.get(0);
        assertEquals("a", row.getString("id"));
        assertArrayEquals(vector, row.getVector("vector"));
        assertEquals(Long.MIN_VALUE, row.getLong("n"));
        assertEquals(0.1, row.getDouble("f"));
        assertThrows(IllegalArgumentException.class, () -> row.getLong("id"));
        assertThrows(IllegalArgumentException.class, () -> row.get("nope"));
        assertThrows(UnsupportedOperationException.class, () -> res.rows().clear());
    }

    @Test
    void aWriteReturnsAnEmptyResult() {
        Result res = db.execute("DELETE FROM docs WHERE n = 1;");
        assertTrue(res.isEmpty());
        assertEquals(List.of(), res.columns());
    }

    @Test
    void textRoundTripsUnicodeAndNul() {
        for (String text : List.of("", "héllo", "日本語", "🦀 \uD83D\uDE00", "a\0b", "it's; -- \"")) {
            db.upsert("docs", List.of(Map.of("id", text, "vector", new float[] {1, 0}, "n", 1, "f", 1.0)));
            assertEquals(text, db.get("docs", text).orElseThrow().getString("id"));
        }
    }

    @Test
    void textThatIsNotUnicodeIsRefusedNotMangled() {
        assertThrows(FlatsException.InvalidArgument.class, () -> db.get("docs", "\uD83D"));
        assertThrows(FlatsException.InvalidArgument.class, () -> db.insert("docs", List.of(row("\uDE00", 1, 0, 1, 1))));
    }

    @Test
    void aNulInAStatementIsRefusedNotTruncatedAt() {
        insertThree();
        assertThrows(FlatsException.InvalidArgument.class, () -> db.execute("DELETE FROM docs WHERE n > 0;\0 AND n > 5;"));
        assertEquals(3, db.execute("SELECT id FROM docs;").size());
    }

    @Test
    void parameters() {
        assertTrue(db.execute("INSERT INTO docs (id, vector, n, f) VALUES (?, ?, ?, ?);",
                "a", List.of(1, 0.5), 7, 2.5f).isEmpty());
        assertEquals("a", db.execute("SELECT id FROM docs WHERE n = ? AND f > ?;", (short) 7, 2.0).get(0).get(0));
        assertArrayEquals(new float[] {1, 0.5f}, db.get("docs", "a").orElseThrow().getVector("vector"));
        db.execute("UPDATE docs SET vector = ? WHERE id = ?;", new double[] {0, 1}, "a");
        assertArrayEquals(new float[] {0, 1}, db.get("docs", "a").orElseThrow().getVector("vector"));
        for (Object bad : new Object[] {null, true, 'x', new int[] {1}, List.of("x")}) {
            assertThrows(FlatsException.InvalidArgument.class,
                    () -> db.execute("SELECT id FROM docs WHERE n = ?;", new Object[] {bad}));
        }
        assertThrows(FlatsException.Query.class, () -> db.execute("SELECT id FROM docs WHERE n = ?;"));
    }

    @Test
    void aParameterIsNeverStatementText() {
        insertThree();
        String payload = "a' OR '1'='1";
        assertTrue(db.execute("SELECT id FROM docs WHERE id = ?;", payload).isEmpty());
        db.delete("docs", payload);
        assertEquals(3, db.execute("SELECT id FROM docs;").size());
    }

    @Test
    void errorsHaveTheirClassCodeAndMessage() {
        FlatsException.Query query = assertThrows(FlatsException.Query.class, () -> db.execute("SELEC;"));
        assertEquals(2, query.code());
        assertFalse(query.getMessage().isBlank());
        insertThree();
        FlatsException.Engine engine = assertThrows(FlatsException.Engine.class,
                () -> db.insert("docs", List.of(row("a", 1, 0, 1, 1))));
        assertTrue(engine.getMessage().contains("'a'"), engine.getMessage());
        assertThrows(FlatsException.InvalidArgument.class, () -> db.execute(null));
    }

    // -- insert, upsert, get, delete ----------------------------------------

    @Test
    void insertIsAllOrNothing() {
        assertThrows(FlatsException.Engine.class,
                () -> db.insert("docs", List.of(row("x", 1, 0, 1, 1), row("x", 0, 1, 2, 2))));
        assertEquals(0, db.execute("SELECT id FROM docs;").size());
    }

    @Test
    void badRowsAreRefused() {
        Map<String, Object> withNull = new HashMap<>(row("x", 1, 0, 1, 1));
        withNull.put("n", null);
        List<Map<String, Object>> bad = List.of(
                withNull,
                Map.of("id", "x", "vector", new float[] {1, 0}, "n", 1), // no f
                Map.of("id", "x", "vector", new float[] {1}, "n", 1, "f", 1.0),
                Map.of("id", "x", "vector", new float[] {}, "n", 1, "f", 1.0),
                Map.of("id", "x", "vector", new float[] {1, Float.NaN}, "n", 1, "f", 1.0),
                Map.of("id", "x", "vector", new float[] {1, 0}, "n", 1.5, "f", 1.0),
                Map.of("id", "x", "vector", new float[] {1, 0}, "n", true, "f", 1.0),
                Map.of("id", "x", "vectr", new float[] {1, 0}, "n", 1, "f", 1.0),
                Map.of("id", "x", "vector", new float[] {1, 0}, "n", 1, "f", 1.0, "extra", 1));
        for (Map<String, Object> row : bad) {
            assertThrows(FlatsException.InvalidArgument.class, () -> db.insert("docs", List.of(row)), row.toString());
        }
        assertThrows(FlatsException.InvalidArgument.class, () -> db.insert("docs", Arrays.asList((Map<String, ?>) null)));
        assertEquals(0, db.execute("SELECT id FROM docs;").size());
        assertEquals(0, db.insert("docs", List.of()));
        assertThrows(FlatsException.class, () -> db.insert("nope", List.of(row("a", 1, 0, 1, 1))));
    }

    @Test
    void aLoadLargerThanABatch() {
        int count = Database.BATCH_ROWS * 2 + 1;
        insertMany(count);
        assertEquals(count, db.collections().get(0).rows());
    }

    @Test
    void upsertReplaces() {
        insertThree();
        assertEquals(2, db.upsert("docs", List.of(row("a", 0, 1, 10, 1), row("z", 1, 1, 20, 2))));
        assertEquals(10, db.get("docs", "a").orElseThrow().getLong("n"));
        assertEquals(4, db.execute("SELECT id FROM docs;").size());
        // A row that was read can be written back.
        Row a = db.get("docs", "a").orElseThrow();
        db.upsert("docs", List.of(a.toMap()));
        assertEquals(a, db.get("docs", "a").orElseThrow());
    }

    @Test
    void getAndDelete() {
        insertThree();
        assertTrue(db.get("docs", "nope").isEmpty());
        db.delete("docs", "nope");
        db.delete("docs", "a");
        assertTrue(db.get("docs", "a").isEmpty());
        assertTrue(db.get("docs", "b").isPresent());
    }

    @Test
    void collectionsAndDescribe() {
        insertThree();
        assertEquals(List.of(new CollectionInfo("docs", 2, 50000, 3, "id")), db.collections());
        assertEquals(List.of(new ColumnInfo("id", "TEXT", true), new ColumnInfo("vector", "VECTOR(2)", false),
                new ColumnInfo("n", "INT", false), new ColumnInfo("f", "FLOAT", false)), db.describe("docs"));
        assertThrows(FlatsException.Query.class, () -> db.describe("nope"));
    }

    // -- search -------------------------------------------------------------

    @Test
    void search() {
        insertThree();
        float[] query = {1, 0};
        Result hits = db.search("docs", query).top(2).returning("id", "score").run();
        assertEquals(List.of("a", "c"), hits.stream().map(r -> r.getString("id")).toList());
        assertEquals(1.0, hits.get(0).getDouble("score"));
        Result filtered = db.search("docs", query).where("n >= ? AND f < ?", 2, 2.0).run();
        assertEquals(List.of("b"), filtered.stream().map(r -> r.getString("id")).toList());
        assertEquals(3, db.search("docs", query).run().size());
    }

    @Test
    void searchRefusesBadInput() {
        assertThrows(FlatsException.InvalidArgument.class, () -> db.search("docs; DROP", new float[] {1, 0}));
        assertThrows(FlatsException.InvalidArgument.class, () -> db.search("docs", null));
        assertThrows(FlatsException.InvalidArgument.class,
                () -> db.search("docs", new float[] {1, 0}).returning("id FROM x").run());
        assertThrows(FlatsException.class, () -> db.search("docs", new float[] {Float.NaN, 0}).run());
        assertThrows(FlatsException.class, () -> db.search("docs", new float[] {1, 0, 0}).run());
        assertThrows(FlatsException.class, () -> db.search("docs", new float[] {1, 0}).top(-1).run());
    }

    // -- cursors ------------------------------------------------------------

    @Test
    void aCursorStreamsEveryRowOfOneSnapshot() {
        insertMany(2500);
        try (Cursor cursor = db.queryChunked(7, "SELECT n FROM docs WHERE n >= ?;", 100)) {
            assertEquals(List.of("n"), cursor.columns());
            db.execute("DELETE FROM docs WHERE n > ?;", 0);
            long sum = 0;
            int rows = 0;
            while (cursor.hasNext()) {
                sum += cursor.next().getLong("n");
                rows++;
            }
            assertEquals(2400, rows);
            assertEquals(IntStream.range(100, 2500).asLongStream().sum(), sum);
            assertThrows(NoSuchElementException.class, cursor::next);
        }
    }

    @Test
    void cursorEdges() {
        try (Cursor empty = db.query("SELECT id, n FROM docs;")) {
            assertEquals(List.of("id", "n"), empty.columns());
            assertFalse(empty.hasNext());
        }
        insertMany(2500);
        Cursor abandoned = db.query("SELECT n FROM docs;");
        abandoned.next();
        abandoned.close();
        abandoned.close();
        assertFalse(abandoned.hasNext());
        try (Stream<Row> rows = db.query("SELECT n FROM docs;").stream()) {
            assertEquals(2500, rows.count());
        }
        assertThrows(FlatsException.Query.class, () -> db.query("SELECT nope FROM docs;"));
        assertThrows(FlatsException.InvalidArgument.class, () -> db.queryChunked(0, "SELECT n FROM docs;"));
    }

    @Test
    void aCursorOutlivesItsDatabase() {
        insertMany(2500);
        try (Cursor cursor = db.queryChunked(10, "SELECT n FROM docs;")) {
            db.close();
            int rows = 0;
            for (; cursor.hasNext(); cursor.next()) {
                rows++;
            }
            assertEquals(2500, rows);
        }
    }

    // -- limits -------------------------------------------------------------

    @Test
    void interruptStopsARunningCursor() {
        insertMany(2500);
        Cursor cursor = db.queryChunked(1, "SELECT n FROM docs;");
        cursor.next();
        db.interrupt();
        FlatsException.Interrupted stopped = assertThrows(FlatsException.Interrupted.class, () -> {
            while (cursor.hasNext()) {
                cursor.next();
            }
        });
        assertEquals(5, stopped.code());
        assertFalse(cursor.hasNext());
        assertEquals(2500, db.execute("SELECT n FROM docs;").size());
    }

    @Test
    void aTimeoutStopsAStatement() throws InterruptedException {
        insertMany(2500);
        db.setTimeout(Duration.ofNanos(1)); // rounds up to 1 ms, not down to 0
        try (Cursor cursor = db.queryChunked(1, "SELECT n FROM docs;")) {
            Thread.sleep(20);
            assertThrows(FlatsException.Interrupted.class, () -> {
                while (cursor.hasNext()) {
                    cursor.next();
                }
            });
        }
        db.setTimeout(null);
        assertEquals(2500, db.execute("SELECT n FROM docs;").size());
        assertThrows(FlatsException.InvalidArgument.class, () -> db.setTimeout(Duration.ZERO));
    }

    @Test
    void strictSearchGivesTheSameAnswers() {
        insertMany(500);
        String sql = "SEARCH TOP 5 NEAREST TO [1.0, 1.0] FROM docs RETURNING n;";
        var want = db.execute(sql).rows();
        db.setStrictSearch(true);
        assertEquals(want, db.execute(sql).rows());
        db.setStrictSearch(false);
        assertEquals(want, db.execute(sql).rows());
    }

    // -- lifecycle ----------------------------------------------------------

    @Test
    void dataSurvivesReopening() {
        insertThree();
        db.close();
        db.close();
        assertTrue(db.isClosed());
        assertThrows(FlatsException.InvalidArgument.class, () -> db.execute("SELECT id FROM docs;"));
        assertThrows(FlatsException.InvalidArgument.class, () -> db.interrupt());
        db = Database.open(tmp.resolve("db"));
        assertEquals(3, db.execute("SELECT id FROM docs;").size());
    }

    @Test
    void openFailures() throws Exception {
        assertThrows(FlatsException.Engine.class, () -> Database.open(tmp.resolve("db"))); // locked
        Path file = Files.writeString(tmp.resolve("file"), "x");
        assertThrows(FlatsException.Engine.class, () -> Database.open(file));
        assertThrows(FlatsException.InvalidArgument.class, () -> Database.open(null));
    }

    @Test
    void backupAndRestore() {
        insertThree();
        Path copy = tmp.resolve("copy");
        db.backup(copy);
        try (Database restored = Database.open(copy)) {
            assertEquals(3, restored.execute("SELECT id FROM docs;").size());
        }
        assertThrows(FlatsException.Engine.class, () -> db.backup(copy));
        assertThrows(FlatsException.InvalidArgument.class, () -> db.backup(null));
    }

    @Test
    void salvageOpensADamagedDatabase() throws Exception {
        insertThree();
        db.close();
        Path store = tmp.resolve("db/collection-0/tuples.snap");
        byte[] bytes = Files.readAllBytes(store);
        bytes[bytes.length / 2] ^= (byte) 0xFF;
        Files.write(store, bytes);
        FlatsException.Engine refused = assertThrows(FlatsException.Engine.class, () -> Database.open(tmp.resolve("db")));
        assertTrue(refused.getMessage().contains("tuples.snap"), refused.getMessage());
        db = Database.openSalvage(tmp.resolve("db"));
        assertEquals(0, db.execute("SELECT id FROM docs;").size());
        db.close();
        db = Database.open(tmp.resolve("db"));
    }

    @Test
    void aForgottenDatabaseIsClosedByTheGarbageCollector() throws Exception {
        Path path = tmp.resolve("forgotten");
        openAndForget(path);
        for (int i = 0; ; i++) {
            System.gc();
            try {
                Database.open(path).close(); // refused while the first is open
                return;
            } catch (FlatsException.Engine locked) {
                assertTrue(i < 100, "never released");
                Thread.sleep(50);
            }
        }
    }

    private static void openAndForget(Path path) {
        assertFalse(Database.open(path).isClosed());
    }

    // -- threads ------------------------------------------------------------

    @Test
    void platformAndVirtualThreadsShareADatabase() throws Exception {
        for (ExecutorService pool : List.of(Executors.newFixedThreadPool(8),
                Executors.newVirtualThreadPerTaskExecutor())) {
            try (pool) {
                List<Future<?>> tasks = new ArrayList<>();
                for (int t = 0; t < 32; t++) {
                    String name = pool.getClass().getSimpleName() + t;
                    tasks.add(pool.submit(() -> {
                        for (int i = 0; i < 20; i++) {
                            String id = name + "_" + i;
                            db.insert("docs", List.of(row(id, 1, 0, i, i)));
                            assertEquals(i, db.get("docs", id).orElseThrow().getLong("n"));
                            // Each thread must see its own error message.
                            FlatsException e = assertThrows(FlatsException.Engine.class,
                                    () -> db.insert("docs", List.of(row(id, 1, 0, 0, 0))));
                            assertTrue(e.getMessage().contains("'" + id + "'"), e.getMessage());
                        }
                    }));
                }
                for (Future<?> task : tasks) {
                    task.get();
                }
            }
        }
        assertEquals(2 * 32 * 20, db.execute("SELECT id FROM docs;").size());
    }

    @Test
    void closingUnderLoadIsSafe() throws Exception {
        insertMany(2000);
        CountDownLatch running = new CountDownLatch(8);
        try (ExecutorService pool = Executors.newFixedThreadPool(8)) {
            List<Future<?>> tasks = new ArrayList<>();
            for (int t = 0; t < 8; t++) {
                String name = "t" + t;
                tasks.add(pool.submit(() -> {
                    for (int i = 0; ; i++) {
                        try {
                            db.search("docs", new float[] {1, 0}).run();
                            db.upsert("docs", List.of(row(name, 1, 0, i, i)));
                        } catch (FlatsException.InvalidArgument closed) {
                            assertTrue(db.isClosed());
                            return;
                        }
                        running.countDown();
                    }
                }));
            }
            running.await();
            db.close();
            for (Future<?> task : tasks) {
                task.get();
            }
        }
    }

    @Test
    void closingInsideAnInsertDoesNotDeadlock() {
        Iterable<Map<String, Object>> rows = () -> {
            db.close();
            return List.of(row("a", 1, 0, 1, 1)).iterator();
        };
        assertThrows(FlatsException.InvalidArgument.class, () -> db.insert("docs", rows));
    }
}
