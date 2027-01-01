package io.github.luisurdanetaw.flats;

import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_LONG;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.ref.Cleaner;
import java.lang.ref.Reference;
import java.nio.file.Path;
import java.time.Duration;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.function.ToIntFunction;

/**
 * An open Flats database. Safe to share between threads; a directory can be
 * open only once at a time, so share the one you have.
 *
 * <pre>{@code
 * try (Database db = Database.open(Path.of("my-db"))) {
 *     db.execute("CREATE COLLECTION docs (id TEXT PRIMARY KEY, vector VECTOR(3)) "
 *             + "WITH (capacity = 10000);");
 *     db.insert("docs", List.of(Map.of("id", "d1", "vector", new float[] {1, 0, 0})));
 *     for (Row hit : db.search("docs", new float[] {1, 0, 0}).returning("id", "score").run()) {
 *         System.out.println(hit);
 *     }
 * }
 * }</pre>
 */
public final class Database implements AutoCloseable {
    /** Rows per batch in {@link #insert} and {@link #upsert}; each batch is atomic. */
    public static final int BATCH_ROWS = 10_000;

    /** Rows a {@link Cursor} reads at a time unless told otherwise. */
    public static final int DEFAULT_CHUNK_ROWS = 1_000;

    /** Releases what the caller forgot to close. */
    static final Cleaner CLEANER = Cleaner.create();

    /**
     * The native handle and the calls in flight on it, so closing can wait for
     * them instead of freeing the handle under a call on another thread.
     * Separate from the Database so a Cleaner can own it.
     */
    private static final class Handle implements Runnable {
        private final MemorySegment db;
        private int active;
        private boolean closed;

        Handle(MemorySegment db) {
            this.db = db;
        }

        void call(ToIntFunction<MemorySegment> function) {
            synchronized (this) {
                if (closed) {
                    throw new FlatsException.InvalidArgument("database is closed");
                }
                active++;
            }
            try {
                // Checked before the lock below: a virtual thread may change
                // carrier there, and the error message belongs to this one.
                Native.check(function.applyAsInt(db));
            } finally {
                synchronized (this) {
                    active--;
                    notifyAll();
                }
            }
        }

        synchronized boolean isClosed() {
            return closed;
        }

        /** Checkpoints and frees the handle once; the checkpoint's status. */
        int close() {
            synchronized (this) {
                if (closed) {
                    return 0;
                }
                closed = true; // refuses new calls
                boolean interrupted = false;
                while (active > 0) {
                    try {
                        wait();
                    } catch (InterruptedException e) {
                        interrupted = true; // the handle must still be freed
                    }
                }
                if (interrupted) {
                    Thread.currentThread().interrupt();
                }
            }
            return Native.close(db);
        }

        @Override
        public void run() {
            close();
        }
    }

    private final Handle handle;
    private final Cleaner.Cleanable cleanable;

    private Database(MemorySegment db) {
        this.handle = new Handle(db);
        this.cleanable = CLEANER.register(this, handle);
    }

    /**
     * Opens the database in {@code directory}, creating it if missing, and runs
     * crash recovery.
     *
     * @param directory where the database lives
     * @return the open database
     * @throws FlatsException.Engine if it is open elsewhere, or if a file is
     *     damaged beyond what the log can repair. No data is deleted then:
     *     restore a backup, or see {@link #openSalvage}
     */
    public static Database open(Path directory) {
        return open(directory, false);
    }

    /**
     * Opens a database that {@link #open} refuses because a file is damaged.
     * Each damaged collection comes back with only the rows written since its
     * last checkpoint; the damaged file is kept beside it. Prefer a backup.
     *
     * @param directory where the database lives
     * @return the open database, healthy from now on
     */
    public static Database openSalvage(Path directory) {
        return open(directory, true);
    }

    /** One call on the handle, which must not be cleaned up before it starts. */
    private void call(ToIntFunction<MemorySegment> function) {
        try {
            handle.call(function);
        } finally {
            Reference.reachabilityFence(this);
        }
    }

    private static MemorySegment path(Arena arena, Path path, String what) {
        return Values.cString(arena, path == null ? null : path.toString(), what);
    }

    private static Database open(Path directory, boolean salvage) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment path = path(arena, directory, "directory");
            MemorySegment out = arena.allocate(ADDRESS);
            Native.check(salvage ? Native.openSalvage(path, out) : Native.open(path, out));
            return new Database(out.get(ADDRESS, 0));
        }
    }

    /**
     * The version of the native library.
     *
     * @return for example {@code "0.1.0"}
     */
    public static String version() {
        return Native.cString(Native.version());
    }

    /**
     * Whether {@link #close} has been called.
     *
     * @return true once closed
     */
    public boolean isClosed() {
        return handle.isClosed();
    }

    /**
     * Checkpoints and closes. Waits for calls still running on other threads;
     * calls made afterwards throw. Idempotent. Data is safe without it: every
     * acknowledged write is already in the log.
     */
    @Override
    public void close() {
        try {
            Native.check(handle.close());
        } finally {
            cleanable.clean();
        }
    }

    /**
     * Runs one V-SQL statement and collects its rows. A write is durable when
     * this returns.
     *
     * <p>Write {@code ?} wherever a value goes and pass the values in
     * {@code params}. A parameter is never read as statement text, so nothing in
     * it can change what the statement does. Always pass outside input this way.
     *
     * @param sql the statement
     * @param params the values, in order: {@code int}, {@code long},
     *     {@code float}, {@code double}, {@code String}, or a vector as
     *     {@code float[]}, {@code double[]} or a collection of numbers
     * @return the rows; empty for a write
     */
    public Result execute(String sql, Object... params) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment statement = Values.cString(arena, sql, "sql");
            MemorySegment values = Values.params(arena, params);
            return Result.read(out -> call(
                    db -> Native.executeParams(db, statement, values, params.length, out)));
        }
    }

    /**
     * Like {@link #execute}, but reads the rows as you iterate, so memory stays
     * flat however many there are.
     *
     * @param sql the statement
     * @param params the values for its placeholders
     * @return a cursor to close when done
     */
    public Cursor query(String sql, Object... params) {
        return queryChunked(DEFAULT_CHUNK_ROWS, sql, params);
    }

    /**
     * {@link #query} with a chosen chunk size.
     *
     * @param chunkRows how many rows to read at a time, at least 1
     * @param sql the statement
     * @param params the values for its placeholders
     * @return a cursor to close when done
     */
    public Cursor queryChunked(int chunkRows, String sql, Object... params) {
        if (chunkRows < 1) {
            throw new FlatsException.InvalidArgument("chunkRows must be at least 1");
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment statement = Values.cString(arena, sql, "sql");
            MemorySegment values = Values.params(arena, params);
            MemorySegment out = arena.allocate(ADDRESS);
            call(db -> Native.query(db, statement, values, params.length, out));
            return new Cursor(out.get(ADDRESS, 0), chunkRows);
        }
    }

    /**
     * Starts a search for the rows nearest {@code vector} by dot product. For
     * cosine similarity, normalize vectors before inserting and searching.
     *
     * @param collection the collection to search
     * @param vector the query vector
     * @return a search to refine and then {@link Search#run}
     */
    public Search search(String collection, float[] vector) {
        return new Search(this, collection, vector);
    }

    /**
     * Inserts rows, each a map from column name to value with every column set.
     * Rows go in batches of {@link #BATCH_ROWS}. Each batch lands whole or not at
     * all; batches committed before a failure stay.
     *
     * @param collection the collection to insert into
     * @param rows the rows; read lazily
     * @return how many rows were inserted
     * @throws FlatsException.Engine if a primary key is taken
     */
    public long insert(String collection, Iterable<? extends Map<String, ?>> rows) {
        return write(collection, rows, false);
    }

    /**
     * Like {@link #insert}, but a row whose primary key is taken replaces the row
     * holding it, vector and all. A key repeated within one batch is refused.
     *
     * @param collection the collection to write to
     * @param rows the rows; read lazily
     * @return how many rows were written
     */
    public long upsert(String collection, Iterable<? extends Map<String, ?>> rows) {
        return write(collection, rows, true);
    }

    private long write(String collection, Iterable<? extends Map<String, ?>> rows, boolean upsert) {
        Values.identifier(collection, "collection");
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment name = Values.cString(arena, collection, "collection");
            MemorySegment out = arena.allocate(ADDRESS);
            call(db -> Native.batchNew(db, name, out));
            // A batch outlives its database safely (it then refuses commits), so
            // close() need not wait while the caller's iterator produces rows.
            MemorySegment batch = out.get(ADDRESS, 0);
            try {
                MemorySegment count = arena.allocate(JAVA_LONG);
                long total = 0;
                for (Map<String, ?> row : rows) {
                    addRow(batch, row);
                    if (Native.batchLen(batch) >= BATCH_ROWS) {
                        total += commit(batch, count, upsert);
                    }
                }
                if (Native.batchLen(batch) > 0) {
                    total += commit(batch, count, upsert);
                }
                return total;
            } finally {
                Native.batchFree(batch);
            }
        }
    }

    private static long commit(MemorySegment batch, MemorySegment count, boolean upsert) {
        Native.check(upsert ? Native.batchUpsert(batch, count) : Native.batchCommit(batch, count));
        return count.get(JAVA_LONG, 0);
    }

    private static void addRow(MemorySegment batch, Map<String, ?> row) {
        if (row == null) {
            throw new FlatsException.InvalidArgument("a row must not be null");
        }
        try (Arena arena = Arena.ofConfined()) {
            for (Map.Entry<String, ?> cell : row.entrySet()) {
                Object value = cell.getValue();
                String what = "column " + cell.getKey();
                MemorySegment column = Values.cString(arena, cell.getKey(), "a column name");
                if (Values.isInteger(value)) {
                    Native.check(Native.batchInt(batch, column, ((Number) value).longValue()));
                } else if (Values.isFloat(value)) {
                    Native.check(Native.batchFloat(batch, column, ((Number) value).doubleValue()));
                } else if (value instanceof String text) {
                    MemorySegment bytes = Values.utf8(arena, text, what);
                    Native.check(Native.batchText(batch, column, bytes, bytes.byteSize()));
                } else {
                    float[] vector = Values.vector(value, what);
                    if (vector == null) {
                        throw Values.unsupported(value, what);
                    }
                    // The C call takes no name for the vector, so a misspelled
                    // one would otherwise be accepted.
                    if (Native.batchColumnType(batch, column) != Native.TYPE_VECTOR) {
                        throw new FlatsException.InvalidArgument(what + " is not the collection's vector column");
                    }
                    Native.check(Native.batchVector(batch, Values.floats(arena, vector), vector.length));
                }
            }
        }
        Native.check(Native.batchEndRow(batch));
    }

    /**
     * The row holding a primary key, with every column, the vector included.
     *
     * @param collection the collection to read
     * @param key the key
     * @return the row, or empty if there is none
     */
    public Optional<Row> get(String collection, Object key) {
        List<ColumnInfo> columns = describe(collection);
        String names = String.join(", ", columns.stream().map(ColumnInfo::name).toList());
        Result found = execute("SELECT " + names + " FROM " + collection + " WHERE " + keyOf(columns) + " = ?;", key);
        return found.stream().findFirst();
    }

    /**
     * Deletes the row holding a primary key, if there is one.
     *
     * @param collection the collection to delete from
     * @param key the key
     */
    public void delete(String collection, Object key) {
        execute("DELETE FROM " + collection + " WHERE " + keyOf(describe(collection)) + " = ?;", key);
    }

    private static String keyOf(List<ColumnInfo> columns) {
        return columns.stream().filter(ColumnInfo::primaryKey).findFirst().orElseThrow().name();
    }

    /**
     * Every collection in the database.
     *
     * @return an unmodifiable list
     */
    public List<CollectionInfo> collections() {
        return Result.read(out -> call(db -> Native.collections(db, out))).stream()
                .map(row -> new CollectionInfo(row.getString("name"), row.getLong("dimension"),
                        row.getLong("capacity"), row.getLong("rows"), row.getString("primary_key")))
                .toList();
    }

    /**
     * A collection's columns, in declaration order.
     *
     * @param collection the collection's name
     * @return an unmodifiable list
     * @throws FlatsException.Query if there is no such collection
     */
    public List<ColumnInfo> describe(String collection) {
        Values.identifier(collection, "collection");
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment name = Values.cString(arena, collection, "collection");
            return Result.read(out -> call(db -> Native.describe(db, name, out))).stream()
                    .map(row -> new ColumnInfo(row.getString("column"), row.getString("type"),
                            row.getLong("primary_key") != 0))
                    .toList();
        }
    }

    /**
     * Stops every statement running on this database now, on any thread, with
     * {@link FlatsException.Interrupted}. Later statements are unaffected.
     */
    public void interrupt() {
        call(Native::interrupt);
    }

    /**
     * Stops any later statement that runs longer than {@code timeout} with
     * {@link FlatsException.Interrupted}.
     *
     * @param timeout the limit, rounded up to a millisecond, or {@code null} for
     *     none (the default)
     */
    public void setTimeout(Duration timeout) {
        if (timeout != null && !timeout.isPositive()) {
            throw new FlatsException.InvalidArgument("timeout must be positive, or null for none");
        }
        long ms = timeout == null ? -1 : timeout.plusNanos(999_999).toMillis();
        call(db -> Native.setStatementTimeoutMs(db, ms));
    }

    /**
     * Chooses whether searches may rule rows out only by bounds that hold in
     * every case. By default, searches of large collections first use a faster
     * bound that makes at most one search in a trillion miss a row of its
     * answer; scores and order are exact either way. Applies to searches
     * started after the call, until the database is closed.
     *
     * @param strict {@code true} to allow only bounds that cannot fail
     */
    public void setStrictSearch(boolean strict) {
        call(db -> Native.setStrictSearch(db, strict ? 1 : 0));
    }

    /**
     * Writes a consistent copy of the database while it stays open. Restore it
     * by opening the copy.
     *
     * @param destination a directory that is missing or empty
     */
    public void backup(Path destination) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment path = path(arena, destination, "destination");
            call(db -> Native.backup(db, path));
        }
    }
}
