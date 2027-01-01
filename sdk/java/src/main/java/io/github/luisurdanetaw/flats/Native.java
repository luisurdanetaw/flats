package io.github.luisurdanetaw.flats;

import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_DOUBLE;
import static java.lang.foreign.ValueLayout.JAVA_INT;
import static java.lang.foreign.ValueLayout.JAVA_LONG;

import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemoryLayout;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.invoke.MethodHandle;

/**
 * The C ABI, one method per function of {@code sdk/c/include/flats.h} that the
 * SDK uses. {@code size_t} is a Java {@code long}: Flats supports 64-bit
 * platforms only.
 */
final class Native {
    static final int TYPE_INT = 1;
    static final int TYPE_FLOAT = 2;
    static final int TYPE_TEXT = 3;
    static final int TYPE_VECTOR = 4;

    /** {@code flats_param}, field for field. */
    static final MemoryLayout PARAM = MemoryLayout.structLayout(
            JAVA_INT.withName("type"),
            MemoryLayout.paddingLayout(4),
            JAVA_LONG.withName("int_value"),
            JAVA_DOUBLE.withName("float_value"),
            ADDRESS.withName("text"),
            JAVA_LONG.withName("text_len"),
            ADDRESS.withName("vector"),
            JAVA_LONG.withName("vector_len"));

    private static final Linker LINKER = Linker.nativeLinker();
    private static final SymbolLookup LIBRARY = NativeLibrary.load();

    private static final MethodHandle VERSION =
            bind("flats_version", FunctionDescriptor.of(ADDRESS));
    private static final MethodHandle LAST_ERROR =
            bind("flats_last_error", FunctionDescriptor.of(ADDRESS));
    private static final MethodHandle OPEN =
            bind("flats_open", FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS));
    private static final MethodHandle OPEN_SALVAGE =
            bind("flats_open_salvage", FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS));
    private static final MethodHandle CLOSE =
            bind("flats_close", FunctionDescriptor.of(JAVA_INT, ADDRESS));
    private static final MethodHandle COLLECTIONS =
            bind("flats_collections", FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS));
    private static final MethodHandle DESCRIBE =
            bind("flats_describe", FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, ADDRESS));
    private static final MethodHandle EXECUTE_PARAMS =
            bind("flats_execute_params", FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, ADDRESS, JAVA_LONG, ADDRESS));
    private static final MethodHandle QUERY =
            bind("flats_query", FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, ADDRESS, JAVA_LONG, ADDRESS));
    private static final MethodHandle CURSOR_NEXT =
            bind("flats_cursor_next", FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_LONG, ADDRESS));
    private static final MethodHandle CURSOR_FREE =
            bind("flats_cursor_free", FunctionDescriptor.ofVoid(ADDRESS));
    private static final MethodHandle BACKUP =
            bind("flats_backup", FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS));
    private static final MethodHandle INTERRUPT =
            bind("flats_interrupt", FunctionDescriptor.of(JAVA_INT, ADDRESS));
    private static final MethodHandle SET_STATEMENT_TIMEOUT_MS =
            bind("flats_set_statement_timeout_ms", FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_LONG));
    private static final MethodHandle SET_STRICT_SEARCH =
            bind("flats_set_strict_search", FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_INT));
    private static final MethodHandle RESULT_COLUMN_COUNT =
            bind("flats_result_column_count", FunctionDescriptor.of(JAVA_LONG, ADDRESS));
    private static final MethodHandle RESULT_COLUMN_NAME =
            bind("flats_result_column_name", FunctionDescriptor.of(ADDRESS, ADDRESS, JAVA_LONG));
    private static final MethodHandle RESULT_ROW_COUNT =
            bind("flats_result_row_count", FunctionDescriptor.of(JAVA_LONG, ADDRESS));
    private static final MethodHandle RESULT_TYPE =
            bind("flats_result_type", FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_LONG, JAVA_LONG));
    private static final MethodHandle RESULT_INT =
            bind("flats_result_int", FunctionDescriptor.of(JAVA_LONG, ADDRESS, JAVA_LONG, JAVA_LONG));
    private static final MethodHandle RESULT_FLOAT =
            bind("flats_result_float", FunctionDescriptor.of(JAVA_DOUBLE, ADDRESS, JAVA_LONG, JAVA_LONG));
    private static final MethodHandle RESULT_TEXT =
            bind("flats_result_text", FunctionDescriptor.of(ADDRESS, ADDRESS, JAVA_LONG, JAVA_LONG, ADDRESS));
    private static final MethodHandle RESULT_VECTOR =
            bind("flats_result_vector", FunctionDescriptor.of(ADDRESS, ADDRESS, JAVA_LONG, JAVA_LONG, ADDRESS));
    private static final MethodHandle RESULT_FREE =
            bind("flats_result_free", FunctionDescriptor.ofVoid(ADDRESS));
    private static final MethodHandle BATCH_NEW =
            bind("flats_batch_new", FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, ADDRESS));
    private static final MethodHandle BATCH_VECTOR =
            bind("flats_batch_vector", FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, JAVA_LONG));
    private static final MethodHandle BATCH_INT =
            bind("flats_batch_int", FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, JAVA_LONG));
    private static final MethodHandle BATCH_FLOAT =
            bind("flats_batch_float", FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, JAVA_DOUBLE));
    private static final MethodHandle BATCH_TEXT =
            bind("flats_batch_text", FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, ADDRESS, JAVA_LONG));
    private static final MethodHandle BATCH_COLUMN_TYPE =
            bind("flats_batch_column_type", FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS));
    private static final MethodHandle BATCH_END_ROW =
            bind("flats_batch_end_row", FunctionDescriptor.of(JAVA_INT, ADDRESS));
    private static final MethodHandle BATCH_LEN =
            bind("flats_batch_len", FunctionDescriptor.of(JAVA_LONG, ADDRESS));
    private static final MethodHandle BATCH_COMMIT =
            bind("flats_batch_commit", FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS));
    private static final MethodHandle BATCH_UPSERT =
            bind("flats_batch_upsert", FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS));
    private static final MethodHandle BATCH_FREE =
            bind("flats_batch_free", FunctionDescriptor.ofVoid(ADDRESS));

    private Native() {}

    private static MethodHandle bind(String name, FunctionDescriptor type) {
        MemorySegment symbol = LIBRARY.find(name)
                .orElseThrow(() -> new UnsatisfiedLinkError("flats: the native library has no " + name
                        + "; it is not the version this SDK was built for"));
        return LINKER.downcallHandle(symbol, type);
    }

    /**
     * Throws the matching {@link FlatsException} if {@code status} is a failure.
     *
     * <p>The C library keeps the message per OS thread, so this must directly
     * follow the failed call. Nothing here blocks, so a virtual thread stays on
     * its carrier between the two.
     */
    static void check(int status) {
        if (status != 0) {
            MemorySegment message = lastError();
            throw FlatsException.of(status, isNull(message) ? "flats error " + status : cString(message));
        }
    }

    static boolean isNull(MemorySegment pointer) {
        return pointer.address() == 0;
    }

    /** Copies a NUL-terminated UTF-8 string out of the library. */
    static String cString(MemorySegment pointer) {
        return pointer.reinterpret(Long.MAX_VALUE).getString(0);
    }

    /** A downcall declares {@code Throwable} but can only throw unchecked. */
    private static RuntimeException unexpected(Throwable t) {
        if (t instanceof Error e) {
            throw e;
        }
        if (t instanceof RuntimeException e) {
            throw e;
        }
        return new IllegalStateException(t);
    }

    static MemorySegment version() {
        try {
            return (MemorySegment) VERSION.invokeExact();
        } catch (Throwable t) {
            throw unexpected(t);
        }
    }

    static MemorySegment lastError() {
        try {
            return (MemorySegment) LAST_ERROR.invokeExact();
        } catch (Throwable t) {
            throw unexpected(t);
        }
    }

    static int open(MemorySegment path, MemorySegment out) {
        try {
            return (int) OPEN.invokeExact(path, out);
        } catch (Throwable t) {
            throw unexpected(t);
        }
    }

    static int openSalvage(MemorySegment path, MemorySegment out) {
        try {
            return (int) OPEN_SALVAGE.invokeExact(path, out);
        } catch (Throwable t) {
            throw unexpected(t);
        }
    }

    static int close(MemorySegment db) {
        try {
            return (int) CLOSE.invokeExact(db);
        } catch (Throwable t) {
            throw unexpected(t);
        }
    }

    static int collections(MemorySegment db, MemorySegment out) {
        try {
            return (int) COLLECTIONS.invokeExact(db, out);
        } catch (Throwable t) {
            throw unexpected(t);
        }
    }

    static int describe(MemorySegment db, MemorySegment collection, MemorySegment out) {
        try {
            return (int) DESCRIBE.invokeExact(db, collection, out);
        } catch (Throwable t) {
            throw unexpected(t);
        }
    }

    static int executeParams(MemorySegment db, MemorySegment sql, MemorySegment params, long n, MemorySegment out) {
        try {
            return (int) EXECUTE_PARAMS.invokeExact(db, sql, params, n, out);
        } catch (Throwable t) {
            throw unexpected(t);
        }
    }

    static int query(MemorySegment db, MemorySegment sql, MemorySegment params, long n, MemorySegment out) {
        try {
            return (int) QUERY.invokeExact(db, sql, params, n, out);
        } catch (Throwable t) {
            throw unexpected(t);
        }
    }

    static int cursorNext(MemorySegment cursor, long maxRows, MemorySegment out) {
        try {
            return (int) CURSOR_NEXT.invokeExact(cursor, maxRows, out);
        } catch (Throwable t) {
            throw unexpected(t);
        }
    }

    static void cursorFree(MemorySegment cursor) {
        try {
            CURSOR_FREE.invokeExact(cursor);
        } catch (Throwable t) {
            throw unexpected(t);
        }
    }

    static int backup(MemorySegment db, MemorySegment dest) {
        try {
            return (int) BACKUP.invokeExact(db, dest);
        } catch (Throwable t) {
            throw unexpected(t);
        }
    }

    static int interrupt(MemorySegment db) {
        try {
            return (int) INTERRUPT.invokeExact(db);
        } catch (Throwable t) {
            throw unexpected(t);
        }
    }

    static int setStatementTimeoutMs(MemorySegment db, long ms) {
        try {
            return (int) SET_STATEMENT_TIMEOUT_MS.invokeExact(db, ms);
        } catch (Throwable t) {
            throw unexpected(t);
        }
    }

    static int setStrictSearch(MemorySegment db, int strict) {
        try {
            return (int) SET_STRICT_SEARCH.invokeExact(db, strict);
        } catch (Throwable t) {
            throw unexpected(t);
        }
    }

    static long resultColumnCount(MemorySegment res) {
        try {
            return (long) RESULT_COLUMN_COUNT.invokeExact(res);
        } catch (Throwable t) {
            throw unexpected(t);
        }
    }

    static MemorySegment resultColumnName(MemorySegment res, long col) {
        try {
            return (MemorySegment) RESULT_COLUMN_NAME.invokeExact(res, col);
        } catch (Throwable t) {
            throw unexpected(t);
        }
    }

    static long resultRowCount(MemorySegment res) {
        try {
            return (long) RESULT_ROW_COUNT.invokeExact(res);
        } catch (Throwable t) {
            throw unexpected(t);
        }
    }

    static int resultType(MemorySegment res, long row, long col) {
        try {
            return (int) RESULT_TYPE.invokeExact(res, row, col);
        } catch (Throwable t) {
            throw unexpected(t);
        }
    }

    static long resultInt(MemorySegment res, long row, long col) {
        try {
            return (long) RESULT_INT.invokeExact(res, row, col);
        } catch (Throwable t) {
            throw unexpected(t);
        }
    }

    static double resultFloat(MemorySegment res, long row, long col) {
        try {
            return (double) RESULT_FLOAT.invokeExact(res, row, col);
        } catch (Throwable t) {
            throw unexpected(t);
        }
    }

    static MemorySegment resultText(MemorySegment res, long row, long col, MemorySegment len) {
        try {
            return (MemorySegment) RESULT_TEXT.invokeExact(res, row, col, len);
        } catch (Throwable t) {
            throw unexpected(t);
        }
    }

    static MemorySegment resultVector(MemorySegment res, long row, long col, MemorySegment len) {
        try {
            return (MemorySegment) RESULT_VECTOR.invokeExact(res, row, col, len);
        } catch (Throwable t) {
            throw unexpected(t);
        }
    }

    static void resultFree(MemorySegment res) {
        try {
            RESULT_FREE.invokeExact(res);
        } catch (Throwable t) {
            throw unexpected(t);
        }
    }

    static int batchNew(MemorySegment db, MemorySegment collection, MemorySegment out) {
        try {
            return (int) BATCH_NEW.invokeExact(db, collection, out);
        } catch (Throwable t) {
            throw unexpected(t);
        }
    }

    static int batchVector(MemorySegment batch, MemorySegment data, long len) {
        try {
            return (int) BATCH_VECTOR.invokeExact(batch, data, len);
        } catch (Throwable t) {
            throw unexpected(t);
        }
    }

    static int batchInt(MemorySegment batch, MemorySegment column, long value) {
        try {
            return (int) BATCH_INT.invokeExact(batch, column, value);
        } catch (Throwable t) {
            throw unexpected(t);
        }
    }

    static int batchFloat(MemorySegment batch, MemorySegment column, double value) {
        try {
            return (int) BATCH_FLOAT.invokeExact(batch, column, value);
        } catch (Throwable t) {
            throw unexpected(t);
        }
    }

    static int batchText(MemorySegment batch, MemorySegment column, MemorySegment utf8, long len) {
        try {
            return (int) BATCH_TEXT.invokeExact(batch, column, utf8, len);
        } catch (Throwable t) {
            throw unexpected(t);
        }
    }

    static int batchColumnType(MemorySegment batch, MemorySegment column) {
        try {
            return (int) BATCH_COLUMN_TYPE.invokeExact(batch, column);
        } catch (Throwable t) {
            throw unexpected(t);
        }
    }

    static int batchEndRow(MemorySegment batch) {
        try {
            return (int) BATCH_END_ROW.invokeExact(batch);
        } catch (Throwable t) {
            throw unexpected(t);
        }
    }

    static long batchLen(MemorySegment batch) {
        try {
            return (long) BATCH_LEN.invokeExact(batch);
        } catch (Throwable t) {
            throw unexpected(t);
        }
    }

    static int batchCommit(MemorySegment batch, MemorySegment inserted) {
        try {
            return (int) BATCH_COMMIT.invokeExact(batch, inserted);
        } catch (Throwable t) {
            throw unexpected(t);
        }
    }

    static int batchUpsert(MemorySegment batch, MemorySegment written) {
        try {
            return (int) BATCH_UPSERT.invokeExact(batch, written);
        } catch (Throwable t) {
            throw unexpected(t);
        }
    }

    static void batchFree(MemorySegment batch) {
        try {
            BATCH_FREE.invokeExact(batch);
        } catch (Throwable t) {
            throw unexpected(t);
        }
    }
}
