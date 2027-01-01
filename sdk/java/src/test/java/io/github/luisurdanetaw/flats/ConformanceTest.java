package io.github.luisurdanetaw.flats;

import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;

import io.github.luisurdanetaw.flats.ConformanceCases.Case;
import io.github.luisurdanetaw.flats.ConformanceCases.Outcome;
import io.github.luisurdanetaw.flats.ConformanceCases.Step;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;
import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.TestFactory;
import org.junit.jupiter.api.io.TempDir;

/** The cases every SDK shares ({@code sdk/conformance}). */
class ConformanceTest {
    private static final String SDK = "java";

    @TempDir
    Path tmp;

    @TestFactory
    Stream<DynamicTest> everyCaseHolds() {
        return ConformanceCases.files().stream().flatMap(file -> ConformanceCases.parse(file).stream()
                .filter(c -> !c.skip().containsKey(SDK))
                .map(c -> DynamicTest.dynamicTest(file.getFileName() + ": " + c.name(), () -> check(c))));
    }

    private void check(Case c) throws IOException {
        String why;
        try (Runner runner = new Runner(Files.createTempDirectory(tmp, "case"))) {
            why = runner.failure(c.steps());
        }
        if (c.known().containsKey(SDK)) {
            assertNotNull(why, c.name() + ": passes now: remove its `known " + SDK + "` line");
        } else {
            assertNull(why, c.name() + ": " + why);
        }
    }

    private static final class Runner implements AutoCloseable {
        private final Path directory;
        private Path path;
        private Database db;
        private int backups;

        Runner(Path directory) {
            this.directory = directory;
            this.path = directory.resolve("db");
            this.db = Database.open(path);
        }

        @Override
        public void close() {
            db.close();
        }

        /** What went wrong, or null. */
        String failure(List<Step> steps) {
            for (Step step : steps) {
                Outcome got;
                try {
                    got = run(step.fields(), step.rows());
                } catch (FlatsException.InvalidArgument e) {
                    got = Outcome.error("invalid");
                } catch (FlatsException.Query e) {
                    got = Outcome.error("query");
                } catch (FlatsException.Engine e) {
                    got = Outcome.error("engine");
                }
                if (!got.matches(step.want())) {
                    return "line " + step.line() + ": " + String.join(" ", step.fields()) + "\n  want " + step.want()
                            + "\n  got  " + got;
                }
            }
            return null;
        }

        private Outcome run(String[] f, List<String[]> given) {
            switch (f[0]) {
                case "exec":
                    return outcome(db.execute(ConformanceCases.unescape(f[1]), ConformanceCases.values(f, 2)));
                case "query":
                    try (Cursor cursor = db.queryChunked(Integer.parseInt(f[1]), ConformanceCases.unescape(f[2]),
                            ConformanceCases.values(f, 3))) {
                        return outcome(cursor.columns(), cursor.stream());
                    }
                case "search":
                    Search search = db.search(f[1], (float[]) ConformanceCases.value(f[5]))
                            .top(Integer.parseInt(f[2]));
                    if (!f[3].equals("-")) {
                        search.where(ConformanceCases.unescape(f[3]), ConformanceCases.values(f, 6));
                    }
                    if (!f[4].equals("-")) {
                        search.returning(f[4].split(","));
                    }
                    return outcome(search.run());
                case "insert":
                    return Outcome.count(db.insert(f[1], rows(f, given)));
                case "upsert":
                    return Outcome.count(db.upsert(f[1], rows(f, given)));
                case "get":
                    return db.get(f[1], ConformanceCases.value(f[2]))
                            .map(row -> outcome(row.columns(), Stream.of(row))).orElse(Outcome.NONE);
                case "delete":
                    db.delete(f[1], ConformanceCases.value(f[2]));
                    return Outcome.OK;
                case "collections":
                    return Outcome.rows(List.of("name", "dimension", "capacity", "rows", "primary_key"),
                            db.collections().stream().map(c -> List.<Object>of(c.name(), c.dimension(), c.capacity(),
                                    c.rows(), c.primaryKey())).toList());
                case "describe":
                    return Outcome.rows(List.of("column", "type", "primary_key"),
                            db.describe(f[1]).stream().map(c -> List.<Object>of(c.name(), c.type(),
                                    c.primaryKey() ? 1L : 0L)).toList());
                case "reopen":
                    db.close();
                    db = Database.open(path);
                    return Outcome.OK;
                case "backup":
                    Path copy = directory.resolve("backup-" + ++backups);
                    db.backup(copy);
                    db.close();
                    path = copy;
                    db = Database.open(path);
                    return Outcome.OK;
                default:
                    throw new IllegalArgumentException("unknown operation " + f[0]);
            }
        }

        private static List<Map<String, Object>> rows(String[] f, List<String[]> given) {
            List<Map<String, Object>> rows = new ArrayList<>();
            for (String[] cells : given) {
                Map<String, Object> row = new LinkedHashMap<>();
                for (int i = 0; i < cells.length; i++) {
                    if (!cells[i].equals("_")) {
                        row.put(f[i + 2], ConformanceCases.value(cells[i]));
                    }
                }
                rows.add(row);
            }
            return rows;
        }

        private static Outcome outcome(Result result) {
            return outcome(result.columns(), result.stream());
        }

        private static Outcome outcome(List<String> columns, Stream<Row> rows) {
            List<List<Object>> cells = rows.map(row -> Arrays.asList(cells(row))).toList();
            return columns.isEmpty() ? Outcome.OK : Outcome.rows(columns, cells);
        }

        private static Object[] cells(Row row) {
            Object[] cells = new Object[row.columns().size()];
            for (int i = 0; i < cells.length; i++) {
                cells[i] = row.get(i);
            }
            return cells;
        }
    }
}
