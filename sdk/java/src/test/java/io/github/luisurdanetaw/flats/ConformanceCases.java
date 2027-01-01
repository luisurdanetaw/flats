package io.github.luisurdanetaw.flats;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.math.BigInteger;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

/** The case format of {@code sdk/conformance}; its README describes it. */
final class ConformanceCases {
    /** What an operation did. Only {@code kind}'s own fields are set. */
    record Outcome(String kind, long count, String error, List<String> columns, List<List<Object>> rows) {
        static final Outcome OK = new Outcome("ok", 0, null, null, null);
        static final Outcome NONE = new Outcome("none", 0, null, null, null);

        static Outcome count(long n) {
            return new Outcome("count", n, null, null, null);
        }

        static Outcome error(String kind) {
            return new Outcome("error", 0, kind, null, null);
        }

        static Outcome rows(List<String> columns, List<List<Object>> rows) {
            return new Outcome("rows", 0, null, columns, rows);
        }

        /** Bit for bit: -0.0 is not 0.0, and a Long is not a Double. */
        boolean matches(Outcome other) {
            if (!kind.equals(other.kind) || count != other.count || !java.util.Objects.equals(error, other.error)) {
                return false;
            }
            if (columns == null) {
                return true;
            }
            return columns.equals(other.columns) && rows.size() == other.rows.size()
                    && Arrays.deepEquals(cells(), other.cells());
        }

        private Object[] cells() {
            return rows.stream().map(List::toArray).toArray();
        }

        @Override
        public String toString() {
            return switch (kind) {
                case "count" -> "count " + count;
                case "error" -> "error " + error;
                case "rows" -> "rows " + columns + " " + Arrays.deepToString(cells());
                default -> kind;
            };
        }
    }

    /** One operation: its fields, and the rows under an insert. */
    record Step(int line, String[] fields, List<String[]> rows, Outcome want) {}

    /** One case; {@code skip} and {@code known} map an SDK to the reason. */
    record Case(String name, Map<String, String> skip, Map<String, String> known, List<Step> steps) {}

    private ConformanceCases() {}

    static List<Case> parse(Path file) {
        List<String> lines;
        try {
            lines = Files.readAllLines(file);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        List<Case> cases = new ArrayList<>();
        String[] operation = null;
        int started = 0;
        List<String[]> given = new ArrayList<>();
        for (int i = 0; i < lines.size(); i++) {
            String line = lines.get(i);
            if (line.isEmpty() || line.startsWith("#")) {
                continue;
            }
            String[] f = line.split("\t", -1);
            String[] rest = Arrays.copyOfRange(f, 1, f.length);
            switch (f[0]) {
                case "case" -> cases.add(new Case(f[1], new HashMap<>(), new HashMap<>(), new ArrayList<>()));
                case "skip" -> cases.getLast().skip().put(f[1], f[2]);
                case "known" -> cases.getLast().known().put(f[1], f[2]);
                case "+" -> given.add(rest);
                case "|" -> cases.getLast().steps().getLast().want().rows()
                        .add(new ArrayList<>(Arrays.asList(values(f, 1))));
                case "=" -> {
                    Outcome want = switch (f[1]) {
                        case "ok" -> Outcome.OK;
                        case "none" -> Outcome.NONE;
                        case "count" -> Outcome.count(Long.parseLong(f[2]));
                        case "error" -> Outcome.error(f[2]);
                        case "rows" -> Outcome.rows(List.of(Arrays.copyOfRange(f, 2, f.length)), new ArrayList<>());
                        default -> throw new IllegalArgumentException("line " + (i + 1) + ": " + line);
                    };
                    cases.getLast().steps().add(new Step(started, operation, given, want));
                    operation = null;
                    given = new ArrayList<>();
                }
                default -> {
                    if (operation != null) {
                        throw new IllegalArgumentException("line " + (i + 1) + ": the operation before has no `=`");
                    }
                    operation = f;
                    started = i + 1;
                }
            }
        }
        if (operation != null) {
            throw new IllegalArgumentException("the last operation has no `=`");
        }
        return cases;
    }

    /** The values from field {@code from} on. */
    static Object[] values(String[] fields, int from) {
        return Arrays.stream(fields, from, fields.length).map(ConformanceCases::value).toArray();
    }

    /** A Long, Double, String or float[]; a BigInteger if it does not fit a Long. */
    static Object value(String field) {
        String rest = field.substring(2);
        switch (field.charAt(0)) {
            case 'i':
                BigInteger exact = new BigInteger(rest);
                return exact.bitLength() < Long.SIZE ? (Object) exact.longValue() : exact;
            case 'f':
                return number(rest);
            case 't':
                return unescape(rest);
            case 'v':
                String[] parts = rest.isEmpty() ? new String[0] : rest.split(",");
                float[] vector = new float[parts.length];
                for (int i = 0; i < parts.length; i++) {
                    vector[i] = (float) number(parts[i]);
                }
                return vector;
            default:
                throw new IllegalArgumentException("unknown kind of value: " + field);
        }
    }

    private static double number(String s) {
        return switch (s) {
            case "nan" -> Double.NaN;
            case "inf" -> Double.POSITIVE_INFINITY;
            case "-inf" -> Double.NEGATIVE_INFINITY;
            default -> Double.parseDouble(s);
        };
    }

    static String unescape(String s) {
        StringBuilder out = new StringBuilder();
        for (int i = 0; i < s.length(); i++) {
            if (s.charAt(i) != '\\') {
                out.append(s.charAt(i));
                continue;
            }
            char c = s.charAt(++i);
            switch (c) {
                case '\\' -> out.append('\\');
                case 't' -> out.append('\t');
                case 'n' -> out.append('\n');
                case 'r' -> out.append('\r');
                case '0' -> out.append('\0');
                case 'u' -> {
                    int end = s.indexOf('}', i);
                    out.appendCodePoint(Integer.parseInt(s.substring(i + 2, end), 16));
                    i = end;
                }
                default -> throw new IllegalArgumentException("unknown escape \\" + c);
            }
        }
        return out.toString();
    }

    /** {@code $FLATS_CONFORMANCE}, a file or a directory, else the checked-in cases. */
    static List<Path> files() {
        String from = System.getenv("FLATS_CONFORMANCE");
        // Maven runs the tests in sdk/java.
        Path path = from == null || from.isEmpty() ? Path.of("..", "conformance", "cases.txt") : Path.of(from);
        if (!Files.isDirectory(path)) {
            return List.of(path);
        }
        try (Stream<Path> found = Files.list(path)) {
            List<Path> files = found.filter(p -> p.toString().endsWith(".txt")).sorted().toList();
            if (files.isEmpty()) {
                throw new IllegalStateException("no .txt files in " + path);
            }
            return files;
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }
}
