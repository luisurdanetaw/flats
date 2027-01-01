package io.github.luisurdanetaw.flats;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.lang.foreign.MemoryLayout;
import java.lang.foreign.MemoryLayout.PathElement;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.StructLayout;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodType;
import java.lang.reflect.Field;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

/**
 * What {@link Native} declares, against {@code sdk/c/include/flats.h}. The JVM
 * takes these declarations on trust: a wrong one reads garbage or corrupts
 * memory. {@code sdk/c/tests/header.rs} holds the library to the header.
 */
class HeaderTest {
    private static final Map<String, MethodType> FUNCTIONS = new LinkedHashMap<>();
    private static final Map<String, Integer> CONSTANTS = new LinkedHashMap<>();
    private static final Map<String, Class<?>> PARAM = new LinkedHashMap<>();

    /** The carrier the JVM must use for a C type. */
    private static Class<?> fromC(String type) {
        if (type.contains("*")) {
            return MemorySegment.class;
        }
        return switch (type.replace("const", "").strip()) {
            case "void" -> void.class;
            case "int" -> int.class;
            case "int64_t", "size_t" -> long.class;
            case "double" -> double.class;
            case "float" -> float.class;
            default -> throw new IllegalArgumentException("no carrier for " + type);
        };
    }

    /** {@code const char *path} as its type and its name. */
    private static String[] declarator(String s) {
        Matcher m = Pattern.compile("\\s*(.*?)(\\w+)\\s*", Pattern.DOTALL).matcher(s);
        assertTrue(m.matches(), s);
        return new String[] {m.group(1), m.group(2)};
    }

    @BeforeAll
    static void readTheHeader() throws Exception {
        // Maven runs the tests in sdk/java.
        String text = Files.readString(Path.of("..", "c", "include", "flats.h"));
        Matcher define = Pattern.compile("(?m)^#define (\\w+)\\s+(\\d+)").matcher(text);
        while (define.find()) {
            CONSTANTS.put(define.group(1), Integer.valueOf(define.group(2)));
        }
        String code = text.replaceAll("(?s)/\\*.*?\\*/", " ").replaceAll("(?m)^\\s*#.*$", "");
        Matcher function = Pattern.compile("([\\w\\s*]+)\\(([^()]*)\\)\\s*;").matcher(code);
        while (function.find()) {
            String[] head = declarator(function.group(1));
            List<Class<?>> args = new ArrayList<>();
            if (!function.group(2).strip().equals("void")) {
                for (String arg : function.group(2).split(",")) {
                    args.add(fromC(declarator(arg)[0]));
                }
            }
            FUNCTIONS.put(head[1], MethodType.methodType(fromC(head[0]), args));
        }
        Matcher param = Pattern.compile("(?s)typedef struct flats_param \\{(.*?)\\}").matcher(code);
        assertTrue(param.find());
        for (String field : param.group(1).split(";")) {
            if (!field.isBlank()) {
                String[] parts = declarator(field);
                PARAM.put(parts[1], fromC(parts[0]));
            }
        }
        assertTrue(FUNCTIONS.size() >= 35, FUNCTIONS.keySet().toString());
    }

    @Test
    void everyFunctionIsDeclaredAsInTheHeader() throws IllegalAccessException {
        int checked = 0;
        for (Field field : Native.class.getDeclaredFields()) {
            if (field.getType() != MethodHandle.class) {
                continue;
            }
            field.setAccessible(true);
            String name = "flats_" + field.getName().toLowerCase(Locale.ROOT);
            MethodType want = FUNCTIONS.get(name);
            assertNotNull(want, "the header has no " + name);
            assertEquals(want, ((MethodHandle) field.get(null)).type(), name);
            checked++;
        }
        assertTrue(checked >= 30, "only " + checked + " functions found");
    }

    @Test
    void flatsParamMatches() {
        StructLayout layout = assertInstanceOf(StructLayout.class, Native.PARAM);
        List<String> names = layout.memberLayouts().stream().flatMap(m -> m.name().stream()).toList();
        assertEquals(List.copyOf(PARAM.keySet()), names);
        long at = 0;
        for (Map.Entry<String, Class<?>> field : PARAM.entrySet()) {
            PathElement element = PathElement.groupElement(field.getKey());
            MemoryLayout member = layout.select(element);
            assertEquals(field.getValue(), assertInstanceOf(ValueLayout.class, member).carrier(), field.getKey());
            // C puts each field at the next multiple of its size.
            long size = member.byteSize();
            at = (at + size - 1) / size * size;
            assertEquals(at, layout.byteOffset(element), field.getKey());
            at += size;
        }
        assertEquals(at, layout.byteSize());
    }

    /** {@link Values} writes parameters at offsets of its own. */
    @Test
    void parametersAreWrittenWhereTheLayoutSays() {
        try (java.lang.foreign.Arena arena = java.lang.foreign.Arena.ofConfined()) {
            MemorySegment p = Values.params(arena, new Object[] {7L, 2.5, "héy", new float[] {1, 2, 3}});
            long size = Native.PARAM.byteSize();
            assertEquals(4 * size, p.byteSize());
            assertEquals(Native.TYPE_INT, p.get(ValueLayout.JAVA_INT, offset("type")));
            assertEquals(7L, p.get(ValueLayout.JAVA_LONG, offset("int_value")));
            assertEquals(Native.TYPE_FLOAT, p.get(ValueLayout.JAVA_INT, size + offset("type")));
            assertEquals(2.5, p.get(ValueLayout.JAVA_DOUBLE, size + offset("float_value")));
            assertEquals(Native.TYPE_TEXT, p.get(ValueLayout.JAVA_INT, 2 * size + offset("type")));
            assertEquals(4, p.get(ValueLayout.JAVA_LONG, 2 * size + offset("text_len")));
            MemorySegment text = p.get(ValueLayout.ADDRESS, 2 * size + offset("text")).reinterpret(4);
            assertEquals("héy", Values.text(text, 4));
            assertEquals(Native.TYPE_VECTOR, p.get(ValueLayout.JAVA_INT, 3 * size + offset("type")));
            assertEquals(3, p.get(ValueLayout.JAVA_LONG, 3 * size + offset("vector_len")));
            MemorySegment vector = p.get(ValueLayout.ADDRESS, 3 * size + offset("vector")).reinterpret(12);
            assertEquals(3f, vector.getAtIndex(ValueLayout.JAVA_FLOAT, 2));
        }
    }

    private static long offset(String field) {
        return Native.PARAM.byteOffset(PathElement.groupElement(field));
    }

    @Test
    void constantsMatch() {
        assertEquals(CONSTANTS.get("FLATS_TYPE_INT"), Native.TYPE_INT);
        assertEquals(CONSTANTS.get("FLATS_TYPE_FLOAT"), Native.TYPE_FLOAT);
        assertEquals(CONSTANTS.get("FLATS_TYPE_TEXT"), Native.TYPE_TEXT);
        assertEquals(CONSTANTS.get("FLATS_TYPE_VECTOR"), Native.TYPE_VECTOR);
        Map<String, Class<?>> classes = Map.of(
                "FLATS_ERR_INVALID_ARGUMENT", FlatsException.InvalidArgument.class,
                "FLATS_ERR_QUERY", FlatsException.Query.class,
                "FLATS_ERR_ENGINE", FlatsException.Engine.class,
                "FLATS_ERR_INTERNAL", FlatsException.Internal.class,
                "FLATS_ERR_INTERRUPTED", FlatsException.Interrupted.class);
        long errors = CONSTANTS.keySet().stream().filter(n -> n.startsWith("FLATS_ERR_")).count();
        assertEquals(classes.size(), errors);
        classes.forEach((name, type) -> {
            FlatsException e = FlatsException.of(CONSTANTS.get(name), "");
            assertInstanceOf(type, e);
            assertEquals(CONSTANTS.get(name), e.code());
        });
    }
}
