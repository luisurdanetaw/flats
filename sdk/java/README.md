# Flats for Java

Exact vector search with metadata filters, embedded in your JVM. Calls the
Flats C library through `java.lang.foreign`: Java 24 or later, no JNI, no
runtime dependencies. Linux; macOS and Windows are
experimental.

For V-SQL and the concepts shared by every SDK, see the
[user guide](../../docs/guide.md).

## Setup

It isn't on Maven Central yet. Build the jar (this needs Rust and Maven):

```sh
sdk/java/build_jar.sh                       # tests it too
mvn -f sdk/java/pom.xml install             # into your local ~/.m2
```

```xml
<dependency>
  <groupId>io.github.luisurdanetaw</groupId>
  <artifactId>flats</artifactId>
  <version>0.1.0</version>
</dependency>
```

The jar carries the native library for the system and architecture it was
built on. On Linux it needs a glibc at least as new as the build machine's (so
not Alpine). To use
another build of the library, set `-Dflats.library=/path/to/libflats_c.so` or
the `FLATS_LIBRARY` environment variable. The bundled copy is unpacked into
`java.io.tmpdir`, which must not be mounted `noexec`.

Run your program with `--enable-native-access=ALL-UNNAMED`. Without it, Java
prints a warning that Flats calls native code, and a later release will refuse
to. In an executable jar, the manifest line `Enable-Native-Access: ALL-UNNAMED`
does the same.

## Quickstart

```java
import io.github.luisurdanetaw.flats.*;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;

public class Quickstart {
    public static void main(String[] args) {
        try (Database db = Database.open(Path.of("my-db"))) {
            db.execute("""
                CREATE COLLECTION articles (
                    id TEXT PRIMARY KEY,
                    vector VECTOR(4),
                    lang TEXT,
                    year INT
                ) WITH (capacity = 10000);
                """);

            db.insert("articles", List.of(
                Map.of("id", "a1", "vector", new float[] {0.9f, 0.1f, 0, 0}, "lang", "en", "year", 2023),
                Map.of("id", "a2", "vector", new float[] {0.1f, 0.9f, 0, 0}, "lang", "en", "year", 2024),
                Map.of("id", "a3", "vector", new float[] {0.8f, 0.2f, 0.1f, 0}, "lang", "es", "year", 2024)));

            Result hits = db.search("articles", new float[] {1, 0, 0, 0})
                .top(2)
                .where("lang = ?", "en")
                .returning("id", "score", "year")
                .run();
            for (Row hit : hits) {
                System.out.println(hit);
            }
            // {id=a1, score=0.8999999761581421, year=2023}
            // {id=a2, score=0.10000000149011612, year=2024}
        }
    }
}
```

(Vectors and scores are 32-bit floats, hence `0.8999999761581421` for 0.9.)

## Statements and values

```java
Result res = db.execute("SELECT id, year FROM articles WHERE year >= ?;", 2024);
res.columns();                 // [id, year]
res.size();
for (Row row : res) {
    String id = row.getString("id");
    long year = row.getLong("year");
}
```

Never paste values into the statement. Write `?` and pass them after it: a
parameter is only ever a value, whatever is in it.

| Java value | V-SQL type | Comes back as |
|---|---|---|
| `long`, `int`, `short`, `byte` | INT (also accepted for FLOAT columns) | `Long` |
| `double`, `float` | FLOAT (must be finite) | `Double` |
| `String` | TEXT | `String` |
| `float[]`, `double[]`, a `Collection` of numbers | VECTOR (32-bit) | `float[]` |

`null`, `boolean` and everything else is refused. `float[]` is the fast way to
pass a vector.

**Large reads.** `execute` collects every row. `query` streams them, reading
1,000 at a time from one snapshot:

```java
try (Cursor rows = db.query("SELECT id, vector FROM articles;")) {
    while (rows.hasNext()) {
        export(rows.next());
    }
}
```

`Cursor.stream()` gives a `Stream<Row>`; close that instead. Use a cursor from
one thread at a time.

## Searching

`search` returns the nearest rows by dot product, 10 unless you call `top`.
Normalize your vectors for cosine similarity. `where` filters before ranking.
Without `returning` you get every scalar column and no score; name the vector
column there to get embeddings back.

## Writing rows

```java
db.insert("articles", rows);          // any Iterable of Map<String, ?>, read lazily
db.upsert("articles", rows);          // replaces rows whose primary key exists
Optional<Row> row = db.get("articles", "a1");
db.delete("articles", "a1");
db.collections();                     // List<CollectionInfo>
db.describe("articles");              // List<ColumnInfo>
```

Every row sets every column. Rows go in batches of 10,000, and **each batch is
atomic**: one bad row or taken key and none of that batch lands. Batches
already committed stay. A write is on disk when the call returns, so inserting
many rows in one call is far faster than one call per row.

## Errors

Every error is an unchecked `FlatsException`, with the C status in `code()`:

| Class | When |
|---|---|
| `FlatsException.Query` | Bad V-SQL, an unknown collection or column, a wrong number of parameters |
| `FlatsException.Engine` | A taken primary key, a full collection, a locked directory, I/O |
| `FlatsException.InvalidArgument` | A wrong vector length or type, NaN, `null`, a closed database |
| `FlatsException.Interrupted` | Stopped by `interrupt()` or the timeout |
| `FlatsException.Internal` | A bug in Flats |

## Timeouts, threads and closing

```java
db.setTimeout(Duration.ofSeconds(2));  // for later statements; null turns it off
db.interrupt();                        // stops everything running now, from any thread
db.setStrictSearch(true);              // never miss a row, not even 1 search in a trillion; slower
db.backup(Path.of("/backups/today"));  // a consistent copy, while the database is in use
```

Share one `Database` between threads: a directory can be open only once.
Virtual threads work, but one that is inside Flats holds its carrier thread
until the call returns.

`close()` checkpoints and waits for calls on other threads. If the process dies
first nothing acknowledged is lost; the next open recovers it from the log. If
a damaged file stops a database from opening, restore a backup, or see
`Database.openSalvage`.

## Running the tests

```sh
cargo build --release -p flats-c
mvn -f sdk/java/pom.xml test
```
