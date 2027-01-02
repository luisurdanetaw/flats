# One set of cases, every SDK

`cases.txt` says what an SDK must do: operations and their exact answers. The C
API, Python (sync and asyncio), Node (sync and Promise) and Java each have a
small runner that replays the same file, so two SDKs can't disagree without a
test failing.

| SDK | Runner |
|---|---|
| C | `sdk/c/tests/conformance.rs` |
| Python | `sdk/python/tests/test_conformance.py` |
| Node | `sdk/node/test/conformance.test.js` |
| Java | `sdk/java/src/test/java/io/github/luisurdanetaw/flats/ConformanceTest.java` |

They run with each SDK's ordinary tests. `FLATS_CONFORMANCE=<file or directory>`
replays other files in the same format instead (a directory: every `*.txt`).

## The format

One item per line, fields separated by TABs. `#` starts a comment line. Every
case starts with a new, empty database.

```
case	a duplicate key is refused          the case's name, unique
exec	<statement>	<value>...          run it, with values for its ?s
= ok                                        what must happen (tab after =)
```

| Operation | Fields |
|---|---|
| `exec` | statement, then one value per `?` |
| `query` | rows per chunk, statement, values: the same through a cursor |
| `search` | collection, k, WHERE text or `-`, RETURNING list (`a,b`) or `-`, the vector, values for WHERE |
| `insert`, `upsert` | collection, column names; then one `+` line of values per row. `_` leaves that column out |
| `get`, `delete` | collection, key |
| `collections` | |
| `describe` | collection |
| `reopen` | close, open again |
| `backup` | back up, close, carry on in the copy |

| Expected | Meaning |
|---|---|
| `=	ok` | it works, and there are no rows or columns |
| `=	count	n` | rows written |
| `=	none` | `get` found nothing |
| `=	rows	name...` | these columns, then one `|` line of values per row, in this order |
| `=	error	kind` | `invalid`, `query` or `engine`: the classes every SDK has. A language's own argument error (`ValueError`, `TypeError`, `RangeError`) counts as `invalid` |

Values are `i:` INT, `f:` FLOAT, `t:` TEXT and `v:` VECTOR (`v:1,2.5`). Numbers
are decimal, or `nan`, `inf`, `-inf`, and are compared bit for bit. Text escapes
are `\\`, `\t`, `\n`, `\r`, `\0` and `\u{hex}`, which may be a lone surrogate.

## When an SDK differs

- `skip	<sdk>	<why>` right after `case`: the language can't express it. JavaScript
  has one number type, so Node can't tell `1` from `1.0`.
- `known	<sdk>	<why>`: a bug, not fixed yet. The case must FAIL there. Once it
  passes the runner says so, and the line has to go.

The names are `c`, `python`, `node` and `java`.
