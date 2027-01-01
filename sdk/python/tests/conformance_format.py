"""The case format of ``sdk/conformance`` (see its README), read into plain
tuples and lists."""

import os
import re
import struct

ESCAPES = {"\\": "\\", "t": "\t", "n": "\n", "r": "\r", "0": "\0"}


def _unescape(s):
    def one(m):
        return chr(int(m[2], 16)) if m[2] else ESCAPES[m[1]]

    return re.sub(r"\\(u\{([0-9a-f]+)\}|.)", one, s)


def _f32(x):
    try:
        return struct.unpack("f", struct.pack("f", x))[0]
    except OverflowError:
        return float("inf") if x > 0 else float("-inf")


def _value(field):
    kind, rest = field.split(":", 1)
    if kind == "i":
        return int(rest)
    if kind == "f":
        return float(rest)
    if kind == "t":
        return _unescape(rest)
    if kind == "v":
        return [_f32(float(x)) for x in rest.split(",")] if rest else []
    raise ValueError(f"unknown kind of value: {field!r}")


def _operation(f):
    """``(name, arguments...)``."""
    op = f[0]
    optional = lambda s: None if s == "-" else _unescape(s)  # noqa: E731
    if op == "exec":
        return op, _unescape(f[1]), [_value(v) for v in f[2:]]
    if op == "query":
        return op, int(f[1]), _unescape(f[2]), [_value(v) for v in f[3:]]
    if op == "search":
        returning = None if f[4] == "-" else f[4].split(",")
        return op, f[1], int(f[2]), optional(f[3]), returning, _value(f[5]), [_value(v) for v in f[6:]]
    if op in ("insert", "upsert"):
        return op, f[1], f[2:], []
    if op in ("get", "delete"):
        return op, f[1], _value(f[2])
    if op == "describe":
        return op, f[1]
    if op in ("collections", "reopen", "backup"):
        return (op,)
    raise ValueError(f"unknown operation {op!r}")


class Case:
    def __init__(self, name):
        self.name = name
        self.skip = {}
        self.known = {}
        #: ``(line, operation, outcome)``. An outcome is ``("ok",)``,
        #: ``("none",)``, ``("count", n)``, ``("error", kind)`` or
        #: ``("rows", columns, rows)``.
        self.steps = []


def parse(path):
    cases, pending = [], None
    with open(path, encoding="utf-8", newline="\n") as file:
        lines = file.read().split("\n")
    for number, line in enumerate(lines, 1):
        line = line.rstrip("\r")
        if not line or line.startswith("#"):
            continue
        f = line.split("\t")
        if f[0] == "case":
            cases.append(Case(f[1]))
        elif f[0] in ("skip", "known"):
            getattr(cases[-1], f[0])[f[1]] = f[2]
        elif f[0] == "+":
            columns, rows = pending[1][2:]
            rows.append({c: _value(v) for c, v in zip(columns, f[1:]) if v != "_"})
        elif f[0] == "|":
            cases[-1].steps[-1][2][2].append([_value(v) for v in f[1:]])
        elif f[0] == "=":
            outcome = {
                "ok": lambda: ("ok",),
                "none": lambda: ("none",),
                "count": lambda: ("count", int(f[2])),
                "error": lambda: ("error", f[2]),
                "rows": lambda: ("rows", f[2:], []),
            }[f[1]]()
            cases[-1].steps.append((*pending, outcome))
            pending = None
        else:
            assert pending is None, f"line {number}: the operation before has no `=`"
            pending = number, _operation(f)
    assert pending is None, "the last operation has no `=`"
    return cases


def files():
    """``$FLATS_CONFORMANCE``, a file or a directory, else the checked-in cases."""
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.environ.get("FLATS_CONFORMANCE") or os.path.join(here, "..", "..", "conformance", "cases.txt")
    if not os.path.isdir(path):
        return [path]
    found = sorted(os.path.join(path, n) for n in os.listdir(path) if n.endswith(".txt"))
    assert found, f"no .txt files in {path}"
    return found
