"""What ``flats`` declares through ctypes, against ``sdk/c/include/flats.h``.

ctypes takes these declarations on trust: a wrong one reads garbage or
corrupts memory. ``sdk/c/tests/header.rs`` holds the library to the header."""

import ctypes
import os
import re
import unittest

import flats

HEADER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "c", "include", "flats.h")

OPAQUE = {
    "flats_db": flats._Db,
    "flats_result": flats._Result,
    "flats_batch": flats._Batch,
    "flats_cursor": flats._Cursor,
    "flats_param": flats._Param,
}
SCALARS = {
    "int": ctypes.c_int,
    "int64_t": ctypes.c_int64,
    "size_t": ctypes.c_size_t,
    "double": ctypes.c_double,
    "float": ctypes.c_float,
}


def from_c(c):
    """The ctypes type a C one must be declared as."""
    stars = c.count("*")
    base = re.sub(r"\bconst\b|\*", " ", c).strip()
    if base == "void" and not stars:
        return None
    if base == "char" and stars == 1:
        return ctypes.c_char_p
    t = OPAQUE.get(base) or SCALARS[base]
    for _ in range(stars):
        t = ctypes.POINTER(t)
    return t


def declarator(s):
    """``const char *path`` as its type and its name."""
    return re.fullmatch(r"\s*(.*?)(\w+)\s*", s, re.S).groups()


def read_header():
    with open(HEADER, encoding="utf-8") as f:
        text = f.read()
    constants = {n: int(v) for n, v in re.findall(r"^#define (\w+)\s+(\d+)", text, re.M)}
    code = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    code = re.sub(r"^\s*#.*$", "", code, flags=re.M)
    functions = {}
    for head, args in re.findall(r"([\w\s*]+)\(([^()]*)\)\s*;", code):
        ret, name = declarator(head)
        args = [] if args.strip() == "void" else [from_c(declarator(a)[0]) for a in args.split(",")]
        functions[name] = (from_c(ret), args)
    body = re.search(r"typedef struct flats_param \{(.*?)\}", code, re.S)[1]
    param = [declarator(f) for f in body.split(";") if f.strip()]
    return functions, constants, [(name, from_c(t)) for t, name in param]


class TestHeader(unittest.TestCase):
    def setUp(self):
        self.functions, self.constants, self.param = read_header()
        self.assertGreaterEqual(len(self.functions), 35)

    def test_every_function_is_declared_as_in_the_header(self):
        # `argtypes` is None on a function nobody declared.
        declared = {
            name: fn for name, fn in vars(flats._lib).items() if name.startswith("flats_") and fn.argtypes is not None
        }
        self.assertGreaterEqual(len(declared), 30)
        self.assertLessEqual(declared.keys(), self.functions.keys())
        for name, fn in declared.items():
            ret, args = self.functions[name]
            with self.subTest(function=name):
                self.assertEqual(fn.argtypes, args)
                if name == "flats_result_text":
                    # void *, on purpose: ctypes turns a char * into bytes that
                    # end at the first NUL.
                    ret = ctypes.c_void_p
                self.assertIs(fn.restype, ret)

    def test_every_function_the_package_calls_is_declared(self):
        # An undeclared one would get ctypes' guess: int for everything.
        with open(flats.__file__, encoding="utf-8") as f:
            called = set(re.findall(r"\b_?lib\.(flats_\w+)", f.read()))
        self.assertGreaterEqual(len(called), 30)
        for name in called:
            self.assertIsNotNone(getattr(flats._lib, name).argtypes, name)

    def test_flats_param_matches(self):
        self.assertEqual(flats._Param._fields_, self.param)

    def test_constants_match(self):
        types = {n: getattr(flats, "_" + n) for n in ("INT", "FLOAT", "TEXT", "VECTOR")}
        self.assertEqual({k[11:]: v for k, v in self.constants.items() if k.startswith("FLATS_TYPE_")}, types)
        classes = {
            "INVALID_ARGUMENT": flats.InvalidArgumentError,
            "QUERY": flats.QueryError,
            "ENGINE": flats.EngineError,
            "INTERNAL": flats.InternalError,
            "INTERRUPTED": flats.Interrupted,
        }
        errors = {k[10:]: v for k, v in self.constants.items() if k.startswith("FLATS_ERR_")}
        self.assertEqual(errors.keys(), classes.keys())
        for name, code in errors.items():
            self.assertIs(flats._ERRORS[code], classes[name])
            self.assertEqual(classes[name].code, code)


if __name__ == "__main__":
    unittest.main()
