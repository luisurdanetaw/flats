"""The cases every SDK shares (``sdk/conformance``), through the ordinary API
and through ``flats.aio``."""

import asyncio
import os
import struct
import tempfile
import unittest

import flats
import flats.aio

from . import conformance_format

SDK = "python"

KINDS = {flats.InvalidArgumentError: "invalid", flats.QueryError: "query", flats.EngineError: "engine"}


def bits(value):
    """Something equal only for the same type and the same bits."""
    if isinstance(value, float):
        return "f", struct.pack("d", value)
    if isinstance(value, list):
        return "v", tuple(struct.pack("f", x) for x in value)
    return type(value).__name__, value


def rows_of(columns, rows):
    return ("rows", list(columns), [list(row) for row in rows]) if columns else ("ok",)


class Sync:
    """One operation through ``flats.Database``."""

    def __init__(self, directory):
        self.directory = directory
        self.path = os.path.join(directory, "db")
        self.backups = 0

    async def start(self):
        self.db = flats.Database(self.path)

    async def stop(self):
        self.db.close()

    async def call(self, method, *args, **kwargs):
        return getattr(self.db, method)(*args, **kwargs)

    async def stream(self, chunk, sql, params):
        with self.db.query(sql, params, chunk_rows=chunk) as cursor:
            return cursor.columns, list(cursor)

    async def run(self, op):
        name, *args = op
        if name == "exec":
            result = await self.call("execute", *args)
            return rows_of(result.columns, result)
        if name == "query":
            return rows_of(*await self.stream(*args))
        if name == "search":
            collection, k, where, returning, vector, params = args
            result = await self.call(
                "search", collection, vector, k, where=where, params=params, returning=returning
            )
            return rows_of(result.columns, result)
        if name in ("insert", "upsert"):
            return "count", await self.call(name, args[0], args[2])
        if name == "get":
            row = await self.call("get", *args)
            return ("none",) if row is None else rows_of(row.keys(), [row.values()])
        if name == "delete":
            await self.call("delete", *args)
            return ("ok",)
        if name == "collections":
            names = ["name", "dimension", "capacity", "rows", "primary_key"]
            return "rows", names, [[c[n] for n in names] for c in await self.call("collections")]
        if name == "describe":
            columns = (await self.call("describe", *args))["columns"]
            rows = [[c["name"], c["type"], int(c["primary_key"])] for c in columns]
            return "rows", ["column", "type", "primary_key"], rows
        if name == "reopen":
            await self.stop()
        if name == "backup":
            self.backups += 1
            copy = os.path.join(self.directory, f"backup-{self.backups}")
            await self.call("backup", copy)
            await self.stop()
            self.path = copy
        await self.start()
        return ("ok",)

    async def outcome(self, op):
        try:
            return await self.run(op)
        except flats.FlatsError as e:
            return "error", KINDS.get(type(e), type(e).__name__)
        except (ValueError, TypeError, OverflowError):
            return "error", "invalid"


class Aio(Sync):
    """One operation through ``flats.aio``."""

    async def start(self):
        self.db = await flats.aio.open(self.path)

    async def stop(self):
        await self.db.close()

    async def call(self, method, *args, **kwargs):
        return await getattr(self.db, method)(*args, **kwargs)

    async def stream(self, chunk, sql, params):
        async with await self.db.query(sql, params, chunk_rows=chunk) as cursor:
            return cursor.columns, [row async for row in cursor]


def comparable(outcome):
    if outcome[0] != "rows":
        return outcome
    return "rows", outcome[1], [[bits(v) for v in row] for row in outcome[2]]


async def failure(api, case):
    """What went wrong, or ``None``."""
    with tempfile.TemporaryDirectory() as directory:
        runner = api(directory)
        await runner.start()
        try:
            for line, op, want in case.steps:
                got = await runner.outcome(op)
                if comparable(got) != comparable(want):
                    return f"line {line}: {op}\n  want {want}\n  got  {got}"
        finally:
            await runner.stop()


class TestConformance(unittest.TestCase):
    def check(self, api):
        async def every_case():
            for path in conformance_format.files():
                for case in conformance_format.parse(path):
                    if SDK in case.skip:
                        continue
                    with self.subTest(case=case.name, file=os.path.basename(path)):
                        why = await failure(api, case)
                        if SDK not in case.known:
                            self.assertIsNone(why, why)
                        else:
                            self.assertIsNotNone(why, f"passes now: remove its `known {SDK}` line")

        asyncio.run(every_case())

    def test_every_case_holds(self):
        self.check(Sync)

    def test_every_case_holds_through_asyncio(self):
        self.check(Aio)


if __name__ == "__main__":
    unittest.main()
