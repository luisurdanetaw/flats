"""NumPy arrays as vectors, and NumPy scalars as values."""

import os
import tempfile
import unittest

import flats

try:
    import numpy as np
except ImportError:
    np = None

SCHEMA = "CREATE COLLECTION t (id INT PRIMARY KEY, vector VECTOR(3), f FLOAT) WITH (capacity = 100);"


@unittest.skipIf(np is None, "needs NumPy")
class TestNumPy(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = flats.Database(os.path.join(tmp.name, "db"))
        self.addCleanup(self.db.close)
        self.db.execute(SCHEMA)

    def test_every_kind_of_array_is_a_vector(self):
        frozen = np.array([1, 2, 3], np.float32)
        frozen.flags.writeable = False
        arrays = [
            np.array([1, 2, 3], np.float32),
            np.array([1, 2, 3], np.float64),
            np.array([1, 2, 3], np.float16),
            np.array([1, 2, 3], np.int64),
            np.array([1, 2, 3], ">f4"),
            np.array([1, 9, 2, 9, 3, 9], np.float32)[::2],  # not contiguous
            np.array([[1, 2, 3], [4, 5, 6]], np.float32)[0],
            frozen,
        ]
        for i, v in enumerate(arrays):
            self.db.insert("t", [{"id": i, "vector": v, "f": 0.5}])
            self.assertEqual(self.db.get("t", i)["vector"], [1, 2, 3], v.dtype)
            self.assertEqual(self.db.search("t", v, k=1, returning=["score"])[0][0], 14, v.dtype)
        self.db.execute("INSERT INTO t (id, vector, f) VALUES (50, ?, 1);", [arrays[0]])
        self.assertEqual(self.db.get("t", 50)["vector"], [1, 2, 3])

    def test_scalars_are_values(self):
        row = {"id": np.int64(7), "vector": [1, 0, 0], "f": np.float32(0.5)}
        self.db.insert("t", [row])
        self.assertEqual(self.db.get("t", np.int32(7)), {"id": 7, "vector": [1, 0, 0], "f": 0.5})
        self.assertEqual(len(self.db.execute("SELECT id FROM t WHERE f = ?;", [np.float64(0.5)])), 1)

    def test_other_shapes_and_types_are_refused(self):
        good = np.array([1, 2, 3], np.float32)
        for bad in (
            {"id": 1, "vector": good.reshape(1, 3), "f": 0.5},
            {"id": 1, "vector": good[:2], "f": 0.5},
            {"id": 1, "vector": np.array([1, np.nan, 3]), "f": 0.5},
            {"id": 1, "vector": np.float32(1), "f": 0.5},
            {"id": 1, "vector": good, "f": np.bool_(True)},
            {"id": np.uint64(2**63), "vector": good, "f": 0.5},
        ):
            with self.assertRaises(flats.InvalidArgumentError, msg=bad):
                self.db.insert("t", [bad])
        self.assertEqual(len(self.db.execute("SELECT id FROM t;")), 0)


if __name__ == "__main__":
    unittest.main()
