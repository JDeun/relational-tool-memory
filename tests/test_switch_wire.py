"""Tests with fabricated, non-filesystem blocks only."""

import copy
import unittest
from unittest.mock import patch

from switch_corpus import measurements
from switch_wire import verify


class WireTest(unittest.TestCase):
    def setUp(self):
        blocks = [bytes(range(256)) * 8, b"ab00" * 512]
        items = [
            {"name": "fake.py", "offset": 1024 + 2048 * i, "block": block}
            for i, block in enumerate(blocks)
        ]
        catalog = patch("switch_wire.catalogue", return_value={"s": items})
        catalog.start()
        self.addCleanup(catalog.stop)
        self.raw = {
            "ids": [[r["name"], r["offset"]] for r in items],
            "measurements": [
                [[measurements(b, a) for a in (False, True)] for b in blocks]
            ],
        }

    def test_chunked_replay(self):
        result = verify(self.raw)
        self.assertEqual(result["streams"], 32)
        self.assertEqual(result["savings_checked"], 16)
        self.assertEqual(result["raw_bytes"], 6912)
        self.assertGreater(result["compressed_bytes"], 0)
        self.assertEqual(result["inactive_total"], 8)
        expected = sum(v[0].count(-4) for v in self.raw["measurements"][0])
        self.assertEqual(result["header_only"], expected)

    def test_not_assuming_header_only(self):
        with patch("switch_wire._encoded_size", return_value=31):
            self.raw["measurements"] = [[[[0] * 4, [0] * 4] for _ in range(2)]]
            result = verify(self.raw)
            self.assertEqual(result["compressed_bytes"], 32 * 31)
            self.assertEqual(result["header_only"], 0)

    def test_invalid_reference(self):
        for ref in (["../fake.py", 3072], ["fake.py", 1024], ["fake.py", 3072.0]):
            self.raw["ids"][1] = ref
            with self.assertRaises(ValueError):
                verify(self.raw)

    def test_corrupted_or_incomplete_record(self):
        for replacement in (None, [100] * 4, [0] * 3, [0.0] * 4):
            bad = copy.deepcopy(self.raw)
            bad["measurements"][0][1][0] = replacement
            with self.assertRaises(ValueError):
                verify(bad)
