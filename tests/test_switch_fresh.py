"""Synthetic source inventories for the second dictionary intervention split."""

import hashlib
import unittest
from unittest.mock import patch

import switch_fresh as fresh


class TestFreshCorpus(unittest.TestCase):
    def test_exclude_first_study(self):
        base = {"a": [{"name": "existing.py", "offset": 1024, "block": b"A" * 2048}]}
        header = b"h" * 1024
        files = [
            ("a", "existing.py", header + b"B" * 2048),
            ("b", "different.py", header + b"X" * 1536 + b"A" * 512),
            ("c", "eligible.py", header + b"B" * 2048),
        ]
        with (
            patch.object(fresh.switch_corpus, "catalogue", return_value=base),
            patch.object(fresh, "_files", return_value=files),
        ):
            data = fresh.catalogue()
        self.assertEqual(list(data), list("abcd"))
        self.assertEqual(data["a"] + data["b"] + data["d"], [])
        self.assertEqual(
            data["c"], [{"name": "eligible.py", "offset": 1024, "block": b"B" * 2048}]
        )

    def test_repeats_and_boundaries(self):
        header = b"h" * 1024
        block = b"A" * 2048
        repeated = b"B" * 1536 + block[-512:]
        other = b"C" * 2048
        files = [
            ("a", "file0", header + block + repeated + other),
            ("b", "file1", header + block + repeated + other + b"x" * 2047),
            ("c", "file2", header + b"y" * 2047),
            ("d", "file3", header + b"z" * 2048),
        ]
        with (
            patch.object(fresh.switch_corpus, "catalogue", return_value={}),
            patch.object(fresh, "_files", return_value=files),
        ):
            data = fresh.catalogue()
            self.assertEqual(data, fresh.catalogue())
        self.assertEqual([r["offset"] for r in data["a"]], [1024, 5120])
        self.assertEqual([r["block"] for r in data["a"]], [block, other])
        self.assertEqual(data["b"] + data["c"], [])
        self.assertEqual(len(data["d"]), 1)

    def test_manifest_covers_short_sources(self):
        files = [("a", "one", b"x"), ("d", "two", b"123" * 2048)]
        with patch.object(fresh, "_files", return_value=files):
            expected = {
                name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                for _, name, data in files
            }
            self.assertEqual(fresh.manifests(), expected)
