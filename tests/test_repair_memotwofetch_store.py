"""Trace actual SQLite access for synthetic account selections."""

import sqlite3
import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memomatrix_data as matrix
from rtm_repair_memodaypair_plan import plan
from rtm_repair_memotwofetch_store import Store


class TwoFetchStoreTest(unittest.TestCase):
    def test_delayed_scoped_reads(self):
        db = sqlite3.connect(":memory:")
        log = []
        db.set_trace_callback(log.append)
        with (
            patch("sqlite3.connect", return_value=db),
            patch.object(matrix, "_current", side_effect=AssertionError),
            Store(seed=368, n=11, choice=25) as store,
        ):
            self.assertFalse(
                any(
                    "current_account" in sql and sql.lstrip().startswith("SELECT")
                    for sql in log
                )
            )
            self.assertEqual(store.reads, [])
            self.assertEqual(store.queries, [])
            log.clear()
            for invalid in (
                None,
                -1,
                11,
                True,
                np.bool_(False),
                "2",
                2.5,
                np.array([1]),
            ):
                with self.assertRaises((TypeError, ValueError)):
                    store.fetch(invalid)
            self.assertEqual(log, [])
            self.assertEqual(store.reads, [])
            self.assertEqual(store.queries, [])
            for i in (8, np.int64(1), 8):
                log.clear()
                result = store.fetch(i)
                self.assertEqual(len(log), 3)
                self.assertIn(f"WHERE store = {i} ORDER BY sku", log[0])
                for k, sku in enumerate((result["first"], result["second"]), start=1):
                    self.assertIn("JOIN current_account", log[k])
                    self.assertIn(f"h.store = {i} AND h.sku = {sku} ", log[k])
                    self.assertIn(sku, range(4))
                self.assertNotEqual(result["first"], result["second"])
            self.assertEqual(store.reads, [8, 1, 8])
            self.assertEqual([v[0] for v in store.queries], [8, 8, 1, 1, 8, 8])
            self.assertEqual(store.queries[:2], store.queries[-2:])
        with self.assertRaises(sqlite3.ProgrammingError):
            db.execute("SELECT 1")
        with self.assertRaises(RuntimeError):
            store.fetch(0)

    def test_reproduce_matched_forks_and_oracle(self):
        n = 32
        raw = matrix.simulate(743, n, True)
        fork = np.random.default_rng(605).integers(4, size=n)
        self.assertEqual(set(fork), set(range(4)))
        tree = plan(raw["a"], raw["h"])
        reads, queries = [], []
        with Store(seed=743, n=n, choice=605) as store:
            for i in reversed(range(n)):
                result = store.fetch(i)
                self.assertEqual(
                    set(result), {"a", "h", "first", "second", "r", "s", "oracle"}
                )
                np.testing.assert_array_equal(result["a"], raw["a"][i])
                np.testing.assert_array_equal(result["h"], raw["h"][i])
                target = raw["y"][i, fork[i]]
                first = tree["first"][i]
                r = target[first]
                second = tree["second"][i, r]
                s = target[second]
                self.assertEqual(
                    (result["first"], result["second"], result["r"], result["s"]),
                    (first, second, r, s),
                )
                np.testing.assert_array_equal(
                    result["oracle"], tree["oracle"][i, 5 + 4 * r + s]
                )
                reads.append(i)
                queries.extend(((i, first, r), (i, second, s)))
        self.assertEqual(store.reads, reads)
        self.assertEqual(store.queries, queries)
