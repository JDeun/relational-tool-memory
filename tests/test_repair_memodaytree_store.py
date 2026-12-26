"""Trace independent, sequential SQL probes on synthetic delivery histories."""

import sqlite3
import unittest
from contextlib import closing
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaytree_store as store
import rtm_repair_memomatrix_data as matrix


def _sample(n=12, seed=704):
    a, h = matrix.public(seed, n)
    first = np.arange(2 * n * 5).reshape(2, n, 5) % 4
    second = (first[..., None] + [1, 2, 3, 1]) % 4
    return seed, a, h, first, second


class DayTreeStoreTest(unittest.TestCase):
    def test_sequential_sql_trace_and_matched_worlds(self):
        seed, a, h, first, second = _sample()
        n = len(h)
        # Independent synthetic reference for the four diagnostic columns only.
        rng = np.random.default_rng(seed)
        rng.integers(4, size=(n, 4, 8))
        old = rng.integers(4, size=n)
        rng.integers(4, size=(n, 8))
        rng.integers(1, 4, size=(n, 8))
        new = (old + rng.integers(1, 4, size=n)) % 4
        db = sqlite3.connect(":memory:")
        log = []
        db.set_trace_callback(log.append)
        with (
            patch.object(store.sqlite3, "connect", return_value=db),
            patch.object(matrix, "_current", side_effect=AssertionError),
        ):
            z = store.execute(seed, a, h, first, second)
        self.assertEqual(set(z), {"probes", "replies"})
        for arr in z.values():
            self.assertEqual(arr.shape, (2, n, 4, 5, 2))
            self.assertEqual(arr.dtype, np.int64)
        selects = [s for s in log if s.lstrip().startswith("SELECT")]
        self.assertEqual(len(selects), 40 + 80 * n)
        self.assertTrue(all("current_account" not in s for s in selects[:40]))
        lookups = iter(selects[40:])
        adapted = 0
        for m, i, fork, policy in np.ndindex(2, n, 4, 5):
            provider = old[i] if fork < 2 else new[i]
            excepted = h[i, :4] != a[i, old[i], :4]
            days = np.where(excepted & bool(fork % 2), h[i, :4], a[i, provider, :4])
            item = first[m, i, policy]
            follow = second[m, i, policy, days[item]]
            adapted += int(follow != second[m, i, policy, 0])
            self.assertNotEqual(item, follow)
            for step, sku in enumerate((item, follow)):
                sql = next(lookups)
                self.assertIn("JOIN current_account", sql)
                self.assertIn(
                    f"c.fork = {fork} AND h.store = {i} AND h.sku = {sku} ", sql
                )
                self.assertIn("h.sku BETWEEN 0 AND 3", sql)
                self.assertEqual(z["probes"][m, i, fork, policy, step], sku)
                self.assertEqual(z["replies"][m, i, fork, policy, step], days[sku])
        self.assertGreater(adapted, 0)
        with self.assertRaises(sqlite3.ProgrammingError):
            db.execute("SELECT 1")

    def test_target_columns_excluded_by_sql_itself(self):
        seed, a, h, *_ = _sample(2)
        with closing(sqlite3.connect(":memory:")) as db:
            store._install(db, seed, a, h)
            for sku in (-1, 4, 5, 6, 7):
                self.assertEqual(db.execute(store._PROBE, (0, 0, sku)).fetchall(), [])
            with self.assertRaises(sqlite3.OperationalError):
                db.execute("DELETE FROM current_account")

    def test_mismatched_history_never_queries_current(self):
        seed, a, h, first, second = _sample(3)
        h[0, 0] ^= 1
        db = sqlite3.connect(":memory:")
        log = []
        db.set_trace_callback(log.append)
        with (
            patch.object(store.sqlite3, "connect", return_value=db),
            self.assertRaises(AssertionError),
        ):
            store.execute(seed, a, h, first, second)
        self.assertFalse(any("current_account" in statement for statement in log))

    def test_invalid_questions_fail_before_setup(self):
        seed, a, h, first, second = _sample(2)
        repeat = second.copy()
        repeat[0, 1, 2, 3] = first[0, 1, 2]
        with patch.object(store.sqlite3, "connect", side_effect=AssertionError):
            for x, y in (
                (first, repeat),
                (first, second[..., :3]),
                (first.astype(float), second),
                (first + 4, second),
                (first, second - 4),
            ):
                with self.assertRaises(ValueError):
                    store.execute(seed, a, h, x, y)


if __name__ == "__main__":
    unittest.main()
