"""Trace synthetic stale and fresh reads and verify the single-query budget."""

import sqlite3
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayecho_extra as echo
import rtm_repair_memodayflow_store as flow
from rtm_repair_memodaythird_plan import plan


def _trial():
    args = (614, 8, 24, 0.14, 0.12, 0.85)
    panel = flow.collect(*args)
    return panel, plan(panel, args[2]), args


def _reference(panel, sku, args):
    seed, streams, length, switch, low, high = args
    n = streams * length
    rng = np.random.default_rng(seed)
    a = rng.integers(4, size=(n, 4, 8))
    old = rng.integers(4, size=n)
    exceptional = rng.integers(4, size=(n, 8)) == 0
    rng.integers(1, 4, size=(n, 8))
    new = (old + rng.integers(1, 4, size=n)) % 4
    rng = np.random.default_rng(seed + 1)
    state = rng.integers(2, size=streams)
    flips = rng.random((streams, length - 1)) < switch
    changed = rng.integers(2, size=n)
    u = rng.random(n)
    fork = np.empty(n, dtype=np.int64)
    fresh = np.empty(n, dtype=np.int64)
    stale = np.random.default_rng(seed + 2).random(n) < 0.5
    for i, product in enumerate(sku):
        stream, t = divmod(i, length)
        if t and flips[stream, t - 1]:
            state[stream] = 1 - state[stream]
        keep = u[i] < (high if state[stream] else low)
        fork[i] = 2 * changed[i] + keep
        provider = new[i] if changed[i] else old[i]
        if keep and exceptional[i, product]:
            fresh[i] = panel["h"][i, product]
        else:
            fresh[i] = a[i, provider, product]
    archived = panel["h"][np.arange(n), sku]
    return fork, stale, fresh, archived


class EchoTest(unittest.TestCase):
    def test_exactly_one_read_per_quartet(self):
        panel, alloc, args = _trial()
        mask = alloc["selected"][0]
        sku = alloc["sku"]
        fork, stale, fresh, archived = _reference(panel, sku, args)
        self.assertTrue((mask & stale & (fresh != archived)).any())
        self.assertTrue((mask & ~stale & (fresh != archived)).any())
        logs = []
        db = sqlite3.connect(":memory:")
        db.set_trace_callback(logs.append)
        with (
            patch.object(sqlite3, "connect", return_value=db),
            patch.object(flow.matrix, "_current", side_effect=AssertionError),
        ):
            result = echo.collect(panel, alloc, *args)
        expected = np.where(mask, np.where(stale, archived, fresh), -1)
        np.testing.assert_array_equal(result, expected[None], strict=True)
        reads = [
            sql
            for sql in logs
            if sql.lstrip().startswith("SELECT") and "current_account" in sql
        ]
        self.assertEqual(len(reads), len(mask) // 4)
        for sql, i in zip(reads, np.flatnonzero(mask), strict=True):
            self.assertIn(f"WHEN {int(stale[i])} = 1 THEN h.archived", sql)
            self.assertIn(
                f"c.fork = {fork[i]} AND h.store = {i} AND h.sku = {sku[i]} ", sql
            )
            self.assertIn("h.sku BETWEEN 0 AND 3", sql)
            self.assertEqual(sql.count("SELECT"), 1)

    def test_only_receipt_returned_and_flags_independent_of_allocation(self):
        panel, alloc, args = _trial()
        public = {**panel, **alloc}
        data = SimpleNamespace(
            TEST=args,
            read=lambda n: public,
            panel=lambda d: panel,
            REG="test",
            PINS={8: "input"},
        )
        meta, arrays = echo.evaluate(data, 8)
        self.assertEqual(set(arrays), {"extra"})
        self.assertEqual(meta["run"], 9)
        self.assertEqual(meta["sources"], ["input"])
        original = arrays["extra"][0]
        other = alloc["selected"].copy()
        other[0] = other[2]
        again = echo.collect(panel, {**alloc, "selected": other}, *args)[0]
        overlap = other[0] & alloc["selected"][0]
        self.assertTrue(overlap.any())
        self.assertTrue((other[0] != alloc["selected"][0]).any())
        np.testing.assert_array_equal(again[overlap], original[overlap])

    def test_bad_allocations_rejected_before_any_read(self):
        panel, alloc, args = _trial()
        invalid = alloc["selected"].copy()
        invalid[0, 0] ^= True
        with patch.object(sqlite3, "connect", side_effect=AssertionError):
            for key, value in (
                ("selected", invalid),
                ("selected", alloc["selected"][:1]),
                ("sku", alloc["sku"] + 4),
                ("sku", panel["probes"][:, 0]),
                ("sku", panel["probes"][:, 1]),
            ):
                with self.assertRaises(ValueError):
                    echo.collect(panel, {**alloc, key: value}, *args)


if __name__ == "__main__":
    unittest.main()
