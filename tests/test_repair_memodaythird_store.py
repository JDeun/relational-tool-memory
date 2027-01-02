"""Trace the matched third-read budget against independent synthetic schedules."""

import sqlite3
import unittest
from collections import Counter
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayflow_store as flow
import rtm_repair_memodaythird_store as store
import rtm_repair_memomatrix_data as matrix


def _trial(streams=8, length=7):
    args = (206, streams, length, 0.31, 0.05, 0.92)
    panel = flow.collect(*args)
    n = streams * length
    sku = np.array(
        [next(x for x in range(4) if x not in pair) for pair in panel["probes"]],
        dtype=np.int64,
    )
    selected = np.zeros((3, streams, length), dtype=bool)
    for group in range(0, streams, 4):
        for t in range(length):
            selected[:2, group + t % 4, t] = True
            selected[2, group + (t + 1) % 4, t] = True
    return args, panel, {"sku": sku, "selected": selected.reshape(3, n)}


def _reference(args, panel, sku):
    seed, streams, length, switch, low, high = args
    n = streams * length
    rng = np.random.default_rng(seed)
    rng.integers(4, size=(n, 4, 8))
    old = rng.integers(4, size=n)
    rng.integers(4, size=(n, 8))
    rng.integers(1, 4, size=(n, 8))
    new = (old + rng.integers(1, 4, size=n)) % 4
    rng = np.random.default_rng(seed + 1)
    state = rng.integers(2, size=streams)
    flips = rng.random((streams, length - 1)) < switch
    change = rng.integers(2, size=n)
    chance = rng.random(n)
    fork = np.empty(n, dtype=np.int64)
    days = np.empty(n, dtype=np.int64)
    for i, product in enumerate(sku):
        stream, t = divmod(i, length)
        if t and flips[stream, t - 1]:
            state[stream] = 1 - state[stream]
        keep = chance[i] < (high if state[stream] else low)
        fork[i] = 2 * change[i] + keep
        provider = new[i] if change[i] else old[i]
        archived = panel["h"][i, product]
        exception = archived != panel["a"][i, old[i], product]
        days[i] = archived if keep and exception else panel["a"][i, provider, product]
    return fork, days


class ThirdStoreTest(unittest.TestCase):
    def test_sql_count_and_diagnostic_identity(self):
        for dims in ((4, 1), (8, 7)):
            args, panel, plan = _trial(*dims)
            n = len(panel["h"])
            sku = plan["sku"]
            fork, days = _reference(args, panel, sku)
            log = []
            db = sqlite3.connect(":memory:")
            db.set_trace_callback(log.append)
            with (
                patch.object(sqlite3, "connect", return_value=db),
                patch.object(matrix, "_current", side_effect=AssertionError),
            ):
                result = store.collect(panel, plan, *args)
            self.assertEqual(result.dtype, np.int64)
            self.assertEqual(result.shape, (3, n))
            np.testing.assert_array_equal(result, np.where(plan["selected"], days, -1))
            reads = [q for q in log if "JOIN current_account" in q]
            self.assertEqual(len(reads), 3 * n // 4)
            keys = Counter()
            for q in reads:
                self.assertIn("h.sku BETWEEN 0 AND 3", q)
                keys[q.split("WHERE ")[1].strip()] += 1
            wanted = Counter()
            for method in range(3):
                for row in np.flatnonzero(plan["selected"][method]):
                    key = f"c.fork = {fork[row]} AND h.store = {row} AND h.sku = {sku[row]} AND h.sku BETWEEN 0 AND 3"
                    wanted[key] += 1
            self.assertEqual(keys, wanted)
            self.assertEqual(max(keys.values()), 2)

    def test_malformed_plans_fail_before_sql(self):
        args, panel, plan = _trial(8, 7)
        selected = plan["selected"]
        moved = selected.copy()
        # Same total, but one extra selection at t=1 and none at t=0.
        moved[0, 0] = False
        moved[0, 1] = True
        cross = selected.copy()
        cross[0, 0] = False
        cross[0, 5 * 7] = True
        repeated = plan["sku"].copy()
        unselected = np.flatnonzero(~selected.any(axis=0))[0]
        repeated[unselected] = panel["probes"][unselected, 1]
        with patch.object(sqlite3, "connect", side_effect=AssertionError):
            for field, invalid in (
                ("selected", selected.astype(int)),
                ("selected", selected[:2]),
                ("selected", moved),
                ("selected", cross),
                ("sku", repeated),
                ("sku", panel["probes"][:, 0]),
                ("sku", plan["sku"] + 4),
                ("sku", plan["sku"].astype(float)),
                ("sku", plan["sku"][:-1]),
            ):
                with self.assertRaises(ValueError):
                    store.collect(panel, {**plan, field: invalid}, *args)
            with self.assertRaises(ValueError):
                store.collect(panel, plan, args[0], 7, *args[2:])

    def test_wrong_history_before_any_current_query(self):
        args, panel, plan = _trial(4, 3)
        panel["h"][0, 1] ^= 1
        log = []
        db = sqlite3.connect(":memory:")
        db.set_trace_callback(log.append)
        with (
            patch.object(sqlite3, "connect", return_value=db),
            self.assertRaises(AssertionError),
        ):
            store.collect(panel, plan, *args)
        self.assertFalse(any("JOIN current_account" in q for q in log))


if __name__ == "__main__":
    unittest.main()
