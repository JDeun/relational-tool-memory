"""Trace diagnostic reads and delayed feedback on small synthetic streams."""

import sqlite3
import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayflow_store as flow
from rtm_repair_memodaypair_plan import plan


def _reference(seed, streams, length, switch, low, high):
    n = streams * length
    rng = np.random.default_rng(seed + 1)
    initial = rng.integers(2, size=streams)
    flips = rng.random((streams, length - 1)) < switch
    fork = 2 * rng.integers(2, size=n)
    u = rng.random(n)
    item = 4 + rng.integers(4, size=n)
    korean = rng.integers(2, size=n)
    for s, state in enumerate(initial):
        for t in range(length):
            i = s * length + t
            if t and flips[s, t - 1]:
                state = 1 - state
            fork[i] += int(u[i] < (high if state else low))
    rng = np.random.default_rng(seed)
    a = rng.integers(4, size=(n, 4, 8))
    old = rng.integers(4, size=n)
    exception = rng.integers(4, size=(n, 8)) == 0
    h = (a[np.arange(n), old] + exception * rng.integers(1, 4, size=(n, 8))) % 4
    now = (old + (fork // 2) * rng.integers(1, 4, size=n)) % 4
    days = np.where(exception & (fork[:, None] % 2 == 1), h, a[np.arange(n), now])
    return a, h, fork, item, korean, days


class DayFlowTest(unittest.TestCase):
    def check_stream(self, args, training):
        _, streams, length, *_ = args
        n = streams * length
        a, h, fork, item, korean, days = _reference(*args)
        tree = plan(a, h)
        logs = []
        connect = sqlite3.connect

        def trace(*args, **kwargs):
            db = connect(*args, **kwargs)
            db.set_trace_callback(logs.append)
            return db

        with (
            patch.object(sqlite3, "connect", side_effect=trace),
            patch.object(flow.matrix, "_current", side_effect=AssertionError),
        ):
            rows = flow.collect(*args, training=training)
        queries = [sql for sql in logs if "JOIN current_account" in sql]
        self.assertEqual(len(queries), 3 * n - (0 if training else streams))
        reads = iter(queries)

        def check_sql(i, sku):
            query = next(reads)
            self.assertIn(
                f"c.fork = {fork[i]} AND h.store = {i} AND h.sku = {sku} ", query
            )
            self.assertIn("BETWEEN 0 AND 3" if sku < 4 else "BETWEEN 4 AND 7", query)

        expected = {"a": a, "h": h, "item": item, "korean": korean}
        labels = days[np.arange(n), item]
        previous = np.roll(labels, 1)
        previous[::length] = -1
        expected["previous"] = previous
        first = tree["first"]
        second = tree["second"][np.arange(n), days[np.arange(n), first]]
        expected["probes"] = np.column_stack((first, second))
        expected["receipts"] = np.take_along_axis(days, expected["probes"], axis=1)
        if training:
            expected["label"] = labels
        self.assertEqual(rows.keys(), expected.keys())
        for key, value in expected.items():
            self.assertEqual(rows[key].dtype, np.int64)
            np.testing.assert_array_equal(rows[key], value)
        for i in range(n):
            if i % length:
                check_sql(i - 1, item[i - 1])
            check_sql(i, first[i])
            check_sql(i, second[i])
            if training and (i + 1) % length == 0:
                check_sql(i, item[i])

    def test_feedback_timing(self):
        for training in (False, True):
            for args in (
                (174, 4, 9, 0.32, 0.1, 0.85),
                (691, 3, 4, 1, 0, 1),
                (413, 2, 5, 0, 0, 1),
                (23, 3, 1, 0.1, 0.3, 0.6),
            ):
                with self.subTest(training=training, args=args):
                    self.check_stream(args, training)

    def test_invalid_arguments(self):
        with patch.object(flow.matrix, "public", side_effect=AssertionError):
            for args in (
                (1, 0, 1, 0, 1),
                (0, 1, 1, 0, 1),
                (2, 2, np.nan, 0, 1),
                (1, 2, 1, 0, 1.1),
            ):
                with self.assertRaises(ValueError):
                    flow.collect(7, *args)
            with self.assertRaises(TypeError):
                flow.collect(3, 1, 2, 0, 0, 1, training="false")

    def test_invalid_diagnostics_fail_before_current_queries(self):
        with patch.object(flow.store, "_install", side_effect=AssertionError):
            for second in (0, 4):
                invalid = {"first": np.zeros(2, int), "second": np.full((2, 4), second)}
                with (
                    patch.object(flow, "plan", return_value=invalid),
                    self.assertRaises(ValueError),
                ):
                    flow.collect(37, 1, 2, 0, 0, 1)


if __name__ == "__main__":
    unittest.main()
