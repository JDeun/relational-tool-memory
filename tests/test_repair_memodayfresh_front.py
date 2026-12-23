"""Exercise the raw SQL front with synthetic paired channel permutations."""

import sqlite3
import unittest

import numpy as np
from rtm_repair_memodayfresh_front import Front


def fixture():
    rng = np.random.default_rng(59)
    public = {"test": np.array([f"Notice 공지 {i}" for i in range(256)])}
    base = rng.integers(8, size=(32, 2))
    channel = np.arange(32) % 2
    probe = base.copy()
    probe[np.arange(32), channel] = (probe[np.arange(32), channel] + 1) % 8
    grid = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    states = np.stack([rng.permutation(grid) for _ in range(32)])
    raw = states.copy()
    raw[1::2] = raw[1::2, :, ::-1]
    flags = rng.integers(2, size=(256, 32, 2))
    dates = (rng.integers(8, size=(256, 32, 1)) + [0, 3]) % 8
    source = rng.integers(2, size=(256, 32))
    ep = {
        "dates": (rng.integers(8, size=(32, 1)) + [0, 1]) % 8,
        "base": base,
        "newProbe": probe,
        "current": (base[:, None, :] + raw) % 8,
        "histFlags": flags,
        "histDates": dates,
        "histDay": np.take_along_axis(dates, source[..., None], axis=-1)[..., 0],
    }
    expected = (1 - 2 * states).reshape(128, 2)
    factors = (1 - 2 * flags) * (1 - 2 * source[..., None])
    return public, ep, expected, factors


class FreshFrontTest(unittest.TestCase):
    def test_all_combinations(self):
        public, ep, current, factors = fixture()
        ids = np.repeat(np.arange(256), 128)
        orders = np.tile(np.arange(128), 256)
        with Front(public, ep) as front:
            texts, signs, dates = front.fetch(ids, orders)
            self.assertEqual(front.calls, 3 * len(ids))
        self.assertEqual(texts, public["test"][ids].tolist())
        self.assertEqual(signs.dtype, np.int64)
        self.assertEqual(dates.dtype, np.int64)
        np.testing.assert_array_equal(
            signs, current[orders] * factors[ids, orders // 4]
        )
        np.testing.assert_array_equal(dates, ep["dates"][orders // 4])

    def test_indexed_uncached_queries_and_snapshot(self):
        public, ep, _, _ = fixture()
        with Front(public, ep) as front:
            self.assertEqual(front.calls, 0)
            with self.assertRaises(sqlite3.OperationalError):
                front.db.execute("DELETE FROM archive")
            traces = []
            front.db.set_trace_callback(traces.append)
            first = front.fetch([7], [15])
            public["test"][7] = "changed"
            for arr in ep.values():
                arr.fill(0)
            again = front.fetch([7] * 8, [15] * 8)
            front.db.set_trace_callback(None)
            self.assertEqual(front.calls, 27)
            self.assertEqual(traces, traces[:3] * 9)
            self.assertEqual(len(traces), 27)
            self.assertIn("JOIN", traces[0])
            for sql in traces[:3]:
                plan = front.db.execute("EXPLAIN QUERY PLAN " + sql).fetchall()
                self.assertTrue(all("SEARCH" in row[-1] for row in plan))
            self.assertEqual(again[0], first[0] * 8)
            for j in (1, 2):
                np.testing.assert_array_equal(again[j], np.tile(first[j], (8, 1)))
        with self.assertRaises(sqlite3.ProgrammingError):
            front.fetch([0], [0])

    def test_bad_requests_and_receipts(self):
        public, ep, _, _ = fixture()
        with Front(public, ep) as front:
            for ids, orders in (
                ([0], []),
                ([256], [1]),
                ([0], [-1]),
                ([1], [128]),
                ([0.5], [1]),
            ):
                with self.assertRaises(ValueError):
                    front.fetch(ids, orders)
            texts, signs, dates = front.fetch([], [])
            self.assertEqual(texts, [])
            self.assertEqual(signs.shape, (0, 2))
            self.assertEqual(dates.shape, (0, 2))
            self.assertEqual(front.calls, 0)
        with self.assertRaises(ValueError):
            Front(public, {**ep, "newProbe": ep["base"]})
        ep["histDates"][1, 1] = ep["histDay"][1, 1]
        with self.assertRaises(ValueError):
            Front(public, ep)
