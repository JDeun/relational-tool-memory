"""Synthetic checks of delayed rechecks, virtual corrections and SQL counts."""

import sqlite3
import unittest

import numpy as np
from rtm_repair_memodaydefer_front import Front


def fixture():
    rng = np.random.default_rng(137)
    public = {"test": np.array([f"안내문 {i}" for i in range(256)])}
    base = rng.integers(8, size=(32, 2))
    probe = base.copy()
    probe[np.arange(32), np.arange(32) % 2] ^= 1
    grid = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    state = np.stack([rng.permutation(grid) for _ in range(32)])
    live = state.copy()
    live[1::2] = live[1::2, :, ::-1]
    flags = rng.integers(2, size=(2, 256, 32, 2))
    offers = (rng.integers(8, size=(2, 256, 32, 1)) + [0, 3]) % 8
    source = rng.integers(2, size=(2, 256, 32))
    received = np.take_along_axis(offers, source[..., None], axis=-1)[..., 0]
    coupled = rng.random((256, 32)) < 0.5
    checked = np.full((256, 32), -1, dtype=np.int64)
    checked[:, ::4] = offers[0, :, ::4].sum(-1) - received[0, :, ::4]
    checked[:, 2::4] = received[0, :, 2::4]
    ep = {
        "base": base,
        "newProbe": probe,
        "current": base[:, None, :] ^ live,
        "dates": (rng.integers(8, size=(32, 1)) + [0, 1]) % 8,
        "flags": flags,
        "offers": offers,
        "received": received,
        "checked": checked,
        "coupled": coupled,
    }
    source[0, :, ::4] ^= 1
    source[1, :, ::4] ^= coupled[:, ::4]
    relative = source[..., None] ^ flags
    both = 1 - 2 * (relative[..., None, :] ^ state)
    a, b = both
    use_b = ((a != b).sum(-1) == 1) & (b[..., 0] == b[..., 1])
    expected = np.where(use_b[..., None], b, a).reshape(-1, 2)
    return public, ep, expected


class DeferFrontTest(unittest.TestCase):
    def test_all_states_and_recovery(self):
        public, ep, expected = fixture()
        ids = np.repeat(np.arange(256), 128)
        orders = np.tile(np.arange(128), 256)
        with Front(public, ep) as front:
            for k, damaged in enumerate((False, True, False), 1):
                texts, signs, dates = front.fetch(ids, orders, damaged=damaged)
                self.assertEqual(texts, public["test"][ids].tolist())
                self.assertEqual(signs.dtype, np.int64)
                self.assertEqual(dates.dtype, np.int64)
                np.testing.assert_array_equal(signs, -expected if damaged else expected)
                np.testing.assert_array_equal(dates, ep["dates"][orders // 4])
                self.assertEqual(front.rechecks, k * len(ids) // 2)
                self.assertEqual(front.calls, 4 * k * len(ids) + front.rechecks)

    def test_replays_four_or_five_indexed_queries(self):
        public, ep, _ = fixture()
        with Front(public, ep) as front:
            self.assertEqual((front.calls, front.rechecks), (0, 0))
            with self.assertRaises(sqlite3.OperationalError):
                front.db.execute("DELETE FROM recheck")
            queries = []
            front.db.set_trace_callback(queries.append)
            first = front.fetch([7, 7, 7], [0, 4, 8])
            for data in ep.values():
                data.fill(0)
            public["test"][7] = "edited"
            again = front.fetch([7, 7, 7], [0, 4, 8])
            front.db.set_trace_callback(None)
            self.assertEqual(first[0], again[0])
            np.testing.assert_array_equal(first[1:], again[1:])
            self.assertEqual((front.calls, front.rechecks), (28, 4))
            self.assertEqual(queries, queries[:14] * 2)
            self.assertEqual(len(queries), 28)
            self.assertIn("JOIN", queries[0])
            self.assertEqual(
                [i for i, q in enumerate(queries[:14]) if "FROM recheck" in q], [4, 13]
            )
            for query in queries[:14]:
                plan = front.db.execute("EXPLAIN QUERY PLAN " + query).fetchall()
                self.assertTrue(all("SEARCH" in row[-1] for row in plan))
        with self.assertRaises(sqlite3.ProgrammingError):
            front.fetch([7], [0])

    def test_invalid_inputs(self):
        public, ep, _ = fixture()
        with Front(public, ep) as front:
            for ids, orders in (([1], []), ([-1], [0]), ([1], [128])):
                with self.assertRaises(ValueError):
                    front.fetch(ids, orders)
            with self.assertRaises(ValueError):
                front.fetch([1], [2], damaged=1)
            self.assertEqual(front.fetch([], [])[1].shape, (0, 2))
            self.assertEqual(front.calls, 0)
        for key, bad in (
            ("checked", np.full((256, 32), -2)),
            ("checked", ep["checked"] + 9),
            ("coupled", ep["coupled"].astype(np.int64)),
            ("received", ep["received"] + 8),
            ("newProbe", ep["base"]),
        ):
            with self.assertRaises(ValueError):
                Front(public, {**ep, key: bad})
