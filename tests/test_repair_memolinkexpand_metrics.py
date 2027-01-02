"""Synthetic rule truth tables, paired transfer scores and discovery counts."""

import unittest
from itertools import combinations

import numpy as np
from rtm_repair_memolinkexpand_metrics import metrics

# Explicit effective state codes, columns 00, 01, 10, 11.
TABLE = np.array(
    [
        [0, 0, 0, 0],
        [0, 0, 0, 3],
        [0, 2, 1, 0],
        [0, 2, 1, 3],
        [0, 1, 2, 0],
        [0, 1, 2, 3],
        [0, 3, 3, 0],
        [0, 3, 3, 3],
    ]
)


def fixture():
    row = np.arange(8192)
    code = row % 8
    state = (row // 8) % 4
    future_state = row % 3 + 1
    current = np.repeat(TABLE[code, state, None], 14, axis=1)
    future = np.repeat(TABLE[code, None, 1:], 14, axis=1)
    future[:, 1] ^= 1
    current[:, 3] ^= 1
    # The first and last fixed strategies succeed on complementary providers.
    current[4096:, 4] ^= 1
    future[4096:, 4] ^= 1
    current[:4096, 13] ^= 1
    future[:4096, 13] ^= 1
    current[:, 5:13] ^= 1
    future[:, 5:13] ^= 1
    tests = np.array([(2, 3, 4)] * 4 + list(combinations(range(5), 3)))
    probe = np.tile(tests, (8192, 1, 1))
    bits = np.column_stack((state // 2, state % 2, code // 4, code // 2 % 2, code % 2))
    answer = np.take_along_axis(bits[:, None, :], probe, axis=2)
    novel = np.zeros_like(current, dtype=bool)
    novel[:, 0] = ~np.isin(code, (0, 3, 5))
    h = {
        "current": current,
        "future": future,
        "probe": probe,
        "answer": answer,
        "novel": novel,
    }
    return state, code, future_state, h


class LinkExpandMetrics(unittest.TestCase):
    def test_known_and_new_rules(self):
        z = metrics(*fixture())
        np.testing.assert_array_equal(z["codeN"], 1024)
        np.testing.assert_array_equal(z["codeHits"][:, 0], 1024)
        np.testing.assert_array_equal(z["codeHits"].sum(axis=0), z["counts"])
        np.testing.assert_array_equal(
            z["counts"][:4], [[8192, 8192], [8192, 0], [8192, 8192], [0, 8192]]
        )
        np.testing.assert_array_equal(z["byPair"][:, 0], 512)
        np.testing.assert_array_equal(z["rate"][:4], [1, 0.5, 1, 0.5])
        np.testing.assert_array_equal(z["usage"].sum(axis=-1), 8192)
        self.assertEqual(z["usage"][13, 2, 4], 8192)

    def test_future_revealed_only_for_scoring(self):
        state, code, next_state, h = fixture()
        h["future"][:, 0, 2] ^= 1
        next_state[:] = 1
        np.testing.assert_array_equal(
            metrics(state, code, next_state, h)["counts"][0], 8192
        )
        next_state[:] = 3
        np.testing.assert_array_equal(
            metrics(state, code, next_state, h)["counts"][0], [8192, 0]
        )

    def test_detection_denominators(self):
        state, code, next_state, h = fixture()
        h["novel"][:, 2] = np.isin(code, (1, 2, 3))
        z = metrics(state, code, next_state, h)
        np.testing.assert_array_equal(
            z["novelCounts"][:3], [[5120, 0, 0], [0, 0, 5120], [2048, 1024, 3072]]
        )
        np.testing.assert_allclose(z["precision"][:3], [1, 0, 2 / 3])
        np.testing.assert_allclose(z["recall"][:3], [1, 0, 2 / 5])

    def test_best_fixed_reselected_and_lower_bound(self):
        args = fixture()
        z = metrics(*args)
        draw = np.random.default_rng(815204).integers(32, size=(4096, 32))
        left = (draw < 16).mean(axis=1)
        interval = np.percentile(np.minimum(left, 1 - left), [2.5, 97.5])
        np.testing.assert_array_equal(z["interval"][2], interval)
        np.testing.assert_array_equal(z["delta"], 0.5)
        self.assertTrue(z["improved"])
        future = args[-1]["future"]
        future[256:, 1] = future[256:, 0]
        z = metrics(*args)
        self.assertGreater(z["delta"][0], 0.01)
        self.assertEqual(z["interval"][0, 0], 0)
        self.assertFalse(z["improved"])

    def test_thresholds_and_distinct_checks(self):
        for col, misses in ((1, 6), (3, 6), (4, 3)):
            args = fixture()
            h = args[-1]
            h["current"][:, col] = h["current"][:, 0]
            h["future"][:, col] = h["future"][:, 0]
            v = h["current"][:, col].reshape(32, 256)
            v[:, :misses] ^= 1
            self.assertTrue(metrics(*args)["improved"])
            v[:, misses - 1] ^= 1
            self.assertFalse(metrics(*args)["improved"])
        args[-1]["probe"][0, 0, 0] = 3
        with self.assertRaisesRegex(ValueError, "distinct"):
            metrics(*args)
