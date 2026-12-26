"""Synthetic controls, thresholds, restoration and omission checks for R7137."""

import unittest

import numpy as np
from rtm_repair_freshtrust_counts import totals


class FreshTrustCountsTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(713701)
        self.index = self.rng.permutation(
            np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0)
        )
        self.truth = 1 - 2 * self.index[:, 2]
        self.choice = np.zeros((2, 47, 128), dtype=np.int8)
        self.passed = np.ones(2, bool)

    def count(self):
        return totals(self.choice, self.index, self.passed)

    def test_minimum_and_separate_text_decision(self):
        # Moving eight ties to hits is 3.125 pp. Seven would yield 2.734375 pp.
        rows = [np.flatnonzero(self.index[:, 0] == g)[0] for g in range(8)]
        self.choice[:, 5, rows] = self.truth[rows]
        result = self.count()
        np.testing.assert_array_equal(result["both"], [False] + [True] * 8)
        self.assertTrue(result["adopt"])
        self.choice[1, 5, rows[0]] = 0
        result = self.count()
        self.assertFalse(result["adopt"])
        np.testing.assert_array_equal(result["both"][1:], [False] + [True] * 7)
        self.choice[:, 32, rows[:3]] = self.truth[rows[:3]]
        self.assertTrue(self.count()["both"][0])
        self.choice[0, 32, rows[0]] = 0
        np.testing.assert_array_equal(self.count()["accepted"][:, 0], [False, True])
        self.passed[0] = False
        self.assertFalse(self.count()["both"].any())

    def test_boundaries_of_comparator_sets(self):
        self.choice[:, 5] = self.truth
        for k in (0, 1, 6, 17, 18, 27, 28, 31, 32, 33, 34, 35, 42, 43, 46):
            with self.subTest(k=k):
                self.choice[:, k] = self.truth
                delta = self.count()["delta"]
                self.assertEqual(delta[0, 0], 0.5 * ((k == 32) - (6 <= k <= 17)))
                self.assertEqual(
                    delta[0, 7], 0 if k in (0, 1, 6, 17, 18, 27, 32, 35, 42) else 0.5
                )
                self.assertEqual(delta[0, 8], 0 if k in (28, 31, 43, 46) else 0.5)
                self.choice[:, k] = 0

    def test_select_again_on_omission(self):
        g = self.index[:, 0]
        self.choice[:, 5] = self.truth
        for a, b in ((6, 17), (28, 46)):
            self.choice[:, a] = np.where(g == 2, 0, self.truth)
            self.choice[:, b] = np.where(g == 4, 0, self.truth)
        report = self.count()
        np.testing.assert_array_equal(report["delta"][:, 7:], 1 / 16)
        np.testing.assert_array_equal(report["leave"][[2, 4], :, 7:], 0)
        np.testing.assert_allclose(report["leave"][0, :, 7:], 1 / 14)
        self.assertFalse(report["adopt"])

    def test_independent_rate_reference(self):
        self.choice[:] = self.rng.integers(-1, 2, self.choice.shape)
        result = self.count()
        hits = np.where(self.choice == 0, 0.5, self.choice == self.truth)
        np.testing.assert_array_equal(result["mean"], hits.mean(-1))
        for k, name in enumerate(("group", "language")):
            for i in range((8, 2)[k]):
                np.testing.assert_array_equal(
                    result[name][i], hits[..., self.index[:, k] == i].mean(-1)
                )
        rates = hits.mean(-1)
        for j, control in enumerate((0, 2, 3, 4, 33, 34), start=1):
            np.testing.assert_array_equal(
                result["delta"][:, j], rates[:, 5] - rates[:, control]
            )
        self.assertEqual(result["leave"].shape, (8, 2, 9))
        self.assertEqual(result["accepted"].shape, (2, 9))
        self.assertEqual(result["adopt"].shape, ())

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            totals(self.choice[:, :46], self.index, self.passed)
        with self.assertRaises(ValueError):
            totals(self.choice, self.index, self.passed.astype(int))
        self.choice[0, 1, 1] = 2
        with self.assertRaises(ValueError):
            self.count()
        self.choice.fill(0)
        self.index[0, 1] ^= 1
        with self.assertRaises(ValueError):
            self.count()
