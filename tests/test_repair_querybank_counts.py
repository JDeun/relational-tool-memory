"""Synthetic half-point thresholds and omitted-pair controls for R7173."""

import unittest

import numpy as np
from rtm_repair_querybank_counts import totals


class QueryBankCounts(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(173)
        self.index = self.rng.permutation(
            np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0)
        )
        self.truth = 1 - 2 * self.index[:, 2]
        self.choice = np.zeros((2, 50, 128), dtype=np.int8)
        self.passed = np.ones(2, bool)

    def report(self):
        return totals(self.choice, self.index, self.passed)

    def test_independent_per_ticket_counts(self):
        self.choice[:] = self.rng.integers(-1, 2, size=self.choice.shape)
        result = self.report()
        self.assertEqual(
            set(result),
            {
                "mean",
                "group",
                "language",
                "delta",
                "leave",
                "accepted",
                "both",
                "adopt",
            },
        )
        hits = np.where(self.choice == 0, 0.5, self.choice == self.truth)
        np.testing.assert_array_equal(result["mean"], hits.mean(-1))
        for key, n, column in (("group", 8, 0), ("language", 2, 1)):
            for i in range(n):
                np.testing.assert_array_equal(
                    result[key][i], hits[..., self.index[:, column] == i].mean(-1)
                )
        self.assertEqual(result["leave"].shape, (8, 2, 8))
        self.assertEqual(result["accepted"].shape, (2, 8))
        self.assertEqual(result["both"].shape, (8,))
        self.assertEqual(result["adopt"].shape, ())
        for omit in [None, *range(8)]:
            keep = np.ones(128, bool) if omit is None else self.index[:, 0] != omit
            actual = result["delta"] if omit is None else result["leave"][omit]
            for model, row in enumerate(hits[..., keep].sum(-1)):
                best = max(row[i] for i in range(50) if i not in range(2, 9))
                values = [row[j] for j in (0, 2, 3, 4, 5, 6, 8)] + [best]
                expected = (row[7] - np.array(values)) / keep.sum()
                np.testing.assert_array_equal(actual[model], expected)

    def test_direct_membership_by_reader(self):
        self.choice[:, 7] = self.truth
        for j in range(50):
            if j == 7:
                continue
            self.choice[:, j] = self.truth
            with self.subTest(reader=j):
                gap = self.report()["delta"][:, 7]
                np.testing.assert_array_equal(gap, 0 if j < 2 or j >= 9 else 0.5)
            self.choice[:, j] = 0

    def test_thresholds_and_restoration(self):
        rows = np.array([np.flatnonzero(self.index[:, 0] == g)[0] for g in range(8)])
        # Eight extra half-points clear 3 pp, while seven fall short.
        self.choice[:, 7, rows] = self.truth[rows]
        self.assertTrue(self.report()["adopt"])
        self.choice[0, 7, rows[0]] = 0
        result = self.report()
        np.testing.assert_array_equal(result["both"], [False] + [True] * 7)
        self.assertFalse(result["adopt"])
        self.choice[0, 7, rows[0]] = self.truth[rows[0]]
        # Each remaining comparison needs three half-points, not two.
        for column, reader in enumerate((2, 3, 4, 5, 6, 8, 49), start=1):
            with self.subTest(reader=reader):
                self.choice[1, reader, rows[:5]] = self.truth[rows[:5]]
                self.assertTrue(self.report()["adopt"])
                self.choice[1, reader, rows[5]] = self.truth[rows[5]]
                result = self.report()
                expected = np.ones((2, 8), bool)
                expected[1, column] = False
                np.testing.assert_array_equal(result["accepted"], expected)
                self.assertFalse(result["adopt"])
                self.choice[1, reader] = 0
        self.passed[0] = False
        self.assertFalse(self.report()["both"].any())
        self.assertFalse(self.report()["adopt"])

    def test_omission_changes_winner(self):
        self.choice[:, 7] = self.truth
        for reader, g in ((1, 3), (9, 6)):
            self.choice[:, reader] = np.where(self.index[:, 0] == g, 0, self.truth)
        result = self.report()
        np.testing.assert_array_equal(result["delta"][:, -1], 1 / 16)
        np.testing.assert_array_equal(result["leave"][[3, 6], :, -1], 0)
        np.testing.assert_array_equal(result["leave"][0, :, -1], 1 / 14)
        np.testing.assert_array_equal(result["both"], [True] * 7 + [False])
        self.assertFalse(result["adopt"])

    def test_malformed_inputs(self):
        with self.assertRaises(ValueError):
            totals(self.choice[:, :49], self.index, self.passed)
        with self.assertRaises(ValueError):
            totals(self.choice, self.index, self.passed.astype(int))
        self.choice.flat[0] = -2
        with self.assertRaises(ValueError):
            self.report()
        self.choice.fill(0)
        self.index[0, 1] ^= 1
        with self.assertRaises(ValueError):
            self.report()
