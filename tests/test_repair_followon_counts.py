"""Synthetic checks for the nine R7146 comparisons."""

import unittest

import numpy as np
from rtm_repair_followon_counts import totals


class FollowonCounts(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(146)
        self.index = self.rng.permutation(
            np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0)
        )
        self.truth = 1 - 2 * self.index[:, 2]
        self.choice = np.zeros((2, 55, 128), dtype=np.int8)
        self.passed = np.ones(2, bool)

    def report(self):
        return totals(self.choice, self.index, self.passed)

    def test_accuracy_and_all_nine_gaps(self):
        self.choice[:] = self.rng.integers(-1, 2, self.choice.shape)
        report = self.report()
        hits = np.where(self.choice == 0, 0.5, self.choice == self.truth)
        np.testing.assert_array_equal(report["mean"], hits.mean(-1))
        for field, col, count in (("group", 0, 8), ("language", 1, 2)):
            for k in range(count):
                expected = hits[..., self.index[:, col] == k].mean(-1)
                np.testing.assert_array_equal(report[field][k], expected)
        for exclude in [None, *range(8)]:
            keep = (
                np.ones(128, bool) if exclude is None else self.index[:, 0] != exclude
            )
            rates = hits[..., keep].mean(-1)
            target = report["delta"] if exclude is None else report["leave"][exclude]
            for m, row in enumerate(rates):
                direct = max(row[0], row[1], max(row[6:28]), row[32], max(row[35:43]))
                after = max(max(row[28:32]), max(row[43:47]), max(row[51:55]))
                expected = np.array(
                    [row[k] for k in (0, 2, 3, 5, 48, 49, 50)] + [direct, after]
                )
                np.testing.assert_allclose(
                    target[m], row[47] - expected, atol=1e-15, rtol=0
                )
        self.assertEqual(report["adopt"].shape, ())

    def test_required_blank_and_each_smaller_threshold(self):
        rows = [np.flatnonzero(self.index[:, 0] == g)[0] for g in range(8)]
        self.choice[:, 47, rows] = self.truth[rows]
        self.assertTrue(self.report()["adopt"])
        # Seven ties turned into hits yield less than three percentage points.
        self.choice[1, 47, rows[-1]] = 0
        self.assertFalse(self.report()["adopt"])
        np.testing.assert_array_equal(
            self.report()["accepted"][1], [False] + [True] * 8
        )
        self.choice[1, 47, rows[-1]] = self.truth[rows[-1]]
        # Three half-points clear one percentage point. Two do not.
        for j, k in enumerate((2, 3, 5, 48, 49, 50, 42, 54), start=1):
            with self.subTest(k=k):
                self.choice[0, k, rows[:5]] = self.truth[rows[:5]]
                self.assertTrue(self.report()["adopt"])
                self.choice[0, k, rows[5]] = self.truth[rows[5]]
                report = self.report()
                self.assertFalse(report["adopt"])
                self.assertFalse(report["both"][j])
                self.assertTrue(report["accepted"][1].all())
                self.choice[0, k] = 0
        self.passed[1] = False
        report = self.report()
        self.assertFalse(report["both"].any())
        self.assertFalse(report["adopt"])

    def test_control_membership(self):
        self.choice[:, 47] = self.truth
        for k in range(55):
            if k == 47:
                continue
            self.choice[:, k] = self.truth
            direct = k in (0, 1, 32) or 6 <= k < 28 or 35 <= k < 43
            after = 28 <= k < 32 or 43 <= k < 47 or 51 <= k < 55
            delta = self.report()["delta"]
            np.testing.assert_array_equal(delta[:, 7], 0 if direct else 0.5)
            np.testing.assert_array_equal(delta[:, 8], 0 if after else 0.5)
            self.choice[:, k] = 0

    def test_reselect_and_require_strict_omission(self):
        self.choice[:, 47] = self.truth
        for a, b in ((6, 32), (43, 54)):
            self.choice[:, a] = np.where(self.index[:, 0] == 2, 0, self.truth)
            self.choice[:, b] = np.where(self.index[:, 0] == 5, 0, self.truth)
        report = self.report()
        np.testing.assert_array_equal(report["delta"][:, 7:], 1 / 16)
        np.testing.assert_array_equal(report["leave"][[2, 5], :, 7:], 0)
        np.testing.assert_array_equal(report["leave"][3, :, 7:], 1 / 14)
        self.assertFalse(report["adopt"])

    def test_reject_malformed(self):
        with self.assertRaises(ValueError):
            totals(self.choice[:, :54], self.index, self.passed)
        with self.assertRaises(ValueError):
            totals(self.choice, self.index, self.passed.astype(int))
        self.choice[0, 47, 0] = 2
        with self.assertRaises(ValueError):
            self.report()
        self.choice.fill(0)
        self.index[0, 1] ^= 1
        with self.assertRaises(ValueError):
            self.report()
