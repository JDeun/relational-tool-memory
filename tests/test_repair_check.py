"""Synthetic four-case repair clusters for the R6087 audit."""

import unittest

import numpy as np
from rtm_repair_check import verify


class TestRepairCheck(unittest.TestCase):
    def setUp(self):
        self.target = np.tile([True, True, False, False], (12, 1))
        self.far = np.tile([False, True, False, True], (12, 1))
        self.prob = np.full((2, 8, 12, 4), 0.5)
        self.prob[:, 0] = [0.875, 0.875, 0.125, 0.125]

    def tables(self):
        rank = np.argsort(np.abs(self.prob - 0.5), axis=-1, kind="stable")
        buy = np.zeros_like(self.prob, dtype=bool)
        np.put_along_axis(buy, rank[..., :1], True, axis=-1)
        exact = np.where(
            buy, True, np.where(self.target, self.prob >= 0.5, self.prob < 0.5)
        )
        return self.prob, buy, exact, self.target, self.far

    def test_off_and_all_comparisons(self):
        for flag in verify(*self.tables()).values():
            np.testing.assert_array_equal(flag, [True, True])
        self.prob[0, 3] = self.prob[0, 0]
        self.prob[1, 7] = self.prob[1, 0]
        result = verify(*self.tables())
        np.testing.assert_array_equal(result["improved"], [False, True])
        np.testing.assert_array_equal(result["unique"], [False, False])

    def test_inspection_and_repairs(self):
        p, buy, exact, y, far = self.tables()
        for altered in ([False] * 4, [True] * 4, [False, True, False, False]):
            corrupted = buy.copy()
            corrupted[0, 3, 1] = altered
            with self.assertRaisesRegex(ValueError, "inspection"):
                verify(p, corrupted, exact, y, far)
        for item in (0, 1, 2):
            corrupted = exact.copy()
            corrupted[1, 6, 2, item] ^= True
            with self.assertRaisesRegex(ValueError, "outcomes"):
                verify(p, buy, corrupted, y, far)

    def test_cost_of_inspection_in_far_subset(self):
        # All repairs succeed. Only the joint arm buys a far inspection.
        self.prob[0, 0] = [1, 0.75, 0, 0]
        self.prob[0, 3] = [0.625, 0.625, 0.375, 0.375]
        self.assertTrue(self.tables()[2][0, [0, 3]].all())
        np.testing.assert_array_equal(verify(*self.tables())["improved"], [False, True])

    def test_overall_cost_even_with_lower_brier(self):
        # Both methods buy only near checks. The joint arm also misses a near repair.
        self.prob[1, 0] = [0.25, 1, 0.5, 0]
        self.prob[1, 3] = [0.51, 0.51, 0.49, 0.49]
        np.testing.assert_array_equal(verify(*self.tables())["improved"], [True, False])

    def test_pair_is_the_independent_unit(self):
        self.prob[0, 3] = self.prob[0, 0]
        self.prob[0, 3, :2] = 0.5
        gain = np.square(self.prob[0, 3] - self.target) - np.square(
            self.prob[0, 0] - self.target
        )
        self.assertGreater(gain.mean(), 0.01)
        self.assertGreater(gain.mean(), 2 * gain.std(ddof=1) / np.sqrt(48))
        np.testing.assert_array_equal(verify(*self.tables())["improved"], [False, True])

    def test_invalid_probabilities_and_joint_balance(self):
        p, buy, exact, y, far = self.tables()
        for bad in (np.nan, -0.01, 1.01):
            corrupted = p.copy()
            corrupted[0, 0, 0, 0] = bad
            with self.assertRaises(ValueError):
                verify(corrupted, buy, exact, y, far)
        far[1] = y[1]
        with self.assertRaisesRegex(ValueError, "combinations"):
            verify(p, buy, exact, y, far)
