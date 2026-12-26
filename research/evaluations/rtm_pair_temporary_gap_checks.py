"""R899–901. Small policy and oracle controls."""

import unittest

import numpy as np
import rtm_pair_horizon_conflict as conflict
import rtm_pair_horizon_oracle as oracle
import rtm_pair_temporary_gap as gap


class Bounds(unittest.TestCase):
    def test_first_two_in_each_block_win_tie(self):
        w = oracle.best(np.ones(128)).reshape(16, 8)
        self.assertTrue((w[:, :2] == 1).all())
        self.assertTrue((w[:, 2:] == 0).all())

    def test_conflict_stops_once(self):
        r = np.array([[0.1, 0.19, 0.2, 0.0], [1, 0.8, 0.85, 1]])
        mask = conflict.defer(r, np.array([True, False]))
        np.testing.assert_array_equal(mask, [[True, True, False, False], [True, False, False, False]])

    def test_scoped_withdrawal_and_restoration(self):
        y = np.ones((128, 8))
        y[:, 1:4] = 0
        truth = np.arange(128) % 2 == 0
        result = gap.bound(np.zeros_like(y), np.ones_like(y), truth, y)
        self.assertEqual(len(gap.INTERVALS), 37)
        self.assertEqual(result["sharedInterval"], [1, 4])
        self.assertEqual(result["resumed"], 64)
        self.assertEqual(result["gainOneGap"], 3 / 16)
        self.assertEqual(result["gainRestoring"], 4 / 16)

    def test_no_dependence_on_rejected_records(self):
        x = np.zeros((128, 8))
        truth = np.arange(128) % 2 == 0
        y = np.ones_like(x)
        on = x.copy()
        on[~truth] = 1
        self.assertEqual(gap.bound(x, on, truth, y), gap.bound(x, x, truth, y))
