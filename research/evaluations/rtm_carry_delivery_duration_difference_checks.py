"""Sanity tests for exposure, contribution signs and within-history contrasts."""

import unittest

import numpy as np
import rtm_carry_delivery_duration_difference as study


class DifferenceTests(unittest.TestCase):
    def test_timing(self):
        # Earlier leads to a correct answer, later to a wrong one.
        dates = np.array([[1, 4, 3], [3, 1, 3]], np.uint8)
        pred = np.array([[[1.0], [0.0], [0.3]], [[0.0], [1.0], [0.3]]])
        p = np.array([0.25, 0.5, 0.25])
        a = study.contributions(pred, dates, np.ones(1), p)
        np.testing.assert_array_equal(a, [[0.25, 0.5, 0.25, -0.5]])
        pred[0, 2] = 0.7
        with self.assertRaises(AssertionError):
            study.contributions(pred, dates, np.ones(1), p)

    def test_common_history(self):
        common = np.arange(128)[:, None] * np.ones((128, 64)) / 128
        d = np.stack([common, common - 0.25, common + 0.125])
        result = study.paired(d, np.ones((5, 128)))
        self.assertEqual(result["direct"]["bounds"], [0.25, 0.25])
        self.assertEqual(result["mlp"]["bounds"], [-0.125, -0.125])
