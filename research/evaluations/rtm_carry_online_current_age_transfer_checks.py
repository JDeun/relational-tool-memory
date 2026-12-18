"""Weighted direction agreement and exact expansion of duplicate rows."""

import unittest

import numpy as np
import rtm_carry_online_current_age_transfer_score as score


class Transfer(unittest.TestCase):
    def test_nonzero_intersection(self):
        a = np.zeros((1, 9, 1))
        a[0, :3, 0] = [0.3, 0.4, 0.001]
        b = a.copy()
        b[0, 1, 0] = -0.8
        b[0, 2, 0] = 0.0
        mask = np.ones_like(a, bool)
        w = score.review.select.WEIGHT
        result = score.agreement(a, b, mask, 0.01)
        self.assertAlmostEqual(result["coverage"], w[:2].sum())
        self.assertAlmostEqual(result["agreement"], w[0] / w[:2].sum())
        self.assertIsNone(score.agreement(a, b, mask, 0.5)["agreement"])
        mask[0, 1, 0] = False
        self.assertEqual(score.agreement(a, b, mask, 0.01)["agreement"], 1.0)

    def test_restore(self):
        x = np.zeros((1, 2, 4, 2, 8))
        use = np.array([[[0, 1, 1, 1], [0, 1, 1, 1]]], bool)
        x[0, :, 1:, 1, 6] = np.arange(3) / 63
        x[0, :, 1:, 1, 2] = [0.5, 0.7, 0.1]
        rows, u, idx = score.trial.inputs(x, use)
        ref = score.previous.trial.pairs(x, use).numpy().reshape(-1, 2, 8)
        self.assertLess(len(u), len(rows))
        np.testing.assert_array_equal(u[idx], ref)
        np.testing.assert_array_equal(rows, ref)

    def test_coverage_is_not_agreement(self):
        a = np.ones((1, 9, 3))
        b = -a
        result = score.agreement(a, b, a > 0, 0.01)
        self.assertEqual(result, {"coverage": 1.0, "agreement": 0.0})
