import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_adjusted as t


class AdjustedTest(unittest.TestCase):
    def test_each_comparator(self):
        v = np.full((3, 3, 4, 4, 64, 8, 3), 0.25)
        prior = np.full(v.shape[:-2] + (3,), 0.25)
        orig = v[..., :7, :].copy()
        v[..., 0, :2] = 0.24
        v[2, 1, 1, 0, :4, 0, 0] = 0.252
        v[2, 1, :, :, 4, 5, 1] = 0.24
        d, _ = t.compare(v, prior, orig)
        self.assertTrue(d["transfer"])
        self.assertFalse(d["unique"])
        self.assertEqual(d["counts"][2][1], [64, 64, 60, 60, 59])
        v[2, 1, 0, 0, 8, 0, 1] = 0.252
        self.assertFalse(t.compare(v, prior, orig)[0]["transfer"])

    def test_reweight_before_mixing(self):
        recent = np.array([0.5, 0.25])
        p = np.array([[0.8, 0.8], [0.5, 0.2], [0.9, 0.1]])
        params = np.array([[0.2, 0.1, 0.3], [0.8, 0.1, 0.3]])
        idx = np.array([[0, 16, 8], [16, 8, 0]])
        result = t.forecasts(recent, p, params, idx)
        np.testing.assert_allclose(result[:, -1, 0], [0.2, 0.8])
        self.assertAlmostEqual(result[0, 2, 0], (0.2 + 0.18 / (0.18 + 0.08)) / 2)
        np.testing.assert_array_equal(result[1, 2], result[1, -1])
        np.testing.assert_array_equal(result[0, 0], result[0, -1])
