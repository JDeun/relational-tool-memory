"""Check hindsight sensitivity against enumeration and known solutions."""

import unittest
from itertools import product

import numpy as np
import rtm_aligned_null as study


class NullTests(unittest.TestCase):
    def test_all_outcomes(self):
        x = np.array([[0.4, 0.1, 0.5, 0.8], [0.8, 0.7, 0.8, 1.0], [0.0, 0.1, 0.2, 0.4]])
        expected = 0.0
        for bits in product([0, 1], repeat=3):
            y = np.array(bits)
            observed, exact = study.null(x, y)
            probability = np.prod(np.where(y, x[:, 0], 1 - x[:, 0]))
            expected += probability * observed
        np.testing.assert_allclose(expected, exact, rtol=0, atol=1e-12)
        self.assertEqual(exact[-1], 0.0)

    def test_radius(self):
        prob = np.array([[0.5, 0.0, 1.0, 0.5]])
        _, bracket = study.threshold(prob, 0.0005)
        self.assertTrue(bracket[0] <= np.sqrt(0.0005) <= bracket[1])
        self.assertIsNone(study.threshold(np.ones_like(prob), 0.0005)[1])

    def test_brute_force(self):
        for p, lo, hi in (
            (0.1, 0.05, 0.15),
            (0.6, 0.4, 0.61),
            (0.99, 0.9, 0.995),
            (0.3, 0.3, 0.8),
        ):
            for e in (0.0, 0.04, 0.1, 0.7, 1.0):
                y = np.linspace(max(0, p - e), min(1, p + e), 101)[:, None]
                forecasts = np.unique(
                    np.r_[np.linspace(lo, hi, 101), p, y[(y >= lo) & (y <= hi)]]
                )
                best = np.max((p - y) ** 2 - (forecasts - y) ** 2)
                self.assertAlmostEqual(best, study.ceiling(p, lo, hi, e))
