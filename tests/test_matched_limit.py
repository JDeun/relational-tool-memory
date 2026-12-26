import unittest
from fractions import Fraction as Q

import numpy as np
import rtm_carry_online_budget_matched_limit as study


class MatchedTest(unittest.TestCase):
    def test_convex(self):
        system = {"a": [Q(-1, 2), Q(-1), Q(2)]}
        with self.assertRaises(ValueError):
            study.limit.exact_bounds(system, [0.5], {"a": 1})
        lo, hi, _ = study.limit.exact_bounds(system, [0.5], {"a": 1}, contrasts=True)
        self.assertEqual(lo, Q(-1, 2))
        self.assertEqual(hi, Q(1, 2))
        self.assertEqual(
            study.limit.decide(system, contrasts=True)["decision"], "possible"
        )

    def test_shared_table(self):
        rng = np.random.default_rng(7)
        k = rng.integers(0, 288, 23)
        y = rng.integers(0, 2, 23)
        p = rng.random(23)
        z = rng.random((3, 7, 23))
        w = rng.random((3, 23))
        t = rng.random(288)
        data = study.stats(k, y, p, z, w)
        pred = p + (z - p) * t[k]
        gain = (w[:, None] * ((p - y) ** 2 - (pred - y) ** 2)).sum((0, 2))
        gain[5] = gain[5:].mean()
        a, b = data.transpose(1, 0, 2)
        np.testing.assert_allclose((2 * b - a * t) @ t, gain[:6], rtol=0, atol=1e-13)
        diff = np.array(study.comparison(data[0]), float) - np.array(
            study.comparison(data[5]), float
        )
        self.assertAlmostEqual(diff @ np.r_[1, t, t * t], gain[0] - gain[5])
