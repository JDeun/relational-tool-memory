"""Verify the timing threshold sweep against direct enumeration."""

import unittest

import numpy as np
import rtm_carry_delivery_threshold as study


class ThresholdTests(unittest.TestCase):
    def test_enumerate(self):
        rng = np.random.default_rng(193601)
        for _ in range(10):
            a = rng.integers(0, 6, (3, 4, 12)) / 10
            g = rng.normal(size=(3, 5, 12))
            q = rng.dirichlet(np.ones(12), size=3)
            ts, rewards = study.curve(a, g, q)

            def brute(t, a=a, g=g, q=q):
                return sum(
                    q[i, b] * g[i, next((j for j in range(4) if a[i, j, b] >= t), 4), b]
                    for i in range(3)
                    for b in range(12)
                )

            np.testing.assert_allclose(
                rewards, [brute(t) for t in ts], atol=1e-12, rtol=0
            )
            best = study.optimal(a, g, q)
            self.assertAlmostEqual(
                best["totalGain"], max(brute(t) for t in np.r_[1.0, np.unique(a)])
            )

    def test_ties(self):
        a = np.zeros((1, 2, 2))
        g = np.ones((1, 3, 2))
        q = np.full((1, 2), 0.5)
        self.assertEqual(study.optimal(a, g, q)["threshold"], 1.0)
        g[:, 0] = 2
        self.assertEqual(study.optimal(a, g, q)["threshold"], 0.0)
        g[:, 1] = 3
        self.assertEqual(study.optimal(a, g, q)["totalGain"], 2.0)
