"""Check subsets and exact allocation of interactions between decisions."""

import unittest

import numpy as np
import rtm_trust_cause_factors_score as study


class FactorTests(unittest.TestCase):
    def test_interaction(self):
        losses = np.array(
            [1.0 - 0.1 * (i & 1) - 0.6 * ((i & 6) == 6) for i in range(8)]
        )[:, None]
        np.testing.assert_allclose(study.attribution(losses).ravel(), [0.1, 0.3, 0.3])

    def test_switches(self):
        z = study.trial
        baseline = np.array([[0.4, 0.1, 0.1, 0.4], [1.0, 0.0, 0.0, 0.0]])
        update = np.array([[0.3, 0.4, 0.1, 0.2], [1.0, 0.0, 0.0, 0.0]])
        q = np.array([0.8, 0.3, 0.7, 0.4])

        def joint(m):
            return np.stack((m * (1 - q), m * q), -1)

        v = z.variants(joint(baseline), joint(update))
        np.testing.assert_allclose(v[:, 1], 0.8)
        self.assertAlmostEqual(v[2, 0], np.array([0.4, 0.16, 0.04, 0.4]) @ q)
        self.assertAlmostEqual(v[7, 0], update[0] @ q)
        with self.assertRaises(AssertionError):
            z.variants(joint(baseline), joint(update[::-1]))
