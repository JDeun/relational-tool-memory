"""R1629. Counterexamples and support conventions for report-conditioned odds."""

import unittest

import numpy as np
import rtm_carry_identify as test


class ConditionChecks(unittest.TestCase):
    def test_shared_likelihood(self):
        rng = np.random.default_rng(162901)
        before = rng.dirichlet([1.0, 1.0, 1.0], size=100)
        s = rng.choice([0.01, 0.99], 100)
        ell = rng.uniform(0.01, 0.99, 100)
        after = before * np.stack([s, s, ell], -1)
        after /= after.sum(-1, keepdims=True)
        np.testing.assert_allclose(
            test.shift(before, after, False), 0, atol=1e-12, rtol=0
        )
        f = before[:, 2] / (before[:, 0] + before[:, 2])
        np.testing.assert_allclose(
            test.shift(before, after, True),
            -np.log1p(f * (ell / s - 1)),
            atol=1e-12,
            rtol=0,
        )

    def test_separating_intervention(self):
        before = np.array([0.4, 0.4, 0.2])
        after = before * np.array([0.01, 0.99, 0.5])
        self.assertAlmostEqual(test.shift(before, after, False), np.log(99))
        self.assertEqual(test.shift(before, np.array([0.6, 0.0, 0.4]), True), 0.0)
        self.assertEqual(test.shift(np.array([0.0, 0.5, 0.5]), after, False), 0.0)

    def test_noncheck_mask(self):
        a = np.tile([0.4, 0.4, 0.2], (3, 1))
        c = np.tile([0.3, 0.5, 0.2], (3, 1))
        directions = test.directions(a, c, np.array([1.0, 0.99, 0.01]))
        np.testing.assert_array_equal(directions[:4, 0], np.zeros(4))
        np.testing.assert_array_equal(directions[2], [0.0, 1.0, -1.0])
        self.assertGreater(directions[-1, 0], 0.0)
