"""R1457–59. Marginalization, averaging and direction sensitivity."""

import unittest

import numpy as np
import rtm_trust_symmetry as symmetry
import rtm_trust_symmetry_score as score


class SymmetricReadTest(unittest.TestCase):
    def test_order(self):
        rng = np.random.default_rng(145701)
        for _ in range(30):
            a, c, p = rng.dirichlet(np.ones(7), size=3)
            target = symmetry.four(a, c, p)
            for u, v in ((a, c), (c, a)):
                both = u * v / p
                factor = symmetry.panel.compat.factor(u, v, p)
                on = (u + both) / (1 + both.sum())
                off = (p + v) / 2
                np.testing.assert_allclose(
                    (factor * on + off) / (1 + factor), target, rtol=0, atol=1e-14
                )

    def test_half_prior_is_not_symmetric(self):
        p = np.array([0.5, 0.5])
        a = np.array([1.0, 0.0])
        c = 1 - a
        np.testing.assert_array_equal(symmetry.four(a, c, p), p)
        self.assertGreater(
            abs((a + (p + c) / 2) / 2 - (c + (p + a) / 2) / 2).max(), 0.2
        )

    def test_gains_independent_of_response(self):
        a = np.array([0.2, 0.1, 0.9])
        c = np.array([0.3, 0.4, 0.8])
        y = np.array([0, 1, 1])
        self.assertEqual(score.average_gain(a, c, y), score.average_gain(a, c, 1 - y))
        self.assertAlmostEqual(score.average_gain(a, c, y)["gain"], 0.11 / 12)
        self.assertEqual(score.average_gain(c, c, y)["gain"], 0)
