import unittest

import numpy as np
import rtm_carry_online_budget_repair_equal_mass as trial


class TestEqualMass(unittest.TestCase):
    def test_weighted_boundary(self):
        g = np.array([0.0, 1.0, 1.0, 2.0, 3.0])
        w = np.array([5.0, 2.0, 2.0, 1.0, 0.0])
        cut, p, r = trial.quantile(g, w, 0.2)
        np.testing.assert_allclose([cut, p, r], [1.0, 0.25, 0.2])
        np.testing.assert_allclose(trial.accept(g, cut, p), [0, 0.25, 0.25, 1, 1])

    def test_shortage(self):
        cut, p, r = trial.quantile(np.array([-1.0, 0.0, 2.0]), np.ones(3), 0.8)
        np.testing.assert_allclose([cut, p, r], [0.0, 0.0, 1 / 3])

    def test_loss(self):
        w = np.array([10.0, 6.0])
        inputs = np.array([[0.2, 0.6, 0.1], [0.1, 0.5, 0.5]])
        f, h, g = trial.score(w, inputs, 0.1)
        self.assertAlmostEqual(f, 2.6 / 16)
        self.assertAlmostEqual(h, 13 / 32)
        self.assertAlmostEqual(g, h * 0.1 - f * 0.9)
