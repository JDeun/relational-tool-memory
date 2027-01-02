"""Exercise impact ranking, range endpoints, and continuous decision bounds."""

import unittest

import numpy as np
import rtm_carry_delivery_conditioning_score as hard
import rtm_carry_delivery_reliability_bound as trial


class ReliabilityTests(unittest.TestCase):
    def test_range(self):
        state = np.array([[[[0.8, 0.0, 1.0], [0.2, 0.0, 1.0], [0.5, 0.5, 0.5]]]])
        loc = np.array([[[1, 2, 0]]])
        paths = np.array([[1]])
        p = np.array([[[0.8, 0.2, 0.5]]])
        y = np.array([[[0, 1, 1]]])
        g = trial.alternatives(state, loc, paths, y, p)
        np.testing.assert_allclose(g["free"], [[[0.64, 0.64, 0.0]]])
        np.testing.assert_array_equal(g["sharpen"], 0.0)
        np.testing.assert_allclose(g["trueStatus"], [[[-0.36, -0.36, 0.0]]])
        for k in ("1", "2", "4"):
            target = 1 / (1 + np.exp(np.log(0.8 / 0.2) - float(k)))
            self.assertAlmostEqual(g[k][0, 0, 1], 0.64 - (1 - target) ** 2)
        self.assertEqual(hard.optimize(-0.1, 0.2)["alpha"], 0.0)
        self.assertEqual(hard.optimize(0.1, 0.2)["alpha"], 0.25)
        self.assertEqual(hard.optimize(0.8, 0.2)["alpha"], 1.0)

    def test_tie_and_empty(self):
        x = np.zeros((1, 1, 3, 2, 2, 8))
        slot = np.array([[[[3, 2], [1, 4], [0, 0]]]])
        cond = np.array(
            [[0.5, 0.3, 0.7], [0.5, 0.3, 0.7], [0.5, 0.3, 0.7], [0.5, 0.1, 0.9]]
        )
        p = np.full((1, 1, 3, 3), 0.5)
        a = trial.model.select(x, p, slot, cond)
        np.testing.assert_array_equal(a["slot"], [[[3, 4, 0]]])
        np.testing.assert_array_equal(a["state"][0, 0, -1], [0.5, 0.5, 0.5])
        np.testing.assert_array_equal(a["x"][0, 0, -1], 0)
