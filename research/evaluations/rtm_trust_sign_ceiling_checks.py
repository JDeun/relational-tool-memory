"""Interior, edge, collapsed hull and causal prefix checks for R1656."""

import unittest

import numpy as np
import rtm_trust_sign_ceiling as ceiling


class CeilingChecks(unittest.TestCase):
    def test_triangle(self):
        p = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
        for y, expected in (([0.2, 0.3], 0.0), ([1.0, 1.0], 0.5), ([1.0, 0.0], 0.0)):
            v, g = ceiling.solve(p, np.array(y))
            self.assertAlmostEqual(v, expected)
            self.assertLess(g, 1e-12)
        self.assertEqual(ceiling.solve(p * 0.0, np.ones(2)), (2.0, 0.0))
        p[2] = p[1] / 2
        v, g = ceiling.solve(p, np.array([1.0, 0.25]))
        self.assertAlmostEqual(v, 1.0)
        self.assertLess(g, 1e-12)

    def test_later_sign_cannot_separate_earlier_predictions(self):
        p = np.zeros((3, 2, 64))
        p[1] = 0.5
        p[2] = 1.0
        y = np.zeros((2, 64))
        y[1] = 1.0
        s = np.array([[1, 1, 1], [1, -1, 1]])
        for k, want in (("current", 3 / 16), ("prefix", 2 / 16), ("free", 1 / 16)):
            self.assertAlmostEqual(ceiling.bound(p, y, s, k)["brier"], want)
