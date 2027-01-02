"""Verify the convex certificate on known optima and one-step iterates."""

import unittest

import numpy as np
from rtm_retention_hull import bound


class HullTests(unittest.TestCase):
    def test_interior(self):
        res = bound([[0.0, 0.0], [1.0, 1.0]], [0, 1])
        self.assertAlmostEqual(res["bestSingle"], 0.0)
        self.assertAlmostEqual(res["attained"], 0.25)
        self.assertAlmostEqual(res["upper"], 0.25)

    def test_identical(self):
        res = bound(np.ones((13, 16)), np.zeros(16))
        self.assertTrue(res["belowMargin"])
        self.assertAlmostEqual(res["attained"], 0.0)

    def test_random_mixtures(self):
        rng = np.random.default_rng(97601)
        x = rng.random((13, 64))
        y = rng.integers(2, size=64)
        weights = rng.dirichlet(np.ones(13), size=4096)
        realized = ((x[0] - y) ** 2 - (weights @ x - y) ** 2).mean(1)
        for steps in (1, 64):
            result = bound(x, y, steps)
            self.assertLessEqual(realized.max(), result["upper"])
