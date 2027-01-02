import unittest

import numpy as np
import rtm_repair_gainpair_policy as p


class Scale(unittest.TestCase):
    def test_axes(self):
        x = np.ones((4, 128))
        grid = p.grid(np.full(128, -0.5), 0.25 * x, -0.25 * x)
        for j, (g, h) in enumerate(p.PAIRS):
            np.testing.assert_array_equal(grid[:, j], np.sign(g - h - 2))
        self.assertEqual(grid.shape, (4, 81, 128))
        with self.assertRaises(ValueError):
            p.grid(np.zeros(128), x, 0.01 * x)

    def test_neutral(self):
        rng = np.random.default_rng(7213)
        h = rng.normal(size=(128, 2, 5, 7))
        x = rng.normal(size=(128, 2, 2))
        y = np.tile([1, 1, -1, -1], (4, 16))
        variants = np.arange(64) % 2
        order = np.tile(np.arange(4), (128, 1))
        votes = p.observe(h, x, order, variants, y, np.zeros((4, 128)))
        for i in range(0, 81, 9):
            np.testing.assert_array_equal(votes[0, i], p.base.vote(p.base.margin(x)))
