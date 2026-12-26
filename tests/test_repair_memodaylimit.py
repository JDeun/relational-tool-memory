"""Independent fixed-queue oracle tests."""

import unittest

import numpy as np
from rtm_repair_memodaylimit_score import frontier
from rtm_repair_memodaylimit_verify import bounds


class Limit(unittest.TestCase):
    def test_extrema_and_uniform(self):
        rng = np.random.default_rng(215)
        a, b = rng.integers(0, 33, (2, 2, 3, 32, 8))
        ordered = rng.normal(size=a.shape)
        panel = frontier(a, b, ordered)
        np.testing.assert_array_equal(panel, bounds(a, b, ordered))
        np.testing.assert_array_equal(panel[..., 0, 2], a.sum(-1))
        np.testing.assert_array_equal(panel[..., 8, 2], b.sum(-1))
        self.assertTrue((panel[..., :3] >= panel[..., :1]).all())
        self.assertTrue((panel[..., :3] <= panel[..., 3:]).all())

    def test_arrival_ties_and_oracle_can_fall(self):
        a = np.zeros((32, 8), dtype=int)
        a[:, 0] = 32
        b = np.zeros_like(a)
        b[:, 2] = 32
        panel = frontier(a, b, np.ones_like(a))
        np.testing.assert_array_equal(panel[0, 2], [0, 32, 0, 64])
        self.assertEqual(panel[0, 8, -1], 32)
        with self.assertRaises(ValueError):
            frontier(a + 1, b, b)
