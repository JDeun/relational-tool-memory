import unittest

import numpy as np
from rtm_repair_memodaydory_radius import limits, score


class TestRadius(unittest.TestCase):
    def test_rank(self):
        g = np.random.default_rng(341).normal(size=(64, 12))
        group = np.arange(64) // 8
        length = np.arange(1.0, 65.0)
        r = limits(g, length, group)
        np.testing.assert_allclose(r, limits(g, length, group, True))
        np.testing.assert_allclose(r[1], length * 0.05 * np.linalg.norm(g, axis=1))
        self.assertTrue((r[0] < r[1]).all())
        with self.assertRaises(ValueError):
            limits(0 * g, length, group)

    def test_equality_and_zero(self):
        b = np.array([-1.0, 1.0, 0.0, 0.0])
        y = np.array([True, False, True, False])
        r = np.array([[1.0, 1.0, 0.0, 0.0], [2.0, 2.0, 2.0, 2.0]])
        d = score(b, y, r)
        self.assertEqual(d["base"], 1)
        self.assertEqual(d["maxHits"], [2, 4])
        self.assertEqual(d["adequate"], [0, 2])
