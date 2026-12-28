import unittest

import numpy as np
import rtm_repair_memodaydory_hawthornjay as t


class Opt(unittest.TestCase):
    def test_disjoint(self):
        x = np.zeros((9, 4), int)
        x[0, 1] = 1
        x[1:, 2] = 1
        self.assertEqual(t.minimum(t.allowed(x)), 8)
        x[0] = 0
        self.assertEqual(t.minimum(t.allowed(x)), 0)

    def test_ties(self):
        x = np.ones((9, 4), int)
        self.assertTrue(t.allowed(x).all())

    def test_mix(self):
        rng = np.random.default_rng(86113)
        for n in range(5, 9):
            fields, _ = t.f.packet(rng, (n, 0.5, 0.6))
            z = t.mass(fields).astype(float)
            v = t.f.infer(fields)[0].mean(0)
            np.testing.assert_allclose(z / z.sum(), v / v.sum())
