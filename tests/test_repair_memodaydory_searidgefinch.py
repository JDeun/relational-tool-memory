import unittest

import numpy as np
import rtm_repair_memodaydory_searidgefinch as q


class Cut(unittest.TestCase):
    def test_tied(self):
        h = q.cutoff(np.array([0.3, 0.2, 0.2, 0.1]), np.ones(4), 2.0)
        self.assertTrue(0.2 < h < 0.3)

    def test_fraction(self):
        v = np.array([[0.4, 0.6], [0.6, 0.4]])
        u = np.array([0.8, 0.8])
        g = np.array([0, 0])
        np.testing.assert_allclose(q.cross(v, u, g), [1, -1])

    def test_compare(self):
        trained = q.c.fit(172156001)
        par = q.tune(q.sample(172156001, trained, 64), True)
        self.assertLessEqual(max(par[2::2]), par[0] + 1e-8)
        for k in range(8):
            q.trial(172156101 + k, k, trained, par, 64)
