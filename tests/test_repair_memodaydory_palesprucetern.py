import unittest

import numpy as np
import rtm_repair_memodaydory_palesprucetern as a


class Fusion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = 207756001
        cls.coeff = a.gate.a.c.fit(cls.base + 50)
        cls.rate = a.sensor.learn(cls.base)

    def test_projections(self):
        z = np.array([[[0.5, 0.1], [0.1, 0.2]], [[0.3, 0.1], [0.2, 0.5]]])
        S = np.arange(16.0).reshape(2, 2, 4)
        q = (z @ S).sum(0)
        pub = np.array([1, 3])
        p, d, i, gap = a.project(z, S, pub)
        np.testing.assert_allclose(p, q[np.arange(2), pub])
        np.testing.assert_array_equal(i, [3, 2])
        np.testing.assert_allclose(d, q[np.arange(2), i] - p)
        np.testing.assert_allclose(gap, 1.0)

    def test_edges(self):
        for k in (0, 2, 5, 7):
            r = a.trial(self.base + 100 * k, k, self.coeff, self.rate, 51, 14)
            info = r["info"]
            self.assertEqual(info["fusion"][1], info["fees"][2])

    def test_fallback(self):
        r = a.trial(self.base + 1, 0, self.coeff, self.rate, 48, 32, 2.0)
        v = r["info"]["fusion"]
        self.assertEqual(v[1], v[3])
