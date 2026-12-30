import unittest

import numpy as np
import rtm_repair_memodaydory_amberfieldtern as a


class Check(unittest.TestCase):
    def test_prior(self):
        x = np.zeros((0, 6), bool)
        v = np.zeros((3, 6), bool)
        p, w = a.predict(x, np.zeros(0, bool), v)
        np.testing.assert_allclose(p[:3], 0.25)
        self.assertAlmostEqual(w.sum(), 0.5)

    def test_symmetry(self):
        x = np.array([[(i >> j) & 1 for j in range(6)] for i in range(64)], bool)
        y = x[:, 1] ^ x[:, 2]
        v, w = a.predict(x, y, x)
        self.assertEqual(int(w.argmax()), 1 + 6 + 5)
        np.testing.assert_allclose(a.predict(~x, y, ~x)[0], v)
        self.assertLess(np.max(abs(v[0] - y)), 0.04)

    def test_device(self):
        for i in range(4):
            row = a.device(222956001 + 100 * i, i, i)
            self.assertAlmostEqual(sum(row[-1]), 1.0)
