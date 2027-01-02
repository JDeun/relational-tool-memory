import unittest

import numpy as np
import rtm_repair_memodaydory_birchmeadowgull as j


class TestShift(unittest.TestCase):
    def test_ignorance(self):
        p, w = j.adapt(0.75, np.ones(32))
        self.assertAlmostEqual(w, 0.5)
        self.assertAlmostEqual(p, 0.625)

    def test_opposition(self):
        p, w = j.adapt(1.0, np.zeros(32))
        self.assertEqual(w, 0.0)
        self.assertTrue(0 < p < 0.04)

    def test_direct(self):
        v = np.random.default_rng(163956001).uniform(0.05, 2.0, 32)
        u = np.r_[0.7, np.arange(33) / 32.0]
        w = np.prod(1 - u[:, None] + u[:, None] * v, 1)
        w[0] *= 33
        self.assertAlmostEqual(j.adapt(0.7, v)[0], w @ u / w.sum())
