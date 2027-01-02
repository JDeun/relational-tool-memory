import unittest

import numpy as np
import rtm_repair_memodaydory_oakbaypipit as d


class TestChannel(unittest.TestCase):
    def test_normalize(self):
        for k in d.a.CASES:
            mat = d.matrix(d.law(k), d.SIZE[k % 4])
            np.testing.assert_allclose(mat.sum((0, 2)), 1.0)

    def test_counterexample(self):
        for n in (6, 8, 12):
            mat = d.matrix(d.law(0), n)
            np.testing.assert_allclose(mat[2].sum(1) + mat[-2].sum(1), 0.10968)
            self.assertTrue((mat[2].argmax(1) == 1).all())

    def test_switch(self):
        m = d.matrix(d.law(5), 6)
        g = m[1, :, 0] - m[1, :, 1]
        self.assertAlmostEqual(-g[1] / (g[0] - g[1]), 0.38)

    def test_full(self):
        for k in d.a.CASES:
            self.assertLess(d.trial(160756200 + k, k, 128)["error"], 2e-12)
