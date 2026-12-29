import unittest

import numpy as np
import rtm_repair_memodaydory_firhavenrail as e


class TestRecover(unittest.TestCase):
    def test_orient(self):
        for g in (0, 1):
            m, stats = e.sample(160956001, g)
            self.assertLess(stats[5], 0.06)
            self.assertAlmostEqual(m.kernel.sum(), 1.0)

    def test_full(self):
        for g in (0, 1):
            m, _ = e.sample(160956002, g)
            for k in range(g * 4, g * 4 + 4):
                e.trial(160956200 + k, k, m, 128)

    def test_truth(self):
        for k in e.a.CASES:
            ch = e.d.law(k)
            table = (1 - ch.copy) * np.outer(ch.src, ch.dst) + ch.copy * np.diag(ch.src)
            hi = ch.noise + (1 - 2 * ch.noise) * ch.copy / np.trace(table)
            m = e.Fit(ch.noise, hi, table)
            n = e.d.SIZE[k % 4]
            np.testing.assert_allclose(e.kernel(m, n), e.d.matrix(ch, n))

    def test_weights(self):
        lo, hi, g = 0.1, 0.54, 0.68
        for side in (0, 1):
            z = sum(
                (1 - 2 * j) * ((hi if side == j else lo) - (hi + lo) / 2) / 2
                for j in (0, 1)
            )
            self.assertAlmostEqual(8 * 0.5 * g * z / (2 * g * (hi - lo)), 1 - 2 * side)
