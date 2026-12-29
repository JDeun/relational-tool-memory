import unittest

import numpy as np
import rtm_repair_memodaydory_sandhillthrush as a


class TestPrior(unittest.TestCase):
    def test_law(self):
        for n in a.d.SIZE:
            D = a.laws(a.truth(), n)
            np.testing.assert_allclose(D.sum(0), 1.0)
            self.assertAlmostEqual(D[0, 0], 0.6028)
            self.assertAlmostEqual(D[1, 0] + D[-1, 0], 0.30096)
            self.assertAlmostEqual(
                D[D[:, 0] == 0, 1].sum(), 0.3972 * max(n - 5, 0) / (n - 1)
            )

    def test_short(self):
        x = a.laws(a.truth(), 4)
        self.assertAlmostEqual(x[2, 0], 0.09624)
        self.assertAlmostEqual(x[2, 1], 0.1324)

    def test_inverse(self):
        for n in a.d.SIZE:
            D = a.laws(a.truth(), n)
            self.assertLess(a.proof(D, np.array([[0.41, 0.06], [0.29, 0.24]])), 2e-12)
            np.testing.assert_allclose(D.T @ a.score(D), [0.0, 1.0], atol=2e-12)

    def test_estimates(self):
        for k in a.a.CASES:
            t = a.trial(162156100 + k, k, 64)
            for v in t["params"].values():
                self.assertAlmostEqual(sum(v), 1.0)
