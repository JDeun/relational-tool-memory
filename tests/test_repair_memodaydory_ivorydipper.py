import unittest

import numpy as np
import rtm_repair_memodaydory_ivorydipper as r


class Pairs(unittest.TestCase):
    def test_laws(self):
        self.assertEqual(r.DISTR.shape, (35, 16))
        self.assertEqual(len(np.unique(r.DISTR, axis=0)), 35)
        self.assertEqual(r.links(np.random.default_rng(106799001)).shape, (36, 32, 4))
        rho = 0.86
        coef = r.coefficients(rho)
        for n, (i, j, a, b) in enumerate(r.PAIRS, 23):
            self.assertAlmostEqual(coef[n, -1], a * b * rho**4)
            self.assertAlmostEqual(coef[n, i], a * rho**2)
            self.assertAlmostEqual(coef[n, j], b * rho**2)
        np.testing.assert_allclose(
            (1 + coef @ r.W) / 16, r.P @ r.f.kernel(rho)[15].T, atol=1e-13
        )

    def test_counts(self):
        self.assertEqual(len(r.trial(106799002)["counts"]), 4)
