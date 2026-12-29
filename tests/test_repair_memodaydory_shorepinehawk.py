import unittest

import numpy as np
import rtm_repair_memodaydory_shorepinehawk as e


class Learn(unittest.TestCase):
    def test_identify(self):
        x = np.tile([-0.7, 0.2, 0.8], 3)
        i = np.arange(9) // 3
        p = e.d.COEF
        fit, _ = e.estimate(i, x, p[0, i] + p[1, i] * x)
        np.testing.assert_allclose(fit, p, atol=1e-12)

    def test_quality(self):
        coef, _, (prior, fit, err) = e.train(168956001)
        self.assertLess(fit, prior)
        self.assertLess(err, 0.08)
        self.assertTrue(np.all(abs(coef).sum(0) <= 1 + 1e-12))

    def test_branches(self):
        coef, simple, _ = e.train(168956002)
        for k in range(8):
            e.trial(168956010 + k, k, coef, simple, 32)
