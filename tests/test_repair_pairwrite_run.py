import unittest

import numpy as np
import rtm_repair_pairwrite_run as src


class TrainTest(unittest.TestCase):
    def setUp(self):
        self.g = np.random.default_rng(13).normal(size=(48, 2, 2, 2, 5))
        self.pairs = np.arange(48).reshape(24, 2)

    def test_swap_and_common_effect(self):
        b = src.fit(self.g, self.pairs)
        rev = src.fit(self.g, self.pairs[:, ::-1])
        np.testing.assert_allclose(b["coef"], -rev["coef"])
        self.assertAlmostEqual(b["offset"], -rev["offset"])
        g = self.g.copy()
        g[:, 0, 0] += 3
        adj = src.fit(g, self.pairs)
        np.testing.assert_allclose(b["coef"], adj["coef"])
        self.assertNotAlmostEqual(b["offset"], adj["offset"])

    def test_reject(self):
        with self.assertRaises(ValueError):
            src.fit(self.g * 0, self.pairs)
        with self.assertRaises(ValueError):
            src.fit(self.g, self.pairs % 24)
