import unittest

import numpy as np
import rtm_repair_memodaydory_mapleskyauk as v


class TestRouting(unittest.TestCase):
    def test_identical(self):
        same = np.arange(2) == 1
        for size in (6, 8):
            a, b = [v.weights(size, same, 0.5, p) for p in v.m.MODELS]
            np.testing.assert_allclose(a, b, atol=1.0e-14)

    def test_mass(self):
        for size in (6, 8):
            for law in v.m.MODELS:
                for rho in (0.1, 0.5, 0.9):
                    weights = v.weights(size, np.arange(size - 1) == 0, rho, law)
                    self.assertAlmostEqual(weights.sum(), 1.0)

    def test_compare(self):
        model = v.b.fit(164356001)
        tabs = v.tables(model)
        for k in v.a.CASES:
            self.assertLess(
                v.trial(164356100 + k, k, model, tabs, 64)["error"], 2.0e-12
            )
