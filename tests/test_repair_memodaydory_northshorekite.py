import unittest

import numpy as np
import rtm_repair_memodaydory_northshorekite as g


class TestTransfer(unittest.TestCase):
    def test_null(self):
        base = np.ones(32)
        slope = np.zeros(32)
        self.assertEqual(g.mle(base, slope), 0.0)
        np.testing.assert_allclose(g.posterior(base, slope), np.full(3, 1 / 3))

    def test_shift(self):
        p = np.array([0.0, 0.4, 0.75, 1.0])
        for z in g.GRID:
            self.assertTrue(((g.link(p, z) > 0) & (g.link(p, z) < 1)).all())
        np.testing.assert_allclose(g.link(p, -1.0), g.link(1 - p, 1.0))

    def test_all(self):
        model = g.b.fit(165356001)
        for k in g.a.CASES:
            seed = 165356100 + k
            row = g.trial(seed, k, model, 128)
            self.assertLess(row["error"], 2.0e-12)
            np.testing.assert_allclose(g.learn(seed, k, model), row["params"][:3])
