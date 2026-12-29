import unittest

import numpy as np
import rtm_repair_memodaydory_greyridgewagtail as f


class TestSigns(unittest.TestCase):
    def test_analytic(self):
        self.assertAlmostEqual(
            (0.78 - 0.42) / (1 - 0.78 * 0.42 - 0.22 * 0.58 / 3), f.EXACT
        )

    def test_symbols(self):
        h = np.arange(32)
        x = f.q.Target(h // 16, (h // 4) % 4, h % 4, False)
        for rate in (-1.0, -0.5, 0.0, 0.5, 1.0):
            for prob in (0.0, 0.1, 0.5, 0.7, 1.0):
                r = np.full(32, rate)
                u = np.full(32, prob)
                p = f.layer(x, r, u, f.EXACT)
                self.assertTrue(np.array_equal(p.argmax(1), f.direct(x, r, u, f.EXACT)))
                a = f.c.tool(x, r)
                b = f.s.O[np.where(x.mode, x.right, x.left)]
                v = a * prob + (1 - prob) * b
                np.testing.assert_allclose(
                    v[h, p.argmax(1)], v.max(1), rtol=0, atol=2e-12
                )

    def test_fit(self):
        model = f.d.fit(159456001, n=1024)
        gain = f.fit_gain(model[0], 159456001)
        self.assertTrue(0 < gain < 1.0)
        for k in f.c.CASES:
            f.trial(159456200 + k, k, model, gain, 64)
