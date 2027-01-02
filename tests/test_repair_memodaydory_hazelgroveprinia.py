import unittest

import numpy as np
import rtm_repair_memodaydory_hazelgroveprinia as d


class TestEstimate(unittest.TestCase):
    def test_joint(self):
        q = d.calibration(164756001, 3)
        for h in d.v.GRID:
            p = d.m.odds(q, g=0.3)
            left = right = 0.5
            for r in p:
                left, right = (
                    (1 - h) * left + h * r * right,
                    h * left + (1 - h) * r * right,
                )
            self.assertAlmostEqual(
                d.relative(q, h, 0.3), float(np.log(left + right).sum()), places=10
            )

    def test_half(self):
        for k in d.a.CASES:
            _, g, e = d.law(k)[1]
            self.assertAlmostEqual((1 - g) * (0.5 + 0.5 * e), 0.5)

    def test_all(self):
        model = d.b.fit(164756002)
        tab = d.t.tables(model, (8,))[8]
        for k in d.a.CASES:
            self.assertLess(d.trial(164756100 + k, k, model, tab, 64)["error"], 2e-12)
