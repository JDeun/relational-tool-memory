import unittest

import numpy as np
import rtm_repair_memodaydory_stonecreekauk as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(189756001)
        for k in range(8):
            m.trial(189756001 + 100 * k, k, trained, 32)

    def test_law(self):
        d = np.array([0.23, -0.4])
        x = np.array([1.0, -1.0])
        y = np.ones(2)
        z = np.zeros(2, dtype=int)
        c = np.array([[0.11], [0.60]])
        proxy = (0.45, 0.45)
        raw = sum(
            (1 + d * t) * (1 + x * (0.11 + 0.60 * t)) * (1 + y * (0.45 + 0.45 * t)) / 8
            for t in (-1, 1)
        )
        self.assertAlmostEqual(m.likelihood((d, z, x, y), c, proxy), np.log(raw).sum())
