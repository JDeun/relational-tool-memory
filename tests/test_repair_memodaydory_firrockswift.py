import unittest

import numpy as np
import rtm_repair_memodaydory_firrockswift as r


class Compressed(unittest.TestCase):
    def test_lost_correlation(self):
        a = r.m.initial()
        b = a.copy()
        a[..., 0] *= 2
        a[..., 1] = 0
        b[..., 1] *= 2
        b[..., 0] = 0
        x = r.diagnose(*r.project([a, b], np.array([0.5, 0.5])))
        self.assertAlmostEqual(x[2], 0.5)
        self.assertAlmostEqual(x[3], 0.0)

    def test_full(self):
        seed = 292566001
        coef = r.m.fit(seed + 50000, 1)[1]
        z = r.run(seed, 5, "return", True, coef, True)
        self.assertEqual(z["scores"]["direct"], z["scores"]["memory"])
        self.assertEqual(z["scores"]["common"], z["scores"]["memory"])
        self.assertEqual(len(z["projection"]), 21)
