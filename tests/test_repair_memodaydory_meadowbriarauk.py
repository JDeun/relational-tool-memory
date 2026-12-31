import unittest

import numpy as np
import rtm_repair_memodaydory_meadowbriarauk as v


class Gates(unittest.TestCase):
    def test_prob(self):
        rng = np.random.default_rng(266166001)
        for _ in range(25):
            p = rng.random()
            x, y = rng.uniform(0.01, 0.99, size=2)
            self.assertAlmostEqual(v.update(p, x / y), p * x / (p * x + (1 - p) * y))

    def test_time(self):
        for k in range(8):
            lo, hi = v.window(266166001, 4, k)
            self.assertTrue(5 <= lo < 10 and 15 <= hi < 20)
        self.assertTrue(callable(v.g.r.a.summary))
