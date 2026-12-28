import unittest
from math import comb

import numpy as np
import rtm_repair_memodaydory_smallmartin as r


class Calibration(unittest.TestCase):
    def test_tail(self):
        for n in range(40):
            for k in range(n + 1):
                self.assertEqual(
                    r.reject(n, k),
                    sum(comb(n, j) for j in range(k, n + 1)) * 100 < 2**n,
                )

    def test_polarity(self):
        a, b = [
            r.draw(np.random.default_rng(991388), kind, 512)
            for kind in ("forward", "negative")
        ]
        self.assertEqual(a[0], a[1] + b[1])
        self.assertEqual(a[2], b[2])
