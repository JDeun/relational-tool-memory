import unittest
from math import erf, sqrt, tanh

import rtm_repair_memodaydory_butterflyray as b


class MathChecks(unittest.TestCase):
    def test_cdf(self):
        self.assertEqual(b.cdf(0.0, 1), 0.0)
        self.assertEqual(b.cdf(1.0, 1), 1.0)
        self.assertAlmostEqual(b.cdf(tanh(1.0), 1), erf(sqrt(2)) / 2)

    def test_exchangeability(self):
        low, high = b.weaker(1, 1, 1, 31)
        self.assertLess(low, 0.5)
        self.assertGreater(high, 0.5)

    def test_nested(self):
        for fn in (b.weaker, b.maximum):
            outer = fn(1, 1, 0.25, 21)
            inner = fn(1, 1, 0.25, 42)
            self.assertLessEqual(outer.low, inner.low)
            self.assertGreaterEqual(outer.high, inner.high)

    def test_guards(self):
        for fn in (b.weaker, b.maximum):
            with self.assertRaises(ValueError):
                fn(1, 0.25, 1, 4)
