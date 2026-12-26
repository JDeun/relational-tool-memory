"""Verify directed rounding, threshold comparisons and joint worst-case choice."""

import unittest
from fractions import Fraction

import numpy as np
import rtm_age_audit_channel_ceiling as c


class OddsBounds(unittest.TestCase):
    def test_grid(self):
        for k in c.LIMITS:
            upper, lower = k
            for y in (0, 1):
                for a in ((0.5, 0.5), (0.2, 0.9), (0.9, 0.2), (0.0, 1.0)):
                    for q in (0.001, 0.125, 0.8):
                        w = Fraction(q)
                        endpoints = [
                            w * u / (w * u + (1 - w) * v) for u, v in (k, k[::-1])
                        ]
                        grid = [
                            (endpoints[0] * i + endpoints[1] * (8 - i)) / 8
                            for i in range(9)
                        ]
                        low = min(
                            (x * Fraction(a[0]) + (1 - x) * Fraction(a[1]) - y) ** 2
                            for x in grid
                        )
                        b = c.oracle(y, a, q, (upper, lower))
                        self.assertLessEqual(Fraction(b, c.UNIT), low)
                        self.assertLess(low, Fraction(b + 1, c.UNIT))

    def test_uniform_no_overflow(self):
        r = c.report(np.full((64, 64, 2), c.UNIT, dtype=np.int64))
        self.assertEqual(r["uniform"], 1)
        self.assertEqual(r["worst"], 1)
        self.assertFalse(r["excluded"])
        d = np.zeros((64, 64, 2), dtype=np.int64)
        d[::16, :, 1] = -c.UNIT
        r = c.report(d)
        self.assertEqual(r["uniform"], -1 / 256)
        self.assertEqual(r["worst"], -1 / 16)
        self.assertTrue(r["excluded"])
