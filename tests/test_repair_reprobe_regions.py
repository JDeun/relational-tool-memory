import unittest
from fractions import Fraction as F

from rtm_repair_reprobe_policy import plan
from rtm_repair_reprobe_regions import regions, risk


class Thresholds(unittest.TestCase):
    def test_exact_repeat_interval(self):
        for policy, copy, limit in ((7, F(0), F(5, 8)), (8, F(1, 2), F(5, 12))):
            for first in (1, -1):
                cells = regions(first, copy)
                self.assertEqual(cells[0][0], 0)
                self.assertEqual(cells[-1][1], 1)
                for a, b, u, v, w in cells:
                    self.assertEqual(u + w, 2 * v)
                    for x, diff in ((a, u), ((a + b) / 2, v), (b, w)):
                        self.assertIsInstance(diff, F)
                        repeat = first < 0 and 0 < x < limit
                        self.assertEqual(diff < 0, repeat)
                        for variant in (0, 1):
                            self.assertEqual(
                                plan(float(x), variant, first)[policy] == 0, repeat
                            )
                if first < 0:
                    self.assertTrue(any(b == limit for a, b, *_ in cells))
                    self.assertEqual(
                        risk(limit, first, 0, copy), risk(limit, first, 1, F(0))
                    )
