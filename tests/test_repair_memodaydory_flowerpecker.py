"""Small threshold witnesses, without any experimental conditions."""

import unittest
from fractions import Fraction

import rtm_repair_memodaydory_flowerpecker as f


class FlowerpeckerTests(unittest.TestCase):
    def test_means(self):
        self.assertEqual(f.mean(1), Fraction(-9, 16))
        self.assertEqual(f.mean(2), Fraction(9, 16))
        self.assertEqual(f.mean(3), -f.mean(0))
        self.assertEqual(f.THRESHOLDS[2], 0)

    def check_witness(self, rows, sign):
        cuts = (f.THRESHOLDS[0], 0, f.THRESHOLDS[-1])
        u, v = f.witness(rows, cuts, sign)
        self.assertTrue(all(x * sign > 0 for x in v))
        observed = []
        for row in rows:
            scores = [
                sum(
                    a * (b * f.SCALE + c * r) for a, b, c in zip(row, u, v, strict=True)
                )
                for r in f.R
            ]
            observed.append(sum(x > 0 for x in scores))
        self.assertEqual(observed, [4, 2, 0] if sign == 1 else [0, 2, 4])

    def test_increasing(self):
        self.check_witness(((2, 1, 1), (1, 2, 1), (1, 1, 2)), 1)

    def test_decreasing_negative_determinant(self):
        self.check_witness(((1, 2, 1), (2, 1, 1), (1, 1, 2)), -1)
