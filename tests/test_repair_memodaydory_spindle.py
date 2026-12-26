import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_spindle as s


class SpindleTest(unittest.TestCase):
    def test_same_summary(self):
        key = (4, 0, 0, 0, 0)
        self.assertEqual(s.recover(key, 0), (1, 2, 1, 0, 0, 0))
        self.assertEqual(s.recover(key, 4), (0, 0, 0, 1, 2, 1))
        self.assertEqual(s.d.mix(s.KERNEL, s.d.ROWS), (0,) * 5)
        with self.assertRaises(ValueError):
            s.recover(key, 1)

    def test_inverse(self):
        h = (0, 0, 2, 1, 0, 0)
        self.assertEqual(s.recover((3, 3, -1, -1, 3), 1), h)

    def test_loss(self):
        # Hypothetical equal-mass histories, opposite optimal F policies.
        g = {(1, 2, 1, 0, 0, 0): (1, 1, 1, 1, 1), (0, 0, 0, 1, 2, 1): (1, -1, 1, -1, 1)}
        row = s.measure("F", {(4, 0, 0, 0, 0): g}, 2)
        self.assertEqual(row["full_minus_pooled"], Q(63, 128))
        self.assertEqual(row["strict_loss_probability"], 1)
        self.assertEqual(row["groups_with_distinct_first"], 0)
        self.assertEqual(row["groups_with_distinct_policy"], 1)

    def test_multiplicity(self):
        groups, denom = s.beliefs(2, [(*s.d.ep.DEFAULT, 0)])
        p = s.d.histogram(s.d.ep.law(*s.d.ep.DEFAULT, 0))
        h = (1, 1, 0, 0, 0, 0)
        m = groups[s.d.mix(h, s.d.ROWS)][h]
        self.assertEqual(Q(m[0], denom), 2 * p[0] * p[1])
