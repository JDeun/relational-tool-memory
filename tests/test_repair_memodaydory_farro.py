import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_farro as f


class FarroTests(unittest.TestCase):
    def test_binomial(self):
        self.assertEqual(f.counts(Q(1, 3), 2), ((4, 4, 1), 9))
        self.assertEqual(f.counts(Q(1), 2), ((0, 0, 1), 1))
        with self.assertRaises(ValueError):
            f.counts(Q(5, 4), 2)

    def test_axes_and_grouping(self):
        table = [[0, 1], [2, 0]]
        self.assertEqual(
            f.mix(table, Q(1, 2), Q(1, 3)), {0: Q(1, 2), 1: Q(1, 6), 2: Q(1, 3)}
        )
        self.assertEqual(f.mix(table, Q(1), Q(0)), {2: 1})

    def test_fee_breaks_tie(self):
        rows = [(Q(1, 2), Q(g, 8)) for g in (-1, 1, 2)]
        result = f.summary(rows, 64)["after"][1000]
        self.assertEqual(result["minimum_delete_one"], -0.001)
        self.assertEqual(result["losses"], [0])
        self.assertFalse(result["strict_drop"])
