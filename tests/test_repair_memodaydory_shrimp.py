import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_shrimp as s


class PaidRecords(unittest.TestCase):
    def test_reward_sign(self):
        self.assertEqual(s.reward({(-1, 1): Q(3, 32), (1, -1): Q(1, 32)}), Q(1, 2))

    def test_monomial(self):
        table = {r: Q(1, 5) + Q(2, 7) * r[0] * r[2] for r in s.ROWS}
        coef = s.transform(table)
        self.assertEqual(coef[()], Q(1, 5))
        self.assertEqual(coef[0, 2], Q(2, 7))
        self.assertEqual(s.reconstruct(coef), table)

    def test_restricted_support(self):
        with self.assertRaises(ValueError):
            s.transform({r: Q() for r in s.ROWS if r[2] > 0})

    def test_decoding_sign(self):
        coef = {(1, 2, 3, 4): Q(-1, 6), (0, 1, 3, 4): Q(1, 9)}
        self.assertEqual(s.discover(coef), s.Wire(-1, -1, 1))

    def test_bad_structure(self):
        with self.assertRaises(ValueError):
            s.discover({(0,): Q(1, 8)})

    def test_branch_order(self):
        table = {r: Q(r[3] * r[4], 2) + Q(r[2], 4) for r in s.ROWS}
        plans, best = s.optimize(table)
        self.assertEqual(set(plans.values()), {(1, -1, 1)})
        self.assertEqual(best, Q(7, 8))
