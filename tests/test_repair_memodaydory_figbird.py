"""Small rational checks of the two-answer selector."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_figbird as f


class Hand(unittest.TestCase):
    def test_primary(self):
        # With an unbiased source, a positive audit makes the second
        # command correct with probability 7/8.
        self.assertEqual(f.posterior(Q(0), Q(-1, 4), Q(3, 4), 1), (Q(1, 2), Q(5, 8)))
        self.assertEqual(f.posterior(Q(0), Q(-1, 4), Q(3, 4), 0), (Q(1), Q(1, 4)))

    def test_disagreement(self):
        self.assertEqual(
            f.additional(Q(0), True, Q(1, 4)), (Q(3, 4), 1, Q(1, 2), Q(1, 4))
        )
        self.assertEqual(f.additional(Q(0), False, Q(1, 4)), (Q(1, 2), 0, Q(0), Q(0)))
        self.assertEqual(f.additional(Q(0), True, Q(1, 2)), (Q(1, 2), 0, Q(0), Q(0)))

    def test_price_tie(self):
        # The check's value (1/2 - 15/32)/2 is exactly its price.
        self.assertEqual(
            f.additional(Q(-15, 32), True, Q(1, 4)), (Q(47, 64), 0, Q(0), Q(1, 64))
        )
