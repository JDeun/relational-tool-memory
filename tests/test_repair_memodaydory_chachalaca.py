"""Hand checks for independent threshold tests."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_chachalaca as c


class TestChachalaca(unittest.TestCase):
    def test_and_or(self):
        items = (Q(3, 4), Q(1, 4))
        self.assertEqual(c.fixed(items, 1), Q(5, 4))
        self.assertEqual(c.fixed(items, 2), Q(7, 4))
        self.assertEqual(c.optimum(items, 2), Q(5, 4))
        self.assertEqual(c.pivot(items, 2), Q(5, 4))

    def test_equal_probabilities(self):
        items = (Q(1, 2),) * 3
        self.assertEqual(c.pivot_index(items, 2), 0)
        self.assertEqual(c.best_fixed(items, 2)[0], Q(5, 2))
        self.assertEqual(c.check_votes(items, 2), 8)

    def test_second_vote_adapts(self):
        # Check the fair coin first. Either outcome leaves a 1/4 chance of
        # needing the third vote, versus 1/2 for the best fixed pair.
        items = (Q(3, 4), Q(1, 2), Q(1, 4))
        self.assertEqual(c.pivot(items, 2), Q(9, 4))
        self.assertEqual(c.best_fixed(items, 2)[0], Q(5, 2))
