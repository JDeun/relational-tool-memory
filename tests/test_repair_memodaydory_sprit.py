"""Elementary hand checks for query policies and the game certificate."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_sprit as s


class Sprit(unittest.TestCase):
    def test_branches(self):
        self.assertEqual(len(set(s.TREES)), 38)
        self.assertEqual(s.act("0", 1, 1), (0, 0))
        self.assertEqual(s.act("0/10", 0, 1), (0, 1))
        self.assertEqual(s.act("0/10", 1, 0), (1, 2))
        self.assertEqual(s.act("0/10", 1, 1), (0, 2))

    def test_dominated_copy(self):
        law = s.distribution(Q(0), Q(1, 2), Q(0), Q(1))
        self.assertEqual(s.evaluate(law, "0/1"), (Q(3, 4), 1))
        self.assertEqual(s.evaluate(law, "01/01"), (Q(3, 4), 2))
        with self.assertRaises(ValueError):
            s.distribution(Q(1, 10), Q(1, 5), Q(1, 2), Q(0))

    def test_mixture(self):
        lines = [
            s.Line("0", Q(0), Q(3, 4), Q(1, 4)),
            s.Line("1", Q(0), Q(1, 4), Q(3, 4)),
        ]
        value, (_, _, weight), prior = s.blend(lines)
        self.assertEqual((value, weight, prior), (Q(1, 2),) * 3)
