import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_twilight as t


class TwilightTest(unittest.TestCase):
    def test_mixing(self):
        pair = ((3, -2), (1, 1))
        self.assertEqual(t.transmit(pair, Q(1, 4)), ((10, -5), (6, 1)))
        self.assertEqual(t.transmit(pair, Q(1, 2)), ((4, -1), (4, -1)))
        self.assertEqual(t.transmit(pair, Q(0)), pair)

    def test_ties(self):
        self.assertEqual(t.action((64, 1)), 0)
        self.assertEqual(t.action((64, -1)), 0)
        self.assertEqual(t.policy(((32, 1), (32, -1))), (0,))

    def test_use(self):
        pair = ((1, -1), (1, 1))
        self.assertEqual(t.policy(pair), t.RULE)
        self.assertEqual(t.score(t.RULE, pair), (256, 2, 2, 252))
        mixed = t.transmit(pair, Q(1, 2))
        self.assertEqual(t.policy(mixed), (0,))
        self.assertEqual(t.score(t.RULE, mixed), (256, 4, 4, 248))

    def test_no_information(self):
        self.assertEqual(t.policy(((2, 1), (4, 2))), (1,))
        self.assertEqual(t.policy(((2, -1), (4, -2))), (-1,))

    def test_break_even(self):
        self.assertEqual(t.cutoff(Q(3, 16)), Q(1, 4))
        for ref in (Q(1, 2), Q(65, 128)):
            self.assertEqual(t.rule_net(Q(3, 16), t.cutoff(Q(3, 16), ref)), ref)
