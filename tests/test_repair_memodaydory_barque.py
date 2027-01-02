"""BARQUE hand checks for a pair of observations and a terminal request."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_barque as b


class Barque(unittest.TestCase):
    def test_ambiguous_pair(self):
        p = b.first()[1, 1]
        self.assertEqual(p.low, F(17, 72))
        self.assertEqual(p.high, F(19, 72))
        self.assertEqual(p.ratio, F(19, 17))
        # All zeros twice have likelihoods (1/9,4/9) per tool.
        q = dict(b.joint((1, 1)))[1, 1]
        self.assertEqual(q.low, F(41, 648))
        self.assertEqual(q.high, F(59, 648))
        self.assertIn(b.branch(F(41, 153), F(59, 171)), b.conditional((1, 1)))

    def test_known_types_persist(self):
        self.assertEqual(b.first()[0, 2].ratio, F(1, 3))
        self.assertEqual(set(dict(b.joint((0, 2)))), {(0, 1), (0, 2), (1, 1), (1, 2)})
        self.assertTrue(all(q.ratio == 1 for q in b.conditional((0, 2))))
        self.assertEqual(b.repeated((0, 2)), (b.first()[0, 2],))

    def test_terminal(self):
        self.assertEqual(b.request_net(F(1, 2)), F(221, 288))
        # At z=3/10, gain 1/30 < cost 1/24. Always predict OR positive.
        self.assertEqual(b.request_net(F(3, 10)), F(3, 4))

    def test_tie_and_controls(self):
        self.assertFalse(b.prefer_repeat(F(2), (2, 1), (0, 2)))
        self.assertTrue(b.prefer_repeat(F(3), (2, 1), (0, 2)))
        self.assertTrue(b.wants_repeat("any", (1, 2)))
        self.assertFalse(b.wants_repeat("both", (1, 2)))
        self.assertTrue(b.wants_repeat("both", (1, 1)))
