import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_gadwall as g


class GadwallTest(unittest.TestCase):
    def test_pruning(self):
        self.assertEqual(g.pruned((0, 1, 1, 1)), "01/1")
        self.assertEqual(g.pruned((1, 1, 1, 1)), "1")
        self.assertEqual(g.pruned((1, 1, 0, 0)), "1/0")

    def test_threshold(self):
        p = (Q(1, 5), Q(2, 5), Q(3, 5), Q(3, 5))
        self.assertEqual(g.call_bound(p, (Q(1, 3), Q(2, 3))), Q(7, 15))

    def test_boundary(self):
        a = g.h.Decision("0/1", Q(2, 9), Q(1, 9), Q(1), (), 0)
        b = g.h.Decision("01/1", Q(5, 9), Q(-2, 9), Q(3, 2), (), 0)
        mix = g.boundary(a, b)
        self.assertEqual(mix.worst, 0)
        self.assertEqual(mix.independent, Q(1, 3))
        self.assertEqual(mix.calls, Q(7, 6))
        self.assertEqual(g.probabilities(mix), (0, Q(1, 3), 1, 1))
