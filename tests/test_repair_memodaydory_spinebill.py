"""SPINEBILL checks using individual histories and observation pairs."""

import unittest
from fractions import Fraction as Q
from itertools import product

import rtm_repair_memodaydory_spinebill as s


class ProjectionTests(unittest.TestCase):
    def test_pair_and_flip_actions(self):
        h = (1, 1, -1, 1, -1)
        d = Q(1, 4)
        self.assertEqual(s.projected(h, d, "difference", "pairs"), Q(1, 8))
        self.assertEqual(s.projected(h, d, "difference", "flip"), Q(3, 8))
        self.assertEqual(s.projected(h, d, "product", "pairs"), -Q(1, 8))
        self.assertEqual(s.projected(h, d, "constant", "both"), Q(1, 8))

    def test_balanced_source_and_purchase_tie(self):
        u = Q(3, 4)
        self.assertEqual(s.evaluate(Q(0), Q(0), u, -u), (Q(25, 32), 1))
        self.assertEqual(s.decide(Q(17, 24), u, -u), ((0, -1),))
        self.assertEqual(s.sign(Q(0)), 1)

    def test_score_by_direct_enumeration(self):
        m, estimate, u, v = Q(1, 8), Q(0), -Q(3, 4), Q(1, 4)
        plan = dict(s.decide(estimate, u, v))
        self.assertEqual(set(plan), {-1, 1})
        success = Q(0)
        for a, b, source, z in product((-1, 1), repeat=4):
            answer = b if source == 1 else a
            if plan[z] == answer:
                success += (
                    (1 + a * u)
                    * (1 + b * v)
                    * (1 + source * m)
                    * (1 + z * source * Q(3, 4))
                ) / 16
        self.assertEqual(s.evaluate(m, estimate, u, v), (success, 1))
