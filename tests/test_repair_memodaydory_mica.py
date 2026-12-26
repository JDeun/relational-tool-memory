"""Tiny MICA tests using one word and a majority reward."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_mica as m


class SimpleBook:
    mass = 1

    def raw(self, q):
        yes = (128, 0, 0, 128)
        no = (0, 0, 0, 0)
        return yes + no if q >= Q(1, 2) else no + yes


class MicaTests(unittest.TestCase):
    def setUp(self):
        self.laws = [
            [(2, 2), (2, 0), (0, 2), (1, 1), (1, 1)],
            [(2, 2), (0, 2), (2, 0), (1, 1), (1, 1)],
        ]

    def test_weight(self):
        self.assertEqual(m.evidence(Q(1, 4), 1, 1), (3, 3, 0, 0))
        self.assertEqual(m.evidence(Q(1, 4), 2, 0), (9, 1, 12, 4))

    def test_no_evidence(self):
        score = m.evaluate(SimpleBook(), self.laws, self.laws, 1, 0, 0, 0, budget=0)
        self.assertEqual(score["mix"]["probe"], 0)
        self.assertEqual(score["mix"]["F"], Q(1, 2))

    def test_known_sign(self):
        score = m.evaluate(
            SimpleBook(), self.laws, self.laws, 1, 0, 0, Q(1, 2), budget=1
        )["mix"]
        self.assertEqual(score["seven"], 1)
        self.assertEqual(score["net"], 1 - Q(3, 256))
        self.assertEqual(score["post"], 1)

    def test_truth_only_for_pricing(self):
        learned = [self.laws[0], self.laws[0]]
        score = m.evaluate(SimpleBook(), learned, self.laws, 1, 0, 0, 1, budget=0)
        self.assertEqual(score["fresh"]["F"], 1)
        self.assertEqual(score["original"]["F"], 0)
        self.assertEqual(score["mix"]["cause"], Q(1, 2))
        self.assertEqual(score["mix"]["net"], Q(1, 2) - Q(1, 128))

    def test_blank(self):
        plans = m.panel(SimpleBook(), self.laws, self.laws, 4, Q(1, 4), 1, 0)
        for mode in plans.values():
            self.assertEqual(mode["mix"]["F"], Q(1, 2))
            self.assertEqual(mode["mix"]["pre"], 0)

    def test_budget_reuse(self):
        args = SimpleBook(), self.laws, self.laws, 8, Q(1, 4), Q(1, 4), Q(1, 8)
        plans = m.panel(*args)
        for key, budget in (("blind", 0), ("one", 1), ("three", 3)):
            self.assertEqual(plans[key], m.evaluate(*args, budget=budget))
