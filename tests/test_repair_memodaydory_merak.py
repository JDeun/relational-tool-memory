"""Small explicit MERAK decisions with one or two words."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_merak as m


class TinyBook:
    def raw(self, q):
        yes = (128, 0, 0, 127)
        no = (0, 0, 0, -1)
        return yes + no if q >= Q(1, 2) else no + yes


class ChoiceChecks(unittest.TestCase):
    def test_two_outcomes(self):
        self.assertEqual(m._price(TinyBook(), [(3, 1), (2, 4)], 2), [(10, 896, 886)])

    def test_pool_before_choosing(self):
        law = {"P": {"now": [(3, 1)]}, "R": {"now": [(2, 4)]}}
        self.assertEqual(
            m._price(TinyBook(), m._pooled(law, "now"), 1), [(10, 640, 630)]
        )

    def test_strict_charge(self):
        a = [(4, 0, 10), (4, 0, 12)]
        self.assertEqual(m._choose(a, 1, 2, True), 0)
        self.assertEqual(m._choose(a, 1, 3, True), 1)

    def test_first_tie(self):
        a = [(3, 0, 10), (3, 0, 12), (3, 0, 12)]
        self.assertEqual(m._choose(a, 1, 1, False), 1)
        self.assertEqual(m._choose(a, 1, 2, True), 1)

    def test_weighted_charge(self):
        options = [[(3, 128, 125), (3, 256, 253)], [(1, 0, -1), (1, 0, -1)]]
        r = m._report(options, [1, 0], 1, 16)
        self.assertEqual(r["positions"], {"same1": Q(3, 4)})
        self.assertEqual(r["F"], Q(1, 2))
        self.assertEqual(r["cost_mu"], m.MU * Q(3, 4 * 128 * 16))
        self.assertEqual(r["after_mu"], m.MU / 4 - r["cost_mu"])
