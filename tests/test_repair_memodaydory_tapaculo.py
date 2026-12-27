"""Small analytical checks for experimental-design information."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_tapaculo as t


class TestTapaculo(unittest.TestCase):
    def test_two_perfect_channels(self):
        # The binary product has mean (1-h)c with c=2/3 or -1/3.
        # At h=1/2 the information is c^2 / (1-c^2/4).
        old = t.likelihoods(Q(1), (0,))
        for j, expected in ((0, Q(1, 2)), (1, Q(4, 35))):
            current = t.likelihoods(Q(1), (j,))
            rows = t.information(old, current, Q(1, 2))
            self.assertEqual(rows, {(-1,): expected / 2, (1,): expected / 2})

    def test_unknown_single_report(self):
        old = t.likelihoods(Q(1), (0,))
        current = t.likelihoods(Q(1), (0,), unknown=True)
        self.assertEqual(sum(t.information(old, current, Q(1, 3)).values()), 0)

    def test_adapt_only_to_history(self):
        history = (-1, 1, 1)
        rows = [{history: v} for v in (Q(1), Q(2), Q(2))]
        self.assertEqual(t.choose(rows), (Q(2), {"-++": 1}))
        self.assertEqual(t.metrics(5, Q(1, 2))["total"], Q(4915, 2))
