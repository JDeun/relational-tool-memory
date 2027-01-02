"""Small exact checks of APALIS branch weights and decision timing."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_apalis as a


class TestApalis(unittest.TestCase):
    def test_equal_reports(self):
        w = a.observe((1, 1, 1))
        self.assertEqual(set(w), {25 * 16 * 7})
        self.assertEqual(a.adaptive(w, 1, Q(0)), a.stop(w))

    def test_intervention(self):
        w = tuple(int(z == (1, 0, -1)) for _, z in a.STATES)
        self.assertEqual(sum(w), 2)
        self.assertEqual(a.branch(w, 0, 1), tuple(25 * v for v in w))
        self.assertEqual(a.branch(w, 0, -1), tuple(7 * v for v in w))
        self.assertEqual(a.fixed(w, (0, 0)).accuracy, 1)

    def test_perfectly_correlated_prior(self):
        w = tuple(int(z == (r, 0, -r)) for r, z in a.STATES)
        arm = a.adaptive(w, 1, Q(0))
        self.assertEqual(arm.accuracy / 2, Q(25, 32))
        self.assertEqual(arm.checks / 2, 1)
        self.assertEqual(arm.first, "0")
        self.assertFalse(arm.change)
        self.assertEqual(a.adaptive(w, 1, Q(9, 32)), a.stop(w))

    def test_response_changes_next_action(self):
        w = (1,) * len(a.STATES)
        plus = a.Value(Q(1), Q(0), a.STOP, False)
        minus = a.Value(Q(2), Q(32), "2", False)
        self.assertTrue(a.purchase(w, 1, (plus, minus)).change)
        self.assertFalse(a.purchase(w, 1, (minus, minus)).change)
