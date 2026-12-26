"""Tiny exact conditional limits for WEZEN."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_wezen as w


class SimpleBook:
    mass = 1

    def raw(self, q):
        yes = (128, 0, 0, 127)
        no = (0, 0, 0, -1)
        return yes + no if q >= Q(1, 2) else no + yes


class WezenTests(unittest.TestCase):
    def test_strict(self):
        self.assertEqual(w._first(Q(1, 128 * 256)), 257)
        self.assertIsNone(w._first(0))

    def test_gains(self):
        rows = [(2, 2), (1, 1), (1, 1), (0, 2), (2, 0)]
        self.assertEqual(w._conditional(SimpleBook(), rows), {"7": 0, "8": Q(1, 2)})

    def test_negative_nonempty(self):
        self.assertEqual(w._nonempty([-3, -8, -2]), -2)

    def test_positive_nonempty(self):
        self.assertEqual(w._nonempty([2, -1, 5]), 7)

    def test_peaks(self):
        rows = [(2, 2), (1, 1), (1, 1), (0, 2), (2, 0)]
        summary = w._profile(SimpleBook(), rows)
        self.assertEqual(summary["max_action"], "8")
        self.assertEqual(summary["first_by_action"], {"7": None, "8": 1})
        self.assertEqual(summary["max_net_mu"], w.MU * (Q(1, 2) - Q(1, 128 * 256)))
