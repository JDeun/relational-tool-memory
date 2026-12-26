import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_ecliptic as e


class EclipticTests(unittest.TestCase):
    def test_single_match(self):
        self.assertEqual(e.forward((1,), Q(0)), (49, 37))
        self.assertEqual(e.forward((0,), Q(0)), (1, 13))
        self.assertEqual(e.forward((1,), Q(1, 4)), (196, 148))

    def test_deterministic_switch(self):
        self.assertEqual(e.forward((0, 1), Q(1)), (13 * 49, 37))
        self.assertEqual(e.forward((0, 1), Q(0)), (49, 13 * 37))

    def test_reset_discards_prior(self):
        for previous in (0, 1):
            x, y = e.forward((previous, 0), Q(1, 2))
            self.assertEqual(Q(x, x + y), Q(1, 14))

    def test_metric(self):
        self.assertEqual(
            e.metrics([(3, 1), (2, 2)], 8), {"accuracy": Q(5, 8), "brier": Q(7, 32)}
        )
        with self.assertRaises(ArithmeticError):
            e.metrics([(1, 2)], 4)

    def test_edit_lower_bound(self):
        p = {(0, 0): Q(1, 4), (1, 0): Q(1, 2), (0, 1): Q(1, 2), (1, 1): Q(3, 4)}
        cost = e.state_cost(p)
        self.assertEqual(cost["posterior_states"], 3)
        self.assertEqual(cost["edit_states"], 4)
        self.assertIsNone(e.opposite(p))
        self.assertEqual(e.recover_bits((1, 0), p, Q(0)), (1, 0))

    def test_reset_summary(self):
        p = {(0, 0): Q(1, 4), (1, 0): Q(1, 4), (0, 1): Q(3, 4), (1, 1): Q(3, 4)}
        self.assertEqual(e.state_cost(p)["edit_states"], 2)
        self.assertEqual(e.opposite(p)["favor_U"], "01")

    def test_odd_length_tree(self):
        src = e.Archive((1, 0, 1), Q(1))
        original = src.tree.copy()
        src.flip(1)
        self.assertEqual(src.masses(), (49 * 37 * 49, 37 * 49 * 37))
        src.flip(1)
        self.assertEqual(src.tree, original)
        self.assertEqual(src.bits, [1, 0, 1])
        with self.assertRaises(IndexError):
            src.flip(3)
