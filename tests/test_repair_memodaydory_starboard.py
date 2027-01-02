import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_starboard as s


class StarboardTests(unittest.TestCase):
    def test_ambiguous_last_cell(self):
        p, delta, leaves = s.compare((0, 0, 0, 12), "A", "J")
        self.assertEqual(leaves[s.UNKNOWN], (0, s.Value(F(1, 2), F(1, 4), F(0))))
        self.assertEqual(p["adaptive"].follow, (0, 1))
        self.assertEqual(p["adaptive"].value.net("J"), F(7, 8))
        self.assertEqual(delta, F(1, 4))

    def test_negative_interaction(self):
        _, delta, _ = s.compare((5, 0, 5, 2), "A", "J")
        self.assertEqual(delta, -F(1, 24))

    def test_cost_tie_requires_lookahead(self):
        p, _, _ = s.compare((3, 3, 3, 3), "B", "J")
        self.assertEqual(p["fixed"].root, 0)
        self.assertEqual(p["greedy"].root, 0)
        self.assertEqual(p["adaptive"].root, 1)
        self.assertEqual(p["adaptive"].follow, (1,))
        self.assertEqual(p["adaptive"].value.checks, F(3, 2))
        self.assertEqual(
            p["adaptive"].value.net("J") - p["greedy"].value.net("J"), F(1, 32)
        )

    def test_role_swap_and_unknown_reply(self):
        self.assertEqual(
            s.distribution((1, 3, 6, 2), "A", (None, 0)),
            (F(2, 12), 0, F(4, 12), F(6, 12)),
        )
        self.assertEqual(
            s.distribution((1, 3, 6, 2), "B", (None, 0)),
            (F(2, 12), 0, F(7, 12), F(3, 12)),
        )
        with self.assertRaises(ValueError):
            s.revealed((None, 0), 1, 1)

    def test_no_gain_without_setting_11(self):
        p, delta, _ = s.compare((4, 2, 6, 0), "B", "balanced")
        self.assertEqual(p["adaptive"].root, 0)
        self.assertEqual(delta, 0)

    def test_h_additivity(self):
        p, delta, _ = s.compare((3, 3, 3, 3), "A", "H")
        self.assertEqual(delta, 0)
        self.assertEqual(p["adaptive"].value, p["fixed"].value)
