import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_serval as s

STOP = [None, -1, -1, -1]


class TestServal(unittest.TestCase):
    def test_one_attribute(self):
        leaves = list(s.paths([0, STOP, [None, 1, -1, -1]], False))
        score = s.integrate(leaves, "nominal0", 4)
        self.assertEqual(score["A"], Q(7, 8))
        self.assertEqual(score["net"], Q(69, 128))
        self.assertEqual(s.integrate(leaves, "nominal1", 4)["A"], Q(11, 16))
        self.assertEqual(s.integrate(leaves, "outside", 4)["A"], Q(13, 16))

    def test_reversed_diagnostic(self):
        tree = [4, STOP, [0, STOP, STOP]]
        leaves = list(s.paths(tree, True))
        for law, n in (
            ("nominal0", 1),
            ("nominal1", 7),
            ("reverse0", 7),
            ("reverse1", 1),
            ("outside", 4),
        ):
            score = s.integrate(leaves, law, 4)
            self.assertEqual(score["tests"], 1)
            self.assertEqual(score["switches"], Q(n, 8))
            self.assertEqual(score["net"], Q(1, 2) - (1 + 5 * Q(n, 8)) / 128)
        with self.assertRaises(ValueError):
            list(s.paths(tree, False))

    def test_bound_without_observations(self):
        self.assertEqual(s.upper_bound(Q(3, 11), 4, True, budget=0), Q(1, 2))

    def test_single_step_bound(self):
        # Wiring 0. Arm 3 gives weighted correlation 5*2/8, arm 1 gives 2*6/8.
        self.assertEqual(s.upper_bound(Q(0), 4, True, budget=1), Q(75, 128))
        self.assertEqual(s.upper_bound(Q(1), 0, False, budget=1), Q(93, 128))

    def test_mixed_plans(self):
        parts = [
            {"weight": "1/3", "tree": STOP, "values": ["1/2", "1/2"]},
            {"weight": "2/3", "tree": [4, STOP, STOP], "values": ["63/128", "63/128"]},
        ]
        rows = s.mixture(parts, 0, True, Q(1, 3), Q(1, 2))
        self.assertEqual(rows["nominal1"]["net"], Q(1, 2) - Q(2, 3 * 128))
        parts[1]["values"][1] = "0"
        with self.assertRaises(ArithmeticError):
            s.mixture(parts, 0, True, Q(1, 3), Q(1, 2))
