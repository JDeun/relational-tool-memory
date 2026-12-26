import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_portside as p


class PortsideTests(unittest.TestCase):
    def test_intersection(self):
        self.assertEqual(p.score((3, 2, 1, 4), 0), p.Score(9, 3, 5, 6, 4))

    def test_lexicographic(self):
        _, choices, cut = p.frontier((1, 1, 1, 1))
        self.assertEqual(choices, [0] * 5)
        self.assertIsNone(cut)

    def test_switch_tie(self):
        # H prefers 00 by 1/8. J prefers 01 by 1/8.
        _, choices, cut = p.frontier((2, 3, 3, 0))
        self.assertEqual(cut, F(1, 2))
        self.assertEqual(choices, [0, 0, 0, 1, 1])

    def test_joint_projection(self):
        a = p.pushforward((2, 1, 3, 1), p.FIRST["XOR"], p.SECOND["A"])
        self.assertEqual(a, (2, 1, 1, 3))

    def test_individual_tie_uses_joint(self):
        scores = [p.score((1, 3, 2, 0), a) for a in range(4)]
        self.assertEqual(p.choose(scores, F(0)), 1)
        with self.assertRaises(ValueError):
            p.choose(scores, F(-1))
