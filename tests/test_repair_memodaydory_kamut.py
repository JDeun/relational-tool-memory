import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_kamut as k


class TestStop(unittest.TestCase):
    def test_one_hit(self):
        case = {"n": 3, "segments": [[0, 0, 0], [1, 3, 1]]}
        probs, t = k.integrate(k.ranges(case), Q(1, 2))
        self.assertEqual(probs, {0: Q(1, 8), 1: Q(7, 8)})
        self.assertEqual(t, Q(7, 4))

    def test_empty(self):
        a = {"n": 5, "segments": [[0, 5, 3]]}
        self.assertEqual(k.integrate(k.ranges(a), Q(1, 3)), ({3: 1}, 0))
        with self.assertRaises(ValueError):
            k.ranges({"n": 5, "segments": [[0, 3, 3], [5, 5, 1]]})

    def test_loss(self):
        rows = [(0, 0, 0, 0, 0, Q(t)) for t in [2, -1, 1]]
        self.assertEqual(k.margins(rows, 2), (Q(2, 3), 0, 1))
