import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_jabiru as j


class JabiruTest(unittest.TestCase):
    def test_threshold_tie(self):
        self.assertEqual(j.terminal(Q(13, 24))[0], "skip")
        self.assertEqual(j.terminal(Q(1, 5))[0], "invert")

    def test_filter(self):
        p = Q(1, 3)
        a, b = j.update(p, 1, True)
        self.assertEqual(b, (Q(5, 8), Q(14, 15)))
        self.assertEqual(a[0] * a[1] + b[0] * b[1], 1 - p)
        self.assertEqual(j.update(p, 2, True), j.update(p, 2, False))

    def test_toy_replay(self):
        p, fee = Q(2, 5), Q(1, 20)
        v, raw, _, _ = j.direct(p, fee, 2, True, True, True)
        self.assertEqual(v, j.solve(p, fee, 2, 0, True, True)[1])
        self.assertEqual(raw, 16)
        self.assertEqual(v.pairs, 2)
