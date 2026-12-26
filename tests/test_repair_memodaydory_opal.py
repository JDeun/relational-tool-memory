import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_opal as o


class TestOpal(unittest.TestCase):
    def test_tie(self):
        self.assertEqual(o.choose({0: 1, 7: 1, 8: 1}), 0)
        self.assertEqual(o.choose({0: 0, 7: 1, 8: 1}), 7)

    def test_missing(self):
        marks = o.marks(Q(1, 4), Q(1, 4))
        self.assertEqual(marks["?"], (Q(1, 2), (Q(1, 4), Q(1, 4))))
        self.assertEqual(marks["1"], (Q(3, 4), (Q(3, 16), Q(9, 16))))

    def test_mix(self):
        self.assertEqual(o.combine((5, 1), Q(3, 4)), 2)

    def test_break_even(self):
        plain = (0, ([0, 0], [Q(0), Q(0)]), Q(0))
        improve = (7, ([0, 0], [Q(1, 1024)] * 2), Q(0))
        branches = {"?": ((1, 1), improve)}
        threshold = o.threshold(plain, branches, 1)
        self.assertEqual(threshold, Q(1, 8))
        data = [(Q(1), plain, branches, threshold)]
        self.assertEqual(o.policy(data, 1, threshold)["buy"], [0])
        self.assertEqual(o.policy(data, 1, Q(1, 16))["both"]["gain_mu"], Q(10**6, 2048))

    def test_uninformative(self):
        self.assertTrue(
            all(q == Q(1, 2) for q, _ in o.marks(Q(1, 2), Q(1, 4)).values())
        )
