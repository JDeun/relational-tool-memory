import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_antares as a


class TestGroups(unittest.TestCase):
    def test_reverse(self):
        self.assertEqual(a.backwards(3, 5), 24)

    def test_signed(self):
        self.assertEqual(a.signed_totals([2, 3, 5, 7]), [17, -3, -7, 1])

    def test_prob(self):
        law = [(1, 0), (0, 1), (0, 3), (1, 1)]
        self.assertEqual(a.folded(law, (3,)), [(2, 1), (0, 4)])
        self.assertEqual(a.folded(law, ()), [(2, 5)])

    def test_direct(self):
        law = [(k, k + 2) for k in range(8)]
        for rows in a.design(2, 3):
            self.assertEqual(a.folded(law, rows), a.sp.group(law, rows, 3))

    def test_boundary(self):
        class Example:
            points = (Q(0), Q(1, 3), Q(1))
            here = ((2,) * 8, (3,) * 8, (5,) * 8)
            after = ((7,) * 8, (9,) * 8, (11,) * 8)

        f = a.price(Example())
        self.assertEqual([f(i, 6 - i) for i in range(7)], [12, 42, 18, 54, 54, 54, 30])
