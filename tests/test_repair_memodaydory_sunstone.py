import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_sunstone as s


class SunstoneTests(unittest.TestCase):
    def test_tied_sign(self):
        data = [((4, 0), (4, 0)), ((1, 0), (7, 0))]
        self.assertEqual(s.alignment(data, 0), (Q(1), Q(3, 8)))
        self.assertEqual(s.alignment(data, Q(1, 2)), (Q(1, 2), Q(3, 4)))

    def test_perfect(self):
        for c in s.p.RATES:
            self.assertEqual(s.mismatch(c, 1), s.p.wrong(c))

    def test_weak(self):
        self.assertEqual(s.mismatch(Q(1, 2), Q(1, 3)), Q(1, 2))
        self.assertEqual(s.mismatch(Q(1, 4), 0), Q(1, 2))

    def test_uninformative(self):
        for i in range(4):
            self.assertEqual(len(set(s.likelihood(3, i, 0))), 1)
        self.assertEqual(s.likelihood(3, 2, 1), s.p.likelihood(3, 2))
