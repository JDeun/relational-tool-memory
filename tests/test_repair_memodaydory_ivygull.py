import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_ivygull as t


class Cut(unittest.TestCase):
    def test_equal(self):
        for e in (Q(1, 10), Q(1, 4)):
            self.assertEqual(t.cutoff(e, e), e * (1 - e))

    def test_mirror(self):
        a, b = Q(1, 10), Q(1, 5)
        self.assertEqual(t.cutoff(a, b), Q(9, 55))
        self.assertEqual(t.cutoff(b, a), Q(9, 55))
        self.assertEqual(t.certificate(a, b, Q(1, 10))[:2], [1, 2])
