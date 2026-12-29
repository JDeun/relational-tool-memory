import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_brindlelapwing as x


class TestBound(unittest.TestCase):
    def test_equal(self):
        self.assertEqual(x.success([2, 3], [2, 3]), F(1, 2))

    def test_ties(self):
        for p, q in [([1, 1, 3, 3], [2, 2, 2, 2]), ([2, 3], [4, 1])]:
            self.assertEqual(x.success(p, q), x.success(p, q, True))
            self.assertEqual(x.success(p, q), x.success(q, p))

    def test_first(self):
        a = x.exact(1)[0]
        self.assertEqual(F(a[0]), F(1, 2))
        self.assertGreater(F(a[1]), F(1, 2))

    def test_second(self):
        a = x.exact(2)[0]
        self.assertGreater(F(a[1]), F(a[0]))
