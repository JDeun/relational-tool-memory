import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_frostbaylark as a


class TestLimits(unittest.TestCase):
    def test_two(self):
        self.assertEqual(
            [a.pattern(F(1, 4), True), a.pattern(F(1, 4)), a.pattern(F(1, 2))],
            [F(5, 16), F(17, 64), F(1, 4)],
        )

    def test_flip(self):
        for j in range(11):
            e = F(j, 10)
            self.assertEqual(a.pattern(e), a.pattern(1 - e))
            self.assertEqual(a.pattern(e, True), a.pattern(0, True))

    def test_repeated(self):
        self.assertEqual(a.exact(0, 1), a.exact(F(1, 2), 0))
        self.assertEqual(a.exact(0, 0, F(1, 2)), (0, 0))

    def test_two_lags(self):
        x = a.exact(F(1, 4), 0)
        y = a.exact(0, F(3, 4))
        self.assertEqual(x[0], y[0])
        self.assertEqual(x[1], 4 * y[1])

    def test_moment(self):
        for d in (F(1, 20), F(19, 20)):
            self.assertEqual(
                a.moment(d), F(15, 32) ** 2 * (F(1, 4) + F(4, 25) * (1 - 2 * d))
            )
