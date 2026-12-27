import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_sunbittern as s


class SunbitternTest(unittest.TestCase):
    def test_inversion(self):
        p, q, x, e = Q(2, 5), Q(3, 5), Q(1, 5), Q(1, 3)
        observed = s.enumerate_pairs(p, q, x, e)
        self.assertEqual(observed[3], Q(1, 5))
        self.assertEqual(s.recover(p, observed[3], e), x)
        with self.assertRaises(ValueError):
            s.recover(p, x, Q(1, 2))

    def test_lexical_stop(self):
        rz = (Q(2, 5), Q(1, 10), Q(1, 10), Q(2, 5))
        self.assertEqual(s.select((rz,), Q(3, 10)), "0")
        self.assertEqual(s.select((rz,), Q(1, 10)), "01")
        self.assertEqual(s.value(rz, "01", Q(1, 10)).gain, Q(1, 5))

    def test_anticorrelation(self):
        solution = s.analytic(Q(1, 3), Q(2, 3), Q(), Q(1, 10), Q(1, 30))
        self.assertEqual(solution, ("10", Q(1, 5)))
