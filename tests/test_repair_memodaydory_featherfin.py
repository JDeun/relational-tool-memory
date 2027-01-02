import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_featherfin as f


class Featherfin(unittest.TestCase):
    def test_binary_transform(self):
        self.assertEqual(f.moments([11, 6]), [17, 5])

    def test_two_signs(self):
        values = [7, 1, 4, 3]
        self.assertEqual(f.moments(values), [15, 7, 1, 5])
        self.assertEqual(f.moments(f.moments(values)), [4 * v for v in values])

    def test_bad_alphabet(self):
        with self.assertRaises(ValueError):
            f.moments([1, 2, 3])

    def test_common_factor_cancels(self):
        a, b, c = Q(-1, 3), Q(2, 7), Q(1, 5)
        self.assertEqual(f.identity(a, b, c, (1, 0, 1, 0)), f.K**2 * a)
        self.assertEqual(f.identity(a, b, c, (1, 1, 1, 0)), f.K**3 * c)

    def test_one_margin(self):
        a, b, c = Q(-1, 9), Q(3, 7), Q(5, 13)
        self.assertEqual(f.identity(a, b, c, (0, 1, 0, 0)), f.K * a * c)
