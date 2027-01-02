import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_beetle as b


class Factors(unittest.TestCase):
    def test_no_signal(self):
        self.assertEqual(b.matrices(Q(0), Q(1, 4))[0], (1, 0, 0, 1))

    def test_order(self):
        x, y = b.matrices(Q(-1, 2), Q(1, 4))
        self.assertEqual(b.compose(y, x), (Q(2, 3), Q(-1, 3), Q(-1, 6), Q(1, 3)))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            b.matrices(Q(1, 2), Q(3, 4))

    def test_reset(self):
        self.assertEqual(b.det(b.target(Q(1, 2), Q(1, 2))), 0)
