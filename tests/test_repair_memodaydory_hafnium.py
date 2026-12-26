import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_hafnium as h


class Hafnium(unittest.TestCase):
    def test_order(self):
        self.assertEqual(h.shifted((1, 2, 3, 4), 2), (3, 4, 1, 2))
        self.assertEqual(h.transition(F(0), F(1)), (0, 1, 0, 0))

    def test_modes(self):
        self.assertEqual(h.estimate((4, 4), True), (F(1, 4),) * 4)
        self.assertEqual(h.estimate((8, 0), True), h.transition(F(1, 8), F(7, 8)))

    def test_joint_posterior(self):
        a, b, c, d = h.estimate((16,))
        self.assertEqual((a, b), (d, c))
        self.assertGreater(a, b)
        self.assertEqual(a + b, F(1, 2))

    def test_sign(self):
        pred, means = h.choose((F(1, 8),) * 8)
        self.assertEqual(pred, (1, 1, 1, 1))
        self.assertEqual(means, (0,) * 4)
        for i, k in enumerate(h.KEYS):
            row = tuple(F(int(j == i)) for j in range(8))
            self.assertEqual(h.choose(row), (k, k))

    def test_product(self):
        a, b, c, d = h.estimate((3, 6))
        self.assertEqual(a * d, b * c)
        self.assertEqual(a + b + c + d, 1)
