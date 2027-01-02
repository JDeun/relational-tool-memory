import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_zircon as z


class TestZircon(unittest.TestCase):
    def test_unclipped(self):
        self.assertEqual(z.project(Q(1, 2), Q(1, 4), Q(1, 2)), (Q(3, 8), Q(7, 8)))

    def test_boundary(self):
        self.assertEqual(z.project(Q(1, 8), Q(1, 2), 1), (0, Q(1, 4)))
        self.assertEqual(z.project(Q(1, 8), Q(1, 2), -1), (Q(1, 4), 0))

    def test_never(self):
        self.assertEqual(z.project(Q(1, 3), 0, 1), (Q(1, 3), 1))
        self.assertEqual(z.project(0, 0, 1), (0, 1))

    def test_always(self):
        self.assertEqual(z.project(Q(1, 3), 1, 1), (0, Q(1, 3)))
        self.assertEqual(z.project(0, 1, -1), (1, 0))

    def test_restore(self):
        a, b = z.project(Q(1, 7), Q(2, 3), -1)
        self.assertIsInstance(a, Q)
        self.assertEqual((a + 2 * b) / 3, Q(1, 7))

    def test_reject(self):
        with self.assertRaises(ValueError):
            z.project(-1, 0, 0)
        with self.assertRaises(ValueError):
            z.project(1, 2, 0)
