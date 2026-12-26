import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_zenith as z

A = (0, 0, 0, 0, 0, 0, 0, 3)
B = (0, 0, 0, 4, 0, 0, 0, 1)


class Check(unittest.TestCase):
    def test_boundary(self):
        self.assertEqual(z.bounds([A, B]), [0, Q(1, 3), 1])
        self.assertEqual(z.choose([A, B], Q(1, 3)), A)
        self.assertEqual(z.choose([A, B], Q(1, 2)), B)

    def test_lower(self):
        self.assertEqual(z.bounds([A, B, z.ZERO]), [0, Q(1, 3), 1])

    def test_cancel(self):
        a = ((16, 16), (16, -16))
        b = ((16, -16), (16, 16))
        lines = z.options(a, b)
        self.assertEqual(len(lines), 10)
        self.assertEqual(z.choose(lines, Q(1, 2))[2], 0)
        self.assertEqual(z.direct(a, b, Q(1)), z.choose(lines, Q(1)))
        self.assertEqual(z.direct(a, b, Q(1))[2], 32)

    def test_lookup(self):
        at = {0: A, Q(1, 3): z.ZERO, 1: z.ZERO}
        jump = at.copy()
        jump[Q(1, 3)] = z.sub(B, A)
        book = z.Book(1, at, jump, {})
        self.assertEqual(book.raw(Q(1, 3)), A)
        self.assertEqual(book.raw(Q(1, 2)), B)
        self.assertEqual(book.evaluate(1, 0)[3], Q(1, 128))
        self.assertEqual(book.evaluate(0, 0)[3], Q(3, 128))
        with self.assertRaises(ValueError):
            book.raw(2)

    def test_no_gain(self):
        a = ((64, 1), (64, -1))
        self.assertEqual(z.choose(z.options(a, a), Q(1))[1:3], (0, 0))
