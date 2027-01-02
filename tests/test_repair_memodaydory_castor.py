import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_castor as c


class Book:
    mass = 1

    def raw(self, q):
        hit = (128, 0, 0, 127)
        miss = (0, 0, 0, -1)
        return hit + miss if q >= Q(1, 2) else miss + hit


class Examples(unittest.TestCase):
    def setUp(self):
        self.parity = [(1, 0), (0, 1), (0, 1), (1, 0)]
        self.constant = [0] * 4

    def test_delayed(self):
        row = c.evaluate(Book(), self.constant, self.parity, [1])[0]
        self.assertEqual(row["delayed_mass"], 1)
        self.assertEqual(row["strict_delayed_mass"], 1)
        self.assertEqual(row["negative_first_mass"], 1)
        self.assertEqual(row["optimal"]["reads"], 2)
        self.assertEqual(row["myopic"]["reads"], 0)
        self.assertEqual(row["witness"]["optimal_gain_micro"], 499998)

    def test_free(self):
        row = c.evaluate(Book(), self.constant, self.parity, [0])[0]
        self.assertEqual(row["strict_delayed_mass"], 0)
        self.assertEqual(row["delayed_mass"], 1)
        self.assertEqual(row["optimal"]["net"], Q(127, 128))

    def test_tie_skips(self):
        row = c.evaluate(Book(), self.constant, self.parity, [250000])[0]
        self.assertEqual(row["optimal"]["reads"], 0)
        self.assertEqual(row["start_mass"], 0)
        self.assertEqual(row["optimal"]["net"], row["all"]["net"])

    def test_simple_bit(self):
        row = c.evaluate(Book(), self.constant, [(1, 0), (1, 0), (0, 1), (0, 1)], [5])[
            0
        ]
        self.assertEqual(row["optimal"]["reads"], 1)
        self.assertEqual(row["myopic"], row["optimal"])
        self.assertEqual(row["delayed_mass"], 0)
        self.assertEqual(row["optimal"]["net"], Q(127, 128) - Q(5, 1000000))

    def test_exact_cell(self):
        row = c.evaluate(Book(), [0, 1, 1, 0], self.parity, [0])[0]
        self.assertEqual(row["optimal"]["accuracy"], 1)
        self.assertEqual(row["optimal"]["reads"], 0)

    def test_clean_mass(self):
        roots = c.compile_roots(
            Book(), [0, 0, 0, 1], [(6, 0), (0, 2), (1, 0), (0, 3)], 2, [0]
        )
        self.assertEqual(roots[0, 0][0], 10)
        self.assertEqual(roots[0, 0][1].correct, 7)
        self.assertEqual(roots[1, 0][0], 2)
