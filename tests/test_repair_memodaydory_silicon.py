import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_silicon as s


class Silicon(unittest.TestCase):
    def setUp(self):
        self.h = (1, 1, -1, -1, 1, -1)

    def test_factorization(self):
        self.assertEqual(s.means(self.h, "now"), (0, 0, -Q(9, 25), 0))
        self.assertEqual(
            s.means(self.h, "J+"), (Q(3, 10), -Q(3, 10), -Q(9, 25), Q(1, 2))
        )

    def test_tie(self):
        self.assertEqual(s.outputs(self.h, ("now",), "sign"), (1, 1, -1, 1))

    def test_extra_exposes_direction(self):
        other = (-1, -1, 1, 1, 1, -1)
        self.assertEqual(s.means(self.h, "now"), s.means(other, "now"))
        self.assertNotEqual(s.means(self.h, "J-"), s.means(other, "J-"))

    def test_copy_follows_edit(self):
        other = s.edit(self.h, 4)
        self.assertEqual(other, (1, 1, -1, -1, -1, -1))
        self.assertEqual(s.means(other, "copy"), s.means(other, "now"))
        self.assertEqual(s.means(other, "copy")[-1], -Q(4, 5))
        self.assertEqual(s.edit(other, 4), self.h)
        with self.assertRaises(IndexError):
            s.edit(other, 6)

    def test_one_step_split(self):
        z = (1, -1, 1, 1, 1, 1)
        other = (-1, 1, 1, 1, 1, 1)
        self.assertEqual(s.means(z, "now"), s.means(other, "now"))
        self.assertNotEqual(
            s.means(s.edit(z, 0), "now"), s.means(s.edit(other, 0), "now")
        )

    def test_small_partition(self):
        edges = [(1, 2), (0, 3), (3, 0), (2, 1)]
        levels = s.refine(s.partition((0, 0, 0, 1)), edges)
        self.assertEqual(levels, [(0, 0, 0, 1), (0, 1, 2, 3)])
        self.assertEqual(s.quotient(levels[-1], edges), edges)
