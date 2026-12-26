import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_boron as b


class Boron(unittest.TestCase):
    def test_copied_source(self):
        h = (1, 1, -1, 1, 1)
        self.assertEqual(b.edit(h, "y2"), h)
        fixed = b.edit(h, "y1")
        self.assertEqual(fixed, (1, 1, -1, -1, -1))
        self.assertEqual(b.edit(fixed, "y1"), h)

    def test_independent(self):
        self.assertEqual(b.edit((0, 1, 1, -1, -1), "y2"), (0, 1, 1, -1, 1))

    def test_copy_mass(self):
        self.assertEqual(
            b.posterior((1, 1, -1, 1, 1), Q(1, 4)), (Q(13, 22), Q(7, 11), Q(9, 11))
        )

    def test_balanced(self):
        self.assertEqual(
            b.posterior((0, 1, -1, 1, -1), Q(1, 4)), (Q(2, 5), Q(1, 5), Q(3, 4))
        )

    def test_tie(self):
        self.assertEqual(b.project(Q(), Q(1, 2), "sign"), 1)
        self.assertEqual(b.project(Q(-2, 3), Q(1, 2), "magnitude"), Q(2, 3))

    def test_shortest(self):
        # Two independent flips on a square. Only one corner is marked.
        steps = [(i ^ 1, i ^ 2, i, i) for i in range(4)]
        r = b.summary([(1,), (0,), (0,), (0,)], steps)
        self.assertEqual(r["counts"], [2, 4])
        self.assertEqual(r["bits"], [1, 2])
        self.assertEqual(r["pairs_split"], [3, 3])

    def test_no_split(self):
        r = b.summary([(1,), (1,)], [(1, 0, 0, 0), (0, 1, 1, 1)])
        self.assertEqual(r["bits"], [0])
        self.assertEqual(r["quotient"], [(0, 0, 0, 0)])
