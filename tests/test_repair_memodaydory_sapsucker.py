"""Hand-calculated SAPSUCKER controls."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_sapsucker as s


class TestSapsucker(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(s.schedule((1, 1, -1), "next"), (2, 0))
        self.assertEqual(s.schedule((-1, -1, -1), "repeat"), (0, 0))
        self.assertEqual(s.schedule((1, -1, 1), "all"), (1, 2, 0))

    def test_repeated_likelihood_and_derivative(self):
        order = (1, 0, -1)
        self.assertEqual(
            s.emission(order, (0, 0), (1, 1), Q(1, 2), 1), (Q(9, 16), Q(3, 4))
        )
        self.assertEqual(
            s.emission(order, (0, 0), (1, -1), Q(1, 2), 1), (Q(3, 16), Q(-1, 4))
        )

    def test_mix_cell(self):
        a = ((Q(3, 4), Q(1, 4)), (Q(1, 2), Q(-1, 2)))
        p, d = s.cell(a, a, Q(1, 2))
        self.assertEqual(p, Q(9, 32))
        self.assertEqual(d, (Q(1, 16), Q(1, 16), Q(-1, 16)))

    def test_project(self):
        self.assertEqual(s.efficient(((1, 0, 1), (0, 2, 1), (1, 1, 2))), Q(1, 2))
        self.assertEqual(s.efficient(((1, 2, 3), (2, 4, 6), (3, 6, 9))), 0)
        self.assertEqual(s.efficient(((0, 0, 0), (0, 0, 0), (0, 0, 2))), 2)
