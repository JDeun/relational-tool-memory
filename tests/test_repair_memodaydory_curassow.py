"""Small arithmetic fixtures for matched command moments."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_curassow as c


class TestCurassow(unittest.TestCase):
    def test_command_signs(self):
        self.assertEqual(c.command(1, 1, (1, -1), 0), (Q(3, 25), Q(-36, 25)))
        self.assertEqual(c.command(-1, -1, (1, -1), 1), (Q(-66, 25), Q(27, 25)))
        self.assertEqual(c.command(0, -1, (1, -1), 1), (Q(-6, 5), Q(0)))

    def test_ignored_flip(self):
        choices = list(c.orientations(-1, False, Q(1, 4)))
        self.assertEqual(
            choices, [(-1, False, Q(1, 2)), (1, True, Q(3, 8)), (-1, True, Q(1, 8))]
        )

    def test_shared_projection(self):
        self.assertEqual(c.noise_cross(True), ((Q(1, 4), 0), (0, Q(1, 4))))

    def test_sum_order(self):
        a = c.outer((1, 2), (3, -1))
        b = c.outer((3, -1), (1, 2))
        self.assertEqual(c.add(a, b), ((6, 5), (5, -4)))
