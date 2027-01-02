import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_silica as s


class TestSilica(unittest.TestCase):
    def test_natural(self):
        self.assertEqual(s.natural((0, 0, 1), 1, 1), Q(7 * 3 * 31, 8 * 4 * 32))

    def test_copy_persists(self):
        path = (("R", 1), ("F", 0), ("R", 1))
        self.assertEqual(s.controls(path, 0, True), Q(7, 64))
        self.assertEqual(s.controls(path, 0, False), Q(49, 512))

    def test_copy_contradiction(self):
        self.assertEqual(s.controls((("R", 0), ("F", 1), ("R", 1)), 1, True), 0)

    def test_fresh_does_not_seed_copy(self):
        self.assertEqual(s.controls((("F", 0), ("R", 1)), 0, True), Q(7, 64))

    def test_mixture(self):
        self.assertEqual(
            s.interpolate(((Q(1), Q(0)), (Q(0), Q(1))), Q(1, 4)), (Q(3, 4), Q(1, 4))
        )

    def test_observations(self):
        left, right = s.endpoints((0, 0, 1), (("R", 1), ("F", 1)))
        self.assertEqual(left, right[::-1])
        self.assertNotEqual(left, right)

    def test_bad_control(self):
        with self.assertRaises(ValueError):
            s.controls((("X", 1),), 0, False)
