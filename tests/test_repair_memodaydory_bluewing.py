"""Hand fixtures for calibration coupling and tied matrix directions."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_bluewing as b


class TestBluewing(unittest.TestCase):
    def test_sign_channels(self):
        self.assertEqual(b.reports(0, -1, 1, False), Q(1, 4))
        self.assertEqual(b.reports(1, 1, -1, False), Q(175, 1024))
        self.assertEqual(b.reports(1, 1, -1, True), 0)
        self.assertEqual(b.reports(1, -1, -1, True), Q(7, 32))

    def test_swap_square(self):
        swap = ((0, 2, 0), (2, 0, 0), (0, 0, 0))
        self.assertEqual(b.spectrum(b.square(swap))["eigenvalues"], (4, 4, 0))

    def test_negative_directions(self):
        matrix = ((-1, 0, 0), (0, -1, 0), (0, 0, -2))
        self.assertEqual(b.spectrum(matrix)["top_dimension"], 2)
        self.assertFalse(b.spectrum(matrix)["unique_u"])
