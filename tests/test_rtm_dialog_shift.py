import unittest
from fractions import Fraction
from itertools import product

from rtm_dialog_shift import _error, boundary, detect


class ShiftTest(unittest.TestCase):
    def test_all_sequences(self):
        for n in range(1, 8):
            overlap = 0
            for row in product([0, 1], repeat=n):
                a = b = 1
                for bit in row:
                    a *= 1 if bit else 3
                    b *= 3 if bit else 1
                overlap += min(a, b)
            self.assertEqual(_error(1, 3, 4, n), Fraction(overlap, 2 * (4**n)))

    def test_search(self):
        self.assertEqual(detect(0, 10, 10), {"one": "0", "first_at_5pc": 1})
        self.assertIsNone(detect(1, 1, 10)["first_at_5pc"])
        first = detect(3, 5, 10)["first_at_5pc"]
        self.assertGreater(_error(3, 5, 10, first - 1), Fraction(1, 20))
        self.assertLessEqual(_error(3, 5, 10, first), Fraction(1, 20))

    def test_crossing(self):
        self.assertEqual(boundary(4, -2), "1/3")
        self.assertEqual(boundary(0, 1), "1")
        self.assertIsNone(boundary(-4, -2))
        self.assertIsNone(boundary(0, 0))
