"""Hand checks on routing signs and scaled integer inversion."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_bushshrike as b


class TestBushshrike(unittest.TestCase):
    def test_middle_reports(self):
        self.assertEqual(b.mean(1), Q(-9, 16))
        self.assertEqual(b.mean(2), Q(9, 16))
        self.assertEqual(b.row_code(0, -1), "1100")
        self.assertEqual(b.row_code(-9, 16), "0001")

    def test_switch(self):
        self.assertEqual(b.changes("1111"), 0)
        self.assertEqual(b.changes("0111"), 1)
        self.assertEqual(b.changes("1011"), 2)

    def test_negative_determinant(self):
        rows = ((0, 2, 0), (1, 0, 0), (0, 0, 3))
        det, cols = b.inverse(rows)
        self.assertEqual(det, -6)
        self.assertEqual(b.solve(cols, (2, 1, -3)), (6, 6, -6))

    def test_two_constants(self):
        check = b.certify(
            ((2, 1, 1), (1, 2, 1), (1, 1, 2)), {"0000": (-1, 0), "1111": (1, 0)}
        )
        self.assertEqual(check["patterns"], 8)
        self.assertEqual(check["bits"], 3)
