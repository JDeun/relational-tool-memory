"""Hand checks of attainable binary corrections and conditional weights."""

import unittest

import rtm_repair_memodaydory_woodrail as w


class TestWoodrail(unittest.TestCase):
    def test_proportional(self):
        rank, p = w.classify(((2, 1, 1), (4, 2, 2), (6, 3, 3)))
        self.assertEqual((rank, p), (1, ("000", "111")))

    def test_middle_is_sum(self):
        rank, p = w.classify(((2, 1, 1), (3, 3, 2), (1, 2, 1)))
        self.assertEqual(rank, 2)
        self.assertEqual(set(w.PATTERNS) - set(p), {"010", "101"})

    def test_only_two_distinct(self):
        rank, p = w.classify(((2, 1, 1), (4, 2, 2), (1, 2, 1)))
        self.assertEqual((rank, p), (2, ("000", "001", "110", "111")))

    def test_invertible(self):
        rank, p = w.classify(((2, 1, 1), (1, 2, 1), (1, 1, 2)))
        self.assertEqual((rank, p), (3, w.PATTERNS))

    def test_one_of_each_sign(self):
        # Given |C|=1, opposing N signs contribute (3*175+256)/4.
        # C=0 contributes 256. Opposing V signs add 175 and 256.
        row = w.direction("VV", (1, -1), 1)
        self.assertEqual(row, (2 * 781 * 175, 781 * 175, 4 * 256**2))
