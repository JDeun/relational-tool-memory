"""Synthetic sign profiles for the independent integer-witness construction."""

import unittest

import numpy as np
from rtm_repair_memodaydory_axischeck import witness


class AxisCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ranks, cls.table = witness()
        cls.index = {tuple(r): j for j, r in enumerate(cls.ranks.tolist())}

    def test_dense_ranks_in_lexical_order(self):
        expected = []
        for i in range(4):
            for j in range(4):
                for k in (1, 2, 3):
                    triple = i, j, k
                    if all(d in triple for d in range(1, max(triple) + 1)):
                        expected.append(triple)
        np.testing.assert_array_equal(
            self.ranks, np.array(expected, dtype=np.int64), strict=True
        )
        self.assertEqual(self.table.dtype, np.bool_)
        self.assertEqual(self.table.shape, (4096, len(expected)))

    def test_strict_zero_and_bit_order(self):
        # u=0, w=1, v=1. At t=0 A ties, at t=1 B ties.
        col = self.index[0, 0, 1]
        self.assertTrue(self.table[0b01_10_01_01_01_01, col])
        # u=-2, w=2, v=1. At t=2 both values vanish.
        col = self.index[1, 2, 3]
        self.assertTrue(self.table[0b01_10_01_01_00_01, col])
        # The sum u+w cannot be nonpositive at +1 and positive at +2.
        self.assertFalse(self.table[0b01_10_00_01_11_01, col])

    def test_extremal_times_and_constant_signs(self):
        col = self.index[3, 2, 1]
        # u=3, w=-2, v=1. Only -3 changes either sign.
        self.assertTrue(self.table[0b10_10_10_01_10_10, col])
        # u=-2, w=3, v=1. Only +3 changes either sign.
        self.assertTrue(self.table[0b01_01_10_01_01_01, col])
        for code in (0x000, 0x555, 0xAAA, 0xFFF):
            self.assertTrue(self.table[code].all())

    def test_incompatible_reports_and_repeated_times(self):
        col = self.index[0, 0, 1]
        self.assertFalse(self.table[0b00_11_00_00_00_00, col])
        self.assertFalse(self.table[0b01_10_00_01_01_01, col])
        col = self.index[1, 2, 3]
        # A positive only at the interior time +1 cannot be linear.
        self.assertFalse(self.table[0b00_00_10_00_00_00, col])
        col = self.index[2, 1, 2]
        self.assertFalse(self.table[0b01_10_01_01_01_01, col])

    def test_exchange_reports_and_exchange_read_pairs(self):
        patterns = np.arange(4096)
        # (u,w,v) -> (w,u,-v) swaps A and B within every reading.
        exchanged = ((patterns & 0xAAA) >> 1) | ((patterns & 0x555) << 1)
        np.testing.assert_array_equal(self.table[exchanged], self.table)
        pairs = (patterns & 0xF00) | ((patterns & 0xF0) >> 4) | ((patterns & 0xF) << 4)
        for (i, j, k), col in self.index.items():
            np.testing.assert_array_equal(
                self.table[pairs, self.index[j, i, k]], self.table[:, col]
            )
