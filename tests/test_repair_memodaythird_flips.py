"""Sanity checks for distinguishing net gain from the number of changes."""

import unittest

import numpy as np
from rtm_repair_memodaythird_flips import changes


class ChangeCounts(unittest.TestCase):
    def test_partition(self):
        x = np.zeros((2, 3, 6, 4), dtype=np.int8)
        x[..., 0] = [0, 1, 1, 0, 1, 0]
        x[..., 3] = [1, 0, 2, 0, 1, 0]
        mask = np.arange(6) < 4
        y = np.zeros(6, dtype=np.int8)
        np.testing.assert_array_equal(changes(x, y, mask), np.ones((2, 3, 3)))
        x[0, 0, 4, 3] = 2
        with self.assertRaises(AssertionError):
            changes(x, y, mask)
