import unittest

import numpy as np
from rtm_repair_memogatebound_policy import partition


class PartitionTests(unittest.TestCase):
    def test_collapse_and_swap(self):
        runs = np.zeros((3, 3, 3), int)
        runs[0, 0, 1] = runs[1, :2, 1] = 4
        actual = partition(runs)
        np.testing.assert_array_equal(actual[0], [[[0, 0], [2, 2]], [[0, 1], [0, 1]]])
        np.testing.assert_array_equal(actual[1], [[[0, 1], [2, 3]]] * 2)
        np.testing.assert_array_equal(actual[2], 0)
        runs[:, 2, 2] = 27
        np.testing.assert_array_equal(partition(runs), actual)

    def test_missing_slot(self):
        with self.assertRaises(ValueError):
            partition(np.zeros((3, 2, 3)))
