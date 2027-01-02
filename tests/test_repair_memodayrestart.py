"""Restart stratification and process-wise timing denominators."""

import unittest

import numpy as np
from rtm_repair_memodayrestart_measure import ordering, read
from rtm_repair_memodayrestart_score import evaluate


class Restart(unittest.TestCase):
    def test_balanced(self):
        index, mode = ordering()
        np.testing.assert_array_equal(np.sort(index.ravel()), np.arange(128))
        np.testing.assert_array_equal(mode.sum(0), 16)
        np.testing.assert_array_equal(mode.sum(1), 2)

    def test_first_only(self):
        prep = np.full((32, 4, 3, 2), 30000, np.int64)
        prep[:16, 0, 2] = 10000000
        prep[:, :, 1] = 6000000
        query = np.full((32, 4, 6, 5, 4), 30000, np.int64)
        s = evaluate({"prep": prep, "cpu": query, "wall": query})
        self.assertTrue(s["repeat"])
        np.testing.assert_array_equal(s["budget"], [False, True])
        np.testing.assert_allclose(s["cost"][1, :, 0], [31, 31, 231, 32])

    def test_record(self):
        self.assertTrue(read(9422)["same"])
