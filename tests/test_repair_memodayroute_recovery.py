"""Keep source-switch timing distinct from delivery-regime changes."""

import unittest

import numpy as np
from rtm_repair_memodayroute_recovery import phases, summarize


class Recovery(unittest.TestCase):
    def test_revisits(self):
        flips = np.array([[1, 0, 0, 0, 0, 1, 1], [0, 0, 0, 1, 0, 0, 0]], dtype=bool)
        np.testing.assert_array_equal(
            phases(flips), [[0, 1, 2, 2, 2, 3, 1, 1], [0, 0, 0, 0, 1, 2, 2, 2]]
        )

    def test_counts_observed_rows_once(self):
        changes = np.array([[True, False], [False, False]])
        selected = np.zeros(24, dtype=bool)
        selected[[0, 4, 8, 15, 19, 23]] = True
        stale = np.zeros((3, 24), dtype=bool)
        stale[0, 4] = True
        chosen = np.zeros((3, 2, 3, 24), dtype=int)
        chosen[0, 1, :, 4] = 1
        out = summarize(changes, selected, stale, chosen, np.zeros(24, dtype=int))
        self.assertEqual([row[0] for row in out], [4, 1, 1, 0])
        np.testing.assert_array_equal(out[1][1], [0, 1, 1])
        np.testing.assert_array_equal(out[1][2], [[3, 0], [3, 3], [3, 3]])
        selected[2] = True
        with self.assertRaises(ValueError):
            summarize(changes, selected, stale, chosen, np.zeros(24, dtype=int))
