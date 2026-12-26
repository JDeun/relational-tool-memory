"""Toy marker examples only."""

import unittest

import numpy as np
from rtm_repair_memodaydory_crossmark_check import _decode, _summarize, verify


class CrossmarkCheck(unittest.TestCase):
    def test_duplicate_rows_keep_nominal_interventions(self):
        toy = (0, 0, 0, 0, 0, 1, 0, 1, 0)
        self.assertEqual([_decode(i, toy) for i in range(4)], [0, 1, 2, 3])

    def test_reverse_reference_and_invalid_columns(self):
        # Code two has the second marker as its original side.
        row = (2, 1, 3, 2, 2, 1, 1, 1, 1)
        self.assertEqual(_decode(95, row), 0)
        self.assertEqual(_decode(94, (2, 1, 3, 2, 1, 1, 1, 1, 1)), 1)
        self.assertEqual(_decode(93, (2, 1, 3, 1, 2, 1, 1, 1, 1)), 2)
        for k in range(9):
            changed = list(row)
            changed[k] ^= 1
            with self.assertRaises(ValueError):
                _decode(95, changed)

    def test_observable_markers_only(self):
        left = (0, 0, 0, 1, 1, 1, 1, 1, 0)
        right = (1, 0, 1, 2, 1, 1, 1, 0, 1)
        self.assertEqual(_summarize([left, right]), [4, 2, 4, 2, 4, 2])
        edit = (1, 0, 1, 1, 2, 1, 1, 0, 1)
        self.assertEqual(_summarize([left, edit]), [4, 2, 2, 4, 4, 2])
        hidden = (3, 0, 3, 1, 1, 1, 1, 0, 1)
        self.assertEqual(_summarize([left, hidden]), [4, 2, 2, 2, 2, 2])
        invariant = (4, 0, 0, 1, 1, 1, 1, 0, 0)
        self.assertEqual(_summarize([left, invariant]), [4, 2, 3, 3, 3, 1])

    def test_reject_malformed_rows(self):
        empty = np.zeros((256, 9), dtype=np.int64)
        for bad in (None, [], empty[:128], empty[:, :8], empty.astype(float), empty):
            with self.assertRaises(ValueError):
                verify(bad)
