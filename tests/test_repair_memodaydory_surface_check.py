"""Small synthetic examples for the independent observable-key audit."""

import unittest

import numpy as np
from rtm_repair_memodaydory_surface_check import (
    _check_counts,
    _groups,
    _pooled,
    _schedules,
    verify,
)


class SurfaceCheck(unittest.TestCase):
    def test_balance_and_order(self):
        rows = _schedules()
        self.assertEqual(len(rows), 216)
        self.assertEqual(rows, sorted(rows))
        self.assertEqual(len(set(map(tuple, rows))), 216)
        for row in rows:
            self.assertEqual([row.count(i) for i in range(3)], [4, 2, 2])
            self.assertEqual(row[:4].count(0), 2)
            self.assertEqual(row[4:].count(0), 2)

    def test_masked_truth_counts(self):
        answer, conflict, full_answer, full_conflict = _groups([0] * 8)
        self.assertEqual(answer[0, 1, True], [2, 2])
        self.assertEqual(conflict[0, False], [4, 0])
        self.assertEqual(full_answer[1, 0, 0, True, False], [2, 2])
        self.assertEqual(full_conflict[1, 0, False, True], [0, 4])
        for table, n in zip(
            (answer, conflict, full_answer, full_conflict),
            (32, 16, 32, 16),
            strict=True,
        ):
            self.assertEqual(sum(map(sum, table.values())), n)

    def test_opposite_majorities_share_a_decision(self):
        first = {"common": [0, 3], "left": [2, 1]}
        second = {"common": [2, 0], "right": [1, 1]}
        self.assertEqual(_pooled(first, second), 6)
        self.assertEqual(_pooled(second, first), 6)
        self.assertEqual(_pooled(first, first), 10)

    def test_ordered_grid_on_two_toy_markers(self):
        rows = [[0] * 8, [1] * 8]
        one = np.array([[16, 16, 16, 16], [16, 8, 16, 8]], np.int64)
        two = np.array(
            [
                [[32, 32, 32, 32], [32, 24, 32, 24]],
                [[32, 24, 32, 24], [32, 16, 32, 16]],
            ],
            np.int64,
        )
        _check_counts(rows, one, two)
        for i, j in ((0, 1), (1, 0), (1, 1)):
            corrupt = two.copy()
            corrupt[i, j, 2] += 1
            with self.assertRaises(ValueError):
                _check_counts(rows, one, corrupt)
        with self.assertRaises(ValueError):
            _check_counts(rows, one + 1, two)

    def test_reject_format_and_reordering_before_scoring(self):
        markers = np.array(_schedules(), np.int64)
        one = np.zeros((216, 4), np.int64)
        two = np.zeros((216, 216, 4), np.int64)
        for args in (
            (markers[::-1], one, two),
            (markers.tolist(), one, two),
            (markers.astype(np.float64), one, two),
            (markers, one.astype(np.int32), two),
            (markers, one, two.astype(np.uint64)),
            (markers[:-1], one, two),
            (markers, one[:, :3], two),
            (markers, one, two[:, :-1]),
        ):
            with self.assertRaises(ValueError):
                verify(*args)
