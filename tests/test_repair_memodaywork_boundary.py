"""Synthetic byte boundaries for first-use-only cache execution."""

import unittest

import numpy as np
from rtm_repair_memodaywork_boundary import check_boundary


def _trace(*batches):
    return [np.array(row, dtype=np.int64) for row in batches]


class TestCacheBoundary(unittest.TestCase):
    def test_utf8_and_inactive_slots(self):
        lines = ["배송", "other", "C", "unused" * 200]
        batches = _trace([], [0], [1], [], [0], [2], [])
        # 18 and 17 bytes, including one eight-byte identifier apiece.
        result = check_boundary(batches, lines, np.int64(4), np.int64(35))
        self.assertEqual(result.dtype, np.int64)
        np.testing.assert_array_equal(result, [3, 4])
        with self.assertRaisesRegex(AssertionError, "still requires"):
            check_boundary(batches, lines, 4, 34)
        with self.assertRaisesRegex(AssertionError, "One byte less"):
            check_boundary(batches, lines, 4, 36)

    def test_touch_later_hit_before_earlier_miss(self):
        # In [2, 0], a sequential insert of 2 would wrongly evict 0. The
        # actual cache touches 0 first and can evict 1 without a repeat miss.
        batches = _trace([0, 1], [2, 0])
        np.testing.assert_array_equal(check_boundary(batches, ["x"] * 3, 5, 28), [3, 4])

    def test_first_appearance_can_evict_an_unused_entry(self):
        lines = ["a"] * 256
        batches = _trace([255], [0, 2, 1], [3], [])
        # A cache need not hold the entire batch to avoid recomputing entries.
        np.testing.assert_array_equal(check_boundary(batches, lines, 1, 10), [5, -1])

    def test_one_oversized_row_is_not_a_repeat_miss(self):
        lines = ["x", "약속"]
        batches = _trace([0], [0], [1], [1])
        np.testing.assert_array_equal(check_boundary(batches, lines, 0, 14), [2, -1])
        with self.assertRaises(ValueError):
            check_boundary(batches, lines, 0, 13)

    def test_multiple_extra_misses(self):
        batches = _trace([0, 1], [0, 1], [0, 1], [0, 1])
        np.testing.assert_array_equal(
            check_boundary(batches, ["a", "b"], 1, 20), [2, 5]
        )

    def test_invalid_arguments(self):
        b, lines = _trace([0]), ["a"]
        for batches in (
            [],
            _trace([], []),
            _trace([0, 0]),
            _trace([-1]),
            _trace([1]),
            [np.array([0.0])],
            [np.array([[0]])],
        ):
            with self.assertRaises(ValueError):
                check_boundary(batches, lines, 1, 10)
        with self.assertRaises(ValueError):
            check_boundary(_trace([256]), ["x"] * 257, 1, 10)
        for w, limit in (
            (True, 10),
            (-1, 10),
            (1.0, 10),
            (1, False),
            (1, 0),
            (1, 10.0),
        ):
            with self.assertRaises(ValueError):
                check_boundary(b, lines, w, limit)
        for invalid in ("x", [1], [["x"]]):
            with self.assertRaises(ValueError):
                check_boundary(b, invalid, 1, 10)
