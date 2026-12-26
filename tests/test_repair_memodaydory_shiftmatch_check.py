"""Hand-computed offset intervals, incompatible signs and fixed controls."""

import unittest

import numpy as np
from rtm_repair_memodaydory_shiftmatch_check import verify


def example():
    # The first two desired intervals (1,2] and (-1,0] are disjoint. The
    # next two pairs are individually impossible. The last is disabled.
    base = np.array([[-1, -2], [1, 0], [-0.5, -0.5], [0.5, -0.25], [1, -1]], np.float32)
    target = np.array([[True, False]] * 3 + [[False, True]] * 2)
    enable = np.array([True, True, True, True, False])
    summary = {
        "minimum": 5,
        "pairwise": 4,
        "off": 2,
        "order": 2,
        "small": 6,
        "large": 6,
        "unchanged": 6,
    }
    return [base, target, enable, summary]


class ShiftMatchCheck(unittest.TestCase):
    def test_conflicting_intervals_and_direction(self):
        base, target, enable, result = example()
        self.assertIs(verify(base, target, enable, result), True)
        self.assertTrue(
            verify(base[::-1, ::-1], target[::-1, ::-1], enable[::-1], result)
        )

    def test_fixed_fp32_thresholds(self):
        for value in (0.4, 0.8):
            exact = np.float32(-value)
            base = np.array([[np.nextafter(exact, np.float32(0)), exact]], np.float32)
            result = {
                "minimum": 0,
                "pairwise": 0,
                "order": 0,
                "off": 0,
                "small": int(value == 0.8),
                "large": int(value == 0.4),
                "unchanged": 1,
            }
            self.assertTrue(
                verify(base, np.array([[True, False]]), np.array([True]), result)
            )

    def test_disjoint_at_signed_zero_and_positive_tail(self):
        tiny = np.finfo(np.float32).smallest_subnormal
        base = np.array([[0, -tiny], [tiny, -0.0]], np.float32)
        target = np.array([[True, False], [True, False]])
        expected = {
            "minimum": 1,
            "pairwise": 0,
            "order": 0,
            "off": 0,
            "small": 2,
            "large": 2,
            "unchanged": 1,
        }
        self.assertTrue(verify(base, target, np.array([True, True]), expected))
        # No finite FP32 threshold exceeds max_float32. A real offset can.
        base.fill(-np.finfo(np.float32).max)
        target.fill(True)
        expected.update(minimum=0, small=4, large=4, unchanged=4)
        self.assertTrue(verify(base, target, np.array([True, True]), expected))

    def test_all_disabled(self):
        base = np.array([[0, -0.0], [-2, 1]], np.float32)
        target = np.array([[True, False], [True, True]])
        result = {
            "minimum": 2,
            "pairwise": 2,
            "off": 2,
            "order": 0,
            "small": 2,
            "large": 2,
            "unchanged": 2,
        }
        self.assertTrue(verify(base, target, np.array([False, False]), result))

    def test_bad_arrays_and_fields(self):
        base, target, enable, result = example()
        for i, value in enumerate((base, target, enable)):
            for bad in (value.tolist(), value[:-1], value.astype(np.int32)):
                data = example()
                data[i] = bad
                with self.subTest(index=i), self.assertRaises(ValueError):
                    verify(*data)
        for invalid in (np.nan, np.inf, -np.inf):
            bad = base.copy()
            bad[-1, 1] = invalid
            with self.assertRaises(ValueError):
                verify(bad, target, enable, result)
        with self.assertRaises(ValueError):
            verify(base[:0], target[:0], enable[:0], result)
        for k, value in result.items():
            for bad in (True, value + 1, float(value), None):
                with self.subTest(field=k), self.assertRaises(ValueError):
                    verify(base, target, enable, {**result, k: bad})
            missing = result.copy()
            del missing[k]
            with self.assertRaises(ValueError):
                verify(base, target, enable, missing)
