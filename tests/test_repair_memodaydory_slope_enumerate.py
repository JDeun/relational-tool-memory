"""Standalone integer examples for the single-situation enumeration."""

import unittest

import numpy as np
from rtm_repair_memodaydory_slope_enumerate import brute


def scalar(case):
    """Rebuild each alternative from all 32 original rows in Python integers."""
    rows = case.tolist()
    width = case.shape[-1]

    def build(target, mask):
        result = [0] * width
        for i, group in enumerate(rows):
            for k, vec in enumerate(group):
                if i == target and mask == 16:
                    continue
                sign = -1 if i == target and (mask >> k) & 1 else 1
                for col, value in enumerate(vec):
                    result[col] += sign * value
        return result

    original = build(-1, 0)
    lower = []
    safe = [True] * 8
    for j in range(8):
        scores = []
        for choice in range(17):
            after = build(j, choice)
            score = sum(a * b for a, b in zip(original, after, strict=True))
            scores.append(score)
            if score <= 0:
                for checked in range(8):
                    if checked != j:
                        safe[checked] = False
        lower.append(min(scores))
    return original, lower, safe


class Enumerate(unittest.TestCase):
    def test_zero_tie_single_and_multiple_risks(self):
        x = np.zeros((5, 8, 4, 1), np.int64)
        x[1, 3, 0, 0] = 6
        x[2, :2, 0, 0] = 2
        x[3, :3, 0, 0] = 2
        # A canceling pair contributes zero to the original total but a
        # partial label reversal in that situation can dominate the sum.
        x[4, :3, 0, 0] = 1
        x[4, 7, :2, 0] = [5, -5]
        total, lower, safe = brute(x)
        self.assertEqual(total.dtype, np.int64)
        self.assertEqual(lower.dtype, np.int64)
        self.assertEqual(safe.dtype, bool)
        self.assertEqual(total.tolist(), [[0], [6], [4], [6], [3]])
        self.assertEqual(lower[0].tolist(), [0] * 8)
        self.assertEqual(lower[1, 3], -36)
        self.assertEqual(lower[2, :2].tolist(), [0, 0])
        self.assertEqual(lower[4, 7], -21)
        self.assertEqual(np.flatnonzero(safe[1]).tolist(), [3])
        self.assertEqual(np.flatnonzero(safe[4]).tolist(), [7])
        self.assertFalse(safe[[0, 2]].any())
        self.assertTrue(safe[3].all())

    def test_scalar_reconstruction_and_strides(self):
        rng = np.random.default_rng(112)
        x = rng.integers(-10000, 10001, (9, 8, 4, 14), dtype=np.int64)[..., ::2]
        before = x.copy()
        result = brute(x)
        for i, case in enumerate(x):
            for expected, actual in zip(scalar(case), result, strict=True):
                np.testing.assert_array_equal(actual[i], expected)
        np.testing.assert_array_equal(x, before)

    def test_maximum_range(self):
        x = np.full((2, 8, 4, 64), 10000, np.int64)
        x[1] *= -1
        total, lower, safe = brute(x)
        self.assertTrue((total[0] == 320000).all() and (total[1] == -320000).all())
        self.assertTrue((lower == 64 * 320000 * 240000).all())
        self.assertTrue(safe.all())

    def test_malformed(self):
        x = np.ones((1, 8, 4, 65), np.int64)
        for bad in (
            x,
            x[..., :0],
            x[:0, ..., :3],
            x[:, :7, :, :2],
            x[:, :, :3, :2],
            x[..., 0],
            x[..., :3].astype(np.int32),
            x[..., :3].tolist(),
        ):
            with self.assertRaises(ValueError):
                brute(bad)
        for v in (10001, -10001, np.iinfo(np.int64).min):
            x[0, 0, 0, 0] = v
            with self.assertRaises(ValueError):
                brute(x[..., :3])
