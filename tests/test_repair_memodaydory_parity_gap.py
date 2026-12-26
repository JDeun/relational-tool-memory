"""Rational breakpoint tests for the mean-preserving contrast bound."""

import unittest
from fractions import Fraction
from itertools import pairwise

import numpy as np
from rtm_repair_memodaydory_parity_gap import possible


def reference(row):
    a, b = map(Fraction, row.tolist())
    mean, half = (a + b) / 2, (a - b) / 2
    knots = {Fraction(0)}
    for slope in (half, -half):
        if slope and -mean / slope >= 0:
            knots.add(-mean / slope)
    ordered = sorted(knots)
    samples = knots | {ordered[-1] + 1}
    samples.update((x + y) / 2 for x, y in pairwise(ordered))
    result = [False] * 4
    for scale in samples:
        left, right = mean + scale * half, mean - scale * half
        result[2 * int(left > 0) + int(right > 0)] = True
    return result


class ParityGap(unittest.TestCase):
    def test_equal_zero_and_cancelled_scores(self):
        rows = np.array(
            [[0, -0.0], [2, 2], [-1, -1], [2, -2], [0, 3], [-3, 0]], np.float32
        )
        flags = possible(rows)
        self.assertEqual(flags.dtype, np.bool_)
        self.assertEqual(flags.shape, (6, 4))
        self.assertEqual(
            [np.flatnonzero(r).tolist() for r in flags],
            [[0], [3], [0], [0, 2], [1, 3], [0, 1]],
        )

    def test_subnormals_and_extremes(self):
        big = np.finfo(np.float32).max
        tiny = np.finfo(np.float32).smallest_subnormal
        small_big = np.nextafter(big, np.float32(0))
        values = [-big, -small_big, -tiny, -0.0, 0.0, tiny, small_big, big]
        rows = np.array([(x, y) for x in values for y in values], np.float32)
        with np.errstate(all="raise"):
            flags = possible(rows)
        np.testing.assert_array_equal(flags, [reference(row) for row in rows])

    def test_random_finite_bit_patterns_and_swaps(self):
        rng = np.random.default_rng(671)
        bits = rng.integers(0, 2**32, size=(512, 2), dtype=np.uint32)
        rows = bits.view(np.float32)
        rows = rows[np.isfinite(rows).all(axis=1)]
        rows[::7, 1] = rows[::7, 0]
        rows[1::7, 1] = -rows[1::7, 0]
        before = rows.copy()
        flags = possible(rows)
        np.testing.assert_array_equal(flags, [reference(row) for row in rows])
        np.testing.assert_array_equal(
            possible(rows[::-1, ::-1]), flags[::-1][:, [0, 2, 1, 3]]
        )
        np.testing.assert_array_equal(
            flags.sum(axis=1), 1 + (rows[:, 0] != rows[:, 1]).astype(int)
        )
        self.assertEqual(before.tobytes(), rows.tobytes())

    def test_malformed(self):
        row = np.ones((1, 2), np.float32)
        for bad in (
            None,
            row.tolist(),
            row[0],
            row[:0],
            row[:, :1],
            row.astype(float),
            row[:, None],
        ):
            with self.assertRaises(ValueError):
                possible(bad)
        for invalid in (np.nan, np.inf, -np.inf):
            row[0, 1] = invalid
            with self.assertRaises(ValueError):
                possible(row)
