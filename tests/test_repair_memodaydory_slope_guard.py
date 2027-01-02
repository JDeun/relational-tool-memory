"""Exact synthetic enumeration of all sign replacements and whole-group deletion."""

import unittest

import numpy as np
from rtm_repair_memodaydory_slope_guard import bounds, select


def _enumerate(example):
    # All sums and products use Python integers. Rebuild each edited total
    # from its seven untouched scenarios and the replacement scenario.
    rows = example.tolist()
    columns = range(example.shape[-1])
    original = [sum(bit[d] for group in rows for bit in group) for d in columns]
    minima = []
    for i, group in enumerate(rows):
        retained = rows[:i] + rows[i + 1 :]
        deleted = [sum(bit[d] for r in retained for bit in r) for d in columns]
        variants = [deleted]
        for mask in range(16):
            edited = deleted.copy()
            for j, bit in enumerate(group):
                sign = -1 if (mask >> j) & 1 else 1
                for d in columns:
                    edited[d] += sign * bit[d]
            variants.append(edited)
        minima.append(min(sum(original[d] * v[d] for d in columns) for v in variants))
    return original, minima


class SlopeGuardTest(unittest.TestCase):
    def test_random_against_all_seventeen_variants(self):
        rng = np.random.default_rng(51301)
        for width in (1, 2, 11, 64):
            x = rng.integers(-10_000, 10_001, size=(7, 8, 4, width), dtype=np.int64)
            x = x[..., ::-1]
            x.flags.writeable = False
            total, lower = bounds(x)
            chosen = select(lower)
            self.assertEqual(total.shape, (7, width))
            self.assertEqual(lower.shape, (7, 8))
            self.assertEqual(chosen.shape, (7,))
            for result in (total, lower, chosen):
                self.assertEqual(result.dtype, np.int64)
            for i, example in enumerate(x):
                original, minima = _enumerate(example)
                np.testing.assert_array_equal(total[i], original)
                np.testing.assert_array_equal(lower[i], minima)
                self.assertEqual(
                    chosen[i], -1 if min(minima) > 0 else minima.index(min(minima))
                )

    def test_extremes_are_safe(self):
        x = np.full((2, 8, 4, 64), 10_000, np.int64)
        x[1] *= -1
        total, lower = bounds(x)
        np.testing.assert_array_equal(total[0], 320_000)
        np.testing.assert_array_equal(total[1], -320_000)
        np.testing.assert_array_equal(lower, 64 * 320_000 * 240_000)
        np.testing.assert_array_equal(select(lower), [-1, -1])

    def test_zero_cancellation_and_partial_flip(self):
        x = np.zeros((4, 8, 4, 1), np.int64)
        x[1, 0, :, 0] = [7, -3, 2, -6]
        x[2, 5, :, 0] = [4, -3, 0, 0]
        x[3, 2, 0, 0] = x[3, 4, 1, 0] = 5
        total, lower = bounds(x)
        np.testing.assert_array_equal(total[:, 0], [0, 0, 1, 10])
        np.testing.assert_array_equal(lower[:2], 0)
        self.assertEqual(lower[2, 5], -7)
        np.testing.assert_array_equal(lower[3, [2, 4]], 0)
        np.testing.assert_array_equal(select(lower), [0, 0, 5, 2])

    def test_strict_sign_and_first_tie(self):
        lower = np.ones((4, 8), dtype=np.int64)
        lower[1, 7] = 0
        lower[2, 2] = lower[2, 4] = np.iinfo(np.int64).min
        lower[3, 0] = -1
        lower[3, 6] = -2
        np.testing.assert_array_equal(select(lower), [-1, 7, 2, 6])

    def test_bad_shapes_dtypes_and_overflow(self):
        x = np.zeros((1, 8, 4, 2), dtype=np.int64)
        for bad in (
            None,
            x.tolist(),
            x.astype(float),
            x.astype(np.int32),
            x[0],
            x[:0],
            x[:, :7],
            x[:, :, :3],
            x[..., :0],
            np.zeros((1, 8, 4, 65), np.int64),
        ):
            with self.assertRaises(ValueError):
                bounds(bad)
        for n in (10_001, -10_001, np.iinfo(np.int64).min, np.iinfo(np.int64).max):
            x[0, 0, 0, 0] = n
            with self.assertRaises(ValueError):
                bounds(x)
        lower = np.zeros((2, 8), dtype=np.int64)
        for bad in (
            None,
            lower[0],
            lower[:0],
            lower[:, :7],
            lower.astype(float),
            lower.astype(np.int32),
        ):
            with self.assertRaises(ValueError):
                select(bad)


if __name__ == "__main__":
    unittest.main()
