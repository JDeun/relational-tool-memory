"""Synthetic examples for the held-out, single-source sign enumeration."""

import unittest

import numpy as np
from rtm_repair_memodaydory_slope_sign_enum import exhaustive


def sample(held=7):
    codes = np.arange(8, dtype=np.uint8)
    codes[held] = 16
    return np.zeros((8, 4, 2, 3), np.float64), codes, held


class SignEnumeration(unittest.TestCase):
    def test_deletion_is_strictly_worse(self):
        gains, codes, held = sample(3)
        gains[:, :, 0] = [1, 2, 3]
        gains[:, :, 1] = [4, 5, 6]
        codes.fill(15)
        codes[held] = 16
        observed = exhaustive(gains, codes, held)
        expected = np.tile([96, 120, 144], (8, 1))
        expected[held] = 0
        self.assertEqual(observed.dtype, np.float64)
        np.testing.assert_array_equal(observed, expected)
        gains[held].fill(-np.finfo(float).max)
        np.testing.assert_array_equal(exhaustive(gains, codes, held), expected)

    def test_bit_order_and_mixed_choices(self):
        gains, codes, held = sample(4)
        codes[2] = 9
        gains[2, :, 0] = [[-2, 1, 1], [1, -3, 2], [-4, 1, 3], [1, -5, 4]]
        gains[2, :, 1] = [[1, -6, 4], [-7, 1, 3], [1, -8, 2], [-9, 1, 1]]
        result = exhaustive(gains, codes, held)
        np.testing.assert_array_equal(result[held], [0, 0, 0])
        np.testing.assert_array_equal(result[2], [-22, -22, 0])
        # Sources other than 2 retain its bit choices in least-significant order.
        np.testing.assert_array_equal(result[0], [-11, -7, 10])
        codes[2] = 1
        np.testing.assert_array_equal(exhaustive(gains, codes, held)[0], [-1, -13, 13])

    def test_per_source_cancellation_and_intermediate_overflow(self):
        gains, codes, held = sample()
        gains[0, 0] = 1e20
        gains[0, 1] = [1, -2, 0.125]
        gains[1, 0] = -1e20
        np.testing.assert_array_equal(exhaustive(gains, codes, held)[2], [1, -2, 0.125])
        gains[0, 0] = 1e308
        gains[0, 2] = 1e308
        gains[1, 0] = -1e308
        gains[1, 2] = -1e308
        # Balance the two huge signs within each group so no deletion overflows.
        gains[0, 3] = -1e308
        gains[1, 1] = 1e308
        np.testing.assert_array_equal(exhaustive(gains, codes, held)[2], [1, -2, 0.125])

    def test_independent_integer_minima(self):
        rng = np.random.default_rng(328)
        for held in range(8):
            gains = rng.integers(-100, 101, (8, 4, 2, 3)).astype(np.float64)
            codes = rng.integers(0, 16, 8, dtype=np.uint8)
            codes[held] = 16
            bits = (codes[:, None] >> np.arange(4)) & 1
            current = gains[np.arange(8)[:, None], np.arange(4), bits].sum(1)
            current[held] = 0
            # For a separable dot sum we can minimize each bit independently.
            expected = current.sum(0) - current + np.minimum(gains.min(2).sum(1), 0)
            expected[held] = 0
            np.testing.assert_array_equal(exhaustive(gains, codes, held), expected)

    def test_reject_malformed(self):
        gains, codes, held = sample()
        for x in (gains.astype(np.float32), gains[..., :2], gains[:-1], gains + np.nan):
            with self.assertRaises(ValueError):
                exhaustive(x, codes, held)
        for c in (codes.astype(np.int64), codes[:-1], codes[::-1], codes + 1):
            with self.assertRaises(ValueError):
                exhaustive(gains, c, held)
        for h in (-1, 8, 7.0, True, None):
            with self.assertRaises(ValueError):
                exhaustive(gains, codes, h)
        codes[1] = 16
        with self.assertRaises(ValueError):
            exhaustive(gains, codes, held)
