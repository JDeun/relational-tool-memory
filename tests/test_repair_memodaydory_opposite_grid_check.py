"""Exercise isolated rounding and exchange checks with tiny synthetic examples."""

import math
import unittest

import numpy as np
import rtm_repair_memodaydory_opposite_grid_check as check


def toy():
    pair = np.array([[-1, -1, 0], [3, 1, 2]], dtype=np.int64)
    scores = np.empty((3, 3, 2), dtype=np.float32)
    for direction, step in enumerate((0, 1, -1)):
        for source, (i, b, c) in enumerate(pair.tolist()):
            offset = (step if source == 0 else -step) / 64
            x, y = i / 64 + offset, b + offset
            scores[:, direction, source] = (
                x,
                x / math.sqrt((x * x + y * y + c * c) / 3 + 2**-10),
                x + y * y - 1,
            )
    return pair, scores


class ExactCell(unittest.TestCase):
    def test_binade_boundary_and_midpoint_ties(self):
        one = 0x3F800000
        for word, num, den, expected in (
            (one, 2**25 - 1, 2**25, True),
            (one - 1, 2**25 - 1, 2**25, False),
            (one, 2**24 + 1, 2**24, True),
            (one + 1, 2**24 + 1, 2**24, False),
            (one + 1, 2**24 + 3, 2**24, False),
            (one + 2, 2**24 + 3, 2**24, True),
        ):
            for sign in (1, -1):
                signed = word | (0x80000000 if sign < 0 else 0)
                self.assertEqual(check._matches(signed, sign * num, den), expected)
                self.assertEqual(
                    check._matches(signed, sign * num**2, den**2, squared=True),
                    expected,
                )

    def test_sign_zero_nonfinite_and_subnormal(self):
        self.assertTrue(check._matches(0, 0, 1))
        self.assertFalse(check._matches(0x80000000, 0, 1, squared=True))
        self.assertTrue(check._matches(1, 1, 1 << 149))
        self.assertFalse(check._matches(0, 1, 1 << 149))
        self.assertFalse(check._matches(0xBF800000, 1, 1, squared=True))
        for invalid in (0x7F800000, 0x7FC00000, 0xFF800000):
            self.assertFalse(check._matches(invalid, 1, 1))

    def test_single_pair_and_corruption(self):
        pair, scores = toy()
        words = scores.view(np.uint32)
        index = 8 * 28 + 27
        check._check_pair(index, pair, words)
        with self.assertRaises(ValueError):
            check._check_pair(index + 1, pair, words)
        for axis in range(3):
            bad = words.copy()
            bad[axis, 2, 1] ^= 1
            with self.assertRaises(AssertionError):
                check._check_pair(index, pair, bad)
        bad = words.copy()
        bad[1, 1, 0] = 0x80000000
        with self.assertRaises(AssertionError):
            check._check_pair(index, pair, bad)

    def test_swap_reverses_orientation(self):
        pair, scores = toy()
        words = scores.view(np.uint32)
        swapped = words[:, (0, 2, 1), ::-1]
        check._check_pair(27 * 28 + 8, pair[::-1], swapped)
        check._check_swap(words, swapped)
        with self.assertRaises(AssertionError):
            check._check_swap(words, words[:, :, ::-1])

    def test_incomplete_batch_rejected(self):
        pair, scores = toy()
        with self.assertRaises(ValueError):
            check.verify(pair[None], scores[:, None])
