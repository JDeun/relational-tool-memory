import unittest

import numpy as np
from rtm_revive_stream import (
    kinds,
    likelihood,
    packed,
    pair,
    retained,
    seen,
    truth,
    unpacked,
)


class Snapshots(unittest.TestCase):
    def test_ambiguity(self):
        h = np.tile(np.array([0, 0, 0, 15])[None, :, None], (4, 1, 4))
        y = np.array([[15] * 4, [0] * 4, [6] * 4, [0, 1, 2, 3]])
        self.assertEqual(kinds(h, y), ["stay", "return", "partial", "novel"])
        np.testing.assert_array_equal(
            likelihood(h, y)[:, 4], [1 / 16, 1 / 16, 1 / 16, 0]
        )

    def test_pack(self):
        a = np.arange(16).reshape(1, 4, 4)
        self.assertEqual(packed(a).nbytes, 8)
        np.testing.assert_array_equal(unpacked(packed(a)), a)
        with self.assertRaises(ValueError):
            packed(a + 1)

    def test_time_and_endpoint(self):
        a = np.arange(48).reshape(2, 6, 4) % 16
        h, y = seen(a)
        np.testing.assert_array_equal(h[3], a[1, 1:5])
        np.testing.assert_array_equal(truth(y), pair(y))
        np.testing.assert_array_equal(h[1, -1], y[0])
        for value in [True, False]:
            before = retained(h, y, 2, 2, value)
            np.testing.assert_array_equal(before[:, -1], h[:, -1])
            y[1::2] ^= 15
            np.testing.assert_array_equal(before, retained(h, y, 2, 2, value))

    def test_count_masks(self):
        h = np.zeros((1, 4, 4), int)
        np.testing.assert_array_equal(likelihood(h, h[:, 0])[0, :7], np.ones(7))
