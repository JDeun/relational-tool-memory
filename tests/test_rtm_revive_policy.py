"""Exact small decisions under specified component priors."""

import unittest

import numpy as np
from rtm_revive_policy import plan


class PolicyTests(unittest.TestCase):
    def test_all_fresh_including_block_boundary(self):
        h = np.zeros((257, 4, 4), dtype=np.uint8)
        p = np.zeros((257, 8))
        p[:, 7] = 1.0
        u, a, d, b = plan(h, p)
        np.testing.assert_allclose(
            u, np.tile([1 / 16, 1 / 16, 1 / 256, 1 / 256], (257, 1))
        )
        np.testing.assert_array_equal(a, 0)
        np.testing.assert_array_equal(b, 0)
        for i in (0, 255, 256):
            np.testing.assert_array_equal(d[i, 0], 16 * np.arange(16))
            np.testing.assert_array_equal(d[i, 1], np.arange(16))
            np.testing.assert_array_equal(d[i, 2:], 0)

    def test_shared_mask_across_targets(self):
        h = np.zeros((1, 4, 4), dtype=int)
        h[0, 2] = [15, 0, 15, 0]
        h[0, 3] = [0, 15, 15, 0]
        p = np.array([[0, 0, 0, 0, 0.5, 0, 0, 0.5]])
        u, a, d, b = plan(h, p)
        np.testing.assert_allclose(u[0], [0.5 + 1 / 32] * 2 + [1 / 32 + 1 / 512] * 2)
        self.assertEqual(a[0], 0)
        self.assertEqual(b[0], 15)
        for m in range(16):
            self.assertEqual(d[0, 0, m], 16 * m + 15 - m)
            self.assertEqual(d[0, 1, 15 - m], 16 * m + 15 - m)

    def test_aliases_summed_before_argmax(self):
        h = np.zeros((1, 4, 4), dtype=int)
        h[0, 2, 0] = 1
        h[0, 1] = [2, 2, 2, 2]
        p = np.array([[0, 0, 0.125, 0, 0.75, 0, 0, 0.125]])
        u, a, d, b = plan(h, p)
        self.assertEqual(b[0], 0)
        self.assertEqual(a[0], 0)
        self.assertEqual(d[0, 0, 1], 16)
        self.assertEqual(d[0, 0, 2], 34)
        np.testing.assert_allclose(
            u[0], [7 / 8 + 1 / 128, 1 / 2 + 1 / 128, 1 / 2 + 1 / 2048, 1 / 2 + 1 / 2048]
        )

    def test_inspecting_third_endpoint_can_be_optimal(self):
        h = np.array([[[0, 0, 0, 8], [0, 1, 1, 8], [1, 0, 2, 8], [1, 1, 3, 8]]])
        p = np.array([[3 / 16] * 4 + [0, 0, 0, 1 / 4]])
        u, a, d, b = plan(h, p)
        np.testing.assert_allclose(
            u[0], [3 / 8 + 1 / 64] * 2 + [3 / 4 + 1 / 1024, 3 / 16 + 1 / 1024]
        )
        self.assertEqual(b[0], 0)
        self.assertEqual(a[0], 2)
        np.testing.assert_array_equal(d[0, 2, :4], [0, 1, 16, 17])
        np.testing.assert_array_equal(d[0, 2, 4:], 0)

    def test_rounding_ties_include_unlisted_pairs(self):
        h = np.zeros((1, 4, 4), dtype=int)
        h[0, 3, :2] = 15
        p = np.array([[0.5 + 1e-14, 0.5 - 2e-14, 0, 0, 0, 0, 0, 1e-14]])
        u, a, d, b = plan(h, p)
        self.assertGreater(u[0, 2], 0.5)
        self.assertEqual(a[0], 0)
        self.assertEqual(b[0], 0)
        self.assertEqual(d[0, 0, 1], 0)
        self.assertEqual(d[0, 0, 15], 255)
        self.assertEqual(d[0, 2, 0], 0)

    def test_invalid_histories_and_weights(self):
        h = np.zeros((1, 4, 4), dtype=np.int64)
        p = np.full((1, 8), 1 / 8)
        for invalid_h, invalid_p in (
            (h - 1, p),
            (h + 16, p),
            (h.astype(float), p),
            (h, p * 0.5),
            (h, np.eye(8)[:1]),
        ):
            with self.assertRaises(ValueError):
                plan(invalid_h, invalid_p)
