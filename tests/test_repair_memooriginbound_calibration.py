"""Small synthetic calibration checks, independent of any held-out outcomes."""

import unittest
from unittest.mock import patch

import numpy as np
from rtm_repair_memooriginbound_calibration import beliefs, generate
from test_repair_memoorigin_filter import enumerate_assignments


class TestOriginBoundCalibration(unittest.TestCase):
    def test_independent_streams_and_counts(self):
        seeds = np.random.SeedSequence(1729).spawn(3)
        for k, seed in zip((4, 8, 16), seeds, strict=True):
            counts = generate(seed, k, 7)
            self.assertEqual(counts.shape, (7, 8, 4))
            self.assertEqual(counts.dtype, np.uint8)
            np.testing.assert_array_equal(counts.sum(-1), k)
            np.testing.assert_array_equal(generate(seed, k, 7), counts)
        self.assertFalse(
            np.array_equal(generate(seeds[0], 4, 7), generate(seeds[1], 4, 7))
        )

    def test_conditional_bins_and_shared_orientation(self):
        # Identical raw samples isolate the permutation of the flag bins.
        with patch(
            "rtm_repair_memooriginbound_calibration.np.random.default_rng"
        ) as init:
            rng = init.return_value
            rng.integers.side_effect = [
                np.array([1, 0], np.uint8),
                np.array([[1, 0] * 4, [0, 1] * 4], np.uint8),
            ]

            def sample(k, probs, size):
                self.assertEqual((k, size), (16, 2))
                np.testing.assert_array_equal(probs, np.array([15, 1, 9, 7]) / 32)
                return np.tile([6, 1, 2, 7], (size, 1))

            rng.multinomial.side_effect = sample
            counts = generate(np.random.SeedSequence(10), 16, 2)
        np.testing.assert_array_equal(counts[0], np.tile([2, 7, 6, 1], (8, 1)))
        np.testing.assert_array_equal(counts[1, ::2], np.tile([6, 1, 2, 7], (4, 1)))
        np.testing.assert_array_equal(counts[1, 1::2], np.tile([2, 7, 6, 1], (4, 1)))

    def test_enumerated_orientations_on_expanded_records(self):
        for k in (4, 8, 16):
            counts = generate(np.random.SeedSequence(19 + k), k, 5)
            post = beliefs(counts)
            self.assertEqual(post.shape, (5, 3))
            self.assertEqual(post.dtype, np.float64)
            for row, group in enumerate(counts):
                records = np.array([np.repeat(np.arange(4), r) for r in group])
                common, p = enumerate_assignments(records // 2, records % 2)
                np.testing.assert_allclose(
                    post[row], [common, p[0, 1], p[0, 2]], atol=1e-14, rtol=0
                )

    def test_neutral_and_conflicting_records(self):
        neutral = np.ones((1, 8, 4), np.uint8)
        np.testing.assert_allclose(beliefs(neutral), 0.5, rtol=0, atol=1e-15)
        counts = np.zeros((2, 8, 4), np.uint8)
        counts[0, :, 1] = 16
        counts[1, :4, 1] = 16
        counts[1, 4:, 3] = 16
        p = beliefs(counts)
        self.assertGreater(p[0, 0], 0.99)
        self.assertLess(p[1, 0], 1e-12)
        self.assertAlmostEqual(p[1, 2], 0.5)
        self.assertEqual(p[0, 1], p[1, 1])
        opposite = beliefs(counts[:, :, [2, 3, 0, 1]])
        np.testing.assert_allclose(opposite[:, 1:], 1 - p[:, 1:], rtol=0, atol=1e-14)
        np.testing.assert_allclose(opposite[:, 0], p[:, 0], rtol=0, atol=1e-14)

    def test_invalid_counts(self):
        for x in (np.zeros((2, 8, 4)), np.ones((2, 4, 8), int), np.full((1, 8, 4), -1)):
            with self.assertRaises(ValueError):
                beliefs(x)
        with self.assertRaises(ValueError):
            generate(np.random.SeedSequence(17), -1, 2)
