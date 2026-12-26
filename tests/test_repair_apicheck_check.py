"""Synthetic exact-key checks for R7431."""

import unittest

import numpy as np
from rtm_repair_apicheck_check import reference


class ApiCheckReplayTest(unittest.TestCase):
    def setUp(self):
        self.logits = np.zeros((25, 320, 2))
        self.logits[:, :64, 0] = 1e6
        self.sign = np.tile([1, -1, -1, 1], 64)

    def test_exact_key_and_increasing_confidence(self):
        self.logits[7, 64:, 0] = self.sign
        self.logits[2, 64:, 0] = self.sign * np.repeat(np.arange(1, 33), 8)
        result = reference(self.logits, 2)
        self.assertEqual(result.shape, (2, 16, 32, 5))
        self.assertEqual(result.dtype, np.float64)
        np.testing.assert_array_equal(result[0], 1)
        explicit = result[1]
        np.testing.assert_array_equal(explicit[..., 0], 0)
        np.testing.assert_array_equal(explicit[..., 3], 0.25)
        np.testing.assert_array_equal(
            explicit[..., 1], np.tile(np.arange(32) < 8, (16, 1))
        )
        np.testing.assert_array_equal(
            explicit[..., 2], np.tile(np.arange(32) >= 24, (16, 1))
        )

    def test_tied_scores_retain_raw_confidence(self):
        self.logits[5, 64:, 1] = np.repeat(np.linspace(0, 1e-12, 32), 8)
        internal, explicit = reference(self.logits)
        np.testing.assert_array_equal(internal[..., 0], 0.5)
        np.testing.assert_array_equal(internal[..., 3], 0.625)
        np.testing.assert_array_equal(internal[:, :8, 1], 1)
        np.testing.assert_array_equal(internal[:, 8:, 1], 0.5)
        np.testing.assert_array_equal(internal[:, -8:, 2], 1)
        rng = np.random.default_rng(742901)
        rng.permutation(np.tile(np.arange(16), 2))
        expected = np.where(
            np.stack([rng.permutation(32) for _ in range(16)]) < 8, 1, 0.5
        )
        for column in (1, 2, 4):
            np.testing.assert_array_equal(explicit[..., column], expected)
        np.testing.assert_array_equal(internal[..., 4], expected)

    def test_language_assignment_and_upper_bound(self):
        self.logits[5, 64:, 0] = self.sign * np.tile([1] * 4 + [-1] * 4, 32)
        self.logits[1, 64:96, 1] = self.sign[:32]
        internal, explicit = reference(self.logits)
        offsets = np.random.default_rng(742901).permutation(np.tile(np.arange(16), 2))
        np.testing.assert_array_equal(
            internal[..., 0], (np.arange(16)[:, None] ^ offsets) < 8
        )
        np.testing.assert_array_equal(explicit[:, :4, 4], 1)
        np.testing.assert_array_equal(explicit[:, 4:, 4].sum(1), 16)

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            reference(self.logits, 9)
        with self.assertRaises(ValueError):
            reference(self.logits[:, 64:])
        self.logits[1, 100, 1] = np.nan
        with self.assertRaises(ValueError):
            reference(self.logits)
