"""R7398. Synthetic margin and dual-ridge checks with all calibration flips."""

import unittest

import numpy as np
from rtm_repair_keycontrast_counts import reconstruct


class KeyContrastCounts(unittest.TestCase):
    def setUp(self):
        self.route = np.column_stack(
            (list(np.ndindex(40, 2, 2, 2)), np.repeat(np.arange(160), 2))
        )
        self.hidden = (
            np.random.default_rng(7398).normal(size=(320, 93)).astype(np.float32)
        )
        self.logits = np.zeros((23, 320, 2))
        self.selected = 4

    def run_check(self):
        return reconstruct(self.route, self.logits, self.hidden, self.selected)

    def test_full_signed_reference_and_all_item_masks(self):
        votes, null = self.run_check()
        self.assertEqual(votes.shape, (128, 2, 9))
        self.assertEqual(null.shape, (128, 256))
        self.assertEqual(votes.dtype, np.int8)
        self.assertEqual(null.dtype, np.int8)
        h = self.hidden.astype(float)
        h /= np.linalg.norm(h, axis=1, keepdims=True)
        labels = 1 - 2 * (self.route[:64, 2] ^ self.route[:64, 3])
        targets = np.stack(
            [
                labels * np.repeat([(-1) ** ((mask >> k) & 1) for k in range(8)], 8)
                for mask in range(256)
            ],
            axis=1,
        )
        kernel = h @ h[:64].T
        alpha = np.linalg.solve(kernel[:64] + 0.1 * np.eye(64), targets)
        y = kernel[64:] @ alpha
        expected = np.sign(y[::2] - y[1::2])
        np.testing.assert_array_equal(null, expected)
        np.testing.assert_array_equal(null, -null[:, ::-1])
        np.testing.assert_array_equal(votes[:, 0, 6], null[:, 0])
        np.testing.assert_array_equal(votes[:, 0, 6:], -votes[:, 1, 6:])

    def test_language_specific_opposite_targets(self):
        # The two languages encode the same mapping on opposite hidden axes.
        y = 1 - 2 * (self.route[:, 2] ^ self.route[:, 3])
        self.hidden = (y * (1 - 2 * self.route[:, 1]))[:, None].astype(float)
        votes, null = self.run_check()
        np.testing.assert_array_equal(votes[:, 0, 7], y[64::2])
        np.testing.assert_array_equal(votes[:, 0, 8], -y[64::2])
        np.testing.assert_array_equal(null, 0)

    def test_subtract_real_margins_and_preserve_ties(self):
        self.logits[:, :, 0] = 10
        for stage, value in ((0, 2), (1, 3), (2, 1), (11, 2), (12, 4)):
            self.logits[stage, 64::2, 0] += value
        self.logits[11, 64, 0] = 14 + 1e-13
        votes, _ = self.run_check()
        expected = [[1, 1, 1, 1, 0, -1], [1, -1, -1, 1, 1, 1]]
        np.testing.assert_array_equal(votes[1:, :, :6], np.tile(expected, (127, 1, 1)))
        np.testing.assert_array_equal(votes[0, :, 5], 0)
        self.logits[:, :64, :] = -100
        modified, _ = self.run_check()
        np.testing.assert_array_equal(modified, votes)

    def test_invalid_calibration_and_stages(self):
        self.hidden[3] = 0
        with self.assertRaises(ValueError):
            self.run_check()
        self.hidden[3] = 1
        self.selected = 9
        with self.assertRaises(ValueError):
            self.run_check()
        self.selected = 2
        self.route[68, 3] ^= 1
        with self.assertRaises(ValueError):
            self.run_check()
