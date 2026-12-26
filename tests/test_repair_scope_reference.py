"""Synthetic tests of order-specific, training-centered scope projections."""

import unittest

import numpy as np
from rtm_repair_scope_reference import shifts


class TestRepairScopeReference(unittest.TestCase):
    def setUp(self):
        self.family = np.repeat(np.arange(12), 8)
        self.train = np.r_[np.ones(12, dtype=int), np.zeros(36, dtype=int)]
        self.anchors = np.zeros((12, 2, 2, 2, 8))
        self.hidden = np.zeros((96, 2, 2, 8))
        self.hidden[:, 0, :, 7] = 1000
        diff = np.zeros((96, 2, 8))
        diff[:, :, 6] = [9, -3]
        # Unequal group sizes: the overall training mean excludes this contrast.
        diff[:48, 0, 2] = np.where(self.train == 0, 1, -3)
        diff[:48, 1, 3] = np.where(self.train == 0, 1, -3)
        diff[48:] += np.arange(1, 9)
        self.hidden[:, 1] = self.hidden[:, 0] - diff

    def compute(self):
        return shifts(self.hidden, self.anchors, self.family, self.train)

    def test_family_order_and_oblique_basis(self):
        self.anchors[6, 0, 0, 0, :2] = [1, 1]
        self.anchors[6, 1, 1, 0, :2] = [2, 1]
        self.anchors[7, 1, 0, 1, 4] = 3
        # A common offset must cancel between the two anchor topics.
        self.anchors[:, :, :, :, 5] = 51
        self.hidden = self.hidden.astype(np.float32)
        projected, full = self.compute()
        for write in (projected, full):
            self.assertEqual(write.shape, (48, 2, 8))
            self.assertEqual(write.dtype, np.float64)
        expected = np.zeros_like(projected)
        expected[:, 0, 2] = 6
        expected[:, 1, 3] = 8
        expected[:8, 0, :2] = [2, 4]
        expected[8:16, 1, 4] = 10
        np.testing.assert_allclose(projected, expected, atol=1e-12)
        np.testing.assert_array_equal(full, np.tile(2 * np.arange(1, 9), (48, 2, 1)))

    def test_rank_deficiency_and_relative_tolerance(self):
        self.hidden[:48, 1] = self.hidden[:48, 0]
        self.anchors[6, 0, 0, :, 0] = 1
        self.anchors[6, 1, 0, 0, 0] = -2
        self.anchors[6, 1, 0, 1, 1] = 1e-9
        self.anchors[7, 0, 0, :, :2] = [1, 1]
        projected, _ = self.compute()
        expected = np.zeros_like(projected)
        expected[:8, :, 0] = 2
        expected[8:16, :, :2] = [3, 3]
        np.testing.assert_allclose(projected, expected, atol=1e-12)

    def test_caps_use_focus_per_order_after_doubling(self):
        self.hidden[48, 0, :, 7] = [20, 100]
        self.hidden[48, 1, :, 7] = self.hidden[48, 0, :, 7] - 8
        self.hidden[49, 0] = 0
        projected, full = self.compute()
        np.testing.assert_allclose(np.linalg.norm(projected[0], axis=-1), [2, 8])
        np.testing.assert_allclose(np.linalg.norm(full[0], axis=-1), [2, 10])
        np.testing.assert_array_equal(projected[1], 0)
        np.testing.assert_array_equal(full[1], 0)
        np.testing.assert_allclose(full[0, 0], 2 * np.arange(1, 9) / np.sqrt(204))

    def test_one_changed_test_prompt_cannot_move_other_writes(self):
        before = self.compute()
        self.hidden[71, 1, 0, 2] += 4
        after = self.compute()
        keep = np.ones((48, 2), dtype=bool)
        keep[23, 0] = False
        for old, new in zip(before, after, strict=True):
            np.testing.assert_array_equal(old[keep], new[keep])
            self.assertFalse(np.array_equal(old[~keep], new[~keep]))

    def test_invalid_training_or_hidden_input(self):
        with self.assertRaises(ValueError):
            shifts(self.hidden, self.anchors, self.family, np.zeros(48))
        self.family[49] = -1
        with self.assertRaises(ValueError):
            self.compute()
        self.family[49] = 6
        self.anchors[0, 0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            self.compute()
