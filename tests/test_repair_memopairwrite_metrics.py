"""Synthetic R8126 tests for paired providers, preservation and counterfactuals."""

import unittest

import numpy as np
from rtm_repair_memopairwrite_metrics import metrics


def fixture():
    keys = np.zeros((3, 32, 4, 2, 2, 8), int)
    old = np.arange(32) % 2
    keys[..., 0] = old[:, None, None, None]
    keys[..., 1:3] = 1
    state = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    keys[:, :, :, 0, :, 5::2] = state[:, None, :]
    keys[:, :, :, 1, :, 5::2] = state[:, None, ::-1]
    target = 6 + (old[:, None, None] ^ state)
    right = np.broadcast_to(target[:, :, None], (32, 4, 2, 2))
    amount = np.broadcast_to(13 - right[..., None], (2, 2, 32, 4, 2, 2, 22)).copy()
    amount[..., 0] = right
    amount[..., 7] = right
    amount[..., 2] = 6 + old[:, None, None, None]
    amount[..., 3] = np.where(
        np.array([True, False, False, True])[:, None, None], right, 13 - right
    )
    first = np.arange(32) % 16 < 8
    amount[..., 8][:, :, first] = right[first]
    amount[..., 21][:, :, ~first] = right[~first]
    return amount, target, keys.reshape(1536, 8), np.ones(2, bool), np.ones(2, bool)


class PairWriteMetrics(unittest.TestCase):
    def test_separate_denominators_and_flipped_target(self):
        args = fixture()
        args[0][0, 1, 19, 0, 1, 0, 0] = 13 - args[1][19, 0, 0]
        z = metrics(*args)
        self.assertEqual(z["wins"].shape, (2, 2, 32, 22))
        self.assertEqual(z["counts"][0, 1, 0], 31)
        self.assertEqual(z["accuracy"][0, 1, 0], 511 / 512)
        np.testing.assert_array_equal(z["language"][0, 1, :, 0], [16, 15])
        np.testing.assert_array_equal(z["languageAccuracy"][0, 1, :, 0], [1, 255 / 256])
        np.testing.assert_array_equal(z["change"][0, 1, :, 2], [1, 0])
        np.testing.assert_array_equal(z["equal"][0, 1, :, 3], [1, 0])
        self.assertEqual(z["regression"][0, 0], 1)
        np.testing.assert_array_equal(z["counts"][..., 6], 0)
        np.testing.assert_array_equal(z["flipCounts"], 32)
        np.testing.assert_array_equal(z["flipAccuracy"], 1)

    def test_stratified_reselection(self):
        z = metrics(*fixture())
        draw = np.random.default_rng(812202).integers(16, size=(4096, 32))
        n = (draw < 8).sum(axis=1)
        limits = np.percentile(np.minimum(n, 32 - n) / 32, (2.5, 97.5))
        np.testing.assert_array_equal(z["interval"][:, 2], np.tile(limits, (2, 1)))
        np.testing.assert_array_equal(z["delta"][0], [1, 1, 0.5, 1])
        np.testing.assert_array_equal(z["improved"], True)
        np.testing.assert_array_equal(z["internal"], True)
        args = fixture()
        args[0][:, :, 16:, ..., 8:] = 6
        args[0][:, :, :16, ..., 8] = args[0][:, :, :16, ..., 0]
        # A method winning exactly all English providers hits exactly half
        # in each stratified resample, even when a language is repeated.
        np.testing.assert_array_equal(metrics(*args)["interval"][:, 2], 0.5)

    def test_plain_guard_absolute_threshold_and_ablation(self):
        args = fixture()
        a = args[0]
        a[:, 0, ..., 1] = a[:, 0, ..., 0]
        a[:, 0, :2, ..., 0] = 13 - a[:, 0, :2, ..., 0]
        a[:, 1, 20:, ..., 0] = 13 - a[:, 1, 20:, ..., 0]
        a[0, 1, ..., 4] = a[0, 1, ..., 0]
        a[1, 1, ..., 5] = a[1, 1, ..., 0]
        z = metrics(*args)
        np.testing.assert_array_equal(z["plainGap"], -2)
        np.testing.assert_array_equal(z["improved"], True)
        np.testing.assert_array_equal(z["internal"], False)
        a[0, 0, 2, ..., 0] = 13 - a[0, 0, 2, ..., 0]
        a[1, 1, 19, ..., 0] = 13 - a[1, 1, 19, ..., 0]
        np.testing.assert_array_equal(metrics(*args)["improved"], False)

    def test_no_preservation_or_positive_lower_bound(self):
        args = fixture()
        args[3][0] = False
        args[4][1] = False
        np.testing.assert_array_equal(metrics(*args)["improved"], False)
        args = fixture()
        args[0][:, 1, 3:, ..., 1] = args[0][:, 1, 3:, ..., 0]
        z = metrics(*args)
        np.testing.assert_array_equal(z["delta"][:, 0], 3 / 32)
        np.testing.assert_array_equal(z["interval"][:, 0, 0], 0)
        np.testing.assert_array_equal(z["improved"], False)

    def test_reject_invalid_inputs(self):
        args = fixture()
        args[2][-1, 0] ^= 1
        with self.assertRaisesRegex(ValueError, "identical"):
            metrics(*args)
        args = fixture()
        args[0].flat[0] = 8
        with self.assertRaisesRegex(ValueError, "quantities"):
            metrics(*args)
