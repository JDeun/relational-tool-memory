"""Synthetic tests of held-out action scoring and paired clarification gates."""

import unittest

import numpy as np
from rtm_repair_memodispute_metrics import metrics


def fixture():
    rng = np.random.default_rng(105)
    group, position = divmod(rng.permutation(128), 8)
    rank = 16 * position + group
    target = rng.integers(2, size=(128, 8))
    queried = (np.arange(128)[None, :] + np.arange(2)[:, None]) % 8
    keep = queried[..., None] != np.arange(8)
    # Deliberately fail all queried situations and only the first retained
    # situation on each unsuccessfully classified sentence.
    wrong = np.ones((128, 34), bool)
    wrong[:, 0] = rank < 4
    wrong[:, 5] = wrong[:, 0]
    wrong[:, 6] = rank < 12
    wrong[:, 7] = (rank >= 4) & (rank < 20)
    wrong[:, 9] = group % 8 >= 4
    wrong[:, 32] = group % 8 < 4
    first = keep & (keep.cumsum(axis=2) == 1)
    correct = keep[..., None] & ~(first[..., None] & wrong[None, :, None, :])
    actions = np.where(correct, target[None, ..., None], 1 - target[None, ..., None])
    return actions, target, keep, group, np.ones(2, bool), np.ones(2, bool)


class DisputeMetricsTest(unittest.TestCase):
    def test_excludes_model_specific_query_and_counts_repairs(self):
        args = fixture()
        actions, _, keep = args[:3]
        z = metrics(*args)
        np.testing.assert_array_equal(z["counts"][:, 0], 124)
        np.testing.assert_array_equal(z["rows"][:, 0], 892)
        np.testing.assert_array_equal(z["rescued"], 16)
        np.testing.assert_array_equal(z["lost"], 4)
        np.testing.assert_array_equal(
            z["rescued"] - z["lost"], z["counts"][:, 0] - z["counts"][:, 7]
        )
        np.testing.assert_array_equal(
            z["delta"][0], np.array([8, 12, 124, 124, 124, 124, 60]) / 128
        )
        np.testing.assert_array_equal(z["internal"], True)
        actions[~keep] ^= 1
        changed = metrics(*args)
        for name, expected in z.items():
            np.testing.assert_array_equal(changed[name], expected)

    def test_reselect_direct_within_each_language_balanced_draw(self):
        z = metrics(*fixture())
        draw = np.random.default_rng(819104).integers(8, size=(4096, 2, 8))
        left = (draw < 4).sum(axis=(1, 2))
        slot = 128 - (draw[:, 0] < 4).sum(axis=1)
        gap = slot - 8 * np.maximum(left, 16 - left)
        ci = np.percentile(gap / 128, [2.5, 97.5])
        np.testing.assert_array_equal(z["interval"][:, 6], np.tile(ci, (2, 1)))

    def test_opposite_is_separate_and_preservation_gates_repair(self):
        args = fixture()
        actions = args[0]
        actions[0, ..., 33] = actions[0, ..., 0]
        actions[1, ..., 6] = actions[1, ..., 0]
        z = metrics(*args)
        np.testing.assert_array_equal(z["improved"], [True, False])
        np.testing.assert_array_equal(z["repair"], [False, True])
        np.testing.assert_array_equal(z["internal"], False)
        np.testing.assert_array_equal(z["delta"][:, 6], 60 / 128)
        args = fixture()
        args[4][0] = False
        args[5][1] = False
        z = metrics(*args)
        np.testing.assert_array_equal(z["improved"], True)
        np.testing.assert_array_equal(z["repair"], False)
        np.testing.assert_array_equal(z["internal"], False)

    def test_concentrated_gains_and_ablation_tie(self):
        args = fixture()
        a, _, _, group = args[:4]
        a[0, ..., 6] = a[0, ..., 0]
        a[0, group == 9, :, 6] ^= 1
        a[1, ..., 4] = a[1, ..., 0]
        z = metrics(*args)
        self.assertEqual(z["delta"][0, 0], 8 / 128)
        self.assertEqual(z["interval"][0, 0, 0], 0)
        np.testing.assert_array_equal(z["improved"], [False, True])
        np.testing.assert_array_equal(z["internal"], False)

    def test_invalid_exclusions_or_families(self):
        args = fixture()
        args[2][1, 0] = True
        with self.assertRaisesRegex(ValueError, "seven"):
            metrics(*args)
        args = fixture()
        args[3][0] = (args[3][0] + 1) % 16
        with self.assertRaisesRegex(ValueError, "groups"):
            metrics(*args)
