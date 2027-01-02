"""Synthetic checks for the single-experience confirmation rule."""

import unittest

import numpy as np
from rtm_repair_memoagreecheck_metrics import metrics


def fixture():
    rng = np.random.default_rng(122)
    group, rank = divmod(rng.permutation(128), 8)
    target = rng.integers(2, size=(128, 8))
    queried = (np.arange(128)[None, :] + np.arange(2)[:, None]) % 8
    keep = queried[..., None] != np.arange(8)
    # One bad retained row costs a sentence. Two complementary direct readers
    # can exchange the lead when families are sampled with replacement.
    wrong = np.ones((128, 34), bool)
    wrong[:, [0, 5]] = False
    wrong[:, 6] = (rank == 0) & (group < 8)
    wrong[:, 7] = rank == 1
    wrong[:, 9] = group % 8 >= 4
    wrong[:, 32] = group % 8 < 4
    first = keep & (keep.cumsum(axis=2) == 1)
    actions = target[None, ..., None] ^ (first[..., None] & wrong[None, :, None, :])
    return actions, target, keep, group, np.ones(2, bool), np.ones(2, bool)


class AgreeCheckTest(unittest.TestCase):
    def test_resample_direct_and_preserve_language_counts(self):
        z = metrics(*fixture())
        np.testing.assert_array_equal(z["counts"][:, 0], 128)
        np.testing.assert_array_equal(z["rows"][:, 0], 896)
        np.testing.assert_array_equal(z["rescued"], 16)
        np.testing.assert_array_equal(z["lost"], 0)
        np.testing.assert_array_equal(
            z["delta"][0], np.array([8, 16, 128, 128, 128, 128, 64]) / 128
        )
        np.testing.assert_array_equal(z["interval"][:, 0], 8 / 128)
        draws = np.random.default_rng(820304).integers(8, size=(4096, 2, 8))
        left = (draws < 4).sum(axis=(1, 2))
        ci = np.percentile(np.minimum(left, 16 - left) / 16, [2.5, 97.5])
        np.testing.assert_array_equal(z["interval"][:, 6], np.tile(ci, (2, 1)))
        np.testing.assert_array_equal(z["internal"], True)

    def test_one_lost_sentence_blocks_improvement_despite_large_leads(self):
        args = fixture()
        actions = args[0]
        actions[..., 6] = 1 - actions[..., 0]
        good = np.flatnonzero((actions[0, ..., 7] == actions[0, ..., 0]).all(axis=1))
        actions[0, good[0], :, 0] ^= 1
        z = metrics(*args)
        self.assertTrue((z["delta"][:, :2] >= 8 / 128).all())
        self.assertTrue((z["interval"][:, :2, 0] > 0).all())
        np.testing.assert_array_equal(z["lost"], [1, 0])
        np.testing.assert_array_equal(z["improved"], [False, True])
        np.testing.assert_array_equal(z["repair"], True)
        np.testing.assert_array_equal(z["internal"], [False, True])

    def test_disagreement_is_per_retained_row_but_repairs_are_per_sentence(self):
        args = fixture()
        actions, _, keep = args[:3]
        actions[..., 10] = actions[..., 0]
        actions[0, 0, :, 10] ^= 1
        actions[0, 1, :, 0] ^= 1
        # Both readers fail the third sentence, but on distinct retained rows.
        actions[0, 2, 0, 10] ^= 1
        actions[0, 2, 1, 0] ^= 1
        actions[..., 10][~keep] ^= 1
        z = metrics(*args)
        np.testing.assert_array_equal(z["disagreed"], [16, 0])
        np.testing.assert_array_equal(z["fixedDirect"], [1, 0])
        np.testing.assert_array_equal(z["harmedDirect"], [1, 0])
        np.testing.assert_array_equal(z["internal"], False)

    def test_correction_and_ablation_requirements(self):
        args = fixture()
        args[4][0] = False
        args[5][1] = False
        z = metrics(*args)
        np.testing.assert_array_equal(z["improved"], True)
        np.testing.assert_array_equal(z["repair"], False)
        np.testing.assert_array_equal(z["internal"], False)
        args = fixture()
        actions = args[0]
        actions[0, ..., 33] = actions[0, ..., 0]
        actions[1, ..., 4] = actions[1, ..., 0]
        z = metrics(*args)
        np.testing.assert_array_equal(z["repair"], [False, True])
        np.testing.assert_array_equal(z["internal"], False)
