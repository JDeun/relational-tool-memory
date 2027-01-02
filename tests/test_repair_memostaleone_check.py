"""Synthetic regressions for the one-record corruption score audit."""

import unittest

import numpy as np
from rtm_repair_memostaleone_check import check


def fixture():
    rng = np.random.default_rng(170)
    group, rank = divmod(rng.permutation(128), 8)
    target = rng.integers(2, size=(128, 8))
    keep = np.arange(8) != rng.integers(8, size=(2, 128, 1))
    first = keep & (keep.cumsum(axis=2) == 1)
    miss = np.ones((128, 30), bool)
    miss[:, 0] = rank == 0
    miss[:, 1] = (rank == 1) | (rank == 2)
    miss[:, 2] = rank < 3
    miss[:, 3] = (rank == 0) | ((rank == 4) & (group < 6))
    miss[:, 4] = (rank == 0) | (rank == 5)
    miss[:, 5] = (rank == 0) | (rank == 1) | (rank == 2)
    miss[:, 6] = group % 8 < 4
    miss[:, 29] = group % 8 >= 4
    # Every queried row is wrong. Wording failures miss one retained decision.
    wrong = ~keep[..., None] | (first[..., None] & miss[None, :, None, :])
    actions = target[None, :, :, None].astype(bool) ^ wrong
    failures = np.full((2, 30), 128)
    failures[:, :6] = [16, 32, 48, 22, 32, 48]
    failures[:, [6, 29]] = 64
    delta = np.array([[16, 32, 6, 16, 48]] * 2) / 128
    interval = np.repeat(delta[..., None], 2, axis=-1)
    draws = np.random.default_rng(826004).integers(8, size=(4096, 2, 8))
    six = (draws[:, 0] < 6).sum(axis=1)
    interval[:, 2] = np.percentile(six / 128, [2.5, 97.5])
    left = (draws < 4).sum(axis=(1, 2))
    best = 8 * np.maximum(left, 16 - left)
    interval[:, 4] = np.percentile((112 - best) / 128, [2.5, 97.5])
    z = {
        "counts": 128 - failures,
        "rows": 896 - failures,
        "lost": np.zeros(2, np.int64),
        "gained": np.full(2, 32),
        "rescued": np.full(2, 32),
        "hurt": np.full(2, 16),
        "delta": delta,
        "interval": interval,
        "recovery": np.ones(2, bool),
        "advantage": np.ones(2, bool),
    }
    return actions, target, keep, group, np.ones(2, bool), z


class StaleCheckTest(unittest.TestCase):
    def test_distinct_clean_and_unchecked_comparisons_and_reselection(self):
        args = fixture()
        actions, target, keep, _, _, z = args
        # The clean reader is perfect on model 0. It does not enter the
        # direct maximum even when it is more accurate than all readers.
        actions[0, ..., 5] = target
        z["counts"][0, 5] = 128
        z["rows"][0, 5] = 896
        z["lost"][0] = 16
        z["gained"][0] = 0
        result = check(*args)
        self.assertLess(result["interval"][0, 4, 0], 3 / 8)
        actions[~keep] ^= True
        check(*args)

    def test_restoration_and_hard_reader_tie(self):
        actions, target, keep, group, restored, z = fixture()
        restored[0] = False
        z["recovery"][0] = False
        actions[1, ..., 4] = actions[1, ..., 0]
        z["counts"][1, 4] = 112
        z["rows"][1, 4] = 880
        z["delta"][1, 3] = z["interval"][1, 3] = 0
        z["advantage"][:] = False
        check(actions, target, keep, group, restored, z)

    def test_recovery_needs_eight_words_and_positive_lower_bound(self):
        args = fixture()
        actions, target, _, group, _, z = args
        # A dispersed six-word gain is sufficient only for secondary gates.
        actions[0, ..., 2] = actions[0, ..., 3]
        for key in ("counts", "rows"):
            z[key][0, 2] = z[key][0, 3]
        z["delta"][0, 1] = z["delta"][0, 2]
        z["interval"][0, 1] = z["interval"][0, 2]
        # A large gain confined to only two families often vanishes on resampling.
        actions[1, ..., 2] = actions[1, ..., 0]
        affected = group >= 14
        actions[1, affected, :, 2] = ~target[affected].astype(bool)
        z["counts"][1, 2] = 112 - 14
        z["rows"][1, 2] = 880 - (16 * 7 - 2)
        draws = np.random.default_rng(826004).integers(8, size=(4096, 2, 8))
        extra = 7 * (draws[:, 1] >= 6).sum(axis=1)
        z["delta"][1, 1] = 14 / 128
        z["interval"][1, 1] = np.percentile(extra / 128, [2.5, 97.5])
        z["recovery"][:] = z["advantage"][:] = False
        check(*args)

    def test_wrong_score_and_bad_mask(self):
        args = fixture()
        args[-1]["delta"][1, 2] += 1e-10
        with self.assertRaisesRegex(AssertionError, "delta"):
            check(*args)
        args[2][0, 0] = True
        with self.assertRaisesRegex(ValueError, "seven"):
            check(*args)
