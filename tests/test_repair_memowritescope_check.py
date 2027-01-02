"""Synthetic tests for conditional writes on tool and general inputs."""

import unittest

import numpy as np
from rtm_repair_memowritescope_check import check


def fixture():
    rng = np.random.default_rng(243)
    group, position = divmod(rng.permutation(128), 8)
    target = rng.integers(2, size=(128, 8))
    excluded = rng.integers(8, size=(2, 128))
    keep = np.arange(8) != excluded[..., None]
    actions = np.broadcast_to(target[None, :, :, None], (2, 128, 8, 2)).astype(bool)
    actions[~keep] ^= True
    # One disabled-reader failure per family and a gate just above 99%.
    actions[..., 1] ^= (
        (position[None, :, None] == 0) & (keep.cumsum(axis=2) == 1) & keep
    )
    tool = keep.copy()
    off = np.flatnonzero(position == 1)[:8]
    for m in range(2):
        tool[m, off, keep[m, off].argmax(axis=1)] = False
    general = np.tile(np.arange(120) < 60, (2, 1))
    allow = np.column_stack((tool.reshape(2, 1024), general))
    top = np.zeros((2, 120, 2), np.int64)
    top[:, [0, 60], 1] = 1
    kl = np.full((2, 120), 1 / 64)
    score = {
        "retained": np.array([888, 888]),
        "generalAllowed": np.array([60, 60]),
        "counts": np.array([[128, 128, 112]] * 2),
        "lost": np.zeros(2, np.int64),
        "delta": np.full(2, 1 / 8),
        "interval": np.full((2, 2), 1 / 8),
        "changes": np.ones(2, np.int64),
        "meanKL": np.full(2, 1 / 128),
        "useful": np.ones(2, bool),
        "preserved": np.ones(2, bool),
        "improved": np.ones(2, bool),
    }
    return allow, top, kl, actions, target, keep, group, score


class ScopeTest(unittest.TestCase):
    def test_inclusive_half_reduction_and_excluded_queries(self):
        args = fixture()
        check(*args)
        allow, _, _, actions, _, keep, _, score = args
        allow[:, :1024].reshape(2, 128, 8)[~keep] = True
        actions[~keep] ^= True
        result = check(*args)
        for name, value in score.items():
            np.testing.assert_array_equal(result[name], value)

    def test_retention_and_lost_profile_are_separate_guards(self):
        args = fixture()
        allow, _, _, actions, _, keep, group, z = args
        tool = allow[:, :1024].reshape(2, 128, 8)
        # Model zero loses one extra harmless write. Model one loses a formerly
        # perfect sentence, although its remaining gain is still substantial.
        mismatch = actions[..., 0] != actions[..., 1]
        i, j = np.argwhere(tool[0] & ~mismatch[0])[0]
        tool[0, i, j] = False
        z["retained"][0] -= 1
        i, j = np.argwhere(~tool[1] & keep[1])[0]
        tool[1, i, j] = True
        word, row = np.argwhere(mismatch[1])[0]
        tool[1, word, row] = False
        z["lost"][1] = 1
        z["counts"][1, 0] = 127
        z["delta"][1] = 15 / 128
        draws = np.random.default_rng(824504).integers(8, size=(4096, 2, 8))
        lang, fam = divmod(group[word], 8)
        gap = 16 - (draws[:, lang] == fam).sum(axis=1)
        z["interval"][1] = np.percentile(gap / 128, [2.5, 97.5])
        z["useful"][:] = z["improved"][:] = False
        check(*args)

    def test_concentrated_eight_sentence_gain(self):
        args = fixture()
        _, _, _, actions, _, keep, group, z = args
        actions[..., 1] = actions[..., 0]
        actions[..., 1] ^= (group[None, :, None] == 12) & keep
        z["counts"][:, 2] = 120
        z["delta"][:] = 8 / 128
        draws = np.random.default_rng(824504).integers(8, size=(4096, 2, 8))
        z["interval"][:] = np.percentile(
            (draws[:, 1] == 4).sum(axis=1) / 16, [2.5, 97.5]
        )
        z["useful"][:] = z["improved"][:] = False
        check(*args)

    def test_general_top_choice_and_kl_gates(self):
        args = fixture()
        _, top, kl, _, _, _, _, z = args
        top[0, 1, 1] = 1
        z["changes"][0] = 2
        kl[1] *= 2
        z["meanKL"][1] *= 2
        z["preserved"][:] = z["improved"][:] = False
        check(*args)

    def test_positive_original_kl_and_sufficient_drop_required(self):
        args = fixture()
        kl, z = args[2], args[-1]
        kl[0] = 0
        z["meanKL"][0] = 0
        kl[1, 60:] /= 2
        z["improved"][:] = False
        check(*args)

    def test_detect_bad_score_and_nonfinite_input(self):
        args = fixture()
        args[-1]["meanKL"][0] += 1e-10
        with self.assertRaisesRegex(AssertionError, "meanKL"):
            check(*args)
        args[2][0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "KL"):
            check(*args)
