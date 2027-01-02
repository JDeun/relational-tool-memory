"""Synthetic controls for the rule-decoding audit."""

import unittest

import numpy as np
from rtm_repair_memoruleview_check import check


def fixture():
    rng = np.random.default_rng(309)
    group, rank = divmod(rng.permutation(128), 8)
    target = rng.integers(2, size=(128, 8))
    excluded = rng.integers(8, size=(2, 128))
    keep = excluded[..., None] != np.arange(8)
    # Every excluded decision is wrong. Distractor arms (including soft
    # readouts and column 20) are otherwise perfect and must never enter gaps.
    actions = target[None, :, :, None].astype(bool) ^ np.broadcast_to(
        ~keep[..., None], (2, 128, 8, 45)
    )
    first = keep & (keep.cumsum(axis=2) == 1)
    wrong = np.zeros((128, 45), bool)
    wrong[:, 12] = (group < 8) & (rank == 0)
    wrong[:, 2] = rank == 1
    wrong[:, 6] = rank < 2
    wrong[:, 4] = rank < 3
    wrong[:, 21:45] = True
    wrong[:, 21] = group % 8 < 4
    wrong[:, 44] = group % 8 >= 4
    actions ^= first[..., None] & wrong[None, :, None, :]
    mistakes = np.zeros((2, 45), np.int64)
    mistakes[:, [12, 2, 6, 4]] = [8, 16, 32, 48]
    mistakes[:, 21:45] = 128
    mistakes[:, [21, 44]] = 64
    delta = np.array([[8, 16, 32, 48, 64]] * 2) / 128
    interval = np.repeat(delta[..., None], 2, axis=-1)
    draws = np.random.default_rng(823604).integers(8, size=(4096, 2, 8))
    left = (draws < 4).sum(axis=(1, 2))
    interval[:, 4] = np.percentile(np.minimum(left, 16 - left) / 16, [2.5, 97.5])
    score = {
        "counts": 128 - mistakes,
        "rows": 896 - mistakes,
        "delta": delta,
        "interval": interval,
        "readLoss": np.ones(2, bool),
        "learned": np.ones(2, bool),
        "distinct": np.ones(2, bool),
    }
    return actions, target, keep, group, score


class RuleViewTest(unittest.TestCase):
    def test_hard_arms_only_and_reselection_on_each_draw(self):
        args = fixture()
        z = check(*args)
        self.assertLess(z["interval"][0, 4, 0], 0.5)
        args[0][~args[2]] ^= True
        check(*args)

    def test_three_independent_decisions_and_multiple_row_errors(self):
        actions, target, keep, group, z = fixture()
        for model, col, gap, gate in (
            (0, 12, 0, "readLoss"),
            (1, 2, 1, "learned"),
            (1, 4, 3, "distinct"),
        ):
            actions[model, ..., col] = actions[model, ..., 0]
            z["counts"][model, col] = 128
            z["rows"][model, col] = 896
            z["delta"][model, gap] = z["interval"][model, gap] = 0
            z[gate][model] = False
        # One reader fails all seven retained decisions on every wording.
        actions[0, ..., 22] = ~target.astype(bool)
        z["rows"][0, 22] = 0
        check(actions, target, keep, group, z)

    def test_loss_concentrated_in_one_family_fails_lower_bound(self):
        actions, target, keep, group, z = fixture()
        actions[1, ..., 12] = actions[1, ..., 0]
        first = keep[1] & (keep[1].cumsum(axis=1) == 1)
        actions[1, ..., 12] ^= first & (group[:, None] == 13)
        draws = np.random.default_rng(823604).integers(8, size=(4096, 2, 8))
        z["interval"][1, 0] = np.percentile(
            (draws[:, 1] == 5).sum(axis=1) / 16, [2.5, 97.5]
        )
        z["readLoss"][1] = False
        check(actions, target, keep, group, z)

    def test_detect_tampered_score_and_missing_mask(self):
        args = fixture()
        args[-1]["delta"][1, 3] += 1e-10
        with self.assertRaisesRegex(AssertionError, "delta"):
            check(*args)
        args[2][0, 0] = True
        with self.assertRaisesRegex(ValueError, "seven"):
            check(*args)

    def test_six_word_gain_meets_only_the_distinct_threshold(self):
        actions, target, keep, group, z = fixture()
        chosen = np.unique(group, return_index=True)[1][:6]
        first = keep[0].argmax(axis=1)
        draws = np.random.default_rng(823604).integers(8, size=(4096, 2, 8))
        ci = np.percentile((draws[:, 0] < 6).sum(axis=1) / 128, [2.5, 97.5])
        self.assertGreater(ci[0], 0)
        for col, gap in ((12, 0), (2, 1), (6, 2)):
            actions[0, ..., col] = actions[0, ..., 0]
            actions[0, chosen, first[chosen], col] ^= True
            z["counts"][0, col] = 122
            z["rows"][0, col] = 890
            z["delta"][0, gap] = 6 / 128
            z["interval"][0, gap] = ci
        z["learned"][0] = z["readLoss"][0] = False
        check(actions, target, keep, group, z)
