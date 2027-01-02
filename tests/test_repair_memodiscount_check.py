"""Synthetic cross-check of adaptive query attenuation and separate evidence gates."""

import unittest

import numpy as np
from rtm_repair_memodiscount_check import check


def fixture():
    rng = np.random.default_rng(904)
    group, rank = divmod(rng.permutation(128), 8)
    target = rng.integers(2, size=(128, 8))
    keep = np.arange(8) != rng.integers(8, size=(2, 128, 1))
    first = keep & (keep.cumsum(axis=2) == 1)
    # On a failed wording, just one error is enough to spoil all-seven success.
    miss = np.ones((128, 35), bool)
    miss[:, 0] = miss[:, 5] = rank == 0
    miss[:, 1] = (rank == 0) | ((rank == 1) & (group < 6))
    miss[:, 2] = rank < 5
    miss[:, 3] = rank < 2
    miss[:, 4] = rank < 2
    miss[:, 6] = rank < 3
    miss[:, 7] = (rank == 1) | (rank == 2)
    miss[:, 10] = group % 8 < 4
    miss[:, 32] = group % 8 >= 4
    miss[:, 33] = rank < 4
    miss[:, 34] = rank < 6
    wrong = ~keep[..., None] | (first[..., None] & miss[None, :, None, :])
    actions = target[None, :, :, None].astype(bool) ^ wrong
    errors = np.full((2, 35), 128)
    errors[:, :8] = [16, 22, 80, 32, 32, 16, 48, 32]
    errors[:, [10, 32, 33, 34]] = [64, 64, 64, 96]
    delta = np.array([[6, 16, 32, 16, 48, 64, 112, 48, 80]] * 2) / 128
    interval = np.repeat(delta[..., None], 2, axis=-1)
    draws = np.random.default_rng(825404).integers(8, size=(4096, 2, 8))
    six = (draws[:, 0] < 6).sum(axis=1)
    interval[:, 0] = np.percentile(six / 128, [2.5, 97.5])
    first = (draws < 4).sum(axis=(1, 2))
    best = 8 * np.maximum(first, 16 - first)
    interval[:, 7] = np.percentile((112 - best) / 128, [2.5, 97.5])
    score = {
        "counts": 128 - errors,
        "rows": 896 - errors,
        "lost": np.full(2, 16),
        "rescued": np.full(2, 32),
        "fixedDirect": np.full(2, 56),
        "harmedDirect": np.full(2, 8),
        "delta": delta,
        "interval": interval,
        "improved": np.ones(2, bool),
        "evidence": np.ones(2, bool),
        "internal": np.ones(2, bool),
        "unrelated": None,
    }
    return actions, target, keep, group, np.ones(2, bool), np.ones(2, bool), score


def copy_arm(args, model, source, destination):
    actions, z = args[0], args[-1]
    actions[model, ..., destination] = actions[model, ..., source]
    for key in ("counts", "rows"):
        z[key][model, destination] = z[key][model, source]


class DiscountCheckTest(unittest.TestCase):
    def test_row_masks_and_correct_direct_column(self):
        args = fixture()
        z = check(*args)
        self.assertNotIn("unrelated", z)
        self.assertLess(z["interval"][0, 7, 0], z["delta"][0, 7])
        args[0][~args[2]] ^= True
        args[0][1, ..., 9] = ~args[1].astype(bool)
        args[-1]["rows"][1, 9] = 0
        check(*args)

    def test_preservation_required_for_evidence_only(self):
        args = fixture()
        args[4][0] = False
        args[5][1] = False
        z = args[-1]
        z["evidence"][:] = z["internal"][:] = False
        check(*args)

    def test_no_query_tie_and_six_word_opposite_lead(self):
        args = fixture()
        z = args[-1]
        copy_arm(args, 0, 0, 4)
        z["delta"][0, 1] = z["interval"][0, 1] = 0
        z["improved"][0] = False
        copy_arm(args, 1, 1, 33)
        z["delta"][1, 4] = z["delta"][1, 0]
        z["interval"][1, 4] = z["interval"][1, 0]
        z["evidence"][1] = False
        z["internal"][:] = False
        check(*args)

    def test_receipt_tie_and_rule_tie_are_separate_from_direct_pool(self):
        args = fixture()
        z = args[-1]
        copy_arm(args, 0, 0, 3)
        copy_arm(args, 1, 0, 34)
        z["delta"][1, 8] = z["interval"][1, 8] = 0
        z["internal"][:] = False
        check(*args)

    def test_reject_changed_value_and_duplicate_exclusions(self):
        args = fixture()
        args[-1]["interval"][0, 2, 0] += 1e-10
        with self.assertRaisesRegex(AssertionError, "interval"):
            check(*args)
        args[2][0, 0] = False
        with self.assertRaisesRegex(ValueError, "seven"):
            check(*args)
