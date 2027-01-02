"""Synthetic panels for the independent fixed-budget reconstruction."""

import unittest

import numpy as np
from rtm_repair_memobudgetask_check import check


def panel(group):
    rng = np.random.default_rng(847)
    target = rng.integers(2, size=(128, 8))
    excluded = rng.integers(8, size=(2, 128))
    keep = np.arange(8) != excluded[..., None]
    reply = target[np.arange(128), excluded]
    # Every branch fails every retained decision initially. Excluded rows always
    # fail, even on a successful branch.
    table = np.broadcast_to(
        ~target.astype(bool)[None, :, None, :, None], (2, 128, 3, 8, 26)
    ).copy()
    rank = np.zeros((2, 128, 3), np.float64)
    rank[:, :, 1] = np.arange(128)
    rank[:, :, 2] = np.arange(128) >= 64
    for m in range(2):
        rows = np.arange(32)
        table[m, rows, 1 + reply[m, rows], :, 0] ^= keep[m, rows]
    return rank, table, reply, target, keep, group


def baseline():
    rate = np.zeros((2, 2, 4, 26))
    rate[:, :, 0, 0] = np.array([[1], [0.75]]) / 4
    rate[:, :, 3, 0] = rate[:, :, 0, 0] / 4
    delta = rate[:, :, 0, 0, None] * np.array([0.75, 1, 1, 1, 1])
    return {
        "rate": rate,
        "delta": delta,
        "interval": np.repeat(delta[..., None], 2, axis=-1),
        "improved": np.ones((2, 2), bool),
        "internal": np.ones((2, 2), bool),
    }


class BudgetCheckTest(unittest.TestCase):
    def test_unchecked_baseline_opposite_branch_and_uniform_expectation(self):
        args = panel(np.tile(np.arange(16), 8))
        _, table, reply, _, keep, _ = args
        score = baseline()
        # Reader 1 only works without a check, and only on model 0.
        table[0, :, 0, :, 1] ^= keep[0]
        score["rate"][:, 0, :, 1] = 0.75
        score["delta"][:, 0, 3] -= 0.75
        score["interval"][:, 0, 3] -= 0.75
        score["internal"][:, 0] = False
        # Reader 25 succeeds only when the check is inverted.
        table[1, np.arange(128), 2 - reply[1], :, 25] ^= keep[1]
        score["rate"][1, 1, :, 25] = 0.25 * 0.25
        score["delta"][1, 1, 4] -= 0.25 * 0.25
        score["interval"][1, 1, 4] -= 0.25 * 0.25
        z = check(*args, score)
        np.testing.assert_array_equal(z["internal"], [[False, True], [False, True]])

    def test_reallocate_partial_duplicates_and_reselect_direct(self):
        rng = np.random.default_rng(25)
        family = np.stack([rng.permutation(64), 64 + rng.permutation(64)]).reshape(
            16, 8
        )
        args = panel(family.ravel().argsort() // 8)
        _, table, reply, _, keep, _ = args
        score = baseline()
        for m in range(2):
            for reader, rows, strategy in (
                (2, np.arange(32), 0),
                (25, np.arange(96, 128), 1),
            ):
                table[m, rows, 1 + reply[m, rows], :, reader] ^= keep[m, rows]
                score["rate"][:, m, strategy, reader] = [0.25, 0.1875]
                score["rate"][:, m, 3, reader] = [0.0625, 0.046875]
        score["delta"][..., 4] = 0
        score["internal"][:] = False
        # Explicitly expand all 128 cases in each draw. Many boundaries split a
        # repeated sentence, so selecting all copies of a chosen case is wrong.
        samples = np.random.default_rng(822104).integers(8, size=(4096, 2, 8))
        samples[:, 1] += 8
        ordered = np.sort(family[samples].reshape(4096, 128), axis=1)
        self.assertTrue((ordered[:, 31] == ordered[:, 32]).any())
        first = (ordered[:, :32] < 32).sum(axis=1)
        last = (ordered[:, -32:] >= 96).sum(axis=1)
        uniform = (ordered < 32).sum(axis=1) / 4
        gaps = np.stack(
            (first - uniform, first, first, first, first - np.maximum(first, last))
        )
        ci = np.percentile(gaps / 128, [2.5, 97.5], axis=1).T
        score["interval"][0] = ci
        score["interval"][1] = ci * 0.75
        self.assertTrue((ci[:3, 0] > 0).all())
        check(*args, score)

    def test_rank_tie_with_control_blocks_both_gates(self):
        args = panel(np.tile(np.arange(16), 8))
        args[0][:, :, 1] = 0
        score = baseline()
        score["rate"][:, :, 1] = score["rate"][:, :, 0]
        score["delta"][..., 1] = 0
        score["interval"][..., 1, :] = 0
        score["improved"][:] = False
        score["internal"][:] = False
        check(*args, score)

    def test_wrong_score_and_mask_rejected(self):
        args = panel(np.tile(np.arange(16), 8))
        score = baseline()
        score["rate"][1, 0, 3, 2] += 1e-10
        with self.assertRaisesRegex(AssertionError, "rate"):
            check(*args, score)
        args[4][0, 0] = True
        with self.assertRaisesRegex(ValueError, "seven"):
            check(*args, score)
