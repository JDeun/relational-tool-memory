"""Synthetic verification using explicitly replicated and re-ranked requests."""

import unittest

import numpy as np
from rtm_repair_memotwinextra_check import check


def _panel():
    group = np.arange(128) % 16
    margin = np.ones((128, 4))
    margin[:32] = 0
    one = np.zeros((128, 5), bool)
    one[32:, 0] = True
    return margin, one, np.ones_like(one), group


def _expanded(margin, one, two, group):
    picks = np.random.default_rng(834404).integers(8, size=(4096, 8))
    family = np.stack([np.flatnonzero(group % 8 == i) for i in range(8)])
    replicated = np.sort(family[picks].reshape(4096, 128), axis=1)
    rows = np.vstack([np.arange(128), replicated])

    def hits(gap, method):
        rank = np.argsort(gap[rows], axis=1, kind="stable")
        ordered = np.take_along_axis(rows, rank, axis=1)
        after = two[ordered[:, :32], method].sum(axis=1)
        before = one[ordered[:, 32:], method].sum(axis=1)
        return after + before

    random = (3 * one[rows, 0].sum(axis=1) + two[rows, 0].sum(axis=1)) / 4
    total = np.column_stack(
        [
            hits(margin[:, 0], 0),
            random,
            hits(-margin[:, 0], 0),
            *(hits(margin[:, j], j + 1) for j in range(4)),
        ]
    )
    controls = np.column_stack([total[:, 1:3], total[:, 3:].max(axis=1)])
    diff = (total[:, 0, None] - controls) / 128
    ci = np.quantile(diff[1:], (0.025, 0.975), axis=0).T
    good = (diff[0] >= 0.02) & (ci[:, 0] > 0)
    return {
        "counts": total[0],
        "delta": diff[0],
        "interval": ci,
        "improved": good[0] and good[1],
        "internal": good[0] and good[1] and good[2],
    }


class ExtraAuditTest(unittest.TestCase):
    def test_perfect_budget_and_independent_direct_gate(self):
        args = _panel()
        reference = {
            "counts": np.array([128, 104, 96, 32, 32, 32, 32], float),
            "delta": np.array([24, 32, 96]) / 128,
            "interval": np.repeat(np.array([[24], [32], [96]]) / 128, 2, axis=1),
            "improved": True,
            "internal": True,
        }
        self.assertTrue(check(*args, reference)["internal"])
        args[1][:, 4] = True
        z = check(*args, _expanded(*args))
        self.assertTrue(z["improved"])
        self.assertFalse(z["internal"])

    def test_ties_keep_lower_original_index_in_both_orders(self):
        args = _panel()
        args[0].fill(1)
        z = check(*args, _expanded(*args))
        np.testing.assert_array_equal(z["counts"][:3], [128, 104, 128])
        self.assertFalse(z["improved"])

    def test_shuffle_partial_boundary_and_harmful_second_answers(self):
        rng = np.random.default_rng(417)
        group = rng.permutation(np.arange(128) % 16)
        gaps = rng.integers(5, size=(128, 4)).astype(float)
        one, two = rng.random((2, 128, 5)) < 0.53
        args = gaps, one, two, group
        score = _expanded(*args)
        check(*args, score)
        for name, value in score.items():
            with self.subTest(field=name):
                altered = np.array(value)
                if altered.dtype.kind == "b":
                    altered = ~altered
                else:
                    altered.flat[-1] += 1
                with self.assertRaises(AssertionError):
                    check(*args, {**score, name: altered})

    def test_invalid_inputs(self):
        args = _panel()
        for index, bad in (
            (0, args[0].astype(np.float32)),
            (0, args[0] - 1),
            (0, args[0] + np.nan),
            (1, args[1][:, :4]),
            (2, args[2].astype(int)),
            (3, args[3] % 8),
        ):
            values = list(args)
            values[index] = bad
            with self.assertRaises(ValueError):
                check(*values, {})
