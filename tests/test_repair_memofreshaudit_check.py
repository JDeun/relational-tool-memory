"""Synthetic timing and direct-reader checks under mixed audit outcomes."""

import unittest

import numpy as np
from rtm_repair_memofreshaudit_check import check


def fixture():
    rng = np.random.default_rng(205)
    group = rng.permutation(np.repeat(np.arange(16), 8))
    target = rng.integers(2, size=(128, 8))
    excluded = rng.integers(8, size=(2, 128))
    reply = target[np.arange(128), excluded]
    keep = np.arange(8) != excluded[..., None]
    weights = np.array(
        [
            [
                [1 / 16, 7 / 8, 1 / 16],
                [0, 0.5, 0.5],
                [0, 0, 1],
                [0, 1, 0],
                [0.25, 0.5, 0.25],
                [1, 0, 0],
            ],
            [
                [0.25, 0.5, 0.25],
                [0, 0.5, 0.5],
                [0, 0, 1],
                [0, 1, 0],
                [0.25, 0.5, 0.25],
                [1, 0, 0],
            ],
        ]
    )
    table = np.broadcast_to(
        ~target[None, :, None, :, None].astype(bool), (2, 128, 3, 8, 26)
    ).copy()
    # The queried decision always fails. The slot needs a correct reply.
    # Off works when unchecked for model 0 and on good replies for model 1.
    for m, i in np.ndindex(2, 128):
        good, wrong = 1 + reply[m, i], 2 - reply[m, i]
        table[m, i, good, :, 0] ^= keep[m, i]
        table[m, i, good if m else 0, :, 1] ^= keep[m, i]
        if group[i] % 8 < 4:
            table[m, i, good, :, 2] ^= keep[m, i]
        else:
            table[m, i, wrong, :, 25] ^= keep[m, i]
    rate = np.zeros((2, 2, 6, 26))
    rate[..., 0] = weights[:, None, :, 1]
    rate[:, 0, :, 1] = weights[:, :, 0]
    rate[:, 1, :, 1] = weights[:, :, 1]
    rate[..., 2] = weights[:, None, :, 1] / 2
    rate[..., 25] = weights[:, None, :, 2] / 2
    delta = np.array(
        [
            [
                [3 / 8, 7 / 8, 3 / 8, 7 / 8, 13 / 16, 3 / 8],
                [3 / 8, 7 / 8, 3 / 8, 7 / 8, 0, 3 / 8],
            ],
            [[0, 0.5, 0, 0.5, 0.25, 0], [0, 0.5, 0, 0.5, 0, 0]],
        ]
    )
    interval = np.repeat(delta[..., None], 2, axis=-1)
    # The two competing direct readers favor opposite reply branches and
    # complementary families. Each can pick a different policy in each draw.
    draws = np.random.default_rng(822704).integers(8, size=(4096, 2, 8))
    first = (draws < 4).mean(axis=(1, 2))
    winner = np.maximum(first, 1 - first)
    for env, base in enumerate((7 / 8, 0.5)):
        interval[env, :, 5] = np.percentile(base - winner, [2.5, 97.5])
    score = {
        "rate": rate,
        "delta": delta,
        "interval": interval,
        "timely": np.array([[True, True], [False, False]]),
        "internal": np.array([[True, False], [False, False]]),
    }
    return weights, table, reply, target, keep, group, score


class FreshAuditCheckTest(unittest.TestCase):
    def test_branch_order_and_reselection_across_all_policies(self):
        args = fixture()
        actual = check(*args)
        for key, value in args[-1].items():
            np.testing.assert_array_equal(actual[key], value)
        self.assertLess(actual["interval"][0, 0, 5, 0], actual["delta"][0, 0, 5])

    def test_single_missed_decision_and_timing_gate(self):
        weights, table, reply, target, keep, group, score = fixture()
        # A reader with six correct decisions in every branch never counts.
        six = keep & (keep.cumsum(axis=-1) <= 6)
        table[..., 5] ^= six[:, :, None, :]
        # Tie the pooled strategy. Even the otherwise winning reader is blocked.
        weights[0, 1] = weights[0, 0]
        score["rate"][0, :, 1] = score["rate"][0, :, 0]
        score["delta"][0, :, 0] = 0
        score["interval"][0, :, 0] = 0
        score["timely"][0] = False
        score["internal"][0] = False
        check(weights, table, reply, target, keep, group, score)

    def test_reject_tampering_and_invalid_mixture(self):
        args = fixture()
        args[-1]["interval"][1, 0, 2, 0] += 1e-10
        with self.assertRaisesRegex(AssertionError, "interval"):
            check(*args)
        args[0][1, 0] = [-0.5, 1, 0.5]
        with self.assertRaisesRegex(ValueError, "probabilities"):
            check(*args)
