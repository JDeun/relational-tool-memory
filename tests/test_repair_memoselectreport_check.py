"""Synthetic policy mixtures with distinct replies and paired direct controls."""

import unittest

import numpy as np
from rtm_repair_memoselectreport_check import check


def fixture():
    rng = np.random.default_rng(493)
    group, rank = divmod(rng.permutation(128), 8)
    target = rng.integers(2, size=(128, 8))
    queried = rng.integers(8, size=(2, 128))
    reply = target[np.arange(128), queried]
    keep = np.arange(8) != queried[..., None]
    table = np.broadcast_to(
        ~target.astype(bool)[None, :, None, :, None], (2, 128, 3, 8, 26)
    ).copy()
    weights = np.zeros((2, 2, 128, 6, 3))
    p = np.array([[7 / 8, 1 / 2], [5 / 8, 7 / 8]])
    # Policy 1 always wins, yet is not part of the selective gate. The
    # successful branch alternates across sentences and backbones.
    expected = np.broadcast_to([0, 1, 1 / 2, 1 / 4, 0, 3 / 8], (2, 2, 6)).copy()
    expected[..., 0] = p
    for m, i in np.ndindex(2, 128):
        inverted = (rank[i] + m) % 2
        good = 1 + (reply[m, i] ^ inverted)
        weights[:, m, i, :, 1 + inverted] = expected[:, m]
        weights[:, m, i, :, 0] = 1 - expected[:, m]
        table[m, i, good, :, 0] ^= keep[m, i]
        # A perfect off reader must not leak into direct comparisons.
        table[m, i, :, :, 1] ^= keep[m, i]
        if group[i] % 8 < 4:
            table[m, i, good, :, 2] ^= keep[m, i]
        else:
            table[m, i, 0, :, 25] ^= keep[m, i]
    rate = np.zeros((2, 2, 6, 26))
    rate[..., 0] = expected
    rate[..., 1] = 1
    rate[..., 2] = expected / 2
    rate[..., 25] = (1 - expected) / 2
    delta = p[..., None] - np.array([1, 1 / 2, 1 / 4, 0, 3 / 8, 1 / 2])
    interval = np.repeat(delta[..., None], 2, axis=-1)
    draw = np.random.default_rng(824804).integers(8, size=(4096, 2, 8))
    left = (draw < 4).mean(axis=(1, 2))
    # Reader 2 wins its families with policy 1, reader 25 with policy 4.
    best = np.maximum(left, 1 - left)
    for env, m in np.ndindex(2, 2):
        interval[env, m, 5] = np.percentile(p[env, m] - best, [2.5, 97.5])
    score = {
        "rate": rate,
        "delta": delta,
        "interval": interval,
        "selective": np.array([[True, False], [True, True]]),
        "internal": np.array([[True, False], [False, True]]),
    }
    return weights, table, reply, target, keep, group, score


class ReportCheckTest(unittest.TestCase):
    def test_word_specific_weights_and_direct_policy_reselection(self):
        args = fixture()
        z = check(*args)
        for key, value in args[-1].items():
            np.testing.assert_array_equal(z[key], value)
        self.assertTrue((z["delta"][..., 0] < 0).all())
        self.assertLess(z["interval"][1, 0, 5, 0], 0)

    def test_each_required_policy_can_block_internal(self):
        for index in range(2, 6):
            args = fixture()
            weights, z = args[0], args[-1]
            # Keep the two direct optima intact for the tie test.
            if index == 4:
                weights[0, 0, :, 5] = weights[0, 0, :, 4]
                z["rate"][0, 0, 5] = z["rate"][0, 0, 4]
                z["delta"][0, 0, 4] = z["interval"][0, 0, 4] = 7 / 8
            weights[0, 0, :, index] = weights[0, 0, :, 0]
            z["rate"][0, 0, index] = z["rate"][0, 0, 0]
            z["delta"][0, 0, index - 1] = z["interval"][0, 0, index - 1] = 0
            z["selective"][0, 0] = z["internal"][0, 0] = False
            check(*args)

    def test_six_hits_are_insufficient_and_queried_rows_are_ignored(self):
        args = fixture()
        _, table, _, _, keep, _, _ = args
        table[..., 8] ^= (keep & (keep.cumsum(axis=2) <= 6))[:, :, None]
        table ^= ~keep[:, :, None, :, None]
        check(*args)

    def test_invalid_probability_and_score(self):
        args = fixture()
        args[-1]["delta"][1, 0, 0] += 1e-10
        with self.assertRaisesRegex(AssertionError, "delta"):
            check(*args)
        args[0][0, 1, 50, 4] = 0
        with self.assertRaisesRegex(ValueError, "probabilities"):
            check(*args)
