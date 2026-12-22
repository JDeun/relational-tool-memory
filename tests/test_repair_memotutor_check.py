"""Synthetic audit of per-seed joint decisions and conditional response use."""

import unittest

import numpy as np
from rtm_repair_memotutor_check import check


def fixture():
    rng = np.random.default_rng(304)
    group, position = divmod(rng.permutation(128), 8)
    target = rng.integers(2, size=(128, 8))
    query = rng.integers(8, size=(2, 128))
    keep = np.arange(8) != query[..., None]
    reply = target[np.arange(128), query]
    # Each row gives the exact number of successful seeds for a particular arm,
    # in the order truthful, unchecked and inverted.
    successes = np.array([[1, 2, 3], [2, 0, 1], [3, 0, 0], [5, 4, 3]])
    logits = np.empty((2, 5, 4, 128, 3, 8))
    readers = np.zeros((2, 128, 8, 25), bool)
    for model, word in np.ndindex(2, 128):
        good = target[word].astype(float)
        # Zero must be classified as negative. The queried state is wrong in
        # every branch, and a single retained error must spoil the whole word.
        good[query[model, word]] = 1 - good[query[model, word]]
        bad = good.copy()
        row = (query[model, word] + 1) % 8
        bad[row] = 1000 * (1 - 2 * target[word, row])
        actual = 1 + reply[model, word]
        for j, branch in enumerate((actual, 0, 3 - actual)):
            for arm, n in enumerate(successes[:, j]):
                logits[model, :n, arm, word, branch] = good
                logits[model, n:, arm, word, branch] = bad
        readers[model, word] = ~target[word, :, None].astype(bool)
        if position[word] < 2:
            readers[model, word, :, 0] = good
        active = 1 if group[word] % 8 < 4 else 24
        readers[model, word, :, active] = good

    rate = np.stack([successes / 5] * 2)
    delta = np.array([[0.8, 0.6, 0.4, 0.2, 0.4, 0.75, 0.5]] * 2)
    interval = np.repeat(delta[..., None], 2, axis=-1)
    samples = np.random.default_rng(822404).integers(8, size=(4096, 2, 8))
    first = (samples < 4).sum(axis=(1, 2))
    interval[:, 6] = np.percentile(np.minimum(first, 16 - first) / 16, [2.5, 97.5])
    score = {
        "rate": rate,
        "delta": delta,
        "interval": interval,
        "improved": np.ones(2, bool),
        "usesReply": np.ones(2, bool),
        "ahead": np.ones(2, bool),
    }
    return logits, reply, target, keep, group, readers, score


class TutorCheckTest(unittest.TestCase):
    def test_joint_decisions_branches_and_direct_reselection(self):
        args = fixture()
        result = check(*args)
        for key, value in args[-1].items():
            np.testing.assert_array_equal(result[key], value)
        self.assertLess(result["interval"][0, 6, 0], 0.5)

    def test_independent_gates_and_per_model_ties(self):
        args = fixture()
        logits, reply, target, _, _, readers, score = args
        # Tie the candidate on arm 0 only for the first backbone.
        logits[0, :, 0] = logits[0, :, 3]
        score["rate"][0, 0] = score["rate"][0, 3]
        score["delta"][0, 0] = score["interval"][0, 0] = 0
        score["improved"][0] = False
        # The second backbone no longer benefits from using the check.
        for i, answer in enumerate(reply[1]):
            logits[1, :, 3, i, 0] = logits[1, :, 3, i, 1 + answer]
        score["rate"][1, 3, 1] = 1
        score["delta"][1, 3] = score["interval"][1, 3] = 0
        score["usesReply"][1] = False
        readers[1, ..., 0] = target
        score["delta"][1, 5] = score["interval"][1, 5] = 0
        score["ahead"][1] = False
        check(*args)

    def test_single_seed_small_gap_and_concentrated_gain(self):
        args = fixture()
        logits, reply, _, _, group, _, score = args
        # One extra lost seed in each family gives a 2.5 point gap, enough
        # for an arm comparison but below the reply-use threshold.
        first = np.unique(group, return_index=True)[1]
        for word, answer in enumerate(reply[0]):
            if word not in first:
                logits[0, 4, 3, word, 0] = logits[0, 4, 3, word, 1 + answer]
        score["rate"][0, 3, 1] = 1 - 1 / 40
        score["delta"][0, 3] = score["interval"][0, 3] = 1 / 40
        score["usesReply"][0] = False
        # Concentrate a gap of the same size in one Korean family. Its
        # uncertainty interval includes zero, preventing an improvement claim.
        for word, answer in enumerate(reply[1]):
            branch = 1 + answer
            if group[word] != 11:
                logits[1, :, 2, word, branch] = logits[1, :, 3, word, branch]
        draws = np.random.default_rng(822404).integers(8, size=(4096, 2, 8))
        count = (draws[:, 1] == 3).sum(axis=1)
        score["rate"][1, 2, 0] = 1 - 1 / 40
        score["delta"][1, 2] = 1 / 40
        score["interval"][1, 2] = np.percentile(count / 40, [2.5, 97.5])
        score["improved"][1] = False
        check(*args)

    def test_detect_wrong_numbers_and_bad_inputs(self):
        args = fixture()
        args[-1]["interval"][1, 3, 0] += 1e-10
        with self.assertRaisesRegex(AssertionError, "interval"):
            check(*args)
        args[0][0, 0, 0, 0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            check(*args)
