"""Synthetic R8127 checks without the decision or scoring implementation."""

import unittest

import numpy as np
from rtm_repair_memopairwrite_check import check


def fixture():
    keys = np.zeros((1536, 8), dtype=np.int64)
    match = np.zeros(1536, dtype=np.int64)
    target = np.empty((32, 4, 2, 2), dtype=np.int64)
    for g, state, order, q in np.ndindex(target.shape):
        old = (g // 2) % 2
        a, b = divmod(state, 2)
        records = ((0, a), (1, 1 - b))
        source = q ^ (g % 2)
        row = 512 + g * 16 + state * 4 + order * 2 + q
        keys[row] = [old, 1, 1, g % 2, *records[order], *records[1 - order]]
        match[row] = source ^ order
        target[g, state, order, q] = 6 + (old ^ (a, b)[source])
    keys[1024:] = keys[512:1024]
    match[1024:] = match[512:1024]

    amount = np.broadcast_to(13 - target[..., None], (2, 2, 32, 4, 2, 2, 22)).copy()
    wins = np.zeros((2, 2, 32, 22), dtype=bool)
    wins[..., 0] = True
    wins[..., 7] = True
    wins[0, 0, :, 1] = True
    wins[:, 1, :16, 1] = True
    wins[..., ::2, 3] = True
    wins[..., ::2, 8] = True
    wins[..., 1::2, 21] = True
    amount[:] = np.where(wins[:, :, :, None, None, None, :], target[..., None], amount)

    # The old amount is right on unchanged rows, while selecting the other
    # request's amount succeeds only when both services have the same outcome.
    amount[..., 2] = target[:, :1]
    amount[..., 4] = target[..., ::-1]
    # A single miss per English pair must cost this model 16 complete pairs.
    amount[1, 1, :16, 0, 0, 0, 0] = 13 - target[:16, 0, 0, 0]
    wins[1, 1, :16, 0] = False
    counts = wins.sum(2)
    language = np.stack((wins[:, :, :16].sum(2), wins[:, :, 16:].sum(2)), axis=2)
    language_accuracy = language / 16
    language_accuracy[..., [2, 4]] = 0.5
    language_accuracy[1, 1, 0, 0] = 15 / 16
    accuracy = language_accuracy.mean(2)
    change = np.repeat(accuracy[:, :, None], 2, axis=2)
    equal = change.copy()
    change[:, :, :, 2] = [1, 0]
    equal[:, :, :, 4] = [1, 0]
    change[1, 1, :, 0] = equal[1, 1, :, 0] = [15 / 16, 1]

    # Within each language, direct methods 8 and 21 cover opposite parities.
    # The hardest rival is determined by the majority in each paired draw.
    draws = np.random.default_rng(812202).integers(16, size=(4096, 2, 16))
    odd = (draws % 2).mean((1, 2))
    bounds = [0.025, 0.975]
    ci = np.array(
        [
            [0.5, 0.5],
            [1, 1],
            np.quantile(np.minimum(odd, 1 - odd), bounds),
            np.quantile(odd, bounds),
        ]
    )
    score = {
        "wins": wins,
        "counts": counts,
        "accuracy": accuracy,
        "language": language,
        "languageAccuracy": language_accuracy,
        "change": change,
        "equal": equal,
        "regression": counts[:, 0] - counts[:, 1],
        "plainGap": np.array([0, 32]),
        "delta": np.array([[0.5, 1, 0.5, 0.5], [0, 0.5, 0, 0]]),
        "interval": np.stack((ci, ci - 0.5)),
        "flipCounts": np.full((2, 2), 32),
        "flipAccuracy": np.ones((2, 2)),
    }
    return amount, keys, match, score


class CheckPairWrite(unittest.TestCase):
    def test_answers_splits_and_stratified_reselection(self):
        amount, keys, match, score = fixture()
        result = check(amount, keys, match, score)
        for name in ("counts", "delta", "interval"):
            np.testing.assert_array_equal(result[name], score[name])
        self.assertLess(result["interval"][0, 2, 1], result["interval"][0, 3, 1])

    def test_reject_changed_answers_or_observations(self):
        amount, keys, match, score = fixture()
        amount[0, 1, 0, 0, 1, 0, 6] = 13 - amount[0, 1, 0, 0, 1, 0, 6]
        with self.assertRaises(AssertionError):
            check(amount, keys, match, score)
        amount, keys, match, score = fixture()
        for source, index in ((keys, (512, 5)), (match, 1026)):
            source[index] ^= 1
            with self.assertRaises(AssertionError):
                check(amount, keys, match, score)
            source[index] ^= 1
        match[[512, 1024]] ^= 1
        with self.assertRaises(AssertionError):
            check(amount, keys, match, score)

    def test_detect_corrupted_scores(self):
        amount, keys, match, score = fixture()
        for name, values in score.items():
            with self.subTest(field=name):
                corrupted = values.copy()
                corrupted.flat[0] = 0 if corrupted.flat[0] else 1
                with self.assertRaises(AssertionError):
                    check(amount, keys, match, dict(score, **{name: corrupted}))

    def test_invalid_inputs(self):
        amount, keys, match, score = fixture()
        with self.assertRaises(ValueError):
            check(amount, keys, match[512:], score)
        amount[0, 0, 0, 0, 0, 0, 0] = 8
        with self.assertRaises(ValueError):
            check(amount, keys, match, score)
