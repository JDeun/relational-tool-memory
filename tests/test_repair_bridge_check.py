"""Synthetic coverage and decision checks for the repair bridge."""

import unittest
from itertools import product

import numpy as np
from rtm_repair_bridge_check import check


def fixture():
    rows = np.array(list(product(range(3), *[(-1, 1)] * 7)))
    np.random.default_rng(6155).shuffle(rows)
    pair, raw, hist = rows[:, 0], rows[:, 1], rows[:, 2:]
    # Closed-form sign agreement identities, independent of latent enumeration.
    a = hist[:, :3].prod(axis=1)
    b = hist[:, 3:].prod(axis=1)
    bias = 0.9
    mass = (1 + a * b * bias**6) / 128
    target = (1 + raw * (a + b) * bias**4 / (1 + a * b * bias**6)) / 2

    prob = np.full((2, 9, 384), 0.5)
    prob[:, 0] = target
    prob[:, 1] = 0.86
    prob[:, 2] = 0.14
    prob[:, 3] = np.nextafter(0.86, 0)
    prob[:, 4] = np.where(target > 0.5, 0.5, 0.01)
    prob[0, 5] = np.where(pair == 1, 0.9, 0.7)
    prob[1, 5] = 0.3
    prob[:, 7] = raw == 1
    buy = np.ones_like(prob, dtype=bool)
    buy[:, 0] = a != b
    buy[:, 1:3] = False
    buy[:, 4] = target > 0.5
    buy[0, 5] = pair != 1
    buy[:, 7] = False

    metrics = np.zeros((2, 9, 3, 5))
    for j, (y, weight) in enumerate(zip(target, mass, strict=True)):
        p, pay = prob[:, :, j], buy[:, :, j]
        for label, chance in ((0, 1 - y), (1, y)):
            hit = (p >= 0.5) == label
            fail = np.where(pay, 0.1, ~hit)
            entry = np.stack(
                (hit, (p - label) ** 2, pay, fail, fail + pay / 25), axis=-1
            )
            metrics[:, :, pair[j]] += weight * chance * entry
    return hist, raw, pair, prob, buy, metrics


class RepairBridgeCheckTest(unittest.TestCase):
    def test_shuffled_complete_and_thresholds(self):
        args = fixture()
        self.assertLess(check(*args), 1e-12)
        np.testing.assert_allclose(args[-1][:, 0, :, 4], 0.08760938, atol=1e-13)
        np.testing.assert_allclose(args[-1][:, 7, :, 4], 0.5, atol=1e-13)
        np.testing.assert_allclose(args[-1][:, 8, :, 4], 0.14, atol=1e-13)

    def test_duplicate_even_if_overall_counts_preserved(self):
        hist, raw, pair, *rest = fixture()
        i, j = np.flatnonzero((pair == 2) & (raw == 1))[:2]
        hist[i] = hist[j]
        with self.assertRaisesRegex(ValueError, "history"):
            check(hist, raw, pair, *rest)

    def test_raw_and_pair_coverage(self):
        for index in (1, 2):
            args = fixture()
            args[index][0] = -args[index][0] if index == 1 else (args[index][0] + 1) % 3
            with self.assertRaisesRegex(ValueError, "history"):
                check(*args)

    def test_decision_exceptions_and_strict_cutoff(self):
        args = fixture()
        for arm in (1, 2, 3, 7, 8):
            args[4][0, arm, 0] ^= True
            with self.subTest(arm=arm), self.assertRaisesRegex(ValueError, "decision"):
                check(*args)
            args[4][0, arm, 0] ^= True

    def test_all_score_columns_and_floor(self):
        args = fixture()
        for column in range(5):
            args[-1][1, 5, 2, column] += 1e-8
            with (
                self.subTest(column=column),
                self.assertRaisesRegex(ValueError, "discrepancy"),
            ):
                check(*args)
            args[-1][1, 5, 2, column] -= 1e-8
        args[-1][0, 0, 1, 4] -= 1e-7
        with self.assertRaisesRegex(ValueError, "Bayes"):
            check(*args)

    def test_invalid_arrays(self):
        args = fixture()
        for pos, invalid in (
            (0, args[0][:, :5]),
            (1, np.zeros_like(args[1])),
            (2, args[2].astype(float)),
            (3, np.full_like(args[3], np.nan)),
            (3, args[3] + 1),
            (4, args[4].astype(int)),
            (5, np.full_like(args[5], np.inf)),
        ):
            with self.subTest(pos=pos), self.assertRaises(ValueError):
                check(*args[:pos], invalid, *args[pos + 1 :])
