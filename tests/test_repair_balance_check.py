"""Analytic path parity checks independent of latent-state enumeration."""

import unittest
from fractions import Fraction
from itertools import product
from math import prod

import numpy as np
import rtm_repair_balance_check as balance
import rtm_repair_bridge_check as original
import rtm_repair_bridge_oracle as oracle


def fixture(percent):
    grid = np.array(list(product(range(3), *[(-1, 1)] * 7)))
    pair, raw, hist = grid[:, 0], grid[:, 1], grid[:, 2:]
    bias = 1 - 2 * percent / 100
    agree = (1 + bias**6) / 2
    certainty = 0.5 + bias**4 / (2 * agree)
    pick = hist[:, :3].prod(axis=1) * raw
    same = pick == hist[:, 3:].prod(axis=1) * raw
    p = np.where(same, 0.5 + pick * (certainty - 0.5), 0.5)
    prob = np.broadcast_to(p, (2, 9, 384)).copy()
    prob[:, 7] = raw == 1
    prob[:, 8] = 0.5
    buy = np.ones_like(prob, dtype=bool)
    if percent == 5:
        buy[:, :7] = ~same
    buy[:, 7] = False

    accuracy = 0.5 + bias**4 / 2
    brier = 0.25 - agree * (certainty - 0.5) ** 2
    rate = 1 - agree if percent == 5 else 1.0
    failure = (1 - rate) * (1 - certainty) + 0.1 * rate
    metrics = np.empty((2, 9, 3, 5))
    metrics[:] = [accuracy, brier, rate, failure, failure + 0.04 * rate]
    metrics[:, 7] = [0.5, 0.5, 0, 0.5, 0.5]
    metrics[:, 8] = [0.5, 0.25, 1, 0.1, 0.14]
    return hist, raw, pair, prob, buy, metrics


class RepairBalanceCheckTest(unittest.TestCase):
    def test_default_reference_unchanged(self):
        self.assertEqual(balance.optimum(5), oracle.optimum())
        self.assertEqual(balance.optimum(5)["cost"], Fraction(4380469, 50000000))
        args = fixture(5)
        self.assertEqual(balance.check(*args, 5), original.check(*args))

    def test_all_histories_with_twelve_percent_noise(self):
        bias = Fraction(19, 25)
        rows = oracle.distribution(12)
        self.assertEqual(len(rows), 64)
        for h, (m, p) in rows.items():
            a, b = prod(h[:3]), prod(h[3:])
            self.assertEqual(m, (1 + a * b * bias**6) / 64)
            self.assertEqual(2 * p - 1, (a + b) * bias**4 / (1 + a * b * bias**6))
            self.assertLess(max(p, 1 - p), Fraction(86, 100))
        optimum = balance.optimum(12)
        self.assertEqual(
            optimum, {"buy": 1, "error": Fraction(1, 10), "cost": Fraction(7, 50)}
        )
        self.assertTrue(all(isinstance(x, Fraction) for x in optimum.values()))
        args = fixture(12)
        self.assertLess(balance.check(*args, np.int64(12)), 1e-12)
        with self.assertRaises(ValueError):
            balance.check(*args, 5)

    def test_wrong_verifier_rejected(self):
        args = fixture(12)
        args[-1][:, 8, :, 3:] = [0.12, 0.16]
        with self.assertRaisesRegex(ValueError, "discrepancy"):
            balance.check(*args, 12)

    def test_invalid_noise(self):
        args = fixture(5)
        for x in (0, 10, True, "12", 5.0, 12.5):
            with self.subTest(rate=x), self.assertRaises(ValueError):
                balance.optimum(x)
            with self.subTest(rate=x), self.assertRaises(ValueError):
                balance.check(*args, x)
