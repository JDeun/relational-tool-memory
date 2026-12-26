"""Synthetic block policies checked against explicit event and binomial sums."""

import unittest
from math import comb

import numpy as np
from rtm_repair_invert_check import verify


def fixture():
    # Heterogeneous conditional error rates also expose a swapped flip axis.
    prob = np.array([0.5, 0.01, 0.97, 0.6, 0.0, 1.0])
    weight = np.array(
        [
            [[1, 0], [0, 3]],
            [[20, 3], [2, 1]],
            [[1, 0], [25, 4]],
            [[5, 2], [5, 0]],
            [[16, 0], [0, 1]],
            [[0, 2], [8, 1]],
        ],
        dtype=float,
    )
    return prob, weight / weight.sum()


def alternate(p, weight, n):
    result = np.zeros((2, 4))
    for flipped in (0, 1):
        events = [
            (p[i], fault ^ flipped, fault ^ flipped ^ error, weight[i, fault, error])
            for i, fault, error in np.ndindex(weight.shape)
        ]
        agreement = sum(m for x, _, report, m in events if int(x >= 0.5) == report)
        for k in range(n + 1):
            mass = comb(n, k) * agreement**k * (1 - agreement) ** (n - k)
            odds = (0.74 / 0.26) ** (2 * k - n)
            result[flipped, 3] += mass * ((odds < 1) != flipped)
            for x, fault, report, m in events:
                p1 = (odds * x + (1 - x)) / (1 + odds)
                purchase = 0.14 < p1 < 0.86
                final = report if purchase else int(p1 >= 0.5)
                result[flipped, 0] += (
                    mass
                    * m
                    * (n * (report != fault) + (64 - n) * (final != fault))
                    / 64
                )
                result[flipped, 1] += mass * m * (n + (64 - n) * purchase) / 64
        result[flipped, 2] = result[flipped, 0] + result[flipped, 1] / 25
    return result


class RepairInvertCheckTest(unittest.TestCase):
    def test_independent_binomial_for_registered_prefixes(self):
        p, weight = fixture()
        for n in (4, 12, 24):
            with self.subTest(prefix=n):
                self.assertLess(verify(p, weight, alternate(p, weight, n), n), 1e-11)

    def test_uninformative_reader_and_even_tie(self):
        p = np.array([0.5])
        weight = np.array([[[0.45, 0.05], [0.45, 0.05]]])
        # At two agreements out of four choose normal, even in the inverted world.
        values = np.array([[0.1, 1, 0.14, 5 / 16], [0.1, 1, 0.14, 11 / 16]])
        self.assertLess(verify(p, weight, values, 4), 1e-12)
        values[:, -1] = 0.5
        with self.assertRaises(ValueError):
            verify(p, weight, values, 4)

    def test_perfect_first_check_still_paid_and_no_future_feedback(self):
        p = np.array([1.0, 0.0])
        weight = np.array([[[0, 0], [0.5, 0]], [[0.5, 0], [0, 0]]])
        for n in (1, 4, 64):
            share = 1 if n == 1 else n / 64
            values = np.array([[0, share, 0.04 * share, 0]] * 2)
            self.assertLess(verify(p, weight, values, n), 1e-12)

    def test_reject_single_metric_change(self):
        p, weight = fixture()
        values = alternate(p, weight, 12)
        for i, j in np.ndindex(values.shape):
            wrong = values.copy()
            wrong[i, j] += 1e-9
            with self.subTest(row=i, column=j), self.assertRaises(ValueError):
                verify(p, weight, wrong, 12)

    def test_bad_contract(self):
        p, weight = fixture()
        values = alternate(p, weight, 4)
        for args in (
            (p, weight, values, 65),
            (p, weight, values, 4.0),
            (p, weight, values, -1),
            (p[:, None], weight, values, 4),
            (p + 1, weight, values, 4),
            (p, weight * 2, values, 4),
            (p, weight[:, 0], values, 4),
            (p, weight, values.T, 4),
            (p, weight, np.full_like(values, np.nan), 4),
        ):
            with self.assertRaises(ValueError):
                verify(*args)
