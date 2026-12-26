"""Independent closed-form synthetic distributions for the window audit."""

import unittest
from math import comb

import numpy as np
from rtm_repair_window_check import verify


def fixture(window):
    bias = np.array([0.90, 0.76])
    d = (1 - bias**6) / 2
    confidence = 0.5 + bias**4 / (1 + bias**6)
    mass = np.empty((2, 384, window + 1))
    buy = np.empty(window + 1, dtype=bool)
    for k in range(window + 1):
        weights = d**k * (1 - d) ** (window - k + 1)
        buy[k] = np.average(confidence, weights=weights) < 0.86

    def binomial(n, p):
        return np.array([comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)])

    for order in range(2):
        initial, alternate = d[order], d[1 - order]
        mass[order, :128] = binomial(window, initial)
        for offset in range(128):
            new = min(offset, window)
            old = window - new
            mass[order, 128 + offset] = np.convolve(
                binomial(old, initial), binomial(new, alternate)
            )
            mass[order, 256 + offset] = np.convolve(
                binomial(old, alternate), binomial(new, initial)
            )
    return mass, buy


class RepairWindowCheckTest(unittest.TestCase):
    def test_both_schedules_all_registered_windows(self):
        for window in (8, 32, 128):
            with self.subTest(window=window):
                pmf, buy = fixture(window)
                self.assertLessEqual(verify(window, pmf, buy), 1e-12)

    def test_reject_current_in_history_and_wrong_order(self):
        pmf, buy = fixture(8)
        with self.assertRaisesRegex(ValueError, "Prior-window"):
            verify(8, pmf[::-1], buy)
        for row in (128, 256):
            wrong = pmf.copy()
            wrong[1, row] = pmf[1, row + 1]
            with self.assertRaisesRegex(ValueError, "Prior-window"):
                verify(8, wrong, buy)

    def test_tail_actions_and_small_pmf_error(self):
        pmf, buy = fixture(32)
        for index in (0, 32, int(np.argmax(buy))):
            wrong = buy.copy()
            wrong[index] = not wrong[index]
            with self.assertRaisesRegex(ValueError, "inspection"):
                verify(32, pmf, wrong)
        pmf[0, -1, 7:9] += np.array([2e-12, -2e-12])
        with self.assertRaisesRegex(ValueError, "Prior-window"):
            verify(32, pmf, buy)

    def test_malformed_input(self):
        pmf, buy = fixture(8)
        for args in (
            (8, pmf[:, 1:], buy),
            (8, pmf, buy.astype(int)),
            (8, pmf, buy[1:]),
            (8, np.full_like(pmf, np.nan), buy),
            (8, pmf / 2, buy),
            (8.0, pmf, buy),
            (0, pmf, buy),
            (129, pmf, buy),
        ):
            with self.assertRaises(ValueError):
                verify(*args)
