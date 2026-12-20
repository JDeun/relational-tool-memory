import unittest
from collections import defaultdict
from functools import cache
from math import comb

import numpy as np
import rtm_carry_online_budget_confirmation_source_stop_reference as m


def probability(n, k, rate):
    return comb(n, k) * rate**k * (1 - rate) ** (n - k)


@cache
def terminal(old, recent, depth, rate):
    """Enumerate labels, votes, check prices and observed signals directly."""

    def evidence(total, correct):
        return 0.8 / comb(total, old + recent + correct) + 0.2 / comb(
            total, 8 - old + recent + correct
        )

    result = 0.0
    for n in (9, 11, 12):
        total = n + 12 + depth
        for ones in range(n + 1):
            pos = evidence(total, ones)
            p = pos / (pos + evidence(total, n - ones))
            signal = 0.88 * p + 0.12 * (1 - p)
            yes = 0.88 * p / signal
            no = 0.12 * p / (1 - signal)
            gain = signal * (yes - p) ** 2 + (1 - signal) * (no - p) ** 2
            for label in (0, 1):
                mass = probability(n, ones if label else n - ones, rate)
                for price in (0.03, 0.16):
                    if gain > price:
                        prob = 0.88 if label else 0.12
                        loss = (
                            prob * (yes - label) ** 2
                            + (1 - prob) * (no - label) ** 2
                            + price
                        )
                    else:
                        loss = (p - label) ** 2
                    result += mass * loss / 12
    return result


def forward(policy, rate, reverse, length):
    """Push mass forward and charge the final depth, independently of backward DP."""
    active = {
        (i, j): probability(8, i, 1 - rate if reverse else rate)
        * probability(4, j, rate)
        for i in range(9)
        for j in range(5)
    }
    result = 0.0
    for d in range(9):
        next_states = defaultdict(float)
        for (i, j), mass in active.items():
            if mass == 0:
                continue
            if d == 8 or not policy[d, i, j]:
                result += mass * (terminal(i, j, d, rate) + 0.015 * d / length)
            else:
                next_states[i, j] += mass * (1 - rate)
                next_states[i, j + 1] += mass * rate
        active = next_states
    return result


class StopReference(unittest.TestCase):
    def test_mixed_policy_against_forward_enumeration(self):
        policy = np.random.default_rng(111).random((4, 9, 9, 13)) < 0.59
        rates = np.array([0.27, 0.73])
        got = m.reference(policy, rates)
        self.assertEqual(got.dtype, np.float64)
        self.assertEqual(got.shape, (4, 2, len(rates)))
        for l, length in enumerate((1, 4, 16, 64)):
            for r in (0, 1):
                for i, q in enumerate(rates.tolist()):
                    expected = forward(policy[l], q, r, length)
                    self.assertAlmostEqual(got[l, r, i], expected, delta=1e-12)

    def test_endpoint_rates_and_terminal_action(self):
        policy = np.ones((4, 9, 9, 13), dtype=bool)
        rates = np.array([0.0, 1.0])
        got = m.reference(policy, rates)
        policy[:, 8] = False
        np.testing.assert_array_equal(m.reference(policy, rates), got)
        for l, length in enumerate((1, 4, 16, 64)):
            for r in (0, 1):
                for q in (0, 1):
                    ref = terminal(8 * (q ^ r), 12 * q, 8, q) + 8 * 0.015 / length
                    self.assertAlmostEqual(got[l, r, q], ref, delta=1e-12)

    def test_never_open_hides_future_decisions(self):
        policy = np.zeros((4, 9, 9, 13), dtype=bool)
        x = m.reference(policy, [0.5])
        policy[:, 1:] = True
        policy[:, 0, :, 5:] = True
        np.testing.assert_array_equal(x, m.reference(policy, [0.5]))
        np.testing.assert_allclose(x, x[0, 0, 0], rtol=0, atol=1e-14)
        self.assertAlmostEqual(
            x[0, 0, 0], forward(policy[0], 0.5, False, 1), delta=1e-12
        )

    def test_bad_inputs(self):
        good = np.zeros((4, 9, 9, 13), dtype=bool)
        for policy in (good[0], good[:, :8], good.astype(int)):
            with self.assertRaises(ValueError):
                m.reference(policy, [0.17])
        for q in ([], 0.2, [np.nan], [[0.5]], [-0.2], [1.2]):
            with self.assertRaises(ValueError):
                m.reference(good, q)


if __name__ == "__main__":
    unittest.main()
