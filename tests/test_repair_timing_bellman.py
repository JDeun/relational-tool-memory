"""Synthetic checks of inspection timing, hidden-state updates and block renewal."""

import unittest
from functools import cache
from itertools import product

import numpy as np
from rtm_repair_timing_bellman import solve


def scalar_reference(p, weight):
    # Compute the next grid lottery by enumerating fault, report error and
    # direction change. No vector interpolation or stored posterior is used.
    @cache
    def branches(row, k):
        masses = [[0.0, 0.0], [0.0, 0.0]]
        fault = [0.0, 0.0]
        for normal, side, mistake, change in product((0, 1), repeat=4):
            mass = (k if normal else 128 - k) / 128
            mass *= p[row] if side == normal else 1 - p[row]
            mass *= 0.1 if mistake else 0.9
            mass *= 0.02 if change else 0.98
            masses[side ^ mistake][normal ^ change] += mass
            fault[side] += mass
        return masses, min(fault)

    def continue_at(t, available, normal):
        index = normal * 128
        lo = int(index)
        fraction = index - lo
        return (1 - fraction) * value(t, available, lo) + fraction * value(
            t, available, lo + 1
        )

    def actions(t, available, k, row):
        last = (t - 1) % 4 == 0
        masses, risk = branches(row, k)
        normal = sum(branch[1] for branch in masses)
        wait = risk + continue_at(t - 1, last or available, normal)
        buy = 0.1 + 0.04
        for branch in masses:
            probability = sum(branch)
            buy += probability * continue_at(t - 1, last, branch[1] / probability)
        return wait, buy

    @cache
    def value(t, available, k):
        if t == 0:
            return 0.0
        total = 0
        for row, chance in enumerate(weight):
            wait, buy = actions(t, available, k, row)
            if not available:
                best = wait
            elif t % 4 == 1:
                best = buy
            else:
                best = min(wait, buy)
            total += chance * best
        return total

    return value, actions


class TimingBellmanTest(unittest.TestCase):
    def test_enumerated_joint_transitions_across_two_blocks(self):
        p, weight = [0.0, 0.23, 0.95], [0.12, 0.33, 0.55]
        values, savings = solve(p, weight, 8)
        self.assertEqual(values.shape, (9, 2, 129))
        self.assertEqual(savings.shape, (8, 3, 129))
        self.assertEqual(values.dtype, np.float64)
        self.assertEqual(savings.dtype, np.float64)
        value, actions = scalar_reference(p, weight)
        for t, k in product(range(1, 9), (0, 1, 9, 32, 63, 64, 71, 96, 128)):
            for available in (0, 1):
                self.assertAlmostEqual(
                    values[t, available, k], value(t, available, k), places=12
                )
            for row in range(3):
                skip, buy = actions(t, True, k, row)
                self.assertAlmostEqual(savings[t - 1, row, k], skip - buy, places=12)

    def test_exact_quota_for_uninformative_forecasts(self):
        values, savings = solve([0.5], [1], 12)
        np.testing.assert_array_equal(values[0], 0.0)
        for t in range(1, 13):
            for available in (0, 1):
                checks = (t - 1) // 4 + available
                cost = 0.14 * checks + 0.5 * (t - checks)
                np.testing.assert_allclose(values[t, available], cost, atol=1e-14)
            np.testing.assert_allclose(
                savings[t - 1], 0.36 if t % 4 == 1 else 0, atol=1e-14
            )

    def test_forced_purchase_retains_negative_savings(self):
        values, savings = solve([1.0], [1.0], 4)
        np.testing.assert_allclose(values[1, 1], 0.14)
        np.testing.assert_allclose(values[1, 0, [0, 128]], 0)
        np.testing.assert_allclose(savings[0, 0, [0, 128]], -0.14)
        self.assertAlmostEqual(savings[0, 0, 64], 0.36)
        self.assertLess(values[2, 1, 64], values[2, 0, 64])

    def test_many_rows_are_independent_of_order_and_fault_orientation(self):
        p = np.linspace(0, 1, 101)
        weight = np.arange(len(p), dtype=float)
        weight /= weight.sum()
        values, savings = solve(p, weight, 8)
        rev, delta = solve(1 - p[::-1], weight[::-1], 8)
        np.testing.assert_allclose(values, rev, atol=1e-13, rtol=0)
        np.testing.assert_allclose(savings, delta[:, ::-1], atol=1e-13, rtol=0)
        np.testing.assert_allclose(values, values[:, :, ::-1], atol=1e-13, rtol=0)

    def test_invalid_parameters(self):
        for horizon in (-4, 0, 1, 6, 4.0):
            with self.assertRaises(ValueError):
                solve([0.2], [1], horizon)
        for p, weight in (
            ([], []),
            ([0.5], [1, 0]),
            ([[0.3]], [[1]]),
            ([np.nan], [1]),
            ([1.1], [1]),
            ([-0.1], [1]),
            ([0.4, 0.8], [-0.1, 1.1]),
            ([0.9], [0.5]),
            ([0.9], [np.inf]),
        ):
            with self.assertRaises(ValueError):
                solve(p, weight, 4)
