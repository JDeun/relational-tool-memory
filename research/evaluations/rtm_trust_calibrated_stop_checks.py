"""Counterexamples, exact two-level agreement, and independent forward validation."""

import unittest
from itertools import product

import numpy as np
import rtm_trust_calibrated_stop as policy


class Stopping(unittest.TestCase):
    def test_equal_noise(self):
        f = np.array([[0.8, 0.2], [0.2, 0.8]])
        for k in range(9):
            h = [1] * k + [-1] * (8 - k)
            lookup = policy.prior.table(k)
            p = policy.probabilities(f)
            tree, value = policy.tree(policy.starting(p, h), p)
            for (n, j), stop in lookup.items():
                decision, rate = tree[n - j, j]
                self.assertEqual(decision, stop)
                self.assertAlmostEqual(rate, policy.prior.estimate(k, n, j))
            self.assertLess(value, 0.25)

    def test_boundaries(self):
        np.testing.assert_array_equal(
            policy.levels([-3, -np.log(3), 0, np.log(3)], 4), range(4)
        )
        freq = np.full((2, 4), 0.25)
        p = policy.probabilities(freq)
        t, value = policy.tree(policy.starting(p, None), p)
        self.assertEqual(len(t), 495)
        self.assertEqual(value, 0.25)
        self.assertEqual(policy.walk(t, 4, []), (0, 0.5))

    def test_forward(self):
        freq = np.array([[0.8, 0.2], [0.15, 0.85]])
        p = policy.probabilities(freq)
        prior = policy.starting(p, [-1] * 8)
        t, value = policy.tree(prior, p)
        total = 0.0
        for seq in product((0, 1), repeat=8):
            logs = np.empty(8)
            logs[list(policy.ORDER)] = np.array(seq) * 2 - 1
            n, mean = policy.walk(t, 2, logs)
            prob = prior * p[:, seq].prod(axis=1)
            conditional = policy.GRID * (1 - mean) ** 2 + (1 - policy.GRID) * mean**2
            total += prob @ (conditional + policy.COST * n)
            logs[list(policy.ORDER[n:])] *= -1
            self.assertEqual((n, mean), policy.walk(t, 2, logs))
        self.assertAlmostEqual(value, total)
