"""Check the exact discrete and convex binding envelopes."""

import itertools
import unittest

import numpy as np
import rtm_carry_online_budget_binding_bound as bound


class TestBindingEnvelope(unittest.TestCase):
    def test_stage_and_point_oracles(self):
        y = np.array([0.0, 1.0, 1.0, 0.0])
        choices = np.array(
            [[0.1, 0.2, 0.9, 0.6], [0.6, 0.8, 0.3, 0.1], [0.4, 0.6, 0.5, 0.8]]
        )
        x = np.stack([choices, choices[::-1]], axis=1)
        for split in range(5):
            late = np.arange(4) >= split
            result = bound.envelope(y, x, late)
            for j in range(2):
                policies = [
                    np.where(late, x[a, j], x[b, j])
                    for a, b in itertools.product(range(3), repeat=2)
                ]
                target = min(np.mean((y - p) ** 2) for p in policies)
                self.assertAlmostEqual(result[j, 1].mean(), target)
                for w in ([0.5, 0.2, 0.3], [0, 1, 0], [1 / 3] * 3):
                    blend = np.array(w) @ x[:, j]
                    self.assertTrue((result[j, 2] <= (y - blend) ** 2 + 1e-14).all())

    def test_reject_nonbinary_or_unbounded(self):
        x = np.ones((3, 1, 2)) * 0.5
        with self.assertRaises(AssertionError):
            bound.envelope(np.array([0.5, 1]), x, np.zeros(2, bool))
        with self.assertRaises(AssertionError):
            bound.envelope(np.array([0, 1]), 3 * x, np.zeros(2, bool))
