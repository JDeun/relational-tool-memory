"""Analytic checks for the R1067 trust ceiling."""

import unittest

import numpy as np
import rtm_aligned_trust as trust


class TrustCases(unittest.TestCase):
    def test_simplex(self):
        for x, expected in (
            (np.eye(4), 1 / 16),
            (np.ones((3, 4)), 1.0),
            (np.array([[1.0, 1.0, -1.0, -1.0]]), 0.0),
            (np.array([[0.1, 0.2, 0.4, 0.7]]), 0.01),
        ):
            loss, gap, w = trust.solve(x)
            self.assertAlmostEqual(loss, expected)
            self.assertLess(gap, 1e-12)
            self.assertGreaterEqual(min(w), 0.0)
            self.assertAlmostEqual(w.sum(), 1.0)

    def test_tangent_is_valid(self):
        rng = np.random.default_rng(106701)
        for n in (1, 2, 3, 8, 64):
            for _ in range(20):
                errors = rng.normal(size=(n, 4))
                optimum, gap, w = trust.solve(errors)
                self.assertAlmostEqual(optimum, float(np.mean((errors @ w) ** 2)))
                # Check against a simplex grid independent of the active-face solver.
                grid = (
                    np.array(
                        [
                            (a, b, c, 8 - a - b - c)
                            for a in range(9)
                            for b in range(9 - a)
                            for c in range(9 - a - b)
                        ]
                    )
                    / 8
                )
                self.assertLessEqual(
                    optimum - gap, np.mean((errors @ grid.T) ** 2, 0).min() + 1e-12
                )

    def test_oracle_and_two_non_nested_partitions(self):
        x = np.tile([0.5, 0.0, 0.5, 1.0], (4, 8, 1))
        match = np.array([True, False, True, False])
        phase = np.broadcast_to(np.arange(8) % 2, (4, 8))
        for y, policy, other in (
            (phase, "phase", "scope"),
            (np.repeat(np.array([[0], [0], [1], [1]]), 8, axis=1), "scope", "phase"),
        ):
            v = trust.evaluate(x, y, match, phase, {"unchanged": 0.25})
            self.assertLess(v["identityError"], 1e-12)
            estimates = v["policies"]
            self.assertAlmostEqual(estimates[policy]["brier"], 0.0)
            self.assertAlmostEqual(estimates[other]["brier"], 0.25)
            self.assertAlmostEqual(estimates["request"]["brier"], 0.0)
