"""Falsification checks for the sign-restricted calibration envelope."""

import itertools
import unittest

import numpy as np
import rtm_carry_delivery_reliability_range as calc


class CalibrationTests(unittest.TestCase):
    def test_numerical_envelope(self):
        rng = np.random.default_rng(2016)
        levels = np.linspace(0, 1, 6)
        score = np.array([-3.0, -1.0, -1.0, 0.0, 2.0, 7.0])
        for _ in range(8):
            state = rng.uniform(size=(6, 3))
            z, a, b = state.T
            keep = a + z * (b - a)
            y = rng.integers(2, size=6)
            w = rng.dirichlet(np.ones(6))
            r = calc.envelope(score, state, keep, y, w)
            monotone = list(itertools.combinations_with_replacement(levels, 2))
            shifts = np.array(
                [
                    [-d, -c, -c, 0, e, f]
                    for (c, d), (e, f) in itertools.product(monotone, repeat=2)
                ]
            )
            pred = keep + calc.change(z, shifts) * (b - a)
            gain = ((keep - y) ** 2 - (pred - y) ** 2) @ w
            self.assertGreaterEqual(r["bound"] + 1e-13, gain.max())
            self.assertLessEqual(r["bound"], r["signOnly"])

    def test_strict_ties_and_zero(self):
        z = np.full((2, 3), [0.5, 0.0, 1.0])
        p = np.full(2, 0.5)
        y = np.array([1, 0])
        w = np.array([0.5, 0.5])
        tied = calc.envelope(np.ones(2), z, p, y, w)
        self.assertLess(tied["bound"], 0.002)
        self.assertGreater(tied["signOnly"], 0.08)
        self.assertEqual(calc.envelope(np.zeros(2), z, p, y, w)["bound"], 0.0)
