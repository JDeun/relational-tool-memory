"""Cross-check the exact removal count and the ID-level derivative."""

import itertools
import unittest

import numpy as np
import rtm_carry_online_current_weakening as trial


class Weakening(unittest.TestCase):
    def test_exclusion(self):
        for x in itertools.product((-1.0, 0.0, 1.0), repeat=5):
            n = next(
                (
                    5 - m
                    for m in range(5, 0, -1)
                    if any(sum(v) > 0 for v in itertools.combinations(x, m))
                ),
                -1,
            )
            self.assertEqual(trial.minimum_exclusions(x), n)

    def test_derivative(self):
        rng = np.random.default_rng(2224)
        q, p = rng.random((2, 4, 9, 64))
        y = rng.integers(2, size=(4, 64))
        d = q - p
        l, a = trial.coefficients(q, d, y)
        for r in np.linspace(0.0, 1.0, 17):
            delta = (q - y[:, None]) ** 2 - (q - r * d - y[:, None]) ** 2
            np.testing.assert_allclose(
                delta.sum(-1) @ trial.scalar.WEIGHT,
                r * l - r * r * a,
                atol=1e-13,
                rtol=0,
            )

    def test_empty_and_bounds(self):
        np.testing.assert_array_equal(
            trial.strength(np.array([0.0, -1, 1, 3]), np.array([0.0, 1, 1, 1])),
            [0, 0, 0.5, 1],
        )
