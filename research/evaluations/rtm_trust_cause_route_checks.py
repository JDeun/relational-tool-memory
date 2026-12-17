"""Brute-force all choices of a toy paired policy and test direction ties."""

import unittest
from itertools import product

import numpy as np
import rtm_trust_cause_route as trial


class RoutingTests(unittest.TestCase):
    def test_optima(self):
        rng = np.random.default_rng(169201)
        a, b = rng.random((2, 3, 5))
        b[0] = a[0]
        y = np.array([0, 1, 1, 1, 0])
        score = trial.limit.ceilings(y, a, b)
        ground = (a[0] - y) ** 2
        rows = []
        for indices in product(range(3), repeat=5):
            i = (list(indices), np.arange(5))
            loss = (a[i] - y) ** 2
            cost = (b[i] - y) ** 2
            rows.append([(ground - loss).mean(), (cost - loss).mean()])
        np.testing.assert_allclose(
            np.max(rows, axis=0), [score["vsOff"], score["sameChoice"]], atol=1e-14
        )

    def test_direction_uses_observed_values(self):
        r = trial.routes(
            np.array([0.1, -0.1, 0.0, 1e-13]), np.array([0.1, 0.9, 0.5, 0.5])
        )
        np.testing.assert_array_equal(
            r, [[1, 2, 0, 0], [2, 1, 0, 0], [2, 1, 0, 0], [1, 2, 0, 0]]
        )
