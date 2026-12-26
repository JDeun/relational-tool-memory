"""Exhaust all path and binary target combinations on random artificial forecasts."""

import unittest
from itertools import product

import numpy as np
from rtm_carry_probe_context_bound import bounds


class ContextBounds(unittest.TestCase):
    def test_extrema(self):
        rng = np.random.default_rng(1897)
        p = rng.random((3, 2, 31))
        y = rng.integers(2, size=31)
        joint, shared, free, arbitrary = bounds(p, y)

        def cost(i, j, a, b):
            return 0.9 * (p[i, 0] - a) ** 2 + 0.1 * (p[j, 1] - b) ** 2

        pairs = list(product(range(3), repeat=2))
        np.testing.assert_allclose(
            shared, np.min([cost(i, i, y, y) for i in range(3)], axis=0)
        )
        np.testing.assert_allclose(
            free, np.min([cost(i, j, y, y) for i, j in pairs], axis=0)
        )
        np.testing.assert_allclose(
            arbitrary,
            np.max(
                [
                    cost(0, 0, a, b) - cost(i, j, a, b)
                    for a, b in product(range(2), repeat=2)
                    for i, j in pairs
                ],
                axis=0,
            ),
        )
        self.assertTrue((joint[0] >= shared).all())

    def test_identical(self):
        p = np.full((3, 2, 5), 0.8)
        joint, shared, free, arbitrary = bounds(p, np.ones(5))
        np.testing.assert_array_equal(joint[0], shared)
        np.testing.assert_array_equal(shared, free)
        np.testing.assert_array_equal(arbitrary, 0)
