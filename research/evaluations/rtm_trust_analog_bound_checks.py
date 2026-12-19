"""R1824. Endpoint ties and a common mixture for contradictory deliveries."""

import unittest

import numpy as np
from rtm_trust_analog_bound import bound


class Selection(unittest.TestCase):
    def test_tie(self):
        x = np.array([[[0.1]], [[0.6]]])
        self.assertEqual(bound(x, x, 1.0, 0.1)["upper"], 0.0)

    def test_single_coefficient(self):
        a = np.array([[[0.0]], [[1.0]]])
        result = bound(a, 1 - a, 1.0, 0.1)
        self.assertEqual(result["interior"], 1)
        self.assertAlmostEqual(result["upper"], 0.81)
        self.assertAlmostEqual(result["endpoints"], 0.8)

    def test_grid(self):
        rng = np.random.default_rng(182401)
        a, b = rng.random((2, 2, 4, 7))
        y = rng.integers(2, size=(4, 7))
        grid = np.linspace(0, 1, 1001)[:, None, None, None]
        cost = (
            (a + grid * (b - a) - y) ** 2 * np.array([0.75, 0.25])[:, None, None]
        ).sum(1)
        diff = bound(a, b, y, 0.25)["upper"] - (cost[0] - cost.min(0)).mean()
        self.assertGreaterEqual(diff, -1e-14)
        self.assertLessEqual(diff, 0.00000025)
