"""Distribution changes with analytically known worst cases and boundaries."""

import unittest

import numpy as np
import rtm_repair_memowitnessshift_verify as p


def fixture():
    return {"groups": np.full((2, 16, 4, 8, 6), 0.5), "calls": np.full((4, 6), 0.8)}


class Shift(unittest.TestCase):
    def test_rates_fields_and_call_direction(self):
        y = fixture()
        g = y["groups"]
        g[0, :, :, 0, 0] += [-0.01, 0.01, 0.01, 0.01]
        g[1, :, :, 0, 0] += 0.005
        g[1, 0, :, 0, 0] -= 0.016
        y["calls"][:, 0] -= [0.1, 0.3, 0.3, 0.3]
        result = p._stats(y)
        np.testing.assert_allclose(
            result["low"][0],
            [[-0.01, 0.004, 0.1], [0.005, -0.011, 0.25], [-0.01, -0.011, 0.1]],
            atol=1e-12,
            rtol=0,
        )
        np.testing.assert_allclose(
            result["high"][0],
            [[0.01, 0.004, 0.3], [0.005, 0.005, 0.25], [0.01, 0.005, 0.3]],
            atol=1e-12,
            rtol=0,
        )
        np.testing.assert_allclose(
            result["radius"][0],
            [[7 / 15, 1, 2 / 3], [1, 0.4, 1], [7 / 15, 0.4, 2 / 3]],
            atol=1e-12,
            rtol=0,
        )

    def test_joint_can_fail_with_stable_marginals(self):
        y = fixture()
        row, q = np.indices((16, 4))
        y["groups"][:, :, :, 0, 5] += np.where(row % 4 == q, -0.01, 0.01)
        y["calls"][:, 5] = 0.65
        result = p._stats(y)
        np.testing.assert_allclose(
            result["radius"][1],
            [[1, 1, 1], [1, 1, 1], [7 / 15, 7 / 15, 1]],
            atol=1e-12,
            rtol=0,
        )
        # Wrong readout and unused policies cannot affect any reported metric.
        y["groups"][:, :, :, 1:, 0] = 0.13
        y["groups"][..., 4] = 0.9
        p.verify(y, result)
        result["low"][1, 2, 1] += 0.02
        with self.assertRaises(AssertionError):
            p.verify(y, result)

    def test_zero_uniform_gain_and_threshold(self):
        y = fixture()
        np.testing.assert_array_equal(p._stats(y)["radius"][2], [[0, 0, 1]] * 3)
        y["groups"][:, :, :, 0, 1] -= 0.005 - 1e-13
        np.testing.assert_array_equal(p._stats(y)["radius"][2], 1)
        self.assertEqual(p._radius([0.005] * 4, 0.005), 1)
        self.assertEqual(p._radius([0.004, 0.005, 0.005, 0.005], 0.005), 0)
        self.assertLessEqual(p._radius([-0.005, 0.015], 0.005), 1e-12)
        self.assertAlmostEqual(p._radius([-0.005, 0.025], 0.005), 1 / 3)

    def test_finite_probabilities(self):
        y = fixture()
        for bad in (np.nan, np.inf, -0.1, 1.1):
            y["calls"][0, 1] = bad
            with self.assertRaises(ValueError):
                p._stats(y)
        y["calls"] = y["calls"][:3]
        with self.assertRaises(ValueError):
            p._stats(y)
