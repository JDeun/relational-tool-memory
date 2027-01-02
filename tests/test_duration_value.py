import unittest

import numpy as np
from rtm_carry_online_budget_duration_value import effects


class TestDurationValue(unittest.TestCase):
    def test_independent_orders(self):
        rng = np.random.default_rng(5343)
        long, mixed = rng.random((2, 2, 301))
        y = rng.integers(0, 2, 301)
        a, b, c, d, i, p, q, r = effects(long, mixed, y)
        for arr, x, z in (
            (a, long[0], mixed[0]),
            (b, long[0], long[1]),
            (c, mixed[0], mixed[1]),
            (d, long[1], mixed[1]),
        ):
            np.testing.assert_allclose(arr, (z - x) * (2 * y - z - x), atol=1e-14)
        np.testing.assert_allclose(i, d - a, atol=1e-14)
        np.testing.assert_allclose(
            p + q, (long[0] - y) ** 2 - (mixed[1] - y) ** 2, atol=1e-14
        )
        np.testing.assert_allclose(
            r, (long[1] - y) ** 2 - (mixed[0] - y) ** 2, atol=1e-14
        )

    def test_missing_effect(self):
        z = np.array([[0.2, 0.8], [0.5, 0.9]])
        y = np.array([1, 0])
        self.assertFalse(effects(z, z, y)[[0, 3, 4, 5]].any())
        self.assertFalse(
            effects(z[:1].repeat(2, 0), z[1:].repeat(2, 0), y)[[1, 2, 4, 6]].any()
        )
        with self.assertRaises(ValueError):
            effects(z, z, y + 0.5)
