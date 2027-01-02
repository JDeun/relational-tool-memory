"""Check concave Brier gain constraints at and between roots."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_response_partial as study


class Partial(unittest.TestCase):
    def test_edges(self):
        f = study.interval
        self.assertEqual(f(0, 0, 0), [0, 1])
        self.assertEqual(f(-2, 0, 1), [1, 1])
        self.assertEqual(f(-1, 0, 2), [0.5, 1])
        self.assertEqual(f(0, -2, 1), [0, 0])
        self.assertEqual(f(-1, -1, 4), [0.5, 0.5])
        self.assertIsNone(f(-1, -1, 3))
        self.assertIsNone(f(-1, -1, 0))
        self.assertEqual(f(-1, 1, 0), [0.5, 1])
        self.assertEqual(f(1, -1, 0), [0, 0.5])

    def test_grid(self):
        rng = np.random.default_rng(2992)
        u = np.linspace(0, 1, 2001)
        for j in range(300):
            a, b = rng.normal(size=2)
            d = 0 if j % 3 == 0 else rng.random() * 10
            limit = study.interval(a, b, d)
            actual = (1 - u) * a + u * b + u * (1 - u) * d >= 0
            allowed = (
                np.zeros_like(actual)
                if limit is None
                else (u >= limit[0]) & (u <= limit[1])
            )
            np.testing.assert_array_equal(actual, allowed)


if __name__ == "__main__":
    unittest.main()
