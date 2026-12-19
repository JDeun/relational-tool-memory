"""Cross-check the concave no-harm interval against a grid."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_response_shrink as shrink


class Attenuation(unittest.TestCase):
    def test_intervals(self):
        rng = np.random.default_rng(2907)
        t = np.linspace(0, 1, 101)
        for c, l, q in rng.normal(size=(200, 3)):
            q = abs(q)
            span = shrink.feasible(c, l, q)
            mask = (t >= span[0]) & (t <= span[1]) if span else np.zeros_like(t, bool)
            np.testing.assert_array_equal(mask, c + t * (l - t * q) >= 0)
        self.assertEqual(shrink.feasible(-0.25, 1.0, 1.0), [0.5, 0.5])
        self.assertEqual(shrink.feasible(0, 0, 0), [0.0, 1.0])
        self.assertIsNone(shrink.feasible(-1, 0, 0))
        self.assertIsNone(shrink.intersect([[0, 0.1], [0.2, 1]]))
        self.assertEqual(shrink.intersect([[0, 0.5], [0.2, 1]]), [0.2, 0.5])
        self.assertIsNone(shrink.intersect([[0, 0.5], None]))

    def test_ineligible(self):
        y = np.array([0, 1])
        a, b, c = shrink.curve(
            y, np.array([0.1, 0.1]), np.array([0.9, 0.9]), np.array([True, False])
        )
        self.assertAlmostEqual((a + b - c)[0], 0.0)
        self.assertEqual((a + b - c)[1], a[1])


if __name__ == "__main__":
    unittest.main()
