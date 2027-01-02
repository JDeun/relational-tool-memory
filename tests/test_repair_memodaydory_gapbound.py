import unittest

import numpy as np
from rtm_repair_memodaydory_gapbound import locked


class TrustBounds(unittest.TestCase):
    def test_strict_positivity(self):
        # An endpoint tie is sufficient to answer No, never Yes.
        for truth in [True, False]:
            self.assertEqual(locked(-1, 0, truth, -1, 1), truth)
            self.assertFalse(locked(1, 0, truth, -1, 1))
            self.assertEqual(locked(0, 0, truth, -2, 2), truth)

    def test_endpoints_against_sweep(self):
        rng = np.random.default_rng(976298)
        u, v = rng.integers(-9, 10, size=(2, 256))
        truth = rng.random(256) < 0.5
        for a, b in ((1, 1), (-1, 1), (0, 2), (-2, 2)):
            margins = u + v + np.linspace(a, b, 65)[:, None] * (u - v)
            expected = ((margins > 0) != truth).all(0)
            np.testing.assert_array_equal(locked(u, v, truth, a, b), expected)
            np.testing.assert_array_equal(locked(v, u, truth, -b, -a), expected)

    def test_reject(self):
        for a, b in ((1, -1), (np.nan, 2)):
            with self.assertRaises(ValueError):
                locked(0, 1, False, a, b)
        with self.assertRaises(ValueError):
            locked(2, np.inf, True, -2, 2)
