"""Check endpoint bound and invalid radii."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_response_agreement_capacity as study


class Capacity(unittest.TestCase):
    def test_bound(self):
        rng = np.random.default_rng(2944)
        b, f, a = rng.uniform(size=(3, 500))
        y = rng.integers(0, 2, len(a))
        p = f + a * (b - f)
        d = a * (1 - a) * abs(b - f)
        loss = study.endpoint(p, d, y)
        scan = np.stack([(p + r * d - y) ** 2 for r in np.linspace(-1, 1, 101)])
        np.testing.assert_array_equal(loss, scan.min(0))
        np.testing.assert_array_equal(study.endpoint(p, 0 * d, y), (p - y) ** 2)

    def test_reject(self):
        with self.assertRaises(AssertionError):
            study.endpoint(np.array([0.9]), np.array([0.2]), np.array([1]))


if __name__ == "__main__":
    unittest.main()
