"""Check oracle endpoints, monotonicity and partition on synthetic binary outcomes."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_response_limits as bounds


class Limits(unittest.TestCase):
    def test_oracle(self):
        y = np.array([1, 0, 1, 0, 1])
        b = np.array([0.5, 0.5, 0.5, 0.5, 0.5])
        f = np.array([0.2, 0.2, 0.8, 0.8, 0.5])
        current = (b + f) / 2
        wrong = np.array([1, 1, 0, 0, 0], bool)
        later = np.array([1, 0, 1, 0, 0], bool)
        active = np.array([1, 1, 1, 1, 0], bool)
        v = bounds.contributions(y, b, f, current, wrong, later, active)
        for k, allow in enumerate([wrong & later, wrong, later, active], 1):
            costs = np.stack(
                [(y - (a * b + (1 - a) * f)) ** 2 for a in np.linspace(0, 1, 101)]
            )
            np.testing.assert_allclose(
                v[k],
                (y - b) ** 2 - np.where(allow, costs.min(0), (y - current) ** 2),
                rtol=0,
                atol=1e-14,
            )
        np.testing.assert_array_equal(v[5:, :4], np.diag(v[0, :4]))
        np.testing.assert_array_equal(v[:, 4], 0)

    def test_reject(self):
        b = np.full(2, 0.5)
        live = np.ones(2, bool)
        with self.assertRaises(AssertionError):
            bounds.contributions(b, b, b, b, live, live, ~live)
        with self.assertRaises(AssertionError):
            bounds.contributions(b, b, b, b + 0.01, live, live, live)


if __name__ == "__main__":
    unittest.main()
