import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_attenuation as m


class EqualTrust(unittest.TestCase):
    def test_both_laws_and_costs(self):
        x = np.full((3, 2, 8, 3, 2), 0.25)
        x[:, :, 0, 1, :] = 0.24
        x[1, 1, 0, 1, 1] = 0.25
        x[2, 0, 7, 1, 1] = 0.24
        np.testing.assert_array_equal(m.qualify(x), [[1, 1], [0, 0], [1, 0]])
        with self.assertRaises(ValueError):
            m.qualify(x[:, 0])

    def test_synthetic_trace(self):
        p = np.array([0.1, 0.4, 0.8])
        q = np.array([0.16, 0.23])
        j = np.arange(1, 31, dtype=float).reshape((3, 5, 2))
        j /= j.sum()
        fresh = m.strength.measure(j, p, q, q, 0.0015)[0]
        for i, s in enumerate(m.strength.LAMBDAS):
            other, _ = m.shift.score(j, 0.5 + s * (p - 0.5), q, q, 0.0015)
            np.testing.assert_allclose(fresh[i], other, rtol=0, atol=1e-12)
