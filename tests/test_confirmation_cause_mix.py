import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_cause_mix as m


class CauseMix(unittest.TestCase):
    def test_evidence_and_implicit_mass(self):
        a = np.tile([0.1, 0.1, 0.1], (3, 1))
        b = np.tile([0.2, 0.2, 0.3], (3, 1))
        v = m.mix(a, b, np.array([-1000.0, 0, 1000]))
        np.testing.assert_array_equal(v, np.stack([a[0], (a[1] + b[1]) / 2, b[2]]))
        np.testing.assert_allclose(1 - v.sum(-1), [0.7, 0.5, 0.3])
        for bad in (-b, b * 2, np.full_like(b, np.nan)):
            with self.assertRaises(ValueError):
                m.mix(a, bad, np.zeros(3))

    def test_local_time(self):
        s = np.array([[0, 1, 2, 3, 4, 5, 6, 9], [0, 1, 2, 3, 4, 6, 10, 12]])
        t = m.times(s)
        np.testing.assert_array_equal(t, [[7, 8], [7, 10]])
        z = np.arange(2 * 2 * 2 * 9 * 64).reshape(2, 2, 2, 9, 64)
        w = m.sample(z, t)
        for r, i, h in np.ndindex(2, 2, 2):
            np.testing.assert_array_equal(w[r, i, :, h], z[r, :, h, :, t[i, h]])
        z[..., 9:] = -10
        np.testing.assert_array_equal(w[:, 0], m.sample(z, t)[:, 0])
