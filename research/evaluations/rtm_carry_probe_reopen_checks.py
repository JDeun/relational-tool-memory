"""R1873. Compare explicit delivered-bit branches, resets and recovery."""

import unittest

import numpy as np
import rtm_carry_probe_reopen as study


class ReopenTests(unittest.TestCase):
    def test_closed_form(self):
        rng = np.random.default_rng(187301)
        p, q = rng.random((2, 100))
        u = np.linspace(0.05, 0.95, 100)
        masked = u * p + (1 - u) * q
        update, initial, maximum, keep, omit, _ = study.predict(p, masked, u)
        explicit = (0.9 * u * p + 0.1 * (1 - u) * q) / (0.9 * u + 0.1 * (1 - u))
        np.testing.assert_allclose(update, explicit, rtol=0, atol=1e-14)
        np.testing.assert_array_equal(initial, maximum)
        np.testing.assert_array_equal(keep, p)
        np.testing.assert_allclose(omit, masked, atol=1e-14, rtol=0)

    def test_reopen_and_prefix(self):
        u = np.array([0.9, 0.2, 0.9])
        p = np.zeros(3)
        q = np.ones(3)
        z = study.predict(p, q, u)
        self.assertLess(z[0, 2], z[2, 2])
        self.assertEqual(z[0, 2], z[0, 0])
        np.testing.assert_array_equal(z[:, :2], study.predict(p[:2], q[:2], u[:2]))
