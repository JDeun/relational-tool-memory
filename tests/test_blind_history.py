"""History-only learning, blinding and reduced evidence in calibration."""

import unittest

import numpy as np
import rtm_blind_audit as audit
import rtm_blind_feed as f


class BlindTests(unittest.TestCase):
    def test_switch_roles(self):
        a = np.ones((48, 16), int)
        y = f.learn(a, -a, a)
        audit.verify(a, -a, a, y)
        np.testing.assert_array_equal(y[:, 0, 0, 0], 0)
        np.testing.assert_allclose(y[:, 1, 0, 0], 16 / 18)
        r = f.features(y)
        self.assertEqual(r.shape, (2, 192, 2))
        self.assertTrue(np.all(r[:, ::2, 1] == -1))
        self.assertTrue(np.all(r[:, 1::2, 1] == 1))

    def test_independent_histories(self):
        rng = np.random.default_rng(6023)
        m, b, y = rng.choice([-1, 1], (3, 48, 16))
        z = f.learn(m, b, y)
        audit.verify(m, b, y, z)
        y[0] *= -1
        np.testing.assert_array_equal(f.learn(m, b, y)[1:], z[1:])
        np.testing.assert_array_equal(f.learn(-m, -b, -y), f.learn(m, b, y))

    def test_invalid_history(self):
        x = np.ones((48, 16), int)
        with self.assertRaises(ValueError):
            f.learn(x, x, x * 0)

    def test_ordering(self):
        np.testing.assert_array_equal(np.sort(f.obs.perm()), np.arange(48))
        np.testing.assert_array_equal(np.sort(f.obs.text.order()), np.arange(128))
