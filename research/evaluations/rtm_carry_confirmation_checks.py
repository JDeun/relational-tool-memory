"""R1627. Test delayed confirmation, expiry, intervention and restoration."""

import unittest

import numpy as np
import rtm_carry_confirmation as trial


class ConfirmationChecks(unittest.TestCase):
    def test_delay_and_re_entry(self):
        e = np.array([0.0, 10.0, 1.0, -2.0, 0.0, 2.0])
        d = np.array([[0.0, 1.0, -1.0, 0.0, 0.0, 0.0]])
        z = trial.policy(d, e, e != 0)[0]
        np.testing.assert_array_equal(z[4, :, 1], [0, 0, 1, 0, 0, 1])
        np.testing.assert_array_equal(z[1, :, 1], [0, 1, 0, 1, 1, 0])
        np.testing.assert_array_equal(z[4, :, 2], [0, 0, 0, 1, 1, 0])
        np.testing.assert_array_equal(z[2, :, 2], [0, 0, 1, 1, 1, 1])
        np.testing.assert_array_equal(
            z[:, :4, :4], trial.policy(d[:, :4], e[:4], e[:4] != 0)[0]
        )
        self.assertFalse(np.triu(z, 1).any())

    def test_readout_by_start(self):
        rng = np.random.default_rng(162701)
        n = 9
        e = rng.normal(size=n)
        d = rng.normal(size=(2, n))
        accept = trial.policy(d, e, e != 0)
        live = rng.uniform(size=(n, n, 2)) * np.tri(n)[..., None]
        law = rng.uniform(size=(n, 3, 2))
        law[:, 1] = live.sum(1)
        actual = trial.forecast(law, live, d, accept)
        for i in range(2):
            for mode in range(5):
                for t in range(n):
                    joint = law[t, 0] + law[t, 2]
                    for start in range(t + 1):
                        total = sum(
                            d[i, j]
                            for j in range(start, t + 1)
                            if accept[i, mode, t, j]
                        )
                        joint += live[t, start] * np.exp(total)
                    self.assertAlmostEqual(joint[1] / joint.sum(), actual[i, mode, t])

    def test_no_check(self):
        d = np.ones((1, 5))
        z = trial.policy(d, np.zeros(5), np.zeros(5, bool))
        self.assertFalse(z[:, 4].any())
        np.testing.assert_array_equal(z[0, :4], np.broadcast_to(np.eye(5), (4, 5, 5)))
