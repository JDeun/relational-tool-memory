"""Checks for channel composition and prefix-only confidence updates."""

import unittest

import numpy as np
import rtm_age_audit_channel as c


class ChannelTests(unittest.TestCase):
    def test_exhaustive(self):
        rng = np.random.default_rng(154501)
        for _ in range(40):
            xy = rng.dirichlet(np.ones(4)).reshape(2, 2)
            noisy = np.array([[0.999, 0.001], [0.001, 0.999]]) @ xy
            pi = noisy.sum(1)
            answers = noisy[:, 1] / pi
            for e in (0, 0.01, 1 / 16, 0.2, 0.5):
                z = (1 - e) * noisy + e * noisy[::-1]
                q = c.reliability(pi, e)
                np.testing.assert_allclose(q, (1 - e) * pi / z.sum(1), atol=1e-15)
                np.testing.assert_allclose(
                    c.mixture(answers, q), z[:, 1] / z.sum(1), atol=1e-15
                )

    def test_future(self):
        p = np.full((2, 8), 0.4)
        a = np.broadcast_to([0.7, 0.1], (2, 8, 2)).copy()
        pi = np.full_like(a, 0.5)
        steps = np.array([2, 6])
        original = c.policies(p, a, pi, steps)
        pi[:, 4:] = [0.999, 0.001]
        a[:, 4:] = [0.6, 0.2]
        changed = c.policies(p, a, pi, steps)
        for k, v in changed.items():
            np.testing.assert_array_equal(original[k][:, :4], v[:, :4])
            np.testing.assert_array_equal(v[1, :6], 0.4)
        self.assertGreater(changed["revised"][0, 5, 1], changed["arrival"][0, 5, 1])
        self.assertEqual(changed["ignoreLow"][0, 5, 1], 0.4)
        self.assertEqual(changed["reverseLow"][0, 5, 1], 0.6)
