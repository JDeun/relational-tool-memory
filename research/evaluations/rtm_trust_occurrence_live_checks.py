"""Two independent odds contrasts and their degenerate cases."""

import unittest

import numpy as np
import rtm_trust_occurrence_live as study


class StageChecks(unittest.TestCase):
    def test_two_odds_and_marginal(self):
        z = np.random.default_rng(133501).dirichlet(np.ones(8), 128).reshape(128, 4, 2)
        u = np.linspace(-1.0, 1.0, len(z))
        v = np.roll(u, 37)
        x = study.update(z, u, v)
        b, c, _, r = z.sum(-1).T
        b1, c1, _, r1 = x.sum(-1).T
        np.testing.assert_allclose(
            np.log((c1 + r1) / b1) - np.log((c + r) / b), 16 * u, rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            np.log(c1 / r1) - np.log(c / r), 16 * v, rtol=0, atol=1e-12
        )
        y = study.update(z, u, np.zeros_like(v))
        np.testing.assert_allclose(x[:, 0], y[:, 0], rtol=0, atol=1e-12)
        np.testing.assert_array_equal(x[:, 2], y[:, 2])
        joint = study.update(z, u, v, True)
        scale = np.exp(16 * np.stack([np.zeros_like(u), u + v, np.zeros_like(u), u], 1))
        expected = z * scale[:, :, None]
        idx = [0, 1, 3]
        expected[:, idx] *= (z[:, idx].sum((1, 2)) / expected[:, idx].sum((1, 2)))[
            :, None, None
        ]
        np.testing.assert_allclose(joint, expected, atol=1e-12, rtol=0)
        self.assertGreater(np.abs(joint - x).max(), 0.001)

    def test_zero_support(self):
        z = np.eye(8).reshape(8, 4, 2)
        for u in [-1.0, 0.0, 1.0]:
            for v in [-1.0, 0.0, 1.0]:
                for joint in [True, False]:
                    pred = study.update(z, np.full(8, u), np.full(8, v), joint)
                    np.testing.assert_allclose(pred, z, atol=1e-12, rtol=0)
