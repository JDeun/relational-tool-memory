"""Synthetic tests for timing mixtures, chronological weighting and odds shifts."""

import unittest

import numpy as np
import rtm_trust_mixture as m


class Mixture(unittest.TestCase):
    def test_initial(self):
        h = np.array(
            [[[0.2, 0.6, 0.4], [0.3, 0.3, 0.3]], [[0.9, 0.1, 0.7], [0.3, 0.3, 0.3]]]
        )
        combined = m.mixture(h)
        np.testing.assert_allclose(
            np.cumprod(1 - combined[0]), np.cumprod(1 - h[:, 0], axis=1).mean(0)
        )
        self.assertNotAlmostEqual(combined[0, 1], h[:, 0, 1].mean())
        h[1, 1, 1] = 0.7
        with self.assertRaises(AssertionError):
            m.mixture(h)

    def test_prefix(self):
        rng = np.random.default_rng(1265)
        z = rng.uniform(size=(2, 6, 4, 2))
        scale = rng.uniform(0.01, 0.4, (2, 6))
        pred, p = m.blend(z, scale)
        mass = scale.cumprod(1)
        np.testing.assert_allclose(p, mass[0] / mass.sum(0))
        replacement = scale.copy()
        replacement[:, 3:] = 1e-10
        np.testing.assert_array_equal(m.blend(z, replacement)[0][:3], pred[:3])
        np.testing.assert_allclose(m.blend(z[::-1], scale[::-1])[0], pred)

    def test_readout_precision(self):
        rng = np.random.default_rng(1265)
        state = rng.uniform(size=(16, 4, 2))
        state /= state.sum((1, 2), keepdims=True)
        values = rng.uniform(-0.1, 0.1, 16).astype(np.float32)
        x = np.tile(state.reshape(16, 8), (1, 2)) * 0.5
        np.testing.assert_allclose(
            m.forecast(state, values), m.panel.forecast(x, values), atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(
            m.forecast(state, np.zeros(16)), state[..., 1].sum(-1), atol=1e-12, rtol=0
        )
