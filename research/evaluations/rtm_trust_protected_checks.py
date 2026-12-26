"""Endpoint checks, conditional odds and competing hypothesis invariance."""

import unittest

import numpy as np
import rtm_trust_protected as study


class Protected(unittest.TestCase):
    def test_odds(self):
        rng = np.random.default_rng(132101)
        z = rng.dirichlet(np.ones(8), size=100).reshape(100, 4, 2)
        signal = np.linspace(-1, 1, len(z))
        orig = z.sum(-1)
        for mode, keep in (("fault", 2), ("change", 1)):
            changed = study.mass(z, signal, mode)
            np.testing.assert_array_equal(changed[:, keep], z[:, keep])
            vals = changed.sum(-1)
            result = np.log(vals[:, 3 - keep] / (vals[:, 0] + vals[:, 3]))
            expected = (
                np.log(orig[:, 3 - keep] / (orig[:, 0] + orig[:, 3])) + 16 * signal
            )
            np.testing.assert_allclose(result, expected, atol=1e-12, rtol=0)
            np.testing.assert_allclose(
                changed[:, :, 1] / vals, z[:, :, 1] / orig, atol=1e-12, rtol=0
            )
        switched = study.mass(z, signal, "negative")
        ref = np.where(
            signal[:, None, None] < 0,
            study.mass(z, signal, "fault"),
            study.mass(z, signal, "standard"),
        )
        np.testing.assert_array_equal(switched, ref)

    def test_extremes(self):
        z = np.eye(8).reshape(8, 4, 2)
        for mode in (*study.MODES, "standard"):
            for x in (0.0, 1.0, -1.0):
                np.testing.assert_allclose(
                    study.mass(z, np.full(8, x), mode), z, rtol=0, atol=1e-12
                )
