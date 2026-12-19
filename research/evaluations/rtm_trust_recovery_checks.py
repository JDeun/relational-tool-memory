"""Check degenerate beliefs, tie breaking, and conditional update odds."""

import unittest

import numpy as np
import rtm_trust_recovery_read as r


class Recovery(unittest.TestCase):
    def test_edges(self):
        z = np.eye(8).reshape(8, 4, 2)
        for signal in (-1.0, 0.0, 1.0):
            for k, v in r.variants(z, np.full(8, signal)):
                np.testing.assert_allclose(v, z, rtol=0, atol=1e-12)
        x = np.full((2, 4, 2), 0.125)
        x[1, 1] = x[1, 3] = 0
        x[1, 0] = 0.375
        g = r.gates(x)
        np.testing.assert_array_equal(g["relative"], [0.5, 0.0])
        np.testing.assert_array_equal(g["cut"], [0.0, 0.0])

    def test_sign_and_ratio(self):
        z = np.random.default_rng(133201).dirichlet(np.ones(8), 100).reshape(100, 4, 2)
        s = np.linspace(-1, 1, 100)
        prior = r.p.mass(z, s, "fault")
        y = dict(r.variants(z, s))
        self.assertEqual(tuple(y), r.MODES)
        b, c, _, a = z.sum(-1).T
        for mode, g in (
            ("relative", c / (c + a)),
            ("absolute", 1 - a),
            ("cut", (c > a).astype(float)),
        ):
            np.testing.assert_allclose(
                y[mode], z + (prior - z) * g[:, None, None], rtol=0, atol=1e-12
            )
        x = y["both"]
        np.testing.assert_array_equal(x[:, 2:], z[:, 2:])
        v = x.sum(-1)
        np.testing.assert_allclose(
            np.log(v[:, 1] / v[:, 0]) - np.log(c / b), 16 * s, rtol=0, atol=1e-12
        )
        for q in y.values():
            np.testing.assert_allclose(
                q[:, :, 1] / q.sum(-1), z[:, :, 1] / z.sum(-1), rtol=0, atol=1e-12
            )
