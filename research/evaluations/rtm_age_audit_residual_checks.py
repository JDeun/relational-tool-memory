"""Anchor and covariance checks for R1565."""

import unittest

import numpy as np
import rtm_age_audit_residual as s


class DecompositionTests(unittest.TestCase):
    def test_absent_and_extreme(self):
        z = np.zeros((3, 4, 2))
        z[:, 0, 1] = 0.25
        z[0, 1, 0] = 0.75
        z[1, 2, 1] = 0.75
        z[2, 1, 0] = z[2, 2, 1] = 0.375
        u, d, zero = s.reference(z, np.array([1, 0, 1]))
        np.testing.assert_array_equal(zero, [True, True, False])
        np.testing.assert_array_equal(u, [0.25, 1.0, 1.0])
        np.testing.assert_array_equal(d, [0, 0, 0.75])

    def test_fixed_conditional(self):
        rng = np.random.default_rng(156501)
        z = rng.dirichlet(np.ones(8), size=120).reshape(-1, 4, 2)
        h, y = rng.integers(2, size=(2, len(z)))
        u, d, _ = s.reference(z, h)
        a, b = rng.random((2, len(z)))
        v = s.split(u + d * (a - h), u + d * (b - h), a, b, y, h, u, d)
        np.testing.assert_allclose(v["coupling"], 0, atol=1e-14)
        np.testing.assert_allclose(v["residual"] + v["weighted"], v["tool"], atol=1e-14)

    def test_covariance_includes_delivery(self):
        mask = np.ones((64, 64), bool)
        d = np.broadcast_to([1.0, 0.0], (64, 64, 2))
        draws = np.ones((2, 64))
        ref = {
            n: {
                key: {"gain": v, "bounds": [v, v]}
                for key, v in (("clean", 1.0), ("uniform", 15 / 16))
            }
            for n in ("tool", "cause")
        }
        result = s.summarize(
            dict.fromkeys(("cause", "tool", "weighted", "sensitivitySquared"), d),
            mask,
            draws,
            ref,
        )
        self.assertEqual(result["uniform"]["covariance"]["gain"], 15 / 256)
        self.assertEqual(result["clean"]["covariance"]["gain"], 0)
