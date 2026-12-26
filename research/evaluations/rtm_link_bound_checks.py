"""Check the certificate on random valid evidence and an explicit sign reversal."""

import unittest

import numpy as np
import rtm_link_bound as bound


class Limits(unittest.TestCase):
    def test_conditions(self):
        rng = np.random.default_rng(1169)
        a = rng.dirichlet(np.ones(2), 256)
        b = rng.dirichlet(np.ones(6), 256)
        f = rng.uniform(0.05, 0.95, (256, 1))
        q = rng.uniform(0.05, 0.95, (256, 1))
        q[0] = f[0]
        x = np.hstack(((1 - f) * a, f * b, (1 - q) * a, q * b)) / 2
        for name in ("linear", "bilinear", "reverse"):
            w = rng.normal(size=(8, 8))
            for scale in (0.05, 0.5, 4.0):
                bound.local(x, w * scale, name)
            self.assertTrue(bound.check(x, w * 0.01, name)["global"])
            with self.assertRaises(AssertionError):
                bound.local(np.roll(x, 1, 1), w, name)

    def test_sign_change(self):
        x = np.zeros((1, 16))
        x[0, [0, 2, 8, 10]] = [0.25, 0.25, 0.245, 0.255]
        w = np.zeros((8, 8))
        w[2, :] = -1.1
        out = bound.check(x, w, "bilinear")
        self.assertFalse(out["global"])
        self.assertEqual(out["flips"], 1)
        self.assertEqual(bound.check(x, -w, "reverse")["flips"], 1)
        self.assertEqual(bound.check(x, -w, "bilinear")["flips"], 0)
