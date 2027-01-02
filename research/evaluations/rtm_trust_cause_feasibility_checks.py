"""Small exhaustive checks for R1726."""

import itertools
import unittest

import numpy as np
from rtm_trust_cause_feasibility import envelope


class Envelope(unittest.TestCase):
    def test_common_target(self):
        b = np.full((2, 1, 1), 0.5)
        p = np.array([0.25, 0.75]).reshape(b.shape)
        d = p[::-1]
        result = envelope(b, p, d, b)
        self.assertEqual(result["fixed"].item(), 0)
        self.assertEqual(result["shared"].item(), 0.25)
        self.assertEqual(result["selective"].item(), 0.15625)
        for k in result:
            best = -1
            for y in (0, 1):
                for a, c in itertools.product([0, 0.5, 1], repeat=2):
                    t = np.array([a, c]).reshape(b.shape)
                    x = b + (p - b) * (1 if k == "fixed" else t)
                    z = b + (d - b) * (t if k == "shared" else 1)
                    best = max(best, ((z - y) ** 2 - (x - y) ** 2).mean())
            self.assertAlmostEqual(best, result[k].item())

    def test_identical(self):
        rng = np.random.default_rng(891)
        b, p = rng.random((2, 2, 8, 4))
        mass = np.full_like(b, 1 / 16)
        result = envelope(b, p, p, mass)
        for k in ("fixed", "shared"):
            np.testing.assert_allclose(result[k], 0, atol=1e-14)
        self.assertTrue((result["selective"] > 0).all())
