"""Enumerate binary labels for small joint certificates."""

import unittest
from itertools import product

import numpy as np
import rtm_trust_receipt_ceiling as proof


class CeilingChecks(unittest.TestCase):
    def test_conflicting_controls(self):
        x = np.array([[1.0, -1.0], [-1.0, 1.0]])
        cert = proof.certificate({"first": x, "second": -x}, 64)
        self.assertAlmostEqual(cert["upper"], 0.0)
        self.assertTrue(cert["infeasible"])
        self.assertEqual(min(cert["single"].values()), 1.0)

    def test_reconstruct(self):
        rng = np.random.default_rng(181101)
        p = rng.random((3, len(proof.seal.score.NAMES), 2, 1, 6))
        values = {
            k: v
            for e, a in zip(proof.seal.score.tool.RATES, p, strict=True)
            for k, v in proof.gains(a, e).items()
        }
        cert = proof.certificate(values, 128)
        rows = np.stack(list(values.values()))
        optimum = max(
            rows[:, y, np.arange(6)].mean(1).min() for y in product((0, 1), repeat=6)
        )
        self.assertLessEqual(optimum, cert["upper"] + 1e-12)
        weights = cert["weights"]
        self.assertAlmostEqual(sum(weights.values()), 1.0)
        independently = sum(weights[k] * values[k] for k in weights)
        self.assertAlmostEqual(np.maximum(*independently).mean(), cert["upper"])

    def test_integrate_before_max(self):
        names = proof.seal.score.NAMES
        p = np.zeros((len(names), 2, 1, 1))
        p[names.index("internal"), 0] = 1
        p[names.index("off"), 1] = 1
        c = proof.gains(p, 0.25)["0.25:off"]
        np.testing.assert_allclose(c[:, 0], [-0.5, 0.5])
