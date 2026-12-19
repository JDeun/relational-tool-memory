"""Enumerate all label/receipt assignments for two small histories."""

import unittest
from itertools import product

import numpy as np
import rtm_trust_receipt_post_bound as m


class Bounds(unittest.TestCase):
    def test_all(self):
        rng = np.random.default_rng(1515)
        pred = {k: rng.random((2, 2, 3)) for k in ("rtm", "a", "b", "sum")}
        result = m.bounds(pred)
        vals = []
        for pair in product((0, 1), repeat=2):
            for labels in product((0, 1), repeat=6):
                y = np.asarray(labels).reshape(2, 3)
                loss = {
                    k: np.mean((p[np.arange(2), pair] - y) ** 2)
                    for k, p in pred.items()
                }
                vals.append([loss[k] - loss["rtm"] for k in ("a", "b", "sum")])
        matrix = np.asarray(vals)
        np.testing.assert_allclose(
            matrix.max(0), list(result["single"].values()), atol=2e-12, rtol=0
        )
        actual = min(
            (matrix[:, 0] * w + matrix[:, 1] * (1 - w)).max()
            for w in np.arange(17) / 16
        )
        self.assertAlmostEqual(actual, result["upper"], places=10)
        self.assertGreaterEqual(result["upper"], matrix[:, :2].min(1).max())
