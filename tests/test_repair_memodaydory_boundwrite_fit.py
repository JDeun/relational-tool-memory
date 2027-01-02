"""Synthetic verification of the physical budgeted writer's frozen coefficients."""

import json
import unittest

import numpy as np
from rtm_repair_memodaydory_boundwrite_fit import audit, produce


class BoundWriteFit(unittest.TestCase):
    def test_shapes_budgets_and_rounding(self):
        rng = np.random.default_rng(431)
        d = 12

        def unit():
            x = rng.normal(size=(64, d))
            return x / np.linalg.norm(x, axis=1, keepdims=True)

        def features():
            return np.column_stack((unit(), unit(), np.ones(64))).astype(np.float32)

        raw = {
            "x": features(),
            "z": features(),
            "base": rng.normal(size=64).astype(np.float32),
            "pre": rng.normal(size=(64, d)).astype(np.float32),
            "norm": np.full(64, 12, np.float32),
        }
        labels = rng.integers(2, size=64)
        values = produce(raw, labels)
        proof = audit(raw, labels, values)
        json.dumps(proof, allow_nan=False)
        self.assertTrue(proof["verified"])
        self.assertEqual(len(proof["maps"]), 12)
        self.assertLessEqual(proof["maxRelative"], 1e-8)
        for i in range(1, 13):
            w, v = values[f"w{i}"], values[f"v{i}"]
            rank = 4 if i % 3 == 0 else 1
            f = raw["z" if i % 3 == 2 else "x"].astype(float)
            if i in (4, 5, 6, 10, 11, 12):
                f = np.column_stack((f[:, :d], f[:, -1]))
            self.assertEqual(w.shape, (f.shape[1], rank))
            self.assertEqual(v.shape, (rank, d if rank == 4 else 1))
            if i > 6:
                actual = np.linalg.norm(f @ w @ v, axis=1)
                radius = 0.05 * raw["norm"] * (1 if rank == 4 else values["sigma"][0])
                self.assertTrue((actual <= radius + 1e-5).all())
                self.assertTrue(np.isclose(actual, radius, atol=1e-5).any())

        for key in ("sigma", "w1", "w7", "v9"):
            altered = {**values, key: values[key].copy()}
            altered[key].flat[0] += 0.1
            with self.subTest(key=key), self.assertRaises((ValueError, AssertionError)):
                audit(raw, labels, altered)
