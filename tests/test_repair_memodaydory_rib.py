"""RIB unit checks on small hand cases and off-grid arrays."""

import unittest

import numpy as np
import rtm_repair_memodaydory_rib as r


class Rib(unittest.TestCase):
    def test_envelope(self):
        for e in (0, 0.1, 10):
            for h in (0, 0.48, 0.95, 1):
                for b in (0, 0.02, 1.5):
                    t = np.linspace(0, e, 5000)
                    peak = max(e**2 - t**2 + (h * t + b) ** 2)
                    bound = r.radius(e, h, b) ** 2
                    self.assertGreaterEqual(bound + 1e-12, peak)
                    self.assertLessEqual(bound, (e + b) ** 2 + 1e-12)
                    self.assertAlmostEqual(peak, bound, places=4)
        with self.assertRaises(ValueError):
            r.radius(1, 1.1, 1)

    def test_basis(self):
        for v in (np.array([1.0, 0.0, 0.0]), np.array([0.5, 0.5, -0.5, -0.5])):
            b = r.basis("matched", v)
            np.testing.assert_allclose(b.T @ b, np.eye(2), atol=1e-14)
            np.testing.assert_allclose(b @ b.T @ v, v, atol=1e-14)

    def test_transport(self):
        s = r.Sketch(np.array([1.0, 0.0]), np.array([0.0, 1.0]), "first")
        e = np.zeros(2)
        for _ in range(2):
            e *= r.DECAY
            for k in (np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([0.6, 0.8])):
                g, shift = 0.3, 0.09
                e += k * (shift - g * (k @ e))
                s.history.append((k, g, shift, 0.001))
        q = np.array([0.8, 0.6])
        mu, width = s.reverse(q)
        self.assertAlmostEqual(mu, q @ e)
        self.assertGreater(width, 0)
        with self.assertRaises(ValueError):
            s.history.pop()
            s.reverse(q)

    def test_small_prefix(self):
        records = []
        for seed in (470, 471):
            example = r.fixture(seed, 5, 6, 4)
            for t in (1, 3, 5):
                for mode in r.AXES:
                    row = r.single(example, t, mode)
                    records.append(row)
                    for k in r.TASKS:
                        results = row[-1][k]
                        counts = [results[m][0] for m in r.BOUND]
                        self.assertEqual(counts, sorted(counts))
                        if mode == "eight":
                            self.assertEqual(min(counts), 1)
        self.assertEqual(r.aggregate(records)["count"], 24)
        u, keys, values, q, w = example
        with self.assertRaises(ValueError):
            r.single((u, keys[:, :2], values[:, :2], q, w), 2, "first")
        example[1][0, 0] *= 2
        with self.assertRaises(ValueError):
            r.single(example, 1, "first")
