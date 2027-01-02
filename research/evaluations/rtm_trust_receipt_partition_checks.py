"""Cross-check partitioned trust against enumeration and unpartitioned play."""

import unittest
from itertools import combinations_with_replacement, product

import numpy as np
import rtm_trust_receipt_partition as u


class Partition(unittest.TestCase):
    def test_edges(self):
        g = u.contexts(
            np.array([-1, 0, 3, 4, 15, 16]),
            np.array([0, 0.025, -0.1, 0.25, 0.099, 0.3]),
            np.array([0, 0, 1, 1, 0, 1]),
        )
        np.testing.assert_array_equal(g["delay"], [0, 0, 0, 1, 1, 2])
        np.testing.assert_array_equal(g["size"], [0, 1, 2, 3, 1, 3])
        np.testing.assert_array_equal(g["sign"], [1, 1, 0, 1, 1, 1])
        self.assertEqual(g["joint"][-1], 47)

    def test_game(self):
        rng = np.random.default_rng(1507)
        r = rng.integers(2, size=(2, 2, 2, 3))
        p = rng.random((2, 2, 3))
        q = rng.random(r.shape)
        y = rng.integers(2, size=p.shape)
        data = (r, p, q, y)
        one = u.solve(data, np.zeros_like(r), steps=10)
        old = u.m.solve(*data, steps=10)
        self.assertAlmostEqual(one["upper"], old["maxGainUpper"], places=10)
        self.assertAlmostEqual(one["feasible"], old["feasible"])
        g = rng.integers(2, size=r.shape)
        res = u.solve(data, g, steps=10)
        grid = list(combinations_with_replacement(np.linspace(0, 1, 6), 2))
        best = -1
        for pair in product(grid, repeat=2):
            a = np.asarray(pair)[g, r]
            v = p[:, :, None] + a * (q - p[:, :, None])
            scores = []
            for flips in product((-1, 0, 1), repeat=2):
                mask = np.array(flips)[:, None] == np.arange(2)[None]
                pred = np.where(mask[:, :, None], v[:, :, 1], v[:, :, 0])
                scores.append(((p - y) ** 2 - (pred - y) ** 2).mean())
            best = max(best, min(scores))
        self.assertGreaterEqual(res["upper"] + 1e-12, best)
        self.assertGreaterEqual(res["upper"] + 1e-12, one["feasible"])
