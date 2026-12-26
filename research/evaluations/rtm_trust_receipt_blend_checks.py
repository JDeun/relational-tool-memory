"""Direct scoring over the full simplex grid and all single-error assignments."""

import unittest

import numpy as np
import rtm_trust_receipt_blend as b


class BlendTests(unittest.TestCase):
    def test_grid(self):
        rng = np.random.default_rng(1522)
        y = rng.integers(2, size=(3, 4, 6))
        p = rng.random(y.shape)
        v = rng.random((3, 4, 2, 6, 3))
        game = b.matrices(p, y, v)
        result = b.solve(p, y, v, steps=30)
        best = -1
        for i in range(17):
            for j in range(17 - i):
                w = np.array([i, j, 16 - i - j]) / 16
                z = v @ w
                actual = []
                for flip in range(-1, 4):
                    mask = np.arange(4)[None, :, None] == flip
                    pred = np.where(mask, z[:, :, 1], z[:, :, 0])
                    actual.append(((p - y) ** 2 - (pred - y) ** 2).mean((1, 2)))
                gains = np.stack(actual, axis=1)
                np.testing.assert_allclose((game @ w) @ w, gains, rtol=0, atol=1e-14)
                best = max(best, gains.min(1).mean())
        self.assertLessEqual(best, result["upper"]["gain"] + 1e-12)
        self.assertLessEqual(result["lower"]["gain"], result["upper"]["gain"] + 1e-12)

    def test_tie(self):
        p = np.full((1, 2, 3), 0.5)
        y = np.ones_like(p, dtype=int)
        v = np.full((1, 2, 2, 3, 2), 0.75)
        result = b.solve(p, y, v, steps=4)
        self.assertEqual(result["active"], [0, 1])
        self.assertEqual(result["worst"], [0])
        for name in ("upper", "lower"):
            self.assertEqual(result[name]["gain"], 3 / 16)
            self.assertFalse(result[name]["below"])
