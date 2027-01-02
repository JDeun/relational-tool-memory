"""Independent checks of the monotone ceiling and the adversary's allocation."""

import unittest
from itertools import combinations_with_replacement, product

import numpy as np
import rtm_trust_receipt_isotonic as m


class TestBounds(unittest.TestCase):
    def test_suffix(self):
        b = np.array([0.6, 0.0, -0.2, 0.8])
        c = np.array([0.5, 0.0, 0.5, 0.5])
        t = m.isotonic(b, c)
        np.testing.assert_allclose(t, [0.2, 0.2, 0.2, 0.8])
        grid = np.array(list(combinations_with_replacement(np.linspace(0, 1, 11), 4)))
        exact = np.max(grid @ b - grid**2 @ c)
        self.assertAlmostEqual(float(np.sum(t * (b - c * t))), exact)
        self.assertAlmostEqual(m.ceiling(b, c, t), exact)
        self.assertGreaterEqual(m.ceiling(b, c, np.full(4, 0.4)), exact)

    def test_game(self):
        rng = np.random.default_rng(150501)
        r = rng.integers(3, size=(2, 3, 2, 5)) / 2
        base = rng.random((2, 3, 5))
        reply = rng.random(r.shape)
        y = rng.integers(2, size=base.shape)
        result = m.solve(r, base, reply, y, steps=12)
        self.assertEqual(result["points"], 3)
        weights = np.array(result["weights"])
        self.assertEqual(weights.shape, (2, 4))
        self.assertTrue((weights >= 0).all())
        optimum = -1
        for z in combinations_with_replacement(np.linspace(0, 1, 9), 3):
            t = np.asarray(z)[(r * 2).astype(int)]
            preds = base[:, :, None] + t * (reply - base[:, :, None])
            scores = []
            for i, j in product(range(4), repeat=2):
                choose = np.arange(3)[None, :] == np.array([i, j])[:, None]
                out = np.where(choose[:, :, None], preds[:, :, 1], preds[:, :, 0])
                scores.append(((y - base) ** 2 - (y - out) ** 2).mean())
            optimum = max(optimum, min(scores))
        self.assertGreaterEqual(result["maxGainUpper"], optimum)
        self.assertLessEqual(result["feasible"], result["maxGainUpper"])
