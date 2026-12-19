"""Check sign constraints, clipping, exact minima and decision gates."""

import unittest

import numpy as np
import rtm_carry_online_current_asymmetric_score as score

trial = score.trial


class Asymmetric(unittest.TestCase):
    def test_optimum(self):
        z = (
            np.array([0.5, 0.5]),
            np.array([0.4, 0.4]),
            np.array([0.7, 0.5]),
            np.ones(2) / 2,
        )
        self.assertAlmostEqual(trial.optimum(z, 1)[0], 0.25)
        self.assertEqual(trial.optimum(z, -1)[0], 0.0)
        z = (z[0], z[1], 1 - z[2], z[3])
        self.assertAlmostEqual(trial.optimum(z, -1)[0], 0.25)
        self.assertEqual(trial.optimum(z, 1)[0], 0.0)
        self.assertEqual(trial.optimum(tuple(v[:0] for v in z), 1), (0.0, 0.0))

    def test_clipped_grid(self):
        rng = np.random.default_rng(222001)
        for _ in range(8):
            q, p = rng.random((2, 16))
            d = q - p
            y = rng.integers(0, 2, len(q))
            w = rng.random(len(q))
            for side in (1, -1):
                a, g = trial.optimum((q, d, y, w), side)
                self.assertTrue(0 <= a <= 1)
                options = np.linspace(0, 1, 2001)[:, None]
                naive = (
                    (q - y) ** 2 - (np.clip(q + side * options * d, 0, 1) - y) ** 2
                ) @ w
                self.assertGreaterEqual(g + 1e-12, naive.max())
                self.assertAlmostEqual(
                    g,
                    float(
                        ((q - y) ** 2 - (np.clip(q + side * a * d, 0, 1) - y) ** 2) @ w
                    ),
                )

    def test_separation(self):
        q = np.full((2, 9, 64), 0.6)
        d = np.full_like(q, 0.2)
        y = np.ones((2, 64))
        y[1] = 0
        sign = np.sign(y[:, None] - 0.5) * np.ones_like(q)
        sign[:, :, 0] = 0.0
        stats = trial.fit(q, d, y, sign)
        np.testing.assert_array_equal(stats[:, 0], 1.0)
        np.testing.assert_array_equal(stats[:, 2], 1.0)
        r = trial.apply(q, d, sign, (0.5, 0.25))
        np.testing.assert_allclose(r[:, :, 0], 0.6)
        np.testing.assert_allclose(r[0, :, 1:], 0.7)
        np.testing.assert_allclose(r[1, :, 1:], 0.55)

    def test_gates(self):
        rows = {
            k: {s: {"bounds": [0.00001, 0.01]} for s in ("all", "returnedRule")}
            for k in score.ALL
        }
        rows["none"] = {k: {"mean": 0.0} for k in score.prior.previous.PROTECT}
        self.assertTrue(all(score.gates(rows).values()))
        rows["arrivalMLPEnd"]["all"]["bounds"][0] = 0.0
        rows["alignedDirect"]["returnedRule"]["bounds"][0] = 0.0
        rows["none"]["novel"]["mean"] = -1e-7
        self.assertFalse(any(score.gates(rows).values()))
