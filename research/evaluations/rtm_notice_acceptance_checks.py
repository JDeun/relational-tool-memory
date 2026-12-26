"""Box-constrained least squares and reversible verification."""

import unittest

import numpy as np
import rtm_notice_acceptance as trial


class AcceptanceChecks(unittest.TestCase):
    def test_optimal(self):
        rng = np.random.default_rng(81101)
        for _ in range(64):
            f, g, y = rng.random((3, 4, 8))
            w = rng.random((4, 1))
            s = trial.fit(f, g, y, w)
            self.assertTrue(0 <= s <= 1)
            optimum = (w * (f + s * (g - f) - y) ** 2).sum()
            sweep = np.linspace(0, 1, 1001)[:, None, None]
            best = (w * (f + sweep * (g - f) - y) ** 2).sum((1, 2)).min()
            self.assertLessEqual(optimum, best + 1e-12)
            self.assertEqual(trial.fit(f, f, y, w), 0)

    def test_identity(self):
        f = np.zeros((2, 8))
        g = np.ones_like(f)
        swap = np.array([[False], [True]])
        y = np.where(swap, 0.2, 0.8) * g
        params = trial.fitted(f, g, y, np.ones_like(swap), swap)
        self.assertAlmostEqual(params["swapped"], 0.2)
        self.assertAlmostEqual(params["original"], 0.8)
        np.testing.assert_allclose(trial.predict(f, g, swap, params, True), y, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(trial.predict(f, g, swap, params, False), f)


if __name__ == "__main__":
    unittest.main()
