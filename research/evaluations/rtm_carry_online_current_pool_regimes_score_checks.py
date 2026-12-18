"""R2703. Check separately changing the regime odds and conditional forecasts."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_regimes_score as run


class Components(unittest.TestCase):
    def test_conditional_swap(self):
        a0, c0, z0 = 0.4, 0.8, 0.2
        a1, c1, z1 = 0.9, 0.1, 0.6
        b = np.array([z0 * a0 + (1 - z0) * c0])
        f = np.array([z1 * a1 + (1 - z1) * c1])
        out = run.split(b, f, np.array([[z0, z0 * a0, z1, z1 * a1]]))
        self.assertAlmostEqual(out["sameOnly"][0], z1 * a0 + (1 - z1) * c1)
        self.assertAlmostEqual(out["differentOnly"][0], z1 * a1 + (1 - z1) * c0)
        self.assertAlmostEqual(out["massOnly"][0], z1 * a0 + (1 - z1) * c0)
        self.assertAlmostEqual(out["conditionalOnly"][0], z0 * a1 + (1 - z0) * c1)

    def test_support(self):
        b = np.array([0.2, 0.2])
        f = np.array([0.8, 0.8])
        z = np.array([[0.0, 0.0, 0.0, 0.0], [1.0, 0.2, 1.0, 0.8]])
        out = run.split(b, f, z)
        np.testing.assert_array_equal(out["sameOnly"], [0.8, 0.2])
        np.testing.assert_array_equal(out["differentOnly"], [0.2, 0.8])
        z[0, 2] = 0.1
        with self.assertRaises(AssertionError):
            run.split(b, f, z)

    def test_loss_paths(self):
        loss = {
            k: np.array([i / 10.0])
            for i, k in enumerate(
                (
                    "none",
                    "full",
                    "massOnly",
                    "conditionalOnly",
                    "sameOnly",
                    "differentOnly",
                )
            )
        }
        c = run.components(loss, np.array([True]))
        for k in ("massSameDifferent", "massDifferentSame", "conditionalsMass"):
            self.assertAlmostEqual(sum(c[k]), -0.1)


if __name__ == "__main__":
    unittest.main()
