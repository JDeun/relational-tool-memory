"""R2430. Exhaustive short sequences, ties and nearest-score extension."""

import unittest

import numpy as np
import rtm_carry_online_current_trust_isotonic as cal


class Curve(unittest.TestCase):
    def test_small(self):
        rng = np.random.default_rng(2430)
        for _ in range(32):
            n = 7
            x = np.arange(n, dtype=float)
            d = rng.uniform(0.01, 1, n)
            g = rng.uniform(-1, 1, n)
            w = rng.uniform(0.1, 1, n)
            xx, z, gap = cal.curve(x, g, d, w)
            self.assertLess(abs(gap), 1e-11)
            np.testing.assert_array_equal(x, xx)

            def loss(v, w=w, d=d, g=g):
                return float(w @ (d * v * v - (d + g) * v))

            best = np.inf
            for cut in range(1 << (n - 1)):
                v = np.empty(n)
                start = 0
                for j in range(1, n + 1):
                    if j == n or cut & (1 << (j - 1)):
                        s = slice(start, j)
                        v[s] = np.clip(
                            (w[s] @ (d[s] + g[s])) / (2 * (w[s] @ d[s])), 0, 1
                        )
                        start = j
                if (np.diff(v) >= 0).all():
                    best = min(best, loss(v))
            self.assertAlmostEqual(loss(z), best, places=12)

    def test_extension(self):
        x = np.array([0.0, 0.125, 0.25, 0.5, 0.625, 0.75, 1.0])
        np.testing.assert_array_equal(
            cal.apply(x, np.array([0.25, 0.75]), np.array([0.0, 1.0])),
            [0, 0, 0, 0, 1, 1, 1],
        )

    def test_ties(self):
        xx, z, _ = cal.curve(
            np.array([0.2, 0.2, 0.3, 0.4]),
            np.array([-1.0, 1.0, 0.0, 2.0]),
            np.array([1.0, 1.0, 0.0, 1.0]),
            np.ones(4),
        )
        np.testing.assert_array_equal(xx, [0.2, 0.4])
        np.testing.assert_array_equal(z, [0.5, 1.0])


if __name__ == "__main__":
    unittest.main()
