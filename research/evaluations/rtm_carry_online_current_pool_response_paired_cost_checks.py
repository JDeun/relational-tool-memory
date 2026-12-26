"""Check the paired objective using directly augmented least squares."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_response_paired_cost as study


class Cost(unittest.TestCase):
    def test_augmented(self):
        rng = np.random.default_rng(2975)
        x = rng.normal(size=(2, 2, 3, 4, 20))
        z = rng.normal(size=(2, 2, 3, 2, 4))
        d = rng.normal(size=(2, 2, 3, 4))
        d[:, :, 0] = 0
        y = rng.integers(0, 2, (2, 4))
        p = rng.random((2, 2, 3, 2, 4))
        p[:, :, 1:, 1] = p[:, :, 1:, 0]
        w = np.array([0.5, 0.25, 0.25])
        g, r = study.signed.moments(x, z, d, p[:, :, :, 0] - y[:, None, None], w)
        u, v = study.mean_stats(x, z, d, p, y, w)
        np.testing.assert_array_equal(
            r[0],
            study.signed.moments(x, z, d, p[:, :, :, 1] - y[:, None, None], w)[1][0],
        )
        for j in range(2):
            for k in study.COSTS:
                design = []
                targets = []
                for h, s, t in np.ndindex(2, 2, 4):
                    rows = np.stack(
                        [
                            np.outer(z[h, s, i, j], x[h, s, i, t]).ravel()
                            * d[h, s, i, t]
                            for i in range(3)
                        ]
                    )
                    b = y[h, t] - p[h, s, :, j, t]
                    design.append(w @ rows)
                    targets.append(w @ b)
                    design.extend((rows - w @ rows) * np.sqrt(k * w[:, None]))
                    targets.extend((b - w @ b) * np.sqrt(k * w))
                design.extend(np.eye(80) * np.sqrt(np.trace(g[j]) / 80))
                targets.extend(np.zeros(80))
                theta, err = study.solve(
                    (1 - k) * u[j] + k * g[j], (1 - k) * v[j] + k * r[j], g[j], k
                )
                expect = np.linalg.lstsq(np.stack(design), targets, rcond=None)[0]
                np.testing.assert_allclose(theta.ravel(), expect, atol=1e-12, rtol=0)
                self.assertLess(err, 1e-10)

    def test_no_adjustment(self):
        g = np.zeros((80, 80))
        for k in study.COSTS:
            theta, err = study.solve(g, np.zeros(80), g, k)
            self.assertFalse(theta.any())
            self.assertEqual(err, 0.0)


if __name__ == "__main__":
    unittest.main()
