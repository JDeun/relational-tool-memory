"""Verify the signed head against weighted design rows and an independent solver."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_response_signed as study


class Signed(unittest.TestCase):
    def test_moments(self):
        rng = np.random.default_rng(2962)
        x = rng.normal(size=(3, 2, 4, 5, 20))
        z = rng.normal(size=(3, 2, 4, 2, 4))
        d, y = rng.normal(size=(2, 3, 2, 4, 5))
        d[:, 0, 1, :] = 0
        w = np.array([0.2, 0.2, 0.5, 0.1])
        g, r = study.moments(x, z, d, y, w)
        for j in range(2):
            design = []
            target = []
            for h, s, p, t in np.ndindex(d.shape):
                design.append(
                    np.outer(z[h, s, p, j], x[h, s, p, t]).ravel()
                    * d[h, s, p, t]
                    * np.sqrt(w[p])
                )
                target.append(-y[h, s, p, t] * np.sqrt(w[p]))
            a = np.stack(design)
            b = np.asarray(target)
            np.testing.assert_allclose(g[j], a.T @ a, atol=1e-12)
            np.testing.assert_allclose(r[j], a.T @ b, atol=1e-12)
            theta, rho, err = study.solve(g[j], r[j])
            aug = np.vstack([a, np.eye(80) * np.sqrt(rho)])
            expected = np.linalg.lstsq(aug, np.pad(b, (0, 80)), rcond=None)[0]
            np.testing.assert_allclose(theta.ravel(), expected, atol=1e-12)
            self.assertLess(err, 1e-10)

    def test_zero(self):
        a, rho, err = study.solve(np.zeros((80, 80)), np.zeros(80))
        self.assertFalse(a.any())
        self.assertEqual((rho, err), (0, 0))

    def test_holdout(self):
        g = np.tile(np.eye(80), (7, 1, 1))
        r = np.ones((7, 80))
        g[study.OFF] = 0
        r[study.OFF] = 0
        w, record = study.fit([None, *[(g, r)] * 4], 0)
        self.assertNotIn(study.prev.TRIALS[0], record["trained"])
        np.testing.assert_allclose(w, 0.5)


if __name__ == "__main__":
    unittest.main()
