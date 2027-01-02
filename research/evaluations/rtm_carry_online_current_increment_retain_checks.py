"""R3140. Compare factored normal equations with raw weighted regression and ablation."""

import unittest

import numpy as np
import rtm_carry_online_current_increment_retain_score as s


class Retain(unittest.TestCase):
    def test_fit(self):
        rng = np.random.default_rng(314001)
        x = rng.normal(size=(3, 9, 12, 10))
        z = np.ones((3, 9, 13, 5))
        z[..., :12, 1:] = rng.normal(size=(3, 9, 12, 4))
        z[..., 12, 1:] = 0.0
        delta = rng.normal(size=x.shape[:3])
        residual = rng.normal(size=delta.shape)
        g, r = s.fit.moments(x, z, delta, residual)
        theta, _ = s.fit.solve(g, r)
        for k in range(13):
            root = np.sqrt(s.trial.W[None, :, None])
            design = np.einsum(
                "hpi,hptj->hptij", z[:, :, k], x * (delta * root)[..., None]
            ).reshape(-1, 50)
            response = (residual * root).ravel()
            lhs = np.vstack([design, np.eye(50) / 4])
            rhs = np.r_[response, np.zeros(50)]
            estimate = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
            np.testing.assert_allclose(theta[k].ravel(), estimate, atol=1e-11, rtol=0)

    def test_erase(self):
        rng = np.random.default_rng(314002)
        theta = rng.normal(size=(13, 5, 10)) / 10
        z = rng.normal(size=(2, 9, 13, 5))
        z[..., 0] = 1.0
        x = rng.normal(size=(2, 9, 64, 10))
        x[:, :, :14] = 0.0
        base = rng.random((2, 9, 64))
        p = rng.random(base.shape)
        actual = s.predict(x, z, theta, p, base)
        z[..., 1:] = 0.0
        removed = s.predict(x, z, theta, p, base)
        self.assertTrue((abs(actual[:4] - removed[:4]) > 0.01).any())
        np.testing.assert_array_equal(removed[:4], actual[-5:-1])
        np.testing.assert_array_equal(
            actual[..., :14], np.broadcast_to(p, actual.shape)[..., :14]
        )

    def test_future(self):
        steps = np.array([[2, 3, 8, 15, 21, 27, 40, 50]])
        stop = np.zeros((1, 9), int)
        b = np.full((1, 9, 64), 0.4)
        f = np.full((1, 9, 8, 64), 0.8)
        x, live = s.fit.design(steps, stop, stop, stop, b, f)
        self.assertFalse(live[..., :8].any())
        self.assertTrue(live[..., 8].all())
        self.assertFalse(x[..., :8, :].any())
        b[..., 14:] = 0.9
        f[..., 14:] = 0.1
        z, _ = s.fit.design(steps, stop, stop, stop, b, f)
        np.testing.assert_array_equal(x[..., :14, :], z[..., :14, :])


if __name__ == "__main__":
    unittest.main()
