"""Check the shared head against the single-reader formula and zero branch."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_response_early_score as study


class Early(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3058)
        self.x = rng.normal(size=(2, 2, 3, 5, 20))
        self.signal = rng.normal(size=(2, 2, 3, 8, 4))
        self.early = np.zeros((2, 2, 3, 5), bool)
        self.early[..., 2:4] = True
        self.anchor = 0.4 * self.early
        self.mlp = rng.normal(size=(2, 2, 3, 4))
        self.mean = rng.normal(size=(2, 2, 3, 4))
        self.mat = rng.normal(size=(4, 6, 4))
        self.theta = rng.normal(size=(6, 4, 20)) * 0.01
        self.doc = {
            "projection": {"matrix": self.mat, "zero": [False] * 6},
            "theta": self.theta,
        }

    def test_loop(self):
        u = study.adjust(
            self.x, self.early, self.anchor, self.signal, self.mlp, self.mean, self.doc
        )
        for j in range(8):
            raw = self.signal[:, :, :, j] - self.mean - self.mlp @ self.mat[:, 0]
            change = np.sum(self.x * (raw @ self.theta[0])[..., None, :], -1)
            want = (self.anchor + change).clip(0, 1) * self.early
            np.testing.assert_allclose(u[:, :, :, j], want, rtol=0, atol=1e-14)
        np.testing.assert_array_equal(u[:, :, :, -1], self.anchor)

    def test_no_extra(self):
        z = self.mean + self.mlp @ self.mat[:, 0]
        u = study.adjust(
            self.x,
            self.early,
            self.anchor,
            z[..., None, :],
            self.mlp,
            self.mean,
            self.doc,
        )
        np.testing.assert_allclose(u[:, :, :, 0], self.anchor, rtol=0, atol=1e-14)


if __name__ == "__main__":
    unittest.main()
