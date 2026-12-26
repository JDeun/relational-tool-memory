"""Check common prediction reuse and exclusion of the evaluation fold."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_response_centered as study


class Centered(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3015)
        self.x = rng.normal(size=(2, 2, 9, 4, 20))
        self.x[..., 0] = 1
        self.x[..., 1:3] = 0
        self.z = rng.normal(size=(2, 2, 9, 6, 4))
        self.z[..., 5, :] = 0
        self.cell = np.zeros((8, 6, 4))
        self.cell[0, :5] = 0.01
        self.w = np.eye(20)[0] * 0.4
        mask = np.zeros((2, 2, 9, 4), bool)
        mask[..., 2] = True
        self.feat = self.x, self.z, mask, mask * 0.2, rng.normal(size=mask.shape)

    def test_center(self):
        x, z, d, r, a, early = study.centered(self.feat, self.cell, self.w)
        np.testing.assert_allclose(a, early * 0.4)
        np.testing.assert_allclose(r, self.feat[-1] + a * d)
        np.testing.assert_allclose(z, self.z - self.cell[0])
        theta = np.ones((6, 4, 20))
        u = study.apply(x, z, a, early, theta)
        np.testing.assert_array_equal(u[:, :, :, 5], a)
        self.assertFalse(u[..., :2].any() or u[..., 3].any())
        v = study.apply(x, np.zeros_like(z), a, early, theta)
        np.testing.assert_array_equal(v, np.broadcast_to(a[:, :, :, None], u.shape))

    def test_holdout(self):
        doc = study.train([None, *[self.feat] * 4], 0, self.cell, self.w)
        self.assertNotIn(study.prev.TRIALS[0], doc["trained"])
        np.testing.assert_array_equal(doc["theta"][0], doc["theta"][5])
        self.assertGreater(np.abs(doc["theta"][0]).max(), 0)


if __name__ == "__main__":
    unittest.main()
