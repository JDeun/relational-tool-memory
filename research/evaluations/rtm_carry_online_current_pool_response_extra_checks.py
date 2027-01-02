"""Verify the MLP6-only path, sequential residual and held-trial mask."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_response_extra as study


class Extra(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3022)
        self.x = rng.normal(size=(2, 2, 9, 4, 20))
        self.x[..., 0] = 1
        self.x[..., 1:3] = 0
        self.z = rng.normal(size=(2, 2, 9, 6, 4))
        self.z[..., 5, :] = 0
        self.cell = np.zeros((8, 6, 4))
        self.w = np.eye(20)[0] * 0.4
        self.initial = rng.normal(size=(6, 4, 20)) * 0.04
        self.mask = np.zeros((2, 2, 9, 4), bool)
        self.mask[..., 2] = True
        self.features = (
            self.x,
            self.z,
            self.mask,
            self.mask * 0.2,
            rng.normal(size=self.mask.shape),
        )
        self.params = self.cell, self.w, self.initial[study.BASE]

    def test_path(self):
        x, z, d, r, u, early = study.stage(self.features, *self.params)
        ref = study.first.apply(x, z, early * 0.4, early, self.initial)[
            :, :, :, study.BASE
        ]
        np.testing.assert_allclose(u, ref, atol=1e-14, rtol=0)
        np.testing.assert_allclose(r, self.features[-1] + d * ref, atol=1e-14, rtol=0)
        raw = np.full((2, 2, 9, 6, 4), 0.35)
        raw[:, :, :, study.BASE, :] = 0.7
        base = np.full((2, 9, 4), 0.9)
        row = ((None, (raw, base)),)
        v, _ = study.predict(row, self.features, *self.params, self.initial)
        np.testing.assert_array_equal(v[..., 0], 0.7)
        np.testing.assert_allclose(v[:, :, :, -1], 0.7 + ref * 0.2, atol=1e-14, rtol=0)

    def test_held(self):
        doc = study.train([self.features] * 4 + [None], 4, *self.params)
        self.assertNotIn(study.prev.TRIALS[4], doc["trained"])
        self.assertGreater(np.abs(doc["theta"][0]).max(), 0)
        self.assertLess(max(doc["errors"]), 1e-10)


if __name__ == "__main__":
    unittest.main()
