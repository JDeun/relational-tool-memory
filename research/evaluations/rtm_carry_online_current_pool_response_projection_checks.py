"""Independent weighted design checks for the residual projection."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_response_projection as study


class Projection(unittest.TestCase):
    def test_independent(self):
        rng = np.random.default_rng(3037)
        z = rng.normal(size=(5, 2, 9, 6, 4))
        d = rng.normal(size=(5, 2, 9, 7))
        z[..., -1, :] = 0
        z[..., 0, :] = z[..., study.extra.BASE, :] @ rng.normal(size=(4, 4))
        doc = study.project([(z, d)])
        v = study.apply(z, doc)
        self.assertFalse(v[..., 0, :].any())
        self.assertFalse(v[..., study.extra.BASE, :].any())
        w = np.sqrt((d**2).sum(-1) * study.prev.old.W)[..., None]
        a = (w * z[..., study.extra.BASE, :]).reshape(-1, 4)
        b = (w * z[..., 1, :]).reshape(-1, 4)
        ref = np.linalg.lstsq(a, b, rcond=1e-6)[0]
        np.testing.assert_allclose(
            v[..., 1, :],
            z[..., 1, :] - z[..., study.extra.BASE, :] @ ref,
            atol=1e-12,
            rtol=0,
        )

    def test_singular(self):
        z = np.ones((2, 1, 9, 6, 4))
        z[..., -1, :] = 0.0
        d = np.ones((2, 1, 9, 3))
        doc = study.project([(z, d)])
        self.assertFalse(study.apply(z, doc).any())
        self.assertLess(max(doc["orthogonality"]), 1e-12)


if __name__ == "__main__":
    unittest.main()
