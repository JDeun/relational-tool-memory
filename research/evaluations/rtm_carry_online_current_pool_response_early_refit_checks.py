"""Reader isolation and direct weighted-projection checks for all eight signals."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_response_early_refit as study


class Refit(unittest.TestCase):
    def test_cell_order(self):
        rng = np.random.default_rng(3066)
        z = rng.normal(size=(4, 2, 9, 8, 4))
        labels = np.arange(72).reshape(4, 2, 9) % 7
        cell = study.fit_cells([(labels, z)])
        for i in range(8):
            w = np.broadcast_to(study.prev.old.W, labels.shape)
            mask = labels == i if i < 7 else labels >= 0
            np.testing.assert_allclose(
                cell[i],
                np.average(z[mask], axis=0, weights=w[mask]),
                atol=1e-12,
                rtol=0,
            )

    def test_projection_order(self):
        rng = np.random.default_rng(3067)
        z = rng.normal(size=(4, 2, 9, 8, 4))
        a = rng.normal(size=(4, 2, 9, 4))
        d = rng.normal(size=(4, 2, 9, 5))
        z[..., 4, :] = a
        pr = study.project([(None, a, d, None, z)])
        out = study.remove(a, z, pr)
        self.assertFalse(out[..., 4, :].any())
        w = np.sqrt((d**2).sum(-1) * study.prev.old.W)[..., None]
        for i in range(8):
            target = (w * z[..., i, :]).reshape(-1, 4)
            mat = np.linalg.lstsq((w * a).reshape(-1, 4), target, rcond=1e-6)[0]
            np.testing.assert_allclose(
                out[..., i, :], z[..., i, :] - a @ mat, atol=1e-12, rtol=0
            )


if __name__ == "__main__":
    unittest.main()
