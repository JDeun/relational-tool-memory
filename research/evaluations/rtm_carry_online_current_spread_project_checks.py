"""Check projection boundaries, weighted fits and paired equal-environment averaging."""

import unittest

import numpy as np
import rtm_carry_online_current_spread_project as run


class Project(unittest.TestCase):
    def test_pinned_endpoints(self):
        a = np.full((9, 5), 0.5)
        d = np.full_like(a, 0.8)
        for scale, expected in [(-1.0, 0.0), (0.25, 0.25), (1.5, 1.0)]:
            p, meta = run.project(a, d, a + scale * (d - a))
            self.assertAlmostEqual(meta["lambda"], expected)
            np.testing.assert_allclose(p, a + expected * (d - a), atol=1e-14, rtol=0)
        self.assertEqual(run.project(a, a, d)[1]["lambda"], 0.0)

    def test_path_weights(self):
        d = np.ones((9, 3))
        h = np.zeros_like(d)
        h[0] = 1.0
        p, _ = run.project(h * 0, d, h)
        np.testing.assert_allclose(p, run.trial.W[0], atol=1e-14, rtol=0)

    def test_equal_environment_mass(self):
        z = np.zeros((2, 256, 64))
        z[0, 128:] = 0.4
        z[1, 128:] = 0.8
        mask = np.ones(z.shape[1:], bool)
        mask[128:, 1:] = False
        r, boot = run.collapse(z, mask, [np.ones((8, 128))] * 2)
        self.assertAlmostEqual(r["mean"], 0.3)
        np.testing.assert_allclose(boot, 0.3, atol=1e-14, rtol=0)
        with self.assertRaises(ValueError):
            run.collapse(z, ~mask, [np.ones((8, 128))] * 2)


if __name__ == "__main__":
    unittest.main()
