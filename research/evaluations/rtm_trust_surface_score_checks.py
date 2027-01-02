"""Check that the interpolation allowance contains known and dense minima."""

import unittest

import numpy as np
import rtm_trust_surface_score as study


class EnvelopeTests(unittest.TestCase):
    def test_off_grid(self):
        y = np.r_[np.zeros(13), np.ones(19)]
        x = np.tile(np.eye(2), (32, 1, 1))
        exact = np.square(y - y.mean()).sum() / 64
        lo, hi = study.minimum(x, y, -1.0001, 1.0002)
        self.assertLess(lo, exact)
        self.assertGreater(hi, exact)
        self.assertLess(hi - lo, 8.1e-8)

    def test_curve(self):
        rng = np.random.default_rng(1220)
        for _ in range(12):
            x = rng.uniform(0.0, 1.0, (32, 2, 2))
            y = rng.integers(2, size=32)
            left, right = sorted(rng.uniform(-2, 2, 2))
            lower, grid = study.minimum(x, y, left, right)
            q = study.surf.predict(x, np.linspace(left, right, 12001))
            dense = np.square(q - y).sum(1).min() / 64
            self.assertLessEqual(lower, dense + 1e-14)
            self.assertLessEqual(grid, dense + 8.1e-8)

    def test_single_sided(self):
        x = np.tile(np.eye(2), (32, 1, 1))
        y = np.ones(32)
        nodes = [{"curve": x, "ranges": [(-16, 16)]}]
        np.testing.assert_allclose(study.domain(nodes, x, y, -1, 0), 0, atol=9e-8)
        z = study.domain(nodes, x, y, 0, 3)
        self.assertEqual(z[0, 1], 0)
        np.testing.assert_array_equal(z[1], z[2])
        self.assertGreater(z[1, 1], 0.12)
