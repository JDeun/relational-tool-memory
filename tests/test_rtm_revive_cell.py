import unittest

import numpy as np
import rtm_revive_cell as c
from rtm_revive_stream import likelihood


class Memory(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(509109901)
        self.h = rng.integers(0, 16, (9, 4, 4))
        self.w = c.init(509109902)

    def test_independent(self):
        p, _ = c.read(self.w, self.h)
        np.testing.assert_allclose(
            p, c.reference(self.w, self.h), rtol=1e-12, atol=1e-14
        )
        self.assertLessEqual(sum(x.size for x in self.w), 1024)

    def test_removed(self):
        x, _ = c.read(self.w, self.h, "removed")
        y, _ = c.read(self.w, self.h, sign=0)
        np.testing.assert_array_equal(x, y)

    def test_gradient_all_paths(self):
        x, r = c.features(self.h)
        y = self.h[:, -2].copy()
        y[2:5] = self.h[2:5, -1]
        mass = likelihood(self.h, y)
        rng = np.random.default_rng(509109903)
        for mode in c.MODES:

            def f(w, mode=mode):
                return c.value_and_grad(w, x, r, mass, mode)

            _, g = f(self.w)
            for i, w in enumerate(self.w):
                u = rng.normal(size=w.shape)
                up = self.w.copy()
                down = self.w.copy()
                up[i] = w + 1e-5 * u
                down[i] = w - 1e-5 * u
                self.assertAlmostEqual(
                    (f(up)[0] - f(down)[0]) / 2e-5, float(np.sum(g[i] * u)), places=7
                )
