import unittest

import numpy as np
import rtm_repair_memodaydory_fawncrake as r


class Posterior(unittest.TestCase):
    def test_explicit(self):
        rng = np.random.default_rng(106999001)
        x = rng.dirichlet(np.ones(25)).reshape(5, 5)
        for h, u in r.GRID:
            y = np.zeros_like(x)
            for i, j, k in np.ndindex(5, 5, 5):
                y[i, k] += x[i, j] * (
                    (1 - h) * (k == j) + h * (u * (k == i) + (1 - u) / 5)
                )
            np.testing.assert_allclose(y, r.shift(x, (h, u)))

    def test_temporal(self):
        rng = np.random.default_rng(106999002)
        w = r.reset(rng.random(35), 35)
        like = rng.random((16, 35))
        p = r.prior(w, like, (0.25, 0.5))
        like[6:] *= rng.random((10, 35))
        q = r.prior(w, like, (0.25, 0.5))
        np.testing.assert_array_equal(p[:7], q[:7])
        self.assertGreater(abs(p[7:] - q[7:]).max(), 0)
