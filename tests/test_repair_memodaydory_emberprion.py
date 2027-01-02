import unittest

import numpy as np
import rtm_repair_memodaydory_emberprion as t


class Residual(unittest.TestCase):
    def test_equivalent_ridge(self):
        rng = np.random.default_rng(980425)
        x = rng.normal(size=(32, 5))
        y = rng.integers(4, size=32)
        h = rng.dirichlet(np.ones(4), size=32)
        d = rng.normal(size=(32, 4))
        n, u = t.target(h, d, y)
        full = t.c.ridge(
            (d[:, :, None] * x[:, None, :]).reshape(-1, 5),
            (np.eye(4)[y] - h).ravel(),
            1.0,
        )
        np.testing.assert_allclose(t.ridge(x, n, u), full)

    def test_cutoff(self):
        rng = np.random.default_rng(980426)
        b, _ = t.l.batch(rng, 8)
        m = t.r.train(rng)
        a = t.evidence(m, b.past, 3)
        log = b.past
        x = log.confirmed.copy()
        x[log.arrived > 3] = 0
        np.testing.assert_array_equal(a, t.evidence(m, log._replace(confirmed=x), 3))
        self.assertEqual(a.shape, (8, 3, 4, 3))
