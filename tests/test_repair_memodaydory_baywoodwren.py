import unittest

import rtm_repair_memodaydory_baywoodwren as d


class Scores(unittest.TestCase):
    def test_dense(self):
        trained = d.a.c.fit(180956001)
        for k in range(8):
            d.trial(180956101 + k, k, trained, 0.33, 64)

    def test_asymmetric(self):
        rng = d.np.random.default_rng(180956201)
        size = 49
        p = rng.random(size)
        u = d.np.linspace(0, 1, size)
        k = rng.random((3, 3))
        k /= k.sum()
        op = d.a.f.b.e.Fit(0.2, 0.7, k)
        A, B = rng.random((2, size))
        for mode in (0, 1):
            dense = d.np.zeros(size)
            for delta in range(-2, 3):
                v = d.a.f.View(
                    None,
                    d.np.full(size, delta),
                    d.np.full(size, 2 + mode * delta),
                    p,
                    u,
                )
                x, y = d.a.f.channels(v, op)
                dense += (A[:, None] * x + B[:, None] * y).max(1)
            d.np.testing.assert_allclose(
                dense, d.block(A, B, u, mode, p, k), rtol=0, atol=2e-12
            )
