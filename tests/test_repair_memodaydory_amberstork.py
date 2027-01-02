import unittest

import numpy as np
import rtm_repair_memodaydory_amberstork as m


class RowGate(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(139300992)
        self.x = self.rng.uniform(0.4, 1.6, (16, 35))
        self.p = (np.eye(35)[22], *self.rng.dirichlet(np.ones(35), size=3))
        self.w = np.array([0.37, 0.13, 0.28, 0.22])

    def test_literal(self):
        shared = (*self.p[:3], self.p[2])
        tied = (*self.p[:3], self.p[2].copy())
        self.assertEqual(len(set(m.ARMS)), 28)
        for p in [self.p, shared, tied]:
            for threshold in [0.25, 0.5, 0.75]:
                g = np.zeros(16)
                a, b, d = m.rediscover(p, self.w, self.x, threshold, False, g)
                u, v, t = m.reference(p, self.w, self.x, threshold)
                np.testing.assert_allclose(a, u, rtol=0.0, atol=1.0e-12)
                np.testing.assert_allclose(b, v, rtol=0.0, atol=1.01e-12)
                np.testing.assert_array_equal(d, t)
                np.testing.assert_array_equal(d, g)
                np.testing.assert_allclose(a.sum(1), 1.0)
            y = m.rediscover(p, self.w, self.x, 1.0)[0]
            z = m.split.read(p, self.w, self.x, "ee", False)[0]
            np.testing.assert_allclose(y, z, atol=1.0e-12)

    def test_independence(self):
        out, ratio, dense = m.rediscover(self.p, self.w, self.x)
        for i in range(16):
            x = self.x.copy()
            x[i] = self.rng.uniform(0.02, 15.0, 35)
            u, v, t = m.rediscover(self.p, self.w, x)
            self.assertEqual(dense[i], t[i])
            self.assertEqual(ratio[i], v[i])
            np.testing.assert_allclose(out[i], u[i], atol=1.0e-14)

    def test_zero(self):
        w = np.array([1.0, 0.0, 0.0, 0.0])
        x = np.ones_like(self.x)
        x[0, 22] = 0.0
        y, r, h = m.rediscover(self.p, w, x)
        self.assertFalse(h[0])
        self.assertTrue(h[1:].all())
        self.assertTrue((r[1:] == 1.0).all())
        self.assertTrue((y[1:, 22] == 0).all())
        self.assertEqual(y[0, 22], 1.0)
        with self.assertRaises(ValueError):
            m.rediscover(self.p, w, x * 0.0)

    def test_edges(self):
        z = np.ones_like(self.x)
        for tau, expect in (
            (0.2, False),
            (0.2 - 1.0e-12, True),
            (0.2 + 1.0e-12, False),
        ):
            y, r, h = m.rediscover(self.p, self.w, z, tau)
            np.testing.assert_array_equal(r, 0.2)
            self.assertTrue((h == expect).all())
            np.testing.assert_allclose(
                y, m.reference(self.p, self.w, z, tau)[0], rtol=0.0, atol=1.0e-12
            )

    def test_soft(self):
        for x in (self.x, np.ones_like(self.x), np.where(self.x < 0.49, 0.0, self.x)):
            m1, _q, _u = m.rediscover(self.p, self.w, x, soft=True)
            np.testing.assert_allclose(
                m1, m.reference(self.p, self.w, x, soft=True)[0], rtol=0.0, atol=1.0e-12
            )
            np.testing.assert_allclose(m1.sum(1), 1.0)
        np.testing.assert_allclose(
            m.rediscover(self.p, self.w, self.x, -1.0)[0],
            m.intervene.run.excluded_product(self.x)
            / m.intervene.run.excluded_product(self.x).sum(1, keepdims=True),
        )
