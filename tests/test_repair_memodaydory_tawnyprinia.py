import unittest

import numpy as np
import rtm_repair_memodaydory_tawnyprinia as m


class RowGate(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(139300991)
        self.x = self.rng.uniform(0.4, 1.6, (16, 35))
        self.p = (np.eye(35)[22], *self.rng.dirichlet(np.ones(35), size=3))
        self.w = np.array([0.37, 0.13, 0.28, 0.22])

    def test_factors(self):
        for x in (self.x, np.where(self.x < 0.65, 0.0, self.x)):
            excl = m.excluded_product(x)
            for i in range(len(x)):
                np.testing.assert_allclose(excl[i], np.delete(x, i, axis=0).prod(0))

    def test_literal(self):
        shared = (*self.p[:3], self.p[2])
        tied = (*self.p[:3], self.p[2].copy())
        self.assertEqual(len(set(m.ARMS)), 23)
        for p in [self.p, shared, tied]:
            for threshold in [0.25, 0.5, 0.75]:
                g = np.zeros(16)
                a, b, d = m.sparse_ee(p, self.w, self.x, threshold, False, g)
                u, v, t = m.literal_ee(p, self.w, self.x, threshold)
                np.testing.assert_allclose(a, u, rtol=0.0, atol=1.0e-12)
                np.testing.assert_allclose(b, v, rtol=0.0, atol=1.01e-12)
                np.testing.assert_array_equal(d, t)
                np.testing.assert_array_equal(d, g)
                np.testing.assert_allclose(a.sum(1), 1.0)
            y = m.sparse_ee(p, self.w, self.x, -1.0)[0]
            z = m.split.read(p, self.w, self.x, "ee", False)[0]
            np.testing.assert_allclose(y, z, atol=1.0e-12)

    def test_independence(self):
        out, ratio, dense = m.sparse_ee(self.p, self.w, self.x)
        for i in range(16):
            x = self.x.copy()
            x[i] = self.rng.uniform(0.02, 15.0, 35)
            u, v, t = m.sparse_ee(self.p, self.w, x)
            self.assertEqual(dense[i], t[i])
            self.assertEqual(ratio[i], v[i])
            np.testing.assert_allclose(out[i], u[i], atol=1.0e-14)

    def test_edges(self):
        z = np.ones((16, 35))
        w = np.array([0.5, 0.25, 0.125, 0.125])
        y, r, h = m.sparse_ee(self.p, w, z)
        self.assertTrue((r == 0.5).all())
        self.assertFalse(h.any())
        self.assertTrue((y[:, 22] == 1.0).all())
        self.assertTrue(m.sparse_ee(self.p, w, z, opposite=True)[2].all())
        x = z.copy()
        x[0, 22] = 0
        q = m.sparse_ee(self.p, w, x)
        self.assertTrue(q[2][1:].all())
        self.assertFalse(q[2][0])
        with self.assertRaises(ValueError):
            m.sparse_ee(self.p, w, z * 0.0)

    def test_boundary(self):
        z = np.ones_like(self.x)
        for delta, expected in [(-1.0e-12, False), (4.0e-13, False), (6.0e-13, True)]:
            w = np.array([0.5 - delta, 0.5 + delta, 0.0, 0.0])
            _y, _r, h = m.sparse_ee(self.p, w, z)
            self.assertTrue((h == expected).all())
            np.testing.assert_array_equal(h, m.literal_ee(self.p, w, z)[2])
