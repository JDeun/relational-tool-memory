import unittest

import numpy as np
import rtm_repair_memodaydory_alpineprinia as m


class CommonPrior(unittest.TestCase):
    def setUp(self):
        self.x = np.linspace(0.85, 1.37, 560).reshape(16, 35)
        self.p = np.eye(35)[[22, 8, 12, 31]]
        self.w = np.array([0.5, 0.2, 0.1, 0.2])

    def test_factor(self):
        equal = (*self.p[:3], self.p[2])
        for p in [self.p, equal, (*self.p[:3], self.p[2].copy())]:
            for threshold in (0.5, 1.0, 2.0):
                for opp in (False, True):
                    gates = np.zeros(16)
                    a, d, g = m.select_prior(p, self.w, self.x, threshold, opp, gates)
                    u, v, k = m.reference(p, self.w, self.x, threshold, opp)
                    np.testing.assert_array_equal(gates, g)
                    np.testing.assert_array_equal(g, k)
                    np.testing.assert_allclose(a.sum(1), 1.0)
                    np.testing.assert_allclose(a, u, rtol=0.0, atol=1.0e-12)
                    np.testing.assert_allclose(d, v, rtol=0.0, atol=1.01e-12)
            np.testing.assert_allclose(
                m.select_prior(p, self.w, self.x, soft=True)[0],
                m.reference(p, self.w, self.x, soft=True)[0],
                atol=1.0e-12,
            )
            np.testing.assert_allclose(
                m.select_prior(p, self.w, self.x, 36.0)[0],
                m.uniform_only(self.x),
                rtol=0.0,
                atol=1.0e-12,
            )

    def test_self(self):
        a = m.select_prior(self.p, self.w, self.x)
        for i in range(len(self.x)):
            other = self.x.copy()
            other[i] = np.linspace(2.0, 0.12, 35)
            b = m.select_prior(self.p, self.w, other)
            for u, v in zip(a, b, strict=True):
                np.testing.assert_allclose(u[i], v[i], rtol=0.0, atol=1.0e-14)

    def test_zero(self):
        for p, w in [
            (np.full((4, 35), 1 / 35), self.w),
            (self.p, np.array([1.0, 0.0, 0.0, 0.0])),
        ]:
            u, d, g = m.select_prior(p, w, self.x)
            np.testing.assert_array_equal(d, np.ones(len(self.x)))
            self.assertFalse(g.any())
            np.testing.assert_allclose(u, m.uniform_only(self.x))
        y = self.x.copy()
        y[:, [8, 12, 31]] = 0.0
        u, d, g = m.select_prior(self.p, self.w, y, opposite=True)
        self.assertFalse(g.any())
        self.assertTrue((d == 0).all())
        np.testing.assert_allclose(u, m.uniform_only(y))
        with self.assertRaises(ValueError):
            m.select_prior(self.p, self.w, y * 0.0)
        with self.assertRaises(ValueError):
            m.uniform_only(y * 0.0)

    def test_boundary(self):
        w = np.array([0.0, 1.0, 0.0, 0.0])
        for delta, truth in [
            (-6.0e-13, False),
            (0.0, False),
            (4.0e-13, False),
            (6.0e-13, True),
        ]:
            x = np.ones((16, 35))
            x[0, 8] += delta
            x[0, 9] -= delta
            _a, _d, g = m.select_prior(self.p, w, x)
            self.assertFalse(g[0])
            self.assertTrue((g[1:] == truth).all())

    def test_loss(self):
        # Predictive evidence and conditional classification risk need not agree.
        a = np.zeros(35)
        a[:2] = [3.0, 1.0]
        p = np.array([0.03, 0.1] + [0.87 / 33] * 33)
        self.assertAlmostEqual(35 * (a @ p) / a.sum(), 1.6625)
        self.assertEqual((a * p).argmax(), 1)
        self.assertEqual((a * (p + 1.0 / 35)).argmax(), 0)
        self.assertEqual(len(set(m.ARMS)), 27)
