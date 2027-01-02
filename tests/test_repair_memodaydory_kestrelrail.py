import unittest

import numpy as np
import rtm_repair_memodaydory_kestrelrail as m


class SingleSwitch(unittest.TestCase):
    def test_paths(self):
        self.assertTrue(all(len(set(x)) == 3 for x in m.paths()))
        for x in zip(*m.paths(), strict=True):
            self.assertEqual(set(x), set(range(23, 35)))

    def test_same(self):
        a = np.array([[[True, False], [True, True]], [[False, True], [True, True]]])
        out = [a, a.copy()]
        req = [np.array([0, 1]), np.array([0, 0])]
        self.assertEqual(m.contrast(out, req, 0, 1), [1, 0, 0, 0, 0, 0])
        out[1][0] = out[1][0, ::-1].copy()
        self.assertEqual(m.contrast(out, req, 0, 1), [1, 2, 1, 1, 1, 1])

    def test_gate(self):
        x = np.linspace(0.4, 1.7, 16 * 35).reshape(16, 35)
        p = np.eye(35)[[22, 2, 18, 12]]
        w = np.array([0.27, 0.25, 0.18, 0.30])
        for pp in (p, (*p[:3], p[2]), (*p[:3], p[2].copy())):
            c = m.components(pp, w, x)
            for threshold in (-1.0, 0.5, 1.0):
                for rev in (False, True):
                    a = m.choose_part(x, c, threshold, rev)
                    b = m.literal(pp, w, x, threshold, rev)
                    for u, v in zip(a, b, strict=True):
                        np.testing.assert_allclose(u, v, rtol=0.0, atol=1.01e-12)
                    np.testing.assert_allclose(a[0].sum(1), 1.0)
            for i in range(16):
                other = x.copy()
                other[i] = 0.070
                for u, v in zip(
                    m.choose_part(x, c),
                    m.choose_part(other, m.components(pp, w, other)),
                    strict=True,
                ):
                    np.testing.assert_allclose(u[i], v[i], rtol=0.0, atol=1.0e-12)

    def test_tv(self):
        x = np.ones((16, 35))
        w = np.array([0.1, 0.2, 0.3, 0.4])
        p = np.eye(35)[[22, 22, 22, 22]]
        np.testing.assert_allclose(m.nonnull(x, m.components(p, w, x)), 0.0)
        self.assertTrue(m.run.sparse_ee(p, w, x)[2].all())
        p[1] = np.eye(35)[7]
        np.testing.assert_allclose(m.nonnull(x, m.components(p, w, x)), 0.2)

    def test_null(self):
        p = np.eye(35)[[22, 4, 8, 10]]
        w = np.array([1.0, 0.0, 0.0, 0.0])
        x = np.ones((16, 35))
        y, r, u = m.choose_part(x, m.components(p, w, x))
        self.assertTrue((y[:, 22] == 1.0).all() and not r.any() and not u.any())
        x[:] = 0.0
        with self.assertRaises(ValueError):
            m.choose_part(x, m.components(p, w, x))
