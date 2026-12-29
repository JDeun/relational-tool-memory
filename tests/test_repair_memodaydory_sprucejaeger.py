import unittest

import numpy as np
import rtm_repair_memodaydory_sprucejaeger as m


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

    def test_mix(self):
        x = np.arange(1.0, 561.0).reshape(16, 35) / 100.0
        parts = np.eye(35)[[22, 11, 3, 24]]
        for w in [
            np.array([0.5, 0.2, 0.2, 0.1]),
            np.array([1.0, 0.0, 0.0, 0.0]),
            np.array([0.0, 0.5, 0.25, 0.25]),
        ]:
            b = m.blend(parts, w, x)
            f = m.run.uniform_only(x)
            p = m.run.select_prior(parts, w, x, -1.0)[0]
            d = 35 * f @ m.run.common_prior(parts, w)
            np.testing.assert_allclose(
                m.combine(f, p, 1.0 - w[0], d), b, rtol=0.0, atol=1.0e-12
            )
            np.testing.assert_allclose(b.sum(1), 1.0)

    def test_zero(self):
        with self.assertRaises(ValueError):
            m.combine(np.array([[1.0]]), np.array([[1.0]]), 1.0, np.array([0.0]))
        with self.assertRaises(ValueError):
            m.blend(np.eye(35)[[22, 4, 5, 6]], np.full(4, 0.25), np.zeros((16, 35)))

    def test_self(self):
        x = np.linspace(0.85, 1.45, 560).reshape(16, 35)
        p = np.eye(35)[[22, 7, 11, 19]]
        w = np.array([0.12, 0.22, 0.28, 0.38])
        y = m.blend(p, w, x)
        for i in range(len(x)):
            z = x.copy()
            z[i] = x[i, ::-1]
            np.testing.assert_array_equal(y[i], m.blend(p, w, z)[i])
