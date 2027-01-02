import unittest

import numpy as np
import rtm_repair_memodaydory_sprucejaeger as b
import rtm_repair_memodaydory_tinamourail as m


class Marginal(unittest.TestCase):
    def setUp(self):
        self.w = np.array([0.33, 0.2, 0.31, 0.16])
        self.x = np.linspace(0.7, 1.35, 16 * 35).reshape(16, 35)
        p = np.arange(1.0, 106.0).reshape(3, 35)
        self.parts = (np.eye(35)[22], *(p / p.sum(1, keepdims=True)))

    def test_channel(self):
        self.assertEqual(len(set(m.ARMS)), 28)
        for parts in [
            self.parts,
            (*self.parts[:3], self.parts[2]),
            (*self.parts[:3], self.parts[2].copy()),
        ]:
            for null in (True, False):
                q = np.zeros(16)
                v, n = m.joint(parts, self.w, self.x, null, q)
                a, d = m.literal(parts, self.w, self.x, null)
                np.testing.assert_allclose(n, d, rtol=1.0e-12)
                np.testing.assert_array_equal(n, q)
                np.testing.assert_allclose(v, a, rtol=1.0e-12)
                np.testing.assert_allclose(v.sum(1), 1.0)
                z = m.proof(parts, self.x, null)
                np.testing.assert_allclose(
                    z, m.reference(parts, self.x, null), rtol=1.0e-12
                )
                np.testing.assert_allclose(
                    self.w @ z, m.prior_mass(parts, self.w, null) @ self.x.prod(0)
                )
                if not null:
                    np.testing.assert_allclose(
                        v, b.blend(parts, self.w, self.x), rtol=1.0e-12
                    )

    def test_self(self):
        a, d = m.joint(self.parts, self.w, self.x)
        for i in range(16):
            t = self.x.copy()
            t[i] = self.x[i, ::-1]
            u, v = m.joint(self.parts, self.w, t)
            np.testing.assert_allclose(a[i], u[i], rtol=1.0e-12)
            self.assertEqual(d[i], v[i])

    def test_uniform(self):
        w = np.array([1.0, 0.0, 0.0, 0.0])
        a = m.joint(self.parts, w, self.x)[0]
        np.testing.assert_allclose(a, m.previous.uniform_only(self.x))
        b = m.joint(self.parts, w, self.x, True)[0]
        np.testing.assert_array_equal(b[:, 22], np.ones(16))

    def test_zero(self):
        x = self.x.copy()
        x[:2, 22] = 0.0
        z = m.proof(self.parts, x, True)
        self.assertEqual(z[0], 0.0)
        self.assertGreater(m.proof(self.parts, x)[0], 0.0)
        with self.assertRaises(ValueError):
            m.proof(self.parts, x * 0.0)
        with self.assertRaises(ValueError):
            m.joint(self.parts, self.w, x * 0.0)

    def test_one_update(self):
        w = self.w
        log = m.base.encode(w)
        pi = np.array([0.25] * 4)
        z = m.proof(self.parts, self.x)
        val = m.base.next_odds(log, (z, pi, 0.2, None, "plain"))
        np.testing.assert_allclose(m.decode(val), 0.8 * w * z / (w @ z) + 0.2 * pi)
