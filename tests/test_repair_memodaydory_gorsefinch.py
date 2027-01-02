import unittest

import numpy as np
import rtm_repair_memodaydory_gorsefinch as f


class Evidence(unittest.TestCase):
    def test_counterexample(self):
        p = np.array([[0.25, 0.75]])
        w = np.ones(1)
        for val, old, new, u, v in (
            ([1.0, 0.0], 28, 29, 7 / 9, 29 / 36),
            ([2.0, 1.0], 584, 585, 41 / 105, 11 / 28),
        ):
            x = np.tile(val, (3, 1))
            a, b, c = f.ternary.literal(p, w, x)
            q, z, d = f.literal(p, w, x)
            self.assertAlmostEqual(b[0], old / 256)
            self.assertAlmostEqual(z[0], new / 256)
            self.assertAlmostEqual(a[0, 0], u)
            self.assertAlmostEqual(q[0, 0], v)
            np.testing.assert_allclose(c, d)
            mu = x @ p.T
            self.assertAlmostEqual(z[0] - b[0], ((x - mu).prod(0) @ p[0]) / 24)
            for n in (1, 2):
                for l, r in zip(
                    f.literal(p, w, x[:n]), f.ternary.literal(p, w, x[:n]), strict=True
                ):
                    np.testing.assert_allclose(l, r)

    def test_symmetric(self):
        p = np.full((1, 2), 0.5)
        w = np.ones(1)
        x = np.tile([1.0, 0.0], (4, 1))
        self.assertAlmostEqual(
            f.literal(p, w, x[:3])[1][0], f.ternary.literal(p, w, x[:3])[1][0]
        )
        self.assertNotAlmostEqual(
            f.literal(p, w, x)[1][0], f.ternary.literal(p, w, x)[1][0]
        )

    def test_zero(self):
        p = np.eye(35)[[22, 2, 7, 10]]
        w = np.ones(4) / 4
        x = np.ones((4, 35))
        x[0, 2] = 0.0
        x[1, 7] = 0.0
        a, b, _ = f.literal(p, w, x)
        self.assertGreater(a[0, 2], 0.0)
        np.testing.assert_allclose(f.source(tuple(p), w, x), a)
        c, d = f.stable(p, w, x)
        np.testing.assert_allclose(c, a)
        np.testing.assert_allclose(np.exp(d), b)
        x[1] = 0
        with self.assertRaises(ValueError):
            f.stable(p, w, x)
        with self.assertRaises(ValueError):
            f.source(tuple(p), w, x)

    def test_large(self):
        x = np.full((2048, 2), 0.25)
        x[1::2] = 4
        x[-100:] = 0.125
        p = np.eye(2)
        w = np.array([0.15, 0.85])
        a, b = f.stable(p, w, x)
        self.assertLess(abs(a - w).max(), 1e-10)
        self.assertLess(abs(b - np.log(0.125) * 100).max(), 1e-10)
        for value in (0.5, 2.0):
            y, z = f.stable(p, w, np.full_like(x, value))
            self.assertLess(abs(y - w).max(), 1e-10)
            self.assertLess(abs(z - 2048 * np.log(value)).max(), 1e-10)
