import unittest

import numpy as np
import rtm_repair_memodaydory_heathlinnet as f

LAWS = (f.HIGH, f.LOW, f.INSIDE)


class Evidence(unittest.TestCase):
    def test_moments(self):
        for law, diff in zip(LAWS, ((0.5 - f.B) / 24, -1 / 60, 0.0), strict=True):
            self.assertAlmostEqual(sum(w for _, w in law), 1)
            for j, target in ((2, 5 / 12), (3, 3 / 8), (4, 17 / 48 + diff)):
                self.assertAlmostEqual(sum(w * a**j for a, w in law), target)
        self.assertAlmostEqual(
            sum(w * a**5 for a, w in f.INSIDE) - (1 + 1 / 32) / 3, (2 * f.S - 3) / 120
        )

    def test_indicator(self):
        p = np.full((1, 2), 0.5)
        w = np.ones(1)
        obs = np.tile([1.0, 0.0], (4, 1))
        for law, diff in zip(LAWS, ((0.5 - f.B) / 24, -1 / 60, 0.0), strict=True):
            y, z, r = f.literal(p, w, obs, law)
            self.assertAlmostEqual(z[0], 185 / 768 + diff / 16)
            self.assertAlmostEqual(y[0, 0], 185 / 216 + diff * 2 / 9)
            np.testing.assert_allclose(r, 9 / 32)
            for n in (1, 2, 3):
                for a, b in zip(
                    f.ternary.literal(p, w, obs[:n]),
                    f.literal(p, w, obs[:n], law),
                    strict=True,
                ):
                    np.testing.assert_allclose(a, b)

    def test_zero(self):
        p = np.eye(35)[[22, 2, 7, 10]]
        w = np.ones(4) / 4
        x = np.ones((4, 35))
        x[0, 2] = 0.0
        x[1, 7] = 0.0
        for law in LAWS:
            for n in (1, 2, 4):
                a, b, _ = f.literal(p, w, x[:n], law)
                self.assertGreater(a[0, 2], 0.0)
                np.testing.assert_allclose(f.source(tuple(p), w, x[:n], law=law), a)
                c, d = f.stable(p, w, x[:n], law)
                np.testing.assert_allclose(c, a)
                np.testing.assert_allclose(np.exp(d), b)
        x[1] = 0
        with self.assertRaises(ValueError):
            f.stable(p, w, x)
        with self.assertRaises(ValueError):
            f.source(tuple(p), w, x)

    def test_large(self):
        p = np.eye(2)
        w = np.array([0.15, 0.85])
        for law in LAWS:
            for value in (0.5, 2.0):
                y, z = f.stable(p, w, np.full((2048, 2), value), law)
                self.assertLess(abs(y - w).max(), 1e-9)
                self.assertLess(abs(z - 2048 * np.log(value)).max(), 1e-9)
