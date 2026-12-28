import unittest

import numpy as np
import rtm_repair_memodaydory_sorrelheron as f


class Evidence(unittest.TestCase):
    def test_counterexample(self):
        w = np.array([0.5, 0.5])
        p = np.eye(2)
        x = np.array([[1.0, 1.0], [1.5, 0.5]])
        self.assertAlmostEqual(f.literal(p, w, x)[0][0, 0], 0.75)
        self.assertAlmostEqual(f.earlier.mixed(w @ p, x)[0, 0], 29 / 48)
        for v, obs, r in (
            (p, x[:1], (0, 0.5, 1)),
            (np.ones((2, 2)) * 0.5, x, (0, 0.5, 1)),
            (p, x, (1.0,)),
        ):
            y = f.literal(v, w, obs, r)[0]
            np.testing.assert_allclose(
                y, f.literal((w @ v)[None], np.ones(1), obs, r)[0]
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
