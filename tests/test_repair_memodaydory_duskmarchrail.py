import unittest

import numpy as np
import rtm_repair_memodaydory_duskmarchrail as m


class TopTests(unittest.TestCase):
    def test_draw(self):
        x = np.array(
            [[0.4, 0.3, 0.3], [0.5, 0.5, 0], [0.4, 0.4 + 1.0e-14, 0.2], [0.1, 0.3, 0.6]]
        )
        np.testing.assert_array_equal(m.leader(x), [0, -1, -1, 2])

    def test_protection(self):
        self.assertEqual(len(set(m.ARMS)), 46)
        x = np.ones((16, 2))
        x[1:3] = [[0.1, 1.9], [0.8, 1.2]]
        p = np.array([[1.0, 0.0]] * 4)
        w = np.full(4, 0.25)
        v = m.data(p, w, x)
        counts = []
        tilted = m.dissonance(v, x, [2] * 4)[0]
        q = m.protect(v, x, [2] * 4, stats=counts)[0]
        exact = m.explicit_protection(p, w, x, [2] * 4)[0]
        np.testing.assert_allclose(q, exact, atol=1.0e-12, rtol=0.0)
        self.assertGreater(tilted[0, 0], 0.5)
        self.assertAlmostEqual(q[0, 0] / q[0, 1], 27.0 / 29.0)
        self.assertGreaterEqual(counts[2], 1)
        self.assertGreaterEqual(counts[1], counts[2])
        x[2] = [1.5, 0.5]
        v = m.data(p, w, x)
        q = m.protect(v, x, [2] * 4)[0]
        self.assertGreater(q[0, 0], 0.5)
        np.testing.assert_array_equal(q[0], m.dissonance(v, x, [2] * 4)[0][0])

    def test_exclusion(self):
        x = np.linspace(0.12, 2.6, 560).reshape(16, 35)
        x[0, :3] = 0.0
        x[5, 2:8] = 0.0
        parts = np.eye(35)[[1, 17, 8, 31]]
        w = np.array([0.1, 0.2, 0.3, 0.4])
        rule = [0, 2, 1, 0]

        def solve(z):
            return m.protect(m.data(parts, w, z), z, rule)[0]

        a = solve(x)
        np.testing.assert_allclose(solve(x[::-1])[::-1], a, atol=1.0e-12, rtol=0.0)
        np.testing.assert_allclose(
            solve(x * np.arange(1, 17)[:, None]), a, atol=1.0e-12, rtol=0.0
        )
        for i in range(16):
            y = x.copy()
            y[i] = x[i, ::-1]
            np.testing.assert_allclose(a[i], solve(y)[i], rtol=0.0, atol=1.0e-12)

    def test_literal(self):
        rng = np.random.default_rng(146946001)
        for _ in range(10):
            x = rng.uniform(0.01, 2.0, (16, 35))
            p = rng.dirichlet(np.full(35, 0.2), 4)
            w = rng.dirichlet(np.ones(4))
            vals = m.data(p, w, x)
            for rule in ([0] * 4, [1] * 4, [2] * 4, [2, 1, 0, 1]):
                buf = np.empty(len(x))
                q = m.protect(vals, x, rule, buf)
                np.testing.assert_array_equal(0.5 * q[2], buf)
                dense = m.protect(vals, x, rule, dense=True)
                literal = m.explicit_protection(p, w, x, rule)
                for u, v, g in zip(q, dense, literal, strict=True):
                    np.testing.assert_array_equal(u, v)
                    np.testing.assert_allclose(u, g, atol=1.0e-12, rtol=0.0)

    def test_missing_row(self):
        x = np.ones((16, 35))
        x[4] = 0
        with self.assertRaises(ValueError):
            m.protect(
                (np.ones_like(x), np.full(35, 1.0 / 35), np.zeros(16, int)), x, [0] * 4
            )
