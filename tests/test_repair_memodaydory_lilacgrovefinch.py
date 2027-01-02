import unittest

import numpy as np
import rtm_repair_memodaydory_lilacgrovefinch as m


class DirectionTests(unittest.TestCase):
    def test_one_path(self):
        x = np.zeros((24, 4, 3))
        x[0, 0, 1] = 3
        x[:2, 1, 2] = 1
        x[:3, 2, 2] = 1
        x[:4, 3, 2] = 4
        active, margin = m.tune(
            {"source_square": x, "center_square": np.zeros_like(x)}, [1, 2, 1, 2]
        )
        self.assertEqual(active, [0, 1, 0, 1])
        np.testing.assert_array_equal(margin, [0.0, 0.25, 0.0, 3.0])

    def test_retention(self):
        x = np.ones((16, 2))
        x[1:3] = [0.4, 1.6]
        v = m.original.one_absent(x)[0], np.array([1.0, 0.0]), np.zeros(16, int)
        for flag in [0, 1]:
            buf = np.zeros(16)
            stats = []
            q = m.hybrid(v, x, [2] * 4, [flag] * 4, buf, stats)[0]
            self.assertEqual(q[0, 0] > 0.5, bool(flag))
            self.assertEqual(stats[:2], [16, flag * 16])
            self.assertAlmostEqual(buf[0], (2 + flag * 3) / 8)

    def test_literal(self):
        self.assertEqual(len(set(m.ARMS)), 49)
        rng = np.random.default_rng(147946001)
        for _ in range(6):
            x = rng.uniform(0.1, 2.0, (16, 35))
            x[1:4, :3] = 0.0
            p = rng.dirichlet(np.full(35, 0.2), 4)
            w = rng.dirichlet(np.ones(4))
            vals = m.data(p, w, x)
            for rule in ([0] * 4, [1] * 4, [2] * 4, [2, 1, 0, 1]):
                for flags in ([0] * 4, [1] * 4, [0, 1, 1, 0]):
                    buf = np.empty(len(x))
                    q = m.hybrid(vals, x, rule, flags, buf)
                    np.testing.assert_array_equal(
                        m.encode(q[2], np.asarray(flags, dtype=bool)[q[1]]), buf
                    )
                    ref = m.direct_hybrid(p, w, x, rule, flags)
                    for u, v in zip(q, ref, strict=True):
                        np.testing.assert_allclose(u, v, atol=1.0e-12, rtol=0.0)

    def test_eliminate_self(self):
        x = np.linspace(0.12, 2.6, 560).reshape(16, 35)
        p = np.eye(35)[[1, 17, 8, 31]]
        w = np.array([0.1, 0.2, 0.3, 0.4])

        def solve(y):
            return m.hybrid(m.data(p, w, y), y, [1, 2, 1, 0], [1, 0, 0, 1])[0]

        a = solve(x)
        for i in range(16):
            z = x.copy()
            z[i] = z[i, ::-1]
            np.testing.assert_allclose(a[i], solve(z)[i], atol=1.0e-12, rtol=0.0)
        np.testing.assert_allclose(a, solve(x[::-1])[::-1], atol=1.0e-12, rtol=0.0)

    def test_encoding(self):
        for k in (0, 1, 2):
            for flag in (False, True):
                q = m.encode(np.array([k]), np.array([flag]))
                self.assertEqual(int(q[0] * 8) % 3, k)
                self.assertEqual(q[0] >= 0.375, flag and k > 0)
