import unittest

import numpy as np
import rtm_repair_memodaydory_mosscoastowl as g


class TestCombined(unittest.TestCase):
    def test_support(self):
        for k in g.a.CASES:
            n = g.d.SIZE[k % 4]
            m = g.d.matrix(g.d.law(k), n)
            ids, v, b = g.table(m)
            self.assertEqual(ids.shape, (2 * n * n, 3))
            self.assertTrue((b.sum(1) == 1).all())
            np.testing.assert_allclose(
                v.sum(2),
                np.tile(
                    m.sum(2)[(np.arange(n)[None] - np.arange(n)[:, None]) % n].reshape(
                        -1, 2
                    ),
                    (2, 1),
                ),
            )

    def test_prediction(self):
        t = g.c.fit(161356001)
        for h in (0, 1):
            base, m, _ = g.f.train(161356001, h)
            for k in range(4 * h, 4 * h + 4):
                g.trial(161356200 + k, k, (t, base, m, m), 128)

    def test_general(self):
        _task, w = g.job(161356301, 0, 64)
        p = np.linspace(0, 1, 128)
        n = w.size
        x = w.x
        m = g.d.matrix(g.d.law(0), n)
        v, _, _ = g.compact(g.table(m), g.index(x, n), p, p * 0)
        np.testing.assert_array_equal(v, g.general(x))

    def test_mixing(self):
        for t in (0.0, 0.25, 0.5, 0.75, 1.0):
            m = np.array([[[0.2, 0.1, 0.3], [0.01, 0.04, 0.05]]])
            z = np.array([[0, 0, 1.0]])
            p = np.array([0.75])
            u = np.array([t])
            np.testing.assert_allclose(g.internal(m, z, p, u), g.dense(m, z, p, u))
