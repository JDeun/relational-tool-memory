import unittest

import numpy as np
import rtm_repair_memodaydory_emberbrookgull as c


class Joint(unittest.TestCase):
    def test_outcomes(self):
        a = np.array([1, 2, 3, 4])
        q = np.array([1, 0, 0, 4])
        y = np.array([1, 2, 0, 4])
        np.testing.assert_array_equal(
            c.targets(q, a, a, y), [[1, 0.5, 0], [-1, -0.5, 0]]
        )

    def test_features(self):
        X = np.arange(2 * 20 * 3).reshape(40, 3)
        idx = np.arange(20).reshape(4, 5)
        b = np.array([0.14, -0.4, 0.02])
        np.testing.assert_allclose(
            c.pair_features(X, idx) @ b,
            (X @ b).reshape(2, 20)[:, idx].mean((0, 2)).reshape(2, 2).mean(1),
        )

    def test_run(self):
        s = 229356001
        t = c.core.a.c.fit(s + 50)
        r = c.core.sensor.learn(s)
        X, Y = c.develop(s + 40, 0, t, r, 64)
        self.assertEqual(len(X), len(Y))
        p = c.fitmix(X, Y)
        record = c.trial(s, 0, t, r, (p, [0] * 9), 64)
        self.assertEqual(len(record["info"]["unseen"]), 88)
        self.assertEqual(len(record["info"]["contrast"]), 80)
        self.assertEqual(record["scores"]["protected"], record["scores"]["directfit"])
        self.assertEqual(len(c.core.gate.d.WIDTH), 4)
        self.assertEqual(len(record["info"]["discrepancy"]), 2)
        self.assertEqual(len(record["info"]["planned"]), 9)
        self.assertEqual(record["info"]["planned"][5:7], [0, 0])
        self.assertEqual(len(record["info"]["precompare"]), 80)
        ef = record["info"]["effect"]
        self.assertGreaterEqual(ef[1], ef[2])
        self.assertGreaterEqual(ef[0], ef[1])
        self.assertGreaterEqual(ef[1], ef[3])

    def test_budget(self):
        from itertools import combinations

        a = np.array([[0, -1, 2, 0, 1], [1, 1, -1, 0, -1]])
        v = np.array([[4, -np.inf, 8, 1, 4], [1, 2, -np.inf, 1, -np.inf]])
        pick, d = c.allocate(a, v)
        self.assertEqual(pick.tolist(), [0, -1, 2, 0, -1])
        self.assertEqual(d.tolist(), [0, 1, -1, 0, -1])
        self.assertEqual(
            max(
                sum(v[:, j].max() for j in subset)
                for subset in combinations([0, 1, 2, 4], 2)
            ),
            12,
        )

    def test_average(self):
        x = np.arange(20).reshape(5, 4) / 50
        y = np.eye(5, 3)
        p = c.fitmix(x, y)
        np.testing.assert_allclose(p[0], 0.5 * (p[1] + p[2]), rtol=0, atol=1e-12)

    def test_skip(self):
        from types import SimpleNamespace

        v = SimpleNamespace(u=np.array([0.5, 0.2, 0.4, 0.45, 0.7, 0.4]))
        np.testing.assert_array_equal(
            c.eligible(v, np.ones(6, bool)), [1, 1, 0, 0, 1, 1]
        )
        a = np.array([[2, -1], [1, 0]])
        val = np.array([[3, -np.inf], [1, 0]])
        np.testing.assert_array_equal(
            c.allocate(a, val, True)[0], c.allocate(a, val)[1]
        )
