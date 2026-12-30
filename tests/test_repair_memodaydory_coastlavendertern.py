import unittest

import numpy as np
import rtm_repair_memodaydory_coastlavendertern as c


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
        s = 225356001
        t = c.core.a.c.fit(s + 50)
        r = c.core.sensor.learn(s)
        X, Y = c.develop(s + 40, 0, t, r, 64)
        self.assertEqual(len(X), len(Y))
        p = c.fitmix(X, Y)
        record = c.trial(s, 0, t, r, (p, [0] * 7), 64)
        self.assertEqual(len(record["info"]["unseen"]), 84)
        self.assertEqual(len(record["info"]["contrast"]), 80)
        self.assertEqual(record["scores"]["protected"], record["scores"]["directfit"])
        self.assertEqual(len(c.core.gate.d.WIDTH), 4)
        self.assertEqual(len(record["info"]["discrepancy"]), 2)
        self.assertEqual(len(record["info"]["planned"]), 9)
        self.assertEqual(record["info"]["planned"][5:7], [0, 0])
        self.assertEqual(record["info"]["discrepancy"], [0, 0])

    def test_average(self):
        x = np.arange(20).reshape(5, 4) / 50
        y = np.eye(5, 3)
        p = c.fitmix(x, y)
        np.testing.assert_allclose(p[0], 0.5 * (p[1] + p[2]), rtol=0, atol=1e-12)
