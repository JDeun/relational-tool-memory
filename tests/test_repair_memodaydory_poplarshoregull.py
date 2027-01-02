import unittest

import numpy as np
import rtm_repair_memodaydory_poplarshoregull as c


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
        s = 223356001
        t = c.core.a.c.fit(s + 50)
        r = c.core.sensor.learn(s)
        X, Y = c.develop(s + 40, 0, t, r, 64)
        self.assertEqual(len(X), len(Y))
        p = [c.coeff(X, v) for v in Y.T] + [np.zeros(13)]
        record = c.trial(s, 0, t, r, (p, [0] * 7), 64)
        self.assertEqual(len(record["info"]["unseen"]), 80)
        self.assertEqual(len(record["info"]["contrast"]), 72)
        self.assertEqual(record["scores"]["protected"], record["scores"]["directfit"])
        self.assertEqual(len(c.core.gate.d.WIDTH), 4)
