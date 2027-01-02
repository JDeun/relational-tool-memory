import unittest

import numpy as np
import rtm_repair_memodaydory_sprucebayfinch as a


class Routing(unittest.TestCase):
    def setUp(self):
        self.s = 212956001
        self.p = a.init(self.s)
        rng = a.net.fresh(self.s, 40)
        self.X = rng.uniform(-1, 1, (20, 6))
        self.Z = rng.uniform(-1, 1, (20, 9))
        self.rows = self.X, self.Z, rng.random(20), rng.integers(-1, 2, 20)

    def test_loss(self):
        self.assertEqual(sum(g.size for g in self.p), 143)
        _, grad = a.loss(self.p, self.rows)
        for x, g in zip(self.p, grad):
            for j in np.ndindex(x.shape):
                v = x[j]
                x[j] = v + 1.0e-5
                u = a.loss(self.p, self.rows)[0]
                x[j] = v - 1.0e-5
                l = a.loss(self.p, self.rows)[0]
                x[j] = v
                self.assertAlmostEqual((u - l) * 5e4, g[j], places=8)

    def test_sparse(self):
        for step in range(3):
            self.p[0][:] = 0
            self.X[:, 0] = 1
            self.p[0][0, step] = 2
            y, i, n = a.route(self.p, self.X, self.Z)
            np.testing.assert_array_equal(i, np.full(20, step))
            self.assertEqual(n, 20 if step else 0)
            self.assertLessEqual(abs(y).max(), 1)
            np.testing.assert_allclose(
                y, a.route(self.p, self.X, self.Z, "dense")[0], rtol=0, atol=2e-12
            )

    def test_trial(self):
        s = self.s
        x = a.trial(
            s, 0, a.net.core.a.c.fit(s + 50), a.net.core.sensor.learn(s), a.train(s), 48
        )
        self.assertEqual(x["scores"]["protected"], x["scores"]["directfit"])
        self.assertEqual(len(x["info"]["unseen"]), 72)
