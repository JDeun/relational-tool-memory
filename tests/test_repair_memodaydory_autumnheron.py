import unittest

import numpy as np
import rtm_repair_memodaydory_autumnheron as a


class Loss(unittest.TestCase):
    def test_grad(self):
        rng = np.random.default_rng(121999001)
        x = rng.normal(size=(48, 11))
        w = rng.normal(size=11)
        h, p, q = rng.uniform(0.001, 0.999, (3, 48))

        def f(t):
            return a.objective(x, t, h, p, q)

        value, grad = f(w)
        c = a.sigmoid(a.logit(h) + x @ w)
        self.assertAlmostEqual(value, a.loss(c, p, q).mean() + 0.01 * w @ w)
        for v in np.eye(len(w)):
            self.assertAlmostEqual(
                v @ grad, (f(w + v * 1.0e-5)[0] - f(w - v * 1.0e-5)[0]) / 2.0e-5
            )
