import unittest

import numpy as np
import rtm_repair_memodaydory_highgrovefinch as f


class TestLearn(unittest.TestCase):
    def test_gradient(self):
        base, b = f.data(161156001, 1, 1024)
        k = base.kernel.ravel()
        _, w = f.responsibility(k, b)
        self.assertAlmostEqual(w.sum(), 1.0)

        def loss(t):
            return f.responsibility(f.soft(t), b)[0]

        z = np.log(k)
        for i, h in enumerate(np.eye(9) * 1e-5):
            self.assertAlmostEqual(
                (loss(z + h) - loss(z - h)) / 2e-5, k[i] - w[i], places=7
            )

    def test_initializer(self):
        a, _ = f.data(161156002, 0)
        b, _ = f.e.sample(161156002, 0)
        np.testing.assert_allclose(a.kernel, b.kernel, atol=2e-12, rtol=0)

    def test_training(self):
        for g in (0, 1):
            a, b, _ = f.train(161156003, g)
            _, c, h = f.train(161156003, g, "count")
            self.assertLessEqual(h[1], h[0] + 2e-12)
            for k in range(4 * g, 4 * g + 4):
                f.trial(161156200 + k, k, (a, b, c), 128)
