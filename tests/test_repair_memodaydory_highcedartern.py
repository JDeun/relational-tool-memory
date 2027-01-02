import unittest

import numpy as np
import rtm_repair_memodaydory_highcedartern as e


class Deployment(unittest.TestCase):
    def test_map(self):
        prob = np.array([[0.1, 0.3, 0.6]])
        for beta in (-1, -0.2, 0, 0.8, 1):
            x = e.transfer(prob, beta)
            np.testing.assert_allclose(x.sum(1), 1)
            np.testing.assert_allclose(x @ e.f.SIG, 0.5 * beta, atol=1e-12)

    def test_learning(self):
        p = e.train(172956001, e.h.d.COEF)
        self.assertTrue(p[0] > 0.4 and p[1] < -0.4 and abs(p[2]) < 0.3)

    def test_cases(self):
        model = e.c.fit(172956002)
        p = e.train(172956002, model[0], 1024)
        for k in range(8):
            e.trial(172956101 + k, k, model, p, 96)
