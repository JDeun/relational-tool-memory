import unittest

import numpy as np
import rtm_repair_memodaydory_rainstonechat as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(202756001 + 50)
        for k in range(8):
            m.trial(202756001 + 100 * k, k, trained, 32)

    def test_design(self):
        X = m.design(np.array([[r >> j & 1 for j in range(6)] for r in range(64)]))
        np.testing.assert_array_equal(X.T @ X, 64 * np.eye(42))

    def test_prior(self):
        R = np.full((2, 4, 2), 0.5)
        tags = np.eye(8, dtype=bool)
        obs = np.ones((4, 6), bool), np.arange(4), np.zeros(4)
        gates, prob = m.fit(R, tags, obs, 2)
        self.assertAlmostEqual(prob[2], 0.5)
        self.assertAlmostEqual(prob.sum(), 1.0)
        np.testing.assert_array_equal(gates, 0)
