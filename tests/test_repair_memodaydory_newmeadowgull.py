import unittest

import numpy as np
import rtm_repair_memodaydory_newmeadowgull as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(203156001 + 50)
        state = m.train(203156001)
        for k in range(8):
            m.trial(203156001 + 100 * k, k, trained, 32, state)

    def test_blind(self):
        seed = 203156021
        prior, _ = m.u.past(seed, 2)
        R, _F, M, _, ask, _ = m.u.circuit(seed, 2)
        obs = m.u.collect(seed, R, ask)
        a = m.features(R, M, m.u.subset(obs, 0, 192), prior)
        obs[2][192:] *= -1
        b = m.features(R, M, m.u.subset(obs, 0, 192), prior)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)

    def test_ternary(self):
        R = np.tile(np.array([0.75, 0.25, 0.0]), (2, 2, 1))
        x = np.ones((1, 6), bool)
        score = m.brier(R, np.zeros((4, 42)), (x, np.array([0]), np.array([1])))
        self.assertAlmostEqual(score, 0.5)
