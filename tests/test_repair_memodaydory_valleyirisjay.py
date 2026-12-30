import unittest

import numpy as np
import rtm_repair_memodaydory_valleyirisjay as x


class Budget(unittest.TestCase):
    def test_exact(self):
        T = np.array([[1.0, -1.0], [-1.0, 1.0]])
        Q = np.array([[1.0, -1.0], [0.2, 0.2]])
        gain = x.utility(
            T, Q, np.array([0.5, 0.5]), np.array([0.5, 0.5]), np.array([0.25, 0.25])
        )
        np.testing.assert_allclose(gain, [0.25, 0.0])

    def test_common(self):
        s = 208956001
        R, F, M, _, ask, _ = x.circuit0(s, 2)
        obs, held, stat = x.acquire(s, R, F, M, ask, 0)
        self.assertFalse(held[obs[1]].any())
        self.assertEqual(len(obs[2]), 384)
        self.assertGreaterEqual(stat[4], 0)

    def test_paired(self):
        s = 208956002
        trained = x.a.c.fit(s + 50)
        for k in (0, 3, 7):
            row = x.trial(s + 100 * k, k, trained, x.sensor.learn(s), 64)
            self.assertEqual(row["info"]["vsmatched"][1], 384)
            self.assertGreaterEqual(row["info"]["vsuniform"][0], 288)
            self.assertEqual(len(row["info"]["unseen"]), 12)
