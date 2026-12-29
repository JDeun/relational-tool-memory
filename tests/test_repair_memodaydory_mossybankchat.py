import unittest

import numpy as np
import rtm_repair_memodaydory_mossybankchat as e


class Dependency(unittest.TestCase):
    def test_echo(self):
        u = np.array([0.0, 0.2, 0.4, 0.8, 1.0])
        flag = np.array([0, 1, 1, 1, 0])
        p, n, y = e.response(u, flag, np.ones(len(u)), 0.8)
        np.testing.assert_array_equal(p, flag)
        np.testing.assert_array_equal(y, u)
        np.testing.assert_array_equal(n, u)
        p, n, y = e.response(u, flag, np.zeros(len(u)), 0.8)
        np.testing.assert_allclose(u, p * y + (1 - p) * n, rtol=0.0, atol=1.0e-12)

    def test_no_repeat(self):
        _, _, a, b, _ = e.world(207356009, 8)
        e.reviewed(207356009, a, b)
        with self.assertRaises(ValueError):
            b(0, np.ones(6), 1)

    def test_replay(self):
        seed = 207356001
        trained = e.head.a.c.fit(seed + 50)
        for k in (0, 3, 5, 7):
            out = e.trial(seed + 100 * k, k, trained, e.sensors.learn(seed), 48)
            self.assertEqual(out["info"]["echo"][8:10], [128, 16])
            self.assertEqual(
                out["scores"]["externalfit"][0], out["scores"]["protected"][0]
            )
