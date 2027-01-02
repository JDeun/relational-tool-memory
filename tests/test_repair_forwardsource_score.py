import unittest

import numpy as np
import rtm_repair_forwardsource_score as s


class Peer(unittest.TestCase):
    def test_copy(self):
        agree = np.tile(np.eye(2, dtype=bool), (16, 1, 1))
        y = s.pick(agree, np.arange(8) / 7)
        np.testing.assert_allclose(y[-1], 1)
        np.testing.assert_allclose(
            y[0], np.array([0.65, 0.95]) ** 2 + np.array([0.35, 0.05]) ** 2
        )
        agree[:2] = ~agree[:2]
        with self.assertRaises(ValueError):
            s.pick(agree, np.arange(8) / 7)

    def test_gates(self):
        g = np.full((2, 3, 2, 8, 6), 0.5)
        g[..., 3] = 0.54

        def go():
            return s.gates(g, np.array([True, False]))

        self.assertTrue(go()["priority"][0].all())
        self.assertFalse(go()["priority"][1].any())
        g[:, :, 1, :, 2] = 0.54
        self.assertFalse(go()["priority"].any())
        self.assertTrue(go()["internal"][0].all())
