import unittest

import numpy as np
import rtm_repair_auditroute_score as s


class Link(unittest.TestCase):
    def test_follow(self):
        for a in (0, 1):
            w = s.weights(np.full((6, 2), a, float))
            self.assertTrue((w[..., a] == 0).all())
            np.testing.assert_allclose(w.sum((3, 4, 5)), 0.5)

    def test_collapse(self):
        y = np.full((2, 6, 2, 8, 3, 6), 0.5)
        y[:, 0, :, :, 0, 0] = 0.62
        y[0, 0, :, :, 2, 3] = 0.7
        y[1, 1, :, 0, 0, 0] = 0
        y[1, 1, :, 1:, 0, 0] = 0.62
        z = s.gates(y, np.ones(2, bool))
        self.assertEqual(z["linked"].tolist(), [True, False])
        self.assertFalse(z["internal"].any())

    def test_constant(self):
        route = np.zeros((320, 5), int)
        route[64::2, 4] = np.arange(128)
        z = {
            "history": np.full((6, 2), 0.5),
            "passed": np.ones(2, bool),
            "group": np.arange(128) % 8,
            "keys": np.ones((2, 128, 2, 2, 2, 3)),
            "answers": np.ones((2, 128, 2, 2, 2, 3, 6)),
        }
        y = s.evaluate(z, np.array([np.ones(128), -np.ones(128)]), route)
        np.testing.assert_allclose(y["groups"], 0.5)
        np.testing.assert_allclose(y["numbers"], 0.5)
