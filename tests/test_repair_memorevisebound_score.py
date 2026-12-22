import unittest

import numpy as np
import rtm_repair_memorevisebound_score as s


class Bound(unittest.TestCase):
    def test_random(self):
        v = np.random.default_rng(621).integers(-1, 2, size=(2, 64, 2, 2, 2, 15))
        x = s.p.policy()
        y = s.evaluate({"vote": v}, x)
        g = y["groups"][:, :, 4]
        np.testing.assert_allclose(g[..., 0], g[..., 1], atol=1e-12, rtol=0)

    def test_violation(self):
        v = np.zeros((2, 64, 2, 2, 2, 15))
        v[:, :, :, :, 0] = 1
        v[:, :, :, :, 1] = -1
        x = s.p.policy()
        x["reverse"][:, 0] = 1
        with self.assertRaises(ValueError):
            s.evaluate({"vote": v}, x)
