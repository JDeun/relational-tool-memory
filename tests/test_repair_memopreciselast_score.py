import unittest

import numpy as np
import rtm_repair_memopreciselast_score as s


class Tests(unittest.TestCase):
    def test_timing(self):
        v = np.zeros((2, 64, 2, 2, 2, 17))
        v[:, :, :, :, 0] = 1
        v[:, :, :, :, 1] = -1
        q = np.ones((64, 2, 2, 2, 5, 7))
        q[..., 3] = 0.5
        x = s.p.timing.policy({"older": q, "rates": s.p.probe.RATES})
        y = s.evaluate({"vote": v}, x)
        g = y["groups"][0, 0, :, 5]
        np.testing.assert_allclose(g[:, 0], 1)
        np.testing.assert_allclose(g[:, 1], 1 - x["rates"][:, 1])
        np.testing.assert_allclose(g[:, 5], 1 - x["rates"][:, 1] / 2)
        self.assertFalse(y["useful"].any())
        np.testing.assert_allclose(y["gain"], y["aug_gain"])

    def test_input(self):
        with self.assertRaises(ValueError):
            s.evaluate({"vote": np.ones(3)}, {})
