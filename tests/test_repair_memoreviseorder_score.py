import unittest

import numpy as np
import rtm_repair_memoreviseorder_score as s


class Tests(unittest.TestCase):
    def test_order(self):
        v = np.zeros((2, 64, 2, 2, 2, 15))
        v[:, :, :, :, 0] = 1
        v[:, :, :, :, 1] = -1
        y = s.evaluate({"vote": v}, s.p.policy())
        g = y["groups"][0, 0, :, 0]
        np.testing.assert_allclose(g[:, 1], 1 - s.p.RATES[:, 1])
        np.testing.assert_allclose(g[:, 2], 1 - s.p.RATES[:, 0])
        np.testing.assert_allclose(g[:, 5], 1 - s.p.RATES.min(1))
        self.assertTrue((y["gain"] > 0.09).all())
        self.assertLess(y["impact"][0, 0], -0.01)
        self.assertFalse(y["keep"].any())
        self.assertFalse(y["superior"].any())

    def test_missing(self):
        with self.assertRaises(ValueError):
            s.evaluate({"vote": np.zeros(1)}, {})
