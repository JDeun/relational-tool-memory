import unittest

import numpy as np
import rtm_repair_memoparalleldecay_score as r


class Scoring(unittest.TestCase):
    def setUp(self):
        self.x = r.p.policy({"cost": np.array([17, 70]) / 256, "rates": r.p.RATES})
        self.v = np.zeros((2, 64, 2, 2, 2, 19))

    def test_last(self):
        self.v[:, :, :, :, 0, 3] = 1
        self.v[:, :, :, :, 1, 3] = -1
        result = r.evaluate({"vote": self.v}, self.x)
        calls = result["calls"]
        expected = (
            1
            - r.p.RATES[:, 1, None, None] * (1 - calls)
            - calls * self.x["current"][None, :, None]
        )
        np.testing.assert_allclose(result["groups"][0, 0, :, :, 3], expected)
        np.testing.assert_allclose(result["groups"][0, 0, :, :, 0], 0.5)
        self.assertFalse(result["mask_keep"].any())
        np.testing.assert_allclose(
            result["historyCalls"][0], calls[:, ::6].mean((0, 1))
        )
        np.testing.assert_allclose(
            result["byHistory"][1, 0, 3], expected[:, ::6].mean((0, 1))
        )

    def test_errors(self):
        self.x["action"][0, 0] *= 0.9
        with self.assertRaises(AssertionError):
            r.outcomes(self.v, self.x)
        with self.assertRaises(ValueError):
            r.outcomes(self.v[0], self.x)
