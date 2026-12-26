import unittest

import numpy as np
import rtm_carry_online_budget_strength_score as a


class ScoreTest(unittest.TestCase):
    def test_linearity(self):
        rng = np.random.default_rng(53)
        q, d, h = rng.normal(size=(3, 3, 5, 9, 2))
        for t in [0.0, 0.4, 1.0]:
            s = np.full((3, 9), t)
            x = a.channels(q * t, q, d, h, s)
            np.testing.assert_array_equal(x[:, :, 0], x[:, :, 1])
            np.testing.assert_array_equal(x[:, :, 4:6], t * x[:, :, 6:8])
        s[0, 0] = 0.0
        with self.assertRaises(AssertionError):
            a.channels(q, q, d, h, s)

    def test_downstream(self):
        rng = np.random.default_rng(19)
        shared = rng.random((20, 43))
        shared[:, 1:4] = [0, 1, 0]
        shared[:, 5] = 0
        obs = (None, None, None, shared, np.zeros(20), rng.random(20))
        gate = a.prior.OrderTrust(np.ones((2, 24)))
        raw = rng.random((3, 8, 20))
        raw[:, 3] = 0
        anchor = rng.random((3, 20))
        preds = a.forecast(anchor, raw, obs, gate)
        np.testing.assert_allclose(preds[:, 3], anchor)
        np.testing.assert_array_equal(preds[:, 8], preds[:, 9])
        np.testing.assert_allclose(preds[:, 10], np.broadcast_to(obs[5], (3, 20)))
        rolled = a.forecast(anchor[::-1].copy(), raw[::-1].copy(), obs, gate)
        np.testing.assert_allclose(rolled, preds[::-1], rtol=0, atol=1e-14)
