import unittest

import numpy as np
import rtm_repair_memoparallelvalue_score as r


class Value(unittest.TestCase):
    def test_value(self):
        p = r.p
        d = p.parent.policy({"cost": np.array([17, 70]) / 256, "rates": p.parent.RATES})
        x = p.policy(d)
        v = np.zeros((2, 64, 2, 2, 2, 19))
        y = r.evaluate({"vote": v}, x)
        np.testing.assert_allclose(y["summary"], 0.5, atol=1e-14)
        self.assertEqual(y["value"][0], 0)
        self.assertTrue((y["value"][1:] > 0).all())
        self.assertTrue((y["excess"] >= -1e-12).all())
        np.testing.assert_allclose(y["calls"][:, 0], y["calls"][0, 0], atol=1e-14)
        for key in ("summary", "loss", "calls"):
            np.testing.assert_allclose(
                y[key][..., 1, :], y[key][..., [0, 2], :].mean(-2), atol=1e-14
            )
        x["action"][:, :, :, 0, 1] = 0.5
        with self.assertRaises(AssertionError):
            r.evaluate({"vote": v}, x)
