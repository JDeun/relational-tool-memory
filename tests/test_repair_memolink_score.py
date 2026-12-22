import unittest

import numpy as np
import rtm_repair_memolink_score as s


class BoundTest(unittest.TestCase):
    def test_ideal(self):
        a = np.ones((32, 32, 2, 5), bool)
        a[..., 0] = np.eye(32, dtype=bool)[:, :, None]
        z = {
            "allow": a,
            "scores": a.astype(float),
            "cut": np.full(5, 0.5),
            "methods": np.array(s.p.METHODS),
        }
        q = {"tool": np.random.default_rng(8).random((2, 3, 1024)) > 0.8}
        y = s.evaluate(z, q)
        self.assertTrue(y["passed"])
        np.testing.assert_array_equal(y["blind"], 0.5)
        self.assertEqual(y["matchedCount"], 1984)
        a[..., 1] = a[..., 0]
        z["scores"] = a.astype(float)
        self.assertFalse(s.evaluate(z, q)["sufficient"])

    def test_tamper(self):
        a = np.ones((32, 32, 2, 5), bool)
        z = {
            "allow": a,
            "scores": a.astype(float),
            "cut": np.full(5, 2.0),
            "methods": np.array(s.p.METHODS),
        }
        with self.assertRaises(ValueError):
            s.evaluate(z, {})
