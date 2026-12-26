import unittest

import numpy as np
import rtm_repair_memofallback_score as s


class Fallback(unittest.TestCase):
    def test_positive(self):
        v = np.zeros((2, 32, 2, 2, 7), np.int8)
        v[..., 0] = [1, -1]
        z = {
            "vote": v,
            "use": np.ones(v.shape[:-1], bool),
            "passed": np.ones(2, bool),
            "threshold": np.full(6, 0.01),
        }
        y = s.evaluate(z)
        self.assertTrue(y["valid"].all())
        self.assertTrue((y["fixed"][:, 0] == 128).all())
        self.assertTrue((y["calls"][:, 0] == 256).all())
        self.assertFalse(y["calls"][:, 1].any())
        self.assertTrue((y["exceed"] == 1).all())
        v[:, :, 0, :, 0] = 0
        self.assertFalse(s.evaluate(z)["valid"].any())

    def test_opposite(self):
        v = np.ones((2, 32, 2, 2, 7), np.int8)
        v[..., 0] = -1
        z = {
            "vote": v,
            "use": np.ones(v.shape[:-1], bool),
            "passed": np.ones(2, bool),
            "threshold": np.full(6, 0.01),
        }
        y = s.evaluate(z)
        self.assertFalse(y["valid"].any())
        self.assertTrue((y["fixed"][:, 0] == 128).all())
        np.testing.assert_array_equal(y["fixed"], y["lost"])
