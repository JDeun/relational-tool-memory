import unittest

import numpy as np
import rtm_repair_memocert_score as s
from test_repair_memocert_policy import sample


class BenefitTest(unittest.TestCase):
    def test_never(self):
        x = sample()
        z = s.p.policy(x, x)
        z["use"][:] = False
        z["votes"][:] = np.array([1, -1])[:, None, None]
        y = s.evaluate(z)
        np.testing.assert_array_equal(y["accuracy"], 0.75)
        np.testing.assert_array_equal(y["random"], 0.75)
        self.assertFalse(y["valid"].any())
        self.assertFalse(y["passed"].any())

    def test_always_follow(self):
        x = sample()
        z = s.p.policy(x, x)
        z["use"][:] = z["follow"][..., None, None, None]
        z["votes"] = np.where(z["use"], z["read"], np.array([1, -1])[:, None, None])
        y = s.evaluate(z)
        np.testing.assert_array_equal(y["accuracy"], y["random"])
        z["use"][:] = True
        with self.assertRaises(ValueError):
            s.evaluate(z)

    def test_recovered(self):
        x = sample()
        z = s.p.policy(x, x)
        y = s.evaluate(z)
        np.testing.assert_array_equal(y["restoredChanges"], 0)
        np.testing.assert_array_equal(y["accuracy"][:, 0], y["accuracy"][:, 4])
