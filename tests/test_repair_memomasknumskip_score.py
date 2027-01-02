import unittest

import numpy as np
import rtm_repair_memomasknumskip_score as s


class Skip(unittest.TestCase):
    def test_silent(self):
        x = s.p.policy({"vote": np.zeros((2, 64, 2, 2, 2, 17))}, s.p.audit.policy())
        v = np.ones((2, 64, 2, 2, 2, 19))
        v[:, :, :, :, 1, :] = -1
        y = s.evaluate({"vote": v}, x)
        np.testing.assert_allclose(y["calls"][:, :, 0], 0)
        np.testing.assert_allclose(y["groups"][..., 0], y["groups"][..., 3])
        self.assertFalse(y["keep"].any())

    def test_invalid(self):
        with self.assertRaises(ValueError):
            s.evaluate({}, {"action": np.zeros(1)})
