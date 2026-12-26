import unittest

import numpy as np
import rtm_repair_memomasknumshift_score as s


class Shift(unittest.TestCase):
    def test_no_calls(self):
        action = np.zeros((2, 5, 4, 6, 3, 2))
        action[..., 0, 0] = 1
        x = {"action": action, "rates": s.p.RATES, "error": s.p.ERROR}
        v = np.ones((2, 64, 2, 2, 2, 19))
        v[:, :, :, :, 1] = -1
        y = s.evaluate({"vote": v}, x)
        np.testing.assert_allclose(y["byHistory"], 1 - x["rates"][:, 1].mean())
        np.testing.assert_array_equal(y["calls"], 0)
        self.assertFalse(y["keep"].any() or y["adopt"].any())
