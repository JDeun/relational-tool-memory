import unittest

import numpy as np
import rtm_repair_memomasknumorder_policy as p


class Selection(unittest.TestCase):
    def test_costless(self):
        x = p.previous.policy()
        z = p.policy(x)["action"]
        np.testing.assert_array_equal(z[:, :, :6], x["action"])
        np.testing.assert_array_equal(z[:, :, 6, 1:], 0)
        self.assertLess(z[0, 0, 6, 0, 1], 0.5)
        self.assertAlmostEqual(z[4, 0, 6, 0, 1], 0.5)
        np.testing.assert_allclose(z[0, :, 6, 0, 1] + z[1, :, 6, 0, 1], 1)

    def test_malformed(self):
        with self.assertRaises(ValueError):
            p.policy({"rates": p.RATES, "error": p.ERROR, "action": np.zeros(1)})
