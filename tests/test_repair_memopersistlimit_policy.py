import unittest

import numpy as np
import rtm_repair_memopersistlimit_policy as p


class Utility(unittest.TestCase):
    def test_raw(self):
        v = np.zeros((2, 3, 64, 2, 2, 2, 9))
        v[:, 0, ::2, ..., 0] = 1 - 2 * np.arange(2)
        x = p.policy({"vote": v, "rates": p.RATES})
        y = x["accuracy"]
        self.assertEqual(y.shape, (2, 64, 5, 9, 3))
        np.testing.assert_allclose(y[0, 0, :, 0, 0], 1 - p.RATES[:, 1])
        np.testing.assert_allclose(y[:, 1::2], 0.5)
        np.testing.assert_allclose(y[..., 1:], 0.5)
        with self.assertRaises(ValueError):
            p.policy({"vote": v[1:]})
