import unittest

import numpy as np
import rtm_repair_memorevisejoint_policy as p


class Test(unittest.TestCase):
    def test_reference(self):
        m = np.ones((2, 64, 2, 2, 2, 15))
        m[..., 7] = 2
        x = p.policy({"margins": m, "vote": np.ones_like(m)})
        np.testing.assert_array_equal(x["vote"][..., 15:], 0)
        np.testing.assert_array_equal(x["residual"], 1)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            p.policy({"margins": np.full((2, 64, 2, 2, 2, 15), np.nan)})
