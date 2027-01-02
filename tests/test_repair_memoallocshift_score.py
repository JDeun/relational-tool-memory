import unittest

import numpy as np
import rtm_repair_memoallocshift_score as s
from test_repair_memoallocshift_policy import fixture


class TestCompare(unittest.TestCase):
    def test_perfect(self):
        d, f = fixture()
        z = s.p.policy(d, f)
        d["vote"] = np.tile(s.equal.target()[None, :, :, None], (2, 1, 1, 36))
        y = s.evaluate(z, d)
        np.testing.assert_array_equal(y["overall"][..., 2], 0.875)
        np.testing.assert_allclose(y["riskoverall"][0, 4, ..., 2], 0.975)
        np.testing.assert_allclose(y["riskoverall"][1, 4, ..., 2], 0.775)
        z["orders"][:, :, :, :, :, 1] = 0
        d["vote"][:, :, ::32] = 0
        with self.assertRaises(AssertionError):
            s.evaluate(z, d)
