import unittest

import numpy as np
import rtm_repair_memorepeatcap_policy as p
from test_repair_memorepeat_score import sample


class BoundInputTest(unittest.TestCase):
    def test_fixed_joint(self):
        z = sample()
        a = p.policy(z)
        z["votes"][..., 1:] = 1
        b = p.policy(z)
        for k, v in a.items():
            np.testing.assert_array_equal(b[k], v)

    def test_invalid(self):
        z = sample()
        z["pick"][..., 1] = 1
        with self.assertRaises(ValueError):
            p.policy(z)
