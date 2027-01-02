import unittest

import numpy as np
import rtm_repair_memocap_score as s
from test_repair_memocap_policy import sample


class BoundTest(unittest.TestCase):
    def test_nesting(self):
        r = s.evaluate(s.p.policy(*sample()))
        self.assertTrue((np.diff(r["upper"], axis=1) >= 0).all())

    def test_receipt(self):
        z = s.p.policy(*sample())
        z["source"][:] = False
        a = s.evaluate(z)
        np.testing.assert_array_equal(a["accuracy"], 0.75)

    def test_clairvoyant(self):
        z = s.p.policy(*sample())
        z["read"][:] = 1
        z["read"][..., 0] = -1
        a = s.evaluate(z)
        np.testing.assert_array_equal(a["upper"][:, :2], 0)
        np.testing.assert_array_equal(a["upper"][:, 2], 0.25)
        np.testing.assert_array_equal(a["upper"][:, 3], 0.5)
        self.assertTrue(a["perfectFails"].all())
