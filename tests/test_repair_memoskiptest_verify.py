import unittest

import rtm_repair_memoskiptest_score as s
import rtm_repair_memoskiptest_verify as v
from test_repair_memopriority_policy import example


class IndependentTest(unittest.TestCase):
    def test_agreement(self):
        x, _ = example()
        z = s.p.actions(x)
        y = s.evaluate(z)
        v.verify(x, z, y)
        y["totalReduction"][0, 0] = 1
        with self.assertRaises(AssertionError):
            v.verify(x, z, y)
