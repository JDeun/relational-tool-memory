import unittest

import rtm_repair_memoflat_score as s
from test_repair_memoflat_policy import sample


class PairsTest(unittest.TestCase):
    def test_one_order(self):
        z = s.p.policy(sample())
        z["status"][0, 0, 0, :3] = 2
        z["status"][1, 1, 1, :23] = 2
        y = s.evaluate(z)
        self.assertEqual(y["pairs"][0, 0], 1022)
        self.assertFalse(y["complete"][0, 0])
        self.assertFalse(y["prediction"][1])
        self.assertTrue(y["prediction"][0])
