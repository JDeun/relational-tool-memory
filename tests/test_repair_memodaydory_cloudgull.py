import unittest

import numpy as np
import rtm_repair_memodaydory_cloudgull as f


class Limits(unittest.TestCase):
    def test_cost(self):
        row = {
            "scores": {"decision_bound": [0, 0, 401], "cycle_full": [0, 0, 400]},
            "stats": {"decision_bound": [18], "cycle_full": [48]},
        }
        r = f.test([[row] * 8] * 3, np.zeros((5, 3), int), (2, 5))
        self.assertAlmostEqual(r["lower"], 100 / 1024)
        self.assertAlmostEqual(r["upper"], 0.375)
        self.assertTrue(r["passed"])
