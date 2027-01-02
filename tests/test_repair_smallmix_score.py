import unittest

import numpy as np
import rtm_repair_smallmix_score as s


class Ratios(unittest.TestCase):
    def test_no_gap(self):
        f = {
            "grid": np.eye(4, dtype=int),
            "support": np.arange(4),
            "counts": np.zeros((4, 16, 5), int),
            "payoff": np.zeros((4, 16, 5, 82), int),
            "numerator": np.full((4, 16), str(s.p.DEN // 4)),
        }
        f["counts"][..., 1] = 4096
        f["payoff"][:, :, 1] = 8
        y = s.solve(f)
        self.assertEqual(str(y["lower"]), "1/2")
        self.assertEqual(str(y["upper"]), "1/2")
        self.assertFalse(y["excluded"])
        f["counts"] *= 0
        with self.assertRaises(ValueError):
            s.solve(f)
