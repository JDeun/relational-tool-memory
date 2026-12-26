import unittest

import numpy as np
import rtm_repair_memodayselecthint_score as study


class SelectorBound(unittest.TestCase):
    def test_granularity_and_optimism(self):
        truth = {"target": np.ones((64, 4), dtype=int)}
        p = np.zeros((2, 7, 64, 4), dtype=int)
        p[:, 3, ::2] = 1
        p[:, 4, 1::2] = 1
        p[:, 6, :, :3] = 1
        p[1, 3] = p[1, 4]
        w = np.ones((7, 64, 4))
        w[3, :, :2] = 2
        w[4, :, 2:] = 2
        r = study.summarize([{"wallMs": w}] * 2, {"pred": p}, truth)
        np.testing.assert_array_equal(r["ceiling"][0, 0], [128, 256, 256])
        np.testing.assert_array_equal(r["minPolicies"], [18, -1])
        np.testing.assert_array_equal(r["feasible"], [True, False])
        np.testing.assert_array_equal(r["fastestMs"], 256)
        np.testing.assert_array_equal(r["bothWrong"], [0, 128])

    def test_ties_and_unreachable(self):
        gains = np.array([1, -3, 3, 3, 0])
        self.assertEqual(study._fewest(gains, 0), 0)
        self.assertEqual(study._fewest(gains, 6), 2)
        self.assertEqual(study._fewest(gains, 8), -1)
