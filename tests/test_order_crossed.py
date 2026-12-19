import unittest

import numpy as np
import rtm_carry_online_budget_order_crossed as a


class CrossTest(unittest.TestCase):
    def test_interaction_split(self):
        x = np.zeros((4, 5))
        x[0, 0] = 8.0
        x[0, 1] = 2.0
        x[1, 0] = 4.0
        x[1, 1] = 1.0
        np.testing.assert_array_equal(a.split(x, 1), [7, 4.5, 2.5])
        np.testing.assert_array_equal(a.split(x, 2), [8, 4, 4])
        with self.assertRaises(ValueError):
            a.split(x, 4)

    def test_zero_and_positive(self):
        rng = np.random.default_rng(5313)
        blocks = {}
        for env in a.risk.ENVS:
            for name in a.f.SCHEDULES:
                x = np.zeros((16, 2, 2, 4, 5))
                x[..., 1, 0] = rng.normal(1, 0.01, (16, 2, 2))
                x[..., 2, 0] = -x[..., 1, 0]
                blocks[env + "/" + name + "/initial"] = x
        report = a.summarize(blocks)
        self.assertEqual(report["wins"], [0, 64, 0, 0])
        self.assertEqual(report["negative"], [0, 0, 64, 0])
        self.assertEqual(report["pass"], [False, True, False, False])
        self.assertFalse(np.array(report["valid"])[..., 0, :].any())
