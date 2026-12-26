import unittest

import numpy as np
from rtm_repair_memodayvalvebound_policy import choose


class Prior(unittest.TestCase):
    def test_frozen_gate(self):
        h = np.tile([4, 5, 4], (64, 2, 1))
        calls = np.zeros(64, int)
        change = np.zeros(64, int)
        calls[:10] = 1
        change[:16] = 1
        h[16:18, 1, -1] = 5
        obs = {"changed": change, "calls": calls, "histories": h}
        plan = choose(obs, np.array([2 / 3, 0.4, 0.87]))
        expected = np.ones(64, int)
        expected[10:18] = 0
        np.testing.assert_array_equal(plan["apply"], expected)
        self.assertEqual(plan["uniform"], 56 / 64)
        with self.assertRaises(ValueError):
            choose(obs, np.array([0.5, -1, 0.87]))
