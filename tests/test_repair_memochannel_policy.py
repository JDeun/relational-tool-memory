import unittest

import numpy as np
import rtm_repair_memochannel_policy as p


class TestChannel(unittest.TestCase):
    def test_ignore_first(self):
        x = np.random.default_rng(19).normal(size=(4, 1024, 2, 6))
        y = x.copy()
        y[..., :3] = 0
        z = p.policy([{"signals": a} for a in (x, y)])
        np.testing.assert_array_equal(z["margin"][0], z["margin"][1])

    def test_product(self):
        x = np.zeros((4, 1024, 2, 6))
        x[..., 0, 3:] = [1, 2, 4]
        x[..., 1, 3:] = [1, -1, -2]
        z = p.policy([{"signals": x}] * 2)
        np.testing.assert_array_equal(z["margin"][0, 0, :2, 0], [-14, 14])
        np.testing.assert_array_equal(z["margin"][0, 0, :2, 3], [-9, 9])

    def test_no_input(self):
        with self.assertRaises(ValueError):
            p.policy([])
        z = p.policy([{"signals": np.zeros((4, 1024, 2, 6))}] * 2)
        np.testing.assert_array_equal(z["vote"], 0)
