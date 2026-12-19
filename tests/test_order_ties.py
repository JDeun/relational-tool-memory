import unittest

import numpy as np
from rtm_carry_online_budget_order_ties import canonical


class OrderTieTest(unittest.TestCase):
    def test_only_proven_ties(self):
        x = np.ones((16, 2, 2, 14))
        x[..., :7] += 1e-15
        x[..., 7:13] -= 0.01
        raw = {"k": x.copy()}
        data, error = canonical(raw)
        self.assertGreater(error, 0)
        np.testing.assert_array_equal(raw["k"], x)
        np.testing.assert_array_equal(np.array(data["k"])[..., :7], 1.0)
        np.testing.assert_array_equal(np.array(data["k"])[..., 7:], x[..., 7:])
        raw["k"][0, 0, 0, 0] += 1e-7
        with self.assertRaises(ValueError):
            canonical(raw)
