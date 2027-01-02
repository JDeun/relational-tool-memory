import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_gate_limit as g


class TestHindsight(unittest.TestCase):
    def test_fixed_whole_flow_control(self):
        costs = np.broadcast_to(
            np.array([[0.9, 0.1, 0.8], [0.3, 0.4, 0.2]])[:, None, None, :], (2, 2, 3, 3)
        )
        d, r = g.evaluate(costs, np.array([[0.0, 0.6], [0.8, 0.0]]))
        np.testing.assert_allclose(d["room"], 0.15)
        np.testing.assert_allclose(d["floor"], 0.15)
        np.testing.assert_allclose(d["maskedRoom"], 0.45)
        self.assertFalse(d["excluded"].any())
        np.testing.assert_array_equal(r["choice"][0], 1)

    def test_no_room_and_nonfinite(self):
        costs = np.ones((2, 2, 3, 3))
        d, _ = g.evaluate(costs, np.ones((2, 2)))
        self.assertTrue(d["excluded"].all())
        costs[0, 0, 0, 1] = np.nan
        with self.assertRaises(ValueError):
            g.evaluate(costs, np.ones((2, 2)))
