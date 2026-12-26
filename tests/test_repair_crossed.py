import unittest

import numpy as np
import rtm_carry_online_budget_repair_crossed as trial


class TestCrossed(unittest.TestCase):
    def test_components(self):
        for terms, expected in [
            ([1, 1, 0, 0, 1, 0], [1, 1, 0, 1]),
            ([1, 0, 1, 0, 1, 1], [1, 0, 1, 0]),
            ([1, 0, 0, 0, 0, 0], [1, 0.5, 0.5, 0]),
        ]:
            np.testing.assert_array_equal(trial.components(np.array(terms)), expected)

    def test_leave_one(self):
        x = np.zeros((6, 16, 3))
        x[4, 0, 0] = 0.16
        d = trial.summary(
            {"rare": {k: x for k in ("usual/a", "usual/b", "shifted/a", "shifted/b")}}
        )
        self.assertEqual(len(d["wins"]), 4)
        self.assertEqual(d["excluded"]["usual"][0], 0)
        self.assertFalse(d["pass"])
