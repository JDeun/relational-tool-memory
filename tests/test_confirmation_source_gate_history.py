import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_gate_history as run


class TestGateStream(unittest.TestCase):
    def test_completion_ties_fallback_and_pending(self):
        t = np.arange(13)
        d = np.full(13, 8) - t
        d[8:] = [1, 30, 1, 1, 1]
        ids = 100 - t
        pr = np.zeros(13, dtype=bool)
        pr[8:11] = True
        costs = np.zeros((13, 2, 3, 3))
        costs[:8, :, :, 0] = 1
        history, choices, source = run.decide(ids, t, d, pr, costs)
        self.assertEqual(source[8], 0)
        self.assertEqual(source[9], 1)
        np.testing.assert_array_equal(history[9, :8], np.arange(8))
        self.assertEqual(source[11], 2)
        np.testing.assert_array_equal(history[11, :8], np.arange(8))
        np.testing.assert_array_equal(choices[:9], 0)
        np.testing.assert_array_equal(choices[9:], 1)
        self.assertNotIn(9, history[12])
        self.assertEqual(
            run.independent.audit(ids, t, d, pr, costs, history, choices), 13
        )

    def test_no_current_or_preceding_unfinished(self):
        ids = np.arange(60)
        start = ids // 2
        duration = 1 + ids % 4
        pr = ids % 3 == 0
        cost = np.random.default_rng(5756).random((60, 2, 3, 3))
        h, c, _ = run.decide(ids, start, duration, pr, cost)
        self.assertEqual(
            run.independent.audit(ids, start, duration, pr, cost, h, c), 60
        )
