import unittest

import numpy as np
from rtm_carry_online_budget_confirmation_source_gate_history_audit import audit


def synthetic(n):
    ids = np.arange(n) + 100
    start = np.arange(n) * 10
    duration = np.full(n, 5)
    pr = np.zeros(n, dtype=bool)
    costs = np.ones((n, 2, 3, 3))
    costs[:, 0, :, 1] = 0
    costs[:, 1, :, 2] = 0
    history = np.full((n, 32), -1)
    for i in range(n):
        history[i, : min(i, 32)] = np.arange(i)[-32:][::-1]
    choice = np.zeros((n, 2, 3), dtype=int)
    choice[8:, 0, :] = 1
    choice[8:, 1, :] = 2
    return [ids, start, duration, pr, costs, history, choice]


class HistoryAudit(unittest.TestCase):
    def test_exact_threshold_fallback_and_same_type_window(self):
        args = synthetic(46)
        pr, history = args[3], args[5]
        pr[35:44] = True
        # Seven same-type completions at row 42 still use all types.
        for i in (43, 44, 45):
            past = np.flatnonzero(pr[:i] == pr[i])[-32:][::-1]
            history[i] = -1
            history[i, : len(past)] = past
        original = args[4].copy()
        self.assertEqual(audit(*args), 46)
        np.testing.assert_array_equal(args[4], original)
        history[43] = np.arange(42, 10, -1)
        with self.assertRaises(ValueError):
            audit(*args)

    def test_ties_ongoing_and_cold_padding(self):
        args = synthetic(11)
        ids, _, duration, _, costs, history, choices = args
        duration[0] = 90
        duration[1] = 80
        ids[0], ids[1] = ids[1], ids[0]
        # The first two runs tie at 90 and only become available at time 100.
        history[1:10] = -1
        for i in range(3, 10):
            history[i, : i - 2] = np.arange(i - 1, 1, -1)
        history[10, :10] = [9, 0, 1, 8, 7, 6, 5, 4, 3, 2]
        choices[8:10] = 0
        costs[0:2] = [0, 0.1, 0.2]
        self.assertEqual(audit(*args), 11)
        history[9, 7] = 0
        with self.assertRaises(ValueError):
            audit(*args)
        history[9, 7] = -1
        history[10, 1:3] = [1, 0]
        with self.assertRaises(ValueError):
            audit(*args)

    def test_original_indices_survive_permutation(self):
        args = synthetic(60)
        order = np.random.default_rng(33).permutation(60)
        shuffled = [x[order] for x in args]
        hist = shuffled[5]
        shuffled[5] = np.where(hist >= 0, np.argsort(order)[hist], -1)
        self.assertEqual(audit(*shuffled), 60)

    def test_minimum_sum_and_lowest_ratio_tie(self):
        args = synthetic(9)
        costs, choices = args[4], args[6]
        costs[:7] = [0.25, 0.375, 0.5]
        costs[7] = [1, 0.0625, 0]
        costs[:, 0, 0] = [0.5, 0, 0]
        costs[:, 1, 1] = [0.125, 0.125, 0.125]
        choices[8] = 1
        choices[8, 1, 1] = 0
        self.assertEqual(audit(*args), 9)
        choices[8, 0, 0] = 2
        with self.assertRaises(ValueError):
            audit(*args)

    def test_invalid_alignment_and_cost(self):
        for k, value in [(0, 101), (2, 0), (4, np.nan), (4, -1), (5, 3), (6, 3)]:
            args = synthetic(9)
            args[k][0] = value
            with self.assertRaises(ValueError):
                audit(*args)
