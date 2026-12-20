import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_selection as trial


class SelectionTest(unittest.TestCase):
    def test_all_seeds_and_all_comparators(self):
        x = np.ones((3, 3, 64, 5, 2))
        x[:, -1, :, 0] = 0.8
        x[:, -1, :, 2] = 0.9
        d = trial.advantage(x)
        self.assertTrue(d["allocation"])
        self.assertTrue(d["reverseAllocation"])
        self.assertEqual(d["wins"][0][-1], [64] * 4)
        self.assertEqual(d["bothWins"][2][0], [0, 0])
        x[1, -1, :, 1, 1] = 0.8
        d = trial.advantage(x)
        self.assertFalse(d["allocation"])
        self.assertEqual(d["bothWins"][1][-1], [0, 64])

    def test_paired_not_marginal(self):
        x = np.ones((3, 3, 64, 5, 2))
        x[:, :, :32, 1] = 2
        x[:, :, 32:, 4] = 2
        d = trial.advantage(x)
        self.assertTrue(d["allocation"])
        self.assertEqual(d["wins"][0][-1], [32, 32, 0, 32])
        self.assertEqual(d["bothWins"][0][-1], [0, 0])
        with self.assertRaises(ValueError):
            trial.advantage(x[:2])
        x[2, 1, 1, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            trial.advantage(x)
