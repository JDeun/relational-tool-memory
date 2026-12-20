import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_consistency as trial


class ConsistencyTest(unittest.TestCase):
    def test_pairing(self):
        x = np.full((3, 2, 2, 3, 64, 8, 3), 0.3)
        base = x.copy()
        x[:, 1, 1, -1, :, 0, :2] = 0.2
        x[:, 1, 1, -1, 0, 0, 0] = 0.31
        d = trial.paired(x, base)
        self.assertTrue(d["beatsTilt"])
        self.assertEqual(d["pairedWins"], [[0, 0, 63]] * 3)
        x[2, 1, 1, -1, :, 0, 1] = 0.3
        self.assertFalse(trial.paired(x, base)["beatsTilt"])
        with self.assertRaises(ValueError):
            trial.paired(x, base[:2])

    def test_reject_wrong_sample(self):
        with self.assertRaises(ValueError):
            trial.calibrate({}, np.zeros((2, 3, 64, 2, 4913), np.int8))
        with self.assertRaises(AssertionError):
            trial.calibrate({}, np.zeros((2, 3, 64, 4913), np.int8))
