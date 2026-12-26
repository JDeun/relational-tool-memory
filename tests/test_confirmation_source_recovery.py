import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_recovery as r


class RecoveryTest(unittest.TestCase):
    def test_delta(self):
        clean = np.full((3, 2, 2, 64, 10, 3), 0.25)
        wrong = clean.copy()
        wrong[:, 1, 1, :, 0, 0] += 0.125
        change = np.zeros((*clean.shape[:-1], 2))
        change[:, 1, 1, :, 0, 0] = 0.25
        doc = r.report_delta(clean, wrong, change)
        self.assertEqual(doc["extra"][1][1][0][0], 0.125)
        wrong[:, 1, 1, :, 0, 2] += 0.125
        with self.assertRaises(ArithmeticError):
            r.report_delta(clean, wrong, change)
        change[:, 1, 1, :, 0, 1] = 0.125
        wrong[..., 9, :] = 0.0
        with self.assertRaises(AssertionError):
            r.report_delta(clean, wrong, change)
