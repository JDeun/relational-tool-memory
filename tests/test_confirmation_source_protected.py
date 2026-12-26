import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_protected as trial


class ProtectionTest(unittest.TestCase):
    def test_require_each_environment_and_cost(self):
        s = np.full((3, 3, len(trial.ARMS), 3), 0.25)
        base = s.copy()
        s[:, :, 0, :2] = 0.245
        s[0, 1, 0, 1] = 0.24999
        s[2, 2, trial.ARMS.index("teacher"), 1] = 0.245
        d, m = trial.summarize(s, base, np.ones((3, 4, 32)))
        self.assertEqual(d["safeCount"][0], 2)
        self.assertEqual(d["uniqueCount"], 1)
        np.testing.assert_array_equal(m["unique"], [False, True, False])
        self.assertFalse(d["better"])
        self.assertFalse(d["unique"])

    def test_worst_by_metric_and_seed(self):
        s = np.full((3, 3, len(trial.ARMS), 3), 0.25)
        base = s.copy()
        base[0, 0, 0, :2] = [0.247, 0.246]
        base[0, 1, 0, :2] = [0.246, 0.248]
        s[:, :, 0, :2] = 0.245
        s[0, 0, 0, 1] = 0.248
        m = trial.compare(s, base)
        self.assertTrue(m["safe"][:, 0].all())
        self.assertFalse(m["better"][0, 0])
        np.testing.assert_allclose(m["worstDelta"][0, 0], [0.002, 0])
        with self.assertRaises(ValueError):
            trial.compare(s, base[:2])
