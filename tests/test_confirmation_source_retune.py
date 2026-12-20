import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_retune as trial


class RetuneTest(unittest.TestCase):
    def test_matched_gates(self):
        a = np.full((3, 3, len(trial.ARMS), 3), 0.25)
        a[:, :, 0, :2] = 0.24
        a[0, 2, trial.ARMS.index("teacher"), 1] = 0.24
        a[1, 1, trial.ARMS.index("ignore"), 0] = 0.24001
        a[2, 2, trial.ARMS.index("cut"), :2] = 0.23
        d, f = trial.summarize(a, np.ones((3, 4, 32)))
        self.assertTrue(d["transfer"])
        self.assertFalse(d["unique"])
        self.assertEqual(d["transferCount"], [3, 2, 3])
        self.assertEqual(d["uniqueCount"], [3, 2, 2])
        self.assertTrue(f["unique"][2, 2])
        with self.assertRaises(ValueError):
            trial.gates(a[:2])

    def test_bad_restore(self):
        r = np.ones((3, 4, 32))
        r[2, 3, 17] += 0.0001
        with self.assertRaises(ValueError):
            trial.summarize(np.zeros((3, 3, len(trial.ARMS), 3)), r)

    def test_unobserved_history_not_used(self):
        rng = np.random.default_rng(42)
        grid = np.indices((33, 9, 9)).reshape(3, -1).T
        states = rng.normal(size=(6, len(grid), 8))
        ids = np.arange(32)
        v = {"states_0": states, "grid": grid, "audit_0_ids": ids}
        for k in trial.REPLAY:
            v["audit_0_" + k + "States"] = states[:1, :32]
        counts = np.zeros(len(grid), int)
        counts[:200] = 1
        y = rng.uniform(0.2, 0.8, len(grid))
        coeff, p, r = trial.fit_seed(v, 0, counts, y)
        y[200:] = np.nan
        out = trial.fit_seed(v, 0, counts, y)
        for x, z in zip((coeff, p, r), out, strict=True):
            np.testing.assert_array_equal(x, z)
