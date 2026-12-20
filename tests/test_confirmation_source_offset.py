import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_offset as trial


class OffsetTest(unittest.TestCase):
    def test_fixed_across_regimes(self):
        with self.assertRaises(ValueError):
            trial.compute(
                None,
                np.zeros((3, 2673)),
                np.zeros((3, 4, 4, 7, 2673)),
                np.zeros((3, 2)),
            )

    def test_broad_independent_of_internal(self):
        est = np.zeros((3, 4, 4, 3, 64, 7, 5))
        score = np.full((3, 4, 4, 7, 17, 3), 0.25)
        baseline = np.full((3, 4, 4, 12, 3), 0.25)
        prev = np.full((3, 3, 64, 7, 2, 3), 0.25)
        est[..., 6, 3] = 1.0
        score[:, :, :, 6, 16, :2] = 0.24
        d, _ = trial.describe(est, score, baseline, prev)
        self.assertTrue(d["broadTransfer"])
        self.assertFalse(d["improved"])
        self.assertFalse(d["transfer"])
        self.assertEqual(d["pairedWins"][0][2][6], [64, 0])
        score[2, 0, 0, 6, 16, 1] = 0.26
        self.assertFalse(trial.describe(est, score, baseline, prev)[0]["broadTransfer"])
