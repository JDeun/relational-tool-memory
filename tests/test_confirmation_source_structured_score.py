import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_structured_score as s


class ScoreTest(unittest.TestCase):
    def test_per_seed(self):
        x = np.zeros((3, 2, 6, 20, 9, 11))
        x[..., 2] = 1
        x[..., 1:, 1] = 0.05
        x[..., [2, 7], 7] = 16.0
        x[..., 8, 7] = 2.0
        x[2, :, :, :, 8, 7] = 0.9
        x[..., 9] = x[..., 7] * 0.015 / s.base.L[None, None, :, None, None]
        x[..., 10] = x[..., 1] + x[..., 9]
        d, f = s.summarize(x)
        np.testing.assert_array_equal(f[:, 3], [True, True, False])
        self.assertFalse(d["improves"])
        self.assertTrue(d["unique"])
        x[..., 8, 9] = 0.0
        with self.assertRaises(AssertionError):
            s.summarize(x)

    def test_unseen(self):
        old = s.base.old.old.law.worlds(s.base.trial.TEST_M, s.base.trial.TEST_TV)
        fresh = s.base.old.old.law.worlds(s.NEW_M, s.NEW_TV)
        self.assertEqual(len(np.unique(np.vstack((old, fresh)), axis=0)), 32)
