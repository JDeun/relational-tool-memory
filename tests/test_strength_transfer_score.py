import unittest
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_strength_transfer_score as trial


class PairedTest(unittest.TestCase):
    def test_same_histories(self):
        rng = np.random.default_rng(12)
        q = {
            e + "/" + s + "/initial": rng.normal(size=(16, 2, 11))
            for e in trial.risk.ENVS
            for s in trial.f.SCHEDULES
        }
        with patch.object(trial.prior.partial, "DRAWS", 128):
            ref = trial.local.summarize(q)
            mean, se, ok, c = trial.paired(q, q)
            self.assertEqual(mean.size, 160)
            self.assertTrue(ok.all())
            np.testing.assert_array_equal(mean[..., 0, :], mean[..., 1, :])
            np.testing.assert_array_equal(se[..., 0, :], se[..., 1, :])
            np.testing.assert_allclose(mean[..., 0, :], ref["estimate"], atol=1e-14)
            np.testing.assert_allclose(se[..., 0, :] * c, ref["radius"], atol=1e-14)
            mean2, se2, _, _ = trial.paired(q, {k: v * 2 for k, v in q.items()})
            np.testing.assert_array_equal(mean2[..., 1, :], 2 * mean[..., 1, :])
            np.testing.assert_array_equal(se2[..., 1, :], 2 * se[..., 1, :])

    def test_incomplete_history(self):
        with self.assertRaises(KeyError):
            trial.arrays({})
