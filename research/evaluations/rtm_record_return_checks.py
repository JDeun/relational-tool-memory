"""Calendar controls and frozen-evidence calibration invariants."""

import unittest

import numpy as np
import rtm_record_return_calibration as task
import torch


class ReturnChecks(unittest.TestCase):
    def test_unobserved_return_probability(self):
        r = task.reuse.clock()
        np.testing.assert_array_equal(r[:5], np.zeros(5))
        self.assertAlmostEqual(r[5], 0.25 / 32 * 0.25**4)
        self.assertTrue((np.diff(r) >= 0).all())
        self.assertLess(r[-1], 0.25)

    def test_within_step_only(self):
        y = np.repeat(np.array([True, False])[:, None], 64, 1)
        t = np.broadcast_to(np.arange(64), y.shape)
        self.assertEqual(task.reuse.rank(t, y)["auc"], 0.5)
        self.assertEqual(task.reuse.rank(t + y.astype(float), y)["auc"], 1.0)
        self.assertEqual(task.reuse.rank(t - y.astype(float), y)["auc"], 0.0)

    def test_projection_and_time(self):
        q = torch.linspace(0, 1, 64, dtype=torch.float64).expand(64, 64)
        h = torch.full((64,), 0.4, dtype=torch.float64)
        w, _ = task.fit(q, 1 - q, h, "evidence")
        self.assertEqual(float(w[1]), 0.0)
        self.assertEqual(float(w[2]), 0.0)
        x = task.features(q, h, "time")
        torch.testing.assert_close(x, task.features(1 - q, h, "time"))
        self.assertTrue(x.isfinite().all())
