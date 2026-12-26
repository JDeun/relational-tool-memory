"""Check binding-dependent adjustments, sham losses and paired sampling."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_cause_residual as score
import torch

from research.runtime.rtm_cause_residual import cause_residual


class TestCauseResidual(unittest.TestCase):
    def test_invariance_and_limits(self):
        base = torch.tensor([0.7, 0.1, 0.9], dtype=torch.double)
        p = base.new_tensor([0.33, 0, 1])
        torch.testing.assert_close(cause_residual(base, p, p, p), base, atol=0, rtol=0)
        q = 1 - p
        v = cause_residual(base, p, q, q)
        self.assertEqual(v.tolist()[1:], [0.0, 1.0])
        self.assertAlmostEqual(v[0].item(), 0.7 + 2 * (0.33 - 0.67) / 3)
        for invalid in (base[:1], base.float(), base + 1, base * float("nan")):
            with self.assertRaises(ValueError):
                cause_residual(base, invalid, p, p)

    def test_same_cause_and_sham(self):
        raw = np.array([[[0.55], [0.4]], [[0.4], [0.4]], [[0.4], [0.4]]])
        odds = np.full((2, 1), 0.5)
        gain, terms = score.contrast(1.0, 0.5, odds, raw)
        np.testing.assert_allclose(gain[:, 0], [0.09, 0.0], atol=1e-15)
        np.testing.assert_allclose(
            terms[:, 0],
            [0.09, 0, 0.09, 0.55**2 - 0.4**2, 0, 0.45**2 - 0.4**2, 0.6**2 - 0.5**2],
            atol=1e-15,
        )

    def test_shared_schedule_draw(self):
        z = np.random.default_rng(111).standard_normal((4, 2, 128, 2, 2, 7))
        z[:, :, :, 1] = -z[:, :, :, 0]
        with patch.object(score, "DRAWS", 100):
            mu, se, valid, crit = score.bands(z)
        self.assertEqual(mu.shape, (5, 2, 7))
        self.assertLess(abs(mu[-1]).max(), 1e-15)
        self.assertLess(abs(se[-1]).max(), 1e-15)
        self.assertFalse(valid[-1].any())
        self.assertGreater(crit, 0.0)
