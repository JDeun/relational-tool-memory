"""Exact ties, abstention, repeated reads and paired allocation controls."""

import unittest

import numpy as np
import rtm_carry_online_budget_binding_paired as paired
import rtm_carry_online_budget_binding_veto as veto
import torch


class TestBindingVeto(unittest.TestCase):
    def test_agree_or_abstain(self):
        score = torch.tensor([[0.0, 30.0, 0.0]] * 5, dtype=torch.double)
        direct = score.new_tensor(
            [
                [0.0, 2.0, 0.0],
                [0.0, 2.0, 2.0],
                [0.0, 0.0, 2.0],
                [0.0, 1.0, 0.0],
                [2.0, 0.0, 0.0],
            ]
        )
        self.assertEqual(
            veto.decisions(score, direct, 1.0).tolist(),
            [[1, 1, 1, 1], [1, 0, 0, 0], [1, 0, 0, 2], [1, 1, 0, 0], [1, 0, 0, 0]],
        )

    def test_training_only_margins(self):
        a = torch.zeros(3, 201, dtype=torch.double)
        a[0, 0] = 30.0
        a[1, -1] = 2.0
        a[1, -2] = 1.0
        self.assertEqual(veto.calibrate(a), 1.0)

    def test_matched_identical_reads(self):
        s = torch.tensor(
            [[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.double
        )
        out = paired.rates(s, s)
        for j in range(1, 4):
            np.testing.assert_array_equal(out[:, 0], out[:, j])
        self.assertEqual(out[0, 0].tolist(), [0.0, 1.0])
        self.assertEqual(out[1, 0].tolist(), [1.0, 0.0])

    def test_recomputed_weight(self):
        error = np.array([[1.0], [2.0], [3.0], [3.0]])
        np.testing.assert_allclose(
            paired.assigned(error, np.ones(1)).ravel(), [0, 1 / 3, 2.5 / 3, 2.5 / 3]
        )
        z = np.ones((2, 4, 1, 2))
        z[..., 1] = np.arange(4)[None, :, None]
        theta, j = paired.leave_out(np.stack([error] * 2), z, np.ones(1))
        self.assertAlmostEqual(theta[0], (1 + 2.5 * 2 + 2.5 * 3) / 6)
        np.testing.assert_allclose(j.mean(1), 0.0, atol=1e-15)
        self.assertGreater(np.ptp(j), 0)
