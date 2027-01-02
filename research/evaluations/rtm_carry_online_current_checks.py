"""Future isolation, zero writes, derivatives and hard recovery gates."""

import unittest

import numpy as np
import rtm_carry_online_current_score as score
import torch

trial = score.trial


class CurrentTests(unittest.TestCase):
    def test_current_does_not_see_next_check(self):
        steps = np.arange(2, 58, 7)[None, :]
        p = np.full((1, 2, 64), 0.45)
        v = np.broadcast_to([0.25, 0.15, 0.25, 0.25, 0.25, 0.125], (*p.shape, 6)).copy()
        x = np.zeros((1, 2, 8, 2, 8))
        x[..., 0, 0] = 1
        x[..., 0, 1] = np.arange(8) % 2
        x[..., 1, :] = [1, 0.25, 0.0, 0.25, 0.25, 0.6, 0.2, 0.125]
        ref = trial.inputs.features(x, steps, p, v)
        t = steps[0, 4]
        x[:, :, 4:, 0, 1] = -1.0
        v[:, :, t + 1, 0] = 0.4
        alt = trial.inputs.features(x, steps, p, v)
        np.testing.assert_array_equal(ref[:, :, :t], alt[:, :, :t])
        np.testing.assert_array_equal(ref[:, :, :2], 0.0)
        self.assertEqual(alt[0, 0, t, 0, 1], -1.0)
        self.assertAlmostEqual(alt[0, 0, t + 1, 1, 2], 0.15)

    def test_tilt_derivative_and_no_check(self):
        s = torch.tensor([0.5, 0.0, 0.0, 0.0], dtype=torch.float64, requires_grad=True)
        m = s.new_tensor([0.25, 0.25, 0.0, 1.0])
        h = s.new_tensor([0.15, 0.15, 0.0, 0.45])
        p = torch.full_like(s, 0.45)
        on = torch.tensor([False, True, True, True])
        q = trial.project(s, m, h, p, on)
        torch.testing.assert_close(q, p)
        q.sum().backward()
        torch.testing.assert_close(
            s.grad, s.new_tensor([0.0, 0.15 - 0.25 * 0.45, 0.0, 0.0])
        )

    def test_protection_and_margin(self):
        rows = {
            k: {
                g: {"mean": 0.0005, "bounds": [1e-10, 0.001]}
                for g in ("recovered", "all", "change", "fault")
            }
            for k in (*score.REQUIRED, "base")
        }
        self.assertTrue(all(score.gates(rows).values()))
        rows["exact"]["all"]["mean"] = -0.0005
        rows["base"]["fault"]["mean"] = -1e-15
        rows["mlp"]["recovered"]["bounds"][0] = 0.0
        rows["direct"]["recovered"]["mean"] = 0.00049
        self.assertEqual(
            score.gates(rows),
            {"margin": False, "positive": False, "protected": False, "overall": True},
        )
