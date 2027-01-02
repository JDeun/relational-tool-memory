"""Training-only utility, survival weighting, causality and hard decision gates."""

import unittest

import numpy as np
import rtm_carry_online_current_utility_score as score
import torch

fit = score.run.fit


class StoppingTests(unittest.TestCase):
    def test_no_early_credit(self):
        bad = np.ones(64)
        truth = np.zeros(64)
        trial = np.zeros((4, 64))
        ts = np.array([0, 8, 61, 63])
        reward = fit.data.reward(bad, trial, truth, ts)
        np.testing.assert_allclose(
            reward + score.review.PRICE, [62, 54, 1, 0], rtol=0, atol=1e-12
        )
        for i, t in enumerate(ts):
            trial[i, : t + 2] = 1.0
        np.testing.assert_array_equal(fit.data.reward(bad, trial, truth, ts), reward)

    def test_survival(self):
        z = torch.tensor([-0.5, 0.7, 0.0], dtype=torch.float64, requires_grad=True)
        r = z.new_tensor([0.04, -0.01, 0.05])
        p = (2 * z).sigmoid()
        ref = p[0] * r[0] + (1 - p[0]) * (p[1] * r[1] + (1 - p[1]) * p[2] * r[2])
        got = fit.expected(z, r)
        torch.testing.assert_close(got, ref)
        torch.testing.assert_close(
            torch.autograd.grad(got, z)[0], torch.autograd.grad(ref, z)[0]
        )

    def test_abstain_or_first(self):
        v = torch.tensor([[-1.0, -1.0, -1.0], [-1.0, 0.0, -0.2], [-1.0, 0.0, 2.0]])
        torch.testing.assert_close(fit.choose(v), torch.tensor([-1, 1, 1]))

    def test_cut_and_cost(self):
        rows = {
            "none": {
                "net": {"bounds": [0.001, 0.01]},
                "change": {"mean": 0.0},
                "fault": {"mean": 0.0},
            }
        }
        self.assertTrue(all(score.gates(rows, 0.01).values()))
        rows["none"]["net"]["bounds"][0] = 0.0
        rows["none"]["fault"]["mean"] = -1e-12
        self.assertFalse(any(score.gates(rows, 0.009).values()))
