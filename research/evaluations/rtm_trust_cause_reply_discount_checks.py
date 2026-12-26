"""A learned discount must stay between the two conditional cause forecasts."""

import unittest

import rtm_trust_cause_reply_discount as model
import torch


class ReplyDiscount(unittest.TestCase):
    def setUp(self):
        self.before = torch.tensor([0.2, 0.1, 0.3, 0.4], dtype=torch.float64)[
            :, None
        ] * torch.tensor([0.25, 0.75])
        self.now = self.before[[0, 2, 1, 3]]
        self.x = torch.stack([self.before, self.now]).reshape(1, 16) / 2

    def test_zero_and_full(self):
        score = torch.zeros((1, 4), dtype=self.x.dtype, requires_grad=True)
        y = model.revise(self.x, score)
        self.assertTrue(torch.equal(y[0], self.now))
        y[0, 1].sum().backward()
        self.assertGreater(float(score.grad[0, 1]), 0.0)
        score = self.x.new_tensor([[0.0, -20.0, 20.0, 0.0]])
        torch.testing.assert_close(
            model.revise(self.x, score)[0], self.before, atol=1e-14, rtol=0
        )
        self.assertTrue(torch.equal(model.revise(self.x, -score)[0], self.now))

    def test_no_evidence_and_no_cause(self):
        z = self.now.clone()
        z[0] += z[1:3].sum(0)
        z[1:3] = 0
        for a, b in ((z, self.now), (self.now, z), (self.now, self.now)):
            x = torch.stack([a, b]).reshape(1, 16) / 2
            pred = model.revise(x, torch.randn((1, 4), dtype=x.dtype))
            self.assertTrue(torch.equal(pred[0], b))

    def test_variable_mass_preserves_outcomes(self):
        old = self.before.clone()
        old[1:3] *= 0.5
        old[0] += old[1:3].sum(0)
        x = torch.stack([old, self.now]).reshape(1, 16) / 2
        score = self.x.new_tensor([[0.0, -0.6, 0.0, 0.0]])
        pred = model.revise(x, score)[0]
        w = torch.tanh(score[0, 1].abs())
        torch.testing.assert_close(
            pred, self.now * (1 - w) + self.before * w, atol=1e-14, rtol=0
        )
