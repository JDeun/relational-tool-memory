import unittest

import rtm_repair_memodaydory_silvermapleauk as m
import torch


class TestEvidence(unittest.TestCase):
    def test_full(self):
        z = m.study(range(444166001, 444166002))
        self.assertEqual(z["switch"]["method"], "retrospect")
        self.assertEqual(len(z["gold"]), 8)
        p = z["predictions"]
        for k in ("erase_a474", "zero_a474"):
            m.close(
                torch.tensor(p["conditional473"], dtype=torch.float64),
                torch.tensor(p[k], dtype=torch.float64),
            )
        for i in range(8):
            if z["damage"][i] == 0:
                self.assertEqual(p["switch"][i], p["repair_switch"][i])

    def test_weighted_transport(self):
        raw = torch.arange(1, 481, dtype=torch.float64).view(2, 6, 2, 10, 2)
        raw = raw / raw.flatten(1).sum(1)[:, None, None, None, None]
        d = m.init(60)[:12].view(2, 6).requires_grad_()
        r = raw.new_tensor([[0.08, 0.05, 0.21], [0.16, 0.13, 0.42]])
        g = r[:, 0] + 0.4
        ab = torch.linspace(0.005, 0.46, 36, dtype=raw.dtype).reshape(2, 2, 9)
        obs = raw.sum(1).cos()
        before = m.combine(raw, d)
        direct = m.step.observe473(before, ab, ab, r, g, obs)[1]
        forecast = m.move474(raw, ab, r, g)
        after = m.measure474(forecast, obs)
        m.close(m.combine(after, d).detach(), direct.detach())
        score = direct[:, 1, 2, 1]
        gradient = torch.autograd.grad(score.sum(), d)[0]
        adj = m.distribution(after.flatten(2).sum(2) * d.exp())
        correct = adj * (
            after[:, :, 1, 2, 1] / after.flatten(2).sum(2) - score[:, None]
        )
        torch.testing.assert_close(gradient, correct, rtol=0.0, atol=1.0e-13)
