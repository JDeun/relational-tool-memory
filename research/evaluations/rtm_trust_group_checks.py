"""R1452. Test link-group regret independently of the checkpoint."""

import unittest

import rtm_trust_group_fit as model
import torch


class LinkRiskTest(unittest.TestCase):
    def test_groups_not_records(self):
        p = torch.tensor([0.1, 0.1, 0.1, 0.9], dtype=torch.float64, requires_grad=True)
        ref = p.detach().clone()
        y = torch.tensor([1.0, 1.0, 1.0, 0.0], dtype=p.dtype)
        mask = y.bool()
        loss, g = model.risk(p, ref, y, mask)
        self.assertEqual(loss.item(), 0.0)
        self.assertEqual(g.abs().max().item(), 0.0)
        loss.backward()
        torch.testing.assert_close(
            p.grad, torch.tensor([-0.3, -0.3, -0.3, 0.9], dtype=p.dtype)
        )
        with self.assertRaises(ValueError):
            model.risk(p, ref, y, mask | ~mask)

    def test_worse_regret_gets_larger_weight(self):
        # The lower absolute loss has the larger increase against its own reference.
        p = torch.tensor([0.2, 0.8], dtype=torch.float64, requires_grad=True)
        ref = torch.tensor([0.1, 0.81], dtype=p.dtype)
        mask = torch.tensor([True, False])
        loss, g = model.risk(p, ref, torch.zeros_like(p), mask)
        self.assertGreater(g[0], g[1])
        self.assertLessEqual(loss.item(), g.max().item())
        self.assertGreater(loss.item(), g.mean().item())
        loss.backward()
        self.assertGreater(p.grad[0], p.grad[1])
        self.assertTrue(p.grad.isfinite().all())

    def test_routing_agreement(self):
        rng = torch.Generator().manual_seed(145201)
        x = 2 * torch.rand((100, 8), generator=rng, dtype=torch.float64) - 1
        x[:50, 2] = x[:50, 3]
        s = torch.linspace(-100, 100, 100, dtype=x.dtype)
        odds = torch.zeros_like(s)
        p = model.forecast(model.PRIMARY, x, odds, s)
        a, c = ((1 + x[:, 2:4]) / 2).unbind(1)
        torch.testing.assert_close(p[:50], c[:50], atol=0, rtol=0)
        self.assertTrue(((p >= torch.minimum(a, c)) & (p <= torch.maximum(a, c))).all())
        torch.testing.assert_close(
            model.forecast(model.PRIMARY, x, odds, 0 * s), (a + c) / 2
        )
        self.assertTrue((model.forecast("group_tool", x, odds, s)[:50] != c[:50]).all())
