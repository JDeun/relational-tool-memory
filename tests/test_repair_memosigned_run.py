import unittest

import numpy as np
import rtm_repair_memosigned_run as r
import torch
from test_repair_memocenter_layer import Curve, example


class TestTrace(unittest.TestCase):
    def test_stress(self):
        torch.manual_seed(83)
        t = Curve()
        t.head = torch.nn.Linear(3, 2051)
        t.cap = 2
        states = torch.randn(10, 4, 3)
        states[1] = states[0]
        with torch.no_grad():
            base = 2 * torch.tanh(t.head(states[0]) / 2)
            z = r.distributions(t, base, states)
            p = base.double().softmax(-1)
            q = (2 * torch.tanh(t.head(states[9]) / 2)).double().softmax(-1)
            self.assertEqual(z["tvBlocks"].shape, (3, 3, 4, 2))
            self.assertFalse(z["tvBlocks"][0, 0].any())
            np.testing.assert_allclose(
                z["tvBlocks"][2, 2].sum(-1), 0.5 * (p - q).abs().sum(-1)
            )
            np.testing.assert_allclose(
                z["klBlocks"][2, 2].sum(-1), (p * (p.log() - q.log())).sum(-1)
            )
            with self.assertRaises(ValueError):
                r.distributions(t, base + 0.01, states)

    def test_states(self):
        torch.manual_seed(84)
        rec, net, _ = example()
        gate = r.layer.prior.Select()
        torch.nn.init.normal_(gate.score[-1].weight, std=0.2)
        a, b, u, v = torch.randn(4, 7, 16) * 0.1
        q = torch.randn(7, 2, 16) * 0.1
        with torch.no_grad():
            raw = r.answers(
                Curve(), rec, [net] * 4, [gate] * 4, (a, b, q, u), v, [1, 4]
            )
        self.assertEqual(raw["logits"].shape, (7, 3, 7, 7, 2))
        self.assertEqual(raw["liveStep"].shape[:2], (3, 2))
        for k in ("logits", "norm", "clip", "scale"):
            torch.testing.assert_close(raw[k][0], raw[k][3], atol=0, rtol=0)
        self.assertFalse(raw["identical"].any())
