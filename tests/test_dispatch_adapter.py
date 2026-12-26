import unittest
from types import SimpleNamespace

import numpy as np
import rtm_dispatch_adapter as a
import rtm_dispatch_memory_audit as audit
import torch


class Adapter(unittest.TestCase):
    def test_memory_exclusion(self):
        rng = np.random.default_rng(10)
        r, c = rng.normal(size=(2, 104, 49))
        v = a.memory.scores(r, c)
        audit.check(r, c, v["episode"], v["relation"])
        for i in range(20):
            q = slice(i * 2, 2 * i + 2)
            self.assertFalse(v["attention"][q, q].any())
            self.assertFalse(v["coeff"][q, i].any())
        r[1] += 50
        c[1] -= 50
        other = a.memory.scores(r, c)
        for k in ("relation", "episode"):
            self.assertEqual(v[k][0], other[k][0])

    def test_training_and_orientation(self):
        torch.manual_seed(0)
        d = 16
        mlp = torch.nn.Sequential(torch.nn.Linear(d, d), torch.nn.SiLU())
        head = torch.nn.Linear(d, 2, bias=False)
        for module in (mlp, head):
            module.requires_grad_(False)
        block = SimpleNamespace(mlp=mlp)
        text = SimpleNamespace(layers=[block], norm=torch.nn.Identity())
        net = SimpleNamespace(model=SimpleNamespace(language_model=text), lm_head=head)
        q = {"question": {"softcap": None, "tokenIds": [0, 1]}}
        x = torch.randn(104, 2, d)
        r = torch.randn(104, 2, d)
        data = {
            "mlpInput": x.numpy(),
            "residual": r.numpy(),
            "gate": np.empty((104, 2, 0), np.float32),
            "logits": head(r + mlp(x)).numpy(),
        }
        w = a.Writer(net, "qwen", data, q)
        z = torch.randn(104, 3)
        z[:40, 2] = torch.tensor([1.0, -1.0]).repeat(20)
        for writer in (w, None):
            model, loss = a.fit(z, writer)
            self.assertLess(loss[-1], loss[0])
            inputs, y, h, step, gap = a.replay(w, model, z)
            self.assertLess(gap, 0.001)
            self.assertEqual(y.shape, (3, 4, 104, 2, 2))
            self.assertTrue(torch.equal(y[0], y[2]))
            self.assertTrue(torch.equal(inputs[0, 3], x))
            self.assertTrue((step.abs() <= w.limit).all())
            self.assertFalse(torch.equal(h[0, 0], h[1, 0]))
            self.assertTrue(all(t.grad is None for t in mlp.parameters()))
