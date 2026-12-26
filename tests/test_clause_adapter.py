import unittest
from types import SimpleNamespace

import numpy as np
import rtm_clause_adapter as a
import rtm_clause_feed as feed
import rtm_clause_memory_audit as audit
import torch


class TestCrossed(unittest.TestCase):
    def test_blinded_input(self):
        index = feed.links()
        self.assertEqual(index.shape, (192, 2, 2))
        x = feed.text.report()[1]
        p, r = feed.text.order()
        prompts = x["prompts"][np.argsort(p)].reshape(192, 2)
        records = x["records"][np.argsort(r)]
        for row, fields in zip(prompts, index, strict=True):
            parts = [
                [records[i].split(": ", 1)[1].splitlines()[0] for i in pair]
                for pair in fields
            ]
            first, second = (f"{u} {v}" for u, v in zip(*parts, strict=True))
            for text in row:
                self.assertTrue(text.startswith(f"Release: {first}; {second}."))
        np.testing.assert_array_equal(feed.shuffle()[:64], np.arange(64))

    def test_scores(self):
        r = np.random.default_rng(9).normal(size=(192, 41))
        ids = feed.links()[feed.shuffle()]
        v = a.memory.retrieve(r, ids)
        audit.check(r, ids, v["episode"], v["relation"])
        axes = v["axes"][:, np.argsort(feed.shuffle())].reshape(3, 48, 4, 2)
        for k, col in enumerate(([1, 1, -1, -1], [1, -1, 1, -1])):
            np.testing.assert_allclose(
                axes[:, :, :, k], axes[:, :, :1, k] * col, atol=1e-14
            )
        for i in range(16):
            self.assertFalse(
                v["attention"][4 * i : 4 * i + 4, :, :, 2 * i : 2 * i + 2].any()
            )

    def test_additive_write(self):
        torch.manual_seed(0)
        width = 16
        for name in ("qwen", "gemma"):
            layer = torch.nn.Sequential(torch.nn.Linear(width, width), torch.nn.SiLU())
            head = torch.nn.Linear(width, 2, bias=False)
            layer.requires_grad_(False)
            head.requires_grad_(False)
            block = SimpleNamespace(
                mlp=layer,
                hidden_size_per_layer_input=0,
                enable_moe_block=False,
                post_feedforward_layernorm=torch.nn.Identity(),
                layer_scalar=1,
            )
            text = SimpleNamespace(layers=[block], norm=torch.nn.Identity())
            net = SimpleNamespace(
                model=SimpleNamespace(language_model=text), lm_head=head
            )
            x, r = torch.randn(2, 192, 2, width)
            data = {
                "mlpInput": x.numpy(),
                "residual": r.numpy(),
                "gate": np.empty((192, 2, 0)),
                "logits": head(r + layer(x)).numpy(),
            }
            w = a.TwoWrites(
                net, name, data, {"question": {"tokenIds": [0, 1], "softcap": None}}
            )
            z = torch.randn(3, 192, 2).tanh()
            direct = a.train_external(
                a.external_input(z[0], a.balance(w.raw).float()), 6
            )
            self.assertEqual(direct["external"].shape, (192,))
            dirs, loss = a.train_inside(w, z[0])
            self.assertEqual(loss.shape, (48,))
            y, logits, h, gap, limit = a.replay(w, z, dirs)
            self.assertLessEqual(limit, 0.20001)
            self.assertLess(gap, 0.001)
            torch.testing.assert_close(
                y[0] - x, (y[4] - x) + (y[5] - x), atol=1e-6, rtol=1e-6
            )
            self.assertTrue(torch.equal(h[0], h[2]))
            self.assertFalse(torch.equal(h[0], h[1]))
            self.assertTrue(torch.equal(logits[0, 3], logits[1, 3]))
            self.assertTrue(all(p.grad is None for p in layer.parameters()))
