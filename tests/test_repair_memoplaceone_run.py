"""Exercise the one-token run helpers end to end on a frozen CPU toy decoder."""

import io
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from types import SimpleNamespace

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    import numpy as np
    import rtm_repair_memoplaceone_run as run
    from rtm_repair_memomentor_layer import Mentor
    from rtm_repair_memoplaceone_collect import QueryLog

    class Decoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(128, 8)
            self.block = torch.nn.Tanh()
            self.lm_head = torch.nn.Linear(8, 11)

        def forward(self, *, input_ids, use_cache, logits_to_keep):
            if use_cache or logits_to_keep != 1:
                raise ValueError("Expected an uncached last-token prediction")
            h = self.block(self.embed(input_ids))
            return SimpleNamespace(logits=self.lm_head(h[:, -1:]))


def tokenize(question, *, add_special_tokens):
    if not add_special_tokens:
        raise ValueError("Missing special tokens")
    i = int(question)
    # Interleave lengths in input order. Each group spans multiple batches.
    return SimpleNamespace(input_ids=[0] * (1 + i % 5) + [i])


@unittest.skipIf(torch is None, "Requires PyTorch")
class RunTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(283)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(redirect_stdout(io.StringIO()))
        self.net = Decoder().requires_grad_(False).eval()
        self.log = QueryLog()

    @staticmethod
    def data(training):
        x = 2 * torch.randint(2, (1024, 18)).float() - 1
        x[:, 5:13] = torch.randn(1024, 8) / 32
        if not training:
            x[:, -1] = 0
        return {
            "x": x,
            "tokens": torch.randint(128, (1024, 5)),
            "ids": torch.tensor([3, 7]),
        }

    def check_clean(self):
        for module in self.net.modules():
            self.assertFalse(module._forward_pre_hooks)
            self.assertFalse(module._forward_hooks)
        for p in self.net.parameters():
            self.assertFalse(p.requires_grad)
            self.assertIsNone(p.grad)

    def train_memories(self, tr):
        initial = Mentor(8)
        y = torch.randint(2, (1024,))
        y[::8] = -100
        rule = torch.randint(8, (128,)).repeat_interleave(8)
        steps = torch.stack([torch.randperm(1024), torch.randperm(1024)]).reshape(
            128, 16
        )
        models = {}
        for arm in ("slot", "external"):
            m = deepcopy(initial)
            trace = run.fit(
                self.net, self.net.block, m, arm, tr, y, rule, steps, self.log
            )
            self.assertEqual(trace.shape, (128, 5))
            self.assertTrue(np.isfinite(trace).all())
            for name in ("query", "write"):
                self.assertFalse(
                    torch.equal(getattr(initial, name).weight, getattr(m, name).weight)
                )
            self.check_clean()
            models[arm] = m.eval().requires_grad_(False)
        return models

    def evaluate_memories(self, models, te):
        rng = np.random.default_rng(490)
        prior = {
            "logits": rng.normal(size=(1024, 2, 9, 2)).astype(np.float32),
            "scores": rng.normal(size=(1024, 2, 8, 8)).astype(np.float32),
        }
        inputs = te["x"].clone()
        results = run.evaluate(self.net, self.net.block, models, te, prior, self.log)
        self.assertTrue(torch.equal(te["x"], inputs))
        self.assertEqual(results["timing"].shape, (13,))
        expected = {
            name + str(reply)
            for name in (
                "slot",
                "external",
                "noReceipts",
                "noQuery",
                "noHistory",
                "restore",
            )
            for reply in range(2)
        }
        self.assertEqual(set(results["paths"]), expected | {"noCheck0"})
        for key in ("logits", "scores"):
            out = results[key]
            self.assertEqual(out.shape, prior[key].shape)
            self.assertTrue(np.isfinite(out).all())
            np.testing.assert_array_equal(out[:, :, 1], prior[key][:, :, 0])
            np.testing.assert_array_equal(out[:, :, 5], out[:, :, 0])
            np.testing.assert_array_equal(out[:, 0, 7], out[:, 1, 7])
        np.testing.assert_array_equal(
            results["logits"][:, :, 8], prior["logits"][:, :, 8]
        )
        self.check_clean()
        # Both interventions query the same vector. Reproduce each write
        # directly, with tanh between the two candidate destinations.
        q = self.net.embed(te["tokens"][:16, -1])
        for reply in (0, 1):
            x = inputs[:16].clone()
            x[:, -1] = 2 * reply - 1
            for name, k in (("slot", 0), ("external", 2)):
                m = models[name]
                change = m(q, x, name).sum(dim=1)
                np.testing.assert_allclose(
                    results["scores"][:16, reply, k], m.scores.numpy(), atol=1e-6
                )
                h = q if name == "slot" else q.tanh()
                h = h + 0.3 * h.square().mean(-1, keepdim=True).sqrt() * change
                raw = self.net.lm_head(h.tanh() if name == "slot" else h)
                np.testing.assert_allclose(
                    results["logits"][:16, reply, k],
                    raw[:, te["ids"]].numpy(),
                    atol=1e-6,
                )

    def test_frozen_helpers_and_original_query_order(self):
        tr, te = self.data(True), self.data(False)
        before = deepcopy(self.net.state_dict())
        models = self.train_memories(tr)
        self.evaluate_memories(models, te)
        ids = torch.randperm(120) + 1
        remembered = tr["x"][::8]
        m = models["slot"]
        out = run.general_active(
            self.net,
            tokenize,
            self.net.block,
            m,
            ids.tolist(),
            remembered,
            "cpu",
            self.log,
        )
        self.check_clean()
        for name, initial in before.items():
            self.assertTrue(torch.equal(initial, self.net.state_dict()[name]))
        q = self.net.embed(ids)
        for key, expected in (
            ("trainQuery", self.net.embed(tr["tokens"][:, -1])),
            ("testQuery", self.net.embed(te["tokens"][:, -1])),
            ("generalQuery", q),
        ):
            np.testing.assert_array_equal(out[key], expected.numpy())
        change = m(q, remembered[:120], "slot").sum(dim=1)
        updated = q + 0.3 * q.square().mean(-1, keepdim=True).sqrt() * change
        a = self.net.lm_head(q.tanh()).double().log_softmax(-1)
        b = self.net.lm_head(updated.tanh()).double().log_softmax(-1)
        top = torch.stack((a.argmax(-1), b.argmax(-1)), dim=1)
        kl = (a.exp() * (a - b)).sum(-1)
        np.testing.assert_array_equal(out["top"], top.numpy())
        np.testing.assert_allclose(out["kl"], kl.numpy(), atol=2e-7, rtol=1e-5)
