"""Frozen toy decoder checks for candidate captures and response restoration."""

import io
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace

import numpy as np

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    from rtm_repair_memomentor_layer import Mentor
    from rtm_repair_memomentor_run import evaluate

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding(19, 12)
            self.block = torch.nn.Identity()
            self.lm_head = torch.nn.Linear(12, 19, bias=False)

        def forward(self, input_ids, use_cache, logits_to_keep):
            if use_cache or logits_to_keep != 1:
                raise AssertionError("Expected one uncached final readout")
            hidden = self.block(self.emb(input_ids))
            return SimpleNamespace(logits=self.lm_head(hidden.mean(1, keepdim=True)))


@unittest.skipIf(torch is None, "Requires PyTorch")
class MentorRun(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(184)
        self.net = Toy().eval().requires_grad_(False)
        self.mems = {}
        for j, name in enumerate(("slot", "prior", "external")):
            m = Mentor(12).eval().requires_grad_(False)
            m.trust.fill_((j + 1) / 8)
            self.mems[name] = m
        # A partial second batch makes a last-batch-only capture observable.
        x = torch.randint(2, size=(19, 18)).float() * 2 - 1
        x[:, 5:13] = torch.randn(19, 8) / 32
        x[:, -1] = 0
        self.t = {
            "x": x,
            "tokens": torch.randint(19, size=(19, 9)),
            "ids": torch.tensor([4, 2]),
        }

    def evaluate(self):
        with redirect_stdout(io.StringIO()):
            return evaluate(self.net, self.net.block, self.mems, self.t)

    def test_branches_logit_restoration_and_frozen_backbone(self):
        original = {k: v.clone() for k, v in self.t.items()}
        weights = [p.clone() for p in self.net.parameters()]
        result = self.evaluate()
        logits, scores = result["logits"], result["scores"]
        self.assertEqual(logits.shape, (19, 2, 9, 2))
        self.assertEqual(scores.shape, (19, 2, 8, 8))
        for field in (logits, scores):
            self.assertEqual(field.dtype, np.float32)
            self.assertTrue(np.isfinite(field).all())
            np.testing.assert_array_equal(field[:, :, 5], field[:, :, 0])
            np.testing.assert_array_equal(field[:, 0, 7], field[:, 1, 7])
            self.assertFalse(np.array_equal(field[:, 0, 0], field[:, 1, 0]))
        names = ("slot", "prior", "external", "noReceipts", "noQuery", "noHistory")
        expected = [name + str(i) for i in (0, 1) for name in names]
        expected.extend(["restore0", "restore1", "noCheck0", "off0"])
        self.assertEqual(result["paths"].tolist(), expected)
        self.assertEqual(result["timing"].shape, (16,))
        self.assertTrue((result["timing"] >= 0).all())
        clean = self.net.lm_head(self.net.emb(self.t["tokens"]).mean(1))[
            :, self.t["ids"]
        ].numpy()
        np.testing.assert_array_equal(logits[:, 0, 8], logits[:, 1, 8])
        np.testing.assert_allclose(logits[:, 0, 8], clean, atol=1e-6, rtol=0)
        for j in (0, 1, 2):
            self.assertFalse(np.allclose(logits[:, 0, j], clean))
        for k, saved in original.items():
            self.assertTrue(torch.equal(saved, self.t[k]))
        for param, saved in zip(self.net.parameters(), weights, strict=True):
            self.assertTrue(torch.equal(param, saved))
            self.assertIsNone(param.grad)
        for module in (self.net.block, self.net.lm_head):
            self.assertFalse(module._forward_pre_hooks)

    def test_raw_selection_scores_all_paths(self):
        scores = self.evaluate()["scores"]
        hidden = self.net.emb(self.t["tokens"])
        x = self.t["x"]
        for j, name in enumerate(
            (
                "slot",
                "prior",
                "external",
                "noReceipts",
                "noQuery",
                "restore",
                "noHistory",
                "noCheck",
            )
        ):
            m = self.mems.get(name, self.mems["slot"])
            query = hidden.mean(1) if name == "external" else hidden[:, -1]
            text = m.query(query / query.norm(dim=1, keepdim=True))
            if name == "noQuery":
                text.zero_()
            support = 32 * m.sharp * x[:, 5:13]
            if name == "noHistory":
                support.zero_()
            probe = x[:, 13:17]
            match = torch.stack((-probe, probe), dim=-1).flatten(1)
            for reply in (0, 1):
                received = 0 if name == "noCheck" else 2 * reply - 1
                expected = support + 6 * m.trust * received * match + text
                with self.subTest(arm=name, reply=reply):
                    np.testing.assert_allclose(
                        scores[:, reply, j], expected.numpy(), atol=1e-6, rtol=0
                    )

    def test_reject_prepopulated_test_reply(self):
        self.t["x"][-1, -1] = -1
        before = self.t["x"].clone()
        with self.assertRaisesRegex(ValueError, "Modified observations"):
            self.evaluate()
        self.assertTrue(torch.equal(self.t["x"], before))
        self.assertFalse(self.net.block._forward_pre_hooks)
        self.assertFalse(self.net.lm_head._forward_pre_hooks)
