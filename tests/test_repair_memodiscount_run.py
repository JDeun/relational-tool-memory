"""CPU integration check for the frozen clean and single-record intervention paths."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace

import numpy as np

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    from rtm_repair_memodiscount_audit import audit
    from rtm_repair_memodiscount_layer import Discount
    from rtm_repair_memodiscount_run import evaluate


@unittest.skipIf(torch is None, "Requires PyTorch")
class DiscountRunTest(unittest.TestCase):
    def test_both_replies_with_real_memory_and_unedited_baseline(self):
        class Decoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = torch.nn.Embedding(17, 8)
                self.block = torch.nn.Tanh()
                self.lm_head = torch.nn.Linear(8, 6, bias=False)

            def forward(self, input_ids, *, use_cache, logits_to_keep):
                h = self.block(self.embed(input_ids))
                return SimpleNamespace(logits=self.lm_head(h[:, -logits_to_keep:]))

        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(356)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        net = Decoder().eval().requires_grad_(False)
        memories, prior = {}, {}
        for arm, trust in (("slot", 0.3), ("external", 0.1)):
            m = Discount(8).eval().requires_grad_(False)
            m.trust.fill_(trust)
            memories[arm] = m
            for name, param in m.state_dict().items():
                prior[f"{arm}_{name}"] = param.numpy().copy()

        features = torch.randint(2, (256, 8, 18)).float() * 2 - 1
        features[..., 5:13] = torch.rand(256, 1, 8) / 32
        features[..., 13:17] = features[:, :1, 13:17].clone()
        features[128:, :, 17] = 0
        stale = torch.rand(128, 4, 2, dtype=torch.float64) / 32
        # The clean nearest eligible rule for wording zero is quantity, the
        # stale one is main. Both signs stay reachable with the two replies.
        features[128, :, 5:7] = 0.9
        features[128, :, 13:17] = 1
        stale[0, 1] = 0.9
        changed = stale.reshape(128, 8).repeat_interleave(8, dim=0).float()
        t = {
            "tokens": torch.randint(17, (1024, 3)),
            "ids": torch.tensor([4, 1]),
            "x": features[128:].reshape(1024, 18),
        }
        initial = {k: v.clone() for k, v in t.items()}
        altered = changed.clone()

        def unedited():
            logits = net(t["tokens"], use_cache=False, logits_to_keep=1).logits
            return logits[:, -1].index_select(1, t["ids"])

        before = unedited()
        with redirect_stdout(StringIO()):
            x = evaluate(net, net.block, memories, t, changed)
        self.assertTrue(torch.equal(before, unedited()))
        self.assertFalse(net.block._forward_pre_hooks)
        self.assertFalse(net.lm_head._forward_pre_hooks)
        for key, original in initial.items():
            self.assertTrue(torch.equal(t[key], original))
        self.assertTrue(torch.equal(changed, altered))
        for arm, m in memories.items():
            for name, param in m.state_dict().items():
                np.testing.assert_array_equal(param.numpy(), prior[f"{arm}_{name}"])

        x.update(x=features.numpy(), stalePeak=stale.numpy())
        audit(x, prior)
        eq = np.testing.assert_array_equal
        eq(x["testQuery"], net.embed(t["tokens"][:, -1]).numpy())
        scores, logits = x["scores"], x["logits"]
        eq(scores[0, :, 12].argmax(-1), [0, 1])
        eq(scores[0, :, 13].argmax(-1), [2, 3])
        eq(scores[:, :, 0], scores[:, :, 5])
        eq(logits[:, :, 0], logits[:, :, 5])
        for bit in (0, 1):
            np.testing.assert_allclose(
                logits[:, bit, 8], before.numpy(), atol=1e-6, rtol=0
            )
        for clean, other in ((0, 8), (0, 9), (4, 10), (7, 11), (12, 13)):
            self.assertFalse(np.array_equal(logits[:, :, clean], logits[:, :, other]))
        self.assertEqual(len(x["paths"]), 25)
        self.assertEqual(list(x["paths"][-2:]), ["restore0", "restore1"])
