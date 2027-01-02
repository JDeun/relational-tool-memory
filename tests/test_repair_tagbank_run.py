import unittest
from types import SimpleNamespace

import numpy as np
import rtm_repair_tagbank_run as r
import torch


class ToyNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = SimpleNamespace(
            language_model=SimpleNamespace(layers=[torch.nn.Identity()])
        )

    def forward(self, input_ids, **kw):
        x = torch.nn.functional.one_hot(input_ids % 6, 6).float()
        x = self.model.language_model.layers[0](x + x.cumsum(1) * 0.01)
        return SimpleNamespace(logits=x.cumsum(1))


def tokenize(text, add_special_tokens=True):
    return SimpleNamespace(
        input_ids=([0] if add_special_tokens else []) + [ord(c) % 6 for c in text]
    )


class ContextRun(unittest.TestCase):
    def test_forward(self):
        net = ToyNet()
        x = torch.tensor([[1, 2, 3, 4, 5, 0]])
        pos = torch.arange(5).view(1, -1)
        mem = r.TagBank(torch.randn((64, 3, 6)))
        layer = net.model.language_model.layers[0]
        original = net(x).logits[:, -1]
        read, out = r.forward(
            net,
            layer,
            x,
            pos,
            mem,
            pos[:, :4],
            torch.ones((1, 4), dtype=torch.int8),
            "contextual",
        )
        self.assertFalse(torch.equal(out, original))
        self.assertTrue((read["delta"] > 0).all())
        torch.testing.assert_close(net(x).logits[:, -1], original)

    def test_markers(self):
        data = r.src.io.load(r.src.DEST, r.src.PINS[7096])
        data["route"] = data["index"][:, :2]
        records, prompts, pos = r.encode(tokenize, data, [5, 1, 2])
        self.assertEqual(len(records), 192)
        self.assertEqual(len(prompts), 256)
        self.assertTrue((np.diff(pos, axis=-1) > 0).all())
        for text, row in zip(prompts, pos, strict=True):
            np.testing.assert_array_equal(np.asarray(text)[row], [5] * 5)
            self.assertLess(row[-1], len(text) - 1)
        self.assertEqual(sum(len(i) for i, _ in r.batches(prompts)), 256)

    def test_before_reuse(self):
        qwen = SimpleNamespace(layers=list(range(24)))
        gemma = SimpleNamespace(layers=list(range(35)), first_kv_shared_layer_idx=15)
        self.assertEqual(r.write_block(qwen), 12)
        self.assertEqual(r.write_block(gemma), 14)
        gemma.first_kv_shared_layer_idx = 0
        with self.assertRaises(ValueError):
            r.write_block(gemma)

    def test_no_marker(self):
        with self.assertRaises(ValueError):
            r.markers(tokenize, [ord("?") % 6, 0])
