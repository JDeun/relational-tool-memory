import unittest

import rtm_repair_keyuse_run as r
import torch


class Capture(unittest.TestCase):
    def test_stage(self):
        self.assertEqual(len({r.stage(i) for i in range(3, 21)}), 18)
        self.assertEqual(r.stage(17), r.stage(22))
        self.assertEqual(r.stage(18), r.stage(21))
        self.assertEqual(r.stage(22), (2, 1.0, 0))
        with self.assertRaises(ValueError):
            r.stage(23)

    def test_position(self):
        x = torch.randn(3, 9, 7)
        loc = torch.tensor([2, 4, 1])
        y = r.insert(x, loc, torch.ones(7))
        mask = torch.zeros(3, 9, dtype=torch.bool)
        mask[torch.arange(3), loc] = True
        torch.testing.assert_close((y - x)[mask], torch.ones(3, 7))
        torch.testing.assert_close(x[~mask], y[~mask])
        with self.assertRaises(ValueError):
            r.insert(x.half(), loc, torch.ones(7))

    def test_hooks(self):
        from types import SimpleNamespace

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = torch.nn.ModuleList(
                    [torch.nn.Identity() for _ in range(3)]
                )
                self.lm_head = torch.nn.Identity()

            def forward(self, input_ids, **kwargs):
                self.keep = kwargs["logits_to_keep"]
                x = input_ids.float()[..., None].expand(-1, -1, 2)
                for layer in self.blocks:
                    x = layer(x)
                return SimpleNamespace(logits=self.lm_head(x.cumsum(1)))

        net = Model()
        args = (net, torch.ones(2, 5), torch.tensor([1, 2]), net.blocks, [0, 1])
        a, cache = r.forward(*args, observe=True)
        b, _ = r.forward(*args, edit=(1, torch.tensor([2.0, -1.0])))
        torch.testing.assert_close(cache["final"], a)
        torch.testing.assert_close(b, a + torch.tensor([2.0, -1.0]))
        torch.testing.assert_close(a, r.forward(*args)[0])
        self.assertEqual(net.keep, 1)
        torch.testing.assert_close(a, r.forward(*args, full_sequence=True)[0])
        self.assertEqual(net.keep.tolist(), [4])
