import unittest

import numpy as np
import rtm_repair_axisprobe_run as r
import torch


class HeadTransfer(unittest.TestCase):
    def test_direction(self):
        head = torch.tensor([[0.2, 0.7, 1], [0.2, 0.2, 0.5]])
        gain = torch.tensor([1.0, 2.0, 0.0])
        axis = r.direction(head, gain)
        torch.testing.assert_close(
            axis, torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)
        )
        torch.testing.assert_close(r.direction(head.flip(0), gain), -axis)
        with self.assertRaises(ValueError):
            r.direction(head, torch.zeros_like(gain))

    def test_assignment(self):
        index = np.array(list(np.ndindex(8, 2, 2, 2)))
        labels = 1 - 2 * index[:, 2]
        out = np.stack([r.assignments(labels, index, k) for k in range(13)])
        np.testing.assert_array_equal(
            (out != labels).sum(-1), [0, 0, 64, 0, 8, 0, 0, 64, 32, 32, 0, 32, 32]
        )
        np.testing.assert_array_equal(out[[1, 2, 8, 9]], out[[6, 7, 11, 12]])
        np.testing.assert_array_equal(out[8], -out[9])
        with self.assertRaises(ValueError):
            r.assignments(labels, index, 13)

    def test_audit_projection(self):
        from types import SimpleNamespace

        from rtm_repair_iodelta_run import measure

        class Mock(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = SimpleNamespace(
                    language_model=SimpleNamespace(layers=[torch.nn.Identity(), None])
                )

            def forward(self, input_ids, **kw):
                return SimpleNamespace(logits=self.model.language_model.layers[0](x))

        torch.manual_seed(7073)
        x = torch.randn((2, 4, 16))
        idx = np.array(list(np.ndindex(8, 2, 2, 2)))
        mem = r.DeltaMemory(
            torch.randn(64, 3, 16), torch.randn(64, 2, 16), idx, 1 - 2 * idx[:, 2]
        )
        mem.register_buffer("head_axis", -mem.axis[0].clone())
        mask = torch.eye(4, dtype=torch.bool)[:3].repeat(2, 1, 1)
        out = measure(
            Mock(),
            [0, 1],
            torch.zeros((2, 4), dtype=torch.long),
            mask,
            torch.tensor([[0, 0]]),
            mem,
            1,
        )
        np.testing.assert_array_equal(out["headProjection"], -out["projection"])
        self.assertGreater(abs(out["projection"]).max(), 0)
