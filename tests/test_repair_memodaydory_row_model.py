"""Tiny row-convolution checks without checkpoints, registered inputs or timers."""

import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from rtm_repair_memodaydory_head_model import Endpoint, Shared
    from rtm_repair_memodaydory_lean_model import LeanMixin
    from rtm_repair_memodaydory_row_model import OnlyGDP, Packed, PackedLast, rows


@unittest.skipIf(torch is None, "requires torch")
class RowConvolution(unittest.TestCase):
    def test_tiny_strided_and_odd_batches(self):
        rng = torch.Generator(device="cpu").manual_seed(35701)
        for dtype in (torch.float32, torch.float64):
            for batch, width in ((1, 1), (5, 3), (6, 7)):
                x = torch.randn(batch, 9, 14, generator=rng, dtype=dtype)[:, :, ::2]
                w = torch.randn(7, 2 * width, generator=rng, dtype=dtype)[:, ::2]
                x.requires_grad_()
                w.requires_grad_()
                before = x.detach().clone(), w.detach().clone()
                result = rows(x, w)
                expected = (x.detach().unfold(1, width, 1) * w.detach()).sum(-1)
                self.assertTrue(torch.equal(result, expected))
                self.assertTrue(result.is_contiguous())
                self.assertFalse(result.requires_grad)
                self.assertTrue(torch.equal(x, before[0]) and torch.equal(w, before[1]))

    def test_tiny_prefix_and_padding(self):
        self.assertTrue(issubclass(OnlyGDP, Shared))
        self.assertTrue(issubclass(Packed, Shared))
        self.assertTrue(issubclass(PackedLast, Endpoint))
        self.assertIs(OnlyGDP._lean_convolution, LeanMixin._lean_convolution)
        self.assertIs(Packed._lean_convolution, PackedLast._lean_convolution)
        rng = torch.Generator(device="cpu").manual_seed(35702)
        cfg = {
            "model_type": "dory2",
            "hidden_act": "relu2",
            "loop_input_mixing": True,
            "n_input_layers": 0,
            "n_recurrent_layers": 1,
            "n_output_layers": 0,
            "layer_types": ["linear_attention"],
        }
        sizes = (5, 6, 2)
        path = "model.layers.0.mixer."
        tensors = {
            path + tag + "_proj.weight": torch.randn(size, 5, generator=rng)
            for tag, size in zip("vkq", sizes, strict=True)
        }
        tensors[path + "conv1d.weight"] = torch.randn(13, 1, 3, generator=rng)
        ids = torch.tensor([[1, 3, 0, 0], [1, 2, 4, 0], [1, 2, 3, 4], [1, 2, 5, 0]])
        loc = torch.tensor([[1, 0, 0], [2, 0, 0], [3, 1, 1], [2, 1, 1]])
        x = torch.randn(6, 5, generator=rng)[ids]
        x[ids == 0] = 0
        projections = torch.cat(
            [x @ tensors[path + tag + "_proj.weight"].T for tag in "vkq"], -1
        )
        padded = torch.nn.functional.pad(projections, (0, 0, 2, 0))
        expected = torch.nn.functional.silu(
            (padded.unfold(1, 3, 1) * tensors[path + "conv1d.weight"][:, 0]).sum(-1)
        )
        with torch.no_grad():
            for model in (OnlyGDP, Packed, PackedLast):
                net = model(cfg, tensors)
                net.prepare(ids, loc)
                parts = net._lean_convolution(x, path, sizes)
                self.assertEqual(tuple(part.shape[-1] for part in parts), sizes)
                torch.testing.assert_close(torch.cat(parts, -1), expected)

    def test_bad_layout(self):
        x = torch.zeros(3, 6, 7)
        w = torch.zeros(7, 3)
        for padded, kernel in (
            (x, w.float().double()),
            (x, w[:5]),
            (x, w[:, :0]),
            (x[:, :2], w),
            (x[:0], w),
            (x.long(), w.long()),
            (x.to("meta"), w),
            (x[:1].expand_as(x), w),
            (x, w.to_sparse()),
            (x[0], w),
        ):
            with self.assertRaises(ValueError):
                rows(padded, kernel)
